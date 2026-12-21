"""Additional analyses of forecasts and replenishment (revision analyses).

Uses the forecasts already produced by src/forecast.py (evaluation week) and
src/backtest.py (three earlier test weeks); no model is refitted. Run those two
scripts first.

F1  Calibration of the whole predictive distribution: for every quantile level
    0.1-0.9, the share of observations below the forecast quantile (ties count
    one half), the quantile score, the coverage of the central 40% and 80%
    intervals and the average calibration error, for sets A and B and all four
    test weeks.
F2  Results by product volume: series are grouped into quintiles of mean
    recorded daily sales over the training period (and, separately, into
    quintiles of the share of training days with a stockout). For each group:
    change in scaled pinball loss and in replenishment cost from training
    LightGBM on recovered demand, share of series improved, Wilcoxon test.
F3  Independence of the replenishment evaluation from the recovery method:
    (a) cost on stockout-free days only, where recorded sales equal demand
        exactly (shelf life 1 day, days are then independent);
    (b) simulation with demand recovered by two other methods that are not
        used to train any model (uniform-hour projection, rolling median);
    (c) ordering level chosen on the previous test week (out of sample)
        instead of ex post on the same week.
F4  Operational constraints: replenishment lead times of one and two days,
    case-pack (batch) sizes and shelf-capacity limits.
F5  Heterogeneity across the 18 cities and the first-level product categories.

Usage
    python src/revision_forecast_inventory.py

Outputs
    results/tables/R5_calibration_by_quantile.csv
    results/tables/R6_calibration_summary.csv
    results/tables/R7_results_by_volume.csv
    results/tables/R8_independent_evaluation.csv
    results/tables/R9_operational_constraints.csv
    results/tables/R10_heterogeneity.csv
    results/figures/R2_calibration.png
    results/figures/R3_volume.png
"""
import gc
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import DATA_PROCESSED, FIGURES, TABLES, INK_2, set_plot_style, set_seed
from data_utils import KEYS, load_panel
from forecast import QUANTILES, QCOLS, HORIZON, N_TRAIN_DAYS, MODEL_COLORS
from inventory_sim import simulate, quantile_at
from recover_demand import OPEN, rolling_median, recover

UNIT_COST = 0.5
CU, CO = 1 - UNIT_COST, UNIT_COST
TAU = CU / (CU + CO)
SHELF_LIVES = [1, 2, 3]
ORDER_LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)
PROB_MODELS = ["Empirical-28", "ETS", "LightGBM"]
VLAB = {"sales": "Recorded sales", "recovered": "Recovered demand"}
BACKTEST_FILES = [69, 76, 83]                       # forecasts_origin{N}.parquet
TRUTH_LABELS = {"recovered": "Recovered demand (proposed method)",
                "recorded": "Recorded sales (lower bound)",
                "uniform": "Recovered by uniform-hour projection",
                "rollmed": "Recovered by rolling median"}
SCENARIOS = {
    "Base case (zero lead time, no constraints)": dict(),
    "Lead time 1 day": dict(lead=1),
    "Lead time 2 days": dict(lead=2),
    "Case pack 25% of mean daily sales": dict(pack=0.25),
    "Case pack 50% of mean daily sales": dict(pack=0.5),
    "Shelf capacity 2.0 x mean daily sales": dict(cap=2.0),
    "Shelf capacity 1.5 x mean daily sales": dict(cap=1.5),
    "Combined: lead time 1 day, pack 25%, capacity 2.0x": dict(lead=1, pack=0.25, cap=2.0),
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_main():
    main = pd.read_parquet(DATA_PROCESSED / "panel_recovered.parquet")
    main = main.sort_values(KEYS + ["dt"]).reset_index(drop=True)
    T = int(main.groupby(KEYS).size().iloc[0])
    n_s = len(main) // T
    P = lambda c: main[c].to_numpy(dtype=np.float64).reshape(n_s, T)
    attrs = main[KEYS + ["city_id", "first_category_id"]].iloc[::T].reset_index(drop=True)
    sales = P("sale_amount")
    cens = P("censored").astype(bool)
    attrs["mean_sales_train"] = sales[:, :N_TRAIN_DAYS].mean(axis=1)
    attrs["stockout_share_train"] = cens[:, :N_TRAIN_DAYS].mean(axis=1)
    split = main["split"].to_numpy()[:T]
    return dict(truth=P("demand"), sales=sales, cens=cens, attrs=attrs, n_s=n_s, T=T,
                train_day=(split == "train"))


def alternative_truths(M0):
    """Demand recovered by the uniform-hour projection and by the rolling median,
    with the same fallbacks and training/evaluation separation as the main truth."""
    df, hs, hst, T = load_panel(None)
    n_s = len(df) // T
    keys = df[KEYS].iloc[::T].reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(M0["attrs"][KEYS]))
    if (idx < 0).any():
        raise ValueError("Series of panel_recovered.parquet not found in the raw data.")
    train = (df["split"] == "train").to_numpy()
    H = hs.sum(axis=1).astype(float)
    sale = df["sale_amount"].to_numpy(dtype=float)
    M = (hst == 1) & OPEN
    del hst
    cens = M.any(axis=1)
    X = (hs * ~M).sum(axis=1).astype(float)
    del hs
    gc.collect()
    ratio = np.where(H > 0, sale / np.maximum(H, 1e-12), 1.0)
    fb_train = rolling_median(np.where(~cens & train, sale, np.nan).reshape(n_s, T)).ravel()
    fb_all = rolling_median(np.where(~cens, sale, np.nan).reshape(n_s, T)).ravel()
    fb = np.where(train, fb_train, fb_all)
    share_in = 1 - M[:, OPEN].sum(axis=1) / OPEN.sum()
    est, _ = recover(X * ratio, sale, share_in, fb)
    uni = np.where(cens, est, sale).reshape(n_s, T)[idx]
    rm = np.where(cens, np.maximum(sale, np.where(np.isnan(fb), sale, fb)), sale)
    rm = rm.reshape(n_s, T)[idx]
    return {"uniform": uni, "rollmed": rm}


def load_weeks():
    """List of (origin_day, forecasts DataFrame); origin_day = last observed day (1-based)."""
    weeks = []
    for o in BACKTEST_FILES:
        p = DATA_PROCESSED / "backtest" / f"forecasts_origin{o}.parquet"
        if p.exists():
            weeks.append((o, p))
        else:
            print(f"Note: {p.name} not found; run src/backtest.py. Week skipped.")
    weeks.append((N_TRAIN_DAYS, DATA_PROCESSED / "forecasts_eval.parquet"))
    return weeks


def week_arrays(path, n_s):
    fc = pd.read_parquet(path, columns=["series", "t", "model", "version", *QCOLS])
    fc = fc.sort_values(["model", "version", "series", "t"])
    t0 = int(fc["t"].min())
    Q = {}
    for (m, v), g in fc.groupby(["model", "version"], sort=False):
        Q[(m, v)] = g[QCOLS].to_numpy().reshape(n_s, HORIZON, len(QCOLS))
    return Q, t0


def pinball_q(y, q, tau):
    u = y - q
    return np.maximum(tau * u, (tau - 1) * u)


# --------------------------------------------------------------------------- #
# Inventory simulation with lead time, case packs and capacity
# --------------------------------------------------------------------------- #
def _serve(B, d):
    """FIFO sale of demand d from buckets B (in place); returns units sold."""
    rem = d.copy()
    sold = np.zeros_like(d)
    for j in range(B.shape[1]):
        s = np.minimum(B[:, j], rem)
        B[:, j] -= s
        rem -= s
        sold += s
    return sold


def _age(B):
    waste = B[:, 0].copy()
    B[:, :-1] = B[:, 1:]
    B[:, -1] = 0.0
    return waste


def simulate_ops(D, S, L, Q50, lead=0, pack=None, cap=None, pack_size=None, cap_level=None):
    """Like inventory_sim.simulate, with an order lead time (days), case packs and a
    capacity on usable stock. With lead > 0 the order for day a is placed at the
    start of day a - lead; the stock expected on arrival is projected with the
    forecast median of the intervening days."""
    n, Hh = D.shape
    B = np.zeros((n, L))
    arr = np.zeros((n, Hh))
    tot = {k: np.zeros(n) for k in ("demand", "order", "sales", "lost", "waste")}

    def adjust(q, pos):
        if cap is not None:
            q = np.minimum(q, np.maximum(cap_level - pos, 0.0))
        if pack is not None:
            k = np.round(q / pack_size)
            if cap is not None:
                k = np.minimum(k, np.floor(np.maximum(cap_level - pos, 0.0) / pack_size))
            q = np.maximum(k, 0) * pack_size
        return q

    def place(a, state, t_from):
        """Order arriving at the start of day a, decided with `state` at day t_from."""
        P = state.copy()
        for d in range(t_from, a):
            if d > t_from:
                P[:, L - 1] += arr[:, d]
            _serve(P, Q50[:, d])
            _age(P)
        pos = P.sum(axis=1)
        arr[:, a] = adjust(np.maximum(S[:, a] - pos, 0.0), pos)

    if lead > 0:                                   # orders placed before the horizon
        for a in range(min(lead, Hh)):
            P = np.zeros((n, L))
            for d in range(a):
                P[:, L - 1] += arr[:, d]
                _serve(P, Q50[:, d])
                _age(P)
            pos = P.sum(axis=1)
            arr[:, a] = adjust(np.maximum(S[:, a] - pos, 0.0), pos)
    for t in range(Hh):
        if lead == 0:
            pos = B.sum(axis=1)
            q = adjust(np.maximum(S[:, t] - pos, 0.0), pos)
        else:
            q = arr[:, t]
        B[:, L - 1] += q
        tot["order"] += q
        if lead > 0 and t + lead < Hh:
            place(t + lead, B, t)
        sold = _serve(B, D[:, t])
        tot["demand"] += D[:, t]
        tot["sales"] += sold
        tot["lost"] += D[:, t] - sold
        tot["waste"] += _age(B)
    tot["waste"] += B.sum(axis=1)
    return tot


def cost_of(tot):
    return CU * tot["lost"] + CO * tot["waste"]


# --------------------------------------------------------------------------- #
# F1 calibration
# --------------------------------------------------------------------------- #
def calibration(Q, y_by_set, week):
    rows = []
    for (m, v), Qa in Q.items():
        if m not in PROB_MODELS:
            continue
        for set_name, (y, mask) in y_by_set.items():
            yy = y[mask]
            r0 = {"week_origin_day": week, "eval_set": set_name, "model": m,
                  "trained_on": VLAB[v], "rows": int(mask.sum())}
            for i, tau in enumerate(QUANTILES):
                q = Qa[:, :, i][mask]
                rows.append({**r0, "quantile": tau,
                             "share_below": float(np.mean((yy < q) + 0.5 * (yy == q))),
                             "share_below_or_equal": float(np.mean(yy <= q)),
                             "quantile_score": float(pinball_q(yy, q, tau).sum() / yy.sum())})
            lo, hi = Qa[:, :, 0][mask], Qa[:, :, 4][mask]
            lo40, hi40 = Qa[:, :, 1][mask], Qa[:, :, 3][mask]
            rows.append({**r0, "quantile": "interval",
                         "coverage_80": float(np.mean((yy >= lo) & (yy <= hi))),
                         "coverage_40": float(np.mean((yy >= lo40) & (yy <= hi40)))})
    return rows


def calibration_summary(cal):
    q = cal[cal["quantile"] != "interval"].copy()
    q["abs_dev"] = (q["share_below"] - q["quantile"].astype(float)).abs()
    keys = ["eval_set", "model", "trained_on"]
    ace = q.groupby(keys + ["week_origin_day"])["abs_dev"].mean().groupby(level=[0, 1, 2]).mean()
    iv = cal[cal["quantile"] == "interval"].groupby(keys)[["coverage_40", "coverage_80"]].mean()
    per_q = q.groupby(keys + ["quantile"])["share_below"].mean().unstack("quantile")
    per_q.columns = [f"share_below_q{int(float(c) * 100)}" for c in per_q.columns]
    out = pd.concat([per_q, iv], axis=1)
    out["avg_calibration_error"] = ace
    return out.reset_index()


def fig_calibration(cal):
    q = cal[(cal["quantile"] != "interval") & (cal["model"] == "LightGBM")].copy()
    q["quantile"] = q["quantile"].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, s in zip(axes, ["A", "B"]):
        ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls=":", label="Perfect calibration")
        for v, ls, mk in [("Recorded sales", "--", "s"), ("Recovered demand", "-", "o")]:
            d = q[(q["eval_set"] == s) & (q["trained_on"] == v)]
            mean = d.groupby("quantile")["share_below"].mean()
            lo = d.groupby("quantile")["share_below"].min()
            hi = d.groupby("quantile")["share_below"].max()
            ax.fill_between(mean.index, lo, hi, color=MODEL_COLORS["LightGBM"], alpha=0.12,
                            lw=0)
            ax.plot(mean.index, mean.values, ls=ls, marker=mk, ms=5,
                    color=MODEL_COLORS["LightGBM"], label=f"LightGBM trained on {v.lower()}")
        ax.set(xlabel="Nominal quantile level", xlim=(0, 1), ylim=(0, 1),
               title="(a) Set A: all days, truth = recovered demand" if s == "A"
               else "(b) Set B: stockout-free days, truth = sales")
        ax.set_xticks(QUANTILES)
    axes[0].set_ylabel("Share of observations below the forecast quantile")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "R2_calibration.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main loop over test weeks
# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()
    set_plot_style()
    pd.set_option("display.width", 240)
    t_start = time.time()

    M0 = load_main()
    n_s = M0["n_s"]
    attrs = M0["attrs"]
    print(f"Panel: {n_s:,} series")
    print("Computing alternative recovered demand (uniform-hour, rolling median) ...", flush=True)
    alt = alternative_truths(M0)
    gc.collect()

    msales = attrs["mean_sales_train"].to_numpy()
    vol_q = pd.qcut(attrs["mean_sales_train"].rank(method="first"), 5,
                    labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]).to_numpy()
    so_q = pd.qcut(attrs["stockout_share_train"].rank(method="first"), 5,
                   labels=["Q1 (fewest)", "Q2", "Q3", "Q4", "Q5 (most)"]).to_numpy()
    pack_size = np.maximum(msales, 1e-6)
    groups = {"volume_quintile": vol_q, "stockout_quintile": so_q,
              "city": attrs["city_id"].to_numpy(),
              "first_category": attrs["first_category_id"].to_numpy()}

    cal_rows, grp_rows, ind_rows, ops_rows = [], [], [], []
    level_costs = {}          # (week, truth, L, model, version) -> cost per level
    for week, path in load_weeks():
        t_w = time.time()
        Q, t0 = week_arrays(path, n_s)
        sl = slice(t0, t0 + HORIZON)
        D = {"recovered": M0["truth"][:, sl], "recorded": M0["sales"][:, sl],
             "uniform": alt["uniform"][:, sl], "rollmed": alt["rollmed"][:, sl]}
        C = M0["cens"][:, sl]
        print(f"\nTest week after day {week} ({len(Q)} forecast sets) ...", flush=True)

        # ---- F1 calibration ------------------------------------------------
        cal_rows += calibration(Q, {"A": (D["recovered"], np.ones_like(C)),
                                    "B": (D["recorded"], ~C)}, week)

        # ---- F2/F5 groups: LightGBM recovered vs recorded --------------------
        qa, qb = Q[("LightGBM", "recovered")], Q[("LightGBM", "sales")]
        for set_name, y, mask in [("A", D["recovered"], np.ones_like(C)),
                                  ("B", D["recorded"], ~C)]:
            la = sum(pinball_q(y, qa[:, :, i], t) for i, t in enumerate(QUANTILES)) / len(QUANTILES)
            lb = sum(pinball_q(y, qb[:, :, i], t) for i, t in enumerate(QUANTILES)) / len(QUANTILES)
            la, lb = np.where(mask, la, 0), np.where(mask, lb, 0)
            ys = np.where(mask, y, 0).sum(axis=1)
            nd = mask.sum(axis=1)
            for gname, g in groups.items():
                for lev in pd.unique(g):
                    s = (g == lev) & (nd > 0)
                    if s.sum() < 2 or ys[s].sum() <= 0:
                        continue
                    pa = la[s].sum(axis=1) / nd[s]
                    pb = lb[s].sum(axis=1) / nd[s]
                    diff = pa - pb
                    p = wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan
                    grp_rows.append({"week_origin_day": week, "grouping": gname,
                                     "group": str(lev), "metric": f"scaled pinball, set {set_name}",
                                     "series": int(s.sum()),
                                     "demand_share": float(ys[s].sum() / ys.sum()),
                                     "value_recorded": float(lb[s].sum() / ys[s].sum()),
                                     "value_recovered": float(la[s].sum() / ys[s].sum()),
                                     "share_series_improved": float((diff < 0).mean()),
                                     "wilcoxon_p": p})
        for truth in ["recovered", "recorded"]:
            Dm = D[truth]
            ca = cost_of(simulate(Dm, quantile_at(qa, TAU), 1))
            cb = cost_of(simulate(Dm, quantile_at(qb, TAU), 1))
            dsum = Dm.sum(axis=1)
            for gname, g in groups.items():
                for lev in pd.unique(g):
                    s = g == lev
                    if s.sum() < 2 or dsum[s].sum() <= 0:
                        continue
                    diff = ca[s] - cb[s]
                    grp_rows.append({"week_origin_day": week, "grouping": gname,
                                     "group": str(lev),
                                     "metric": f"cost (L=1, critical ratio), truth {truth}",
                                     "series": int(s.sum()),
                                     "demand_share": float(dsum[s].sum() / dsum.sum()),
                                     "value_recorded": float(cb[s].sum() / dsum[s].sum()),
                                     "value_recovered": float(ca[s].sum() / dsum[s].sum()),
                                     "share_series_improved": float((diff < 0).mean()),
                                     "wilcoxon_p": wilcoxon(diff).pvalue
                                     if np.any(diff != 0) else np.nan})

        # ---- F3 independence ------------------------------------------------
        y, mask = D["recorded"], ~C
        for (m, v), Qa in Q.items():
            for lev in [TAU, *ORDER_LEVELS]:
                Sq = quantile_at(Qa, lev)
                c = (CU * np.maximum(y - Sq, 0) + CO * np.maximum(Sq - y, 0))[mask].sum()
                level_costs[(week, "clean", 1, m, v, lev)] = c / y[mask].sum()
            for truth in ["recovered", "recorded", "uniform", "rollmed"]:
                Dm = D[truth]
                for L in SHELF_LIVES:
                    for lev in ([TAU, *ORDER_LEVELS] if truth in ("recovered", "recorded")
                                else [TAU]):
                        tot = simulate(Dm, quantile_at(Qa, lev), L)
                        level_costs[(week, truth, L, m, v, lev)] = cost_of(tot).sum() / Dm.sum()

        # ---- F4 operational constraints (LightGBM) ---------------------------
        for v in ["sales", "recovered"]:
            Qa = Q[("LightGBM", v)]
            q50 = Qa[:, :, 2]
            for truth in ["recovered", "recorded"]:
                Dm = D[truth]
                for L in SHELF_LIVES:
                    for scen, kw in SCENARIOS.items():
                        costs, fills, wastes = [], [], []
                        for lev in [TAU, *ORDER_LEVELS]:
                            tot = simulate_ops(Dm, quantile_at(Qa, lev), L, q50,
                                               pack_size=pack_size * kw.get("pack", 1),
                                               cap_level=msales * kw.get("cap", 1), **kw)
                            costs.append(cost_of(tot).sum() / Dm.sum())
                            fills.append(tot["sales"].sum() / Dm.sum())
                            wastes.append(tot["waste"].sum() / max(tot["order"].sum(), 1e-12))
                        k = 1 + int(np.argmin(costs[1:]))
                        ops_rows.append({"week_origin_day": week, "scenario": scen,
                                         "truth": TRUTH_LABELS[truth], "shelf_life_days": L,
                                         "trained_on": VLAB[v],
                                         "cost_at_critical_ratio": costs[0],
                                         "fill_rate_at_critical_ratio": fills[0],
                                         "waste_at_critical_ratio": wastes[0],
                                         "best_order_level": ORDER_LEVELS[k - 1],
                                         "cost_at_best_level": costs[k]})
        del Q
        gc.collect()
        print(f"  done in {time.time() - t_w:.0f} s", flush=True)

    weeks = sorted({k[0] for k in level_costs})

    # ---------------- F1 output -------------------------------------------
    cal = pd.DataFrame(cal_rows)
    cal.round(4).to_csv(TABLES / "R5_calibration_by_quantile.csv", index=False)
    cs = calibration_summary(cal)
    cs.round(4).to_csv(TABLES / "R6_calibration_summary.csv", index=False)
    fig_calibration(cal)
    print("\nF1 calibration (mean over test weeks):")
    print(cs.round(3).to_string(index=False))

    # ---------------- F2/F5 output ----------------------------------------
    grp = pd.DataFrame(grp_rows)
    grp["change_pct"] = 100 * (grp["value_recovered"] / grp["value_recorded"] - 1)
    agg = grp.groupby(["grouping", "group", "metric"]).agg(
        series=("series", "first"), demand_share=("demand_share", "mean"),
        mean_value_recorded=("value_recorded", "mean"),
        mean_value_recovered=("value_recovered", "mean"),
        mean_change_pct=("change_pct", "mean"),
        weeks_improved=("change_pct", lambda s: int((s < 0).sum())),
        weeks=("change_pct", "size"),
        mean_share_series_improved=("share_series_improved", "mean"),
        max_wilcoxon_p=("wilcoxon_p", "max")).reset_index()
    vol = agg[agg["grouping"].isin(["volume_quintile", "stockout_quintile"])]
    vol.round(4).to_csv(TABLES / "R7_results_by_volume.csv", index=False)
    het = agg[agg["grouping"].isin(["city", "first_category"])]
    het.round(4).to_csv(TABLES / "R10_heterogeneity.csv", index=False)
    grp.round(4).to_csv(TABLES / "R7b_results_by_group_per_week.csv", index=False)
    fig_volume(vol)
    print("\nF2 LightGBM by volume and stockout quintile (mean over weeks):")
    print(vol[["grouping", "group", "metric", "demand_share", "mean_change_pct",
               "weeks_improved", "mean_share_series_improved"]].round(3).to_string(index=False))
    h = het.groupby(["grouping", "metric"]).agg(
        groups=("group", "size"), min_change=("mean_change_pct", "min"),
        max_change=("mean_change_pct", "max"),
        groups_improved=("mean_change_pct", lambda s: int((s < 0).sum())))
    print("\nF5 heterogeneity across cities and categories:")
    print(h.round(2).to_string())

    # ---------------- F3 output -------------------------------------------
    ind = []
    models = sorted({(k[3], k[4]) for k in level_costs})
    for (m, v) in models:
        for week in weeks:
            for truth, Ls in [("clean", [1]), ("recovered", SHELF_LIVES),
                              ("recorded", SHELF_LIVES), ("uniform", SHELF_LIVES),
                              ("rollmed", SHELF_LIVES)]:
                for L in Ls:
                    r = {"week_origin_day": week, "model": m, "trained_on": VLAB[v],
                         "truth": "Stockout-free days only, truth = recorded sales"
                         if truth == "clean" else TRUTH_LABELS[truth],
                         "shelf_life_days": L,
                         "cost_at_critical_ratio": level_costs[(week, truth, L, m, v, TAU)]}
                    if truth in ("clean", "recovered", "recorded") and m != "Seasonal naive":
                        lc = np.array([level_costs[(week, truth, L, m, v, l)]
                                       for l in ORDER_LEVELS])
                        r["cost_best_level_ex_post"] = float(lc.min())
                        prev = [w for w in weeks if w < week]
                        if prev:
                            pc = np.array([level_costs[(prev[-1], truth, L, m, v, l)]
                                           for l in ORDER_LEVELS])
                            k = int(np.argmin(pc))
                            r["order_level_from_previous_week"] = ORDER_LEVELS[k]
                            r["cost_level_from_previous_week"] = float(lc[k])
                    ind.append(r)
    ind = pd.DataFrame(ind)
    ind.round(4).to_csv(TABLES / "R8_independent_evaluation.csv", index=False)
    lg = ind[ind["model"] == "LightGBM"]
    piv = lg.pivot_table(index=["truth", "shelf_life_days"], columns="trained_on",
                         values=["cost_at_critical_ratio", "cost_best_level_ex_post",
                                 "cost_level_from_previous_week"], aggfunc="mean")
    print("\nF3 LightGBM cost, mean over weeks (out-of-sample level: weeks 2-4 only):")
    print(piv.round(4).to_string())

    # ---------------- F4 output -------------------------------------------
    ops = pd.DataFrame(ops_rows)
    ops.round(4).to_csv(TABLES / "R9_operational_constraints.csv", index=False)
    p = ops.pivot_table(index=["scenario", "truth", "shelf_life_days"], columns="trained_on",
                        values=["cost_at_critical_ratio", "cost_at_best_level"], aggfunc="mean")
    for c in ["cost_at_critical_ratio", "cost_at_best_level"]:
        p[(c, "change_pct")] = 100 * (p[(c, "Recovered demand")] / p[(c, "Recorded sales")] - 1)
    print("\nF4 LightGBM under operational constraints, mean over weeks (change, %):")
    print(p.xs("change_pct", axis=1, level=1).round(2).to_string())
    print(f"\nTables -> {TABLES}\nFigures -> {FIGURES}")
    print(f"Total run time: {(time.time() - t_start) / 60:.1f} min")


def fig_volume(vol):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    labels = ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]
    x = np.arange(5)
    d = vol[vol["grouping"] == "volume_quintile"].set_index(["metric", "group"])
    for ax, metrics, title in [
        (axes[0], [("scaled pinball, set A", "Set A (truth: recovered demand)", "-", "o"),
                   ("scaled pinball, set B", "Set B (stockout-free days)", "--", "s")],
         "(a) Scaled pinball loss"),
        (axes[1], [("cost (L=1, critical ratio), truth recovered", "Demand = recovered demand",
                    "-", "o"),
                   ("cost (L=1, critical ratio), truth recorded", "Demand = recorded sales",
                    "--", "s")],
         "(b) Replenishment cost, shelf life 1 day")]:
        for met, lab, ls, mk in metrics:
            vals = [d.loc[(met, g), "mean_change_pct"] if (met, g) in d.index else np.nan
                    for g in labels]
            ax.plot(x, vals, ls=ls, marker=mk, color=MODEL_COLORS["LightGBM"], label=lab)
        ax.axhline(0, color=INK_2, lw=1)
        ax.set_xticks(x, labels)
        ax.set(xlabel="Quintile of mean daily sales (training period)",
               ylabel="Change from training on recovered demand (%)", title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "R3_volume.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
