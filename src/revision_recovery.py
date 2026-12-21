"""Additional validation of demand recovery (revision analyses).

Uses exactly the same held-out validation days, imposed stockout patterns and
estimation days as src/recover_demand.py and src/recovery_robustness.py (same
seed and draw order), so all numbers are comparable with Tables T5, T15, T16.

R1  Recovery error by condition: weekday/weekend, promotion, holiday, discount,
    early/late part of the training period and demand intensity (true demand
    relative to the series' typical stockout-free demand).
R2  Conditional intraday profiles: profiles estimated separately for weekdays
    and weekends, and for promotion and non-promotion days (each shrunk
    towards the series' overall profile), compared with the single profile.
R3  Stability of intraday profiles: distance between profiles estimated on
    different subsets of days (early vs late period, weekday vs weekend,
    promotion vs no promotion), compared with the distance between two random
    halves of the same days (the sampling-noise baseline). Also: recovery of
    late-period validation days with profiles estimated on early days only.
R4  Endogenous stockouts: instead of copying stockout patterns from other days,
    each validation day is given a stock level (a multiple of the series'
    typical demand) and the item sells out in the hour in which cumulative
    sales exceed that stock. High-demand days therefore sell out earlier, as in
    reality. All recovery methods are re-evaluated on these censored days.

Usage
    python src/revision_recovery.py
    python src/revision_recovery.py --sample-series 5000   # quick check

Outputs
    results/tables/R1_recovery_by_condition.csv
    results/tables/R2_conditional_profiles.csv
    results/tables/R3_profile_stability.csv
    results/tables/R4_endogenous_censoring.csv
    results/figures/R1_recovery_robustness.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES, TABLES, SEED, INK_2, set_plot_style, set_seed
from recover_demand import (OPEN, K_SHRINK, TAU, build_profiles, rolling_median, recover,
                            wape, bias, _group_sum, _normalise)
from recovery_robustness import setup, weekday_mean, LABELS

N_OPEN = int(OPEN.sum())
MAIN = ["observed", "rolling_median", "weekday_mean", "uniform", "shrunk"]
STOCK_MULTIPLIERS = [0.6, 0.8, 1.0, 1.2]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def series_profiles(hs, sidx, use, n_s):
    """Raw series profiles and their number of days, from the rows in `use`."""
    S = _group_sum(sidx[use], hs[use].astype(float), n_s)
    n = np.bincount(sidx[use], minlength=n_s).astype(float)
    return _normalise(S), n


def all_estimates(S, M, X, vi, P=None, fb=None, wkm=None):
    """Estimates of every method for validation rows vi with stockout mask M."""
    if fb is None:
        fb = rolling_median(np.where(S["est_days"], S["H"], np.nan)
                            .reshape(S["n_s"], S["T"])).ravel()[vi]
    if P is None:
        P = build_profiles(S["hs"], S["sidx"], S["s2c"], S["est_days"] & (S["H"] > 0),
                           S["n_s"], S["n_c"])
    out = {"observed": X,
           "rolling_median": np.maximum(X, np.where(np.isnan(fb), X, fb)),
           "weekday_mean": np.maximum(X, np.nan_to_num(wkm, nan=0.0))}
    uniform_share = 1 - M[:, OPEN].sum(axis=1) / N_OPEN
    out["uniform"], _ = recover(X, X, uniform_share, fb)
    for name, prof in P.items():
        share_in = 1 - (prof[S["sidx"][vi]] * M).sum(axis=1)
        out[name], _ = recover(X, X, share_in, fb)
    return out


def conditional_profile(S, P_overall, flag, k=K_SHRINK):
    """Profile per series and condition (flag True/False), shrunk to P_overall."""
    use = S["est_days"] & (S["H"] > 0)
    prof = {}
    for val in (False, True):
        p, n = series_profiles(S["hs"], S["sidx"], use & (flag == val), S["n_s"])
        w = (n / (n + k))[:, None]
        prof[val] = w * np.nan_to_num(p) + (1 - w) * P_overall
    return prof


# --------------------------------------------------------------------------- #
# R1 + R2: error by condition, conditional profiles
# --------------------------------------------------------------------------- #
def by_condition(S):
    df, vi, M, X, true = S["df"], S["vi"], S["M"], S["X"], S["true"]
    P = build_profiles(S["hs"], S["sidx"], S["s2c"], S["est_days"] & (S["H"] > 0),
                       S["n_s"], S["n_c"])
    fb = rolling_median(np.where(S["est_days"], S["H"], np.nan)
                        .reshape(S["n_s"], S["T"])).ravel()
    est = all_estimates(S, M, X, vi, P, fb[vi], weekday_mean(S))

    # Conditional profiles (R2)
    weekend = S["dow"] >= 5
    promo = df["activity_flag"].to_numpy() == 1
    for name, flag in [("shrunk_weekday_weekend", weekend), ("shrunk_promotion", promo)]:
        prof = conditional_profile(S, P["shrunk"], flag)
        Pv = np.where(flag[vi][:, None], prof[True][S["sidx"][vi]], prof[False][S["sidx"][vi]])
        share_in = 1 - (Pv * M).sum(axis=1)
        est[name], _ = recover(X, X, share_in, fb[vi])

    # Conditions of the validation days
    day = np.tile(np.arange(S["T"]), S["n_s"])
    typical = fb[vi]
    ratio = np.divide(true, typical, out=np.full(len(true), np.nan), where=typical > 0)
    intensity = pd.qcut(pd.Series(ratio).rank(method="first"), 4,
                        labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    disc = df["discount"].to_numpy()[vi]
    conds = {
        "All validation days": np.ones(len(vi), bool),
        "Weekday (Mon-Fri)": ~weekend[vi], "Weekend (Sat-Sun)": weekend[vi],
        "No promotion": ~promo[vi], "Promotion day": promo[vi],
        "No holiday": df["holiday_flag"].to_numpy()[vi] == 0,
        "Holiday": df["holiday_flag"].to_numpy()[vi] == 1,
        "No discount": disc >= 0.999, "Discount < 1.0": disc < 0.999,
        "Deep discount (< 0.7)": disc < 0.7,
        "Days 1-45 (28 Mar-11 May)": day[vi] < 45, "Days 46-90 (12 May-25 Jun)": day[vi] >= 45,
    }
    for lab in intensity.cat.categories:
        conds[f"Demand intensity {lab}"] = np.asarray(intensity == lab)

    rows = []
    for cname, mask in conds.items():
        if mask.sum() == 0:
            continue
        r = {"condition": cname, "days": int(mask.sum()),
             "mean_stockout_hours": float(M[mask].sum(axis=1).mean()),
             "true_vs_typical_demand": float(np.nanmean(ratio[mask]))}
        for m in MAIN + ["shrunk_weekday_weekend", "shrunk_promotion"]:
            r[f"WAPE_{m}"] = wape(est[m][mask], true[mask])
            r[f"bias_{m}"] = bias(est[m][mask], true[mask])
        rows.append(r)
    r1 = pd.DataFrame(rows)

    labels = {**LABELS, "shrunk_weekday_weekend": "Shrunk profile, separate weekday/weekend",
              "shrunk_promotion": "Shrunk profile, separate promotion/no promotion"}
    r2 = []
    for m in ["shrunk", "shrunk_weekday_weekend", "shrunk_promotion"]:
        for cname in ["All validation days", "Weekday (Mon-Fri)", "Weekend (Sat-Sun)",
                      "No promotion", "Promotion day"]:
            mask = conds[cname]
            r2.append({"method": labels[m], "condition": cname, "days": int(mask.sum()),
                       "WAPE": wape(est[m][mask], true[mask]),
                       "bias": bias(est[m][mask], true[mask])})
    return r1, pd.DataFrame(r2), P, fb


# --------------------------------------------------------------------------- #
# R3: stability of the intraday profile
# --------------------------------------------------------------------------- #
def profile_stability(S, P, fb, rng, min_days=10):
    hs, sidx, n_s, T = S["hs"], S["sidx"], S["n_s"], S["T"]
    use = S["est_days"] & (S["H"] > 0)
    day = np.tile(np.arange(T), n_s)
    weekend = S["dow"] >= 5
    promo = S["df"]["activity_flag"].to_numpy() == 1
    splits = {"Early (days 1-45) vs late (days 46-90)": day < 45,
              "Weekday vs weekend": weekend,
              "No promotion vs promotion": promo}
    rows = []
    for name, flag in splits.items():
        pa, na = series_profiles(hs, sidx, use & ~flag, n_s)
        pb, nb = series_profiles(hs, sidx, use & flag, n_s)
        ok = (na >= min_days) & (nb >= min_days)
        # noise baseline: random split of the same days, same group sizes per series
        frac = np.where(ok, nb / np.maximum(na + nb, 1), 0.5)[sidx]
        rnd = rng.random(len(sidx)) < frac
        sel = use & ok[sidx]
        ra, _ = series_profiles(hs, sidx, sel & ~rnd, n_s)
        rb, _ = series_profiles(hs, sidx, sel & rnd, n_s)
        tv = 0.5 * np.abs(pa - pb).sum(axis=1)[ok]
        tv0 = 0.5 * np.abs(ra - rb).sum(axis=1)[ok]
        good = ~np.isnan(tv) & ~np.isnan(tv0)
        if not good.any():
            rows.append({"comparison": name, "series": 0})
            continue
        rows.append({"comparison": name, "series": int(good.sum()),
                     "median_TV_distance": float(np.median(tv[good])),
                     "median_TV_random_split": float(np.median(tv0[good])),
                     "mean_TV_distance": float(np.mean(tv[good])),
                     "mean_TV_random_split": float(np.mean(tv0[good])),
                     "share_series_distance_below_random": float((tv[good] <= tv0[good]).mean())})
    stab = pd.DataFrame(rows)

    # Out-of-period recovery: late validation days, profiles from early days only
    vi, M, X, true = S["vi"], S["M"], S["X"], S["true"]
    late = day[vi] >= 45
    early_use = use & (day < 45)
    P_early = build_profiles(hs, sidx, S["s2c"], early_use, n_s, S["n_c"])["shrunk"]
    rows = []
    for lab, prof in [("Profile from all estimation days (days 1-90)", P["shrunk"]),
                      ("Profile from early days only (days 1-45)", P_early)]:
        share_in = 1 - (prof[sidx[vi[late]]] * M[late]).sum(axis=1)
        e, _ = recover(X[late], X[late], share_in, fb[vi[late]])
        rows.append({"comparison": f"Recovery of late validation days: {lab}",
                     "series": int(len(np.unique(sidx[vi[late]]))),
                     "WAPE": wape(e, true[late]), "bias": bias(e, true[late]),
                     "days": int(late.sum())})
    return pd.concat([stab, pd.DataFrame(rows)], ignore_index=True)


# --------------------------------------------------------------------------- #
# R4: endogenous stockouts (sell-out when cumulative sales exceed stock)
# --------------------------------------------------------------------------- #
def endogenous(S, P, fb, rng):
    vi, true = S["vi"], S["true"]
    y = S["hs"][vi].astype(float)
    typical = fb[vi]
    # series mean of estimation days where the rolling median is missing
    use = S["est_days"]
    smean = (np.bincount(S["sidx"][use], weights=S["H"][use], minlength=S["n_s"]) /
             np.maximum(np.bincount(S["sidx"][use], minlength=S["n_s"]), 1))
    typical = np.where(np.isnan(typical) | (typical <= 0), smean[S["sidx"][vi]], typical)
    wkm = weekday_mean(S)
    cum = np.cumsum(y, axis=1)
    settings = [(f"{m:.1f}", np.full(len(vi), m)) for m in STOCK_MULTIPLIERS]
    settings.append(("random 0.6-1.4", rng.uniform(0.6, 1.4, len(vi))))
    rows = []
    for lab, mult in settings:
        stock = mult * typical
        over = cum > stock[:, None] + 1e-9
        sold_out = over.any(axis=1)
        h0 = np.where(sold_out, over.argmax(axis=1), 24)
        hours = np.arange(24)[None, :]
        Mfull = hours >= h0[:, None]                    # out of stock from h0 on
        M = Mfull & OPEN[None, :]                       # flags only count in opening hours
        cens = M.any(axis=1)
        # recorded sales: everything before h0, plus the part of hour h0 until sell-out
        yrec = np.where(hours < h0[:, None], y, 0.0)
        idx = np.flatnonzero(sold_out)
        before = np.where(h0[idx] > 0, cum[idx, np.maximum(h0[idx] - 1, 0)], 0.0)
        yrec[idx, h0[idx]] = np.maximum(stock[idx] - before, 0.0)
        sales = yrec.sum(axis=1)
        X = (yrec * ~M).sum(axis=1)
        c = np.flatnonzero(cens)
        est = all_estimates(S, M[c], X[c], vi[c], P, fb[vi[c]], wkm[c])
        # recorded sales are a lower bound: replace observed X by full recorded sales
        for k in est:
            est[k] = np.maximum(est[k], sales[c])
        est["observed"] = sales[c]
        t = true[c]
        r = {"stock_multiplier": lab, "censored_days": int(len(c)),
             "censored_share": float(cens.mean()),
             "mean_stockout_hours": float(M[c].sum(axis=1).mean()),
             "true_vs_typical_demand_uncensored": float(np.mean(true[~cens] / typical[~cens]))
             if (~cens).any() else np.nan}
        for m in MAIN + ["global", "category", "series"]:
            r[f"WAPE_{m}"] = wape(est[m], t)
            r[f"bias_{m}"] = bias(est[m], t)
        rows.append(r)
        print(f"  stock x{lab}: censored {r['censored_share']:.1%}, WAPE observed "
              f"{r['WAPE_observed']:.3f}, shrunk {r['WAPE_shrunk']:.3f}, "
              f"rolling median {r['WAPE_rolling_median']:.3f}", flush=True)
    return pd.DataFrame(rows)


def fig_robustness(r1, r4):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = {"observed": "#8a8984", "rolling_median": "#e87ba4", "uniform": "#eda100",
            "shrunk": "#2a78d6"}
    names = {"observed": "Observed sales (no recovery)", "rolling_median": "Rolling median",
             "uniform": "Uniform-hour projection", "shrunk": "Shrunk profile (proposed)"}
    conds = ["All validation days", "Weekday (Mon-Fri)", "Weekend (Sat-Sun)", "Promotion day",
             "Holiday", "Deep discount (< 0.7)", "Days 1-45 (28 Mar-11 May)",
             "Days 46-90 (12 May-25 Jun)", "Demand intensity Q4 (highest)"]
    d = r1.set_index("condition").reindex([c for c in conds if c in set(r1["condition"])])
    y = np.arange(len(d))
    w = 0.2
    for i, m in enumerate(cols):
        axes[0].barh(y + (i - 1.5) * w, d[f"WAPE_{m}"], height=w, color=cols[m], label=names[m])
    axes[0].set_yticks(y, [c.replace(" (28 Mar-11 May)", "").replace(" (12 May-25 Jun)", "")
                           for c in d.index], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="WAPE", title="(a) By condition, real stockout patterns")
    axes[0].grid(axis="x", color="#e4e3df")
    axes[0].grid(axis="y", visible=False)

    x = np.arange(len(r4))
    for i, m in enumerate(cols):
        axes[1].bar(x + (i - 1.5) * w, r4[f"WAPE_{m}"], width=w, color=cols[m])
    axes[1].set_xticks(x, [f"x{s}" if s[0].isdigit() else s for s in r4["stock_multiplier"]])
    axes[1].set(xlabel="Stock level (multiple of typical daily demand)", ylabel="WAPE",
                title="(b) Endogenous stockouts (sell-out)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "R1_recovery_robustness.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-series", type=int, default=None)
    args = ap.parse_args()
    set_seed()
    set_plot_style()
    pd.set_option("display.width", 220)

    S = setup(args.sample_series)                # identical validation days to T5/T15
    print(f"Validation days: {len(S['vi']):,}")
    rng = np.random.default_rng(SEED + 1)         # separate stream: does not alter S

    print("\nR1/R2: recovery error by condition and conditional profiles ...")
    r1, r2, P, fb = by_condition(S)
    r1.round(4).to_csv(TABLES / "R1_recovery_by_condition.csv", index=False)
    r2.round(4).to_csv(TABLES / "R2_conditional_profiles.csv", index=False)
    print(r1[["condition", "days", "WAPE_observed", "WAPE_rolling_median", "WAPE_uniform",
              "WAPE_shrunk", "bias_shrunk"]].round(3).to_string(index=False))
    print(r2.round(4).to_string(index=False))

    print("\nR3: stability of intraday profiles ...")
    r3 = profile_stability(S, P, fb, rng)
    r3.round(4).to_csv(TABLES / "R3_profile_stability.csv", index=False)
    print(r3.round(4).to_string(index=False))

    print("\nR4: endogenous stockouts ...")
    r4 = endogenous(S, P, fb, rng)
    r4.round(4).to_csv(TABLES / "R4_endogenous_censoring.csv", index=False)
    print(r4[["stock_multiplier", "censored_share", "WAPE_observed", "WAPE_rolling_median",
              "WAPE_uniform", "WAPE_shrunk", "bias_shrunk"]].round(3).to_string(index=False))

    fig_robustness(r1, r4)
    print(f"\nTables -> {TABLES}\nFigures -> {FIGURES}")


if __name__ == "__main__":
    main()
