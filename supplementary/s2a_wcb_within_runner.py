"""Supplementary analysis 2a: wild cluster bootstrap (WCR) for the within-runner (runner x city FE) slopes.

Replicates table4b rows first (estimate and paper SE), then reports restricted wild cluster
bootstrap p-values and test-inversion 95% CIs with Rademacher and Webb weights (B = 9,999;
Rademacher enumerated exactly when G <= 13).

Also (step 3, continuous outcome / threshold choice): within-runner slopes for LRPD at
thresholds 10-50% and for the continuous late-race pace drop, all with WCR inference.

Output: outputs/supplementary/r1_t1_wcb_within_runner.csv, r1_t2_threshold_sweep.csv
usage: python -I supplementary/s2a_wcb_within_runner.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import stats

from r1_common import (HIGH_TAIL_CITIES, LOW_FALSE_LINK_CITIES, TAB, ClusterOLS, demean, draw_weights, ensure_out,
                       load_same_city, refilter)

B = 9999
SEED = 20261206
out = ensure_out()
t0 = time.time()
sc = load_same_city()
print(f"same-city cohort: {sc['rc'].nunique():,} runner x city groups, {len(sc):,} rows, "
      f"{sc['runner_hash'].nunique():,} unique runners, {sc['city_s'].nunique()} cities ({time.time()-t0:.0f}s)")

# check the LRPD25 flag against last12_ratio so the threshold sweep uses the same construct
l12 = sc["last12_ratio"].to_numpy(dtype=np.float64)
flag_from_ratio = (l12 > 1.25).astype(np.int8)
mism = int(np.sum(flag_from_ratio != sc["collapse_25pct"].to_numpy()))
print(f"collapse_25pct vs last12_ratio>1.25 mismatches: {mism}; last12_ratio NaN: {int(np.isnan(l12).sum())}")


def fit(d, y, xs, label, paper=None, B=B):
    X = demean(d, "rc", xs)
    yv = demean(d, "rc", [y])[:, 0]
    cl = pd.factorize(d["city_s"])[0]
    m = ClusterOLS(yv, X, cl, xs)
    N, G_abs, K = len(d), d["rc"].nunique(), len(xs)
    dof_mult = np.sqrt((N - 1.0) / max(N - G_abs - K, 1.0))
    b = m.beta[0]
    se_paper = m.se(0) * dof_mult
    tcrit = stats.t.ppf(0.975, m.G - 1)
    row = {
        "model": label, "outcome": y, "term": xs[0], "n_rows": N, "n_groups": G_abs, "n_cities": m.G,
        "estimate": b, "se_paper": se_paper, "ci_paper_low": b - tcrit * se_paper, "ci_paper_high": b + tcrit * se_paper,
        "p_paper_t": 2 * stats.t.sf(abs(b / se_paper), m.G - 1),
        "se_cr1_no_absorbed_dof": m.se(0),
    }
    if paper is not None:
        row["paper_estimate"], row["paper_se"] = paper
    for kind in ("rademacher", "webb"):
        V, exact = draw_weights(kind, B, m.G, SEED)
        p, t_obs, _ = m.wcr(0, 0.0, V)
        lo, hi = m.wcr_ci(0, V)
        row[f"wcr_{kind}_p"] = p
        row[f"wcr_{kind}_ci_low"] = lo
        row[f"wcr_{kind}_ci_high"] = hi
        row[f"wcr_{kind}_draws"] = f"{len(V)}{' (exact enumeration)' if exact else ''}"
    print(f"  {label:62s} b={b:+.4f} se={se_paper:.4f} [paper {paper}]  WCR-R p={row['wcr_rademacher_p']:.4f} "
          f"CI {row['wcr_rademacher_ci_low']:+.3f},{row['wcr_rademacher_ci_high']:+.3f} | WCR-W p={row['wcr_webb_p']:.4f} "
          f"CI {row['wcr_webb_ci_low']:+.3f},{row['wcr_webb_ci_high']:+.3f}  ({time.time()-t0:.0f}s)")
    return row


tb = pd.read_csv(TAB + "/table4b_within_runner_fe.csv")


def paper(model_sub, outcome, term):
    r = tb[tb["model"].str.contains(model_sub, regex=False) & (tb["outcome"] == outcome) & (tb["term"] == term)]
    return (float(r["estimate"].iloc[0]), float(r["se_city_cluster"].iloc[0])) if len(r) else None


rows = []
rows.append(fit(sc, "lrpd25_pct", ["w_mean", "age_f"], "Main: runner x city FE, LRPD25 (pp/degC)",
                paper("Runner x City FE Linear (Same Course)", "lrpd25_pct", "w_mean")))
rows.append(fit(sc, "fade_pct", ["w_mean", "age_f"], "Continuous: second-half fade (%/degC)",
                paper("Runner x City FE Linear (Same Course)", "fade_pct", "w_mean")))
rows.append(fit(sc, "lrpd25_pct", ["w_ref4h", "age_f"], "Pace-independent fixed 4 h exposure",
                paper("Pace-Indep 4h Ref Exposure", "lrpd25_pct", "w_ref4h")))
rows.append(fit(sc, "lrpd25_pct", ["w_mean", "year_c", "rain_f", "wind_f"], "+ year, rain, wind (age omitted)",
                paper("+ Year, Rain & Wind; age_f omitted", "lrpd25_pct", "w_mean")))
sc_nh = refilter(sc[~sc["is_halted_edition"]])
rows.append(fit(sc_nh, "lrpd25_pct", ["w_mean", "age_f"], "Excluding halted editions",
                paper("Runner x City FE Linear (Excl. Halted)", "lrpd25_pct", "w_mean")))
sc_ex = refilter(sc[sc["age_source"].astype(str).isin(["exact_age", "exact_yob"])])
rows.append(fit(sc_ex, "lrpd25_pct", ["w_mean", "age_f"], "Exact-age/YOB links only",
                paper("Exact-Age/YOB Linked Only", "lrpd25_pct", "w_mean")))
sc_lt = sc[~sc["city_s"].isin(HIGH_TAIL_CITIES)].reset_index(drop=True)
rows.append(fit(sc_lt, "lrpd25_pct", ["w_mean", "age_f"], "Excluding 4 high-homonym-tail cities",
                paper("Excl. High-Tail Linkage Cities", "lrpd25_pct", "w_mean")))
sc_lf = sc[sc["city_s"].isin(LOW_FALSE_LINK_CITIES)].reset_index(drop=True)
rows.append(fit(sc_lf, "lrpd25_pct", ["w_mean", "age_f"], "Low false-link cities (upper bound <=10%)", None))
sc_lf_nh = refilter(sc_lf[~sc_lf["is_halted_edition"]])
rows.append(fit(sc_lf_nh, "lrpd25_pct", ["w_mean", "age_f"], "Low false-link cities, excluding halted", None))

t1 = pd.DataFrame(rows)
t1.to_csv(out + "/r1_t1_wcb_within_runner.csv", index=False)
print("saved r1_t1_wcb_within_runner.csv")

# ---- threshold sweep and continuous late-race drop (same model, same cohort) ----
sw = []
d = sc[np.isfinite(l12)].reset_index(drop=True) if np.isnan(l12).any() else sc
l12d = d["last12_ratio"].to_numpy(dtype=np.float64)
cool = d["w_mean"].to_numpy() < 12.0
for thr in (10, 15, 20, 25, 30, 35, 40, 50):
    col = f"lrpd{thr}_pct"
    d[col] = (l12d > 1.0 + thr / 100.0).astype(np.float64) * 100.0
    r = fit(d, col, ["w_mean", "age_f"], f"Threshold LRPD{thr}", None, B=B)
    r["threshold_pct"] = thr
    r["prevalence_pct"] = float(d[col].mean())
    r["cool_lt12_prevalence_pct"] = float(d.loc[cool, col].mean())
    r["relative_slope_pct_of_cool_baseline_per_degC"] = 100.0 * r["estimate"] / r["cool_lt12_prevalence_pct"]
    sw.append(r)
d["late_drop_pct"] = (l12d - 1.0) * 100.0
r = fit(d, "late_drop_pct", ["w_mean", "age_f"], "Continuous late-race pace drop (last 12.2 km vs projected, %)", None)
r["threshold_pct"] = np.nan
r["prevalence_pct"] = float(d["late_drop_pct"].mean())
r["cool_lt12_prevalence_pct"] = float(d.loc[cool, "late_drop_pct"].mean())
r["sd_late_drop_pct"] = float(d["late_drop_pct"].std())
sw.append(r)
pd.DataFrame(sw).to_csv(out + "/r1_t2_threshold_sweep.csv", index=False)
print("saved r1_t2_threshold_sweep.csv", f"({time.time()-t0:.0f}s)")
