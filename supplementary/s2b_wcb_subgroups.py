"""Supplementary analysis 2b: few-cluster-robust inference for the Table 4C subgroup x WBGT interactions.

1. Rebuilds the exact 250,000-runner subsample used in src/04 by replaying every draw that the
   global RNG (seed 20261203) made before it (10 CV training subsets, 2 production-model subsets).
2. Refits the published within-city interaction models and checks estimates and t(G-1) p-values
   against outputs/tables/table4c_subgroup_interactions.csv.
3. Logistic models: Kline-Santos wild score bootstrap (restricted), Rademacher and Webb, B = 9,999.
   Additive LPM (ability tier): restricted wild cluster bootstrap.
4. Re-applies the same Holm families (16 primary tests; 3 additive LPM tests) with bootstrap p-values;
   the five 2-stage climate-zone tests keep their exact permutation p-values.

Output: outputs/supplementary/r1_t3_subgroup_wcb.csv
usage: python -I supplementary/s2b_wcb_subgroups.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import GroupKFold, StratifiedKFold
from statsmodels.stats.multitest import multipletests

from r1_common import PROC, TAB, ClusterOLS, draw_weights, ensure_out, read_runner, score_boot_logit

B = 9999
SEED = 20261206
out = ensure_out()
t0 = time.time()

cols = ["city", "edition_id", "is_elite", "is_halted_edition", "collapse_25pct", "wbgt_dyn_mean_c",
        "wbgt_prerace_4h_mean", "ea_dyn_mean_kpa", "sex", "age_clean", "age_band", "ability_tier",
        "pace_1st_min_km"]
df_all = read_runner(cols)
rec = df_all[~df_all["is_elite"]].reset_index(drop=True)
del df_all
ed_sum = pd.read_parquet(PROC + "/edition_summary.parquet")
N = len(rec)
print(f"recreational cohort {N:,} rows ({time.time()-t0:.0f}s)")

# ---- replay the global RNG exactly as src/04 main() consumed it ----
ed_sorted = ed_sum.sort_values("edition_id").reset_index(drop=True)
city_fold_map = {}
for fi, (_, te_pos) in enumerate(GroupKFold(n_splits=5).split(ed_sorted, groups=ed_sorted["city"])):
    for c in ed_sorted.iloc[te_pos]["city"].unique():
        city_fold_map[str(c)] = fi
folds_lco = pd.Series(rec["city"].astype(str).to_numpy()).map(city_fold_map).to_numpy(dtype=np.int8)
ed_q = pd.qcut(ed_sorted["wbgt_dyn_mean_c"], q=5, labels=False, duplicates="drop").to_numpy()
ed_fold_map = {}
for fi, (_, te_pos) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(ed_sorted, ed_q)):
    for eid in ed_sorted.iloc[te_pos]["edition_id"].to_numpy():
        ed_fold_map[int(eid)] = fi
folds_ed = rec["edition_id"].map(ed_fold_map).to_numpy(dtype=np.int8)

RNG = np.random.default_rng(20261203)
for fold_arr in (folds_lco, folds_ed):
    for k in range(5):
        n_tr = int(np.sum(fold_arr != k))
        if n_tr > 1_000_000:
            RNG.choice(n_tr, size=1_000_000, replace=False)
RNG.choice(N, size=min(2_000_000, N), replace=False)  # production model fit_idx
n_nh = int((~rec["is_halted_edition"]).sum())
RNG.choice(n_nh, size=min(2_000_000, n_nh), replace=False)  # excl.-halted production model
sub_idx = RNG.choice(N, size=min(250_000, N), replace=False)

sub = rec.iloc[sub_idx].copy()
sub = sub[(sub["wbgt_dyn_mean_c"] >= 2.0) & (sub["wbgt_dyn_mean_c"] <= 30.0)].copy()
med_age = float(rec["age_clean"].median())
sub["sex_f"] = (sub["sex"] == "F").astype(np.float64)
sub["age_miss"] = sub["age_clean"].isna().astype(np.float64)
sub["age_f"] = sub["age_clean"].fillna(med_age).astype(np.float64)
sub["city_s"] = sub["city"].astype(str)
sub["w_c"] = sub["wbgt_dyn_mean_c"] - 14.0
sub["ea_kpa"] = sub["ea_dyn_mean_kpa"].astype(np.float64) - 1.2
sub["ea_hi"] = (sub["ea_dyn_mean_kpa"] >= 1.60).astype(int)
sub["lrpd25_100"] = sub["collapse_25pct"].astype(np.float64) * 100.0
del rec
print(f"subsample {len(sub):,} rows, {sub['city_s'].nunique()} cities ({time.time()-t0:.0f}s)")

SPL = "cr(pace_1st_min_km, df=5, constraints='center')"
SPECS = [
    # (family as in table4c, formula, term prefix, is_lpm)
    ("Sex x WBGT (w/ City Slopes)",
     f"collapse_25pct ~ w_c * sex_f + w_c:C(city_s) + {SPL} + age_f + age_miss + C(city_s)", "w_c:sex_f", False),
    ("Vapor Pressure e_a (+1 kPa, Continuous) x WBGT",
     f"collapse_25pct ~ w_c * ea_kpa + w_c:C(city_s) + {SPL} + sex_f + age_f + age_miss + C(city_s)", "w_c:ea_kpa", False),
    ("Vapor Pressure (e_a >=1.6 kPa) x WBGT",
     f"collapse_25pct ~ w_c * ea_hi + w_c:C(city_s) + {SPL} + sex_f + age_f + age_miss + C(city_s)", "w_c:ea_hi", False),
    ("Ability Tier x WBGT (Multiplicative OR, w/ City Slopes)",
     "collapse_25pct ~ w_c * C(ability_tier) + w_c:C(city_s) + sex_f + age_f + age_miss + C(city_s)",
     "w_c:C(ability_tier)", False),
    ("Ability Tier x WBGT (Additive LPM pp/°C, w/ City Slopes)",
     "lrpd25_100 ~ w_c * C(ability_tier) + w_c:C(city_s) + sex_f + age_f + age_miss + C(city_s)",
     "w_c:C(ability_tier)", True),
    ("Age Band x WBGT (All 32 Cities, w/ City Slopes)",
     f"collapse_25pct ~ w_c * C(age_band) + w_c:C(city_s) + {SPL} + sex_f + C(city_s)", "w_c:C(age_band)", False),
]

pub = pd.read_csv(TAB + "/table4c_subgroup_interactions.csv")
cl = sub["city_s"].to_numpy()
G = len(np.unique(cl))
Vr, _ = draw_weights("rademacher", B, G, SEED)
Vw, _ = draw_weights("webb", B, G, SEED)
rows = []
for fam, form, prefix, is_lpm in SPECS:
    y, X = patsy.dmatrices(form, data=sub, return_type="dataframe")
    names = list(X.columns)
    yv = y.iloc[:, 0].to_numpy(dtype=np.float64)
    Xv = X.to_numpy(dtype=np.float64)
    if is_lpm:
        fit = sm.OLS(yv, Xv).fit(cov_type="cluster", cov_kwds={"groups": cl})
        ols = ClusterOLS(yv, Xv, cl, names)
    else:
        fit = sm.GLM(yv, Xv, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": cl})
    pf = pub[pub["interaction_family"] == fam].reset_index(drop=True)
    terms = [i for i, n in enumerate(names) if n.startswith(prefix)]
    assert len(terms) == len(pf), (fam, len(terms), len(pf))
    for r_i, j in enumerate(terms):
        b, se = float(fit.params[j]), float(fit.bse[j])
        p_t = 2 * stats.t.sf(abs(b / se), G - 1)
        row = {"interaction_family": fam, "interaction_term": names[j], "scale": "pp/degC" if is_lpm else "log-OR/degC",
               "estimate": b, "p_cluster_t_refit": p_t,
               "published_estimate": float(pf.loc[r_i, "log_or_per_c_diff"]),
               "published_p_cluster_t": float(pf.loc[r_i, "p_city_cluster"]),
               "published_p_holm": float(pf.loc[r_i, "p_holm"]) if pd.notna(pf.loc[r_i, "p_holm"]) else np.nan,
               "n_rows": len(yv), "n_cities": G}
        if is_lpm:
            row["p_wild_rademacher"] = ols.wcr_p(j, 0.0, Vr)
            row["p_wild_webb"] = ols.wcr_p(j, 0.0, Vw)
            lo, hi = ols.wcr_ci(j, Vr)
            row["wild_ci_low"], row["wild_ci_high"] = lo, hi
            row["method"] = "WCR (restricted wild cluster bootstrap), OLS"
        else:
            sr = score_boot_logit(yv, Xv, cl, j, Vr)
            sw = score_boot_logit(yv, Xv, cl, j, Vw)
            row["p_wild_rademacher"], row["p_wild_webb"] = sr["p"], sw["p"]
            row["score_t"] = sr["score_t"]
            row["method"] = "Wild score bootstrap (Kline-Santos), restricted logit"
        rows.append(row)
        print(f"  {names[j][:55]:55s} b={b:+.4f} (pub {row['published_estimate']:+.4f}) p_t={p_t:.4f} "
              f"(pub {row['published_p_cluster_t']:.4f})  wild R={row['p_wild_rademacher']:.4f} W={row['p_wild_webb']:.4f}"
              f"  ({time.time()-t0:.0f}s)")
    del X, Xv, fit

res = pd.DataFrame(rows)
# the five 2-stage climate-zone tests keep their exact permutation p-values
cz = pub[pub["interaction_family"].str.startswith("Climate Zone") & pub["p_city_cluster"].notna()].copy()
cz_rows = pd.DataFrame({"interaction_family": cz["interaction_family"], "interaction_term": cz["interaction_term"],
                        "scale": "2-stage city log-OR diff", "estimate": cz["log_or_per_c_diff"],
                        "published_estimate": cz["log_or_per_c_diff"], "published_p_cluster_t": cz["p_city_cluster"],
                        "published_p_holm": cz["p_holm"], "p_wild_rademacher": cz["p_city_cluster"],
                        "p_wild_webb": cz["p_city_cluster"], "method": "exact permutation (unchanged)"})
res = pd.concat([res, cz_rows], ignore_index=True)
prim = ~res["interaction_family"].str.contains("Additive")
lpm = res["interaction_family"].str.contains("Additive")
for kind in ("rademacher", "webb"):
    res[f"p_holm_wild_{kind}"] = np.nan
    res.loc[prim, f"p_holm_wild_{kind}"] = multipletests(res.loc[prim, f"p_wild_{kind}"], method="holm")[1]
    res.loc[lpm, f"p_holm_wild_{kind}"] = multipletests(res.loc[lpm, f"p_wild_{kind}"], method="holm")[1]
res["holm_family"] = np.where(lpm, "additive LPM ability (3 tests)", f"primary ({int(prim.sum())} tests)")
res.to_csv(out + "/r1_t3_subgroup_wcb.csv", index=False)
pd.set_option("display.width", 250)
print(res[["interaction_term", "estimate", "published_p_cluster_t", "published_p_holm", "p_wild_rademacher",
           "p_wild_webb", "p_holm_wild_rademacher", "p_holm_wild_webb"]].to_string())
print(f"saved r1_t3_subgroup_wcb.csv ({time.time()-t0:.0f}s)")
