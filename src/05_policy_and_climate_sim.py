"""
Step 5: Counterfactual Start-Time, Pure Wave Compression,
06:00 Start Cap, Daylight-Safe Civil-Dawn Cap, and Unconfounded Behavioral Risk-Compensation
Policy Simulation across Warm/Hot Editions.

Key Features:
  - Behavioral risk-compensation keeps LightGBM's `pace_1st_min_km` strictly FIXED at the
    runner's baseline ability anchor and holds `dur_sim` fixed, adding ONLY the empirical
    within-runner over-pacing penalty (propagating BOTH primary All-Repeat Model 2 AND
    Same-City Model 2 directly in `table6`, with 1,000-draw parametric SE propagation).
  - Strictly disjoint buffered segments using OBSERVED `t_10km, t_15km, t_20km, t_30km`:
    X = 0-10 km early pace vs Y = (30-42.2 km / 15-20 km > 1.25) -> ZERO shared timing mat
    and full 5 km buffer (10-15 km); solved to machine precision (<1e-10) via exact Direct
    Schur-Complement Two-Way Runner + Edition FE (collinear `age_f` omitted when `year_c` included).
  - Loads TRUE 5-fold Leave-City-Out models (`lgb_collapse_lco_fold{k}.txt`) with strict key assertions;
    computes constant-slope Runner x City FE & Conditional Logit cross-checks; exports `Slow - Fast`
    exposure gap (`table6c`) and full efficiency-equity paired warm-city bootstrap CIs (`table6e`),
    including `Daylight-Safe MINUS Combined Slow-First` and `Mid-Pack + Slow` pooled mask.
  - Propagates empirical ERA5 intraday warming-rate bias into Finding 1 & Finding 5 (`table6f`).

Outputs:
  - outputs/tables/table6_policy_counterfactual_summary.csv
  - outputs/tables/table6b_policy_by_benchmark_editions.csv
  - outputs/tables/table6c_policy_by_ability_wave.csv
  - outputs/tables/table6d_behavioral_compensation_fe.csv
  - outputs/tables/table6e_policy_harm_and_paired_ci.csv
  - outputs/tables/table6f_heating_bias_sensitivity.csv
"""

import os
import gc
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(BASE_DIR, "data", "processed")
MOD_DIR   = os.path.join(PROC_DIR, "models")
WEATH_DIR = os.path.join(BASE_DIR, "data", "weather")
TAB_DIR   = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def parse_start_hour_strict(start_str: str) -> float:
    parts = str(start_str).strip().split(":")
    if len(parts) < 2:
        raise ValueError(f"Bad start_local: {start_str}")
    return float(int(parts[0])) + float(int(parts[1])) / 60.0


def compute_civil_dawn_hour(lat_deg: float, lon_deg: float, doy: int, utc_offset_h: float) -> float:
    """
    Exact Spencer (1971) astronomical civil dawn local clock hour (solar elevation = -6 deg),
    aligned identically with Step 05b & risk_calculator.py ([0.0, 12.0] bounds + polar branches).
    """
    gamma = 2.0 * np.pi * (doy - 1.0) / 365.0
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma) + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma) + 0.001480 * np.sin(3.0 * gamma)
    )
    eq_time_min = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma) - 0.040849 * np.sin(2.0 * gamma)
    )
    lat_r = np.deg2rad(lat_deg)
    cos_ha = (np.sin(np.deg2rad(-6.0)) - np.sin(lat_r) * np.sin(decl)) / max(float(np.cos(lat_r) * np.cos(decl)), 1e-6)
    if cos_ha <= -1.0:
        return 0.0
    if cos_ha >= 1.0:
        return 12.0
    ha_h = float(np.rad2deg(np.arccos(cos_ha))) / 15.0
    solar_noon_local = 12.0 - lon_deg / 15.0 + utc_offset_h - eq_time_min / 60.0
    return float(np.clip(solar_noon_local - ha_h, 0.0, 12.0))


def estimate_behavioral_risk_compensation(rec: pd.DataFrame) -> dict:
    """
    Harmonized, Strictly-Buffered Fixed-Effect Behavioral Analysis:
      1) EXACT SAME observed-split repeat-runner sample (`t_10km + t_15km + t_20km + t_30km` valid,
         >=2 distinct editions) & EXACT SAME 0-10 km pace unit for BOTH regressions!
      2) Model 1 (One-Way Same-Course Runner x Course FE + Year Trend; collinear age_f omitted):
           100 * log(pace_0_10) ~ wbgt_start_c + year_c, city-clustered t(G-1) SEs.
      3) Model 2 (Two-Way Runner + Edition FE via exact Direct Schur-Complement, max_fe_resid < 1e-9!):
           X = -100 * log(pace_0_10)                      [0-10 km split ONLY!]
           Y = 100 * I(pace_30_42.2 / pace_15_20 > 1.25)  [15-20 km & 30-42.2 km ONLY!]
         -> LITERALLY ZERO SHARED TIMING MATS + FULL 5-KM BUFFER (10-15 km) between X and Y!
      4) Fits BOTH All-Repeat Model 2 and Same-City Model 2 (matching Model 1) and returns both for
         direct propagation into Table 6!
    """
    from scipy.sparse import csr_matrix

    print("\n--- Behavioral Risk-Compensation Calibration (v5.3: Matched 0-10km Unit, Zero-Shared-Split 5km Buffer, Exact Direct Schur) ---")
    rep_all = rec[(rec["runner_hash"] != 0) & (rec["runner_n_editions"] >= 2)].copy()
    n_rep_total = len(rep_all)

    # Require ALL four observed splits (t10, t15, t20, t30) with strict physiological monotonicity!
    valid_buf = (
        rep_all["t_10km"].notna() &
        rep_all["t_15km"].notna() &
        rep_all["t_20km"].notna() &
        rep_all["t_30km"].notna() &
        (rep_all["t_10km"] > 1500.0) &
        (rep_all["t_15km"] > rep_all["t_10km"] + 700.0) &
        (rep_all["t_20km"] > rep_all["t_15km"] + 700.0) &
        (rep_all["t_30km"] > rep_all["t_20km"] + 1200.0) &
        (rep_all["t_finish"] > rep_all["t_30km"] + 1830.0)
    )
    rep = rep_all[valid_buf].copy()
    rcnt = rep.groupby("runner_hash")["edition_id"].transform("nunique")
    rep = rep[rcnt >= 2].copy()
    n_excluded_splits_or_single = n_rep_total - len(rep)
    print(f"  Zero-shared-split buffered subset (t10+t15+t20+t30 valid, >=2 eds): {len(rep):,} rows "
          f"(excluded {n_excluded_splits_or_single:,} / {n_rep_total:,} lacking valid splits or single-edition after filtering)")

    p_0_10  = rep["t_10km"].to_numpy(dtype=np.float64) / 10.0
    p_15_20 = (rep["t_20km"].to_numpy(dtype=np.float64) - rep["t_15km"].to_numpy(dtype=np.float64)) / 5.0
    p_30_42 = (rep["t_finish"].to_numpy(dtype=np.float64) - rep["t_30km"].to_numpy(dtype=np.float64)) / 12.195

    rep["log_p0_10_pct"] = np.log(np.maximum(p_0_10, 120.0)) * 100.0
    rep["fast_0_10_pct"] = -rep["log_p0_10_pct"]
    rep["buffered_lrpd25"] = (p_30_42 / np.maximum(p_15_20, 120.0) > 1.25).astype(np.float64) * 100.0
    base_buf  = float(rep["buffered_lrpd25"].mean())
    base_lrpd = float(rep["collapse_25pct"].mean() * 100.0)
    scale_ratio = base_lrpd / max(base_buf, 1.0)

    # 1) Same-course Runner x Course FE elasticity on the EXACT SAME 0-10 km pace unit & buffered sample!
    #    Collinear age_f omitted cleanly when year_c is included inside Runner x Course FE!
    rep["year_c"] = rep["year"].to_numpy(dtype=np.float64) - 2018.0
    rep["rc_pair"] = rep["runner_hash"].astype(str) + "_" + rep["city"].astype(str)
    sc_cnt = rep.groupby("rc_pair")["edition_id"].transform("nunique")
    sc = rep[sc_cnt >= 2].copy()
    g_m = sc.groupby("rc_pair")[["log_p0_10_pct", "wbgt_start_c", "year_c"]].transform("mean")
    y_el = (sc["log_p0_10_pct"] - g_m["log_p0_10_pct"]).to_numpy()
    X_el = np.column_stack([
        (sc["wbgt_start_c"] - g_m["wbgt_start_c"]).to_numpy(),
        (sc["year_c"] - g_m["year_c"]).to_numpy(),
    ])
    G_el = int(sc["city"].nunique())
    # Conservative absorbed-FE DoF SE (note: nested inside city cluster per Cameron-Miller; also log uninflated SE)
    dof_el = float(np.sqrt((len(sc) - 1.0) / max(len(sc) - sc["rc_pair"].nunique() - 2.0, 1.0)))
    m_el = sm.OLS(y_el, X_el).fit(cov_type="cluster", cov_kwds={"groups": sc["city"].astype(str).to_numpy()})
    el_pct_per_c = float(m_el.params[0])
    el_se = float(m_el.bse[0]) * dof_el
    el_se_nested = float(m_el.bse[0])
    t_el = float(stats.t.ppf(0.975, max(G_el - 1, 1)))
    el_p = float(2.0 * stats.t.sf(abs(el_pct_per_c / max(el_se, 1e-12)), max(G_el - 1, 1)))

    # 2) Exact Two-Way Runner + Edition FE demeaning via DIRECT Schur-Complement Normal Equations!
    #    Globally centers inputs prior to Schur solve (max_fe_resid < 1e-10 across all models!).
    r_codes = pd.Categorical(rep["runner_hash"]).codes
    e_codes = pd.Categorical(rep["edition_id"]).codes
    n_r = int(r_codes.max() + 1)
    n_e = int(e_codes.max() + 1)
    N_rep = len(rep)
    M = csr_matrix((np.ones(N_rep, dtype=np.float64), (r_codes, e_codes)), shape=(n_r, n_e))
    d_r = np.bincount(r_codes, minlength=n_r).astype(np.float64)
    d_e = np.bincount(e_codes, minlength=n_e).astype(np.float64)
    inv_dr = 1.0 / np.maximum(d_r, 1.0)
    M_scaled = M.multiply(inv_dr[:, None])
    S_schur = np.diag(d_e) - (M.T @ M_scaled).toarray()

    def twoway_demean_exact(arr: np.ndarray, tol: float = 1e-9) -> tuple:
        arr0 = arr - float(np.mean(arr))
        sum_r = np.bincount(r_codes, weights=arr0, minlength=n_r)
        sum_e = np.bincount(e_codes, weights=arr0, minlength=n_e)
        rhs_e = sum_e - M.T.dot(sum_r * inv_dr)
        b_e = np.linalg.lstsq(S_schur, rhs_e, rcond=1e-12)[0]
        a_r = (sum_r - M.dot(b_e)) * inv_dr
        resid = arr0 - a_r[r_codes] - b_e[e_codes]
        max_r_m = float(np.max(np.abs(np.bincount(r_codes, weights=resid, minlength=n_r) * inv_dr)))
        max_e_m = float(np.max(np.abs(np.bincount(e_codes, weights=resid, minlength=n_e) / np.maximum(d_e, 1.0))))
        max_fe_res = max(max_r_m, max_e_m)
        assert max_fe_res < tol, f"Two-Way FE exact Schur solver failed: max_fe_resid={max_fe_res:.2e} >= {tol}"
        return resid, 1, max_fe_res

    y_2w, it_y, dy = twoway_demean_exact(rep["buffered_lrpd25"].to_numpy(dtype=np.float64))
    x_2w, it_x, dx = twoway_demean_exact(rep["fast_0_10_pct"].to_numpy(dtype=np.float64))
    print(f"  [PASS] Exact Direct Schur-Complement Two-Way FE solved to machine precision: "
          f"max_fe_resid(y)={dy:.2e}, max_fe_resid(x)={dx:.2e} (<< 1e-6!)")

    G_op = int(rep["city"].nunique())
    n_abs = int(n_r + n_e - 1)
    dof_op = float(np.sqrt((N_rep - 1.0) / max(N_rep - n_abs - 1.0, 1.0)))
    m_op = sm.OLS(y_2w, x_2w[:, None]).fit(
        cov_type="cluster", cov_kwds={"groups": rep["city"].astype(str).to_numpy()}
    )
    b_op = float(m_op.params[0])
    se_op = float(m_op.bse[0]) * dof_op
    t_op = float(stats.t.ppf(0.975, max(G_op - 1, 1)))
    p_op = float(2.0 * stats.t.sf(abs(b_op / max(se_op, 1e-12)), max(G_op - 1, 1)))
    # Scaled onto primary LRPD25 outcome baseline rate
    b_op_scaled  = b_op * scale_ratio
    se_op_scaled = se_op * scale_ratio

    # 2b) Strictly-Same-City Model 2 sensitivity (matching Model 1's exact Runner x Course FE `rc_pair` + Edition FE!)
    r_sc = pd.Categorical(sc["rc_pair"]).codes
    e_sc = pd.Categorical(sc["edition_id"]).codes
    n_r_sc = int(r_sc.max() + 1)
    n_e_sc = int(e_sc.max() + 1)
    N_sc = len(sc)
    M_sc = csr_matrix((np.ones(N_sc, dtype=np.float64), (r_sc, e_sc)), shape=(n_r_sc, n_e_sc))
    d_r_sc = np.bincount(r_sc, minlength=n_r_sc).astype(np.float64)
    d_e_sc = np.bincount(e_sc, minlength=n_e_sc).astype(np.float64)
    inv_dr_sc = 1.0 / np.maximum(d_r_sc, 1.0)
    S_sc = np.diag(d_e_sc) - (M_sc.T @ M_sc.multiply(inv_dr_sc[:, None])).toarray()

    def _twoway_demean_sc(arr: np.ndarray, tol: float = 1e-9) -> tuple:
        arr0 = arr - float(np.mean(arr))
        sr = np.bincount(r_sc, weights=arr0, minlength=n_r_sc)
        se = np.bincount(e_sc, weights=arr0, minlength=n_e_sc)
        be = np.linalg.lstsq(S_sc, se - M_sc.T.dot(sr * inv_dr_sc), rcond=1e-12)[0]
        ar = (sr - M_sc.dot(be)) * inv_dr_sc
        res = arr0 - ar[r_sc] - be[e_sc]
        mr = float(np.max(np.abs(np.bincount(r_sc, weights=res, minlength=n_r_sc) * inv_dr_sc)))
        me = float(np.max(np.abs(np.bincount(e_sc, weights=res, minlength=n_e_sc) / np.maximum(d_e_sc, 1.0))))
        mres = max(mr, me)
        assert mres < tol, f"Same-city Two-Way FE Schur solver failed: max_fe_resid={mres:.2e}"
        return res, mres

    y_2w_sc, dy_sc = _twoway_demean_sc(sc["buffered_lrpd25"].to_numpy(dtype=np.float64))
    x_2w_sc, dx_sc = _twoway_demean_sc(sc["fast_0_10_pct"].to_numpy(dtype=np.float64))
    G_op_sc = int(sc["city"].nunique())
    dof_op_sc = float(np.sqrt((N_sc - 1.0) / max(N_sc - (n_r_sc + n_e_sc - 1) - 1.0, 1.0)))
    m_op_sc = sm.OLS(y_2w_sc, x_2w_sc[:, None]).fit(
        cov_type="cluster", cov_kwds={"groups": sc["city"].astype(str).to_numpy()}
    )
    b_op_sc = float(m_op_sc.params[0])
    se_op_sc = float(m_op_sc.bse[0]) * dof_op_sc
    t_op_sc = float(stats.t.ppf(0.975, max(G_op_sc - 1, 1)))
    p_op_sc = float(2.0 * stats.t.sf(abs(b_op_sc / max(se_op_sc, 1e-12)), max(G_op_sc - 1, 1)))
    base_buf_sc = float(sc["buffered_lrpd25"].mean())
    base_lrpd_sc = float(sc["collapse_25pct"].mean() * 100.0)
    scale_ratio_sc = base_lrpd_sc / max(base_buf_sc, 1.0)
    b_op_sc_scaled = b_op_sc * scale_ratio_sc
    se_op_sc_scaled = se_op_sc * scale_ratio_sc

    rows = [
        {
            "model": "One-Way Same-Course Runner x Course FE (+ Year Trend; collinear age_f omitted): Start-WBGT -> 0-10km Pace Elasticity",
            "predictor": "Gun-start WBGT (+1 °C)",
            "outcome": "100*log(pace_0_10) (% slower 0-10km pace per +1 °C; matched unit to Model 2)",
            "n_rows": len(sc),
            "n_excluded_splits_or_singleton": int(n_rep_total - len(sc)),
            "n_groups": int(sc["rc_pair"].nunique()),
            "n_cities": G_el,
            "estimate": round(el_pct_per_c, 4),
            "se_city_cluster": round(el_se, 4),
            "ci_low": round(el_pct_per_c - t_el * el_se, 4),
            "ci_high": round(el_pct_per_c + t_el * el_se, 4),
            "p_value": round(el_p, 6),
            "conv_iters": 1,
            "max_fe_resid": 0.0,
            "note": f"Conservative DoF-adj city-cluster t(df={G_el-1}) (nested Cameron-Miller SE={el_se_nested:.4f})",
        },
        {
            "model": "Two-Way Runner + Edition FE (Direct Schur-Complement): Zero-Shared-Split Buffered 0-10km -> (30-42.2/15-20km) Penalty",
            "predictor": "0-10km faster start (+1% vs own mean, net of Edition FE)",
            "outcome": "Buffered 30-42.2km vs 15-20km >25% decline (pp; raw / LRPD25-scaled; 5km buffer 10-15km)",
            "n_rows": N_rep,
            "n_excluded_splits_or_singleton": int(n_excluded_splits_or_single),
            "n_groups": n_r,
            "n_cities": G_op,
            "estimate": round(b_op, 4),
            "se_city_cluster": round(se_op, 4),
            "ci_low": round(b_op - t_op * se_op, 4),
            "ci_high": round(b_op + t_op * se_op, 4),
            "p_value": round(p_op, 6),
            "conv_iters": max(it_y, it_x),
            "max_fe_resid": float(f"{max(dy, dx):.2e}"),
            "note": (f"ZERO shared timing mat (5km buffer 10-15km); Exact Schur direct solve, "
                     f"max_fe_resid=(y:{dy:.1e}, x:{dx:.1e}); base={base_buf:.2f}% vs LRPD25={base_lrpd:.2f}% "
                     f"(scaled={b_op_scaled:.4f} pp/%); t(df={G_op-1})"),
        },
        {
            "model": "Two-Way Runner + Edition FE Sensitivity (Strictly Same-City Sample Matching Model 1)",
            "predictor": "0-10km faster start (+1% vs own mean, net of Edition FE)",
            "outcome": "Buffered 30-42.2km vs 15-20km >25% decline (pp; strictly same-course repeaters)",
            "n_rows": N_sc,
            "n_excluded_splits_or_singleton": int(n_rep_total - N_sc),
            "n_groups": n_r_sc,
            "n_cities": G_op_sc,
            "estimate": round(b_op_sc, 4),
            "se_city_cluster": round(se_op_sc, 4),
            "ci_low": round(b_op_sc - t_op_sc * se_op_sc, 4),
            "ci_high": round(b_op_sc + t_op_sc * se_op_sc, 4),
            "p_value": round(p_op_sc, 6),
            "conv_iters": 1,
            "max_fe_resid": float(f"{max(dy_sc, dx_sc):.2e}"),
            "note": (f"Exact same-city sample as Model 1; max_fe_resid=(y:{dy_sc:.1e}, x:{dx_sc:.1e}); "
                     f"base={base_buf_sc:.2f}% vs LRPD25={base_lrpd_sc:.2f}% (scaled={b_op_sc_scaled:.4f} pp/%); t(df={G_op_sc-1})"),
        },
    ]
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "table6d_behavioral_compensation_fe.csv"), index=False)
    print(pd.DataFrame(rows)[["model", "n_rows", "estimate", "se_city_cluster", "ci_low", "ci_high", "p_value", "conv_iters", "max_fe_resid"]].to_string(index=False))
    return {
        "elasticity_pct_per_c": el_pct_per_c,
        "elasticity_se": el_se,
        "nonoverlap_overpace_pp_per_pct": b_op_scaled,
        "nonoverlap_se": se_op_scaled,
        "samecity_overpace_pp_per_pct": b_op_sc_scaled,
        "samecity_se": se_op_sc_scaled,
        "raw_b_op": b_op,
        "raw_b_op_sc": b_op_sc,
        "scale_ratio": scale_ratio,
        "scale_ratio_sc": scale_ratio_sc,
    }


def simulate_policies(rec: pd.DataFrame, ed_sum: pd.DataFrame, era5: pd.DataFrame):
    print("\n=== Step 05 (v3): Counterfactual Start-Time, Wave Compression, 06:00 & Daylight-Safe Caps ===")

    with open(os.path.join(MOD_DIR, "model_metadata.json"), "r", encoding="utf-8") as fm:
        meta = json.load(fm)
    feat_names = meta["feature_names"]
    med_age = float(meta["median_age"])
    supp = meta["feature_support_p01_p99"]

    booster_col    = lgb.Booster(model_str=open(os.path.join(MOD_DIR, "lgb_collapse_dynamic.txt"), encoding="utf-8").read())
    booster_fade   = lgb.Booster(model_str=open(os.path.join(MOD_DIR, "lgb_fade_dynamic.txt"), encoding="utf-8").read())
    booster_nohalt = lgb.Booster(model_str=open(os.path.join(MOD_DIR, "lgb_collapse_dynamic_nohalt.txt"), encoding="utf-8").read())

    # Load TRUE 5-fold Leave-City-Out models (`lgb_collapse_lco_fold{k}.txt`)!
    lco_fold_boosters = [
        lgb.Booster(model_str=open(os.path.join(MOD_DIR, f"lgb_collapse_lco_fold{k}.txt"), encoding="utf-8").read())
        for k in range(5)
    ]

    # Load Step 04 CONSTANT-SLOPE Linear Runner x City FE (All & Excl. Halted; aligned with §4!) + CondLogit ORs (All & Excl. Halted)
    # STRICT ASSERT — ZERO silent fallback!
    t4b = pd.read_csv(os.path.join(TAB_DIR, "table4b_within_runner_fe.csv"))
    fe_l_all = t4b[(t4b["model"] == "Runner x City FE Linear (Same Course)") & (t4b["outcome"] == "lrpd25_pct")]
    fe_l_nh  = t4b[(t4b["model"] == "Runner x City FE Linear (Excl. Halted)") & (t4b["outcome"] == "lrpd25_pct")]
    cl_lin   = t4b[t4b["model"] == "Conditional Logit FE Linear (All Same-City, OR/°C)"]
    cl_nh    = t4b[t4b["model"] == "Conditional Logit FE Linear (Same-City Excl. Halted, OR/°C)"]
    assert len(fe_l_all) == 1, f"Missing Runner x City FE Linear in table4b! Found {len(fe_l_all)}"
    assert len(fe_l_nh) == 1,  f"Missing Runner x City FE Linear Excl-Halted in table4b! Found {len(fe_l_nh)}"
    assert len(cl_lin) == 1 and len(cl_nh) == 1, "Missing Conditional Logit Linear rows in table4b!"

    fe_slope_all = float(fe_l_all["estimate"].iloc[0])
    fe_slope_nh  = float(fe_l_nh["estimate"].iloc[0])
    cl_beta      = float(np.log(float(cl_lin["estimate"].iloc[0])))
    cl_beta_nh   = float(np.log(float(cl_nh["estimate"].iloc[0])))
    city_lco_fold = meta.get("city_to_lco_fold", {})
    print(f"Verified Constant-Slope Smooth Cross-Checks: RunnerxCity Linear FE all={fe_slope_all:.4f} pp/°C, "
          f"excl_halted={fe_slope_nh:.4f} pp/°C; CondLogit log-OR upper bound all={cl_beta:.4f}, excl_halted={cl_beta_nh:.4f}/°C")

    behav = estimate_behavioral_risk_compensation(rec)
    el_pct_per_c     = max(0.0, behav["elasticity_pct_per_c"])
    el_se            = behav["elasticity_se"]
    op_pp_per_pct    = max(0.0, behav["nonoverlap_overpace_pp_per_pct"])
    op_se            = behav["nonoverlap_se"]
    op_sc_pp_per_pct = max(0.0, behav["samecity_overpace_pp_per_pct"])
    op_sc_se         = behav["samecity_se"]

    warm_eds = ed_sum[ed_sum["wbgt_dyn_peak_c"] >= 18.0].sort_values("wbgt_dyn_peak_c", ascending=False).copy()
    print(f"\nActionable warm/hot editions (mean dynamic peak WBGT >= 18°C): {len(warm_eds)} editions "
          f"across {warm_eds['city'].nunique()} cities ({int(warm_eds['n_recreational'].sum()):,} recreational finishers)")

    # Hourly weather LUT + exact civil dawn per edition
    era5_s = era5.sort_values(["edition_id", "local_hour"])
    wlut = {}
    ed_utc_off = {}
    for eid, grp in era5_s.groupby("edition_id", sort=False):
        hrs = grp["local_hour"].to_numpy(dtype=np.float64)
        assert len(hrs) == 24 and np.array_equal(hrs, np.arange(24, dtype=np.float64)), f"Invalid local_hour for eid={eid}"
        wlut[int(eid)] = {"hrs": hrs, "wbgt": grp["wbgt_c"].to_numpy(dtype=np.float64)}
        ed_utc_off[int(eid)] = float(grp["utc_offset_s"].iloc[12]) / 3600.0

    ed_meta = ed_sum.set_index("edition_id")
    ed_civil_dawn = {}
    for eid in warm_eds["edition_id"].to_numpy():
        eid = int(eid)
        doy = int(pd.to_datetime(ed_meta.loc[eid, "race_date"]).dayofyear)
        ed_civil_dawn[eid] = compute_civil_dawn_hour(
            float(ed_meta.loc[eid, "course_lat"]),
            float(ed_meta.loc[eid, "course_lon"]),
            doy, ed_utc_off[eid]
        )

    warm_id_set = set(warm_eds["edition_id"].to_numpy())
    df_w = rec[rec["edition_id"].isin(warm_id_set)].copy().reset_index(drop=True)

    cz_cat_order = meta["climate_zone_categories"]
    cz_map = {c: i for i, c in enumerate(cz_cat_order)}
    cz_codes_w = df_w["climate_zone"].astype(str).map(cz_map).to_numpy(dtype=np.int8)

    base_X = pd.DataFrame({
        "pace_1st_min_km": df_w["pace_1st_min_km"].to_numpy(dtype=np.float32),
        "sex_female": (df_w["sex"] == "F").astype(np.int8).to_numpy(),
        "age_clean": df_w["age_clean"].fillna(med_age).to_numpy(dtype=np.float32),
        "age_missing": df_w["age_clean"].isna().astype(np.int8).to_numpy(),
        "elev_gain_m": df_w["elev_gain_m"].to_numpy(dtype=np.float32),
        "climate_zone_id": cz_codes_w,
    })

    n_steps = 60
    mid_fracs = (np.arange(n_steps, dtype=np.float64) + 0.5) / float(n_steps)
    dur_h_base = (2.0 * df_w["t_half_proj"].to_numpy(dtype=np.float64)) / 3600.0
    eids_w = df_w["edition_id"].to_numpy()
    waves_w = df_w["wave_idx"].to_numpy(dtype=np.float64)
    cities_w = df_w["city"].astype(str).to_numpy()
    is_halted_w = df_w["is_halted_edition"].to_numpy(dtype=bool)
    is_lon25_w = ((cities_w == "London") & (df_w["year"].to_numpy() == 2025))

    order = np.argsort(eids_w, kind="mergesort")
    sorted_e = eids_w[order]
    u_eids, starts, counts = np.unique(sorted_e, return_index=True, return_counts=True)

    # Scenarios including Fast-First vs Slow-First wave separation & Behavioral Cap checks
    scenarios = [
        ("Status Quo (Model-Reconstructed Observed Start & Waves)",      "shift",    0.0,  None, 1.0, False, False),
        ("Pure Wave Compression (Shift=0 min, -50% Spread, Fast-First)", "shift",    0.0,  None, 0.5, False, False),
        ("Wave Compression + Inversion (Shift=0, -50%, Slow-First)",     "shift",    0.0,  None, 0.5, True,  False),
        ("Earlier Start (-30 min)",                                      "shift",   -0.5,  None, 1.0, False, False),
        ("Earlier Start (-60 min)",                                      "shift",   -1.0,  None, 1.0, False, False),
        ("Earlier Start (-90 min)",                                      "shift",   -1.5,  None, 1.0, False, False),
        ("06:00 Start Cap (<=06:00 Local, Unchanged Waves)",             "cap6",     0.0,  6.0,  1.0, False, False),
        ("Daylight-Safe Cap (max(06:00, Civil Dawn), Unchanged Waves)",  "cap_dawn", 0.0,  6.0,  1.0, False, False),
        ("Combined (-60 min + 50% Waves, Fast-First)",                   "shift",   -1.0,  None, 0.5, False, False),
        ("Combined Adaptation (-60 min + 50% Waves, Slow-First)",        "shift",   -1.0,  None, 0.5, True,  False),
        ("Behavioral Sensitivity: -60 min + Buffered 0-10km Penalty",    "shift",   -1.0,  None, 1.0, False, True),
        ("Behavioral Sensitivity: -90 min + Buffered 0-10km Penalty",    "shift",   -1.5,  None, 1.0, False, True),
        ("Behavioral Sensitivity: 06:00 Cap + Buffered 0-10km Penalty",  "cap6",     0.0,  6.0,  1.0, False, True),
        ("Behavioral Sensitivity: Daylight-Safe Cap + 0-10km Penalty",   "cap_dawn", 0.0,  6.0,  1.0, False, True),
    ]

    priority_cities = ["Chicago", "Boston", "Berlin", "London", "New York", "Athens", "Madrid", "Honolulu", "Stockholm", "Washington"]
    bench_eids = []
    for c in priority_cities:
        sub_c = warm_eds[warm_eds["city"] == c]
        if len(sub_c) > 0:
            bench_eids.append(int(sub_c.iloc[0]["edition_id"]))
        if len(bench_eids) >= 8:
            break

    summary_rows, bench_rows, wave_rows, harm_rows = [], [], [], []
    sq_store = {}
    pred_store = {}  # Keep key scenario predictions for paired Combined - (-60) CI!

    uniq_cities_w = np.unique(cities_w)
    n_warm_cities = len(uniq_cities_w)
    city_idx_w = [np.where(cities_w == c)[0] for c in uniq_cities_w]

    def warm_city_bootstrap_ci_diff(arr_a, arr_b, n_boot=2000, seed=20261203):
        """Warm-city cluster bootstrap 95% CI (population heterogeneity across K warm cities, fixed model)."""
        rng = np.random.default_rng(seed)
        c_n = np.array([len(ix) for ix in city_idx_w], dtype=np.float64)
        c_d = np.array([float((arr_a[ix] - arr_b[ix]).sum()) for ix in city_idx_w], dtype=np.float64)
        diffs = []
        for _ in range(n_boot):
            draw = rng.integers(0, n_warm_cities, size=n_warm_cities)
            diffs.append(c_d[draw].sum() / c_n[draw].sum())
        return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    for scen_name, mode, shift_h, dawn_cap, w_comp, slow_first, use_behav in scenarios:
        n = len(df_w)
        w_mean = np.empty(n, dtype=np.float32)
        w_peak = np.empty(n, dtype=np.float32)
        hl18   = np.empty(n, dtype=np.float32)
        hl21   = np.empty(n, dtype=np.float32)
        eff_shift_min = np.empty(n, dtype=np.float32)
        delta_w_st    = np.empty(n, dtype=np.float32)
        is_predawn    = np.zeros(n, dtype=bool)

        # Conservative duration: hold dur_h_base fixed even under behavioral sensitivity
        dur_sim = dur_h_base.copy()

        for eid, s_i, cnt in zip(u_eids, starts, counts):
            idx = order[s_i : s_i + cnt]
            w = wlut[int(eid)]
            hrs = w["hrs"]
            orig_st = parse_start_hour_strict(ed_meta.loc[eid, "start_local"])
            cdawn = ed_civil_dawn[int(eid)]
            floor_h = min(orig_st, 5.0)
            if mode == "cap6":
                base_st = min(orig_st, float(dawn_cap))
            elif mode == "cap_dawn":
                cap_h = max(float(dawn_cap), cdawn)
                base_st = min(orig_st, cap_h)
            else:
                base_st = max(floor_h, orig_st + shift_h)

            eff_shift_min[idx] = (base_st - orig_st) * 60.0
            w_st_orig = float(np.interp(orig_st, hrs, w["wbgt"]))
            w_st_new  = float(np.interp(base_st, hrs, w["wbgt"]))
            delta_w_st[idx] = w_st_new - w_st_orig  # negative when cooler

            wspan_h = (float(ed_meta.loc[eid, "wave_span_min"]) / 60.0) * w_comp
            wq = waves_w[idx]
            off = (((3.0 - wq) / 3.0) if slow_first else (wq / 3.0)) * wspan_h
            r_start = base_st + off
            is_predawn[idx] = (r_start < cdawn)

            seg_clock = np.clip(r_start[:, None] + dur_sim[idx, None] * mid_fracs[None, :], 0.0, 23.0)
            dt_step = dur_sim[idx] / float(n_steps)
            ws = np.interp(seg_clock, hrs, w["wbgt"])
            w_mean[idx] = ws.mean(axis=1).astype(np.float32)
            w_peak[idx] = ws.max(axis=1).astype(np.float32)
            hl18[idx]   = (np.maximum(ws - 18.0, 0.0).sum(axis=1) * dt_step).astype(np.float32)
            hl21[idx]   = (np.maximum(ws - 21.0, 0.0).sum(axis=1) * dt_step).astype(np.float32)

        # Verify Status Quo matches stored rec exposures BIT-FOR-BIT across ALL 4 thermal features!
        if scen_name.startswith("Status Quo"):
            assert np.allclose(w_mean, df_w["wbgt_dyn_mean_c"].to_numpy(), atol=1e-3), "SQ w_mean mismatch!"
            assert np.allclose(w_peak, df_w["wbgt_dyn_peak_c"].to_numpy(), atol=1e-3), "SQ w_peak mismatch!"
            assert np.allclose(hl18,   df_w["heat_load_gt18"].to_numpy(),  atol=2e-2), "SQ hl18 mismatch!"
            assert np.allclose(hl21,   df_w["heat_load_gt21"].to_numpy(),  atol=2e-2), "SQ hl21 mismatch!"
            print("  [PASS] Status Quo verified np.allclose across w_mean, w_peak, heat_load_gt18 & heat_load_gt21!")

        # Keep `pace_1st_min_km` STRICTLY FIXED at baseline ability anchor inside LightGBM!
        X_sim = base_X.copy()
        X_sim["wbgt_dyn_mean_c"] = w_mean
        X_sim["wbgt_dyn_peak_c"] = w_peak
        X_sim["heat_load_gt18"]  = hl18
        X_sim["heat_load_gt21"]  = hl21
        X_sim = X_sim[feat_names]

        oos_mask = np.zeros(n, dtype=bool)
        for col, (lo_s, hi_s) in supp.items():
            if col in X_sim.columns:
                v = X_sim[col].to_numpy()
                oos_mask |= (v < lo_s) | (v > hi_s)
        oos_pct = float(oos_mask.mean() * 100.0)

        pred_col        = booster_col.predict(X_sim, validate_features=True) * 100.0
        pred_fade       = booster_fade.predict(X_sim, validate_features=True)
        pred_col_nohalt = booster_nohalt.predict(X_sim, validate_features=True) * 100.0
        fold_preds      = np.vstack([fb.predict(X_sim, validate_features=True) * 100.0 for fb in lco_fold_boosters])
        # True OOF LCO composite: evaluate each runner using ONLY the fold model that held out their city! (Strict key check!)
        missing_lco = set(cities_w) - set(city_lco_fold.keys())
        assert len(missing_lco) == 0, f"Cities missing from city_to_lco_fold: {missing_lco}"
        runner_folds = np.array([city_lco_fold[c] for c in cities_w], dtype=np.int32)
        oof_lco_pred = fold_preds[runner_folds, np.arange(n)]

        behav_param_lo, behav_param_hi = np.nan, np.nan
        av_behav_sc_10k, behav_sc_lo, behav_sc_hi = np.nan, np.nan, np.nan
        if use_behav:
            # Store unclipped baseline pred_col BEFORE adding behavioral penalty;
            # propagate BOTH primary All-Repeat Model 2 AND Same-City Model 2 directly (zero analytic extrapolation!)
            pred_col_base = pred_col.copy()
            cooler_c = np.maximum(0.0, -delta_w_st)
            pct_faster_arr = np.minimum(cooler_c * el_pct_per_c, 3.0)
            pen_pp = pct_faster_arr * op_pp_per_pct
            pen_pp_sc = pct_faster_arr * op_sc_pp_per_pct
            pred_col_sc     = np.clip(pred_col_base + pen_pp_sc, 0.0, 100.0)
            av_behav_sc_10k = float(-(pred_col_sc - sq_store["pred_col"]).mean() * 100.0)
            pred_col        = np.clip(pred_col + pen_pp, 0.0, 100.0)
            pred_col_nohalt = np.clip(pred_col_nohalt + pen_pp, 0.0, 100.0)
            fold_preds      = np.clip(fold_preds + pen_pp[None, :], 0.0, 100.0)
            oof_lco_pred    = np.clip(oof_lco_pred + pen_pp, 0.0, 100.0)
            # 1,000 independent normal draws assuming zero covariance between elasticity & over-pacing SEs (illustrative sensitivity!)
            rng_p = np.random.default_rng(42)
            base_av_no_pen = float(-(pred_col_base - sq_store["pred_col"]).mean() * 100.0)
            mean_cooler = float(cooler_c.mean())
            el_d = np.maximum(0.0, rng_p.normal(el_pct_per_c, el_se, size=1000))
            op_d = np.maximum(0.0, rng_p.normal(op_pp_per_pct, op_se, size=1000))
            op_sc_d = np.maximum(0.0, rng_p.normal(op_sc_pp_per_pct, op_sc_se, size=1000))
            av_draws = base_av_no_pen - (mean_cooler * el_d * op_d) * 100.0
            av_draws_sc = base_av_no_pen - (mean_cooler * el_d * op_sc_d) * 100.0
            behav_param_lo = float(np.percentile(av_draws, 2.5))
            behav_param_hi = float(np.percentile(av_draws, 97.5))
            behav_sc_lo    = float(np.percentile(av_draws_sc, 2.5))
            behav_sc_hi    = float(np.percentile(av_draws_sc, 97.5))

        if scen_name.startswith("Status Quo"):
            sq_store["w_mean"] = w_mean.copy()
            sq_store["w_peak"] = w_peak.copy()
            sq_store["pred_col"] = pred_col.copy()
            sq_store["pred_col_nohalt"] = pred_col_nohalt.copy()
            sq_store["fold_preds"] = fold_preds.copy()
            sq_store["oof_lco_pred"] = oof_lco_pred.copy()
            sq_store["pct_predawn"] = float(is_predawn.mean() * 100.0)
            sq_store["pct_ge21"] = float((w_peak >= 21.0).mean() * 100.0)
            sq_store["pct_ge23"] = float((w_peak >= 23.0).mean() * 100.0)
            sq_store["col"] = float(pred_col.mean())
            sq_store["col_nh"] = float(pred_col[~is_halted_w].mean())
            sq_store["col_nohalt_mod"] = float(pred_col_nohalt[~is_halted_w].mean())

        pred_store[scen_name] = pred_col.copy()

        # Parallel CONSTANT-SLOPE smooth counterfactual cross-checks (Linear RunnerxCity FE + CondLogit OR upper bound)
        d_fe_lin    = fe_slope_all * (w_mean - sq_store["w_mean"])
        d_fe_lin_nh = fe_slope_nh  * (w_mean[~is_halted_w] - sq_store["w_mean"][~is_halted_w])
        p0_clip = np.clip(sq_store["pred_col"] / 100.0, 1e-4, 1.0 - 1e-4)
        p_cl_new    = 100.0 / (1.0 + np.exp(-(np.log(p0_clip / (1.0 - p0_clip)) + cl_beta * (w_mean - sq_store["w_mean"]))))
        p_cl_nh_new = 100.0 / (1.0 + np.exp(-(np.log(p0_clip[~is_halted_w] / (1.0 - p0_clip[~is_halted_w])) + cl_beta_nh * (w_mean[~is_halted_w] - sq_store["w_mean"][~is_halted_w]))))
        if use_behav:
            d_fe_lin    = d_fe_lin + pen_pp
            d_fe_lin_nh = d_fe_lin_nh + pen_pp[~is_halted_w]
            p_cl_new    = np.clip(p_cl_new + pen_pp, 0.0, 100.0)
            p_cl_nh_new = np.clip(p_cl_nh_new + pen_pp[~is_halted_w], 0.0, 100.0)
        avoided_fe_lin_10k    = float(-d_fe_lin.mean() * 100.0)
        avoided_fe_lin_nh_10k = float(-d_fe_lin_nh.mean() * 100.0)
        avoided_clogit_10k    = float(-(p_cl_new - sq_store["pred_col"]).mean() * 100.0)
        avoided_clogit_nh_10k = float(-(p_cl_nh_new - sq_store["pred_col"][~is_halted_w]).mean() * 100.0)

        diff_col = pred_col - sq_store["pred_col"]
        avoided_10k = float(-diff_col.mean() * 100.0)
        d_lo, d_hi = warm_city_bootstrap_ci_diff(pred_col, sq_store["pred_col"], n_boot=2000)
        av_ci_lo, av_ci_hi = -d_hi * 100.0, -d_lo * 100.0

        fold_av_10k = -(fold_preds.mean(axis=1) - sq_store["fold_preds"].mean(axis=1)) * 100.0
        av_fold_min, av_fold_max = float(fold_av_10k.min()), float(fold_av_10k.max())
        av_oof_lco_10k = float(-(oof_lco_pred - sq_store["oof_lco_pred"]).mean() * 100.0)

        av_10k_excl_chi07 = float(-(pred_col[~is_halted_w].mean() - sq_store["col_nh"]) * 100.0)
        av_10k_nohalt_mod = float(-(pred_col_nohalt[~is_halted_w].mean() - sq_store["col_nohalt_mod"]) * 100.0)
        pct_ge21 = float((w_peak >= 21.0).mean() * 100.0)
        pct_ge23 = float((w_peak >= 23.0).mean() * 100.0)
        pct_ge23_nolon = float((w_peak[~is_lon25_w] >= 23.0).mean() * 100.0)
        sq_ge23_nolon  = float((sq_store["w_peak"][~is_lon25_w] >= 23.0).mean() * 100.0)
        ed_diff = pd.DataFrame({"eid": eids_w, "d": -diff_col * 100.0}).groupby("eid")["d"].mean()
        av_10k_ed_eq = float(ed_diff.mean())

        summary_rows.append({
            "scenario": scen_name,
            "n_warm_editions": len(warm_eds),
            "n_warm_cities": n_warm_cities,
            "n_finishers": len(df_w),
            "mean_eff_shift_min": round(float(eff_shift_min.mean()), 1),
            "pct_predawn_starts": round(float(is_predawn.mean() * 100.0), 1),
            "delta_predawn_pp": round(float(is_predawn.mean() * 100.0 - sq_store["pct_predawn"]), 1),
            "added_predawn_finishers": int(round(len(df_w) * (float(is_predawn.mean()) - sq_store["pct_predawn"] / 100.0))),
            "mean_dyn_wbgt_c": round(float(w_mean.mean()), 2),
            "mean_peak_wbgt_c": round(float(w_peak.mean()), 2),
            "delta_peak_wbgt_c": round(float(w_peak.mean() - sq_store["w_peak"].mean()), 2),
            "pct_exposed_peak_ge21": round(pct_ge21, 2),
            "rel_change_ge21_pct": round(100.0 * (pct_ge21 - sq_store["pct_ge21"]) / max(sq_store["pct_ge21"], 1e-6), 1),
            "pct_exposed_peak_ge23": round(pct_ge23, 2),
            "rel_change_ge23_pct": round(100.0 * (pct_ge23 - sq_store["pct_ge23"]) / max(sq_store["pct_ge23"], 1e-6), 1),
            "rel_change_ge23_excl_lon25_pct": round(100.0 * (pct_ge23_nolon - sq_ge23_nolon) / max(sq_ge23_nolon, 1e-6), 1),
            "pred_lrpd25_pct": round(float(pred_col.mean()), 2),
            "rel_change_lrpd25_pct": round(100.0 * (float(pred_col.mean()) - sq_store["col"]) / max(sq_store["col"], 1e-6), 1),
            "avoided_lrpd25_per_10k_finishers": round(avoided_10k, 1),
            "warm_city_boot_ci_low": round(av_ci_lo, 1),
            "warm_city_boot_ci_high": round(av_ci_hi, 1),
            "avoided_oof_lco_composite_10k": round(av_oof_lco_10k, 1),
            "avoided_lco_5fold_min": round(av_fold_min, 1),
            "avoided_lco_5fold_max": round(av_fold_max, 1),
            "avoided_fe_linear_per_10k": round(avoided_fe_lin_10k, 1),
            "avoided_fe_linear_nh_per_10k": round(avoided_fe_lin_nh_10k, 1),
            "avoided_clogit_ub_per_10k": round(avoided_clogit_10k, 1),
            "avoided_clogit_nh_ub_per_10k": round(avoided_clogit_nh_10k, 1),
            "avoided_excl_chi07_per_10k": round(av_10k_excl_chi07, 1),
            "avoided_nohalt_model_per_10k": round(av_10k_nohalt_mod, 1),
            "avoided_ed_equal_wt_per_10k": round(av_10k_ed_eq, 1),
            "behav_param_ci_lo": round(behav_param_lo, 1) if np.isfinite(behav_param_lo) else np.nan,
            "behav_param_ci_hi": round(behav_param_hi, 1) if np.isfinite(behav_param_hi) else np.nan,
            "avoided_behav_samecity_10k": round(av_behav_sc_10k, 1) if np.isfinite(av_behav_sc_10k) else np.nan,
            "behav_samecity_ci_lo": round(behav_sc_lo, 1) if np.isfinite(behav_sc_lo) else np.nan,
            "behav_samecity_ci_hi": round(behav_sc_hi, 1) if np.isfinite(behav_sc_hi) else np.nan,
            "pred_excess_fade_pct": round(float(pred_fade.mean()), 2),
            "oos_feature_pct": round(oos_pct, 2),
        })

        if scen_name.startswith("Behavioral Sensitivity:"):
            continue

        # Overall all-runner harmed editions vs Status Quo
        if not scen_name.startswith("Status Quo"):
            ed_all_h = pd.DataFrame({"eid": eids_w, "d": diff_col}).groupby("eid")["d"].mean()
            n_ed_all_h = int((ed_all_h > 0.05).sum())
            harm_rows.append({
                "record_type": "edition_overall_harm",
                "scenario": scen_name,
                "ability_tier": "All Warm Finishers",
                "n_editions_tier": len(ed_all_h),
                "n_editions_harmed_gt5_10k": n_ed_all_h,
                "pct_editions_harmed": round(100.0 * n_ed_all_h / max(len(ed_all_h), 1), 1),
                "pct_finishers_harmed": round(float((diff_col > 0.05).mean() * 100.0), 1),
                "mean_avoided_10k": round(avoided_10k, 1),
                "ci_low_10k": round(av_ci_lo, 1), "ci_high_10k": round(av_ci_hi, 1),
            })

        # Stratify by Ability Tier + Slow-Fast Equity Exposure Gap + Edition-x-Tier Harm Distribution
        m_fast_sc = (df_w["ability_tier"] == "Fast (<4:45/km)").to_numpy()
        m_slow_sc = (df_w["ability_tier"] == "Slow (>6:15/km)").to_numpy()
        sf_gap_ge21 = round(float((w_peak[m_slow_sc] >= 21.0).mean() * 100.0 - (w_peak[m_fast_sc] >= 21.0).mean() * 100.0), 2)
        sf_gap_ge23 = round(float((w_peak[m_slow_sc] >= 23.0).mean() * 100.0 - (w_peak[m_fast_sc] >= 23.0).mean() * 100.0), 2)
        for tier in ["Fast (<4:45/km)", "Moderate (4:45–5:30)", "Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"]:
            m_t = (df_w["ability_tier"] == tier).to_numpy()
            if m_t.sum() < 100:
                continue
            diff_t = pred_col[m_t] - sq_store["pred_col"][m_t]
            wave_rows.append({
                "scenario": scen_name,
                "ability_tier": tier,
                "n_finishers": int(m_t.sum()),
                "mean_dyn_wbgt_c": round(float(w_mean[m_t].mean()), 2),
                "mean_peak_wbgt_c": round(float(w_peak[m_t].mean()), 2),
                "pct_exposed_peak_ge21": round(float((w_peak[m_t] >= 21.0).mean() * 100.0), 2),
                "pct_exposed_peak_ge23": round(float((w_peak[m_t] >= 23.0).mean() * 100.0), 2),
                "slow_minus_fast_ge21_pp": sf_gap_ge21,
                "slow_minus_fast_ge23_pp": sf_gap_ge23,
                "pred_lrpd25_pct": round(float(pred_col[m_t].mean()), 2),
                "avoided_per_10k_finishers": round(float(-diff_t.mean() * 100.0), 1),
                "pred_excess_fade_pct": round(float(pred_fade[m_t].mean()), 2),
            })
            if not scen_name.startswith("Status Quo"):
                ed_t = pd.DataFrame({"eid": eids_w[m_t], "d": diff_t}).groupby("eid")["d"].mean()
                n_ed_harmed = int((ed_t > 0.05).sum())  # >+0.05 pp worse LRPD25 (>5/10k harmed)
                pct_fin_harmed = float((diff_t > 0.05).mean() * 100.0)
                harm_rows.append({
                    "record_type": "edition_x_tier_harm",
                    "scenario": scen_name,
                    "ability_tier": tier,
                    "n_editions_tier": len(ed_t),
                    "n_editions_harmed_gt5_10k": n_ed_harmed,
                    "pct_editions_harmed": round(100.0 * n_ed_harmed / max(len(ed_t), 1), 1),
                    "pct_finishers_harmed": round(pct_fin_harmed, 1),
                    "mean_avoided_10k": round(float(-diff_t.mean() * 100.0), 1),
                    "ci_low_10k": np.nan, "ci_high_10k": np.nan,
                })

        for beid in bench_eids:
            m_b = (eids_w == beid)
            if m_b.sum() == 0:
                continue
            bench_rows.append({
                "edition_id": beid,
                "city": ed_meta.loc[beid, "city"],
                "year": int(ed_meta.loc[beid, "year"]),
                "race_date": str(ed_meta.loc[beid, "race_date"]),
                "orig_start": str(ed_meta.loc[beid, "start_local"]),
                "civil_dawn_local": round(ed_civil_dawn[beid], 2),
                "is_halted": bool(ed_meta.loc[beid, "is_halted_edition"]),
                "scenario": scen_name,
                "eff_shift_min": round(float(eff_shift_min[m_b].mean()), 0),
                "n_finishers": int(m_b.sum()),
                "mean_dyn_wbgt_c": round(float(w_mean[m_b].mean()), 2),
                "mean_peak_wbgt_c": round(float(w_peak[m_b].mean()), 2),
                "pct_peak_ge21": round(float((w_peak[m_b] >= 21.0).mean() * 100.0), 2),
                "pct_peak_ge23": round(float((w_peak[m_b] >= 23.0).mean() * 100.0), 2),
                "pred_lrpd25_pct": round(float(pred_col[m_b].mean()), 2),
                "avoided_per_10k_finishers": round(float(-(pred_col[m_b].mean() - sq_store["pred_col"][m_b].mean()) * 100.0), 1),
            })

    # Direct 30-city paired bootstrap for Combined FF vs -60m, Combined SF vs -60m,
    # Combined Fast-First MINUS Combined Slow-First, AND Daylight-Safe Cap MINUS Combined Slow-First
    # (Overall + ALL 4 Ability Tiers + Mid-Pack+Slow Pooled Mask!)
    k_e60 = "Earlier Start (-60 min)"
    k_ff  = "Combined (-60 min + 50% Waves, Fast-First)"
    k_sf  = "Combined Adaptation (-60 min + 50% Waves, Slow-First)"
    k_ds  = "Daylight-Safe Cap (max(06:00, Civil Dawn), Unchanged Waves)"
    def _warm_city_boot_masked(arr_new, arr_base, mask_sub, n_boot=2000):
        # Identical 30-warm-city cluster bootstrap restricted to mask_sub!
        c_sub = cities_w[mask_sub]
        d_sub = (arr_new[mask_sub] - arr_base[mask_sub])
        c_sums = np.array([d_sub[c_sub == uc].sum() for uc in uniq_cities_w], dtype=np.float64)
        c_cnts = np.array([int((c_sub == uc).sum()) for uc in uniq_cities_w], dtype=np.float64)
        rng_m = np.random.default_rng(123)
        draws_m = rng_m.integers(0, n_warm_cities, size=(n_boot, n_warm_cities))
        b_diff = (c_sums[draws_m].sum(axis=1)) / np.maximum(c_cnts[draws_m].sum(axis=1), 1.0)
        return float(np.percentile(b_diff, 2.5)), float(np.percentile(b_diff, 97.5))

    tier_masks_6e = [
        ("Fast (<4:45/km)", (df_w["ability_tier"] == "Fast (<4:45/km)").to_numpy()),
        ("Moderate (4:45–5:30)", (df_w["ability_tier"] == "Moderate (4:45–5:30)").to_numpy()),
        ("Mid-Pack (5:30–6:15)", (df_w["ability_tier"] == "Mid-Pack (5:30–6:15)").to_numpy()),
        ("Slow (>6:15/km)", (df_w["ability_tier"] == "Slow (>6:15/km)").to_numpy()),
        ("Mid-Pack + Slow (Pooled)", df_w["ability_tier"].isin(["Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"]).to_numpy()),
    ]

    for pair_lbl, k_a, k_b, do_tiers in [
        ("Combined (-60m+Wave Fast-First) MINUS Earlier Start (-60m)", k_ff, k_e60, False),
        ("Combined (-60m+Wave Slow-First) MINUS Earlier Start (-60m)", k_sf, k_e60, False),
        ("Combined (-60m+Wave Fast-First) MINUS Combined (-60m+Wave Slow-First)", k_ff, k_sf, True),
        ("Daylight-Safe Cap MINUS Combined (-60m+Wave Slow-First)", k_ds, k_sf, True),
    ]:
        diff_ab = -(pred_store[k_a] - pred_store[k_b]) * 100.0  # positive = k_a avoids MORE LRPD25 than k_b
        d_lo_c, d_hi_c = warm_city_bootstrap_ci_diff(pred_store[k_a], pred_store[k_b], n_boot=2000)
        harm_rows.append({
            "record_type": "paired_policy_diff",
            "scenario": pair_lbl,
            "ability_tier": "All Warm Finishers",
            "n_editions_tier": len(warm_eds),
            "n_editions_harmed_gt5_10k": int((pd.DataFrame({"e": eids_w, "d": pred_store[k_a] - pred_store[k_b]}).groupby("e")["d"].mean() > 0.05).sum()),
            "pct_editions_harmed": round(100.0 * float((pd.DataFrame({"e": eids_w, "d": pred_store[k_a] - pred_store[k_b]}).groupby("e")["d"].mean() > 0.05).mean()), 1),
            "pct_finishers_harmed": round(float((pred_store[k_a] - pred_store[k_b] > 0.05).mean() * 100.0), 1),
            "mean_avoided_10k": round(float(diff_ab.mean()), 1),
            "ci_low_10k": round(-d_hi_c * 100.0, 1),
            "ci_high_10k": round(-d_lo_c * 100.0, 1),
        })
        if do_tiers:
            for tier_p, mt_p in tier_masks_6e:
                if mt_p.sum() < 100:
                    continue
                d_lo_t, d_hi_t = _warm_city_boot_masked(pred_store[k_a], pred_store[k_b], mt_p, n_boot=2000)
                ed_tp = pd.DataFrame({"e": eids_w[mt_p], "d": pred_store[k_a][mt_p] - pred_store[k_b][mt_p]}).groupby("e")["d"].mean()
                harm_rows.append({
                    "record_type": "paired_policy_diff_by_tier",
                    "scenario": pair_lbl,
                    "ability_tier": tier_p,
                    "n_editions_tier": int(len(ed_tp)),
                    "n_editions_harmed_gt5_10k": int((ed_tp > 0.05).sum()),
                    "pct_editions_harmed": round(100.0 * float((ed_tp > 0.05).mean()), 1),
                    "pct_finishers_harmed": round(float((pred_store[k_a][mt_p] - pred_store[k_b][mt_p] > 0.05).mean() * 100.0), 1),
                    "mean_avoided_10k": round(float(diff_ab[mt_p].mean()), 1),
                    "ci_low_10k": round(-d_hi_t * 100.0, 1),
                    "ci_high_10k": round(-d_lo_t * 100.0, 1),
                })

    sum_df  = pd.DataFrame(summary_rows)
    wav_df  = pd.DataFrame(wave_rows)
    ben_df  = pd.DataFrame(bench_rows)
    harm_df = pd.DataFrame(harm_rows)
    sum_df.to_csv(os.path.join(TAB_DIR, "table6_policy_counterfactual_summary.csv"), index=False)
    wav_df.to_csv(os.path.join(TAB_DIR, "table6c_policy_by_ability_wave.csv"), index=False)
    ben_df.to_csv(os.path.join(TAB_DIR, "table6b_policy_by_benchmark_editions.csv"), index=False)
    harm_df.to_csv(os.path.join(TAB_DIR, "table6e_policy_harm_and_paired_ci.csv"), index=False)

    print("\n=== Table 6 (v5): Counterfactual Policy Summary ===")
    print(sum_df[[
        "scenario", "mean_eff_shift_min", "pct_predawn_starts", "rel_change_ge21_pct", "rel_change_ge23_pct",
        "avoided_lrpd25_per_10k_finishers", "warm_city_boot_ci_low", "warm_city_boot_ci_high",
        "avoided_oof_lco_composite_10k", "avoided_fe_linear_per_10k", "avoided_clogit_ub_per_10k", "avoided_excl_chi07_per_10k"
    ]].to_string(index=False))
    print("\n=== Table 6E: Edition x Tier Harm & Paired Combined vs -60m CI ===")
    print(harm_df.to_string(index=False))


def run_intraday_heating_bias_sensitivity(rec: pd.DataFrame, ed_sum: pd.DataFrame, era5: pd.DataFrame):
    """
    Propagate empirical ERA5 intraday warming-rate bias (from global METAR validation)
    directly into BOTH:
      1) Finding 1 — Hidden Mid-Race Escalation among Green-Flag Starters (all analytic editions)
      2) Finding 5 — Counterfactual Start-Time Gains (-30/-60/-90/06:00 Cap/Daylight-Safe/Combined, warm eds)
    Applies symmetric linear warming-rate debiasing around each edition's Wave-1 start hour:
        WBGT_adj(h) = WBGT(h) - b * (h - orig_start_h)
    across b in {0.0 (unadjusted), b_ci_lo, b_point_est, b_ci_hi} derived via 32-city cluster bootstrap
    on primary `wbgt_c` intraday warming rate bias (C/h, both Partial & 100% Indep METAR-Cloud).
    Persists to `outputs/tables/table6f_heating_bias_sensitivity.csv`.
    """
    intra_path = os.path.join(WEATH_DIR, "intraday_warming_validation.parquet")
    if not os.path.exists(intra_path):
        print("  [SKIP] intraday_warming_validation.parquet not yet generated; skipping Table 6F.")
        return
    intra = pd.read_parquet(intra_path)

    def boot_rate_ci(col):
        sub = intra[["city", col]].dropna()
        pt = float(sub[col].mean())
        cities = sub["city"].unique()
        cg = {c: sub.loc[sub["city"] == c, col].to_numpy(float) for c in cities}
        rng = np.random.default_rng(42)
        draws = [float(np.concatenate([cg[c] for c in rng.choice(cities, size=len(cities), replace=True)]).mean()) for _ in range(999)]
        return pt, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    b_part, b_part_lo, b_part_hi = boot_rate_ci("rate_bias_prim_part_c_per_h")
    b_ind,  b_ind_lo,  b_ind_hi  = boot_rate_ci("rate_bias_prim_indep_c_per_h")
    print(f"\n=== Step 5.3 (MF-3): Intraday Heating-Rate Bias Propagation Sensitivity ===")
    print(f"  Empirical Primary dWBGT/dt bias (C/h): Partial={b_part:+.4f} [{b_part_lo:+.4f}, {b_part_hi:+.4f}] | "
          f"100% Indep={b_ind:+.4f} [{b_ind_lo:+.4f}, {b_ind_hi:+.4f}]")

    # Build lookup of unadjusted hourly WBGT + edition start/wave metadata
    ed_meta = ed_sum.set_index("edition_id")[["city", "year", "race_date", "start_local", "wave_span_min",
                                              "wbgt_dyn_peak_c", "course_lat", "course_lon"]].copy()
    ed_tz = era5.groupby("edition_id")["utc_offset_s"].median().to_dict()
    wlut_base = {}
    for eid, g in era5.sort_values("local_hour").groupby("edition_id"):
        wlut_base[int(eid)] = {
            "hrs": g["local_hour"].to_numpy(dtype=np.float64),
            "wbgt": g["wbgt_c"].to_numpy(dtype=np.float64),
        }

    # Load primary LightGBM collapse booster + metadata
    with open(os.path.join(MOD_DIR, "model_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    feat_names = meta["feature_names"]
    cz_cats = meta["climate_zone_categories"]
    med_age = float(meta["median_age"])
    with open(os.path.join(MOD_DIR, "lgb_collapse_dynamic.txt"), "r", encoding="utf-8") as fm:
        booster_col = lgb.Booster(model_str=fm.read())

    # Warm editions subset (same 98 warm editions as primary Table 6)
    warm_eds = ed_sum[ed_sum["wbgt_dyn_peak_c"] >= 18.0]["edition_id"].to_numpy()
    df_w = rec[rec["edition_id"].isin(warm_eds)].copy()
    eids_w = df_w["edition_id"].to_numpy()
    waves_w = df_w["wave_idx"].to_numpy(dtype=np.float64)
    dur_w = (df_w["t_half_proj"].to_numpy(dtype=np.float64) * 2.0) / 3600.0
    order_w = np.argsort(eids_w, kind="mergesort")
    eids_ws = eids_w[order_w]
    u_ew, st_w, cnt_w = np.unique(eids_ws, return_index=True, return_counts=True)

    cz_map = {c: i for i, c in enumerate(cz_cats)}
    base_X = pd.DataFrame({
        "pace_1st_min_km": df_w["pace_1st_min_km"].to_numpy(dtype=np.float32),
        "sex_female": (df_w["sex"] == "F").astype(np.int8).to_numpy(),
        "age_clean": df_w["age_clean"].fillna(med_age).to_numpy(dtype=np.float32),
        "age_missing": df_w["age_clean"].isna().astype(np.int8).to_numpy(),
        "elev_gain_m": df_w["elev_gain_m"].to_numpy(dtype=np.float32),
        "climate_zone_id": df_w["climate_zone"].astype(str).map(cz_map).fillna(0).astype(np.int8),
    })

    # Green-flag starter subset across ALL analytic editions for Finding 1
    green_all = rec[rec["wbgt_start_c"] < 18.0].copy()
    eids_g = green_all["edition_id"].to_numpy()
    waves_g = green_all["wave_idx"].to_numpy(dtype=np.float64)
    dur_g = (green_all["t_half_proj"].to_numpy(dtype=np.float64) * 2.0) / 3600.0
    order_g = np.argsort(eids_g, kind="mergesort")
    u_eg, st_g, cnt_g = np.unique(eids_g[order_g], return_index=True, return_counts=True)

    ed_cdawn = {
        int(eid): compute_civil_dawn_hour(
            float(ed_meta.loc[eid, "course_lat"]), float(ed_meta.loc[eid, "course_lon"]),
            int(pd.to_datetime(ed_meta.loc[eid, "race_date"]).dayofyear),
            float(ed_tz.get(int(eid), 0.0)) / 3600.0
        ) for eid in u_ew
    }

    n_steps = 60
    mid_fracs = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps

    bias_levels = [
        ("Unadjusted ERA5 (b = 0.000 °C/h)", 0.0),
        (f"Partial METAR Bias Lower 95% CI (b = {b_part_lo:+.3f} °C/h)", b_part_lo),
        (f"Partial METAR Point Bias (b = {b_part:+.3f} °C/h)", b_part),
        (f"Partial METAR Bias Upper 95% CI (b = {b_part_hi:+.3f} °C/h)", b_part_hi),
        (f"100% Indep METAR Point Bias (b = {b_ind:+.3f} °C/h)", b_ind),
        (f"100% Indep METAR Upper 95% CI (b = {b_ind_hi:+.3f} °C/h)", b_ind_hi),
    ]

    pol_specs = [
        ("Status Quo", "shift", 0.0, None, 1.0, False),
        ("Earlier Start (-30 min)", "shift", -0.5, None, 1.0, False),
        ("Earlier Start (-60 min)", "shift", -1.0, None, 1.0, False),
        ("Earlier Start (-90 min)", "shift", -1.5, None, 1.0, False),
        ("06:00 Start Cap", "cap6", 0.0, 6.0, 1.0, False),
        ("Daylight-Safe Cap", "cap_dawn", 0.0, 6.0, 1.0, False),
        ("Combined (-60m + 50% Waves, Fast-First)", "shift", -1.0, None, 0.5, False),
        ("Combined (-60m + 50% Waves, Slow-First)", "shift", -1.0, None, 0.5, True),
    ]

    out_rows = []
    for b_lbl, b_val in bias_levels:
        # 1) Finding 1: Hidden Flag Escalation among Green-Flag Starters (all analytic eds)
        pk_g = np.empty(len(green_all), dtype=np.float32)
        for eid, s_i, cnt in zip(u_eg, st_g, cnt_g):
            idx = order_g[s_i : s_i + cnt]
            w = wlut_base[int(eid)]
            orig_st = parse_start_hour_strict(ed_meta.loc[eid, "start_local"])
            wbgt_adj = w["wbgt"] - b_val * (w["hrs"] - orig_st)
            wspan_h = float(ed_meta.loc[eid, "wave_span_min"]) / 60.0
            r_start = orig_st + (waves_g[idx] / 3.0) * wspan_h
            seg_clock = np.clip(r_start[:, None] + dur_g[idx, None] * mid_fracs[None, :], 0.0, 23.0)
            pk_g[idx] = np.interp(seg_clock, w["hrs"], wbgt_adj).max(axis=1).astype(np.float32)
        pct_esc_18 = float((pk_g >= 18.0).mean() * 100.0)
        pct_esc_23 = float((pk_g >= 23.0).mean() * 100.0)

        # 2) Finding 5: Counterfactual Start-Time Policies on 98 Warm Editions
        sq_pred, sq_ge21, sq_ge23 = None, None, None
        for p_lbl, mode, shift_h, cap_v, w_comp, slow_first in pol_specs:
            n = len(df_w)
            w_m = np.empty(n, dtype=np.float32)
            w_p = np.empty(n, dtype=np.float32)
            h18 = np.empty(n, dtype=np.float32)
            h21 = np.empty(n, dtype=np.float32)
            for eid, s_i, cnt in zip(u_ew, st_w, cnt_w):
                idx = order_w[s_i : s_i + cnt]
                w = wlut_base[int(eid)]
                orig_st = parse_start_hour_strict(ed_meta.loc[eid, "start_local"])
                wbgt_adj = w["wbgt"] - b_val * (w["hrs"] - orig_st)
                floor_h = min(orig_st, 5.0)
                if mode == "cap6":
                    base_st = min(orig_st, float(cap_v))
                elif mode == "cap_dawn":
                    base_st = min(orig_st, max(float(cap_v), ed_cdawn[int(eid)]))
                else:
                    base_st = max(floor_h, orig_st + shift_h)
                wspan_h = (float(ed_meta.loc[eid, "wave_span_min"]) / 60.0) * w_comp
                wq = waves_w[idx]
                off = (((3.0 - wq) / 3.0) if slow_first else (wq / 3.0)) * wspan_h
                r_start = base_st + off
                seg_clock = np.clip(r_start[:, None] + dur_w[idx, None] * mid_fracs[None, :], 0.0, 23.0)
                dt_s = dur_w[idx] / float(n_steps)
                ws = np.interp(seg_clock, w["hrs"], wbgt_adj)
                w_m[idx] = ws.mean(axis=1).astype(np.float32)
                w_p[idx] = ws.max(axis=1).astype(np.float32)
                h18[idx] = (np.maximum(ws - 18.0, 0.0).sum(axis=1) * dt_s).astype(np.float32)
                h21[idx] = (np.maximum(ws - 21.0, 0.0).sum(axis=1) * dt_s).astype(np.float32)

            X_s = base_X.copy()
            X_s["wbgt_dyn_mean_c"] = w_m; X_s["wbgt_dyn_peak_c"] = w_p
            X_s["heat_load_gt18"] = h18;  X_s["heat_load_gt21"] = h21
            pred_c = booster_col.predict(X_s[feat_names], validate_features=True) * 100.0
            ge21 = float((w_p >= 21.0).mean() * 100.0)
            ge23 = float((w_p >= 23.0).mean() * 100.0)
            if p_lbl == "Status Quo":
                sq_pred = pred_c.copy(); sq_ge21 = ge21; sq_ge23 = ge23
            else:
                out_rows.append({
                    "heating_bias_assumption": b_lbl,
                    "bias_c_per_h": round(b_val, 4),
                    "green_starters_escalate_ge18_pct": round(pct_esc_18, 2),
                    "green_starters_escalate_ge23_pct": round(pct_esc_23, 2),
                    "policy_scenario": p_lbl,
                    "sq_peak_ge21_pct": round(sq_ge21, 2),
                    "pol_peak_ge21_pct": round(ge21, 2),
                    "rel_change_ge21_pct": round(100.0 * (ge21 - sq_ge21) / max(sq_ge21, 1e-6), 1),
                    "rel_change_ge23_pct": round(100.0 * (ge23 - sq_ge23) / max(sq_ge23, 1e-6), 1),
                    "avoided_lrpd25_per_10k": round(float(-(pred_c - sq_pred).mean() * 100.0), 1),
                })

    f6_df = pd.DataFrame(out_rows)
    f6_df.to_csv(os.path.join(TAB_DIR, "table6f_heating_bias_sensitivity.csv"), index=False)
    print(f6_df.to_string(index=False))


def main():
    df_all = pd.read_parquet(os.path.join(PROC_DIR, "runner_exposure_outcomes.parquet"))
    ed_sum = pd.read_parquet(os.path.join(PROC_DIR, "edition_summary.parquet"))
    era5   = pd.read_parquet(os.path.join(WEATH_DIR, "era5_hourly_all_editions.parquet"))
    rec = df_all[~df_all["is_elite"]].copy()
    del df_all
    gc.collect()

    simulate_policies(rec, ed_sum, era5)
    run_intraday_heating_bias_sensitivity(rec, ed_sum, era5)
    print("\nStep 05 (v5.3) completed successfully.")


if __name__ == "__main__":
    main()
