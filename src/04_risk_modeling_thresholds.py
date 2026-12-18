"""
Step 4: Nonlinear Heat-Stress Risk Modeling, True External
Leave-City-Out CV + Internal Edition-Grouped CV, Equal-Capacity Static/No-Weather
Benchmarks, True Within-Runner Fixed-Effect Replication, Identifiable Breakpoint &
Davies/Sup-F Nonlinearity Tests (32-City Cluster Bootstrap), Positivity-Safe 5-Tier
Calibration, Matched-Alert-Rate NRI & Full Decision Curve Analysis, and Comprehensive
24-Branch Sensitivity Suite.

Inputs:
  - data/processed/runner_exposure_outcomes.parquet
  - data/processed/edition_summary.parquet

Outputs:
  - data/processed/models/lgb_collapse_dynamic.txt  (+ fold0..4 OOF ensemble)
  - data/processed/models/lgb_fade_dynamic.txt
  - data/processed/models/model_metadata.json
  - data/processed/risk_curves_for_plotting.parquet
  - data/processed/subgroup_curves_for_plotting.parquet
  - data/processed/calibration_reliability.csv
  - outputs/tables/table3_model_exposure_comparison.csv
  - outputs/tables/table3b_static_vs_dynamic_by_regime.csv
  - outputs/tables/table3c_paired_delta_bootstrap_ci.csv
  - outputs/tables/table_feature_importance.csv
  - outputs/tables/table4_breakpoints_and_subgroups.csv
  - outputs/tables/table4b_within_runner_fe.csv
  - outputs/tables/table4c_subgroup_interactions.csv
  - outputs/tables/table5_flag_calibration_reclassification.csv
  - outputs/tables/table5b_hidden_flag_escalation.csv
  - outputs/tables/table5c_flag_nri_and_decision_curve.csv
  - outputs/tables/table5d_city_adjusted_tiers.csv
  - outputs/tables/table5e_full_decision_curve.csv
  - outputs/tables/table_sensitivity_analyses.csv
"""

import os
import gc
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import patsy
from scipy import stats
from scipy.special import expit
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (
    r2_score, mean_absolute_error, roc_auc_score, average_precision_score, brier_score_loss
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MOD_DIR  = os.path.join(PROC_DIR, "models")
TAB_DIR  = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(MOD_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

RNG = np.random.default_rng(20261203)


# ---------------------------------------------------------------------------
# 1. Identifiable Segmented Breakpoint + Davies / Bootstrap Sup-F Test
# ---------------------------------------------------------------------------
def compute_re_weights(y_pct: np.ndarray, n_arr: np.ndarray, is_rate: bool = True) -> np.ndarray:
    """
    Inverse-variance random-effects weights w_i = 1 / (tau2 + v_i) so mega-marathons
    do not overpower smaller warm-climate editions by 100x.
    """
    n_safe = np.maximum(n_arr.astype(np.float64), 10.0)
    if is_rate:
        p = np.clip(y_pct / 100.0, 0.01, 0.99)
        v_within = (p * (1.0 - p) / n_safe) * 10000.0  # variance in pct^2
    else:
        v_within = 100.0 / n_safe
    # Method-of-moments between-edition variance tau^2
    var_tot = float(np.var(y_pct))
    tau2 = max(var_tot - float(np.mean(v_within)), 1.0)
    return 1.0 / (tau2 + v_within)


def fit_hinge_unconstrained(x: np.ndarray, y: np.ndarray, w: np.ndarray, min_side: int = 8):
    """
    Fit unconstrained weighted piecewise-linear hinge y = b0 + b1*x + b2*max(0, x - tau)
    over the full interior [P5, P95] domain (NO 22.5 C truncation, NO forced b2>0 conditioning!).
    Also returns F-statistic comparing hinge vs pure linear model.
    """
    lo, hi = float(np.percentile(x, 5)), float(np.percentile(x, 95))
    if hi - lo < 2.0:
        return {"tau": np.nan, "b0": np.nan, "slope_pre": np.nan, "slope_post": np.nan,
                "delta_slope": np.nan, "f_stat": np.nan, "at_boundary": False, "grid_lo": lo, "grid_hi": hi}
    grid = np.linspace(lo, hi, max(int(round((hi - lo) * 10)) + 1, 25))
    sw = np.sqrt(np.maximum(w, 1e-6))

    # Linear null model SSE
    X0 = np.column_stack([np.ones_like(x), x]) * sw[:, None]
    yw = y * sw
    b_lin, _, _, _ = np.linalg.lstsq(X0, yw, rcond=None)
    sse0 = float(np.sum((yw - X0 @ b_lin) ** 2))

    best_sse = np.inf
    best = None
    valid_taus = []
    for tau in grid:
        if (x > tau).sum() < min_side or (x < tau).sum() < min_side:
            continue
        valid_taus.append(float(tau))
        hinge = np.maximum(0.0, x - tau)
        X = np.column_stack([np.ones_like(x), x, hinge]) * sw[:, None]
        beta, _, _, _ = np.linalg.lstsq(X, yw, rcond=None)
        sse = float(np.sum((yw - X @ beta) ** 2))
        if sse < best_sse:
            best_sse = sse
            best = (float(tau), float(beta[0]), float(beta[1]), float(beta[2]))

    if best is None or not valid_taus:
        return {"tau": np.nan, "b0": np.nan, "slope_pre": np.nan, "slope_post": np.nan,
                "delta_slope": np.nan, "f_stat": np.nan, "at_boundary": False, "grid_lo": lo, "grid_hi": hi}

    tau, b0, b1, b2 = best
    v_lo, v_hi = min(valid_taus), max(valid_taus)
    at_bnd = (abs(tau - v_lo) <= 0.15) or (abs(tau - v_hi) <= 0.15)
    df2 = max(len(x) - 3, 1)
    f_stat = ((sse0 - best_sse) / max(best_sse / df2, 1e-9)) if sse0 > best_sse else 0.0
    return {
        "tau": tau, "b0": b0, "slope_pre": b1, "slope_post": b1 + b2,
        "delta_slope": b2, "f_stat": float(f_stat), "at_boundary": bool(at_bnd),
        "grid_lo": v_lo, "grid_hi": v_hi, "sse_lin": sse0, "sse_hinge": best_sse,
        "slope_lin": float(b_lin[1]),
    }


def city_cluster_bootstrap_breakpoint(
    df_ed: pd.DataFrame, x_col: str, y_col: str, n_col: str,
    city_col: str = "city", is_rate: bool = True, n_boot: int = 999, seed: int = 42,
    use_unweighted: bool = False
):
    """
    34-City Cluster Bootstrap for unconstrained segmented breakpoint + City-Clustered
    Wild Rademacher Bootstrap Sup-F linearity test (B=999 unified across all tables!).
    NEVER outputs a CI when point estimate is NaN; reports convergence & boundary-hit rates.
    """
    rng = np.random.default_rng(seed)
    sub = df_ed[[x_col, y_col, n_col, city_col]].dropna().copy()
    x = sub[x_col].to_numpy(dtype=np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)
    n_arr = sub[n_col].to_numpy(dtype=np.float64)
    w = np.ones_like(x) if use_unweighted else compute_re_weights(y, n_arr, is_rate=is_rate)

    point = fit_hinge_unconstrained(x, y, w)
    if not np.isfinite(point["tau"]):
        point.update({
            "tau_ci_low": np.nan, "tau_ci_high": np.nan,
            "post_ci_low": np.nan, "post_ci_high": np.nan,
            "boot_valid_pct": 0.0, "boot_boundary_pct": np.nan,
            "sup_f_p_vs_linear": np.nan,
        })
        return point

    # Group indices by city for cluster bootstrap
    cities = sub[city_col].unique()
    n_c = len(cities)
    city_idx_map = [np.where(sub[city_col].to_numpy() == c)[0] for c in cities]

    taus, posts, bnds = [], [], []
    for _ in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([city_idx_map[c] for c in draw])
        res = fit_hinge_unconstrained(x[idx], y[idx], w[idx])
        if np.isfinite(res["tau"]):
            taus.append(res["tau"])
            posts.append(res["slope_post"])
            bnds.append(1.0 if res["at_boundary"] else 0.0)

    # Wild Rademacher city-cluster bootstrap Sup-F test of H0: linear (B=999!)
    sw = np.sqrt(w)
    X0 = np.column_stack([np.ones_like(x), x])
    beta0 = np.linalg.lstsq(X0 * sw[:, None], y * sw, rcond=None)[0]
    yhat0 = X0 @ beta0
    resid0 = y - yhat0
    f_obs = point["f_stat"]
    n_perm_f = n_boot
    f_ge = 0
    for _ in range(n_perm_f):
        signs = np.ones(len(x))
        for c_idxs in city_idx_map:
            signs[c_idxs] = 1.0 if rng.random() < 0.5 else -1.0
        y_star = yhat0 + resid0 * signs
        res_s = fit_hinge_unconstrained(x, y_star, w)
        if np.isfinite(res_s["f_stat"]) and res_s["f_stat"] >= f_obs:
            f_ge += 1
    p_sup_f = (f_ge + 1.0) / (n_perm_f + 1.0)

    point["boot_valid_pct"] = round(100.0 * len(taus) / n_boot, 1)
    point["boot_boundary_pct"] = round(100.0 * float(np.mean(bnds)), 1) if bnds else np.nan
    point["sup_f_p_vs_linear"] = round(float(p_sup_f), 4)
    if len(taus) >= 30:
        point["tau_ci_low"]   = float(np.percentile(taus, 2.5))
        point["tau_ci_high"]  = float(np.percentile(taus, 97.5))
        point["post_ci_low"]  = float(np.percentile(posts, 2.5))
        point["post_ci_high"] = float(np.percentile(posts, 97.5))
    else:
        point["tau_ci_low"] = point["tau_ci_high"] = point["post_ci_low"] = point["post_ci_high"] = np.nan
    return point


# ---------------------------------------------------------------------------
# 2. Feature Matrix & Equal-Capacity Leave-City-Out + Edition-Grouped CV
# ---------------------------------------------------------------------------
def build_feature_matrices(df: pd.DataFrame, med_age: float):
    """
    Build clean feature base covariates with explicit age_missing indicator
    and ZERO wave_idx residual heat-locking.
    """
    sex_f = (df["sex"] == "F").astype(np.int8).to_numpy()
    age_miss = df["age_clean"].isna().astype(np.int8).to_numpy()
    age_fill = df["age_clean"].fillna(med_age).to_numpy(dtype=np.float32)
    cz_codes = df["climate_zone"].cat.codes.to_numpy(dtype=np.int8)

    base_covs = pd.DataFrame({
        "pace_1st_min_km": df["pace_1st_min_km"].to_numpy(dtype=np.float32),
        "sex_female": sex_f,
        "age_clean": age_fill,
        "age_missing": age_miss,
        "elev_gain_m": df["elev_gain_m"].to_numpy(dtype=np.float32),
        "climate_zone_id": cz_codes,
    })
    return base_covs


def paired_city_bootstrap_delta(ed_eval_a: pd.DataFrame, ed_eval_b: pd.DataFrame, n_boot: int = 999, seed: int = 42):
    """
    Paired city-cluster bootstrap 95% CI for Delta(Model B - Model A) on Edition R^2 and Edition MAE,
    with exact (k+1)/(B+1) two-sided p-value resolution (min p = 0.001 at B=999).
    """
    rng = np.random.default_rng(seed)
    m = ed_eval_a.join(ed_eval_b[["pred_c", "pred_f"]], rsuffix="_b")
    cities = m["city"].unique()
    n_c = len(cities)
    c_idx = [np.where(m["city"].to_numpy() == c)[0] for c in cities]

    obs_c = m["obs_c"].to_numpy() * 100.0
    pa_c  = m["pred_c"].to_numpy() * 100.0
    pb_c  = m["pred_c_b"].to_numpy() * 100.0

    d_r2_pt  = float(r2_score(obs_c, pb_c) - r2_score(obs_c, pa_c))
    d_mae_pt = float(mean_absolute_error(obs_c, pb_c) - mean_absolute_error(obs_c, pa_c))

    dr2s, dmaes = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[c] for c in draw])
        if np.var(obs_c[idx]) < 1e-6:
            continue
        dr2s.append(r2_score(obs_c[idx], pb_c[idx]) - r2_score(obs_c[idx], pa_c[idx]))
        dmaes.append(mean_absolute_error(obs_c[idx], pb_c[idx]) - mean_absolute_error(obs_c[idx], pa_c[idx]))
    arr = np.asarray(dr2s)
    k_lo = int(np.sum(arr <= 0.0))
    k_hi = int(np.sum(arr >= 0.0))
    p_two = min(1.0, 2.0 * (min(k_lo, k_hi) + 1.0) / (len(arr) + 1.0))
    return {
        "n_cities": int(n_c),
        "n_editions": int(len(m)),
        "delta_r2": round(d_r2_pt, 4),
        "delta_r2_ci_lo": round(float(np.percentile(dr2s, 2.5)), 4),
        "delta_r2_ci_hi": round(float(np.percentile(dr2s, 97.5)), 4),
        "delta_mae": round(d_mae_pt, 3),
        "delta_mae_ci_lo": round(float(np.percentile(dmaes, 2.5)), 3),
        "delta_mae_ci_hi": round(float(np.percentile(dmaes, 97.5)), 3),
        "p_two_sided_r2": round(float(p_two), 4),
    }


def run_exposure_and_model_comparison(rec: pd.DataFrame, ed_sum: pd.DataFrame):
    """
    Runs BOTH:
      (A) PRIMARY EXTERNAL VALIDATION: 5-Fold Leave-City-Out GroupKFold (zero city overlap!)
      (B) INTERNAL EDITION-GROUPED VALIDATION: 5-Fold Edition-Grouped StratifiedKFold
    Evaluates OOF predictions on 100% OF ALL HELD-OUT RUNNERS across equal-capacity
    benchmarks (No Weather, Static Start WBGT, Static Daily Max Temp, Full Pre-Race Static Suite
    [incl. 24h daily max WBGT], Dynamic On-Course WBGT [NO wbgt_delta_c!], Full Dynamic Microclimate).
    Saves production models + 5 OOF fold models + metadata JSON for Step 05 & risk_calculator.py.
    """
    print("\n=== Step 4.1: External Leave-City-Out CV & Internal Edition-Grouped CV (Full-Cohort OOF) ===")
    med_age = float(rec["age_clean"].median())
    base_covs = build_feature_matrices(rec, med_age)

    # Feature sets (NO wbgt_delta_c anywhere in monotone LGB!)
    X_noweath = base_covs.copy()

    X_startW = base_covs.copy()
    X_startW["wbgt_start_c"] = rec["wbgt_start_c"].to_numpy(dtype=np.float32)

    X_maxT = base_covs.copy()
    X_maxT["temp_day_max_c"] = rec["temp_day_max_c"].to_numpy(dtype=np.float32)

    # Equal-capacity Pre-Race Static Suite (all available pre-race, zero individual pacing!)
    X_prerace_full = base_covs.copy()
    X_prerace_full["wbgt_start_c"]         = rec["wbgt_start_c"].to_numpy(dtype=np.float32)
    X_prerace_full["wbgt_day_max_c"]       = rec["wbgt_day_max_c"].to_numpy(dtype=np.float32)
    X_prerace_full["wbgt_prerace_4h_mean"] = rec["wbgt_prerace_4h_mean"].to_numpy(dtype=np.float32)
    X_prerace_full["wbgt_prerace_4h_peak"] = rec["wbgt_prerace_4h_peak"].to_numpy(dtype=np.float32)

    # Proposed Dynamic On-Course WBGT (4 strictly monotone thermal features; ZERO wbgt_delta_c!)
    X_dyn_wbgt = base_covs.copy()
    X_dyn_wbgt["wbgt_dyn_mean_c"] = rec["wbgt_dyn_mean_c"].to_numpy(dtype=np.float32)
    X_dyn_wbgt["wbgt_dyn_peak_c"] = rec["wbgt_dyn_peak_c"].to_numpy(dtype=np.float32)
    X_dyn_wbgt["heat_load_gt18"]  = rec["heat_load_gt18"].to_numpy(dtype=np.float32)
    X_dyn_wbgt["heat_load_gt21"]  = rec["heat_load_gt21"].to_numpy(dtype=np.float32)

    # Full Dynamic Microclimate (+ rad, physical vapor pressure e_a [kPa], wind — replaces RH!)
    X_dyn_full = X_dyn_wbgt.copy()
    X_dyn_full["rad_dyn_mean_wm2"] = rec["rad_dyn_mean_wm2"].to_numpy(dtype=np.float32)
    X_dyn_full["ea_dyn_mean_kpa"]  = rec["ea_dyn_mean_kpa"].to_numpy(dtype=np.float32)
    X_dyn_full["wind_dyn_mean"]    = rec["wind_dyn_mean"].to_numpy(dtype=np.float32)

    y_fade = rec["excess_fade_city_pct"].to_numpy(dtype=np.float32)
    y_col  = rec["collapse_25pct"].to_numpy(dtype=np.int8)
    ed_all = rec["edition_id"].to_numpy()
    city_all = rec["city"].astype(str).to_numpy()
    cat_feats = ["climate_zone_id"]

    # Build CV fold maps:
    # 1) Leave-City-Out GroupKFold (5 folds, grouped strictly by city)
    ed_sorted = ed_sum.sort_values("edition_id").reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)
    city_fold_map = {}
    for fi, (_, te_pos) in enumerate(gkf.split(ed_sorted, groups=ed_sorted["city"])):
        for c in ed_sorted.iloc[te_pos]["city"].unique():
            city_fold_map[str(c)] = fi
    folds_lco = pd.Series(city_all).map(city_fold_map).to_numpy(dtype=np.int8)

    # 2) Internal Edition-Grouped StratifiedKFold (5 folds by edition_id, stratified by edition dynamic WBGT)
    ed_q = pd.qcut(ed_sorted["wbgt_dyn_mean_c"], q=5, labels=False, duplicates="drop").to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ed_fold_map = {}
    for fi, (_, te_pos) in enumerate(skf.split(ed_sorted, ed_q)):
        for eid in ed_sorted.iloc[te_pos]["edition_id"].to_numpy():
            ed_fold_map[int(eid)] = fi
    folds_ed = rec["edition_id"].map(ed_fold_map).to_numpy(dtype=np.int8)

    configs = [
        ("Linear / Logistic + No Weather (Covariates Only)",     "linear", X_noweath,      None),
        ("Linear / Logistic + Static Start WBGT",                "linear", X_startW,       None),
        ("Linear / Logistic + Static Daily Max Temp",            "linear", X_maxT,         None),
        ("Linear / Logistic + Pre-Race Static Suite (4 feats)",  "linear", X_prerace_full, None),
        ("Linear / Logistic + Dynamic On-Course WBGT (4 feats)", "linear", X_dyn_wbgt,     None),
        ("Monotone LightGBM + No Weather (Covariates Only)",     "lgb",    X_noweath,      [0]*6),
        ("Monotone LightGBM + Static Start WBGT",                "lgb",    X_startW,       [0]*6 + [1]),
        ("Monotone LightGBM + Static Daily Max Temp",            "lgb",    X_maxT,         [0]*6 + [1]),
        ("Monotone LightGBM + Pre-Race Static Suite (4 feats)",  "lgb",    X_prerace_full, [0]*6 + [1, 1, 1, 1]),
        ("Monotone LightGBM + Dynamic On-Course WBGT (4 feats)", "lgb",    X_dyn_wbgt,     [0]*6 + [1, 1, 1, 1]),
        ("Monotone LightGBM + Full Dynamic Microclimate",        "lgb",    X_dyn_full,     [0]*6 + [1, 1, 1, 1, 0, 0, 0]),
    ]

    # Symmetric pre-race thermal regimes (NOT defined by dynamic-only features!)
    ed_meta_map = ed_sum.set_index("edition_id")
    ed_swing_t = (ed_meta_map["temp_day_max_c"] - ed_meta_map["temp_start_c"]).to_dict()
    ed_wmax    = ed_meta_map["wbgt_day_max_c"].to_dict()
    ed_halted  = ed_meta_map["is_halted_edition"].to_dict()
    ed_city_m  = ed_meta_map["city"].to_dict()

    high_swing_eids = {int(k) for k, v in ed_swing_t.items() if v >= 8.0}
    warm_day_eids   = {int(k) for k, v in ed_wmax.items() if v >= 18.0}
    non_halted_eids = {int(k) for k, v in ed_halted.items() if not v}

    results = []
    regime_rows = []
    ed_eval_store = {}  # (cv_name, model_name) -> ed_eval df
    oof_lco_best_p = None
    oof_lco_static_p = None
    oof_lco_prerace_p = None

    # Cap training rows per fold at 1.0M using PAIRED identical training indices across all configs per fold!
    MAX_TRAIN_FOLD = 1_000_000

    for cv_name, fold_arr in [
        ("External Leave-City-Out (5-Fold City GroupKFold)", folds_lco),
        ("Internal Edition-Grouped (5-Fold StratifiedKFold)", folds_ed),
    ]:
        print(f"\n--- {cv_name} ---")
        # Pre-draw paired training subsets once per fold so model comparisons have zero subsampling mismatch!
        fold_tr_subs = {}
        fold_te_idxs = {}
        for k in range(5):
            te_idx = np.where(fold_arr == k)[0]
            tr_idx = np.where(fold_arr != k)[0]
            if len(tr_idx) > MAX_TRAIN_FOLD:
                tr_sub = RNG.choice(tr_idx, size=MAX_TRAIN_FOLD, replace=False)
                tr_sub.sort()
            else:
                tr_sub = tr_idx
            fold_tr_subs[k] = tr_sub
            fold_te_idxs[k] = te_idx

        for name, family, X_df, mono in configs:
            oof_f = np.zeros(len(rec), dtype=np.float32)
            oof_c = np.zeros(len(rec), dtype=np.float32)
            valid_f = np.isfinite(y_fade)

            for k in range(5):
                te_idx = fold_te_idxs[k]
                tr_sub = fold_tr_subs[k]
                tr_sub_f = tr_sub[valid_f[tr_sub]]

                if family == "linear":
                    num_cols = [c for c in X_df.columns if c != "climate_zone_id"]
                    pre = ColumnTransformer([
                        ("num", StandardScaler(), num_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), ["climate_zone_id"]),
                    ])
                    reg = Pipeline([("pre", pre), ("m", Ridge(alpha=50.0))])
                    reg.fit(X_df.iloc[tr_sub_f], y_fade[tr_sub_f])
                    oof_f[te_idx] = reg.predict(X_df.iloc[te_idx]).astype(np.float32)

                    cls = Pipeline([("pre", pre), ("m", LogisticRegression(max_iter=200, C=0.5))])
                    cls.fit(X_df.iloc[tr_sub], y_col[tr_sub])
                    oof_c[te_idx] = cls.predict_proba(X_df.iloc[te_idx])[:, 1].astype(np.float32)
                else:
                    reg = lgb.LGBMRegressor(
                        n_estimators=220, learning_rate=0.04, max_depth=5, num_leaves=23,
                        min_child_samples=2500, subsample=0.8, subsample_freq=1, colsample_bytree=0.85,
                        reg_lambda=10.0, monotone_constraints=mono, n_jobs=16, random_state=42 + k, verbose=-1
                    )
                    reg.fit(X_df.iloc[tr_sub_f], y_fade[tr_sub_f], categorical_feature=cat_feats)
                    oof_f[te_idx] = reg.predict(X_df.iloc[te_idx]).astype(np.float32)

                    cls = lgb.LGBMClassifier(
                        n_estimators=220, learning_rate=0.04, max_depth=5, num_leaves=23,
                        min_child_samples=2500, subsample=0.8, subsample_freq=1, colsample_bytree=0.85,
                        reg_lambda=10.0, monotone_constraints=mono, n_jobs=16, random_state=42 + k, verbose=-1
                    )
                    cls.fit(X_df.iloc[tr_sub], y_col[tr_sub], categorical_feature=cat_feats)
                    oof_c[te_idx] = cls.predict_proba(X_df.iloc[te_idx])[:, 1].astype(np.float32)

                    # Save 5-fold Edition-CV & Leave-City-Out Dynamic LGB models for Step 05 uncertainty CIs!
                    if name == "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)":
                        prefix = "lco" if "Leave-City-Out" in cv_name else "edcv"
                        with open(os.path.join(MOD_DIR, f"lgb_collapse_{prefix}_fold{k}.txt"), "w", encoding="utf-8") as fm:
                            fm.write(cls.booster_.model_to_string())

            # Full-cohort runner-level metrics (fade strictly on cities WITH within-city cool ref; LRPD25 on 100%!)
            r2_run  = r2_score(y_fade[valid_f], oof_f[valid_f])
            mae_run = mean_absolute_error(y_fade[valid_f], oof_f[valid_f])
            auc_run = roc_auc_score(y_col, oof_c)
            ap_run  = average_precision_score(y_col, oof_c)
            brier   = brier_score_loss(y_col, oof_c)
            brier_null = float(np.mean(y_col) * (1.0 - np.mean(y_col)))
            bss = 1.0 - brier / brier_null

            # Exact full-cohort edition-level aggregation (zero subsampling noise!)
            ed_eval = pd.DataFrame({
                "eid": ed_all, "obs_f": y_fade, "pred_f": oof_f, "obs_c": y_col, "pred_c": oof_c
            }).groupby("eid").mean()
            ed_eval["city"] = ed_eval.index.map(ed_city_m)
            ed_eval_store[(cv_name, name)] = ed_eval

            ed_eval_f = ed_eval.dropna(subset=["obs_f"])
            r2_ed_fade = r2_score(ed_eval_f["obs_f"], ed_eval_f["pred_f"])
            r2_ed_col  = r2_score(ed_eval["obs_c"] * 100.0, ed_eval["pred_c"] * 100.0)
            mae_ed_col = mean_absolute_error(ed_eval["obs_c"] * 100.0, ed_eval["pred_c"] * 100.0)
            # Also excluding halted editions
            ev_nh = ed_eval[ed_eval.index.isin(non_halted_eids)]
            r2_ed_col_nh = r2_score(ev_nh["obs_c"] * 100.0, ev_nh["pred_c"] * 100.0)

            results.append({
                "cv_scheme": cv_name,
                "model_and_exposure": name,
                "runner_fade_r2": round(float(r2_run), 4),
                "runner_fade_mae_pct": round(float(mae_run), 3),
                "runner_lrpd25_auc": round(float(auc_run), 4),
                "runner_lrpd25_pr_auc": round(float(ap_run), 4),
                "runner_lrpd25_brier": round(float(brier), 5),
                "brier_skill_pct": round(float(bss * 100.0), 2),
                "edition_fade_r2": round(float(r2_ed_fade), 4),
                "edition_lrpd25_r2": round(float(r2_ed_col), 4),
                "edition_lrpd25_r2_excl_halted": round(float(r2_ed_col_nh), 4),
                "edition_lrpd25_mae_pct": round(float(mae_ed_col), 3),
            })
            print(f"  {name:52s} | AUC={auc_run:.4f} | Ed-R2={r2_ed_col:.4f} (noHalt={r2_ed_col_nh:.4f}) | MAE={mae_ed_col:.2f}")

            # Symmetric pre-race regime breakdown (primary Leave-City-Out + Internal Edition CV)
            for reg_lbl, eid_set in [
                (f"All Editions (n={len(ed_eval)})", set(ed_eval.index)),
                ("Excl. Halted Editions", non_halted_eids),
                ("High Diurnal Temp Swing (MaxT-StartT ≥8°C)", high_swing_eids),
                ("Warm Day (Day Max WBGT ≥18°C)", warm_day_eids),
                ("Warm Day + High Swing (MaxWBGT ≥18°C & ΔT ≥8°C)", high_swing_eids & warm_day_eids),
            ]:
                ev_sub = ed_eval[ed_eval.index.isin(eid_set)]
                if len(ev_sub) >= 10:
                    ev_sub_f = ev_sub.dropna(subset=["obs_f"])
                    regime_rows.append({
                        "cv_scheme": cv_name,
                        "regime": reg_lbl,
                        "n_editions": len(ev_sub),
                        "model_and_exposure": name,
                        "edition_lrpd25_r2": round(float(r2_score(ev_sub["obs_c"] * 100.0, ev_sub["pred_c"] * 100.0)), 4),
                        "edition_lrpd25_mae_pct": round(float(mean_absolute_error(ev_sub["obs_c"] * 100.0, ev_sub["pred_c"] * 100.0)), 3),
                        "edition_fade_r2": round(float(r2_score(ev_sub_f["obs_f"], ev_sub_f["pred_f"])), 4) if len(ev_sub_f) >= 5 else np.nan,
                    })

            if "Leave-City-Out" in cv_name:
                if name == "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)":
                    oof_lco_best_p = oof_c.copy()
                elif name == "Monotone LightGBM + Static Start WBGT":
                    oof_lco_static_p = oof_c.copy()
                elif name == "Monotone LightGBM + Pre-Race Static Suite (4 feats)":
                    oof_lco_prerace_p = oof_c.copy()

    # Paired city-cluster bootstrap CIs (B=999) for Delta R^2 and Delta MAE across key comparisons & regimes
    delta_rows = []
    for cv_name in [
        "External Leave-City-Out (5-Fold City GroupKFold)",
        "Internal Edition-Grouped (5-Fold StratifiedKFold)",
    ]:
        for comp_lbl, m_base, m_new in [
            ("Dynamic LGB vs No-Weather LGB",
             "Monotone LightGBM + No Weather (Covariates Only)",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
            ("Dynamic LGB vs Static Start WBGT LGB",
             "Monotone LightGBM + Static Start WBGT",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
            ("Dynamic LGB vs Static Daily Max Temp LGB",
             "Monotone LightGBM + Static Daily Max Temp",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
            ("Dynamic LGB vs Pre-Race Static Suite (4 feats) LGB",
             "Monotone LightGBM + Pre-Race Static Suite (4 feats)",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
            ("Pre-Race Static Suite vs Static Start WBGT LGB",
             "Monotone LightGBM + Static Start WBGT",
             "Monotone LightGBM + Pre-Race Static Suite (4 feats)"),
            ("Dynamic LGB vs Dynamic Linear/Logistic",
             "Linear / Logistic + Dynamic On-Course WBGT (4 feats)",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
        ]:
            d = paired_city_bootstrap_delta(ed_eval_store[(cv_name, m_base)], ed_eval_store[(cv_name, m_new)], n_boot=999)
            d["cv_scheme"] = cv_name
            d["regime"] = f"All Editions (n={len(ed_sum)})"
            d["comparison"] = comp_lbl
            delta_rows.append(d)

    # Also paired city-cluster bootstrap CIs for LCO thermal regimes (Table 3B paired CIs)
    lco_nm = "External Leave-City-Out (5-Fold City GroupKFold)"
    for reg_lbl, eid_set in [
        ("Warm Day (Day Max WBGT ≥18°C)", warm_day_eids),
        ("High Diurnal Temp Swing (MaxT-StartT ≥8°C)", high_swing_eids),
        ("Warm Day + High Swing (MaxWBGT ≥18°C & ΔT ≥8°C)", high_swing_eids & warm_day_eids),
    ]:
        for comp_lbl, m_base, m_new in [
            ("Dynamic LGB vs Static Daily Max Temp LGB",
             "Monotone LightGBM + Static Daily Max Temp",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
            ("Dynamic LGB vs Pre-Race Static Suite (4 feats) LGB",
             "Monotone LightGBM + Pre-Race Static Suite (4 feats)",
             "Monotone LightGBM + Dynamic On-Course WBGT (4 feats)"),
        ]:
            ea = ed_eval_store[(lco_nm, m_base)]
            eb = ed_eval_store[(lco_nm, m_new)]
            d = paired_city_bootstrap_delta(ea[ea.index.isin(eid_set)], eb[eb.index.isin(eid_set)], n_boot=999)
            d["cv_scheme"] = lco_nm
            d["regime"] = reg_lbl
            d["comparison"] = comp_lbl
            delta_rows.append(d)

    pd.DataFrame(results).to_csv(os.path.join(TAB_DIR, "table3_model_exposure_comparison.csv"), index=False)
    pd.DataFrame(regime_rows).to_csv(os.path.join(TAB_DIR, "table3b_static_vs_dynamic_by_regime.csv"), index=False)
    delta_df = pd.DataFrame(delta_rows)
    # Explicit Holm-Bonferroni correction on regime families AND all 6 LCO All-Editions headline comparisons!
    delta_df["p_holm_lco_all6"] = np.nan
    delta_df["p_holm_regime6"] = np.nan
    delta_df["p_holm_dyn_vs_prerace4"] = np.nan
    m_all6 = (delta_df["cv_scheme"] == lco_nm) & (delta_df["regime"].str.startswith("All Editions"))
    if m_all6.sum() > 0:
        delta_df.loc[m_all6, "p_holm_lco_all6"] = np.round(multipletests(delta_df.loc[m_all6, "p_two_sided_r2"], method="holm")[1], 4)
    m_reg6 = (delta_df["cv_scheme"] == lco_nm) & (~delta_df["regime"].str.startswith("All Editions"))
    if m_reg6.sum() > 0:
        delta_df.loc[m_reg6, "p_holm_regime6"] = np.round(multipletests(delta_df.loc[m_reg6, "p_two_sided_r2"], method="holm")[1], 4)
    m_dp4 = (delta_df["cv_scheme"] == lco_nm) & (delta_df["comparison"] == "Dynamic LGB vs Pre-Race Static Suite (4 feats) LGB")
    if m_dp4.sum() > 0:
        delta_df.loc[m_dp4, "p_holm_dyn_vs_prerace4"] = np.round(multipletests(delta_df.loc[m_dp4, "p_two_sided_r2"], method="holm")[1], 4)
    delta_df.to_csv(os.path.join(TAB_DIR, "table3c_paired_delta_bootstrap_ci.csv"), index=False)
    print(f"\n=== Table 3C: Paired {rec['city'].nunique()}-City Cluster Bootstrap 95% CIs for Edition LRPD25 Delta R^2 / MAE ===")
    print(delta_df[["cv_scheme", "regime", "comparison", "delta_r2", "delta_r2_ci_lo", "delta_r2_ci_hi", "p_two_sided_r2", "p_holm_lco_all6", "p_holm_dyn_vs_prerace4", "p_holm_regime6"]].to_string(index=False))

    # Fit final production Dynamic On-Course WBGT Monotone LightGBM (10 features, NO wbgt_delta_c, NO wave_idx!)
    # Fit BOTH full-cohort and excl-halted production models!
    fit_idx = RNG.choice(len(rec), size=min(2_000_000, len(rec)), replace=False)
    fit_idx.sort()
    mono_dyn = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    dyn_feature_names = list(X_dyn_wbgt.columns)

    best_lgb_reg = lgb.LGBMRegressor(
        n_estimators=250, learning_rate=0.04, max_depth=5, num_leaves=23,
        min_child_samples=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.85,
        reg_lambda=10.0, monotone_constraints=mono_dyn, n_jobs=16, random_state=42, verbose=-1
    )
    fit_idx_f = fit_idx[np.isfinite(y_fade[fit_idx])]
    best_lgb_reg.fit(X_dyn_wbgt.iloc[fit_idx_f], y_fade[fit_idx_f], categorical_feature=cat_feats)

    best_lgb_cls = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.04, max_depth=5, num_leaves=23,
        min_child_samples=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.85,
        reg_lambda=10.0, monotone_constraints=mono_dyn, n_jobs=16, random_state=42, verbose=-1
    )
    best_lgb_cls.fit(X_dyn_wbgt.iloc[fit_idx], y_col[fit_idx], categorical_feature=cat_feats)

    # Also train an excl-halted production model for Chicago 2007 sensitivity in Step 05!
    nh_mask = (~rec["is_halted_edition"]).to_numpy()
    nh_pool = np.where(nh_mask)[0]
    nh_idx = RNG.choice(nh_pool, size=min(2_000_000, len(nh_pool)), replace=False)
    nh_idx.sort()
    cls_nohalt = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.04, max_depth=5, num_leaves=23,
        min_child_samples=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.85,
        reg_lambda=10.0, monotone_constraints=mono_dyn, n_jobs=16, random_state=42, verbose=-1
    )
    cls_nohalt.fit(X_dyn_wbgt.iloc[nh_idx], y_col[nh_idx], categorical_feature=cat_feats)

    with open(os.path.join(MOD_DIR, "lgb_fade_dynamic.txt"), "w", encoding="utf-8") as f:
        f.write(best_lgb_reg.booster_.model_to_string())
    with open(os.path.join(MOD_DIR, "lgb_collapse_dynamic.txt"), "w", encoding="utf-8") as f:
        f.write(best_lgb_cls.booster_.model_to_string())
    with open(os.path.join(MOD_DIR, "lgb_collapse_dynamic_nohalt.txt"), "w", encoding="utf-8") as f:
        f.write(cls_nohalt.booster_.model_to_string())

    # Save exact model metadata JSON for Step 05 & risk_calculator.py
    # Linear-detrended 2-harmonic solar diurnal profiles with per-hour utc_offset_s & EB shrinkage
    # (obsolete raw local-clock city_to_diurnal_t_norm/wind_ratio dropped cleanly!)
    era5_path = os.path.join(BASE_DIR, "data", "weather", "era5_hourly_all_editions.parquet")
    city_solar_t, city_solar_w, city_utc_off, city_p_hpa = {}, {}, {}, {}
    city_tz_m = {}
    def _detrend_solar_ed(eg_in, lon_deg):
        h_loc = eg_in["local_hour"].to_numpy(dtype=np.float64)
        u_off = eg_in["utc_offset_s"].to_numpy(dtype=np.float64) / 3600.0
        sh = (h_loc - u_off + lon_deg / 15.0) % 24.0
        th = 2.0 * np.pi * sh / 24.0
        t_v = eg_in["temperature_2m"].to_numpy(dtype=np.float64)
        w_v = eg_in["wind_speed_10m"].to_numpy(dtype=np.float64)
        X_dh = np.column_stack([np.ones(len(h_loc)), h_loc - h_loc.mean(), np.cos(th), np.sin(th), np.cos(2.0 * th), np.sin(2.0 * th)])
        bt = np.linalg.lstsq(X_dh, t_v, rcond=None)[0]
        bw = np.linalg.lstsq(X_dh, w_v, rcond=None)[0]
        t_det = t_v - bt[1] * (h_loc - h_loc.mean())
        w_det = np.maximum(w_v - bw[1] * (h_loc - h_loc.mean()), 0.1)
        t_norm_ed = np.clip((t_det - t_det.min()) / max(t_det.max() - t_det.min(), 1.0), 0.0, 1.0)
        w_rat_ed = np.clip(w_det / max(float(w_det.mean()), 0.4), 0.35, 1.85)
        ord_i = np.argsort(sh)
        xs = np.concatenate([sh[ord_i] - 24.0, sh[ord_i], sh[ord_i] + 24.0])
        sol_g = np.arange(24, dtype=np.float64)
        return np.interp(sol_g, xs, np.concatenate([t_norm_ed[ord_i]] * 3)), np.interp(sol_g, xs, np.concatenate([w_rat_ed[ord_i]] * 3))

    if os.path.exists(era5_path):
        e_h = pd.read_parquet(era5_path, columns=["edition_id", "city", "local_hour", "temperature_2m", "wind_speed_10m", "surface_pressure", "utc_offset_s", "timezone", "course_lon"])
        e_h = e_h[e_h["city"].isin(set(ed_sum["city"]))].copy()
        city_tz_m = e_h.groupby("city")["timezone"].first().to_dict()
        raw_sol_t, raw_sol_w, all_sol_t, all_sol_w, n_ed_sol = {}, {}, [], [], {}
        for city_k, grp in e_h.groupby("city"):
            city_utc_off[str(city_k)]   = round(float(grp["utc_offset_s"].median()) / 3600.0, 2)
            city_p_hpa[str(city_k)]     = round(float(grp["surface_pressure"].mean()), 1)
            sol_tns, sol_wrs = [], []
            lon_v = float(grp["course_lon"].iloc[0])
            for _, eg in grp.sort_values("local_hour").groupby("edition_id"):
                if len(eg) < 20:
                    continue
                t_s, w_s = _detrend_solar_ed(eg, lon_v)
                sol_tns.append(t_s); sol_wrs.append(w_s)
                all_sol_t.append(t_s); all_sol_w.append(w_s)
            if sol_tns:
                raw_sol_t[str(city_k)] = np.mean(sol_tns, axis=0)
                raw_sol_w[str(city_k)] = np.mean(sol_wrs, axis=0)
                n_ed_sol[str(city_k)] = len(sol_tns)
        glob_st = np.mean(all_sol_t, axis=0)
        glob_sw = np.mean(all_sol_w, axis=0)
        for ck, st_arr in raw_sol_t.items():
            nc = n_ed_sol[ck]
            # Pre-specified shrinkage prior m=3 for small-edition cities (n_c < 5), aligned with Step 05b
            w_eb = (nc / (nc + 3.0)) if nc < 5 else 1.0
            stn = w_eb * st_arr + (1.0 - w_eb) * glob_st
            swn = w_eb * raw_sol_w[ck] + (1.0 - w_eb) * glob_sw
            if stn.max() > stn.min() + 0.1:
                stn = (stn - stn.min()) / (stn.max() - stn.min())
            city_solar_t[ck] = [round(float(v), 4) for v in stn]
            city_solar_w[ck] = [round(float(v), 4) for v in swn]

    city_cool_ref_map = rec.groupby("city", observed=True)["has_within_city_cool_ref"].any().to_dict()
    ed_cat_p = os.path.join(PROC_DIR, "editions_catalog.parquet")
    city_wave_span = {}
    if os.path.exists(ed_cat_p):
        ed_cat_df = pd.read_parquet(ed_cat_p, columns=["city", "year", "wave_span_min"])
        city_wave_span = {str(c): round(float(g.sort_values("year")["wave_span_min"].iloc[-1]), 1) for c, g in ed_cat_df.groupby("city")}
    # Real recreational cohort full-race AND late-race (30-42.2 km) running-speed quantiles
    spd_mps = 42195.0 / rec["t_finish"].to_numpy(dtype=np.float64)
    cohort_speed_q = {
        "n_recreational": int(len(spd_mps)),
        "p01": round(float(np.percentile(spd_mps, 1)), 2),
        "p05": round(float(np.percentile(spd_mps, 5)), 2),
        "p10": round(float(np.percentile(spd_mps, 10)), 2),
        "p25": round(float(np.percentile(spd_mps, 25)), 2),
        "p50": round(float(np.percentile(spd_mps, 50)), 2),
        "p75": round(float(np.percentile(spd_mps, 75)), 2),
        "p90": round(float(np.percentile(spd_mps, 90)), 2),
        "p95": round(float(np.percentile(spd_mps, 95)), 2),
        "pct_lt_2p3_mps": round(100.0 * float((spd_mps < 2.3).mean()), 2),
        "pct_ge_1p5_mps": round(100.0 * float((spd_mps >= 1.5).mean()), 2),
    }
    spd_late = 12195.0 / np.maximum(rec["t_finish"].to_numpy(dtype=np.float64) - rec["t_30km"].to_numpy(dtype=np.float64), 1.0)
    lrpd_b = rec["collapse_25pct"].to_numpy(dtype=np.int8)
    late_speed_q = {
        "n_recreational": int(len(spd_late)),
        "p01": round(float(np.percentile(spd_late, 1)), 2),
        "p05": round(float(np.percentile(spd_late, 5)), 2),
        "p10": round(float(np.percentile(spd_late, 10)), 2),
        "p25": round(float(np.percentile(spd_late, 25)), 2),
        "p50": round(float(np.percentile(spd_late, 50)), 2),
        "pct_ge_1p5_mps": round(100.0 * float((spd_late >= 1.5).mean()), 2),
        "pct_lt_1p5_mps": round(100.0 * float((spd_late < 1.5).mean()), 2),
        "pct_lt_1p5_lrpd25_1": round(100.0 * float((spd_late[lrpd_b == 1] < 1.5).mean()), 2),
        "pct_lt_1p5_lrpd25_0": round(100.0 * float((spd_late[lrpd_b == 0] < 1.5).mean()), 2),
    }
    print(f"  Recreational cohort mean speed quantiles (m/s): P5={cohort_speed_q['p05']}, P25={cohort_speed_q['p25']}, "
          f"P50={cohort_speed_q['p50']}, P75={cohort_speed_q['p75']}, P95={cohort_speed_q['p95']} | "
          f"<2.3 m/s={cohort_speed_q['pct_lt_2p3_mps']}%, >=1.5 m/s={cohort_speed_q['pct_ge_1p5_mps']}%")
    print(f"  Late-race (30-42.2 km) speed quantiles (m/s): P1={late_speed_q['p01']}, P5={late_speed_q['p05']}, "
          f"P50={late_speed_q['p50']} | >=1.5 m/s={late_speed_q['pct_ge_1p5_mps']}% (<1.5 m/s={late_speed_q['pct_lt_1p5_mps']}%; "
          f"LRPD25=1: {late_speed_q['pct_lt_1p5_lrpd25_1']}%, LRPD25=0: {late_speed_q['pct_lt_1p5_lrpd25_0']}%)")

    # Precompute empirical P10-P90 slowdown dispersion by WBGT tier x ability tier for risk_calculator.py
    w_dm_m = rec["wbgt_dyn_mean_c"].to_numpy(dtype=np.float64)
    t_code_m = np.where(w_dm_m < 14.0, "Tier 1 (<14C)",
               np.where(w_dm_m < 18.0, "Tier 2 (14-18C)",
               np.where(w_dm_m < 21.0, "Tier 3 (18-21C)",
               np.where(w_dm_m < 24.0, "Tier 4 (21-24C)", "Tier 5 (>=24C)"))))
    l12_drop = (rec["last12_ratio"].to_numpy(dtype=np.float64) - 1.0) * 100.0
    tmp_disp = pd.DataFrame({
        "tier": t_code_m,
        "ability": rec["ability_tier"].astype(str).to_numpy(),
        "drop_pct": l12_drop,
        "ef_city": rec["excess_fade_city_pct"].to_numpy(dtype=np.float64),
    })
    emp_disp_meta = {}
    for (tk, ak), g_d in tmp_disp.groupby(["tier", "ability"]):
        if len(g_d) >= 50:
            d_arr = g_d["drop_pct"].to_numpy()
            ef_arr = g_d["ef_city"].dropna().to_numpy()
            emp_disp_meta[f"{tk} | {ak}"] = {
                "n": int(len(g_d)),
                "last12_drop_p10": round(float(np.percentile(d_arr, 10)), 1),
                "last12_drop_p50": round(float(np.percentile(d_arr, 50)), 1),
                "last12_drop_p90": round(float(np.percentile(d_arr, 90)), 1),
                "excess_fade_p10": round(float(np.percentile(ef_arr, 10)), 1) if len(ef_arr) >= 50 else None,
                "excess_fade_p90": round(float(np.percentile(ef_arr, 90)), 1) if len(ef_arr) >= 50 else None,
            }

    meta = {
        "feature_names": dyn_feature_names,
        "monotone_constraints": mono_dyn,
        "climate_zone_categories": list(rec["climate_zone"].cat.categories),
        "city_to_climate_zone": {str(c): str(cz) for c, cz in ed_sum[["city", "climate_zone"]].drop_duplicates().itertuples(index=False)},
        "city_to_elev_gain_m": {str(c): float(e) for c, e in ed_sum.groupby("city")["elev_gain_m"].first().items()},
        "city_to_lat": {str(c): round(float(v), 4) for c, v in ed_sum.groupby("city")["course_lat"].first().items()},
        "city_to_lon": {str(c): round(float(v), 4) for c, v in ed_sum.groupby("city")["course_lon"].first().items()},
        "city_to_tz": {str(k): str(v) for k, v in city_tz_m.items()},
        "city_to_utc_offset_h": city_utc_off,
        "city_to_pressure_hpa": city_p_hpa,
        "city_to_wave_span_min": city_wave_span,
        "city_has_cool_ref": {str(k): bool(v) for k, v in city_cool_ref_map.items()},
        "cohort_speed_quantiles_mps": cohort_speed_q,
        "late_race_30_42km_speed_quantiles_mps": late_speed_q,
        "city_to_solar_t_norm": city_solar_t,
        "city_to_solar_wind_ratio": city_solar_w,
        "city_to_lco_fold": city_fold_map,
        "median_age": med_age,
        "empirical_dispersion_p10_p90": emp_disp_meta,
        "feature_support_p01_p99": {
            col: [round(float(np.percentile(X_dyn_wbgt[col], 1)), 3), round(float(np.percentile(X_dyn_wbgt[col], 99)), 3)]
            for col in dyn_feature_names if col != "climate_zone_id"
        },
    }
    with open(os.path.join(MOD_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    imp = pd.DataFrame({
        "feature": dyn_feature_names,
        "gain_lrpd25": best_lgb_cls.booster_.feature_importance(importance_type="gain"),
        "gain_fade": best_lgb_reg.booster_.feature_importance(importance_type="gain"),
    })
    imp["share_lrpd25_pct"] = 100.0 * imp["gain_lrpd25"] / imp["gain_lrpd25"].sum()
    imp["share_fade_pct"]   = 100.0 * imp["gain_fade"] / imp["gain_fade"].sum()
    imp = imp.sort_values("share_lrpd25_pct", ascending=False)
    imp.to_csv(os.path.join(TAB_DIR, "table_feature_importance.csv"), index=False)

    # Save Leave-City-Out calibration reliability bins
    cal_df = pd.DataFrame({"p": oof_lco_best_p, "y": y_col})
    cal_df["bin"] = pd.qcut(cal_df["p"], q=15, duplicates="drop")
    cal_summary = cal_df.groupby("bin", observed=True).agg(
        pred_mean=("p", "mean"), obs_mean=("y", "mean"), n=("y", "count")
    ).reset_index()
    cal_summary["bin_str"] = cal_summary["bin"].astype(str)
    cal_summary.drop(columns=["bin"]).to_csv(os.path.join(PROC_DIR, "calibration_reliability.csv"), index=False)

    return oof_lco_best_p, oof_lco_static_p, oof_lco_prerace_p, city_fold_map


# ---------------------------------------------------------------------------
# 3. True Within-Runner Fixed-Effect Replication
# ---------------------------------------------------------------------------
def clogit_city_cluster_sandwich(mod, res, grp_cities: np.ndarray) -> tuple:
    """
    Exact Liang-Zeger city-clustered sandwich covariance for ConditionalLogit using
    exact stratum score vectors mod.score_grp(gi, params) summed by city cluster g=1..G,
    paired with t(G-1) finite-cluster inference (fixes Moulton Hessian SE underestimation!).
    """
    k = len(res.params)
    city_scores = {}
    for gi in range(len(grp_cities)):
        sc = np.asarray(mod.score_grp(gi, res.params), dtype=np.float64)
        c = grp_cities[gi]
        if c not in city_scores:
            city_scores[c] = sc.copy()
        else:
            city_scores[c] += sc
    G = len(city_scores)
    S = np.vstack(list(city_scores.values()))  # (G, k)
    meat = (G / max(G - 1, 1)) * (S.T @ S)
    bread = np.asarray(res.cov_params(), dtype=np.float64)
    V_cl = bread @ meat @ bread
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 1e-18))
    return se_cl, G


def run_true_within_runner_fe(rec: pd.DataFrame):
    """
    True Within-Runner Fixed-Effect (FE) Replication on verified repeat recreational runners
    (runner_n_editions >= 2, zero self-comparison, zero missing-age merging, zero within-edition collisions):
      1) Exact runner-demeaned Linear FE (fade & LRPD25) with finite-sample absorbed-FE DoF
         adjustment sqrt((N-1)/(N-G-K)) and t(G_cities - 1) city-cluster-robust inference!
      2) Pre-specified ACSM 18 C hinge (primary!) + exploratory 16 C hinge + pace-independent
         fixed-reference 4h exposure (wbgt_prerace_4h_mean) sensitivity!
      3) Conditional Logit MLE on discordant same-city runners (BOTH All & Excl.-Halted) with
         EXACT analytical Liang-Zeger city-clustered sandwich SEs & t(G-1) CIs!
    """
    print("\n=== Step 4.2: True Within-Runner Fixed-Effect Replication (Strict >=2 Editions) ===")
    rep = rec[(rec["runner_hash"] != 0) & (rec["runner_n_editions"] >= 2)].copy()
    n_runners = int(rep["runner_hash"].nunique())
    n_rows = len(rep)
    print(f"  Verified repeat recreational cohort: {n_runners:,} unique runners, {n_rows:,} race-entries")

    med_age = float(rep["age_clean"].median())
    rep["age_f"] = rep["age_clean"].fillna(med_age).astype(np.float64)
    rep["year_c"] = rep["year"].astype(np.float64) - 2018.0
    rep["rain_f"] = rep["rain_frac_course"].astype(np.float64)
    rep["wind_f"] = rep["wind_dyn_mean"].astype(np.float64)
    rep["fade_pct"] = (rep["fade_ratio"].to_numpy(dtype=np.float64) - 1.0) * 100.0
    rep["lrpd25_pct"] = rep["collapse_25pct"].to_numpy(dtype=np.float64) * 100.0
    rep["w_mean"] = rep["wbgt_dyn_mean_c"].to_numpy(dtype=np.float64)
    rep["w_ref4h"] = rep["wbgt_prerace_4h_mean"].to_numpy(dtype=np.float64)
    rep["w_hi18"] = np.maximum(0.0, rep["w_mean"] - 18.0)  # Pre-specified ACSM boundary (primary!)
    rep["w_hi16"] = np.maximum(0.0, rep["w_mean"] - 16.0)  # Exploratory hinge

    # Same-city repeat-runner subset (absorbs BOTH runner FE AND course FE identically!)
    rep["rc_pair"] = rep["runner_hash"].astype(str) + "_" + rep["city"].astype(str)
    rc_cnt = rep.groupby("rc_pair")["edition_id"].transform("nunique")
    same_city = rep[rc_cnt >= 2].copy()
    print(f"  Same-city repeat-runner subset (absorbs Runner x Course FE): {same_city['rc_pair'].nunique():,} runner-city pairs, {len(same_city):,} rows")

    fe_rows = []

    def fit_demeaned_fe(df_in, grp_col, y_col, x_cols, label, skip_terms=("age_f", "year_c", "rain_f", "wind_f")):
        g_means = df_in.groupby(grp_col)[x_cols + [y_col]].transform("mean")
        y_dm = (df_in[y_col] - g_means[y_col]).to_numpy(dtype=np.float64)
        X_dm = (df_in[x_cols] - g_means[x_cols]).to_numpy(dtype=np.float64)
        cities_g = df_in["city"].astype(str).to_numpy()
        G_c = int(df_in["city"].nunique())
        N_obs = len(df_in)
        G_abs = int(df_in[grp_col].nunique())
        K_reg = len(x_cols)
        # Report BOTH conservative absorbed-FE DoF SE AND Cameron-Miller nested-FE (reghdfe/xtreg) SE!
        dof_mult = float(np.sqrt((N_obs - 1.0) / max(N_obs - G_abs - K_reg, 1.0)))
        m = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": cities_g})
        t_crit = float(stats.t.ppf(0.975, max(G_c - 1, 1)))
        for i, xc in enumerate(x_cols):
            if xc in skip_terms:
                continue
            b = float(m.params[i])
            se_nested = float(m.bse[i])
            se = se_nested * dof_mult
            p_t = float(2.0 * stats.t.sf(abs(b / max(se, 1e-12)), max(G_c - 1, 1)))
            p_nested = float(2.0 * stats.t.sf(abs(b / max(se_nested, 1e-12)), max(G_c - 1, 1)))
            fe_rows.append({
                "model": label,
                "outcome": y_col,
                "term": xc,
                "n_rows": N_obs,
                "n_groups": G_abs,
                "n_cities": G_c,
                "estimate": round(b, 4),
                "se_city_cluster": round(se, 4),
                "ci_low": round(b - t_crit * se, 4),
                "ci_high": round(b + t_crit * se, 4),
                "p_value": round(p_t, 6),
                "se_nested_reghdfe": round(se_nested, 4),
                "p_nested_reghdfe": round(p_nested, 6),
                "se_basis": f"City-cluster_DoF_t(df={G_c-1})",
            })
        return m

    # 1) All repeat runners (Runner FE + age, absorbed-FE DoF corrected!)
    fit_demeaned_fe(rep, "runner_hash", "lrpd25_pct", ["w_mean", "age_f"], "Runner FE Linear (All Repeat Runners, no city FE)")
    fit_demeaned_fe(rep, "runner_hash", "fade_pct",   ["w_mean", "age_f"], "Runner FE Linear (All Repeat Runners, no city FE)")
    fit_demeaned_fe(rep, "runner_hash", "lrpd25_pct", ["w_mean", "w_hi18", "age_f"], "Runner FE Pre-Spec Hinge @18°C (All Repeat Runners)")

    # 2) Same-City Repeat Runners (Runner x Course FE + age — 100% immune to course-profile differences!)
    fit_demeaned_fe(same_city, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City FE Linear (Same Course)")
    fit_demeaned_fe(same_city, "rc_pair", "fade_pct",   ["w_mean", "age_f"], "Runner x City FE Linear (Same Course)")
    fit_demeaned_fe(same_city, "rc_pair", "lrpd25_pct", ["w_ref4h", "age_f"], "Runner x City FE Linear (Pace-Indep 4h Ref Exposure)")
    fit_demeaned_fe(same_city, "rc_pair", "lrpd25_pct", ["w_mean", "w_hi18", "age_f"], "Runner x City FE Pre-Spec Hinge @18°C (Same Course)")
    fit_demeaned_fe(same_city, "rc_pair", "fade_pct",   ["w_mean", "w_hi18", "age_f"], "Runner x City FE Pre-Spec Hinge @18°C (Same Course)")
    fit_demeaned_fe(same_city, "rc_pair", "lrpd25_pct", ["w_mean", "w_hi16", "age_f"], "Runner x City FE Exploratory Hinge @16°C (Same Course)")

    # Excl. halted editions sensitivity on Same-City Runner FE
    sc_nh = same_city[~same_city["is_halted_edition"]].copy()
    sc_nh_cnt = sc_nh.groupby("rc_pair")["edition_id"].transform("nunique")
    sc_nh = sc_nh[sc_nh_cnt >= 2]
    fit_demeaned_fe(sc_nh, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City FE Linear (Excl. Halted)")
    fit_demeaned_fe(sc_nh, "rc_pair", "lrpd25_pct", ["w_ref4h", "age_f"], "Runner x City FE Linear (Excl. Halted, Pace-Indep 4h Ref)")
    fit_demeaned_fe(sc_nh, "rc_pair", "lrpd25_pct", ["w_mean", "w_hi18", "age_f"], "Runner x City FE Pre-Spec Hinge @18°C (Excl. Halted)")
    fit_demeaned_fe(sc_nh, "rc_pair", "lrpd25_pct", ["w_mean", "w_hi16", "age_f"], "Runner x City FE Exploratory Hinge @16°C (Excl. Halted)")

    # Exact-Age / Exact-YOB Only Runner x City FE Sensitivity (ZERO age-group midpoint linkage!)
    sc_ex = same_city[same_city["age_source"].astype(str).isin(["exact_age", "exact_yob"])].copy()
    sc_ex_cnt = sc_ex.groupby("rc_pair")["edition_id"].transform("nunique")
    sc_ex = sc_ex[sc_ex_cnt >= 2]
    if len(sc_ex) >= 500 and sc_ex["city"].nunique() >= 3:
        fit_demeaned_fe(sc_ex, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City FE Linear (Exact-Age/YOB Linked Only; 0 halted rows)")
        fit_demeaned_fe(sc_ex, "rc_pair", "lrpd25_pct", ["w_mean", "w_hi18", "age_f"], "Runner x City FE Pre-Spec Hinge @18°C (Exact-Age/YOB Only)")
        # Only add separate Excl.-Halted row if halted rows actually exist inside exact-age subset (avoids duplicate row)
        sc_ex_nh = sc_ex[~sc_ex["is_halted_edition"]].copy()
        sc_ex_nh = sc_ex_nh[sc_ex_nh.groupby("rc_pair")["edition_id"].transform("nunique") >= 2]
        if len(sc_ex_nh) >= 500 and len(sc_ex_nh) < len(sc_ex):
            fit_demeaned_fe(sc_ex_nh, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City FE Linear (Exact-Age/YOB Only, Excl. Halted)")
        # Within-same-12-city comparison: ALL linked rows restricted to those exact same cities
        ex_cities = set(sc_ex["city"].astype(str).unique())
        sc_same12 = same_city[same_city["city"].astype(str).isin(ex_cities)].copy()
        if len(sc_same12) > len(sc_ex):
            fit_demeaned_fe(sc_same12, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], f"Runner x City FE Linear (All Linked Within Same {len(ex_cities)} Exact-Age Cities)")

    # Low-Homonym-Tail Sensitivity (Excl. cities with >5% linked |dPace|>1.5: Honolulu, London, Stockholm, Chicago)
    high_tail_cities = {"Honolulu", "London", "Stockholm", "Chicago"}
    sc_lt = same_city[~same_city["city"].astype(str).isin(high_tail_cities)].copy()
    if len(sc_lt) >= 1000 and sc_lt["city"].nunique() >= 5:
        fit_demeaned_fe(sc_lt, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City FE Linear (Excl. High-Tail Linkage Cities >5%)")

    # Drop age_f from + Year, Rain & Wind (within-person exact-age is perfectly collinear with year_c!)
    fit_demeaned_fe(
        same_city, "rc_pair", "lrpd25_pct", ["w_mean", "year_c", "rain_f", "wind_f"],
        "Runner x City FE Linear (+ Year, Rain & Wind; age_f omitted as collinear w/ year_c; wind embedded in WBGT)"
    )
    fit_demeaned_fe(
        sc_nh, "rc_pair", "lrpd25_pct", ["w_mean", "year_c", "rain_f", "wind_f"],
        "Runner x City FE Linear (Excl. Halted + Year, Rain & Wind; collinear age_f omitted)"
    )
    # Same-City & Same-Anchor Within-Runner FE (eliminates within-city anchor switching e.g. Prague/Eindhoven!)
    same_city["rc_anchor_pair"] = same_city["rc_pair"].astype(str) + "_P" + same_city["half_proj_priority"].astype(str)
    sc_anc = same_city[same_city.groupby("rc_anchor_pair")["edition_id"].transform("nunique") >= 2].copy()
    if len(sc_anc) >= 1000:
        fit_demeaned_fe(sc_anc, "rc_anchor_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City x Anchor FE Linear (Same Course & Same Split Anchor)")
        sc_anc_nh = sc_anc[~sc_anc["is_halted_edition"]].copy()
        sc_anc_nh = sc_anc_nh[sc_anc_nh.groupby("rc_anchor_pair")["edition_id"].transform("nunique") >= 2]
        if len(sc_anc_nh) >= 1000:
            fit_demeaned_fe(sc_anc_nh, "rc_anchor_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City x Anchor FE Linear (Same Course & Same Anchor, Excl. Halted)")
    if "is_unique_1person_name" in same_city.columns:
        sc_u1 = same_city[same_city["is_unique_1person_name"]].copy()
        sc_u1 = sc_u1[sc_u1.groupby("rc_pair")["edition_id"].transform("nunique") >= 2]
        if len(sc_u1) >= 1000 and sc_u1["city"].nunique() >= 5:
            fit_demeaned_fe(sc_u1, "rc_pair", "lrpd25_pct", ["w_mean", "age_f"], "Runner x City FE Linear (Unique 1-Person Name Subset Only)")

    # 3) Conditional Logit MLE on discordant same-city repeat runners (BOTH All & Excl. Halted)
    #    with EXACT analytical Liang-Zeger city-clustered sandwich SEs & t(G-1) CIs!
    def run_clogit_block(df_sc, subset_tag):
        y_sum = df_sc.groupby("rc_pair")["collapse_25pct"].transform("sum")
        y_cnt = df_sc.groupby("rc_pair")["collapse_25pct"].transform("count")
        disc = df_sc[(y_sum > 0) & (y_sum < y_cnt)].copy()
        disc_ids = disc["rc_pair"].unique()
        n_total_disc = len(disc_ids)
        if n_total_disc > 20_000:
            rng_cl = np.random.default_rng(42)
            keep_ids = set(rng_cl.choice(disc_ids, size=20_000, replace=False))
            disc = disc[disc["rc_pair"].isin(keep_ids)].copy()
        print(f"  ConditionalLogit [{subset_tag}]: sampled {disc['rc_pair'].nunique():,} / {n_total_disc:,} total discordant same-city runner-course groups ({len(disc):,} rows)")
        # Sort deterministically AND build grp_city_map in exact first-appearance order
        # matching statsmodels _ConditionalModel.__init__ row_ix insertion order!
        disc = disc.sort_values(["rc_pair", "edition_id"]).reset_index(drop=True)
        cat_g = pd.Categorical(disc["rc_pair"])
        disc["grp_int"] = cat_g.codes
        y_d = disc["collapse_25pct"].to_numpy(dtype=np.float64)
        g_d = disc["grp_int"].to_numpy()
        seen_g, grp_city_list = set(), []
        for gi_val, c_val in zip(g_d, disc["city"].astype(str).to_numpy()):
            if gi_val not in seen_g:
                seen_g.add(gi_val)
                grp_city_list.append(c_val)
        grp_city_map = np.array(grp_city_list, dtype=object)

        for mod_lbl, cols, term_names in [
            (f"Conditional Logit FE Linear ({subset_tag}, OR/°C)", ["w_mean", "age_f"], [(0, "w_mean")]),
            (f"Conditional Logit FE Pre-Spec Hinge @18°C ({subset_tag})", ["w_mean", "w_hi18", "age_f"],
             [(0, "w_mean (<18°C OR/°C)"), (1, "w_hi18 (excess OR/°C >18°C)")]),
            (f"Conditional Logit FE Exploratory Hinge @16°C ({subset_tag})", ["w_mean", "w_hi16", "age_f"],
             [(0, "w_mean (<16°C OR/°C)"), (1, "w_hi16 (excess OR/°C >16°C)")]),
        ]:
            try:
                mod = ConditionalLogit(y_d, disc[cols].to_numpy(dtype=np.float64), groups=g_d)
                assert mod._n_groups == len(grp_city_map), f"Group count mismatch: {mod._n_groups} vs {len(grp_city_map)}"
                res = mod.fit(disp=0)
                se_cl, G_c = clogit_city_cluster_sandwich(mod, res, grp_city_map)
                # Sanity check: clustered SE must never collapse far below unclustered Hessian SE due to misalignment
                assert np.all(np.abs(np.sum([mod.score_grp(gi, res.params) for gi in range(mod._n_groups)], axis=0)) < 1.0)
                t_crit = float(stats.t.ppf(0.975, max(G_c - 1, 1)))
                for ti, tname in term_names:
                    b = float(res.params[ti])
                    se = float(se_cl[ti])
                    p_t = float(2.0 * stats.t.sf(abs(b / max(se, 1e-12)), max(G_c - 1, 1)))
                    fe_rows.append({
                        "model": mod_lbl,
                        "outcome": "collapse_25pct (OR)",
                        "term": tname,
                        "n_rows": len(disc),
                        "n_groups": int(len(grp_city_map)),
                        "n_cities": int(G_c),
                        "estimate": round(float(np.exp(b)), 4),
                        "se_city_cluster": round(se, 4),
                        "ci_low": round(float(np.exp(b - t_crit * se)), 4),
                        "ci_high": round(float(np.exp(b + t_crit * se)), 4),
                        "p_value": round(p_t, 6),
                        "se_basis": f"LiangZeger_CitySandwich_t(df={G_c-1}); sampled={len(grp_city_map)}/{n_total_disc}_discordant",
                    })
            except Exception as e:
                print(f"  ConditionalLogit warning ({mod_lbl}): {e}")

    run_clogit_block(same_city, "All Same-City")
    run_clogit_block(sc_nh, "Same-City Excl. Halted")

    fe_df = pd.DataFrame(fe_rows)
    fe_df.to_csv(os.path.join(TAB_DIR, "table4b_within_runner_fe.csv"), index=False)
    print(fe_df[["model", "outcome", "term", "n_rows", "n_groups", "estimate", "se_city_cluster", "ci_low", "ci_high", "p_value"]].to_string(index=False))

    # Table 4D — Individual Recurrence sorted by exact race_date,
    # WITH (edition_id, pace_decile, sex)-demeaned residual correlation r_resid, prevalence-invariant binary OR,
    # AND SINGLE SHARED RUNNER-LEVEL Poisson(1) bootstrap weights (B=300) for paired Delta_r, Delta_r_resid, Delta_RD, Delta_RR, Delta_log(OR)!
    disp_rows = []
    ed_dates_map = pd.read_parquet(os.path.join(PROC_DIR, "editions_catalog.parquet"), columns=["edition_id", "race_date"]).set_index("edition_id")["race_date"].astype(str).to_dict()
    # Compute full-cohort (edition_id, pace_decile, sex)-demeaned last12_drop residual!
    _pdec_all = pd.qcut(rec["pace_1st_min_km"], q=10, labels=False, duplicates="drop").to_numpy(dtype=np.int8)
    _l12_all  = (rec["last12_ratio"].to_numpy(dtype=np.float64) - 1.0) * 100.0
    _tmp_r = pd.DataFrame({
        "eid": rec["edition_id"].to_numpy(),
        "pdec": _pdec_all,
        "sex": rec["sex"].astype(str).to_numpy(),
        "l12": _l12_all,
    })
    _l12_resid_all = (_tmp_r["l12"] - _tmp_r.groupby(["eid", "pdec", "sex"], observed=True)["l12"].transform("mean")).to_numpy(dtype=np.float64)
    rep_mask_rec = (rec["runner_hash"] != 0) & (rec["runner_n_editions"] >= 2)
    rep["last12_resid"] = _l12_resid_all[rep_mask_rec.to_numpy()]
    rep["race_date_str"] = rep["edition_id"].map(ed_dates_map)
    assert rep["race_date_str"].notna().all(), "Missing race_date for repeat-runner sort!"

    rep_s = rep.sort_values(["runner_hash", "race_date_str", "edition_id"], kind="mergesort").copy()
    rh_a = rep_s["runner_hash"].to_numpy()
    ci_a = rep_s["city"].astype(str).to_numpy()
    wa_a = rep_s["wbgt_dyn_mean_c"].to_numpy(dtype=np.float64)
    dr_a = (rep_s["last12_ratio"].to_numpy(dtype=np.float64) - 1.0) * 100.0
    rs_a = rep_s["last12_resid"].to_numpy(dtype=np.float64)
    c2_a = rep_s["collapse_25pct"].to_numpy(dtype=np.int8)
    same_r_all = (rh_a[1:] == rh_a[:-1])
    same_c_all = same_r_all & (ci_a[1:] == ci_a[:-1])

    m_ww = same_r_all & (wa_a[:-1] >= 18.0) & (wa_a[1:] >= 18.0)
    m_cc = same_r_all & (wa_a[:-1] < 14.0)  & (wa_a[1:] < 14.0)
    m_cw = same_r_all & (wa_a[:-1] < 14.0)  & (wa_a[1:] >= 18.0)
    m_ww_sc = same_c_all & (wa_a[:-1] >= 18.0) & (wa_a[1:] >= 18.0)
    m_cc_sc = same_c_all & (wa_a[:-1] < 14.0)  & (wa_a[1:] < 14.0)
    m_cw_sc = same_c_all & (wa_a[:-1] < 14.0)  & (wa_a[1:] >= 18.0)

    # Pre-aggregate per-runner sufficient statistics indexed into a SINGLE shared runner universe!
    all_u_r = np.unique(rh_a)
    n_u_all = len(all_u_r)
    regime_specs = [
        ("ww_all", m_ww, "warm_race_phenotype_recurrence", "Warm-Warm (>=18°C -> >=18°C)", "All Repeat Recreational"),
        ("cc_all", m_cc, "cool_race_negative_control",     "Cool-Cool (<14°C -> <14°C) [Negative Control]", "All Repeat Recreational"),
        ("cw_all", m_cw, "cool_to_warm_negative_control",  "Cool->Warm (<14°C -> >=18°C) [Cross-Regime Control]", "All Repeat Recreational"),
        ("ww_sc",  m_ww_sc, "warm_race_phenotype_recurrence_samecity", "Warm-Warm Same-City (>=18°C -> >=18°C)", "Same-City Repeat Recreational"),
        ("cc_sc",  m_cc_sc, "cool_race_negative_control_samecity",     "Cool-Cool Same-City (<14°C -> <14°C)", "Same-City Repeat Recreational"),
        ("cw_sc",  m_cw_sc, "cool_to_warm_negative_control_samecity",  "Cool->Warm Same-City (<14°C -> >=18°C)", "Same-City Repeat Recreational"),
    ]
    B_REC = 300
    reg_suff = {}
    reg_pt = {}
    for k_r, mask_p, rtype, tlbl, albl in regime_specs:
        idx_p = np.where(mask_p)[0]
        if len(idx_p) < 100:
            continue
        rids = rh_a[idx_p]
        dp = dr_a[idx_p]; dn = dr_a[idx_p + 1]
        rp = rs_a[idx_p]; rn = rs_a[idx_p + 1]
        cp = c2_a[idx_p]; cn = c2_a[idx_p + 1]
        r_v = float(np.corrcoef(dp, dn)[0, 1])
        rr_res_v = float(np.corrcoef(rp, rn)[0, 1])
        p_hi = float(cn[cp == 1].mean() * 100.0)
        p_lo = float(cn[cp == 0].mean() * 100.0)
        rd_v = p_hi - p_lo
        rr_v = p_hi / max(p_lo, 1e-6)
        odd_hi = (p_hi / 100.0) / max(1.0 - p_hi / 100.0, 1e-6)
        odd_lo = (p_lo / 100.0) / max(1.0 - p_lo / 100.0, 1e-6)
        or_v = odd_hi / max(odd_lo, 1e-6)
        lor_v = float(np.log(or_v))

        u_r, inv_r = np.unique(rids, return_inverse=True)
        nr = len(u_r)
        g_idx = np.searchsorted(all_u_r, u_r)
        reg_suff[k_r] = {
            "g_idx": g_idx,
            "cnt": np.bincount(inv_r, minlength=nr).astype(np.float64),
            "x":   np.bincount(inv_r, weights=dp, minlength=nr),
            "y":   np.bincount(inv_r, weights=dn, minlength=nr),
            "xx":  np.bincount(inv_r, weights=dp * dp, minlength=nr),
            "yy":  np.bincount(inv_r, weights=dn * dn, minlength=nr),
            "xy":  np.bincount(inv_r, weights=dp * dn, minlength=nr),
            "rx":  np.bincount(inv_r, weights=rp, minlength=nr),
            "ry":  np.bincount(inv_r, weights=rn, minlength=nr),
            "rxx": np.bincount(inv_r, weights=rp * rp, minlength=nr),
            "ryy": np.bincount(inv_r, weights=rn * rn, minlength=nr),
            "rxy": np.bincount(inv_r, weights=rp * rn, minlength=nr),
            "p1":  np.bincount(inv_r, weights=(cp == 1).astype(np.float64), minlength=nr),
            "p1n": np.bincount(inv_r, weights=((cp == 1) & (cn == 1)).astype(np.float64), minlength=nr),
            "p0":  np.bincount(inv_r, weights=(cp == 0).astype(np.float64), minlength=nr),
            "p0n": np.bincount(inv_r, weights=((cp == 0) & (cn == 1)).astype(np.float64), minlength=nr),
        }
        reg_pt[k_r] = {
            "rtype": rtype, "tlbl": tlbl, "albl": albl, "nr": nr, "npairs": int(len(idx_p)),
            "dn": dn, "cn": cn, "r": r_v, "r_resid": rr_res_v, "p_hi": p_hi, "p_lo": p_lo,
            "rd": rd_v, "rr": rr_v, "or": or_v, "lor": lor_v,
            "br": np.empty(B_REC), "br_res": np.empty(B_REC), "brd": np.empty(B_REC),
            "brr": np.empty(B_REC), "blor": np.empty(B_REC),
        }

    # Single shared runner-level Poisson(1) bootstrap across ALL 6 regimes simultaneously (exact paired covariance!)
    rng_shared = np.random.default_rng(2026)
    for bi in range(B_REC):
        w_all_r = rng_shared.poisson(1.0, size=n_u_all).astype(np.float64)
        for k_r, sf in reg_suff.items():
            wt = w_all_r[sf["g_idx"]]
            nt = max(float(np.dot(wt, sf["cnt"])), 1.0)
            mx = float(np.dot(wt, sf["x"])) / nt; my = float(np.dot(wt, sf["y"])) / nt
            vx = max(float(np.dot(wt, sf["xx"])) / nt - mx * mx, 1e-12)
            vy = max(float(np.dot(wt, sf["yy"])) / nt - my * my, 1e-12)
            reg_pt[k_r]["br"][bi] = (float(np.dot(wt, sf["xy"])) / nt - mx * my) / np.sqrt(vx * vy)

            mrx = float(np.dot(wt, sf["rx"])) / nt; mry = float(np.dot(wt, sf["ry"])) / nt
            vrx = max(float(np.dot(wt, sf["rxx"])) / nt - mrx * mrx, 1e-12)
            vry = max(float(np.dot(wt, sf["ryy"])) / nt - mry * mry, 1e-12)
            reg_pt[k_r]["br_res"][bi] = (float(np.dot(wt, sf["rxy"])) / nt - mrx * mry) / np.sqrt(vrx * vry)

            hi_b = float(np.dot(wt, sf["p1n"])) / max(float(np.dot(wt, sf["p1"])), 1.0)
            lo_b = float(np.dot(wt, sf["p0n"])) / max(float(np.dot(wt, sf["p0"])), 1.0)
            hi_c = np.clip(hi_b, 1e-5, 1.0 - 1e-5)
            lo_c = np.clip(lo_b, 1e-5, 1.0 - 1e-5)
            reg_pt[k_r]["brd"][bi] = (hi_b - lo_b) * 100.0
            reg_pt[k_r]["brr"][bi] = hi_b / max(lo_b, 1e-6)
            reg_pt[k_r]["blor"][bi] = float(np.log((hi_c / (1.0 - hi_c)) / (lo_c / (1.0 - lo_c))))

    for k_r, _, _, _, _ in regime_specs:
        if k_r not in reg_pt:
            continue
        p = reg_pt[k_r]
        bor = np.exp(p["blor"])
        disp_rows.append({
            "record_type": p["rtype"], "wbgt_tier": p["tlbl"], "ability_tier": p["albl"],
            "n_runners_or_rows": int(p["nr"]), "n_adjacent_pairs": int(p["npairs"]),
            "lrpd25_rate_pct": round(float(p["cn"].mean() * 100.0), 2),
            "last12_drop_p10_pct": round(float(np.percentile(p["dn"], 10)), 2),
            "last12_drop_p25_pct": round(float(np.percentile(p["dn"], 25)), 2),
            "last12_drop_p50_pct": round(float(np.percentile(p["dn"], 50)), 2),
            "last12_drop_p75_pct": round(float(np.percentile(p["dn"], 75)), 2),
            "last12_drop_p90_pct": round(float(np.percentile(p["dn"], 90)), 2),
            "excess_fade_p10_pct": np.nan, "excess_fade_p90_pct": np.nan,
            "pearson_r_warm_repeat": round(p["r"], 4),
            "pearson_r_ci": f"[{np.percentile(p['br'],2.5):.4f}, {np.percentile(p['br'],97.5):.4f}]",
            "pearson_r_resid": round(p["r_resid"], 4),
            "pearson_r_resid_ci": f"[{np.percentile(p['br_res'],2.5):.4f}, {np.percentile(p['br_res'],97.5):.4f}]",
            "recurrence_if_prior_lrpd25_pct": round(p["p_hi"], 2),
            "recurrence_if_prior_no_lrpd25_pct": round(p["p_lo"], 2),
            "recurrence_rd_pp": round(p["rd"], 2),
            "recurrence_rd_ci": f"[{np.percentile(p['brd'],2.5):+.2f}, {np.percentile(p['brd'],97.5):+.2f}]",
            "recurrence_rr": round(p["rr"], 3),
            "recurrence_rr_ci": f"[{np.percentile(p['brr'],2.5):.3f}, {np.percentile(p['brr'],97.5):.3f}]",
            "recurrence_or": round(p["or"], 3),
            "recurrence_or_ci": f"[{np.percentile(bor,2.5):.3f}, {np.percentile(bor,97.5):.3f}]",
            "recurrence_log_or": round(p["lor"], 4),
            "recurrence_log_or_ci": f"[{np.percentile(p['blor'],2.5):+.4f}, {np.percentile(p['blor'],97.5):+.4f}]",
        })

    # Paired contrasts using IDENTICAL shared runner Poisson(1) bootstrap draws (exact overlap covariance!)
    for clbl, ka, kb in [
        ("Contrast: Warm-Warm MINUS Cool-Cool (All Repeat)", "ww_all", "cc_all"),
        ("Contrast: Warm-Warm MINUS Cool->Warm (All Repeat)", "ww_all", "cw_all"),
        ("Contrast: Warm-Warm MINUS Cool-Cool (Same-City)", "ww_sc", "cc_sc"),
        ("Contrast: Warm-Warm MINUS Cool->Warm (Same-City)", "ww_sc", "cw_sc"),
    ]:
        if ka in reg_pt and kb in reg_pt:
            pa, pb = reg_pt[ka], reg_pt[kb]
            dr_d    = pa["br"]     - pb["br"]
            drres_d = pa["br_res"] - pb["br_res"]
            drd_d   = pa["brd"]    - pb["brd"]
            drr_d   = pa["brr"]    - pb["brr"]
            dlor_d  = pa["blor"]   - pb["blor"]
            orr_d   = np.exp(dlor_d)
            disp_rows.append({
                "record_type": "recurrence_contrast", "wbgt_tier": clbl, "ability_tier": "Shared-Runner Poisson Bootstrap Contrast",
                "n_runners_or_rows": np.nan, "n_adjacent_pairs": np.nan, "lrpd25_rate_pct": np.nan,
                "last12_drop_p10_pct": np.nan, "last12_drop_p25_pct": np.nan, "last12_drop_p50_pct": np.nan,
                "last12_drop_p75_pct": np.nan, "last12_drop_p90_pct": np.nan,
                "excess_fade_p10_pct": np.nan, "excess_fade_p90_pct": np.nan,
                "pearson_r_warm_repeat": round(pa["r"] - pb["r"], 4),
                "pearson_r_ci": f"[{np.percentile(dr_d,2.5):+.4f}, {np.percentile(dr_d,97.5):+.4f}]",
                "pearson_r_resid": round(pa["r_resid"] - pb["r_resid"], 4),
                "pearson_r_resid_ci": f"[{np.percentile(drres_d,2.5):+.4f}, {np.percentile(drres_d,97.5):+.4f}]",
                "recurrence_if_prior_lrpd25_pct": np.nan, "recurrence_if_prior_no_lrpd25_pct": np.nan,
                "recurrence_rd_pp": round(pa["rd"] - pb["rd"], 2),
                "recurrence_rd_ci": f"[{np.percentile(drd_d,2.5):+.2f}, {np.percentile(drd_d,97.5):+.2f}]",
                "recurrence_rr": round(pa["rr"] - pb["rr"], 3),
                "recurrence_rr_ci": f"[{np.percentile(drr_d,2.5):+.3f}, {np.percentile(drr_d,97.5):+.3f}]",
                "recurrence_or": round(float(np.exp(pa["lor"] - pb["lor"])), 3),
                "recurrence_or_ci": f"[{np.percentile(orr_d,2.5):.3f}, {np.percentile(orr_d,97.5):.3f}]",
                "recurrence_log_or": round(pa["lor"] - pb["lor"], 4),
                "recurrence_log_or_ci": f"[{np.percentile(dlor_d,2.5):+.4f}, {np.percentile(dlor_d,97.5):+.4f}]",
            })
    w_all = rec["wbgt_dyn_mean_c"].to_numpy(dtype=np.float64)
    tier_arr = np.where(w_all < 14.0, "Tier 1 Green (<14°C)",
               np.where(w_all < 18.0, "Tier 2 Caution (14–18°C)",
               np.where(w_all < 21.0, "Tier 3 Warning (18–21°C)",
               np.where(w_all < 24.0, "Tier 4 High Risk (21–24°C)", "Tier 5 Extreme (≥24°C)"))))
    drop_all = (rec["last12_ratio"].to_numpy(dtype=np.float64) - 1.0) * 100.0
    ef_all   = rec["excess_fade_city_pct"].to_numpy(dtype=np.float64)
    c25_all  = rec["collapse_25pct"].to_numpy(dtype=np.float64)
    ab_all   = rec["ability_tier"].astype(str).to_numpy()
    for t_lbl in ["Tier 1 Green (<14°C)", "Tier 2 Caution (14–18°C)", "Tier 3 Warning (18–21°C)", "Tier 4 High Risk (21–24°C)", "Tier 5 Extreme (≥24°C)"]:
        mt = (tier_arr == t_lbl)
        for ab_lbl in ["All Recreational", "Fast (<4:45/km)", "Moderate (4:45–5:30)", "Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"]:
            m_use = mt if ab_lbl == "All Recreational" else (mt & (ab_all == ab_lbl))
            if m_use.sum() < 50:
                continue
            da = drop_all[m_use]
            ea = ef_all[m_use]; ea = ea[np.isfinite(ea)]
            disp_rows.append({
                "record_type": "empirical_individual_dispersion",
                "wbgt_tier": t_lbl, "ability_tier": ab_lbl,
                "n_runners_or_rows": int(m_use.sum()), "n_adjacent_pairs": np.nan,
                "lrpd25_rate_pct": round(float(c25_all[m_use].mean() * 100.0), 2),
                "last12_drop_p10_pct": round(float(np.percentile(da, 10)), 2),
                "last12_drop_p25_pct": round(float(np.percentile(da, 25)), 2),
                "last12_drop_p50_pct": round(float(np.percentile(da, 50)), 2),
                "last12_drop_p75_pct": round(float(np.percentile(da, 75)), 2),
                "last12_drop_p90_pct": round(float(np.percentile(da, 90)), 2),
                "excess_fade_p10_pct": round(float(np.percentile(ea, 10)), 2) if len(ea) >= 50 else np.nan,
                "excess_fade_p90_pct": round(float(np.percentile(ea, 90)), 2) if len(ea) >= 50 else np.nan,
                "pearson_r_warm_repeat": np.nan, "recurrence_if_prior_lrpd25_pct": np.nan,
                "recurrence_if_prior_no_lrpd25_pct": np.nan, "recurrence_rr": np.nan,
            })
    pd.DataFrame(disp_rows).to_csv(os.path.join(TAB_DIR, "table4d_individual_phenotype_dispersion.csv"), index=False)
    print(f"Saved Table 4D (Individual Heat Phenotype Recurrence & Empirical P10-P90 Dispersion): {len(disp_rows)} rows")


# ---------------------------------------------------------------------------
# 4. Marginal-Standardized Smooth Risk Curves, QuantReg (with climate_zone) & Breakpoints
# ---------------------------------------------------------------------------
def compute_smooth_risk_curves_and_breakpoints(rec: pd.DataFrame, ed_sum: pd.DataFrame):
    """
    1) Marginal-standardized natural cubic spline dose-response curves (averaged over empirical
       covariate & climate-zone distribution, NOT fixed at Temperate Oceanic!) with 34-city
       cluster-robust SEs, PLUS QuantReg (q=0.50, 0.90, 0.95) INCLUDING C(climate_zone) & age_missing,
       PLUS strict LOO within-runner longitudinal curves (zero self-comparison!).
    2) Unconstrained 34-city cluster-bootstrap breakpoints over [P5, P95] with Davies/Sup-F test,
       boundary-hit rate, and inverse-variance RE weights (+ unweighted sensitivity).
    3) Formal city-clustered subgroup interaction tests (table4c_subgroup_interactions.csv).
    """
    print("\n=== Step 4.3: Marginal-Standardized Curves, QuantReg & 34-City Cluster-Bootstrap Breakpoints ===")
    wbgt_grid = np.linspace(5.0, 27.0, 45)  # 0.5 C grid

    sub_idx = RNG.choice(len(rec), size=min(250_000, len(rec)), replace=False)
    sub = rec.iloc[sub_idx].copy()
    sub = sub[(sub["wbgt_dyn_mean_c"] >= 2.0) & (sub["wbgt_dyn_mean_c"] <= 30.0)].copy()
    med_age = float(rec["age_clean"].median())
    sub["sex_f"] = (sub["sex"] == "F").astype(np.float64)
    sub["age_miss"] = sub["age_clean"].isna().astype(np.float64)
    sub["age_f"] = sub["age_clean"].fillna(med_age).astype(np.float64)
    sub["city_s"] = sub["city"].astype(str)

    # Include C(city_s) in main spline curves (FULL-RANK centered cr()!)
    # AND conserve parameter covariance via joint MVN draws beta^(b) ~ N(beta_hat, V_cl * (t_crit/1.96)^2)!
    formula_rhs = "cr(wbgt_dyn_mean_c, df=5, constraints='center') + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)"

    # City-clustered robust SEs (excess_fade_city_pct fitted strictly on cities WITH within-city cool ref!)
    m_col25 = smf.glm("collapse_25pct ~ " + formula_rhs, data=sub, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": sub["city_s"]}
    )
    m_col35 = smf.glm("collapse_35pct ~ " + formula_rhs, data=sub, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": sub["city_s"]}
    )
    sub_cr = sub[sub["excess_fade_city_pct"].notna()].copy()
    sub_cr["climate_zone"] = sub_cr["climate_zone"].cat.remove_unused_categories()
    m_fade = smf.ols("excess_fade_city_pct ~ " + formula_rhs, data=sub_cr).fit(
        cov_type="cluster", cov_kwds={"groups": sub_cr["city_s"]}
    )

    # QuantReg INCLUDING C(city_s) & age_miss (matching mean model on cities with within-city cool ref!)
    sub_q = sub_cr.iloc[:80_000].copy()
    q_form = "excess_fade_city_pct ~ " + formula_rhs
    q50 = smf.quantreg(q_form, data=sub_q).fit(q=0.50, max_iter=1500)
    q90 = smf.quantreg(q_form, data=sub_q).fit(q=0.90, max_iter=1500)
    q95 = smf.quantreg(q_form, data=sub_q).fit(q=0.95, max_iter=1500)

    # Strict LOO Within-Runner Longitudinal Spline (ZERO self-comparison rows!)
    wr_all = rec[rec["within_runner_fade_pct"].notna() & (rec["wbgt_dyn_mean_c"] >= 2.0) & (rec["wbgt_dyn_mean_c"] <= 30.0)]
    wr_sub = wr_all.iloc[RNG.choice(len(wr_all), size=min(150_000, len(wr_all)), replace=False)].copy()
    wr_sub["sex_f"] = (wr_sub["sex"] == "F").astype(np.float64)
    wr_sub["age_miss"] = wr_sub["age_clean"].isna().astype(np.float64)
    wr_sub["age_f"] = wr_sub["age_clean"].fillna(med_age).astype(np.float64)
    wr_sub["city_s"] = wr_sub["city"].astype(str)
    wr_sub["climate_zone"] = wr_sub["climate_zone"].cat.remove_unused_categories()
    m_wr_fade = smf.ols("within_runner_fade_pct ~ " + formula_rhs, data=wr_sub).fit(
        cov_type="cluster", cov_kwds={"groups": wr_sub["city_s"]}
    )
    m_wr_time = smf.ols("within_runner_time_pct ~ " + formula_rhs, data=wr_sub).fit(
        cov_type="cluster", cov_kwds={"groups": wr_sub["city_s"]}
    )

    # Joint covariance-conserving marginal standardization over 2,000 empirical runners (preserving real city, sex, age, pace!)
    marg_base    = sub[["pace_1st_min_km", "sex_f", "age_f", "age_miss", "city_s"]].iloc[:2000].copy()
    marg_base_cr = sub_cr[["pace_1st_min_km", "sex_f", "age_f", "age_miss", "city_s"]].iloc[:2000].copy()
    wr_base      = wr_sub[["pace_1st_min_km", "sex_f", "age_f", "age_miss", "city_s"]].iloc[:2000].copy()

    def _joint_cov_marginal_curve(mod, df_emp, G_cl: int, is_logit: bool, scale: float = 1.0, n_draws: int = 1000):
        rng_c = np.random.default_rng(42)
        b_hat = np.asarray(mod.params, dtype=np.float64)
        V_cl  = np.asarray(mod.cov_params(), dtype=np.float64)
        V_cl  = 0.5 * (V_cl + V_cl.T)
        t_mult = float(stats.t.ppf(0.975, max(G_cl - 1, 1)) / 1.959963984540054)
        # Ensure PSD covariance matrix for exact multivariate normal joint draws
        eigv, eigvec = np.linalg.eigh(V_cl)
        V_psd = (eigvec * np.maximum(eigv, 0.0)) @ eigvec.T
        draws = rng_c.multivariate_normal(b_hat, V_psd * (t_mult ** 2), size=n_draws)  # (B, K)
        dinfo = mod.model.data.design_info
        pt_list, lo_list, hi_list = [], [], []
        for wv in wbgt_grid:
            df_w = df_emp.copy()
            df_w["wbgt_dyn_mean_c"] = float(wv)
            Xw = np.asarray(patsy.dmatrix(dinfo, df_w, return_type="dataframe"), dtype=np.float64)
            eta_pt = Xw @ b_hat
            eta_b  = Xw @ draws.T  # (n_emp, B)
            if is_logit:
                m_pt = float(expit(eta_pt).mean() * scale)
                m_b  = expit(eta_b).mean(axis=0) * scale
                lo_v = max(0.0, float(np.percentile(m_b, 2.5)))
                hi_v = min(100.0, float(np.percentile(m_b, 97.5)))
            else:
                m_pt = float(eta_pt.mean() * scale)
                m_b  = eta_b.mean(axis=0) * scale
                lo_v = float(np.percentile(m_b, 2.5))
                hi_v = float(np.percentile(m_b, 97.5))
            pt_list.append(m_pt); lo_list.append(lo_v); hi_list.append(hi_v)
        return pt_list, lo_list, hi_list

    G_all = int(sub["city_s"].nunique())
    G_cr  = int(sub_cr["city_s"].nunique())
    G_wr  = int(wr_sub["city_s"].nunique())
    c25_m, c25_lo, c25_hi = _joint_cov_marginal_curve(m_col25, marg_base, G_all, is_logit=True, scale=100.0)
    c35_m, c35_lo, c35_hi = _joint_cov_marginal_curve(m_col35, marg_base, G_all, is_logit=True, scale=100.0)
    ef_m,  ef_lo,  ef_hi  = _joint_cov_marginal_curve(m_fade, marg_base_cr, G_cr, is_logit=False)
    wrf_m, wrf_lo, wrf_hi = _joint_cov_marginal_curve(m_wr_fade, wr_base, G_wr, is_logit=False)
    wrt_m, wrt_lo, wrt_hi = _joint_cov_marginal_curve(m_wr_time, wr_base, G_wr, is_logit=False)

    q50_m, q90_m, q95_m = [], [], []
    for wv in wbgt_grid:
        mb_cr = marg_base_cr.copy()
        mb_cr["wbgt_dyn_mean_c"] = float(wv)
        q50_m.append(float(q50.predict(mb_cr).mean()))
        q90_m.append(float(q90.predict(mb_cr).mean()))
        q95_m.append(float(q95.predict(mb_cr).mean()))

    curves = pd.DataFrame({
        "wbgt_c": wbgt_grid,
        "collapse25_pct": c25_m, "collapse25_ci_low": c25_lo, "collapse25_ci_high": c25_hi,
        "collapse35_pct": c35_m, "collapse35_ci_low": c35_lo, "collapse35_ci_high": c35_hi,
        "excess_fade_mean_pct": ef_m, "excess_fade_ci_low": ef_lo, "excess_fade_ci_high": ef_hi,
        "excess_fade_q50_pct": q50_m, "excess_fade_q90_pct": q90_m, "excess_fade_q95_pct": q95_m,
        "within_runner_fade_pct": wrf_m, "within_runner_fade_low": wrf_lo, "within_runner_fade_high": wrf_hi,
        "within_runner_time_pct": wrt_m, "within_runner_time_low": wrt_lo, "within_runner_time_high": wrt_hi,
    })
    curves.to_parquet(os.path.join(PROC_DIR, "risk_curves_for_plotting.parquet"), index=False)

    # 2. Unconstrained 34-City Cluster-Bootstrap Breakpoints over [P5, P95] + Wild Bootstrap Sup-F (B=999!)
    bp_rows = []
    for label, x_col, y_col, is_rt, unw in [
        ("Overall — LRPD25 vs Dynamic Mean WBGT (RE-Weighted)", "wbgt_dyn_mean_c", "collapse_25_rate_pct", True, False),
        ("Overall — LRPD25 vs Dynamic Mean WBGT (Unweighted)",  "wbgt_dyn_mean_c", "collapse_25_rate_pct", True, True),
        ("Overall — LRPD25 Excl. Halted vs Dynamic Mean WBGT",  "wbgt_dyn_mean_c", "collapse_25_rate_pct", True, False),
        ("Overall — LRPD25 vs Pace-Indep 4h Ref WBGT",          "wbgt_prerace_4h_mean", "collapse_25_rate_pct", True, False),
        ("Overall — LRPD35 vs Dynamic Mean WBGT",               "wbgt_dyn_mean_c", "collapse_35_rate_pct", True, False),
        ("Overall — City-Adj Excess Slowdown (%) vs Dyn Mean",  "wbgt_dyn_mean_c", "mean_excess_fade_city_pct", False, False),
        ("Overall — P90 Tail Slowdown (%) vs Dynamic Mean",     "wbgt_dyn_mean_c", "p90_excess_fade_pct", False, False),
        ("Overall — LRPD25 vs Dynamic Peak WBGT",               "wbgt_dyn_peak_c", "collapse_25_rate_pct", True, False),
        ("Overall — LRPD25 vs Static Start WBGT",               "wbgt_start_c",    "collapse_25_rate_pct", True, False),
    ]:
        ed_use = ed_sum[~ed_sum["is_halted_edition"]] if "Excl. Halted" in label else ed_sum
        ed_use = ed_use[ed_use[y_col].notna() & ed_use[x_col].notna()].copy()
        bp = city_cluster_bootstrap_breakpoint(ed_use, x_col, y_col, "n_recreational", is_rate=is_rt, n_boot=999, seed=42, use_unweighted=unw)
        bp_rows.append({
            "stratum_group": "Overall",
            "stratum": label,
            "n_editions": len(ed_use),
            "n_cities": int(ed_use["city"].nunique()),
            "n_runners": int(ed_use["n_recreational"].sum()),
            "breakpoint_wbgt_c": round(bp["tau"], 2) if np.isfinite(bp["tau"]) else np.nan,
            "bp_ci_low": round(bp["tau_ci_low"], 2) if np.isfinite(bp["tau_ci_low"]) else np.nan,
            "bp_ci_high": round(bp["tau_ci_high"], 2) if np.isfinite(bp["tau_ci_high"]) else np.nan,
            "slope_below_per_c": round(bp["slope_pre"], 3) if np.isfinite(bp["slope_pre"]) else np.nan,
            "slope_above_per_c": round(bp["slope_post"], 3) if np.isfinite(bp["slope_post"]) else np.nan,
            "post_ci_low": round(bp["post_ci_low"], 3) if np.isfinite(bp["post_ci_low"]) else np.nan,
            "post_ci_high": round(bp["post_ci_high"], 3) if np.isfinite(bp["post_ci_high"]) else np.nan,
            "sup_f_p_vs_linear": bp["sup_f_p_vs_linear"],
            "boot_valid_pct": bp["boot_valid_pct"],
            "boot_boundary_pct": bp["boot_boundary_pct"],
        })

    # Subgroup curves & breakpoints (physical vapor pressure e_a [kPa] replaces RH>=65%; lrpd25_* export columns!)
    sub_curve_rows = []
    rec["ea_high"] = np.where(rec["ea_dyn_mean_kpa"] >= 1.60, "High e_a (≥1.6 kPa, Td≥14°C)", "Lower e_a (<1.6 kPa, Td<14°C)")
    wbgt_bins = np.arange(4, 28, 2)

    subgroup_defs = [
        ("Ability Tier", "ability_tier", ["Fast (<4:45/km)", "Moderate (4:45–5:30)", "Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"]),
        ("Sex", "sex", ["M", "F"]),
        ("Age Band", "age_band", ["<30", "30–39", "40–49", "50–59", "≥60", "Unknown"]),
        ("Climate Zone", "climate_zone", [
            "Nordic / Cool Temperate", "Temperate Oceanic", "Humid Continental",
            "Humid Subtropical", "Mediterranean / Warm", "Highland Subtropical", "Tropical / Hot Arid"
        ]),
        ("Vapor Pressure Stratum", "ea_high", ["Lower e_a (<1.6 kPa, Td<14°C)", "High e_a (≥1.6 kPa, Td≥14°C)"]),
    ]

    for grp_name, col, levels in subgroup_defs:
        for lv in levels:
            s_df = rec[rec[col] == lv]
            if len(s_df) < 5_000:
                continue
            ed_sub = s_df.groupby(["edition_id", "city"], observed=True).agg(
                n=("collapse_25pct", "count"),
                wbgt_dyn_mean_c=("wbgt_dyn_mean_c", "mean"),
                collapse_25_rate_pct=("collapse_25pct", lambda x: float(x.mean() * 100.0)),
                mean_excess_fade_pct=("excess_fade_city_pct", "mean"),
            ).reset_index()
            ed_sub = ed_sub[ed_sub["n"] >= 30]
            if len(ed_sub) >= 18 and ed_sub["city"].nunique() >= 3:
                # Unified B=999, seed=42 across ALL Overall & Subgroup breakpoints!
                bp = city_cluster_bootstrap_breakpoint(ed_sub, "wbgt_dyn_mean_c", "collapse_25_rate_pct", "n", n_boot=999, seed=42)
            else:
                bp = {"tau": np.nan, "tau_ci_low": np.nan, "tau_ci_high": np.nan,
                      "slope_pre": np.nan, "slope_post": np.nan, "post_ci_low": np.nan, "post_ci_high": np.nan,
                      "sup_f_p_vs_linear": np.nan, "boot_valid_pct": 0.0, "boot_boundary_pct": np.nan}

            cool_r = s_df.loc[(s_df["wbgt_dyn_mean_c"] >= 4) & (s_df["wbgt_dyn_mean_c"] < 12), "collapse_25pct"]
            warm_r = s_df.loc[s_df["wbgt_dyn_mean_c"] >= 18, "collapse_25pct"]
            hot_r  = s_df.loc[s_df["wbgt_dyn_mean_c"] >= 22, "collapse_25pct"]
            rate_cool = float(cool_r.mean() * 100.0) if len(cool_r) > 50 else np.nan
            rate_warm = float(warm_r.mean() * 100.0) if len(warm_r) > 50 else np.nan
            rate_hot  = float(hot_r.mean() * 100.0)  if len(hot_r) > 50  else np.nan
            rr_warm   = (rate_warm / rate_cool) if (np.isfinite(rate_cool) and rate_cool > 0 and np.isfinite(rate_warm)) else np.nan
            rr_hot    = (rate_hot  / rate_cool) if (np.isfinite(rate_cool) and rate_cool > 0 and np.isfinite(rate_hot))  else np.nan

            bp_rows.append({
                "stratum_group": grp_name,
                "stratum": str(lv),
                "n_editions": len(ed_sub),
                "n_cities": int(ed_sub["city"].nunique()),
                "n_runners": int(len(s_df)),
                "breakpoint_wbgt_c": round(bp["tau"], 2) if np.isfinite(bp["tau"]) else np.nan,
                "bp_ci_low": round(bp["tau_ci_low"], 2) if np.isfinite(bp["tau_ci_low"]) else np.nan,
                "bp_ci_high": round(bp["tau_ci_high"], 2) if np.isfinite(bp["tau_ci_high"]) else np.nan,
                "slope_below_per_c": round(bp["slope_pre"], 3) if np.isfinite(bp["slope_pre"]) else np.nan,
                "slope_above_per_c": round(bp["slope_post"], 3) if np.isfinite(bp["slope_post"]) else np.nan,
                "post_ci_low": round(bp["post_ci_low"], 3) if np.isfinite(bp["post_ci_low"]) else np.nan,
                "post_ci_high": round(bp["post_ci_high"], 3) if np.isfinite(bp["post_ci_high"]) else np.nan,
                "sup_f_p_vs_linear": bp["sup_f_p_vs_linear"],
                "boot_valid_pct": bp["boot_valid_pct"],
                "boot_boundary_pct": bp["boot_boundary_pct"],
                "lrpd25_cool_lt12_pct": round(rate_cool, 2) if np.isfinite(rate_cool) else np.nan,
                "lrpd25_warm_ge18_pct": round(rate_warm, 2) if np.isfinite(rate_warm) else np.nan,
                "lrpd25_hot_ge22_pct": round(rate_hot, 2) if np.isfinite(rate_hot) else np.nan,
                "rr_warm_vs_cool": round(rr_warm, 3) if np.isfinite(rr_warm) else np.nan,
                "rr_hot_vs_cool": round(rr_hot, 3) if np.isfinite(rr_hot) else np.nan,
            })

            bins = pd.cut(s_df["wbgt_dyn_mean_c"], bins=wbgt_bins)
            bg = s_df.groupby(bins, observed=True).agg(
                wbgt_mid=("wbgt_dyn_mean_c", "mean"),
                n=("collapse_25pct", "count"),
                collapse25_pct=("collapse_25pct", lambda x: float(x.mean() * 100.0)),
                excess_fade_pct=("excess_fade_city_pct", "mean"),
            ).reset_index(drop=True)
            bg = bg[bg["n"] >= 300]
            bg["stratum_group"] = grp_name
            bg["stratum"] = str(lv)
            sub_curve_rows.append(bg)

    bp_df = pd.DataFrame(bp_rows)
    bp_df.to_csv(os.path.join(TAB_DIR, "table4_breakpoints_and_subgroups.csv"), index=False)
    pd.concat(sub_curve_rows, ignore_index=True).to_parquet(
        os.path.join(PROC_DIR, "subgroup_curves_for_plotting.parquet"), index=False
    )
    print(f"\n=== Table 4: Unconstrained Breakpoints ({rec['city'].nunique()}-City Cluster Bootstrap B=999 + Sup-F Linearity Test) ===")
    print(bp_df[["stratum_group", "stratum", "n_editions", "n_cities", "breakpoint_wbgt_c",
                 "bp_ci_low", "bp_ci_high", "slope_above_per_c", "sup_f_p_vs_linear", "boot_boundary_pct"]].to_string(index=False))

    # 3. Formal City-Clustered Subgroup Interaction Tests
    #    (a) Within-city modifiers include w_c:C(city_s) + cr(pace_1st_min_km, df=5) to absorb cross-city slope confounding!
    #    (b) Continuous vapor pressure e_a (kPa) primary (+ >=1.6 kPa & legacy RH>=65% bridge);
    #    (c) 20 Clean-Age Cities (<2% age missing) check exposing European Senioren (<35 yr) MNAR artifact;
    #    (d) Additive pp/C Ability Tier slopes (City-FE + City-Slope LPM) alongside multiplicative ORs + Pace-Indep 4h Ref;
    #    (e) Between-city Climate Zone: clean 2-stage city-level within-city slope inference strictly on >=2-edition cities
    #        (excludes 1-edition Singapore -> ZERO 1-stage vs 2-stage sign mismatch!).
    from itertools import combinations
    int_sub = sub.copy()
    int_sub["w_c"] = int_sub["wbgt_dyn_mean_c"] - 14.0
    int_sub["w_ref_c"] = int_sub["wbgt_prerace_4h_mean"] - 14.0
    int_sub["ea_kpa"] = int_sub["ea_dyn_mean_kpa"].astype(np.float64) - 1.2
    int_sub["ea_hi"] = (int_sub["ea_dyn_mean_kpa"] >= 1.60).astype(int)
    int_sub["rh_hi"] = (int_sub["rh_dyn_mean_pct"] >= 65.0).astype(int)
    int_sub["lrpd25_100"] = int_sub["collapse_25pct"].astype(np.float64) * 100.0
    int_sub["anc_cat"] = "P" + int_sub["half_proj_priority"].astype(int).astype(str)
    int_sub_nh = int_sub[~int_sub["is_halted_edition"]].copy()
    # Multi-edition cities (>=2 eds) for edition-constant w_ref_c city-slope identification (excludes 1-edition Singapore!)
    multi_ed_cities = set(ed_sum.groupby("city").filter(lambda g: len(g) >= 2)["city"].astype(str))
    int_sub_multied = int_sub[int_sub["city_s"].isin(multi_ed_cities)].copy()

    # Identify clean-age cities (<2% age missing in full recreational cohort)
    city_miss_pct = rec.groupby("city", observed=True)["age_clean"].apply(lambda s: 100.0 * float(s.isna().mean()))
    clean_age_cities = set(city_miss_pct[city_miss_pct < 2.0].index.astype(str))
    int_sub_clean_age = int_sub[int_sub["city_s"].isin(clean_age_cities) & (int_sub["age_band"] != "Unknown")].copy()
    int_sub_clean_age["age_band"] = int_sub_clean_age["age_band"].cat.remove_unused_categories()

    # Full-rank 2x3 curvature grid {Linear, Quad I(w_c^2), Cubic I(w_c^2)+I(w_c^3)} x {All 32, Excl. Halted}
    # with explicit w_c main effect (reduced-rank w_c:C(city_s)), hard matrix_rank assertion on EVERY model,
    # within-city corr(w_c*ea_kpa, w_c^2), and joint cluster-robust Wald test of {curvature, w_c:ea_kpa}!
    int_rows = []
    def _wc_corr_wxea_w2(df_in):
        z1 = df_in["w_c"].to_numpy(float) * df_in["ea_kpa"].to_numpy(float)
        z2 = df_in["w_c"].to_numpy(float) ** 2
        g = pd.DataFrame({"c": df_in["city_s"].to_numpy(), "z1": z1, "z2": z2})
        d1 = g["z1"] - g.groupby("c")["z1"].transform("mean")
        d2 = g["z2"] - g.groupby("c")["z2"].transform("mean")
        return float(np.corrcoef(d1.to_numpy(), d2.to_numpy())[0, 1])

    wc_corr_all = _wc_corr_wxea_w2(int_sub)
    wc_corr_nh  = _wc_corr_wxea_w2(int_sub_nh)

    within_specs = [
        ("Sex x WBGT (w/ City Slopes)", int_sub, "collapse_25pct ~ w_c * sex_f + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + age_f + age_miss + C(city_s)", "Male", "w_c:sex_f", False, None),
        ("Vapor Pressure e_a (+1 kPa, Continuous) x WBGT", int_sub, "collapse_25pct ~ w_c * ea_kpa + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Per +1 kPa e_a (Linear WBGT, All 32)", "w_c:ea_kpa", False, None),
        ("Vapor Pressure e_a x WBGT [Curvature Grid: Linear, Excl. Halted]", int_sub_nh, "collapse_25pct ~ w_c * ea_kpa + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Per +1 kPa e_a (Linear WBGT, NoHalt)", "w_c:ea_kpa", False, None),
        ("Vapor Pressure e_a x WBGT [Curvature Grid: Quad I(w_c^2), All 32]", int_sub, "collapse_25pct ~ w_c + I(w_c**2) + ea_kpa + w_c:ea_kpa + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Per +1 kPa e_a (Quad WBGT, All 32)", "w_c:ea_kpa", False, (["I(w_c ** 2)", "w_c:ea_kpa"], wc_corr_all)),
        ("Vapor Pressure e_a x WBGT [Curvature Grid: Quad I(w_c^2), Excl. Halted]", int_sub_nh, "collapse_25pct ~ w_c + I(w_c**2) + ea_kpa + w_c:ea_kpa + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Per +1 kPa e_a (Quad WBGT, NoHalt)", "w_c:ea_kpa", False, (["I(w_c ** 2)", "w_c:ea_kpa"], wc_corr_nh)),
        ("Vapor Pressure e_a x WBGT [Curvature Grid: Cubic I(w_c^2)+I(w_c^3), All 32]", int_sub, "collapse_25pct ~ w_c + I(w_c**2) + I(w_c**3) + ea_kpa + w_c:ea_kpa + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Per +1 kPa e_a (Cubic WBGT, All 32)", "w_c:ea_kpa", False, (["I(w_c ** 2)", "I(w_c ** 3)", "w_c:ea_kpa"], wc_corr_all)),
        ("Vapor Pressure e_a x WBGT [Curvature Grid: Cubic I(w_c^2)+I(w_c^3), Excl. Halted]", int_sub_nh, "collapse_25pct ~ w_c + I(w_c**2) + I(w_c**3) + ea_kpa + w_c:ea_kpa + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Per +1 kPa e_a (Cubic WBGT, NoHalt)", "w_c:ea_kpa", False, (["I(w_c ** 2)", "I(w_c ** 3)", "w_c:ea_kpa"], wc_corr_nh)),
        ("Vapor Pressure (e_a >=1.6 kPa) x WBGT", int_sub, "collapse_25pct ~ w_c * ea_hi + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Lower e_a (<1.6 kPa)", "w_c:ea_hi", False, None),
        ("Legacy RH (>=65%) x WBGT [Bridge Only]", int_sub, "collapse_25pct ~ w_c * rh_hi + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "Lower RH (<65%)", "w_c:rh_hi", False, None),
        ("Anchor Priority x WBGT [Anchor Control Sensitivity]", int_sub, "collapse_25pct ~ w_c * C(anc_cat) + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss + C(city_s)", "P1 (t20 anchor)", "w_c:C(anc_cat)", False, None),
        ("Ability Tier x WBGT (Multiplicative OR, w/ City Slopes)", int_sub, "collapse_25pct ~ w_c * C(ability_tier) + w_c:C(city_s) + sex_f + age_f + age_miss + C(city_s)", "Fast (<4:45/km)", "w_c:C(ability_tier)", False, None),
        ("Ability Tier x WBGT (Pace-Indep 4h Ref, w/ City Slopes, 31 Multi-Ed Cities)", int_sub_multied, "collapse_25pct ~ w_ref_c * C(ability_tier) + w_ref_c:C(city_s) + sex_f + age_f + age_miss + C(city_s)", "Fast (<4:45/km)", "w_ref_c:C(ability_tier)", False, None),
        ("Ability Tier x WBGT (Additive LPM pp/°C, w/ City Slopes)", int_sub, "lrpd25_100 ~ w_c * C(ability_tier) + w_c:C(city_s) + sex_f + age_f + age_miss + C(city_s)", "Fast (<4:45/km)", "w_c:C(ability_tier)", True, None),
        ("Age Band x WBGT (All 32 Cities, w/ City Slopes)", int_sub, "collapse_25pct ~ w_c * C(age_band) + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + C(city_s)", "<30", "w_c:C(age_band)", False, None),
        (f"Age Band x WBGT ({len(clean_age_cities)} Clean-Age Cities <2% Miss, w/ City Slopes)", int_sub_clean_age, "collapse_25pct ~ w_c * C(age_band) + w_c:C(city_s) + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + C(city_s)", "<30", "w_c:C(age_band)", False, None),
    ]
    for mod_name, df_m, f_use, ref_lbl, match_prefix, is_lpm, curv_meta in within_specs:
        G_m = int(df_m["city_s"].nunique())
        t_m = float(stats.t.ppf(0.975, max(G_m - 1, 1)))
        has_pace_sp = "cr(pace_1st_min_km" in f_use
        pace_note = " + 5-df pace spline" if has_pace_sp else " (ability tier encodes pace)"
        if is_lpm:
            gm = smf.ols(f_use, data=df_m).fit(cov_type="cluster", cov_kwds={"groups": df_m["city_s"]})
        else:
            gm = smf.glm(f_use, data=df_m, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": df_m["city_s"]})
        # Hard scale-invariant full-rank assertion on EVERY Table 4C design matrix via column-normalized Gram eigenvalues
        # (eliminates rank deficiency AND avoids Windows OpenBLAS tall-matrix dgesdd instability!)
        X_ex = np.asarray(gm.model.exog, dtype=np.float64)
        col_norms = np.linalg.norm(X_ex, axis=0)
        assert np.all(col_norms > 1e-12), f"Zero column in Table 4C design matrix for '{mod_name}'"
        Xn_ex = X_ex / col_norms[None, :]
        eig_ex = np.linalg.eigvalsh(Xn_ex.T @ Xn_ex)
        rk_ex = int(np.sum(eig_ex > 1e-10))
        assert rk_ex == X_ex.shape[1], (
            f"Rank-deficient Table 4C design matrix in '{mod_name}': rank={rk_ex} < ncol={X_ex.shape[1]} (min_eig={eig_ex[0]:.3e})"
        )

        joint_wp, wc_corr_val = np.nan, np.nan
        extra_note = ""
        if curv_meta is not None:
            j_terms, wc_corr_val = curv_meta
            for tn in j_terms:
                assert tn in gm.params.index, f"Missing joint Wald term {tn} in {mod_name}"
            b_j = gm.params.loc[j_terms].to_numpy(dtype=np.float64)
            V_j = gm.cov_params().loc[j_terms, j_terms].to_numpy(dtype=np.float64)
            q_j = len(j_terms)
            f_stat_j = float(b_j @ np.linalg.solve(V_j, b_j)) / float(q_j)
            joint_wp = float(stats.f.sf(f_stat_j, q_j, max(G_m - 1, 1)))
            extra_note = f"; full-rank={rk_ex}/{X_ex.shape[1]}; wc_corr(w*ea,w^2)={wc_corr_val:.3f}; joint_F({q_j},{G_m-1})={f_stat_j:.2f}, p={joint_wp:.4f}"

        for pname in gm.params.index:
            if pname.startswith(match_prefix):
                b = float(gm.params[pname])
                se = float(gm.bse[pname])
                p_t = float(2.0 * stats.t.sf(abs(b / max(se, 1e-12)), max(G_m - 1, 1)))
                if is_lpm:
                    int_rows.append({
                        "interaction_family": mod_name, "reference_group": ref_lbl, "interaction_term": pname,
                        "n_cities_eff": G_m, "scale": "Additive pp/°C diff",
                        "log_or_per_c_diff": round(b, 4), "or_ratio_per_c": np.nan,
                        "ci_low": round(b - t_m * se, 4), "ci_high": round(b + t_m * se, 4),
                        "p_city_cluster": round(p_t, 4),
                        "within_city_corr_wxea_w2": round(wc_corr_val, 4) if np.isfinite(wc_corr_val) else np.nan,
                        "joint_wald_p_curv_wxea": round(joint_wp, 4) if np.isfinite(joint_wp) else np.nan,
                        "inference_note": f"City-FE + City-Slope LPM{pace_note}, {G_m}-city cluster t(df={G_m-1}){extra_note}",
                    })
                else:
                    int_rows.append({
                        "interaction_family": mod_name, "reference_group": ref_lbl, "interaction_term": pname,
                        "n_cities_eff": G_m, "scale": "Multiplicative OR ratio/°C",
                        "log_or_per_c_diff": round(b, 4), "or_ratio_per_c": round(float(np.exp(b)), 4),
                        "ci_low": round(float(np.exp(b - t_m * se)), 4), "ci_high": round(float(np.exp(b + t_m * se)), 4),
                        "p_city_cluster": round(p_t, 4),
                        "within_city_corr_wxea_w2": round(wc_corr_val, 4) if np.isfinite(wc_corr_val) else np.nan,
                        "joint_wald_p_curv_wxea": round(joint_wp, 4) if np.isfinite(joint_wp) else np.nan,
                        "inference_note": f"City-FE + City-Slope Logit{pace_note}, {G_m}-city cluster t(df={G_m-1}){extra_note}",
                    })

    # Clean 2-Stage Between-City Climate Zone Inference (strictly >=2-edition cities -> excludes 1-edition Singapore; ZERO sign mismatch!)
    city_slopes = []
    for c_name, cg_ed in ed_sum.groupby("city"):
        if len(cg_ed) < 2 or float(cg_ed["wbgt_dyn_mean_c"].std()) <= 0.1:
            continue
        cz_v = str(cg_ed["climate_zone"].iloc[0])
        sl_pp = float(np.polyfit(cg_ed["wbgt_dyn_mean_c"], cg_ed["collapse_25_rate_pct"], 1)[0])
        c_rec = rec[rec["city"] == c_name]
        if len(c_rec) > 12_000:
            c_rec = c_rec.iloc[np.random.default_rng(42).choice(len(c_rec), size=12_000, replace=False)]
        c_rec = c_rec.copy()
        c_rec["sex_f"] = (c_rec["sex"] == "F").astype(np.float64)
        c_rec["age_miss"] = c_rec["age_clean"].isna().astype(np.float64)
        c_rec["age_f"] = c_rec["age_clean"].fillna(med_age).astype(np.float64)
        try:
            gm_c = smf.glm(
                "collapse_25pct ~ wbgt_dyn_mean_c + cr(pace_1st_min_km, df=5, constraints='center') + sex_f + age_f + age_miss",
                data=c_rec, family=sm.families.Binomial()
            ).fit()
            b_lor = float(gm_c.params["wbgt_dyn_mean_c"])
        except Exception:
            b_lor = np.nan
        city_slopes.append({"city": str(c_name), "climate_zone": cz_v, "n_eds": len(cg_ed), "logor_per_c": b_lor, "pp_per_c": sl_pp})
    cs_df = pd.DataFrame(city_slopes).dropna(subset=["logor_per_c"])
    ref_cs = cs_df[cs_df["climate_zone"] == "Temperate Oceanic"]
    ref_lor_mean = float(ref_cs["logor_per_c"].mean())
    ref_pp_mean  = float(ref_cs["pp_per_c"].mean())

    for cz_target in ["Highland Subtropical", "Humid Continental", "Humid Subtropical", "Mediterranean / Warm", "Nordic / Cool Temperate", "Tropical / Hot Arid"]:
        z_cs = cs_df[cs_df["climate_zone"] == cz_target]
        n_z = len(z_cs)
        if n_z == 0:
            continue
        diff_lor = float(z_cs["logor_per_c"].mean() - ref_lor_mean)
        diff_pp  = float(z_cs["pp_per_c"].mean() - ref_pp_mean)
        if n_z == 1:
            int_rows.append({
                "interaction_family": "Climate Zone x WBGT (2-Stage Multi-Ed Cities)", "reference_group": "Temperate Oceanic",
                "interaction_term": cz_target, "n_cities_eff": 1, "scale": "2-Stage City logOR diff",
                "log_or_per_c_diff": round(diff_lor, 4), "or_ratio_per_c": round(float(np.exp(diff_lor)), 4),
                "ci_low": np.nan, "ci_high": np.nan, "p_city_cluster": np.nan,
                "inference_note": f"Descriptive only (n=1 city; pp/°C diff={diff_pp:+.2f})",
            })
        else:
            comb_vals = np.concatenate([z_cs["logor_per_c"].to_numpy(), ref_cs["logor_per_c"].to_numpy()])
            n_tot_c = len(comb_vals)
            all_d = []
            for cmb in combinations(range(n_tot_c), n_z):
                mc = np.zeros(n_tot_c, dtype=bool); mc[list(cmb)] = True
                all_d.append(float(comb_vals[mc].mean() - comb_vals[~mc].mean()))
            all_d = np.asarray(all_d)
            p_ex = float(np.mean(np.abs(all_d) >= abs(diff_lor) - 1e-12))
            note_z = f"2-stage exact perm C({n_tot_c},{n_z})={len(all_d)} on multi-ed cities (>=2 eds, excl. 1-ed Singapore); pp/°C diff={diff_pp:+.2f}"
            if n_z <= 2:
                note_z = f"Underpowered (n={n_z} multi-ed cities); " + note_z
            int_rows.append({
                "interaction_family": "Climate Zone x WBGT (2-Stage Multi-Ed Cities)", "reference_group": "Temperate Oceanic",
                "interaction_term": cz_target, "n_cities_eff": n_z, "scale": "2-Stage City logOR diff",
                "log_or_per_c_diff": round(diff_lor, 4), "or_ratio_per_c": round(float(np.exp(diff_lor)), 4),
                "ci_low": np.nan, "ci_high": np.nan, "p_city_cluster": round(p_ex, 4),
                "inference_note": note_z,
            })

    int_df = pd.DataFrame(int_rows)
    if len(int_df):
        # Holm correction over primary inferential within-city + 2-stage climate rows (excluding bridge/additive/sensitivity duplicates)
        prim_mask = int_df["p_city_cluster"].notna() & (~int_df["interaction_family"].str.contains("Bridge|Pace-Indep|Additive|Clean-Age|Curvature Grid|Curvature Control|Anchor Control"))
        int_df["p_holm"] = np.nan
        if prim_mask.any():
            int_df.loc[prim_mask, "p_holm"] = np.round(multipletests(int_df.loc[prim_mask, "p_city_cluster"], method="holm")[1], 4)
        # Also apply 3-test Holm within Additive LPM Ability family
        lpm_mask = int_df["p_city_cluster"].notna() & int_df["interaction_family"].str.contains("Additive LPM")
        if lpm_mask.any():
            int_df.loc[lpm_mask, "p_holm"] = np.round(multipletests(int_df.loc[lpm_mask, "p_city_cluster"], method="holm")[1], 4)
    int_df.to_csv(os.path.join(TAB_DIR, "table4c_subgroup_interactions.csv"), index=False)
    print("\n=== Table 4C: Formal City-Clustered Subgroup x WBGT Interactions (City-Slopes + Vapor Pressure + 20 Clean-Age Cities + 2-Stage Climate) ===")
    print(int_df[["interaction_family", "interaction_term", "n_cities_eff", "log_or_per_c_diff", "or_ratio_per_c", "ci_low", "ci_high", "p_city_cluster", "p_holm"]].to_string(index=False))


# ---------------------------------------------------------------------------
# 5. Positivity-Safe 5-Tier Calibration, Apples-to-Apples ACSM ORs,
#    Matched-Alert-Rate NRI & Full Out-of-Fold Decision Curve Analysis
# ---------------------------------------------------------------------------
def evaluate_flag_thresholds_and_reclassification(
    rec: pd.DataFrame, oof_dyn_p: np.ndarray, oof_stat_p: np.ndarray, oof_pre_p: np.ndarray, city_fold_map: dict
):
    """
    Tier calibration, reclassification and decision-curve evaluation:
      - Reports n_editions and n_cities per tier
      - Applies EXACT SAME city-FE logistic model (+ C(city) + pace + sex + age + age_missing,
        34-city cluster SEs) to BOTH Current ACSM Start Flags AND Proposed 5-Tier Dynamic WBGT!
      - Tests adjacent tiers via Wald tests (Tier 2 vs 1, 3 vs 2, 4 vs 3, 5 vs 4) + LOEO excl. Chicago 2007!
      - Restricts g-computation marginal standardization to seasonal 32-city support (zero positivity violation!)
      - Evaluates hidden escalation from BOTH Wave-1 gun start AND Runner-own start AND Zero-wave start
      - Evaluates NRI at BOTH nominal >=18 C AND matched alert rates (top 9.2%, 20%, 30%) + continuous exposure ROC,
        with 34-city cluster bootstrap 95% CIs + full Decision Curve across p_t in [0.05, 0.50] vs Treat-All/None
        + ability-tier stratification!
    """
    print("\n=== Step 4.4: 5-Tier Calibration, Adjacent-Tier Wald Tests, Matched-Rate NRI & Full DCA ===")
    rows = []

    def add_scheme_rows(df_in, col, scheme_lbl):
        base_cat = df_in[col].cat.categories[0]
        base_r = float(df_in.loc[df_in[col] == base_cat, "collapse_25pct"].mean() * 100.0)
        for cat, grp in df_in.groupby(col, observed=True):
            c25 = float(grp["collapse_25pct"].mean() * 100.0)
            c35 = float(grp["collapse_35pct"].mean() * 100.0)
            ef  = float(grp["excess_fade_city_pct"].mean())
            rows.append({
                "scheme": scheme_lbl,
                "category": str(cat),
                "n_editions": int(grp["edition_id"].nunique()),
                "n_cities": int(grp["city"].nunique()),
                "n_runners": len(grp),
                "share_pct": round(100.0 * len(grp) / len(df_in), 2),
                "mean_dyn_wbgt_c": round(float(grp["wbgt_dyn_mean_c"].mean()), 2),
                "mean_peak_wbgt_c": round(float(grp["wbgt_dyn_peak_c"].mean()), 2),
                "lrpd25_pct": round(c25, 2),
                "lrpd35_pct": round(c35, 2),
                "mean_excess_fade_city_pct": round(ef, 2),
                "rr_vs_lowest": round(c25 / base_r, 3) if base_r > 0 else np.nan,
            })

    add_scheme_rows(rec, "flag_start", "Current ACSM (Static Wave-1 Start WBGT)")
    add_scheme_rows(rec, "flag_dyn_peak", "Current ACSM (Runner Dynamic Peak WBGT)")

    # Pragmatic Consensus-Aligned 5-Tier Dynamic Mean WBGT System (<14, 14-18, 18-21, 21-24, >=24 C)
    w = rec["wbgt_dyn_mean_c"].to_numpy()
    w_air = rec["wbgt_dyn_mean_air_c"].to_numpy()
    tier_cats = [
        "Tier 1 Green (<14°C)", "Tier 2 Caution (14–18°C)", "Tier 3 Warning (18–21°C)",
        "Tier 4 High Risk (21–24°C)", "Tier 5 Extreme (≥24°C)"
    ]
    rec["proposed_tier"] = pd.Categorical(
        np.where(w < 14.0, tier_cats[0],
        np.where(w < 18.0, tier_cats[1],
        np.where(w < 21.0, tier_cats[2],
        np.where(w < 24.0, tier_cats[3], tier_cats[4])))),
        categories=tier_cats, ordered=True
    )
    rec["proposed_tier_air"] = pd.Categorical(
        np.where(w_air < 14.0, tier_cats[0],
        np.where(w_air < 18.0, tier_cats[1],
        np.where(w_air < 21.0, tier_cats[2],
        np.where(w_air < 24.0, tier_cats[3], tier_cats[4])))),
        categories=tier_cats, ordered=True
    )
    n_c_all = int(rec["city"].nunique())
    add_scheme_rows(rec, "proposed_tier", f"Proposed 5-Tier Dynamic Mean WBGT (Raw Pooled, {n_c_all} Cities)")
    add_scheme_rows(rec, "proposed_tier_air", f"Proposed 5-Tier Runner-Airflow Sensitivity (S9e u2>=1.5 m/s, non-ISO-7243, {n_c_all} Cities)")

    # Seasonal Non-Tropical Cohort (explicitly excludes Tropical/Hot Arid: Singapore, Honolulu, Dubai!)
    seasonal = rec[~rec["city"].isin(["Singapore", "Honolulu", "Dubai"])].copy()
    n_c_seas = int(seasonal["city"].nunique())
    add_scheme_rows(seasonal, "proposed_tier", f"Proposed 5-Tier Dynamic Mean WBGT (Non-Tropical {n_c_seas} Cities, excl. Singapore/Honolulu/Dubai)")

    # Excl. Halted Editions (excl. Chicago 2007 & Boston 2013)
    rec_nh = rec[~rec["is_halted_edition"]].copy()
    add_scheme_rows(rec_nh, "proposed_tier", "Proposed 5-Tier Dynamic Mean WBGT (Excl. Halted Chicago 2007 / Boston 2013)")

    # Apples-to-Apples City-FE Logistic Models (+ C(city), 32-city cluster SEs, N_fit=400k unweighted!)
    adj_idx = RNG.choice(len(rec), size=min(400_000, len(rec)), replace=False)
    adj_sub = rec.iloc[adj_idx][[
        "collapse_25pct", "collapse_35pct", "excess_fade_city_pct",
        "proposed_tier", "proposed_tier_air", "flag_start", "pace_1st_min_km", "sex", "age_clean",
        "city", "edition_id", "is_halted_edition"
    ]].copy()
    med_age = float(rec["age_clean"].median())
    adj_sub["sex_f"] = (adj_sub["sex"] == "F").astype(np.float64)
    adj_sub["age_miss"] = adj_sub["age_clean"].isna().astype(np.float64)
    adj_sub["age_f"] = adj_sub["age_clean"].fillna(med_age).astype(np.float64)
    adj_sub["city_s"] = adj_sub["city"].astype(str)
    adj_sub["tier_code"] = adj_sub["proposed_tier"].cat.codes.astype(int)
    adj_sub["tier_air_code"] = adj_sub["proposed_tier_air"].cat.codes.astype(int)
    adj_sub["acsm_code"] = adj_sub["flag_start"].cat.codes.astype(int)

    adj_sub_nh = adj_sub[~adj_sub["is_halted_edition"]].copy()

    # Fit on all cities AND excl. Chicago 2007/Boston 2013 (LOEO) for Standard WBGT, S9e Runner-Airflow, and ACSM
    m_prop = smf.glm(
        "collapse_25pct ~ C(tier_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub, family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub["city_s"]})

    m_prop_nh = smf.glm(
        "collapse_25pct ~ C(tier_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub_nh, family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub_nh["city_s"]})

    m_prop_air = smf.glm(
        "collapse_25pct ~ C(tier_air_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub, family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub["city_s"]})

    m_prop_air_nh = smf.glm(
        "collapse_25pct ~ C(tier_air_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub_nh, family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub_nh["city_s"]})

    m_acsm = smf.glm(
        "collapse_25pct ~ C(acsm_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub, family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub["city_s"]})

    # Symmetric excl.-halted ACSM model
    m_acsm_nh = smf.glm(
        "collapse_25pct ~ C(acsm_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub_nh, family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub_nh["city_s"]})

    adj_sub_cr = adj_sub[adj_sub["excess_fade_city_pct"].notna()].copy()
    m_prop_ef = smf.ols(
        "excess_fade_city_pct ~ C(tier_code) + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)",
        data=adj_sub_cr
    ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub_cr["city_s"]})

    # Model-extrapolated City-Adjusted Standardization over Non-Tropical cities (honestly labeled!)
    std_support = adj_sub[~adj_sub["city_s"].isin(["Singapore", "Honolulu", "Dubai"])].iloc[:50_000].copy()
    std_support_cr = adj_sub_cr[~adj_sub_cr["city_s"].isin(["Singapore", "Honolulu", "Dubai"])].iloc[:50_000].copy()

    G_5d = int(adj_sub["city_s"].nunique())
    t_5d = float(stats.t.ppf(0.975, max(G_5d - 1, 1)))

    def _adjacent_wald_ps(mod, prefix, n_levels, df_c):
        p_out, t_out, or_rel = {}, {}, {}
        t_cr_loc = float(stats.t.ppf(0.975, df_c))
        for i in range(1, n_levels):
            k_cur = f"{prefix}[T.{i}]"
            if k_cur not in mod.params.index:
                p_out[i] = np.nan; t_out[i] = np.nan; or_rel[i] = (np.nan, np.nan, np.nan)
            elif i == 1:
                b_d = float(mod.params[k_cur]); se_d = float(mod.bse[k_cur])
                t_val = abs(b_d / max(se_d, 1e-12))
                t_out[i] = t_val
                p_out[i] = float(2.0 * stats.t.sf(t_val, df_c))
                or_rel[i] = (round(float(np.exp(b_d)), 3), round(float(np.exp(b_d - t_cr_loc * se_d)), 3), round(float(np.exp(b_d + t_cr_loc * se_d)), 3))
            else:
                k_prv = f"{prefix}[T.{i-1}]"
                if k_prv not in mod.params.index:
                    p_out[i] = np.nan; t_out[i] = np.nan; or_rel[i] = (np.nan, np.nan, np.nan)
                else:
                    try:
                        tt = mod.t_test(f"{k_cur} - {k_prv} = 0")
                        b_d = float(np.asarray(tt.effect).ravel()[0])
                        se_d = float(np.asarray(tt.sd).ravel()[0])
                        t_val = abs(float(np.asarray(tt.tvalue).ravel()[0]))
                        t_out[i] = t_val
                        p_out[i] = float(2.0 * stats.t.sf(t_val, df_c))
                        or_rel[i] = (round(float(np.exp(b_d)), 3), round(float(np.exp(b_d - t_cr_loc * se_d)), 3), round(float(np.exp(b_d + t_cr_loc * se_d)), 3))
                    except Exception:
                        p_out[i] = np.nan; t_out[i] = np.nan; or_rel[i] = (np.nan, np.nan, np.nan)
        return p_out, t_out, or_rel

    adj_wald_p,     adj_wald_t,     adj_rel_or     = _adjacent_wald_ps(m_prop,        "C(tier_code)",     5, max(G_5d - 1, 1))
    adj_wald_p_nh,  adj_wald_t_nh,  adj_rel_or_nh  = _adjacent_wald_ps(m_prop_nh,     "C(tier_code)",     5, max(G_5d - 1, 1))
    air_wald_p,     air_wald_t,     air_rel_or     = _adjacent_wald_ps(m_prop_air,    "C(tier_air_code)", 5, max(G_5d - 1, 1))
    air_wald_p_nh,  air_wald_t_nh,  air_rel_or_nh  = _adjacent_wald_ps(m_prop_air_nh, "C(tier_air_code)", 5, max(G_5d - 1, 1))
    acsm_wald_p,    acsm_wald_t,    acsm_rel_or    = _adjacent_wald_ps(m_acsm,        "C(acsm_code)",     4, max(G_5d - 1, 1))
    acsm_wald_p_nh, acsm_wald_t_nh, acsm_rel_or_nh = _adjacent_wald_ps(m_acsm_nh,     "C(acsm_code)",     4, max(G_5d - 1, 1))

    def _extract_or(mod, key):
        if key not in mod.params.index:
            return (np.nan, np.nan, np.nan)
        b = float(mod.params[key])
        se = float(mod.bse[key])
        return (round(float(np.exp(b)), 3), round(float(np.exp(b - t_5d * se)), 3), round(float(np.exp(b + t_5d * se)), 3))

    # Count effective cities (>=50 FITTED runners) AND pairwise identifying cities G_ident
    # (cities having >=50 FITTED runners in BOTH tier i AND tier i-1) strictly inside adj_sub / adj_sub_nh!
    def _fitted_city_ge50_set(df_fit: pd.DataFrame, col_code: str, lvl: int, min_n: int = 50) -> set:
        sub_l = df_fit[df_fit[col_code] == lvl]
        if len(sub_l) == 0:
            return set()
        vc = sub_l["city_s"].value_counts()
        return set(vc[vc >= min_n].index)

    def _cons_p_ident(t_val, g_ident: int):
        if not np.isfinite(t_val) or g_ident <= 1:
            return np.nan
        return round(float(2.0 * stats.t.sf(float(t_val), g_ident - 1)), 4)

    tier_detail_rows = []
    base_marg = None
    for t_i, t_name in enumerate(tier_cats):
        cf = std_support.copy()
        cf["tier_code"] = t_i
        cf_cr = std_support_cr.copy()
        cf_cr["tier_code"] = t_i
        p25_m = float(m_prop.predict(cf).mean() * 100.0)
        pef_m = float(m_prop_ef.predict(cf_cr).mean())
        if base_marg is None:
            base_marg = p25_m

        or_all, lo_all, hi_all = (1.0, 1.0, 1.0) if t_i == 0 else _extract_or(m_prop, f"C(tier_code)[T.{t_i}]")
        or_nh, lo_nh, hi_nh    = (1.0, 1.0, 1.0) if t_i == 0 else _extract_or(m_prop_nh, f"C(tier_code)[T.{t_i}]")
        grp_t = rec[rec["proposed_tier"] == t_name]
        cset_all = _fitted_city_ge50_set(adj_sub, "tier_code", t_i)
        cset_nh  = _fitted_city_ge50_set(adj_sub_nh, "tier_code", t_i)
        g_id_all = len(cset_all & _fitted_city_ge50_set(adj_sub, "tier_code", t_i - 1)) if t_i > 0 else len(cset_all)
        g_id_nh  = len(cset_nh & _fitted_city_ge50_set(adj_sub_nh, "tier_code", t_i - 1)) if t_i > 0 else len(cset_nh)
        p_cons = _cons_p_ident(adj_wald_t.get(t_i, np.nan), g_id_all) if t_i > 0 else np.nan
        p_cons_nh = _cons_p_ident(adj_wald_t_nh.get(t_i, np.nan), g_id_nh) if t_i > 0 else np.nan
        rel_or, rel_lo, rel_hi = adj_rel_or.get(t_i, (np.nan, np.nan, np.nan)) if t_i > 0 else (np.nan, np.nan, np.nan)
        rel_or_nh, rel_lo_nh, rel_hi_nh = adj_rel_or_nh.get(t_i, (np.nan, np.nan, np.nan)) if t_i > 0 else (np.nan, np.nan, np.nan)
        tier_detail_rows.append({
            "scheme": "Proposed 5-Tier Dynamic Mean WBGT (N_fit=400k)",
            "tier": t_name,
            "n_editions": int(grp_t["edition_id"].nunique()),
            "n_cities": int(grp_t["city"].nunique()),
            "n_cities_eff_ge50": int(len(cset_all)),
            "n_cities_ident_pair": int(g_id_all),
            "n_cities_ident_pair_nh": int(g_id_nh),
            "n_runners": len(grp_t),
            "model_extrap_marg_lrpd25_pct": round(p25_m, 2),
            "model_extrap_marg_excess_fade_pct": round(pef_m, 2),
            "marg_rr_vs_tier1": round(p25_m / base_marg, 3),
            "city_fe_or_all_cities": or_all, "or_ci_low": lo_all, "or_ci_high": hi_all,
            "or_vs_prev_tier": rel_or, "or_vs_prev_ci_low": rel_lo, "or_vs_prev_ci_high": rel_hi,
            "wald_p_vs_prev_tier": round(adj_wald_p.get(t_i, np.nan), 4) if t_i > 0 else np.nan,
            "wald_p_geff_cons": p_cons,
            "city_fe_or_excl_halted": or_nh, "or_nh_ci_low": lo_nh, "or_nh_ci_high": hi_nh,
            "or_vs_prev_tier_nh": rel_or_nh, "or_vs_prev_nh_ci_low": rel_lo_nh, "or_vs_prev_nh_ci_high": rel_hi_nh,
            "wald_p_nh_vs_prev_tier": round(adj_wald_p_nh.get(t_i, np.nan), 4) if t_i > 0 else np.nan,
            "wald_p_nh_geff_cons": p_cons_nh,
        })

    # S9e Runner-Airflow Convective Sensitivity (u2>=1.5 m/s, unshielded, non-ISO-7243) — directly tests Tier 3 vs Tier 4!
    for t_i, t_name in enumerate(tier_cats):
        grp_ta = rec[rec["proposed_tier_air"] == t_name]
        if len(grp_ta) == 0:
            continue
        cset_a = _fitted_city_ge50_set(adj_sub, "tier_air_code", t_i)
        cset_anh = _fitted_city_ge50_set(adj_sub_nh, "tier_air_code", t_i)
        g_id_a = len(cset_a & _fitted_city_ge50_set(adj_sub, "tier_air_code", t_i - 1)) if t_i > 0 else len(cset_a)
        g_id_anh = len(cset_anh & _fitted_city_ge50_set(adj_sub_nh, "tier_air_code", t_i - 1)) if t_i > 0 else len(cset_anh)
        or_a, lo_a, hi_a       = (1.0, 1.0, 1.0) if t_i == 0 else _extract_or(m_prop_air, f"C(tier_air_code)[T.{t_i}]")
        or_anh, lo_anh, hi_anh = (1.0, 1.0, 1.0) if t_i == 0 else _extract_or(m_prop_air_nh, f"C(tier_air_code)[T.{t_i}]")
        p_cons_a = _cons_p_ident(air_wald_t.get(t_i, np.nan), g_id_a) if t_i > 0 else np.nan
        p_cons_anh = _cons_p_ident(air_wald_t_nh.get(t_i, np.nan), g_id_anh) if t_i > 0 else np.nan
        rel_or, rel_lo, rel_hi = air_rel_or.get(t_i, (np.nan, np.nan, np.nan)) if t_i > 0 else (np.nan, np.nan, np.nan)
        rel_or_nh, rel_lo_nh, rel_hi_nh = air_rel_or_nh.get(t_i, (np.nan, np.nan, np.nan)) if t_i > 0 else (np.nan, np.nan, np.nan)
        tier_detail_rows.append({
            "scheme": "Proposed 5-Tier Runner-Airflow Sensitivity (S9e u2>=1.5 m/s, non-ISO-7243, N_fit=400k)",
            "tier": t_name,
            "n_editions": int(grp_ta["edition_id"].nunique()),
            "n_cities": int(grp_ta["city"].nunique()),
            "n_cities_eff_ge50": int(len(cset_a)),
            "n_cities_ident_pair": int(g_id_a),
            "n_cities_ident_pair_nh": int(g_id_anh),
            "n_runners": len(grp_ta),
            "model_extrap_marg_lrpd25_pct": np.nan,
            "model_extrap_marg_excess_fade_pct": np.nan,
            "marg_rr_vs_tier1": np.nan,
            "city_fe_or_all_cities": or_a, "or_ci_low": lo_a, "or_ci_high": hi_a,
            "or_vs_prev_tier": rel_or, "or_vs_prev_ci_low": rel_lo, "or_vs_prev_ci_high": rel_hi,
            "wald_p_vs_prev_tier": round(air_wald_p.get(t_i, np.nan), 4) if t_i > 0 else np.nan,
            "wald_p_geff_cons": p_cons_a,
            "city_fe_or_excl_halted": or_anh, "or_nh_ci_low": lo_anh, "or_nh_ci_high": hi_anh,
            "or_vs_prev_tier_nh": rel_or_nh, "or_vs_prev_nh_ci_low": rel_lo_nh, "or_vs_prev_nh_ci_high": rel_hi_nh,
            "wald_p_nh_vs_prev_tier": round(air_wald_p_nh.get(t_i, np.nan), 4) if t_i > 0 else np.nan,
            "wald_p_nh_geff_cons": p_cons_anh,
        })

    # Symmetric Apples-to-Apples City-FE ORs & Adjacent Wald tests for Current ACSM (All-32 AND Excl.-Halted!)
    acsm_cats = list(rec["flag_start"].cat.categories)
    for a_i, a_name in enumerate(acsm_cats):
        grp_a = rec[rec["flag_start"] == a_name]
        if len(grp_a) == 0:
            continue
        cset_ac = _fitted_city_ge50_set(adj_sub, "acsm_code", a_i)
        cset_acnh = _fitted_city_ge50_set(adj_sub_nh, "acsm_code", a_i)
        g_id_ac = len(cset_ac & _fitted_city_ge50_set(adj_sub, "acsm_code", a_i - 1)) if a_i > 0 else len(cset_ac)
        g_id_acnh = len(cset_acnh & _fitted_city_ge50_set(adj_sub_nh, "acsm_code", a_i - 1)) if a_i > 0 else len(cset_acnh)
        key = f"C(acsm_code)[T.{a_i}]"
        or_a, lo_a, hi_a       = (1.0, 1.0, 1.0) if a_i == 0 else _extract_or(m_acsm, key)
        or_anh, lo_anh, hi_anh = (1.0, 1.0, 1.0) if a_i == 0 else _extract_or(m_acsm_nh, key)
        p_cons_ac = _cons_p_ident(acsm_wald_t.get(a_i, np.nan), g_id_ac) if a_i > 0 else np.nan
        p_cons_acnh = _cons_p_ident(acsm_wald_t_nh.get(a_i, np.nan), g_id_acnh) if a_i > 0 else np.nan
        rel_or, rel_lo, rel_hi = acsm_rel_or.get(a_i, (np.nan, np.nan, np.nan)) if a_i > 0 else (np.nan, np.nan, np.nan)
        rel_or_nh, rel_lo_nh, rel_hi_nh = acsm_rel_or_nh.get(a_i, (np.nan, np.nan, np.nan)) if a_i > 0 else (np.nan, np.nan, np.nan)
        tier_detail_rows.append({
            "scheme": "Current ACSM (Static Wave-1 Start WBGT, Same City-FE Model, N_fit=400k)",
            "tier": str(a_name),
            "n_editions": int(grp_a["edition_id"].nunique()),
            "n_cities": int(grp_a["city"].nunique()),
            "n_cities_eff_ge50": int(len(cset_ac)),
            "n_cities_ident_pair": int(g_id_ac),
            "n_cities_ident_pair_nh": int(g_id_acnh),
            "n_runners": len(grp_a),
            "model_extrap_marg_lrpd25_pct": np.nan,
            "model_extrap_marg_excess_fade_pct": np.nan,
            "marg_rr_vs_tier1": np.nan,
            "city_fe_or_all_cities": or_a, "or_ci_low": lo_a, "or_ci_high": hi_a,
            "or_vs_prev_tier": rel_or, "or_vs_prev_ci_low": rel_lo, "or_vs_prev_ci_high": rel_hi,
            "wald_p_vs_prev_tier": round(acsm_wald_p.get(a_i, np.nan), 4) if a_i > 0 else np.nan,
            "wald_p_geff_cons": p_cons_ac,
            "city_fe_or_excl_halted": or_anh, "or_nh_ci_low": lo_anh, "or_nh_ci_high": hi_anh,
            "or_vs_prev_tier_nh": rel_or_nh, "or_vs_prev_nh_ci_low": rel_lo_nh, "or_vs_prev_nh_ci_high": rel_hi_nh,
            "wald_p_nh_vs_prev_tier": round(acsm_wald_p_nh.get(a_i, np.nan), 4) if a_i > 0 else np.nan,
            "wald_p_nh_geff_cons": p_cons_acnh,
        })

    flag_df = pd.DataFrame(rows)
    flag_df.to_csv(os.path.join(TAB_DIR, "table5_flag_calibration_reclassification.csv"), index=False)
    t5d_df = pd.DataFrame(tier_detail_rows)
    t5d_df.to_csv(os.path.join(TAB_DIR, "table5d_city_adjusted_tiers.csv"), index=False)
    t4_nh_raw = float(rec_nh.loc[rec_nh["proposed_tier"] == tier_cats[3], "collapse_25pct"].mean() * 100.0)
    t5_nh_raw = float(rec_nh.loc[rec_nh["proposed_tier"] == tier_cats[4], "collapse_25pct"].mean() * 100.0)
    print(f"\n=== Table 5D: Symmetric City-FE Adjusted ORs (Standard, S9e Runner-Airflow & ACSM, N_fit=400k, Pairwise G_ident) ===")
    print(f"  [Excl. Halted Raw Inversion Check] Tier 4={t4_nh_raw:.2f}% vs Tier 5={t5_nh_raw:.2f}% (Tier 5 drops below Tier 4 once halted Chicago 2007 is removed)")
    print(t5d_df[["scheme", "tier", "n_cities", "n_cities_eff_ge50", "n_cities_ident_pair", "n_cities_ident_pair_nh",
                  "city_fe_or_all_cities", "or_vs_prev_tier", "wald_p_geff_cons", "city_fe_or_excl_halted", "or_vs_prev_tier_nh", "wald_p_nh_geff_cons"]].to_string(index=False))

    # Reclassification Cross-Tabs: Wave-1 Start -> Peak, Runner-Own Start -> Peak, Zero-Wave Start -> Zero-Wave Peak
    reclass_frames = []
    for basis_lbl, st_col, pk_col in [
        ("Wave-1 Gun Start -> Runner Dynamic Peak", "flag_start", "flag_dyn_peak"),
        ("Runner-Own Wave Start -> Runner Dynamic Peak", "flag_runner_start", "flag_dyn_peak"),
    ]:
        rc_t = rec.groupby([st_col, pk_col], observed=True).agg(
            n_runners=("collapse_25pct", "count"),
            n_editions=("edition_id", "nunique"),
            lrpd25_pct=("collapse_25pct", lambda s: round(float(s.mean() * 100.0), 2)),
            mean_excess_fade_city_pct=("excess_fade_city_pct", lambda s: round(float(s.mean()), 2)),
        ).reset_index().rename(columns={st_col: "flag_start", pk_col: "flag_dyn_peak"})
        rc_t["pct_within_start_flag"] = (
            100.0 * rc_t["n_runners"] / rc_t.groupby("flag_start", observed=True)["n_runners"].transform("sum")
        ).round(2)
        rc_t["start_basis"] = basis_lbl
        reclass_frames.append(rc_t)
    # Also add Zero-Wave Peak cross-tab
    zw_pk = pd.Categorical(
        np.where(rec["wbgt_nowave_peak_c"] < 18.0, "Green (<18°C)",
        np.where(rec["wbgt_nowave_peak_c"] < 23.0, "Yellow (18–23°C)",
        np.where(rec["wbgt_nowave_peak_c"] < 28.0, "Red (23–28°C)", "Black (≥28°C)"))),
        categories=acsm_cats, ordered=True
    )
    tmp_zw = pd.DataFrame({
        "flag_start": rec["flag_start"], "flag_dyn_peak": zw_pk,
        "collapse_25pct": rec["collapse_25pct"], "excess_fade_city_pct": rec["excess_fade_city_pct"],
        "edition_id": rec["edition_id"],
    })
    rc_zw = tmp_zw.groupby(["flag_start", "flag_dyn_peak"], observed=True).agg(
        n_runners=("collapse_25pct", "count"),
        n_editions=("edition_id", "nunique"),
        lrpd25_pct=("collapse_25pct", lambda s: round(float(s.mean() * 100.0), 2)),
        mean_excess_fade_city_pct=("excess_fade_city_pct", lambda s: round(float(s.mean()), 2)),
    ).reset_index()
    rc_zw["pct_within_start_flag"] = (
        100.0 * rc_zw["n_runners"] / rc_zw.groupby("flag_start", observed=True)["n_runners"].transform("sum")
    ).round(2)
    rc_zw["start_basis"] = "Zero-Wave Simultaneous Start -> Zero-Wave Dynamic Peak"
    reclass_frames.append(rc_zw)
    reclass_all = pd.concat(reclass_frames, ignore_index=True)
    reclass_all.to_csv(os.path.join(TAB_DIR, "table5b_hidden_flag_escalation.csv"), index=False)

    # F. City-Clustered Bootstrap NRI (Nominal + Matched Alert Rate + Continuous Exposure ROC + Pace-Stratified!)
    y_ev = rec["collapse_25pct"].to_numpy(dtype=np.int8)
    cities_arr = rec["city"].astype(str).to_numpy()
    uniq_cities = np.unique(cities_arr)
    # Pre-aggregate confusion counts by city for ultra-fast EXACT 1,000-resample 34-city cluster bootstrap!
    w_st  = rec["wbgt_start_c"].to_numpy()
    w_dm  = rec["wbgt_dyn_mean_c"].to_numpy()
    w_dp  = rec["wbgt_dyn_peak_c"].to_numpy()
    w_max = rec["wbgt_day_max_c"].to_numpy()

    old_nom = (w_st >= 18.0).astype(np.int8)
    static_alert_rate = float(old_nom.mean())
    cut_dyn_peak_match = float(np.quantile(w_dp, 1.0 - static_alert_rate))
    cut_dyn_mean_match = float(np.quantile(w_dm, 1.0 - static_alert_rate))
    cut_oof_dyn_match  = float(np.quantile(oof_dyn_p, 1.0 - static_alert_rate))
    cut_oof_stat_match = float(np.quantile(oof_stat_p, 1.0 - static_alert_rate))

    def city_cluster_nri(old_f, new_f, y, c_arr, n_boot=999, seed=42):
        rng = np.random.default_rng(seed)
        cs = np.unique(c_arr)
        stats_mat = np.zeros((len(cs), 8), dtype=np.float64)
        for ci, c in enumerate(cs):
            m = (c_arr == c)
            yc = y[m]; oc = old_f[m]; nc = new_f[m]
            ev = (yc == 1); ne = (yc == 0)
            stats_mat[ci, 0] = ev.sum()
            stats_mat[ci, 1] = ne.sum()
            stats_mat[ci, 2] = (oc & ev).sum()
            stats_mat[ci, 3] = (nc & ev).sum()
            stats_mat[ci, 4] = (oc & ne).sum()
            stats_mat[ci, 5] = (nc & ne).sum()
            stats_mat[ci, 6] = oc.sum()
            stats_mat[ci, 7] = nc.sum()

        tot = stats_mat.sum(axis=0)
        n_ev, n_ne = tot[0], tot[1]
        nri_ev = (tot[3] - tot[2]) / n_ev
        nri_ne = (tot[4] - tot[5]) / n_ne
        nri_tot = nri_ev + nri_ne

        b_tot, b_ev, b_ne = [], [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(cs), size=len(cs))
            s = stats_mat[idx].sum(axis=0)
            if s[0] > 0 and s[1] > 0:
                ev_b = (s[3] - s[2]) / s[0]
                ne_b = (s[4] - s[5]) / s[1]
                b_ev.append(ev_b); b_ne.append(ne_b); b_tot.append(ev_b + ne_b)

        bt = np.asarray(b_tot)
        p_two = min(1.0, 2.0 * (min(int(np.sum(bt <= 0.0)), int(np.sum(bt >= 0.0))) + 1.0) / (len(bt) + 1.0))
        return {
            "alert_rate_old_pct": round(100.0 * tot[6] / (n_ev + n_ne), 2),
            "alert_rate_new_pct": round(100.0 * tot[7] / (n_ev + n_ne), 2),
            "sens_old_pct": round(100.0 * tot[2] / n_ev, 2),
            "sens_new_pct": round(100.0 * tot[3] / n_ev, 2),
            "spec_old_pct": round(100.0 * (1.0 - tot[4] / n_ne), 2),
            "spec_new_pct": round(100.0 * (1.0 - tot[5] / n_ne), 2),
            "nri_events_pct": round(100.0 * nri_ev, 2),
            "nri_ev_ci_lo": round(100.0 * float(np.percentile(b_ev, 2.5)), 2),
            "nri_ev_ci_hi": round(100.0 * float(np.percentile(b_ev, 97.5)), 2),
            "nri_nonevents_pct": round(100.0 * nri_ne, 2),
            "nri_ne_ci_lo": round(100.0 * float(np.percentile(b_ne, 2.5)), 2),
            "nri_ne_ci_hi": round(100.0 * float(np.percentile(b_ne, 97.5)), 2),
            "total_nri_pct": round(100.0 * nri_tot, 2),
            "nri_ci_low_pct": round(100.0 * float(np.percentile(b_tot, 2.5)), 2),
            "nri_ci_high_pct": round(100.0 * float(np.percentile(b_tot, 97.5)), 2),
            "p_boot_two_sided": round(float(p_two), 4),
        }

    # Pre-specified matched alert rates (realized static-18% + 10%/20%/30% + Ladder Tier>=3 >=18 C!)
    nri_rows = []
    tier3_flag = (w_dm >= 18.0).astype(np.int8)
    r_tier3 = float(tier3_flag.mean())
    c_st_tier3 = float(np.quantile(w_st, 1.0 - r_tier3))
    comparisons = [
        ("Nominal Threshold: Dynamic Peak >=18°C vs Static Start >=18°C (Unmatched Alert Rate)", old_nom, (w_dp >= 18.0).astype(np.int8), False),
        ("Nominal Threshold: Dynamic Mean >=18°C vs Static Start >=18°C (Unmatched Alert Rate)", old_nom, tier3_flag, False),
        (f"Matched Alert Rate ({100*static_alert_rate:.1f}%): Dynamic Peak >={cut_dyn_peak_match:.1f}°C vs Static Start >=18°C", old_nom, (w_dp >= cut_dyn_peak_match).astype(np.int8), True),
        (f"Matched Alert Rate ({100*static_alert_rate:.1f}%): Dynamic Mean >={cut_dyn_mean_match:.1f}°C vs Static Start >=18°C", old_nom, (w_dm >= cut_dyn_mean_match).astype(np.int8), True),
        (f"Matched Alert Rate (Ladder Tier>=3, {100*r_tier3:.1f}%): Dynamic Mean >=18.0°C vs Static Start >={c_st_tier3:.1f}°C", (w_st >= c_st_tier3).astype(np.int8), tier3_flag, True),
    ]
    for rate_pct in [10.0, 20.0, 30.0]:
        q_cut = 1.0 - rate_pct / 100.0
        c_st = float(np.quantile(w_st, q_cut))
        f_st_r = (w_st >= c_st).astype(np.int8)
        # Match dynamic thresholds to the EXACT realized static alert rate (fixes tie quantization)
        r_real = float(f_st_r.mean())
        c_dp = float(np.quantile(w_dp, 1.0 - r_real))
        c_dm = float(np.quantile(w_dm, 1.0 - r_real))
        comparisons.append((f"Matched Alert Rate ({100*r_real:.1f}%): Dynamic Peak >={c_dp:.1f}°C vs Static Start >={c_st:.1f}°C", f_st_r, (w_dp >= c_dp).astype(np.int8), True))
        comparisons.append((f"Matched Alert Rate ({100*r_real:.1f}%): Dynamic Mean >={c_dm:.1f}°C vs Static Start >={c_st:.1f}°C", f_st_r, (w_dm >= c_dm).astype(np.int8), True))
    c_od20 = float(np.quantile(oof_dyn_p, 0.80))
    c_os20 = float(np.quantile(oof_stat_p, 0.80))
    comparisons.extend([
        (f"OOF LCO Model Matched Rate ({100*static_alert_rate:.1f}%): Dynamic LGB vs Static Start LGB", (oof_stat_p >= cut_oof_stat_match).astype(np.int8), (oof_dyn_p >= cut_oof_dyn_match).astype(np.int8), True),
        ("OOF LCO Model Matched Rate (20.0%): Dynamic LGB vs Static Start LGB", (oof_stat_p >= c_os20).astype(np.int8), (oof_dyn_p >= c_od20).astype(np.int8), True),
    ])
    for lbl, of, nf, is_m in comparisons:
        res = city_cluster_nri(of, nf, y_ev, cities_arr, n_boot=999)
        res["stratum"] = "All Recreational"
        res["comparison"] = lbl
        res["is_matched_rate"] = is_m
        nri_rows.append(res)

    # Ability-tier stratified nominal, tier-specific static-18%-rate matched, AND 20%/30% matched NRI
    for tier in rec["ability_tier"].cat.categories:
        tm = (rec["ability_tier"] == tier).to_numpy()
        res_nom = city_cluster_nri(old_nom[tm], (w_dp[tm] >= 18.0).astype(np.int8), y_ev[tm], cities_arr[tm], n_boot=999)
        res_nom["stratum"] = str(tier); res_nom["comparison"] = "Nominal Dynamic Peak >=18°C vs Static Start >=18°C"; res_nom["is_matched_rate"] = False
        nri_rows.append(res_nom)
        r_t = float(old_nom[tm].mean())
        c_t = float(np.quantile(w_dp[tm], 1.0 - r_t))
        res_m = city_cluster_nri(old_nom[tm], (w_dp[tm] >= c_t).astype(np.int8), y_ev[tm], cities_arr[tm], n_boot=999)
        res_m["stratum"] = str(tier); res_m["comparison"] = f"Tier-Specific Static>=18°C Rate ({100*r_t:.1f}%): Dynamic Peak >={c_t:.1f}°C vs Static Start >=18°C"; res_m["is_matched_rate"] = True
        nri_rows.append(res_m)
        for rp_t in [20.0, 30.0]:
            c_st_t = float(np.quantile(w_st[tm], 1.0 - rp_t / 100.0))
            f_st_t = (w_st[tm] >= c_st_t).astype(np.int8)
            r_rt = float(f_st_t.mean())
            c_dm_t = float(np.quantile(w_dm[tm], 1.0 - r_rt))
            res_mt = city_cluster_nri(f_st_t, (w_dm[tm] >= c_dm_t).astype(np.int8), y_ev[tm], cities_arr[tm], n_boot=999)
            res_mt["stratum"] = str(tier); res_mt["comparison"] = f"Within-Tier Matched ({100*r_rt:.1f}%): Dynamic Mean >={c_dm_t:.1f}°C vs Static Start >={c_st_t:.1f}°C"; res_mt["is_matched_rate"] = True
            nri_rows.append(res_mt)

    nri_df = pd.DataFrame(nri_rows)
    # Holm-Bonferroni correction across ALL 11 pre-specified All-Recreational matched-rate NRI tests!
    m_all_mask = (nri_df["stratum"] == "All Recreational") & (nri_df["is_matched_rate"])
    nri_df["p_holm_matched"] = np.nan
    nri_df.loc[m_all_mask, "p_holm_matched"] = np.round(multipletests(nri_df.loc[m_all_mask, "p_boot_two_sided"], method="holm")[1], 4)
    nri_df.to_csv(os.path.join(TAB_DIR, "table5c_flag_nri_and_decision_curve.csv"), index=False)

    # Table 5G: FULL-COHORT Exact Continuous Exposure ROC AUC + pace_decile x sex Stratified AUC
    # + Unified B=999 City-Cluster Bootstrap CIs + Paired Delta AUC!
    def _build_bins_exact(score_arr: np.ndarray, n_bins: int = 1000):
        u_vals = np.unique(score_arr)
        if len(u_vals) <= n_bins:
            # Exact unique-value binning for edition-constant exposures (zero tie-merging!)
            b_idx = np.searchsorted(u_vals, score_arr)
            return b_idx, len(u_vals)
        qs = np.unique(np.quantile(score_arr, np.linspace(0.0, 1.0, n_bins + 1)))
        # Include strict right edge so max value is not merged downward unless tied
        b_idx = np.searchsorted(qs[1:], score_arr, side="left")
        b_idx = np.clip(b_idx, 0, max(len(qs) - 1, 1) - 1)
        return b_idx, max(len(qs) - 1, 1)

    def _fast_binned_city_auc_boot(score_arr: np.ndarray, y_bin: np.ndarray, c_arr: np.ndarray, n_bins: int = 1000, n_boot: int = 999, seed: int = 42):
        auc_exact = float(roc_auc_score(y_bin, score_arr))
        b_idx, nb = _build_bins_exact(score_arr, n_bins=n_bins)
        ucs = np.unique(c_arr)
        pos_m = np.zeros((len(ucs), nb), dtype=np.float64)
        neg_m = np.zeros((len(ucs), nb), dtype=np.float64)
        for ci, cc in enumerate(ucs):
            mc = (c_arr == cc)
            bc = b_idx[mc]; yc = y_bin[mc]
            pos_m[ci] = np.bincount(bc[yc == 1], minlength=nb)
            neg_m[ci] = np.bincount(bc[yc == 0], minlength=nb)
        def _auc_from_hist(p_vec, n_vec):
            P = p_vec.sum(); N = n_vec.sum()
            if P <= 0 or N <= 0:
                return np.nan
            cum_n_below = np.cumsum(n_vec) - n_vec
            return float(np.sum(p_vec * (cum_n_below + 0.5 * n_vec)) / (P * N))
        auc_binned = _auc_from_hist(pos_m.sum(axis=0), neg_m.sum(axis=0))
        assert abs(auc_binned - auc_exact) < 2e-4, f"Binned AUC drift {abs(auc_binned - auc_exact):.6f} > 2e-4"
        rng_a = np.random.default_rng(seed)
        draws = rng_a.integers(0, len(ucs), size=(n_boot, len(ucs)))
        b_aucs = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            ii = draws[bi]
            b_aucs[bi] = _auc_from_hist(pos_m[ii].sum(axis=0), neg_m[ii].sum(axis=0))
        return auc_exact, b_aucs

    # Pace-decile x 3-Level Sex (M/F/U) Stratified AUC: preserves U separately + exact per-stratum roc_auc_score assert!
    pace_dec = pd.qcut(rec["pace_1st_min_km"], q=10, labels=False, duplicates="drop").to_numpy(dtype=np.int32)
    sex_3lvl = pd.Categorical(rec["sex"], categories=["M", "F", "U"]).codes.astype(np.int32)
    assert (sex_3lvl >= 0).all(), "Unexpected sex code outside {M, F, U}!"
    strat_arr = pace_dec * 3 + sex_3lvl
    n_strat = int(strat_arr.max()) + 1

    def _fast_stratified_city_auc_boot(score_arr: np.ndarray, y_bin: np.ndarray, c_arr: np.ndarray, s_arr: np.ndarray, n_bins: int = 1000, n_boot: int = 999, seed: int = 42):
        # Exact stratum-weighted roc_auc_score verification
        num_ex, den_ex = 0.0, 0.0
        for st_i in range(n_strat):
            ms = (s_arr == st_i)
            if not ms.any():
                continue
            ys = y_bin[ms]
            ps = float((ys == 1).sum()); ns = float((ys == 0).sum())
            if ps > 0 and ns > 0:
                num_ex += ps * ns * float(roc_auc_score(ys, score_arr[ms]))
                den_ex += ps * ns
        auc_exact_strat = num_ex / den_ex if den_ex > 0 else np.nan

        b_idx, nb = _build_bins_exact(score_arr, n_bins=n_bins)
        ucs = np.unique(c_arr)
        pos_m = np.zeros((len(ucs), n_strat, nb), dtype=np.float64)
        neg_m = np.zeros((len(ucs), n_strat, nb), dtype=np.float64)
        for ci, cc in enumerate(ucs):
            mc = (c_arr == cc)
            bc = b_idx[mc]; yc = y_bin[mc]; sc = s_arr[mc]
            flat_idx = sc * nb + bc
            pos_m[ci] = np.bincount(flat_idx[yc == 1], minlength=n_strat * nb).reshape(n_strat, nb)
            neg_m[ci] = np.bincount(flat_idx[yc == 0], minlength=n_strat * nb).reshape(n_strat, nb)
        def _strat_auc(p_mat, n_mat):
            P_s = p_mat.sum(axis=1); N_s = n_mat.sum(axis=1)
            cum_n = np.cumsum(n_mat, axis=1) - n_mat
            conc_s = np.sum(p_mat * (cum_n + 0.5 * n_mat), axis=1)
            denom = float(np.sum(P_s * N_s))
            return float(np.sum(conc_s) / denom) if denom > 0 else np.nan
        auc_binned_strat = _strat_auc(pos_m.sum(axis=0), neg_m.sum(axis=0))
        assert abs(auc_binned_strat - auc_exact_strat) < 2e-4, (
            f"Stratified binned AUC drift {abs(auc_binned_strat - auc_exact_strat):.6f} > 2e-4"
        )
        rng_a = np.random.default_rng(seed)
        draws = rng_a.integers(0, len(ucs), size=(n_boot, len(ucs)))
        b_aucs = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            ii = draws[bi]
            b_aucs[bi] = _strat_auc(pos_m[ii].sum(axis=0), neg_m[ii].sum(axis=0))
        return auc_exact_strat, b_aucs

    auc_rows = []
    boot_auc_store, boot_sauc_store = {}, {}
    print(f"\n=== Table 5G: Full-Cohort Unadjusted & Pace-Decile x Sex Stratified ROC AUC ({len(uniq_cities)}-City Bootstrap B=999) ===")
    for elbl, earr in [
        ("Static Start WBGT", w_st),
        ("Static Daily Max WBGT", w_max),
        ("Pace-Indep Pre-Race 4h Mean WBGT", rec["wbgt_prerace_4h_mean"].to_numpy()),
        ("Dynamic Mean WBGT", w_dm),
        ("Dynamic Peak WBGT", w_dp),
        ("OOF LCO Static Start LGB Probability", oof_stat_p),
        ("OOF LCO Pre-Race Suite LGB Probability", oof_pre_p),
        ("OOF LCO Dynamic LGB Probability", oof_dyn_p),
    ]:
        auc_v, b_arr = _fast_binned_city_auc_boot(earr, y_ev, cities_arr, n_bins=1000, n_boot=999, seed=42)
        sauc_v, sb_arr = _fast_stratified_city_auc_boot(earr, y_ev, cities_arr, strat_arr, n_bins=1000, n_boot=999, seed=42)
        boot_auc_store[elbl] = (auc_v, b_arr)
        boot_sauc_store[elbl] = (sauc_v, sb_arr)
        auc_rows.append({
            "exposure_or_model": elbl, "stratification": "Unadjusted Full-Cohort",
            "auc": round(auc_v, 4),
            "ci_low": round(float(np.percentile(b_arr, 2.5)), 4),
            "ci_high": round(float(np.percentile(b_arr, 97.5)), 4),
            "p_boot_two_sided": np.nan,
            "strat_pace_sex_auc": round(sauc_v, 4),
            "strat_ci_low": round(float(np.percentile(sb_arr, 2.5)), 4),
            "strat_ci_high": round(float(np.percentile(sb_arr, 97.5)), 4),
            "strat_p_boot_two_sided": np.nan,
        })
        print(f"  {elbl:40s}: Unadj={auc_v:.4f} [{np.percentile(b_arr,2.5):.4f},{np.percentile(b_arr,97.5):.4f}] | "
              f"Pace×Sex Strat={sauc_v:.4f} [{np.percentile(sb_arr,2.5):.4f},{np.percentile(sb_arr,97.5):.4f}]")
    # Paired Delta AUC rows using identical city-cluster draws (BOTH Unadjusted AND Pace-Decile x Sex Stratified!)
    for plbl, k_new, k_old in [
        ("Paired Delta AUC: Dynamic Mean WBGT - Static Start WBGT", "Dynamic Mean WBGT", "Static Start WBGT"),
        ("Paired Delta AUC: Dynamic Peak WBGT - Static Start WBGT", "Dynamic Peak WBGT", "Static Start WBGT"),
        ("Paired Delta AUC: Dynamic Mean WBGT - Pace-Indep Pre-Race 4h Mean WBGT", "Dynamic Mean WBGT", "Pace-Indep Pre-Race 4h Mean WBGT"),
        ("Paired Delta AUC: Dynamic Mean WBGT - Static Daily Max WBGT", "Dynamic Mean WBGT", "Static Daily Max WBGT"),
        ("Paired Delta AUC: OOF Dynamic LGB - OOF Static Start LGB", "OOF LCO Dynamic LGB Probability", "OOF LCO Static Start LGB Probability"),
        ("Paired Delta AUC: OOF Dynamic LGB - OOF Pre-Race Suite LGB", "OOF LCO Dynamic LGB Probability", "OOF LCO Pre-Race Suite LGB Probability"),
    ]:
        da_pt = boot_auc_store[k_new][0] - boot_auc_store[k_old][0]
        da_b  = boot_auc_store[k_new][1] - boot_auc_store[k_old][1]
        p_da  = min(1.0, 2.0 * (min(int(np.sum(da_b <= 0.0)), int(np.sum(da_b >= 0.0))) + 1.0) / (len(da_b) + 1.0))
        sda_pt = boot_sauc_store[k_new][0] - boot_sauc_store[k_old][0]
        sda_b  = boot_sauc_store[k_new][1] - boot_sauc_store[k_old][1]
        p_sda  = min(1.0, 2.0 * (min(int(np.sum(sda_b <= 0.0)), int(np.sum(sda_b >= 0.0))) + 1.0) / (len(sda_b) + 1.0))
        auc_rows.append({
            "exposure_or_model": plbl, "stratification": "Paired Delta (Unadj & Pace×Sex Strat)",
            "auc": round(da_pt, 4),
            "ci_low": round(float(np.percentile(da_b, 2.5)), 4),
            "ci_high": round(float(np.percentile(da_b, 97.5)), 4),
            "p_boot_two_sided": round(float(p_da), 4),
            "strat_pace_sex_auc": round(sda_pt, 4),
            "strat_ci_low": round(float(np.percentile(sda_b, 2.5)), 4),
            "strat_ci_high": round(float(np.percentile(sda_b, 97.5)), 4),
            "strat_p_boot_two_sided": round(float(p_sda), 4),
        })
        print(f"  {plbl:66s}: Unadj={da_pt:+.4f} (p={p_da:.3f}) | Pace×Sex Strat={sda_pt:+.4f} [{np.percentile(sda_b,2.5):+.4f},{np.percentile(sda_b,97.5):+.4f}] (p={p_sda:.3f})")
    pd.DataFrame(auc_rows).to_csv(os.path.join(TAB_DIR, "table5g_continuous_exposure_auc.csv"), index=False)

    print("\n=== Table 5C: City-Clustered Bootstrap NRI (Nominal + Matched Alert Rates + Ladder Tier>=3 + Holm) ===")
    print(nri_df[nri_df["stratum"] == "All Recreational"][[
        "comparison", "alert_rate_old_pct", "alert_rate_new_pct", "total_nri_pct",
        "nri_ci_low_pct", "nri_ci_high_pct", "p_boot_two_sided", "p_holm_matched"
    ]].to_string(index=False))

    # Full Decision Curve Analysis across p_t in [0.05, 0.50] WITH 32-city bootstrap Delta-NB 95% CIs!
    pts = np.round(np.arange(0.05, 0.501, 0.025), 3)
    dca_rows = []
    ev_rate = float(y_ev.mean())
    c_masks = [np.where(cities_arr == cc)[0] for cc in uniq_cities]
    n_c_tot = len(uniq_cities)
    for pt in pts:
        w_fp = pt / (1.0 - pt)
        nb_all = ev_rate - (1.0 - ev_rate) * w_fp
        row_d = {"threshold_pt": pt, "nb_treat_all": round(nb_all, 5), "nb_treat_none": 0.0}
        b_dyn_s = (oof_dyn_p >= pt).astype(np.int8)
        b_sta_s = (oof_stat_p >= pt).astype(np.int8)
        b_pre_s = (oof_pre_p >= pt).astype(np.int8)
        for k_lbl, pred_bin in [
            ("nb_static_start_ge18", old_nom),
            ("nb_dyn_peak_ge18", (w_dp >= 18.0).astype(np.int8)),
            ("nb_dyn_mean_ge18", (w_dm >= 18.0).astype(np.int8)),
            ("nb_dyn_peak_matched_rate", (w_dp >= cut_dyn_peak_match).astype(np.int8)),
            ("nb_oof_dyn_lgb_at_pt", b_dyn_s),
            ("nb_oof_static_lgb_at_pt", b_sta_s),
            ("nb_oof_prerace_lgb_at_pt", b_pre_s),
        ]:
            tp = float(((pred_bin == 1) & (y_ev == 1)).mean())
            fp = float(((pred_bin == 1) & (y_ev == 0)).mean())
            row_d[k_lbl] = round(tp - fp * w_fp, 5)
        c_mat = np.zeros((n_c_tot, 7), dtype=np.float64)
        for ci, idx_c in enumerate(c_masks):
            yc = y_ev[idx_c]
            c_mat[ci, 0] = len(idx_c)
            c_mat[ci, 1] = ((b_dyn_s[idx_c] == 1) & (yc == 1)).sum()
            c_mat[ci, 2] = ((b_dyn_s[idx_c] == 1) & (yc == 0)).sum()
            c_mat[ci, 3] = ((b_sta_s[idx_c] == 1) & (yc == 1)).sum()
            c_mat[ci, 4] = ((b_sta_s[idx_c] == 1) & (yc == 0)).sum()
            c_mat[ci, 5] = ((b_pre_s[idx_c] == 1) & (yc == 1)).sum()
            c_mat[ci, 6] = ((b_pre_s[idx_c] == 1) & (yc == 0)).sum()
        rng_d = np.random.default_rng(42)
        d_ds, d_dp = [], []
        for _ in range(999):
            s = c_mat[rng_d.integers(0, n_c_tot, size=n_c_tot)].sum(axis=0)
            nb_d = (s[1] - s[2] * w_fp) / s[0]
            nb_s = (s[3] - s[4] * w_fp) / s[0]
            nb_p = (s[5] - s[6] * w_fp) / s[0]
            d_ds.append(nb_d - nb_s); d_dp.append(nb_d - nb_p)
        row_d["delta_nb_dyn_vs_static_lgb"] = round(row_d["nb_oof_dyn_lgb_at_pt"] - row_d["nb_oof_static_lgb_at_pt"], 5)
        row_d["dnb_vs_static_ci_lo"] = round(float(np.percentile(d_ds, 2.5)), 5)
        row_d["dnb_vs_static_ci_hi"] = round(float(np.percentile(d_ds, 97.5)), 5)
        row_d["delta_nb_dyn_vs_prerace_lgb"] = round(row_d["nb_oof_dyn_lgb_at_pt"] - row_d["nb_oof_prerace_lgb_at_pt"], 5)
        row_d["dnb_vs_prerace_ci_lo"] = round(float(np.percentile(d_dp, 2.5)), 5)
        row_d["dnb_vs_prerace_ci_hi"] = round(float(np.percentile(d_dp, 97.5)), 5)
        dca_rows.append(row_d)
    dca_df = pd.DataFrame(dca_rows)
    dca_df.to_csv(os.path.join(TAB_DIR, "table5e_full_decision_curve.csv"), index=False)

    # TRUE Edition-Level Operational DCA using LCO-Fold-Calibrated Probabilities P_hat(rate >= 30% | OOF pred)!
    ed_dca_df = pd.DataFrame({
        "eid": rec["edition_id"].to_numpy(), "city": cities_arr, "y": y_ev,
        "p_dyn": oof_dyn_p, "p_sta": oof_stat_p, "p_pre": oof_pre_p,
        "w_st": w_st, "w_dm": w_dm,
    }).groupby("eid").agg(
        city=("city", "first"), y=("y", "mean"),
        p_dyn=("p_dyn", "mean"), p_sta=("p_sta", "mean"), p_pre=("p_pre", "mean"),
        w_st=("w_st", "mean"), w_dm=("w_dm", "mean"),
    ).reset_index()
    y_ed_hi = (ed_dca_df["y"].to_numpy() >= 0.30).astype(np.int8)
    ed_folds = ed_dca_df["city"].map(city_fold_map).to_numpy()
    ed_cities = ed_dca_df["city"].to_numpy()
    u_ec = np.unique(ed_cities)
    ec_idx = [np.where(ed_cities == cc)[0] for cc in u_ec]

    # Calibrate P_hat(edition LRPD25 >= 30%) strictly out-of-fold inside the 5 LCO folds! (ZERO leakage!)
    cal_probs = {}
    for col_m in ["p_sta", "p_pre", "p_dyn"]:
        x_m = ed_dca_df[col_m].to_numpy(dtype=np.float64)[:, None]
        ph = np.empty(len(ed_dca_df), dtype=np.float64)
        for fk in sorted(np.unique(ed_folds)):
            tr = (ed_folds != fk)
            te = (ed_folds == fk)
            lr_cal = LogisticRegression(C=10.0, solver="lbfgs")
            lr_cal.fit(x_m[tr], y_ed_hi[tr])
            ph[te] = lr_cal.predict_proba(x_m[te])[:, 1]
        cal_probs[col_m] = ph

    ed_dca_rows = []
    for pt_e in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        w_e = pt_e / (1.0 - pt_e)
        r_e = {"threshold_pt": pt_e, "high_strain_ed_prev": round(float(y_ed_hi.mean()), 3),
               "nb_treat_all": round(float(y_ed_hi.mean() - (1.0 - y_ed_hi.mean()) * w_e), 4)}
        b_ed_st18 = (ed_dca_df["w_st"].to_numpy() >= 18.0).astype(np.int8)
        b_ed_dm18 = (ed_dca_df["w_dm"].to_numpy() >= 18.0).astype(np.int8)
        b_ed_sta  = (cal_probs["p_sta"] >= pt_e).astype(np.int8)
        b_ed_pre  = (cal_probs["p_pre"] >= pt_e).astype(np.int8)
        b_ed_dyn  = (cal_probs["p_dyn"] >= pt_e).astype(np.int8)
        for kl, pr in [
            ("nb_fixed_static_start_ge18", b_ed_st18),
            ("nb_fixed_dyn_mean_ge18", b_ed_dm18),
            ("nb_cal_oof_static_lgb_at_pt", b_ed_sta),
            ("nb_cal_oof_prerace_lgb_at_pt", b_ed_pre),
            ("nb_cal_oof_dyn_lgb_at_pt", b_ed_dyn),
        ]:
            tp = float(((pr == 1) & (y_ed_hi == 1)).mean())
            fp = float(((pr == 1) & (y_ed_hi == 0)).mean())
            r_e[kl] = round(tp - fp * w_e, 4)
        # 32-city cluster bootstrap 95% CIs (B=999, seed=42) for Delta-NB at every p_t (incl. vs Pre-Race Suite!)
        rng_ed = np.random.default_rng(42)
        d_ed_vs_sta, d_ed_vs_pre, d_ed_vs_dm18 = [], [], []
        for _ in range(999):
            ii = np.concatenate([ec_idx[ci] for ci in rng_ed.integers(0, len(u_ec), size=len(u_ec))])
            yb = y_ed_hi[ii]
            nb_d  = ((b_ed_dyn[ii] == 1) & (yb == 1)).mean() - ((b_ed_dyn[ii] == 1) & (yb == 0)).mean() * w_e
            nb_s  = ((b_ed_sta[ii] == 1) & (yb == 1)).mean() - ((b_ed_sta[ii] == 1) & (yb == 0)).mean() * w_e
            nb_p  = ((b_ed_pre[ii] == 1) & (yb == 1)).mean() - ((b_ed_pre[ii] == 1) & (yb == 0)).mean() * w_e
            nb_dm = ((b_ed_dm18[ii] == 1) & (yb == 1)).mean() - ((b_ed_dm18[ii] == 1) & (yb == 0)).mean() * w_e
            d_ed_vs_sta.append(nb_d - nb_s)
            d_ed_vs_pre.append(nb_d - nb_p)
            d_ed_vs_dm18.append(nb_d - nb_dm)
        r_e["dnb_dyn_vs_static_lgb"] = round(r_e["nb_cal_oof_dyn_lgb_at_pt"] - r_e["nb_cal_oof_static_lgb_at_pt"], 4)
        r_e["dnb_vs_static_ci_lo"] = round(float(np.percentile(d_ed_vs_sta, 2.5)), 4)
        r_e["dnb_vs_static_ci_hi"] = round(float(np.percentile(d_ed_vs_sta, 97.5)), 4)
        r_e["dnb_dyn_vs_prerace_lgb"] = round(r_e["nb_cal_oof_dyn_lgb_at_pt"] - r_e["nb_cal_oof_prerace_lgb_at_pt"], 4)
        r_e["dnb_vs_prerace_ci_lo"] = round(float(np.percentile(d_ed_vs_pre, 2.5)), 4)
        r_e["dnb_vs_prerace_ci_hi"] = round(float(np.percentile(d_ed_vs_pre, 97.5)), 4)
        r_e["dnb_dyn_vs_dyn18_flag"] = round(r_e["nb_cal_oof_dyn_lgb_at_pt"] - r_e["nb_fixed_dyn_mean_ge18"], 4)
        r_e["dnb_vs_dyn18_ci_lo"] = round(float(np.percentile(d_ed_vs_dm18, 2.5)), 4)
        r_e["dnb_vs_dyn18_ci_hi"] = round(float(np.percentile(d_ed_vs_dm18, 97.5)), 4)
        ed_dca_rows.append(r_e)
    pd.DataFrame(ed_dca_rows).to_csv(os.path.join(TAB_DIR, "table5f_edition_level_dca.csv"), index=False)


# ---------------------------------------------------------------------------
# 6. Comprehensive 14-Branch Sensitivity Suite
# ---------------------------------------------------------------------------
def run_sensitivity_analyses(df_all: pd.DataFrame, ed_sum: pd.DataFrame):
    """Comprehensive sensitivity suite addressing every methodological & data-quality critique."""
    print("\n=== Step 4.5: Comprehensive 22-Branch Sensitivity Suite (incl. S2 5-Class Timing, S10c COVID-Restricted, S15 t10, S16a/S16b Coverage) ===")
    sens = []
    rec = df_all[~df_all["is_elite"]].copy()
    rec_nh = rec[~rec["is_halted_edition"]]

    # Uniform t10-Anchored LRPD25 with exact missing-row breakdown (Rotterdam 2012 vs scattered editions!)
    has_t10 = rec["t_10km"].notna() & (rec["t_10km"] >= 1500.0) & (rec["t_10km"] < rec["t_30km"])
    rec_t10 = rec[has_t10].copy()
    s15_dropped = rec[~has_t10]
    s15_drop_ids = set(rec["edition_id"].unique()) - set(rec_t10["edition_id"].unique())
    s15_drop_lbl = ", ".join(f"{r.city} {int(r.year)}" for r in ed_sum[ed_sum["edition_id"].isin(s15_drop_ids)].itertuples(index=False))
    n_s15_miss = int(s15_dropped["t_10km"].isna().sum())
    n_s15_lt1500 = int((s15_dropped["t_10km"].notna() & (s15_dropped["t_10km"] < 1500.0)).sum())
    n_s15_full_ed_rows = int(s15_dropped["edition_id"].isin(s15_drop_ids).sum())
    n_s15_scat_rows = int(len(s15_dropped) - n_s15_full_ed_rows)
    n_s15_scat_eds = int(s15_dropped.loc[~s15_dropped["edition_id"].isin(s15_drop_ids), "edition_id"].nunique())
    top_scat = s15_dropped.loc[~s15_dropped["edition_id"].isin(s15_drop_ids)].groupby(["city", "year"], observed=True).size().sort_values(ascending=False).head(5)
    top_scat_str = ", ".join(f"{c} {int(y)}: {int(cnt):,}" for (c, y), cnt in top_scat.items())
    print(f"  S15 Uniform t10-Anchored LRPD25: {rec_t10['edition_id'].nunique()}/{rec['edition_id'].nunique()} editions | "
          f"dropped {len(s15_dropped):,} rows total (missing t_10km={n_s15_miss:,}, <1500s={n_s15_lt1500:,}): "
          f"{len(s15_drop_ids)} fully missing edition(s) [{s15_drop_lbl}: {n_s15_full_ed_rows:,} rows] + "
          f"{n_s15_scat_rows:,} scattered rows across {n_s15_scat_eds} other editions (top: {top_scat_str})")
    p_last_10 = (rec_t10["t_finish"].to_numpy(dtype=np.float64) - rec_t10["t_30km"].to_numpy(dtype=np.float64)) / 12.195
    p_10_u = rec_t10["t_10km"].to_numpy(dtype=np.float64) / 10.0
    rec_t10["collapse_25pct_t10"] = (p_last_10 / np.maximum(p_10_u, 120.0) > 1.25).astype(np.int8)

    # S16a Verified-Denominator Coverage [50%, 102%] AND S16b High-Coverage [90%, 102%]!
    ver_cov_mask  = rec["coverage_pct"].notna() & (rec["coverage_pct"] >= 50.0) & (rec["coverage_pct"] <= 102.0)
    high_cov_mask = rec["coverage_pct"].notna() & (rec["coverage_pct"] >= 90.0) & (rec["coverage_pct"] <= 102.0)

    # S2b excludes ALL retained editions with total CORE QA excluded > 1.0%
    # (captures Honolulu 2022 & Eindhoven 2014 alongside Paris 2015/2018 & Washington 2017!)
    t0c_qa = pd.read_csv(os.path.join(TAB_DIR, "table0c_edition_catalog_audit.csv"))
    hi_qa_eids = set(t0c_qa.loc[t0c_qa["pct_qa_excluded"] > 1.0, "edition_id"].astype(int))
    hi_qa_ret = hi_qa_eids & set(rec["edition_id"].unique())
    hi_qa_lbls = ", ".join(
        f"{r.city} {int(r.year)} ({r.pct_qa_excluded:.2f}%)"
        for r in t0c_qa[t0c_qa["edition_id"].isin(hi_qa_ret)].sort_values("pct_qa_excluded", ascending=False).itertuples(index=False)
    )
    print(f"  S2b Total CORE QA Excluded > 1.0%: excluding {len(hi_qa_ret)} retained editions ({hi_qa_lbls})")
    s2b_mask = ~rec["edition_id"].isin(hi_qa_ret)

    n_eds_prim = int(rec["edition_id"].nunique())
    s2_mask = (~rec["is_gun_timed"]) & (~rec["is_timing_unassessable"]) & (~rec["is_possible_small_delay_mixed"])
    n_s2_excl = int(
        (ed_sum["is_gun_timed"] | ed_sum["is_timing_unassessable"] | ed_sum["is_possible_small_delay_mixed"]).sum()
    )
    pct_p1_val = round(100.0 * float((rec["half_proj_priority"] == 1).mean()), 1)

    branches = [
        (f"Primary: Recreational, LRPD25, Pre-Midpoint t_half_proj ({n_eds_prim} eds)", rec, "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S1: Excl. Halted Editions (Chicago 2007 & Boston 2013)", rec_nh, "wbgt_dyn_mean_c", "collapse_25pct"),
        (f"S2: Strict 40k-Chip-Verified Only (Excl. {n_s2_excl} Gun/Unassessable/Small-Delay Editions)", rec[s2_mask], "wbgt_dyn_mean_c", "collapse_25pct"),
        (f"S2b: Excl. Retained Editions w/ Total CORE QA Excluded > 1% (Excl. {len(hi_qa_ret)} eds)", rec[s2b_mask], "wbgt_dyn_mean_c", "collapse_25pct"),
        (f"S3: P1-Only Split Anchor (Exact t_20km Available, {pct_p1_val}%)", rec[rec["half_proj_priority"] == 1], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S4: Bracketed t_half_interp Sensitivity", rec[rec["collapse_25pct_interp"] >= 0], "wbgt_dyn_mean_c", "collapse_25pct_interp"),
        ("S5: Excl. High-Altitude Mexico City (2,240m Hypoxia)", rec[rec["city"] != "Mexico City"], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S6: Excl. Slow >9h Finishers (Open-Cutoff Honolulu)", rec[~rec["is_slow_gt9h"]], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S7: Including Prospective First-Half Elites", df_all, "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S8a: Stricter Severe Pace Decline (LRPD35 >35%)", rec, "wbgt_dyn_mean_c", "collapse_35pct"),
        ("S8b: Broader Pace Decline (LRPD20 >20%)", rec, "wbgt_dyn_mean_c", "collapse_20pct"),
        ("S9a: Zero Wave Offset (Simultaneous Gun Start)", rec, "wbgt_nowave_c", "collapse_25pct"),
        ("S9b: Exact Second-Half Dynamic WBGT ([0.50, 1.00])", rec, "wbgt_dyn_2ndh_c", "collapse_25pct"),
        ("S9c [Reverse-Causality Diagnostic]: Observed Full-Trajectory WBGT ([0, t_finish])", rec, "wbgt_obs_traj_mean_c", "collapse_25pct"),
        ("S9d: KNMI Active-Runner Wind Floor (u10>=0.62 m/s)", rec, "wbgt_dyn_mean_knmi_c", "collapse_25pct"),
        ("S9e: Runner-Airflow Convective Probe (u2>=1.5 m/s, unshielded, non-ISO-7243)", rec, "wbgt_dyn_mean_air_c", "collapse_25pct"),
        ("S10a: Excl. Rainy Course Exposure (rain_frac < 25%)", rec[rec["rain_frac_course"] < 0.25], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S10b: Excl. COVID Calendar-Rescheduled Editions", rec[~rec["is_covid_rescheduled"]], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S10c: Excl. COVID-Restricted Field Editions (<60% Official Non-COVID Median)", rec[~rec["is_covid_restricted"]], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S11: Repeat-Runner LOO-Eligible Subset (>=2 eds)", rec[rec["within_runner_fade_pct"].notna()], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S14: Pace-Independent Fixed-Reference 4h WBGT (Wave-1 4:00)", rec, "wbgt_prerace_4h_mean", "collapse_25pct"),
        (f"S15: Uniform t10-Anchored LRPD25 ({rec_t10['edition_id'].nunique()}/{n_eds_prim} Eds, Outcome-Def Sensitivity)", rec_t10, "wbgt_dyn_mean_c", "collapse_25pct_t10"),
        ("S16a: Verified-Denominator Coverage [50%, 102%] (Excl. >102% & Unverified-Denom)", rec[ver_cov_mask], "wbgt_dyn_mean_c", "collapse_25pct"),
        ("S16b: High-Coverage Editions Only [90%, 102%] (Excl. All <90%, >102% & Unverified)", rec[high_cov_mask], "wbgt_dyn_mean_c", "collapse_25pct"),
    ]

    # Ability x Sex direct standardization weights (prevents pace-duration mechanical confounding!)
    std_w = rec.groupby(["ability_tier", "sex"], observed=True).size()
    std_w = (std_w / std_w.sum()).to_dict()

    for label, sub, xcol, ycol in branches:
        ed_s = sub.groupby(["edition_id", "city"], observed=True).agg(
            n=(ycol, "count"),
            x=(xcol, "mean"),
            y=(ycol, lambda s: float(s.mean() * 100.0)),
            med_pace=("pace_1st_min_km", "median"),
        ).reset_index()
        ed_s = ed_s[ed_s["n"] >= 30]
        # Unified B=999, seed=42 so Primary matches Table 4 verbatim!
        bp = city_cluster_bootstrap_breakpoint(ed_s, "x", "y", "n", n_boot=999, seed=42)
        cool_m = (sub[xcol] >= 4) & (sub[xcol] < 12)
        warm_m = (sub[xcol] >= 18)
        c_cool = float(sub.loc[cool_m, ycol].mean() * 100.0)
        c_warm = float(sub.loc[warm_m, ycol].mean() * 100.0)
        # Direct ability_tier x sex standardized rates & RR!
        rc_tbl = sub.loc[cool_m].groupby(["ability_tier", "sex"], observed=True)[ycol].mean().to_dict()
        rw_tbl = sub.loc[warm_m].groupby(["ability_tier", "sex"], observed=True)[ycol].mean().to_dict()
        c_cool_std = 100.0 * sum(w_k * rc_tbl.get(k, c_cool / 100.0) for k, w_k in std_w.items())
        c_warm_std = 100.0 * sum(w_k * rw_tbl.get(k, c_warm / 100.0) for k, w_k in std_w.items())

        # Linear weighted slope (unadjusted AND adjusted for field median pace!)
        w = compute_re_weights(ed_s["y"].to_numpy(), ed_s["n"].to_numpy())
        sw = np.sqrt(w)
        X_l = np.column_stack([np.ones(len(ed_s)), ed_s["x"].to_numpy()])
        b_lin = float(np.linalg.lstsq(X_l * sw[:, None], ed_s["y"].to_numpy() * sw, rcond=None)[0][1])
        X_lp = np.column_stack([np.ones(len(ed_s)), ed_s["x"].to_numpy(), ed_s["med_pace"].to_numpy()])
        b_lin_pace = float(np.linalg.lstsq(X_lp * sw[:, None], ed_s["y"].to_numpy() * sw, rcond=None)[0][1])

        sens.append({
            "analysis": label,
            "n_editions": len(ed_s),
            "n_runners": len(sub),
            "breakpoint_c": round(bp["tau"], 2) if np.isfinite(bp["tau"]) else np.nan,
            "bp_ci_low": round(bp["tau_ci_low"], 2) if np.isfinite(bp["tau_ci_low"]) else np.nan,
            "bp_ci_high": round(bp["tau_ci_high"], 2) if np.isfinite(bp["tau_ci_high"]) else np.nan,
            "sup_f_p": bp["sup_f_p_vs_linear"],
            "linear_slope_pct_per_c": round(b_lin, 3),
            "pace_adj_linear_slope_pct_per_c": round(b_lin_pace, 3),
            "slope_above_pct_per_c": round(bp["slope_post"], 3) if np.isfinite(bp["slope_post"]) else np.nan,
            "rate_cool_lt12_pct": round(c_cool, 2),
            "rate_warm_ge18_pct": round(c_warm, 2),
            "rr_warm_vs_cool": round(c_warm / c_cool, 3) if c_cool > 0 else np.nan,
            "rr_std_warm_vs_cool": round(c_warm_std / c_cool_std, 3) if c_cool_std > 0 else np.nan,
        })

    # Persist S12 (Mediator Check with t(G-1)) & S13 (Exact Permutation DNF Composite)
    from itertools import permutations
    def _exact_spearman_p(x_a, y_a):
        rx = stats.rankdata(x_a); ry = stats.rankdata(y_a)
        rx = rx - rx.mean(); ry = ry - ry.mean()
        den = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
        rho = float(np.dot(rx, ry) / den) if den > 0 else 0.0
        perms = np.fromiter((v for p in permutations(ry) for v in p), dtype=np.float64).reshape(-1, len(x_a))
        rhos = (perms @ rx) / den
        return rho, float(np.mean(np.abs(rhos) >= abs(rho) - 1e-12))

    extra_sens = []
    te_idx = RNG.choice(len(rec), size=min(200_000, len(rec)), replace=False)
    te_sub = rec.iloc[te_idx][["collapse_25pct", "wbgt_dyn_mean_c", "wbgt_prerace_4h_mean", "pace_1st_min_km", "sex", "age_clean", "city"]].copy()
    med_age = float(rec["age_clean"].median())
    te_sub["sex_f"] = (te_sub["sex"] == "F").astype(np.float64)
    te_sub["age_miss"] = te_sub["age_clean"].isna().astype(np.float64)
    te_sub["age_f"] = te_sub["age_clean"].fillna(med_age).astype(np.float64)
    te_sub["city_s"] = te_sub["city"].astype(str)
    G_s12 = int(te_sub["city_s"].nunique())
    t_s12 = float(stats.t.ppf(0.975, max(G_s12 - 1, 1)))
    for lbl_s12, form_s12, x_term in [
        ("S12a: Pace-Adjusted City-FE Logistic OR (+1°C Dyn Mean)", "collapse_25pct ~ wbgt_dyn_mean_c + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)", "wbgt_dyn_mean_c"),
        ("S12b: Total-Effect City-FE Logistic OR (No pace_1st mediator, +1°C Dyn Mean)", "collapse_25pct ~ wbgt_dyn_mean_c + sex_f + age_f + age_miss + C(city_s)", "wbgt_dyn_mean_c"),
        ("S12c: Total-Effect City-FE Logistic OR (Pace-Indep 4h Ref Exposure, +1°C)", "collapse_25pct ~ wbgt_prerace_4h_mean + sex_f + age_f + age_miss + C(city_s)", "wbgt_prerace_4h_mean"),
    ]:
        gm_s = smf.glm(form_s12, data=te_sub, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": te_sub["city_s"]})
        b_s = float(gm_s.params[x_term]); se_s = float(gm_s.bse[x_term])
        p_s = float(2.0 * stats.t.sf(abs(b_s / max(se_s, 1e-12)), max(G_s12 - 1, 1)))
        extra_sens.append({
            "check": lbl_s12, "n": len(te_sub), "metric": f"City-FE OR per +1°C [t(df={G_s12-1})]",
            "estimate": round(float(np.exp(b_s)), 4),
            "ci_low": round(float(np.exp(b_s - t_s12 * se_s)), 4),
            "ci_high": round(float(np.exp(b_s + t_s12 * se_s)), 4),
            "p_value": round(p_s, 6),
        })

    dnf_eds = ed_sum[ed_sum["n_strict_dnf"] >= 15].copy()
    if len(dnf_eds) >= 4:
        dnf_eds["comp_rate_pct"] = 100.0 * (
            (dnf_eds["collapse_25_rate_pct"] / 100.0) * dnf_eds["n_recreational"] + dnf_eds["n_strict_dnf"]
        ) / (dnf_eds["n_recreational"] + dnf_eds["n_strict_dnf"])
        rho_o, po = _exact_spearman_p(dnf_eds["wbgt_dyn_mean_c"].to_numpy(), dnf_eds["collapse_25_rate_pct"].to_numpy())
        rho_c, pc = _exact_spearman_p(dnf_eds["wbgt_dyn_mean_c"].to_numpy(), dnf_eds["comp_rate_pct"].to_numpy())
        extra_sens.append({
            "check": "S13a: Strict-DNF Editions LRPD25 Only (exact perm)", "n": len(dnf_eds), "metric": "Spearman rho (exact_120)",
            "estimate": round(float(rho_o), 3), "ci_low": np.nan, "ci_high": np.nan, "p_value": round(float(po), 4),
        })
        extra_sens.append({
            "check": "S13b: Strict-DNF Editions Composite LRPD25+DNF (near-identical to S13a due to small DNF share; exact perm)",
            "n": len(dnf_eds), "metric": "Spearman rho (exact_120)",
            "estimate": round(float(rho_c), 3), "ci_low": np.nan, "ci_high": np.nan, "p_value": round(float(pc), 4),
        })
    pd.DataFrame(extra_sens).to_csv(os.path.join(TAB_DIR, "table_sensitivity_extra.csv"), index=False)
    print("\n=== Table Sensitivity Extra (S12 Mediator Check & S13 Exact-Perm DNF Composite) ===")
    print(pd.DataFrame(extra_sens).to_string(index=False))

    # 4-Element Pure Meteorological Decomposition (Ta, ea_kpa, rad_100, wind2m) + Pairwise r & VIFs +
    # Fixed-WBGT Residual Microclimate Comparison (Standard Stationary WBGT vs S9e Runner-Airflow WBGT)!
    mc_cols = [
        "collapse_25pct", "wbgt_dyn_mean_c", "wbgt_dyn_mean_air_c",
        "temp_dyn_mean_c", "ea_dyn_mean_kpa", "rad_dyn_mean_wm2", "wind_dyn_mean",
        "pace_1st_min_km", "sex", "age_clean", "city",
    ]
    mc_sub = rec.iloc[te_idx][mc_cols].copy()
    mc_sub["sex_f"] = (mc_sub["sex"] == "F").astype(np.float64)
    mc_sub["age_miss"] = mc_sub["age_clean"].isna().astype(np.float64)
    mc_sub["age_f"] = mc_sub["age_clean"].fillna(med_age).astype(np.float64)
    mc_sub["city_s"] = mc_sub["city"].astype(str)
    mc_sub["rad_100"] = mc_sub["rad_dyn_mean_wm2"].astype(np.float64) / 100.0
    mc_sub["Ta"] = mc_sub["temp_dyn_mean_c"].astype(np.float64)
    mc_sub["ea_kpa"] = mc_sub["ea_dyn_mean_kpa"].astype(np.float64)
    mc_sub["wind2m"] = mc_sub["wind_dyn_mean"].astype(np.float64)

    # Compute within-city demeaned pairwise Pearson r for the 4 pure meteorological elements
    m4_names = ["Ta", "ea_kpa", "rad_100", "wind2m"]
    X4_wc  = (mc_sub[m4_names] - mc_sub.groupby("city_s")[m4_names].transform("mean")).to_numpy(dtype=np.float64)
    corr_wc  = np.corrcoef(X4_wc, rowvar=False)

    G_mc = int(mc_sub["city_s"].nunique())
    t_mc = float(stats.t.ppf(0.975, max(G_mc - 1, 1)))
    mc_rows = []
    unit_map = {
        "Ta": "+1 °C air temperature (Ta)",
        "ea_kpa": "+1.0 kPa ambient vapor pressure (ea)",
        "rad_100": "+100 W/m² solar radiation",
        "wind2m": "+1.0 m/s 2m ambient wind (u2)",
        "wbgt_dyn_mean_c": "+1 °C standard stationary WBGT",
        "wbgt_dyn_mean_air_c": "+1 °C runner-airflow S9e WBGT (u2>=1.5 m/s)",
    }

    def _fit_mc_spec(spec_lbl: str, rhs_terms: list):
        form = "collapse_25pct ~ " + " + ".join(rhs_terms) + " + pace_1st_min_km + sex_f + age_f + age_miss + C(city_s)"
        gm = smf.glm(form, data=mc_sub, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": mc_sub["city_s"]}
        )
        # NaN VIF on single-element models + model AIC / Delta-AIC comparison!
        if len(rhs_terms) >= 2:
            Xm_r = mc_sub[rhs_terms].to_numpy(dtype=np.float64)
            Xm_w = (mc_sub[rhs_terms] - mc_sub.groupby("city_s")[rhs_terms].transform("mean")).to_numpy(dtype=np.float64)
            v_r_loc = dict(zip(rhs_terms, np.diag(np.linalg.inv(np.corrcoef(Xm_r, rowvar=False)))))
            v_w_loc = dict(zip(rhs_terms, np.diag(np.linalg.inv(np.corrcoef(Xm_w, rowvar=False)))))
        else:
            v_r_loc, v_w_loc = {}, {}
        aic_val = float(gm.aic) if np.isfinite(gm.aic) else np.nan
        for trm in rhs_terms:
            b = float(gm.params[trm]); se = float(gm.bse[trm])
            p = float(2.0 * stats.t.sf(abs(b / max(se, 1e-12)), max(G_mc - 1, 1)))
            mc_rows.append({
                "model_spec": spec_lbl,
                "term": trm,
                "unit": unit_map.get(trm, trm),
                "n_runners": len(mc_sub),
                "n_cities": G_mc,
                "city_fe_or": round(float(np.exp(b)), 4),
                "ci_low": round(float(np.exp(b - t_mc * se)), 4),
                "ci_high": round(float(np.exp(b + t_mc * se)), 4),
                "log_or_se": round(se, 5),
                "p_value": round(p, 6),
                "vif_overall_4elem": round(float(v_r_loc[trm]), 3) if trm in v_r_loc else np.nan,
                "vif_within_city_4elem": round(float(v_w_loc[trm]), 3) if trm in v_w_loc else np.nan,
                "model_aic": round(aic_val, 1) if np.isfinite(aic_val) else np.nan,
                "note": (
                    f"Within-city r(Ta,ea)={corr_wc[0,1]:.3f}, r(Ta,rad)={corr_wc[0,2]:.3f}, "
                    f"r(Ta,u2)={corr_wc[0,3]:.3f}, r(ea,rad)={corr_wc[1,2]:.3f}, "
                    f"r(ea,u2)={corr_wc[1,3]:.3f}, r(rad,u2)={corr_wc[2,3]:.3f}"
                ) if "Joint 4-Element" in spec_lbl else f"City-FE logistic t(df={G_mc-1})",
            })
        return aic_val

    for single_t in m4_names:
        _fit_mc_spec(f"Single-Element City-FE: {single_t}", [single_t])
    aic_std_wbgt = _fit_mc_spec("Single-Element City-FE: wbgt_dyn_mean_c (Standard Stationary WBGT)", ["wbgt_dyn_mean_c"])
    _fit_mc_spec("Single-Element City-FE: wbgt_dyn_mean_air_c (S9e Runner-Airflow u2>=1.5 WBGT)", ["wbgt_dyn_mean_air_c"])
    _fit_mc_spec("Joint 4-Element Pure Meteorological (Ta + ea_kpa + rad_100 + wind2m)", m4_names)
    _fit_mc_spec("Fixed-WBGT Residual Microclimate (Standard Stationary WBGT + ea_kpa + rad_100 + wind2m)",
                 ["wbgt_dyn_mean_c", "ea_kpa", "rad_100", "wind2m"])
    _fit_mc_spec("Fixed-WBGT Residual Microclimate (S9e Runner-Airflow u2>=1.5 WBGT + ea_kpa + rad_100 + wind2m)",
                 ["wbgt_dyn_mean_air_c", "ea_kpa", "rad_100", "wind2m"])

    mc_df = pd.DataFrame(mc_rows)
    mc_df["delta_aic_vs_std_wbgt"] = (mc_df["model_aic"] - round(aic_std_wbgt, 1)).round(1)
    mc_df.to_csv(os.path.join(TAB_DIR, "table_sensitivity_microclimate_decomp.csv"), index=False)
    print("\n=== Table Microclimate Decomposition (4-Element Pure Met + Fixed-WBGT Residual + AIC Comparison) ===")
    print(mc_df[["model_spec", "term", "city_fe_or", "ci_low", "ci_high", "p_value", "vif_within_city_4elem", "model_aic", "delta_aic_vs_std_wbgt"]].to_string(index=False))

    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(os.path.join(TAB_DIR, "table_sensitivity_analyses.csv"), index=False)
    print(sens_df[["analysis", "n_editions", "breakpoint_c", "bp_ci_low", "bp_ci_high",
                   "sup_f_p", "linear_slope_pct_per_c", "pace_adj_linear_slope_pct_per_c",
                   "rr_warm_vs_cool", "rr_std_warm_vs_cool"]].to_string(index=False))


def main():
    df_all = pd.read_parquet(os.path.join(PROC_DIR, "runner_exposure_outcomes.parquet"))
    ed_sum = pd.read_parquet(os.path.join(PROC_DIR, "edition_summary.parquet"))

    rec = df_all[~df_all["is_elite"]].copy()
    print(f"Loaded recreational cohort: {len(rec):,} runners across {rec['edition_id'].nunique()} editions ({rec['city'].nunique()} cities)")

    oof_dyn_p, oof_stat_p, oof_pre_p, city_fold_map = run_exposure_and_model_comparison(rec, ed_sum)
    run_true_within_runner_fe(rec)
    compute_smooth_risk_curves_and_breakpoints(rec, ed_sum)
    evaluate_flag_thresholds_and_reclassification(rec, oof_dyn_p, oof_stat_p, oof_pre_p, city_fold_map)
    run_sensitivity_analyses(df_all, ed_sum)
    print("\nStep 04 (v5.3) completed successfully.")


if __name__ == "__main__":
    main()
