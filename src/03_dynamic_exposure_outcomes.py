"""
Step 3: Projected Even-Split Dynamic On-Course WBGT Exposure
Reconstruction (fine 60-interval / ~5-min continuous grid), Multi-Tier Late-Race Pace
Decline Outcomes (City-Stratified Peer Baseline & Strict Leave-One-Out Within-Runner
Baseline), and Scope-Harmonized, City-FE / MLE-NB2 / Exact-Permutation Medical
Criterion Validation.

Inputs:
  - data/processed/editions_catalog.parquet
  - data/processed/marathon_splits_clean.parquet
  - data/processed/dnf_records_clean.parquet
  - data/weather/era5_hourly_all_editions.parquet
  - data/medical/published_race_medical_encounters.csv

Outputs:
  - data/processed/runner_exposure_outcomes.parquet
  - data/processed/edition_summary.parquet
  - data/processed/medical_validation_matched.csv
  - outputs/tables/table0e_within_city_cool_reference.csv
  - outputs/tables/table1_cohort_by_climate.csv
  - outputs/tables/table1b_edition_level_summary.csv
  - outputs/tables/table2_medical_criterion_validation.csv
  - outputs/tables/table2b_medical_sensitivity_fe_loo.csv
  - outputs/tables/table2c_strict_dnf_validation.csv
  - outputs/tables/table2d_medical_head_to_head.csv
"""

import os
import gc
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
WEATH_DIR = os.path.join(BASE_DIR, "data", "weather")
MED_DIR = os.path.join(BASE_DIR, "data", "medical")
TAB_DIR = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


def parse_start_hour_strict(start_str: str) -> float:
    """Strict 'HH:MM' -> decimal hour parser (raises ValueError on malformed input)."""
    s = str(start_str).strip()
    parts = s.split(":")
    if len(parts) < 2:
        raise ValueError(f"Invalid start_local format: '{start_str}'")
    h, m = int(parts[0]), int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Out-of-range start_local: '{start_str}'")
    return float(h) + float(m) / 60.0


def assign_acsm_flag(wbgt: np.ndarray) -> np.ndarray:
    """
    Standard ACSM (2007) / World Athletics Event Alert System WBGT flag categories.
    Returns 'Unknown' (never 'Black') for non-finite inputs.
    """
    w = np.asarray(wbgt, dtype=np.float64)
    out = np.full(w.shape, "Unknown", dtype=object)
    fin = np.isfinite(w)
    out[fin & (w < 18.0)] = "Green (<18°C)"
    out[fin & (w >= 18.0) & (w < 23.0)] = "Yellow (18–23°C)"
    out[fin & (w >= 23.0) & (w < 28.0)] = "Red (23–28°C)"
    out[fin & (w >= 28.0)] = "Black (≥28°C)"
    return out


def compute_dynamic_exposures(df: pd.DataFrame, editions: pd.DataFrame, era5: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized edition-by-edition reconstruction of per-runner projected even-split dynamic WBGT
    exposure on a fine 60-interval (~4-5 min) continuous grid spanning [runner_start, runner_start + 2*t_half_proj].
    Also computes:
      - Exact 2nd-half dynamic mean WBGT over strictly [0.50, 1.00] (indices 30..59)
      - Runner-own-start static WBGT (wbgt_runner_start_c) & Wave-1 gun-start WBGT (wbgt_start_c)
      - Pre-race-only fixed 4h window exposure [base_start, base_start + 4h] (no runner pace needed)
      - Zero-wave simultaneous-start exposure (wbgt_nowave_mean_c, wbgt_nowave_peak_c)
      - Observed full-trajectory sensitivity exposure [runner_start, runner_start + t_finish]
      - KNMI active-runner wind-floor sensitivity exposure (wbgt_dyn_mean_knmi_c, wbgt_dyn_peak_knmi_c)
    """
    print("Computing per-runner projected even-split dynamic WBGT exposure (60-step fine grid)...")

    era5_sorted = era5.sort_values(["edition_id", "local_hour"])
    weather_lut = {}
    for eid, grp in era5_sorted.groupby("edition_id", sort=False):
        hrs = grp["local_hour"].to_numpy(dtype=np.float64)
        assert len(hrs) == 24 and np.array_equal(hrs, np.arange(24, dtype=np.float64)), (
            f"Edition {eid} hourly grid invalid!"
        )
        dew_arr = grp["dew_point_2m"].to_numpy(dtype=np.float64)
        ea_arr = 0.61094 * np.exp(17.625 * dew_arr / (dew_arr + 243.04))  # Ambient vapor pressure e_a (kPa)
        weather_lut[int(eid)] = {
            "hrs": hrs,
            "wbgt": grp["wbgt_c"].to_numpy(dtype=np.float64),
            "wbgt_knmi": grp["wbgt_c_knmi"].to_numpy(dtype=np.float64),
            "wbgt_air": grp["wbgt_c_runner_airflow"].to_numpy(dtype=np.float64),
            "temp": grp["temperature_2m"].to_numpy(dtype=np.float64),
            "rh":   grp["relative_humidity_2m"].to_numpy(dtype=np.float64),
            "rad":  grp["shortwave_radiation"].to_numpy(dtype=np.float64),
            "wind": grp["wind2m_mps"].to_numpy(dtype=np.float64),
            "dew":  dew_arr,
            "ea":   ea_arr,
            "rain": grp["is_rain_hour"].to_numpy(dtype=np.float64),
        }

    ed_meta = editions.set_index("edition_id")
    n = len(df)

    # Allocate compact float32 output arrays
    wbgt_start          = np.full(n, np.nan, dtype=np.float32)
    wbgt_runner_start   = np.full(n, np.nan, dtype=np.float32)
    temp_start          = np.full(n, np.nan, dtype=np.float32)
    temp_day_max        = np.full(n, np.nan, dtype=np.float32)
    wbgt_day_max        = np.full(n, np.nan, dtype=np.float32)
    wbgt_prerace_4h_m   = np.full(n, np.nan, dtype=np.float32)
    wbgt_prerace_4h_p   = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_mean       = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_peak       = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_2ndh       = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_mean_knmi  = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_peak_knmi  = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_mean_air   = np.full(n, np.nan, dtype=np.float32)
    wbgt_dyn_peak_air   = np.full(n, np.nan, dtype=np.float32)
    wbgt_nowave_mean    = np.full(n, np.nan, dtype=np.float32)
    wbgt_nowave_peak    = np.full(n, np.nan, dtype=np.float32)
    wbgt_obs_traj_mean  = np.full(n, np.nan, dtype=np.float32)
    wbgt_obs_traj_peak  = np.full(n, np.nan, dtype=np.float32)
    hl_gt18             = np.full(n, np.nan, dtype=np.float32)
    hl_gt21             = np.full(n, np.nan, dtype=np.float32)
    hl_gt25             = np.full(n, np.nan, dtype=np.float32)
    temp_dyn_mean       = np.full(n, np.nan, dtype=np.float32)
    rad_dyn_mean        = np.full(n, np.nan, dtype=np.float32)
    rh_dyn_mean         = np.full(n, np.nan, dtype=np.float32)
    wind_dyn_mean       = np.full(n, np.nan, dtype=np.float32)
    dew_dyn_mean        = np.full(n, np.nan, dtype=np.float32)
    ea_dyn_mean         = np.full(n, np.nan, dtype=np.float32)
    rain_frac_course    = np.full(n, np.nan, dtype=np.float32)
    start_hr_arr        = np.full(n, np.nan, dtype=np.float32)
    wave_idx_arr        = np.zeros(n, dtype=np.int8)

    eids = df["edition_id"].to_numpy()
    t_half_all = df["t_half_proj"].to_numpy(dtype=np.float64)
    t_fin_all  = df["t_finish"].to_numpy(dtype=np.float64)

    order = np.argsort(eids, kind="mergesort")
    sorted_eids = eids[order]
    uniq_eids, starts, counts = np.unique(sorted_eids, return_index=True, return_counts=True)

    # 60 equal-duration intervals (61 edges, midpoints at (0.5..59.5)/60; exact 1st half = 0..29, 2nd half = 30..59)
    n_steps = 60
    mid_fracs = (np.arange(n_steps, dtype=np.float64) + 0.5) / float(n_steps)  # (60,)
    # Fine 5-min grid for pre-race 4h static benchmark
    pre4h_rel = np.linspace(0.0, 4.0, 49)

    n_clipped_23h = 0
    for eid, s_idx, cnt in zip(uniq_eids, starts, counts):
        assert int(eid) in weather_lut, f"Missing ERA5 weather for edition_id={eid}"
        idx = order[s_idx : s_idx + cnt]
        w = weather_lut[int(eid)]
        hrs = w["hrs"]

        base_start = parse_start_hour_strict(ed_meta.loc[eid, "start_local"])
        wave_span_h = float(ed_meta.loc[eid, "wave_span_min"]) / 60.0

        th = t_half_all[idx]
        tf = t_fin_all[idx]

        # Seeded 4-wave assignment from within-edition projected first-half speed rank
        ranks = stats.rankdata(th, method="average") / float(cnt)
        wave_q = np.clip(np.floor(ranks * 4.0).astype(np.int8), 0, 3)
        wave_off = (wave_q / 3.0) * wave_span_h
        runner_start = base_start + wave_off

        # Projected even-split duration (hours) strictly from pre-midpoint t_half_proj
        dur_proj_h = (2.0 * th) / 3600.0
        dur_obs_h  = tf / 3600.0
        dt_step_h  = dur_proj_h / float(n_steps)

        # Clock trajectories (cnt, 60)
        clock_raw = runner_start[:, None] + dur_proj_h[:, None] * mid_fracs[None, :]
        n_clipped_23h += int((clock_raw > 23.0).any(axis=1).sum())
        clock_proj = np.clip(clock_raw, 0.0, 23.0)
        clock_nw   = np.clip(base_start + dur_proj_h[:, None] * mid_fracs[None, :], 0.0, 23.0)
        clock_obs  = np.clip(runner_start[:, None] + dur_obs_h[:, None] * mid_fracs[None, :], 0.0, 23.0)

        # Vectorized linear interpolation on exact 24h local ERA5 grid
        w_seg      = np.interp(clock_proj, hrs, w["wbgt"])
        w_seg_knmi = np.interp(clock_proj, hrs, w["wbgt_knmi"])
        w_seg_air  = np.interp(clock_proj, hrs, w["wbgt_air"])
        w_seg_nw   = np.interp(clock_nw,   hrs, w["wbgt"])
        w_seg_obs  = np.interp(clock_obs,  hrs, w["wbgt"])
        temp_seg   = np.interp(clock_proj, hrs, w["temp"])
        rad_seg    = np.interp(clock_proj, hrs, w["rad"])
        rh_seg     = np.interp(clock_proj, hrs, w["rh"])
        wind_seg   = np.interp(clock_proj, hrs, w["wind"])
        dew_seg    = np.interp(clock_proj, hrs, w["dew"])
        ea_seg     = np.interp(clock_proj, hrs, w["ea"])
        rain_seg   = np.interp(clock_proj, hrs, w["rain"])

        w_mean      = w_seg.mean(axis=1)
        w_peak      = w_seg.max(axis=1)
        w_2h        = w_seg[:, 30:].mean(axis=1)  # EXACT [0.50, 1.00] 2nd half!
        w_mean_knmi = w_seg_knmi.mean(axis=1)
        w_peak_knmi = w_seg_knmi.max(axis=1)
        w_mean_air  = w_seg_air.mean(axis=1)
        w_peak_air  = w_seg_air.max(axis=1)
        w_nw_m      = w_seg_nw.mean(axis=1)
        w_nw_p      = w_seg_nw.max(axis=1)
        w_obs_m     = w_seg_obs.mean(axis=1)
        w_obs_p     = w_seg_obs.max(axis=1)

        # Cumulative thermal load (degree-hours above 18 / 21 / 25 C)
        dh18 = np.maximum(w_seg - 18.0, 0.0).sum(axis=1) * dt_step_h
        dh21 = np.maximum(w_seg - 21.0, 0.0).sum(axis=1) * dt_step_h
        dh25 = np.maximum(w_seg - 25.0, 0.0).sum(axis=1) * dt_step_h

        # Static edition & pre-race metrics
        w_st   = float(np.interp(base_start, hrs, w["wbgt"]))
        t_st   = float(np.interp(base_start, hrs, w["temp"]))
        t_mx   = float(np.max(w["temp"]))
        w_mx   = float(np.max(w["wbgt"]))
        w_pre4 = np.interp(np.clip(base_start + pre4h_rel, 0.0, 23.0), hrs, w["wbgt"])
        w_r_st = np.interp(np.clip(runner_start, 0.0, 23.0), hrs, w["wbgt"])

        wbgt_start[idx]         = w_st
        wbgt_runner_start[idx]  = w_r_st.astype(np.float32)
        temp_start[idx]         = t_st
        temp_day_max[idx]       = t_mx
        wbgt_day_max[idx]       = w_mx
        wbgt_prerace_4h_m[idx]  = float(w_pre4.mean())
        wbgt_prerace_4h_p[idx]  = float(w_pre4.max())
        wbgt_dyn_mean[idx]      = w_mean.astype(np.float32)
        wbgt_dyn_peak[idx]      = w_peak.astype(np.float32)
        wbgt_dyn_2ndh[idx]      = w_2h.astype(np.float32)
        wbgt_dyn_mean_knmi[idx] = w_mean_knmi.astype(np.float32)
        wbgt_dyn_peak_knmi[idx] = w_peak_knmi.astype(np.float32)
        wbgt_dyn_mean_air[idx]  = w_mean_air.astype(np.float32)
        wbgt_dyn_peak_air[idx]  = w_peak_air.astype(np.float32)
        wbgt_nowave_mean[idx]   = w_nw_m.astype(np.float32)
        wbgt_nowave_peak[idx]   = w_nw_p.astype(np.float32)
        wbgt_obs_traj_mean[idx] = w_obs_m.astype(np.float32)
        wbgt_obs_traj_peak[idx] = w_obs_p.astype(np.float32)
        hl_gt18[idx]            = dh18.astype(np.float32)
        hl_gt21[idx]            = dh21.astype(np.float32)
        hl_gt25[idx]            = dh25.astype(np.float32)
        temp_dyn_mean[idx]      = temp_seg.mean(axis=1).astype(np.float32)
        rad_dyn_mean[idx]       = rad_seg.mean(axis=1).astype(np.float32)
        rh_dyn_mean[idx]        = rh_seg.mean(axis=1).astype(np.float32)
        wind_dyn_mean[idx]      = wind_seg.mean(axis=1).astype(np.float32)
        dew_dyn_mean[idx]       = dew_seg.mean(axis=1).astype(np.float32)
        ea_dyn_mean[idx]        = ea_seg.mean(axis=1).astype(np.float32)
        rain_frac_course[idx]   = rain_seg.mean(axis=1).astype(np.float32)
        start_hr_arr[idx]       = runner_start.astype(np.float32)
        wave_idx_arr[idx]       = wave_q

    print(f"  Midnight boundary check (>23:00 local clipped): {n_clipped_23h:,} / {n:,} rows ({100*n_clipped_23h/n:.4f}%)")
    assert np.isfinite(wbgt_dyn_mean).all() and np.isfinite(wbgt_dyn_peak).all(), "Non-finite WBGT exposures found!"

    df["wbgt_start_c"]          = wbgt_start
    df["wbgt_runner_start_c"]   = wbgt_runner_start
    df["temp_start_c"]          = temp_start
    df["temp_day_max_c"]        = temp_day_max
    df["wbgt_day_max_c"]        = wbgt_day_max
    df["wbgt_prerace_4h_mean"]  = wbgt_prerace_4h_m
    df["wbgt_prerace_4h_peak"]  = wbgt_prerace_4h_p
    df["wbgt_dyn_mean_c"]       = wbgt_dyn_mean
    df["wbgt_dyn_peak_c"]       = wbgt_dyn_peak
    df["wbgt_dyn_2ndh_c"]       = wbgt_dyn_2ndh
    df["wbgt_dyn_mean_knmi_c"]  = wbgt_dyn_mean_knmi
    df["wbgt_dyn_peak_knmi_c"]  = wbgt_dyn_peak_knmi
    df["wbgt_dyn_mean_air_c"]   = wbgt_dyn_mean_air
    df["wbgt_dyn_peak_air_c"]   = wbgt_dyn_peak_air
    df["wbgt_nowave_c"]         = wbgt_nowave_mean
    df["wbgt_nowave_peak_c"]    = wbgt_nowave_peak
    df["wbgt_obs_traj_mean_c"]  = wbgt_obs_traj_mean
    df["wbgt_obs_traj_peak_c"]  = wbgt_obs_traj_peak
    # Diagnostic intraday warming delta (peak minus Wave-1 gun start; NOT used with +1 monotone constraint in LGB!)
    df["wbgt_delta_c"]          = (wbgt_dyn_peak - wbgt_start).astype(np.float32)
    df["wbgt_runner_delta_c"]   = (wbgt_dyn_peak - wbgt_runner_start).astype(np.float32)
    df["heat_load_gt18"]        = hl_gt18
    df["heat_load_gt21"]        = hl_gt21
    df["heat_load_gt25"]        = hl_gt25
    df["temp_dyn_mean_c"]       = temp_dyn_mean
    df["rad_dyn_mean_wm2"]      = rad_dyn_mean
    df["rh_dyn_mean_pct"]       = rh_dyn_mean
    df["wind_dyn_mean"]         = wind_dyn_mean
    df["dew_dyn_mean_c"]        = dew_dyn_mean
    df["ea_dyn_mean_kpa"]       = ea_dyn_mean
    df["rain_frac_course"]      = rain_frac_course
    df["runner_start_hr"]       = start_hr_arr
    df["wave_idx"]              = wave_idx_arr
    return df


def compute_outcomes(df: pd.DataFrame, editions: pd.DataFrame) -> pd.DataFrame:
    """
    Compute late-race pace decline outcomes (LRPD25 = last 12.2km pace >25% slower than
    projected first-half pace), city-stratified & global peer baselines, and strict
    LEAVE-ONE-OUT within-runner cool-weather longitudinal baselines (zero self-comparison!).
    """
    print("Computing late-race pace decline outcomes & strict LOO within-runner baselines...")

    pace_1st = df["t_half_proj"].to_numpy(dtype=np.float32) / 21.0975
    pace_2nd = (df["t_finish"].to_numpy(dtype=np.float32) - df["t_half_proj"].to_numpy(dtype=np.float32)) / 21.0975
    pace_last12 = (df["t_finish"].to_numpy(dtype=np.float32) - df["t_30km"].to_numpy(dtype=np.float32)) / 12.195

    # Also compute bracketed-interpolation sensitivity outcome
    p1_int = df["t_half_interp"].to_numpy(dtype=np.float32) / 21.0975
    last12_ratio_interp = np.where(np.isfinite(p1_int), np.clip(pace_last12 / np.maximum(p1_int, 120.0), 0.75, 3.00), np.nan)

    df["pace_1st_min_km"] = (pace_1st / 60.0).astype(np.float32)
    df["finish_min"] = (df["t_finish"].to_numpy(dtype=np.float32) / 60.0).astype(np.float32)

    fade_ratio = np.clip(pace_2nd / np.maximum(pace_1st, 120.0), 0.75, 2.50)
    last12_ratio = np.clip(pace_last12 / np.maximum(pace_1st, 120.0), 0.75, 3.00)
    df["fade_ratio"] = fade_ratio.astype(np.float32)
    df["last12_ratio"] = last12_ratio.astype(np.float32)
    df["last12_ratio_interp"] = last12_ratio_interp.astype(np.float32)

    # Late-Race Pace Decline (LRPD) binary outcomes (>20%, >25% primary, >35% severe)
    # Column names collapse_* kept for downstream compatibility; all outputs & reports label as LRPD25
    df["collapse_20pct"] = (last12_ratio > 1.20).astype(np.int8)
    df["collapse_25pct"] = (last12_ratio > 1.25).astype(np.int8)
    df["collapse_35pct"] = (last12_ratio > 1.35).astype(np.int8)
    df["collapse_25pct_interp"] = np.where(np.isfinite(last12_ratio_interp), (last12_ratio_interp > 1.25).astype(np.int8), -1).astype(np.int8)

    # Accurate ability tier labels: exact half-open intervals are <4:45, 4:45 to <5:30, 5:30 to <6:15, and >=6:15/km
    # (internal category key "Slow (>6:15/km)" preserved for frozen parquet/CSV/model_metadata.json compatibility; rendered as "Slow (≥6:15/km)" in manuscript, figures, and risk_calculator.py)
    p1 = df["pace_1st_min_km"].to_numpy()
    ability_tier = np.where(
        p1 < 4.75, "Fast (<4:45/km)",
        np.where(p1 < 5.50, "Moderate (4:45–5:30)",
        np.where(p1 < 6.25, "Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"))
    )
    df["ability_tier"] = pd.Categorical(
        ability_tier,
        categories=["Fast (<4:45/km)", "Moderate (4:45–5:30)", "Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"],
        ordered=True
    )

    age = df["age_clean"].to_numpy()
    age_band = np.where(
        ~np.isfinite(age), "Unknown",
        np.where(age < 30, "<30",
        np.where(age < 40, "30–39",
        np.where(age < 50, "40–49",
        np.where(age < 60, "50–59", "≥60"))))
    )
    df["age_band"] = pd.Categorical(
        age_band, categories=["<30", "30–39", "40–49", "50–59", "≥60", "Unknown"], ordered=True
    )

    # Merge edition-level metadata & anomaly flags (assert zero missing elev_gain_m!)
    ed_slim = editions[[
        "edition_id", "climate_zone", "elev_gain_m", "course_lat", "course_lon",
        "wave_span_min", "is_halted_edition", "is_gun_timed", "is_timing_unassessable",
        "is_possible_small_delay_mixed", "is_covid_rescheduled", "is_covid_restricted",
        "coverage_pct", "official_finishers"
    ]].copy()
    assert ed_slim["elev_gain_m"].notna().all(), "CRITICAL: Missing elev_gain_m in editions_catalog!"
    ed_slim["elev_gain_m"] = ed_slim["elev_gain_m"].astype(np.float32)
    df = df.merge(ed_slim, on="edition_id", how="left")
    df["climate_zone"] = df["climate_zone"].astype("category")

    # Peer-matched cool-weather baselines (WBGT_dyn_mean in [4, 12) C, non-elite, non-halted)
    df["pace_decile"] = pd.qcut(df["pace_1st_min_km"], q=10, labels=False, duplicates="drop").astype(np.int8)
    cool_mask = (
        (df["wbgt_dyn_mean_c"] >= 4.0) &
        (df["wbgt_dyn_mean_c"] < 12.0) &
        (~df["is_elite"]) &
        (~df["is_halted_edition"])
    )
    # 1) Global cool peer baseline (sex, age_band, pace_decile)
    cool_ref_glob = (
        df.loc[cool_mask]
        .groupby(["sex", "age_band", "pace_decile"], observed=True)["fade_ratio"]
        .median()
        .rename("expected_fade_cool")
        .reset_index()
    )
    df = df.merge(cool_ref_glob, on=["sex", "age_band", "pace_decile"], how="left")
    global_cool_med = float(df.loc[cool_mask, "fade_ratio"].median())
    df["expected_fade_cool"] = df["expected_fade_cool"].fillna(global_cool_med).astype(np.float32)
    df["excess_fade_pct"] = ((df["fade_ratio"] - df["expected_fade_cool"]) * 100.0).astype(np.float32)

    # 2) Course/City-stratified cool peer baseline (ZERO silent global fallback!)
    # Every city in v5 is strictly 1-to-1 with a single verified course_id. Cities with >=100 cool [4,12) C
    # recreational runners receive a true within-course baseline (sparse sex x pace_decile cells fall back
    # to that city's OWN cool median, NOT global!). Cities lacking <12 C editions (e.g., Athens, Auckland,
    # Helsinki, Honolulu, Mexico City, Oslo, Singapore, Stockholm) are explicitly set to NaN!
    city_cool_cnt = df.loc[cool_mask].groupby("city", observed=True)["fade_ratio"].agg(["count", "median"])
    cities_with_cool_ref = set(city_cool_cnt[city_cool_cnt["count"] >= 100].index.astype(str))
    city_cool_med_map = city_cool_cnt.loc[city_cool_cnt["count"] >= 100, "median"].to_dict()

    cool_ref_city = (
        df.loc[cool_mask]
        .groupby(["city", "sex", "pace_decile"], observed=True)["fade_ratio"]
        .agg(["median", "count"])
        .reset_index()
    )
    cool_ref_city = cool_ref_city[
        (cool_ref_city["count"] >= 30) & (cool_ref_city["city"].astype(str).isin(cities_with_cool_ref))
    ][["city", "sex", "pace_decile", "median"]].rename(columns={"median": "expected_fade_cool_city"})
    df = df.merge(cool_ref_city, on=["city", "sex", "pace_decile"], how="left")
    df["has_within_city_cool_ref"] = df["city"].astype(str).isin(cities_with_cool_ref)
    own_city_med = df["city"].astype(str).map(city_cool_med_map).astype(np.float32)
    df["expected_fade_cool_city"] = np.where(
        df["has_within_city_cool_ref"],
        df["expected_fade_cool_city"].fillna(own_city_med),
        np.nan,
    ).astype(np.float32)
    df["excess_fade_city_pct"] = np.where(
        df["has_within_city_cool_ref"],
        (df["fade_ratio"] - df["expected_fade_cool_city"]) * 100.0,
        np.nan,
    ).astype(np.float32)
    no_ref_rec = df[(~df["is_elite"]) & (~df["has_within_city_cool_ref"])]
    print(f"  Within-city cool reference audit (M5): {len(cities_with_cool_ref)}/{df['city'].nunique()} cities have <12C ref | "
          f"No within-city cool ref (set to NaN, ZERO global fallback): {sorted(no_ref_rec['city'].astype(str).unique().tolist())} "
          f"({no_ref_rec['edition_id'].nunique()} editions, {len(no_ref_rec):,} recreational runners)")

    # 3) STRICT LEAVE-ONE-OUT Within-Runner Longitudinal Cool Baseline (ZERO self-comparison!)
    # Require: non-elite, runner_hash != 0, runner appears in >= 2 DISTINCT editions!
    rec_valid = (~df["is_elite"]) & (df["runner_hash"] != 0)
    ed_per_runner = df.loc[rec_valid].groupby("runner_hash")["edition_id"].nunique()
    repeat_hashes = set(ed_per_runner[ed_per_runner >= 2].index)
    df["runner_n_editions"] = df["runner_hash"].map(ed_per_runner).fillna(0).astype(np.int16)
    is_repeat_rec = rec_valid & df["runner_hash"].isin(repeat_hashes)
    is_cool_rep = is_repeat_rec & cool_mask

    # Compute sum and count of cool races per repeat runner -> exact LOO mean excludes self on cool rows!
    cool_agg = df.loc[is_cool_rep].groupby("runner_hash").agg(
        cool_cnt=("fade_ratio", "count"),
        cool_fade_sum=("fade_ratio", "sum"),
        cool_fin_sum=("finish_min", "sum"),
    )
    c_cnt = df["runner_hash"].map(cool_agg["cool_cnt"]).fillna(0).to_numpy(dtype=np.float64)
    c_fsum = df["runner_hash"].map(cool_agg["cool_fade_sum"]).fillna(0.0).to_numpy(dtype=np.float64)
    c_tsum = df["runner_hash"].map(cool_agg["cool_fin_sum"]).fillna(0.0).to_numpy(dtype=np.float64)

    self_cool = is_cool_rep.to_numpy()
    loo_cnt = np.where(self_cool, c_cnt - 1.0, c_cnt)
    loo_fade_sum = np.where(self_cool, c_fsum - df["fade_ratio"].to_numpy(dtype=np.float64), c_fsum)
    loo_fin_sum  = np.where(self_cool, c_tsum - df["finish_min"].to_numpy(dtype=np.float64), c_tsum)

    has_loo = is_repeat_rec.to_numpy() & (loo_cnt >= 1.0)
    loo_cool_fade = np.where(has_loo, loo_fade_sum / np.maximum(loo_cnt, 1.0), np.nan)
    loo_cool_fin  = np.where(has_loo, loo_fin_sum / np.maximum(loo_cnt, 1.0), np.nan)

    df["within_runner_fade_pct"] = ((df["fade_ratio"].to_numpy(dtype=np.float64) - loo_cool_fade) * 100.0).astype(np.float32)
    df["within_runner_time_pct"] = (((df["finish_min"].to_numpy(dtype=np.float64) / loo_cool_fin) - 1.0) * 100.0).astype(np.float32)
    n_rep_runners = len(repeat_hashes)
    n_rep_rows = int(is_repeat_rec.sum())
    n_loo_rows = int(has_loo.sum())
    n_self_excluded = int((self_cool & (c_cnt == 1)).sum())
    print(f"  Strict Repeat Recreational Cohort (>=2 distinct editions): {n_rep_runners:,} unique runners ({n_rep_rows:,} rows)")
    print(f"  Strict LOO Cool-Baseline Comparisons: {n_loo_rows:,} rows (excluded {n_self_excluded:,} single-cool-race self-baseline rows!)")

    # ACSM flags: Wave-1 gun start, Runner-own start, Dynamic Mean, Dynamic Peak
    flag_cats = ["Green (<18°C)", "Yellow (18–23°C)", "Red (23–28°C)", "Black (≥28°C)"]
    for col_out, col_in in [
        ("flag_start", "wbgt_start_c"),
        ("flag_runner_start", "wbgt_runner_start_c"),
        ("flag_dyn_mean", "wbgt_dyn_mean_c"),
        ("flag_dyn_peak", "wbgt_dyn_peak_c"),
    ]:
        f_arr = assign_acsm_flag(df[col_in].to_numpy())
        assert (f_arr != "Unknown").all(), f"Found Unknown flag in {col_out}!"
        df[col_out] = pd.Categorical(f_arr, categories=flag_cats, ordered=True)

    return df


def exact_spearman_perm_p(x: np.ndarray, y: np.ndarray) -> tuple:
    """Fast vectorized exact (n<=8) or 50,000-resample Monte Carlo permutation two-sided p-value for Spearman rho."""
    from itertools import permutations
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 0.0:
        return 0.0, 1.0, "degenerate"
    rho = float(np.dot(rx, ry) / denom)
    n = len(x)
    if n <= 8:
        perms = np.fromiter((v for p in permutations(ry) for v in p), dtype=np.float64).reshape(-1, n)
        rhos = (perms @ rx) / denom
        p = float(np.mean(np.abs(rhos) >= abs(rho) - 1e-12))
        return rho, p, f"exact_{len(rhos)}"
    else:
        rng = np.random.default_rng(42)
        B = 50000
        idx = np.argsort(rng.random((B, n)), axis=1)
        rhos = (ry[idx] @ rx) / denom
        p = float((np.sum(np.abs(rhos) >= abs(rho) - 1e-12) + 1.0) / (B + 1.0))
        return rho, p, "MC_50k"


def within_city_perm_p(x: np.ndarray, y_log_rate: np.ndarray, cities: np.ndarray, B: int = 10000) -> tuple:
    """
    Exact (when total within-city permutations <= 50,000, e.g. AT=36, EMS=8,640) or MC within-city
    stratified permutation two-sided p-value for the city-FE slope of y_log_rate on x.
    """
    from itertools import permutations, product
    import math
    df_tmp = pd.DataFrame({"x": x, "y": y_log_rate, "c": cities})
    x_bar = df_tmp.groupby("c")["x"].transform("mean").to_numpy()
    xd = df_tmp["x"].to_numpy() - x_bar
    yd = df_tmp["y"].to_numpy() - df_tmp.groupby("c")["y"].transform("mean").to_numpy()
    obs_num = float(np.dot(xd, yd))
    groups = [np.where(cities == c)[0] for c in np.unique(cities)]
    tot_perms = 1
    for g in groups:
        tot_perms *= math.factorial(len(g))
    if tot_perms <= 50000:
        grp_perms = [list(permutations(x[g])) if len(g) >= 2 else [tuple(x[g])] for g in groups]
        ge = 0
        for combo in product(*grp_perms):
            xp = x.copy()
            for g, vals in zip(groups, combo):
                xp[g] = vals
            if abs(float(np.dot(xp - x_bar, yd))) >= abs(obs_num) - 1e-12:
                ge += 1
        return float(ge / tot_perms), f"exact_{tot_perms}"
    rng = np.random.default_rng(123)
    ge = 0
    for _ in range(B):
        xp = x.copy()
        for g in groups:
            if len(g) >= 2:
                xp[g] = xp[rng.permutation(g)]
        if abs(float(np.dot(xp - x_bar, yd))) >= abs(obs_num) - 1e-12:
            ge += 1
    return float((ge + 1.0) / (B + 1.0)), f"MC_{B}"


def fit_mle_nb2(y_cnt: np.ndarray, X: np.ndarray, offset: np.ndarray, param_idx: int = 1) -> dict:
    """
    Fit MLE Negative Binomial (NB2) estimating dispersion alpha_hat directly from data:
      1. Correctly counts alpha_hat as an estimated parameter in residual DoF: df_nb = n - k - 1
         (matching statsmodels AIC k_extra=1 identically!).
      2. Enforces convergence, interior alpha_hat > 1e-4, and df_nb >= 3 for NB2 inference;
         whenever df_nb <= 2, alpha collapses to boundary, or MLE fails, falls back cleanly to
         Quasi-Poisson with explicit `fallback_reason` and `alpha_hat = NaN` (never misleading 0.0!).
      3. Scales NB2 MLE SE by residual Pearson dispersion sqrt(max(1.0, chi2_nb / df_nb)) (quasi-NB2)
         and uses exact small-sample t(df_nb) critical values and p-values so residual overdispersion
         never yields anticonservative inference!
    """
    n_obs, k_mean = len(y_cnt), X.shape[1]
    df_nb = int(n_obs - k_mean - 1)  # k mean params + 1 dispersion param alpha_hat!
    aic_nb = np.nan
    fb_reason = "none"
    try:
        nb = NegativeBinomial(y_cnt, X, offset=offset, loglike_method="nb2").fit(disp=0, maxiter=250)
        converged = bool(getattr(nb, "mle_retvals", {}).get("converged", False))
        alpha_hat = float(nb.params[-1])
        beta = float(nb.params[param_idx])
        se_raw = float(nb.bse[param_idx])
        mu = np.exp(X @ nb.params[:-1] + offset)
        var_nb = mu + max(alpha_hat, 0.0) * (mu ** 2)
        aic_nb = float(nb.aic) if np.isfinite(nb.aic) else np.nan
        if df_nb < 3:
            fb_reason = f"df_nb_le_2(df={df_nb})"
        elif not converged:
            fb_reason = "mle_non_converged"
        elif not (np.isfinite(beta) and np.isfinite(se_raw) and se_raw < 5.0):
            fb_reason = "unstable_se"
        elif alpha_hat <= 1e-4:
            fb_reason = "alpha_boundary"
        else:
            pearson_nb_df = float(np.sum(((y_cnt - mu) ** 2) / np.maximum(var_nb, 1e-6)) / df_nb)
            phi_nb = max(1.0, pearson_nb_df)
            se_adj = se_raw * float(np.sqrt(phi_nb))
            t_crit = float(stats.t.ppf(0.975, df_nb))
            t_stat = abs(beta / max(se_adj, 1e-12))
            p_val = float(2.0 * stats.t.sf(t_stat, df_nb))
            mod_lbl = f"QuasiNB2_t(df={df_nb})" if phi_nb > 1.0 + 1e-6 else f"NB2_MLE_t(df={df_nb})"
            return {
                "model": mod_lbl,
                "rr": float(np.exp(beta)),
                "ci_l": float(np.exp(beta - t_crit * se_adj)),
                "ci_u": float(np.exp(beta + t_crit * se_adj)),
                "p": p_val,
                "alpha_hat": alpha_hat,
                "pearson_chi2_df": pearson_nb_df,
                "dispersion_basis": "NB2_chi2_df_nb",
                "fallback_reason": "none",
                "aic": aic_nb,
                "converged": converged,
            }
    except Exception:
        fb_reason = "mle_exception"
    # Fallback: Quasi-Poisson GLM scaled by max(1.0, Pearson chi2/df_qp) with exact small-sample t(df_qp)
    pois = sm.GLM(y_cnt, X, family=sm.families.Poisson(), offset=offset).fit()
    df_qp = max(int(pois.df_resid), 1)
    chi2_qp_df = float(pois.pearson_chi2 / df_qp)
    phi = max(1.0, chi2_qp_df)
    beta = float(pois.params[param_idx])
    se_qp = float(pois.bse[param_idx] * np.sqrt(phi))
    t_crit = float(stats.t.ppf(0.975, df_qp))
    p_qp = float(2.0 * stats.t.sf(abs(beta / max(se_qp, 1e-12)), df_qp))
    return {
        "model": f"QuasiPoisson_t(df={df_qp})",
        "rr": float(np.exp(beta)),
        "ci_l": float(np.exp(beta - t_crit * se_qp)),
        "ci_u": float(np.exp(beta + t_crit * se_qp)),
        "p": p_qp,
        "alpha_hat": np.nan,
        "pearson_chi2_df": chi2_qp_df,
        "dispersion_basis": "Poisson_chi2_df_qp",
        "fallback_reason": fb_reason,
        "aic": np.nan,  # NEVER return unreliable NB2 AIC on Quasi-Poisson fallback!
        "converged": True,
    }


def run_medical_criterion_validation(ed_sum: pd.DataFrame):
    """
    Scope-harmonized ecological criterion validation against published race-level medical reports:
      - EXCLUDES course_tents_only (Chicago 2015-2018) from pooled EMS hospital transports!
      - Uses verified official_starters denominators (with denominator_type & evidence_tier tracked)
      - Estimates NB2 dispersion alpha_hat via MLE with df_nb = n - k - 1 & residual quasi-NB2 dispersion scaling
      - Computes exact permutation Spearman p-values + Holm-Bonferroni correction across ALL rows
      - Runs City Fixed-Effect (+ C(city) + exact within-city permutation p), Within-City Chicago-only,
        Leave-One-City-Out, and Leave-Chicago-2007-Out + Cook's D leverage sensitivity analyses (table2b)
      - Documents Boston 2018 freezing-rain cold-anomaly specificity check & missing-split matching flow (17/21 rows)
    """
    med = pd.read_csv(os.path.join(MED_DIR, "published_race_medical_encounters.csv"))
    m = med.merge(ed_sum, on=["city", "year"], how="inner")
    unmatched = med.merge(ed_sum[["city", "year"]], on=["city", "year"], how="left", indicator=True)
    unm_list = [f"{r.city} {int(r.year)}" for r in unmatched[unmatched["_merge"] == "left_only"].itertuples(index=False)]
    print(f"  Medical registry match flow: {len(m)}/{len(med)} published race-years matched to split-complete cohort "
          f"(unmatched due to zero splits in CORE: {', '.join(unm_list)})")

    m["encounters_per_1000"] = (m["medical_encounters"] / m["starters_or_field"]) * 1000.0
    m["transports_per_1000"] = (m["hospital_transports"] / m["starters_or_field"]) * 1000.0

    # Boston 2018 cold-anomaly specificity check
    cold_anom = m[m["thermal_regime"] == "cold_anomaly"]
    if len(cold_anom):
        ca = cold_anom.iloc[0]
        print(f"\n=== Specificity Check (Cold Anomaly Excluded from Heat Regressions) ===")
        print(f"  {ca['city']} {int(ca['year'])}: WBGT_dyn_mean={ca['wbgt_dyn_mean_c']:.2f} C, "
              f"LRPD25={ca['collapse_25_rate_pct']:.1f}%, Encounters={ca['encounters_per_1000']:.1f}/1k, "
              f"Transports={ca['transports_per_1000']:.2f}/1k (hypothermia-driven)")

    heat_only = m[m["thermal_regime"] != "cold_anomaly"].copy()

    # 1) All-tents medical encounters (scope == 'all_tents' ONLY: Boston + Berlin + Chicago 2014)
    all_tents = heat_only[(heat_only["scope"] == "all_tents") & heat_only["encounters_per_1000"].notna()].copy()
    # 2) Scope-harmonized Full-Race EMS hospital transports (EXCLUDING course_tents_only Chicago 2015-2018!)
    trans_full = heat_only[
        (heat_only["scope"] != "course_tents_only") &
        heat_only["transports_per_1000"].notna()
    ].copy()
    # 3) Course-tents-only sub-cohort (Chicago 2015-2018, reported transparently as separate scope)
    trans_course = heat_only[
        (heat_only["scope"] == "course_tents_only") &
        heat_only["transports_per_1000"].notna()
    ].copy()

    print(f"\n=== Medical Criterion Validation (Matched Published Race-Years: total={len(m)}, "
          f"all_tents={len(all_tents)}, full_EMS={len(trans_full)}, course_only_excluded_from_EMS={len(trans_course)}) ===")
    print(m[["city", "year", "scope", "denominator_type", "evidence_tier", "wbgt_start_c",
             "wbgt_dyn_mean_c", "collapse_25_rate_pct", "mean_excess_fade_city_pct",
             "encounters_per_1000", "transports_per_1000"]].to_string(index=False))

    val_rows = []
    predictors = [
        ("Dynamic Mean WBGT (°C)", "wbgt_dyn_mean_c"),
        ("Dynamic Peak WBGT (°C)", "wbgt_dyn_peak_c"),
        ("Static Start WBGT (°C)", "wbgt_start_c"),
        ("Late-Race Pace Decline >25% (LRPD25, %)", "collapse_25_rate_pct"),
        ("City-Adjusted Excess Slowdown (%)", "mean_excess_fade_city_pct"),
        ("Global-Peer Excess Slowdown (%)", "mean_excess_fade_pct"),
    ]

    for subset_name, sub_df, y_col, cnt_col in [
        ("Full-Race EMS Hospital Transports / 1,000 starters_or_field (excl. course_tents_only & 2018 freeze)",
         trans_full, "transports_per_1000", "hospital_transports"),
        ("All-Tents Medical Encounters / 1,000 starters_or_field (excl. 2018 freeze)",
         all_tents, "encounters_per_1000", "medical_encounters"),
    ]:
        if len(sub_df) < 4:
            continue
        for x_label, x_col in predictors:
            xv = sub_df[x_col].to_numpy(dtype=np.float64)
            yv = sub_df[y_col].to_numpy(dtype=np.float64)
            rho, p_perm, p_meth = exact_spearman_perm_p(xv, yv)
            r_p, p_r = stats.pearsonr(xv, yv)

            X = sm.add_constant(xv)
            y_cnt = sub_df[cnt_col].to_numpy(dtype=np.float64)
            offset = np.log(sub_df["starters_or_field"].to_numpy(dtype=np.float64))
            nb_res = fit_mle_nb2(y_cnt, X, offset, param_idx=1)

            val_rows.append({
                "medical_endpoint": subset_name,
                "n_editions": int(len(sub_df)),
                "n_cities": int(sub_df["city"].nunique()),
                "predictor": x_label,
                "spearman_rho": round(rho, 3),
                "spearman_perm_p": round(p_perm, 5),
                "perm_method": p_meth,
                "pearson_r": round(float(r_p), 3),
                "nb_model": nb_res["model"],
                "nb_rate_ratio": round(nb_res["rr"], 3),
                "nb_ci_low": round(nb_res["ci_l"], 3),
                "nb_ci_high": round(nb_res["ci_u"], 3),
                "nb_p": round(nb_res["p"], 5),
                "nb_alpha_hat": round(nb_res["alpha_hat"], 4) if np.isfinite(nb_res["alpha_hat"]) else np.nan,
                "nb_aic": round(nb_res["aic"], 2) if np.isfinite(nb_res["aic"]) else np.nan,
                "pearson_chi2_df": round(nb_res["pearson_chi2_df"], 2),
                "dispersion_basis": nb_res["dispersion_basis"],
                "fallback_reason": nb_res["fallback_reason"],
            })

    val_df = pd.DataFrame(val_rows)
    # Holm-Bonferroni correction across all tests in table2
    if len(val_df):
        val_df["spearman_holm_p"] = np.round(multipletests(val_df["spearman_perm_p"], method="holm")[1], 5)
        val_df["nb_holm_p"] = np.round(multipletests(val_df["nb_p"], method="holm")[1], 5)
    val_df.to_csv(os.path.join(TAB_DIR, "table2_medical_criterion_validation.csv"), index=False)

    # Head-to-Head Static vs Dynamic Mean & Peak WBGT medical comparison
    h2h_rows = []
    rng_h = np.random.default_rng(77)
    for subset_label, sub_df, y_col, cnt_col in [
        ("Full-Race EMS Transports", trans_full, "transports_per_1000", "hospital_transports"),
        ("All-Tents Encounters",     all_tents,  "encounters_per_1000", "medical_encounters"),
    ]:
        yv = sub_df[y_col].to_numpy(dtype=np.float64)
        xs = sub_df["wbgt_start_c"].to_numpy(dtype=np.float64)
        yc = sub_df[cnt_col].to_numpy(dtype=np.float64)
        of = np.log(sub_df["starters_or_field"].to_numpy(dtype=np.float64))
        rs = fit_mle_nb2(yc, sm.add_constant(xs), of)
        rho_s = float(stats.spearmanr(xs, yv).statistic)
        for dyn_lbl, dyn_col in [
            ("Dynamic Mean vs Static Start WBGT", "wbgt_dyn_mean_c"),
            ("Dynamic Peak vs Static Start WBGT", "wbgt_dyn_peak_c"),
        ]:
            xd = sub_df[dyn_col].to_numpy(dtype=np.float64)
            rd = fit_mle_nb2(yc, sm.add_constant(xd), of)
            rho_d = float(stats.spearmanr(xd, yv).statistic)
            drho_obs = rho_d - rho_s
            b_drho = []
            n_s = len(sub_df)
            for _ in range(2000):
                ii = rng_h.integers(0, n_s, size=n_s)
                if len(np.unique(ii)) >= 3 and np.std(xd[ii]) > 0 and np.std(xs[ii]) > 0 and np.std(yv[ii]) > 0:
                    b_drho.append(float(stats.spearmanr(xd[ii], yv[ii]).statistic - stats.spearmanr(xs[ii], yv[ii]).statistic))
            ok_aic_p = (rd["fallback_reason"] == "none") and (rs["fallback_reason"] == "none") and np.isfinite(rd["aic"]) and np.isfinite(rs["aic"])
            h2h_rows.append({
                "endpoint": subset_label, "comparison": dyn_lbl, "n_editions": n_s,
                "rho_dynamic": round(rho_d, 3), "rho_static_start": round(rho_s, 3),
                "delta_rho_dyn_minus_static": round(drho_obs, 3),
                "delta_rho_ci_low": round(float(np.percentile(b_drho, 2.5)), 3),
                "delta_rho_ci_high": round(float(np.percentile(b_drho, 97.5)), 3),
                "rr_dynamic": round(rd["rr"], 3), "rr_static_start": round(rs["rr"], 3),
                "aic_dynamic": round(rd["aic"], 2) if np.isfinite(rd["aic"]) else np.nan,
                "aic_static_start": round(rs["aic"], 2) if np.isfinite(rs["aic"]) else np.nan,
                "delta_aic_dyn_minus_static": round(rd["aic"] - rs["aic"], 2) if ok_aic_p else np.nan,
                "fallback_note": f"dyn={rd['fallback_reason']};static={rs['fallback_reason']}",
            })
            # Within-City C(city) FE Head-to-Head (NaN delta_AIC if either side fell back to QuasiPoisson!)
            if sub_df["city"].nunique() >= 2 and len(sub_df) >= sub_df["city"].nunique() + 3:
                dc_h = pd.get_dummies(sub_df["city"], drop_first=True, dtype=float).to_numpy()
                rd_fe = fit_mle_nb2(yc, np.column_stack([np.ones(n_s), xd, dc_h]), of, param_idx=1)
                rs_fe = fit_mle_nb2(yc, np.column_stack([np.ones(n_s), xs, dc_h]), of, param_idx=1)
                ok_aic_fe = (rd_fe["fallback_reason"] == "none") and (rs_fe["fallback_reason"] == "none") and np.isfinite(rd_fe["aic"]) and np.isfinite(rs_fe["aic"])
                h2h_rows.append({
                    "endpoint": subset_label, "comparison": f"{dyn_lbl} (+ C(city) FE)", "n_editions": n_s,
                    "rho_dynamic": np.nan, "rho_static_start": np.nan,
                    "delta_rho_dyn_minus_static": np.nan, "delta_rho_ci_low": np.nan, "delta_rho_ci_high": np.nan,
                    "rr_dynamic": round(rd_fe["rr"], 3), "rr_static_start": round(rs_fe["rr"], 3),
                    "aic_dynamic": round(rd_fe["aic"], 2) if np.isfinite(rd_fe["aic"]) else np.nan,
                    "aic_static_start": round(rs_fe["aic"], 2) if np.isfinite(rs_fe["aic"]) else np.nan,
                    "delta_aic_dyn_minus_static": round(rd_fe["aic"] - rs_fe["aic"], 2) if ok_aic_fe else np.nan,
                    "fallback_note": f"dyn={rd_fe['fallback_reason']};static={rs_fe['fallback_reason']}",
                })
    pd.DataFrame(h2h_rows).to_csv(os.path.join(TAB_DIR, "table2d_medical_head_to_head.csv"), index=False)

    # Sensitivity table2b (Explicitly Exploratory)
    sens_rows = []
    def _mk_srow(subset_label, sens_lbl, x_label, n_e, n_c, rho_v, p_perm_v, res_d, note_extra=""):
        a_v = round(res_d["alpha_hat"], 4) if np.isfinite(res_d["alpha_hat"]) else np.nan
        n_txt = f"{res_d['model']} [{res_d['dispersion_basis']}]"
        if res_d["fallback_reason"] != "none":
            n_txt += f"; fb={res_d['fallback_reason']}"
        if note_extra:
            n_txt += f"; {note_extra}"
        return {
            "endpoint": subset_label, "sensitivity": sens_lbl,
            "predictor": x_label, "n_editions": int(n_e), "n_cities": int(n_c),
            "spearman_rho": round(rho_v, 3) if np.isfinite(rho_v) else np.nan,
            "spearman_perm_p": round(p_perm_v, 5) if np.isfinite(p_perm_v) else np.nan,
            "nb_rr": round(res_d["rr"], 3), "nb_ci_low": round(res_d["ci_l"], 3),
            "nb_ci_high": round(res_d["ci_u"], 3), "nb_p": round(res_d["p"], 5),
            "alpha_hat": a_v,
            "pearson_chi2_df": round(res_d["pearson_chi2_df"], 2),
            "dispersion_basis": res_d["dispersion_basis"],
            "fallback_reason": res_d["fallback_reason"],
            "note": n_txt,
        }

    for subset_label, sub_df, y_col, cnt_col in [
        ("Full-Race EMS Transports", trans_full, "transports_per_1000", "hospital_transports"),
        ("All-Tents Encounters",     all_tents,  "encounters_per_1000", "medical_encounters"),
    ]:
        for x_label, x_col in [
            ("Dynamic Mean WBGT (°C)", "wbgt_dyn_mean_c"),
            ("Dynamic Peak WBGT (°C)", "wbgt_dyn_peak_c"),
            ("Static Start WBGT (°C)", "wbgt_start_c"),
            ("LRPD25 (%)", "collapse_25_rate_pct"),
            ("City-Adj Excess Slowdown (%)", "mean_excess_fade_city_pct"),
            ("Global-Peer Excess Slowdown (%)", "mean_excess_fade_pct"),
        ]:
            # A) City Fixed-Effect (+ C(city)) with exact within-city permutation p & small-sample df_nb = n-k-1
            if sub_df["city"].nunique() >= 2 and len(sub_df) >= sub_df["city"].nunique() + 3:
                d_city = pd.get_dummies(sub_df["city"], drop_first=True, dtype=float)
                X_fe = np.column_stack([np.ones(len(sub_df)), sub_df[x_col].to_numpy(dtype=np.float64), d_city.to_numpy()])
                y_cnt = sub_df[cnt_col].to_numpy(dtype=np.float64)
                off = np.log(sub_df["starters_or_field"].to_numpy(dtype=np.float64))
                fe_res = fit_mle_nb2(y_cnt, X_fe, off, param_idx=1)
                wc_p, wc_meth = within_city_perm_p(
                    sub_df[x_col].to_numpy(dtype=np.float64),
                    np.log(np.maximum(sub_df[y_col].to_numpy(dtype=np.float64), 1e-6)),
                    sub_df["city"].to_numpy(),
                )
                sens_rows.append(_mk_srow(
                    subset_label, "City Fixed-Effect (+ C(city), Exploratory)", x_label,
                    len(sub_df), sub_df["city"].nunique(), np.nan, wc_p, fe_res,
                    f"within-city perm p={wc_p:.4f} ({wc_meth})"
                ))

            # A2) Uniform Denominator Sensitivity (official_finishers — NOTE: subject to heat-related attrition bias,
            #     especially Chicago 2007 halted! Pair with the Excl. Chicago 2007 check, cf. Roberts consensus!)
            fin_sub = sub_df[sub_df["official_finishers"].notna() & (sub_df["official_finishers"] > 0)].copy()
            if len(fin_sub) >= 5:
                y_fin_rate = 1000.0 * fin_sub[cnt_col].to_numpy(dtype=np.float64) / fin_sub["official_finishers"].to_numpy(dtype=np.float64)
                rho_f, pf, _ = exact_spearman_perm_p(fin_sub[x_col].to_numpy(dtype=np.float64), y_fin_rate)
                rf = fit_mle_nb2(fin_sub[cnt_col].to_numpy(dtype=np.float64), sm.add_constant(fin_sub[x_col].to_numpy(dtype=np.float64)), np.log(fin_sub["official_finishers"].to_numpy(dtype=np.float64)))
                sens_rows.append(_mk_srow(
                    subset_label, "Uniform Denominator (official_finishers, All)", x_label,
                    len(fin_sub), fin_sub["city"].nunique(), rho_f, pf, rf,
                    "Subject to heat-related finisher attrition upward bias (incl. halted Chi 2007)"
                ))
                if fin_sub["city"].nunique() >= 2 and len(fin_sub) >= fin_sub["city"].nunique() + 3:
                    dc_f = pd.get_dummies(fin_sub["city"], drop_first=True, dtype=float)
                    X_fe_f = np.column_stack([np.ones(len(fin_sub)), fin_sub[x_col].to_numpy(dtype=np.float64), dc_f.to_numpy()])
                    rf_fe = fit_mle_nb2(fin_sub[cnt_col].to_numpy(dtype=np.float64), X_fe_f, np.log(fin_sub["official_finishers"].to_numpy(dtype=np.float64)), param_idx=1)
                    wc_pf, wc_mf = within_city_perm_p(fin_sub[x_col].to_numpy(dtype=np.float64), np.log(np.maximum(y_fin_rate, 1e-6)), fin_sub["city"].to_numpy())
                    sens_rows.append(_mk_srow(
                        subset_label, "Uniform Denominator + City FE (official_finishers, All)", x_label,
                        len(fin_sub), fin_sub["city"].nunique(), np.nan, wc_pf, rf_fe,
                        f"within-city perm p={wc_pf:.4f} ({wc_mf}); subject to heat attrition"
                    ))
                # Paired Uniform Denominator Excl. Halted Chicago 2007
                fin_no07 = fin_sub[~((fin_sub["city"] == "Chicago") & (fin_sub["year"] == 2007))].copy()
                if len(fin_no07) >= 5 and len(fin_no07) < len(fin_sub):
                    y_fin_n07 = 1000.0 * fin_no07[cnt_col].to_numpy(dtype=np.float64) / fin_no07["official_finishers"].to_numpy(dtype=np.float64)
                    rho_fn, pfn, _ = exact_spearman_perm_p(fin_no07[x_col].to_numpy(dtype=np.float64), y_fin_n07)
                    rfn = fit_mle_nb2(fin_no07[cnt_col].to_numpy(dtype=np.float64), sm.add_constant(fin_no07[x_col].to_numpy(dtype=np.float64)), np.log(fin_no07["official_finishers"].to_numpy(dtype=np.float64)))
                    sens_rows.append(_mk_srow(
                        subset_label, "Uniform Denominator (official_finishers, Excl. Chi 2007)", x_label,
                        len(fin_no07), fin_no07["city"].nunique(), rho_fn, pfn, rfn,
                        "Removes halted Chicago 2007 attrition; residual mild heat-DNF attrition possible"
                    ))
                    if fin_no07["city"].nunique() >= 2 and len(fin_no07) >= fin_no07["city"].nunique() + 3:
                        dc_fn = pd.get_dummies(fin_no07["city"], drop_first=True, dtype=float)
                        X_fe_fn = np.column_stack([np.ones(len(fin_no07)), fin_no07[x_col].to_numpy(dtype=np.float64), dc_fn.to_numpy()])
                        rfn_fe = fit_mle_nb2(fin_no07[cnt_col].to_numpy(dtype=np.float64), X_fe_fn, np.log(fin_no07["official_finishers"].to_numpy(dtype=np.float64)), param_idx=1)
                        wc_pfn, wc_mfn = within_city_perm_p(fin_no07[x_col].to_numpy(dtype=np.float64), np.log(np.maximum(y_fin_n07, 1e-6)), fin_no07["city"].to_numpy())
                        sens_rows.append(_mk_srow(
                            subset_label, "Uniform Denominator + City FE (official_finishers, Excl. Chi 2007)", x_label,
                            len(fin_no07), fin_no07["city"].nunique(), np.nan, wc_pfn, rfn_fe,
                            f"within-city perm p={wc_pfn:.4f} ({wc_mfn}); excl. halted Chi 2007"
                        ))

            # B) Excluding Chicago 2007 (halted edition + Cook's D influence diagnostic)
            if ((sub_df["city"] == "Chicago") & (sub_df["year"] == 2007)).any():
                no07 = sub_df[~((sub_df["city"] == "Chicago") & (sub_df["year"] == 2007))]
                if len(no07) >= 5:
                    rho0, p0, _ = exact_spearman_perm_p(no07[x_col].to_numpy(), no07[y_col].to_numpy())
                    X0 = sm.add_constant(no07[x_col].to_numpy(dtype=np.float64))
                    r0 = fit_mle_nb2(no07[cnt_col].to_numpy(dtype=np.float64), X0, np.log(no07["starters_or_field"].to_numpy(dtype=np.float64)))
                    ols_full = sm.OLS(np.log(sub_df[y_col].to_numpy()), sm.add_constant(sub_df[x_col].to_numpy())).fit()
                    idx07 = int(np.where((sub_df["city"].to_numpy() == "Chicago") & (sub_df["year"].to_numpy() == 2007))[0][0])
                    cooks_d_07 = float(ols_full.get_influence().cooks_distance[0][idx07])
                    sens_rows.append(_mk_srow(
                        subset_label, "Excl. Chicago 2007 (Halted)", x_label,
                        len(no07), no07["city"].nunique(), rho0, p0, r0, f"Chi2007 CookD={cooks_d_07:.2f}"
                    ))

            # B2) Excluding Berlin 2023 ("62 EMS emergencies" construct check)
            if subset_label == "Full-Race EMS Transports" and ((sub_df["city"] == "Berlin") & (sub_df["year"] == 2023)).any():
                nob23 = sub_df[~((sub_df["city"] == "Berlin") & (sub_df["year"] == 2023))]
                rhob, pb, _ = exact_spearman_perm_p(nob23[x_col].to_numpy(), nob23[y_col].to_numpy())
                rb = fit_mle_nb2(nob23[cnt_col].to_numpy(dtype=np.float64), sm.add_constant(nob23[x_col].to_numpy(dtype=np.float64)), np.log(nob23["starters_or_field"].to_numpy(dtype=np.float64)))
                sens_rows.append(_mk_srow(
                    subset_label, "Excl. Berlin 2023 (EMS emergencies construct)", x_label,
                    len(nob23), nob23["city"].nunique(), rhob, pb, rb
                ))

            # B3) Official / Peer-Reviewed Sources Only (excl. media_reported_estimate; descriptive when n<=4)
            off_sub = sub_df[sub_df["evidence_tier"] != "media_reported_estimate"]
            if len(off_sub) >= 4:
                rho_o, po, _ = exact_spearman_perm_p(off_sub[x_col].to_numpy(), off_sub[y_col].to_numpy())
                ro = fit_mle_nb2(off_sub[cnt_col].to_numpy(dtype=np.float64), sm.add_constant(off_sub[x_col].to_numpy(dtype=np.float64)), np.log(off_sub["starters_or_field"].to_numpy(dtype=np.float64)))
                sens_rows.append(_mk_srow(
                    subset_label, "Official/Peer-Reviewed Sources Only (Descriptive)", x_label,
                    len(off_sub), off_sub["city"].nunique(), rho_o, po, ro
                ))

            # B4) Including Boston 2018 Cold-Rain Hypothermia Anomaly (specificity sensitivity)
            if len(cold_anom):
                with18 = pd.concat([sub_df, cold_anom], ignore_index=True)
                with18 = with18[with18[y_col].notna()]
                rho18, p18, _ = exact_spearman_perm_p(with18[x_col].to_numpy(), with18[y_col].to_numpy())
                r18 = fit_mle_nb2(with18[cnt_col].to_numpy(dtype=np.float64), sm.add_constant(with18[x_col].to_numpy(dtype=np.float64)), np.log(with18["starters_or_field"].to_numpy(dtype=np.float64)))
                sens_rows.append(_mk_srow(
                    subset_label, "Incl. Boston 2018 Cold-Rain Anomaly", x_label,
                    len(with18), with18["city"].nunique(), rho18, p18, r18
                ))

            # C) Within-City Chicago-only (for EMS transports, n=6 & excl. 2007 n=5)
            if subset_label == "Full-Race EMS Transports":
                chi = sub_df[sub_df["city"] == "Chicago"]
                if len(chi) >= 5:
                    rhoc, pc, _ = exact_spearman_perm_p(chi[x_col].to_numpy(), chi[y_col].to_numpy())
                    Xc = sm.add_constant(chi[x_col].to_numpy(dtype=np.float64))
                    rc = fit_mle_nb2(chi[cnt_col].to_numpy(dtype=np.float64), Xc, np.log(chi["starters_or_field"].to_numpy(dtype=np.float64)))
                    sens_rows.append(_mk_srow(
                        subset_label, "Within-City Chicago Only", x_label,
                        len(chi), 1, rhoc, pc, rc
                    ))
                chi_no07 = chi[chi["year"] != 2007]
                if len(chi_no07) >= 5:
                    rhoc2, pc2, _ = exact_spearman_perm_p(chi_no07[x_col].to_numpy(), chi_no07[y_col].to_numpy())
                    Xc2 = sm.add_constant(chi_no07[x_col].to_numpy(dtype=np.float64))
                    rc2 = fit_mle_nb2(chi_no07[cnt_col].to_numpy(dtype=np.float64), Xc2, np.log(chi_no07["starters_or_field"].to_numpy(dtype=np.float64)))
                    sens_rows.append(_mk_srow(
                        subset_label, "Within-City Chicago Excl. 2007", x_label,
                        len(chi_no07), 1, rhoc2, pc2, rc2
                    ))

            # D) Leave-One-City-Out (drop each city in turn + City-FE when dropping Chicago!)
            for drop_c in sorted(sub_df["city"].unique()):
                loco = sub_df[sub_df["city"] != drop_c]
                if len(loco) >= 5:
                    rhol, pl, _ = exact_spearman_perm_p(loco[x_col].to_numpy(), loco[y_col].to_numpy())
                    Xl = sm.add_constant(loco[x_col].to_numpy(dtype=np.float64))
                    rl = fit_mle_nb2(loco[cnt_col].to_numpy(dtype=np.float64), Xl, np.log(loco["starters_or_field"].to_numpy(dtype=np.float64)))
                    sens_rows.append(_mk_srow(
                        subset_label, f"Leave-One-City-Out (drop {drop_c})", x_label,
                        len(loco), loco["city"].nunique(), rhol, pl, rl
                    ))
                    if drop_c == "Chicago" and loco["city"].nunique() >= 2 and len(loco) >= loco["city"].nunique() + 3:
                        dc_lc = pd.get_dummies(loco["city"], drop_first=True, dtype=float)
                        X_fe_lc = np.column_stack([np.ones(len(loco)), loco[x_col].to_numpy(dtype=np.float64), dc_lc.to_numpy()])
                        rl_fe = fit_mle_nb2(loco[cnt_col].to_numpy(dtype=np.float64), X_fe_lc, np.log(loco["starters_or_field"].to_numpy(dtype=np.float64)), param_idx=1)
                        wc_plc, wc_mlc = within_city_perm_p(
                            loco[x_col].to_numpy(dtype=np.float64),
                            np.log(np.maximum(loco[y_col].to_numpy(dtype=np.float64), 1e-6)),
                            loco["city"].to_numpy(),
                        )
                        sens_rows.append(_mk_srow(
                            subset_label, "Leave-One-City-Out (drop Chicago + City FE)", x_label,
                            len(loco), loco["city"].nunique(), np.nan, wc_plc, rl_fe,
                            f"within-city perm p={wc_plc:.5f} ({wc_mlc})"
                        ))

    sens_df = pd.DataFrame(sens_rows)
    # Family-wise Holm-Bonferroni correction within each (endpoint, sensitivity) family!
    sens_df["p_holm_family"] = np.nan
    sens_df["spearman_holm_p_family"] = np.nan
    for (ep_k, s_k), g_idx in sens_df.groupby(["endpoint", "sensitivity"]).groups.items():
        p_nb = sens_df.loc[g_idx, "nb_p"].to_numpy(dtype=float)
        if np.all(np.isfinite(p_nb)) and len(p_nb) > 0:
            sens_df.loc[g_idx, "p_holm_family"] = np.round(multipletests(p_nb, method="holm")[1], 5)
        p_sp = sens_df.loc[g_idx, "spearman_perm_p"].to_numpy(dtype=float)
        if np.all(np.isfinite(p_sp)) and len(p_sp) > 0:
            sens_df.loc[g_idx, "spearman_holm_p_family"] = np.round(multipletests(p_sp, method="holm")[1], 5)
    sens_df.to_csv(os.path.join(TAB_DIR, "table2b_medical_sensitivity_fe_loo.csv"), index=False)
    m.to_csv(os.path.join(PROC_DIR, "medical_validation_matched.csv"), index=False)

    print("\n=== Table 2: Scope-Harmonized Medical Criterion Validation (Quasi-NB2 df=n-k-1 + Exact Permutation) ===")
    print(val_df.to_string(index=False))
    print("\n=== Table 2B: Medical Sensitivity (City FE, Within-Chicago, Excl. Chicago 2007, LOCO) ===")
    print(sens_df[sens_df["predictor"].isin(["Dynamic Mean WBGT (°C)", "Static Start WBGT (°C)", "LRPD25 (%)"])].to_string(index=False))


def main():
    editions = pd.read_parquet(os.path.join(PROC_DIR, "editions_catalog.parquet"))
    era5 = pd.read_parquet(os.path.join(WEATH_DIR, "era5_hourly_all_editions.parquet"))
    df = pd.read_parquet(os.path.join(PROC_DIR, "marathon_splits_clean.parquet"))

    df = compute_dynamic_exposures(df, editions, era5)
    df = compute_outcomes(df, editions)

    # Keep compact columns including pre-midpoint splits, course_id, timing & COVID flags for Step 04-05
    keep_cols = [
        "edition_id", "city", "course_id", "year", "climate_zone", "sex", "age_clean", "age_band", "age_source",
        "is_elite", "is_slow_gt9h", "is_gt_7h", "is_halted_edition", "is_gun_timed", "is_timing_unassessable",
        "is_possible_small_delay_mixed", "is_covid_rescheduled", "is_covid_restricted",
        "coverage_pct", "official_finishers", "has_within_city_cool_ref",
        "half_proj_priority", "runner_hash", "is_unique_1person_name", "runner_n_editions",
        "t_10km", "t_15km", "t_20km", "t_half_proj", "t_30km", "t_finish",
        "pace_1st_min_km", "finish_min", "ability_tier",
        "wave_idx", "wave_span_min", "runner_start_hr", "elev_gain_m", "course_lat", "course_lon",
        "wbgt_start_c", "wbgt_runner_start_c", "temp_start_c", "temp_day_max_c", "wbgt_day_max_c",
        "wbgt_prerace_4h_mean", "wbgt_prerace_4h_peak",
        "wbgt_dyn_mean_c", "wbgt_dyn_peak_c", "wbgt_dyn_2ndh_c",
        "wbgt_dyn_mean_knmi_c", "wbgt_dyn_peak_knmi_c",
        "wbgt_dyn_mean_air_c", "wbgt_dyn_peak_air_c",
        "wbgt_nowave_c", "wbgt_nowave_peak_c",
        "wbgt_obs_traj_mean_c", "wbgt_obs_traj_peak_c",
        "wbgt_delta_c", "wbgt_runner_delta_c",
        "heat_load_gt18", "heat_load_gt21", "heat_load_gt25",
        "temp_dyn_mean_c", "rad_dyn_mean_wm2", "rh_dyn_mean_pct", "wind_dyn_mean", "dew_dyn_mean_c", "ea_dyn_mean_kpa", "rain_frac_course",
        "fade_ratio", "last12_ratio", "last12_ratio_interp",
        "expected_fade_cool", "excess_fade_pct", "expected_fade_cool_city", "excess_fade_city_pct",
        "within_runner_fade_pct", "within_runner_time_pct",
        "collapse_20pct", "collapse_25pct", "collapse_35pct", "collapse_25pct_interp",
        "flag_start", "flag_runner_start", "flag_dyn_mean", "flag_dyn_peak",
    ]
    df = df[keep_cols].copy()
    gc.collect()

    out_runner = os.path.join(PROC_DIR, "runner_exposure_outcomes.parquet")
    df.to_parquet(out_runner, index=False)
    print(f"\nSaved runner_exposure_outcomes.parquet: {len(df):,} rows, {os.path.getsize(out_runner)/1e6:.1f} MB")

    # Edition-level summary (recreational finishers)
    rec = df[~df["is_elite"]]
    ed_sum = rec.groupby("edition_id").agg(
        n_recreational=("finish_min", "count"),
        wbgt_start_c=("wbgt_start_c", "first"),
        temp_start_c=("temp_start_c", "first"),
        temp_day_max_c=("temp_day_max_c", "first"),
        wbgt_day_max_c=("wbgt_day_max_c", "first"),
        wbgt_prerace_4h_mean=("wbgt_prerace_4h_mean", "first"),
        wbgt_prerace_4h_peak=("wbgt_prerace_4h_peak", "first"),
        wbgt_dyn_mean_c=("wbgt_dyn_mean_c", "mean"),
        wbgt_dyn_peak_c=("wbgt_dyn_peak_c", "mean"),
        wbgt_dyn_mean_knmi_c=("wbgt_dyn_mean_knmi_c", "mean"),
        wbgt_dyn_peak_knmi_c=("wbgt_dyn_peak_knmi_c", "mean"),
        wbgt_dyn_mean_air_c=("wbgt_dyn_mean_air_c", "mean"),
        wbgt_dyn_peak_air_c=("wbgt_dyn_peak_air_c", "mean"),
        wbgt_dyn_peak_p90=("wbgt_dyn_peak_c", lambda s: float(np.percentile(s, 90))),
        wbgt_delta_c=("wbgt_delta_c", "mean"),
        temp_dyn_mean_c=("temp_dyn_mean_c", "mean"),
        rad_dyn_mean_wm2=("rad_dyn_mean_wm2", "mean"),
        rh_dyn_mean_pct=("rh_dyn_mean_pct", "mean"),
        ea_dyn_mean_kpa=("ea_dyn_mean_kpa", "mean"),
        wind_dyn_mean=("wind_dyn_mean", "mean"),
        rain_frac_course=("rain_frac_course", "mean"),
        mean_fade_ratio=("fade_ratio", "mean"),
        mean_excess_fade_pct=("excess_fade_pct", "mean"),
        mean_excess_fade_city_pct=("excess_fade_city_pct", "mean"),
        p90_excess_fade_pct=("excess_fade_pct", lambda s: float(np.percentile(s, 90))),
        collapse_20_rate_pct=("collapse_20pct", lambda s: float(s.mean() * 100.0)),
        collapse_25_rate_pct=("collapse_25pct", lambda s: float(s.mean() * 100.0)),
        collapse_35_rate_pct=("collapse_35pct", lambda s: float(s.mean() * 100.0)),
        median_finish_min=("finish_min", "median"),
        median_pace_1st=("pace_1st_min_km", "median"),
    ).reset_index()

    ed_sum = editions.merge(ed_sum, on="edition_id", how="inner")
    ed_sum["flag_start"] = assign_acsm_flag(ed_sum["wbgt_start_c"].to_numpy())
    ed_sum["flag_dyn_peak"] = assign_acsm_flag(ed_sum["wbgt_dyn_peak_c"].to_numpy())

    # Strict DNF rate ONLY for editions with verified >=15 strict DNFs (>=1 intermediate split & no finish)
    ed_sum["dnf_rate_pct"] = np.where(
        ed_sum["n_strict_dnf"] >= 15,
        100.0 * ed_sum["n_strict_dnf"] / (ed_sum["n_clean_finishers"] + ed_sum["n_strict_dnf"]),
        np.nan
    )
    ed_sum.to_parquet(os.path.join(PROC_DIR, "edition_summary.parquet"), index=False)

    # Compute uniform t10-anchored LRPD25 for anchor-harmonized Table 1 comparability
    has_t10_r = rec["t_10km"].notna() & (rec["t_10km"] >= 1500.0) & (rec["t_10km"] < rec["t_30km"])
    p_l_r = (rec["t_finish"].to_numpy(dtype=np.float64) - rec["t_30km"].to_numpy(dtype=np.float64)) / 12.195
    p_10_r = rec["t_10km"].to_numpy(dtype=np.float64) / 10.0
    lrpd25_t10_arr = np.where(has_t10_r, (p_l_r / np.maximum(p_10_r, 120.0) > 1.25).astype(np.float64), np.nan)
    rec_t1 = rec[["climate_zone", "finish_min", "sex", "age_clean", "half_proj_priority",
                  "wbgt_start_c", "wbgt_dyn_mean_c", "wbgt_dyn_peak_c", "wbgt_delta_c",
                  "has_within_city_cool_ref", "excess_fade_city_pct", "excess_fade_pct", "collapse_25pct"]].copy()
    rec_t1["lrpd25_t10"] = lrpd25_t10_arr

    # Table 1: Cohort characteristics by climate stratum (n_city_ref + suppress <100 + uniform t10 LRPD25!)
    t1 = rec_t1.groupby("climate_zone", observed=True).agg(
        n_runners=("finish_min", "count"),
        pct_female_all=("sex", lambda s: round(float((s == "F").mean() * 100.0), 1)),
        pct_female_known=("sex", lambda s: round(float((s == "F").sum() / max((s != "U").sum(), 1) * 100.0), 1)),
        pct_sex_unknown=("sex", lambda s: round(float((s == "U").mean() * 100.0), 1)),
        mean_age=("age_clean", lambda s: round(float(s.mean()), 1) if s.notna().any() else np.nan),
        pct_age_missing=("age_clean", lambda s: round(float(s.isna().mean() * 100.0), 1)),
        pct_p1_t20=("half_proj_priority", lambda s: round(float((s == 1).mean() * 100.0), 1)),
        median_finish_min=("finish_min", lambda s: round(float(s.median()), 1)),
        mean_start_wbgt=("wbgt_start_c", lambda s: round(float(s.mean()), 2)),
        mean_dyn_wbgt=("wbgt_dyn_mean_c", lambda s: round(float(s.mean()), 2)),
        mean_peak_wbgt=("wbgt_dyn_peak_c", lambda s: round(float(s.mean()), 2)),
        mean_delta_wbgt=("wbgt_delta_c", lambda s: round(float(s.mean()), 2)),
        n_city_ref=("excess_fade_city_pct", lambda s: int(s.notna().sum())),
        pct_with_city_cool_ref=("has_within_city_cool_ref", lambda s: round(float(s.mean() * 100.0), 1)),
        mean_excess_fade_city_pct=("excess_fade_city_pct", lambda s: round(float(s.mean()), 2) if int(s.notna().sum()) >= 100 else np.nan),
        mean_excess_fade_pct=("excess_fade_pct", lambda s: round(float(s.mean()), 2)),
        lrpd25_pct=("collapse_25pct", lambda s: round(float(s.mean() * 100.0), 2)),
        lrpd25_uniform_t10_pct=("lrpd25_t10", lambda s: round(float(s.mean() * 100.0), 2) if int(s.notna().sum()) >= 100 else np.nan),
    ).reset_index()
    del rec_t1
    ed_cnts = ed_sum.groupby("climate_zone").agg(
        n_cities=("city", "nunique"),
        n_editions=("edition_id", "count"),
    ).reset_index()
    t1 = ed_cnts.merge(t1, on="climate_zone")
    t1.to_csv(os.path.join(TAB_DIR, "table1_cohort_by_climate.csv"), index=False)

    # Table 1B broken down by climate_zone x half_proj_priority WITH n_city_ref, pct_with_city_cool_ref,
    #           AND strict suppression (NaN whenever n_city_ref < 100 — eliminates Tropical P2/P3 single-digit Dubai artifact!)
    prio_lbl = {1: "P1 (t20)", 2: "P2 (t15)", 3: "P3 (t10)"}
    rec_p = rec[["climate_zone", "half_proj_priority", "wbgt_dyn_mean_c", "has_within_city_cool_ref",
                 "excess_fade_pct", "excess_fade_city_pct", "collapse_25pct"]].copy()
    rec_p["anchor_priority"] = rec_p["half_proj_priority"].map(prio_lbl)
    t1b = rec_p.groupby(["climate_zone", "anchor_priority"], observed=True).agg(
        n_runners=("collapse_25pct", "count"),
        n_city_ref=("excess_fade_city_pct", lambda s: int(s.notna().sum())),
        pct_with_city_cool_ref=("has_within_city_cool_ref", lambda s: round(float(s.mean() * 100.0), 1)),
        mean_dyn_wbgt=("wbgt_dyn_mean_c", lambda s: round(float(s.mean()), 2)),
        mean_excess_fade_pct=("excess_fade_pct", lambda s: round(float(s.mean()), 2)),
        mean_excess_fade_city_pct=("excess_fade_city_pct", lambda s: round(float(s.mean()), 2) if int(s.notna().sum()) >= 100 else np.nan),
        lrpd25_pct=("collapse_25pct", lambda s: round(float(s.mean() * 100.0), 2)),
    ).reset_index()
    t1b.to_csv(os.path.join(TAB_DIR, "table1b_cohort_by_climate_and_anchor.csv"), index=False)
    del rec_p

    # Table 0E Half-Anchor Bias Audit on P1 runners having ALL three splits (t10, t15, t20)!
    p1_all3 = rec[
        (rec["half_proj_priority"] == 1) &
        rec["t_10km"].notna() & (rec["t_10km"] >= 1500.0) & (rec["t_10km"] < rec["t_30km"]) &
        rec["t_15km"].notna() & (rec["t_15km"] >= 2200.0) & (rec["t_15km"] < rec["t_30km"])
    ][["t_10km", "t_15km", "t_20km", "t_30km", "t_finish", "wbgt_dyn_mean_c", "sex", "ability_tier"]].copy()
    p_last = (p1_all3["t_finish"].to_numpy(dtype=np.float64) - p1_all3["t_30km"].to_numpy(dtype=np.float64)) / 12.195
    p1_p = p1_all3["t_20km"].to_numpy(dtype=np.float64) / 20.0
    p2_p = p1_all3["t_15km"].to_numpy(dtype=np.float64) / 15.0
    p3_p = p1_all3["t_10km"].to_numpy(dtype=np.float64) / 10.0
    p1_all3["y_p1"] = (p_last / np.maximum(p1_p, 120.0) > 1.25).astype(np.int8)
    p1_all3["y_p2"] = (p_last / np.maximum(p2_p, 120.0) > 1.25).astype(np.int8)
    p1_all3["y_p3"] = (p_last / np.maximum(p3_p, 120.0) > 1.25).astype(np.int8)
    p1_all3["t20_over_2t10"] = p1_all3["t_20km"].to_numpy(dtype=np.float64) / (2.0 * p1_all3["t_10km"].to_numpy(dtype=np.float64))
    w_arr_p1 = p1_all3["wbgt_dyn_mean_c"].to_numpy()
    p1_all3["wbgt_band"] = np.where(w_arr_p1 < 12.0, "Cool (<12°C)", np.where(w_arr_p1 < 18.0, "Mild (12–18°C)", "Warm (≥18°C)"))

    ab_rows = []
    def _add_ab(grp_lbl, sub_g):
        if len(sub_g) < 100:
            return
        r1 = float(sub_g["y_p1"].mean() * 100.0)
        r2 = float(sub_g["y_p2"].mean() * 100.0)
        r3 = float(sub_g["y_p3"].mean() * 100.0)
        ab_rows.append({
            "stratum": grp_lbl, "n_p1_runners_all3": int(len(sub_g)),
            "lrpd25_p1_t20_pct": round(r1, 2), "lrpd25_p2_t15_pct": round(r2, 2), "lrpd25_p3_t10_pct": round(r3, 2),
            "bias_p2_minus_p1_pp": round(r2 - r1, 2), "bias_p3_minus_p1_pp": round(r3 - r1, 2),
            "mean_t20_over_2t10": round(float(sub_g["t20_over_2t10"].mean()), 4),
        })
    _add_ab("Overall (All P1 Runners with t10+t15+t20)", p1_all3)
    for wb in ["Cool (<12°C)", "Mild (12–18°C)", "Warm (≥18°C)"]:
        _add_ab(f"WBGT: {wb}", p1_all3[p1_all3["wbgt_band"] == wb])
    for sx in ["M", "F"]:
        for wb in ["Cool (<12°C)", "Warm (≥18°C)"]:
            _add_ab(f"Sex={sx} | {wb}", p1_all3[(p1_all3["sex"] == sx) & (p1_all3["wbgt_band"] == wb)])
    for at in p1_all3["ability_tier"].cat.categories:
        for wb in ["Cool (<12°C)", "Warm (≥18°C)"]:
            _add_ab(f"{at} | {wb}", p1_all3[(p1_all3["ability_tier"] == at) & (p1_all3["wbgt_band"] == wb)])
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(os.path.join(TAB_DIR, "table0e_anchor_bias_audit.csv"), index=False)
    print("\n=== Table 0E: Half-Anchor Bias Audit (P1 t20 vs P2 t15 vs P3 t10 on Same Runners) ===")
    print(ab_df.head(8).to_string(index=False))
    del p1_all3

    print("\n=== Table 1: Global Cohort by Climate Stratum (v3, Recreational) ===")
    print(t1.to_string(index=False))
    print(f"Overall runner-weighted mean: Start WBGT={rec['wbgt_start_c'].mean():.2f}, "
          f"Dyn Mean={rec['wbgt_dyn_mean_c'].mean():.2f}, Dyn Peak={rec['wbgt_dyn_peak_c'].mean():.2f}, "
          f"Delta(Peak-Start)={rec['wbgt_delta_c'].mean():+.2f} C | "
          f"Edition-weighted Delta={ed_sum['wbgt_delta_c'].mean():+.2f} C | "
          f"Overall F={100*(rec['sex']=='F').mean():.2f}% of all ({100*(rec['sex']=='F').sum()/max((rec['sex']!='U').sum(),1):.2f}% of known sex)")

    # Strict DNF validation table (Cologne, Madrid, Valencia — verified >=1 split, zero DNS contamination!)
    dnf_sub = ed_sum.dropna(subset=["dnf_rate_pct"]).copy()
    dnf_rows = []
    if len(dnf_sub) >= 4:
        for lbl, xcol in [
            ("Dynamic Mean WBGT (°C)", "wbgt_dyn_mean_c"),
            ("Static Start WBGT (°C)", "wbgt_start_c"),
            ("LRPD25 (%)", "collapse_25_rate_pct"),
        ]:
            rho_d, p_d, _ = exact_spearman_perm_p(dnf_sub[xcol].to_numpy(), dnf_sub["dnf_rate_pct"].to_numpy())
            dnf_rows.append({
                "scope": f"Pooled strict-DNF editions (n={len(dnf_sub)}, cities={sorted(dnf_sub['city'].unique().tolist())})",
                "predictor": lbl, "n_editions": len(dnf_sub),
                "spearman_rho": round(rho_d, 3), "exact_perm_p": round(p_d, 4),
            })
        for c_name, cg in dnf_sub.groupby("city"):
            if len(cg) >= 4:
                rho_c, p_c, _ = exact_spearman_perm_p(cg["wbgt_dyn_mean_c"].to_numpy(), cg["dnf_rate_pct"].to_numpy())
                dnf_rows.append({
                    "scope": f"Within-city {c_name}",
                    "predictor": "Dynamic Mean WBGT (°C)", "n_editions": len(cg),
                    "spearman_rho": round(rho_c, 3), "exact_perm_p": round(p_c, 4),
                })
    pd.DataFrame(dnf_rows).to_csv(os.path.join(TAB_DIR, "table2c_strict_dnf_validation.csv"), index=False)
    if dnf_rows:
        print("\n=== Table 2C: Strict DNF Validation (Verified >=1 Split Only, Zero DNS) ===")
        print(pd.DataFrame(dnf_rows).to_string(index=False))

    run_medical_criterion_validation(ed_sum)
    print("\nStep 03 (v2) completed successfully.")


if __name__ == "__main__":
    main()
