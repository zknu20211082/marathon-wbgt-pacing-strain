"""
Open-Source Marathon Heat-Stress Dynamic WBGT & Population-Level Risk Planning Calculator
for Race Organisers, Medical Directors, and Endurance Operations Teams.

Key Biophysical, Clinical & Statistical Features:
  - POPULATION-LEVEL PLANNING SCOPE: Predicts cohort/edition-level LRPD25 and city-adjusted excess
    slowdown (Internal Ed-R2 ~ 0.74 / External LCO Ed-R2 ~ 0.43), paired with empirical runner-level
    P10-P90 slowdown dispersion bands from `model_metadata.json` (external individual R2 = 0.0277,
    internal individual R2 = 0.0486, pace-by-sex stratified external AUC = 0.6073).
    Never use group-average outputs to guarantee individual runner safety or reduce medical readiness.
  - FORMAT SAFEGUARD: Advises against ad hoc, unpaced distance shortening (e.g. 42.2 km to 21.1 km),
    because higher exercise intensity can elevate metabolic heat production and offset the reduction
    in exposure duration (IOC 2023 consensus recommendations for sport events in the heat).
  - BIOPHYSICAL MODELING:
      1) Haurwitz clear-sky atmospheric solar attenuation: cosz * exp(-0.057 / max(cosz, 0.05))
      2) `--wind10m` (alias `--wind`) anchored strictly to `start_hour` via w_rat / w_rat(start)
      3) Thermodynamic dew-point clamp `Td_h = min(Td_const, T_h)` and vapour pressure `e_a` (kPa)
      4) Explicit calm-wind radiative alert whenever course-window `u2 < 0.50 m/s`
      5) Exact start-hour T anchor, auto-filled ERA5 pressure (e.g. Mexico City ~789 hPa), zero
         silent fallback to Boston, and masked `pred_excess_fade_pct` for cities lacking <12 C ref.
  - PRE-GUN OPERATIONAL & CLINICAL BRIEF (T-72h to T-0):
      * Advance T-72h advisories + deferral/refund contingencies to discourage unmonitored shadow runs
      * External northern-latitude (>40 deg) start-WBGT reference (20.5 C / 69 F; Roberts 2010 Twin
        Cities benchmark — NOT a 32-city fitted breakpoint)
      * Independent clinical heat preparedness under established medical protocols (rectal thermometry,
        immediate on-site cooling via cold-water immersion tubs and/or rotating ice-water towels)
      * Decoupled "pour to cool, drink to thirst" guidance (external skin wetting vs thirst-guided
        hydration to mitigate exercise-associated hyponatraemia in >4 h runners)
      * Baseline emergency readiness: maintain cooling, thermometry, wet-cold readiness, and AED
        coverage regardless of predicted LRPD25.

Example CLI usage:
  python src/risk_calculator.py --city "Berlin" --date 2026-09-20 --start 09:15 --temp-start 16 --temp-peak 24 --rh 70 --wind10m 2.5 --rad-peak 680
"""

import os
import sys
import json
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
wbgt_mod = import_module("02_wbgt_physics")
calc_liljegren_wbgt = wbgt_mod.calc_liljegren_wbgt
solar_cos_zenith_daylight_avg = wbgt_mod.solar_cos_zenith_daylight_avg

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD_DIR  = os.path.join(BASE_DIR, "data", "processed", "models")

RECREATIONAL_TIERS = [
    (
        14.0,
        "Tier 1 (<14°C)",
        "Tier 1 (<14C)",
        "Maintain full baseline cooling, rectal thermometry, wet-cold readiness & AED coverage (low LRPD25 never reduces safety floor)",
    ),
    (
        18.0,
        "Tier 2 (14 to <18°C)",
        "Tier 2 (14-18C)",
        "Issue T-72h heat advisory; review slower/unacclimatised wave exposure; pre-stage ice-water towels & CWI readiness; review e_a/Td",
    ),
    (
        21.0,
        "Tier 3 (18 to <21°C)*",
        "Tier 3 (18-21C)",
        "Elevated-strain range (18 to <24°C under stationary WBGT): compare Combined (-60m + 50% Fast-First, maximising total avoided events) with Combined (-60m + 50% Slow-First, narrowing the Slow-Fast exposure gap); expand external dousing & cooling stations",
    ),
    (
        24.0,
        "Tier 4 (21 to <24°C)*",
        "Tier 4 (21-24C)",
        "Elevated-strain range (18 to <24°C under stationary WBGT): evaluate -90 min advance or Daylight-Safe / 06:00 cap (weighing pre-dawn transit and exposure equity); scale CWI/ice-towel & EMS surge staffing; review calm-wind & e_a alerts",
    ),
    (
        99.0,
        "Tier 5 (≥24°C, Exploratory)",
        "Tier 5 (>=24C)",
        "Exploratory sparse tier (≥24°C, G_ident=4 all / 3 excl.-halted cities): evaluate Daylight-Safe / 06:00 cap, reschedule/postpone with deferral/refund options, or non-competitive format (avoid ad hoc, unpaced distance shortening, which can increase exercise intensity [IOC 2023 consensus])",
    ),
]


def classify_recreational_flag(wbgt_dyn_mean: float):
    for thr, label, key_meta, action in RECREATIONAL_TIERS:
        if wbgt_dyn_mean < thr:
            return label, key_meta, action
    return RECREATIONAL_TIERS[-1][1], RECREATIONAL_TIERS[-1][2], RECREATIONAL_TIERS[-1][3]


def _esat_hpa(temp_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapor pressure (hPa)."""
    return 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))


def _c_to_f(tc: float) -> float:
    return tc * 9.0 / 5.0 + 32.0


def compute_civil_dawn_local_hour(lat_deg: float, lon_deg: float, doy: int, utc_offset_h: float) -> float:
    """Analytical local clock hour of morning civil twilight (solar elevation = -6 deg, Spencer 1971)."""
    g = 2.0 * np.pi * (doy - 1.0) / 365.0
    decl = (
        0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
        - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
        - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    )
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
        - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g)
    )
    lat_r = np.deg2rad(lat_deg)
    cos_ha = (np.sin(np.deg2rad(-6.0)) - np.sin(lat_r) * np.sin(decl)) / max(np.cos(lat_r) * np.cos(decl), 1e-6)
    if cos_ha <= -1.0:
        return 0.0
    if cos_ha >= 1.0:
        return 12.0
    ha_h = np.rad2deg(np.arccos(cos_ha)) / 15.0
    solar_noon_h = 12.0 - lon_deg / 15.0 + utc_offset_h - eqtime / 60.0
    return float(np.clip(solar_noon_h - ha_h, 0.0, 12.0))


def map_solar_profile_to_clock_arr(arr_24: np.ndarray, lon_deg: float, utc_offset_h: float) -> np.ndarray:
    """Map a 24h local-solar-time profile onto local civil clock hours (0..23), DST-invariant!"""
    hrs = np.arange(24, dtype=np.float64)
    sol_h = (hrs - utc_offset_h + lon_deg / 15.0) % 24.0
    x_ext = np.concatenate([hrs - 24.0, hrs, hrs + 24.0])
    y_ext = np.concatenate([arr_24, arr_24, arr_24])
    return np.interp(sol_h, x_ext, y_ext)


def build_diurnal_profile(
    lat: float, lon: float, race_date: str, start_hour: float,
    temp_start: float, temp_peak: float, rh_start: float, wind10m: float, rad_peak: float,
    utc_offset_h: float, pressure_hpa: float = 1013.25,
    temp_min: float = None, t_norm_24: np.ndarray = None, wind_ratio_24: np.ndarray = None,
) -> tuple:
    """
    Construct physically consistent 24h meteorological curve and return (hourly_df, extra_warnings).
    Biophysical details:
      - Exact start-hour T anchor
      - Thermodynamically clamped dew point `td_h = min(td_const, temp_h)` & ambient vapor pressure `ea_kpa`
      - Haurwitz clear-sky atmospheric solar attenuation: `cosz * exp(-0.057 / max(cosz, 0.05))`
      - `--wind10m` anchored strictly to `start_hour` via `w_rat / w_rat(start_hour)`
    """
    extra_warns = []
    hrs = np.arange(24, dtype=np.float64)
    if t_norm_24 is not None and len(t_norm_24) == 24:
        t_shape = np.asarray(t_norm_24, dtype=np.float64)
    else:
        s = 0.5 * (1.0 - np.cos(np.pi * (hrs - 5.0) / 9.5))
        s = np.where(hrs < 5.0, 0.12 * (5.0 - hrs) / 5.0, s)
        s = np.where(hrs > 14.5, 1.0 - 0.55 * (hrs - 14.5) / 9.5, s)
        t_shape = np.clip(s, 0.0, 1.0)
    t_shape = (t_shape - t_shape.min()) / max(float(t_shape.max() - t_shape.min()), 1e-6)

    s_at_start = float(np.interp(start_hour, hrs, t_shape))
    if temp_min is not None:
        t_min_use = float(temp_min)
        temp_h = t_min_use + t_shape * max(temp_peak - t_min_use, 0.5)
    else:
        raw_span = (temp_peak - temp_start) / max(1.0 - s_at_start, 0.30)
        max_span = max(14.0, 2.0 * abs(temp_peak - temp_start))
        span_use = float(np.clip(raw_span, max(abs(temp_peak - temp_start), 2.0), max_span))
        t_min_use = temp_peak - span_use
        temp_h = t_min_use + t_shape * span_use

    t_curr_start = float(np.interp(start_hour, hrs, temp_h))
    err = temp_start - t_curr_start
    if abs(err) > 1e-4:
        g_w = np.exp(-0.5 * ((hrs - start_hour) / 2.0) ** 2)
        g_at_s = float(np.interp(start_hour, hrs, g_w))
        temp_h = temp_h + err * (g_w / max(g_at_s, 1e-6))

    t_check = float(np.interp(start_hour, hrs, temp_h))
    assert abs(t_check - temp_start) < 0.05, f"Start temperature anchor failed: T({start_hour})={t_check:.2f} vs {temp_start:.2f}"
    t_max_act = float(temp_h.max())
    if abs(t_max_act - temp_peak) > 0.2:
        extra_warns.append(
            f"Gaussian start-temp anchoring shifted realized T_max to {t_max_act:.1f}°C (requested --temp-peak={temp_peak:.1f}°C)"
        )

    # Thermodynamically conserved dew point with exact physical saturation clamp Td <= Ta & aligned RH/e_a
    ea_start_hpa = float(_esat_hpa(np.array([temp_start]))[0]) * (np.clip(rh_start, 10.0, 99.0) / 100.0)
    td_const = float((243.5 * np.log(ea_start_hpa / 6.112)) / (17.67 - np.log(ea_start_hpa / 6.112)))
    td_h = np.minimum(td_const, temp_h)
    ea_raw_hpa = _esat_hpa(td_h)
    rh_h = np.clip(100.0 * ea_raw_hpa / _esat_hpa(temp_h), 10.0, 99.0)
    ea_h_kpa = (_esat_hpa(temp_h) * (rh_h / 100.0)) / 10.0

    # Haurwitz (1945) clear-sky atmospheric solar attenuation (k=0.057, cosz<0 clipped strictly to 0)
    local_dt = pd.date_range(f"{race_date} 00:00", periods=24, freq="h")
    utc_dt = pd.DatetimeIndex(local_dt - pd.to_timedelta(utc_offset_h, unit="h"))
    cosz = solar_cos_zenith_daylight_avg(np.full(24, lat), np.full(24, lon), utc_dt)
    haur = np.where(cosz > 0.0, cosz * np.exp(-0.057 / np.maximum(cosz, 0.05)), 0.0)
    haur_max = max(float(haur.max()), 0.05)
    rad_h = np.where(cosz > 0.0, rad_peak * (haur / haur_max), 0.0)

    # Anchor 10m wind strictly to `start_hour` with bounded scaling ratio [0.4, 2.5]
    if wind_ratio_24 is not None and len(wind_ratio_24) == 24:
        wr_arr = np.asarray(wind_ratio_24, dtype=np.float64)
        wr_at_start = max(float(np.interp(start_hour, hrs, wr_arr)), 0.25)
        scale_w = np.clip(wr_arr / wr_at_start, 0.4, 2.5)
        u10_h = np.maximum(wind10m * scale_w, 0.3)
    else:
        u10_h = np.full(24, max(wind10m, 0.3))
    p_h = np.full(24, pressure_hpa)

    w = calc_liljegren_wbgt(temp_h, rh_h, u10_h, rad_h, p_h, cosz)
    df_h = pd.DataFrame({
        "local_hour": hrs,
        "temp_c": temp_h,
        "dew_point_c": td_h,
        "ea_kpa": ea_h_kpa,
        "rh_pct": rh_h,
        "rad_wm2": rad_h,
        "wind10m_mps": u10_h,
        "wind2m": w["wind2m_mps"],
        "wbgt_c": w["wbgt_c"],
    })
    return df_h, extra_warns


def assess_race_risk(
    hourly_df: pd.DataFrame,
    start_hour: float = 9.0,
    wave_span_min: float = 45.0,
    elev_gain_m: float = 80.0,
    climate_zone_id: int = 5,
    sex_female: int = 0,
    age_clean: float = 40.0,
    age_missing: int = 0,
    civil_dawn_hr: float = 6.0,
    has_city_cool_ref: bool = True,
):
    """Evaluate cohort-level heat risk across 4 runner pace profiles & 8 operational scenarios using Monotone LightGBM."""
    meta_p = os.path.join(MOD_DIR, "model_metadata.json")
    col_model_p = os.path.join(MOD_DIR, "lgb_collapse_dynamic.txt")
    fad_model_p = os.path.join(MOD_DIR, "lgb_fade_dynamic.txt")
    for p in [meta_p, col_model_p, fad_model_p]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required trained model artifact missing: {p}. Run src/04_risk_modeling_thresholds.py first.")

    with open(meta_p, "r", encoding="utf-8") as fm:
        meta = json.load(fm)
    feat_names = meta["feature_names"]
    supp = meta["feature_support_p01_p99"]
    emp_disp = meta.get("empirical_dispersion_p10_p90", {})
    booster_col  = lgb.Booster(model_str=open(col_model_p, encoding="utf-8").read())
    booster_fade = lgb.Booster(model_str=open(fad_model_p, encoding="utf-8").read())

    hrs  = hourly_df["local_hour"].to_numpy(dtype=np.float64)
    wbgt = hourly_df["wbgt_c"].to_numpy(dtype=np.float64)

    # Separate display label (using exact manuscript pace-group boundaries: <4:45, 4:45 to <5:30, 5:30 to <6:15, >=6:15/km)
    # from internal `ab_key` ("Slow (>6:15/km)") matching the archived JSON dictionary key in `model_metadata.json`.
    profiles = [
        ("Fast (<4:45/km; 4:21/km, 3:04 proj)",          "Fast (<4:45/km)",      4.35, 0),
        ("Moderate (4:45 to <5:30/km; 5:09/km, 3:37)",   "Moderate (4:45–5:30)", 5.15, 1),
        ("Mid-Pack (5:30 to <6:15/km; 6:00/km, 4:13)",   "Mid-Pack (5:30–6:15)", 6.00, 2),
        ("Slow (≥6:15/km; 7:03/km, 4:57 proj)",          "Slow (>6:15/km)",      7.05, 3),
    ]
    n_steps = 60
    mid_fracs = (np.arange(n_steps, dtype=np.float64) + 0.5) / float(n_steps)
    floor_h = min(start_hour, 5.0)
    cap_06_h = min(start_hour, 6.0)
    cap_daylight_h = min(start_hour, max(6.0, civil_dawn_hr))

    scenarios = [
        ("Planned Start",                     start_hour,                     1.0, False),
        ("Earlier -30 min",                   max(floor_h, start_hour - 0.5), 1.0, False),
        ("Earlier -60 min",                   max(floor_h, start_hour - 1.0), 1.0, False),
        ("Earlier -90 min",                   max(floor_h, start_hour - 1.5), 1.0, False),
        ("06:00 Start Cap",                   cap_06_h,                       1.0, False),
        ("Daylight-Safe Cap (Dawn)",          cap_daylight_h,                 1.0, False),
        ("Combined (-60m + 50% Fast-First)",  max(floor_h, start_hour - 1.0), 0.5, False),
        ("Combined (-60m + 50% Slow-First)",  max(floor_h, start_hour - 1.0), 0.5, True),
    ]

    rows = []
    oos_warnings = set()
    for shift_lbl, st0, w_comp, slow_first in scenarios:
        w_st = float(np.interp(st0, hrs, wbgt))
        dawn_status = "PRE-DAWN" if (st0 < civil_dawn_hr - 1e-6) else "Daylight"
        for p_lbl, ab_key, pace1, w_idx in profiles:
            dur_h = (pace1 * 42.195) / 60.0
            wq_use = (3 - w_idx) if slow_first else w_idx
            r_st = st0 + (wq_use / 3.0) * (wave_span_min * w_comp / 60.0)
            eval_t = np.clip(r_st + dur_h * mid_fracs, 0.0, 23.0)
            dt_step = dur_h / float(n_steps)
            ws = np.interp(eval_t, hrs, wbgt)

            wm = float(ws.mean())
            wp = float(ws.max())
            hl18 = float(np.maximum(ws - 18.0, 0.0).sum() * dt_step)
            hl21 = float(np.maximum(ws - 21.0, 0.0).sum() * dt_step)

            feat_dict = {
                "pace_1st_min_km": pace1, "sex_female": int(sex_female),
                "age_clean": float(age_clean), "age_missing": int(age_missing),
                "elev_gain_m": float(elev_gain_m), "climate_zone_id": int(climate_zone_id),
                "wbgt_dyn_mean_c": wm, "wbgt_dyn_peak_c": wp,
                "heat_load_gt18": hl18, "heat_load_gt21": hl21,
            }
            for col_k, (lo_s, hi_s) in supp.items():
                if col_k in feat_dict and (feat_dict[col_k] < lo_s or feat_dict[col_k] > hi_s):
                    oos_warnings.add(f"{col_k} outside training [P01={lo_s}, P99={hi_s}]")

            X = pd.DataFrame([feat_dict])[feat_names]
            p_col = float(booster_col.predict(X, validate_features=True)[0] * 100.0)
            p_fad = float(booster_fade.predict(X, validate_features=True)[0]) if has_city_cool_ref else np.nan
            flag, tier_meta_k, _ = classify_recreational_flag(wm)
            d_rec = emp_disp.get(f"{tier_meta_k} | {ab_key}")
            if d_rec is not None:
                p10_p90_str = f"{d_rec['last12_drop_p10']:+.1f}% to {d_rec['last12_drop_p90']:+.1f}%"
            else:
                p10_p90_str = "N/A"
            rows.append({
                "scenario": shift_lbl, "eff_start_hr": round(st0, 2), "lighting": dawn_status,
                "runner_profile": p_lbl, "start_wbgt_c": round(w_st, 1),
                "dyn_mean_wbgt_c": round(wm, 1), "_dyn_mean_raw": wm,
                "dyn_peak_wbgt_c": round(wp, 1),
                "deg_hrs_gt21": round(hl21, 2), "pred_lrpd25_pct": round(p_col, 1),
                "pred_excess_fade_pct": round(p_fad, 1) if np.isfinite(p_fad) else np.nan,
                "emp_slowdown_p10_p90": p10_p90_str,
                "recommended_tier": flag,
            })
    return pd.DataFrame(rows), sorted(oos_warnings)


def main():
    meta_p = os.path.join(MOD_DIR, "model_metadata.json")
    if not os.path.exists(meta_p):
        raise FileNotFoundError(f"Missing {meta_p}. Run src/04_risk_modeling_thresholds.py first.")
    with open(meta_p, "r", encoding="utf-8") as fm:
        meta = json.load(fm)
    cz_cats = meta["climate_zone_categories"]
    known_cities = set(meta.get("city_to_lat", {}).keys())

    ap = argparse.ArgumentParser(
        description="Marathon Dynamic WBGT & Population-Level Heat-Stress Planning Calculator (v5.3)"
    )
    ap.add_argument("--city", default=None, help="Catalog venue name (32 studied cities) or omit for custom coordinates")
    ap.add_argument("--lat", type=float, default=None)
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--date", default="2026-04-20")
    ap.add_argument("--start", default="10:00")
    ap.add_argument("--tz", default=None, help="IANA timezone (e.g. Europe/Paris); required for custom venues unless --utc-offset given")
    ap.add_argument("--utc-offset", type=float, default=None)
    ap.add_argument("--temp-start", type=float, default=15.0)
    ap.add_argument("--temp-peak", type=float, default=25.0)
    ap.add_argument("--temp-min", type=float, default=None, help="Optional overnight minimum air temp (°C)")
    ap.add_argument("--rh", "--rh-start", dest="rh_start", type=float, default=65.0, help="Start-hour relative humidity (%%)")
    ap.add_argument("--wind10m", "--wind", dest="wind10m", type=float, default=2.5, help="Start-hour 10m wind speed (m/s), anchored strictly to --start")
    ap.add_argument("--rad-peak", type=float, default=750.0)
    ap.add_argument("--pressure", type=float, default=None, help="Surface pressure (hPa); auto-filled from ERA5 for catalog cities")
    ap.add_argument("--wave-span", type=float, default=None, help="Wave start span (min); auto-filled for catalog cities if omitted (else 60 min)")
    ap.add_argument("--elev-gain", type=float, default=None)
    ap.add_argument("--climate-zone", default=None, choices=cz_cats)
    ap.add_argument("--sex", default="M", choices=["M", "F"])
    ap.add_argument("--age", type=float, default=40.0)
    args = ap.parse_args()

    warns = []
    in_catalog = (args.city is not None) and (args.city in known_cities)
    city_label = args.city if args.city is not None else "Custom Venue"
    if args.city is None and (args.lat is None or args.lon is None):
        raise ValueError("Provide either --city (one of the 32 catalog venues) OR explicit --lat, --lon, --tz/--utc-offset, --climate-zone, and --elev-gain.")

    # Strict parameter resolution — ZERO silent fallback to Boston!
    if in_catalog:
        lat = args.lat if args.lat is not None else float(meta["city_to_lat"][args.city])
        lon = args.lon if args.lon is not None else float(meta["city_to_lon"][args.city])
        tz_name = args.tz or meta.get("city_to_tz", {}).get(args.city)
        cz_name = args.climate_zone or meta["city_to_climate_zone"][args.city]
        elev    = args.elev_gain if args.elev_gain is not None else float(meta["city_to_elev_gain_m"][args.city])
        has_cool_ref = bool(meta.get("city_has_cool_ref", {}).get(args.city, True))
        if not has_cool_ref:
            warns.append(f"{args.city} has no <12°C within-city cool reference; pred_excess_fade_pct masked to NaN (trained on cool-ref cities only)")
        if args.pressure is not None:
            p_hpa = float(args.pressure)
        elif args.city in meta.get("city_to_pressure_hpa", {}):
            p_hpa = float(meta["city_to_pressure_hpa"][args.city])
        else:
            p_hpa = 1013.25
            warns.append("Using sea-level default pressure 1013.25 hPa")
    else:
        missing = []
        if args.lat is None: missing.append("--lat")
        if args.lon is None: missing.append("--lon")
        if args.tz is None and args.utc_offset is None: missing.append("--tz or --utc-offset")
        if args.climate_zone is None: missing.append("--climate-zone")
        if args.elev_gain is None: missing.append("--elev-gain")
        if missing:
            raise ValueError(
                f"Venue '{city_label}' is not in the 32-city catalog. "
                f"Explicit arguments required (zero silent defaults): {', '.join(missing)}"
            )
        lat, lon = float(args.lat), float(args.lon)
        tz_name = args.tz
        cz_name = args.climate_zone
        elev = float(args.elev_gain)
        has_cool_ref = False
        warns.append("Custom venue: no <12°C within-city cool reference in 32-city library; pred_excess_fade_pct masked to NaN")
        if args.pressure is not None:
            p_hpa = float(args.pressure)
        else:
            p_hpa = 1013.25
            warns.append("Custom venue: --pressure omitted, defaulting to sea-level 1013.25 hPa (pass --pressure for high altitude!)")
        warns.append("Custom venue: using canonical diurnal temperature/wind curve (not in 32-city ERA5 library)")

    dt_d = pd.to_datetime(args.date)
    if args.utc_offset is not None:
        utc_off = float(args.utc_offset)
    elif tz_name:
        utc_off = datetime(dt_d.year, dt_d.month, dt_d.day, 12, 0, tzinfo=ZoneInfo(tz_name)).utcoffset().total_seconds() / 3600.0
    else:
        raise ValueError("Timezone resolution failed: supply explicit --tz or --utc-offset.")

    cz_id = cz_cats.index(cz_name)
    tn_prof, wr_prof = None, None
    if in_catalog:
        sol_tn = meta.get("city_to_solar_t_norm", {}).get(args.city)
        sol_wr = meta.get("city_to_solar_wind_ratio", {}).get(args.city)
        assert sol_tn is not None and len(sol_tn) == 24, f"Missing solar diurnal profile for catalog city {args.city}!"
        tn_prof = map_solar_profile_to_clock_arr(np.asarray(sol_tn, dtype=np.float64), lon, utc_off)
        wr_prof = map_solar_profile_to_clock_arr(np.asarray(sol_wr, dtype=np.float64), lon, utc_off) if sol_wr is not None else None

    h, m = args.start.split(":")[:2]
    st_hr = float(h) + float(m) / 60.0
    dawn_hr = compute_civil_dawn_local_hour(lat, lon, int(dt_d.dayofyear), utc_off)

    hourly, prof_warns = build_diurnal_profile(
        lat, lon, args.date, st_hr,
        args.temp_start, args.temp_peak, args.rh_start, args.wind10m, args.rad_peak,
        utc_offset_h=utc_off, pressure_hpa=p_hpa,
        temp_min=args.temp_min, t_norm_24=tn_prof, wind_ratio_24=wr_prof,
    )
    warns.extend(prof_warns)

    if args.wave_span is not None:
        wave_span_use = float(args.wave_span)
    elif in_catalog:
        ws_map = meta.get("city_to_wave_span_min", {})
        assert args.city in ws_map, f"Missing city_to_wave_span_min for catalog city {args.city}!"
        wave_span_use = float(ws_map[args.city])
    else:
        wave_span_use = 60.0
        warns.append("Custom venue: --wave-span omitted, assuming default 60 min mass-wave span")
    out, oos_warns = assess_race_risk(
        hourly, start_hour=st_hr, wave_span_min=wave_span_use, elev_gain_m=elev,
        climate_zone_id=cz_id, sex_female=(1 if args.sex == "F" else 0), age_clean=args.age,
        civil_dawn_hr=dawn_hr, has_city_cool_ref=has_cool_ref,
    )

    # Extract anchored start-hour + planned & counterfactual course-window microclimate diagnostics
    hrs_h = hourly["local_hour"].to_numpy()
    ta_st  = float(np.interp(st_hr, hrs_h, hourly["temp_c"]))
    td_st  = float(np.interp(st_hr, hrs_h, hourly["dew_point_c"]))
    ea_st  = float(np.interp(st_hr, hrs_h, hourly["ea_kpa"]))
    rh_st  = float(np.interp(st_hr, hrs_h, hourly["rh_pct"]))
    u10_st = float(np.interp(st_hr, hrs_h, hourly["wind10m_mps"]))
    u2_st  = float(np.interp(st_hr, hrs_h, hourly["wind2m"]))
    w_st0  = float(np.interp(st_hr, hrs_h, hourly["wbgt_c"]))
    win_end = min(23.0, np.ceil(st_hr + wave_span_use / 60.0 + 5.5))
    win_mask = (hrs_h >= np.floor(st_hr)) & (hrs_h <= win_end)
    cf_start_min = float(out["eff_start_hr"].min())
    cf_mask = (hrs_h >= np.floor(cf_start_min)) & (hrs_h <= win_end)
    u2_min_win = float(hourly.loc[win_mask, "wind2m"].min()) if win_mask.any() else u2_st
    u2_min_cf  = float(hourly.loc[cf_mask, "wind2m"].min()) if cf_mask.any() else u2_min_win
    u2_mean_win = float(hourly.loc[win_mask, "wind2m"].mean()) if win_mask.any() else u2_st

    # Evaluate overall Tier on UNROUNDED worst-profile dyn_mean (eliminates rounding-boundary mismatch & afternoon-start mislabeling)
    planned_rows = out[out["scenario"] == "Planned Start"]
    worst_idx = planned_rows["_dyn_mean_raw"].idxmax()
    worst_prof_lbl = str(planned_rows.loc[worst_idx, "runner_profile"])
    worst_dyn_mean_raw = float(planned_rows.loc[worst_idx, "_dyn_mean_raw"])
    slow_mask = planned_rows["runner_profile"].astype(str).str.contains("Slow", case=False, na=False)
    slow_dyn_mean_raw = float(planned_rows.loc[slow_mask, "_dyn_mean_raw"].iloc[0]) if slow_mask.any() else worst_dyn_mean_raw
    worst_tier_lbl, _, worst_action = classify_recreational_flag(worst_dyn_mean_raw)
    out = out.drop(columns=["_dyn_mean_raw"])

    if min(u2_min_win, u2_min_cf) < 0.50:
        warns.append(
            f"CALM-WIND RADIATIVE ALERT: Planned-window min u2 = {u2_min_win:.2f} m/s (full planned+counterfactual window min u2 = {u2_min_cf:.2f} m/s < 0.50 m/s). "
            f"Under sunny calm wind, stationary Liljegren globe WBGT can exceed runner-airflow exposure "
            f"(e.g., London 2025 stationary WBGT exceeded KNMI u2>=0.50 by ~2.0°C; cohort full-race mean speed P5–P95 = 1.9–3.9 m/s, 99.6% >=1.5 m/s overall & 98.5% >=1.5 m/s in 30–42.2 km); cross-check Ta, e_a/Td, and solar load."
        )
    if ea_st >= 1.60:
        warns.append(
            f"ELEVATED VAPOUR PRESSURE ALERT "
            f"(informational, exploratory): "
            f"start e_a = {ea_st:.2f} kPa "
            f"(threshold 1.60 kPa), "
            f"dew point = {td_st:.1f}°C / "
            f"{_c_to_f(td_st):.1f}°F. "
            f"Review evaporative conditions, skin-wetting "
            f"and cooling provision. This flag has not been "
            f"validated as an independent clinical or "
            f"cancellation trigger."
        )

    dawn_hh, dawn_mm = divmod(int(round(dawn_hr * 60.0)), 60)
    print("\n======================================================================================")
    print("=== RACE-DIRECTOR PRE-GUN DECISION BRIEF (T-72h to T-0) — POPULATION PLANNING TOOL ===")
    print("======================================================================================")
    print(f"Venue: {city_label} [lat={lat:.2f}, lon={lon:.2f}, UTC{utc_off:+.1f}, P={p_hpa:.1f} hPa, {cz_name}, elev_gain={elev:.0f} m, wave_span={wave_span_use:.0f} min]")
    print(f"Date/Start: {args.date} | Planned Wave-1 Start {args.start} | Civil Dawn {dawn_hh:02d}:{dawn_mm:02d}")
    print(f"Start Microclimate: Ta={ta_st:.1f}°C ({_c_to_f(ta_st):.1f}°F), T_max={hourly['temp_c'].max():.1f}°C ({_c_to_f(hourly['temp_c'].max()):.1f}°F), "
          f"Td={td_st:.1f}°C ({_c_to_f(td_st):.1f}°F), e_a={ea_st:.2f} kPa, RH={rh_st:.1f}%, u10={u10_st:.2f} m/s (u2={u2_st:.2f} m/s; window mean u2={u2_mean_win:.2f} m/s)")
    print(f"Start WBGT = {w_st0:.1f}°C ({_c_to_f(w_st0):.1f}°F) | Worst-Profile ({worst_prof_lbl}) Planned Dyn Mean WBGT = {worst_dyn_mean_raw:.2f}°C (Slow-Wave = {slow_dyn_mean_raw:.2f}°C) -> {worst_tier_lbl}")
    print(f"Primary Operational Action: {worst_action}")
    if abs(lat) > 40.0 and w_st0 >= 20.5:
        print(f"  [EXTERNAL REGIONAL BENCHMARK TRIGGERED (mid/high-latitude |lat|>40°)]: Start WBGT {w_st0:.1f}°C ({_c_to_f(w_st0):.1f}°F) >= 20.5°C (69°F) "
              f"[Roberts 2010 MSSE (PMID:19927037): Twin Cities 'Do Not Start' trigger = 20.5°C (69°F), with elevated northern-latitude >40° MCI/cancellation risk above 21°C (70°F) — external non-fitted regional benchmark; cross-check calm-wind u2 & e_a/Td].")
    elif abs(lat) > 40.0:
        print(f"  [External Regional Medical-Surge Reference (mid/high-latitude |lat|>40°)]: Start WBGT < 20.5°C (69°F) [Roberts 2010 MSSE Twin Cities non-fitted benchmark; northern-latitude >40° MCI risk escalates above 21°C (70°F)].")
    else:
        print(f"  [External Regional Reference]: Venue |lat|={abs(lat):.1f}° <= 40° (mid/high-latitude Roberts 2010 Twin Cities 20.5°C benchmark not applicable; apply local acclimatized protocol).")
    print("Clinical & Logistics Guardrails (Tri-Layer Decoupling — Performance Slowdown != EHS != Cardiac Risk):")
    print("  1. Pre-Gun Policy (T-72h): Issue transparent heat advisories >=72h ahead; pair any cancellation/reschedule with flexible refund/deferral policy to prevent unmonitored 'shadow marathons'.")
    print("  2. Cooling Toolkit & EHS Triage: Prioritise rapid active cooling via cold-water immersion (CWI) tubs (fastest frontline cooling) and/or rapid rotating ice-water-soaked towels where tubs are unavailable (ice packs alone are adjuncts only); diagnose EHS via RECTAL THERMOMETRY ONLY (never ear/forehead). Follow the event medical team's established EHS protocol for continuous assessment, active cooling, and transport ('cool first, transport second').")
    print("  3. Hydration & Cooling Decoupling: Advise 'pour to cool, drink to thirst' (evaporating 250 mL water on skin removes up to ~607 kJ if fully evaporated [actual cooling lower with runoff, though still exceeding ~39–81 kJ from cold/slurry ingestion]). For >4 h finishers, communicate dual-tail risks (EAH from over-drinking AND dehydration/urine-colour check); NO routine IV normal saline without on-site i-STAT blood sodium.")
    print("  4. Baseline Safety Floor: Low predicted LRPD25 NEVER justifies reducing baseline cooling, rectal thermometry, wet-cold readiness, or AED cardiac-arrest readiness.")
    cv_note = "External LCO Ed-R² ~ 0.43 (new venue)" if not in_catalog else "Internal Ed-R² ~ 0.74 (catalog venue) / External LCO Ed-R² ~ 0.43"
    print(f"[INDIVIDUAL VARIANCE NOTE]: Full 10-feature model {cv_note} (heat incremental ΔR² ~ +0.26–0.28). Retrospective validation of individual city-adjusted slowdown yielded R² 0.0277 externally and 0.0486 internally. External pace-by-sex stratified LRPD25 AUC was 0.6073. Table `emp_slowdown_p10_p90` reports tier-by-pace-group cell P10–P90 spans (~28–54 pp), whereas the manuscript's 33–52 pp span is pooled across pace groups within each thermal tier. Use these estimates for population planning. Individual clinical assessment requires independent medical protocols.")
    print("*Note: Under standard stationary WBGT, Tiers 3 (18–21°C) and 4 (21–24°C) form a statistically continuous elevated-risk zone; Tier 5 (≥24°C) is exploratory (G_ident = 4 all / 3 excl.-halted cities).")
    for w_msg in warns:
        print(f"  [WARN]: {w_msg}")
    if oos_warns:
        print("  [OOS SUPPORT WARNING]: " + "; ".join(oos_warns))
    print("\n" + out.to_string(index=False))


if __name__ == "__main__":
    main()
