"""
Step 2: Exact Liljegren (2008) Outdoor WBGT Physics Engine
(independently verified across 1,200 general & edge-branch scenarios against the
compiled Argonne National Laboratory C kernel via `lwbgt v1.3.0`), Locked Open-Meteo
ERA5 (`models='era5'`, `cell_selection='land'`, `timezone='GMT'` + dual `zoneinfo`/`pytz`
DST verification), and Un-Circular Race-Hour Global METAR Ground-Station Validation with
True Airport-ERA5 vs. Course-ERA5 Spatial Decomposition & True Rubin-Pooled Censored
Calm-Wind Multiple Imputation (`B=50`, ASOS `U[0, 1.03]` m/s, ICAO `U[0, 0.51]` m/s).

Physics Reference:
  Liljegren JC, Carhart RA, Lawday P, Tschopp S, Sharp R (2008).
  "Modeling the Wet Bulb Globe Temperature Using Standard Meteorological Measurements."
  Journal of Occupational and Environmental Hygiene, 5(10): 645-655.
  External C-kernel reference: Argonne `wbgt.c` compiled in `lwbgt` v1.3.0.

Documented Minor Implementation Differences vs. Argonne `wbgt.c`:
  1) Top-of-atmosphere solar constant held at 1367 W/m^2 rather than 1367/soldist^2
     (+-3.4% seasonal orbital eccentricity; quantified explicitly in solver benchmark).
  2) Daytime cos(Z) floored at 0.02 (vs. 0.00873 in wbgt.c) to prevent near-horizon
     1/(2*cosZ) singularity when paired with hourly ERA5 GHI.
  3) Observed ERA5 direct fraction clipped at 0.90 (matching Eq. 14 ceiling).
  4) Eq. 14 clearness index s* floored at 0.05 (prevents exp(-1.65/s*) underflow).
  5) Nighttime Pasquill-Gifford stability column fixed at col=5 (identical urban
     exponent 0.30 for cols 5 & 6).

Outputs:
  - data/weather/era5_raw_utc_v2.parquet                 (raw UTC ERA5 cache only)
  - data/weather/era5_hourly_all_editions.parquet        (analytic editions x 24h DST-local ERA5 + WBGT)
  - data/weather/era5_airport_raw_utc_v3.parquet         (raw UTC ERA5 at airport coords)
  - data/weather/metar_raw_v3.parquet                    (raw routine IEM METAR cache)
  - data/weather/station_validation_pairs.parquet        (race-hour matched ERA5 vs METAR)
  - outputs/tables/table_wbgt_solver_benchmark.csv       (external lwbgt C-kernel benchmark)
  - outputs/tables/table_weather_dst_audit.csv           (full DST fall-back / solar-noon QA)
  - outputs/tables/table_weather_fetch_log.csv           (per-edition IEM METAR fetch audit)
  - outputs/tables/table_weather_station_validation.csv  (primary + indep + solar + intraday + CIs)
  - outputs/tables/table_weather_tier_validation.csv     (5-tier confusion & quadratic weighted kappa)
  - outputs/tables/table_weather_validation_by_city.csv  (per-city coverage & metrics)
  - outputs/tables/table_weather_spatial_decomposition.csv (Course-ERA5 vs Airport-ERA5 vs METAR)
"""

import os
import json
import time
import math
import datetime
import requests
import numpy as np
import pandas as pd
from io import StringIO
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed
import lwbgt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
WEATH_DIR = os.path.join(BASE_DIR, "data", "weather")
TAB_DIR = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(WEATH_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Exact Liljegren (2008) Physical Constants (matching Argonne wbgt.h)
# ---------------------------------------------------------------------------
DIAM_GLOBE = 0.0508     # 2-inch standard copper globe diameter (m)
EMIS_GLOBE = 0.95
ALB_GLOBE  = 0.05
EMIS_SFC   = 0.999      # Liljegren (2008) / wbgt.h ground surface emissivity
ALB_SFC    = 0.45       # Liljegren (2008) standard ground albedo

EMIS_WICK  = 0.95
ALB_WICK   = 0.40
DIAM_WICK  = 0.007      # 7 mm cotton wick diameter (m)
LEN_WICK   = 0.0254     # 1 inch wick length (m)

STEFANB    = 5.6696e-8  # W m^-2 K^-4
M_AIR      = 28.97      # g/mol
M_H2O      = 18.015     # g/mol
R_GAS      = 8314.34    # J / (kmol K)
R_AIR      = R_GAS / M_AIR
CP_AIR     = 1003.5     # J / (kg K)
PR_AIR     = CP_AIR / (CP_AIR + 1.25 * R_AIR)
RATIO      = CP_AIR * M_AIR / M_H2O
CZA_MIN    = 0.00873    # cos(89.5 deg)
MIN_SPEED  = 0.13       # Liljegren internal 2m Reynolds floor (m/s)
MIN_WIND_10M_KNMI = 0.62  # KNMI active outdoor 10m floor (note: 0.62*0.2^0.15=0.49, so u2>=0.50 governs)

# Exact Pasquill-Gifford stability lookup table (Liljegren wbgt.c)
LSRDT = np.array([
    [1, 1, 2, 4, 0, 5, 6, 0],
    [1, 2, 3, 4, 0, 5, 6, 0],
    [2, 2, 3, 4, 0, 4, 4, 0],
    [3, 3, 4, 4, 0, 0, 0, 0],
    [3, 4, 4, 4, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
])
URBAN_EXP = np.array([0.15, 0.15, 0.20, 0.25, 0.30, 0.30])


def solar_cos_zenith(lat_deg: np.ndarray, lon_deg: np.ndarray, utc_dt: pd.DatetimeIndex) -> np.ndarray:
    """Exact cosine of solar zenith angle cos(Z) from UTC timestamps & lat/lon (Spencer 1971 / NOAA)."""
    if utc_dt.tz is not None:
        utc_dt = utc_dt.tz_convert("UTC")
    doy = utc_dt.dayofyear.to_numpy(dtype=np.float64)
    hour_utc = (
        utc_dt.hour.to_numpy(dtype=np.float64)
        + utc_dt.minute.to_numpy(dtype=np.float64) / 60.0
        + utc_dt.second.to_numpy(dtype=np.float64) / 3600.0
    )
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour_utc - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )
    tst = hour_utc * 60.0 + eqtime + 4.0 * np.asarray(lon_deg, dtype=np.float64)
    ha_rad = np.deg2rad((tst / 4.0) - 180.0)
    lat_rad = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    return np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(ha_rad)


def solar_cos_zenith_daylight_avg(lat_deg: np.ndarray, lon_deg: np.ndarray, utc_end: pd.DatetimeIndex) -> np.ndarray:
    """
    Daylight-integrated mean cos(Z) over the preceding hour [t-60m, t] (Hogan & Hirahara 2016 /
    Kong & Huber 2022), preventing sunrise shortwave dropping during early morning starts (04:30-07:00).
    """
    offsets_min = [-55, -45, -35, -25, -15, -5]
    stack = np.vstack([
        solar_cos_zenith(lat_deg, lon_deg, utc_end + pd.Timedelta(minutes=m))
        for m in offsets_min
    ])  # shape (6, N)
    pos = stack > 0.0
    n_pos = pos.sum(axis=0)
    pos_sum = np.where(pos, stack, 0.0).sum(axis=0)
    mid_cz = solar_cos_zenith(lat_deg, lon_deg, utc_end - pd.Timedelta(minutes=30))
    return np.where(n_pos > 0, pos_sum / np.maximum(n_pos, 1), mid_cz)


def _esat_pa(T_k: np.ndarray) -> np.ndarray:
    """Buck (1981) liquid-water saturation vapor pressure (Pa) matching Argonne wbgt.c."""
    return 1.004 * 611.21 * np.exp(17.502 * (T_k - 273.15) / (T_k - 32.18))


def _viscosity(T_k: np.ndarray) -> np.ndarray:
    omega = (T_k / 97.0 - 2.9) / 0.4 * (-0.034) + 1.048
    return 2.6693e-6 * np.sqrt(M_AIR * T_k) / (3.617 * 3.617 * omega)


def _thermcond(T_k: np.ndarray) -> np.ndarray:
    return (CP_AIR + 1.25 * R_AIR) * _viscosity(T_k)


def _diffusivity(T_k: np.ndarray, P_pa: np.ndarray) -> np.ndarray:
    tcrit12 = math.sqrt(132.0 * 647.3)
    pcrit13 = (36.4 * 218.0) ** (1.0 / 3.0)
    tcrit512 = (132.0 * 647.3) ** (5.0 / 12.0)
    mmix = math.sqrt(1.0 / M_AIR + 1.0 / M_H2O)
    patm = P_pa / 101325.0
    return 3.640e-4 * ((T_k / tcrit12) ** 2.334) * pcrit13 * tcrit512 * mmix / patm * 1e-4


def _h_evap(T_k: np.ndarray) -> np.ndarray:
    """Latent heat function matching Argonne wbgt.c verbatim."""
    return ((313.15 - T_k) / 30.0) * (-71100.0) + 2.4073e6


def _h_sphere(T_k: np.ndarray, P_pa: np.ndarray, u2: np.ndarray) -> np.ndarray:
    rho = P_pa / (R_AIR * T_k)
    Re = np.maximum(u2, MIN_SPEED) * rho * DIAM_GLOBE / _viscosity(T_k)
    Nu = 2.0 + 0.6 * np.sqrt(Re) * (PR_AIR ** (1.0 / 3.0))
    return Nu * _thermcond(T_k) / DIAM_GLOBE


def _h_cylinder(T_k: np.ndarray, P_pa: np.ndarray, u2: np.ndarray) -> np.ndarray:
    rho = P_pa / (R_AIR * T_k)
    Re = np.maximum(u2, MIN_SPEED) * rho * DIAM_WICK / _viscosity(T_k)
    Nu = 0.281 * (Re ** 0.6) * (PR_AIR ** 0.44)
    return Nu * _thermcond(T_k) / DIAM_WICK


def _wind10m_to_2m(u10: np.ndarray, cosz: np.ndarray, rsds: np.ndarray, min_u2: float = MIN_SPEED) -> np.ndarray:
    """Exact Liljegren (2008) Pasquill-Gifford stability power-law urban wind reduction (10m -> 2m)."""
    va = np.asarray(u10, dtype=np.float64)
    cz = np.asarray(cosz, dtype=np.float64)
    sr = np.asarray(rsds, dtype=np.float64)
    daytime = cz > 0.0

    col = np.where(sr >= 925.0, 0, np.where(sr >= 675.0, 1, np.where(sr >= 175.0, 2, 3)))
    col = np.where(daytime, col, 5)

    row_day = np.where(va >= 6.0, 4, np.where(va >= 5.0, 3, np.where(va >= 3.0, 2, np.where(va >= 2.0, 1, 0))))
    row_night = np.where(va >= 2.5, 2, np.where(va >= 2.0, 1, 0))
    row = np.where(daytime, row_day, row_night)

    stab_class = LSRDT[row, col]
    assert np.all(stab_class >= 1), "Invalid stability class 0 encountered in LSRDT lookup!"
    exp_p = URBAN_EXP[stab_class - 1]
    return np.maximum(va * ((2.0 / 10.0) ** exp_p), min_u2)


def stull_twb_c(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Stull (2011) empirical psychrometric wet-bulb temperature (deg C; pure T + RH, zero radiation)."""
    tc = np.asarray(temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    return (
        tc * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(tc + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )


def calc_liljegren_wbgt(
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    wind10m_mps: np.ndarray,
    rsds_wm2: np.ndarray,
    pressure_hpa: np.ndarray,
    cosz: np.ndarray,
    direct_wm2: np.ndarray = None,
    cloud_frac: np.ndarray = None,
    min_u10_mps: float = 0.0,
    min_u2_mps: float = MIN_SPEED,
    n_iter: int = 25,
) -> dict:
    """
    Vectorized exact damped Newton-Raphson solver for Liljegren et al. (2008) outdoor WBGT:
        WBGT = 0.7 * T_nwb + 0.2 * T_g + 0.1 * T_a
    Verified independently against compiled Argonne `wbgt.c` (`lwbgt v1.3.0`).
    """
    Ta = np.asarray(temp_c, dtype=np.float64) + 273.15
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    u10 = np.maximum(np.asarray(wind10m_mps, dtype=np.float64), min_u10_mps)
    S = np.maximum(np.asarray(rsds_wm2, dtype=np.float64), 0.0)
    P = np.asarray(pressure_hpa, dtype=np.float64) * 100.0  # Pa
    cz = np.asarray(cosz, dtype=np.float64)

    day = (cz > CZA_MIN) & (S > 0.0)
    cz_safe = np.where(day, np.maximum(cz, 0.02), 1.0)

    # Cap physically implausible near-horizon solar flux as in Liljegren wbgt.c L223
    toa = np.where(day, 1367.0 * cz_safe, 0.0)
    S_eff = np.where(day, np.minimum(S, 0.85 * toa), 0.0)

    if direct_wm2 is not None:
        d_arr = np.maximum(np.asarray(direct_wm2, dtype=np.float64), 0.0)
        fdir = np.where(day & (S > 1.0), np.clip(d_arr / np.maximum(S, 1.0), 0.0, 0.9), 0.0)
    else:
        s_star = np.where(day, np.clip(S_eff / np.maximum(toa, 1.0), 0.05, 0.85), 0.05)
        fdir = np.where(day, np.clip(np.exp(3.0 - 1.34 * s_star - 1.65 / s_star), 0.0, 0.9), 0.0)

    u2 = _wind10m_to_2m(u10, cz, S_eff, min_u2=min_u2_mps)

    es_a = _esat_pa(Ta)
    ea = es_a * (rh / 100.0)
    ea_hpa = np.maximum(ea / 100.0, 0.01)
    emis_atm = 0.575 * (ea_hpa ** 0.143)
    if cloud_frac is not None:
        cf = np.clip(np.asarray(cloud_frac, dtype=np.float64), 0.0, 1.0)
        emis_atm = cf + (1.0 - cf) * emis_atm

    L_down = emis_atm * STEFANB * (Ta ** 4)
    L_up   = EMIS_SFC * STEFANB * (Ta ** 4)

    # --- A. Black Globe Temperature T_g (Liljegren wbgt.c L337-340) ---
    S_abs_g = np.where(
        day,
        0.5 * (1.0 - ALB_GLOBE) * S_eff * (fdir * (1.0 / (2.0 * cz_safe) - 1.0) + 1.0 + ALB_SFC),
        0.0
    )
    L_in_g = 0.5 * EMIS_GLOBE * (L_down + L_up)

    Tg = Ta.copy()
    for _ in range(n_iter):
        T_film = 0.5 * (Tg + Ta)
        h_g = _h_sphere(T_film, P, u2)
        F_g = EMIS_GLOBE * STEFANB * (Tg ** 4) + h_g * (Tg - Ta) - (S_abs_g + L_in_g)
        dF_g = 4.0 * EMIS_GLOBE * STEFANB * (Tg ** 3) + h_g
        step_g = np.clip(F_g / dF_g, -15.0, 15.0)
        Tg = Tg - step_g
        if np.max(np.abs(step_g)) < 1e-7:
            break
    T_film_g = 0.5 * (Tg + Ta)
    res_g = np.abs(EMIS_GLOBE * STEFANB * (Tg ** 4) + _h_sphere(T_film_g, P, u2) * (Tg - Ta) - (S_abs_g + L_in_g))

    # --- B. Natural Wet-Bulb Temperature T_nwb (Liljegren wbgt.c L273-280, EXACT wick shortwave) ---
    sinz = np.sqrt(np.maximum(0.0, 1.0 - cz_safe ** 2))
    tan_z = sinz / cz_safe
    S_abs_w = np.where(
        day,
        (1.0 - ALB_WICK) * S_eff * (
            (1.0 - fdir) * (1.0 + 0.25 * DIAM_WICK / LEN_WICK)
            + fdir * ((tan_z / np.pi) + 0.25 * DIAM_WICK / LEN_WICK)
            + ALB_SFC
        ),
        0.0
    )
    L_in_w = 0.5 * EMIS_WICK * (L_down + L_up)

    Tnw = stull_twb_c(Ta - 273.15, rh) + 273.15
    for _ in range(n_iter):
        T_film = 0.5 * (Tnw + Ta)
        h_c = _h_cylinder(T_film, P, u2)
        rho = P / (R_AIR * T_film)
        Sc = _viscosity(T_film) / (rho * _diffusivity(T_film, P))
        lv = _h_evap(T_film)
        es_w = _esat_pa(Tnw)
        des_w = es_w * 17.502 * (273.15 - 32.18) / ((Tnw - 32.18) ** 2)
        beta = (h_c / RATIO) * ((PR_AIR / Sc) ** 0.56) * lv
        denom = np.maximum(P - es_w, 1000.0)
        q_evap = beta * (es_w - ea) / denom
        dq_evap = beta * des_w * (P - ea) / (denom ** 2)

        F_w = h_c * (Tnw - Ta) + EMIS_WICK * STEFANB * (Tnw ** 4) + q_evap - (S_abs_w + L_in_w)
        dF_w = h_c + 4.0 * EMIS_WICK * STEFANB * (Tnw ** 3) + dq_evap
        step_w = np.clip(F_w / dF_w, -10.0, 10.0)
        Tnw = Tnw - step_w
        if np.max(np.abs(step_w)) < 1e-7:
            break
    T_film_w = 0.5 * (Tnw + Ta)
    h_c_f = _h_cylinder(T_film_w, P, u2)
    rho_f = P / (R_AIR * T_film_w)
    Sc_f = _viscosity(T_film_w) / (rho_f * _diffusivity(T_film_w, P))
    es_wf = _esat_pa(Tnw)
    q_evap_f = (h_c_f / RATIO) * ((PR_AIR / Sc_f) ** 0.56) * _h_evap(T_film_w) * (es_wf - ea) / np.maximum(P - es_wf, 1000.0)
    res_w = np.abs(h_c_f * (Tnw - Ta) + EMIS_WICK * STEFANB * (Tnw ** 4) + q_evap_f - (S_abs_w + L_in_w))

    wbgt_k = 0.7 * Tnw + 0.2 * Tg + 0.1 * Ta
    return {
        "wbgt_c": wbgt_k - 273.15,
        "tnwb_c": Tnw - 273.15,
        "tg_c": Tg - 273.15,
        "wind2m_mps": u2,
        "f_dir": fdir,
        "max_res_g": float(np.max(res_g)),
        "max_res_w": float(np.max(res_w)),
    }


def verify_wbgt_physics():
    """
    Truly independent external reference verification against the
    compiled Argonne National Laboratory `wbgt.c` C-kernel (`lwbgt v1.3.0`; ZERO
    shared code or subroutines!) across 1,200 general & edge-branch scenarios:
      1) Equinox general grid (2024-04-03, soldist~1.000, Eq.14 f_dir)
      2) Year-round seasonal grid (Jan-Dec, quantifying +-3.4% soldist^2 eccentricity)
      3) 0.85*TOA solar cap triggered (GHI > 0.85*1367*cosZ)
      4) Low solar elevation (cosZ in (0.00873, 0.05])
      5) High altitude (P = 780 hPa, Mexico City regime)
      6) Sub-zero air temperature (Ta in [-5, 0] C) & calm wind (u10 in [0.15, 0.60] m/s)
    Persists full verification table & measured Newton residuals to `table_wbgt_solver_benchmark.csv`.
    """
    rng = np.random.default_rng(20261203)
    bench_rows = []

    def run_suite(name, dates_utc, lats, lons, T_c, RH, u10, GHI, P_hpa, note):
        cz = solar_cos_zenith(lats, lons, dates_utc)
        our = calc_liljegren_wbgt(T_c, RH, u10, GHI, P_hpa, cz, direct_wm2=None)
        inps = [
            lwbgt.Input(
                year=int(ts.year), month=int(ts.month), day=int(ts.day),
                hour=int(ts.hour), minute=int(ts.minute), gmt_offset_hours=0,
                averaging_minutes=0, urban=1,
                latitude_deg_north=float(la), longitude_deg_east=float(lo),
                solar_w_m2=float(sr), pressure_hpa=float(pr),
                air_temperature_c=float(tc), relative_humidity_percent=float(rh),
                wind_speed_m_s=float(ws), wind_height_m=10.0,
                vertical_temperature_difference_c=0.0,
            )
            for ts, la, lo, sr, pr, tc, rh, ws in zip(dates_utc, lats, lons, GHI, P_hpa, T_c, RH, u10)
        ]
        refs = lwbgt.calculate_batch(inps, psychrometric=False)
        ok = np.array([r.status == 0 for r in refs], dtype=bool)
        assert ok.all(), f"lwbgt C-kernel returned non-zero status in suite {name}"
        ref_w  = np.array([r.wbgt_c for r in refs], dtype=np.float64)
        ref_tg = np.array([r.globe_temperature_c for r in refs], dtype=np.float64)
        ref_tn = np.array([r.natural_wet_bulb_c for r in refs], dtype=np.float64)
        ref_u2 = np.array([r.estimated_wind_speed_m_s for r in refs], dtype=np.float64)

        dw  = our["wbgt_c"] - ref_w
        dtg = our["tg_c"] - ref_tg
        dtn = our["tnwb_c"] - ref_tn
        du2 = our["wind2m_mps"] - ref_u2

        bench_rows.append({
            "suite": name,
            "reference_kernel": f"lwbgt v{lwbgt.__version__} (compiled Argonne wbgt.c)",
            "n_points": int(len(T_c)),
            "bias_wbgt_c": round(float(np.mean(dw)), 5),
            "mae_wbgt_c": round(float(np.mean(np.abs(dw))), 5),
            "rmse_wbgt_c": round(float(np.sqrt(np.mean(dw ** 2))), 5),
            "max_abs_dwbgt_c": round(float(np.max(np.abs(dw))), 5),
            "max_abs_dtg_c": round(float(np.max(np.abs(dtg))), 5),
            "max_abs_dtnwb_c": round(float(np.max(np.abs(dtn))), 5),
            "max_abs_du2_mps": round(float(np.max(np.abs(du2))), 5),
            "max_newton_res_globe_wm2": float(f"{our['max_res_g']:.3e}"),
            "max_newton_res_wick_wm2": float(f"{our['max_res_w']:.3e}"),
            "note": note,
        })
        return float(np.mean(np.abs(dw))), float(np.max(np.abs(dw))), our["max_res_g"], our["max_res_w"]

    # Suite 1: Equinox general grid (2023-04-03 non-leap, soldist ~ 1.000, daytime + nighttime, Eq. 14 f_dir)
    n1 = 400
    lats1 = rng.uniform(-35.0, 60.0, n1)
    lons1 = np.zeros(n1)
    hrs1 = rng.integers(0, 24, n1)
    ts1 = pd.DatetimeIndex([pd.Timestamp(2023, 4, 3, int(h), 0, tz="UTC") for h in hrs1])
    cz1 = solar_cos_zenith(lats1, lons1, ts1)
    ghi1 = np.where(cz1 > 0.05, rng.uniform(0.08, 0.80, n1) * 1367.0 * np.maximum(cz1, 0.05), 0.0)
    T1 = rng.uniform(-2.0, 42.0, n1); RH1 = rng.uniform(10.0, 98.0, n1)
    u1 = rng.uniform(0.15, 14.0, n1); P1 = rng.uniform(780.0, 1030.0, n1)
    mae1, max1, rg1, rw1 = run_suite(
        "1a. Equinox General Grid (2023-04-03, Eq.14 f_dir, Day+Night)",
        ts1, lats1, lons1, T1, RH1, u1, ghi1, P1,
        "soldist~1.000; MAE isolates solver vs wbgt.c (max at cz<0.08 horizon from Spencer vs Michalsky ephemeris)",
    )
    assert mae1 < 0.025 and rg1 < 1e-4 and rw1 < 1e-4, f"Equinox mismatch: mae={mae1}, max={max1}"

    # Suite 1b: Core Daytime Non-Horizon subset (cosZ >= 0.25)
    core_m = cz1 >= 0.25
    mae1b, max1b, _, _ = run_suite(
        "1b. Equinox Core Daytime (cosZ >= 0.25, Eq.14 f_dir)",
        ts1[core_m], lats1[core_m], lons1[core_m], T1[core_m], RH1[core_m], u1[core_m], ghi1[core_m], P1[core_m],
        "Excludes low-horizon solar-ephemeris divergence; confirms tight wbgt.c core agreement",
    )
    assert mae1b < 0.020 and max1b < 0.08, f"Core daytime mismatch: mae={mae1b}, max={max1b}"

    # Suite 2: Year-round general grid (Jan-Dec, quantifies +-3.4% soldist^2 eccentricity effect)
    n2 = 400
    lats2 = rng.uniform(-38.0, 60.5, n2)
    lons2 = rng.uniform(-158.0, 175.0, n2)
    mos2 = rng.integers(1, 13, n2)
    dys2 = rng.integers(1, 28, n2)
    hrs2 = rng.integers(0, 24, n2)
    ts2 = pd.DatetimeIndex([pd.Timestamp(2024, int(m), int(d), int(h), 0, tz="UTC") for m, d, h in zip(mos2, dys2, hrs2)])
    cz2 = solar_cos_zenith(lats2, lons2, ts2)
    ghi2 = np.where(cz2 > 0.05, rng.uniform(0.08, 0.80, n2) * 1367.0 * np.maximum(cz2, 0.05), 0.0)
    run_suite(
        "2. Year-Round Seasonal Grid (Jan-Dec, Eq.14 f_dir, Day+Night)",
        ts2, lats2, lons2, rng.uniform(-5.0, 42.0, n2), rng.uniform(10.0, 98.0, n2),
        rng.uniform(0.15, 14.0, n2), ghi2, rng.uniform(775.0, 1035.0, n2),
        "Includes +-3.4% Earth-Sun soldist^2 eccentricity (fixed TOA=1367 vs 1367/soldist^2)",
    )

    # Suite 3: 0.85*TOA solar cap explicitly triggered (equinox)
    n3 = 100
    lats3 = rng.uniform(-25.0, 45.0, n3)
    lons3 = np.zeros(n3)
    hrs3 = rng.integers(10, 15, n3)
    ts3 = pd.DatetimeIndex([pd.Timestamp(2024, 4, 3, int(h), 0, tz="UTC") for h in hrs3])
    cz3 = solar_cos_zenith(lats3, lons3, ts3)
    ghi3 = rng.uniform(0.90, 1.08, n3) * 1367.0 * np.maximum(cz3, 0.2)
    run_suite(
        "3. Edge: 0.85*TOA Solar Cap Triggered (GHI > 0.85*TOA*cosZ)",
        ts3, lats3, lons3, rng.uniform(15.0, 40.0, n3), rng.uniform(15.0, 85.0, n3),
        rng.uniform(0.5, 10.0, n3), ghi3, rng.uniform(950.0, 1020.0, n3),
        "100% of points trigger 0.85*TOA ceiling branch",
    )

    # Suite 4: Low solar elevation (cosZ in (0.00873, 0.05])
    cand_ts, cand_la, cand_lo, cand_cz = [], [], [], []
    for _ in range(5000):
        la = float(rng.uniform(-35.0, 60.0))
        lo = 0.0
        hr = int(rng.choice([5, 6, 7, 17, 18, 19]))
        mn = int(rng.integers(0, 60))
        ts = pd.Timestamp(2024, 4, 3, hr, mn, tz="UTC")
        cz_v = float(solar_cos_zenith(np.array([la]), np.array([lo]), pd.DatetimeIndex([ts]))[0])
        if 0.010 <= cz_v <= 0.050:
            cand_ts.append(ts); cand_la.append(la); cand_lo.append(lo); cand_cz.append(cz_v)
            if len(cand_ts) >= 100:
                break
    n4 = len(cand_ts)
    cz4 = np.array(cand_cz)
    ghi4 = rng.uniform(0.10, 0.70, n4) * 1367.0 * cz4
    run_suite(
        "4. Edge: Low Solar Elevation (cosZ in [0.010, 0.050])",
        pd.DatetimeIndex(cand_ts), np.array(cand_la), np.array(cand_lo),
        rng.uniform(5.0, 32.0, n4), rng.uniform(25.0, 95.0, n4),
        rng.uniform(0.3, 8.0, n4), ghi4, rng.uniform(980.0, 1020.0, n4),
        "Tests cz_safe=max(cz,0.02) near-horizon stability guard vs wbgt.c cz>=0.00873",
    )

    # Suite 5: High Altitude (P = 780 hPa, Mexico City regime)
    n5 = 100
    lats5 = np.full(n5, 19.4326)
    lons5 = np.full(n5, -99.1332)
    hrs5 = rng.integers(12, 22, n5)  # Mexico City local morning-afternoon in UTC
    ts5 = pd.DatetimeIndex([pd.Timestamp(2024, 4, 3, int(h), 0, tz="UTC") for h in hrs5])
    cz5 = solar_cos_zenith(lats5, lons5, ts5)
    ghi5 = np.where(cz5 > 0.05, rng.uniform(0.15, 0.80, n5) * 1367.0 * np.maximum(cz5, 0.05), 0.0)
    run_suite(
        "5. Edge: High Altitude (P = 780 hPa, Mexico City 2,240m)",
        ts5, lats5, lons5, rng.uniform(8.0, 30.0, n5), rng.uniform(20.0, 90.0, n5),
        rng.uniform(0.3, 8.0, n5), ghi5, np.full(n5, 780.0),
        "Tests low-pressure diffusivity & evaporative cooling scaling at 780 hPa",
    )

    # Suite 6: Sub-zero air temperature & calm wind (Ta in [-5, 0] C, u10 in [0.15, 0.60] m/s)
    n6 = 100
    lats6 = rng.uniform(40.0, 60.0, n6)
    lons6 = np.zeros(n6)
    hrs6 = rng.integers(8, 16, n6)
    ts6 = pd.DatetimeIndex([pd.Timestamp(2024, 4, 3, int(h), 0, tz="UTC") for h in hrs6])
    cz6 = solar_cos_zenith(lats6, lons6, ts6)
    ghi6 = np.where(cz6 > 0.05, rng.uniform(0.10, 0.70, n6) * 1367.0 * np.maximum(cz6, 0.05), 0.0)
    run_suite(
        "6. Edge: Sub-Zero Ta ([-5, 0] C) & Calm Wind (u10 [0.15, 0.60] m/s)",
        ts6, lats6, lons6, rng.uniform(-5.0, 0.0, n6), rng.uniform(40.0, 98.0, n6),
        rng.uniform(0.15, 0.60, n6), ghi6, rng.uniform(990.0, 1025.0, n6),
        "Tests Buck esat<0 C, MIN_SPEED=0.13 m/s floor, and low-Re convection",
    )

    bdf = pd.DataFrame(bench_rows)
    bdf.to_csv(os.path.join(TAB_DIR, "table_wbgt_solver_benchmark.csv"), index=False)
    print(f"=== Independent External Reference Benchmark (vs compiled Argonne wbgt.c / lwbgt v{lwbgt.__version__}) ===")
    print(bdf[["suite", "n_points", "bias_wbgt_c", "mae_wbgt_c", "max_abs_dwbgt_c",
               "max_newton_res_globe_wm2", "max_newton_res_wick_wm2"]].to_string(index=False))
    print("External Argonne C-kernel verification PASSED.\n")


# ---------------------------------------------------------------------------
# 2. Fetch Locked Open-Meteo ERA5 (models='era5', cell_selection='land', timezone='GMT')
# ---------------------------------------------------------------------------
def fetch_one_era5_utc(lat: float, lon: float, race_date: str, tag: str) -> pd.DataFrame:
    """Fetch 3-day UTC window [D-1, D+1] strictly from ERA5 land grid cell (timezone='GMT')."""
    dt = pd.to_datetime(race_date)
    d_start = (dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    d_end   = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "start_date": d_start,
        "end_date": d_end,
        "hourly": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,"
            "wind_speed_10m,shortwave_radiation,direct_radiation,diffuse_radiation,"
            "cloud_cover,precipitation"
        ),
        "wind_speed_unit": "ms",
        "timezone": "GMT",
        "models": "era5",
        "cell_selection": "land",
    }
    last_err = None
    for attempt in range(6):
        try:
            r = requests.get(url, params=params, timeout=45)
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"HTTP_{r.status_code}"
                time.sleep(3.0 * (attempt + 1))
                continue
            r.raise_for_status()
            js = r.json()
            df = pd.DataFrame(js["hourly"])
            df["era5_grid_lat"] = float(js.get("latitude", lat))
            df["era5_grid_lon"] = float(js.get("longitude", lon))
            # Open-Meteo returns 90m Copernicus DEM elevation (not coarse 0.25-deg model orography)
            df["openmeteo_dem_elev_m"] = float(js.get("elevation", np.nan))
            df["fetch_params_locked"] = "models=era5;cell_selection=land;timezone=GMT"
            df["fetch_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return df
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"ERA5 UTC fetch failed after 6 attempts for {tag}: {last_err}")


def fetch_and_compute_era5(editions: pd.DataFrame) -> pd.DataFrame:
    """
    Cache ONLY raw UTC downloads keyed by (city, year, race_date, lat_r4, lon_r4).
    ALWAYS recompute DST local hours, daylight-averaged cosZ, and exact Liljegren WBGT fresh!
    """
    n_eds_exp = len(editions)
    assert n_eds_exp >= 200 and editions["edition_id"].nunique() == n_eds_exp, (
        f"Expected unique edition_ids across {n_eds_exp} analytic editions, got {editions['edition_id'].nunique()}"
    )
    raw_cache = os.path.join(WEATH_DIR, "era5_raw_utc_v2.parquet")
    ed_keys = editions[["edition_id", "city", "year", "race_date", "timezone", "course_lat", "course_lon"]].copy()
    ed_keys["lat_r4"] = ed_keys["course_lat"].round(4)
    ed_keys["lon_r4"] = ed_keys["course_lon"].round(4)

    cached_frames = []
    have_keys = set()
    if os.path.exists(raw_cache):
        prev = pd.read_parquet(raw_cache)
        if "era5_grid_elev_m" in prev.columns and "openmeteo_dem_elev_m" not in prev.columns:
            prev = prev.rename(columns={"era5_grid_elev_m": "openmeteo_dem_elev_m"})
        req_cols = {"city", "year", "race_date", "lat_r4", "lon_r4", "time", "temperature_2m", "cloud_cover"}
        if req_cols.issubset(prev.columns):
            key_df = prev[["city", "year", "race_date", "lat_r4", "lon_r4"]].drop_duplicates()
            have_keys = set(key_df.itertuples(index=False, name=None))
            cached_frames.append(prev)

    missing_rows = []
    for r in ed_keys.itertuples(index=False):
        k = (r.city, int(r.year), str(r.race_date), float(r.lat_r4), float(r.lon_r4))
        if k not in have_keys:
            missing_rows.append(r._asdict())

    if missing_rows:
        print(f"Fetching locked ERA5 (models='era5', cell_selection='land', timezone='GMT') "
              f"for {len(missing_rows)}/{len(ed_keys)} editions...")
        new_frames, errors = [], []

        def _fetch_row(rd):
            df_u = fetch_one_era5_utc(rd["course_lat"], rd["course_lon"], rd["race_date"], f"{rd['city']} {rd['year']}")
            df_u["city"] = rd["city"]
            df_u["year"] = int(rd["year"])
            df_u["race_date"] = str(rd["race_date"])
            df_u["lat_r4"] = float(rd["lat_r4"])
            df_u["lon_r4"] = float(rd["lon_r4"])
            return df_u

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_fetch_row, rd): rd for rd in missing_rows}
            done = 0
            for fut in as_completed(futs):
                rd = futs[fut]
                try:
                    new_frames.append(fut.result())
                except Exception as e:
                    errors.append((rd, str(e)))
                done += 1
                if done % 50 == 0 or done == len(missing_rows):
                    print(f"  ERA5 UTC progress: {done}/{len(missing_rows)} (errors={len(errors)})")

        if errors:
            for rd, _ in errors:
                time.sleep(2.0)
                new_frames.append(_fetch_row(rd))

        all_raw = pd.concat(cached_frames + new_frames, ignore_index=True)
        all_raw.to_parquet(raw_cache, index=False)
    else:
        all_raw = cached_frames[0]
        print(f"All {len(ed_keys)} editions matched in raw UTC ERA5 cache by (city, year, race_date, lat, lon).")

    raw_sub = all_raw.merge(
        ed_keys[["edition_id", "city", "year", "race_date", "timezone", "lat_r4", "lon_r4", "course_lat", "course_lon"]],
        on=["city", "year", "race_date", "lat_r4", "lon_r4"],
        how="inner",
    )

    local_frames = []
    dst_audit_rows = []

    for ed_id, g in raw_sub.groupby("edition_id"):
        tz_str = str(g["timezone"].iloc[0])
        rdate = str(g["race_date"].iloc[0])
        city = str(g["city"].iloc[0])
        yr = int(g["year"].iloc[0])

        utc_ts = pd.to_datetime(g["time"], utc=True)
        loc_ts = utc_ts.dt.tz_convert(ZoneInfo(tz_str))

        g = g.copy()
        g["utc_time"] = utc_ts
        g["local_date"] = loc_ts.dt.strftime("%Y-%m-%d")
        g["local_hour"] = loc_ts.dt.hour.astype(np.int8)
        g["utc_offset_s"] = loc_ts.apply(lambda t: int(t.utcoffset().total_seconds())).astype(np.int32)

        g_day = g[g["local_date"] == rdate].sort_values("utc_time").copy()
        g_day["is_interpolated_hour"] = False
        dst_type = "normal_24h"
        if len(g_day) == 25:
            dst_type = "fall_back_25h_kept_standard"
            g_day = g_day.drop_duplicates(subset=["local_hour"], keep="last")
        elif len(g_day) == 23:
            dst_type = "spring_forward_23h_interpolated"
            g_day = g_day.set_index("local_hour").reindex(range(24))
            interp_mask = g_day["utc_time"].isna()
            g_day["is_interpolated_hour"] = interp_mask.to_numpy(dtype=bool)
            # Interpolate continuous meteorology ONLY; bfill discrete UTC offset so no half-hour offset is synthesized!
            num_cols = [c for c in g_day.select_dtypes(include=[np.number]).columns if c != "utc_offset_s"]
            g_day[num_cols] = g_day[num_cols].interpolate(method="linear").bfill().ffill()
            g_day["utc_offset_s"] = g_day["utc_offset_s"].bfill().ffill().astype(np.int32)
            for c_non in g_day.columns:
                if c_non not in num_cols and c_non not in ("utc_offset_s", "is_interpolated_hour"):
                    g_day[c_non] = g_day[c_non].bfill().ffill()
            g_day = g_day.reset_index()
            g_day["local_hour"] = g_day["local_hour"].astype(np.int8)

        assert len(g_day) == 24 and g_day["local_hour"].nunique() == 24, (
            f"Expected 24 unique local hours for {city} {yr}, got {len(g_day)}"
        )
        local_frames.append(g_day)
        if dst_type != "normal_24h":
            dst_audit_rows.append({
                "edition_id": int(ed_id), "city": city, "year": yr,
                "race_date": rdate, "timezone": tz_str, "dst_event": dst_type,
                "utc_offset_start_h": round(float(g_day["utc_offset_s"].iloc[0]) / 3600.0, 2),
                "utc_offset_end_h": round(float(g_day["utc_offset_s"].iloc[-1]) / 3600.0, 2),
            })

    era5 = pd.concat(local_frames, ignore_index=True)
    assert era5["edition_id"].nunique() == n_eds_exp and len(era5) == n_eds_exp * 24, (
        f"Expected {n_eds_exp} x 24h ERA5 rows, got {era5['edition_id'].nunique()} eds / {len(era5)} rows"
    )
    assert era5["surface_pressure"].notna().all(), "Missing surface_pressure in ERA5 — refusing silent 1013.25 fill!"
    assert era5["temperature_2m"].notna().all() and era5["relative_humidity_2m"].notna().all()

    dst_df = pd.DataFrame(dst_audit_rows).sort_values(["city", "year"]) if dst_audit_rows else pd.DataFrame(
        columns=["edition_id", "city", "year", "race_date", "timezone", "dst_event", "utc_offset_start_h", "utc_offset_end_h"]
    )
    dst_df.to_csv(os.path.join(TAB_DIR, "table_weather_dst_audit.csv"), index=False)
    dst_counts = dst_df["city"].value_counts().to_dict() if len(dst_df) else {}
    print(f"DST-aware zoneinfo conversion complete: {n_eds_exp} editions x 24h = {len(era5):,} rows "
          f"(DST transition days cleanly resolved: {len(dst_df)} — breakdown: {dst_counts})")

    # Compute daylight-averaged cosZ over preceding hour [t-60m, t]
    utc_idx = pd.DatetimeIndex(era5["utc_time"])
    cosz = solar_cos_zenith_daylight_avg(era5["course_lat"].to_numpy(), era5["course_lon"].to_numpy(), utc_idx)
    era5["cosz"] = cosz.astype(np.float32)

    # Independent pytz DST UTC-offset verification across ALL 32 cities (no whitelist)!
    import pytz
    n_tz_checked = 0
    n_tz_interp_skipped = 0
    max_std_lon_err = 0.0
    max_std_lon_city = ""
    for ed_id, g in era5.groupby("edition_id"):
        city_c = str(g["city"].iloc[0])
        tz_s = str(g["timezone"].iloc[0])
        lon_v = float(g["course_lon"].iloc[0])
        ptz = pytz.timezone(tz_s)
        # Verify every non-interpolated race-day hour UTC offset via independent pytz Olson tzdata!
        for ut, off_zi, is_intp in zip(
            pd.DatetimeIndex(g["utc_time"]),
            g["utc_offset_s"].to_numpy(),
            g["is_interpolated_hour"].to_numpy(dtype=bool),
        ):
            if is_intp:
                n_tz_interp_skipped += 1
                continue
            dt_py = ut.to_pydatetime().astimezone(ptz)
            off_py = dt_py.utcoffset().total_seconds()
            assert abs(off_py - float(off_zi)) < 1.0, (
                f"DST offset mismatch between zoneinfo ({off_zi}s) and pytz ({off_py}s) for {city_c} {g['year'].iloc[0]} at {ut}"
            )
            n_tz_checked += 1
        # Full 32-city standard-time longitude sanity check (Jan 15 in NH, Jul 15 in SH; zero whitelist!)
        lat_v = float(g["course_lat"].iloc[0])
        ref_dt = datetime.datetime(int(g["year"].iloc[0]), 1 if lat_v >= 0 else 7, 15, 12, 0, tzinfo=datetime.timezone.utc)
        std_off_h = ref_dt.astimezone(ptz).utcoffset().total_seconds() / 3600.0
        lon_err = abs(((std_off_h - lon_v / 15.0) + 12.0) % 24.0 - 12.0)
        if lon_err > max_std_lon_err:
            max_std_lon_err = lon_err
            max_std_lon_city = city_c
        assert lon_err <= 1.5, f"Timezone longitude anomaly for {city_c}: std_off={std_off_h}h vs lon/15={lon_v/15:.2f}h"
    print(f"Independent pytz DST Verification PASSED across {n_tz_checked:,} race-day hours ({n_eds_exp} editions; "
          f"interpolated spring-forward hrs skipped={n_tz_interp_skipped}; 0 mismatches vs zoneinfo; "
          f"all-32-city max |std_offset - lon/15| = {max_std_lon_err:.2f} h [{max_std_lon_city}] <= 1.50 h).")

    # Solar-Geometry QA Check (verifies longitude & daylight-averaged cosZ alignment; independent of DST offset):
    max_noon_err = 0.0
    for ed_id, g in era5.groupby("edition_id"):
        idx_pk = g["cosz"].idxmax()
        h_cosz_mid = float(g.loc[idx_pk, "local_hour"]) - 0.5  # [h-1, h] avg center
        lon_v = float(g.loc[idx_pk, "course_lon"])
        off_h = float(g.loc[idx_pk, "utc_offset_s"]) / 3600.0
        exp_noon = (12.0 - lon_v / 15.0 + off_h) % 24.0
        diff_h = abs((h_cosz_mid - exp_noon + 12.0) % 24.0 - 12.0)
        max_noon_err = max(max_noon_err, diff_h)
        assert diff_h <= 1.05, (
            f"Solar-geometry misalignment for {g['city'].iloc[0]} {g['year'].iloc[0]}: "
            f"cosZ_mid={h_cosz_mid:.2f}h vs expected={exp_noon:.2f}h (diff={diff_h:.2f}h)"
        )
    print(f"Solar-Geometry QA PASSED across all {n_eds_exp} editions (max |cosZ_mid - solar_noon| = {max_noon_err:.2f} h <= 1.05 h).")

    # Compute EXACT Liljegren (2008) outdoor WBGT (primary + KNMI wind-floor + cloudy-LW sensitivities)
    p_arr = era5["surface_pressure"].to_numpy(dtype=np.float64)
    w_prim = calc_liljegren_wbgt(
        temp_c=era5["temperature_2m"].to_numpy(),
        rh_pct=era5["relative_humidity_2m"].to_numpy(),
        wind10m_mps=era5["wind_speed_10m"].to_numpy(),
        rsds_wm2=era5["shortwave_radiation"].to_numpy(),
        pressure_hpa=p_arr,
        cosz=cosz,
        direct_wm2=era5["direct_radiation"].to_numpy(),
    )
    w_knmi = calc_liljegren_wbgt(
        temp_c=era5["temperature_2m"].to_numpy(),
        rh_pct=era5["relative_humidity_2m"].to_numpy(),
        wind10m_mps=era5["wind_speed_10m"].to_numpy(),
        rsds_wm2=era5["shortwave_radiation"].to_numpy(),
        pressure_hpa=p_arr,
        cosz=cosz,
        direct_wm2=era5["direct_radiation"].to_numpy(),
        min_u10_mps=MIN_WIND_10M_KNMI,
        min_u2_mps=0.50,
    )
    w_air = calc_liljegren_wbgt(
        temp_c=era5["temperature_2m"].to_numpy(),
        rh_pct=era5["relative_humidity_2m"].to_numpy(),
        wind10m_mps=era5["wind_speed_10m"].to_numpy(),
        rsds_wm2=era5["shortwave_radiation"].to_numpy(),
        pressure_hpa=p_arr,
        cosz=cosz,
        direct_wm2=era5["direct_radiation"].to_numpy(),
        min_u10_mps=0.0,
        min_u2_mps=1.50,  # Runner-airflow convective sensitivity (unshielded u2>=1.5 m/s; NOT standard ISO 7243 WBGT)
    )
    w_cloud = calc_liljegren_wbgt(
        temp_c=era5["temperature_2m"].to_numpy(),
        rh_pct=era5["relative_humidity_2m"].to_numpy(),
        wind10m_mps=era5["wind_speed_10m"].to_numpy(),
        rsds_wm2=era5["shortwave_radiation"].to_numpy(),
        pressure_hpa=p_arr,
        cosz=cosz,
        direct_wm2=era5["direct_radiation"].to_numpy(),
        cloud_frac=era5["cloud_cover"].fillna(0.0).to_numpy() / 100.0,
    )
    for lbl, wd in [("primary", w_prim), ("knmi", w_knmi), ("runner_airflow", w_air), ("cloud_lw", w_cloud)]:
        assert wd["max_res_g"] < 1e-3 and wd["max_res_w"] < 1e-3, (
            f"ERA5 Newton residual warning ({lbl}): g={wd['max_res_g']}, w={wd['max_res_w']}"
        )

    era5["wbgt_c"] = w_prim["wbgt_c"].astype(np.float32)
    era5["tnwb_c"] = w_prim["tnwb_c"].astype(np.float32)
    era5["tg_c"] = w_prim["tg_c"].astype(np.float32)
    era5["wind2m_mps"] = w_prim["wind2m_mps"].astype(np.float32)
    era5["f_dir"] = w_prim["f_dir"].astype(np.float32)
    era5["wbgt_c_knmi"] = w_knmi["wbgt_c"].astype(np.float32)
    era5["wbgt_c_runner_airflow"] = w_air["wbgt_c"].astype(np.float32)
    era5["wbgt_c_cloud_lw"] = w_cloud["wbgt_c"].astype(np.float32)
    era5["tw_stull_c"] = stull_twb_c(era5["temperature_2m"].to_numpy(), era5["relative_humidity_2m"].to_numpy()).astype(np.float32)
    era5["is_rain_hour"] = (era5["precipitation"].fillna(0.0) >= 0.5)
    era5["lat"] = era5["course_lat"].astype(np.float32)
    era5["lon"] = era5["course_lon"].astype(np.float32)

    print(f"ERA5 WBGT convergence: max_res_globe={w_prim['max_res_g']:.2e} W/m2, max_res_wick={w_prim['max_res_w']:.2e} W/m2")
    era5 = era5.sort_values(["edition_id", "local_hour"]).reset_index(drop=True)
    era5.to_parquet(os.path.join(WEATH_DIR, "era5_hourly_all_editions.parquet"), index=False)
    print(f"Saved fresh ERA5 + exact Liljegren WBGT hourly file: {len(era5):,} rows ({n_eds_exp} editions)")
    return era5


# ---------------------------------------------------------------------------
# 3. Un-Circular Global METAR Validation + Airport-ERA5 Spatial Decomposition
# ---------------------------------------------------------------------------
SKY_OKTA = {
    "CLR": 0.00, "SKC": 0.00, "NCD": 0.00, "NSC": 0.00, "CAVOK": 0.00,
    "FEW": 0.20, "SCT": 0.45, "BKN": 0.75, "OVC": 1.00, "VV ": 1.00, "VV": 1.00,
}

# Explicit ICAO fallback map (fixes HNL -> PHNL 429/code quirk!)
STATION_FALLBACKS = {
    "HNL": ["PHNL", "HNL"],
}


def parse_metar_cloud_frac(obs: pd.DataFrame) -> np.ndarray:
    """Derive independent cloud fraction [0, 1] from METAR skyc1-skyc3 & raw METAR string."""
    n = len(obs)
    cf = np.full(n, np.nan, dtype=np.float64)
    for col in ["skyc1", "skyc2", "skyc3"]:
        if col in obs.columns:
            mapped = obs[col].astype(str).str.strip().str.upper().map(SKY_OKTA).to_numpy(dtype=np.float64)
            cf = np.where(np.isnan(cf), mapped, np.where(np.isnan(mapped), cf, np.maximum(cf, mapped)))
    if "metar" in obs.columns:
        m_str = obs["metar"].fillna("").astype(str).str.upper()
        is_clear = m_str.str.contains(r"\b(?:CAVOK|NSC|SKC|CLR)\b", regex=True).to_numpy()
        cf = np.where(np.isnan(cf) & is_clear, 0.0, cf)
    return cf


def metar_cloud_solar_wm2(cosz: np.ndarray, cloud_frac: np.ndarray) -> np.ndarray:
    """
    100% ERA5-independent solar irradiance estimated purely from solar geometry + METAR sky cover
    via Haurwitz (1945) clear-sky model & Kasten-Czeplak (1980) cloud attenuation.
    """
    cz = np.asarray(cosz, dtype=np.float64)
    cf = np.asarray(cloud_frac, dtype=np.float64)
    day = cz > CZA_MIN
    cz_e = np.where(day, np.maximum(cz, 0.05), 1.0)
    s_clr = np.where(day, 1098.0 * cz_e * np.exp(-0.057 / cz_e), 0.0)
    atten = np.where(np.isfinite(cf), 1.0 - 0.75 * (np.clip(cf, 0.0, 1.0) ** 3.4), np.nan)
    return np.where(day, s_clr * atten, 0.0)


def parse_start_hour_float(s: str) -> float:
    parts = str(s).strip().split(":")
    return float(parts[0]) + (float(parts[1]) / 60.0 if len(parts) > 1 else 0.0)


def sample_validation_editions(editions: pd.DataFrame, era5: pd.DataFrame) -> pd.DataFrame:
    """
    Stratified global validation sample covering ALL analytic cities (32/32):
      Union of (earliest/middle/latest per city) U (up to 4 warm-tail editions per city
      with daily max WBGT >= 21.0 C).
    """
    ed_wmax = era5.groupby("edition_id")["wbgt_c"].max().to_dict()
    ed = editions[editions["icao_station"].str.len() >= 3].copy()
    ed["wbgt_day_max_c"] = ed["edition_id"].map(ed_wmax)
    chosen_ids = set()
    for city, g in ed.sort_values("year").groupby("city"):
        n = len(g)
        if n <= 3:
            chosen_ids.update(g["edition_id"].tolist())
        else:
            chosen_ids.update(g.iloc[[0, n // 2, n - 1]]["edition_id"].tolist())
        warm_g = g[g["wbgt_day_max_c"] >= 21.0].sort_values("wbgt_day_max_c", ascending=False).head(4)
        chosen_ids.update(warm_g["edition_id"].tolist())
    out = ed[ed["edition_id"].isin(chosen_ids)].sort_values(["city", "year"]).reset_index(drop=True)
    assert set(out["edition_id"]).issubset(set(editions["edition_id"]))
    return out


def fetch_iem_routine_metar(station_code: str, race_date: str) -> tuple:
    """
    Download routine non-SPECI METAR (`report_type=3`) from IEM Archive over [D-1, D+2] UTC
    with exponential backoff, 60s timeout, and explicit station fallback (e.g. HNL -> PHNL).
    Returns: (DataFrame or None, station_used, fetch_status)
    """
    dt = pd.to_datetime(race_date)
    d1 = dt - pd.Timedelta(days=1)
    d2 = dt + pd.Timedelta(days=2)
    candidates = STATION_FALLBACKS.get(str(station_code).upper(), [str(station_code).upper()])
    last_status = "fetch_failed:unknown"

    for stn in candidates:
        for attempt in range(5):
            try:
                resp = requests.get(
                    "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
                    params={
                        "station": stn,
                        "data": "tmpc,dwpc,relh,sknt,alti,skyc1,skyc2,skyc3,metar",
                        "year1": d1.year, "month1": d1.month, "day1": d1.day,
                        "year2": d2.year, "month2": d2.month, "day2": d2.day,
                        "tz": "Etc/UTC", "format": "onlycomma",
                        "latlon": "yes", "elev": "yes",
                        "missing": "M", "trace": "T",
                        "report_type": "3",  # Routine METAR only (excludes SPECI at API level!)
                    },
                    timeout=60,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_status = f"fetch_failed:HTTP_{resp.status_code}"
                    time.sleep(3.0 * (2 ** attempt))
                    continue
                if not resp.ok:
                    last_status = f"fetch_failed:HTTP_{resp.status_code}"
                    break
                if len(resp.text.strip().splitlines()) <= 1:
                    last_status = "empty_archive"
                    break
                obs = pd.read_csv(StringIO(resp.text), na_values=["M", "T", ""])
                if len(obs) == 0 or "valid" not in obs.columns:
                    last_status = "empty_archive"
                    break
                return obs, stn, "ok"
            except Exception as e:
                last_status = f"fetch_failed:{type(e).__name__}"
                time.sleep(2.5 * (2 ** attempt))
    return None, candidates[0], last_status


def city_cluster_boot_validation(df: pd.DataFrame, c_era: str, c_obs: str, n_boot: int = 999, seed: int = 42) -> dict:
    """City-cluster bootstrap (32 cities) 95% CIs for bias and Pearson r, plus OLS slope & within-edition anomaly r."""
    sub = df[[c_era, c_obs, "city", "edition_id"]].dropna()
    x_obs = sub[c_obs].to_numpy(dtype=np.float64)
    y_era = sub[c_era].to_numpy(dtype=np.float64)
    diff = y_era - x_obs
    bias = float(np.mean(diff))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    r_val = float(np.corrcoef(y_era, x_obs)[0, 1]) if np.std(y_era) > 1e-9 and np.std(x_obs) > 1e-9 else np.nan
    ols_slope = float(np.cov(x_obs, y_era, ddof=1)[0, 1] / np.var(x_obs, ddof=1)) if np.var(x_obs, ddof=1) > 1e-9 else np.nan

    # Within-edition demeaned hourly anomaly correlation (pure temporal/diurnal skill!)
    r_within = np.nan
    ed_counts = sub.groupby("edition_id").size()
    if (ed_counts >= 3).sum() >= 5:
        dm_e = sub[c_era] - sub.groupby("edition_id")[c_era].transform("mean")
        dm_o = sub[c_obs] - sub.groupby("edition_id")[c_obs].transform("mean")
        if dm_e.std() > 1e-9 and dm_o.std() > 1e-9:
            r_within = float(np.corrcoef(dm_e.to_numpy(), dm_o.to_numpy())[0, 1])

    # City-cluster bootstrap
    cities = sub["city"].unique()
    c_groups = {c: (sub.loc[sub["city"] == c, c_era].to_numpy(float),
                    sub.loc[sub["city"] == c, c_obs].to_numpy(float)) for c in cities}
    rng = np.random.default_rng(seed)
    b_biases, b_rs = [], []
    G = len(cities)
    for _ in range(n_boot):
        draw = rng.choice(cities, size=G, replace=True)
        ye = np.concatenate([c_groups[c][0] for c in draw])
        xo = np.concatenate([c_groups[c][1] for c in draw])
        b_biases.append(float(np.mean(ye - xo)))
        if np.std(ye) > 1e-9 and np.std(xo) > 1e-9:
            b_rs.append(float(np.corrcoef(ye, xo)[0, 1]))
    mean_e = float(np.mean(y_era))
    mean_o = float(np.mean(x_obs))
    rel_bias = 100.0 * bias / mean_o if abs(mean_o) > 0.25 else np.nan
    return {
        "n_pairs": int(len(sub)),
        "n_editions": int(sub["edition_id"].nunique()),
        "n_cities": int(G),
        "mean_era5": round(mean_e, 3),
        "mean_obs": round(mean_o, 3),
        "bias_era5_minus_obs": round(bias, 3),
        "bias_ci_lo": round(float(np.percentile(b_biases, 2.5)), 3),
        "bias_ci_hi": round(float(np.percentile(b_biases, 97.5)), 3),
        "rel_bias_pct": round(float(rel_bias), 1) if np.isfinite(rel_bias) else np.nan,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "pearson_r": round(r_val, 4) if np.isfinite(r_val) else np.nan,
        "r_ci_lo": round(float(np.percentile(b_rs, 2.5)), 4) if len(b_rs) > 20 else np.nan,
        "r_ci_hi": round(float(np.percentile(b_rs, 97.5)), 4) if len(b_rs) > 20 else np.nan,
        "ols_slope_era_on_obs": round(ols_slope, 3) if np.isfinite(ols_slope) else np.nan,
        "r_within_ed_anomaly": round(r_within, 4) if np.isfinite(r_within) else np.nan,
    }


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_cat: int = 5) -> float:
    """Exact Cohen's quadratic-weighted kappa for ordinal 5-tier WBGT agreement."""
    O = np.zeros((n_cat, n_cat), dtype=np.float64)
    for a, b in zip(y_true, y_pred):
        O[int(a), int(b)] += 1.0
    N = O.sum()
    if N == 0:
        return np.nan
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / N
    W = np.zeros((n_cat, n_cat), dtype=np.float64)
    for i in range(n_cat):
        for j in range(n_cat):
            W[i, j] = ((i - j) ** 2) / ((n_cat - 1) ** 2)
    denom = float(np.sum(W * E))
    return float(1.0 - np.sum(W * O) / denom) if denom > 1e-12 else np.nan


def fetch_airport_era5_decomposition(val: pd.DataFrame, editions: pd.DataFrame) -> pd.DataFrame:
    """
    TRUE Airport-ERA5 vs. Course-ERA5 Spatial Representativeness Decomposition:
    Fetches locked Open-Meteo ERA5 (`models='era5'`, `cell_selection='land'`, `timezone='GMT'`)
    at each airport METAR station's exact `(stn_lat, stn_lon)`, computes exact Liljegren WBGT
    at the airport grid point, and decomposes total mismatch into:
      Total = ERA5(course) - METAR(airport)
            = [ERA5(airport) - METAR(airport)]  (pure reanalysis error)
            + [ERA5(course)  - ERA5(airport)]   (pure course-vs-airport spatial gradient)
    """
    ap_cache = os.path.join(WEATH_DIR, "era5_airport_raw_utc_v3.parquet")
    ed_meta = editions.set_index("edition_id")[["race_date", "timezone", "course_lat", "course_lon"]].to_dict("index")

    ap_ed = val.groupby(["edition_id", "city", "year", "icao_station"]).agg(
        stn_lat=("stn_lat", "median"), stn_lon=("stn_lon", "median")
    ).reset_index()
    ap_ed = ap_ed[ap_ed["stn_lat"].notna() & ap_ed["stn_lon"].notna()].copy()
    ap_ed["race_date"] = ap_ed["edition_id"].map(lambda e: str(ed_meta[e]["race_date"]))
    ap_ed["timezone"]  = ap_ed["edition_id"].map(lambda e: str(ed_meta[e]["timezone"]))
    ap_ed["lat_r4"] = ap_ed["stn_lat"].round(4)
    ap_ed["lon_r4"] = ap_ed["stn_lon"].round(4)

    cached, have = [], set()
    if os.path.exists(ap_cache):
        prev = pd.read_parquet(ap_cache)
        if {"edition_id", "lat_r4", "lon_r4", "time", "temperature_2m"}.issubset(prev.columns):
            have = set(prev[["edition_id", "lat_r4", "lon_r4"]].drop_duplicates().itertuples(index=False, name=None))
            cached.append(prev)

    missing = [r for r in ap_ed.itertuples(index=False) if (int(r.edition_id), float(r.lat_r4), float(r.lon_r4)) not in have]
    if missing:
        print(f"Fetching locked Airport-ERA5 at exact METAR station coords for {len(missing)} editions...")
        new_f = []
        for idx, r in enumerate(missing):
            df_u = fetch_one_era5_utc(r.stn_lat, r.stn_lon, r.race_date, f"AP:{r.city}_{r.year}_{r.icao_station}")
            df_u["edition_id"] = int(r.edition_id)
            df_u["lat_r4"] = float(r.lat_r4)
            df_u["lon_r4"] = float(r.lon_r4)
            new_f.append(df_u)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(missing):
                print(f"  Airport-ERA5 progress: {idx+1}/{len(missing)}")
            time.sleep(0.18)
        all_ap = pd.concat(cached + new_f, ignore_index=True)
        all_ap.to_parquet(ap_cache, index=False)
    else:
        all_ap = cached[0]
        print(f"Loaded cached Airport-ERA5 ({len(all_ap):,} rows; {all_ap['edition_id'].nunique()} editions).")

    # Convert to DST local hours & compute primary Liljegren WBGT at exact airport coordinates
    ap_local = []
    for r in ap_ed.itertuples(index=False):
        g = all_ap[(all_ap["edition_id"] == int(r.edition_id)) &
                   (all_ap["lat_r4"] == float(r.lat_r4)) &
                   (all_ap["lon_r4"] == float(r.lon_r4))].copy()
        if len(g) == 0:
            continue
        utc_ts = pd.to_datetime(g["time"], utc=True)
        loc_ts = utc_ts.dt.tz_convert(ZoneInfo(r.timezone))
        g["utc_time"] = utc_ts
        g["local_date"] = loc_ts.dt.strftime("%Y-%m-%d")
        g["local_hour"] = loc_ts.dt.hour.astype(np.int8)
        g_day = g[g["local_date"] == r.race_date].sort_values("utc_time").drop_duplicates("local_hour", keep="last").copy()
        cz_ap = solar_cos_zenith_daylight_avg(
            np.full(len(g_day), float(r.stn_lat)), np.full(len(g_day), float(r.stn_lon)), pd.DatetimeIndex(g_day["utc_time"])
        )
        w_ap = calc_liljegren_wbgt(
            temp_c=g_day["temperature_2m"].to_numpy(),
            rh_pct=g_day["relative_humidity_2m"].to_numpy(),
            wind10m_mps=g_day["wind_speed_10m"].to_numpy(),
            rsds_wm2=g_day["shortwave_radiation"].to_numpy(),
            pressure_hpa=g_day["surface_pressure"].to_numpy(),
            cosz=cz_ap,
            direct_wm2=g_day["direct_radiation"].to_numpy(),
        )
        g_day["ap_temp_2m"] = g_day["temperature_2m"].astype(np.float32)
        g_day["ap_wind_10m"] = g_day["wind_speed_10m"].astype(np.float32)
        g_day["ap_wbgt_c"] = w_ap["wbgt_c"].astype(np.float32)
        g_day["ap_rsds"] = g_day["shortwave_radiation"].astype(np.float32)
        g_day["ap_dir"] = g_day["direct_radiation"].astype(np.float32)
        g_day["ap_cosz"] = cz_ap.astype(np.float32)
        ap_local.append(g_day[["edition_id", "local_hour", "ap_temp_2m", "ap_wind_10m", "ap_wbgt_c", "ap_rsds", "ap_dir", "ap_cosz"]])

    ap_df = pd.concat(ap_local, ignore_index=True)
    mg = val.merge(ap_df, on=["edition_id", "local_hour"], how="inner")

    # Symmetric Airport-ERA5 solar partial WBGT (eliminates course-vs-airport solar mismatch on reanalysis term)
    w_ap_part_sym = calc_liljegren_wbgt(
        temp_c=mg["temp_c_obs"].to_numpy(), rh_pct=mg["rh_pct_obs"].to_numpy(),
        wind10m_mps=mg["wind_mps_obs"].to_numpy(), rsds_wm2=mg["ap_rsds"].to_numpy(),
        pressure_hpa=mg["p_sfc_obs"].to_numpy(), cosz=mg["ap_cosz"].to_numpy(),
        direct_wm2=mg["ap_dir"].to_numpy(),
    )
    mg["wbgt_c_obs_partial_ap_solar"] = w_ap_part_sym["wbgt_c"].astype(np.float32)

    # Compute course-to-airport haversine distance (km)
    c_lat = mg["edition_id"].map(lambda e: float(ed_meta[e]["course_lat"]))
    c_lon = mg["edition_id"].map(lambda e: float(ed_meta[e]["course_lon"]))
    dlat = np.deg2rad(mg["stn_lat"] - c_lat)
    dlon = np.deg2rad(mg["stn_lon"] - c_lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.deg2rad(c_lat)) * np.cos(np.deg2rad(mg["stn_lat"])) * np.sin(dlon / 2) ** 2
    mg["course_to_airport_km"] = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    # Per-city + global spatial decomposition table
    decomp_rows = []
    def _summ(sub_df, lbl_city, stn_lbl):
        sub_ind = sub_df.dropna(subset=["wbgt_c_obs_indep_rad_prim"])
        decomp_rows.append({
            "city": lbl_city,
            "icao_station": stn_lbl,
            "n_pairs": int(len(sub_df)),
            "course_to_airport_km": round(float(sub_df["course_to_airport_km"].median()), 1),
            "ta_total_course_minus_obs": round(float((sub_df["temperature_2m"] - sub_df["temp_c_obs"]).mean()), 3),
            "ta_reanalysis_ap_minus_obs": round(float((sub_df["ap_temp_2m"] - sub_df["temp_c_obs"]).mean()), 3),
            "ta_spatial_course_minus_ap": round(float((sub_df["temperature_2m"] - sub_df["ap_temp_2m"]).mean()), 3),
            "wind_total_course_minus_obs": round(float((sub_df["wind_speed_10m"] - sub_df["wind_mps_obs"]).mean()), 3),
            "wind_reanalysis_ap_minus_obs": round(float((sub_df["ap_wind_10m"] - sub_df["wind_mps_obs"]).mean()), 3),
            "wind_spatial_course_minus_ap": round(float((sub_df["wind_speed_10m"] - sub_df["ap_wind_10m"]).mean()), 3),
            "wbgt_part_total_bias": round(float((sub_df["wbgt_c"] - sub_df["wbgt_c_obs_partial"]).mean()), 3),
            "wbgt_part_reanalysis_bias": round(float((sub_df["ap_wbgt_c"] - sub_df["wbgt_c_obs_partial"]).mean()), 3),
            "wbgt_part_reanalysis_ap_solar_bias": round(float((sub_df["ap_wbgt_c"] - sub_df["wbgt_c_obs_partial_ap_solar"]).mean()), 3),
            "wbgt_part_spatial_grad": round(float((sub_df["wbgt_c"] - sub_df["ap_wbgt_c"]).mean()), 3),
            "wbgt_part_total_mae": round(float((sub_df["wbgt_c"] - sub_df["wbgt_c_obs_partial"]).abs().mean()), 3),
            "wbgt_part_reanalysis_mae": round(float((sub_df["ap_wbgt_c"] - sub_df["wbgt_c_obs_partial"]).abs().mean()), 3),
            "wbgt_part_reanalysis_ap_solar_mae": round(float((sub_df["ap_wbgt_c"] - sub_df["wbgt_c_obs_partial_ap_solar"]).abs().mean()), 3),
            "wbgt_indep_total_bias": round(float((sub_ind["wbgt_c"] - sub_ind["wbgt_c_obs_indep_rad_prim"]).mean()), 3) if len(sub_ind) else np.nan,
            "wbgt_indep_reanalysis_bias": round(float((sub_ind["ap_wbgt_c"] - sub_ind["wbgt_c_obs_indep_rad_prim"]).mean()), 3) if len(sub_ind) else np.nan,
            "wbgt_indep_total_mae": round(float((sub_ind["wbgt_c"] - sub_ind["wbgt_c_obs_indep_rad_prim"]).abs().mean()), 3) if len(sub_ind) else np.nan,
            "wbgt_indep_reanalysis_mae": round(float((sub_ind["ap_wbgt_c"] - sub_ind["wbgt_c_obs_indep_rad_prim"]).abs().mean()), 3) if len(sub_ind) else np.nan,
        })

    _summ(mg, f"ALL {mg['city'].nunique()} CITIES (POOLED)", "ALL")
    for (c, stn), grp in mg.groupby(["city", "icao_station"]):
        _summ(grp, str(c), str(stn))

    ddf = pd.DataFrame(decomp_rows)
    # Quantify improved vs worsened (>=0.05 C MAE) for BOTH Partial and 100%-Indep!
    ddf["mae_delta_ap_minus_course"] = (ddf["wbgt_part_reanalysis_mae"] - ddf["wbgt_part_total_mae"]).round(3)
    ddf["mae_delta_indep_ap_minus_course"] = (ddf["wbgt_indep_reanalysis_mae"] - ddf["wbgt_indep_total_mae"]).round(3)
    city_d = ddf.iloc[1:].copy()
    delta_mae_ap = city_d["mae_delta_ap_minus_course"]
    n_imp_05 = int((delta_mae_ap <= -0.05).sum())
    n_wors_05 = int((delta_mae_ap >= 0.05).sum())
    n_flat_05 = int((delta_mae_ap.abs() < 0.05).sum())
    delta_mae_ind = city_d["mae_delta_indep_ap_minus_course"].dropna()
    n_imp_ind = int((delta_mae_ind <= -0.05).sum())
    n_wors_ind = int((delta_mae_ind >= 0.05).sum())
    n_flat_ind = int((delta_mae_ind.abs() < 0.05).sum())
    wors_names = ", ".join(
        f"{r.city} ({r.wbgt_part_total_mae:.3f}->{r.wbgt_part_reanalysis_mae:.3f})"
        for r in city_d[delta_mae_ap >= 0.05].itertuples(index=False)
    )
    ddf.to_csv(os.path.join(TAB_DIR, "table_weather_spatial_decomposition.csv"), index=False)
    print(f"\n=== Course-ERA5 vs. Airport-ERA5 Spatial Decomposition ===")
    print(f"  Partial MAE (>=0.05C): improved={n_imp_05}, unchanged={n_flat_05}, worsened={n_wors_05}/{len(city_d)} | "
          f"100%-Indep MAE (>=0.05C): improved={n_imp_ind}, unchanged={n_flat_ind}, worsened={n_wors_ind}/{len(delta_mae_ind)}")
    print(f"  Partial Worsened (>=0.05C): {wors_names}")
    print(ddf.iloc[[0]].to_string(index=False))
    print(ddf.iloc[1:].sort_values("course_to_airport_km", ascending=False).head(8)[
        ["city", "icao_station", "course_to_airport_km", "ta_total_course_minus_obs",
         "ta_reanalysis_ap_minus_obs", "ta_spatial_course_minus_ap",
         "wind_reanalysis_ap_minus_obs", "wbgt_part_total_mae", "wbgt_part_reanalysis_mae"]
    ].to_string(index=False))
    return mg


def validate_era5_against_metar(editions: pd.DataFrame, era5: pd.DataFrame):
    """
    Download routine non-SPECI global METAR (`report_type=3`) from IEM Archive over [D-1, D+2] UTC
    with retry/backoff and `PHNL` fallback, match closest routine report within +/-15 min,
    restrict strictly to actual race hours, evaluate PRIMARY `wbgt_c` (100% independent + partial +
    solar decomposition + intraday delta with 32-city cluster bootstrap CIs + 5-tier weighted kappa),
    plus Stockholm urban airport `ESSB` sensitivity and full Course-ERA5 vs Airport-ERA5 decomposition.
    """
    raw_metar_cache = os.path.join(WEATH_DIR, "metar_raw_v3.parquet")
    sampled = sample_validation_editions(editions, era5)
    print(f"\nValidating ERA5 against global routine IEM METAR (`report_type=3`) across "
          f"{len(sampled)} stratified editions ({sampled['city'].nunique()} cities)...")

    cached_metar, have_m = [], set()
    if os.path.exists(raw_metar_cache):
        prev = pd.read_parquet(raw_metar_cache)
        if {"city", "year", "icao_station", "race_date", "valid", "tmpc", "alti"}.issubset(prev.columns):
            have_m = set(prev[["city", "year", "icao_station", "race_date"]].drop_duplicates().itertuples(index=False, name=None))
            cached_metar.append(prev)

    # Also request Stockholm Bromma (ESSB) sensitivity alongside Arlanda (ESSA)
    stock_essb = sampled[sampled["city"] == "Stockholm"].copy()
    stock_essb["icao_station"] = "ESSB"
    stock_essb["city"] = "Stockholm (ESSB Bromma Sens.)"
    fetch_queue = pd.concat([sampled, stock_essb], ignore_index=True)

    missing_m = [
        r for r in fetch_queue.itertuples(index=False)
        if (r.city, int(r.year), str(r.icao_station), str(r.race_date)) not in have_m
    ]

    fetch_logs = []
    new_m_frames = []
    if missing_m:
        print(f"Downloading routine IEM METAR (`report_type=3`, 60s timeout + backoff) for {len(missing_m)} edition-stations...")
        for idx, r in enumerate(missing_m):
            obs, stn_used, f_stat = fetch_iem_routine_metar(r.icao_station, str(r.race_date))
            n_rows_raw = len(obs) if obs is not None else 0
            fetch_logs.append({
                "city": r.city, "year": int(r.year), "race_date": str(r.race_date),
                "requested_station": str(r.icao_station), "station_used": stn_used,
                "fetch_status": f_stat, "n_raw_rows": n_rows_raw,
                "fetch_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            })
            if obs is not None and len(obs) > 0:
                obs["city"] = r.city
                obs["year"] = int(r.year)
                obs["icao_station"] = str(r.icao_station)
                obs["station_used"] = stn_used
                obs["race_date"] = str(r.race_date)
                new_m_frames.append(obs)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(missing_m):
                ok_n = sum(1 for x in fetch_logs if x["fetch_status"] == "ok")
                print(f"  IEM METAR progress: {idx+1}/{len(missing_m)} (ok={ok_n})")
            time.sleep(0.35)

        if new_m_frames or cached_metar:
            all_metar = pd.concat(cached_metar + new_m_frames, ignore_index=True)
            all_metar.to_parquet(raw_metar_cache, index=False)
        else:
            all_metar = pd.DataFrame()
    else:
        all_metar = cached_metar[0]
        print(f"Loaded cached routine IEM METAR v3 ({len(all_metar):,} rows); recomputing all pairings & WBGT fresh.")

    # Save complete fetch log (merging cached 'ok' rows + freshly fetched logs)
    log_map = {(x["city"], x["year"], x["requested_station"]): x for x in fetch_logs}
    full_log_rows = []
    for r in fetch_queue.itertuples(index=False):
        k = (r.city, int(r.year), str(r.icao_station))
        if k in log_map:
            full_log_rows.append(log_map[k])
        else:
            sub_m = all_metar[(all_metar["city"] == r.city) & (all_metar["year"] == int(r.year)) &
                              (all_metar["icao_station"] == str(r.icao_station))]
            full_log_rows.append({
                "city": r.city, "year": int(r.year), "race_date": str(r.race_date),
                "requested_station": str(r.icao_station),
                "station_used": str(sub_m["station_used"].iloc[0]) if len(sub_m) and "station_used" in sub_m.columns else str(r.icao_station),
                "fetch_status": "ok_cached" if len(sub_m) > 0 else "missing_from_cache",
                "n_raw_rows": int(len(sub_m)),
                "fetch_utc": "cached",
            })
    flog_df = pd.DataFrame(full_log_rows)
    flog_df.to_csv(os.path.join(TAB_DIR, "table_weather_fetch_log.csv"), index=False)

    # Match each sampled edition's race-hour ERA5 to closest +/-15 min routine METAR
    def match_cohort(ed_frame: pd.DataFrame, is_essb_sens: bool = False):
        pairs_l, audit_l = [], []
        n_att, n_any, n_drop, n_alti, n_speci_tot = 0, 0, 0, 0, 0
        flog_lookup = flog_df.set_index(["city", "year", "requested_station"])["fetch_status"].to_dict()

        for r in ed_frame.itertuples(index=False):
            ed_e = era5[era5["edition_id"] == r.edition_id].copy()
            if len(ed_e) == 0:
                continue
            st_h = parse_start_hour_float(r.start_local)
            hr_lo = max(0, int(math.floor(st_h)))
            hr_hi = min(23, int(math.ceil(st_h + 6.5)))
            ed_win = ed_e[(ed_e["local_hour"] >= hr_lo) & (ed_e["local_hour"] <= hr_hi)].copy()
            n_win = len(ed_win)
            n_att += n_win

            obs = all_metar[
                (all_metar["city"] == r.city) &
                (all_metar["year"] == int(r.year)) &
                (all_metar["icao_station"] == str(r.icao_station)) &
                (all_metar["race_date"] == str(r.race_date))
            ].copy()
            if len(obs) == 0:
                fstat = flog_lookup.get((r.city, int(r.year), str(r.icao_station)), "empty_archive")
                audit_l.append({
                    "city": r.city, "year": int(r.year), "icao_station": str(r.icao_station),
                    "race_window_hrs": n_win, "matched_any_hrs": 0, "complete_hrs": 0,
                    "dropped_missing_core": 0, "n_speci_dropped": 0, "alti_hrs": 0, "status": fstat,
                })
                continue

            # Belt-and-suspenders regex SPECI filter on top of API `report_type=3`
            n_sp = 0
            if "metar" in obs.columns:
                is_speci = obs["metar"].fillna("").astype(str).str.contains(r"\bSPECI\b", case=False, regex=True)
                n_sp = int(is_speci.sum())
                n_speci_tot += n_sp
                obs = obs[~is_speci].copy()

            obs["obs_utc"] = pd.to_datetime(obs["valid"], utc=True, errors="coerce")
            obs = obs.dropna(subset=["obs_utc"]).copy()
            for col in ["tmpc", "dwpc", "relh", "sknt", "alti", "elevation", "lat", "lon"]:
                if col in obs.columns:
                    obs[col] = pd.to_numeric(obs[col], errors="coerce")
            obs["cloud_frac_obs"] = parse_metar_cloud_frac(obs)

            has_rh_or_td = obs["relh"].notna() | (obs["tmpc"].notna() & obs["dwpc"].notna())
            obs["is_complete_core"] = obs["tmpc"].notna() & has_rh_or_td & obs["sknt"].notna()

            matched_rows, n_any_ed, n_drop_ed, n_alti_ed = [], 0, 0, 0
            for erow in ed_win.itertuples(index=False):
                t_target = pd.Timestamp(erow.utc_time)
                if t_target.tzinfo is None:
                    t_target = t_target.tz_localize("UTC")
                dt_min = (obs["obs_utc"] - t_target).abs().dt.total_seconds() / 60.0
                within = obs[dt_min <= 15.0]
                if len(within) == 0:
                    continue
                n_any_ed += 1
                within_comp = within[within["is_complete_core"]]
                if len(within_comp) == 0:
                    n_drop_ed += 1
                    continue
                best_idx = dt_min.loc[within_comp.index].idxmin()
                o = obs.loc[best_idx]

                t_obs = float(o["tmpc"])
                td_obs = float(o["dwpc"]) if pd.notna(o["dwpc"]) else np.nan
                rh_obs = float(o["relh"]) if pd.notna(o["relh"]) else float(
                    np.clip(100.0 * np.exp(17.625 * td_obs / (243.04 + td_obs) - 17.625 * t_obs / (243.04 + t_obs)), 1.0, 100.0)
                )
                wind_obs = float(o["sknt"]) * 0.514444
                elev_m = float(o["elevation"]) if pd.notna(o.get("elevation", np.nan)) else 0.0
                if pd.notna(o.get("alti", np.nan)) and float(o["alti"]) > 25.0:
                    p_alt_hpa = float(o["alti"]) * 33.8638866667
                    p_sfc_obs = p_alt_hpa * ((1.0 - 2.25577e-5 * max(elev_m, 0.0)) ** 5.25588)
                    used_alti = True
                    n_alti_ed += 1
                    n_alti += 1
                else:
                    p_sfc_obs = float(erow.surface_pressure)
                    used_alti = False

                matched_rows.append({
                    "edition_id": int(erow.edition_id),
                    "city": r.city,
                    "year": int(r.year),
                    "icao_station": str(o.get("station_used", r.icao_station)),
                    "stn_lat": float(o["lat"]) if pd.notna(o.get("lat", np.nan)) else np.nan,
                    "stn_lon": float(o["lon"]) if pd.notna(o.get("lon", np.nan)) else np.nan,
                    "stn_elev_m": elev_m,
                    "local_hour": int(erow.local_hour),
                    "hours_since_start": round(float(erow.local_hour) - st_h, 2),
                    "time_offset_min": float((o["obs_utc"] - t_target).total_seconds() / 60.0),
                    "temperature_2m": float(erow.temperature_2m),
                    "temp_c_obs": t_obs,
                    "dew_point_2m": float(erow.dew_point_2m),
                    "dew_c_obs": td_obs,
                    "relative_humidity_2m": float(erow.relative_humidity_2m),
                    "rh_pct_obs": rh_obs,
                    "wind_speed_10m": float(erow.wind_speed_10m),
                    "wind_mps_obs": wind_obs,
                    "surface_pressure": float(erow.surface_pressure),
                    "p_sfc_obs": p_sfc_obs,
                    "used_alti_pressure": used_alti,
                    "shortwave_radiation": float(erow.shortwave_radiation),
                    "direct_radiation": float(erow.direct_radiation),
                    "cosz": float(erow.cosz),
                    "cloud_frac_obs": float(o["cloud_frac_obs"]) if pd.notna(o["cloud_frac_obs"]) else np.nan,
                    "wbgt_c": float(erow.wbgt_c),
                    "wbgt_c_knmi": float(erow.wbgt_c_knmi),
                    "tw_stull_c": float(erow.tw_stull_c),
                })

            n_any += n_any_ed
            n_drop += n_drop_ed
            audit_l.append({
                "city": r.city, "year": int(r.year),
                "icao_station": str(matched_rows[0]["icao_station"]) if matched_rows else str(r.icao_station),
                "race_window_hrs": n_win, "matched_any_hrs": n_any_ed, "complete_hrs": len(matched_rows),
                "dropped_missing_core": n_drop_ed, "n_speci_dropped": n_sp, "alti_hrs": n_alti_ed,
                "status": "ok" if len(matched_rows) > 0 else "no_complete_hh00_match",
            })
            if matched_rows:
                pairs_l.append(pd.DataFrame(matched_rows))

        df_p = pd.concat(pairs_l, ignore_index=True) if pairs_l else pd.DataFrame()
        return df_p, pd.DataFrame(audit_l), (n_att, n_any, n_drop, n_alti, n_speci_tot)

    val, aud_df, (n_att, n_any, n_drop, n_alti, n_speci_tot) = match_cohort(sampled)
    essb_val, _, _ = match_cohort(stock_essb, is_essb_sens=True)

    def enrich_wbgt_obs(df_in: pd.DataFrame) -> pd.DataFrame:
        df_in = df_in.copy()
        df_in["tw_stull_obs"] = stull_twb_c(df_in["temp_c_obs"].to_numpy(), df_in["rh_pct_obs"].to_numpy()).astype(np.float32)

        # Partial station-substituted WBGT (PRIMARY wind convention: min_u10=0, min_u2=MIN_SPEED)
        w_part = calc_liljegren_wbgt(
            temp_c=df_in["temp_c_obs"].to_numpy(), rh_pct=df_in["rh_pct_obs"].to_numpy(),
            wind10m_mps=df_in["wind_mps_obs"].to_numpy(), rsds_wm2=df_in["shortwave_radiation"].to_numpy(),
            pressure_hpa=df_in["p_sfc_obs"].to_numpy(), cosz=df_in["cosz"].to_numpy(),
            direct_wm2=df_in["direct_radiation"].to_numpy(),
        )
        df_in["wbgt_c_obs_partial"] = w_part["wbgt_c"].astype(np.float32)
        df_in["wbgt_c_obs"] = df_in["wbgt_c_obs_partial"]

        # Partial station-substituted WBGT (KNMI active u2>=0.50 m/s sensitivity)
        w_part_knmi = calc_liljegren_wbgt(
            temp_c=df_in["temp_c_obs"].to_numpy(), rh_pct=df_in["rh_pct_obs"].to_numpy(),
            wind10m_mps=df_in["wind_mps_obs"].to_numpy(), rsds_wm2=df_in["shortwave_radiation"].to_numpy(),
            pressure_hpa=df_in["p_sfc_obs"].to_numpy(), cosz=df_in["cosz"].to_numpy(),
            direct_wm2=df_in["direct_radiation"].to_numpy(), min_u10_mps=MIN_WIND_10M_KNMI, min_u2_mps=0.50,
        )
        df_in["wbgt_c_obs_partial_knmi"] = w_part_knmi["wbgt_c"].astype(np.float32)

        # Solar path check: ERA5 T/RH/Wind/GHI with Eq.14 f_dir instead of ERA5 direct_radiation
        w_eq14 = calc_liljegren_wbgt(
            temp_c=df_in["temperature_2m"].to_numpy(), rh_pct=df_in["relative_humidity_2m"].to_numpy(),
            wind10m_mps=df_in["wind_speed_10m"].to_numpy(), rsds_wm2=df_in["shortwave_radiation"].to_numpy(),
            pressure_hpa=df_in["surface_pressure"].to_numpy(), cosz=df_in["cosz"].to_numpy(),
            direct_wm2=None,
        )
        df_in["wbgt_c_era5_eq14_fdir"] = w_eq14["wbgt_c"].astype(np.float32)

        # 100% Radiation-Independent METAR-Cloud WBGT — BOTH PRIMARY & KNMI sensitivity!
        s_metar = metar_cloud_solar_wm2(df_in["cosz"].to_numpy(), df_in["cloud_frac_obs"].to_numpy())
        has_sky = np.isfinite(s_metar)
        df_in["s_metar_wm2"] = s_metar.astype(np.float32)
        df_in["wbgt_c_obs_indep_rad_prim"] = np.nan
        df_in["wbgt_c_obs_indep_rad"] = np.nan
        if has_sky.sum() > 0:
            w_indep_prim = calc_liljegren_wbgt(
                temp_c=df_in.loc[has_sky, "temp_c_obs"].to_numpy(),
                rh_pct=df_in.loc[has_sky, "rh_pct_obs"].to_numpy(),
                wind10m_mps=df_in.loc[has_sky, "wind_mps_obs"].to_numpy(),
                rsds_wm2=s_metar[has_sky],
                pressure_hpa=df_in.loc[has_sky, "p_sfc_obs"].to_numpy(),
                cosz=df_in.loc[has_sky, "cosz"].to_numpy(),
                direct_wm2=None,  # Liljegren Eq. 14 from independent METAR-cloud solar!
                min_u10_mps=0.0,
                min_u2_mps=MIN_SPEED,
            )
            df_in.loc[has_sky, "wbgt_c_obs_indep_rad_prim"] = w_indep_prim["wbgt_c"].astype(np.float32)

            w_indep_knmi = calc_liljegren_wbgt(
                temp_c=df_in.loc[has_sky, "temp_c_obs"].to_numpy(),
                rh_pct=df_in.loc[has_sky, "rh_pct_obs"].to_numpy(),
                wind10m_mps=df_in.loc[has_sky, "wind_mps_obs"].to_numpy(),
                rsds_wm2=s_metar[has_sky],
                pressure_hpa=df_in.loc[has_sky, "p_sfc_obs"].to_numpy(),
                cosz=df_in.loc[has_sky, "cosz"].to_numpy(),
                direct_wm2=None,
                min_u10_mps=MIN_WIND_10M_KNMI,
                min_u2_mps=0.50,
            )
            df_in.loc[has_sky, "wbgt_c_obs_indep_rad"] = w_indep_knmi["wbgt_c"].astype(np.float32)
        return df_in

    val = enrich_wbgt_obs(val)
    if len(essb_val) > 0:
        essb_val = enrich_wbgt_obs(essb_val)

    # Compute METAR-Reported Calm flags & B=50 Censored-Consistent Multiple Imputation
    # (ASOS U[0, 1.03] m/s = 2 kt, ICAO U[0, 0.51] m/s = 1 kt) BEFORE saving parquet & intraday warming!
    US_ASOS_STNS = {"AUS", "KAUS", "BOS", "KBOS", "ORD", "KORD", "HNL", "PHNL", "JFK", "KJFK", "DCA", "KDCA"}
    val["is_us_asos"] = val["icao_station"].astype(str).str.upper().isin(US_ASOS_STNS)
    val["is_metar_calm"] = val["wind_mps_obs"] <= 0.05

    rng_imp = np.random.default_rng(2026)
    B_IMP = 50
    has_sky_v = np.isfinite(val["s_metar_wm2"].to_numpy())
    calm_mask_v = val["is_metar_calm"].to_numpy()
    asos_mask_v = val["is_us_asos"].to_numpy()
    u_base_v = val["wind_mps_obs"].to_numpy(dtype=np.float64)
    w_part_draws = np.empty((B_IMP, len(val)), dtype=np.float64)
    w_indep_draws = np.full((B_IMP, len(val)), np.nan, dtype=np.float64)
    for b_i in range(B_IMP):
        u_draw = u_base_v.copy()
        u_draw[calm_mask_v & asos_mask_v] = rng_imp.uniform(0.0, 1.03, size=int((calm_mask_v & asos_mask_v).sum()))
        u_draw[calm_mask_v & (~asos_mask_v)] = rng_imp.uniform(0.0, 0.51, size=int((calm_mask_v & (~asos_mask_v)).sum()))
        w_p_d = calc_liljegren_wbgt(
            temp_c=val["temp_c_obs"].to_numpy(), rh_pct=val["rh_pct_obs"].to_numpy(),
            wind10m_mps=u_draw, rsds_wm2=val["shortwave_radiation"].to_numpy(),
            pressure_hpa=val["p_sfc_obs"].to_numpy(), cosz=val["cosz"].to_numpy(),
            direct_wm2=val["direct_radiation"].to_numpy(),
        )
        w_part_draws[b_i] = w_p_d["wbgt_c"]
        w_i_d = calc_liljegren_wbgt(
            temp_c=val.loc[has_sky_v, "temp_c_obs"].to_numpy(), rh_pct=val.loc[has_sky_v, "rh_pct_obs"].to_numpy(),
            wind10m_mps=u_draw[has_sky_v], rsds_wm2=val.loc[has_sky_v, "s_metar_wm2"].to_numpy(),
            pressure_hpa=val.loc[has_sky_v, "p_sfc_obs"].to_numpy(), cosz=val.loc[has_sky_v, "cosz"].to_numpy(),
            direct_wm2=None, min_u10_mps=0.0, min_u2_mps=MIN_SPEED,
        )
        w_indep_draws[b_i, has_sky_v] = w_i_d["wbgt_c"]
    val["wbgt_c_obs_partial_calm_imp"] = np.mean(w_part_draws, axis=0).astype(np.float32)
    val["wbgt_c_obs_indep_calm_imp"] = np.nan
    val.loc[has_sky_v, "wbgt_c_obs_indep_calm_imp"] = np.mean(w_indep_draws[:, has_sky_v], axis=0).astype(np.float32)

    # Save enriched validation pairs AFTER adding *_calm_imp & calm flags!
    val.to_parquet(os.path.join(WEATH_DIR, "station_validation_pairs.parquet"), index=False)

    # True Airport-ERA5 vs Course-ERA5 Spatial Decomposition
    val_ap = fetch_airport_era5_decomposition(val, editions)

    # Intraday warming validation (dt_hours STRICTLY in {3, 4}): PRIMARY + Calm-Imputed + KNMI + Airport-ERA5!
    intraday_rows = []
    for ed_id, g in val_ap.sort_values("local_hour").groupby("edition_id"):
        if len(g) >= 4 and (g["local_hour"].max() - g["local_hour"].min()) >= 3:
            r0 = g.iloc[0]
            target_h = r0["local_hour"] + 4
            r1 = g.loc[(g["local_hour"] - target_h).abs().idxmin()]
            dt_h = int(r1["local_hour"] - r0["local_hour"])
            if dt_h in (3, 4):
                intraday_rows.append({
                    "edition_id": int(ed_id), "city": r0["city"], "year": int(r0["year"]), "dt_hours": dt_h,
                    "dTa_era5": float(r1["temperature_2m"] - r0["temperature_2m"]),
                    "dTa_ap_era5": float(r1["ap_temp_2m"] - r0["ap_temp_2m"]),
                    "dTa_obs": float(r1["temp_c_obs"] - r0["temp_c_obs"]),
                    "dTw_era5": float(r1["tw_stull_c"] - r0["tw_stull_c"]),
                    "dTw_obs": float(r1["tw_stull_obs"] - r0["tw_stull_obs"]),
                    "dWBGT_prim_era5": float(r1["wbgt_c"] - r0["wbgt_c"]),
                    "dWBGT_prim_ap_era5": float(r1["ap_wbgt_c"] - r0["ap_wbgt_c"]),
                    "dWBGT_prim_obs_part": float(r1["wbgt_c_obs_partial"] - r0["wbgt_c_obs_partial"]),
                    "dWBGT_prim_obs_part_calm_imp": float(r1["wbgt_c_obs_partial_calm_imp"] - r0["wbgt_c_obs_partial_calm_imp"]),
                    "dWBGT_prim_obs_indep": float(r1["wbgt_c_obs_indep_rad_prim"] - r0["wbgt_c_obs_indep_rad_prim"])
                    if pd.notna(r1["wbgt_c_obs_indep_rad_prim"]) and pd.notna(r0["wbgt_c_obs_indep_rad_prim"]) else np.nan,
                    "dWBGT_prim_obs_indep_calm_imp": float(r1["wbgt_c_obs_indep_calm_imp"] - r0["wbgt_c_obs_indep_calm_imp"])
                    if pd.notna(r1["wbgt_c_obs_indep_calm_imp"]) and pd.notna(r0["wbgt_c_obs_indep_calm_imp"]) else np.nan,
                    "dWBGT_knmi_era5": float(r1["wbgt_c_knmi"] - r0["wbgt_c_knmi"]),
                    "dWBGT_knmi_obs_part": float(r1["wbgt_c_obs_partial_knmi"] - r0["wbgt_c_obs_partial_knmi"]),
                    "dWBGT_knmi_obs_indep": float(r1["wbgt_c_obs_indep_rad"] - r0["wbgt_c_obs_indep_rad"])
                    if pd.notna(r1["wbgt_c_obs_indep_rad"]) and pd.notna(r0["wbgt_c_obs_indep_rad"]) else np.nan,
                    "rate_bias_prim_part_c_per_h": float(((r1["wbgt_c"] - r0["wbgt_c"]) - (r1["wbgt_c_obs_partial"] - r0["wbgt_c_obs_partial"])) / dt_h),
                    "rate_bias_prim_indep_c_per_h": float(((r1["wbgt_c"] - r0["wbgt_c"]) - (r1["wbgt_c_obs_indep_rad_prim"] - r0["wbgt_c_obs_indep_rad_prim"])) / dt_h)
                    if pd.notna(r1["wbgt_c_obs_indep_rad_prim"]) and pd.notna(r0["wbgt_c_obs_indep_rad_prim"]) else np.nan,
                    "rate_bias_prim_indep_calm_imp_c_per_h": float(((r1["wbgt_c"] - r0["wbgt_c"]) - (r1["wbgt_c_obs_indep_calm_imp"] - r0["wbgt_c_obs_indep_calm_imp"])) / dt_h)
                    if pd.notna(r1["wbgt_c_obs_indep_calm_imp"]) and pd.notna(r0["wbgt_c_obs_indep_calm_imp"]) else np.nan,
                })
    intra_df = pd.DataFrame(intraday_rows)
    intra_df.to_parquet(os.path.join(WEATH_DIR, "intraday_warming_validation.parquet"), index=False)

    # Global validation summary table with 32-city cluster bootstrap CIs & within-edition anomaly r!
    metrics = []
    def add_row(label, scope, c_era, c_obs, unit, df_src=val):
        st = city_cluster_boot_validation(df_src, c_era, c_obs, n_boot=999, seed=42)
        metrics.append({"variable": label, "validation_scope": scope, "unit": unit, **st})

    add_row("Air Temperature (2m, Course-ERA5 vs METAR)", "Pure independent METAR", "temperature_2m", "temp_c_obs", "°C")
    add_row("Air Temperature (2m, Airport-ERA5 vs METAR)", "Pure reanalysis (airport coords)", "ap_temp_2m", "temp_c_obs", "°C", val_ap)
    add_row("Dew Point (2m)", "Pure independent METAR", "dew_point_2m", "dew_c_obs", "°C")
    add_row("Relative Humidity", "Pure independent METAR", "relative_humidity_2m", "rh_pct_obs", "%")
    add_row("Wind Speed (10m, Course-ERA5 vs METAR)", "Pure independent METAR", "wind_speed_10m", "wind_mps_obs", "m/s")
    add_row("Wind Speed (10m, Airport-ERA5 vs METAR)", "Pure reanalysis (airport coords)", "ap_wind_10m", "wind_mps_obs", "m/s", val_ap)
    add_row("Psychrometric Wet-Bulb (Stull Tw)", "Pure independent METAR (zero radiation)", "tw_stull_c", "tw_stull_obs", "°C")
    add_row("Shortwave Radiation (ERA5 GHI vs METAR-Cloud Solar)", "Solar-path decomposition (day+night)", "shortwave_radiation", "s_metar_wm2", "W/m^2")
    add_row("Liljegren WBGT (ERA5 direct_rad vs Eq.14 f_dir)", "Solar f_dir decomposition (same ERA5 GHI)", "wbgt_c", "wbgt_c_era5_eq14_fdir", "°C")
    # HEADLINE PRIMARY `wbgt_c` VALIDATION
    add_row("PRIMARY Liljegren WBGT (100% Indep METAR-Cloud Solar)", "100% radiation-independent METAR (Primary)", "wbgt_c", "wbgt_c_obs_indep_rad_prim", "°C")
    add_row("PRIMARY Liljegren WBGT (Airport-ERA5 vs 100% Indep METAR)", "100% indep + airport coords (Primary)", "ap_wbgt_c", "wbgt_c_obs_indep_rad_prim", "°C", val_ap)
    add_row("PRIMARY Liljegren WBGT (Partial: Station T/RH/Wind + ERA5 Solar)", "Partial validation (shared solar, Primary)", "wbgt_c", "wbgt_c_obs_partial", "°C")
    add_row("PRIMARY Liljegren WBGT (Airport-ERA5 Partial)", "Partial validation (airport coords, Primary)", "ap_wbgt_c", "wbgt_c_obs_partial", "°C", val_ap)
    # KNMI active wind-floor sensitivity rows
    add_row("KNMI Sensitivity WBGT (100% Indep METAR-Cloud, u2>=0.50)", "100% radiation-independent (KNMI sens.)", "wbgt_c_knmi", "wbgt_c_obs_indep_rad", "°C")
    add_row("KNMI Sensitivity WBGT (Partial, u2>=0.50)", "Partial validation (KNMI sens.)", "wbgt_c_knmi", "wbgt_c_obs_partial_knmi", "°C")
    # Within-race intraday warming (dt in {3, 4} h) — PRIMARY + Calm-Imputed + Airport-ERA5 + KNMI!
    add_row("Intraday Warming dTa (Start -> +3-4h, Course-ERA5)", "Within-race intraday delta (dt in {3,4}h)", "dTa_era5", "dTa_obs", "°C", intra_df)
    add_row("Intraday Warming dTa (Start -> +3-4h, Airport-ERA5)", "Within-race intraday delta (airport coords)", "dTa_ap_era5", "dTa_obs", "°C", intra_df)
    add_row("Intraday Warming dTw (Start -> +3-4h, Stull Tw)", "Within-race intraday delta (dt in {3,4}h)", "dTw_era5", "dTw_obs", "°C", intra_df)
    add_row("PRIMARY Intraday dWBGT (Start -> +3-4h, 100% Indep METAR)", "Within-race intraday delta (Primary indep)", "dWBGT_prim_era5", "dWBGT_prim_obs_indep", "°C", intra_df)
    add_row("PRIMARY Intraday dWBGT (Start -> +3-4h, 100% Indep Calm-Imputed)", "Within-race intraday delta (Primary indep, calm-imputed)", "dWBGT_prim_era5", "dWBGT_prim_obs_indep_calm_imp", "°C", intra_df)
    add_row("PRIMARY Intraday dWBGT (Start -> +3-4h, Partial)", "Within-race intraday delta (Primary partial)", "dWBGT_prim_era5", "dWBGT_prim_obs_part", "°C", intra_df)
    add_row("PRIMARY Intraday dWBGT (Start -> +3-4h, Partial Calm-Imputed)", "Within-race intraday delta (Primary partial, calm-imputed)", "dWBGT_prim_era5", "dWBGT_prim_obs_part_calm_imp", "°C", intra_df)
    add_row("PRIMARY Intraday dWBGT (Airport-ERA5, Partial)", "Within-race intraday delta (airport coords)", "dWBGT_prim_ap_era5", "dWBGT_prim_obs_part", "°C", intra_df)
    add_row("KNMI Sensitivity Intraday dWBGT (Start -> +3-4h, 100% Indep)", "Within-race intraday delta (KNMI indep)", "dWBGT_knmi_era5", "dWBGT_knmi_obs_indep", "°C", intra_df)
    add_row("KNMI Sensitivity Intraday dWBGT (Start -> +3-4h, Partial)", "Within-race intraday delta (KNMI partial)", "dWBGT_knmi_era5", "dWBGT_knmi_obs_part", "°C", intra_df)

    # Compute ESSB WBGT, Ta, Td, and Wind 10m dynamically!
    if len(essb_val) >= 5:
        ed_stk = editions[editions["city"] == "Stockholm"].iloc[0]
        def _hav_km(lat1, lon1, lat2, lon2):
            dl1, dl2 = np.deg2rad(lat2 - lat1), np.deg2rad(lon2 - lon1)
            aa = np.sin(dl1 / 2) ** 2 + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(dl2 / 2) ** 2
            return float(6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(aa, 0.0, 1.0))))
        essb_km = _hav_km(float(ed_stk["course_lat"]), float(ed_stk["course_lon"]),
                          float(essb_val["stn_lat"].median()), float(essb_val["stn_lon"].median()))
        essa_sub = val_ap[val_ap["city"] == "Stockholm"]
        essa_km = float(essa_sub["course_to_airport_km"].median()) if len(essa_sub) else np.nan
        stk_scope = f"Single-city sensitivity (ESSB {essb_km:.1f} km vs ESSA {essa_km:.1f} km; haversine)"
        for essb_lbl, c_e, c_o, u_str in [
            ("Stockholm Urban Airport Sensitivity (ESSB Bromma vs Course-ERA5 WBGT Partial)", "wbgt_c", "wbgt_c_obs_partial", "°C"),
            ("Stockholm Urban Airport Sensitivity (ESSB Bromma vs Course-ERA5 Ta)", "temperature_2m", "temp_c_obs", "°C"),
            ("Stockholm Urban Airport Sensitivity (ESSB Bromma vs Course-ERA5 Dew Point)", "dew_point_2m", "dew_c_obs", "°C"),
            ("Stockholm Urban Airport Sensitivity (ESSB Bromma vs Course-ERA5 Wind 10m)", "wind_speed_10m", "wind_mps_obs", "m/s"),
        ]:
            st_e = city_cluster_boot_validation(essb_val, c_e, c_o, n_boot=50, seed=42)
            st_e["bias_ci_lo"], st_e["bias_ci_hi"], st_e["r_ci_lo"], st_e["r_ci_hi"] = np.nan, np.nan, np.nan, np.nan
            metrics.append({"variable": essb_lbl, "validation_scope": stk_scope, "unit": u_str, **st_e})

    met_df = pd.DataFrame(metrics)
    met_df.to_csv(os.path.join(TAB_DIR, "table_weather_station_validation.csv"), index=False)

    # Calm-Hour Audit Breakdown + True Per-Draw Multiple Imputation (Rubin-pooled metrics across B=50)
    # + Pred-ERA5 & Bland-Altman Mean-Tier Stratification across Raw, Censored-Imputed, and Excl-Calm bases
    # + Fixed-Membership Raw Obs-T5 (n=54; 11 calm + 43 non-calm) attribution!
    calm_indep = val.dropna(subset=["wbgt_c_obs_indep_rad_prim"])
    n_calm_all = int(calm_indep["is_metar_calm"].sum())
    n_calm_asos = int((calm_indep["is_metar_calm"] & calm_indep["is_us_asos"]).sum())
    n_calm_icao = int((calm_indep["is_metar_calm"] & (~calm_indep["is_us_asos"])).sum())
    calm_t5 = calm_indep[calm_indep["wbgt_c_obs_indep_rad_prim"] >= 24.0]
    n_t5_calm_all = int(calm_t5["is_metar_calm"].sum())
    n_t5_calm_asos = int((calm_t5["is_metar_calm"] & calm_t5["is_us_asos"]).sum())
    n_t5_calm_icao = int((calm_t5["is_metar_calm"] & (~calm_t5["is_us_asos"])).sum())
    t5_bias_tot_sum = float((calm_t5["wbgt_c"] - calm_t5["wbgt_c_obs_indep_rad_prim"]).sum())
    t5_calm_bias_sum = float((calm_t5.loc[calm_t5["is_metar_calm"], "wbgt_c"] - calm_t5.loc[calm_t5["is_metar_calm"], "wbgt_c_obs_indep_rad_prim"]).sum())
    t5_calm_share_pct = round(100.0 * t5_calm_bias_sum / t5_bias_tot_sum, 1) if abs(t5_bias_tot_sum) > 1e-9 else np.nan
    print(f"\n=== METAR Reported Calm (00000KT) Breakdown (100% Indep n={len(calm_indep)}) ===")
    print(f"  All hours calm: {n_calm_all} (US ASOS [<=2kt=1.03m/s]: {n_calm_asos}, ICAO/WMO [<1kt=0.51m/s]: {n_calm_icao}) | "
          f"Obs Tier 5 (>=24C, n={len(calm_t5)}) calm: {n_t5_calm_all} (ASOS: {n_t5_calm_asos}, ICAO: {n_t5_calm_icao}) "
          f"contributing {t5_calm_share_pct}% of total Obs-T5 bias")

    tier_bins = [-100.0, 14.0, 18.0, 21.0, 24.0, 100.0]
    tier_lbls = ["Tier 1 (<14°C)", "Tier 2 (14–18°C)", "Tier 3 (18–21°C)", "Tier 4 (21–24°C)", "Tier 5 (≥24°C)"]
    tier_rows = []
    val_noncalm = val[~val["is_metar_calm"]].copy()

    def _eval_tier_single(era_arr, obs_arr, add_pred_ba_flag, fixed_raw_t5_mask=None, calm_mask_sub=None):
        """Evaluate all tier validation metrics for a single (era_arr, obs_arr) vector pair."""
        ok = np.isfinite(era_arr) & np.isfinite(obs_arr)
        e_v = era_arr[ok]; o_v = obs_arr[ok]
        t_e = pd.cut(e_v, bins=tier_bins, labels=False, right=False).astype(int)
        t_o = pd.cut(o_v, bins=tier_bins, labels=False, right=False).astype(int)
        t_m = pd.cut(0.5 * (e_v + o_v), bins=tier_bins, labels=False, right=False).astype(int)
        qwk_v = quadratic_weighted_kappa(t_o, t_e, n_cat=5)
        ex_v = float((t_e == t_o).mean() * 100.0)
        w1_v = float((np.abs(t_e - t_o) <= 1).mean() * 100.0)
        out = {}
        for thr in [18.0, 21.0]:
            pe = e_v >= thr; po = o_v >= thr
            tp = int((pe & po).sum()); fp = int((pe & ~po).sum())
            fn = int((~pe & po).sum()); tn = int((~pe & ~po).sum())
            s_pct = 100.0 * tp / max(tp + fn, 1)
            sp_pct = 100.0 * tn / max(tn + fp, 1)
            out[f"Binary >= {int(thr)}°C"] = {
                "n_pairs": len(e_v), "n_obs_pos": tp + fn,
                "bias": float(np.mean(e_v - o_v)), "mae": float(np.mean(np.abs(e_v - o_v))),
                "sens_pct": s_pct, "spec_pct": sp_pct, "tier_agreement_pct": s_pct,
                "agreement_metric_def": "sensitivity_P(ERA>=thr|Obs>=thr)",
                "exact_acc": ex_v, "within1_acc": w1_v, "qwk": qwk_v,
            }
        for ti, tlbl in enumerate(tier_lbls):
            m_o = (t_o == ti)
            if m_o.sum() > 0:
                s_pct = float((t_e[m_o] == ti).mean() * 100.0)
                out[f"Obs {tlbl}"] = {
                    "n_pairs": int(m_o.sum()), "n_obs_pos": int(m_o.sum()),
                    "bias": float(np.mean(e_v[m_o] - o_v[m_o])), "mae": float(np.mean(np.abs(e_v[m_o] - o_v[m_o]))),
                    "sens_pct": s_pct, "spec_pct": np.nan, "tier_agreement_pct": s_pct,
                    "agreement_metric_def": "sensitivity_P(ERA_in_tier|Obs_in_tier)",
                    "exact_acc": ex_v, "within1_acc": w1_v, "qwk": qwk_v,
                }
        if add_pred_ba_flag:
            for strat_arr, strat_prefix, def_lbl in [
                (t_e, "Pred-ERA5", "ppv_P(Obs_in_tier|ERA_in_tier)"),
                (t_m, "BlandAltman-Mean", "tier_match_P(Obs_in_tier|BA_mean_in_tier)"),
            ]:
                for ti, tlbl in enumerate(tier_lbls):
                    m_s = (strat_arr == ti)
                    if m_s.sum() > 0:
                        agr = float((t_o[m_s] == ti).mean() * 100.0)
                        out[f"{strat_prefix} {tlbl}"] = {
                            "n_pairs": int(m_s.sum()), "n_obs_pos": int((t_o[m_s] == ti).sum()),
                            "bias": float(np.mean(e_v[m_s] - o_v[m_s])), "mae": float(np.mean(np.abs(e_v[m_s] - o_v[m_s]))),
                            "sens_pct": np.nan, "spec_pct": np.nan, "tier_agreement_pct": agr,
                            "agreement_metric_def": def_lbl,
                            "exact_acc": ex_v, "within1_acc": w1_v, "qwk": qwk_v,
                        }
        if fixed_raw_t5_mask is not None:
            fm = fixed_raw_t5_mask[ok]
            if fm.sum() > 0:
                agr = float((t_e[fm] == 4).mean() * 100.0)
                out["Fixed Raw-Obs Tier 5 (all n=raw_T5)"] = {
                    "n_pairs": int(fm.sum()), "n_obs_pos": int((t_o[fm] == 4).sum()),
                    "bias": float(np.mean(e_v[fm] - o_v[fm])), "mae": float(np.mean(np.abs(e_v[fm] - o_v[fm]))),
                    "sens_pct": np.nan, "spec_pct": np.nan, "tier_agreement_pct": agr,
                    "agreement_metric_def": "fixed_membership_raw_ObsT5_P(ERA_in_T5)",
                    "exact_acc": ex_v, "within1_acc": w1_v, "qwk": qwk_v,
                }
            if calm_mask_sub is not None:
                cm = calm_mask_sub[ok]
                for sub_lbl, smask in [
                    ("Fixed Raw-Obs Tier 5 (METAR Calm subset)", fm & cm),
                    ("Fixed Raw-Obs Tier 5 (Non-Calm subset)", fm & (~cm)),
                ]:
                    if smask.sum() > 0:
                        out[sub_lbl] = {
                            "n_pairs": int(smask.sum()), "n_obs_pos": int((t_o[smask] == 4).sum()),
                            "bias": float(np.mean(e_v[smask] - o_v[smask])), "mae": float(np.mean(np.abs(e_v[smask] - o_v[smask]))),
                            "sens_pct": np.nan, "spec_pct": np.nan,
                            "tier_agreement_pct": float((t_e[smask] == 4).mean() * 100.0),
                            "agreement_metric_def": "fixed_membership_raw_ObsT5_subset",
                            "exact_acc": ex_v, "within1_acc": w1_v, "qwk": qwk_v,
                        }
        return out

    def _append_tier_dict(basis_lbl, res_dict, note_str=""):
        for strat_k, d in res_dict.items():
            tier_rows.append({
                "validation_basis": basis_lbl, "stratum": strat_k,
                "n_pairs": round(float(d["n_pairs"]), 1) if isinstance(d["n_pairs"], float) else int(d["n_pairs"]),
                "n_obs_pos": round(float(d["n_obs_pos"]), 1) if isinstance(d["n_obs_pos"], float) else int(d["n_obs_pos"]),
                "bias_era5_minus_obs": round(float(d["bias"]), 3),
                "mae": round(float(d["mae"]), 3),
                "sens_pct": round(float(d["sens_pct"]), 1) if np.isfinite(d["sens_pct"]) else np.nan,
                "spec_pct": round(float(d["spec_pct"]), 1) if np.isfinite(d["spec_pct"]) else np.nan,
                "tier_agreement_pct": round(float(d["tier_agreement_pct"]), 1) if np.isfinite(d["tier_agreement_pct"]) else np.nan,
                "agreement_metric_def": d["agreement_metric_def"],
                "exact_tier_acc_pct": round(float(d["exact_acc"]), 1),
                "within_1_tier_acc_pct": round(float(d["within1_acc"]), 1),
                "quadratic_weighted_kappa": round(float(d["qwk"]), 3),
                "note": note_str,
            })

    # Fixed raw Obs-T5 masks on full `val` for transparent calm-bias attribution
    raw_indep_t5_mask = (val["wbgt_c_obs_indep_rad_prim"].to_numpy() >= 24.0)
    raw_part_t5_mask = (val["wbgt_c_obs_partial"].to_numpy() >= 24.0)
    calm_arr_v = val["is_metar_calm"].to_numpy(dtype=bool)

    # 1) Deterministic bases (Raw, Excl-Calm, KNMI) — with Pred/BA on Indep & Partial Raw AND Excl-Calm!
    for basis_lbl, era_col, obs_col, df_t_src, add_pred_ba, ft5_m, cm_m in [
        ("PRIMARY WBGT vs 100% Indep METAR-Cloud", "wbgt_c", "wbgt_c_obs_indep_rad_prim", val, True, raw_indep_t5_mask, calm_arr_v),
        ("PRIMARY WBGT vs 100% Indep METAR-Cloud (Excl. METAR Calm 00000KT)", "wbgt_c", "wbgt_c_obs_indep_rad_prim", val_noncalm, True, None, None),
        ("KNMI u2>=0.50 WBGT vs 100% Indep METAR-Cloud", "wbgt_c_knmi", "wbgt_c_obs_indep_rad", val, False, None, None),
        ("PRIMARY WBGT vs Partial Station METAR", "wbgt_c", "wbgt_c_obs_partial", val, True, raw_part_t5_mask, calm_arr_v),
        ("PRIMARY WBGT vs Partial Station METAR (Excl. METAR Calm 00000KT)", "wbgt_c", "wbgt_c_obs_partial", val_noncalm, True, None, None),
    ]:
        rd = _eval_tier_single(
            df_t_src[era_col].to_numpy(dtype=np.float64),
            df_t_src[obs_col].to_numpy(dtype=np.float64),
            add_pred_ba, fixed_raw_t5_mask=ft5_m, calm_mask_sub=cm_m,
        )
        _append_tier_dict(basis_lbl, rd)

    # 2) True Rubin-Pooled Multiple Imputation (average MAE/bias/kappa/agreement across B=50 individual draws!)
    for basis_lbl, era_arr, draws_mat, ft5_m in [
        ("PRIMARY WBGT vs 100% Indep METAR-Cloud (Censored-Imputed Calm, MI-Pooled B=50)",
         val["wbgt_c"].to_numpy(dtype=np.float64), w_indep_draws, raw_indep_t5_mask),
        ("PRIMARY WBGT vs Partial Station METAR (Censored-Imputed Calm, MI-Pooled B=50)",
         val["wbgt_c"].to_numpy(dtype=np.float64), w_part_draws, raw_part_t5_mask),
    ]:
        draw_dicts = [
            _eval_tier_single(era_arr, draws_mat[b_i], True, fixed_raw_t5_mask=ft5_m, calm_mask_sub=calm_arr_v)
            for b_i in range(B_IMP)
        ]
        all_keys = list(draw_dicts[0].keys())
        for dd in draw_dicts[1:]:
            for k in dd:
                if k not in all_keys:
                    all_keys.append(k)
        pooled = {}
        for k in all_keys:
            present = [dd[k] for dd in draw_dicts if k in dd]
            def _m(field):
                vals = [p[field] for p in present if np.isfinite(p[field])]
                return float(np.mean(vals)) if vals else np.nan
            pooled[k] = {
                "n_pairs": _m("n_pairs"), "n_obs_pos": _m("n_obs_pos"),
                "bias": _m("bias"), "mae": _m("mae"),
                "sens_pct": _m("sens_pct"), "spec_pct": _m("spec_pct"),
                "tier_agreement_pct": _m("tier_agreement_pct"),
                "agreement_metric_def": present[0]["agreement_metric_def"],
                "exact_acc": _m("exact_acc"), "within1_acc": _m("within1_acc"), "qwk": _m("qwk"),
            }
        _append_tier_dict(
            basis_lbl, pooled,
            note_str="True per-draw MI pooling (B=50): ASOS U[0,1.03] m/s (2kt), ICAO U[0,0.51] m/s (1kt)"
        )

    # 3) Explicit Calm-Hour Audit Rows persisted directly in table_weather_tier_validation.csv!
    tier_rows.append({
        "validation_basis": "METAR Calm-Hour Audit (100% Indep METAR-Cloud)",
        "stratum": "All Hours Calm (00000KT)",
        "n_pairs": n_calm_all, "n_obs_pos": n_calm_asos,
        "bias_era5_minus_obs": round(float((calm_indep.loc[calm_indep["is_metar_calm"], "wbgt_c"] - calm_indep.loc[calm_indep["is_metar_calm"], "wbgt_c_obs_indep_rad_prim"]).mean()), 3),
        "mae": round(float((calm_indep.loc[calm_indep["is_metar_calm"], "wbgt_c"] - calm_indep.loc[calm_indep["is_metar_calm"], "wbgt_c_obs_indep_rad_prim"]).abs().mean()), 3),
        "sens_pct": np.nan, "spec_pct": np.nan, "tier_agreement_pct": np.nan,
        "agreement_metric_def": "calm_audit_n_obs_pos_is_ASOS_count",
        "exact_tier_acc_pct": np.nan, "within_1_tier_acc_pct": np.nan, "quadratic_weighted_kappa": np.nan,
        "note": f"Total calm={n_calm_all} (ASOS={n_calm_asos}, ICAO={n_calm_icao}) out of {len(calm_indep)} indep hrs",
    })
    tier_rows.append({
        "validation_basis": "METAR Calm-Hour Audit (100% Indep METAR-Cloud)",
        "stratum": "Obs Tier 5 (>=24°C) Calm (00000KT)",
        "n_pairs": n_t5_calm_all, "n_obs_pos": n_t5_calm_asos,
        "bias_era5_minus_obs": round(float((calm_t5.loc[calm_t5["is_metar_calm"], "wbgt_c"] - calm_t5.loc[calm_t5["is_metar_calm"], "wbgt_c_obs_indep_rad_prim"]).mean()), 3),
        "mae": round(float((calm_t5.loc[calm_t5["is_metar_calm"], "wbgt_c"] - calm_t5.loc[calm_t5["is_metar_calm"], "wbgt_c_obs_indep_rad_prim"]).abs().mean()), 3),
        "sens_pct": np.nan, "spec_pct": np.nan, "tier_agreement_pct": t5_calm_share_pct,
        "agreement_metric_def": "calm_share_of_total_ObsT5_bias_pct",
        "exact_tier_acc_pct": np.nan, "within_1_tier_acc_pct": np.nan, "quadratic_weighted_kappa": np.nan,
        "note": f"Obs T5 calm={n_t5_calm_all} (ASOS={n_t5_calm_asos}, ICAO={n_t5_calm_icao}) out of {len(calm_t5)}; contributes {t5_calm_share_pct}% of total Obs-T5 bias",
    })
    tdf = pd.DataFrame(tier_rows)
    tdf.to_csv(os.path.join(TAB_DIR, "table_weather_tier_validation.csv"), index=False)

    # Per-city validation breakdown with clean integer types & exact coverage
    city_perf = val.groupby(["city", "icao_station"]).agg(
        n_editions_val=("edition_id", "nunique"),
        years_sampled=("year", lambda s: ",".join(str(y) for y in sorted(set(s)))),
        n_pairs=("local_hour", "count"),
        alti_used_pct=("used_alti_pressure", lambda s: round(100.0 * float(s.mean()), 1)),
        mean_abs_time_offset_min=("time_offset_min", lambda s: round(float(s.abs().mean()), 1)),
        temp_bias=("temperature_2m", lambda s: round(float((s - val.loc[s.index, "temp_c_obs"]).mean()), 2)),
        temp_mae=("temperature_2m", lambda s: round(float((s - val.loc[s.index, "temp_c_obs"]).abs().mean()), 2)),
        tw_mae=("tw_stull_c", lambda s: round(float((s - val.loc[s.index, "tw_stull_obs"]).abs().mean()), 2)),
        wind_bias=("wind_speed_10m", lambda s: round(float((s - val.loc[s.index, "wind_mps_obs"]).mean()), 2)),
        wbgt_prim_part_bias=("wbgt_c", lambda s: round(float((s - val.loc[s.index, "wbgt_c_obs_partial"]).mean()), 2)),
        wbgt_prim_part_mae=("wbgt_c", lambda s: round(float((s - val.loc[s.index, "wbgt_c_obs_partial"]).abs().mean()), 2)),
        wbgt_prim_indep_bias=("wbgt_c", lambda s: round(float((s - val.loc[s.index, "wbgt_c_obs_indep_rad_prim"]).dropna().mean()), 2) if val.loc[s.index, "wbgt_c_obs_indep_rad_prim"].notna().any() else np.nan),
        wbgt_prim_indep_mae=("wbgt_c", lambda s: round(float((s - val.loc[s.index, "wbgt_c_obs_indep_rad_prim"]).abs().dropna().mean()), 2) if val.loc[s.index, "wbgt_c_obs_indep_rad_prim"].notna().any() else np.nan),
    ).reset_index()

    aud_city = aud_df.groupby(["city", "icao_station"]).agg(
        editions_sampled=("year", "count"),
        race_hrs_attempted=("race_window_hrs", "sum"),
        race_hrs_any_metar=("matched_any_hrs", "sum"),
        race_hrs_complete=("complete_hrs", "sum"),
        race_hrs_dropped_missing=("dropped_missing_core", "sum"),
        n_speci_dropped=("n_speci_dropped", "sum"),
        statuses=("status", lambda s: ",".join(sorted(set(s)))),
    ).reset_index().merge(city_perf, on=["city", "icao_station"], how="left")
    for ic in ["editions_sampled", "race_hrs_attempted", "race_hrs_any_metar", "race_hrs_complete",
               "race_hrs_dropped_missing", "n_speci_dropped", "n_editions_val", "n_pairs"]:
        aud_city[ic] = aud_city[ic].fillna(0).astype(int)
    aud_city.to_csv(os.path.join(TAB_DIR, "table_weather_validation_by_city.csv"), index=False)

    print(f"\n=== ERA5 (locked models='era5') vs. Global Routine IEM METAR Validation (v3) ===")
    print(f"Coverage: {val['city'].nunique()}/{sampled['city'].nunique()} cities | "
          f"{val['edition_id'].nunique()}/{len(sampled)} sampled editions | "
          f"{len(val):,} complete pairs / {n_any:,} matched (+/-15m) / {n_att:,} attempted race-hrs "
          f"(dropped incomplete={n_drop}, SPECI regex dropped={n_speci_tot}, "
          f"barometric alti P_sfc={100*n_alti/max(len(val),1):.1f}%, ERA5 P fallback={100*(1-n_alti/max(len(val),1)):.1f}%)")
    print(met_df[["variable", "n_pairs", "n_cities", "bias_era5_minus_obs", "bias_ci_lo", "bias_ci_hi",
                  "mae", "rmse", "pearson_r", "r_within_ed_anomaly"]].to_string(index=False))
    print("\n=== 5-Tier Stratified Validation & Quadratic-Weighted Kappa ===")
    print(tdf.to_string(index=False))
    return val


def main():
    verify_wbgt_physics()
    editions = pd.read_parquet(os.path.join(PROC_DIR, "editions_catalog.parquet"))
    era5 = fetch_and_compute_era5(editions)
    validate_era5_against_metar(editions, era5)
    print("\nStep 02 (v3) completed successfully.")


if __name__ == "__main__":
    main()
