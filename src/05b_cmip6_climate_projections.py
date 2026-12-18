"""
Step 5B: Official 5-GCM CMIP6 (SSP2-4.5 & SSP5-8.5) Marathon
Playability Projections (1995-2014 Baseline vs. 2021-2040 Near-Term & 2041-2060 Mid-Century)
with Validated Diurnal Disaggregation & Exact Liljegren (2008) Outdoor WBGT Physics.

Key implementation details:
  - Single unified `load_land_mask(source_id, member, grid)` shared identically by BOTH
    `audit_cmip6_landmask` AND `fetch_one_gcm_20yr` (zero silent `except` fallback; `is_orog`
    propagated to GFDL-ESM4 extraction; `grid_lat/grid_lon/land_metric_val` persisted in every
    per-GCM parquet and strictly asserted === `table7e_cmip6_grid_landmask_audit.csv`!).
  - Modern statutory UTC/DST rules (`datetime(2050, m, d, 12, tzinfo=ZoneInfo(tz))`) applied
    uniformly across 1995-2014 baseline and 2041-2060 projections (eliminating Mexico City's
    abolished pre-2022 UTC-5 DST offset and 2007 US/NZ rule changes!).
  - Extended NASA POWER daily fetch (2015-2025) validating LOEO downscaling against ALL observed
    race days through 2025 across 32/32 cities, exporting per-city bias & surface-pressure
    reconciliation (`table7c_downscaler_validation_by_city.csv`) that quantifies Mexico City's
    coarse ~55 km MERRA-2 orographic elevation cold bias (~746 vs 789 hPa).
  - Strict LOEO runner-duration quantiles (zero held-out edition leakage), Dynamic Mean exceedance
    metrics (`P(DynMean >=18 / >=21)`) aligned with §4's 5-tier ladder, and Daylight-Safe `-90 min`
    civil-dawn sensitivity alongside unconstrained `-90 min`!

Outputs:
  - data/weather/nasa_power_2015_2025_32cities.parquet
  - data/weather/cmip6_5gcm_20yr_deltas_v5.parquet
  - outputs/tables/table7_cmip6_playability_2050.csv
  - outputs/tables/table7b_cmip6_city_vulnerability.csv
  - outputs/tables/table7c_downscaler_validation.csv
  - outputs/tables/table7c_downscaler_validation_by_city.csv
  - outputs/tables/table7d_cmip6_global_summary.csv
  - outputs/tables/table7e_cmip6_grid_landmask_audit.csv
"""

import os
import sys
import time
import math
import requests
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import xarray as xr
import fsspec
from sklearn.metrics import cohen_kappa_score
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
wbgt_mod = import_module("02_wbgt_physics")
calc_liljegren_wbgt = wbgt_mod.calc_liljegren_wbgt
solar_cos_zenith_daylight_avg = wbgt_mod.solar_cos_zenith_daylight_avg

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR  = os.path.join(BASE_DIR, "data", "processed")
WEATH_DIR = os.path.join(BASE_DIR, "data", "weather")
TAB_DIR   = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(WEATH_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# 5 authoritative, diverse IPCC AR6 CMIP6 GCMs verified on Google Cloud Public CMIP6 bucket
GCM_SPECS = [
    ("ACCESS-CM2",    "CSIRO-ARCCSS", "r1i1p1f1", "gn"),
    ("GFDL-ESM4",     "NOAA-GFDL",    "r1i1p1f1", "gr1"),
    ("MPI-ESM1-2-LR", "MPI-M",        "r1i1p1f1", "gn"),
    ("MRI-ESM2-0",    "MRI",          "r1i1p1f1", "gn"),
    ("INM-CM5-0",     "INM",          "r1i1p1f1", "gr1"),
]
INST_FALLBACK = {
    "MPI-ESM1-2-LR": ["MPI-M", "DKRZ"],
    "ACCESS-CM2":    ["CSIRO-ARCCSS"],
    "GFDL-ESM4":     ["NOAA-GFDL"],
    "MRI-ESM2-0":    ["MRI"],
    "INM-CM5-0":     ["INM"],
}

TROPICAL_ARID_CITIES = {"Singapore", "Honolulu", "Dubai"}


def parse_start_hour_strict(start_str: str) -> float:
    parts = str(start_str).strip().split(":")
    return float(int(parts[0])) + float(int(parts[1])) / 60.0


def analytical_local_solar_profile(lat: float, lon: float, doy: int, utc_offset_h: float) -> tuple:
    """
    Compute exact 24h daylight-averaged cos(Z) and clear-sky hourly solar shape rad_frac
    for any city (lat, lon, utc_offset_h) and ANY calendar day-of-year (including shifted dates!).
    """
    ref_date = pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(doy) - 1)
    local_hrs = pd.date_range(ref_date, periods=24, freq="h")
    utc_hrs = pd.DatetimeIndex(local_hrs - pd.to_timedelta(utc_offset_h, unit="h"))
    cz = solar_cos_zenith_daylight_avg(np.full(24, lat), np.full(24, lon), utc_hrs)
    # Physical clear-sky Haurwitz hourly weight proportional to cosZ * exp(-0.057/cosZ)
    day = cz > 0.01
    cz_e = np.where(day, np.maximum(cz, 0.05), 1.0)
    wt = np.where(day, cz_e * np.exp(-0.057 / cz_e), 0.0)
    w_sum = float(wt.sum())
    rad_frac = wt / w_sum if w_sum > 0 else np.zeros(24)
    return cz, rad_frac


def compute_civil_dawn_hour(lat_deg: float, lon_deg: float, doy: int, utc_offset_h: float) -> float:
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


# ---------------------------------------------------------------------------
# 1. Load NASA POWER 1995-2014 Baseline + Fetch 2015-2025 Validation Extension
# ---------------------------------------------------------------------------
def load_nasa_power(cities: pd.DataFrame) -> pd.DataFrame:
    out_p = os.path.join(WEATH_DIR, "nasa_power_1995_2014_34cities.parquet")
    assert os.path.exists(out_p), f"Missing NASA POWER cache: {out_p}"
    df = pd.read_parquet(out_p)
    df = df[df["city"].isin(set(cities["city"]))].copy()
    assert df["city"].nunique() == len(cities), "NASA POWER city count mismatch!"
    rad_col = "rad_kwh_m2" if "rad_kwh_m2" in df.columns else "rad_mj_m2"
    med_rad = float(df[rad_col].dropna().median())
    assert 1.5 <= med_rad <= 8.5, f"Unexpected NASA POWER radiation median={med_rad:.2f} (expected kWh/m^2/day in [1.5, 8.5])"
    df["rad_kwh_m2"] = df[rad_col].astype(np.float32)
    print(f"Loaded NASA POWER 1995-2014 baseline: {len(df):,} rows ({df['city'].nunique()} cities; "
          f"verified unit = kW-hr/m^2/day, median = {med_rad:.2f} kWh/m^2/day = {med_rad*1000:.0f} Wh/m^2/day)")
    return df


def load_or_fetch_nasa_power_recent(cities: pd.DataFrame) -> pd.DataFrame:
    """
    Fetch NASA POWER daily data (2015-2025) across ALL analytic cities so LOEO downscaler validation
    covers modern race years (2005-2025, incl. Mexico City, Singapore, Auckland, Oslo, Athens, Dubai)!
    """
    out_p = os.path.join(WEATH_DIR, "nasa_power_2015_2025_32cities.parquet")
    if os.path.exists(out_p):
        df = pd.read_parquet(out_p)
        df = df[df["city"].isin(set(cities["city"]))].copy()
        if df["city"].nunique() == len(cities):
            print(f"Loaded NASA POWER 2015-2025 validation cache: {len(df):,} rows ({df['city'].nunique()} cities)")
            return df

    print(f"Fetching NASA POWER daily 2015-2025 across {len(cities)} cities for full modern LOEO validation...", flush=True)
    def _fetch_one(crow):
        url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        params = {
            "parameters": "T2M_MAX,T2M_MIN,RH2M,WS10M,ALLSKY_SFC_SW_DWN,PS",
            "community": "RE",
            "longitude": round(float(crow.lon), 4),
            "latitude": round(float(crow.lat), 4),
            "start": "20150101",
            "end": "20251231",
            "format": "JSON",
        }
        for att in range(4):
            try:
                r = requests.get(url, params=params, timeout=45)
                if r.ok:
                    prm = r.json()["properties"]["parameter"]
                    dates = sorted(prm["T2M_MAX"].keys())
                    def _clean(v):
                        return np.nan if (v is None or float(v) <= -900.0) else float(v)
                    rows = []
                    for d_s in dates:
                        rows.append({
                            "city": str(crow.city),
                            "date": pd.Timestamp(d_s),
                            "tmax_c": _clean(prm["T2M_MAX"].get(d_s)),
                            "tmin_c": _clean(prm["T2M_MIN"].get(d_s)),
                            "rh_pct": _clean(prm["RH2M"].get(d_s)),
                            "wind10m_mps": _clean(prm["WS10M"].get(d_s)),
                            "rad_kwh_m2": _clean(prm["ALLSKY_SFC_SW_DWN"].get(d_s)),
                            "ps_kpa": _clean(prm["PS"].get(d_s)),
                        })
                    return pd.DataFrame(rows)
            except Exception:
                time.sleep(2.0 * (att + 1))
        raise RuntimeError(f"Failed NASA POWER 2015-2025 fetch for {crow.city}")

    frames = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_one, crow) for crow in cities.itertuples(index=False)]
        for f in as_completed(futs):
            frames.append(f.result())
    df_rec = pd.concat(frames, ignore_index=True)
    df_rec["doy"] = df_rec["date"].dt.dayofyear.astype(np.int16)
    df_rec["month"] = df_rec["date"].dt.month.astype(np.int8)
    for fc in ["tmax_c", "tmin_c", "rh_pct", "wind10m_mps", "rad_kwh_m2", "ps_kpa"]:
        df_rec[fc] = df_rec[fc].astype(np.float32)
    df_rec.to_parquet(out_p, index=False)
    print(f"Saved NASA POWER 2015-2025 validation cache -> {out_p} ({len(df_rec):,} rows, {df_rec['city'].nunique()} cities)")
    return df_rec


# ---------------------------------------------------------------------------
# 2. Fetch 20-Year CMIP6 Multi-GCM Monthly Anomalies (with Land-Mask Check)
# ---------------------------------------------------------------------------
def resolve_gcs_zstore(source_id: str, exp_id: str, member: str, table_id: str, var_id: str, grid: str) -> str:
    activity = "CMIP" if exp_id == "historical" else "ScenarioMIP"
    for inst in INST_FALLBACK.get(source_id, [source_id]):
        prefix = f"CMIP6/{activity}/{inst}/{source_id}/{exp_id}/{member}/{table_id}/{var_id}/{grid}/"
        for att in range(5):
            try:
                r = requests.get(
                    "https://storage.googleapis.com/storage/v1/b/cmip6/o",
                    params={"prefix": prefix, "delimiter": "/"},
                    timeout=25,
                )
                if r.ok:
                    prefs = r.json().get("prefixes", [])
                    if prefs:
                        return "https://storage.googleapis.com/cmip6/" + sorted(prefs)[-1].rstrip("/")
                break
            except Exception:
                time.sleep(2.0 * (att + 1))
    return ""


def load_land_mask(source_id: str, member: str, grid: str) -> tuple:
    """
    SINGLE authoritative land-mask loader shared identically by BOTH `audit_cmip6_landmask` AND
    `fetch_one_gcm_20yr` (ZERO silent except fallback, ZERO audit-vs-extraction decoupling!).
    Loads `fx/sftlf` first; falls back ONLY to `fx/orog` when `fx/sftlf` is absent (GFDL-ESM4);
    raises RuntimeError if neither loads cleanly!
    Returns (mask_da, is_orog: bool, mask_var: str).
    """
    u_lf = resolve_gcs_zstore(source_id, "historical", member, "fx", "sftlf", grid)
    if u_lf:
        for att in range(4):
            try:
                ds = xr.open_zarr(fsspec.get_mapper(u_lf), consolidated=True)
                da = ds["sftlf"].load(); ds.close()
                return da, False, "fx/sftlf (%)"
            except Exception as e:
                if att == 3:
                    raise RuntimeError(f"CRITICAL: Failed loading fx/sftlf for {source_id}: {e}")
                time.sleep(2.0 * (att + 1))
    u_orog = resolve_gcs_zstore(source_id, "historical", member, "fx", "orog", grid)
    if not u_orog:
        raise RuntimeError(f"CRITICAL: Neither fx/sftlf nor fx/orog found for {source_id}!")
    for att in range(4):
        try:
            ds = xr.open_zarr(fsspec.get_mapper(u_orog), consolidated=True)
            da = ds["orog"].load(); ds.close()
            return da, True, "fx/orog (m)"
        except Exception as e:
            if att == 3:
                raise RuntimeError(f"CRITICAL: Failed loading fx/orog for {source_id}: {e}")
            time.sleep(2.0 * (att + 1))
    raise RuntimeError(f"CRITICAL: Unexpected fallthrough loading land mask for {source_id}!")


def get_nearest_land_latlon(ds_sample, mask_da, lat_q: float, lon_q: float, is_orog: bool = False) -> tuple:
    """
    Select nearest grid cell with land fraction sftlf >= 40% (or orog > 0.1 m for GFDL-ESM4)
    within +/-3.5 deg lat / +/-4.0 deg lon using cos(lat)-scaled spherical distance.
    Strictly asserts mask_da is not None! Returns (grid_lat, grid_lon_360, land_metric, is_fallback).
    """
    assert mask_da is not None, "CRITICAL: get_nearest_land_latlon called with mask_da=None!"
    cos_lat = max(float(np.cos(np.deg2rad(lat_q))), 0.15)
    sub = mask_da.sel(lat=slice(lat_q - 3.5, lat_q + 3.5))
    lons = sub["lon"].to_numpy()
    dlon = np.abs(((lons - lon_q + 180.0) % 360.0) - 180.0)
    lon_mask = dlon <= 4.0
    if lon_mask.any():
        sub_l = sub.isel(lon=lon_mask)
        vals = sub_l.to_numpy()
        lats_g, lons_g = np.meshgrid(sub_l["lat"].to_numpy(), sub_l["lon"].to_numpy(), indexing="ij")
        land_ok = (vals > 0.1) if is_orog else (vals >= 40.0)
        if land_ok.any():
            dlat = lats_g - lat_q
            dlon_g = (((lons_g - lon_q + 180.0) % 360.0) - 180.0) * cos_lat
            d2 = np.where(land_ok, dlat ** 2 + dlon_g ** 2, np.inf)
            i_min, j_min = np.unravel_index(np.argmin(d2), d2.shape)
            return float(lats_g[i_min, j_min]), float(lons_g[i_min, j_min]), float(vals[i_min, j_min]), False
    # Ocean-island fallback (e.g., remote mid-ocean islands without >=40% land within +/-3.5 deg)
    near_v = float(mask_da.sel(lat=lat_q, lon=lon_q, method="nearest").to_numpy())
    near_lat = float(mask_da.sel(lat=lat_q, method="nearest")["lat"].to_numpy())
    near_lon = float(mask_da.sel(lon=lon_q, method="nearest")["lon"].to_numpy())
    return near_lat, near_lon, near_v, True


def audit_cmip6_landmask(cities: pd.DataFrame):
    """
    Explicitly verify and persist land-mask grid selection + haversine city-to-grid distance (km)
    across ALL 5 GCMs x analytic cities using the EXACT SAME `load_land_mask` function used by
    `fetch_one_gcm_20yr`.
    """
    audit_path = os.path.join(TAB_DIR, "table7e_cmip6_grid_landmask_audit.csv")
    if os.path.isfile(audit_path) and os.environ.get("FORCE_GCS_LANDMASK") != "1":
        adf = pd.read_csv(audit_path)
        expected = {(spec[0], city) for spec in GCM_SPECS for city in cities["city"]}
        if (not adf["mask_loaded"].eq(True).all() or len(adf) != len(expected)
                or set(zip(adf["gcm"], adf["city"])) != expected):
            raise ValueError("Incomplete land-mask audit. Set FORCE_GCS_LANDMASK=1 to refresh from GCS.")
        print(f"Using cached land-mask audit: {len(adf)} city/GCM pairs")
        return adf

    def _hav_km(lat1, lon1, lat2, lon2):
        d1, d2 = np.deg2rad(lat2 - lat1), np.deg2rad(lon2 - lon1)
        a = np.sin(d1 / 2.0) ** 2 + np.cos(np.deg2rad(lat1)) * np.cos(np.deg2rad(lat2)) * np.sin(d2 / 2.0) ** 2
        return float(6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))
    rows = []
    for source_id, _, member, grid in GCM_SPECS:
        da, is_orog, mask_var = load_land_mask(source_id, member, grid)
        for crow in cities.itertuples(index=False):
            lat_q = float(crow.lat)
            lon_q = float(crow.lon) % 360.0
            la, lo, val, is_fb = get_nearest_land_latlon(None, da, lat_q, lon_q, is_orog=is_orog)
            lo_180 = lo if lo <= 180.0 else lo - 360.0
            dist_km = _hav_km(lat_q, float(crow.lon), la, lo_180)
            rows.append({
                "gcm": source_id, "city": crow.city,
                "city_lat": round(lat_q, 3), "city_lon": round(float(crow.lon), 3),
                "mask_source": mask_var, "mask_loaded": True,
                "grid_lat": round(la, 3), "grid_lon": round(lo_180, 3),
                "grid_dist_km": round(dist_km, 1),
                "land_metric_val": round(val, 2),
                "is_ocean_island_exception": bool(is_fb),
            })
    adf = pd.DataFrame(rows)
    assert adf["mask_loaded"].all() and adf["gcm"].nunique() == 5 and len(adf) == 5 * len(cities), "Land-mask audit assertion failed!"
    adf.to_csv(audit_path, index=False)
    exc = adf[adf["is_ocean_island_exception"]]
    n_gt150 = int((adf["grid_dist_km"] > 150.0).sum())
    print(f"Verified 5/5 GCM land-mask audit saved -> {audit_path} ({len(adf)} rows; "
          f"grid_dist_km median={adf['grid_dist_km'].median():.1f}, max={adf['grid_dist_km'].max():.1f}, >150km={n_gt150}; "
          f"ocean-island exceptions={len(exc)}: {sorted(exc['city'].unique().tolist())})")
    return adf


def extract_city_monthly_20yr(zurl: str, var_id: str, periods: list, cities: pd.DataFrame, mask_da, is_orog: bool) -> tuple:
    """Open CMIP6 Amon Zarr store ONCE, extract 20-year monthly climatologies at verified land cell + return grid coords."""
    last_err = None
    for att in range(5):
        try:
            mapper = fsspec.get_mapper(zurl)
            ds = xr.open_zarr(mapper, consolidated=True)
            y_min = min(p[1] for p in periods)
            y_max = max(p[2] for p in periods)
            yrs_all = ds["time"].dt.year
            da_all = ds[var_id].sel(time=(yrs_all >= y_min) & (yrs_all <= y_max)).load()
            ds.close()

            yrs_sub = da_all["time"].dt.year
            # Precompute land-masked (lat, lon) per city using EXACT shared mask_da & is_orog!
            city_coords = []
            for crow in cities.itertuples(index=False):
                lat_q = float(crow.lat)
                lon_q = float(crow.lon) % 360.0
                la, lo, val, is_fb = get_nearest_land_latlon(da_all, mask_da, lat_q, lon_q, is_orog=is_orog)
                city_coords.append((crow.city, la, lo, val, is_fb))

            out = {}
            for per_lbl, y0, y1 in periods:
                da_p = da_all.sel(time=(yrs_sub >= y0) & (yrs_sub <= y1))
                clim = da_p.groupby("time.month").mean("time")
                rows = []
                for cname, la, lo, val, is_fb in city_coords:
                    vals = clim.sel(lat=la, lon=lo, method="nearest").to_numpy()
                    if not np.isfinite(vals).all():
                        raise ValueError(f"NaN detected in Zarr chunk for {cname} ({var_id}, {per_lbl}) — retrying")
                    for m_i, v in enumerate(vals, start=1):
                        rows.append({"city": cname, "month": m_i, "val": float(v)})
                out[per_lbl] = pd.DataFrame(rows)
            grid_meta = pd.DataFrame([
                {
                    "city": cname,
                    "grid_lat": round(la, 3),
                    "grid_lon": round(lo if lo <= 180.0 else lo - 360.0, 3),
                    "land_metric_val": round(val, 2),
                }
                for cname, la, lo, val, _ in city_coords
            ])
            return out, grid_meta
        except Exception as e:
            last_err = e
            time.sleep(3.0 * (att + 1))
    raise RuntimeError(f"Zarr read failed ({zurl}): {last_err}")


def fetch_one_gcm_20yr(spec, cities: pd.DataFrame):
    source_id, _, member, grid = spec
    # v5 cache strictly requires persisted grid_lat, grid_lon, land_metric_val proving masked extraction!
    gcm_cache = os.path.join(WEATH_DIR, f"cmip6_gcm20yr_{source_id}_v5.parquet")
    req_cols = ["d_tmax_c", "d_tmin_c", "d_rh_pct", "grid_lat", "grid_lon", "land_metric_val"]
    if os.path.exists(gcm_cache):
        df_c = pd.read_parquet(gcm_cache)
        if all(c in df_c.columns for c in req_cols):
            df_c = df_c[df_c["city"].isin(set(cities["city"]))].copy()
            if len(df_c) == len(cities) * 12 * 4 and df_c[req_cols].notna().all().all():
                print(f"  Loaded v5 grid-verified 0-NaN 20-yr GCM {source_id} ({len(df_c)} rows)", flush=True)
                return df_c

    t0 = time.time()
    # STRICT single shared loader — ZERO silent fallback!
    mask_da, is_orog, mask_var = load_land_mask(source_id, member, grid)
    print(f"  [{source_id}] Loaded authoritative land mask ({mask_var}, is_orog={is_orog})", flush=True)

    gcm_store = {}
    grid_meta_ref = None
    fut_periods = [("Near-Term (2021–2040)", 2021, 2040), ("Mid-Century (2041–2060)", 2041, 2060)]
    for var_id in ["tasmax", "tasmin", "hurs"]:
        u_hist = resolve_gcs_zstore(source_id, "historical", member, "Amon", var_id, grid)
        u_245  = resolve_gcs_zstore(source_id, "ssp245",     member, "Amon", var_id, grid)
        u_585  = resolve_gcs_zstore(source_id, "ssp585",     member, "Amon", var_id, grid)
        if not (u_hist and u_245 and u_585):
            raise RuntimeError(f"Missing GCS Zarr for {source_id} {var_id}")
        b_dict, gm_b = extract_city_monthly_20yr(u_hist, var_id, [("base", 1995, 2014)], cities, mask_da, is_orog)
        base_df = b_dict["base"].rename(columns={"val": "base"})
        if grid_meta_ref is None:
            grid_meta_ref = gm_b
        for scen, u_fut in [("SSP2-4.5", u_245), ("SSP5-8.5", u_585)]:
            fdict, _ = extract_city_monthly_20yr(u_fut, var_id, fut_periods, cities, mask_da, is_orog)
            for per_lbl, _, _ in fut_periods:
                m = base_df.merge(fdict[per_lbl].rename(columns={"val": "fut"}), on=["city", "month"])
                m["delta"] = m["fut"] - m["base"]
                assert m["delta"].notna().all(), f"NaN delta for {source_id} {scen} {per_lbl} {var_id}"
                gcm_store[(scen, per_lbl, var_id)] = m[["city", "month", "delta"]].set_index(["city", "month"])["delta"]
        print(f"    [{source_id}] {var_id} 20-yr land-masked extraction verified 0-NaN ({time.time()-t0:.1f}s)", flush=True)

    frames = []
    for scen in ["SSP2-4.5", "SSP5-8.5"]:
        for per_lbl, _, _ in fut_periods:
            comb = pd.DataFrame({
                "d_tmax_c": gcm_store[(scen, per_lbl, "tasmax")],
                "d_tmin_c": gcm_store[(scen, per_lbl, "tasmin")],
                "d_rh_pct": gcm_store[(scen, per_lbl, "hurs")],
            }).reset_index().merge(grid_meta_ref, on="city", how="left")
            comb["gcm"] = source_id
            comb["mask_source"] = mask_var
            comb["scenario"] = scen
            comb["period"] = per_lbl
            frames.append(comb)
    out_df = pd.concat(frames, ignore_index=True)
    assert out_df[req_cols].notna().all().all(), f"Final NaN check failed for {source_id}"
    out_df.to_parquet(gcm_cache, index=False)
    print(f"  Finished & cached v5 grid-verified 20-yr GCM {source_id} in {time.time()-t0:.1f}s", flush=True)
    return out_df


def load_or_fetch_cmip6_20yr(cities: pd.DataFrame, landmask_audit: pd.DataFrame) -> pd.DataFrame:
    out_p = os.path.join(WEATH_DIR, "cmip6_5gcm_20yr_deltas_v5.parquet")
    req_cols = ["d_tmax_c", "d_tmin_c", "d_rh_pct", "grid_lat", "grid_lon", "land_metric_val"]
    deltas = None
    if os.path.exists(out_p):
        df = pd.read_parquet(out_p)
        if all(c in df.columns for c in req_cols):
            df = df[df["city"].isin(set(cities["city"]))].copy()
            if (df["city"].nunique() == len(cities) and df["gcm"].nunique() == 5 and
                    len(df) == 5 * len(cities) * 12 * 4 and df[req_cols].notna().all().all()):
                print(f"Loaded v5 grid-verified 0-NaN 20-yr CMIP6 5-GCM deltas: {len(df):,} rows (n_gcms=5)")
                deltas = df

    if deltas is None:
        print("Fetching v5 land-masked 20-year CMIP6 climatologies across all 5 GCMs...", flush=True)
        delta_rows = []
        with ProcessPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(fetch_one_gcm_20yr, spec, cities): spec[0] for spec in GCM_SPECS}
            for f in as_completed(futs):
                delta_rows.append(f.result())
        deltas = pd.concat(delta_rows, ignore_index=True)
        assert deltas["gcm"].nunique() == 5, f"Expected strictly 5 GCMs, got {deltas['gcm'].nunique()}"
        assert deltas[req_cols].notna().all().all(), "NaN in combined 5-GCM deltas!"
        deltas.to_parquet(out_p, index=False)
        print(f"Saved v5 grid-verified 0-NaN 20-yr CMIP6 5-GCM deltas: {len(deltas):,} rows", flush=True)

    # HARD ASSERT: Extracted grid coordinates & land metric MUST match table7e BIT-FOR-BIT across ALL 5x32 pairs!
    ext_g = deltas[["gcm", "city", "grid_lat", "grid_lon", "land_metric_val"]].drop_duplicates()
    chk = ext_g.merge(
        landmask_audit[["gcm", "city", "grid_lat", "grid_lon", "land_metric_val"]],
        on=["gcm", "city"], suffixes=("_ext", "_aud"), how="outer", indicator=True
    )
    assert (chk["_merge"] == "both").all(), "Mismatch in (gcm, city) pairs between deltas and table7e!"
    assert np.allclose(chk["grid_lat_ext"], chk["grid_lat_aud"], atol=1e-3), "Extracted grid_lat != table7e!"
    assert np.allclose(chk["grid_lon_ext"], chk["grid_lon_aud"], atol=1e-3), "Extracted grid_lon != table7e!"
    assert np.allclose(chk["land_metric_val_ext"], chk["land_metric_val_aud"], atol=1e-2), "Extracted land_metric != table7e!"
    print(f"  [PASS] Hard assertion verified: ALL {len(chk)} (gcm, city) extraction grid cells === table7e bit-for-bit!")
    return deltas


def smooth_and_interp_doy_deltas(deltas: pd.DataFrame) -> dict:
    """
    Apply 3-month circular moving average (0.25*prev + 0.50*curr + 0.25*next) to monthly CMIP6
    anomalies, then interpolate smoothly onto all 366 days of year!
    Returns dict[(city, gcm, scenario, period)] -> (d_tmax_366, d_tmin_366, d_rh_366).
    """
    month_mid_doy = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0, 288.5, 319.0, 349.5])
    # Wrap endpoints for periodic linear interpolation over DOY 1..366
    x_wrap = np.concatenate([[month_mid_doy[-1] - 365.0], month_mid_doy, [month_mid_doy[0] + 365.0]])
    doys = np.arange(1, 367, dtype=np.float64)

    out = {}
    for (city, gcm, scen, per), g in deltas.sort_values("month").groupby(["city", "gcm", "scenario", "period"]):
        assert len(g) == 12
        res_arrs = []
        for col in ["d_tmax_c", "d_tmin_c", "d_rh_pct"]:
            v = g[col].to_numpy(dtype=np.float64)
            # 3-month circular smoothing (reduces single-month sampling noise!)
            v_sm = 0.25 * np.roll(v, 1) + 0.50 * v + 0.25 * np.roll(v, -1)
            v_wrap = np.concatenate([[v_sm[-1]], v_sm, [v_sm[0]]])
            res_arrs.append(np.interp(doys, x_wrap, v_wrap))
        out[(city, gcm, scen, per)] = tuple(res_arrs)
    return out


# ---------------------------------------------------------------------------
# 3. Solar-Time Diurnal Profiles (DST-Invariant!) & Strict LOEO Downscaler Validation
# ---------------------------------------------------------------------------
def _periodic_interp_24(vals_24: np.ndarray, q_hours: np.ndarray) -> np.ndarray:
    """Circular linear interpolation of a 24-hour periodic curve (hours 0..23) at arbitrary q_hours in [0, 24)."""
    x_ext = np.arange(-1, 25, dtype=np.float64)
    y_ext = np.concatenate([[vals_24[-1]], vals_24, [vals_24[0]]])
    return np.interp(q_hours % 24.0, x_ext, y_ext)


def _edition_to_solar_profile(grp: pd.DataFrame, lon_deg: float) -> tuple:
    """
    Convert one edition's 24h local-clock ERA5 profile onto DST-invariant
    integer Local Solar Hours 0..23 WITHOUT midnight wrap-around artifacts!
    Fits y(h) = a + b*(h - h_mean) + sum_{k=1,2} harmonics on per-hour solar time, removes the
    synoptic linear drift b*(h - h_mean) prior to normalization, and uses per-hour utc_offset_s.
    """
    hrs = grp["local_hour"].to_numpy(dtype=np.float64)
    off_h = grp["utc_offset_s"].to_numpy(dtype=np.float64) / 3600.0
    sh = (hrs - off_h + lon_deg / 15.0) % 24.0
    th = 2.0 * np.pi * sh / 24.0
    hc = hrs - float(np.mean(hrs))
    X_dh = np.column_stack([np.ones(len(hrs)), hc, np.cos(th), np.sin(th), np.cos(2.0 * th), np.sin(2.0 * th)])

    t_v  = grp["temperature_2m"].to_numpy(dtype=np.float64)
    rh_v = grp["relative_humidity_2m"].to_numpy(dtype=np.float64)
    w_v  = grp["wind_speed_10m"].to_numpy(dtype=np.float64)

    bt  = np.linalg.lstsq(X_dh, t_v,  rcond=None)[0]
    brh = np.linalg.lstsq(X_dh, rh_v, rcond=None)[0]
    bw  = np.linalg.lstsq(X_dh, w_v,  rcond=None)[0]

    t_det  = t_v  - bt[1]  * hc
    rh_det = np.clip(rh_v - brh[1] * hc, 10.0, 100.0)
    w_det  = np.maximum(w_v - bw[1] * hc, 0.1)

    t_norm = np.clip((t_det - t_det.min()) / max(t_det.max() - t_det.min(), 1.0), 0.0, 1.0)
    rh_rat = np.clip(rh_det / max(float(rh_det.mean()), 10.0), 0.35, 1.65)
    w_rat  = np.clip(w_det  / max(float(w_det.mean()),  0.4),  0.35, 1.85)

    ord_i = np.argsort(sh)
    xs = np.concatenate([sh[ord_i] - 24.0, sh[ord_i], sh[ord_i] + 24.0])
    sol_grid = np.arange(24, dtype=np.float64)
    return (
        np.interp(sol_grid, xs, np.concatenate([t_norm[ord_i]] * 3)),
        np.interp(sol_grid, xs, np.concatenate([rh_rat[ord_i]] * 3)),
        np.interp(sol_grid, xs, np.concatenate([w_rat[ord_i]]  * 3)),
    )


def map_solar_profile_to_clock(prof_solar: dict, lon_deg: float, utc_off_h: float) -> pd.DataFrame:
    """Map a DST-invariant solar-time diurnal profile onto exact 24 local clock hours for a given UTC offset."""
    clk_grid = np.arange(24, dtype=np.float64)
    sol_for_clk = (clk_grid - utc_off_h + lon_deg / 15.0) % 24.0
    tn = _periodic_interp_24(prof_solar["t_norm"], sol_for_clk)
    rr = _periodic_interp_24(prof_solar["rh_ratio"], sol_for_clk)
    wr = _periodic_interp_24(prof_solar["wind_ratio"], sol_for_clk)
    return pd.DataFrame({"t_norm": tn, "rh_ratio": rr, "wind_ratio": wr}, index=np.arange(24))


def build_city_solar_profiles(ed_c: pd.DataFrame, era5: pd.DataFrame, exclude_eid: int = None) -> tuple:
    """
    Build DST-invariant Local Solar-Time diurnal profiles per city (and global fallback),
    optionally excluding `exclude_eid` for strict Leave-One-Edition-Out (LOEO) validation!
    """
    ed_sub = ed_c if exclude_eid is None else ed_c[ed_c["edition_id"] != exclude_eid]
    med_doy_map = ed_sub.groupby("city")["doy"].median().to_dict()
    lon_eid_map = ed_c.set_index("edition_id")["course_lon"].to_dict()
    doy_eid_map = ed_c.set_index("edition_id")["doy"].to_dict()
    era5_c = era5[era5["edition_id"] != exclude_eid] if exclude_eid is not None else era5

    all_ed_profs = {}  # eid -> (city, doy, tn, rr, wr)
    for eid, grp in era5_c.sort_values(["edition_id", "local_hour"]).groupby("edition_id", sort=False):
        eid_i = int(eid)
        if eid_i not in doy_eid_map:
            continue
        c = str(grp["city"].iloc[0])
        lon_v = float(lon_eid_map[eid_i])
        doy_v = int(doy_eid_map[eid_i])
        tn, rr, wr = _edition_to_solar_profile(grp, lon_v)
        all_ed_profs[eid_i] = (c, doy_v, tn, rr, wr)

    def _agg_profs(plist):
        tn_m = np.mean([p[2] for p in plist], axis=0)
        if tn_m.max() > tn_m.min() + 0.1:
            tn_m = (tn_m - tn_m.min()) / (tn_m.max() - tn_m.min())
        return {
            "t_norm": tn_m,
            "rh_ratio": np.mean([p[3] for p in plist], axis=0),
            "wind_ratio": np.mean([p[4] for p in plist], axis=0),
        }

    global_prof = _agg_profs(list(all_ed_profs.values()))
    city_profs = {}
    by_city = {}
    for v in all_ed_profs.values():
        by_city.setdefault(v[0], []).append(v)

    for city, plist in by_city.items():
        mdoy = med_doy_map[city]
        seas = [p for p in plist if min(abs(p[1] - mdoy), 365.0 - abs(p[1] - mdoy)) <= 35.0]
        use_p = seas if len(seas) >= 2 else plist
        raw_p = _agg_profs(use_p)
        # Pre-specified shrinkage prior w_c = n_c / (n_c + m) with m=3 toward global template for small-edition cities (n_c < 5)
        n_c = len(use_p)
        if n_c < 5:
            wc = float(n_c) / float(n_c + 3.0)
            tn_eb = wc * raw_p["t_norm"] + (1.0 - wc) * global_prof["t_norm"]
            if tn_eb.max() > tn_eb.min() + 0.1:
                tn_eb = (tn_eb - tn_eb.min()) / (tn_eb.max() - tn_eb.min())
            city_profs[city] = {
                "t_norm": tn_eb,
                "rh_ratio": wc * raw_p["rh_ratio"] + (1.0 - wc) * global_prof["rh_ratio"],
                "wind_ratio": wc * raw_p["wind_ratio"] + (1.0 - wc) * global_prof["wind_ratio"],
            }
        else:
            city_profs[city] = raw_p
    # QA audit: report every city whose detrended solar-time diurnal minimum falls outside [02, 09] h!
    bad_mins = []
    for c_k, pr_k in sorted(city_profs.items()):
        h_min = int(np.argmin(pr_k["t_norm"]))
        if not (2 <= h_min <= 9):
            bad_mins.append(f"{c_k}(min@{h_min}h)")
    if exclude_eid is None:
        print(f"  Solar-profile diurnal-minimum QA (full detrended): {len(city_profs)-len(bad_mins)}/{len(city_profs)} in [02,09] solar h"
              + (f" | documented exception(s): {', '.join(bad_mins)}" if bad_mins else " (ALL PASS!)"))
    return city_profs, global_prof


def date_utc_offset_hours(dt_series: pd.Series, tz_name: str, ref_year: int = 2050) -> np.ndarray:
    """
    Compute exact statutory local midday UTC offset (hours) under MODERN (2050) timezone/DST law
    via Python zoneinfo (eliminates abolished historical DST rules such as Mexico
    City's pre-2022 UTC-5 DST and pre-2007 US/NZ DST shifts!). Maps Feb 29 -> Feb 28 cleanly.
    """
    zi = ZoneInfo(tz_name)
    out = np.empty(len(dt_series), dtype=np.float64)
    for i, ts in enumerate(dt_series):
        m_i, d_i = int(ts.month), int(ts.day)
        if m_i == 2 and d_i == 29:
            d_i = 28
        d = datetime(ref_year, m_i, d_i, 12, 0, tzinfo=zi)
        out[i] = d.utcoffset().total_seconds() / 3600.0
    return out


def _esat_hpa_vec(temp_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapor pressure (hPa)."""
    return 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))


def eval_runner_dist_wbgt(
    t_max: np.ndarray, t_min: np.ndarray, rh_m: np.ndarray, w_m: np.ndarray,
    rad_kwh: np.ndarray, p_hpa: np.ndarray,
    prof: pd.DataFrame, cz_24: np.ndarray, rf_24: np.ndarray,
    base_start_h: float, wave_span_h: float, runner_durs_5q: np.ndarray,
    d_tmax: np.ndarray = 0.0, d_tmin: np.ndarray = 0.0, d_rh: np.ndarray = 0.0,
    return_start_t: bool = False,
) -> tuple:
    """
    Evaluate daily WBGT across the city's empirical 5-quantile recreational runner distribution
    (combining realistic wave_offset_q + projected_duration_q on a fine 15-min continuous grid!).
    Constant-dew-point Magnus-Tetens saturation approximation conserving exact 24-hour daily
    mean RH (eliminating heuristic multiplicative RH ratio drift!).
    Returns (field_mean_peak_wbgt[N_days], field_mean_dyn_wbgt[N_days], slow_p80_peak_wbgt[N_days])
    (plus start_hour_temp_c[N_days] when return_start_t=True).
    """
    tm_hi = t_max + d_tmax
    tm_lo = t_min + d_tmin
    trange = np.maximum(tm_hi - tm_lo, 1.0)
    rh_d = np.clip(rh_m + d_rh, 10.0, 99.0)
    u_d  = np.maximum(w_m, 0.3)
    # EXACT NASA POWER unit conversion: kWh/m^2/day * 1000.0 = Wh/m^2/day!
    rad_sum_wh = np.maximum(rad_kwh * 1000.0, 0.0)

    # Build 24h WBGT matrix (N_days, 24) ONCE per call -> ultra-fast, exact interpolation onto 15-min runner windows!
    tn_24 = prof["t_norm"].to_numpy(dtype=np.float64)
    wr_24 = prof["wind_ratio"].to_numpy(dtype=np.float64)

    n_d = len(tm_hi)
    # Exact 24h temperature matrix (N_days, 24) & Clausius-Clapeyron constant vapor pressure e_a_day (hPa)
    T_24 = tm_lo[:, None] + trange[:, None] * tn_24[None, :]
    es_24 = _esat_hpa_vec(T_24)
    # Closed-form constant vapor pressure conserving daily mean RH: mean_h(e_a / es(T_h)) == rh_d / 100
    ea_day = (rh_d / 100.0) / np.mean(1.0 / es_24, axis=1)
    RH_24 = np.clip(100.0 * ea_day[:, None] / es_24, 10.0, 99.0)

    wbgt_24 = np.empty((n_d, 24), dtype=np.float64)
    for h in range(24):
        T_h   = T_24[:, h]
        RH_h  = RH_24[:, h]
        u10_h = np.maximum(u_d * wr_24[h], 0.3)
        S_h   = rad_sum_wh * rf_24[h]
        cz_h  = np.full(n_d, float(cz_24[h]), dtype=np.float64)
        wbgt_24[:, h] = calc_liljegren_wbgt(T_h, RH_h, u10_h, S_h, p_hpa, cz_h)["wbgt_c"]

    # Evaluate across 5 empirical runner quantiles (q=10%, 30%, 50%, 70%, 90% -> waves 0, 0.75, 1.5, 2.25, 3)
    wave_fracs = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    q_peaks = np.empty((5, n_d), dtype=np.float64)
    q_means = np.empty((5, n_d), dtype=np.float64)
    for qi in range(5):
        r_st = base_start_h + wave_fracs[qi] * wave_span_h
        dur_h = float(runner_durs_5q[qi])
        # Fine 15-min continuous grid over [r_st, r_st + dur_h]
        n_pts = max(int(round(dur_h * 4)) + 1, 9)
        t_eval = np.clip(np.linspace(r_st, r_st + dur_h, n_pts), 0.0, 23.0)
        # Vectorized linear interp of wbgt_24 (n_d, 24) at t_eval (n_pts,)
        h_lo = np.floor(t_eval).astype(int)
        h_hi = np.minimum(h_lo + 1, 23)
        frac = (t_eval - h_lo)[None, :]  # (1, n_pts)
        w_traj = wbgt_24[:, h_lo] * (1.0 - frac) + wbgt_24[:, h_hi] * frac
        q_peaks[qi] = w_traj.max(axis=1)
        q_means[qi] = w_traj.mean(axis=1)

    if return_start_t:
        st_cl = float(np.clip(base_start_h, 0.0, 23.0))
        h0 = int(np.floor(st_cl)); h1 = min(h0 + 1, 23); f0 = st_cl - h0
        start_t = T_24[:, h0] * (1.0 - f0) + T_24[:, h1] * f0
        return q_peaks.mean(axis=0), q_means.mean(axis=0), q_peaks[4], start_t
    return q_peaks.mean(axis=0), q_means.mean(axis=0), q_peaks[4]  # mean peak, mean dyn, slow-runner (90th pct) peak


def validate_downscaler_against_era5(
    ed_c: pd.DataFrame, rec: pd.DataFrame, era5: pd.DataFrame,
    power_1995_2014: pd.DataFrame, power_2015_2025: pd.DataFrame
):
    """
    STRICT LEAVE-ONE-EDITION-OUT (LOEO) Downscaler Validation (ZERO in-sample leakage!):
      - For every held-out edition `eid`, builds BOTH the solar-time diurnal profile AND the 5-quantile
        runner-duration distribution strictly EXCLUDING `eid` (falling back to global non-`eid` profiles/
        durations for 1-edition cities such as Singapore).
      - Validates against ALL observed race days (2005-2025) using extended NASA POWER daily archives
        (covering all 32/32 cities, incl. Mexico City 2024-2025!), and exports per-city LOEO bias and
        ERA5-vs-POWER surface pressure reconciliation (`table7c_downscaler_validation_by_city.csv`)!
    """
    print("\n=== Strict Leave-One-Edition-Out (LOEO) Downscaler Validation (ERA5 + Full 2005-2025 NASA POWER) ===")
    era5_day = era5.groupby("edition_id").agg(
        tmax=("temperature_2m", "max"),
        tmin=("temperature_2m", "min"),
        rh_mean=("relative_humidity_2m", "mean"),
        w_mean=("wind_speed_10m", "mean"),
        rad_kwh=("shortwave_radiation", lambda s: float(s.sum()) / 1000.0),
        p_hpa=("surface_pressure", "mean"),
        utc_off_h=("utc_offset_s", lambda s: float(s.iloc[12]) / 3600.0),
    ).reset_index()
    m = ed_c.merge(era5_day, on="edition_id", how="inner")

    # Precompute each edition's solar profile ONCE for ultra-fast EXACT LOEO aggregation!
    lon_eid_map = ed_c.set_index("edition_id")["course_lon"].to_dict()
    doy_eid_map = ed_c.set_index("edition_id")["doy"].to_dict()
    ed_sol = {}
    for eid, grp in era5.sort_values(["edition_id", "local_hour"]).groupby("edition_id", sort=False):
        eid_i = int(eid)
        if eid_i not in doy_eid_map:
            continue
        ed_sol[eid_i] = (
            str(grp["city"].iloc[0]), int(doy_eid_map[eid_i]),
            *_edition_to_solar_profile(grp, float(lon_eid_map[eid_i]))
        )

    # Precompute LOEO runner duration quantiles excluding each held-out edition
    global_durs5 = np.percentile(rec["dur_proj_h"].to_numpy(), [10, 30, 50, 70, 90])
    city_ed_durs = {}
    for (c_nm, e_id), g_d in rec.groupby(["city", "edition_id"], observed=True)["dur_proj_h"]:
        city_ed_durs.setdefault(str(c_nm), {})[int(e_id)] = g_d.to_numpy(dtype=np.float32)

    def _get_loeo_durs5(target_eid: int, target_city: str) -> np.ndarray:
        other_arrs = [v for k, v in city_ed_durs.get(target_city, {}).items() if k != target_eid]
        if other_arrs:
            return np.percentile(np.concatenate(other_arrs), [10, 30, 50, 70, 90])
        return global_durs5

    def _get_loeo_solar_prof(target_eid: int, target_city: str, target_doy: int, use_eb: bool = True) -> dict:
        others_all = [v for k, v in ed_sol.items() if k != target_eid]
        glob_tn = np.mean([v[2] for v in others_all], axis=0)
        if glob_tn.max() > glob_tn.min() + 0.1:
            glob_tn = (glob_tn - glob_tn.min()) / (glob_tn.max() - glob_tn.min())
        glob_rh = np.mean([v[3] for v in others_all], axis=0)
        glob_wr = np.mean([v[4] for v in others_all], axis=0)

        others_city = [v for k, v in ed_sol.items() if k != target_eid and v[0] == target_city]
        if len(others_city) >= 1:
            seas = [v for v in others_city if min(abs(v[1] - target_doy), 365 - abs(v[1] - target_doy)) <= 35]
            use = seas if len(seas) >= 2 else others_city
            tn_c = np.mean([v[2] for v in use], axis=0)
            if tn_c.max() > tn_c.min() + 0.1:
                tn_c = (tn_c - tn_c.min()) / (tn_c.max() - tn_c.min())
            rh_c = np.mean([v[3] for v in use], axis=0)
            wr_c = np.mean([v[4] for v in use], axis=0)
            # Small-edition shrinkage w_c = n_c/(n_c+3) strictly inside LOEO for n_c < 5 (plus kappa=0 ablation!)
            n_c = len(use)
            if use_eb and n_c < 5:
                wc = float(n_c) / float(n_c + 3.0)
                tn_m = wc * tn_c + (1.0 - wc) * glob_tn
                if tn_m.max() > tn_m.min() + 0.1:
                    tn_m = (tn_m - tn_m.min()) / (tn_m.max() - tn_m.min())
                rh_m = wc * rh_c + (1.0 - wc) * glob_rh
                wr_m = wc * wr_c + (1.0 - wc) * glob_wr
            else:
                tn_m, rh_m, wr_m = tn_c, rh_c, wr_c
            return {"t_norm": tn_m, "rh_ratio": rh_m, "wind_ratio": wr_m}
        return {"t_norm": glob_tn, "rh_ratio": glob_rh, "wind_ratio": glob_wr}

    pred_pk, pred_mn, pred_pk_noeb = [], [], []
    loeo_prof_cache, loeo_dur_cache = {}, {}
    loeo_bad_mins = []
    for r in m.itertuples(index=False):
        eid_i = int(r.edition_id)
        sp = _get_loeo_solar_prof(eid_i, str(r.city), int(r.doy), use_eb=True)
        h_min_l = int(np.argmin(sp["t_norm"]))
        if not (2 <= h_min_l <= 9):
            loeo_bad_mins.append(f"{r.city} {int(r.year)}(min@{h_min_l}h)")
        sp_noeb = _get_loeo_solar_prof(eid_i, str(r.city), int(r.doy), use_eb=False)
        d5 = _get_loeo_durs5(eid_i, str(r.city))
        loeo_prof_cache[eid_i] = sp
        loeo_dur_cache[eid_i]  = d5
        prof_clk = map_solar_profile_to_clock(sp, float(r.course_lon), float(r.utc_off_h))
        prof_clk_noeb = map_solar_profile_to_clock(sp_noeb, float(r.course_lon), float(r.utc_off_h))
        cz_24, rf_24 = analytical_local_solar_profile(float(r.course_lat), float(r.course_lon), int(r.doy), float(r.utc_off_h))
        assert pd.notna(r.p_hpa), f"Missing ERA5 surface_pressure for {r.city} {r.year} — refusing silent 1013.25 fill!"
        pk, mn, _ = eval_runner_dist_wbgt(
            np.array([r.tmax]), np.array([r.tmin]), np.array([r.rh_mean]), np.array([r.w_mean]),
            np.array([r.rad_kwh]), np.array([float(r.p_hpa)]),
            prof_clk, cz_24, rf_24,
            float(r.start_hr), float(r.wave_span_min) / 60.0, d5
        )
        pk_n, _, _ = eval_runner_dist_wbgt(
            np.array([r.tmax]), np.array([r.tmin]), np.array([r.rh_mean]), np.array([r.w_mean]),
            np.array([r.rad_kwh]), np.array([float(r.p_hpa)]),
            prof_clk_noeb, cz_24, rf_24,
            float(r.start_hr), float(r.wave_span_min) / 60.0, d5
        )
        pred_pk.append(float(pk[0]))
        pred_mn.append(float(mn[0]))
        pred_pk_noeb.append(float(pk_n[0]))
    print(f"  LOEO solar-profile diurnal-minimum QA: {len(m)-len(loeo_bad_mins)}/{len(m)} editions in [02,09] solar h"
          + (f" | exceptions: {', '.join(loeo_bad_mins[:12])}" + ("..." if len(loeo_bad_mins) > 12 else "") if loeo_bad_mins else " (ALL PASS!)"))
    m["ds_era5_peak"] = pred_pk
    m["ds_era5_mean"] = pred_mn
    m["ds_era5_peak_noeb"] = pred_pk_noeb

    # Test 2 & 3: Exact date-matched NASA POWER (BOTH 2005-2014 baseline overlap AND full 2005-2025 modern validation!)
    p_all = pd.concat([
        power_1995_2014[["city", "date", "tmax_c", "tmin_c", "rh_pct", "wind10m_mps", "rad_kwh_m2", "ps_kpa"]],
        power_2015_2025[["city", "date", "tmax_c", "tmin_c", "rh_pct", "wind10m_mps", "rad_kwh_m2", "ps_kpa"]],
    ], ignore_index=True).drop_duplicates(subset=["city", "date"])
    p_all["race_date"] = pd.to_datetime(p_all["date"]).dt.strftime("%Y-%m-%d")
    m_pow_all = m.merge(
        p_all[["city", "race_date", "tmax_c", "tmin_c", "rh_pct", "wind10m_mps", "rad_kwh_m2", "ps_kpa"]],
        on=["city", "race_date"], how="inner"
    ).dropna(subset=["tmax_c", "rad_kwh_m2"]).copy()
    assert m_pow_all["ps_kpa"].notna().all(), "Missing NASA POWER ps_kpa in LOEO matched race days — refusing silent 1013.25 fill!"
    pow_pk, pow_mn = [], []
    for r in m_pow_all.itertuples(index=False):
        eid_i = int(r.edition_id)
        prof_clk = map_solar_profile_to_clock(loeo_prof_cache[eid_i], float(r.course_lon), float(r.utc_off_h))
        cz_24, rf_24 = analytical_local_solar_profile(float(r.course_lat), float(r.course_lon), int(r.doy), float(r.utc_off_h))
        p_val = float(r.ps_kpa) * 10.0
        pk, mn, _ = eval_runner_dist_wbgt(
            np.array([r.tmax_c]), np.array([r.tmin_c]), np.array([r.rh_pct]), np.array([r.wind10m_mps]),
            np.array([r.rad_kwh_m2]), np.array([p_val]),
            prof_clk, cz_24, rf_24,
            float(r.start_hr), float(r.wave_span_min) / 60.0, loeo_dur_cache[eid_i]
        )
        pow_pk.append(float(pk[0]))
        pow_mn.append(float(mn[0]))
    m_pow_all["ds_power_peak"] = pow_pk
    m_pow_all["ds_power_mean"] = pow_mn
    m_pow_0514 = m_pow_all[m_pow_all["year"] <= 2014].copy()

    # Symmetric 5-fold city-grouped OOF calibration for BOTH Uniform +delta AND Quantile Mapping!
    q_probs_v = np.linspace(0.02, 0.98, 25)
    u_pow_cities_v = sorted(m_pow_all["city"].unique().tolist())
    c_to_fv = {c_k: i % 5 for i, c_k in enumerate(u_pow_cities_v)}
    pow_fv = m_pow_all["city"].map(c_to_fv).to_numpy()
    x_pv = m_pow_all["ds_power_peak"].to_numpy(dtype=np.float64)
    y_ev = m_pow_all["wbgt_dyn_peak_c"].to_numpy(dtype=np.float64)
    oof_unif_v = np.empty(len(m_pow_all), dtype=np.float64)
    oof_qm_v   = np.empty(len(m_pow_all), dtype=np.float64)
    for fi in range(5):
        tr_m = (pow_fv != fi); te_m = (pow_fv == fi)
        d_u_f = float(-(x_pv[tr_m] - y_ev[tr_m]).mean())
        oof_unif_v[te_m] = x_pv[te_m] + d_u_f
        qp_f = np.quantile(x_pv[tr_m], q_probs_v)
        qe_f = np.quantile(y_ev[tr_m], q_probs_v)
        oof_qm_v[te_m] = x_pv[te_m] + np.interp(x_pv[te_m], qp_f, qe_f - qp_f)
    m_pow_all["ds_power_peak_oof_unif"] = oof_unif_v
    m_pow_all["ds_power_peak_oof_qm"]   = oof_qm_v

    def _thresh_metrics(pred_v, obs_v, thr):
        yp = (pred_v >= thr).astype(int)
        yo = (obs_v  >= thr).astype(int)
        n_pos = int(yo.sum())
        n_neg = int((yo == 0).sum())
        sens = 100.0 * float(((yp == 1) & (yo == 1)).sum()) / max(n_pos, 1)
        spec = 100.0 * float(((yp == 0) & (yo == 0)).sum()) / max(n_neg, 1)
        acc  = 100.0 * float((yp == yo).mean())
        kap  = float(cohen_kappa_score(yo, yp)) if (0 < n_pos < len(yo)) else np.nan
        pred_prev = 100.0 * float(yp.mean())
        obs_prev  = 100.0 * float(yo.mean())
        return n_pos, round(sens, 1), round(spec, 1), round(acc, 1), round(kap, 3), round(pred_prev, 1), round(obs_prev, 1)

    n_m_eds = len(m)
    val_rows = []
    for lbl, df_v, c_pred, c_obs in [
        (f"LOEO Daily ERA5 Downscaler vs Exact Hourly ERA5 (Peak WBGT, all {n_m_eds} eds)", m, "ds_era5_peak", "wbgt_dyn_peak_c"),
        (f"LOEO Ablation: Daily ERA5 Downscaler (No Shrinkage m=0, Peak WBGT, {n_m_eds} eds)", m, "ds_era5_peak_noeb", "wbgt_dyn_peak_c"),
        (f"LOEO Daily ERA5 Downscaler vs Exact Hourly ERA5 (Mean WBGT, all {n_m_eds} eds)", m, "ds_era5_mean", "wbgt_dyn_mean_c"),
        ("LOEO Daily NASA POWER Downscaler vs Exact Hourly ERA5 (Peak WBGT, 2005-2025 full overlap)", m_pow_all, "ds_power_peak", "wbgt_dyn_peak_c"),
        ("LOEO Daily NASA POWER + 5-Fold City-CV OOF Uniform +delta Calibration (Peak WBGT, 2005-2025)", m_pow_all, "ds_power_peak_oof_unif", "wbgt_dyn_peak_c"),
        ("LOEO Daily NASA POWER + 5-Fold City-CV OOF Quantile Mapping (Peak WBGT, 2005-2025)", m_pow_all, "ds_power_peak_oof_qm", "wbgt_dyn_peak_c"),
        ("LOEO Daily NASA POWER Downscaler vs Exact Hourly ERA5 (Mean WBGT, 2005-2025 full overlap)", m_pow_all, "ds_power_mean", "wbgt_dyn_mean_c"),
        ("LOEO Daily NASA POWER Downscaler vs Exact Hourly ERA5 (Peak WBGT, 2005-2014 baseline overlap)", m_pow_0514, "ds_power_peak", "wbgt_dyn_peak_c"),
    ]:
        diff = df_v[c_pred] - df_v[c_obs]
        np18, sn18, sp18, ac18, kp18, pp18, op18 = _thresh_metrics(df_v[c_pred].to_numpy(), df_v[c_obs].to_numpy(), 18.0)
        np21, sn21, sp21, ac21, kp21, pp21, op21 = _thresh_metrics(df_v[c_pred].to_numpy(), df_v[c_obs].to_numpy(), 21.0)
        val_rows.append({
            "validation_test": lbl,
            "n_editions": len(df_v),
            "n_cities": int(df_v["city"].nunique()),
            "bias_ds_minus_era5_c": round(float(diff.mean()), 3),
            "mae_c": round(float(diff.abs().mean()), 3),
            "rmse_c": round(float(np.sqrt((diff ** 2).mean())), 3),
            "pearson_r": round(float(df_v[c_pred].corr(df_v[c_obs])), 4),
            "n_pos_ge18": np18, "sens_ge18_pct": sn18, "spec_ge18_pct": sp18, "acc_ge18_pct": ac18, "kappa_ge18": kp18,
            "pred_prev_ge18_pct": pp18, "obs_prev_ge18_pct": op18,
            "n_pos_ge21": np21, "sens_ge21_pct": sn21, "spec_ge21_pct": sp21, "acc_ge21_pct": ac21, "kappa_ge21": kp21,
            "pred_prev_ge21_pct": pp21, "obs_prev_ge21_pct": op21,
        })
    vdf = pd.DataFrame(val_rows)
    vdf.to_csv(os.path.join(TAB_DIR, "table7c_downscaler_validation.csv"), index=False)
    print(vdf.to_string(index=False))

    # Per-city LOEO validation & ERA5-vs-POWER surface pressure reconciliation (explains Mexico City!)
    c_val_rows = []
    for c_nm, cg in m.groupby("city"):
        d_e = cg["ds_era5_peak"] - cg["wbgt_dyn_peak_c"]
        d_en = cg["ds_era5_peak_noeb"] - cg["wbgt_dyn_peak_c"]
        pg = m_pow_all[m_pow_all["city"] == c_nm]
        if len(pg) > 0:
            d_p = pg["ds_power_peak"] - pg["wbgt_dyn_peak_c"]
            d_t = pg["tmax_c"] - pg["tmax"]
            p_era5 = float(pg["p_hpa"].mean())
            p_pow  = float(pg["ps_kpa"].mean() * 10.0)
            # Hypsometric approximate elevation offset: dZ ~ -8.4 km * ln(P_pow / P_era5)
            dz_m = float(-8400.0 * np.log(max(p_pow, 400.0) / max(p_era5, 400.0)))
        else:
            d_p = pd.Series(dtype=float); d_t = pd.Series(dtype=float)
            p_era5 = float(cg["p_hpa"].mean()); p_pow = np.nan; dz_m = np.nan
        c_val_rows.append({
            "city": c_nm,
            "n_eds_era5": len(cg),
            "era5_loeo_bias_c": round(float(d_e.mean()), 2),
            "era5_loeo_mae_c": round(float(d_e.abs().mean()), 2),
            "era5_loeo_mae_noeb_c": round(float(d_en.abs().mean()), 2),
            "n_eds_power_05_25": len(pg),
            "power_loeo_peak_bias_c": round(float(d_p.mean()), 2) if len(pg) else np.nan,
            "power_loeo_peak_mae_c": round(float(d_p.abs().mean()), 2) if len(pg) else np.nan,
            "power_minus_era5_tmax_c": round(float(d_t.mean()), 2) if len(pg) else np.nan,
            "mean_era5_ps_hpa": round(p_era5, 1),
            "mean_power_ps_hpa": round(p_pow, 1) if np.isfinite(p_pow) else np.nan,
            "power_minus_era5_elev_m": round(dz_m, 0) if np.isfinite(dz_m) else np.nan,
        })
    c_val_df = pd.DataFrame(c_val_rows).sort_values("power_loeo_peak_bias_c", ascending=True)
    c_val_df.to_csv(os.path.join(TAB_DIR, "table7c_downscaler_validation_by_city.csv"), index=False)
    print("\n=== Per-City LOEO NASA POWER vs ERA5 Bias (Top 5 Coldest & Warmest Biases, incl. Mexico City!) ===")
    print(pd.concat([c_val_df.head(5), c_val_df.tail(5)]).to_string(index=False))
    return m, m_pow_all, c_val_df


# ---------------------------------------------------------------------------
# 4. Compute Full 5-GCM CMIP6 Playability Projections (1995-2014 -> 2021-2040 -> 2041-2060)
# ---------------------------------------------------------------------------
def compute_playability_projections(
    ed_sum: pd.DataFrame, rec: pd.DataFrame, era5: pd.DataFrame,
    power_df: pd.DataFrame, power_recent: pd.DataFrame, deltas: pd.DataFrame
):
    ed_c = ed_sum.copy()
    ed_c["doy"] = pd.to_datetime(ed_c["race_date"]).dt.dayofyear
    ed_c["start_hr"] = ed_c["start_local"].map(parse_start_hour_strict)
    city_tz_map = era5.groupby("city")["timezone"].first().to_dict()

    # True Mean Annual Official Participation per Edition (from table0c, immune to archive scrape coverage!)
    t0c = pd.read_csv(os.path.join(TAB_DIR, "table0c_edition_catalog_audit.csv"))
    annual_off_map = {}
    for c_k, g_c in t0c.groupby("city"):
        pos_off = g_c.loc[g_c["official_finishers"].fillna(0) > 0, "official_finishers"]
        if len(pos_off) > 0:
            annual_off_map[str(c_k)] = float(pos_off.mean())
        else:
            pos_cl = g_c.loc[g_c["n_clean_finishers"] > 0, "n_clean_finishers"]
            annual_off_map[str(c_k)] = float(pos_cl.mean()) if len(pos_cl) > 0 else 1000.0

    # City-specific empirical 5-quantile projected marathon durations (hours) from real runners!
    rec["dur_proj_h"] = (2.0 * rec["t_half_proj"]) / 3600.0
    runner_durs_map = {}
    for city, g in rec.groupby("city", observed=True):
        runner_durs_map[str(city)] = np.percentile(g["dur_proj_h"].to_numpy(), [10, 30, 50, 70, 90])

    cities = ed_c.groupby("city").agg(
        climate_zone=("climate_zone", "first"),
        continent=("continent", "first"),
        lat=("course_lat", "first"),
        lon=("course_lon", "first"),
        median_doy=("doy", lambda s: int(round(np.median(s)))),
        start_hr=("start_hr", "median"),
        wave_span_min=("wave_span_min", "median"),
        n_editions=("edition_id", "count"),
        total_finishers=("n_recreational", "sum"),
        mean_hist_peak_wbgt=("wbgt_dyn_peak_c", "mean"),
    ).reset_index()
    cities["annual_official_finishers"] = cities["city"].map(annual_off_map).astype(float)

    # Strict Leave-One-Edition-Out (LOEO) downscaler validation first (ZERO in-sample leakage!)
    _, m_pow_all_loeo, c_val_df = validate_downscaler_against_era5(ed_c, rec, era5, power_df, power_recent)
    c_val_lut = c_val_df.set_index("city").to_dict(orient="index")
    # Symmetric 5-fold city-CV OOF diagnostics (Sens, Spec, Kappa, Prev)
    # for BOTH Uniform +delta_POWER AND Quantile Mapping (QM), applied identically to baseline & future!
    delta_pow_unif = float(-(m_pow_all_loeo["ds_power_peak"] - m_pow_all_loeo["wbgt_dyn_peak_c"]).mean())
    q_probs = np.linspace(0.02, 0.98, 25)
    u_pow_cities = sorted(m_pow_all_loeo["city"].unique().tolist())
    fold_qm_x, fold_qm_d = [], []
    oof_qm_pred = np.empty(len(m_pow_all_loeo), dtype=np.float64)
    oof_unif_pred = np.empty(len(m_pow_all_loeo), dtype=np.float64)
    c_to_f = {c_k: i % 5 for i, c_k in enumerate(u_pow_cities)}
    pow_f_arr = m_pow_all_loeo["city"].map(c_to_f).to_numpy()
    x_pow_v = m_pow_all_loeo["ds_power_peak"].to_numpy(dtype=np.float64)
    y_era_v = m_pow_all_loeo["wbgt_dyn_peak_c"].to_numpy(dtype=np.float64)
    for fi in range(5):
        tr_m = (pow_f_arr != fi)
        te_m = (pow_f_arr == fi)
        d_unif_f = float(-(x_pow_v[tr_m] - y_era_v[tr_m]).mean())
        oof_unif_pred[te_m] = x_pow_v[te_m] + d_unif_f
        qp = np.quantile(x_pow_v[tr_m], q_probs)
        qe = np.quantile(y_era_v[tr_m], q_probs)
        d_q = qe - qp
        fold_qm_x.append(qp); fold_qm_d.append(d_q)
        oof_qm_pred[te_m] = x_pow_v[te_m] + np.interp(x_pow_v[te_m], qp, d_q)
    qm_knots_x = np.mean(fold_qm_x, axis=0)
    qm_knots_d = np.mean(fold_qm_d, axis=0)

    def _bin21_diag(pred_arr, obs_arr):
        yp = (pred_arr >= 21.0).astype(int); yo = (obs_arr >= 21.0).astype(int)
        sens = 100.0 * float(((yp == 1) & (yo == 1)).sum()) / max(int(yo.sum()), 1)
        spec = 100.0 * float(((yp == 0) & (yo == 0)).sum()) / max(int((yo == 0).sum()), 1)
        kap  = float(cohen_kappa_score(yo, yp))
        return sens, spec, kap, 100.0 * float(yp.mean()), 100.0 * float(yo.mean())

    unif_sn, unif_sp, unif_kp, unif_pp, obs_pp21 = _bin21_diag(oof_unif_pred, y_era_v)
    qm_sn,   qm_sp,   qm_kp,   qm_pp,   _        = _bin21_diag(oof_qm_pred,   y_era_v)
    print(f"  POWER Cold-Bias Calibration (5-Fold City-CV OOF, n={len(m_pow_all_loeo)}, Obs >=21C={obs_pp21:.1f}%): "
          f"Uniform +{delta_pow_unif:.3f}C -> Sens={unif_sn:.1f}%, Spec={unif_sp:.1f}%, Kappa={unif_kp:.3f}, PredPrev={unif_pp:.1f}% | "
          f"5-Fold QM -> Sens={qm_sn:.1f}%, Spec={qm_sp:.1f}%, Kappa={qm_kp:.3f}, PredPrev={qm_pp:.1f}%")
    pow_bias_store = {}  # (city, scen_key) -> (p21_unif, p21_qm)
    # Full DST-invariant Local Solar-Time diurnal profiles for 1995-2060 projections (pre-specified shrinkage prior m=3)
    solar_profs, global_solar_prof = build_city_solar_profiles(ed_c, era5)

    doy_delta_lut = smooth_and_interp_doy_deltas(deltas)
    gcms = sorted(deltas["gcm"].unique().tolist())
    assert len(gcms) == 5, f"Expected 5 GCMs, got {len(gcms)}"

    def circular_doy_mask(doy_arr, center, half_win=14):
        diff = np.abs(doy_arr - center)
        diff = np.minimum(diff, 365 - diff)
        return diff <= half_win

    def prep_daily_arrays_with_dst(sub_d: pd.DataFrame, tz_name: str):
        valid = (
            sub_d["tmax_c"].notna() & sub_d["tmin_c"].notna() &
            sub_d["rh_pct"].notna() & sub_d["wind10m_mps"].notna() &
            sub_d["rad_kwh_m2"].notna() & sub_d["ps_kpa"].notna()
        )
        sd = sub_d[valid]
        assert len(sd) > 0 and sd["ps_kpa"].notna().all(), f"Missing surface pressure ps_kpa in NASA POWER ({tz_name}) — refusing silent 1013.25 fill!"
        p_hpa = sd["ps_kpa"].to_numpy(dtype=np.float64) * 10.0
        # Modern statutory 2050 UTC/DST rules applied uniformly to baseline & future!
        utc_offs = date_utc_offset_hours(sd["date"], tz_name, ref_year=2050)
        yrs = pd.to_datetime(sd["date"]).dt.year.to_numpy(dtype=int)
        return (
            sd["tmax_c"].to_numpy(dtype=np.float64),
            sd["tmin_c"].to_numpy(dtype=np.float64),
            sd["rh_pct"].to_numpy(dtype=np.float64),
            sd["wind10m_mps"].to_numpy(dtype=np.float64),
            sd["rad_kwh_m2"].to_numpy(dtype=np.float64),
            p_hpa,
            sd["doy"].to_numpy(dtype=int),
            utc_offs,
            yrs,
        )

    def eval_window_exact_dst(arr_9, center_doy: int, lat: float, lon: float, prof_sol: dict,
                              st_h: float, wspan_h: float, durs5: np.ndarray,
                              d_tmax_arr=None, d_tmin_arr=None, d_rh_arr=None,
                              return_start_t: bool = False):
        n_d = len(arr_9[0])
        pk_all = np.empty(n_d, dtype=np.float64)
        mn_all = np.empty(n_d, dtype=np.float64)
        ps_all = np.empty(n_d, dtype=np.float64)
        st_all = np.empty(n_d, dtype=np.float64) if return_start_t else None
        offs = arr_9[7]
        for u_off in np.unique(offs):
            m_o = (offs == u_off)
            prof_clk = map_solar_profile_to_clock(prof_sol, lon, float(u_off))
            cz_24, rf_24 = analytical_local_solar_profile(lat, lon, center_doy, float(u_off))
            dtmax = 0.0 if d_tmax_arr is None else d_tmax_arr[m_o]
            dtmin = 0.0 if d_tmin_arr is None else d_tmin_arr[m_o]
            drh   = 0.0 if d_rh_arr   is None else d_rh_arr[m_o]
            res = eval_runner_dist_wbgt(
                arr_9[0][m_o], arr_9[1][m_o], arr_9[2][m_o], arr_9[3][m_o], arr_9[4][m_o], arr_9[5][m_o],
                prof_clk, cz_24, rf_24, st_h, wspan_h, durs5,
                d_tmax=dtmax, d_tmin=dtmin, d_rh=drh, return_start_t=return_start_t
            )
            pk_all[m_o] = res[0]
            mn_all[m_o] = res[1]
            ps_all[m_o] = res[2]
            if return_start_t:
                st_all[m_o] = res[3]
        if return_start_t:
            return pk_all, mn_all, ps_all, st_all
        return pk_all, mn_all, ps_all

    print(f"\nComputing 5-GCM CMIP6 playability (Clausius-Clapeyron e_a + EB shrinkage + modern DST + elevation/coldtail audits) across all {len(cities)} cities...")
    out_rows = []
    cal_shift_log = []
    # Storage for audits (Table 7F: 20-yr block bootstrap, elevation sensitivity, cold-tail hypothermia!)
    city_yr_base = {}   # city -> {year: (mean_pk, p21_pct)}
    city_yr_585  = {}   # city -> {year: mean_across_5gcms_p21_pct}
    elev_sens_rows = []
    coldtail_rows = []

    for crow in cities.itertuples(index=False):
        city = crow.city
        lat, lon = float(crow.lat), float(crow.lon)
        doy0 = int(crow.median_doy)
        st0  = float(crow.start_hr)
        wspan_h = float(crow.wave_span_min) / 60.0
        tz_name = city_tz_map[city]
        prof_sol = solar_profs.get(city, global_solar_prof)
        durs5 = runner_durs_map[city]
        df_p = power_df[power_df["city"] == city]

        arr_trad = prep_daily_arrays_with_dst(df_p[circular_doy_mask(df_p["doy"].to_numpy(), doy0, 14)], tz_name)
        med_uoff = float(np.median(arr_trad[7]))
        cdawn_h = compute_civil_dawn_hour(lat, lon, doy0, med_uoff)

        floor_h = min(st0, 5.0)
        st_e90 = max(floor_h, st0 - 1.5)
        eff_shift_min = (st_e90 - st0) * 60.0
        e90_is_predawn = bool(st_e90 < cdawn_h - 1e-6)
        # Daylight-Safe Earlier Start: shift up to -90 min, but never earlier than civil dawn (unless orig start already pre-dawn)!
        st_dsafe = min(st0, max(st_e90, cdawn_h))
        eff_dsafe_min = (st_dsafe - st0) * 60.0

        pk_trad_base, _, _ = eval_window_exact_dst(arr_trad, doy0, lat, lon, prof_sol, st0, wspan_h, durs5)
        base_mean_pk = float(pk_trad_base.mean())

        doy_minus = ((doy0 - 28 - 1) % 365) + 1
        doy_plus  = ((doy0 + 28 - 1) % 365) + 1
        arr_m = prep_daily_arrays_with_dst(df_p[circular_doy_mask(df_p["doy"].to_numpy(), doy_minus, 14)], tz_name)
        arr_p = prep_daily_arrays_with_dst(df_p[circular_doy_mask(df_p["doy"].to_numpy(), doy_plus,  14)], tz_name)
        pk_m_base = float(eval_window_exact_dst(arr_m, doy_minus, lat, lon, prof_sol, st0, wspan_h, durs5)[0].mean())
        pk_p_base = float(eval_window_exact_dst(arr_p, doy_plus,  lat, lon, prof_sol, st0, wspan_h, durs5)[0].mean())

        if min(pk_m_base, pk_p_base) <= base_mean_pk - 0.20:
            cal_feasible = True
            if pk_m_base <= pk_p_base:
                cal_dir, doy_cal, arr_cal = "-28d", doy_minus, arr_m
            else:
                cal_dir, doy_cal, arr_cal = "+28d", doy_plus, arr_p
        else:
            cal_feasible = False
            cal_dir, doy_cal, arr_cal = "N/A (at annual thermal minimum)", doy0, arr_trad
        cal_shift_log.append((city, doy0, cal_dir, round(base_mean_pk, 2), round(pk_m_base, 2), round(pk_p_base, 2)))

        # A. Historical Baseline (1995-2014; n_gcms=0 since NASA POWER observed baseline!)
        cold_store = {}  # (scen_tag, pol_tag) -> (p_tlt4, p_wlt5)
        for pol_lbl, arr_u, doy_u, st_u, sh_m, feas in [
            ("Traditional Date & Start",                 arr_trad, doy0,    st0,      0.0,           True),
            ("Earlier Start (-90 min)",                  arr_trad, doy0,    st_e90,   eff_shift_min, True),
            ("Daylight-Safe Earlier Start (max -90m, Dawn)", arr_trad, doy0, st_dsafe, eff_dsafe_min, True),
            ("Calendar Shift (4 wks cooler)",            arr_cal,  doy_cal, st0,      0.0,           cal_feasible),
        ]:
            pk, mn, pk_slow, st_t = eval_window_exact_dst(
                arr_u, doy_u, lat, lon, prof_sol, st_u, wspan_h, durs5, return_start_t=True
            )
            if pol_lbl == "Traditional Date & Start":
                yrs_tr = arr_u[8]
                city_yr_base[city] = {
                    int(y): (float(pk[yrs_tr == y].mean()), float((pk[yrs_tr == y] >= 21.0).mean() * 100.0))
                    for y in np.unique(yrs_tr)
                }
                cold_store[("Historical", "trad")] = (float((st_t < 4.0).mean() * 100.0), float((mn < 5.0).mean() * 100.0))
                pow_bias_store[(city, "Historical")] = (
                    float(((pk + delta_pow_unif) >= 21.0).mean() * 100.0),
                    float(((pk + np.interp(pk, qm_knots_x, qm_knots_d)) >= 21.0).mean() * 100.0),
                )
            elif pol_lbl == "Calendar Shift (4 wks cooler)":
                # store ALL cities (unshifted cities have arr_cal==arr_trad -> Delta=0) for exact matched denominator!
                cold_store[("Historical", "cal")] = (float((st_t < 4.0).mean() * 100.0), float((mn < 5.0).mean() * 100.0))
            pk_m_r, mn_m_r = float(pk.mean()), float(mn.mean())
            p18_r, p21_r, p23_r = float((pk >= 18.0).mean() * 100.0), float((pk >= 21.0).mean() * 100.0), float((pk >= 23.0).mean() * 100.0)
            dm18_r, dm21_r = float((mn >= 18.0).mean() * 100.0), float((mn >= 21.0).mean() * 100.0)
            out_rows.append({
                "city": city, "climate_zone": crow.climate_zone, "continent": crow.continent,
                "is_tropical_arid": city in TROPICAL_ARID_CITIES,
                "annual_official_finishers": round(float(crow.annual_official_finishers), 0),
                "lat": round(lat, 3), "lon": round(lon, 3),
                "median_doy": doy0, "orig_start_hr": round(st0, 2),
                "civil_dawn_hr": round(cdawn_h, 2), "e90_is_predawn": e90_is_predawn,
                "eff_shift_min": round(sh_m, 1),
                "cal_shift_dir": cal_dir, "cal_shift_feasible": feas,
                "scenario": "Historical", "period": "Baseline (1995–2014)", "policy": pol_lbl,
                "n_gcms": 0,
                "wbgt_dyn_mean_c": round(mn_m_r, 2),
                "wbgt_peak_mean_c": round(pk_m_r, 2),
                "wbgt_peak_min_gcm": round(pk_m_r, 2),
                "wbgt_peak_max_gcm": round(pk_m_r, 2),
                "prob_ge18_pct": round(p18_r, 1),
                "prob_ge21_pct": round(p21_r, 1),
                "prob_ge21_min_gcm": round(p21_r, 1),
                "prob_ge21_max_gcm": round(p21_r, 1),
                "prob_ge23_pct": round(p23_r, 1),
                "prob_dyn_mean_ge18_pct": round(dm18_r, 1),
                "prob_dyn_mean_ge21_pct": round(dm21_r, 1),
                "wbgt_peak_slow_c": round(float(pk_slow.mean()), 2),
                "prob_ge21_slow_pct": round(float((pk_slow >= 21.0).mean() * 100.0), 1),
                "_raw_pk": pk_m_r, "_raw_p18": p18_r, "_raw_p21": p21_r, "_raw_p23": p23_r, "_raw_dm18": dm18_r, "_raw_dm21": dm21_r,
            })

        # B. Future 20-Yr Scenarios: SSP2-4.5 & SSP5-8.5 x (2021-2040 & 2041-2060)
        for scen in ["SSP2-4.5", "SSP5-8.5"]:
            for per_lbl in ["Near-Term (2021–2040)", "Mid-Century (2041–2060)"]:
                pol_list = [("Traditional Date & Start", arr_trad, doy0, st0, 0.0, True)]
                if per_lbl == "Mid-Century (2041–2060)":
                    pol_list.extend([
                        ("Earlier Start (-90 min)",                      arr_trad, doy0,    st_e90,   eff_shift_min, True),
                        ("Daylight-Safe Earlier Start (max -90m, Dawn)", arr_trad, doy0,    st_dsafe, eff_dsafe_min, True),
                        ("Calendar Shift (4 wks cooler)",                arr_cal,  doy_cal, st0,      0.0,           cal_feasible),
                    ])
                for pol_lbl, arr_u, doy_u, st_u, sh_m, feas in pol_list:
                    doy_idx = np.clip(arr_u[6] - 1, 0, 365)
                    g_dmean, g_pk, g_p18, g_p21, g_p23, g_dm18, g_dm21, g_pks, g_p21s = [], [], [], [], [], [], [], [], []
                    g_ct4, g_cw5, g_p21_unif, g_p21_qm = [], [], [], []
                    per_gcm_dict = {}
                    need_st = (scen == "SSP5-8.5" and per_lbl == "Mid-Century (2041–2060)" and pol_lbl in ("Traditional Date & Start", "Calendar Shift (4 wks cooler)"))
                    track_pb = (per_lbl == "Mid-Century (2041–2060)" and pol_lbl == "Traditional Date & Start")
                    yr_p21_acc = {} if (scen == "SSP5-8.5" and per_lbl == "Mid-Century (2041–2060)" and pol_lbl == "Traditional Date & Start") else None
                    for gcm in gcms:
                        dtmax_366, dtmin_366, drh_366 = doy_delta_lut[(city, gcm, scen, per_lbl)]
                        if need_st:
                            pk, mn, pk_slow, st_t = eval_window_exact_dst(
                                arr_u, doy_u, lat, lon, prof_sol, st_u, wspan_h, durs5,
                                d_tmax_arr=dtmax_366[doy_idx], d_tmin_arr=dtmin_366[doy_idx], d_rh_arr=drh_366[doy_idx],
                                return_start_t=True
                            )
                            g_ct4.append(float((st_t < 4.0).mean() * 100.0))
                            g_cw5.append(float((mn < 5.0).mean() * 100.0))
                        else:
                            pk, mn, pk_slow = eval_window_exact_dst(
                                arr_u, doy_u, lat, lon, prof_sol, st_u, wspan_h, durs5,
                                d_tmax_arr=dtmax_366[doy_idx], d_tmin_arr=dtmin_366[doy_idx], d_rh_arr=drh_366[doy_idx]
                            )
                        if track_pb:
                            g_p21_unif.append(float(((pk + delta_pow_unif) >= 21.0).mean() * 100.0))
                            g_p21_qm.append(float(((pk + np.interp(pk, qm_knots_x, qm_knots_d)) >= 21.0).mean() * 100.0))
                        if yr_p21_acc is not None:
                            yrs_u = arr_u[8]
                            for y in np.unique(yrs_u):
                                yr_p21_acc.setdefault(int(y), []).append(float((pk[yrs_u == y] >= 21.0).mean() * 100.0))
                        g_dmean.append(float(mn.mean()))
                        g_pk.append(float(pk.mean()))
                        g_p18.append(float((pk >= 18.0).mean() * 100.0))
                        g_p21.append(float((pk >= 21.0).mean() * 100.0))
                        g_p23.append(float((pk >= 23.0).mean() * 100.0))
                        g_dm18.append(float((mn >= 18.0).mean() * 100.0))
                        g_dm21.append(float((mn >= 21.0).mean() * 100.0))
                        g_pks.append(float(pk_slow.mean()))
                        g_p21s.append(float((pk_slow >= 21.0).mean() * 100.0))
                        per_gcm_dict[f"gcm_{gcm}_pk"]  = float(pk.mean())
                        per_gcm_dict[f"gcm_{gcm}_p18"] = float((pk >= 18.0).mean() * 100.0)
                        per_gcm_dict[f"gcm_{gcm}_p21"] = float((pk >= 21.0).mean() * 100.0)
                        per_gcm_dict[f"gcm_{gcm}_p23"] = float((pk >= 23.0).mean() * 100.0)

                    if track_pb:
                        pow_bias_store[(city, scen)] = (float(np.mean(g_p21_unif)), float(np.mean(g_p21_qm)))
                    if yr_p21_acc is not None:
                        city_yr_585[city] = {y: float(np.mean(vs)) for y, vs in yr_p21_acc.items()}
                    if need_st:
                        pk_tag = "trad" if pol_lbl == "Traditional Date & Start" else "cal"
                        cold_store[("SSP5-8.5_2041_2060", pk_tag)] = (float(np.mean(g_ct4)), float(np.mean(g_cw5)))

                    pk_mr, p18_mr, p21_mr, p23_mr = float(np.mean(g_pk)), float(np.mean(g_p18)), float(np.mean(g_p21)), float(np.mean(g_p23))
                    dm18_mr, dm21_mr = float(np.mean(g_dm18)), float(np.mean(g_dm21))
                    row_out = {
                        "city": city, "climate_zone": crow.climate_zone, "continent": crow.continent,
                        "is_tropical_arid": city in TROPICAL_ARID_CITIES,
                        "annual_official_finishers": round(float(crow.annual_official_finishers), 0),
                        "lat": round(lat, 3), "lon": round(lon, 3),
                        "median_doy": doy0, "orig_start_hr": round(st0, 2),
                        "civil_dawn_hr": round(cdawn_h, 2), "e90_is_predawn": e90_is_predawn,
                        "eff_shift_min": round(sh_m, 1),
                        "cal_shift_dir": cal_dir, "cal_shift_feasible": feas,
                        "scenario": scen, "period": per_lbl, "policy": pol_lbl,
                        "n_gcms": 5,
                        "wbgt_dyn_mean_c": round(float(np.mean(g_dmean)), 2),
                        "wbgt_peak_mean_c": round(pk_mr, 2),
                        "wbgt_peak_min_gcm": round(float(np.min(g_pk)), 2),
                        "wbgt_peak_max_gcm": round(float(np.max(g_pk)), 2),
                        "prob_ge18_pct": round(p18_mr, 1),
                        "prob_ge21_pct": round(p21_mr, 1),
                        "prob_ge21_min_gcm": round(float(np.min(g_p21)), 1),
                        "prob_ge21_max_gcm": round(float(np.max(g_p21)), 1),
                        "prob_ge23_pct": round(p23_mr, 1),
                        "prob_dyn_mean_ge18_pct": round(dm18_mr, 1),
                        "prob_dyn_mean_ge21_pct": round(dm21_mr, 1),
                        "wbgt_peak_slow_c": round(float(np.mean(g_pks)), 2),
                        "prob_ge21_slow_pct": round(float(np.mean(g_p21s)), 1),
                        "_raw_pk": pk_mr, "_raw_p18": p18_mr, "_raw_p21": p21_mr, "_raw_p23": p23_mr, "_raw_dm18": dm18_mr, "_raw_dm21": dm21_mr,
                    }
                    row_out.update(per_gcm_dict)
                    out_rows.append(row_out)

        # C1. Cold-start exposure audit for ALL cities (including unshifted cities with Delta=0 for exact matched denominator!)
        if ("Historical", "cal") in cold_store and ("SSP5-8.5_2041_2060", "cal") in cold_store:
            for sc_lbl in ["Historical", "SSP5-8.5_2041_2060"]:
                t4_tr, w5_tr = cold_store[(sc_lbl, "trad")]
                t4_ca, w5_ca = cold_store[(sc_lbl, "cal")]
                coldtail_rows.append({
                    "audit_type": "calendar_shift_coldtail_city",
                    "city_or_stratum": city,
                    "scenario_period": sc_lbl,
                    "cal_shift_dir": cal_dir,
                    "elev_offset_m": c_val_lut.get(city, {}).get("power_minus_era5_elev_m", np.nan),
                    "metric_base_or_trad": round(t4_tr, 2),
                    "metric_alt_or_shifted": round(t4_ca, 2),
                    "delta_val": round(t4_ca - t4_tr, 2),
                    "aux_base_or_trad": round(w5_tr, 2),
                    "aux_alt_or_shifted": round(w5_ca, 2),
                    "aux_delta_val": round(w5_ca - w5_tr, 2),
                    "note": f"feasible={cal_feasible}; metric=P(Start T<4°C, %); aux=P(DynMean WBGT<5°C, %)",
                })

        # C2. Physical atmospheric lapse-rate elevation sensitivity (Gamma = 6.5 K/km; [5.0, 7.5] K/km)
        #     with EXACT specific-humidity conservation + empirical race-day ERA5-vs-POWER dT verification!
        cv_i = c_val_lut.get(city, {})
        dz_i = cv_i.get("power_minus_era5_elev_m", np.nan)
        ps_e = cv_i.get("mean_era5_ps_hpa", np.nan)
        ps_p = cv_i.get("mean_power_ps_hpa", np.nan)
        obs_era_minus_pow_tmax = -float(cv_i["power_minus_era5_tmax_c"]) if pd.notna(cv_i.get("power_minus_era5_tmax_c", np.nan)) else np.nan
        n_pow_d = int(cv_i.get("n_eds_power_05_25", 0)) if pd.notna(cv_i.get("n_eds_power_05_25", np.nan)) else 0
        if np.isfinite(dz_i) and abs(dz_i) > 150.0 and np.isfinite(ps_e) and np.isfinite(ps_p):
            def _esat_hpa_v(tc):
                return 6.112 * np.exp((17.67 * tc) / (tc + 243.5))
            doy_idx_t = np.clip(arr_trad[6] - 1, 0, 365)
            t_mean_pow = 0.5 * (arr_trad[0] + arr_trad[1])
            e_pow_day = _esat_hpa_v(t_mean_pow) * (np.clip(arr_trad[2], 10.0, 99.0) / 100.0)
            p_ratio = float(ps_e) / np.maximum(arr_trad[5], 400.0)
            e_al_day = e_pow_day * p_ratio  # Specific humidity conserved: q_al == q_pow -> e_al = e_pow * (P_era5 / P_pow)
            gam_res = {}
            for gam in [5.0, 6.5, 7.5]:
                # dz_i = Z_power - Z_era5; T_era5 = T_power + Gamma * (Z_power - Z_era5)/1000
                dT_lap = gam * (float(dz_i) / 1000.0)
                rh_al = np.clip(100.0 * e_al_day / _esat_hpa_v(t_mean_pow + dT_lap), 10.0, 99.0)
                arr_al = (
                    arr_trad[0] + dT_lap, arr_trad[1] + dT_lap, rh_al, arr_trad[3], arr_trad[4],
                    np.full(len(arr_trad[0]), float(ps_e), dtype=np.float64),
                    arr_trad[6], arr_trad[7], arr_trad[8],
                )
                pk_b_al, _, _ = eval_window_exact_dst(arr_al, doy0, lat, lon, prof_sol, st0, wspan_h, durs5)
                g_al_pk, g_al_p21 = [], []
                for gcm in gcms:
                    dtmax_366, dtmin_366, drh_366 = doy_delta_lut[(city, gcm, "SSP5-8.5", "Mid-Century (2041–2060)")]
                    pk_f_al, _, _ = eval_window_exact_dst(
                        arr_al, doy0, lat, lon, prof_sol, st0, wspan_h, durs5,
                        d_tmax_arr=dtmax_366[doy_idx_t], d_tmin_arr=dtmin_366[doy_idx_t], d_rh_arr=drh_366[doy_idx_t]
                    )
                    g_al_pk.append(float(pk_f_al.mean()))
                    g_al_p21.append(float((pk_f_al >= 21.0).mean() * 100.0))
                gam_res[gam] = (float((pk_b_al >= 21.0).mean() * 100.0), float(np.mean(g_al_p21)), float(pk_b_al.mean()), float(np.mean(g_al_pk)), dT_lap)
            base_p21_unadj = float((pk_trad_base >= 21.0).mean() * 100.0)
            fut_p21_unadj  = float([r["_raw_p21"] for r in out_rows if r["city"] == city and r["scenario"] == "SSP5-8.5" and r["period"] == "Mid-Century (2041–2060)" and r["policy"] == "Traditional Date & Start"][-1])
            b65, f65, wkb65, wkf65, dt65 = gam_res[6.5]
            b50, f50, _, _, _ = gam_res[5.0]
            b75, f75, _, _, _ = gam_res[7.5]
            emp_str = f"obs_ERA5_minus_POWER_Tmax={obs_era_minus_pow_tmax:+.2f}°C vs lapse_dT={dt65:+.2f}°C" if np.isfinite(obs_era_minus_pow_tmax) else ""
            elev_sens_rows.append({
                "audit_type": "elevation_bias_sensitivity",
                "city_or_stratum": city,
                "scenario_period": "Baseline->SSP5-8.5(2041-2060)",
                "cal_shift_dir": cal_dir,
                "elev_offset_m": round(float(dz_i), 0),
                "metric_base_or_trad": round(base_p21_unadj, 1),
                "metric_alt_or_shifted": round(fut_p21_unadj, 1),
                "delta_val": round(fut_p21_unadj - base_p21_unadj, 1),
                "aux_base_or_trad": round(b65, 1),
                "aux_alt_or_shifted": round(f65, 1),
                "aux_delta_val": round(f65 - b65, 1),
                "note": (f"metric=Unadj POWER P(Peak>=21°C); aux=Physical Lapse-Rate Gamma=6.5 K/km + Specific-Humidity Conserved "
                         f"(dT={dt65:+.2f}°C, {emp_str}, Ps={ps_e:.1f}hPa, n_pow_days={n_pow_d}; Gamma=[5.0..7.5] range: "
                         f"Base {min(b50,b75):.1f}–{max(b50,b75):.1f}% -> 2050 {min(f50,f75):.1f}–{max(f50,f75):.1f}%; "
                         f"WBGT {wkb65:.2f}->{wkf65:.2f}°C)"),
            })

    proj_full = pd.DataFrame(out_rows)
    public_cols = [c for c in proj_full.columns if (not c.startswith("gcm_")) and (not c.startswith("_raw_"))]
    proj_full[public_cols].to_csv(os.path.join(TAB_DIR, "table7_cmip6_playability_2050.csv"), index=False)

    # Disaggregated Global Summary using UNROUNDED _raw_* arrays (eliminates 5.27 vs 5.28 rounding splice!)
    n_c_tot = int(proj_full["city"].nunique())
    n_c_nontrop = int(proj_full.loc[~proj_full["is_tropical_arid"], "city"].nunique())
    n_c_lowland = int(proj_full.loc[(~proj_full["is_tropical_arid"]) & (proj_full["city"] != "Mexico City"), "city"].nunique())
    n_c_trop = int(proj_full.loc[proj_full["is_tropical_arid"], "city"].nunique())
    lbl_nt     = f"Non-Tropical {n_c_nontrop} Cities (Equal-Weight Mean)"
    lbl_nt_low = f"Lowland Non-Tropical {n_c_lowland} Cities (Equal-Weight Mean, excl. 2,240m Mexico City)"
    lbl_mex    = "Highland Subtropical 1 City (Mexico City, 2,240m)"
    lbl_all_wt = f"All {n_c_tot} Cities (Annual Official-Participation Weighted)"
    lbl_all_eq = f"All {n_c_tot} Cities (Equal-Weight Mean)"
    lbl_tr     = f"Tropical & Hot Arid {n_c_trop} Cities (Singapore, Honolulu, Dubai)"
    gsum_rows = []
    for agg_lbl, df_a, use_fin_wt in [
        (lbl_nt,     proj_full[~proj_full["is_tropical_arid"]], False),
        (lbl_nt_low, proj_full[(~proj_full["is_tropical_arid"]) & (proj_full["city"] != "Mexico City")], False),
        (lbl_mex,    proj_full[proj_full["city"] == "Mexico City"], False),
        (lbl_all_wt, proj_full, True),
        (lbl_all_eq, proj_full, False),
        (lbl_tr,     proj_full[proj_full["is_tropical_arid"]], False),
    ]:
        for (scen, per, pol), grp in df_a.groupby(["scenario", "period", "policy"]):
            g_use = grp
            n_shifted = int(grp["cal_shift_feasible"].sum()) if ("Calendar Shift" in pol) else 0
            w = g_use["annual_official_finishers"].to_numpy(dtype=np.float64) if use_fin_wt else np.ones(len(g_use))
            w = w / w.sum()
            pk_m  = float(np.dot(w, g_use["_raw_pk"].to_numpy()))
            p18_m = float(np.dot(w, g_use["_raw_p18"].to_numpy()))
            p21_m = float(np.dot(w, g_use["_raw_p21"].to_numpy()))
            p23_m = float(np.dot(w, g_use["_raw_p23"].to_numpy()))
            dm18_m = float(np.dot(w, g_use["_raw_dm18"].to_numpy()))
            dm21_m = float(np.dot(w, g_use["_raw_dm21"].to_numpy()))
            eff_m = float(np.dot(w, g_use["eff_shift_min"].to_numpy()))

            if scen != "Historical":
                gcm_pks  = [float(np.dot(w, g_use[f"gcm_{g}_pk"].to_numpy()))  for g in gcms]
                gcm_p21s = [float(np.dot(w, g_use[f"gcm_{g}_p21"].to_numpy())) for g in gcms]
                gcm_p23s = [float(np.dot(w, g_use[f"gcm_{g}_p23"].to_numpy())) for g in gcms]
                pk_lo, pk_hi   = min(gcm_pks), max(gcm_pks)
                p21_lo, p21_hi = min(gcm_p21s), max(gcm_p21s)
                p23_lo, p23_hi = min(gcm_p23s), max(gcm_p23s)
            else:
                pk_lo = pk_hi = pk_m
                p21_lo = p21_hi = p21_m
                p23_lo = p23_hi = p23_m

            gsum_rows.append({
                "cohort_weighting": agg_lbl,
                "n_cities": len(g_use),
                "n_cal_shifted": n_shifted,
                "mean_eff_shift_min": round(eff_m, 1),
                "scenario": scen, "period": per, "policy": pol,
                "mean_peak_wbgt_c": round(pk_m, 2),
                "peak_gcm_min": round(pk_lo, 2),
                "peak_gcm_max": round(pk_hi, 2),
                "median_peak_wbgt_c": round(float(g_use["wbgt_peak_mean_c"].median()), 2),
                "mean_prob_ge18_pct": round(p18_m, 2),
                "mean_prob_ge21_pct": round(p21_m, 2),
                "p21_gcm_min": round(p21_lo, 2),
                "p21_gcm_max": round(p21_hi, 2),
                "median_prob_ge21_pct": round(float(g_use["prob_ge21_pct"].median()), 2),
                "mean_prob_ge23_pct": round(p23_m, 2),
                "p23_gcm_min": round(p23_lo, 2),
                "p23_gcm_max": round(p23_hi, 2),
                "mean_prob_dyn_mean_ge18_pct": round(dm18_m, 2),
                "mean_prob_dyn_mean_ge21_pct": round(dm21_m, 2),
            })

    gsum_df = pd.DataFrame(gsum_rows)
    gsum_df.to_csv(os.path.join(TAB_DIR, "table7d_cmip6_global_summary.csv"), index=False)

    b_t = proj_full[(proj_full["period"] == "Baseline (1995–2014)") & (proj_full["policy"] == "Traditional Date & Start")][
        ["city", "climate_zone", "is_tropical_arid", "civil_dawn_hr", "e90_is_predawn", "cal_shift_dir",
         "wbgt_peak_mean_c", "prob_ge21_pct", "prob_ge23_pct", "prob_dyn_mean_ge18_pct", "prob_dyn_mean_ge21_pct"]
    ].rename(columns={"wbgt_peak_mean_c": "base_wbgt", "prob_ge21_pct": "base_p21", "prob_ge23_pct": "base_p23",
                      "prob_dyn_mean_ge18_pct": "base_dm18", "prob_dyn_mean_ge21_pct": "base_dm21"})
    s245 = proj_full[(proj_full["scenario"] == "SSP2-4.5") & (proj_full["period"] == "Mid-Century (2041–2060)") & (proj_full["policy"] == "Traditional Date & Start")][
        ["city", "wbgt_peak_mean_c", "prob_ge21_pct", "prob_ge23_pct"]
    ].rename(columns={"wbgt_peak_mean_c": "ssp245_wbgt", "prob_ge21_pct": "ssp245_p21", "prob_ge23_pct": "ssp245_p23"})
    s585 = proj_full[(proj_full["scenario"] == "SSP5-8.5") & (proj_full["period"] == "Mid-Century (2041–2060)") & (proj_full["policy"] == "Traditional Date & Start")][
        ["city", "wbgt_peak_mean_c", "prob_ge21_pct", "prob_ge21_min_gcm", "prob_ge21_max_gcm", "prob_ge23_pct",
         "prob_dyn_mean_ge18_pct", "prob_dyn_mean_ge21_pct"]
    ].rename(columns={"wbgt_peak_mean_c": "fut_wbgt", "prob_ge21_pct": "fut_p21", "prob_ge23_pct": "fut_p23",
                      "prob_dyn_mean_ge18_pct": "fut_dm18", "prob_dyn_mean_ge21_pct": "fut_dm21"})
    e90 = proj_full[(proj_full["scenario"] == "SSP5-8.5") & (proj_full["period"] == "Mid-Century (2041–2060)") & (proj_full["policy"] == "Earlier Start (-90 min)")][
        ["city", "eff_shift_min", "wbgt_peak_mean_c", "prob_ge21_pct"]
    ].rename(columns={"wbgt_peak_mean_c": "fut_e90_wbgt", "prob_ge21_pct": "fut_e90_p21"})
    dsafe = proj_full[(proj_full["scenario"] == "SSP5-8.5") & (proj_full["period"] == "Mid-Century (2041–2060)") & (proj_full["policy"] == "Daylight-Safe Earlier Start (max -90m, Dawn)")][
        ["city", "eff_shift_min", "wbgt_peak_mean_c", "prob_ge21_pct"]
    ].rename(columns={"eff_shift_min": "dsafe_shift_min", "wbgt_peak_mean_c": "fut_dsafe_wbgt", "prob_ge21_pct": "fut_dsafe_p21"})
    cal = proj_full[(proj_full["scenario"] == "SSP5-8.5") & (proj_full["period"] == "Mid-Century (2041–2060)") & (proj_full["policy"] == "Calendar Shift (4 wks cooler)")][
        ["city", "cal_shift_feasible", "wbgt_peak_mean_c", "prob_ge21_pct"]
    ].rename(columns={"wbgt_peak_mean_c": "fut_cal_wbgt", "prob_ge21_pct": "fut_cal_p21"})

    vuln = b_t.merge(s245, on="city").merge(s585, on="city").merge(e90, on="city").merge(dsafe, on="city").merge(cal, on="city")
    vuln.loc[~vuln["cal_shift_feasible"], ["fut_cal_wbgt", "fut_cal_p21"]] = np.nan
    vuln["delta_wbgt_585"] = (vuln["fut_wbgt"] - vuln["base_wbgt"]).round(2)
    vuln["delta_p21_585_pp"] = (vuln["fut_p21"] - vuln["base_p21"]).round(1)
    vuln["e90_offset_pp"] = (vuln["fut_e90_p21"] - vuln["fut_p21"]).round(1)
    vuln["dsafe_offset_pp"] = (vuln["fut_dsafe_p21"] - vuln["fut_p21"]).round(1)
    vuln["cal_offset_pp"] = (vuln["fut_cal_p21"] - vuln["fut_p21"]).round(1)
    vuln = vuln.sort_values("delta_p21_585_pp", ascending=False)
    vuln.to_csv(os.path.join(TAB_DIR, "table7b_cmip6_city_vulnerability.csv"), index=False)

    # Build & Export Table 7F (Elevation Bias Sensitivity + 20-Yr Block Bootstrap + Cold-Tail Hypothermia Audit!)
    boot_rows = []
    base_years = np.arange(1995, 2015, dtype=int)
    rng_blk = np.random.default_rng(42)
    yr_draws = rng_blk.choice(base_years, size=(500, len(base_years)), replace=True)
    city_wts = cities.set_index("city")["annual_official_finishers"].to_dict()
    for p_lbl, c_list, use_w in [
        (lbl_nt,     cities.loc[~cities["city"].isin(TROPICAL_ARID_CITIES), "city"].tolist(), False),
        (lbl_nt_low, cities.loc[(~cities["city"].isin(TROPICAL_ARID_CITIES)) & (cities["city"] != "Mexico City"), "city"].tolist(), False),
        (lbl_all_wt, cities["city"].tolist(), True),
    ]:
        wv = np.array([city_wts[c] for c in c_list], dtype=np.float64) if use_w else np.ones(len(c_list), dtype=np.float64)
        wv = wv / wv.sum()
        # Matrices of shape (n_cities, 20_years)
        M_pk  = np.array([[city_yr_base[c].get(int(y), (np.nan, np.nan))[0] for y in base_years] for c in c_list], dtype=np.float64)
        M_p21 = np.array([[city_yr_base[c].get(int(y), (np.nan, np.nan))[1] for y in base_years] for c in c_list], dtype=np.float64)
        M_f21 = np.array([[city_yr_585[c].get(int(y), np.nan) for y in base_years] for c in c_list], dtype=np.float64)
        pt_pk  = float(np.dot(wv, np.nanmean(M_pk, axis=1)))
        pt_p21 = float(np.dot(wv, np.nanmean(M_p21, axis=1)))
        pt_d21 = float(np.dot(wv, np.nanmean(M_f21 - M_p21, axis=1)))
        b_pk, b_p21, b_d21 = [], [], []
        for b_i in range(500):
            y_idx = yr_draws[b_i] - 1995
            b_pk.append(float(np.dot(wv, np.nanmean(M_pk[:, y_idx], axis=1))))
            b_p21.append(float(np.dot(wv, np.nanmean(M_p21[:, y_idx], axis=1))))
            b_d21.append(float(np.dot(wv, np.nanmean(M_f21[:, y_idx] - M_p21[:, y_idx], axis=1))))
        boot_rows.append({
            "audit_type": "baseline_20yr_block_bootstrap",
            "city_or_stratum": p_lbl,
            "scenario_period": "Baseline(1995-2014)_&_Delta_SSP5-8.5(2041-2060)",
            "cal_shift_dir": "B=500 calendar-year blocks",
            "elev_offset_m": np.nan,
            "metric_base_or_trad": round(pt_p21, 2),
            "metric_alt_or_shifted": round(float(np.percentile(b_p21, 2.5)), 2),
            "delta_val": round(float(np.percentile(b_p21, 97.5)), 2),
            "aux_base_or_trad": round(pt_d21, 2),
            "aux_alt_or_shifted": round(float(np.percentile(b_d21, 2.5)), 2),
            "aux_delta_val": round(float(np.percentile(b_d21, 97.5)), 2),
            "note": (f"metric=Base P(Peak>=21°C) Pt/CI_lo/CI_hi; aux=SSP5-8.5 Delta P(>=21°C) Pt/CI_lo/CI_hi; "
                     f"Base Peak WBGT={pt_pk:.2f}°C [{np.percentile(b_pk,2.5):.2f}, {np.percentile(b_pk,97.5):.2f}]"),
        })

    # Global NASA POWER Cold-Bias Calibration Sensitivity (Uniform +delta_POWER & 5-Fold City-CV QM)!
    pow_bias_rows = []
    for p_lbl, c_list, use_w in [
        (lbl_nt,     cities.loc[~cities["city"].isin(TROPICAL_ARID_CITIES), "city"].tolist(), False),
        (lbl_nt_low, cities.loc[(~cities["city"].isin(TROPICAL_ARID_CITIES)) & (cities["city"] != "Mexico City"), "city"].tolist(), False),
        (lbl_all_wt, cities["city"].tolist(), True),
    ]:
        wv = np.array([city_wts[c] for c in c_list], dtype=np.float64) if use_w else np.ones(len(c_list), dtype=np.float64)
        wv = wv / wv.sum()
        for sc_k in ["SSP2-4.5", "SSP5-8.5"]:
            b_u = float(np.dot(wv, [pow_bias_store[(c, "Historical")][0] for c in c_list]))
            f_u = float(np.dot(wv, [pow_bias_store[(c, sc_k)][0] for c in c_list]))
            b_q = float(np.dot(wv, [pow_bias_store[(c, "Historical")][1] for c in c_list]))
            f_q = float(np.dot(wv, [pow_bias_store[(c, sc_k)][1] for c in c_list]))
            pow_bias_rows.append({
                "audit_type": "power_coldbias_sensitivity",
                "city_or_stratum": p_lbl,
                "scenario_period": f"Baseline->{sc_k}(2041-2060)",
                "cal_shift_dir": f"Uniform +{delta_pow_unif:.2f}C & 5-Fold QM",
                "elev_offset_m": np.nan,
                "metric_base_or_trad": round(b_u, 2),
                "metric_alt_or_shifted": round(f_u, 2),
                "delta_val": round(f_u / max(b_u, 1e-6), 2),
                "aux_base_or_trad": round(b_q, 2),
                "aux_alt_or_shifted": round(f_q, 2),
                "aux_delta_val": round(f_q / max(b_q, 1e-6), 2),
                "note": (f"metric=Uniform +{delta_pow_unif:.3f}C shift P(Peak>=21°C) Base/2050/FoldRatio "
                         f"(5-fold OOF Sens={unif_sn:.1f}%, Spec={unif_sp:.1f}%, Kappa={unif_kp:.3f}, PredPrev={unif_pp:.1f}% vs Obs {obs_pp21:.1f}%); "
                         f"aux=5-Fold City-CV QM Base/2050/FoldRatio "
                         f"(OOF Sens={qm_sn:.1f}%, Spec={qm_sp:.1f}%, Kappa={qm_kp:.3f}, PredPrev={qm_pp:.1f}%)"),
            })

    # Emit BOTH exact matched-denominator cold-start exposure rows (ALL 28 Lowland / 29 NT incl.
    # unshifted Gold Coast Delta=0!) AND shifted-only directional summaries (-28d Earlier vs +28d Later)!
    ct_df = pd.DataFrame(coldtail_rows)
    ct_sum_rows = []
    lowland_set = set(cities.loc[(~cities["city"].isin(TROPICAL_ARID_CITIES)) & (cities["city"] != "Mexico City"), "city"])
    nontrop_set = set(cities.loc[~cities["city"].isin(TROPICAL_ARID_CITIES), "city"])
    trop_set    = set(TROPICAL_ARID_CITIES)
    if len(ct_df) > 0:
        # 1) Exact Matched-Denominator Cold-Start Exposure Rows (identical denominator to Table 7D heat benefit!)
        for grp_lbl, c_set in [
            (f"Lowland Non-Tropical {len(lowland_set)} Cities (Exact Matched Denominator, incl. unshifted Delta=0)", lowland_set),
            (f"Non-Tropical {len(nontrop_set)} Cities (Exact Matched Denominator, incl. unshifted Delta=0)", nontrop_set),
            (f"Tropical & Hot Arid {len(trop_set)} Cities (Exact Matched Denominator; P(T<4C)=0)", trop_set),
        ]:
            sub_m = ct_df[ct_df["city_or_stratum"].isin(c_set)]
            for sc_l, grp in sub_m.groupby("scenario_period"):
                n_sh = int(grp["cal_shift_dir"].isin(["-28d", "+28d"]).sum())
                ct_sum_rows.append({
                    "audit_type": "calendar_shift_coldtail_matched",
                    "city_or_stratum": grp_lbl,
                    "scenario_period": sc_l,
                    "cal_shift_dir": f"Matched All ({n_sh}/{len(grp)} shifted)",
                    "elev_offset_m": np.nan,
                    "metric_base_or_trad": round(float(grp["metric_base_or_trad"].mean()), 2),
                    "metric_alt_or_shifted": round(float(grp["metric_alt_or_shifted"].mean()), 2),
                    "delta_val": round(float(grp["delta_val"].mean()), 2),
                    "aux_base_or_trad": round(float(grp["aux_base_or_trad"].mean()), 2),
                    "aux_alt_or_shifted": round(float(grp["aux_alt_or_shifted"].mean()), 2),
                    "aux_delta_val": round(float(grp["aux_delta_val"].mean()), 2),
                    "note": (f"Exact matched denominator vs Table 7D; cold-start exposure metric=P(Start T<4°C, %); "
                             f"aux=P(DynMean WBGT<5°C, %); max city={grp['metric_alt_or_shifted'].max():.1f}% "
                             f"({grp.loc[grp['metric_alt_or_shifted'].idxmax(), 'city_or_stratum']})"),
                })

        # 2) Shifted-Only Directional Breakdown (-28d Earlier vs +28d Later)
        ct_shifted = ct_df[ct_df["cal_shift_dir"].isin(["-28d", "+28d"])]
        for grp_lbl, c_set in [
            ("Lowland Non-Tropical (Shifted-Only Subset)", lowland_set),
            ("Non-Tropical (Shifted-Only Subset)", nontrop_set),
            ("Tropical & Hot Arid (Shifted-Only Subset; P(T<4C)=0)", trop_set),
        ]:
            sub_ct = ct_shifted[ct_shifted["city_or_stratum"].isin(c_set)]
            for (sc_l, cdir), grp in sub_ct.groupby(["scenario_period", "cal_shift_dir"]):
                dir_lbl = "-28d (Earlier)" if cdir == "-28d" else "+28d (Later)"
                ct_sum_rows.append({
                    "audit_type": "calendar_shift_coldtail_summary",
                    "city_or_stratum": f"{grp_lbl} — {len(grp)} {dir_lbl} Shifted Cities",
                    "scenario_period": sc_l,
                    "cal_shift_dir": dir_lbl,
                    "elev_offset_m": np.nan,
                    "metric_base_or_trad": round(float(grp["metric_base_or_trad"].mean()), 2),
                    "metric_alt_or_shifted": round(float(grp["metric_alt_or_shifted"].mean()), 2),
                    "delta_val": round(float(grp["delta_val"].mean()), 2),
                    "aux_base_or_trad": round(float(grp["aux_base_or_trad"].mean()), 2),
                    "aux_alt_or_shifted": round(float(grp["aux_alt_or_shifted"].mean()), 2),
                    "aux_delta_val": round(float(grp["aux_delta_val"].mean()), 2),
                    "note": (f"Cold-start exposure metric=P(Start T<4°C, %); aux=P(DynMean WBGT<5°C, %); "
                             f"max city P(Start T<4°C) after shift={grp['metric_alt_or_shifted'].max():.1f}% "
                             f"({grp.loc[grp['metric_alt_or_shifted'].idxmax(), 'city_or_stratum']})"),
                })

    t7f_df = pd.DataFrame(elev_sens_rows + pow_bias_rows + boot_rows + ct_sum_rows + coldtail_rows)
    t7f_df.to_csv(os.path.join(TAB_DIR, "table7f_cmip6_elevation_and_coldtail_audit.csv"), index=False)
    print("\n=== Table 7F: CMIP6 Elevation Sensitivity, POWER Cold-Bias Calibration, 20-Yr Block Bootstrap & Matched Cold-Tail Audit ===")
    print(t7f_df[t7f_df["audit_type"] != "calendar_shift_coldtail_city"][[
        "audit_type", "city_or_stratum", "cal_shift_dir", "metric_base_or_trad",
        "metric_alt_or_shifted", "delta_val", "aux_base_or_trad", "aux_alt_or_shifted", "aux_delta_val"
    ]].to_string(index=False))

    n_inv = int((vuln["fut_wbgt"] < vuln["ssp245_wbgt"]).sum())
    print(f"\nScenario ordering QA (2041-2060 SSP5-8.5 < SSP2-4.5 inversions): {n_inv}/{n_c_tot} cities")
    print(f"Pre-dawn cities under unconstrained -90m: {vuln.loc[vuln['e90_is_predawn'], 'city'].tolist()}")
    print(f"Calendar shift N/A cities (already at annual thermal minimum): "
          f"{vuln.loc[~vuln['cal_shift_feasible'], 'city'].tolist()}")

    print("\n=== Table 7D (v5): Global CMIP6 Playability Summary (Modern Statutory DST + Annual Participation Weights) ===")
    print(gsum_df[gsum_df["cohort_weighting"].isin([lbl_nt, lbl_all_wt])][[
        "cohort_weighting", "n_cities", "n_cal_shifted", "mean_eff_shift_min", "scenario", "period", "policy",
        "mean_peak_wbgt_c", "peak_gcm_min", "peak_gcm_max",
        "mean_prob_ge18_pct", "mean_prob_ge21_pct", "p21_gcm_min", "p21_gcm_max", "mean_prob_dyn_mean_ge18_pct", "mean_prob_dyn_mean_ge21_pct"
    ]].to_string(index=False))

    print("\n=== Top 15 Cities by 2041-2060 SSP5-8.5 Peak>=21 C Surge ===")
    print(vuln.head(15)[[
        "city", "base_wbgt", "ssp245_wbgt", "fut_wbgt", "base_p21", "ssp245_p21", "fut_p21",
        "delta_p21_585_pp", "fut_e90_p21", "fut_dsafe_p21", "fut_cal_p21", "e90_is_predawn"
    ]].to_string(index=False))


def main():
    ed_sum = pd.read_parquet(os.path.join(PROC_DIR, "edition_summary.parquet"))
    rec    = pd.read_parquet(os.path.join(PROC_DIR, "runner_exposure_outcomes.parquet"))
    rec    = rec[~rec["is_elite"]].copy()
    era5   = pd.read_parquet(os.path.join(WEATH_DIR, "era5_hourly_all_editions.parquet"))

    cities = ed_sum.groupby("city").agg(lat=("course_lat", "first"), lon=("course_lon", "first")).reset_index()
    landmask_audit = audit_cmip6_landmask(cities)
    power_df       = load_nasa_power(cities)
    power_recent   = load_or_fetch_nasa_power_recent(cities)
    deltas         = load_or_fetch_cmip6_20yr(cities, landmask_audit)
    compute_playability_projections(ed_sum, rec, era5, power_df, power_recent, deltas)
    print("\nStep 05B (v5.3) completed successfully.")


if __name__ == "__main__":
    main()
