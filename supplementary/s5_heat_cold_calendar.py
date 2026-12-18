"""Supplementary analysis 5 (exploratory): heat-cold calendar trade-off curve for the 28 lowland non-tropical cities.

Reuses the project's own CMIP6 playability machinery (src/05b_cmip6_climate_projections.py: NASA POWER
1995-2014 daily baseline, smoothed 5-GCM monthly deltas, DST-aware solar-time diurnal profiles, Liljegren
WBGT along the city's 5 runner-duration quantiles). For each city the race window is moved 0-8 weeks
in the city's cooler direction (the direction src/05b chose for its 4-week shift; cities already at their
annual thermal minimum stay unshifted, as in the paper's matched denominator), and we record per scenario:

  heat  P(field-mean peak WBGT >= 21 degC)              (paper's heat metric)
  cold  P(start air temperature < 4 / 2 / 0 degC)      (paper's cold-start flag and two stricter cut-offs)
        P(field-mean dynamic WBGT < 5 degC)             (paper's auxiliary cold metric)
  union P(heat flag OR start T < 4 degC) on the same race day

Validation: k=0 and k=4 must reproduce table7d / table7f (5.15/0.31% heat and 7.88/24.72% cold, historical;
11.82/1.66% heat and 4.01/15.34% cold, SSP5-8.5 2041-2060; 10.07/1.27% heat, SSP2-4.5 2041-2060).

Output: outputs/supplementary/r1_t6_heat_cold_calendar_city.csv, r1_t6b_heat_cold_calendar_summary.csv
usage: python -I supplementary/s5_heat_cold_calendar.py [n_cities_for_timing_test]
"""
import importlib.util
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from r1_common import PROC, PROJ, ensure_out, read_runner

SRC = PROJ + "/src"
sys.path.insert(0, SRC)
_spec = importlib.util.spec_from_file_location("m5b", SRC + "/05b_cmip6_climate_projections.py")
m5b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m5b)

out = ensure_out()
t0 = time.time()
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
ed_sum = pd.read_parquet(PROC + "/edition_summary.parquet")
era5 = pd.read_parquet(PROJ + "/data/weather/era5_hourly_all_editions.parquet")
rec = read_runner(["city", "is_elite", "t_half_proj"])
rec = rec[~rec["is_elite"]]

ed_c = ed_sum.copy()
ed_c["doy"] = pd.to_datetime(ed_c["race_date"]).dt.dayofyear
ed_c["start_hr"] = ed_c["start_local"].map(m5b.parse_start_hour_strict)
city_tz_map = era5.groupby("city")["timezone"].first().to_dict()
rec["dur_proj_h"] = (2.0 * rec["t_half_proj"]) / 3600.0  # same dtype path as src/05b
durs_map = {str(c): np.percentile(g["dur_proj_h"].to_numpy(), [10, 30, 50, 70, 90])
            for c, g in rec.groupby("city", observed=True)}
del rec
cities = ed_c.groupby("city").agg(
    climate_zone=("climate_zone", "first"), lat=("course_lat", "first"), lon=("course_lon", "first"),
    median_doy=("doy", lambda s: int(round(np.median(s)))), start_hr=("start_hr", "median"),
    wave_span_min=("wave_span_min", "median")).reset_index()
power_df = m5b.load_nasa_power(cities)
solar_profs, global_prof = m5b.build_city_solar_profiles(ed_c, era5)
deltas = pd.read_parquet(PROJ + "/data/weather/cmip6_5gcm_20yr_deltas_v5.parquet")
deltas = deltas[deltas["city"].isin(set(cities["city"]))]
lut = m5b.smooth_and_interp_doy_deltas(deltas)
gcms = sorted(deltas["gcm"].unique().tolist())
assert len(gcms) == 5
PER = "Mid-Century (2041–2060)"
print(f"setup done ({time.time()-t0:.0f}s)")


# --- the three helpers nested inside src/05b compute_playability_projections, unchanged ---
def circular_doy_mask(doy_arr, center, half_win=14):
    diff = np.abs(doy_arr - center)
    diff = np.minimum(diff, 365 - diff)
    return diff <= half_win


def prep_daily_arrays_with_dst(sub_d, tz_name):
    valid = (sub_d["tmax_c"].notna() & sub_d["tmin_c"].notna() & sub_d["rh_pct"].notna() &
             sub_d["wind10m_mps"].notna() & sub_d["rad_kwh_m2"].notna() & sub_d["ps_kpa"].notna())
    sd = sub_d[valid]
    utc_offs = m5b.date_utc_offset_hours(sd["date"], tz_name, ref_year=2050)
    yrs = pd.to_datetime(sd["date"]).dt.year.to_numpy(dtype=int)
    return (sd["tmax_c"].to_numpy(dtype=np.float64), sd["tmin_c"].to_numpy(dtype=np.float64),
            sd["rh_pct"].to_numpy(dtype=np.float64), sd["wind10m_mps"].to_numpy(dtype=np.float64),
            sd["rad_kwh_m2"].to_numpy(dtype=np.float64), sd["ps_kpa"].to_numpy(dtype=np.float64) * 10.0,
            sd["doy"].to_numpy(dtype=int), utc_offs, yrs)


def eval_window(arr_9, center_doy, lat, lon, prof_sol, st_h, wspan_h, durs5, d_tmax=None, d_tmin=None, d_rh=None):
    n_d = len(arr_9[0])
    pk_all, mn_all, st_all = np.empty(n_d), np.empty(n_d), np.empty(n_d)
    offs = arr_9[7]
    for u_off in np.unique(offs):
        m_o = offs == u_off
        prof_clk = m5b.map_solar_profile_to_clock(prof_sol, lon, float(u_off))
        cz_24, rf_24 = m5b.analytical_local_solar_profile(lat, lon, center_doy, float(u_off))
        res = m5b.eval_runner_dist_wbgt(
            arr_9[0][m_o], arr_9[1][m_o], arr_9[2][m_o], arr_9[3][m_o], arr_9[4][m_o], arr_9[5][m_o],
            prof_clk, cz_24, rf_24, st_h, wspan_h, durs5,
            d_tmax=0.0 if d_tmax is None else d_tmax[m_o], d_tmin=0.0 if d_tmin is None else d_tmin[m_o],
            d_rh=0.0 if d_rh is None else d_rh[m_o], return_start_t=True)
        pk_all[m_o], mn_all[m_o], st_all[m_o] = res[0], res[1], res[3]
    return pk_all, mn_all, st_all


def metrics(pk, mn, st):
    heat = pk >= 21.0
    return {"heat_p21": 100 * heat.mean(), "cold_t4": 100 * (st < 4.0).mean(), "cold_t2": 100 * (st < 2.0).mean(),
            "cold_t0": 100 * (st < 0.0).mean(), "cold_wbgt5": 100 * (mn < 5.0).mean(),
            "union_heat_or_t4": 100 * (heat | (st < 4.0)).mean(), "peak_wbgt_mean": pk.mean()}


low = cities[(~cities["city"].isin(m5b.TROPICAL_ARID_CITIES)) & (cities["city"] != "Mexico City")]
if LIMIT:
    low = low.head(LIMIT)
rows = []
for crow in low.itertuples(index=False):
    city, lat, lon = crow.city, float(crow.lat), float(crow.lon)
    doy0, st0, wspan_h = int(crow.median_doy), float(crow.start_hr), float(crow.wave_span_min) / 60.0
    tz, prof, durs5 = city_tz_map[city], solar_profs.get(city, global_prof), durs_map[city]
    df_p = power_df[power_df["city"] == city]
    doys = df_p["doy"].to_numpy()

    def window(center):
        return prep_daily_arrays_with_dst(df_p[circular_doy_mask(doys, center, 14)], tz)

    arr0 = window(doy0)
    base_pk = eval_window(arr0, doy0, lat, lon, prof, st0, wspan_h, durs5)[0].mean()
    dm, dp = ((doy0 - 28 - 1) % 365) + 1, ((doy0 + 28 - 1) % 365) + 1
    pk_m = eval_window(window(dm), dm, lat, lon, prof, st0, wspan_h, durs5)[0].mean()
    pk_p = eval_window(window(dp), dp, lat, lon, prof, st0, wspan_h, durs5)[0].mean()
    feasible = min(pk_m, pk_p) <= base_pk - 0.20
    direction = (-1 if pk_m <= pk_p else 1) if feasible else 0
    cache = {}
    for k in range(9):
        doy_k = ((doy0 + direction * 7 * k - 1) % 365) + 1
        if doy_k in cache:
            for r in cache[doy_k]:
                rows.append({**r, "shift_weeks": k})
            continue
        arr = window(doy_k)
        doy_idx = np.clip(arr[6] - 1, 0, 365)
        recs = []
        pk, mn, st = eval_window(arr, doy_k, lat, lon, prof, st0, wspan_h, durs5)
        recs.append({"city": city, "direction": {-1: "earlier", 1: "later", 0: "unshifted (annual minimum)"}[direction],
                     "scenario": "Historical 1995-2014", **metrics(pk, mn, st), "n_days": len(pk)})
        for scen in ("SSP2-4.5", "SSP5-8.5"):
            per_g = []
            for gcm in gcms:
                dtx, dtn, drh = lut[(city, gcm, scen, PER)]
                pk, mn, st = eval_window(arr, doy_k, lat, lon, prof, st0, wspan_h, durs5,
                                         dtx[doy_idx], dtn[doy_idx], drh[doy_idx])
                per_g.append(metrics(pk, mn, st))
            mg = pd.DataFrame(per_g)
            r = {"city": city, "direction": recs[0]["direction"], "scenario": f"{scen} 2041-2060", "n_days": len(pk)}
            r.update(mg.mean().to_dict())
            r["heat_p21_gcm_min"], r["heat_p21_gcm_max"] = mg["heat_p21"].min(), mg["heat_p21"].max()
            r["cold_t4_gcm_min"], r["cold_t4_gcm_max"] = mg["cold_t4"].min(), mg["cold_t4"].max()
            recs.append(r)
        cache[doy_k] = recs
        for r in recs:
            rows.append({**r, "shift_weeks": k})
    print(f"  {city:14s} dir={direction:+d} done ({time.time()-t0:.0f}s)", flush=True)

cdf = pd.DataFrame(rows)
cdf.to_csv(out + "/r1_t6_heat_cold_calendar_city.csv", index=False)
mcols = ["heat_p21", "cold_t4", "cold_t2", "cold_t0", "cold_wbgt5", "union_heat_or_t4", "peak_wbgt_mean"]
summ = cdf.groupby(["scenario", "shift_weeks"])[mcols].mean().reset_index()
# per-city optimum of the union metric
opt = cdf.loc[cdf.groupby(["scenario", "city"])["union_heat_or_t4"].idxmin(), ["scenario", "city", "shift_weeks",
                                                                                  "union_heat_or_t4"]]
opt_s = opt.groupby("scenario").agg(median_opt_shift_weeks=("shift_weeks", "median"),
                                    n_opt_at_0=("shift_weeks", lambda s: int((s == 0).sum())),
                                    n_opt_1to3=("shift_weeks", lambda s: int(s.between(1, 3).sum())),
                                    n_opt_4plus=("shift_weeks", lambda s: int((s >= 4).sum())),
                                    mean_union_at_city_optimum=("union_heat_or_t4", "mean")).reset_index()
summ.to_csv(out + "/r1_t6b_heat_cold_calendar_summary.csv", index=False)
opt.to_csv(out + "/r1_t6c_heat_cold_city_optimum.csv", index=False)
pd.set_option("display.width", 200)
print(summ.round(2).to_string())
print(opt_s.to_string())
print(f"saved ({time.time()-t0:.0f}s)")
