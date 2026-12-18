"""Supplementary analysis 6: natural-experiment check of the start-time counterfactual model.

Nine cities changed their gun time across editions (Boston, Chicago, Cologne, Dubai, London, New York, Oslo,
Paris, Prague; 94 editions). For every runner in those editions we rebuild the four dynamic exposure features
exactly as src/05 does (60-step course clock, imputed wave offset, ERA5 hourly WBGT of that race day) twice:
at the actual gun time and at the city's reference gun time (median across its editions), and predict LRPD25
with the leave-city-out LightGBM fold model that never saw that city. Then

  pred_ref = predicted rate had the edition started at the reference time (weather-of-the-day component)
  d_pred   = pred_actual - pred_ref (model-projected effect of the actual start-time change)

A. Edition level (WLS by finishers, city FE):  observed ~ pred_ref + d_pred. A calibrated start-time effect
   gives gamma(d_pred) = 1; no real effect gives 0.
B. Edition level, model-free: observed ~ fixed-clock WBGT (city reference window) + start shift (h);
   compared with the model-projected per-hour effect (same regression with d_pred as outcome).
C. Within-runner (same-city repeat runners, runner x city FE): LRPD25 ~ pred_ref + d_pred.
Inference: city-clustered (G = 9) restricted wild cluster bootstrap (Webb, B = 9,999; Rademacher enumerated).

Output: outputs/supplementary/r1_t7_natural_experiment.csv, r1_t7b_natural_experiment_editions.csv
usage: python -I supplementary/s6_natural_experiment.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lightgbm as lgb
import numpy as np
import pandas as pd

from r1_common import PROC, PROJ, ClusterOLS, demean, draw_weights, ensure_out, read_runner

out = ensure_out()
t0 = time.time()
MOD = PROC + "/models"
meta = json.load(open(MOD + "/model_metadata.json", encoding="utf-8"))
feat_names, med_age = meta["feature_names"], float(meta["median_age"])
cz_map = {c: i for i, c in enumerate(meta["climate_zone_categories"])}
city_fold = meta["city_to_lco_fold"]
boosters = [lgb.Booster(model_str=open(f"{MOD}/lgb_collapse_lco_fold{k}.txt", encoding="utf-8").read()) for k in range(5)]


def hr(s):
    p = str(s).strip().split(":")
    return float(int(p[0])) + float(int(p[1])) / 60.0


ed = pd.read_parquet(PROC + "/edition_summary.parquet")
ed["city"] = ed["city"].astype(str)  # plain strings: get_dummies on a categorical would add all-zero columns
n_start = ed.groupby("city")["start_local"].nunique()
var_cities = sorted(n_start[n_start > 1].index)
ed = ed[ed["city"].isin(var_cities)].copy()
ed["s_e"] = ed["start_local"].map(hr)
ed["s_ref"] = ed.groupby("city")["s_e"].transform("median")
eids = ed["edition_id"].astype(int).tolist()
print("cities:", var_cities, f"editions {len(ed)}")

era5 = pd.read_parquet(PROJ + "/data/weather/era5_hourly_all_editions.parquet",
                       columns=["edition_id", "local_hour", "wbgt_c"])
era5 = era5[era5["edition_id"].isin(eids)].sort_values(["edition_id", "local_hour"])
wlut = {int(e): g["wbgt_c"].to_numpy(dtype=np.float64) for e, g in era5.groupby("edition_id")}
HRS = np.arange(24, dtype=np.float64)

cols = ["edition_id", "city", "year", "is_elite", "is_halted_edition", "collapse_25pct", "pace_1st_min_km", "sex",
        "age_clean", "elev_gain_m", "climate_zone", "t_half_proj", "wave_idx", "wbgt_dyn_mean_c", "wbgt_dyn_peak_c",
        "heat_load_gt18", "heat_load_gt21", "runner_hash", "runner_n_editions"]
rec = read_runner(cols, filters=[("edition_id", "in", eids)])
rec = rec[~rec["is_elite"]].reset_index(drop=True)
print(f"runners {len(rec):,} ({time.time()-t0:.0f}s)")

MID = (np.arange(60, dtype=np.float64) + 0.5) / 60.0


def exposures(d, wb, start_h, wspan_h):
    dur = (2.0 * d["t_half_proj"].to_numpy(dtype=np.float64)) / 3600.0
    r_start = start_h + (d["wave_idx"].to_numpy(dtype=np.float64) / 3.0) * wspan_h
    seg = np.clip(r_start[:, None] + dur[:, None] * MID[None, :], 0.0, 23.0)
    ws = np.interp(seg, HRS, wb)
    dt = dur / 60.0
    return (ws.mean(1), ws.max(1), np.maximum(ws - 18.0, 0).sum(1) * dt, np.maximum(ws - 21.0, 0).sum(1) * dt)


pred_act = np.empty(len(rec))
pred_ref = np.empty(len(rec))
max_dev = 0.0
for eid, idx in rec.groupby("edition_id").indices.items():
    e = ed.loc[ed["edition_id"] == eid].iloc[0]
    d = rec.iloc[idx]
    base = pd.DataFrame({
        "pace_1st_min_km": d["pace_1st_min_km"].to_numpy(dtype=np.float32),
        "sex_female": (d["sex"] == "F").astype(np.int8).to_numpy(),
        "age_clean": d["age_clean"].fillna(med_age).to_numpy(dtype=np.float32),
        "age_missing": d["age_clean"].isna().astype(np.int8).to_numpy(),
        "elev_gain_m": d["elev_gain_m"].to_numpy(dtype=np.float32),
        "climate_zone_id": d["climate_zone"].astype(str).map(cz_map).to_numpy(dtype=np.int8),
    })
    bst = boosters[city_fold[e["city"]]]
    wspan = float(e["wave_span_min"]) / 60.0
    for start, store in ((e["s_e"], pred_act), (e["s_ref"], pred_ref)):
        wm, wp, h18, h21 = exposures(d, wlut[int(eid)], start, wspan)
        if start == e["s_e"]:
            max_dev = max(max_dev, float(np.max(np.abs(wm - d["wbgt_dyn_mean_c"].to_numpy()))))
        X = base.copy()
        X["wbgt_dyn_mean_c"], X["wbgt_dyn_peak_c"] = wm.astype(np.float32), wp.astype(np.float32)
        X["heat_load_gt18"], X["heat_load_gt21"] = h18.astype(np.float32), h21.astype(np.float32)
        store[idx] = bst.predict(X[feat_names], validate_features=True) * 100.0
print(f"status-quo rebuild: max |w_mean - stored| = {max_dev:.4f} degC ({time.time()-t0:.0f}s)")
rec["pred_act"], rec["pred_ref"] = pred_act, pred_ref
rec["d_pred"] = rec["pred_act"] - rec["pred_ref"]
rec["y"] = rec["collapse_25pct"].astype(np.float64) * 100.0

# ---- edition table ----
E = rec.groupby("edition_id").agg(n=("y", "size"), y_obs=("y", "mean"), pred_act=("pred_act", "mean"),
                                  pred_ref=("pred_ref", "mean"), d_pred=("d_pred", "mean")).reset_index()
E = E.merge(ed[["edition_id", "city", "year", "is_halted_edition", "start_local", "s_e", "s_ref"]], on="edition_id")
E["shift_h"] = E["s_e"] - E["s_ref"]
E["wbgt_fixedclock"] = [float(np.interp(np.arange(r.s_ref, r.s_ref + 5.0001, 0.25), HRS, wlut[int(r.edition_id)]).mean())
                        for r in E.itertuples()]
E["year_c"] = E["year"] - 2018.0
E.to_csv(out + "/r1_t7b_natural_experiment_editions.csv", index=False)


def wls_fit(D, ycol, xcols, wcol="n"):
    dummies = pd.get_dummies(D["city"], dtype=float)
    X = pd.concat([D[xcols].astype(float), dummies], axis=1)
    sw = np.sqrt(D[wcol].to_numpy(dtype=np.float64)) if wcol else np.ones(len(D))
    return ClusterOLS(D[ycol].to_numpy(dtype=np.float64) * sw, X.to_numpy() * sw[:, None],
                      pd.factorize(D["city"])[0], list(X.columns))


rows = []
G = E["city"].nunique()
Vw, _ = draw_weights("webb", 9999, G, 20261206)
Vr, exact = draw_weights("rademacher", 9999, G, 20261206)


def report(label, m, j, null_vals=(0.0, 1.0), extra=None):
    r = {"analysis": label, "term": m.names[j], "estimate": m.beta[j], "n": m.N, "G": m.G,
         "se_cr1": m.se(j)}
    for nv in null_vals:
        r[f"p_webb_H0_{nv:g}"] = m.wcr_p(j, nv, Vw if m.G == G else draw_weights("webb", 9999, m.G, 1)[0])
        r[f"p_rademacher_H0_{nv:g}"] = m.wcr_p(j, nv, Vr if m.G == G else draw_weights("rademacher", 9999, m.G, 1)[0])
    lo, hi = m.wcr_ci(j, Vw if m.G == G else draw_weights("webb", 9999, m.G, 1)[0], span=30.0, ngrid=601)
    r["ci_webb_low"], r["ci_webb_high"] = lo, hi
    if extra:
        r.update(extra)
    rows.append(r)
    print(f"  {label:70s} {m.names[j]:16s} {m.beta[j]:+.3f} CI[{lo:+.3f},{hi:+.3f}] "
          + " ".join(f"{k}={v:.4f}" for k, v in r.items() if k.startswith("p_")))


for tag, D in (("all editions", E), ("excl. halted", E[~E["is_halted_edition"]].reset_index(drop=True))):
    m = wls_fit(D, "y_obs", ["pred_ref", "d_pred"])
    report(f"A. edition WLS, city FE [{tag}]: observed ~ pred_ref + d_pred", m, 1)
    report(f"A. edition WLS, city FE [{tag}]: observed ~ pred_ref + d_pred", m, 0)
    m = wls_fit(D, "y_obs", ["pred_ref", "d_pred", "year_c"])
    report(f"A2. + year trend [{tag}]", m, 1)
    mo = wls_fit(D, "y_obs", ["wbgt_fixedclock", "shift_h"])
    mm = wls_fit(D, "d_pred", ["wbgt_fixedclock", "shift_h"])
    D2 = D.assign(gap=D["y_obs"] - D["d_pred"])
    mg = wls_fit(D2, "gap", ["wbgt_fixedclock", "shift_h"])
    report(f"B. edition WLS, city FE [{tag}]: observed per hour later start", mo, 1, (0.0,),
           {"model_projected_per_hour": mm.beta[1]})
    report(f"B. difference observed - model-projected per hour [{tag}]", mg, 1, (0.0,))

# ---- C. within-runner ----
rr = rec[(rec["runner_hash"] != 0) & (rec["runner_n_editions"] >= 2)].copy()
rr["rc"] = rr.groupby(["runner_hash", rr["city"].astype(str)], sort=False).ngroup()
rr = rr[rr.groupby("rc")["edition_id"].transform("nunique") >= 2].reset_index(drop=True)
rr["city_s"] = rr["city"].astype(str)
for tag, D in (("all", rr), ("excl. halted", rr[~rr["is_halted_edition"]])):
    if tag != "all":
        D = D[D.groupby("rc")["edition_id"].transform("nunique") >= 2].reset_index(drop=True)
    X = demean(D, "rc", ["pred_ref", "d_pred"])
    y = demean(D, "rc", ["y"])[:, 0]
    m = ClusterOLS(y, X, pd.factorize(D["city_s"])[0], ["pred_ref", "d_pred"])
    report(f"C. within-runner (runner x city FE) [{tag}], {D['rc'].nunique():,} groups", m, 1)

res = pd.DataFrame(rows)
res.to_csv(out + "/r1_t7_natural_experiment.csv", index=False)
desc = E.groupby("city").agg(editions=("edition_id", "size"), starts=("start_local", lambda s: ",".join(sorted(set(s)))),
                             shift_range_h=("shift_h", lambda s: f"{s.min():+.2f} to {s.max():+.2f}"),
                             d_pred_range=("d_pred", lambda s: f"{s.min():+.2f} to {s.max():+.2f}"))
print(desc.to_string())
print(f"saved ({time.time()-t0:.0f}s)")
