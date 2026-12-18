"""Supplementary analysis 4: DNF selection tipping-point (pattern-mixture) analysis for the within-runner LRPD25 slope.

The cohort contains finishers only. For each edition we add imputed non-finisher records for linked
repeat runners and re-estimate the main runner x city FE slope (LRPD25 pp/degC on dynamic WBGT + age):

  * DNF rate d_e = d(w_e): flat or rising with the edition's mean dynamic WBGT (scenario grid), and one
    scenario calibrated on the strict-DNF editions in edition_summary (dnf_rate_pct available).
  * Expected strain of an imputed non-finisher q_e (fractional outcome, so the LPM is the exact expectation
    over Bernoulli draws): 0, the edition's finisher rate, twice it, 1, and an adversarial pattern
    (q=1 in editions cooler than the city mean, 0 in warmer ones).
  * Which runners: drawn from the city's linked pool (runner x city groups, including runners with one
    finish there) not finishing that edition; uniform, or tilted towards slower runners (successive
    sampling with weights exp(0.5 z_pace), Efraimidis-Spirakis keys).
  Expected count per edition = linked finishers x d/(1-d). Exposure = edition mean dynamic WBGT of linked
  finishers; age = runner's mean age shifted by the year difference. M = 5 random assignments per scenario.
  Two tipping-point searches: (i) adversarial q pattern with a flat DNF rate; (ii) q=0 (non-finishers would
  not have been strained) with a DNF rate rising with WBGT, slope grid in pp per degC.

The FE slope is computed from per-group sufficient statistics (singleton groups carry no within-group
variation, so this equals demeaning over groups with >=2 rows). The finisher-only slopes reproduce the
paper's +1.5521 (all) and +1.4143 (excluding halted editions).

Output: outputs/supplementary/r1_t5_dnf_tipping.csv, r1_t5b_strict_dnf_calibration.csv
usage: python -I -u supplementary/s4_dnf_tipping.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from r1_common import BASE_COLS, PROC, ensure_out, read_runner

out = ensure_out()
t0 = time.time()
M = 5
rep = read_runner(BASE_COLS + ["pace_1st_min_km"], filters=[("is_elite", "==", False), ("runner_n_editions", ">=", 2)])
rep = rep[rep["runner_hash"] != 0].reset_index(drop=True)
med_age = float(rep["age_clean"].median())  # same fill as the paper's within-runner models
rep["age_f"] = rep["age_clean"].fillna(med_age).astype(np.float64)
rep["w"] = rep["wbgt_dyn_mean_c"].astype(np.float64)
rep["y"] = rep["collapse_25pct"].astype(np.float64) * 100.0
rep["city_s"] = rep["city"].astype(str)
rep["g"] = rep.groupby(["runner_hash", "city_s"], sort=False).ngroup()
assert not rep.duplicated(["g", "edition_id"]).any()
print(f"linked repeat rows {len(rep):,}; runner x city groups {rep['g'].nunique():,} ({time.time()-t0:.0f}s)")

ed_sum = pd.read_parquet(PROC + "/edition_summary.parquet")
cal = ed_sum[ed_sum["dnf_rate_pct"].notna()][["city", "year", "wbgt_dyn_mean_c", "dnf_rate_pct", "strict_dnf_rate_pct"]]
print("editions with DNF data:\n", cal.to_string(index=False))
cal = cal[cal["strict_dnf_rate_pct"].notna()]
gfit, afit = np.polyfit(cal["wbgt_dyn_mean_c"] - 12.0, cal["strict_dnf_rate_pct"] / 100.0, 1)
print(f"  strict-DNF linear fit on {len(cal)} editions: d(12 degC) = {afit:.4f}, slope = {gfit*100:.3f} pp per degC")

# global centring constants (within-group demeaning is invariant to them; they only help numerically)
CY, CW, CA = 0.0, float(rep["w"].mean()), float(rep["age_f"].mean())


class Cohort:
    def __init__(self, d):
        self.G = int(d["g"].max()) + 1
        g = d["g"].to_numpy()
        y, w, a = d["y"].to_numpy() - CY, d["w"].to_numpy() - CW, d["age_f"].to_numpy() - CA
        self.base = self.stats(g, y, w, a)
        ed = d.groupby("edition_id").agg(city=("city_s", "first"), year=("year", "first"), n=("y", "size"),
                                         w_e=("w", "mean"), r_e=("y", "mean"), halted=("is_halted_edition", "first"))
        ed["r_e"] /= 100.0
        ed["w_city_mean"] = ed.groupby("city")["w_e"].transform("mean")
        self.ed = ed.reset_index()
        grp = d.groupby("g").agg(city=("city_s", "first"), age=("age_f", "mean"), yr=("year", "mean"),
                                 pace=("pace_1st_min_km", "mean"))
        pz = ((grp["pace"] - grp["pace"].mean()) / grp["pace"].std()).fillna(0.0)
        self.age = np.zeros(self.G); self.age[grp.index] = grp["age"].to_numpy()
        self.yr = np.zeros(self.G); self.yr[grp.index] = grp["yr"].to_numpy()
        self.pz = np.zeros(self.G); self.pz[grp.index] = pz.to_numpy()
        pools = {c: np.sort(gg.index.to_numpy()) for c, gg in grp.groupby("city")}
        fin = {e: np.unique(v.to_numpy()) for e, v in d.groupby("edition_id")["g"]}
        # linked runners of the city who did not finish this edition (candidate non-finishers)
        self.avail = [pools[r.city][~np.isin(pools[r.city], fin[r.edition_id], assume_unique=True)]
                      for r in self.ed.itertuples()]

    def stats(self, g, y, w, a):
        bc = lambda v: np.bincount(g, weights=v, minlength=self.G)
        return np.stack([np.bincount(g, minlength=self.G).astype(np.float64), bc(y), bc(w), bc(a),
                         bc(w * y), bc(a * y), bc(w * w), bc(w * a), bc(a * a)])

    def slope(self, S):
        n, sy, sw, sa, swy, say, sww, swa, saa = S
        k = n >= 2
        n, sy, sw, sa, swy, say, sww, swa, saa = (v[k] for v in (n, sy, sw, sa, swy, say, sww, swa, saa))
        Www, Wwa, Waa = (sww - sw * sw / n).sum(), (swa - sw * sa / n).sum(), (saa - sa * sa / n).sum()
        Wwy, Way = (swy - sw * sy / n).sum(), (say - sa * sy / n).sum()
        return float(np.linalg.solve([[Www, Wwa], [Wwa, Waa]], [Wwy, Way])[0]), int(n.sum())

    def run(self, d_arr, q_arr, tilt, seed):
        rng = np.random.default_rng(seed)
        gs, ys, ws, as_ = [], [], [], []
        for i, r in enumerate(self.ed.itertuples()):
            de = float(np.clip(d_arr[i], 0.0, 0.95))
            m = min(int(round(r.n * de / (1.0 - de))), len(self.avail[i]))
            if m == 0:
                continue
            av = self.avail[i]
            if tilt:
                keys = np.log(rng.random(len(av))) / np.exp(tilt * self.pz[av])
                pick = av[np.argpartition(keys, len(av) - m)[len(av) - m:]]
            else:
                pick = rng.choice(av, size=m, replace=False)
            gs.append(pick)
            ys.append(np.full(m, 100.0 * float(np.clip(q_arr[i], 0.0, 1.0)) - CY))
            ws.append(np.full(m, r.w_e - CW))
            as_.append(self.age[pick] + (r.year - self.yr[pick]) - CA)
        if not gs:
            return self.slope(self.base)[0], 0
        g = np.concatenate(gs)
        S = self.base + self.stats(g, np.concatenate(ys), np.concatenate(ws), np.concatenate(as_))
        return self.slope(S)[0], len(g)


def arr(fun, ed):
    return np.array([fun(r) for _, r in ed.iterrows()], dtype=np.float64)


D_MODELS = {
    "flat 2%": lambda r: 0.02,
    "flat 5%": lambda r: 0.05,
    "2% at 12 degC, +0.25 pp/degC": lambda r: max(0.005, 0.02 + 0.0025 * (r["w_e"] - 12)),
    "2% at 12 degC, +0.5 pp/degC": lambda r: max(0.005, 0.02 + 0.005 * (r["w_e"] - 12)),
    "2% at 12 degC, +1.0 pp/degC": lambda r: max(0.005, 0.02 + 0.010 * (r["w_e"] - 12)),
    "strict-DNF calibrated": lambda r: max(0.003, afit + gfit * (r["w_e"] - 12)),
}
Q_MODELS = {
    "q=0 (no non-finisher strained)": lambda r: 0.0,
    "q=finisher rate (MAR within edition)": lambda r: r["r_e"],
    "q=2 x finisher rate": lambda r: 2 * r["r_e"],
    "q=1 (all strained)": lambda r: 1.0,
    "adversarial: q=1 if cooler than city mean, else 0": lambda r: 1.0 if r["w_e"] < r["w_city_mean"] else 0.0,
}
TILTED = ("2% at 12 degC, +0.5 pp/degC", "strict-DNF calibrated")

rows = []


def record(cohort, dn, qn, sel, res, b0, n_fin, mean_d):
    bs = np.array([r[0] for r in res])
    n_add = float(np.mean([r[1] for r in res]))
    rows.append({"cohort": cohort, "dnf_model": dn, "q_model": qn, "selection": sel,
                 "slope_mean": bs.mean(), "slope_min": bs.min(), "slope_max": bs.max(),
                 "ratio_to_finisher_only": bs.mean() / b0, "imputed_rows": int(n_add),
                 "nominal_mean_dnf_rate_pct": mean_d, "realised_dnf_share_pct": 100 * n_add / (n_add + n_fin)})
    return bs


for cohort in ("all", "excl. halted"):
    d = rep[~rep["is_halted_edition"]].reset_index(drop=True) if cohort == "excl. halted" else rep
    C = Cohort(d)
    n_fin = int(C.ed["n"].sum())
    b0, n0 = C.slope(C.base)
    print(f"[{cohort}] finisher-only slope {b0:.4f} pp/degC on {n0:,} rows in groups with >=2 finishes; "
          f"{len(C.ed)} editions ({time.time()-t0:.0f}s)", flush=True)
    record(cohort, "none (finishers only)", "-", "-", [(b0, 0)], b0, n_fin, 0.0)
    for dn, dfun in D_MODELS.items():
        d_arr = arr(dfun, C.ed)
        mean_d = float(np.average(np.clip(d_arr, 0, 0.95), weights=C.ed["n"])) * 100
        for qn, qfun in Q_MODELS.items():
            q_arr = arr(qfun, C.ed)
            for tilt in (0.0, 0.5):
                if tilt and dn not in TILTED:
                    continue
                res = [C.run(d_arr, q_arr, tilt, 1000 + s) for s in range(M)]
                sel = "slower-tilted (exp(0.5 z_pace))" if tilt else "uniform in city pool"
                bs = record(cohort, dn, qn, sel, res, b0, n_fin, mean_d)
                print(f"  {dn:30s} | {qn:48s} | tilt {tilt}: {bs.mean():+.4f} ({bs.min():+.4f},{bs.max():+.4f}) "
                      f"ratio {bs.mean()/b0:.3f} ({time.time()-t0:.0f}s)", flush=True)
    # tipping search (i): adversarial outcome pattern, flat DNF rate
    q_adv = arr(Q_MODELS["adversarial: q=1 if cooler than city mean, else 0"], C.ed)
    for dflat in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        res = [C.run(np.full(len(C.ed), dflat), q_adv, 0.0, 2000 + s) for s in range(3)]
        bs = record(cohort, f"flat {dflat:.0%} (tipping search i)", "adversarial: q=1 if cooler than city mean, else 0",
                    "uniform in city pool", res, b0, n_fin, dflat * 100)
        print(f"  tipping i, adversarial flat {dflat:.0%}: {bs.mean():+.4f} "
              f"(realised DNF share {rows[-1]['realised_dnf_share_pct']:.1f}%) ({time.time()-t0:.0f}s)", flush=True)
    # tipping search (ii): q=0, DNF rising with WBGT (2% at 12 degC + s per degC)
    q0 = np.zeros(len(C.ed))
    for s_pp in (1.0, 2.0, 3.0, 5.0, 8.0):
        d_arr = np.maximum(0.005, 0.02 + s_pp / 100.0 * (C.ed["w_e"].to_numpy() - 12.0))
        mean_d = float(np.average(np.clip(d_arr, 0, 0.95), weights=C.ed["n"])) * 100
        res = [C.run(d_arr, q0, 0.0, 3000 + s) for s in range(3)]
        bs = record(cohort, f"2% at 12 degC, +{s_pp:g} pp/degC (tipping search ii)", "q=0 (no non-finisher strained)",
                    "uniform in city pool", res, b0, n_fin, mean_d)
        print(f"  tipping ii, q=0, +{s_pp:g} pp/degC (nominal mean DNF {mean_d:.1f}%, realised "
              f"{rows[-1]['realised_dnf_share_pct']:.1f}%): {bs.mean():+.4f} ({time.time()-t0:.0f}s)", flush=True)
pd.DataFrame(rows).to_csv(out + "/r1_t5_dnf_tipping.csv", index=False)
cal.to_csv(out + "/r1_t5b_strict_dnf_calibration.csv", index=False)
print(f"saved r1_t5_dnf_tipping.csv ({time.time()-t0:.0f}s)")
