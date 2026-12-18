import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, statsmodels.api as sm
from r1_common import ClusterOLS, draw_weights, score_boot_logit
rng = np.random.default_rng(1)
# 1) CR1 SE matches statsmodels; all-ones weight row reproduces t_obs
G, n = 20, 4000
cl = rng.integers(0, G, n); x = rng.normal(size=n) + rng.normal(size=G)[cl]; z = rng.normal(size=n)
y = 0.3 * x + 0.5 * z + rng.normal(size=n) + rng.normal(size=G)[cl]
X = np.c_[x, z, np.ones(n)]
m = ClusterOLS(y, X, cl, ["x", "z", "c"])
r = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl})
print("beta", m.beta[0], r.params[0], " se", m.se(0), r.bse[0])
V = np.ones((1, G)); p, tobs, ts = m.wcr(0, 0.1, V); print("all-ones t*", ts[0], "t_obs", tobs)
# 2) size of WCR under the null with few, heterogeneous clusters
rej = {"wcr": 0, "t": 0}; R = 300
from scipy import stats
for rep in range(R):
    G = 12; sizes = rng.integers(50, 800, G); cl = np.repeat(np.arange(G), sizes); n = len(cl)
    x = rng.normal(size=n) * (1 + 2 * (cl == 0)) + rng.normal(size=G)[cl]
    y = rng.normal(size=n) * (1 + 3 * (cl == 0)) + rng.normal(size=G)[cl]
    X = np.c_[x, np.ones(n)]; m = ClusterOLS(y, X, cl, ["x", "c"])
    Vw, _ = draw_weights("webb", 999, G, rep)
    rej["wcr"] += m.wcr_p(0, 0.0, Vw) <= 0.05
    rej["t"] += 2 * stats.t.sf(abs(m.beta[0] / m.se(0)), G - 1) <= 0.05
print("null rejection at 5% (G=12, 300 reps):", {k: v / R for k, v in rej.items()})
# 3) score bootstrap: restricted MLE matches statsmodels; null size
G, n = 25, 6000
cl = rng.integers(0, G, n); x = rng.normal(size=n); z = rng.normal(size=n)
eta = -1 + 0.4 * z + rng.normal(size=G)[cl] * 0.3
y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
X = np.c_[x, z, np.ones(n)]
Vr, _ = draw_weights("rademacher", 999, G, 3)
out = score_boot_logit(y, X, cl, 0, Vr); print("score boot (null true):", out)
rf = sm.GLM(y, X[:, 1:], family=sm.families.Binomial()).fit(); print("restricted grad check ok:", out["max_abs_restricted_grad"] < 1e-6)
y2 = (rng.random(n) < 1 / (1 + np.exp(-(eta + 0.25 * x)))).astype(float)
print("score boot (effect 0.25):", score_boot_logit(y2, X, cl, 0, Vr))
rejs = 0
for rep in range(200):
    eta = -1 + 0.4 * z + rng.normal(size=G)[cl] * 0.3
    yy = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    rejs += score_boot_logit(yy, X, cl, 0, Vr)["p"] <= 0.05
print("score boot null rejection (200 reps):", rejs / 200)
