"""Supplementary analysis 3: reconcile the within-runner LPM slope (+1.55 pp/degC) with the conditional-logit OR (1.1138/degC).

1. Re-draws the published 20,000-group clogit sample (seed 42) and refits it with statsmodels (check: OR 1.1138).
2. Vectorised exact conditional logit (elementary symmetric polynomials by group size), validated on that
   sample, then fitted on ALL discordant runner x city groups with a Liang-Zeger city sandwich.
3. Exact LPM decomposition: concordant groups (LRPD25 always 0 or always 1) have zero within-group outcome
   variation, so  b_all = b_disc x share, share = discordant share of residual within-group exposure variance.
4. Plug-in average marginal effect implied by the clogit OR (alpha_g solved per discordant group;
   concordant groups contribute 0), on the pp scale, for discordant rows and for all same-city rows.
5. Scale arithmetic at the 24.65% baseline.

Output: outputs/supplementary/r1_t4_fe_vs_clogit.csv
usage: python -I supplementary/s3_logit_reconcile.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.discrete.conditional_models import ConditionalLogit

from r1_common import ClusterOLS, demean, ensure_out, load_same_city

out = ensure_out()
t0 = time.time()
sc = load_same_city()
XS = ["w_mean", "age_f"]
y_sum = sc.groupby("rc")["collapse_25pct"].transform("sum")
y_cnt = sc.groupby("rc")["collapse_25pct"].transform("count")
is_disc = ((y_sum > 0) & (y_sum < y_cnt)).to_numpy()
disc = sc[is_disc].reset_index(drop=True)
n_disc_groups = disc["rc"].nunique()
print(f"same-city rows {len(sc):,}, groups {sc['rc'].nunique():,}; discordant groups {n_disc_groups:,} "
      f"({len(disc):,} rows) ({time.time()-t0:.0f}s)")


class CLogit:
    """Exact conditional logit for groups of any size (vectorised by group size)."""

    def __init__(self, d, xs, ycol="collapse_25pct", grp="rc", clu="city_s"):
        d = d.sort_values([grp, "edition_id"]).reset_index(drop=True)
        g_codes, g_uni = pd.factorize(d[grp], sort=True)
        self.n_groups = len(g_uni)
        X = d[xs].to_numpy(dtype=np.float64)
        Xm = X - pd.DataFrame(X).groupby(g_codes).transform("mean").to_numpy()  # within-group centring (invariant)
        y = d[ycol].to_numpy(dtype=np.float64)
        T = np.bincount(g_codes)
        starts = np.r_[0, np.cumsum(T)[:-1]]
        self.group_city = d[clu].to_numpy()[starts]
        self.buckets = []
        for t in np.unique(T):
            gs = np.where(T == t)[0]
            idx = starts[gs][:, None] + np.arange(t)[None, :]
            self.buckets.append((gs, Xm[idx], y[idx], y[idx].sum(1).astype(int)))
        self.k = len(xs)
        self.Xraw, self.y, self.g_codes, self.T, self.starts = X, y, g_codes, T, starts

    def group_ll(self, beta):
        ll = np.empty(self.n_groups)
        for gs, Xb, Yb, s in self.buckets:
            eta = Xb @ beta
            m = eta.max(1, keepdims=True)
            z = np.exp(eta - m)
            n, t = z.shape
            E = np.zeros((n, t + 1))
            E[:, 0] = 1.0
            for j in range(t):
                E[:, 1:] = E[:, 1:] + z[:, j:j + 1] * E[:, :-1]
            es = E[np.arange(n), s]
            ll[gs] = (Yb * eta).sum(1) - (np.log(es) + s * m[:, 0])
        return ll

    def fit(self, beta0=None, h=1e-5):
        f = lambda b: -self.group_ll(b).sum()
        b0 = np.zeros(self.k) if beta0 is None else beta0
        r = optimize.minimize(f, b0, method="BFGS", options={"gtol": 1e-8})
        b = r.x
        for _ in range(5):  # polish with Newton on numeric derivatives
            Sg = self.group_scores(b, h)
            g = Sg.sum(0)
            H = self.hessian(b, h)
            b = b - np.linalg.solve(H, g)
        self.beta = b
        Sg = self.group_scores(b, h)
        H = self.hessian(b, h)
        bread = np.linalg.inv(-H)
        S_c = pd.DataFrame(Sg).groupby(self.group_city).sum().to_numpy()
        G = S_c.shape[0]
        V = bread @ ((G / (G - 1.0)) * S_c.T @ S_c) @ bread
        self.se_cl = np.sqrt(np.diag(V))
        self.se_naive = np.sqrt(np.diag(bread))
        self.G = G
        return self

    def group_scores(self, b, h=1e-5):
        S = np.empty((self.n_groups, self.k))
        for i in range(self.k):
            e = np.zeros(self.k)
            e[i] = h
            S[:, i] = (self.group_ll(b + e) - self.group_ll(b - e)) / (2 * h)
        return S

    def hessian(self, b, h=1e-4):
        H = np.empty((self.k, self.k))
        for i in range(self.k):
            e = np.zeros(self.k)
            e[i] = h
            H[:, i] = (self.group_scores(b + e).sum(0) - self.group_scores(b - e).sum(0)) / (2 * h)
        return 0.5 * (H + H.T)

    def plugin_ame(self, j=0):
        """Solve alpha_g per group given beta; return per-row marginal effect of x_j on P(y=1)."""
        eta = self.Xraw @ self.beta
        s = np.bincount(self.g_codes, weights=self.y)
        a = np.log(s / (self.T - s)) - np.bincount(self.g_codes, weights=eta) / self.T
        for _ in range(100):
            p = 1.0 / (1.0 + np.exp(-(a[self.g_codes] + eta)))
            f = np.bincount(self.g_codes, weights=p) - s
            fp = np.bincount(self.g_codes, weights=p * (1 - p))
            step = f / fp
            a -= step
            if np.max(np.abs(step)) < 1e-12:
                break
        p = 1.0 / (1.0 + np.exp(-(a[self.g_codes] + eta)))
        return self.beta[j] * p * (1.0 - p), p


rows = []
# ---- 1. the published 20,000-group sample ----
disc_ids = disc["rc"].unique()  # first-appearance order, same as src/04's rc_pair strings
keep = set(np.random.default_rng(42).choice(disc_ids, size=20_000, replace=False))
d20 = disc[disc["rc"].isin(keep)].sort_values(["rc", "edition_id"]).reset_index(drop=True)
g20 = pd.factorize(d20["rc"], sort=True)[0]
res_sm = ConditionalLogit(d20["collapse_25pct"].to_numpy(dtype=np.float64), d20[XS].to_numpy(dtype=np.float64),
                          groups=g20).fit(disp=0)
mine20 = CLogit(d20, XS).fit()
print(f"20k sample: rows {len(d20):,}; statsmodels OR {np.exp(res_sm.params[0]):.4f}; vectorised OR "
      f"{np.exp(mine20.beta[0]):.4f}; city-cluster SE(logOR) {mine20.se_cl[0]:.4f} ({time.time()-t0:.0f}s)")
rows.append({"quantity": "Clogit OR/degC, published 20,000-group sample (statsmodels refit)", "value": np.exp(res_sm.params[0]),
             "note": f"{len(d20):,} rows"})
rows.append({"quantity": "Clogit OR/degC, same sample, vectorised exact clogit", "value": np.exp(mine20.beta[0]),
             "ci_low": np.exp(mine20.beta[0] - stats.t.ppf(.975, mine20.G - 1) * mine20.se_cl[0]),
             "ci_high": np.exp(mine20.beta[0] + stats.t.ppf(.975, mine20.G - 1) * mine20.se_cl[0]),
             "note": f"city sandwich SE(logOR) {mine20.se_cl[0]:.4f}, G={mine20.G}"})

# ---- 2. all discordant groups ----
full = CLogit(disc, XS).fit(beta0=mine20.beta)
tc = stats.t.ppf(.975, full.G - 1)
print(f"ALL discordant: OR {np.exp(full.beta[0]):.4f} (city SE logOR {full.se_cl[0]:.4f}, G={full.G}) ({time.time()-t0:.0f}s)")
rows.append({"quantity": "Clogit OR/degC, ALL discordant groups", "value": np.exp(full.beta[0]),
             "ci_low": np.exp(full.beta[0] - tc * full.se_cl[0]), "ci_high": np.exp(full.beta[0] + tc * full.se_cl[0]),
             "note": f"{n_disc_groups:,} groups, {len(disc):,} rows; city sandwich t({full.G-1})"})
sc_nh = sc[~sc["is_halted_edition"]]
sc_nh = sc_nh[sc_nh.groupby("rc")["edition_id"].transform("nunique") >= 2]
ys = sc_nh.groupby("rc")["collapse_25pct"].transform("sum")
yc = sc_nh.groupby("rc")["collapse_25pct"].transform("count")
disc_nh = sc_nh[(ys > 0) & (ys < yc)].reset_index(drop=True)
full_nh = CLogit(disc_nh, XS).fit(beta0=full.beta)
rows.append({"quantity": "Clogit OR/degC, ALL discordant groups, excluding halted editions", "value": np.exp(full_nh.beta[0]),
             "ci_low": np.exp(full_nh.beta[0] - tc * full_nh.se_cl[0]), "ci_high": np.exp(full_nh.beta[0] + tc * full_nh.se_cl[0]),
             "note": f"{disc_nh['rc'].nunique():,} groups"})
print(f"ALL discordant excl. halted: OR {np.exp(full_nh.beta[0]):.4f} ({time.time()-t0:.0f}s)")

# ---- 3. exact LPM decomposition ----
Xd = demean(sc, "rc", XS)
yd = demean(sc, "rc", ["lrpd25_pct"])[:, 0]
cl = pd.factorize(sc["city_s"])[0]
b_all = ClusterOLS(yd, Xd, cl, XS).beta[0]
age = Xd[:, 1]
w_t = Xd[:, 0] - age * (age @ Xd[:, 0]) / (age @ age)  # FWL: exposure net of within-group age
assert np.allclose(yd[~is_disc], 0.0)
share = float((w_t[is_disc] ** 2).sum() / (w_t ** 2).sum())
b_disc_fwl = float((w_t[is_disc] @ yd[is_disc]) / (w_t[is_disc] ** 2).sum())
Xdd = demean(disc, "rc", XS)
ydd = demean(disc, "rc", ["lrpd25_pct"])[:, 0]
b_disc = ClusterOLS(ydd, Xdd, pd.factorize(disc["city_s"])[0], XS).beta[0]
print(f"LPM all {b_all:.4f}; discordant-only {b_disc:.4f}; identity b_disc(FWL) {b_disc_fwl:.4f} x share {share:.4f} = "
      f"{b_disc_fwl*share:.4f}")
rows += [
    {"quantity": "LPM within-runner slope, all same-city rows (pp/degC)", "value": b_all},
    {"quantity": "LPM within-runner slope, discordant groups only (pp/degC)", "value": b_disc},
    {"quantity": "Discordant share of residual within-group exposure variance", "value": share,
     "note": f"discordant rows {is_disc.mean():.3%} of same-city rows"},
    {"quantity": "Identity check: b_disc(FWL) x share (pp/degC)", "value": b_disc_fwl * share,
     "note": f"b_disc(FWL)={b_disc_fwl:.4f}; equals the all-row slope exactly"},
]

# ---- 4. plug-in AME implied by the clogit OR ----
me, p_hat = full.plugin_ame(0)
ame_disc = 100 * me.mean()
ame_all = 100 * me.sum() / len(sc)
rows += [
    {"quantity": "Clogit-implied AME, discordant rows (pp/degC)", "value": ame_disc,
     "note": "alpha_g solved per group given beta; known small-T plug-in bias"},
    {"quantity": "Clogit-implied AME, all same-city rows (pp/degC; concordant = 0)", "value": ame_all},
]
print(f"clogit-implied AME: discordant {ame_disc:.3f} pp/degC; all rows {ame_all:.3f} pp/degC")

# ---- 5. scale arithmetic at the published baseline ----
p0 = 0.2465
lpm_or = ((p0 + 0.015521) / (1 - p0 - 0.015521)) / (p0 / (1 - p0))
or_pp = 100 * (1.1138 * p0 / (1 - p0 + 1.1138 * p0) - p0)
rows += [
    {"quantity": "OR implied by +1.5521 pp at 24.65% baseline", "value": lpm_or},
    {"quantity": "pp implied by OR 1.1138 at 24.65% baseline", "value": or_pp},
    {"quantity": "log-OR ratio clogit / LPM-implied", "value": np.log(1.1138) / np.log(lpm_or)},
]
pd.DataFrame(rows).to_csv(out + "/r1_t4_fe_vs_clogit.csv", index=False)
print(pd.DataFrame(rows).to_string())
print(f"saved r1_t4_fe_vs_clogit.csv ({time.time()-t0:.0f}s)")
