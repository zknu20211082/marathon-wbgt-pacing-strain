"""Shared helpers for the supplementary analyses (read-only on project data; writes only to outputs/supplementary).

Contents
- paths and parquet loading
- load_same_city(): the same-city repeat-runner cohort exactly as src/04 run_true_within_runner_fe builds it
- ClusterOLS: OLS with CR1 city-clustered SEs plus a restricted wild cluster bootstrap (WCR) and CI by test inversion
- score_boot_logit(): Kline-Santos wild score bootstrap for one coefficient of a logistic model
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
PROC = PROJ + "/data/processed"
TAB = PROJ + "/outputs/tables"
OUT = PROJ + "/outputs/supplementary"


def ensure_out():
    os.makedirs(OUT, exist_ok=True)
    return OUT


def read_runner(cols, filters=None):
    return pq.read_table(PROC + "/runner_exposure_outcomes.parquet", columns=list(cols), filters=filters).to_pandas()


# Cities whose conservative false-link upper bound is <=10% (outputs/tables/table0d_runner_linkage_audit.csv)
LOW_FALSE_LINK_CITIES = {
    "Berlin", "Boston", "Amsterdam", "Rotterdam", "Copenhagen", "Hamburg", "Madrid", "Valencia", "Prague",
    "Frankfurt", "Cologne", "Gold Coast", "Eindhoven", "Oslo", "Vienna", "Dubai", "Sydney", "Helsinki",
    "Austin", "Auckland",
}
HIGH_TAIL_CITIES = {"Honolulu", "London", "Stockholm", "Chicago"}

BASE_COLS = [
    "runner_hash", "runner_n_editions", "city", "edition_id", "year", "is_elite", "is_halted_edition",
    "collapse_25pct", "fade_ratio", "last12_ratio", "wbgt_dyn_mean_c", "wbgt_prerace_4h_mean", "age_clean",
    "age_source", "rain_frac_course", "wind_dyn_mean",
]


def load_same_city(extra_cols=()):
    """Same-city repeat recreational runners (runner x city groups with >=2 distinct editions), as in src/04."""
    cols = list(dict.fromkeys(BASE_COLS + list(extra_cols)))
    df = read_runner(cols, filters=[("is_elite", "==", False), ("runner_n_editions", ">=", 2)])
    df = df[df["runner_hash"] != 0].reset_index(drop=True)
    med_age = float(df["age_clean"].median())  # src/04 uses the median over all repeat runners
    df["age_f"] = df["age_clean"].fillna(med_age).astype(np.float64)
    df["year_c"] = df["year"].astype(np.float64) - 2018.0
    df["rain_f"] = df["rain_frac_course"].astype(np.float64)
    df["wind_f"] = df["wind_dyn_mean"].astype(np.float64)
    df["fade_pct"] = (df["fade_ratio"].astype(np.float64) - 1.0) * 100.0
    df["lrpd25_pct"] = df["collapse_25pct"].astype(np.float64) * 100.0
    df["w_mean"] = df["wbgt_dyn_mean_c"].astype(np.float64)
    df["w_ref4h"] = df["wbgt_prerace_4h_mean"].astype(np.float64)
    df["city_s"] = df["city"].astype(str)
    df["rc"] = df.groupby(["runner_hash", "city_s"], sort=False).ngroup()
    n_ed = df.groupby("rc")["edition_id"].transform("nunique")
    return df[n_ed >= 2].reset_index(drop=True)


def refilter(d, grp="rc"):
    """Keep groups that still have >=2 distinct editions after a row filter (as src/04 does)."""
    n_ed = d.groupby(grp)["edition_id"].transform("nunique")
    return d[n_ed >= 2].reset_index(drop=True)


def demean(d, grp, cols):
    m = d.groupby(grp)[cols].transform("mean")
    return (d[cols] - m).to_numpy(dtype=np.float64)


WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def draw_weights(kind, B, G, seed):
    """B x G wild-bootstrap weights. Rademacher is enumerated exactly when 2**G <= B."""
    rng = np.random.default_rng(seed)
    if kind == "rademacher":
        if 2 ** G <= B:
            V = (((np.arange(2 ** G)[:, None] >> np.arange(G)[None, :]) & 1) * 2.0 - 1.0)
            return V, True
        return rng.choice(np.array([-1.0, 1.0]), size=(B, G)), False
    if kind == "webb":
        return WEBB[rng.integers(0, 6, size=(B, G))], False
    raise ValueError(kind)


class ClusterOLS:
    """OLS with CR1 one-way cluster-robust variance and a restricted wild cluster bootstrap.

    y and X must already be demeaned for any fixed effects that are nested within clusters
    (runner x city groups are nested within cities), so the bootstrap on the demeaned data is
    identical to the bootstrap of the full dummy-variable model.
    """

    def __init__(self, y, X, cl, names):
        cl = np.asarray(cl)
        order = np.argsort(cl, kind="stable")
        self.y = np.asarray(y, dtype=np.float64)[order]
        self.X = np.asarray(X, dtype=np.float64)[order]
        cl = cl[order]
        self.names = list(names)
        _, self.starts = np.unique(cl, return_index=True)
        self.ends = np.r_[self.starts[1:], len(cl)]
        self.N, self.k = self.X.shape
        self.G = len(self.starts)
        self.A = np.linalg.inv(self.X.T @ self.X)
        self.beta = self.A @ (self.X.T @ self.y)
        u = self.y - self.X @ self.beta
        self.M = np.stack([self.X[s:e].T @ self.X[s:e] for s, e in zip(self.starts, self.ends)])
        self.S = self.csum(self.X * u[:, None])
        # statsmodels' default CR1 factor; any constant cancels in bootstrap p-values and inverted CIs
        self.c = self.G / (self.G - 1.0) * (self.N - 1.0) / (self.N - self.k)
        self._setup = {}

    def csum(self, Z):
        return np.add.reduceat(Z, self.starts, axis=0)

    def se(self, j):
        return float(np.sqrt(self.c * np.sum((self.S @ self.A[j]) ** 2)))

    def setup(self, j):
        if j not in self._setup:
            others = [i for i in range(self.k) if i != j]
            xj = self.X[:, j]
            if others:
                Xo = self.X[:, others]
                Ao = np.linalg.inv(Xo.T @ Xo)
                yfit0 = Xo @ (Ao @ (Xo.T @ self.y))
                mj = xj - Xo @ (Ao @ (Xo.T @ xj))
            else:
                yfit0 = np.zeros(self.N)
                mj = xj.copy()
            u0 = self.y - yfit0
            # restricted fit under H0: b_j = b0 is yfit0 + b0*mj, residual u0 - b0*mj (linear in b0)
            self._setup[j] = (self.csum(self.X * yfit0[:, None]), self.csum(self.X * u0[:, None]),
                              self.csum(self.X * mj[:, None]))
        return self._setup[j]

    def wcr(self, j, beta0, V):
        """Restricted wild cluster bootstrap: returns (symmetric p, observed t, bootstrap t array)."""
        P0, Q0, R = self.setup(j)
        P = P0 + beta0 * R
        Q = Q0 - beta0 * R
        Aj = self.A[j]
        a0 = self.A @ P.sum(0)
        D = Q @ self.A.T
        bstar = a0[None, :] + V @ D
        H = np.einsum("l,glm->gm", Aj, self.M)
        term = (P @ Aj)[None, :] + V * (Q @ Aj)[None, :] - bstar @ H.T
        se_star = np.sqrt(self.c * np.sum(term ** 2, axis=1))
        t_star = (bstar[:, j] - beta0) / se_star
        t_obs = (self.beta[j] - beta0) / self.se(j)
        p = float(np.mean(np.abs(t_star) >= abs(t_obs) - 1e-12))
        return p, float(t_obs), t_star

    def wcr_p(self, j, beta0, V):
        return self.wcr(j, beta0, V)[0]

    def wcr_ci(self, j, V, level=0.95, span=10.0, ngrid=201):
        """CI by inverting the WCR test (common weights across null values)."""
        alpha = 1.0 - level
        b, s = self.beta[j], self.se(j)
        grid = b + np.linspace(-span, span, ngrid) * s
        acc = np.array([self.wcr_p(j, g0, V) > alpha for g0 in grid])
        mid = ngrid // 2
        lo_i = mid
        while lo_i > 0 and acc[lo_i - 1]:
            lo_i -= 1
        hi_i = mid
        while hi_i < ngrid - 1 and acc[hi_i + 1]:
            hi_i += 1

        def bisect(rej, ok):
            for _ in range(40):
                m = 0.5 * (rej + ok)
                if self.wcr_p(j, m, V) > alpha:
                    ok = m
                else:
                    rej = m
            return 0.5 * (rej + ok)

        lo = bisect(grid[lo_i - 1], grid[lo_i]) if lo_i > 0 else -np.inf
        hi = bisect(grid[hi_i + 1], grid[hi_i]) if hi_i < ngrid - 1 else np.inf
        return float(lo), float(hi)


def score_boot_logit(y, X, cl, j, V, maxiter=50, tol=1e-10):
    """Wild score bootstrap (Kline & Santos 2012) for H0: beta_j = 0 in a logistic model.

    Fits the restricted model (column j dropped) by Newton-Raphson, forms the efficient score for
    beta_j per cluster, and compares the cluster-robust score statistic with its sign-flipped
    (or Webb-weighted) bootstrap distribution. Returns dict with p-value and diagnostics.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    cl = np.asarray(cl)
    others = [i for i in range(X.shape[1]) if i != j]
    Xr = X[:, others]
    b = np.zeros(Xr.shape[1])
    for _ in range(maxiter):
        eta = Xr @ b
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1.0 - p)
        g = Xr.T @ (y - p)
        Hm = Xr.T @ (Xr * w[:, None])
        step = np.linalg.solve(Hm, g)
        b += step
        if np.max(np.abs(step)) < tol:
            break
    eta = Xr @ b
    p = 1.0 / (1.0 + np.exp(-eta))
    w = p * (1.0 - p)
    resid = y - p
    I_full = X.T @ (X * w[:, None])  # expected information at the restricted estimate
    oi = np.array(others)
    proj = np.linalg.solve(I_full[np.ix_(oi, oi)], I_full[oi, j])  # I_{-j,-j}^{-1} I_{-j,j}
    z = X[:, j] - X[:, others] @ proj  # efficient-score regressor for beta_j
    codes, uniq = pd.factorize(cl, sort=True)
    s_g = np.bincount(codes, weights=z * resid, minlength=len(uniq))
    num_obs = s_g.sum()
    den_obs = np.sum(s_g ** 2)
    T_obs = num_obs ** 2 / den_obs
    num_b = V @ s_g
    den_b = (V ** 2) @ (s_g ** 2)
    T_b = num_b ** 2 / den_b
    pval = float(np.mean(T_b >= T_obs - 1e-12))
    return {"p": pval, "score_t": float(num_obs / np.sqrt(den_obs)), "G": len(uniq), "max_abs_restricted_grad":
            float(np.max(np.abs(Xr.T @ resid)))}
