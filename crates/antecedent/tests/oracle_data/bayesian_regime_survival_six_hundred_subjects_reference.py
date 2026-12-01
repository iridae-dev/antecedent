# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "numpy"]
# ///
"""Bayesian regime survival on 600 subjects: exact posterior mean and an independent g-formula.

Regenerate with:
    uv run --offline --script bayesian_regime_survival_six_hundred_subjects_reference.py > bayesian_regime_survival_six_hundred_subjects_reference.json

The kernel reference (antecedent-estimate/tests/oracle_data/bayesian_temporal_regime_survival_reference.py)
works on 16 to 20 subjects; the support row needs at least 600, and replicating those subjects
would change the balance of prior and likelihood, so this script simulates a fresh design of
600 subjects over two periods with one binary confounder, about ten percent censoring per period,
and computes the product's stated posterior law at that size from the definition.

Model (as the product states it):
  hazard      Y_k | L_k, A_k, k/K            pooled logistic, rows with C_k = 0, features [1, L_k, A_k, k/K]
  treatment   A_k | L_k, A_{k-1}, k/K        pooled logistic, all rows,          features [1, L_k, A_{k-1}, k/K]
  confounder  L_k | L_{k-1}, A_{k-1}, k/K    Gaussian linear, k >= 1, features [1, L_{k-1}, A_{k-1}, k/K]
Every logistic coefficient has an N(0, s^2) prior (s = 2, intercept included); its posterior is the
Laplace normal N(mode, (X'WX + I/s^2)^-1), the mode found by Newton's method in 50-digit
arithmetic.  The Gaussian law has beta | sigma^2 ~ N(0, sigma^2 s^2 I), sigma^2 ~ InvGamma(1, 1).

Posterior draw of the g-formula: theta_h ~ N(mode_h, cov_h); sigma^2 ~ InvGamma(shape, rate);
beta ~ N(mean, sigma^2 V); w ~ Dirichlet(1, ..., 1) over subjects; for every subject and arm
(always treated a = 1, never treated a = 0) L_0 is the observed baseline,
L_1 = beta'[1, L_0, a, 1/2] + sigma z with the same z in both arms, hazards
sigmoid(theta_h'[1, L_k, a, k/2]); S_a = sum_i w_i prod_k (1 - hazard); draw = (S_1 - S_0, S_1, S_0).

Exact posterior mean: the Dirichlet weights are independent of the coefficients with mean 1/n, and
L_1 marginalises to a Student t with 2 shape degrees of freedom, location x'mean and squared scale
(rate/shape)(1 + x'Vx), so E S_a = (1/n) sum_i E_h E_t[(1 - sigmoid(h'[1, L0_i, a, 0]))
(1 - sigmoid(h'[1, L_1, a, 1/2]))], a Gauss-Hermite rule (14 nodes per dimension) over theta_h and a
Gauss-Legendre rule on the angle of the t (over the range
where its density is above e^-70 of its peak); the baseline is binary, so the subject average is a
count-weighted sum over its two values.  An independent numpy Monte Carlo of the whole draw
(1e6 draws) gives the spread, the kurtosis and the distribution function (a 1,999-point quantile
grid).  Repository-authored (MIT OR Apache-2.0); mpmath and numpy are not product dependencies.
"""
import json
import math

import mpmath as mp
import numpy as np

mp.mp.dps = 50
N_MC = 1_000_000
CHUNK = 10_000
SUBJECTS, HORIZON, SCALE, CENSORING, SEED = 600, 2, 2.0, 0.1, 20261202
np.seterr(over="ignore")


def sig(e):
    return 1 / (1 + mp.e ** (-e))


class Lcg:
    def __init__(self, seed):
        self.s = seed

    def u(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return ((self.s >> 11) + 0.5) / (1 << 53)

    def bern(self, p):
        return self.u() < p


def sg(x):
    return 1 / (1 + math.exp(-x))


def simulate():
    g = Lcg(SEED)
    rows = []
    for unit in range(SUBJECTS):
        l = 1 if g.bern(0.5) else 0
        a_prev = 0
        for k in range(HORIZON):
            if k > 0:
                l = 1 if g.bern(sg(-0.3 + 1.3 * l - 0.6 * a_prev + 0.2 * k)) else 0
            a = 1 if g.bern(sg(-0.4 + 0.9 * (l - 0.5) * 2 + 0.7 * a_prev)) else 0
            c = g.bern(CENSORING)
            y = False if c else g.bern(sg(-1.5 + 0.9 * l - 0.8 * a + 0.3 * k))
            rows.append(dict(unit=unit, period=k, treatment=bool(a), censored=bool(c), event=bool(y), L=float(l)))
            if c or y:
                break
            a_prev = a
    return rows


def features(l, a, k):
    return [1.0, l, a, k / HORIZON]


def laplace(X, y, lam):
    p = len(X[0])
    Xm = mp.matrix([[mp.mpf(v) for v in r] for r in X])
    ym = [mp.mpf(v) for v in y]
    b = mp.matrix([0] * p)

    def hessian(mu):
        H = mp.eye(p) * lam
        for i in range(len(X)):
            w = mu[i] * (1 - mu[i])
            for r in range(p):
                for c in range(p):
                    H[r, c] += w * Xm[i, r] * Xm[i, c]
        return H

    for _ in range(200):
        mu = [sig(e) for e in Xm * b]
        grad = mp.matrix([0] * p)
        for i in range(len(X)):
            for r in range(p):
                grad[r] += Xm[i, r] * (ym[i] - mu[i])
        grad -= lam * b
        step = mp.lu_solve(hessian(mu), grad)
        b += step
        if max(abs(s) for s in step) < mp.mpf(10) ** (-45):
            break
    cov = hessian([sig(e) for e in Xm * b]) ** -1
    return [float(v) for v in b], [[float(cov[i, j]) for j in range(p)] for i in range(p)]


def gaussian_law(X, y, lam):
    p = len(X[0])
    Xm = mp.matrix([[mp.mpf(v) for v in r] for r in X])
    ym = mp.matrix([mp.mpf(v) for v in y])
    V = (Xm.T * Xm + mp.eye(p) * lam) ** -1
    mean = V * (Xm.T * ym)
    quad = (ym.T * ym)[0] - (mean.T * (Xm.T * ym))[0]
    return dict(mean=[float(v) for v in mean], V=[[float(V[i, j]) for j in range(p)] for i in range(p)],
                shape=float(1 + mp.mpf(len(y)) / 2), rate=float(1 + quad / 2))


def exact_mean(base, hmode, hcov, gl, nh=14, nphi=160):
    x, wgt = np.polynomial.hermite_e.hermegauss(nh)
    wgt = wgt / wgt.sum()
    Lh = np.linalg.cholesky(np.array(hcov))
    Z = np.array(np.meshgrid(x, x, x, x, indexing="ij")).reshape(4, -1).T
    W = np.prod(np.array(np.meshgrid(wgt, wgt, wgt, wgt, indexing="ij")).reshape(4, -1).T, axis=1)
    H = np.array(hmode) + Z @ Lh.T
    nu = 2 * gl["shape"]
    gmu, V = np.array(gl["mean"]), np.array(gl["V"])
    # The t density in the angle is proportional to cos^(nu - 1) phi; past 12 / sqrt(nu) it is
    # below e^-70 of its peak, so the rule covers that range.
    phi, wl = np.polynomial.legendre.leggauss(nphi)
    phi = phi * min(math.pi / 2, 12 / math.sqrt(nu))
    wl = wl * np.cos(phi) ** (nu - 1)
    wl = wl / wl.sum()
    T = math.sqrt(nu) * np.tan(phi)
    sq = lambda e: 1 / (1 + np.exp(-e))
    counts = {v: base.count(v) for v in sorted(set(base))}
    out = []
    for a in (1.0, 0.0):
        tot = 0.0
        for l0, count in counts.items():
            xv = np.array([1.0, l0, a, 0.5])
            loc = gmu @ xv
            sc = math.sqrt(gl["rate"] / gl["shape"] * (1 + xv @ V @ xv))
            L1 = loc + sc * T
            eta0 = H[:, 0] + H[:, 1] * l0 + H[:, 2] * a
            u = H[:, 0] + H[:, 2] * a + H[:, 3] * 0.5
            val = (1 - sq(eta0))[:, None] * (1 - sq(u[:, None] + H[:, 1:2] * L1[None, :]))
            tot += count * float((W[:, None] * wl[None, :] * val).sum())
        out.append(tot / len(base))
    return [out[0] - out[1], out[0], out[1]]


def main():
    rows = simulate()
    lam = 1 / (SCALE * SCALE)
    by = {}
    for r in rows:
        by.setdefault(r["unit"], []).append(r)
    hx, hy, tx, ty, gx, gy = [], [], [], [], [], []
    for rs in by.values():
        for k, r in enumerate(rs):
            a = 1.0 if r["treatment"] else 0.0
            ap = 1.0 if k > 0 and rs[k - 1]["treatment"] else 0.0
            tx.append(features(r["L"], ap, k)); ty.append(a)
            if not r["censored"]:
                hx.append(features(r["L"], a, k)); hy.append(1.0 if r["event"] else 0.0)
            if k > 0:
                gx.append(features(rs[k - 1]["L"], ap, k)); gy.append(r["L"])
    hm, hc = laplace(hx, hy, lam)
    gl = gaussian_law(gx, gy, lam)
    base = [by[u][0]["L"] for u in sorted(by)]
    exact = exact_mean(base, hm, hc, gl)

    rng = np.random.default_rng(SEED)
    Lh = np.linalg.cholesky(np.array(hc))
    LV = np.linalg.cholesky(np.array(gl["V"]))
    hm_, gmu, base_a = np.array(hm), np.array(gl["mean"]), np.array(base)
    out = [[], [], []]
    for _ in range(N_MC // CHUNK):
        h = hm_ + rng.standard_normal((CHUNK, 4)) @ Lh.T
        s2 = 1.0 / rng.gamma(gl["shape"], 1.0 / gl["rate"], size=CHUNK)
        beta = gmu + np.sqrt(s2)[:, None] * (rng.standard_normal((CHUNK, 4)) @ LV.T)
        w = rng.exponential(size=(CHUNK, SUBJECTS)); w /= w.sum(1, keepdims=True)
        noise = rng.standard_normal((CHUNK, SUBJECTS))
        S = []
        for a in (1.0, 0.0):
            L = np.broadcast_to(base_a, (CHUNK, SUBJECTS))
            surv = np.ones((CHUNK, SUBJECTS))
            for k in range(HORIZON):
                if k > 0:
                    mean = beta[:, 0:1] + beta[:, 1:2] * L + beta[:, 2:3] * a + beta[:, 3:4] * (k / HORIZON)
                    L = mean + np.sqrt(s2)[:, None] * noise
                eta = h[:, 0:1] + h[:, 1:2] * L + h[:, 2:3] * a + h[:, 3:4] * (k / HORIZON)
                surv = surv * (1 - 1 / (1 + np.exp(-eta)))
            S.append((w * surv).sum(1))
        out[0].append(S[0] - S[1]); out[1].append(S[0]); out[2].append(S[1])
    levels = np.linspace(0.0005, 0.9995, 1999)
    mc = dict(n=N_MC, mean=[], sd=[], kurtosis=[], cdf_levels=[float(v) for v in levels], cdf_grid=[])
    for j, col in enumerate(out):
        x = np.concatenate(col)
        mc["mean"].append(float(x.mean())); mc["sd"].append(float(x.std(ddof=1)))
        mc["kurtosis"].append(float(((x - x.mean()) ** 4).mean() / x.var() ** 2))
        mc["cdf_grid"].append([float(v) for v in np.quantile(x, levels)])
        # The independent Monte Carlo agrees with the exact integral.
        assert abs(mc["mean"][j] - exact[j]) <= 5 * mc["sd"][j] / math.sqrt(N_MC) + 1e-5, (j, mc["mean"][j], exact[j])
    case = dict(
        horizon=HORIZON, prior_scale=SCALE, subjects=len(by), person_periods=len(rows),
        unit=[r["unit"] for r in rows], period=[r["period"] for r in rows],
        treatment=[r["treatment"] for r in rows], censored=[r["censored"] for r in rows],
        event=[r["event"] for r in rows], L=[r["L"] for r in rows],
        hazard_mode=hm, hazard_cov=hc, confounder=gl, exact_mean=exact, mc=mc,
    )
    print(json.dumps(case))


if __name__ == "__main__":
    main()
