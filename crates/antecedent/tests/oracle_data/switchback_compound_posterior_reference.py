# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Exact posterior of the compound-symmetric switchback row on a design the row admits.

Regenerate with:
    uv run --offline --script switchback_compound_posterior_reference.py > switchback_compound_posterior_reference.json

Design: 24 independent sequences of 12 periods (288 unit-periods), every period assigned with
probability 0.5 by a fixed LCG, outcome 0.5 + 0.7 A + sqrt(0.4) u_s + sqrt(0.6) e_st with
Gaussian u and e (Box-Muller on the LCG), rounded to a multiple of 1/1024 so the JSON values
are exact binary64 numbers.  This is the row's model: no carryover, compound-symmetric errors
at the declared correlation 0.4, no period effects; the prior is the route test's
(effect precision 0.5, intercept precision 0.01, InvGamma(2, 1)).

Posterior, written from the definition in 60-digit arithmetic: for sequence s,
y_s = X_s b + e_s, X_s = [1, A_st], e_s ~ N(0, sigma2 R), R = (1 - rho) I + rho J dense and
inverted densely per sequence; b | sigma2 ~ N(0, sigma2 P^-1), P = diag(0.01, 0.5),
sigma2 ~ InvGamma(a0, b0):
    Lambda = P + sum_s X_s' R^-1 X_s,   m = Lambda^-1 sum_s X_s' R^-1 y_s,
    a_n = a0 + n/2,   b_n = b0 + (sum_s e_s' R^-1 e_s + m' P m) / 2,   e_s = y_s - X_s m.
The direct effect b_1 is Student t with 2 a_n degrees of freedom, location m_1 and squared
scale (b_n / a_n) (Lambda^-1)_11.  The Student-t quantile is found by bisection on the
regularized incomplete beta function.

The route publishes the 2,000-point quantile grid x_i = m_1 + scale t((i + 1/2) / 2000) and the
type-7 sample quantiles of those draws, so the reference also gives those two numbers exactly:
q025 = x_49 + 0.975 (x_50 - x_49) and q975 = x_1949 + 0.025 (x_1950 - x_1949); the grid is
symmetric about the location, so its mean is m_1.  Repository-authored (MIT OR Apache-2.0);
mpmath is not a product dependency.
"""
import json
import math

import mpmath as mp

mp.mp.dps = 60

SEQUENCES, PERIODS, RHO = 24, 12, 0.4
EFFECT_PRECISION, NUISANCE_PRECISION, A0, B0 = 0.5, 0.01, 2.0, 1.0
DRAWS = 2000


class Lcg:
    def __init__(self, seed):
        self.s = seed

    def u(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return ((self.s >> 11) + 0.5) / float(1 << 53)

    def normal(self):
        a, b = self.u(), self.u()
        return math.sqrt(-2.0 * math.log(a)) * math.cos(2.0 * math.pi * b)


def t_cdf(t, nu):
    x = nu / (nu + t * t)
    tail = mp.betainc(nu / 2, mp.mpf(1) / 2, 0, x, regularized=True) / 2
    return 1 - tail if t > 0 else tail


def t_ppf(p, nu):
    p = mp.mpf(p)
    if p < mp.mpf(1) / 2:
        return -t_ppf(1 - p, nu)
    lo, hi = mp.mpf(0), mp.mpf(64)
    for _ in range(260):
        mid = (lo + hi) / 2
        if t_cdf(mid, nu) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate():
    g = Lcg(20261201)
    sequences = []
    for s in range(SEQUENCES):
        shared = g.normal()
        assign, y = [], []
        for _ in range(PERIODS):
            a = g.u() < 0.5
            value = 0.5 + 0.7 * a + math.sqrt(RHO) * shared + math.sqrt(1 - RHO) * g.normal()
            assign.append(a)
            y.append(round(value * 1024) / 1024)
        sequences.append({"id": f"s{s:02d}", "assign": assign, "y": y})
    return sequences


def main():
    sequences = simulate()
    treated = sum(sum(s["assign"]) for s in sequences)
    n = SEQUENCES * PERIODS
    assert min(treated, n - treated) >= 110, treated
    R = mp.matrix(PERIODS, PERIODS)
    for i in range(PERIODS):
        for j in range(PERIODS):
            R[i, j] = 1 if i == j else mp.mpf(RHO)
    Ri = R ** -1
    gram, xty = mp.zeros(2, 2), mp.zeros(2, 1)
    blocks = []
    for s in sequences:
        X = mp.matrix([[1, int(a)] for a in s["assign"]])
        y = mp.matrix([mp.mpf(v) for v in s["y"]])
        gram += X.T * Ri * X
        xty += X.T * Ri * y
        blocks.append((X, y))
    P = mp.diag([mp.mpf(NUISANCE_PRECISION), mp.mpf(EFFECT_PRECISION)])
    Lam = P + gram
    Linv = Lam ** -1
    m = Linv * xty
    ss = sum(((y - X * m).T * Ri * (y - X * m))[0] for X, y in blocks) + (m.T * P * m)[0]
    an = mp.mpf(A0) + mp.mpf(n) / 2
    bn = mp.mpf(B0) + ss / 2
    nu = 2 * an
    location = m[1]
    scale = mp.sqrt(bn / an * Linv[1, 1])
    x = lambda i: location + scale * t_ppf((mp.mpf(i) + mp.mpf(1) / 2) / DRAWS, nu)
    q025 = x(49) + mp.mpf("0.975") * (x(50) - x(49))
    q975 = x(1949) + mp.mpf("0.025") * (x(1950) - x(1949))
    exact_radius = scale * t_ppf(mp.mpf("0.975"), nu)
    out = {
        "rho": RHO,
        "effect_precision": EFFECT_PRECISION,
        "nuisance_precision": NUISANCE_PRECISION,
        "variance_shape": A0,
        "variance_scale": B0,
        "draws": DRAWS,
        "sequences": sequences,
        "shape": float(an),
        "rate": float(bn),
        "location": float(location),
        "scale": float(scale),
        "df": float(nu),
        "exact_lower": float(location - exact_radius),
        "exact_upper": float(location + exact_radius),
        "grid_q025": float(q025),
        "grid_q975": float(q975),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
