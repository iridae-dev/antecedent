"""Additive-GAM plug-in Jacobian and directional derivative, exactly.

Regenerate with:  python3 estimate_response_gam_derivative_reference.py > estimate_response_gam_derivative_reference.json

The outcome is fitted by the penalized additive cubic-spline model over the treatments and the
adjusters, each treatment smooth unpenalized (lambda 0) and each adjuster smooth at the caller's
lambda, on the exact (Fraction) joint minimizer with type-7 quantile knots (estimate_response_kennedy_dr_reference.Additive).
For a treatment point `at`:

* gradient_j = f_j'(at_j), the derivative of the j-th treatment smooth by the degree-drop formula
  3 (N_{i,2} / (t_{i+3} - t_i) - N_{i+1,2} / (t_{i+4} - t_{i+1})), and exactly zero outside the half-open
  knot interior [t_3, t_{m-4});
* level = the mean over the sample rows of the fitted function at (at, x_i) (the covariate average of
  an additive model), clamped to the knot range;
* a Jacobian entry on a scale is the gradient (identity), at_j gradient (log-treatment), gradient / level
  (log-outcome) and at_j gradient / level (log-log), the last two needing a positive level; a
  directional derivative is the gradient dotted with the direction;
* band_variance[o][j] (identity scale) and directional_variance[o] (direction (0.6, -0.8)) are the
  exact HC2 sandwich variances of the gradient coordinate: with A = X'X + S the penalized normal
  matrix of this module's own parametrization, w_i = c' A^-1 x_i the weight of y_i in the linear
  functional c' beta (c the coefficient derivative of the coordinate), h_ii = x_i' A^-1 x_i the
  smoother leverage and e_i the fitted residual, psi_i = n e_i w_i / sqrt(1 - h_ii) centred over the
  rows and variance = sum psi_i^2 / n^2. w, h and e are invariant to the parametrization (the
  product drops a different basis column), so this is computed without the product's design.

Repository-authored (MIT OR Apache-2.0); standard library only apart from the shared reference module.
"""
import json

import estimate_response_kennedy_dr_reference as kd
from estimate_response_kennedy_dr_reference import F, Additive


def mk(n, a_off, y_off, x_scale, two_treatments):
    x = [kd.dy(kd.u01() * 4 - 2, 1024) * x_scale for _ in range(n)]
    a1 = [a_off + kd.dy(float(v / x_scale) * 0.5 + (kd.u01() - 0.5) * 1.5, 1024) for v in x]
    a2 = [kd.dy(-0.3 * float(v / x_scale) + (kd.u01() - 0.5) * 2, 1024) for v in x]
    ys = []
    for scale_ in (1.0, -0.6):
        ys.append([y_off + kd.dy(scale_ * (1.5 * float(p - a_off) - 0.7 * float(q) + 0.5 * float(p - a_off) ** 2) + 0.8 * float(w / x_scale) + (kd.u01() - 0.5), 1024)
                   for p, q, w in zip(a1, a2, x)])
    return a1, a2, x, ys


def design(fit, xs):
    """Columns of `fit`'s own parametrization and its penalized normal matrix inverse."""
    K, n = fit.K, len(xs[0])
    cols = []
    for j, c in enumerate(xs):
        B = [kd.basis_row(v, fit.knots[j], K) for v in c]
        for k in (range(K) if j == 0 else range(1, K)):
            cols.append([B[r][k] for r in range(n)])
    return cols


def coefficient_derivative(fit, j, x):
    """The vector c with c' beta = f_j'(x), by linearity of `fit.derivative` in beta."""
    beta = fit.beta
    c = []
    for k in range(fit.p):
        fit.beta = [F(int(i == k)) for i in range(fit.p)]
        c.append(fit.derivative(j, x))
    fit.beta = beta
    return c


def sandwich_variance(fit, cols, ainv, y, c):
    n, p = len(y), fit.p
    fitted = [sum(cols[a][i] * fit.beta[a] for a in range(p)) for i in range(n)]
    ac = [sum(ainv[a][b] * c[b] for b in range(p)) for a in range(p)]
    psi2 = []
    for i in range(n):
        w = sum(cols[a][i] * ac[a] for a in range(p))
        h = sum(cols[a][i] * sum(ainv[a][b] * cols[b][i] for b in range(p)) for a in range(p))
        assert 0 <= h < 1
        e = F(y[i]) - fitted[i]
        # psi_i^2 = n^2 e_i^2 w_i^2 / (1 - h_ii), kept exact; the centring needs psi itself.
        psi2.append((n * e * w, 1 - h))
    # sum (psi_i - mean psi)^2 with psi_i = a_i / sqrt(b_i): sum psi^2 - n mean^2. The mean is
    # irrational in general, so it is accumulated in high precision.
    from decimal import Decimal, getcontext
    getcontext().prec = 60
    dec = lambda v: Decimal(v.numerator) / Decimal(v.denominator)
    psi = [dec(a) / dec(b).sqrt() for a, b in psi2]
    mean = sum(psi) / n
    return sum((v - mean) ** 2 for v in psi) / (n * n)


def case(name, n, a_off, y_off, x_scale, two, K, lam, points):
    a1, a2, x, ys = mk(n, a_off, y_off, x_scale, two)
    treat = [a1, a2] if two else [a1]
    t = len(treat)
    results = []
    fits = [Additive(treat + [x], y, K, [F(0)] * t + [lam]) for y in ys]
    cols = design(fits[0], treat + [x])
    pens = [kd.penalty(K) for _ in range(t + 1)]
    lams = [F(0)] * t + [lam]
    p = len(cols)
    A = [[sum(cols[a][r] * cols[b][r] for r in range(n)) for b in range(p)] for a in range(p)]
    off = 0
    for j in range(t + 1):
        keep = list(range(K)) if j == 0 else list(range(1, K))
        for ia, a in enumerate(keep):
            for ib, b in enumerate(keep):
                A[off + ia][off + ib] += pens[j][a][b] * lams[j]
        off += len(keep)
    ainv = kd.inverse(A)
    direction = [F(3, 5), F(-4, 5)][:t]
    for at in points:
        grads, levels, band, directional = [], [], [], []
        for fit, y in zip(fits, ys):
            grads.append([fit.derivative(j, at[j]) for j in range(t)])
            levels.append(sum(fit.predict(list(at) + [x[i]]) for i in range(n)) / n)
            cs = [coefficient_derivative(fit, j, at[j]) for j in range(t)]
            band.append([sandwich_variance(fit, cols, ainv, y, c) for c in cs])
            mixed = [sum(d * c[k] for d, c in zip(direction, cs)) for k in range(p)]
            directional.append(sandwich_variance(fit, cols, ainv, y, mixed))
        entry = {"at": [float(v) for v in at],
                 "gradient": [[str(float(g)) if False else format_exact(g) for g in row] for row in grads],
                 "level": [format_exact(l) for l in levels],
                 "band_variance": [[str(v) for v in row] for row in band],
                 "directional_variance": [str(v) for v in directional]}
        results.append(entry)
    return {"name": name, "basis": K, "lambda": float(lam), "treatments": t,
            "a1": [str(float(v)) for v in a1], "a2": [str(float(v)) for v in a2], "x": [str(float(v)) for v in x],
            "y": [[str(float(v)) for v in y] for y in ys], "points": results}


def format_exact(v):
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    v = F(v)
    return str(Decimal(v.numerator) / Decimal(v.denominator))


if __name__ == "__main__":
    cases = []
    cases.append(case("one_treatment", 70, F(0), F(0), F(1), False, 5, F(1),
                      [[F(-1, 5)], [F(3, 10)], [F(0)], [F(5)], [F(-5)]]))
    cases.append(case("two_treatments_two_outcomes", 90, F(0), F(0), F(1), True, 5, F(1),
                      [[F(1, 10), F(-1, 5)], [F(-3, 10), F(2, 5)]]))
    cases.append(case("offsets_and_scales", 80, F(1000), F(100000), F(250), False, 6, F(1, 2),
                      [[F(1000)], [F(1000) + F(1, 4)]]))
    print(json.dumps({"cases": cases}, indent=1))
