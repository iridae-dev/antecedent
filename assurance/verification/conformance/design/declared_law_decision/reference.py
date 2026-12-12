# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1"]
# ///
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Reference values for a decision by expected utility over a declared outcome law.

A decision contract names actions; each action reads columns of a declared law of the outcome
and has a utility. The unit publishes, per action, the expected utility under the law, the
expected regret and largest regret against the best action draw by draw, the choice of the
maximiser, and the expected value of perfect information `EVPI = E[max_a U_a] - max_a E[U_a]`
(von Neumann and Morgenstern 1944; Savage 1954; Raiffa and Schlaifer 1961; Berger 1985).

Three laws:

* a stored finite law of four equally paired rows with unequal weights, where every figure is
  an exact weighted sum (the generator evaluates it with rational arithmetic);
* two independent Gaussian outcomes with a linear and a quadratic utility;
* two correlated Gaussian outcomes read by a sum and a product utility.

For the Gaussian laws the expected utilities and the variances of the per-draw utilities have
closed forms (derived in the Rust test). `E[max(U_a, U_b)]` has none, but conditional on one
outcome the difference of the two utilities is Gaussian (the utilities are linear in the other
outcome), so `E[(U_a - U_b)^+]` is a one-dimensional quadrature of the closed form
`E[X^+] = m Phi(m/s) + s phi(m/s)` for `X ~ N(m, s^2)`; the second moment
`E[(X^+)^2] = (m^2 + s^2) Phi(m/s) + m s phi(m/s)` gives the variance of the per-draw regret,
from which the Monte Carlo tolerance of the route's estimate is derived. The generator checks
the semi-analytic value against a two-dimensional adaptive quadrature and against a
five-million-draw simulation, and stores the semi-analytic value.

    uv run --script assurance/verification/conformance/design/declared_law_decision/reference.py          # write
    uv run --frozen --script assurance/verification/conformance/design/declared_law_decision/reference.py --check
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import integrate, stats

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected.json"
PINS = {"numpy": "2.1.3", "scipy": "1.14.1"}


def positive_part(m: float, s: float) -> tuple[float, float]:
    """E[X^+] and E[(X^+)^2] for X ~ N(m, s^2)."""
    if s == 0.0:
        return max(m, 0.0), max(m, 0.0) ** 2
    z = m / s
    cdf, pdf = stats.norm.cdf(z), stats.norm.pdf(z)
    return m * cdf + s * pdf, (m * m + s * s) * cdf + m * s * pdf


def finite_case() -> dict:
    rows = [(1, 0), (2, 3), (4, 1), (0, 5)]
    weights = [Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10)]
    utility = [[Fraction(y0) for y0, _ in rows], [Fraction(y1) for _, y1 in rows]]
    expected = [sum(w * u for w, u in zip(weights, column, strict=True)) for column in utility]
    best = [max(utility[0][i], utility[1][i]) for i in range(4)]
    perfect = sum(w * b for w, b in zip(weights, best, strict=True))
    regret = [[best[i] - utility[a][i] for i in range(4)] for a in range(2)]
    expected_regret = [sum(w * r for w, r in zip(weights, column, strict=True)) for column in regret]
    kish = Fraction(1) / sum(w * w for w in weights)
    return {
        "rows": [list(map(float, row)) for row in rows],
        "weights": [float(w) for w in weights],
        "expected_utility": [float(x) for x in expected],
        "expected_regret": [float(x) for x in expected_regret],
        "max_regret": [float(max(column)) for column in regret],
        "evpi": float(perfect - max(expected)),
        "effective_draws": float(kish),
        "chosen": "B",
    }


def independent_quadratic_case() -> dict:
    """Y0 ~ N(1, 1), Y1 ~ N(0, 4) independent; U_A = 3 Y0 - 1, U_B = 5 - 0.5 Y1^2."""
    mu0, var0, var1 = 1.0, 1.0, 4.0
    mean_a, var_a = 3 * mu0 - 1, 9 * var0
    mean_b, var_b = 5 - 0.5 * var1, 0.25 * 2 * var1**2

    def conditional(y1: float, sign: float) -> tuple[float, float]:
        # sign * (U_A - U_B) given Y1 = y1 is Gaussian in Y0.
        c = 5 - 0.5 * y1 * y1
        return sign * (3 * mu0 - 1 - c), 3 * np.sqrt(var0)

    density = stats.norm(0.0, np.sqrt(var1)).pdf

    def moment(sign: float, order: int) -> float:
        def integrand(y1):
            m, s = conditional(y1, sign)
            return positive_part(m, s)[order - 1] * density(y1)
        return integrate.quad(integrand, -40, 40, epsabs=1e-13, epsrel=1e-13, limit=500)[0]

    # regret of B (U_A - U_B positive part) and of A (U_B - U_A positive part).
    regret_b, regret_b2 = moment(+1.0, 1), moment(+1.0, 2)
    regret_a, regret_a2 = moment(-1.0, 1), moment(-1.0, 2)
    best = mean_b + regret_b
    return {
        "mean": [mean_a, mean_b],
        "variance": [var_a, var_b],
        "expected_regret": [regret_a, regret_b],
        "regret_variance": [regret_a2 - regret_a**2, regret_b2 - regret_b**2],
        "evpi": best - max(mean_a, mean_b),
        "chosen": "B",
        "monte_carlo_check": simulate(
            lambda rng, n: (3 * rng.normal(1.0, 1.0, n) - 1,
                            5 - 0.5 * rng.normal(0.0, 2.0, n) ** 2),
            [mean_a, mean_b], [regret_a, regret_b], best - max(mean_a, mean_b)),
        "quadrature_check": float(abs(
            integrate.dblquad(
                lambda y0, y1: max(3 * y0 - 1, 5 - 0.5 * y1 * y1)
                * stats.norm.pdf(y0, 1.0, 1.0) * stats.norm.pdf(y1, 0.0, 2.0),
                -40, 40, -25, 25, epsabs=1e-10, epsrel=1e-10)[0] - best)),
    }


def correlated_case() -> dict:
    """(Y, W) ~ N((1, 2), [[1, .5], [.5, 2]]); U_A = Y + W, U_B = Y W."""
    mu_y, mu_w, var_y, var_w, cov = 1.0, 2.0, 1.0, 2.0, 0.5
    mean_a = mu_y + mu_w
    var_a = var_y + var_w + 2 * cov
    mean_b = mu_y * mu_w + cov
    var_b = (mu_y**2 * var_w + mu_w**2 * var_y + 2 * mu_y * mu_w * cov
             + var_y * var_w + cov**2)
    cond_var = var_w - cov**2 / var_y
    density = stats.norm(mu_y, np.sqrt(var_y)).pdf

    def conditional(y: float, sign: float) -> tuple[float, float]:
        # U_A - U_B = y + (1 - y) W, with W | Y = y ~ N(mu_w + cov / var_y (y - mu_y), cond_var).
        cond_mean = mu_w + cov / var_y * (y - mu_y)
        return sign * (y + (1 - y) * cond_mean), abs(1 - y) * np.sqrt(cond_var)

    def moment(sign: float, order: int) -> float:
        def integrand(y):
            m, s = conditional(y, sign)
            return positive_part(m, s)[order - 1] * density(y)
        return integrate.quad(integrand, -40, 40, epsabs=1e-13, epsrel=1e-13, limit=500,
                              points=[1.0])[0]

    regret_b, regret_b2 = moment(+1.0, 1), moment(+1.0, 2)
    regret_a, regret_a2 = moment(-1.0, 1), moment(-1.0, 2)
    best = mean_b + regret_b

    def draws(rng, n):
        sample = rng.multivariate_normal([mu_y, mu_w], [[var_y, cov], [cov, var_w]], n)
        return sample[:, 0] + sample[:, 1], sample[:, 0] * sample[:, 1]

    return {
        "mean": [mean_a, mean_b],
        "variance": [var_a, var_b],
        "expected_regret": [regret_a, regret_b],
        "regret_variance": [regret_a2 - regret_a**2, regret_b2 - regret_b**2],
        "evpi": best - max(mean_a, mean_b),
        "chosen": "A",
        "monte_carlo_check": simulate(draws, [mean_a, mean_b], [regret_a, regret_b],
                                      best - max(mean_a, mean_b)),
    }


def simulate(sampler, means, regrets, evpi) -> dict:
    """The semi-analytic values against five million simulated draws, in standard errors."""
    n = 5_000_000
    rng = np.random.default_rng(97)
    u_a, u_b = sampler(rng, n)
    best = np.maximum(u_a, u_b)
    figures = {
        "mean_a": (u_a.mean(), means[0], u_a.std() / np.sqrt(n)),
        "mean_b": (u_b.mean(), means[1], u_b.std() / np.sqrt(n)),
        "regret_a": ((best - u_a).mean(), regrets[0], (best - u_a).std() / np.sqrt(n)),
        "regret_b": ((best - u_b).mean(), regrets[1], (best - u_b).std() / np.sqrt(n)),
    }
    worst = 0.0
    for name, (got, want, se) in figures.items():
        z = abs(got - want) / se
        worst = max(worst, z)
        if z > 4.5:
            raise SystemExit(f"simulation disagrees with the semi-analytic {name}: {z} standard errors")
    return {"draws": n, "seed": 97, "largest_deviation_in_standard_errors": worst}


def build_cases() -> dict:
    return {
        "finite": finite_case(),
        "independent_quadratic": independent_quadratic_case(),
        "correlated_sum_and_product": correlated_case(),
    }


REVIEW_OWNED = ("reference_review", "executing_assertion")


def committed_review() -> dict:
    if not EXPECTED.is_file():
        return {}
    oracle = json.loads(EXPECTED.read_text(encoding="utf-8")).get("oracle", {})
    return {k: oracle[k] for k in REVIEW_OWNED if k in oracle}


def build() -> dict:
    for package, version in PINS.items():
        installed = importlib.metadata.version(package)
        if installed != version:
            raise SystemExit(f"{package} {installed} is installed; the reference pins {version}")
    document = {
        "oracle": {
            "kind": "closed_form",
            "project": "scipy",
            "version": PINS["scipy"],
            "method": (
                "exact rational arithmetic for the finite law; for the Gaussian laws the closed "
                "form of the expected utilities and of the variances of the per-draw utilities, "
                "and scipy.integrate.quad of the closed-form positive part of a Gaussian over the "
                "conditioning outcome for E[max], checked against dblquad and a five-million-draw "
                "simulation"
            ),
            "generator": "assurance/verification/conformance/design/declared_law_decision/reference.py",
            "generator_retained": True,
            "environment_lock": "assurance/verification/conformance/design/declared_law_decision/reference.py.lock",
            "command": "uv run --frozen --script assurance/verification/conformance/design/declared_law_decision/reference.py --check",
            "limitations": (
                "Three small laws and two actions each; the expected-utility criterion only. The "
                "Gaussian figures are Monte Carlo estimates of the route, held to a bound derived "
                "from the draw count; the finite law is exact. Nothing here checks a utility the "
                "decision-maker should hold, or the calibration of the law."
            ),
            "asserted_outputs": [
                "finite.expected_utility", "finite.expected_regret", "finite.max_regret",
                "finite.evpi", "finite.effective_draws", "finite.chosen",
                "independent_quadratic.{mean,variance,expected_regret,regret_variance,evpi,chosen}",
                "correlated_sum_and_product.{mean,variance,expected_regret,regret_variance,evpi,chosen}",
            ],
            "context_only_outputs": ["monte_carlo_check", "quadrature_check"],
            "historical_exposure": "none: written for this fixture from the closed forms above.",
        },
        "schema_version": 1,
        "cases": build_cases(),
    }
    document["oracle"].update(committed_review())
    return document


def main() -> int:
    document = build()
    if "--check" in sys.argv[1:]:
        committed = json.loads(EXPECTED.read_text(encoding="utf-8"))
        problems = []
        stored_oracle = {k: v for k, v in committed["oracle"].items() if k not in REVIEW_OWNED}
        fresh_oracle = {k: v for k, v in document["oracle"].items() if k not in REVIEW_OWNED}
        if fresh_oracle != stored_oracle:
            problems.append("oracle record differs")
        for name, fresh in document["cases"].items():
            for key, value in fresh.items():
                if key in ("monte_carlo_check", "quadrature_check", "chosen"):
                    continue
                if not np.allclose(value, committed["cases"][name][key], rtol=1e-9, atol=1e-12):
                    problems.append(f"{name}.{key}")
        for problem in problems:
            print(f"declared law decision reference mismatch: {problem}", file=sys.stderr)
        return 1 if problems else 0
    EXPECTED.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
