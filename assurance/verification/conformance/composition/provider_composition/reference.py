# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1"]
# ///
"""Composed laws of a chain of supplied conditional laws, in closed form and by exact enumeration.

No Antecedent code is imported or run. The premise of the unit is that each supplied conditional
law is the law of its quantity; the composed law of the chain under hard interventions is then the
truncated factorisation (Pearl, Causality, 2nd ed., 2009, the manipulated-model / truncated
factorisation formula; Robins 1986, the g-computation formula):

    P(v | do(x)) = prod_{i not in X} P(v_i | pa_i)   at the values of X set to x.

Linear-Gaussian chain. X = 1 + 2 e_X; Y | x ~ Normal(0.5 + 2 x, 0.5^2); Z | y ~ Normal(-1 + 0.5 y,
0.3^2). A chain of normal laws with linear means composes to a normal law: means compose linearly
and variances add through squared coefficients, Var(Z) = b^2 Var(Y) + s_Z^2 with b the slope.

    observational  E X = 1, E Y = 0.5 + 2 * 1 = 2.5, E Z = -1 + 0.5 * 2.5 = 0.25
                   Var X = 4, Var Y = 2^2 * 4 + 0.5^2 = 16.25, Var Z = 0.5^2 * 16.25 + 0.3^2 = 4.1525
                   Cov(X, Y) = 2 * 4 = 8, Cov(X, Z) = 0.5 * 8 = 4, Cov(Y, Z) = 0.5 * 16.25 = 8.125
    do(X = 2)      E Y = 4.5, Var Y = 0.25, E Z = -1 + 0.5 * 4.5 = 1.25, Var Z = 0.5^2 * 0.25 + 0.09 = 0.1525
                   Cov(Y, Z) = 0.5 * 0.25 = 0.125
    do(Y = 1)      E Z = -1 + 0.5 = -0.5, Var Z = 0.09; X keeps its law (mean 1, variance 4) and is
                   independent of Z: the intervention cuts the arrow X -> Y.

A Monte Carlo statistic over n independent rows has, under normality, standard error sqrt(v / n)
for a mean, sqrt((v_ii v_jj + v_ij^2) / n) for a sample covariance (sqrt(2 / n) v for a
variance); the tolerances stored here are six of those.

Discrete example (binary C, X, Y; C confounds X and Y): P(C = 1) = 0.3; P(X = 1 | C = 0, 1) = 0.2, 0.6;
P(Y = 1 | X = x, C = c) = 0.1 (0,0), 0.4 (0,1), 0.3 (1,0), 0.8 (1,1) (x, then c). By enumeration:

    P(Y = 1 | do(X = 1)) = 0.7 * 0.3 + 0.3 * 0.8 = 0.45     P(Y = 1 | do(X = 0)) = 0.7 * 0.1 + 0.3 * 0.4 = 0.19
    P(X = 1) = 0.7 * 0.2 + 0.3 * 0.6 = 0.32     P(Y = 1, X = 1) = 0.7 * 0.2 * 0.3 + 0.3 * 0.6 * 0.8 = 0.186
    P(Y = 1 | X = 1) = 0.186 / 0.32 = 0.58125  (the observational contrast is not the interventional one)
    P(Y = 1) = 0.29

    uv run --frozen --script assurance/verification/conformance/composition/provider_composition/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/provider_composition/reference.py --check --self-test

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent

ROWS = 20_000
Z_BAND = 6.0

VARIABLES = ["X", "Y", "Z"]
# variable: (intercept, sigma, {parent: coefficient})
CHAIN = {
    "X": (1.0, 2.0, {}),
    "Y": (0.5, 0.5, {"X": 2.0}),
    "Z": (-1.0, 0.3, {"Y": 0.5}),
}

HAND = {
    "observational": {
        "mean": [1.0, 2.5, 0.25],
        "covariance": [[4.0, 8.0, 4.0], [8.0, 16.25, 8.125], [4.0, 8.125, 4.1525]],
    },
    "do_X_2": {
        "mean": [2.0, 4.5, 1.25],
        "covariance": [[0.0, 0.0, 0.0], [0.0, 0.25, 0.125], [0.0, 0.125, 0.1525]],
    },
    "do_Y_1": {
        "mean": [1.0, 1.0, -0.5],
        "covariance": [[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.09]],
    },
}


def moments(interventions):
    """Joint mean and covariance of the chain with the named variables set to constants."""
    n = len(VARIABLES)
    index = {v: i for i, v in enumerate(VARIABLES)}
    b = np.zeros((n, n))
    intercept = np.zeros(n)
    variance = np.zeros(n)
    for v, (c0, sigma, parents) in CHAIN.items():
        i = index[v]
        if v in interventions:
            intercept[i] = interventions[v]
            continue
        intercept[i] = c0
        variance[i] = sigma**2
        for p, k in parents.items():
            b[i, index[p]] = k
    inverse = np.linalg.inv(np.eye(n) - b)
    return inverse @ intercept, inverse @ np.diag(variance) @ inverse.T


def tolerances(covariance):
    mean = [Z_BAND * math.sqrt(covariance[i][i] / ROWS) for i in range(len(VARIABLES))]
    cov = [
        [
            Z_BAND
            * math.sqrt(
                (covariance[i][i] * covariance[j][j] + covariance[i][j] ** 2) / (ROWS - 1)
            )
            for j in range(len(VARIABLES))
        ]
        for i in range(len(VARIABLES))
    ]
    return mean, cov


def chain_case(name, interventions):
    mean, covariance = moments(interventions)
    if not np.allclose(mean, HAND[name]["mean"], rtol=0, atol=1e-12) or not np.allclose(
        covariance, HAND[name]["covariance"], rtol=0, atol=1e-12
    ):
        raise SystemExit(f"{name}: numpy disagrees with the hand derivation")
    mean_tolerance, covariance_tolerance = tolerances(covariance.tolist())
    return {
        "interventions": [{"variable": v, "value": x} for v, x in interventions.items()],
        "mean": mean.tolist(),
        "covariance": covariance.tolist(),
        "mean_tolerance": mean_tolerance,
        "covariance_tolerance": covariance_tolerance,
    }


# --- the discrete example, by exact enumeration -----------------------------------------------

P_C = Fraction(3, 10)
P_X_GIVEN_C = {0: Fraction(1, 5), 1: Fraction(3, 5)}
P_Y_GIVEN_XC = {
    (0, 0): Fraction(1, 10),
    (0, 1): Fraction(2, 5),
    (1, 0): Fraction(3, 10),
    (1, 1): Fraction(4, 5),
}


def bern(p, v):
    return p if v == 1 else 1 - p


def joint(do_x=None):
    """P(C, X, Y) as a dict; with do_x the factor of X is dropped and X is set."""
    table = {}
    for c, x, y in itertools.product((0, 1), repeat=3):
        if do_x is not None and x != do_x:
            continue
        weight = bern(P_C, c) * bern(P_Y_GIVEN_XC[(x, c)], y)
        if do_x is None:
            weight *= bern(P_X_GIVEN_C[c], x)
        table[(c, x, y)] = weight
    return table


def discrete_case():
    do1 = sum(w for (c, x, y), w in joint(1).items() if y == 1)
    do0 = sum(w for (c, x, y), w in joint(0).items() if y == 1)
    observational = joint()
    p_y = sum(w for (c, x, y), w in observational.items() if y == 1)
    p_x = sum(w for (c, x, y), w in observational.items() if x == 1)
    p_xy = sum(w for (c, x, y), w in observational.items() if x == 1 and y == 1)
    if (do1, do0, p_y, p_x, p_xy) != (
        Fraction(45, 100),
        Fraction(19, 100),
        Fraction(29, 100),
        Fraction(32, 100),
        Fraction(186, 1000),
    ):
        raise SystemExit("the enumeration disagrees with the hand derivation")
    conditional = p_xy / p_x
    # The same truncated factorisation through numpy, as a cross-check of the enumeration.
    pc = np.array([1 - float(P_C), float(P_C)])
    py = np.array([[1 - float(P_Y_GIVEN_XC[(x, c)]), float(P_Y_GIVEN_XC[(x, c)])] for x in (0, 1) for c in (0, 1)])
    check = float(sum(pc[c] * py[1 * 2 + c][1] for c in (0, 1)))
    if abs(check - float(do1)) > 1e-15:
        raise SystemExit("the numpy cross-check of P(Y = 1 | do(X = 1)) disagrees")

    def se(p):
        return Z_BAND * math.sqrt(float(p) * (1 - float(p)) / ROWS)

    return {
        "rows": ROWS,
        "p_c": float(P_C),
        "p_x_given_c": {str(c): float(p) for c, p in P_X_GIVEN_C.items()},
        "p_y_given_x_c": {f"{x}{c}": float(p) for (x, c), p in P_Y_GIVEN_XC.items()},
        "interventional_p_y_do_x1": float(do1),
        "interventional_p_y_do_x0": float(do0),
        "observational_p_y": float(p_y),
        "observational_p_x": float(p_x),
        "observational_p_y_given_x1": float(conditional),
        "exact": {
            "p_y_do_x1": str(do1),
            "p_y_do_x0": str(do0),
            "p_y": str(p_y),
            "p_x": str(p_x),
            "p_y_given_x1": str(conditional),
        },
        "tolerance_p_y_do_x1": se(do1),
        "tolerance_p_y_do_x0": se(do0),
        "tolerance_p_y": se(p_y),
        "tolerance_p_x": se(p_x),
        "z_band": Z_BAND,
    }


def build_document():
    return {
        "scope": "Composition of supplied conditional laws along a declared structure: the joint moments of a linear-Gaussian chain of three supplied laws, observational and under do(X = 2) and do(Y = 1), and the interventional and observational probabilities of a binary confounded structure by exact enumeration of the truncated factorisation.",
        "premise": "Each supplied law is the law of its quantity. This is the unit's premise, not a derived fact; the references compute what follows from it.",
        "rows": ROWS,
        "z_band": Z_BAND,
        "false_alarm_probability_per_statistic": float(2.0 * stats.norm.sf(Z_BAND)),
        "chain": {
            "variables": VARIABLES,
            "declared": {
                v: {
                    "intercept": c0,
                    "sigma": s,
                    "parents": [{"variable": p, "coefficient": k} for p, k in parents.items()],
                }
                for v, (c0, s, parents) in CHAIN.items()
            },
            "cases": {
                "observational": chain_case("observational", {}),
                "do_X_2": chain_case("do_X_2", {"X": 2.0}),
                "do_Y_1": chain_case("do_Y_1", {"Y": 1.0}),
            },
            "declared_conditional_means": {"y_given_x_2": 4.5, "z_given_y_4_5": 1.25},
        },
        "discrete": discrete_case(),
        "oracle": {
            "kind": "closed_form",
            "project": "NumPy and SciPy",
            "method": "(I - B)^-1 for the joint moments of a linear-Gaussian chain under hard interventions (cross-checked against hand-derived moments), exact rational enumeration of the truncated factorisation for the binary structure (cross-checked against hand sums and a numpy evaluation), scipy.stats.norm for the false-alarm probability of the six-standard-error bands",
            "generator": "assurance/verification/conformance/composition/provider_composition/reference.py",
            "command": "uv run --frozen --script assurance/verification/conformance/composition/provider_composition/reference.py --check",
            "environment_lock": "assurance/verification/conformance/composition/provider_composition/reference.py.lock",
            "generator_retained": True,
            "versions": {
                "numpy": importlib.metadata.version("numpy"),
                "scipy": importlib.metadata.version("scipy"),
            },
            "limitations": "One three-variable chain and one three-variable binary structure; the supplied laws are taken as the laws of their quantities. No DoWhy or pgmpy value is used: the pinned DoWhy fits its mechanisms from data and does not take supplied laws.",
            "independence_basis": "The generator imports no Antecedent code. The chain's moments follow from its coefficients and are asserted against the hand derivation in the docstring; the discrete probabilities are exact rational sums asserted against the hand sums.",
            "asserted_outputs": [
                "chain.cases.*.mean",
                "chain.cases.*.covariance",
                "chain.declared_conditional_means",
                "discrete.interventional_p_y_do_x1",
                "discrete.interventional_p_y_do_x0",
                "discrete.observational_p_y",
                "discrete.observational_p_y_given_x1",
            ],
            "context_only_outputs": [
                "chain.cases.*.mean_tolerance",
                "chain.cases.*.covariance_tolerance",
                "discrete.tolerance_*",
                "false_alarm_probability_per_statistic",
            ],
            "executing_assertion": "crates/antecedent/tests/provider_composition_verification.rs",
            "historical_exposure": "Written from the truncated factorisation and the moments of linear-Gaussian chains; no Antecedent output was consulted to derive the values.",
        },
    }


def flat(document, prefix=""):
    out = {}
    if isinstance(document, dict):
        for key, value in document.items():
            if key == "oracle":
                out[f"{prefix}oracle.versions"] = value["versions"]
            else:
                out.update(flat(value, f"{prefix}{key}."))
    elif isinstance(document, list):
        for i, value in enumerate(document):
            out.update(flat(value, f"{prefix}{i}."))
    else:
        out[prefix.rstrip(".")] = document
    return out


def check(frozen, actual):
    problems = []
    a, b = flat(frozen), flat(actual)
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            problems.append(f"{key} missing")
            continue
        x, y = a[key], b[key]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if not np.isclose(x, y, rtol=1e-12, atol=1e-14):
                problems.append(f"{key}: {x} differs from {y}")
        elif x != y:
            problems.append(f"{key}: {x!r} differs from {y!r}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    actual = build_document()
    path = HERE / "expected.json"
    if not args.check and not args.self_test:
        path.write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8", newline="\n")
        return 0
    frozen = json.loads(path.read_text(encoding="utf-8"))
    problems = [f"provider_composition: {p}" for p in check(frozen, actual)]
    if args.self_test:
        for label, mutate in (
            ("chain mean", lambda d: d["chain"]["cases"]["do_X_2"]["mean"].__setitem__(2, 1.0)),
            ("chain covariance", lambda d: d["chain"]["cases"]["observational"]["covariance"][1].__setitem__(1, 16.0)),
            ("interventional probability", lambda d: d["discrete"].update(interventional_p_y_do_x1=0.5)),
            ("conditional probability", lambda d: d["discrete"].update(observational_p_y_given_x1=0.45)),
            ("pin", lambda d: d["oracle"]["versions"].update(numpy="0.0")),
        ):
            changed = copy.deepcopy(frozen)
            mutate(changed)
            if not check(changed, actual):
                problems.append(f"fault escaped: {label}")
    print("\n".join(problems) if problems else "provider composition reference and fault controls passed")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
