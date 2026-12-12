# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1"]
# ///
"""Linear maps and Gaussian conditioning of one correlated three-variable linear-Gaussian model.

No Antecedent code is imported or run. The model is a declared linear chain

    a = 1 + e_a,                        e_a ~ N(0, 1^2)
    b = 0.5 + 0.8 a + e_b,              e_b ~ N(0, 0.6^2)
    c = -1 + 0.5 a - 0.4 b + e_c,       e_c ~ N(0, 0.5^2)

whose joint law is N(mu, Sigma) with the moments written out by hand below. Aggregates are
linear functionals A x of the variables. For evidence y = A x + noise, noise ~ N(0, R):

    law of the evidence      N(A mu, A Sigma A' + R)
    conditional mean         mu + Sigma A' (A Sigma A' + R)^-1 (y - A mu)
    conditional covariance   Sigma - Sigma A' (A Sigma A' + R)^-1 A Sigma
    log evidence density     log N(y; A mu, A Sigma A' + R)

(Anderson, An Introduction to Multivariate Statistical Analysis, 3rd ed., Wiley, 2003, the
sections on the distribution of linear combinations and on the conditional distribution of a
subvector of a multivariate normal vector.)

Hand derivation of the joint moments (every number below is also asserted against numpy):

    mu_a = 1, mu_b = 0.5 + 0.8 * 1 = 1.3, mu_c = -1 + 0.5 * 1 - 0.4 * 1.3 = -1.02
    Var a = 1, Cov(a, b) = 0.8 Var a = 0.8, Var b = 0.8^2 + 0.6^2 = 1.0
    Cov(a, c) = 0.5 Var a - 0.4 Cov(a, b) = 0.5 - 0.32 = 0.18
    Cov(b, c) = 0.5 Cov(a, b) - 0.4 Var b = 0.4 - 0.4 = 0
    Var c = 0.5^2 Var a + 0.4^2 Var b - 2 (0.5)(0.4) Cov(a, b) + 0.5^2 = 0.25 + 0.16 - 0.32 + 0.25 = 0.34

Aggregates S1 = a + b + c (weights 1, 1, 1) and S2 = a - 2 c (weights 1, 0, -2):

    E S1 = 1 + 1.3 - 1.02 = 1.28,  E S2 = 1 + 2.04 = 3.04
    Var S1 = sum of every entry of Sigma = (1 + 1 + 0.34) + 2 (0.8 + 0.18 + 0) = 4.3
    Var S2 = Var a + 4 Var c - 4 Cov(a, c) = 1 + 1.36 - 0.72 = 1.64
    Cov(S1, S2) = Var a - 2 Cov(a, c) + Cov(a, b) - 2 Cov(b, c) + Cov(a, c) - 2 Var c
                = 1 - 0.36 + 0.8 - 0 + 0.18 - 0.68 = 0.94

Case one (S1 = 3 exactly): Sigma A' = row sums of Sigma = (1.98, 1.8, 0.52), A Sigma A' = 4.3,
residual 3 - 1.28 = 1.72, so the conditional mean is mu + (1.98, 1.8, 0.52) * 1.72 / 4.3 =
mu + (1.98, 1.8, 0.52) * 0.4 = (1.792, 2.02, -0.812) and Var(c | S1) = 0.34 - 0.52^2 / 4.3.

    uv run --frozen --script assurance/verification/conformance/composition/aggregate_observation/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/aggregate_observation/reference.py --check --self-test

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

HERE = Path(__file__).resolve().parent
ATOL = 1e-12

VARIABLES = ["a", "b", "c"]
# (variable, intercept, sigma, [(parent, coefficient)])
MECHANISMS = [
    ("a", 1.0, 1.0, []),
    ("b", 0.5, 0.6, [("a", 0.8)]),
    ("c", -1.0, 0.5, [("a", 0.5), ("b", -0.4)]),
]
AGGREGATES = {
    "S1": {"a": 1.0, "b": 1.0, "c": 1.0},
    "S2": {"a": 1.0, "c": -2.0},
}
# (name, [(aggregate, value, noise variance or None)], outcome)
CASES = [
    ("single_exact", [("S1", 3.0, None)]),
    ("two_noisy_and_exact", [("S1", 3.0, 0.5), ("S2", 2.0, None)]),
]

HAND_MEAN = [1.0, 1.3, -1.02]
HAND_COVARIANCE = [[1.0, 0.8, 0.18], [0.8, 1.0, 0.0], [0.18, 0.0, 0.34]]
HAND_AGGREGATE_MEAN = {"S1": 1.28, "S2": 3.04}
HAND_AGGREGATE_COVARIANCE = [[4.3, 0.94], [0.94, 1.64]]
HAND_SINGLE_EXACT_MEAN = [1.792, 2.02, -0.812]


def joint():
    """Mean and covariance of the linear-Gaussian chain: x = (I - B)^-1 (intercept + e)."""
    index = {name: i for i, name in enumerate(VARIABLES)}
    n = len(VARIABLES)
    b = np.zeros((n, n))
    intercept = np.zeros(n)
    variance = np.zeros(n)
    for name, c0, sigma, parents in MECHANISMS:
        intercept[index[name]] = c0
        variance[index[name]] = sigma**2
        for parent, coefficient in parents:
            b[index[name], index[parent]] = coefficient
    inverse = np.linalg.inv(np.eye(n) - b)
    return inverse @ intercept, inverse @ np.diag(variance) @ inverse.T


def operator(names):
    rows = np.zeros((len(names), len(VARIABLES)))
    for r, name in enumerate(names):
        for variable, weight in AGGREGATES[name].items():
            rows[r, VARIABLES.index(variable)] = weight
    return rows


def case(mean, covariance, evidence):
    names = [name for name, _, _ in evidence]
    a = operator(names)
    y = np.array([value for _, value, _ in evidence])
    r = np.diag([0.0 if noise is None else noise for _, _, noise in evidence])
    evidence_mean = a @ mean
    evidence_covariance = a @ covariance @ a.T + r
    gain = covariance @ a.T @ np.linalg.inv(evidence_covariance)
    return {
        "evidence": [
            {"aggregate": n, "value": v, "noise_variance": z} for n, v, z in evidence
        ],
        "aggregate_mean": evidence_mean.tolist(),
        "aggregate_covariance": (a @ covariance @ a.T).tolist(),
        "evidence_covariance": evidence_covariance.tolist(),
        "log_evidence_density": float(
            multivariate_normal(evidence_mean, evidence_covariance).logpdf(y)
        ),
        "conditional_mean": (mean + gain @ (y - evidence_mean)).tolist(),
        "conditional_covariance": (covariance - gain @ a @ covariance).tolist(),
    }


def hand_checks(mean, covariance, cases):
    problems = []
    if not np.allclose(mean, HAND_MEAN, rtol=0, atol=ATOL):
        problems.append("joint mean differs from the hand derivation")
    if not np.allclose(covariance, HAND_COVARIANCE, rtol=0, atol=ATOL):
        problems.append("joint covariance differs from the hand derivation")
    a = operator(["S1", "S2"])
    if not np.allclose(a @ mean, [1.28, 3.04], rtol=0, atol=ATOL):
        problems.append("aggregate means differ from the hand derivation")
    if not np.allclose(a @ covariance @ a.T, HAND_AGGREGATE_COVARIANCE, rtol=0, atol=ATOL):
        problems.append("aggregate covariance differs from the hand derivation")
    single = cases["single_exact"]
    if not np.allclose(single["conditional_mean"], HAND_SINGLE_EXACT_MEAN, rtol=0, atol=ATOL):
        problems.append("single exact conditional mean differs from the hand derivation")
    hand_var_c = 0.34 - 0.52**2 / 4.3
    if abs(single["conditional_covariance"][2][2] - hand_var_c) > ATOL:
        problems.append("single exact conditional variance of c differs from the hand derivation")
    hand_log = -0.5 * (math.log(2 * math.pi) + math.log(4.3) + 1.72**2 / 4.3)
    if abs(single["log_evidence_density"] - hand_log) > ATOL:
        problems.append("single exact log evidence density differs from the hand derivation")
    return problems


def build_document():
    mean, covariance = joint()
    cases = {name: case(mean, covariance, evidence) for name, evidence in CASES}
    problems = hand_checks(mean, covariance, cases)
    if problems:
        raise SystemExit("hand derivation disagrees with numpy: " + "; ".join(problems))
    return {
        "scope": "Law of linear aggregates and Gaussian conditioning on aggregate values of one correlated three-variable linear-Gaussian chain: one exact aggregate, and one noisy plus one exact aggregate.",
        "tolerance": {"absolute": 1e-10},
        "model": {
            "variables": VARIABLES,
            "mechanisms": [
                {
                    "variable": v,
                    "intercept": c0,
                    "sigma": s,
                    "parents": [{"variable": p, "coefficient": k} for p, k in parents],
                }
                for v, c0, s, parents in MECHANISMS
            ],
            "outcome": "c",
            "joint_mean": mean.tolist(),
            "joint_covariance": covariance.tolist(),
        },
        "aggregates": {
            name: [{"variable": v, "weight": w} for v, w in terms.items()]
            for name, terms in AGGREGATES.items()
        },
        "cases": cases,
        "oracle": {
            "kind": "closed_form",
            "project": "NumPy and SciPy",
            "method": "numpy linear algebra for the joint moments of the chain, the affine map A mu and A Sigma A', and the conditioning formulas; scipy.stats.multivariate_normal.logpdf for the log density of the evidence",
            "generator": "assurance/verification/conformance/composition/aggregate_observation/reference.py",
            "command": "uv run --frozen --script assurance/verification/conformance/composition/aggregate_observation/reference.py --check",
            "environment_lock": "assurance/verification/conformance/composition/aggregate_observation/reference.py.lock",
            "generator_retained": True,
            "versions": {
                "numpy": importlib.metadata.version("numpy"),
                "scipy": importlib.metadata.version("scipy"),
            },
            "limitations": "One three-variable chain and two evidence sets. Interval evidence applied to draws is not covered: it is an empirical statement and this reference computes closed forms only.",
            "independence_basis": "The generator derives the joint moments from the chain's coefficients by (I - B)^-1 and asserts them against the hand derivation in its docstring, then applies the affine-map and conditioning formulas with numpy and the evidence density with scipy. It imports no Antecedent code.",
            "asserted_outputs": [
                "cases.*.conditional_mean",
                "cases.*.conditional_covariance",
                "cases.*.log_evidence_density",
            ],
            "context_only_outputs": [
                "model.*",
                "aggregates.*",
                "cases.*.aggregate_mean",
                "cases.*.aggregate_covariance",
                "cases.*.evidence_covariance",
            ],
            "executing_assertion": "crates/antecedent/tests/aggregate_observation_verification.rs",
            "historical_exposure": "Written from the Gaussian affine-map and conditioning formulas of the cited reference; no Antecedent implementation source or output was consulted to derive the values.",
        },
    }


def close(a, b):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=1e-10)


def check(frozen, actual):
    problems = []
    for name in actual["cases"]:
        for key in (
            "aggregate_mean",
            "aggregate_covariance",
            "evidence_covariance",
            "log_evidence_density",
            "conditional_mean",
            "conditional_covariance",
        ):
            if name not in frozen["cases"] or not close(
                frozen["cases"][name][key], actual["cases"][name][key]
            ):
                problems.append(f"{name}.{key} differs from the recomputed reference")
    for key in ("joint_mean", "joint_covariance"):
        if not close(frozen["model"][key], actual["model"][key]):
            problems.append(f"model.{key} differs from the recomputed reference")
    if frozen["oracle"]["versions"] != actual["oracle"]["versions"]:
        problems.append("library versions differ from the pins")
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
    problems = [f"aggregate_observation: {p}" for p in check(frozen, actual)]
    if args.self_test:
        for label, mutate in (
            ("conditional mean", lambda d: d["cases"]["single_exact"]["conditional_mean"].__setitem__(0, 1.8)),
            ("conditional variance", lambda d: d["cases"]["two_noisy_and_exact"]["conditional_covariance"][2].__setitem__(2, 0.3)),
            ("evidence density", lambda d: d["cases"]["single_exact"].update(log_evidence_density=-1.0)),
            ("pin", lambda d: d["oracle"]["versions"].update(numpy="0.0")),
        ):
            changed = copy.deepcopy(frozen)
            mutate(changed)
            if not check(changed, actual):
                problems.append(f"fault escaped: {label}")
    print("\n".join(problems) if problems else "aggregate observation reference and fault controls passed")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
