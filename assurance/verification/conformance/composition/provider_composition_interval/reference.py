# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1"]
# ///
"""Model-based central interval of a normal contrast law, and its order-statistic brackets.

No Antecedent code is imported or run. The law of the contrast is Y | do(X = 1) ~ Normal(2.5, 0.5^2)
(Y | x ~ Normal(0.5 + 2 x, 0.5^2)). The model-based central interval of level L is the pair of
quantiles at (1 - L) / 2 and (1 + L) / 2 of that law and its point is the median:

    lower = mu - z sigma,  upper = mu + z sigma,  z = Phi^-1((1 + L) / 2)
    L = 0.95: z = 1.959964 (hand: 1.96), so the interval is 2.5 -/+ 0.98 = (1.52, 3.48)

The interval represents the law's own spread under the premise that the supplied law is the law of
its quantity; it represents no estimation uncertainty of that law's parameters.

When the quantiles come from draws, the sample p-quantile x_(ceil(n p)) has asymptotic standard error
sqrt(p (1 - p) / n) / f(q), f the density at the true quantile q (Serfling, Approximation Theorems
of Mathematical Statistics, 1980, Section 2.3.3; van der Vaart, Asymptotic Statistics, 1998, Corollary
21.5). With n = 20000, p = 0.05, sigma = 0.5: phi(1.6449) = 0.10314, f(q) = 0.10314 / 0.5 = 0.20628,
sqrt(0.05 * 0.95 / 20000) = 0.0015411, so the standard error is 0.0074709.

The simulation error of a quantile is a distribution-free bracket of order statistics. With B the
number of draws below the true p-quantile, B ~ Binomial(n, p) for independent draws of a continuous
law, and [x_(l), x_(u)] covers the quantile with probability P(l <= B <= u - 1) (David and Nagaraja,
Order Statistics, 3rd ed., 2003, the distribution-free confidence interval for a quantile; Hahn and
Meeker, Statistical Intervals, 1991). The ranks are the widest pair with each tail at most
(1 - 0.95) / 2 = 0.025: l is the largest rank with P(B <= l - 1) <= 0.025 and u the smallest with
P(B >= u) <= 0.025. Hand case n = 10, p = 0.5: P(B <= 1) = 11 / 1024 = 0.0107 <= 0.025 < P(B <= 2) =
56 / 1024 = 0.0547, so l = 2; by symmetry u = 9, and the coverage is 1 - 22 / 1024 = 0.97852.

    uv run --frozen --script assurance/verification/conformance/composition/provider_composition_interval/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/provider_composition_interval/reference.py --check --self-test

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
from scipy import stats

HERE = Path(__file__).resolve().parent

MU = 2.5
SIGMA = 0.5
CONFIDENCE = 0.95
TAIL = 0.5 * (1.0 - CONFIDENCE)
Z_BAND = 6.0
EXACT_LEVELS = [0.5, 0.9, 0.95, 0.99]
EMPIRICAL_DRAWS = 20_000
EMPIRICAL_LEVEL = 0.9
RANK_DRAWS = 100
RANK_LEVEL = 0.5


def ranks(n, p):
    """Widest ranks with each binomial tail at most TAIL, and the margins to the tail."""
    lower = max(
        k for k in range(1, n + 1) if stats.binom.cdf(k - 1, n, p) <= TAIL
    )
    upper = min(
        u for u in range(1, n + 1) if stats.binom.sf(u - 1, n, p) <= TAIL
    )
    margins = [
        abs(stats.binom.cdf(lower - 1, n, p) - TAIL),
        abs(stats.binom.cdf(lower, n, p) - TAIL),
        abs(stats.binom.sf(upper - 1, n, p) - TAIL),
        abs(stats.binom.sf(upper - 2, n, p) - TAIL),
    ]
    if min(margins) < 1e-6:
        raise SystemExit(f"n={n}, p={p}: a binomial tail sits within 1e-6 of {TAIL}")
    coverage = stats.binom.cdf(upper - 1, n, p) - stats.binom.cdf(lower - 1, n, p)
    if coverage < CONFIDENCE:
        raise SystemExit(f"n={n}, p={p}: coverage {coverage} below {CONFIDENCE}")
    return lower, upper, float(coverage)


def quantile_of(p):
    return MU + SIGMA * float(stats.norm.ppf(p))


def density_at(p):
    return float(stats.norm.pdf(stats.norm.ppf(p)) / SIGMA)


def sample_quantile_band(n, p):
    standard_error = math.sqrt(p * (1.0 - p) / n) / density_at(p)
    return standard_error, Z_BAND * standard_error


def bracket_item(n, p):
    lower, upper, coverage = ranks(n, p)
    lower_level, upper_level = lower / n, upper / n
    return {
        "p": p,
        "lower_rank": lower,
        "upper_rank": upper,
        "coverage": coverage,
        "lower_theory": quantile_of(lower_level),
        "upper_theory": quantile_of(upper_level),
        "lower_band": sample_quantile_band(n, lower_level)[1],
        "upper_band": sample_quantile_band(n, upper_level)[1],
    }


def build_document():
    exact = []
    for level in EXACT_LEVELS:
        z = float(stats.norm.ppf(0.5 * (1.0 + level)))
        exact.append(
            {
                "level": level,
                "z": z,
                "lower": MU - SIGMA * z,
                "point": MU,
                "upper": MU + SIGMA * z,
            }
        )
    if abs(exact[2]["z"] - 1.959963984540054) > 1e-12:
        raise SystemExit("z for the 95 percent level differs from the tabulated 1.959964")
    levels = [0.5 * (1.0 - EMPIRICAL_LEVEL), 0.5, 0.5 * (1.0 + EMPIRICAL_LEVEL)]
    quantiles = []
    for p in levels:
        standard_error, band = sample_quantile_band(EMPIRICAL_DRAWS, p)
        quantiles.append(
            {
                "p": p,
                "true_quantile": quantile_of(p),
                "density": density_at(p),
                "standard_error": standard_error,
                "band": band,
            }
        )
    rank_levels = [0.5 * (1.0 - RANK_LEVEL), 0.5, 0.5 * (1.0 + RANK_LEVEL)]
    tiny = ranks(10, 0.5)
    if tiny[:2] != (2, 9) or abs(tiny[2] - (1.0 - 22.0 / 1024.0)) > 1e-15:
        raise SystemExit("the tiny case differs from the hand ranks (2, 9) and coverage 1 - 22/1024")
    return {
        "scope": "Model-based central interval of the law of a contrast and the simulation error of its quantiles, for the normal law Normal(2.5, 0.5^2): exact bounds from declared quantiles, empirical bounds from draws within the standard error of a sample quantile, and the order-statistic bracket ranks of the binomial distribution.",
        "premise": "The supplied law is the law of its quantity. The interval is the law's own spread under that premise; it represents no estimation uncertainty of the law's parameters.",
        "law": {"mu": MU, "sigma": SIGMA, "hand_z_95": 1.96},
        "exact": exact,
        "z_band": Z_BAND,
        "false_alarm_probability_per_statistic": float(2.0 * stats.norm.sf(Z_BAND)),
        "empirical": {
            "draws": EMPIRICAL_DRAWS,
            "level": EMPIRICAL_LEVEL,
            "quantiles": quantiles,
            "brackets": [bracket_item(EMPIRICAL_DRAWS, p) for p in levels],
        },
        "ranks": {
            "draws": RANK_DRAWS,
            "level": RANK_LEVEL,
            "confidence": CONFIDENCE,
            "brackets": [
                {k: v for k, v in bracket_item(RANK_DRAWS, p).items() if k in ("p", "lower_rank", "upper_rank", "coverage")}
                for p in rank_levels
            ],
        },
        "hand_tiny": {
            "draws": 10,
            "p": 0.5,
            "lower_rank": 2,
            "upper_rank": 9,
            "coverage": 1.0 - 22.0 / 1024.0,
        },
        "oracle": {
            "kind": "closed_form",
            "project": "SciPy",
            "method": "scipy.stats.norm.ppf and pdf for the quantiles of the normal law and the standard error of a sample quantile; scipy.stats.binom for the order-statistic ranks (the widest pair with each tail at most 0.025) and their coverage",
            "generator": "assurance/verification/conformance/composition/provider_composition_interval/reference.py",
            "command": "uv run --frozen --script assurance/verification/conformance/composition/provider_composition_interval/reference.py --check",
            "environment_lock": "assurance/verification/conformance/composition/provider_composition_interval/reference.py.lock",
            "generator_retained": True,
            "versions": {
                "numpy": importlib.metadata.version("numpy"),
                "scipy": importlib.metadata.version("scipy"),
            },
            "limitations": "One normal contrast law. The brackets are verified at one draw count per rank check; their coverage is the binomial coverage for independent draws of a continuous law and is not re-measured by a repeated-sampling study here.",
            "independence_basis": "The generator imports no Antecedent code. The normal quantiles are tabulated closed forms (z for 95 percent is 1.959964); the ranks are searched from scipy's binomial distribution and the hand case n = 10 is derived in the docstring and asserted.",
            "asserted_outputs": [
                "exact.*",
                "empirical.quantiles.*",
                "empirical.brackets.*",
                "ranks.brackets.*",
            ],
            "context_only_outputs": ["hand_tiny", "false_alarm_probability_per_statistic"],
            "executing_assertion": "crates/antecedent/tests/provider_composition_interval_verification.rs",
            "historical_exposure": "Written from the standard formulas of the cited references; no Antecedent output was consulted to derive the values.",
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
    problems = [f"provider_composition_interval: {p}" for p in check(frozen, actual)]
    if args.self_test:
        for label, mutate in (
            ("exact bound", lambda d: d["exact"][2].update(upper=3.5)),
            ("standard error", lambda d: d["empirical"]["quantiles"][0].update(standard_error=0.01)),
            ("bracket rank", lambda d: d["ranks"]["brackets"][1].update(lower_rank=41)),
            ("coverage", lambda d: d["hand_tiny"].update(coverage=0.95)),
            ("pin", lambda d: d["oracle"]["versions"].update(scipy="0.0")),
        ):
            changed = copy.deepcopy(frozen)
            mutate(changed)
            if not check(changed, actual):
                problems.append(f"fault escaped: {label}")
    print("\n".join(problems) if problems else "provider composition interval reference and fault controls passed")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
