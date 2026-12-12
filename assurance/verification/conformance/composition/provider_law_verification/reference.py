# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.14.1"]
# ///
"""Reference values for the probes a provider-law verification runs.

No Antecedent code is imported or run. The probes test a supplied conditional law against its own
declaration and a stated closed form: a quantile function must invert the distribution function, a
declared mean must agree with the mean of seeded draws within a multiple of the draws' standard
error, a declared density must have total mass one, and an executor must agree with a declared
closed form. This script computes, with pinned scipy, the numbers a deliberately wrong law makes
those probes report, and the error probabilities of the probes themselves.

1. Mean probe. Draws ~ Normal(mu, sigma^2), n draws; the sample mean has standard error
   sigma / sqrt(n). The probe refuses when |mean - declared| > k standard errors + tolerance, so a
   correct law is refused with probability about 2 (1 - Phi(k)) = 2 norm.sf(k) per probe (the
   tolerance only widens the acceptance region). A declared mean off by delta is missed only if the
   standard-normal draw error offsets delta / se - k, i.e. with probability at most norm.sf(delta/se - k).
2. Inversion probe. A quantile function shifted by delta has F(Q(u)) = Phi(Phi^-1(u) + delta / sigma);
   at u = 0.1 that value is reported (scipy.stats.norm.ppf and norm.cdf).
3. Normalisation probe. The density f(x) = k * 12 x (1 - x)^2 on [0, 1] (k = 1 is Beta(2, 3)) has
   integral k. By hand: 12 B(2, 3) = 12 * (1! 2!) / 4! = 1. scipy.integrate.quad gives the same.
   A mass function with masses (0.3, 0.8) on {0, 1} sums to 1.1 by hand.
4. Closed-form probe. A Bernoulli(0.3) law has F(0) = 0.7; a declared table with P(1) = 0.4 has
   F(0) = 0.6.

    uv run --frozen --script assurance/verification/conformance/composition/provider_law_verification/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/provider_law_verification/reference.py --check --self-test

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
from scipy import integrate, stats

HERE = Path(__file__).resolve().parent

MU = 0.5
SIGMA = 0.5
DRAWS = 4096
STANDARD_ERRORS = 5.0
WRONG_MEAN_OFFSET = 0.5
QUANTILE_SHIFT = 0.25
LEVELS = 9
WRONG_SCALE = 1.2
BERNOULLI_EXECUTOR = 0.3
BERNOULLI_FORM = 0.4
UNNORMALISED_MASSES = [0.3, 0.8]


def build_document():
    se = SIGMA / math.sqrt(DRAWS)
    grid = [(i + 1) / (LEVELS + 1) for i in range(LEVELS)]

    def density(scale):
        return lambda x: scale * 12.0 * x * (1.0 - x) ** 2

    correct, correct_error = integrate.quad(density(1.0), 0.0, 1.0)
    wrong, wrong_error = integrate.quad(density(WRONG_SCALE), 0.0, 1.0)
    hand_beta = 12.0 * math.gamma(2) * math.gamma(3) / math.gamma(5)
    if abs(hand_beta - 1.0) > 1e-15 or abs(correct - 1.0) > 1e-12:
        raise SystemExit("the hand integral of 12 x (1 - x)^2 is not one")
    if abs(sum(UNNORMALISED_MASSES) - 1.1) > 1e-15:
        raise SystemExit("the hand sum of the unnormalised masses is not 1.1")
    pmf_sum = float(stats.bernoulli(BERNOULLI_EXECUTOR).pmf([0, 1]).sum())
    offset_in_se = WRONG_MEAN_OFFSET / se
    return {
        "scope": "Numbers the probes of a provider-law verification report for deliberately wrong laws, and the error probabilities of the probes: the mean probe, the quantile-inverts-distribution-function probe, the total-mass probe over a bounded density and a finite support, and the closed-form probe on a tiny Bernoulli table.",
        "tolerance": {"absolute": 1e-9},
        "normal": {
            "mu": MU,
            "sigma": SIGMA,
            "draws": DRAWS,
            "standard_error_of_mean": se,
            "standard_errors_allowed": STANDARD_ERRORS,
            "false_rejection_probability_per_mean_probe": float(2.0 * stats.norm.sf(STANDARD_ERRORS)),
            "wrong_mean_offset": WRONG_MEAN_OFFSET,
            "wrong_mean_offset_in_standard_errors": offset_in_se,
            "missed_wrong_mean_probability": float(stats.norm.sf(offset_in_se - STANDARD_ERRORS)),
            "sample_mean_band_six_standard_errors": 6.0 * se,
            "six_standard_error_exceedance_probability": float(2.0 * stats.norm.sf(6.0)),
        },
        "quantile_shift": {
            "shift": QUANTILE_SHIFT,
            "levels": grid,
            "first_level": grid[0],
            "cdf_at_shifted_first_quantile": float(
                stats.norm.cdf(stats.norm.ppf(grid[0]) + QUANTILE_SHIFT / SIGMA)
            ),
        },
        "bounded_density": {
            "density": "k * 12 x (1 - x)^2 on [0, 1]",
            "hand_integral_of_beta_2_3": hand_beta,
            "correct_scale": 1.0,
            "correct_integral": float(correct),
            "correct_integral_error_estimate": float(correct_error),
            "wrong_scale": WRONG_SCALE,
            "wrong_integral": float(wrong),
            "wrong_integral_error_estimate": float(wrong_error),
        },
        "finite_support": {
            "executor_probability_of_one": BERNOULLI_EXECUTOR,
            "pmf_sum": pmf_sum,
            "unnormalised_masses": UNNORMALISED_MASSES,
            "unnormalised_total": sum(UNNORMALISED_MASSES),
        },
        "closed_form": {
            "executor_probability_of_one": BERNOULLI_EXECUTOR,
            "form_probability_of_one": BERNOULLI_FORM,
            "executor_cdf_at_zero": float(stats.bernoulli(BERNOULLI_EXECUTOR).cdf(0)),
            "form_cdf_at_zero": float(stats.bernoulli(BERNOULLI_FORM).cdf(0)),
        },
        "oracle": {
            "kind": "closed_form",
            "project": "SciPy",
            "method": "scipy.stats.norm (ppf, cdf, sf) for the inversion value and the error probabilities of the mean probe, scipy.integrate.quad for the total mass of the bounded density, scipy.stats.bernoulli for the finite-support laws; each is also derived by hand in the docstring",
            "generator": "assurance/verification/conformance/composition/provider_law_verification/reference.py",
            "command": "uv run --frozen --script assurance/verification/conformance/composition/provider_law_verification/reference.py --check",
            "environment_lock": "assurance/verification/conformance/composition/provider_law_verification/reference.py.lock",
            "generator_retained": True,
            "versions": {
                "numpy": importlib.metadata.version("numpy"),
                "scipy": importlib.metadata.version("scipy"),
            },
            "limitations": "The probes are coherence checks of an executor against its own declaration and a stated closed form at probe points; they compute no goodness-of-fit statistic against the true law. The reference covers the numbers a wrong law makes the probes report, not the probes' behaviour at every probe point.",
            "independence_basis": "Every number is a closed form evaluated by pinned scipy or derived by hand in the docstring; no Antecedent code is run.",
            "asserted_outputs": [
                "quantile_shift.cdf_at_shifted_first_quantile",
                "bounded_density.correct_integral",
                "bounded_density.wrong_integral",
                "finite_support.unnormalised_total",
                "closed_form.executor_cdf_at_zero",
                "closed_form.form_cdf_at_zero",
                "normal.standard_error_of_mean",
                "normal.sample_mean_band_six_standard_errors",
            ],
            "context_only_outputs": [
                "normal.false_rejection_probability_per_mean_probe",
                "normal.missed_wrong_mean_probability",
                "normal.six_standard_error_exceedance_probability",
            ],
            "executing_assertion": "crates/antecedent/tests/provider_law_probe_verification.rs",
            "historical_exposure": "Written from the probes' stated definitions and the closed forms of the normal and Bernoulli laws; no Antecedent output was consulted to derive the values.",
        },
    }


def flat(document, prefix=""):
    out = {}
    for key, value in document.items():
        if key == "oracle":
            out[f"{prefix}{key}.versions"] = value["versions"]
        elif isinstance(value, dict):
            out.update(flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def check(frozen, actual):
    problems = []
    a, b = flat(frozen), flat(actual)
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            problems.append(f"{key} missing")
            continue
        x, y = a[key], b[key]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not np.isclose(x, y, rtol=1e-12, atol=1e-15):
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
    problems = [f"provider_law_verification: {p}" for p in check(frozen, actual)]
    if args.self_test:
        for label, mutate in (
            ("inversion value", lambda d: d["quantile_shift"].update(cdf_at_shifted_first_quantile=0.5)),
            ("wrong integral", lambda d: d["bounded_density"].update(wrong_integral=1.0)),
            ("unnormalised total", lambda d: d["finite_support"].update(unnormalised_total=1.0)),
            ("closed form", lambda d: d["closed_form"].update(form_cdf_at_zero=0.7)),
            ("pin", lambda d: d["oracle"]["versions"].update(scipy="0.0")),
        ):
            changed = copy.deepcopy(frozen)
            mutate(changed)
            if not check(changed, actual):
                problems.append(f"fault escaped: {label}")
    print("\n".join(problems) if problems else "provider law verification reference and fault controls passed")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
