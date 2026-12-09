"""Regression test for `attribute_distribution_change_robust`'s `n_samples`/`seed` kwargs.

Before the fix, the Rust binding for this function discarded `n_samples` entirely
(`let _ = n_samples;`) and hardcoded `ShapleyConfig::monte_carlo(200)` with no
`.with_seed(seed)`, so the underlying Monte Carlo Shapley estimate ignored both
knobs. Its sibling `attribute_distribution_change` threads them through correctly;
this test would fail against the old, broken binding and passes against the fix.
"""

from __future__ import annotations

import antecedent
import numpy as np
import pytest


def _mechanism_shift_fixture(n: int = 400, seed: int = 11):
    """Five parents of `y`, whose structural coefficients change halfway through
    the data — a real mechanism shift for `distribution_change_robust` to attribute
    across five Shapley players (5! = 120 permutations), so a handful of Monte Carlo
    samples clearly cannot exhaust the permutation space and must depend on `seed`.
    """
    rng = np.random.default_rng(seed)
    xs = rng.normal(size=(n, 5))
    half = n // 2
    baseline_coefs = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    comparison_coefs = np.array([3.0, 0.2, 2.0, 0.1, 4.0])
    y = np.empty(n)
    y[:half] = xs[:half] @ baseline_coefs + rng.normal(scale=0.05, size=half)
    y[half:] = xs[half:] @ comparison_coefs + rng.normal(scale=0.05, size=n - half)
    names = ["x1", "x2", "x3", "x4", "x5", "y"]
    cols = [xs[:, i] for i in range(5)] + [y]
    edges = [(f"x{i}", "y") for i in range(1, 6)]
    return names, cols, edges, half


def _run(names, cols, edges, half, n, *, n_samples, seed):
    return antecedent.attribution.attribute_distribution_change_robust(
        names,
        cols,
        edges,
        "y",
        baseline_start=0,
        baseline_end=half,
        comparison_start=half,
        comparison_end=n,
        n_samples=n_samples,
        execution=antecedent.Execution(seed=seed),
    )


@pytest.mark.parametrize(
    ("first", "second", "identical"),
    [
        # Same seed + same n_samples -> identical contributions (seeding is real).
        ({"n_samples": 3, "seed": 1}, {"n_samples": 3, "seed": 1}, True),
        # Different seed, same n_samples -> different Shapley estimates. Before the fix,
        # `seed` never reached `ShapleyConfig`, so these would have been equal.
        ({"n_samples": 3, "seed": 1}, {"n_samples": 3, "seed": 2}, False),
        # Different n_samples, same seed -> different estimates. Before the fix, `n_samples`
        # was discarded (`let _ = n_samples;`), so both calls used the same hardcoded config.
        ({"n_samples": 3, "seed": 1}, {"n_samples": 50, "seed": 1}, False),
    ],
    ids=["same-seed-reproduces", "different-seed-changes", "different-n_samples-changes"],
)
def test_distribution_change_robust_seed_and_n_samples_reach_the_shapley_config(
    first, second, identical
):
    names, cols, edges, half = _mechanism_shift_fixture()
    n = len(cols[0])

    a = _run(names, cols, edges, half, n, **first)
    b = _run(names, cols, edges, half, n, **second)

    assert (a.contributions == b.contributions) is identical
    if identical:
        assert a.total_change == b.total_change


def test_a_small_fit_work_limit_refuses_the_robust_change_attribution():
    names, cols, edges, half = _mechanism_shift_fixture()
    n = len(cols[0])
    with pytest.raises(Exception, match="fit_work_limit") as raised:
        antecedent.attribution.attribute_distribution_change_robust(
            names,
            cols,
            edges,
            "y",
            baseline_start=0,
            baseline_end=half,
            comparison_start=half,
            comparison_end=n,
            n_samples=8,
            execution=antecedent.Execution(seed=1, fit_work_limit=10),
        )
    assert "robust change fit work" in str(raised.value)
