"""Sharp regression discontinuity via the quasi.SharpRegressionDiscontinuity query."""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.errors import CausalUnsupportedError
from antecedent.outcomes import require_success
from antecedent.quasi import SharpRegressionDiscontinuity

from _repo_text import REPO_ROOT, load_json


def test_rd_sharp_via_query():
    rng = np.random.default_rng(25)
    n = 3000
    r = rng.uniform(-2.0, 2.0, size=n)
    t = (r >= 0.0).astype(np.float64)
    y = 1.0 + 2.0 * t + 0.3 * r + rng.normal(scale=0.2, size=n)
    data = {"t": t, "y": y, "r": r}
    # No graph, no estimator, no kwargs: the fixed sharp-RD design is synthesized.
    result = require_success(
        antecedent.analyze(
            data,
            query=SharpRegressionDiscontinuity("y", "t", "r", 0.0, 1.5),
            execution=antecedent.Execution(seed=26),
        )
    )
    assert abs(result.answer.value - 2.0) < 0.35
    assert result.estimate.estimator_id in ("rd.sharp", "rd.sharp.local_linear", "")
    # The jump is the effect for units at the cutoff; the result says so rather than
    # presenting it as a population average effect.
    target = result.inspect().to_dict()["target"]["query"]
    assert "local_at_cutoff" in str(target["target_population"])


def test_rd_sharp_refuses_a_treatment_column_that_breaks_the_rule():
    rng = np.random.default_rng(27)
    n = 3000
    r = rng.uniform(-2.0, 2.0, size=n)
    # Imperfect compliance: the outcome jump is an intent-to-treat contrast, not the
    # effect of `t`. Sharp RD refuses it (use FuzzyRegressionDiscontinuity instead).
    t = (rng.uniform(size=n) < np.where(r >= 0.0, 0.75, 0.25)).astype(np.float64)
    y = 1.0 + 3.0 * t + 0.3 * r + rng.normal(scale=0.2, size=n)
    with pytest.raises(Exception, match="not the threshold rule"):
        require_success(
            antecedent.analyze(
                {"t": t, "y": y, "r": r},
                query=SharpRegressionDiscontinuity("y", "t", "r", 0.0, 1.5),
                execution=antecedent.Execution(seed=28),
            )
        )


def test_sharp_rd_se_kind_reaches_the_estimator():
    rng = np.random.default_rng(25)
    n = 1500
    r = rng.uniform(-2.0, 2.0, size=n)
    t = (r >= 0.0).astype(np.float64)
    y = 1.0 + 2.0 * t + 0.3 * r + rng.normal(scale=0.2, size=n)
    data = {"t": t, "y": y, "r": r}

    def fit(se):
        return require_success(
            antecedent.analyze(
                data,
                query=SharpRegressionDiscontinuity("y", "t", "r", 0.0, 1.5, se=se),
                execution=antecedent.Execution(seed=26),
            )
        ).estimate

    default, hc1, homoskedastic = fit(None), fit("hc1"), fit("homoskedastic")
    assert default.se_analytic == hc1.se_analytic
    assert homoskedastic.ate == hc1.ate
    assert homoskedastic.se_analytic != hc1.se_analytic
    with pytest.raises(Exception, match="se must be one of"):
        SharpRegressionDiscontinuity("y", "t", "r", 0.0, 1.5, se="cluster")


def test_sharp_rd_estimator_spelling_points_to_the_query():
    data = {"t": np.array([0.0, 1.0]), "y": np.array([0.0, 1.0]), "r": np.array([-1.0, 1.0])}
    with pytest.raises(CausalUnsupportedError, match="SharpRegressionDiscontinuity"):
        require_success(
            antecedent.analyze(
                data,
                graph=[("r", "t"), ("t", "y"), ("r", "y")],
                query=antecedent.AverageEffect("t", "y"),
                estimator="rd.sharp",
            )
        )


@pytest.mark.parametrize(("se", "key"), [(None, "se_hc1"), ("homoskedastic", "se_homoskedastic")])
def test_sharp_rd_analytic_se_matches_the_rust_reference_pin(se, key):
    """The Python facade reports the jump and SE the Rust conformance test pins.

    `estimate_rd_sharp_analytic_se_matches_reference` (crates/antecedent/tests/
    estimate_conformance.rs) holds the native estimator to the textbook values in
    assurance/verification/conformance/estimate/rd_sharp (reference.py) at relative tolerance 1e-9; the
    facade must not rescale, round or re-derive them on the way out.
    """
    block = load_json(
        REPO_ROOT / "assurance/verification/conformance/estimate/rd_sharp/expected.json"
    )["se_reference"]
    running = block["running"]
    cutoff = block["cutoff"]
    data = {
        "t": [float(value >= cutoff) for value in running],
        "y": block["outcome"],
        "r": running,
    }
    result = require_success(
        antecedent.analyze(
            data,
            query=SharpRegressionDiscontinuity("y", "t", "r", cutoff, block["bandwidth"], se=se),
            execution=antecedent.Execution(seed=3),
            inference=antecedent.Frequentist(bootstrap=0),
        )
    )
    expected = block["expected"]
    rel = block["relative_tolerance"]
    assert result.estimate.ate == pytest.approx(expected["jump"], rel=rel)
    assert result.estimate.se_analytic == pytest.approx(expected[key], rel=rel)
    assert result.estimate.se_bootstrap is None


def test_rd_bootstrap_preserves_the_seeded_stream_across_workers():
    rng = np.random.default_rng(42)
    x = rng.uniform(-1.0, 1.0, size=513)
    t = (x >= 0.0).astype(float)
    y = 1e6 + x + t * (2.0 - x) + rng.normal(size=len(x))
    query = SharpRegressionDiscontinuity("y", "t", "x", 0.0, 0.8, se="hc0")

    def fit(workers, bootstrap):
        return require_success(
            antecedent.analyze(
                {"x": x, "y": y, "t": t},
                query=query,
                execution=antecedent.Execution(seed=43, threads=workers),
                inference=antecedent.Frequentist(bootstrap=bootstrap),
            )
        ).estimate

    serial = fit(1, 200)
    parallel = fit(2, 200)
    assert serial.se_bootstrap is not None and serial.se_bootstrap > 0
    assert serial.se_bootstrap.hex() == parallel.se_bootstrap.hex()
    assert serial.ate.hex() == parallel.ate.hex()
    assert serial.se_analytic.hex() == parallel.se_analytic.hex()
