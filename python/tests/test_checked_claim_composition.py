"""Checked synthesis of completed average-effect studies into one conditional point claim.

Hand example. A continuous dose ``t`` with ``y = 3 t`` plus a zero-mean
perturbation: the dose-1 and dose-2 average effects are about 3 and 6. The contrast
``1 * ate(1) - 1 * ate(2)`` is about -3 and the aggregate ``0.25 * ate(1) + 0.75 * ate(2)``
about 5.25; each is exactly the declared linear combination of the parents' points.
"""

from __future__ import annotations

import math
from dataclasses import replace

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import (
    CausalCancelledError,
    CausalResourceError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.outcomes import require_success
from antecedent.program_claims import CheckedClaimLimits, ClaimParent, compose_study_claims

N = 300


def _data():
    t = (np.arange(N) - N / 2) / 50.0
    y = 3.0 * t + 0.1 * ((np.arange(N) % 5) - 2.0)
    return {"t": t, "y": y}


def _prepared(level):
    return ant.prepare(
        _data(),
        graph=[("t", "y")],
        query=ant.AverageEffect("t", "y", active_level=level),
        inference=ant.Frequentist(bootstrap=0),
        refute="none",
        execution=ant.Execution(seed=17, threads=1),
    )


def _completed(level):
    outcome = ant.estimate(_prepared(level))
    return outcome, require_success(outcome).ate


def _pair():
    (first, a), (second, b) = _completed(1.0), _completed(2.0)
    return first, second, a, b


@pytest.mark.parametrize(
    ("operation", "weights"), [("contrast", (1.0, -1.0)), ("aggregate", (0.25, 0.75))]
)
def test_a_composition_is_exactly_the_declared_linear_combination_of_its_parents(
    operation, weights
):
    first, second, a, b = _pair()
    assert a == pytest.approx(3.0, abs=0.01)
    assert b == pytest.approx(6.0, abs=0.01)
    parents = [ClaimParent(first, weights[0]), ClaimParent(second, weights[1])]
    derived = compose_study_claims(parents, operation=operation)
    assert derived.point == pytest.approx(weights[0] * a + weights[1] * b, abs=1e-12)
    assert len(set(derived.parents)) == 2 and derived.claim_id not in derived.parents
    # A derived claim is conditional and in-process: it stamps no identification of its own.
    assert derived.identification == "Unknown"
    assert "portable_export" in derived.unavailable_operations
    assert derived.provenance_valid
    assert all(len(h) == 64 for h in (derived.claim_id, derived.proof_identity))


def test_the_derived_claim_does_not_depend_on_the_order_of_the_parents():
    first, second, _, _ = _pair()
    parents = [ClaimParent(first, 0.25), ClaimParent(second, 0.75)]
    forward = compose_study_claims(parents, operation="aggregate")
    reverse = compose_study_claims(parents[::-1], operation="aggregate")
    assert (forward.proof_identity, forward.claim_id, forward.parents) == (
        reverse.proof_identity,
        reverse.claim_id,
        reverse.parents,
    )
    assert forward.point == reverse.point
    # The studies themselves are untouched by being composed.
    assert math.isfinite(require_success(first).ate)


def test_a_prepared_study_that_was_estimated_is_a_parent_as_its_outcome_is():
    first, second, _, _ = _pair()
    by_outcome = compose_study_claims(
        [ClaimParent(first, 1.0), ClaimParent(second, -1.0)], operation="contrast"
    )
    by_study = compose_study_claims(
        [ClaimParent(first.study, 1.0), ClaimParent(second.study, -1.0)], operation="contrast"
    )
    assert by_outcome.point == by_study.point


def test_outcome_study_mismatch_is_refused_and_reestimation_preserves_the_parent():
    first, second, _, _ = _pair()
    forged = replace(first, _study=second.study)
    with pytest.raises(CausalUnsupportedError, match="not the retained native result"):
        compose_study_claims(
            [ClaimParent(forged, 1.0), ClaimParent(second, -1.0)], operation="contrast"
        )
    pair = [ClaimParent(first, 1.0), ClaimParent(second, -1.0)]
    before = compose_study_claims(pair, operation="contrast")
    require_success(ant.estimate(first.study))
    after = compose_study_claims(pair, operation="contrast")
    assert after.claim_id == before.claim_id
    assert after.point == before.point


def _unrealized_coefficients():
    first, second, _, _ = _pair()
    # The arithmetic would compute 1*a + 1*b, but the declared output is a - b.
    return (
        [
            ClaimParent(first, 1.0, output_weight=1.0),
            ClaimParent(second, 1.0, output_weight=-1.0),
        ],
        "contrast",
        None,
    )


def _unrealized_aggregate_weights():
    first, second, _, _ = _pair()
    # The arithmetic is a - b but the declared output is the 0.25/0.75 aggregate.
    return (
        [
            ClaimParent(first, 1.0, output_weight=0.25),
            ClaimParent(second, -1.0, output_weight=0.75),
        ],
        "contrast",
        None,
    )


def _parent_without_a_completed_estimate():
    _, second, _, _ = _pair()
    return (
        [ClaimParent(_prepared(1.0), 1.0), ClaimParent(second, -1.0)],
        "contrast",
        "completed estimate",
    )


def _duplicate_parent():
    first, _, _, _ = _pair()
    return [ClaimParent(first, 0.5), ClaimParent(first, 0.5)], "aggregate", None


def _parent_that_is_not_an_average_effect_contrast():
    rng = np.random.default_rng(61)
    z = rng.normal(size=500)
    x = 0.5 * z + rng.normal(size=500)
    y = 1 + 2 * x + z + rng.normal(scale=0.3, size=500)
    derivative = ant.estimate(
        ant.prepare(
            {"x": x, "z": z, "y": y},
            graph=[("z", "x"), ("z", "y"), ("x", "y")],
            query=ant.PointDerivative("x", "y", at=0),
            estimator_config={"bandwidth": 0.6},
            inference=ant.Frequentist(bootstrap=0),
            refute="none",
            execution=ant.Execution(seed=61, threads=1),
        )
    )
    first, _ = _completed(1.0)
    return (
        [ClaimParent(first, 1.0), ClaimParent(derivative, -1.0)],
        "contrast",
        "scalar scientific target",
    )


@pytest.mark.parametrize(
    "build",
    [
        _unrealized_coefficients,
        _unrealized_aggregate_weights,
        _parent_without_a_completed_estimate,
        _duplicate_parent,
        _parent_that_is_not_an_average_effect_contrast,
    ],
    ids=[
        "coefficients-not-realized",
        "aggregate-weights-not-realized",
        "no-completed-estimate",
        "duplicate-parent",
        "not-an-average-effect-contrast",
    ],
)
def test_composition_refuses_parents_and_weights_it_cannot_realize(build):
    parents, operation, match = build()
    with pytest.raises(CausalValueError, match=match):
        compose_study_claims(parents, operation=operation)


def test_declarations_are_typed_before_any_native_work():
    first, second, _, _ = _pair()
    pair = [ClaimParent(first, 1.0), ClaimParent(second, -1.0)]
    with pytest.raises(CausalValueError, match="operation"):
        compose_study_claims(pair, operation="compare")  # type: ignore[arg-type]
    with pytest.raises(CausalTypeError):
        compose_study_claims([], operation="contrast")
    with pytest.raises(CausalTypeError):
        compose_study_claims([first, second], operation="contrast")  # type: ignore[list-item]
    with pytest.raises(CausalTypeError):
        compose_study_claims(pair, operation="contrast", limits=object())  # type: ignore[arg-type]
    with pytest.raises(CausalTypeError):
        compose_study_claims(pair, operation="contrast", execution=object())  # type: ignore
    with pytest.raises(CausalTypeError):
        ClaimParent(first, True)
    with pytest.raises(CausalValueError):
        ClaimParent(first, math.nan)
    with pytest.raises(CausalValueError):
        ClaimParent(first, 1.0, output_weight=math.inf)
    with pytest.raises(CausalValueError):
        CheckedClaimLimits(max_terms=-1)
    with pytest.raises(CausalTypeError, match="completed prepared study"):
        compose_study_claims(
            [ClaimParent(object(), 1.0), ClaimParent(second, -1.0)], operation="contrast"
        )


def test_the_composition_runs_under_the_callers_budget_and_cancellation():
    first, second, _, _ = _pair()
    pair = [ClaimParent(first, 1.0), ClaimParent(second, -1.0)]
    tight = ant.Execution(limits=ant.ResourceLimits(memory_bytes=1))
    with pytest.raises(CausalResourceError):
        compose_study_claims(pair, operation="contrast", execution=tight)
    token = ant.state.CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        compose_study_claims(pair, operation="contrast", execution=ant.Execution(cancel=token))


def test_compositions_share_execution_memory_without_reserving_the_whole_pool():
    first, second, _, _ = _pair()
    pair = [ClaimParent(first, 1.0), ClaimParent(second, -1.0)]
    execution = ant.Execution(limits=ant.ResourceLimits(memory_bytes=256_000_000))
    retained = compose_study_claims(pair, operation="contrast", execution=execution)
    another = compose_study_claims(pair, operation="contrast", execution=execution)
    assert retained.point == another.point
