"""Conformal intervals through the Python facade, with hand-derived values.

Every expected value is derived by hand in the comment above it.
"""

from __future__ import annotations

import math

import pytest
from antecedent import Execution, ResourceLimits
from antecedent import _reason_details as reason_details
from antecedent import conformal_interval as ci
from antecedent import predictive_assessment as pa
from antecedent.artifacts import artifact_identity
from antecedent.conformal_interval import ConformalIntervalRefusal
from antecedent.errors import CausalError, CausalValueError

from _refusal import assert_registered_refusal

TARGET = pa.Target("outcome", "cohort", "units")
NOT_FITTED = pa.FitDeclaration.not_fitted()

# With every calibration law N(0, 1) the absolute residuals are exactly 1, ..., 9.
SPLIT_OUTCOMES = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]


def predictor(name, laws, fit=NOT_FITTED, target=TARGET) -> pa.Predictor:
    return pa.Predictor(name, laws, target, fit=fit)


def observed(rows, outcomes) -> pa.Observations:
    return pa.Observations(TARGET, pa.keys("calibration", rows), "real", outcomes)


def split(model="m", fit=NOT_FITTED, **changes):
    fields = {
        "calibration": predictor(model, [pa.Gaussian(0.0, 1.0)] * 9, fit),
        "observations": observed(range(9), SPLIT_OUTCOMES),
        "test": predictor(model, [pa.Gaussian(10.0, 1.0)], fit),
        "method": ci.Split(),
        "alpha": 0.2,
    }
    fields.update(changes)
    return ci.conformal_interval(
        fields.pop("calibration"), fields.pop("observations"), fields.pop("test"), **fields
    )


def standard(n, outcomes, method, alpha):
    laws = [pa.Gaussian(0.0, 1.0)] * n
    return ci.conformal_interval(
        predictor("m", laws),
        observed(range(n), outcomes),
        predictor("m", [pa.Gaussian(0.0, 1.0)]),
        method=method,
        alpha=alpha,
    )


def refused(call) -> ConformalIntervalRefusal:
    with pytest.raises(ConformalIntervalRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def test_split_conformal_on_nine_residuals_takes_the_eighth_smallest():
    # alpha = 0.2, n = 9: k = ceil((9 + 1) * 0.8) = 8, so the half-width is the 8th smallest
    # residual, 8. The test law is N(10, 1) with mean 10: the interval is [2, 18].
    result = split()
    assert result.variant == "split"
    assert (result.rank, result.calibration_count) == (8, 9)
    assert result.width == pytest.approx(8.0, abs=1e-12)
    (interval,) = result.intervals
    assert interval.shape == "finite" and not interval.crossed
    assert interval.lower == pytest.approx(2.0, abs=1e-12)
    assert interval.upper == pytest.approx(18.0, abs=1e-12)
    assert interval.contains(10.0) and not interval.contains(19.0)
    # The premise is stated on the interval, with its marginal coverage bound 1 - alpha = 0.8.
    assert result.premise == "exchangeable_fixed_predictor"
    assert "exchangeable" in result.assumption
    assert "conditional coverage is not claimed" in result.assumption
    assert result.coverage_lower_bound == pytest.approx(0.8, abs=1e-12)
    assert result.level == pytest.approx(0.8, abs=1e-12)
    # The interval applies to the identity of the laws it was calibrated on, and with no coverage
    # record at its coordinate it is not measured.
    assert len(result.law_identity) == 64
    assert result.standing == "not_measured"
    assert result.standing_record_id is None and result.assessment is None
    assert result.coordinate == "conformal_interval|split|exchangeable_fixed_predictor"
    assert result.construction == "conformal_interval.split"


def test_the_law_identity_is_the_calibration_laws_and_not_the_test_values():
    first, again = split(), split()
    assert first.identity == again.identity
    moved = ci.conformal_interval(
        predictor("m", [pa.Gaussian(0.0, 1.0)] * 9),
        observed(range(9), SPLIT_OUTCOMES),
        predictor("m", [pa.Gaussian(20.0, 1.0)]),
        method=ci.Split(),
        alpha=0.2,
    )
    assert moved.law_identity == first.law_identity
    assert moved.intervals[0].lower == pytest.approx(12.0, abs=1e-12)
    assert split(model="another").law_identity != first.law_identity


def test_calibration_observations_that_overlap_the_fit_are_refused():
    # The model was fitted on the nine calibration rows themselves.
    overlapping = pa.FitDeclaration.fitted_on(pa.keys("calibration", range(9)))
    error = refused(lambda: split(fit=overlapping))
    assert error.reason_code == "evidence_double_counted"
    assert error.detail == reason_details.conformal_interval.CALIBRATION_OVERLAPS_FIT

    # A fit on other rows is held out; the same call is accepted.
    held_out = pa.FitDeclaration.fitted_on(pa.keys("train", range(50)))
    assert split(fit=held_out).rank == 8

    # A fit the ledger cannot decide is not read as held out.
    undecided = pa.FitDeclaration.undeclared("provider model")
    error = refused(lambda: split(fit=undecided))
    assert error.reason_code == "evidence_overlap_unknown"
    assert error.detail == reason_details.conformal_interval.OVERLAP_UNDECIDED


def test_conformalized_quantiles_need_a_declared_quantile():
    method = ci.ConformalizedQuantile(0.25, 0.75, 1e-9)
    # A law that declares only draws declares no quantile and no mean.
    draws = pa.EmpiricalSample([0.0, 1.0, 2.0])
    quantile = ci.conformal_interval
    error = refused(
        lambda: quantile(
            predictor("m", [draws] * 9),
            observed(range(9), SPLIT_OUTCOMES),
            predictor("m", [draws]),
            method=method,
            alpha=0.2,
        )
    )
    assert error.reason_code == "external_capability_missing"
    assert error.detail == reason_details.conformal_interval.OPERATION_NOT_DECLARED

    # A Gaussian law declares its quantile. With q = z_{0.75} = 0.6744897501960817 and outcomes
    # y_i = q + i the scores max(-q - y_i, y_i - q) are exactly i = 1..9; k = 8 gives the
    # correction 8 and the interval for N(0, 1) is [-q - 8, q + 8].
    q = 0.6744897501960817
    result = standard(9, [q + i for i in range(1, 10)], method, 0.2)
    assert result.variant == "conformalized_quantile" and result.rank == 8
    assert result.width == pytest.approx(8.0, abs=1e-6)
    (interval,) = result.intervals
    assert interval.lower == pytest.approx(-q - 8.0, abs=1e-6)
    assert interval.upper == pytest.approx(q + 8.0, abs=1e-6)
    assert not interval.crossed


def test_a_law_that_retains_only_draws_is_read_through_them_as_an_empirical_predictor():
    # Draws 0, 1, 2 have mean 1; the scores |y - 1| of SPLIT_OUTCOMES are 0, 3, 2, 5, 4, 7, 6, 9,
    # 8, whose 8th smallest is 8 (alpha = 0.2, n = 9: k = ceil(10 * 0.8) = 8): [1 - 8, 1 + 8].
    draws = pa.EmpiricalSample([0.0, 1.0, 2.0])
    result = split(calibration=predictor("m", [draws] * 9), test=predictor("m", [draws]))
    assert result.predictor == "empirical_draws"
    assert result.intervals[0].lower == pytest.approx(-7.0, abs=1e-12)
    assert result.intervals[0].upper == pytest.approx(9.0, abs=1e-12)
    assert split().predictor == "declared_operation"


def test_adaptive_inference_over_a_short_sequence_moves_the_level_by_hand():
    # alpha = 0.5, gamma = 0.2, every prediction 0, outcomes 1, 3, 0:
    #   step 1: empty window, whole line, covered; level 0.5 + 0.2 * (0.5 - 0) = 0.6
    #   step 2: window {1}, rank ceil(2 * 0.4) = 1, half-width 1; |3| misses;
    #           level 0.6 + 0.2 * (0.5 - 1) = 0.5
    #   step 3: window {1, 3}, rank ceil(3 * 0.5) = 2, half-width 3; |0| is covered;
    #           level 0.5 + 0.2 * (0.5 - 0) = 0.6
    # The test interval uses the window {0, 1, 3} at level 0.6: rank ceil(4 * 0.4) = 2, so the
    # half-width is 1 and the interval for the mean 0 of N(0, 1) is [-1, 1].
    result = standard(3, [1.0, 3.0, 0.0], ci.Adaptive(gamma=0.2, window=10), 0.5)
    summary = result.adaptive
    assert (summary.steps, summary.misses) == (3, 1)
    assert summary.final_alpha == pytest.approx(0.6, abs=1e-12)
    assert summary.miss_frequency == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert result.rank == 2
    (interval,) = result.intervals
    assert interval.lower == pytest.approx(-1.0, abs=1e-12)
    assert interval.upper == pytest.approx(1.0, abs=1e-12)
    assert result.premise == "bounded_step_long_run_frequency"
    assert "long-run" in result.assumption
    assert result.coverage_lower_bound is None


def test_a_rolling_window_weights_the_latest_rows_and_states_the_weighted_premise():
    # Residuals 1..5 in time order, window 3: weights (0, 0, 1, 1, 1), total 3, alpha 0.4.
    # Target mass 0.6 * (3 + 1) = 2.4. Ordered by score the cumulative weights are 0, 0, 1, 2, 3:
    # the first to reach 2.4 is the score 5, so the half-width is 5. No distances were declared,
    # so the coverage gap is not computed.
    result = standard(5, [1.0, -2.0, 3.0, -4.0, 5.0], ci.Rolling(window=3), 0.4)
    assert result.width == pytest.approx(5.0, abs=1e-12)
    assert result.premise == "declared_weights"
    assert result.effective_rows == 3
    assert result.coverage_gap is None
    with_distances = standard(
        5, [1.0, -2.0, 3.0, -4.0, 5.0], ci.Rolling(window=3, distances=[0.0] * 5), 0.4
    )
    assert with_distances.premise == "declared_weights_and_distances"
    assert with_distances.coverage_gap is not None


def test_declared_weights_are_a_weighted_interval():
    # Weights (1, 1, 1, 1, 1) over residuals 1..5 at alpha 0.4: mass 0.6 * 6 = 3.6, cumulative
    # weights 1..5, so the score 4 is the first to reach it.
    result = standard(
        5, [1.0, -2.0, 3.0, -4.0, 5.0], ci.Weighted(weights=[1.0] * 5), 0.4
    )
    assert result.variant == "weighted"
    assert result.width == pytest.approx(4.0, abs=1e-12)


def test_a_calibration_too_small_for_the_level_is_the_whole_line():
    # n = 1, alpha = 0.2: k = ceil(2 * 0.8) = 2 > 1, so no finite interval is supported.
    result = standard(1, [1.0], ci.Split(), 0.2)
    (interval,) = result.intervals
    assert interval.shape == "whole_line"
    assert interval.lower == -math.inf and interval.upper == math.inf
    assert result.width is None


def test_a_predictor_chain_that_differs_needs_the_common_predictor_assumption():
    other = predictor("other_model", [pa.Gaussian(10.0, 1.0)])
    error = refused(lambda: split(test=other))
    assert error.reason_code == "bridge_assumption_missing"
    assert error.detail == reason_details.conformal_interval.ASSUMPTION_REQUIRED
    declared = split(test=other, assumptions=["conformal_common_predictor"])
    assert "conformal_common_predictor" in [kind for kind, _ in declared.obligations]
    assert declared.intervals[0].lower == pytest.approx(2.0, abs=1e-12)


def test_a_population_that_differs_needs_exchangeability_and_units_are_never_bridged():
    # The test law is declared for another population: the scores are assumed exchangeable.
    population = pa.Target("outcome", "another_cohort", "units")
    other = predictor("m", [pa.Gaussian(10.0, 1.0)], target=population)
    error = refused(lambda: split(test=other))
    assert error.detail == reason_details.conformal_interval.ASSUMPTION_REQUIRED
    declared = split(test=other, assumptions=["conformal_score_exchangeability"])
    kinds = [kind for kind, _ in declared.obligations]
    assert "conformal_score_exchangeability" in kinds and "conformal_exchangeability" in kinds
    assert declared.reading == "observational"
    units = predictor("m", [pa.Gaussian(10.0, 1.0)], target=pa.Target("outcome", "cohort", "metres"))
    error = refused(lambda: split(test=units, assumptions=["conformal_score_exchangeability"]))
    assert error.reason_code == "quantity_semantics_mismatch"
    assert error.detail == reason_details.conformal_interval.LAW_IDENTITY_MISMATCH


def test_each_variant_is_its_own_unit_with_its_own_measurement():
    assert split().unit == "propagation_chain.conformal_split_interval"
    weighted = standard(5, [1.0, -2.0, 3.0, -4.0, 5.0], ci.Weighted(weights=[1.0] * 5), 0.4)
    assert weighted.unit == "propagation_chain.conformal_weighted_interval"
    assert split().measurement is not None


def test_a_malformed_request_is_refused():
    with pytest.raises(CausalValueError):
        split(calibration=predictor("m", [pa.Gaussian(0.0, 1.0)] * 8))
    with pytest.raises(CausalError):
        split(alpha=1.5)
    error = refused(lambda: split(alpha=1.5))
    assert error.reason_code == "invalid_argument"
    assert error.detail == reason_details.conformal_interval.INVALID_REQUEST


# --------------------------------------------------------------------------- assessment scope


def assessment(model="m") -> pa.PredictiveAssessment:
    laws = [pa.Gaussian(0.0, 1.0)] * 4
    observations = pa.Observations(
        TARGET, pa.keys("assessed", range(4)), "real", [0.0, 0.25, 0.5, 0.75]
    )
    return pa.assess(
        observations,
        [predictor(model, laws)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )


def test_an_assessment_is_attested_for_its_own_law_and_leaves_the_standing_alone():
    scored = assessment()
    own = split(assessment=scored, assessment_predictor="m")
    attested = own.assessment
    assert attested.predictor == "m" and attested.scores == ("crps",)
    assert attested.assessment_digest and attested.record_digest == scored.scope().digest
    assert own.standing == "not_measured"
    # The same interval without the assessment is the same interval.
    assert own.identity == split().identity
    assert own.intervals == split().intervals


def test_an_assessment_is_rejected_for_another_law_population_or_horizon():
    scored = assessment()
    error = refused(lambda: split(model="other_model", assessment=scored, assessment_predictor="m"))
    assert error.reason_code == "quantity_semantics_mismatch"
    assert error.detail == reason_details.predictive_assessment.SCOPE_LAW_MISMATCH
    error = refused(
        lambda: split(
            target=pa.Target("outcome", "sub-cohort", "units"),
            assessment=scored,
            assessment_predictor="m",
        )
    )
    assert error.detail == reason_details.predictive_assessment.SCOPE_POPULATION_MISMATCH
    error = refused(
        lambda: split(
            target=pa.Target("outcome", "cohort", "units", horizon_steps=2),
            assessment=scored,
            assessment_predictor="m",
        )
    )
    assert error.detail == reason_details.predictive_assessment.SCOPE_HORIZON_MISMATCH
    with pytest.raises(CausalValueError):
        split(assessment=scored)


def test_the_scope_of_an_assessment_names_its_laws_target_and_scores():
    scored = assessment()
    scope = scored.scope()
    assert scope.bound and len(scope.digest) == 64
    entry = scope.predictor("m")
    assert entry.target == TARGET and entry.scores == ("crps",)
    assert entry.dependence == "iid" and len(entry.law_identity) == 64
    # The law the interval is calibrated on is the law assessed, so the attestation agrees.
    interval = split()
    assert entry.law_identity == interval.law_identity
    again = scored.attest("m", interval.law_identity, TARGET, score="crps")
    assert again == entry
    wrong_score = refused_assessment(
        lambda: scored.attest("m", interval.law_identity, TARGET, score="brier")
    )
    assert wrong_score.detail == reason_details.predictive_assessment.SCOPE_SCORE_MISMATCH
    other_quantity = refused_assessment(
        lambda: scored.attest(
            "m", interval.law_identity, pa.Target("other", "cohort", "units")
        )
    )
    assert other_quantity.detail == reason_details.predictive_assessment.SCOPE_QUANTITY_MISMATCH


def refused_assessment(call) -> pa.PredictiveAssessmentRefusal:
    with pytest.raises(pa.PredictiveAssessmentRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def test_a_consumed_assessment_keeps_its_scope_and_binds_only_to_the_retained_digest():
    scored = assessment()
    consumed = pa.consume_predictive_assessment_artifact(bytes(scored.export()), scored.identity)
    # The artifact stores its scope under the seal: the consumed assessment names the same
    # scope and attests for exactly that use.
    assert consumed.scope().bound
    assert consumed.scope().digest == scored.scope().digest
    assert split(assessment=consumed, assessment_predictor="m").assessment is not None

    # Only the digest the producer retained binds; another digest does not.
    wrong = refused_assessment(lambda: consumed.bind_scope("not-a-scope-digest"))
    assert wrong.detail == reason_details.predictive_assessment.SCOPE_LAW_MISMATCH
    bound = consumed.bind_scope(scored.scope().digest)
    assert bound.scope().bound
    assert split(assessment=bound, assessment_predictor="m").assessment is not None


# --------------------------------------------------------------------------- artifact


def test_the_artifact_round_trips_replays_and_binds_its_identity():
    prepared = split()
    data = bytes(prepared.export())
    consumed = ci.consume_conformal_interval_artifact(data, prepared.identity)
    assert consumed.intervals == prepared.intervals
    assert consumed.law_identity == prepared.law_identity
    assert consumed.premise == prepared.premise and consumed.standing == prepared.standing
    assert consumed.identity == prepared.identity

    bound = ci.consume_conformal_interval_artifact(
        data, prepared.identity, retained_identity=artifact_identity(data)
    )
    assert bound.acceptance.identity_bound

    # An interval for other observations has another identity.
    outcomes = list(SPLIT_OUTCOMES)
    outcomes[0] = 2.0
    other = split(observations=observed(range(9), outcomes))
    assert other.identity != prepared.identity
    error = refused(lambda: ci.consume_conformal_interval_artifact(bytes(other.export()), prepared.identity))
    assert error.detail.startswith("conformal_interval.")

    # Altered bytes are refused.
    altered = bytearray(data)
    altered[len(altered) // 2] ^= 0xFF
    error = refused(lambda: ci.consume_conformal_interval_artifact(bytes(altered)))
    assert error.detail == reason_details.conformal_interval.INVALID_ARTIFACT
    # A byte ceiling below the artifact refuses before decoding.
    tight = Execution(limits=ResourceLimits(memory_bytes=16))
    with pytest.raises(CausalError) as caught:
        ci.consume_conformal_interval_artifact(data, execution=tight)
    assert caught.value.reason_code == "execution_resource_limit"
