"""End-to-end contracts for point evaluation of longitudinal regimes."""

import antecedent
import numpy as np
import pytest
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.outcomes import require_success
from antecedent.regimes import LongitudinalRegime, evaluate_regime_value


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_known_truth_static_regime_value_uses_complete_treatment_histories():
    # Under sequential randomization with p=.5 at each of two times, the
    # treatment path (0, 0) has probability .25. Its sole observed outcome is 2.
    result = evaluate_regime_value(
        outcomes=[2.0, 0.0, 0.0, 0.0],
        treatment_history=[[0, 0], [0, 1], [1, 0], [1, 1]],
        regime=[False, False],
        treatment_probabilities=np.full((4, 2), 0.5),
    )
    assert result.value == pytest.approx(2.0)
    assert result.effective_sample_size == pytest.approx(1.0)
    assert result.matched_observed_fraction == pytest.approx(0.25)
    assert result.maximum_weight == pytest.approx(4.0)
    assert result.uncertainty == "not_estimated"
    assert result.direct_evidence is not None
    if result.direct_evidence.support_status == "supported":
        assert result.support_status == "supported"
    else:
        assert result.support_status == "caller_supplied_sequential_probabilities"
    assert "sequential exchangeability" in result.assumptions[1]
    assert "sequential positivity" in result.assumptions[2]


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_dynamic_regime_sees_only_observed_past_treatment_and_covariates():
    seen = []

    def regime(time, past_treatments, covariates):
        seen.append((time, past_treatments, covariates))
        return covariates[-1][0] > 0.0

    result = evaluate_regime_value(
        outcomes=[1.0],
        treatment_history=[[1, 0]],
        regime=regime,
        covariate_history=[[[1.0], [-1.0]]],
        treatment_probabilities=[[0.5, 0.5]],
    )
    assert [entry[0] for entry in seen] == [0, 1]
    assert seen[0][1] == ()
    assert seen[1][1] == (True,)
    assert seen[1][2] == ((1.0,), (-1.0,))
    assert result.value == pytest.approx(4.0)


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_censoring_weights_apply_only_to_observed_matching_regime_trajectories():
    result = evaluate_regime_value(
        outcomes=[3.0, 100.0],
        treatment_history=[[0], [1]],
        regime=[False],
        treatment_probabilities=[[0.5], [0.5]],
        outcome_observed=[True, False],
        censoring_survival=[[0.5], [0.5]],
    )
    assert result.value == pytest.approx(6.0)
    assert result.matched_observed_fraction == pytest.approx(0.5)
    assert result.maximum_weight == pytest.approx(4.0)


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_rejects_sequential_positivity_violation():
    with pytest.raises(ValueError, match="treatment positivity"):
        evaluate_regime_value(
            outcomes=[1.0],
            treatment_history=[[0]],
            regime=[False],
            treatment_probabilities=[[0.001]],
        )


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_rejects_invalid_censoring_probability_and_dynamic_regime_output():
    with pytest.raises(ValueError, match="censoring positivity"):
        evaluate_regime_value(
            outcomes=[1.0],
            treatment_history=[[0]],
            regime=[False],
            treatment_probabilities=[[0.5]],
            censoring_survival=[[0.0]],
        )
    with pytest.raises(ValueError, match="must return a bool"):
        evaluate_regime_value(
            outcomes=[1.0],
            treatment_history=[[0]],
            regime=lambda *_: 1,
            covariate_history=[[[0.0]]],
            treatment_probabilities=[[0.5]],
        )


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_refuses_regime_without_any_observed_matching_trajectory():
    with pytest.raises(ValueError, match="no observed trajectories"):
        evaluate_regime_value(
            outcomes=[1.0],
            treatment_history=[[1]],
            regime=[False],
            treatment_probabilities=[[0.5]],
        )


def test_stabilized_msm_recovers_known_additive_period_effects_and_clustered_se():
    histories = np.repeat(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), 4, axis=0)
    residuals = np.tile([-1.0, 0.0, 0.0, 1.0], 4)
    y = 10.0 + 2.0 * histories[:, 0] + 3.0 * histories[:, 1] + residuals
    query = LongitudinalRegime.marginal_structural_model(
        outcome="y",
        treatment_history=histories,
        treatment_probabilities=np.full((16, 2), 0.5),
        stabilizing_numerator_probabilities=[0.5, 0.5],
        subject_ids=[f"s{i}" for i in range(16)],
        fold_ids=[i % 4 for i in range(16)],
    )
    result = require_success(antecedent.analyze({"y": y}, query=query)).longitudinal_regime
    assert result.value == pytest.approx(10.0)
    assert result.period_effects == pytest.approx((2.0, 3.0))
    assert len(result.standard_errors) == 2
    assert all(value > 0.0 and np.isfinite(value) for value in result.standard_errors)
    assert result.effective_sample_size == pytest.approx(16.0)
    assert result.maximum_weight == pytest.approx(1.0)
    assert result.observed_subjects == 16
    assert result.method == "marginal_structural_model"
    assert result.uncertainty == "pointwise_subject_clustered_cr1_no_interval"
    assert result.support_status == "unsupported_point_utility"


def test_msm_direct_accepts_strided_numpy_inputs():
    histories = np.repeat(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), 4, axis=0)
    y = 10.0 + 2.0 * histories[:, 0] + 3.0 * histories[:, 1]
    padded_y = np.column_stack((y, y))
    padded_p = np.stack(
        (np.full_like(histories, 0.5, dtype=float), np.full_like(histories, 0.5, dtype=float)),
        axis=2,
    )
    query = LongitudinalRegime.marginal_structural_model(
        outcome="y",
        treatment_history=histories,
        treatment_probabilities=padded_p[:, :, 0],
        stabilizing_numerator_probabilities=np.array([0.5, 9.0, 0.5])[::2],
        outcome_observed=np.ones(32, dtype=bool)[::2],
        censoring_probabilities=padded_p[:, :, 0] * 0.0 + 1.0,
        subject_ids=[f"s{i}" for i in range(16)],
    )
    result = require_success(
        antecedent.analyze({"y": padded_y[:, 0]}, query=query)
    ).longitudinal_regime
    assert result.period_effects == pytest.approx((2.0, 3.0))


def test_msm_refuses_bad_weights_rank_deficiency_and_duplicate_subjects():
    y = np.arange(8.0)
    histories = np.column_stack((np.arange(8) % 2, np.arange(8) % 2))
    probabilities = np.full((8, 2), 0.5)

    def msm_query(treatment_probabilities, *, treatment_history=histories, subject_ids=None):
        return LongitudinalRegime.marginal_structural_model(
            outcome="y",
            treatment_history=treatment_history,
            treatment_probabilities=treatment_probabilities,
            stabilizing_numerator_probabilities=[0.5, 0.5],
            subject_ids=subject_ids or [f"s{i}" for i in range(8)],
        )

    with pytest.raises(CausalValueError, match="positivity fails"):
        require_success(antecedent.analyze({"y": y}, query=msm_query(np.full((8, 2), 0.001))))
    with pytest.raises(CausalUnsupportedError, match="rank-deficient"):
        require_success(antecedent.analyze({"y": y}, query=msm_query(probabilities)))
    with pytest.raises(CausalValueError, match="distinct"):
        require_success(
            antecedent.analyze(
                {"y": y},
                query=msm_query(
                    probabilities,
                    treatment_history=np.column_stack((np.arange(8) % 2, (np.arange(8) // 2) % 2)),
                    subject_ids=["duplicate"] * 8,
                ),
            )
        )


@pytest.mark.parametrize("n", [63, 64, 1000])
def test_sequential_dr_snapshots_strided_and_repeated_rows_bitwise(n):
    q = np.zeros((n, 4))[:, ::-2]
    q[-1, 0] = -0.0
    q[n // 2, 1] = np.nextafter(0.0, 1.0)
    expected = q.tobytes()
    policy = np.array([True, False])
    probabilities = np.full((n, 2), 0.5)
    folds = [i % 2 for i in range(n)]
    query = LongitudinalRegime(
        outcome="y",
        method="sequential_dr",
        treatment_history=np.tile(policy, (n, 1)),
        actions=policy,
        treatment_probabilities=probabilities,
        subject_ids=[f"s{i}" for i in range(n)],
        fold_ids=folds,
        prediction_fold_ids=folds,
        excluded_fold_predictions=True,
        observation_history=np.ones((n, 2), dtype=bool),
        q_predictions=q,
    )
    q.fill(1.0)
    policy.fill(False)
    probabilities.fill(0.1)
    assert np.asarray(query.q_predictions).tobytes() == expected
    assert query.actions == ((True, False),) * n
    assert query.treatment_probabilities == ((0.5, 0.5),) * n


def test_sequential_dr_packed_and_replayed_declarations_seal_identical_records():
    import json
    import pickle

    from antecedent.results._slots import ReasoningSlots, json_value

    n = 67
    folds = [i % 3 for i in range(n)]
    # Strided, noncanonical true bytes must still represent logical True.
    history = np.arange(n * 4, dtype=np.uint8).reshape(n, 4)[:, ::-2].view(bool)
    q = np.arange(n * 4, dtype=float).reshape(n, 4)[:, ::-2] / 7
    q[0] = [-0.0, np.nextafter(0.0, 1.0)]
    query = LongitudinalRegime(
        outcome="y",
        method="sequential_dr",
        treatment_history=history,
        actions=[True, False],
        treatment_probabilities=np.full((n, 2), 0.75),
        subject_ids=[f"subject-λ-{i}" for i in range(n)],
        fold_ids=folds,
        prediction_fold_ids=folds,
        excluded_fold_predictions=True,
        observation_history=np.ones_like(history),
        q_predictions=q,
    )
    q.fill(1.0)
    history.fill(False)
    # A pickle carries only the public tuples, without the live buffer registry.
    replay = pickle.loads(pickle.dumps(query))
    data = {"y": [float(i % 7) for i in range(n)]}
    packed, scalar = (
        require_success(antecedent.analyze(data, query=declaration))
        for declaration in (query, replay)
    )
    assert bytes(packed.export()) == bytes(scalar.export())
    assert packed._execution.execution_record_json() == scalar._execution.execution_record_json()
    record = packed._execution.execution_record(slots_only=True)
    expected = ReasoningSlots.from_result_section(record["contract"], record["evidence"])
    assert json.dumps(json_value(packed.reasoning)) == json.dumps(json_value(expected))
    sealed = packed.reasoning.contract["target"]["query"]["longitudinal_regime"]
    assert isinstance(sealed["q_predictions"], tuple)
    assert np.signbit(sealed["q_predictions"][0])
    assert sealed["q_predictions"][1] == np.nextafter(0.0, 1.0)
    assert all(type(flag) is bool for flag in sealed["treatment_history"])
