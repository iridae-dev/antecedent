from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import policy
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.outcomes import require_success
from antecedent.results._execution import answer_from_artifact


def _call(**overrides):
    n = 8
    args = {
        "evaluation_data": {"y": 5.0 + 2.0 * np.array([True, False] * 4, dtype=float)},
        "outcome": "y",
        "assignment": [True, False] * 4,
        "propensity": 0.5,
        "mu0": [5.0] * n,
        "mu1": [7.0] * n,
        "policy": policy.BinaryPolicy([True] * n, costs=0.25),
        "reference": policy.BinaryPolicy([False] * n),
        "evaluation_subject_ids": [f"eval-{i}" for i in range(n)],
        "training_subject_ids": [f"train-{i}" for i in range(5)],
    }
    args.update(overrides)
    return policy.evaluate_policy_doubly_robust(**args)


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_doubly_robust_policy_value_recovers_known_truth_and_score_se():
    result = _call()
    assert result.policy_value == pytest.approx(6.75)
    assert result.reference_value == pytest.approx(5.0)
    assert result.incremental_value == pytest.approx(1.75)
    assert result.relative_value_gap == pytest.approx(-1.75)
    assert result.treatment_rate == pytest.approx(1.0)
    assert result.total_treatment_cost == pytest.approx(2.0)
    assert result.policy_value_standard_error == pytest.approx(0.0)
    assert result.reference_value_standard_error == pytest.approx(0.0)
    assert result.incremental_value_standard_error == pytest.approx(0.0)
    assert result.prediction_ownership == "held_out_disjoint_subject_ids"
    assert result.propensity_min == result.propensity_max == pytest.approx(0.5)
    assert result.uncertainty == "row_score_standard_error_independent_subjects"
    assert result.direct_evidence is not None
    if result.direct_evidence.support_status == "supported":
        assert result.support_status == "supported"
    else:
        assert result.support_status == "unsupported_point_utility"


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_native_doubly_robust_policy_accepts_strided_propensities():
    from antecedent import _native

    # Positive and negative strides must keep the logical row order. The
    # nonconstant vector and imperfect nuisance predictions make a row-order
    # mistake visible in the scores rather than only in propensity extrema.
    storage = np.array(
        [0.2, 9.0, 0.3, 9.0, 0.4, 9.0, 0.5, 9.0, 0.6, 9.0, 0.7, 9.0, 0.8, 9.0, 0.9, 9.0]
    )
    outcome = np.array([6.0, 3.0, 8.0, 2.0, 4.0, 9.0, 7.0, 5.0])
    assignment = [True, False] * 4
    actions = [True, True, False, False] * 2
    mu0 = np.arange(8, dtype=float) * 0.1
    mu1 = mu0 + 1.0
    for propensity in (storage[::2], storage[::2][::-1]):
        assert not propensity.flags.c_contiguous
        actual = _native.evaluate_binary_policy_doubly_robust(
            outcome,
            assignment,
            actions,
            propensity,
            mu0,
            mu1,
        )
        expected = _native.evaluate_binary_policy_doubly_robust(
            outcome,
            assignment,
            actions,
            propensity.copy(),
            mu0,
            mu1,
        )
        assert actual == pytest.approx(expected)


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_strided_propensity_preserves_public_values_and_invalid_input_checks():
    base = np.array(
        [0.2, 99.0, 0.3, 99.0, 0.4, 99.0, 0.5, 99.0, 0.6, 99.0, 0.7, 99.0, 0.8, 99.0, 0.9, 99.0]
    )
    view = base[::2][::-1]
    assert _call(propensity=view) == _call(propensity=view.copy())

    from antecedent import _native

    outcome = np.arange(8, dtype=float)
    assignment = [True, False] * 4
    actions = [True] * 8
    mu = np.zeros(8)
    for invalid in (np.array([0.5, 0.0] * 8)[1::2], np.array([0.5, np.nan] * 8)[1::2]):
        with pytest.raises(ValueError, match="propensities"):
            _native.evaluate_binary_policy_doubly_robust(
                outcome, assignment, actions, invalid, mu, mu
            )
    with pytest.raises(ValueError, match="propensity must be scalar or one value per row"):
        _native.evaluate_binary_policy_doubly_robust(
            outcome, assignment, actions, base[::4], mu, mu
        )
    with pytest.raises((TypeError, ValueError)):
        _native.evaluate_binary_policy_doubly_robust(
            outcome, assignment, actions, base.reshape(4, 4), mu, mu
        )


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_doubly_robust_policy_supports_caller_declared_cross_fitting():
    result = _call(
        training_subject_ids=None,
        fold_ids=[i % 2 for i in range(8)],
        prediction_excluded_fold_ids=[i % 2 for i in range(8)],
    )
    assert result.prediction_ownership == "caller_declared_cross_fitted_excluded_fold_ids"


def test_doubly_robust_policy_refuses_missing_or_leaking_ownership_metadata():
    with pytest.raises(CausalValueError, match="provide disjoint training_subject_ids"):
        _call(training_subject_ids=None)
    with pytest.raises(CausalValueError, match="overlap"):
        _call(training_subject_ids=["eval-0"])
    with pytest.raises(CausalValueError, match="exclude its evaluation row's fold"):
        _call(
            training_subject_ids=None,
            fold_ids=[i % 2 for i in range(8)],
            prediction_excluded_fold_ids=[0] * 8,
        )


def test_doubly_robust_policy_refuses_invalid_propensity_and_duplicate_subjects():
    with pytest.raises(ValueError, match="propensities"):
        _call(propensity=1.0)
    with pytest.raises(CausalValueError, match="unique"):
        _call(evaluation_subject_ids=["same"] * 8)


def test_policy_artifact_answer_preserves_typed_values_and_uncertainty():
    payload = {
        "policy_value": {
            "policy_value": 6.75,
            "reference_value": 5.0,
            "incremental_value": 1.75,
            "treatment_rate": 1.0,
            "incremental_standard_error": 0.0,
            "uncertainty": "row_score_standard_error_independent_subjects",
        },
        "estimate": None,
    }
    answer = answer_from_artifact({"claim": {"kind": "policy_value"}}, payload)
    assert answer.kind == "policy_value"
    # An unset support loads as the label the live estimate publishes.
    assert answer.structured == {
        **payload["policy_value"],
        "graphless_support_status": "unsupported_point_utility",
    }


def test_retained_finite_class_regret_has_simultaneous_bound_and_artifact():
    n = 400
    assignment = [i % 4 < 2 for i in range(n)]
    outcome = [
        1.0 + ((2.0 if i % 2 == 0 else -1.0) if assigned else 0.0) + 0.01 * (i % 7)
        for i, assigned in enumerate(assignment)
    ]
    selected = policy.BinaryPolicy([True] * n, costs=0.2)
    candidates = (
        policy.BinaryPolicy([False] * n, costs=0.2),
        selected,
        policy.BinaryPolicy([i % 2 == 0 for i in range(n)], costs=0.2),
        policy.BinaryPolicy([i % 2 == 1 for i in range(n)], costs=0.2),
    )
    query = policy.PolicyValue(
        "y",
        assignment,
        0.5,
        selected,
        [f"eval-{i}" for i in range(n)],
        regret_candidates=candidates,
        regret_training_subject_ids=["selection-training"],
    )
    result = require_success(ant.analyze({"y": outcome}, query=query, refute="none"))
    regret = result.policy_value.finite_class_regret
    assert regret is not None
    assert regret.target == "best_in_prespecified_candidate_class_minus_selected"
    # The effect is +2 on even rows and -1 on odd rows (mean 0.5) and treatment costs 0.2, so
    # treat-all nets 0.3 and treat-even nets 0.5 * 2 - 0.2 * 0.5 = 0.9: the regret of the
    # selected treat-all policy against the best candidate is 0.6, and the selected policy's
    # increment over no treatment is 0.3; the 0.01 * (i % 7) term moves each by about 1e-4.
    assert regret.regret == pytest.approx(0.6, abs=1e-3)
    assert result.policy_value.incremental_value == pytest.approx(0.3, abs=1e-3)
    assert regret.interval_95[0] <= regret.regret <= regret.interval_95[1]
    assert result.policy_value.support_status == "supported"
    loaded = require_success(ant.load(bytes(result.export(artifact_id="finite-class-regret"))))
    assert loaded.answer.structured["regret"]["selected_index"] == 1
    with pytest.raises(CausalValueError, match="regret training IDs"):
        policy.PolicyValue(
            "y",
            assignment,
            0.5,
            selected,
            [f"eval-{i}" for i in range(n)],
            regret_candidates=candidates,
            regret_training_subject_ids=["eval-0"],
        )


def test_retained_policy_value_honors_capacity_budget_and_availability():
    assignment = [True, False] * 4
    outcome = 5.0 + 2.0 * np.asarray(assignment, dtype=float)
    common = dict(
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        mu0=[5.0] * 8,
        mu1=[7.0] * 8,
        evaluation_subject_ids=[f"eval-{i}" for i in range(8)],
        training_subject_ids=[f"train-{i}" for i in range(8)],
    )

    valid = ant.policy.PolicyValue(
        **common,
        policy=policy.BinaryPolicy([True] * 4 + [False] * 4, capacity=4, costs=0.25, budget=1.0),
        available=[True] * 4 + [False] * 4,
    )
    result = require_success(ant.analyze({"y": outcome}, query=valid, refute="none"))
    assert result.study is not None
    assert result.policy_value.policy_value == pytest.approx(5.875)
    assert result.answer.kind == "policy_value"
    loaded = require_success(ant.load(bytes(result.export(artifact_id="retained-policy"))))
    assert loaded.answer.kind == "policy_value"
    assert loaded.answer.structured["policy_value"] == pytest.approx(5.875)
    rebound = require_success(ant.estimate(ant.rebind(result.study, data={"y": outcome})))
    assert rebound.policy_value.policy_value == pytest.approx(5.875)
    with pytest.raises(CausalUnsupportedError, match="reconfigure") as short:
        ant.rebind(result.study, data={"y": outcome[:6]})
    assert short.value.reason_code == "invalid_argument"

    for constrained in (
        policy.BinaryPolicy([True] * 4 + [False] * 4, capacity=3),
        policy.BinaryPolicy([True] * 4 + [False] * 4, costs=0.25, budget=0.5),
    ):
        with pytest.raises(ValueError, match="capacity|budget"):
            require_success(
                ant.analyze(
                    {"y": outcome},
                    query=ant.policy.PolicyValue(**common, policy=constrained),
                    refute="none",
                )
            )

    with pytest.raises(ValueError, match="unavailable"):
        require_success(
            ant.analyze(
                {"y": outcome},
                query=ant.policy.PolicyValue(
                    **common,
                    policy=policy.BinaryPolicy([True] * 4 + [False] * 4),
                    available=[False] + [True] * 7,
                ),
                refute="none",
            )
        )


def test_retained_randomized_ipw_policy_needs_no_nuisance_predictions():
    query = policy.PolicyValue(
        outcome="y",
        assignment=[False, True, False, True],
        propensity=0.5,
        policy=policy.BinaryPolicy([False, True, False, True]),
        evaluation_subject_ids=["a", "b", "c", "d"],
    )
    result = require_success(ant.analyze({"y": [1.0, 3.0, 1.0, 3.0]}, query=query, refute="none"))
    assert result.policy_value.policy_value == pytest.approx(4.0)
    assert result.policy_value.reference_value == pytest.approx(1.0)
    assert result.policy_value.incremental_value == pytest.approx(3.0)
    assert result.policy_value.prediction_ownership == "no_outcome_nuisance_predictions"
    assert result.policy_value.uncertainty == "ipw_row_score_standard_error_independent_subjects"
    assert result.policy_value.policy_value_standard_error >= 0
    direct = policy.evaluate_policy(
        {"y": [1.0, 3.0, 1.0, 3.0]},
        outcome="y",
        assignment=query.assignment,
        propensity=query.propensity,
        policy=query.policy,
    )
    assert result.policy_value.policy_value == pytest.approx(direct.policy_value)
    assert result.policy_value.incremental_value == pytest.approx(direct.incremental_value)
    artifact = require_success(ant.load(bytes(result.export(artifact_id="policy-ipw"))))
    assert artifact.answer.structured["uncertainty"] == result.policy_value.uncertainty

    with pytest.raises(CausalValueError, match="supplied together"):
        policy.PolicyValue(
            outcome="y",
            assignment=[False, True],
            propensity=0.5,
            policy=policy.BinaryPolicy([False, True]),
            evaluation_subject_ids=["a", "b"],
            mu0=[1.0, 1.0],
        )
    with pytest.raises(CausalValueError, match="requires mu0 and mu1"):
        policy.PolicyValue(
            outcome="y",
            assignment=[False, True],
            propensity=0.5,
            policy=policy.BinaryPolicy([False, True]),
            evaluation_subject_ids=["a", "b"],
            training_subject_ids=["train"],
        )


def test_unsupported_policy_value_answer_round_trips_through_load():
    query = policy.PolicyValue(
        outcome="y",
        assignment=[False, True, False, True],
        propensity=0.5,
        policy=policy.BinaryPolicy([False, True, False, True]),
        evaluation_subject_ids=["a", "b", "c", "d"],
    )
    result = require_success(ant.analyze({"y": [1.0, 3.0, 1.0, 3.0]}, query=query, refute="none"))
    assert result.policy_value.support_status == "unsupported_point_utility"
    loaded = require_success(ant.load(bytes(result.export(artifact_id="policy-unsupported"))))
    assert loaded.answer == result.answer
    assert loaded.answer.structured["graphless_support_status"] == "unsupported_point_utility"


def test_policy_value_without_predictions_survives_dataclasses_replace():
    import dataclasses

    query = policy.PolicyValue(
        outcome="y",
        assignment=[False, True, False, True],
        propensity=0.5,
        policy=policy.BinaryPolicy([False, True, False, True]),
        evaluation_subject_ids=["a", "b", "c", "d"],
    )
    assert query.mu0 is None and query.mu1 is None
    changed = dataclasses.replace(query, propensity=0.4)
    assert changed.mu0 is None and changed.mu1 is None
    assert changed.propensity == 0.4
    result = require_success(ant.analyze({"y": [1.0, 3.0, 1.0, 3.0]}, query=changed, refute="none"))
    assert result.policy_value.prediction_ownership == "no_outcome_nuisance_predictions"


def test_retained_policy_reports_held_out_ranked_uplift_bins():
    assignment = [True, False] * 4
    query = policy.PolicyValue(
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        policy=policy.BinaryPolicy([True] * 4 + [False] * 4),
        evaluation_subject_ids=[f"eval-{i}" for i in range(8)],
        uplift_scores=[8, 7, 6, 5, 4, 3, 2, 1],
        uplift_bin_count=2,
        uplift_training_subject_ids=["rank-train"],
    )
    result = require_success(
        ant.analyze({"y": [9, 5, 9, 5, 5, 5, 5, 5]}, query=query, refute="none")
    )
    bins = result.policy_value.uplift_bins
    assert len(bins) == 2
    assert [bin.effect for bin in bins] == pytest.approx([4.0, 0.0])
    assert [bin.evaluation_rows for bin in bins] == [4, 4]
    assert all(bin.standard_error >= 0 for bin in bins)
    assert result.policy_value.support_status == "unsupported_point_utility"
    assert require_success(
        ant.load(bytes(result.export(artifact_id="ranked-policy")))
    ).answer.structured["uplift_bins"][0]["effect"] == pytest.approx(4.0)

    with pytest.raises(CausalValueError, match="disjoint"):
        policy.PolicyValue(
            outcome="y",
            assignment=assignment,
            propensity=0.5,
            policy=policy.BinaryPolicy([False] * 8),
            evaluation_subject_ids=[f"eval-{i}" for i in range(8)],
            uplift_scores=[8, 7, 6, 5, 4, 3, 2, 1],
            uplift_bin_count=2,
            uplift_training_subject_ids=["eval-0"],
        )


def test_top_k_policy_uses_retained_native_value_and_frozen_ranking():
    query = policy.PolicyValue.top_k(
        [8, 7, 6, 5, 4, 3, 2, 1],
        4,
        outcome="y",
        assignment=[True, False] * 4,
        propensity=0.5,
        evaluation_subject_ids=[f"eval-{i}" for i in range(8)],
        ranking_training_subject_ids=["rank-train"],
        uplift_bins=2,
    )
    assert query.policy.actions == (True, True, True, True, False, False, False, False)
    result = require_success(
        ant.analyze({"y": [9, 5, 9, 5, 5, 5, 5, 5]}, query=query, refute="none")
    )
    assert result.policy_value.policy_value == pytest.approx(7.0)
    assert result.policy_value.incremental_value == pytest.approx(2.0)
    assert result.policy_value.treatment_rate == pytest.approx(0.5)
    assert [bin.effect for bin in result.policy_value.uplift_bins] == pytest.approx([4.0, 0.0])
    loaded = require_success(ant.load(bytes(result.export(artifact_id="top-k-policy"))))
    assert loaded.answer.structured["policy_value"] == pytest.approx(7.0)

    with pytest.raises(CausalValueError, match="disjoint"):
        policy.PolicyValue.top_k(
            [8, 7, 6, 5, 4, 3, 2, 1],
            4,
            outcome="y",
            assignment=[True, False] * 4,
            propensity=0.5,
            evaluation_subject_ids=[f"eval-{i}" for i in range(8)],
            ranking_training_subject_ids=["eval-0"],
            uplift_bins=2,
        )


def test_retained_top_k_uplift_intervals_require_held_out_bin_support():
    rows = 600
    assignment = [i % 2 == 0 for i in range(rows)]
    effects = [2.0] * 300 + [0.5] * 300
    outcome = [1.0 + effects[i] * assignment[i] for i in range(rows)]
    query = policy.PolicyValue.top_k(
        list(range(rows, 0, -1)),
        300,
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        evaluation_subject_ids=[f"eval-{i}" for i in range(rows)],
        ranking_training_subject_ids=["rank-train"],
        uplift_bins=2,
    )
    result = require_success(ant.analyze({"y": outcome}, query=query, refute="none"))
    assert result.policy_value.support_status == "off_axis_pointwise_95"
    assert result.policy_value.policy_value_interval_95 is None
    assert result.policy_value.incremental_value_interval_95 is None
    bins = result.policy_value.uplift_bins
    assert [bin.evaluation_rows for bin in bins] == [300, 300]
    for point, truth in zip(bins, (2.0, 0.5), strict=True):
        assert point.interval_95 is not None
        assert point.interval_95[0] < truth < point.interval_95[1]
        assert point.effect == pytest.approx(truth, abs=1e-9)
    fixed_query = policy.PolicyValue(
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        policy=policy.BinaryPolicy([i < 300 for i in range(rows)]),
        evaluation_subject_ids=[f"fixed-eval-{i}" for i in range(rows)],
        uplift_scores=list(range(rows, 0, -1)),
        uplift_bin_count=2,
        uplift_training_subject_ids=["fixed-rank-train"],
    )
    fixed_result = require_success(ant.analyze({"y": outcome}, query=fixed_query, refute="none"))
    assert fixed_result.policy_value.support_status == "supported"
    assert fixed_result.policy_value.policy_value_interval_95 is not None
    assert all(point.interval_95 is not None for point in fixed_result.policy_value.uplift_bins)
    loaded = require_success(ant.load(bytes(result.export(artifact_id="top-k-uplift-interval"))))
    assert loaded.answer.structured["uplift_bins"][0]["interval_95"] == pytest.approx(
        bins[0].interval_95
    )

    thin_rows = 598
    thin_query = policy.PolicyValue.top_k(
        list(range(thin_rows, 0, -1)),
        299,
        outcome="y",
        assignment=assignment[:thin_rows],
        propensity=0.5,
        evaluation_subject_ids=[f"eval-{i}" for i in range(thin_rows)],
        ranking_training_subject_ids=["rank-train"],
        uplift_bins=2,
    )
    thin = require_success(ant.analyze({"y": outcome[:thin_rows]}, query=thin_query, refute="none"))
    assert all(point.interval_95 is None for point in thin.policy_value.uplift_bins)
    direct = policy.uplift_by_score(
        {"y": outcome},
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        scores=list(range(rows, 0, -1)),
        bins=2,
    )
    assert all(point.interval_95 is None for point in direct)


def test_retained_multi_action_policy_matches_direct_native_value_and_artifact():
    labels = ("control", "A", "B")
    assigned = ["control", "A", "B"] * 3
    outcomes = [1.0, 2.0, 4.0] * 3
    recommendations = ["control"] * 3 + ["A"] * 3 + ["B"] * 3
    fixed = policy.MultiActionPolicy(labels, recommendations, capacities=[9, 3, 3])
    query = policy.MultiActionPolicyValue(
        outcome="y",
        assignment=assigned,
        propensities=[[1.0 / 3.0] * 3 for _ in assigned],
        policy=fixed,
        evaluation_subject_ids=[f"s{i}" for i in range(9)],
    )
    result = require_success(ant.analyze({"y": outcomes}, query=query, refute="none"))
    direct = policy.evaluate_multi_action_policy(
        {"y": outcomes},
        outcome="y",
        assignment=assigned,
        propensities=query.propensities,
        policy=fixed,
    )
    assert result.policy_value.policy_value == pytest.approx(7.0 / 3.0)
    assert result.policy_value.policy_value == pytest.approx(direct.policy_value)
    assert result.policy_value.incremental_value == pytest.approx(4.0 / 3.0)
    assert result.policy_value.treatment_rate == pytest.approx(2.0 / 3.0)
    assert (
        result.policy_value.uncertainty
        == "multi_action_ipw_row_score_standard_error_independent_subjects"
    )
    assert result.policy_value.support_status == "unsupported_point_utility"
    assert any(
        "action probabilities" in assumption for assumption in result.policy_value.assumptions
    )
    loaded = require_success(ant.load(bytes(result.export(artifact_id="retained-multi-policy"))))
    assert loaded.answer.structured["policy_value"] == pytest.approx(7.0 / 3.0)
    assert loaded.answer.structured["uncertainty"] == result.policy_value.uncertainty
    grouped = policy.MultiActionPolicyValue(
        outcome="y",
        assignment=assigned,
        propensities=query.propensities,
        policy=fixed,
        evaluation_subject_ids=query.evaluation_subject_ids,
        baseline_groups=["x"] * 3 + ["y"] * 3 + ["z"] * 3,
    )
    grouped_result = require_success(ant.analyze({"y": outcomes}, query=grouped, refute="none"))
    points = grouped_result.policy_value.multi_action_cate
    assert [(point.group, point.action, point.effect) for point in points] == [
        (group, action, effect)
        for group in ("x", "y", "z")
        for action, effect in (("A", 1.0), ("B", 3.0))
    ]
    assert all(point.uncertainty == "point_only" for point in points)
    grouped_artifact = require_success(
        ant.load(bytes(grouped_result.export(artifact_id="grouped-multi-policy")))
    )
    assert grouped_artifact.answer.structured["multi_action_cate"][0]["effect"] == pytest.approx(
        1.0
    )
    with pytest.raises(CausalValueError, match="baseline_groups"):
        policy.MultiActionPolicyValue(
            outcome="y",
            assignment=assigned,
            propensities=query.propensities,
            policy=fixed,
            evaluation_subject_ids=query.evaluation_subject_ids,
            baseline_groups=["x"],
        )
    rebound = require_success(ant.estimate(ant.rebind(result.study, data={"y": outcomes})))
    assert rebound.answer.kind == "policy_value"
    with pytest.raises(CausalUnsupportedError, match="reconfigure") as short:
        ant.rebind(result.study, data={"y": outcomes[:-1]})
    assert short.value.reason_code == "invalid_argument"

    with pytest.raises(CausalValueError, match="probability"):
        policy.MultiActionPolicyValue(
            outcome="y",
            assignment=assigned,
            propensities=[[0.0, 0.5, 0.5]] * 9,
            policy=fixed,
            evaluation_subject_ids=[f"s{i}" for i in range(9)],
        )
    over_capacity = policy.MultiActionPolicy(labels, recommendations, capacities=[9, 2, 3])
    with pytest.raises(ValueError, match="capacity"):
        require_success(
            ant.analyze(
                {"y": outcomes},
                query=policy.MultiActionPolicyValue(
                    outcome="y",
                    assignment=assigned,
                    propensities=query.propensities,
                    policy=over_capacity,
                    evaluation_subject_ids=[f"s{i}" for i in range(9)],
                ),
                refute="none",
            )
        )


def test_retained_multi_action_cate_interval_and_sparse_refusal():
    n = 300
    labels = ("control", "A", "B")
    assigned = [labels[i % 3] for i in range(n)]
    outcomes = [1.0 + (0.0, 1.0, 3.0)[i % 3] + (i % 7) / 10.0 for i in range(n)]
    fixed = policy.MultiActionPolicy(labels, [labels[(i // 3) % 3] for i in range(n)])
    query = policy.MultiActionPolicyValue(
        outcome="y",
        assignment=assigned,
        propensities=[[1.0 / 3.0] * 3 for _ in range(n)],
        policy=fixed,
        evaluation_subject_ids=[f"cate-{i}" for i in range(n)],
        baseline_groups=["g0"] * n,
    )
    result = require_success(ant.analyze({"y": outcomes}, query=query, refute="none"))
    assert result.policy_value.support_status == "supported"
    points = result.policy_value.multi_action_cate
    assert len(points) == 2
    for point, truth in zip(points, (1.0, 3.0), strict=True):
        assert point.uncertainty == "pointwise_95"
        assert point.standard_error > 0.0
        assert point.interval_95[0] < truth < point.interval_95[1]
        assert point.effect == pytest.approx(truth, abs=0.1)
    loaded = require_success(ant.load(bytes(result.export(artifact_id="multi-cate-interval"))))
    assert loaded.answer.structured["multi_action_cate"][0]["interval_95"] == pytest.approx(
        points[0].interval_95
    )
    assert loaded.answer.structured["graphless_support_status"] == "supported"

    thin = policy.MultiActionPolicyValue(
        outcome="y",
        assignment=assigned[:299],
        propensities=[[1.0 / 3.0] * 3 for _ in range(299)],
        policy=policy.MultiActionPolicy(labels, ["control"] * 299),
        evaluation_subject_ids=[f"thin-cate-{i}" for i in range(299)],
        baseline_groups=["g0"] * 299,
    )
    thin_result = require_success(ant.analyze({"y": outcomes[:299]}, query=thin, refute="none"))
    assert all(
        point.interval_95 is None and point.uncertainty == "point_only"
        for point in thin_result.policy_value.multi_action_cate
    )


def test_retained_held_out_and_crossfit_policy_intervals_and_constraint_refusal():
    n = 300
    assignment = [i % 2 == 1 for i in range(n)]
    actions = [i % 3 == 0 for i in range(n)]
    y = [1.0 + 2.0 * int(assignment[i]) + (i % 5) / 10 for i in range(n)]
    common = dict(
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        policy=policy.BinaryPolicy(actions, costs=0.1),
        evaluation_subject_ids=[f"eval-{i}" for i in range(n)],
        mu0=[1.0] * n,
        mu1=[3.0] * n,
    )
    held_out = policy.PolicyValue(**common, training_subject_ids=["train-1", "train-2"])
    result = require_success(ant.analyze({"y": y}, query=held_out, refute="none"))
    answer = result.policy_value
    assert answer.policy_value_interval_95 is not None
    assert answer.incremental_value_interval_95 is not None
    assert (
        answer.policy_value_interval_95[0]
        < answer.policy_value
        < answer.policy_value_interval_95[1]
    )
    assert (
        answer.incremental_value_interval_95[0]
        < answer.incremental_value
        < answer.incremental_value_interval_95[1]
    )
    assert answer.support_status == "supported"
    # Treating a third of the rows adds 2 / 3 at cost 0.1 / 3 over the baseline mean 1.2, so the
    # value is 1.2 + 2 / 3 - 0.1 / 3 and the increment over treating nobody is 2 / 3 - 0.1 / 3.
    assert answer.policy_value == pytest.approx(1.2 + 2 / 3 - 0.1 / 3, abs=0.02)
    assert answer.incremental_value == pytest.approx(2 / 3 - 0.1 / 3, abs=0.02)
    artifact = require_success(ant.load(bytes(result.export(artifact_id="policy-interval"))))
    assert artifact.answer.structured["policy_interval_95"] == pytest.approx(
        answer.policy_value_interval_95
    )
    assert artifact.answer.structured["incremental_interval_95"] == pytest.approx(
        answer.incremental_value_interval_95
    )

    crossfit = policy.PolicyValue(
        **common,
        fold_ids=[i % 2 for i in range(n)],
        prediction_excluded_fold_ids=[i % 2 for i in range(n)],
    )
    crossfit_result = require_success(
        ant.analyze({"y": y}, query=crossfit, refute="none")
    ).policy_value
    assert crossfit_result.policy_value_interval_95 is not None
    assert crossfit_result.incremental_value_interval_95 is not None
    assert (
        crossfit_result.policy_value_interval_95[0]
        < crossfit_result.policy_value
        < crossfit_result.policy_value_interval_95[1]
    )
    assert crossfit_result.support_status == "supported"
    assert crossfit_result.policy_value == pytest.approx(1.2 + 2 / 3 - 0.1 / 3, abs=0.02)
    assert crossfit_result.incremental_value == pytest.approx(2 / 3 - 0.1 / 3, abs=0.02)

    constrained = policy.PolicyValue(
        **dict(common, policy=policy.BinaryPolicy(actions, costs=0.1, capacity=sum(actions))),
        training_subject_ids=["train-1", "train-2"],
    )
    constrained_result = require_success(
        ant.analyze({"y": y}, query=constrained, refute="none")
    ).policy_value
    assert constrained_result.policy_value_interval_95 is None
    assert constrained_result.incremental_value_interval_95 is None


def test_retained_multi_action_policy_interval_and_global_constraint_refusal():
    n = 300
    labels = ("control", "A", "B")
    assigned = [labels[i % 3] for i in range(n)]
    y = [[1.0, 2.0, 4.0][i % 3] + (i % 7) / 10 for i in range(n)]
    common = dict(
        outcome="y",
        assignment=assigned,
        propensities=[[1 / 3] * 3 for _ in range(n)],
        evaluation_subject_ids=[f"multi-{i}" for i in range(n)],
    )
    independent = policy.MultiActionPolicyValue(
        **common,
        policy=policy.MultiActionPolicy(
            labels, assigned, costs=[0, 0.1, 0.2], capacities=[n] * 3, budget=n * 0.2
        ),
    )
    result = require_success(ant.analyze({"y": y}, query=independent, refute="none"))
    assert result.policy_value.policy_value_interval_95 is not None
    assert result.policy_value.incremental_value_interval_95 is not None
    artifact = require_success(ant.load(bytes(result.export(artifact_id="multi-policy-interval"))))
    assert artifact.answer.structured["policy_interval_95"] == pytest.approx(
        result.policy_value.policy_value_interval_95
    )

    constrained = policy.MultiActionPolicyValue(
        **common,
        policy=policy.MultiActionPolicy(
            labels, assigned, costs=[0, 0.1, 0.2], capacities=[n] * 3, budget=40.0
        ),
    )
    point_only = require_success(
        ant.analyze({"y": y}, query=constrained, refute="none")
    ).policy_value
    assert point_only.policy_value_interval_95 is None
