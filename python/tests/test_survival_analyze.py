"""Retained survival studies use analyze and the native result contract."""

from __future__ import annotations

import antecedent
import pytest
from antecedent.errors import CausalUnsupportedError
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success
from antecedent.survival import CompetingRisksOutcome, KnownCensoringSurvival, SurvivalOutcome


def test_survival_analyze_retains_rmst_curve_and_artifact() -> None:
    data = {
        "duration": [1.0, 2.0, 2.0, 2.0],
        "event": [1.0, 0.0, 0.0, 0.0],
        "treatment": [0.0, 0.0, 1.0, 1.0],
    }
    query = SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        2.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    prepared = antecedent.prepare(data, query=query)
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    assert result.survival is not None
    assert result.survival.times == (0.0, 1.0, 2.0)
    assert result.survival.control_survival == (1.0, 0.5, 0.5)
    assert result.survival.treated_survival == (1.0, 1.0, 1.0)
    assert result.survival.rmst_control == pytest.approx(1.5)
    assert result.survival.rmst_treated == pytest.approx(2.0)
    assert result.survival.uncertainty == "point_only_no_interval"
    assert result.survival.censoring_survival_provenance is None
    assert result.estimate.ate is None
    assert (
        require_success(antecedent.estimate(antecedent.rebind(prepared, data=data))).survival
        == result.survival
    )
    assert require_success(antecedent.analyze(data, query=query)).survival == result.survival
    loaded = require_success(antecedent.load(bytes(outcome.export(artifact_id="survival-study"))))
    assert loaded.answer.kind == "structured"
    assert loaded.answer.structured["rmst_treated"] == pytest.approx(2.0)


_COMPETING_RISKS_DATA = {
    "duration": [1.0, 2.0, 1.0, 2.0],
    "cause": [1.0, 2.0, 1.0, 1.0],
    "treatment": [0.0, 0.0, 1.0, 1.0],
}


def test_competing_risks_analyze_retains_cause_specific_incidence() -> None:
    query = CompetingRisksOutcome(
        "duration",
        "cause",
        "treatment",
        1,
        2.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    result = require_success(antecedent.analyze(_COMPETING_RISKS_DATA, query=query))
    assert result.survival is not None
    assert result.survival.control_incidence == (0.0, 0.5, 0.5)
    assert result.survival.treated_incidence == (0.0, 0.5, 1.0)
    assert result.survival.target_cause == 1
    assert result.survival.uncertainty == "point_only_no_interval"


def test_survival_without_an_observation_claim_is_refused() -> None:
    no_claim = SurvivalOutcome("duration", "cause", "treatment", 2.0, randomized=True)
    with pytest.raises(CausalUnsupportedError) as refused:
        require_success(antecedent.analyze(_COMPETING_RISKS_DATA, query=no_claim))
    assert refused.value.reason_code == "route_not_supported"


def test_known_censoring_survival_analyze_matches_native_ipcw_and_artifact() -> None:
    data = {
        "duration": [1.0, 3.0, 1.0, 3.0],
        "event": [1.0, 0.0, 1.0, 0.0],
        "treatment": [0.0, 0.0, 1.0, 1.0],
        "g0": [1.0] * 4,
        "g1": [1.0, 0.5, 0.5, 0.5],
        "g3": [1.0, 0.5, 0.5, 0.5],
        "baseline": [0.0, 1.0, 0.0, 1.0],
    }
    query = SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        3.0,
        randomized=True,
        observation_assumption=IndependentGiven(("baseline",)),
        known_censoring=KnownCensoringSurvival((0.0, 1.0, 3.0), ("g0", "g1", "g3")),
    )
    prepared = antecedent.prepare(data, query=query)
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    assert result.survival.control_survival == pytest.approx((1.0, 2 / 3, 2 / 3))
    assert result.survival.treated_survival == pytest.approx((1.0, 0.5, 0.5))
    assert result.survival.rmst_difference == pytest.approx(-1 / 3)
    assert result.survival.uncertainty == "point_only_no_interval"
    assert (
        result.survival.censoring_survival_provenance
        == "caller_supplied_fixed_not_fitted_or_verified"
    )
    assert "correct_caller_supplied_conditional_censoring_survival" in result.survival.assumptions
    assert "independent_right_censoring_within_arm" not in result.survival.assumptions
    assert result.estimate.ate is None
    assert (
        require_success(antecedent.estimate(antecedent.rebind(prepared, data=data))).survival
        == result.survival
    )
    loaded = require_success(
        antecedent.load(bytes(outcome.export(artifact_id="ipcw-survival-study")))
    )
    assert loaded.answer.structured["rmst_treated"] == pytest.approx(2.0)


def test_known_censoring_survival_refuses_bad_grid_and_probability() -> None:
    with pytest.raises(Exception, match="time grid must end at tau"):
        SurvivalOutcome(
            "duration",
            "event",
            "treatment",
            3.0,
            randomized=True,
            observation_assumption=IndependentGiven(()),
            known_censoring=KnownCensoringSurvival((0.0, 1.0, 2.0), ("g0", "g1", "g2")),
        )
    data = {
        "duration": [1.0, 3.0, 1.0, 3.0],
        "event": [1.0, 0.0, 1.0, 0.0],
        "treatment": [0.0, 0.0, 1.0, 1.0],
        "g0": [1.0] * 4,
        "g1": [1.0, 0.001, 0.5, 0.5],
        "g3": [1.0, 0.001, 0.5, 0.5],
    }
    query = SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        3.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=KnownCensoringSurvival((0.0, 1.0, 3.0), ("g0", "g1", "g3")),
    )
    with pytest.raises(Exception, match="positivity"):
        require_success(antecedent.analyze(data, query=query))


def test_known_censoring_competing_risk_retained_incidence() -> None:
    data = {
        "duration": [1.0, 1.0, 1.0, 2.0] * 2,
        "cause": [1.0, 2.0, 0.0, 0.0] * 2,
        "treatment": [0.0] * 4 + [1.0] * 4,
        "g0": [1.0] * 8,
        "g1": [1.0, 0.5, 0.5, 0.5] + [1.0] * 4,
        "g2": [1.0, 0.5, 0.5, 0.5] + [1.0] * 4,
    }
    query = CompetingRisksOutcome(
        "duration",
        "cause",
        "treatment",
        target_cause=1,
        tau=2.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=KnownCensoringSurvival((0.0, 1.0, 2.0), ("g0", "g1", "g2")),
    )
    result = require_success(antecedent.analyze(data, query=query))
    assert result.survival.control_incidence[-1] == pytest.approx(1 / 7)
    assert result.survival.treated_incidence[-1] == pytest.approx(1 / 4)
    assert result.survival.uncertainty == "point_only_no_interval"


def test_retained_survival_pointwise_intervals_round_trip_and_refuse_thin_draws() -> None:
    data = {
        "duration": [1.0 if i % 5 == 0 else 3.0 for i in range(40)]
        + [1.0 if i % 10 == 0 else 3.0 for i in range(40)],
        "event": [float(i % 5 == 0) for i in range(40)] + [float(i % 10 == 0) for i in range(40)],
        "treatment": [0.0] * 40 + [1.0] * 40,
    }
    query = SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        3.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    prepared = antecedent.prepare(
        data,
        query=query,
        inference=antecedent.Frequentist(bootstrap=399),
        execution=antecedent.Execution(seed=17),
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    section = result.survival
    assert section is not None
    assert section.uncertainty == "subject_stratified_percentile_bootstrap_pointwise_95"
    assert section.bootstrap_replicates_requested == 399
    assert section.bootstrap_replicates_ok == 399
    assert section.support_status == "unsupported_pointwise_interval"
    assert (
        section.rmst_difference_interval[0]
        <= section.rmst_difference
        <= section.rmst_difference_interval[1]
    )
    assert (
        section.survival_at_tau_difference_interval[0]
        <= 0.1
        <= section.survival_at_tau_difference_interval[1]
    )
    # Independent binomial reference: arms of 40 with event rates 0.2 and 0.1 give the survival
    # difference 0.1 a standard error sqrt(0.2 * 0.8 / 40 + 0.1 * 0.9 / 40), and the restricted mean
    # difference (1 + 2 S) a standard error twice that; the percentile widths follow within 25%.
    standard_error = (0.2 * 0.8 / 40 + 0.1 * 0.9 / 40) ** 0.5
    lower, upper = section.survival_at_tau_difference_interval
    assert (upper - lower) / (2 * 1.96 * standard_error) == pytest.approx(1.0, abs=0.25)
    lower, upper = section.rmst_difference_interval
    assert (upper - lower) / (2 * 1.96 * 2 * standard_error) == pytest.approx(1.0, abs=0.25)
    assert section.rmst_difference == pytest.approx(0.2)
    assert result.answer.detail == "randomized_survival_pointwise_bootstrap"
    assert "Pointwise 95% subject-bootstrap interval" in result.claim()
    assert (
        require_success(antecedent.estimate(antecedent.rebind(prepared, data=data))).survival
        == section
    )
    loaded = require_success(
        antecedent.load(bytes(outcome.export(artifact_id="survival-pointwise-interval")))
    )
    # A loaded answer is an immutable read model: its sequences are tuples.
    assert loaded.answer.structured["rmst_difference_interval"] == tuple(
        section.rmst_difference_interval
    )
    assert loaded.answer.structured["bootstrap_replicates_ok"] == 399
    assert loaded.answer.detail == "randomized_survival_pointwise_bootstrap"
    with pytest.raises(Exception, match="199"):
        require_success(
            antecedent.analyze(data, query=query, inference=antecedent.Frequentist(bootstrap=198))
        )


def test_graphless_survival_scalar_support_at_support_boundary() -> None:
    data = {
        "duration": [1.0 if i % 3 == 0 else 3.0 for i in range(120)]
        + [1.0 if i % 7 == 0 else 3.0 for i in range(120)],
        "event": [float(i % 3 == 0) for i in range(120)] + [float(i % 7 == 0) for i in range(120)],
        "treatment": [0.0] * 120 + [1.0] * 120,
    }
    query = SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        3.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    result = require_success(
        antecedent.analyze(
            data,
            query=query,
            inference=antecedent.Frequentist(bootstrap=299),
            execution=antecedent.Execution(seed=7729),
        )
    )
    assert result.evidence_status == "supported"
    assert result.survival.support_status == "supported"
    assert result.survival.rmst_difference_interval is not None
    assert result.survival.survival_at_tau_difference_interval is not None
    assert result.survival.difference_band is None
    loaded = require_success(antecedent.load(bytes(result.export())))
    assert (
        loaded.decoded_artifact.to_dict()["payload"]["survival"]["graphless_support_status"]
        == "supported"
    )
    assert loaded.decoded_artifact.to_dict()["payload"]["survival"]["assignment_counts"] == [
        120,
        120,
    ]
    thin = {key: value[1:120] + value[121:] for key, value in data.items()}
    off_axis = require_success(
        antecedent.analyze(
            thin,
            query=query,
            inference=antecedent.Frequentist(bootstrap=299),
            execution=antecedent.Execution(seed=7729),
        )
    )
    assert off_axis.survival.support_status == "unsupported_pointwise_interval"


def test_retained_competing_risk_known_g_pointwise_interval() -> None:
    n = 40
    duration = [1.0 if i % 5 == 0 or i % 7 == 0 else 3.0 for i in range(n)] * 2
    causes = [1.0 if i % 5 == 0 else 2.0 if i % 7 == 0 else 0.0 for i in range(n)] * 2
    data = {
        "duration": duration,
        "cause": causes,
        "treatment": [0.0] * n + [1.0] * n,
        "g0": [1.0] * (2 * n),
        "g1": [0.8] * (2 * n),
        "g3": [0.7] * (2 * n),
    }
    query = CompetingRisksOutcome(
        "duration",
        "cause",
        "treatment",
        1,
        3.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=KnownCensoringSurvival((0.0, 1.0, 3.0), ("g0", "g1", "g3")),
    )
    section = require_success(
        antecedent.analyze(
            data,
            query=query,
            inference=antecedent.Frequentist(bootstrap=399),
            execution=antecedent.Execution(seed=19),
        )
    ).survival
    assert section is not None
    # Both arms hold the same data, so the difference is exactly zero: the interval brackets it
    # strictly, with the width of two binomial arms (0.2 each, 40 subjects): 2 * 1.96 * 0.0894.
    lower, upper = section.incidence_difference_interval
    assert lower < 0.0 < upper
    assert (upper - lower) / (2 * 1.96 * (2 * 0.2 * 0.8 / 40) ** 0.5) == pytest.approx(
        1.0, abs=0.25
    )
    assert section.bootstrap_replicates_ok == 399
