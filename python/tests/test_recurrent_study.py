"""A complete observed risk window compiles to an ordinary per-unit study."""

import antecedent as ant
import pytest
from antecedent import compiled_study, recurrent
from antecedent.errors import CausalValueError
from antecedent.outcomes import require_success


def inputs():
    treatment, counts = [], []
    for i in range(80):
        for arm in (0, 1):
            treatment.append(float(arm))
            count = (i % 2) if arm == 0 else (i % 4)
            counts.append([int(count >= 1), int(count >= 2), int(count >= 3)])
    return {
        "data": {"t": treatment},
        "units": [f"unit-{i}" for i in range(len(treatment))],
        "boundaries": [0.0, 1.0, 2.0, 3.0],
        "counts": counts,
        "at_risk": [[True] * 3 for _ in treatment],
        "observed": [[True] * 3 for _ in treatment],
        "source_snapshot": "declared-window-v1",
        "independent_units": True,
        "risk_is_outcome": True,
        "within_unit_dependence": "arbitrary",
        "outcome": "y",
        "treatment": "t",
        "graph": [("t", "y")],
        "inference": ant.Frequentist(bootstrap=0),
        "refute": False,
    }


def test_recurrent_and_first_event_reduce_to_different_ordinary_studies():
    declared = inputs()
    count = recurrent.prepare(**declared, estimand="count")
    first = recurrent.prepare(**declared, estimand="first_event")
    assert count.periods == 3 and (count.start, count.end) == (0.0, 3.0)
    count_result = count.estimate()
    first_result = first.estimate()
    assert require_success(count_result).ate == pytest.approx(1.0)
    assert require_success(first_result).ate == pytest.approx(0.25)
    # The ordinary compiler, estimator, artifact and its existing calibration are used.
    saved = count_result.study.save_compiled_study()
    reopened = compiled_study.open_study(saved.data, saved.expected_identity)
    assert reopened.resumable and reopened.estimate == pytest.approx(1.0)
    assert count.preparation_identity != first.preparation_identity


def test_equal_totals_different_periods_bind_distinct_compiled_programs():
    original = inputs()
    changed = {**original, "counts": [list(reversed(row)) for row in original["counts"]]}
    one = recurrent.prepare(**original, estimand="count")
    two = recurrent.prepare(**changed, estimand="count")
    assert one.preparation_identity != two.preparation_identity
    renamed = recurrent.prepare(
        **{**original, "source_snapshot": "different-source"}, estimand="count"
    )
    first, second, third = one.estimate(), two.estimate(), renamed.estimate()
    assert first.inspect().data_snapshot_id != second.inspect().data_snapshot_id
    assert first.inspect().data_snapshot_id != third.inspect().data_snapshot_id
    assert first.inspect().program_id == second.inspect().program_id == third.inspect().program_id
    assert require_success(first).ate == pytest.approx(require_success(second).ate)
    assert (
        first.study.save_compiled_study().expected_identity
        != second.study.save_compiled_study().expected_identity
    )


@pytest.mark.parametrize(
    "fault", ["censoring", "off_risk", "units", "independence", "risk", "time", "negative"]
)
def test_native_refuses_unsupported_or_malformed_declarations(fault):
    value = inputs()
    if fault == "censoring":
        value["observed"][0][0] = False
    elif fault == "off_risk":
        value["counts"][0][0] = 1
        value["at_risk"][0][0] = False
    elif fault == "units":
        value["units"][0] = value["units"][1]
    elif fault == "independence":
        value["independent_units"] = False
    elif fault == "risk":
        value["risk_is_outcome"] = False
    elif fault == "time":
        value["boundaries"][1] = 0.0
    else:
        value["counts"][0][0] = -1
    with pytest.raises(CausalValueError):
        recurrent.prepare(**value, estimand="count")


def test_nonbinary_counts_are_retained_and_first_event_is_binary():
    value = inputs()
    value["counts"][1] = [3, 0, 0]
    count = recurrent.prepare(**value, estimand="count")
    first = recurrent.prepare(**value, estimand="first_event")
    assert require_success(count.estimate()).ate > require_success(first.estimate()).ate


def test_preparation_uses_execution_limits_and_cancellation():
    from antecedent.errors import CausalCancelledError, CausalResourceError

    small = ant.Execution(limits=ant.ResourceLimits(memory_bytes=1))
    with pytest.raises(CausalResourceError):
        recurrent.prepare(**inputs(), estimand="count", execution=small)
    token = ant.CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        recurrent.prepare(**inputs(), estimand="count", execution=ant.Execution(cancel=token))


def test_native_table_reports_copied_numeric_storage():
    from antecedent import _native

    value = inputs()
    snapshot, *_ = _native.recurrent_table(
        ["t"],
        [value["data"]["t"]],
        value["units"],
        value["boundaries"],
        value["counts"],
        value["at_risk"],
        value["observed"],
        True,
        True,
        "arbitrary",
        "count",
        "y",
        "source",
    )
    assert snapshot.bytes_copied == len(value["units"]) * 2 * 8
    assert snapshot.bytes_borrowed == 0


def test_outcome_name_is_bounded_before_table_allocation():
    value = inputs()
    value["outcome"] = "y" * 1025
    with pytest.raises(CausalValueError, match="outcome name"):
        recurrent.prepare(**value, estimand="count")


def test_competing_first_event_and_recurrent_count_on_the_same_cohort():
    from antecedent.errors import CausalUnsupportedError
    from antecedent.observation import IndependentGiven
    from antecedent.survival import CompetingRisksOutcome

    repetitions = 20
    treatment = [0.0, 0.0, 1.0, 1.0] * repetitions
    duration = [1.0, 2.0, 1.0, 2.0] * repetitions
    cause = [1.0, 2.0, 1.0, 1.0] * repetitions
    first_event = CompetingRisksOutcome(
        "duration",
        "cause",
        "t",
        1,
        2.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    baseline = {"duration": duration, "cause": cause, "t": treatment}
    prepared = ant.prepare(baseline, query=first_event, inference=ant.Frequentist(bootstrap=0))
    outcome = prepared.estimate()
    incidence = require_success(outcome).survival
    assert incidence.control_incidence[-1] == pytest.approx(0.5)
    assert incidence.treated_incidence[-1] == pytest.approx(1.0)
    retained = outcome.export()
    replay = require_success(ant.load(retained.data, expected=retained.expectation))
    assert replay.answer.structured["treated"][-1] == pytest.approx(1.0)

    trajectories = [[1, 0], [0, 0], [1, 1], [0, 1]] * repetitions
    common = dict(
        data={"t": treatment},
        units=[f"unit-{i}" for i in range(len(treatment))],
        boundaries=[0.0, 1.0, 2.0],
        counts=trajectories,
        at_risk=[[True, True]] * len(treatment),
        observed=[[True, True]] * len(treatment),
        source_snapshot="matched-cohort",
        independent_units=True,
        risk_is_outcome=True,
        within_unit_dependence="arbitrary",
        outcome="y",
        treatment="t",
        graph=[("t", "y")],
        inference=ant.Frequentist(bootstrap=0),
        refute=False,
    )
    count = recurrent.prepare(**common, estimand="count")
    any_target = recurrent.prepare(**common, estimand="first_event")
    assert require_success(count.estimate()).ate == pytest.approx(1.0)
    assert require_success(any_target.estimate()).ate == pytest.approx(0.5)
    no_assumption = CompetingRisksOutcome("duration", "cause", "t", 1, 2.0, randomized=True)
    with pytest.raises(CausalUnsupportedError):
        require_success(ant.analyze(baseline, query=no_assumption))
