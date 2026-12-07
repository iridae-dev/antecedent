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
    assert one.study.inspect().data_snapshot_id != two.study.inspect().data_snapshot_id
    assert one.study.inspect().program_id == two.study.inspect().program_id
    renamed = recurrent.prepare(
        **{**original, "source_snapshot": "different-source"}, estimand="count"
    )
    assert one.study.inspect().data_snapshot_id != renamed.study.inspect().data_snapshot_id
    assert one.study.inspect().program_id == renamed.study.inspect().program_id
    assert require_success(one.estimate()).ate == pytest.approx(require_success(two.estimate()).ate)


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
