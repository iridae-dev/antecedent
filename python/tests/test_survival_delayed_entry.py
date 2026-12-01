"""Known-truth and refusal evidence for left-truncated survival summaries."""

import antecedent
import pandas as pd
import pytest
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success


def _survival_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "duration": [2, 4, 3, 4, 4, 1, 4, 3, 4],
            # Entry at t=2 is excluded from the event-time risk set at t=2.
            "entry": [0, 0, 1, 1.5, 2, 0, 0, 2, 1],
            "event": [1, 0, 1, 0, 0, 1, 0, 1, 0],
            "treated": [0, 0, 0, 0, 0, 1, 1, 1, 1],
        }
    )


def test_delayed_entry_km_and_rmst_known_truth():
    query = antecedent.survival.SurvivalOutcome(
        duration="duration",
        event_observed="event",
        treatment="treated",
        tau=4,
        randomized=True,
        delayed_entry="entry",
        observation_assumption=IndependentGiven(()),
    )
    result = require_success(antecedent.analyze(_survival_data(), query=query)).survival

    # Counting-process risk sets are (entry, duration], so the entry=2
    # control censor is excluded at t=2 and included by t=3.
    assert result.rmst_control == pytest.approx(3.3125)
    assert result.rmst_treated == pytest.approx(7 / 3)
    assert result.rmst_difference == pytest.approx(7 / 3 - 3.3125)
    assert result.control_survival == pytest.approx((1.0, 1.0, 0.75, 0.5625, 0.5625))
    assert result.treated_survival == pytest.approx((1.0, 0.5, 0.5, 1 / 3, 1 / 3))
    assert "independent_delayed_entry_within_arm" in result.assumptions
    assert result.uncertainty == "point_only_no_interval"
    assert result.support_status == "unsupported_point_utility"


def test_retained_delayed_entry_bootstrap_reports_pointwise_interval():
    rows = []
    for arm in (0, 1):
        for i in range(60):
            entry = 1.0 if i % 3 == 0 else 0.0
            duration = (
                1.0 if entry == 0.0 and i % 7 == 0 else 2.0 if i % (6 if arm else 5) == 0 else 3.0
            )
            rows.append((duration, float(duration < 3.0), float(arm), entry))
    data = pd.DataFrame(rows, columns=("duration", "event", "treated", "entry"))
    query = antecedent.survival.SurvivalOutcome(
        "duration",
        "event",
        "treated",
        3.0,
        randomized=True,
        delayed_entry="entry",
        observation_assumption=IndependentGiven(()),
    )
    prepared = antecedent.prepare(
        data,
        query=query,
        inference=antecedent.Frequentist(bootstrap=299),
        execution=antecedent.Execution(seed=279),
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    section = result.survival
    assert section is not None
    assert section.uncertainty == "subject_stratified_percentile_bootstrap_pointwise_95"
    assert section.rmst_difference_interval is not None
    assert section.survival_at_tau_difference_interval is not None
    assert section.bootstrap_replicates_ok == 299
    assert section.support_status == "unsupported_pointwise_interval"
    loaded = require_success(
        antecedent.load(bytes(outcome.export(artifact_id="left-truncated-survival-bootstrap")))
    )
    # The loaded answer is an immutable record: its sequences are tuples.
    assert tuple(loaded.answer.structured["rmst_difference_interval"]) == tuple(
        section.rmst_difference_interval
    )


def _competing_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "duration": [2, 4, 3, 4, 4, 1, 4, 2, 4],
            "entry": [0, 0, 1, 1.5, 2, 0, 0, 1, 1.5],
            "cause": [1, 0, 2, 0, 0, 2, 0, 1, 0],
            "treated": [0, 0, 0, 0, 0, 1, 1, 1, 1],
        }
    )


def test_delayed_entry_competing_risks_cif_known_truth():
    query = antecedent.survival.CompetingRisksOutcome(
        duration="duration",
        event_cause="cause",
        treatment="treated",
        target_cause=1,
        tau=3,
        randomized=True,
        delayed_entry="entry",
        observation_assumption=IndependentGiven(()),
    )
    result = require_success(antecedent.analyze(_competing_data(), query=query)).survival

    assert result.control_incidence == pytest.approx((0.0, 0.0, 0.25, 0.25))
    assert result.treated_incidence == pytest.approx((0.0, 0.0, 1 / 6, 1 / 6))
    assert result.incidence_difference == pytest.approx(-1 / 12)
    assert "independent_delayed_entry_within_arm" in result.assumptions
    assert result.uncertainty == "point_only_no_interval"
    assert result.support_status == "unsupported_point_utility"


def _family(family: str):
    if family == "survival":
        return (
            antecedent.survival.SurvivalOutcome,
            ("duration", "event", "treated", 4),
            _survival_data(),
        )
    return (
        antecedent.survival.CompetingRisksOutcome,
        ("duration", "cause", "treated", 1, 3),
        _competing_data(),
    )


def _contract_case(family: str, assumption):
    query_type, args, data = _family(family)
    kwargs = {} if assumption is None else {"observation_assumption": assumption}
    return data, query_type(*args, randomized=True, delayed_entry="entry", **kwargs)


def _interval_case(damage):
    data = _survival_data()
    damage(data)
    query = antecedent.survival.SurvivalOutcome(
        "duration",
        "event",
        "treated",
        4,
        randomized=True,
        delayed_entry="entry",
        observation_assumption=IndependentGiven(()),
    )
    return data, query


def _entry_equals_exit(data):
    data.loc[0, "entry"] = data.loc[0, "duration"]


def _negative_entry(data):
    data.loc[0, "entry"] = -0.5


def _unanchored_origin(data):
    data.loc[data["treated"] == 0, "entry"] = 0.25


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (
            lambda: _contract_case("survival", None),
            CausalValueError,
            "explicit IndependentGiven",
        ),
        (
            lambda: _contract_case("survival", IndependentGiven(("z",))),
            CausalValueError,
            "conditional delayed entry is unsupported",
        ),
        (
            lambda: _contract_case("competing", None),
            CausalValueError,
            "explicit IndependentGiven",
        ),
        (
            lambda: _contract_case("competing", IndependentGiven(("z",))),
            CausalValueError,
            "conditional delayed entry is unsupported",
        ),
        (lambda: _interval_case(_entry_equals_exit), CausalUnsupportedError, "earlier than exit"),
        (
            lambda: _interval_case(_negative_entry),
            CausalUnsupportedError,
            "entry times must be finite, nonnegative",
        ),
        (
            lambda: _interval_case(_unanchored_origin),
            CausalUnsupportedError,
            "time-zero entrant in each arm",
        ),
    ],
    ids=[
        "survival-no-assumption",
        "survival-conditional",
        "competing-no-assumption",
        "competing-conditional",
        "entry-not-before-exit",
        "negative-entry",
        "unanchored-origin",
    ],
)
def test_delayed_entry_refuses_an_unsupported_observation_contract_or_invalid_intervals(
    build, error, message
):
    with pytest.raises(error, match=message):
        data, query = build()
        require_success(antecedent.analyze(data, query=query))
