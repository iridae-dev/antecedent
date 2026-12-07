"""Prepared timestamped observations bind survival, sequential and incomplete longitudinal queries.

Survival follow-up and two-decision contrasts are recomputed on equivalent unbound columns, and
incomplete longitudinal histories are checked against hand-computed inverse-probability values and
an exact-cell simulation whose truth is known.
"""

from __future__ import annotations

from dataclasses import replace

import antecedent as ant
import numpy as np
import pandas as pd
import pytest
from antecedent import _reason_details as reason_details
from antecedent.errors import CausalError, CausalValueError
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success
from antecedent.regimes import LongitudinalRegime, SequentialContrast
from antecedent.survival import CompetingRisksOutcome, SurvivalOutcome
from antecedent.temporal_panel import Event, Opportunity, PeriodGrid, prepare_panel

MASK = (1 << 64) - 1


# ---------------------------------------------------------------------------------------------
# Survival and competing-risk follow-up
# ---------------------------------------------------------------------------------------------

# (duration, event cause) per unit; cause 0 is censoring. Hand Kaplan-Meier values are those of
# the unbound survival fixture: RMST(4) is 2.875 for control and 3.5 for treated.
ARMS = {
    "control": [(1, 1), (2, 0), (3, 1), (4, 0)],
    "treated": [(2, 1), (4, 1), (4, 0), (6, 1)],
}


def survival_panel(arms=ARMS, *, source="trial-1", cutoff=18, window=18):
    opportunities, events = [], []
    for arm, rows in arms.items():
        for index, (duration, cause) in enumerate(rows):
            unit = f"{arm}-{index}"
            opportunities.append(Opportunity(unit, 0, 10, window, True, (0, 1)))
            events.append(Event(f"{unit}-a", unit, 0, 10, "assignment", int(arm == "treated")))
            if cause:
                events.append(Event(f"{unit}-e", unit, 0, 10 + duration, "outcome", cause, "death"))
            elif 10 + duration <= cutoff:
                events.append(Event(f"{unit}-c", unit, 0, 10 + duration, "censor", True))
    return prepare_panel(
        opportunities, events, source_snapshot=source, time_origin=0, cutoff=cutoff
    )


def frame(arms=ARMS):
    rows = [
        (duration, cause, int(arm == "treated"))
        for arm, items in arms.items()
        for duration, cause in items
    ]
    return pd.DataFrame(rows, columns=["duration", "event", "assignment"])


def survival_query(**kwargs):
    return SurvivalOutcome(
        "duration",
        "event",
        "assignment",
        tau=kwargs.pop("tau", 4),
        randomized=True,
        observation_assumption=IndependentGiven(()),
        **kwargs,
    )


def test_survival_table_matches_hand_kaplan_meier_and_binds_source_identity():
    panel = survival_panel()
    result = require_success(ant.analyze(panel.survival_table(0, "death"), query=survival_query()))
    estimate = result.survival
    assert estimate.rmst_control == pytest.approx(2.875)
    assert estimate.rmst_treated == pytest.approx(3.5)
    assert estimate.control_survival == pytest.approx((1.0, 0.75, 0.75, 0.375, 0.375))
    assert estimate.treated_survival == pytest.approx((1.0, 1.0, 0.75, 0.75, 0.5))
    unbound = require_success(ant.analyze(frame(), query=survival_query())).survival
    assert unbound.rmst_difference == pytest.approx(estimate.rmst_difference)

    other = require_success(
        ant.analyze(
            survival_panel(source="trial-2").survival_table(0, "death"), query=survival_query()
        )
    )
    assert result.data_snapshot_id == result.study.inspect().data_snapshot_id
    assert result.data_snapshot_id != other.data_snapshot_id
    loaded = require_success(
        ant.load(bytes(result.export()), expected={"data_snapshot_id": result.data_snapshot_id})
    )
    assert loaded.inspect().data_snapshot_id == result.data_snapshot_id


def test_survival_follow_up_is_censored_at_the_cutoff_and_never_beyond_it():
    # The last treated unit's event at time 16 lies after the cutoff 14, so it cannot be
    # prepared; omitting it leaves follow-up event free through the cutoff (duration 4).
    with pytest.raises(CausalValueError, match="cutoff"):
        survival_panel(cutoff=14)
    truncated = {**ARMS, "treated": [(2, 1), (4, 1), (4, 0), (6, 0)]}
    panel = survival_panel(truncated, cutoff=14)
    bound = require_success(ant.analyze(panel.survival_table(0, "death"), query=survival_query()))
    plain = frame({**ARMS, "treated": [(2, 1), (4, 1), (4, 0), (4, 0)]})
    unbound = require_success(ant.analyze(plain, query=survival_query()))
    assert bound.survival.treated_survival == pytest.approx(unbound.survival.treated_survival)
    assert bound.survival.rmst_difference == pytest.approx(unbound.survival.rmst_difference)
    # A horizon past the longest recorded follow-up (here the cutoff minus the decision time,
    # reached by the event-free treated units) refuses.
    with pytest.raises(CausalError, match="longest follow-up") as raised:
        require_success(ant.analyze(panel.survival_table(0, "death"), query=survival_query(tau=5)))
    assert raised.value.detail == reason_details.temporal_panel.SURVIVAL_HORIZON_PAST_FOLLOW_UP
    assert raised.value.reason_code == "invalid_argument"


def test_survival_columns_and_entry_are_bound_to_the_preparation():
    table = survival_panel().survival_table(0, "death")
    swapped = SurvivalOutcome(
        "event",
        "duration",
        "assignment",
        tau=4,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    with pytest.raises(CausalError, match="survival columns do not match") as raised:
        require_success(ant.analyze(table, query=swapped))
    assert raised.value.detail == reason_details.temporal_panel.SURVIVAL_COLUMNS_MISMATCH
    assert raised.value.reason_code == "invalid_argument"


def test_competing_risks_table_matches_the_same_columns_unbound():
    arms = {
        "control": [(1, 1), (2, 2), (3, 1), (4, 0)],
        "treated": [(2, 1), (4, 2), (4, 0), (6, 1)],
    }
    query = CompetingRisksOutcome(
        "duration",
        "event",
        "assignment",
        target_cause=1,
        tau=4,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )
    bound = require_success(
        ant.analyze(survival_panel(arms).survival_table(0, "death"), query=query)
    ).survival
    unbound = require_success(ant.analyze(frame(arms), query=query)).survival
    assert bound.control_incidence == pytest.approx(unbound.control_incidence)
    assert bound.treated_incidence == pytest.approx(unbound.treated_incidence)
    assert bound.incidence_difference == pytest.approx(unbound.incidence_difference)


# ---------------------------------------------------------------------------------------------
# Two-decision sequential contrast
# ---------------------------------------------------------------------------------------------

SUBJECTS = 80


def sequential_columns():
    state = 12345

    def uniform():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        return (state >> 11) / 9007199254740992.0

    rows = []
    for _ in range(SUBJECTS):
        u1, u2, u3, u4, u5 = (uniform() for _ in range(5))
        l0 = 2.0 * u1 - 1.0
        a0 = 1 if u2 < 0.5 + 0.2 * l0 else 0
        l1 = 0.5 * l0 + 0.8 * a0 + (2.0 * u3 - 1.0) * 0.5
        a1 = 1 if u4 < 0.5 + 0.1 * (l1 - 0.4) else 0
        y = 1.0 + 0.5 * l0 + 1.0 * a0 + 1.5 * a1 + 0.4 * l1 + (2.0 * u5 - 1.0)
        rows.append((l0, a0, l1, a1, y))
    return rows


def sequential_panel(rows, *, covariate_time=15):
    opportunities, events = [], []
    for index, (l0, a0, l1, a1, y) in enumerate(rows):
        unit = f"s{index:03}"
        opportunities.append(Opportunity(unit, 0, 10, 19, True, (0, 1)))
        opportunities.append(Opportunity(unit, 1, 20, 29, True, (0, 1)))
        events += [
            Event(f"{unit}-l0", unit, 0, 9, "covariate", l0, "l0"),
            Event(f"{unit}-a0", unit, 0, 10, "assignment", a0),
            Event(f"{unit}-l1", unit, 1, covariate_time, "covariate", l1, "l1"),
            Event(f"{unit}-a1", unit, 1, 20, "assignment", a1),
            Event(f"{unit}-y", unit, 1, 29, "outcome", y, "y"),
        ]
    return prepare_panel(
        opportunities, events, source_snapshot="two-decision", time_origin=0, cutoff=30
    )


def contrast_query(baseline=("l0",), intermediate=("l1",)):
    return SequentialContrast(
        outcome="y",
        first_treatment="first_assignment",
        second_treatment="second_assignment",
        baseline=baseline,
        intermediate=intermediate,
        active=(1, 1),
        control=(0, 0),
        folds=[int(row % 4 in (1, 2)) for row in range(SUBJECTS)],
        min_probability=0.05,
    )


def test_sequential_table_matches_the_unbound_contrast_and_the_pinned_reference():
    rows = sequential_columns()
    panel = sequential_panel(rows)
    table = panel.sequential_table("y", baseline=("l0",), intermediate=("l1",))
    bound = require_success(
        ant.analyze(table, query=contrast_query(), refute="none", execution=ant.Execution(seed=3))
    )
    plain = pd.DataFrame(
        {
            "l0": [r[0] for r in rows],
            "first_assignment": [float(r[1]) for r in rows],
            "l1": [r[2] for r in rows],
            "second_assignment": [float(r[3]) for r in rows],
            "y": [r[4] for r in rows],
        }
    )
    unbound = require_success(
        ant.analyze(plain, query=contrast_query(), refute="none", execution=ant.Execution(seed=3))
    )
    assert bound.sequential_contrast.contrast == pytest.approx(
        unbound.sequential_contrast.contrast, abs=1e-12
    )
    assert abs(bound.sequential_contrast.contrast - 2.230853305140346) < 1e-4
    loaded = require_success(
        ant.load(bytes(bound.export()), expected={"data_snapshot_id": bound.data_snapshot_id})
    )
    assert loaded.inspect().data_snapshot_id == bound.data_snapshot_id


def test_sequential_covariates_must_respect_decision_times():
    rows = sequential_columns()[:8]
    panel = sequential_panel(rows)
    # l1 is observed after the first decision, so it cannot be a baseline covariate.
    with pytest.raises(CausalValueError, match="before the first decision"):
        panel.sequential_table("y", baseline=("l1",))
    table = panel.sequential_table("y", baseline=("l0",), intermediate=("l1",))
    swapped = replace(contrast_query(), baseline=("l1",), intermediate=("l0",), folds=2)
    with pytest.raises(CausalError, match="sequential contrast columns do not match") as raised:
        require_success(ant.analyze(table, query=swapped, refute="none"))
    assert raised.value.detail == reason_details.temporal_panel.SEQUENTIAL_COLUMNS_MISMATCH
    assert raised.value.reason_code == "invalid_argument"
    # A covariate observed before the first decision is not an intermediate one.
    early = sequential_panel(rows, covariate_time=8)
    with pytest.raises(CausalValueError, match="after the first decision"):
        early.sequential_table("y", baseline=("l0",), intermediate=("l1",))


# ---------------------------------------------------------------------------------------------
# Incomplete longitudinal histories
# ---------------------------------------------------------------------------------------------


def one_period_panel(specs, *, retention=True, cutoff=20, window=20):
    """specs: unit -> (action, y or None, censor time or None, retention probability)."""
    opportunities, events = [], []
    for unit, (action, y, censor, probability) in specs.items():
        opportunities.append(Opportunity(unit, 0, 10, window, True, (0, 1)))
        events.append(Event(f"{unit}-a", unit, 0, 10, "assignment", action, probability_one=0.5))
        if retention:
            events.append(Event(f"{unit}-r", unit, 0, 10, "retention", probability))
        if y is not None:
            events.append(Event(f"{unit}-y", unit, 0, 20, "outcome", y, "y"))
        if censor is not None:
            events.append(Event(f"{unit}-c", unit, 0, censor, "censor", True))
    return prepare_panel(
        opportunities, events, source_snapshot="cohort", time_origin=0, cutoff=cutoff
    )


def regime_query(inputs, actions, **kwargs):
    return LongitudinalRegime(
        outcome="y",
        treatment_history=inputs.treatment_history,
        actions=actions,
        treatment_probabilities=inputs.treatment_probabilities,
        subject_ids=inputs.subject_ids,
        censoring_probabilities=inputs.censoring_probabilities,
        outcome_observed=inputs.outcome_observed,
        **kwargs,
    )


SMALL = {
    "u1": (1, 4.0, None, 0.5),
    "u2": (1, 2.0, None, 0.5),
    "u3": (1, None, 15, 0.5),
    "u4": (0, 10.0, None, 0.5),
}


def test_censored_subject_is_inverse_probability_weighted_to_the_hand_value():
    panel = one_period_panel(SMALL)
    inputs = panel.longitudinal_inputs("y")
    assert inputs.outcome_observed == (True, True, False, True)
    assert inputs.outcome_status == ("observed", "observed", "censored", "observed")
    assert inputs.censoring_probabilities == ((0.5,), (0.5,), (0.5,), (0.5,))
    query = regime_query(inputs, [True])
    result = require_success(ant.analyze(panel.longitudinal_table("y"), query=query))
    # Units u1 and u2 follow the regime and are observed, each weighted by 1 / (0.5 * 0.5):
    # (4 + 2) / 0.25 / 4 units = 6.
    assert result.longitudinal_regime.value == pytest.approx(6.0)
    assert result.longitudinal_regime.matched_observed_fraction == pytest.approx(0.5)
    assert result.data_snapshot_id == result.study.inspect().data_snapshot_id
    loaded = require_success(
        ant.load(bytes(result.export()), expected={"data_snapshot_id": result.data_snapshot_id})
    )
    assert loaded.inspect().data_snapshot_id == result.data_snapshot_id


def test_observation_process_is_bound_to_the_preparation():
    panel = one_period_panel(SMALL)
    inputs = panel.longitudinal_inputs("y")
    table = panel.longitudinal_table("y")
    query = regime_query(inputs, [True])
    for altered in (
        replace(query, outcome_observed=(True, True, True, True)),
        replace(query, censoring_probabilities=((0.5,), (0.5,), (0.5,), (0.9,))),
        replace(query, censoring_probabilities=((1.0,),) * 4),
    ):
        with pytest.raises(CausalError, match="longitudinal histories do not match") as raised:
            require_success(ant.analyze(table, query=altered))
        assert raised.value.detail == reason_details.temporal_panel.LONGITUDINAL_HISTORIES_MISMATCH
    # A table bound before any censoring was declared cannot carry a censoring claim.
    complete = one_period_panel({k: v for k, v in SMALL.items() if k != "u3"}, retention=False)
    complete_inputs = complete.longitudinal_inputs("y")
    assert complete_inputs.outcome_observed == (True, True, True)
    with pytest.raises(CausalError, match="longitudinal histories do not match") as raised:
        require_success(
            ant.analyze(
                complete.study_table(0, "y"),
                query=replace(
                    regime_query(complete_inputs, [True]),
                    censoring_probabilities=((0.5,),) * 3,
                ),
            )
        )
    assert raised.value.detail == reason_details.temporal_panel.LONGITUDINAL_HISTORIES_MISMATCH


def exact_cell_panel(per_cell):
    """``y = 1 + 2A + 3L`` with balanced noise of plus or minus one half, declared retention 0.9
    for ``L = 1`` and 0.3 for ``L = 0``, and exactly nine tenths and three tenths of each cell
    retained. The truth ``E[Y(1)]`` is 4.5."""
    opportunities, events = [], []
    for level in (1, 0):
        probability = 0.9 if level else 0.3
        kept = per_cell * 9 // 10 if level else per_cell * 3 // 10
        for action in (0, 1):
            for index in range(per_cell):
                unit = f"L{level}A{action}-{index:03d}"
                opportunities.append(Opportunity(unit, 0, 10, 20, True, (0, 1)))
                events += [
                    Event(f"{unit}-a", unit, 0, 10, "assignment", action, probability_one=0.5),
                    Event(f"{unit}-r", unit, 0, 10, "retention", probability),
                ]
                if index < kept:
                    noise = 0.5 if index % 2 else -0.5
                    y = 1.0 + 2.0 * action + 3.0 * level + noise
                    events.append(Event(f"{unit}-y", unit, 0, 20, "outcome", y, "y"))
                else:
                    events.append(Event(f"{unit}-c", unit, 0, 15, "censor", True))
    return prepare_panel(opportunities, events, source_snapshot="cohort", time_origin=0, cutoff=20)


def test_retention_weighted_value_and_interval_flow_from_a_prepared_panel_to_the_hand_scores():
    per_cell = 140
    panel = exact_cell_panel(per_cell)
    inputs = panel.longitudinal_inputs("y")
    n = 4 * per_cell
    assert len(inputs.subject_ids) == n
    result = require_success(
        ant.analyze(panel.longitudinal_table("y"), query=regime_query(inputs, [True]))
    )
    fit = result.longitudinal_regime
    # Observed regime-following subjects score y / (0.5 * retention); everyone else scores zero.
    # 126 / 2 subjects at L = 1 sit at 5.5 and 6.5, 42 / 2 at L = 0 sit at 2.5 and 3.5.
    sum_squares = 63 * (5.5**2 + 6.5**2) / 0.45**2 + 21 * (2.5**2 + 3.5**2) / 0.15**2
    value = (63 * (5.5 + 6.5) / 0.45 + 21 * (2.5 + 3.5) / 0.15) / n
    assert fit.value == pytest.approx(4.5, abs=1e-9) and value == pytest.approx(4.5, abs=1e-9)
    hand_se = ((sum_squares - n * 4.5**2) / (n * (n - 1))) ** 0.5
    assert fit.value_standard_error == pytest.approx(hand_se, abs=1e-12)
    low, high = fit.value_interval_95
    assert low == pytest.approx(4.5 - 1.959963984540054 * hand_se, abs=1e-9)
    assert high == pytest.approx(4.5 + 1.959963984540054 * hand_se, abs=1e-9)
    assert fit.support_status == "supported"
    # The share of subjects that follow the regime and are observed.
    assert fit.matched_observed_fraction == pytest.approx((126 + 42) / n)


def test_no_action_failed_delivery_and_unobserved_outcome_stay_distinct():
    opportunities = [Opportunity(u, 0, 10, 20, True, (0, 1)) for u in ("a", "b", "c", "d")]
    events = []
    for unit, action in (("a", 0), ("b", 1), ("c", 1), ("d", 1)):
        events += [
            Event(f"{unit}-a", unit, 0, 10, "assignment", action, probability_one=0.5),
            Event(f"{unit}-r", unit, 0, 10, "retention", 0.5),
        ]
    events += [
        Event("b-d", "b", 0, 11, "delivery", False),
        Event("c-d", "c", 0, 11, "delivery", True),
        Event("a-y", "a", 0, 20, "outcome", 1.0, "y"),
        Event("b-y", "b", 0, 20, "outcome", 2.0, "y"),
        Event("c-y", "c", 0, 20, "outcome", 3.0, "y"),
    ]
    panel = prepare_panel(opportunities, events, source_snapshot="cohort", time_origin=0, cutoff=20)
    inputs = panel.longitudinal_inputs("y")
    assert inputs.action_status == (
        ("no_action",),
        ("failed_delivery",),
        ("delivered",),
        ("delivery_unrecorded",),
    )
    assert inputs.outcome_status == ("observed", "observed", "observed", "unobserved")
    assert inputs.outcome_observed == (True, True, True, False)
    # The same window still open at the cutoff is pending, not a missing outcome.
    open_window = prepare_panel(
        [replace(o, outcome_end=30) for o in opportunities],
        events,
        source_snapshot="cohort",
        time_origin=0,
        cutoff=20,
    )
    with pytest.raises(CausalValueError, match="pending"):
        open_window.longitudinal_inputs("y")


def test_informative_censoring_requires_a_declared_censoring_model():
    undeclared = one_period_panel(SMALL, retention=False)
    with pytest.raises(CausalValueError, match="declared retention model"):
        undeclared.longitudinal_inputs("y")
    partial = dict(SMALL)
    opportunities = [Opportunity(u, 0, 10, 20, True, (0, 1)) for u in partial]
    events = []
    for unit, (action, y, censor, probability) in partial.items():
        events.append(Event(f"{unit}-a", unit, 0, 10, "assignment", action, probability_one=0.5))
        if unit != "u2":
            events.append(Event(f"{unit}-r", unit, 0, 10, "retention", probability))
        if y is not None:
            events.append(Event(f"{unit}-y", unit, 0, 20, "outcome", y, "y"))
        if censor is not None:
            events.append(Event(f"{unit}-c", unit, 0, censor, "censor", True))
    panel = prepare_panel(opportunities, events, source_snapshot="s", time_origin=0, cutoff=20)
    with pytest.raises(CausalValueError, match="must declare retention"):
        panel.longitudinal_inputs("y")
    with pytest.raises(CausalValueError, match="retention must be a probability"):
        one_period_panel({"u1": (1, 4.0, None, 0.0)})


def two_period_specs():
    """(history, retention per period, outcome or censor period) for four subjects."""
    return {
        "s0": ((1, 1), (0.5, 0.5), 8.0, None),
        "s1": ((1, 1), (0.5,), None, 0),
        "s2": ((1, 0), (0.5, 0.5), 2.0, None),
        "s3": ((1, 1), (0.5, 0.5), 4.0, None),
    }


def two_period_panel(**kwargs):
    opportunities, events = [], []
    for unit, (history, retention, y, censored_at) in two_period_specs().items():
        for period in (0, 1):
            decision = 10 + 10 * period
            opportunities.append(Opportunity(unit, period, decision, decision + 9, True, (0, 1)))
            if censored_at is not None and period > censored_at:
                continue
            events += [
                Event(
                    f"{unit}-a{period}",
                    unit,
                    period,
                    decision,
                    "assignment",
                    history[period],
                    probability_one=0.5,
                ),
                Event(f"{unit}-r{period}", unit, period, decision, "retention", retention[period]),
            ]
        if y is not None:
            events.append(Event(f"{unit}-y", unit, 1, 29, "outcome", y, "y"))
        if censored_at is not None:
            events.append(Event(f"{unit}-c", unit, censored_at, 15, "censor", True))
    return prepare_panel(
        opportunities, events, source_snapshot="two-period", time_origin=0, cutoff=30, **kwargs
    )


def test_two_period_dropout_carries_placeholders_that_no_weight_reads():
    panel = two_period_panel()
    inputs = panel.longitudinal_inputs("y")
    assert inputs.outcome_status == ("observed", "censored", "observed", "observed")
    assert inputs.action_status[1] == ("delivery_unrecorded", "after_censoring")
    assert inputs.observation_history[1] == (True, False)
    query = regime_query(inputs, [True, True])
    result = require_success(ant.analyze(panel.longitudinal_table("y"), query=query))
    # s0 and s3 follow the regime and are observed; each has weight 1 / (0.5 * 0.5) ** 2 = 16.
    assert result.longitudinal_regime.value == pytest.approx((16 * 8.0 + 16 * 4.0) / 4)
    # Events recorded after a subject's censoring contradict the censoring.
    opportunities = [Opportunity("s", p, 10 + 10 * p, 19 + 10 * p, True, (0, 1)) for p in (0, 1)]
    events = [
        Event("s-a0", "s", 0, 10, "assignment", 1, probability_one=0.5),
        Event("s-r0", "s", 0, 10, "retention", 0.5),
        Event("s-c", "s", 0, 15, "censor", True),
        Event("s-a1", "s", 1, 20, "assignment", 1, probability_one=0.5),
        Event("s-r1", "s", 1, 20, "retention", 0.5),
    ]
    contradictory = prepare_panel(
        opportunities, events, source_snapshot="s", time_origin=0, cutoff=30
    )
    with pytest.raises(CausalValueError, match="after censoring"):
        contradictory.longitudinal_inputs("y")


def test_irregular_times_need_a_declared_period_grid():
    def build(grid=None, shift=2):
        opportunities = [
            Opportunity("a", 0, 10, 20, True, (0, 1)),
            Opportunity("b", 0, 10 + shift, 20, True, (0, 1)),
        ]
        events = []
        for unit, decision, y in (("a", 10, 4.0), ("b", 10 + shift, 2.0)):
            events += [
                Event(f"{unit}-a", unit, 0, decision, "assignment", 1, probability_one=0.5),
                Event(f"{unit}-y", unit, 0, 20, "outcome", y, "y"),
            ]
        return prepare_panel(
            opportunities,
            events,
            source_snapshot="s",
            time_origin=0,
            cutoff=20,
            period_grid=grid,
        )

    # Complete histories keep working without a grid; only incomplete ones need it.
    assert build().longitudinal_inputs("y").outcome_observed == (True, True)
    grid = PeriodGrid((10,), (20,), tolerance=2)
    panel = build(grid)
    result = require_success(
        ant.analyze(
            panel.study_table(0, "y"),
            query=regime_query(panel.longitudinal_inputs("y"), [True]),
        )
    )
    assert result.longitudinal_regime.value == pytest.approx((4.0 + 2.0) / 0.5 / 2)
    assert build(grid).identity != build().identity
    with pytest.raises(CausalValueError, match="outside the declared period_grid"):
        build(PeriodGrid((10,), (20,), tolerance=1))


def eligibility_panel(determined_at):
    opportunities, events = [], []
    for unit, second_eligible in (("a", True), ("b", True), ("late", False)):
        for period in (0, 1):
            decision = 10 + 10 * period
            eligible = period == 0 or second_eligible
            opportunities.append(
                Opportunity(
                    unit,
                    period,
                    decision,
                    decision + 9,
                    eligible,
                    (0, 1),
                    eligibility_determined_at=None if eligible else determined_at,
                )
            )
            if eligible:
                events.append(
                    Event(
                        f"{unit}-a{period}",
                        unit,
                        period,
                        decision,
                        "assignment",
                        1,
                        probability_one=0.5,
                    )
                )
        last = 1 if second_eligible else 0
        events.append(Event(f"{unit}-y", unit, last, 19 + 10 * last, "outcome", 3.0, "y"))
    return prepare_panel(opportunities, events, source_snapshot="s", time_origin=0, cutoff=30)


def test_eligibility_changes_must_be_fixed_by_baseline_information():
    with pytest.raises(CausalValueError, match="post-baseline"):
        eligibility_panel(None).longitudinal_inputs("y")
    with pytest.raises(CausalValueError, match="post-baseline"):
        eligibility_panel(15).longitudinal_inputs("y")
    with pytest.raises(CausalValueError, match="no later than decision_time"):
        eligibility_panel(25)
    inputs = eligibility_panel(9).longitudinal_inputs("y")
    assert inputs.subject_ids == ("a", "b")
    assert inputs.excluded_units == (
        (
            "late",
            "eligibility fixed by baseline information excludes the unit from the target "
            "population",
        ),
    )


def test_exact_cell_simulation_recovers_truth_where_complete_case_is_biased():
    # L is a baseline covariate that raises both the outcome and the chance of staying observed.
    # y = 1 + 2 A + 3 L (+/- 0.5 in balanced pairs), A is randomized with probability 0.5, and
    # the probability of remaining observed is 0.9 for L = 1 and 0.3 for L = 0, so
    # E[Y(1)] = 1 + 2 + 3 * 0.5 = 4.5. Cells of 100 units retain exactly 90 and 30 units.
    specs = {}
    for level, keep in ((1, 90), (0, 30)):
        for action in (0, 1):
            for index in range(100):
                unit = f"L{level}-A{action}-{index:03}"
                retained = index < keep
                noise = 0.5 if index % 2 else -0.5
                y = 1.0 + 2.0 * action + 3.0 * level + noise
                specs[unit] = (
                    action,
                    y if retained else None,
                    None if retained else 15,
                    0.9 if level else 0.3,
                )
    panel = one_period_panel(specs)
    inputs = panel.longitudinal_inputs("y")
    table = panel.longitudinal_table("y")
    weighted = require_success(ant.analyze(table, query=regime_query(inputs, [True])))
    assert weighted.longitudinal_regime.value == pytest.approx(4.5, abs=1e-9)

    treated = [
        (outcome, observed)
        for history, outcome, observed in zip(
            inputs.treatment_history, inputs.outcomes, inputs.outcome_observed, strict=True
        )
        if history == (1,)
    ]
    complete_case = float(np.mean([y for y, observed in treated if observed]))
    assert complete_case == pytest.approx(5.25)
    assert abs(complete_case - 4.5) > 0.5
    # The same histories without the censoring correction (retention set to 1) are also biased;
    # that unbound call is outside the prepared binding by construction.
    uncorrected = require_success(
        ant.analyze(
            {"y": inputs.outcomes},
            query=replace(
                regime_query(inputs, [True]), censoring_probabilities=((1.0,),) * len(specs)
            ),
        )
    )
    assert abs(uncorrected.longitudinal_regime.value - 4.5) > 0.5
