"""Bounded preparation preserves event identity, timing and missingness."""

from dataclasses import replace

import pytest
from antecedent.errors import CausalValueError
from antecedent.temporal_panel import Event, Opportunity, prepare_panel


def fixture():
    opportunities = [Opportunity(u, 0, 10, 20, True, (0, 1)) for u in ("a", "b")]
    events = [
        Event("a-x", "a", 0, 9, "covariate", 2.0, "x"),
        Event("a-a", "a", 0, 10, "assignment", 1, probability_one=0.5),
        Event("a-d", "a", 0, 11, "delivery", False),
        Event("a-y", "a", 0, 20, "outcome", 4.0, "y"),
        Event("b-x", "b", 0, 9, "covariate", 1.0, "x"),
        Event("b-a", "b", 0, 10, "assignment", 0, probability_one=0.5),
        Event("b-y", "b", 0, 20, "outcome", 2.0, "y"),
    ]
    return opportunities, events


def prepare(opportunities, events, **kwargs):
    return prepare_panel(
        opportunities, events, source_snapshot="snapshot-1", time_origin=0, cutoff=20, **kwargs
    )


def test_composable_rows_and_complete_query_inputs_preserve_assignment_and_failed_delivery():
    opportunities, events = fixture()
    panel = prepare(opportunities, events)
    assert panel.rows[0].assignment == 1 and panel.rows[0].delivery is False
    assert panel.rows[1].assignment == 0 and panel.rows[1].delivery is None
    assert panel.study_columns(0, "y", covariates=("x",)) == {
        "assignment": (1.0, 0.0),
        "y": (4.0, 2.0),
        "x": (2.0, 1.0),
    }
    inputs = panel.longitudinal_inputs("y")
    assert inputs.subject_ids == ("a", "b")
    assert inputs.treatment_history == ((1,), (0,))
    assert inputs.treatment_probabilities == ((0.5,), (0.5,))
    assert inputs.outcomes == (4.0, 2.0)
    from antecedent.regimes import LongitudinalRegime

    query = LongitudinalRegime(
        outcome="y",
        treatment_history=inputs.treatment_history,
        actions=[True],
        treatment_probabilities=inputs.treatment_probabilities,
        subject_ids=inputs.subject_ids,
    )
    assert tuple(query.subject_ids) == inputs.subject_ids
    import antecedent as ant
    from antecedent.outcomes import require_success

    result = require_success(ant.analyze({"y": inputs.outcomes}, query=query))
    assert result.longitudinal_regime.value == pytest.approx(4.0)
    assert len(panel.events) == len(events)


def test_identity_is_order_invariant_and_binds_all_source_details():
    opportunities, events = fixture()
    panel = prepare(opportunities, events)
    assert prepare(opportunities[::-1], events[::-1]).identity == panel.identity
    assert (
        prepare(opportunities, [replace(events[0], event_id="new"), *events[1:]]).identity
        != panel.identity
    )
    assert (
        prepare_panel(
            opportunities, events, source_snapshot="other", time_origin=0, cutoff=20
        ).identity
        != panel.identity
    )
    assert (
        prepare_panel(
            opportunities, events, source_snapshot="snapshot-1", time_origin=0, cutoff=21
        ).identity
        != panel.identity
    )


def test_missingness_remains_visible_and_never_implicitly_filtered():
    opportunities, events = fixture()
    panel = prepare(opportunities, [event for event in events if event.event_id != "b-y"])
    assert panel.rows[1].outcomes == ()
    with pytest.raises(CausalValueError, match="unobserved"):
        panel.longitudinal_inputs("y")
    with pytest.raises(CausalValueError, match="all be observed"):
        panel.study_columns(0, "y", covariates=("x",))


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda e: e + [e[0]], "duplicate event identity"),
        (lambda e: e + [replace(e[0], event_id="other")], "duplicate events"),
        (lambda e: [replace(e[0], time=10), *e[1:]], "before decision"),
        (lambda e: [*e[:-1], replace(e[-1], time=21)], "cutoff"),
        (lambda e: [*e[:2], replace(e[2], time=20), *e[3:]], "cannot tie"),
        (lambda e: [*e[:2], replace(e[2], unit_id="b"), *e[3:5], *e[6:]], "prior assignment"),
    ],
)
def test_refuses_ambiguous_or_leaking_events(mutation, message):
    opportunities, events = fixture()
    with pytest.raises(CausalValueError, match=message):
        prepare(opportunities, mutation(events))


def test_rejects_repeated_opportunities_and_inconsistent_probability():
    opportunities, events = fixture()
    with pytest.raises(CausalValueError, match="duplicate unit-period"):
        prepare([*opportunities, opportunities[0]], events)
    with pytest.raises(CausalValueError, match="probability conflicts"):
        prepare([replace(opportunities[0], alternatives=(1,)), opportunities[1]], events)


def test_deterministic_actions_remain_preparable_without_claiming_positivity():
    opportunities, events = fixture()
    opportunities[0] = replace(opportunities[0], alternatives=(1,))
    events[1] = replace(events[1], probability_one=1.0)
    panel = prepare(opportunities, events)
    assert panel.rows[0].probability_one == 1.0
    assert panel.study_columns(0, "y")["assignment"] == (1.0, 0.0)


def test_observational_columns_do_not_require_known_assignment_probabilities():
    opportunities, events = fixture()
    events[1] = replace(events[1], probability_one=None)
    panel = prepare(opportunities, events)
    assert panel.study_columns(0, "y")["y"] == (4.0, 2.0)
    with pytest.raises(CausalValueError, match="known probabilities"):
        panel.longitudinal_inputs("y")


def test_bounds_and_temporal_declaration_refuse_invalid_requests():
    opportunities, events = fixture()
    with pytest.raises(CausalValueError, match="bounds exceeded"):
        prepare(opportunities * 50_001, ())
    with pytest.raises(CausalValueError, match="cutoff must not precede"):
        prepare_panel(opportunities[:1], (), source_snapshot="s", time_origin=5, cutoff=4)


def test_categorical_assignment_and_delivery_are_not_binary_or_action_one():
    opportunities, events = fixture()
    opportunities = [replace(o, alternatives=("none", "email", "sms")) for o in opportunities]
    events[1] = replace(events[1], value="email", probability_one=None)
    events[2] = replace(events[2], value=True)
    events[5] = replace(events[5], value="none", probability_one=None)
    panel = prepare(opportunities, events)
    assert panel.rows[0].assignment == "email" and panel.rows[0].delivery is True
    assert panel.study_columns(0, "y")["assignment"] == ("email", "none")
    with pytest.raises(CausalValueError, match="binary integer"):
        panel.longitudinal_inputs("y")
    mixed = [opportunities[0], replace(opportunities[1], alternatives=(0, 1))]
    with pytest.raises(CausalValueError, match="same action type"):
        prepare(mixed, events)
    with pytest.raises(CausalValueError, match="integer or string"):
        prepare([replace(opportunities[0], alternatives=(True,)), opportunities[1]], events)


def test_censoring_pending_and_unobserved_are_distinct():
    opportunities, events = fixture()
    events = [e for e in events if e.kind != "outcome"]
    censored = Event("a-c", "a", 0, 12, "censor", True)
    opportunities[1] = replace(opportunities[1], outcome_end=30)
    panel = prepare(opportunities, [*events, censored])
    assert panel.rows[0].outcome_status("y") == "censored"
    assert panel.rows[1].outcome_status("y") == "pending"
    later = prepare_panel(
        opportunities, [*events, censored], source_snapshot="snapshot-1", time_origin=0, cutoff=30
    )
    assert later.rows[1].outcome_status("y") == "unobserved"
    with pytest.raises(CausalValueError, match="at or after censoring"):
        prepare(opportunities, [*events, censored, Event("a-y", "a", 0, 12, "outcome", 1, "y")])


def test_period_projection_uses_period_specific_eligibility():
    opportunities, events = fixture()
    opportunities.append(Opportunity("c", 1, 25, 30, True, (0, 1)))
    panel = prepare_panel(
        opportunities, events, source_snapshot="snapshot-1", time_origin=0, cutoff=25
    )
    assert panel.study_columns(0, "y")["y"] == (4.0, 2.0)
    with pytest.raises(CausalValueError, match="contiguous periods"):
        panel.longitudinal_inputs("y")


def test_bound_table_snapshot_and_replay_bind_source_and_preparation_identity():
    import antecedent as ant
    from antecedent.errors import CausalSerializationError
    from antecedent.outcomes import require_success

    opportunities = []
    events = []
    for i in range(32):
        unit = f"unit-{i:02}"
        action = i % 2
        opportunities.append(Opportunity(unit, 0, 10, 20, True, (0, 1)))
        events.extend(
            (
                Event(f"{unit}-a", unit, 0, 10, "assignment", action),
                Event(f"{unit}-y", unit, 0, 20, "outcome", 2 * action + (i % 3) * 0.1, "y"),
            )
        )

    def panel(source, cutoff=20):
        return prepare_panel(
            opportunities, events, source_snapshot=source, time_origin=0, cutoff=cutoff
        )

    def analyze(value):
        return require_success(
            ant.analyze(
                value.study_table(0, "y"),
                graph=[("assignment", "y")],
                query=ant.AverageEffect("assignment", "y"),
                inference=ant.Frequentist(bootstrap=0),
                refute="none",
            )
        )

    a, b, policy = panel("source-a"), panel("source-b"), panel("source-a", cutoff=21)
    first, same, other, changed_policy = (
        analyze(a),
        analyze(panel("source-a")),
        analyze(b),
        analyze(policy),
    )
    assert first.data_snapshot_id == same.data_snapshot_id
    assert (
        len({first.data_snapshot_id, other.data_snapshot_id, changed_policy.data_snapshot_id}) == 3
    )
    assert first.study.inspect().data_snapshot_id == first.data_snapshot_id
    artifact = bytes(first.export())
    replay = require_success(
        ant.load(artifact, replay=True, expected={"data_snapshot_id": first.data_snapshot_id})
    )
    assert replay.inspect().data_snapshot_id == first.data_snapshot_id
    with pytest.raises(CausalSerializationError, match="expected data_snapshot_id differs"):
        require_success(ant.load(artifact, expected={"data_snapshot_id": other.data_snapshot_id}))


def test_bound_longitudinal_inputs_replay_and_refuse_changed_histories():
    import antecedent as ant
    from antecedent.errors import CausalError
    from antecedent.outcomes import require_success
    from antecedent.regimes import LongitudinalRegime

    opportunities, events = fixture()
    panel = prepare(opportunities, events)
    inputs = panel.longitudinal_inputs("y")
    query = LongitudinalRegime(
        outcome="y",
        treatment_history=inputs.treatment_history,
        actions=[True],
        treatment_probabilities=inputs.treatment_probabilities,
        subject_ids=inputs.subject_ids,
    )
    table = panel.study_table(0, "y")
    result = require_success(ant.analyze(table, query=query))
    assert result.longitudinal_regime.value == pytest.approx(4.0)
    assert result.data_snapshot_id == result.study.inspect().data_snapshot_id
    encoded = bytes(result.export())
    loaded = require_success(
        ant.load(encoded, expected={"data_snapshot_id": result.data_snapshot_id})
    )
    assert loaded.inspect().data_snapshot_id == result.data_snapshot_id

    for altered in (
        replace(query, treatment_history=((0,), (0,))),
        replace(query, treatment_probabilities=((0.6,), (0.5,))),
        replace(query, subject_ids=("b", "a")),
        replace(query, outcome="assignment"),
        replace(query, outcome_observed=(False, True)),
        replace(query, censoring_probabilities=((0.5,), (1.0,))),
    ):
        with pytest.raises(CausalError, match="longitudinal histories do not match"):
            require_success(ant.analyze(table, query=altered))


def test_bound_longitudinal_query_rejects_histories_from_other_preparation():
    import antecedent as ant
    from antecedent.errors import CausalError
    from antecedent.outcomes import require_success
    from antecedent.regimes import LongitudinalRegime

    opportunities, events = fixture()
    original = prepare(opportunities, events)
    changed_events = [replace(e, probability_one=0.6) if e.event_id == "a-a" else e for e in events]
    different = prepare_panel(
        opportunities, changed_events, source_snapshot="other", time_origin=0, cutoff=20
    )
    a, b = original.longitudinal_inputs("y"), different.longitudinal_inputs("y")
    assert a.outcomes == b.outcomes and a.treatment_history == b.treatment_history
    wrong = LongitudinalRegime(
        outcome="y",
        treatment_history=a.treatment_history,
        actions=[True],
        treatment_probabilities=a.treatment_probabilities,
        subject_ids=a.subject_ids,
    )
    with pytest.raises(CausalError, match="longitudinal histories do not match"):
        require_success(ant.analyze(different.study_table(0, "y"), query=wrong))


def test_two_period_bound_longitudinal_history_uses_each_actual_event():
    import antecedent as ant
    from antecedent.errors import CausalError
    from antecedent.outcomes import require_success
    from antecedent.regimes import LongitudinalRegime

    opportunities, events = [], []
    for i, history in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        unit = f"subject-{i}"
        for period, assignment in enumerate(history):
            decision = 10 + 10 * period
            opportunities.append(Opportunity(unit, period, decision, decision + 9, True, (0, 1)))
            events.append(
                Event(
                    f"{unit}-a{period}",
                    unit,
                    period,
                    decision,
                    "assignment",
                    assignment,
                    probability_one=0.5,
                )
            )
        events.append(
            Event(f"{unit}-y", unit, 1, 29, "outcome", 4.0 if history == (1, 1) else 0.0, "y")
        )
    panel = prepare_panel(
        opportunities, events, source_snapshot="two-period", time_origin=0, cutoff=30
    )
    inputs = panel.longitudinal_inputs("y")
    query = LongitudinalRegime(
        outcome="y",
        treatment_history=inputs.treatment_history,
        actions=[True, True],
        treatment_probabilities=inputs.treatment_probabilities,
        subject_ids=inputs.subject_ids,
    )
    result = require_success(ant.analyze(panel.study_table(1, "y"), query=query))
    assert result.longitudinal_regime.value == pytest.approx(4.0)
    altered = [list(row) for row in inputs.treatment_probabilities]
    altered[0][0] = 0.6
    with pytest.raises(CausalError, match="longitudinal histories do not match"):
        require_success(
            ant.analyze(
                panel.study_table(1, "y"), query=replace(query, treatment_probabilities=altered)
            )
        )


def test_fitted_longitudinal_baseline_must_predate_first_decision():
    import antecedent as ant
    from antecedent.errors import CausalError
    from antecedent.outcomes import require_success
    from antecedent.regimes import FittedRegimeQ, LongitudinalRegime

    opportunities, events, folds = [], [], []
    for i in range(256):
        unit = f"subject-{i:03}"
        index = i // 16 * 16 + (i % 2) * 8 + i // 2 % 8
        history = (index & 1, (index >> 1) & 1)
        baseline = (index >> 2) & 1
        folds.append(i % 2)
        for period, assignment in enumerate(history):
            decision = 10 + 10 * period
            opportunities.append(Opportunity(unit, period, decision, decision + 9, True, (0, 1)))
            events.append(
                Event(
                    f"{unit}-a{period}",
                    unit,
                    period,
                    decision,
                    "assignment",
                    assignment,
                    probability_one=0.5,
                )
            )
        events.append(Event(f"{unit}-x", unit, 1, 9, "covariate", float(baseline), "baseline"))
        events.append(
            Event(
                f"{unit}-y",
                unit,
                1,
                29,
                "outcome",
                1.0 + history[0] + 2.0 * history[1] + 3.0 * baseline,
                "y",
            )
        )

    def panel(records):
        return prepare_panel(
            opportunities, records, source_snapshot="baseline-fixture", time_origin=0, cutoff=30
        )

    early = panel(events)
    inputs = early.longitudinal_inputs("y")
    query = LongitudinalRegime(
        outcome="y",
        method="fitted_g_formula",
        fitted_q=FittedRegimeQ("baseline", bootstrap_replicates=99),
        treatment_history=inputs.treatment_history,
        actions=[True, True],
        treatment_probabilities=inputs.treatment_probabilities,
        subject_ids=inputs.subject_ids,
        fold_ids=folds,
    )
    result = require_success(
        ant.analyze(early.study_table(1, "y", covariates=("baseline",)), query=query)
    )
    assert result.longitudinal_regime.value == pytest.approx(5.5)
    loaded = require_success(
        ant.load(bytes(result.export()), expected={"data_snapshot_id": result.data_snapshot_id})
    )
    assert loaded.inspect().data_snapshot_id == result.data_snapshot_id
    late = panel([replace(e, time=19) if e.kind == "covariate" else e for e in events])
    with pytest.raises(CausalError, match="baseline must be observed before the first decision"):
        require_success(
            ant.analyze(late.study_table(1, "y", covariates=("baseline",)), query=query)
        )
