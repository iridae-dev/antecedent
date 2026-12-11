"""Known censoring survival as a matrix, its diagnostics, and its typed refusals."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import antecedent as ant
import numpy as np
import pytest
from antecedent import aio
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success
from antecedent.survival import (
    CompetingRisksOutcome,
    KnownCensoringSurvival,
    SurvivalOutcome,
    estimate_cumulative_incidence_ipcw,
    estimate_survival_ipcw,
)

N = 120
GRID = (0.0, 1.0, 2.0, 3.0)
TAU = 3.0


def _fixture():
    treatment, duration, cause, g = [], [], [], []
    for i in range(N):
        d = (1.0, 1.0, 2.0, 3.0, 3.0)[(i // 2) % 5]
        if d >= TAU or d == 2.0 and (i // 2) % 3 == 0:
            c = 0
        elif (i // 2) % 4 == 0:
            c = 2
        else:
            c = 1
        slope = 0.01 * (i % 5)
        g1 = 0.92 - slope
        g2 = g1 - 0.05 - slope / 2.0
        g3 = g2 - 0.04
        treatment.append(float(i % 2))
        duration.append(d)
        cause.append(float(c))
        g.append([1.0, g1, g2, g3])
    return treatment, duration, cause, np.array(g)


def _table(treatment, duration, cause):
    return {
        "duration": duration,
        "event": [float(c > 0) for c in cause],
        "cause": cause,
        "treatment": treatment,
    }


def _survival_query(known):
    return SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        TAU,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=known,
    )


def _incidence_query(known):
    return CompetingRisksOutcome(
        "duration",
        "cause",
        "treatment",
        target_cause=1,
        tau=TAU,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=known,
    )


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_matrix_form_matches_column_form_and_the_deprecated_diagnostics():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    columns = tuple(f"g{j}" for j in range(len(GRID)))
    column_table = {**table, **{name: g[:, j].tolist() for j, name in enumerate(columns)}}
    by_columns = require_success(
        ant.analyze(
            column_table,
            query=_survival_query(KnownCensoringSurvival(GRID, columns)),
            refute="none",
        )
    ).survival
    by_matrix = require_success(
        ant.analyze(
            table,
            query=_survival_query(KnownCensoringSurvival.from_matrix(GRID, g)),
            refute="none",
        )
    ).survival
    assert by_matrix.control_survival == by_columns.control_survival
    assert by_matrix.treated_survival == by_columns.treated_survival
    assert by_matrix.rmst_difference == by_columns.rmst_difference
    assert by_matrix.minimum_censoring_survival == by_columns.minimum_censoring_survival

    direct_query = SurvivalOutcome("duration", "event", "treatment", TAU, randomized=True)
    with pytest.warns(AntecedentDeprecationWarning, match="estimate_survival_ipcw"):
        direct = estimate_survival_ipcw(
            {**table}, direct_query, times=GRID, censoring_survival=g
        )
    assert by_matrix.minimum_censoring_survival == direct.minimum_censoring_survival
    assert by_matrix.minimum_event_risk_set_control == direct.minimum_event_risk_set_control
    assert by_matrix.minimum_event_risk_set_treated == direct.minimum_event_risk_set_treated


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_cumulative_incidence_matrix_form_reports_the_deprecated_diagnostics():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    compiled = require_success(
        ant.analyze(
            table,
            query=_incidence_query(KnownCensoringSurvival.from_matrix(GRID, g)),
            refute="none",
        )
    ).survival
    direct_query = CompetingRisksOutcome(
        "duration", "cause", "treatment", target_cause=1, tau=TAU, randomized=True
    )
    with pytest.warns(AntecedentDeprecationWarning, match="estimate_cumulative_incidence_ipcw"):
        direct = estimate_cumulative_incidence_ipcw(
            table, direct_query, times=GRID, censoring_survival=g
        )
    assert compiled.incidence_difference == direct.incidence_difference
    assert compiled.minimum_censoring_survival == direct.minimum_censoring_survival
    assert compiled.minimum_event_risk_set_control == direct.minimum_event_risk_set_control
    assert compiled.minimum_event_risk_set_treated == direct.minimum_event_risk_set_treated


def test_a_matrix_works_through_prepare_and_the_async_path():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    query = _survival_query(KnownCensoringSurvival.from_matrix(GRID, g))
    prepared = require_success(ant.prepare(table, query=query, refute="none"))
    estimated = require_success(ant.estimate(prepared)).survival
    awaited = require_success(
        asyncio.run(aio.analyze(table, query=query, refute="none"))
    ).survival
    assert estimated.control_survival == awaited.control_survival
    assert estimated.minimum_censoring_survival == pytest.approx(float(g.min()))


def _same_result(left, right):
    assert left.control_survival == right.control_survival
    assert left.treated_survival == right.treated_survival
    assert left.rmst_difference == right.rmst_difference
    assert left.minimum_censoring_survival == right.minimum_censoring_survival


def test_a_matrix_form_study_rebinds_on_the_same_number_of_rows():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    query = _survival_query(KnownCensoringSurvival.from_matrix(GRID, g))
    prepared = require_success(ant.prepare(table, query=query, refute="none"))
    shifted_duration = [min(TAU, value + 1.0) if value < TAU else value for value in duration]
    fresh_table = _table(treatment[::-1], shifted_duration, cause)
    rebound = ant.rebind(prepared, data=fresh_table)
    by_rebind = require_success(ant.estimate(rebound)).survival
    fresh = require_success(ant.analyze(fresh_table, query=query, refute="none")).survival
    _same_result(by_rebind, fresh)
    original = require_success(ant.estimate(prepared)).survival
    _same_result(original, require_success(ant.analyze(table, query=query, refute="none")).survival)


def test_a_new_matrix_replaces_the_declaration_the_way_any_query_declaration_is_changed():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    query = _survival_query(KnownCensoringSurvival.from_matrix(GRID, g))
    prepared = require_success(ant.prepare(table, query=query, refute="none"))
    other = np.clip(g * 0.97, 0.05, 1.0)
    other[:, 0] = 1.0
    replaced = replace(query, known_censoring=KnownCensoringSurvival.from_matrix(GRID, other))
    reconfigured = ant.reconfigure(prepared, query=replaced)
    by_reconfigure = require_success(ant.estimate(reconfigured)).survival
    fresh = require_success(ant.analyze(table, query=replaced, refute="none")).survival
    _same_result(by_reconfigure, fresh)
    assert by_reconfigure.minimum_censoring_survival != pytest.approx(
        require_success(ant.estimate(prepared)).survival.minimum_censoring_survival
    )


def test_a_matrix_form_study_refuses_a_table_with_another_row_count():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    query = _survival_query(KnownCensoringSurvival.from_matrix(GRID, g))
    prepared = require_success(ant.prepare(table, query=query, refute="none"))
    short = {name: values[:-1] for name, values in table.items()}
    with pytest.raises(CausalUnsupportedError, match="matrix has 120 rows") as refused:
        ant.rebind(prepared, data=short)
    assert refused.value.reason_code == "invalid_argument"
    assert "reconfigure(study, query=...)" in str(refused.value)
    with pytest.raises(CausalUnsupportedError, match="matrix has 120 rows"):
        require_success(ant.analyze(short, query=query, refute="none"))
    resized = replace(query, known_censoring=KnownCensoringSurvival.from_matrix(GRID, g[:-1]))
    fresh = require_success(ant.analyze(short, query=resized, refute="none")).survival
    assert fresh.minimum_censoring_survival == pytest.approx(float(g[:-1].min()))


def test_a_reserved_column_name_in_the_data_is_refused():
    treatment, duration, cause, g = _fixture()
    known = KnownCensoringSurvival.from_matrix(GRID, g)
    table = {**_table(treatment, duration, cause), known.columns[0]: [1.0] * N}
    with pytest.raises(CausalUnsupportedError, match="reserved"):
        require_success(ant.analyze(table, query=_survival_query(known), refute="none"))


def test_matrix_declaration_validates_shape_and_floor_values_at_run_time():
    _, _, _, g = _fixture()
    with pytest.raises(CausalValueError, match="one row per subject"):
        KnownCensoringSurvival.from_matrix(GRID, g[:, :3])
    with pytest.raises(CausalValueError, match="one row per subject"):
        KnownCensoringSurvival.from_matrix(GRID, g[:, 0])
    one = KnownCensoringSurvival.from_matrix(GRID, g)
    same = KnownCensoringSurvival.from_matrix(GRID, g.copy())
    other = KnownCensoringSurvival.from_matrix(GRID, g * 0.99)
    assert one == same
    assert one != other
    assert not one.matrix.flags.writeable


def test_a_censoring_curve_below_the_floor_refuses_as_positivity_violated():
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    bad = g.copy()
    bad[0, 2:] = 0.001
    for query in (
        _survival_query(KnownCensoringSurvival.from_matrix(GRID, bad)),
        _incidence_query(KnownCensoringSurvival.from_matrix(GRID, bad)),
    ):
        with pytest.raises(CausalUnsupportedError, match="positivity floor") as refused:
            require_success(ant.analyze(table, query=query, refute="none"))
        assert refused.value.reason_code == "positivity_violated"


@pytest.mark.parametrize("defect", ["not_starting_at_one", "increasing", "above_one"])
def test_a_malformed_censoring_curve_refuses_as_invalid_argument(defect):
    treatment, duration, cause, g = _fixture()
    table = _table(treatment, duration, cause)
    bad = g.copy()
    if defect == "not_starting_at_one":
        bad[0, 0] = 0.9
    elif defect == "increasing":
        bad[0, 3] = 0.99
    else:
        bad[0, 1] = 1.2
    query = _survival_query(KnownCensoringSurvival.from_matrix(GRID, bad))
    with pytest.raises(CausalUnsupportedError) as refused:
        require_success(ant.analyze(table, query=query, refute="none"))
    assert refused.value.reason_code == "invalid_argument"
