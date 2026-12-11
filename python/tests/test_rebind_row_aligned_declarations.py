"""Row-aligned declarations behave the same way under rebind in every query family.

Rebinding replaces the observations and keeps every declaration, query included. A row-aligned
array held on the query is reused when the new table has the same number of rows; a table with
another number of rows is refused with one typed refusal; a declaration is replaced with
``reconfigure(study, query=...)`` on the same rows.
"""

from __future__ import annotations

from typing import Any

import antecedent as ant
import numpy as np
import pytest
from antecedent import policy, regimes
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.interference import BernoulliAssignment
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success
from antecedent.survival import KnownCensoringSurvival, SurvivalOutcome


def _assert_row_refusal(error: pytest.ExceptionInfo[CausalUnsupportedError]) -> None:
    assert error.value.reason_code == "invalid_argument"
    assert "reconfigure(study, query=...)" in str(error.value)
    assert "prepare a new study" in str(error.value)
    assert isinstance(error.value, CausalValueError)


def _refused_on_other_row_counts(study: Any, short: dict[str, Any]) -> None:
    with pytest.raises(CausalUnsupportedError) as by_rebind:
        ant.rebind(study, data=short)
    _assert_row_refusal(by_rebind)


# -- longitudinal regime ---------------------------------------------------------------------


def _regime_query(probabilities: float = 0.5) -> regimes.LongitudinalRegime:
    return regimes.LongitudinalRegime(
        outcome="y",
        treatment_history=[[True, True], [True, False], [False, True], [False, False]],
        actions=[True, True],
        treatment_probabilities=[[probabilities, probabilities]] * 4,
        subject_ids=["a", "b", "c", "d"],
    )


def test_regime_rebind_on_the_same_rows_matches_a_fresh_analysis():
    query = _regime_query()
    study = require_success(ant.prepare({"y": [4.0, 0.0, 0.0, 0.0]}, query=query))
    fresh_table = {"y": [3.0, 1.0, 0.0, 2.0]}
    fresh = require_success(ant.analyze(fresh_table, query=query)).longitudinal_regime
    rebound = require_success(ant.estimate(ant.rebind(study, data=fresh_table)))
    assert rebound.longitudinal_regime == fresh
    _refused_on_other_row_counts(study, {"y": [1.0, 2.0]})


def test_regime_reconfigure_replaces_the_declaration_on_the_same_rows():
    table = {"y": [4.0, 0.0, 0.0, 0.0]}
    study = require_success(ant.prepare(table, query=_regime_query()))
    replaced = _regime_query(0.25)
    reconfigured = require_success(ant.estimate(ant.reconfigure(study, query=replaced)))
    fresh = require_success(ant.analyze(table, query=replaced))
    assert reconfigured.longitudinal_regime == fresh.longitudinal_regime


# -- sequential contrast ---------------------------------------------------------------------

SUBJECTS = 80


def _sequential_table(seed: int, subjects: int = SUBJECTS) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    l0 = rng.uniform(-1.0, 1.0, subjects)
    a0 = (rng.uniform(size=subjects) < 0.5 + 0.2 * l0).astype(float)
    l1 = 0.5 * l0 + 0.8 * a0 + rng.uniform(-0.25, 0.25, subjects)
    a1 = (rng.uniform(size=subjects) < 0.5 + 0.1 * (l1 - 0.4)).astype(float)
    y = 1.0 + 0.5 * l0 + a0 + 1.5 * a1 + 0.4 * l1 + rng.uniform(-1.0, 1.0, subjects)
    return {"l0": l0, "a0": a0, "l1": l1, "a1": a1, "y": y}


def _contrast_query(folds: list[int] | int | None = None) -> regimes.SequentialContrast:
    return regimes.SequentialContrast(
        outcome="y",
        first_treatment="a0",
        second_treatment="a1",
        baseline=["l0"],
        intermediate=["l1"],
        active=(1, 1),
        control=(0, 0),
        folds=[int(row % 4 in (1, 2)) for row in range(SUBJECTS)] if folds is None else folds,
        min_probability=0.05,
    )


def test_sequential_contrast_rebind_matches_a_fresh_analysis_and_refuses_other_row_counts():
    query = _contrast_query()
    execution = ant.Execution(seed=3)
    study = require_success(
        ant.prepare(_sequential_table(1), query=query, refute="none", execution=execution)
    )
    fresh_table = _sequential_table(2)
    fresh = require_success(
        ant.analyze(fresh_table, query=query, refute="none", execution=execution)
    ).sequential_contrast
    rebound = require_success(ant.estimate(ant.rebind(study, data=fresh_table)))
    assert rebound.sequential_contrast is not None and fresh is not None
    assert rebound.sequential_contrast.contrast == fresh.contrast
    short = _sequential_table(2, subjects=SUBJECTS - 10)
    _refused_on_other_row_counts(study, short)


def test_sequential_contrast_reconfigure_replaces_the_folds_on_the_same_rows():
    table = _sequential_table(1)
    execution = ant.Execution(seed=3)
    study = require_success(ant.prepare(table, query=_contrast_query(), refute="none"))
    folds = [int(row % 3 == 0) for row in range(SUBJECTS)]
    replaced = _contrast_query(folds)
    reconfigured = ant.reconfigure(study, query=replaced, execution=execution)
    by_reconfigure = require_success(ant.estimate(reconfigured)).sequential_contrast
    fresh = require_success(
        ant.analyze(table, query=replaced, refute="none", execution=execution)
    ).sequential_contrast
    assert by_reconfigure is not None and fresh is not None
    assert by_reconfigure.contrast == fresh.contrast


# -- policy value ----------------------------------------------------------------------------

POLICY_ROWS = 8


def _policy_query(propensity: float = 0.5) -> policy.PolicyValue:
    assignment = [True, False] * (POLICY_ROWS // 2)
    return policy.PolicyValue(
        outcome="y",
        assignment=assignment,
        propensity=propensity,
        policy=policy.BinaryPolicy([True] * 4 + [False] * 4),
        evaluation_subject_ids=[f"eval-{i}" for i in range(POLICY_ROWS)],
    )


def _policy_table(shift: float, rows: int = POLICY_ROWS) -> dict[str, np.ndarray]:
    assignment = np.array([1.0, 0.0] * (POLICY_ROWS // 2))[:rows]
    return {"y": 5.0 + shift + 2.0 * assignment}


def test_policy_value_rebind_reuses_the_arrays_on_the_same_rows():
    query = _policy_query()
    study = require_success(ant.prepare(_policy_table(0.0), query=query, refute="none"))
    fresh_table = _policy_table(1.5)
    fresh = require_success(ant.analyze(fresh_table, query=query, refute="none"))
    rebound = require_success(ant.estimate(ant.rebind(study, data=fresh_table)))
    assert rebound.policy_value.policy_value == fresh.policy_value.policy_value
    _refused_on_other_row_counts(study, _policy_table(0.0, rows=POLICY_ROWS - 2))


def test_policy_value_reconfigure_replaces_the_declaration_on_the_same_rows():
    table = _policy_table(0.0)
    study = require_success(ant.prepare(table, query=_policy_query(), refute="none"))
    replaced = _policy_query(0.25)
    reconfigured = require_success(ant.estimate(ant.reconfigure(study, query=replaced)))
    fresh = require_success(ant.analyze(table, query=replaced, refute="none"))
    assert reconfigured.policy_value.policy_value == fresh.policy_value.policy_value


# -- survival known-censoring matrix ---------------------------------------------------------

SURVIVAL_ROWS = 120
GRID = (0.0, 1.0, 2.0, 3.0)


def _survival_table(shift: float = 0.0, rows: int = SURVIVAL_ROWS) -> dict[str, list[float]]:
    duration = [min(3.0, (1.0, 1.0, 2.0, 3.0, 3.0)[(i // 2) % 5] + shift) for i in range(rows)]
    return {
        "duration": duration,
        "event": [float(value < 3.0) for value in duration],
        "treatment": [float(i % 2) for i in range(rows)],
    }


def _survival_query(scale: float = 1.0, rows: int = SURVIVAL_ROWS) -> SurvivalOutcome:
    matrix = np.tile(np.array([1.0, 0.9, 0.8, 0.7]) * scale, (rows, 1))
    matrix[:, 0] = 1.0
    return SurvivalOutcome(
        "duration",
        "event",
        "treatment",
        3.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=KnownCensoringSurvival.from_matrix(GRID, matrix),
    )


def test_survival_matrix_rebind_matches_a_fresh_analysis_and_refuses_other_row_counts():
    query = _survival_query()
    study = require_success(ant.prepare(_survival_table(), query=query, refute="none"))
    fresh_table = _survival_table(1.0)
    fresh = require_success(ant.analyze(fresh_table, query=query, refute="none")).survival
    rebound = require_success(ant.estimate(ant.rebind(study, data=fresh_table))).survival
    assert rebound.rmst_difference == fresh.rmst_difference
    _refused_on_other_row_counts(study, _survival_table(rows=SURVIVAL_ROWS - 1))


def test_survival_matrix_reconfigure_replaces_the_declaration_on_the_same_rows():
    table = _survival_table()
    study = require_success(ant.prepare(table, query=_survival_query(), refute="none"))
    replaced = _survival_query(0.9)
    reconfigured = require_success(ant.estimate(ant.reconfigure(study, query=replaced))).survival
    fresh = require_success(ant.analyze(table, query=replaced, refute="none")).survival
    assert reconfigured.rmst_difference == fresh.rmst_difference


# -- design query: randomized effect with a realized assignment -------------------------------

DESIGN_ROWS = 400


def _design_table(seed: int, rows: int = DESIGN_ROWS) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    assignment = np.random.default_rng(1).uniform(size=DESIGN_ROWS) < 0.5
    return {"y": assignment[:rows].astype(float) + rng.normal(size=rows)}


def _design_query(flip: bool = False) -> Any:
    assignment = [bool(v) for v in np.random.default_rng(1).uniform(size=DESIGN_ROWS) < 0.5]
    if flip:
        assignment = [not value for value in assignment]
    ids = [f"u{i}" for i in range(DESIGN_ROWS)]
    return ant.experiment.RandomizedEffect(
        "y", ant.experiment.ExperimentDesign(BernoulliAssignment(0.5), assignment, ids, ids)
    )


def test_design_query_rebind_reuses_the_realized_assignment_on_the_same_rows():
    query = _design_query()
    study = require_success(ant.prepare(_design_table(1), query=query, refute="none"))
    fresh_table = _design_table(2)
    fresh = require_success(ant.analyze(fresh_table, query=query, refute="none"))
    rebound = require_success(ant.estimate(ant.rebind(study, data=fresh_table)))
    assert rebound.ate == fresh.ate
    _refused_on_other_row_counts(study, _design_table(2, rows=DESIGN_ROWS - 5))


def test_design_query_reconfigure_replaces_the_realized_assignment_on_the_same_rows():
    table = _design_table(1)
    study = require_success(ant.prepare(table, query=_design_query(), refute="none"))
    replaced = _design_query(flip=True)
    reconfigured = require_success(ant.estimate(ant.reconfigure(study, query=replaced)))
    fresh = require_success(ant.analyze(table, query=replaced, refute="none"))
    assert reconfigured.ate == fresh.ate
    assert replaced.design.realized_assignment != _design_query().design.realized_assignment


# -- sequential contrast declared by a fold count --------------------------------------------


def test_sequential_contrast_fold_count_rebinds_to_another_row_count_like_a_fresh_analysis():
    query = _contrast_query(folds=4)
    execution = ant.Execution(seed=3)
    study = require_success(
        ant.prepare(_sequential_table(1), query=query, refute="none", execution=execution)
    )
    more = _sequential_table(2, subjects=SUBJECTS + 20)
    fresh = require_success(
        ant.analyze(more, query=query, refute="none", execution=execution)
    ).sequential_contrast
    rebound = require_success(ant.estimate(ant.rebind(study, data=more))).sequential_contrast
    assert rebound is not None and fresh is not None
    assert rebound == fresh
    assert len(rebound.contrast_scores) == SUBJECTS + 20
    fewer = _sequential_table(3, subjects=SUBJECTS - 12)
    fresh_fewer = require_success(
        ant.analyze(fewer, query=query, refute="none", execution=execution)
    ).sequential_contrast
    rebound_fewer = require_success(
        ant.estimate(ant.rebind(study, data=fewer))
    ).sequential_contrast
    assert rebound_fewer == fresh_fewer
    # The study that was rebound keeps its own rows.
    original = require_success(ant.estimate(study)).sequential_contrast
    assert original is not None and len(original.contrast_scores) == SUBJECTS


# -- named design columns --------------------------------------------------------------------


def test_a_named_design_column_of_another_length_is_a_row_alignment_refusal():
    rows = 40
    rng = np.random.default_rng(5)
    assignment = rng.uniform(size=rows) < 0.5
    ids = np.array([f"u{i}" for i in range(rows)])
    query = ant.experiment.RandomizedEffect(
        "y", ant.experiment.ExperimentDesign(BernoulliAssignment(0.5), "arm", "id", "id")
    )
    table = {"y": assignment.astype(float) + rng.normal(size=rows), "arm": assignment, "id": ids}
    study = require_success(ant.prepare(table, query=query, refute="none"))
    short = {key: value[:-3] for key, value in table.items()}
    with pytest.raises(CausalUnsupportedError) as error:
        require_success(ant.estimate(ant.rebind(study, data=short)))
    _assert_row_refusal(error)
    assert "frozen design column" in str(error.value)
    # Equal length with other values keeps the design-change refusal.
    changed = {**table, "arm": ~assignment}
    with pytest.raises(CausalValueError, match="changed values or row order"):
        require_success(ant.estimate(ant.rebind(study, data=changed)))

