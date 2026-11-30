"""Batch multi-query helper (BACKLOG E)."""

from __future__ import annotations

import math
import random

import antecedent
import numpy as np
import pytest
from antecedent.errors import CausalTypeError, CausalUnsupportedError
from antecedent.outcomes import require_success


def _two_treatment_scm(n: int = 500, seed: int = 9):
    rng = random.Random(seed)
    z = np.empty(n, dtype=np.float64)
    t1 = np.empty(n, dtype=np.float64)
    t2 = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        zi = rng.gauss(0.0, 1.0)
        p1 = 1.0 / (1.0 + math.exp(-(-0.3 + 0.8 * zi)))
        p2 = 1.0 / (1.0 + math.exp(-(-0.2 + 0.7 * zi)))
        a = 1.0 if rng.random() < p1 else 0.0
        b = 1.0 if rng.random() < p2 else 0.0
        z[i] = zi
        t1[i] = a
        t2[i] = b
        y[i] = 2.0 * a + 1.5 * b + zi + 0.4 * rng.gauss(0.0, 1.0)
    data = {"t1": t1, "t2": t2, "y": y, "z": z}
    edges = [("z", "t1"), ("z", "t2"), ("z", "y"), ("t1", "y"), ("t2", "y")]
    return data, edges


def test_analyze_many_matches_solo():
    data, edges = _two_treatment_scm()
    q1 = antecedent.AverageEffect(treatment="t1", outcome="y")
    q2 = antecedent.AverageEffect(treatment="t2", outcome="y")
    batch = antecedent.estimation.analyze_many(
        data,
        graph=edges,
        queries=[q1, q2],
        refute=False,
        inference=antecedent.Frequentist(bootstrap=0),
        execution=antecedent.Execution(seed=3),
    )
    batch = [require_success(member) for member in require_success(batch).members]
    assert len(batch) == 2
    solo1 = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=q1,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=3),
        )
    )
    solo2 = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=q2,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=3),
        )
    )
    assert abs(batch[0].ate - solo1.ate) < 1e-12
    assert abs(batch[1].ate - solo2.ate) < 1e-12
    assert abs(batch[0].ate - 2.0) < 0.45
    assert abs(batch[1].ate - 1.5) < 0.45


def _shared_design_note(result) -> str:
    notes = [d for d in result.diagnostics if d.startswith("batch.shared_design:")]
    assert len(notes) == 1, result.diagnostics
    return notes[0]


def test_analyze_many_shares_identical_nuisance_fits_bit_for_bit():
    data, edges = _two_treatment_scm()
    data = dict(data)
    data["y2"] = np.asarray(data["y"]) * 0.5 - np.asarray(data["z"])
    edges = [*edges, ("z", "y2"), ("t1", "y2")]
    # (t1, y) and (t1, y2) share the t1 propensity; (t2, y) shares nothing.
    queries = [
        antecedent.AverageEffect(treatment="t1", outcome="y"),
        antecedent.AverageEffect(treatment="t1", outcome="y2"),
        antecedent.AverageEffect(treatment="t2", outcome="y"),
    ]
    common = dict(
        estimator="aipw",
        refute=False,
        inference=antecedent.Frequentist(bootstrap=0),
        execution=antecedent.Execution(seed=5),
    )
    batch = antecedent.estimation.analyze_many(data, graph=edges, queries=queries, **common)
    batch = [require_success(member) for member in require_success(batch).members]
    for result, query in zip(batch, queries, strict=True):
        solo = require_success(antecedent.analyze(data, graph=edges, query=query, **common))
        assert result.ate == solo.ate
    assert "propensity shared" in _shared_design_note(batch[0])
    assert "propensity shared" in _shared_design_note(batch[1])
    assert "propensity not shared" in _shared_design_note(batch[2])
    assert "outcome regressions not shared" in _shared_design_note(batch[0])


def _joint_response():
    return antecedent.InterventionResponse(
        "y",
        intervention=[
            antecedent.intervention.Set("t1", 1.0),
            antecedent.intervention.Set("t2", 1.0),
        ],
    )


def _single_response():
    return antecedent.InterventionResponse("y", intervention=antecedent.intervention.Set("t1", 1.0))


def _ate():
    return antecedent.AverageEffect(treatment="t1", outcome="y")


@pytest.mark.parametrize(
    ("first", "other", "analyze_many_refuses"),
    [
        pytest.param(_ate, _joint_response, True, id="ate-then-joint-response"),
        pytest.param(
            _ate,
            lambda: antecedent.ConditionalEffect("t1", "y", "z"),
            True,
            id="ate-then-conditional-effect",
        ),
        pytest.param(_joint_response, _single_response, False, id="joint-then-single-response"),
        pytest.param(_joint_response, _ate, False, id="joint-then-ate"),
    ],
)
def test_many_refuses_non_joint_queries_naming_analyze(first, other, analyze_many_refuses):
    data, edges = _two_treatment_scm()
    queries = [first(), other()]
    if analyze_many_refuses:
        refused = antecedent.estimation.analyze_many(data, graph=edges, queries=queries)
        assert refused.refusal is not None
        assert refused.refusal.code == "route_not_supported"
        assert "analyze" in refused.refusal.message
    with pytest.raises(CausalUnsupportedError) as prepared:
        antecedent.estimation.prepare_many(data, graph=edges, queries=queries)
    assert prepared.value.reason_code == "route_not_supported"
    assert "antecedent.analyze" in prepared.value.remedy


def test_native_batch_outcomes_retain_completed_member_studies():
    from antecedent.outcomes import Outcome

    data, graph = _two_treatment_scm()
    outcomes = antecedent.estimation.analyze_many(
        data,
        graph=graph,
        queries=[antecedent.AverageEffect("t1", "y"), antecedent.AverageEffect("t2", "y")],
        inference=antecedent.Frequentist(bootstrap=0),
        execution=antecedent.Execution(seed=3),
        refute=False,
    )
    assert isinstance(outcomes, Outcome)
    family = require_success(outcomes)
    assert outcomes.study is family.study
    for outcome in family.members:
        assert isinstance(outcome, Outcome)
        assert outcome.accepted
        assert outcome.answer.kind == "point"
        assert outcome.inspect().identification.available
        assert outcome.study is not None


@pytest.mark.parametrize(
    ("extra", "error", "match"),
    [
        pytest.param({"seed": 1}, TypeError, "unexpected keyword", id="removed-seed"),
        pytest.param({"threads": 1}, TypeError, "unexpected keyword", id="removed-threads"),
        pytest.param({"bootstrap": 1}, TypeError, "unexpected keyword", id="removed-bootstrap"),
        pytest.param({"latency": 1}, TypeError, "unexpected keyword", id="removed-latency"),
        pytest.param(
            {"execution": {"seed": 1}}, CausalTypeError, "Execution", id="untyped-execution"
        ),
        pytest.param(
            {"inference": antecedent.Bayesian()},
            CausalTypeError,
            "Frequentist",
            id="unsupported-inference",
        ),
    ],
)
def test_batch_rejects_removed_keywords_and_untyped_declarations(extra, error, match):
    data, graph = _two_treatment_scm()
    with pytest.raises(error, match=match):
        antecedent.estimation.analyze_many(
            data, graph=graph, queries=[antecedent.AverageEffect("t1", "y")], **extra
        )


def test_batch_execution_honors_cancellation():
    from antecedent.errors import CausalCancelledError

    data, graph = _two_treatment_scm()
    token = antecedent.CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError, match="cancelled during ingest"):
        antecedent.estimation.analyze_many(
            data,
            graph=graph,
            queries=[antecedent.AverageEffect("t1", "y")],
            execution=antecedent.Execution(cancel=token),
        )
