"""Checked failure contracts retain the observed-graph gate and original theorem routes."""

import json

import pytest
from antecedent import Admg, Dag, Execution, _native, repair
from antecedent import _reason_details as reason_details
from antecedent.errors import CausalCancelledError, CausalTypeError
from antecedent.state import CancellationToken


def _wire(rows):
    return json.dumps([row.to_dict() for row in rows], sort_keys=True, allow_nan=False).encode()


@pytest.mark.parametrize("kind", ["projection", "hedge", "sensitivity"])
def test_obligations_reuse_the_checked_failure(kind, monkeypatch):
    graph = Dag.from_edges(["t", "y", "z"], [("t", "y"), ("z", "t"), ("z", "y")])
    observed = ["t", "y"]
    finding = None
    if kind == "hedge":
        graph = Admg.from_edges(["t", "w", "y"], [("t", "w"), ("w", "y")], [("t", "y"), ("w", "y")])
        observed.append("w")
    elif kind == "sensitivity":
        observed.append("z")
        finding = repair.SensitivityFinding("e_value", 1.4)
    contract = repair.FailureContract(graph, "t", "y", "study", observed, finding)
    expected = repair.obligations(contract)
    assert expected
    observed.clear()

    def repeated_preflight(*args):
        pytest.fail("the failure stage must survive preparation and repeated execution")

    monkeypatch.setattr(_native, "evidence_failure_dag", repeated_preflight)
    monkeypatch.setattr(_native, "evidence_failure_admg", repeated_preflight)
    prepared = repair.prepare_obligations(contract)
    first = prepared.run()
    assert _wire(first) == _wire(expected)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        prepared.run(execution=Execution(cancel=token))
    repeated = prepared.run()
    assert first[0] is not repeated[0]
    assert _wire(repeated) == _wire(expected)
    assert _wire(repair.obligations(contract)) == _wire(expected)


@pytest.mark.parametrize("finding", [None, repair.SensitivityFinding("e_value", 1.4, robust=True)])
def test_identified_effect_cannot_be_bound_as_a_failure(finding):
    graph = Dag.from_edges(["t", "y"], [("t", "y")])
    with pytest.raises(repair.RepairRefusal) as refused:
        repair.FailureContract(graph, "t", "y", "study", ["t", "y"], finding)
    assert refused.value.detail == reason_details.identification_repair.NOT_A_FAILURE
    with pytest.raises(CausalTypeError, match="FailureContract"):
        repair.prepare_obligations(graph)
