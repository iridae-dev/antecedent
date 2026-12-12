"""Actual proposal-arrival counts through the original checked transport evaluator."""

import json
import subprocess
import sys
from dataclasses import replace

import pytest
from antecedent import Admg, Execution, proposals, repair
from antecedent import _reason_details as reason_details
from antecedent.errors import CausalResourceError, CausalSerializationError, CausalValueError
from antecedent.proposal_arrival import ArrivedStudy, consume_arrival
from antecedent.transport import advanced as tr

from _repo_text import REPO_ROOT
from test_proposals import experiment, rank, semantic_ids, transport_contract

EXPECTED = json.loads(
    (REPO_ROOT / "assurance/verification/conformance/proposals/arrival/expected.json").read_text(
        encoding="utf-8"
    )
)


def fixture(family="transport", *, fixed=True):
    base = transport_contract()
    graph = base.graph
    contract = base
    if family == "hedge":
        graph = Admg.from_edges(["x", "y"], [("x", "y")], [("x", "y")])
        contract = repair.HedgeContract(graph, "x", "y", "source", ["x", "y"])
    if family == "z_transport":
        graph = Admg.from_edges(["x", "y"], [("x", "y")], [("x", "y")])
        identified = tr.identify_z_transport(
            graph=graph,
            query=tr.ZTransportQuery(
                tr.SelectionDiagram("source", "target", ["x"]),
                outcomes=["y"],
                treatments=["x"],
                controllable=["x"],
                experiment_assignment={},
            ),
        )
        contract = repair.ZTransportContract.from_identification(
            identified, catalog=base.catalog, names=["x", "y"]
        )
    candidate = (
        replace(experiment(), experiment_assignment="independent_fixed")
        if family == "hedge" and fixed
        else experiment()
    )
    repaired = repair.repair(contract, [candidate])
    ranked = rank(repaired, [candidate], {candidate.label: 0.75})
    bundle = proposals.ProposalBundle.build(
        bytes(repaired.export()), bytes(ranked.export()), contract=contract
    )
    identifier = semantic_ids(repaired)[candidate.label]
    return bundle, identifier, arrived_study(graph, family)


def arrived_study(graph, family):
    base = transport_contract()
    catalog = tr.EvidenceCatalog(
        environments=(
            (tr.Environment("source", base.catalog.environments[0].variables),)
            if family == "hedge"
            else base.catalog.environments
        ),
        regimes=(
            tr.EvidenceRegime(
                "arrived", "source", kind="experimental", interventions=("x",), measured=("y",)
            ),
        ),
        bindings=(
            tr.RegimeBinding(
                "arrived",
                "trial-snapshot",
                schema_names=("y",),
                sampling="independent",
                dependence="independent_studies",
            ),
        ),
    )
    laws = tuple(
        tr.ExactDiscreteLaw(
            "source",
            "arrived",
            (("y", (0.0, 1.0)),),
            probabilities,
            "trial-snapshot",
            interventions=(("x", active),),
            empirical_counts=counts,
        )
        for active, probabilities, counts in (
            (0.0, (0.8, 0.2), (200, 50)),
            (1.0, (0.2, 0.8), (50, 200)),
        )
    )
    return ArrivedStudy(
        graph, catalog, laws, {"x": 1.0}, independent_fixed_assignment=family == "hedge"
    )


@pytest.mark.parametrize("family", ["transport", "z_transport", "hedge"])
def test_arrival_public_actual_count_truth_and_original_artifact_replay(family):
    bundle, identifier, study = fixture(family)
    result = bundle.estimate_arrival(identifier, study)
    assert result.mean == pytest.approx(EXPECTED["active_mean"])
    assert result.to_dict()["point"]["probabilities"] == pytest.approx([0.2, 0.8])
    assert result.to_dict()["sample_size"] == EXPECTED["python_sample_size"]
    assert result.to_dict()["inference"] == "empirical_point_only"
    assert result.to_dict()["calibration"] == "not_measured"
    assert result.to_dict()["work"]["program_compilations"] > 0
    assert result.to_dict()["work"]["provider_calls"] > 0
    replay = consume_arrival(
        bytes(result.export()), expected_proposal=bundle.identity, execution=Execution(seed=77)
    )
    assert replay.to_dict() == result.to_dict()
    control = bundle.estimate_arrival(identifier, replace(study, assignment={"x": 0.0}))
    assert control.mean == pytest.approx(EXPECTED["control_mean"])
    assert result.mean - control.mean == pytest.approx(EXPECTED["contrast"])


def test_arrival_fresh_process_replays_original_artifacts_and_complete_raw_providers(tmp_path):
    bundle, identifier, study = fixture()
    result = bundle.estimate_arrival(identifier, study)
    artifact = tmp_path / "arrival.bin"
    artifact.write_bytes(bytes(result.export()))
    script = """
import json, sys
from pathlib import Path
from antecedent import Execution
from antecedent.proposal_arrival import consume_arrival
value=consume_arrival(Path(sys.argv[1]).read_bytes(), expected_proposal=sys.argv[2], execution=Execution(seed=19))
print(json.dumps(value.to_dict(), sort_keys=True))
"""
    child = subprocess.run(
        [sys.executable, "-c", script, str(artifact), bundle.identity],
        check=True,
        text=True,
        capture_output=True,
    )
    assert json.loads(child.stdout) == result.to_dict()


@pytest.mark.parametrize(
    "change", ["counts", "snapshot", "population", "assignment", "exact", "budget", "schema"]
)
def test_arrival_public_counts_identity_scope_and_sample_refusals(change):
    bundle, identifier, study = fixture()
    laws = list(study.arrived_laws)
    if change == "counts":
        laws[0] = replace(laws[0], probabilities=(0.5, 0.5), empirical_counts=(25, 25))
    elif change == "snapshot":
        laws[0] = replace(laws[0], snapshot_identity="wrong")
    elif change == "population":
        laws[0] = replace(laws[0], population="target")
    elif change == "exact":
        laws[0] = replace(laws[0], empirical_counts=None)
    elif change == "assignment":
        study = replace(study, assignment={"y": 1.0})
    elif change == "schema":
        study = replace(study, graph=Admg.from_edges(["y", "x"], [("x", "y")]))
    else:
        study = replace(study, operations=0)
    detail = {
        "counts": reason_details.proposal_arrival.SAMPLE_SIZE_MISMATCH,
        "snapshot": reason_details.proposal_arrival.PROVIDER_BINDING_MISMATCH,
        "population": "exact law names an unknown population/regime",
        "assignment": reason_details.proposal_arrival.ASSIGNMENT_MISMATCH,
        "exact": reason_details.proposal_arrival.RAW_COUNTS_REQUIRED,
        "budget": reason_details.proposal_arrival.BOUNDS_EXCEEDED,
        "schema": "repair coordinate names differ from the supplied graph",
    }[change]
    with pytest.raises(CausalValueError, match=detail) as refused:
        bundle.estimate_arrival(identifier, replace(study, arrived_laws=laws))
    assert refused.value.reason_code == (
        "route_not_supported" if change == "budget" else "invalid_argument"
    )


def test_arrival_loaded_bundle_requires_original_artifacts_and_expected_identity():
    bundle, identifier, study = fixture()
    loaded = proposals.ProposalBundle.from_dict(bundle.to_dict())
    with pytest.raises(CausalValueError, match="original_artifacts_required"):
        loaded.estimate_arrival(identifier, study)
    result = bundle.estimate_arrival(identifier, study)
    with pytest.raises(CausalValueError, match="expected_proposal_mismatch"):
        consume_arrival(bytes(result.export()), expected_proposal="other-proposal")
    with pytest.raises(CausalSerializationError):
        consume_arrival(bytes(result.export())[:-1], expected_proposal=bundle.identity)
    from antecedent import Execution, ResourceLimits

    starved = Execution(limits=ResourceLimits(memory_bytes=1024))
    # A memory-limit refusal is an execution resource limit, not an invalid argument.
    with pytest.raises(CausalResourceError, match="memory"):
        consume_arrival(b"x" * 4096, expected_proposal=bundle.identity, execution=starved)


def test_hedge_requires_declared_fixed_assignment_and_distinct_worlds():
    bundle, identifier, study = fixture("hedge")
    with pytest.raises(CausalValueError, match="independent_joint_study_required"):
        bundle.estimate_arrival(identifier, replace(study, independent_fixed_assignment=False))
    unbound, unbound_id, unbound_study = fixture("hedge", fixed=False)
    with pytest.raises(CausalValueError, match="independent_joint_study_required"):
        unbound.estimate_arrival(unbound_id, unbound_study)
    with pytest.raises(CausalValueError, match="provider_binding_mismatch"):
        bundle.estimate_arrival(
            identifier, replace(study, arrived_laws=(study.arrived_laws[0],) * 2)
        )
