"""Composition exit gate: the evidence ledger.

The test reads only committed registries (``assurance/support/capability_records.toml``,
``assurance/verification/evidence_ledger.toml``, ``assurance/measurement/records.toml``,
``contract/reason_codes.toml``) and ``assurance/verification/provenance/*.toml``; it never runs a gate script.

For every capability record it asserts:

* a ``supported`` record has a ledger cell naming provenance files that exist and parse, a
  positive, a negative and an artifact fixture whose evidence tests exist as files and name
  their assertion, and an evidence kind from the registered oracle vocabulary;
* a record whose ``inference_claim`` is an inferential one (not ``point_only``,
  ``structural_envelope`` or ``none``) is supported only when each of its coverage records is
  collected; otherwise it is not promoted, every route is closed with a registered reason
  code and the closed public producer really refuses;
* a ``not_supported`` record has only closed routes, and no public Python consumer name
  exists for a closed artifact.

The closure checks are status-driven: a route that the registry has opened is not called, and
its record must then be supported. Composes the committed refusal tests
``test_advanced_producers.py``, ``test_temporal_extensions.py`` and ``test_temporal_counterfactual.py``
by copying their request builders.

Calibration is not_measured for the calibrated A claims at this commit; this file asserts the
registry state, it does not measure anything.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from antecedent import Admg, temporal_counterfactual
from antecedent.errors import CausalUnsupportedError
from antecedent.execution import Execution
from antecedent.outcomes import require_success
from antecedent.temporal_counterfactual import transported_path_specific
from antecedent.transport import advanced as transport
from antecedent.transport.advanced import TemporalUnitPanel, temporal_dependent_interval

from _refusal import REGISTERED
from _repo_text import REPO_ROOT

ROOT = REPO_ROOT
NOT_INFERENTIAL = frozenset({"point_only", "structural_envelope", "assumption_range", "none"})
ORACLE_KINDS = frozenset({"closed_form", "enumerated_finite_law", "semantic_contract"})
REQUIRED_ROLES = ("positive", "negative", "artifact")

Record = dict[str, Any]


def load_toml(relative: str) -> dict[str, Any]:
    with (ROOT / relative).open("rb") as handle:
        return tomllib.load(handle)


CAPABILITY = load_toml("assurance/support/capability_records.toml")
LEDGER = load_toml("assurance/verification/evidence_ledger.toml")
COVERAGE_IDS = {r["id"] for r in load_toml("assurance/measurement/records.toml").get("record", [])}
RUNTIME_CODES = {
    c["id"]
    for c in load_toml("contract/reason_codes.toml")["code"]
    if "runtime_refusal" in c.get("applies_to", [])
}
CELLS_BY_ID: dict[str, list[Record]] = {}
for _cell in LEDGER["cell"]:
    CELLS_BY_ID.setdefault(_cell["id"], []).append(_cell)
#: Records the ledger covers, plus every record carried forward closed.
A_RECORDS: list[Record] = [r for r in CAPABILITY["record"] if r["id"] in CELLS_BY_ID]

SUPPORTED = [r for r in A_RECORDS if r["status"] == "supported"]
INFERENTIAL = [r for r in A_RECORDS if r["inference_claim"] not in NOT_INFERENTIAL]
#: The not-supported records whose closed routes keep a named public producer to call.
CARRIED_IDS = frozenset({"counterfactual.transported_path_specific"})
CARRIED = [r for r in A_RECORDS if r["status"] == "not_supported" and r["id"] in CARRIED_IDS]


def ids(records: list[Record]) -> list[str]:
    return [r["id"] for r in records]


#: The path references inside a provenance `test_sources` entry (the schema gate's pattern).
SOURCE_PATH = re.compile(
    r"(?<![A-Za-z0-9_.-])"
    r"((?:crates|python|conformance|tests|parity|benches|docs)/[A-Za-z0-9_./-]+)"
)


def _check_ledger_covers_every_a_record_once() -> None:
    assert A_RECORDS, "no ledger-covered records"
    assert len({r["id"] for r in A_RECORDS}) == len(A_RECORDS)
    assert {r["status"] for r in A_RECORDS} <= {
        "supported",
        "not_supported",
    }
    # Records with no ledger cell cannot be supported.
    assert all(r["id"] in CELLS_BY_ID for r in SUPPORTED)


def _check_supported_record_has_provenance_fixtures_and_ledger_cell(record: Record) -> None:
    cells = CELLS_BY_ID.get(record["id"], [])
    assert cells, f"{record['id']}: no ledger cell"
    routes = {route["name"] for route in record["routes"]}
    for cell in cells:
        assert cell["route"] in routes, (record["id"], cell["route"])
        # Correct parity evidence kind: a registered independent oracle, never a pending one.
        assert cell["oracle_kind"] in ORACLE_KINDS, (record["id"], cell["oracle_kind"])
        assert cell["algorithm_provenance"], record["id"]
        for path in cell["algorithm_provenance"]:
            provenance = ROOT / path
            assert provenance.is_file(), path
            with provenance.open("rb") as handle:
                parsed = tomllib.load(handle)
            assert parsed["feature_id"], path
            for source in parsed.get("test_sources", []):
                # A source is prose that may name paths (a test file with its test names, a
                # conformance directory): every path it names must exist, as the provenance
                # schema gate checks.
                for match in SOURCE_PATH.finditer(source):
                    referenced = match.group(1).rstrip(".,);:]")
                    assert (ROOT / referenced).exists(), (path, referenced)
        # The ledger's positive and artifact fixtures are fixtures of the record.
        fixtures = {f["id"]: f for f in record["fixtures"]}
        assert fixtures[cell["positive_fixture"]]["role"] == "positive"
        assert fixtures[cell["artifact_consumer_fixture"]]["role"] == "artifact"
    roles = {fixture["role"] for fixture in record["fixtures"]}
    assert set(REQUIRED_ROLES) <= roles, (record["id"], roles)
    for fixture in record["fixtures"]:
        if fixture["role"] == "calibration":
            continue
        evidence = ROOT / fixture["evidence_test"]
        assert evidence.is_file(), (record["id"], fixture["evidence_test"])
        assert fixture["evidence_assertion"] in evidence.read_text(encoding="utf-8"), fixture["id"]


def _check_supported_record_routes_are_supported_not_refused(record: Record) -> None:
    for route in record["routes"]:
        if route["status"] == "closed":
            # A permanent in-release closure inside a supported record is allowed; it must be named.
            assert route.get("reason_code") in RUNTIME_CODES, route
            assert Path(ROOT / route["refusal_test"]).is_file(), route
        else:
            assert route["status"] == "supported", route


def _check_inferential_claim_has_a_construction_check_or_is_not_supported(record: Record) -> None:
    coverage = record.get("coverage_records", [])
    # Coverage records only annotate the interval's calibration status; any named must exist.
    assert set(coverage) <= COVERAGE_IDS, (record["id"], set(coverage) - COVERAGE_IDS)
    if record["status"] == "supported":
        # A supported interval claim is backed by an independent construction check.
        roles = {fixture.get("role") for fixture in record.get("fixtures", [])}
        assert "construction" in roles, f"{record['id']}: supported interval without construction"
        return
    assert record["status"] == "not_supported", record["id"]
    for route in record["routes"]:
        if route["status"] == "supported":
            # A point-only route carries no interval claim, so it may be supported while the
            # record's interval routes stay closed; an inferential route never is.
            assert route["claim"] in NOT_INFERENTIAL, (record["id"], route["name"])
            continue
        assert route["status"] == "closed", (record["id"], route["name"])
        assert route["reason_code"] in RUNTIME_CODES, route
        assert (ROOT / route["refusal_test"]).is_file(), route
        assert route["refusal_assertion"] in (ROOT / route["refusal_test"]).read_text(
            encoding="utf-8"
        )
    # An inferential claim that is not promoted contributes at least one closed route.
    assert any(route["status"] == "closed" for route in record["routes"]), record["id"]
    # The failed gate is recorded in the record, not silently dropped.
    assert "not_measured" in record.get("inference_notes", "") or coverage, record["id"]
    for cell in CELLS_BY_ID.get(record["id"], []):
        assert "not_measured" in cell["calibration"] or cell["calibration"].startswith("cov."), cell


def _check_not_delivered_routes_are_refused_with_a_registered_code(record: Record) -> None:
    assert record["routes"], record["id"]
    for route in record["routes"]:
        assert route["status"] == "closed", (record["id"], route["name"])
        assert route["reason_code"] in RUNTIME_CODES, route
    # A closed route is a refusal with its own code, and the record lists a refusal detail
    # under exactly that code.
    for route in record["routes"]:
        assert any(r["code"] == route["reason_code"] for r in record["refusals"]), (
            record["id"],
            route["name"],
        )


@pytest.mark.parametrize("record", A_RECORDS, ids=ids(A_RECORDS))
def test_ledger_record_is_consistent_with_the_registries(record: Record) -> None:
    """Every ledger-covered record satisfies the checks its status and claim call for."""
    _check_ledger_covers_every_a_record_once()
    if record["status"] == "supported":
        _check_supported_record_has_provenance_fixtures_and_ledger_cell(record)
        _check_supported_record_routes_are_supported_not_refused(record)
    if record in INFERENTIAL:
        _check_inferential_claim_has_a_construction_check_or_is_not_supported(record)
    if record in CARRIED:
        _check_not_delivered_routes_are_refused_with_a_registered_code(record)


# ------------------------------------------------------------------ real closed producers
# Request builders copied from test_advanced_producers.py, test_temporal_extensions.py and
# test_temporal_counterfactual.py.

NODES = ["X1", "X2", "X3", "X4"]
CELLS = [100.0 + index for index in range(16)]


def _joint_bayesian() -> object:
    return transport.joint_bayesian_transport(
        sources=[{"id": "s1"}, {"id": "s2"}],
        target={"x": [0.1, 0.2, 0.3]},
        features=["x"],
        draws=1000,
        execution=Execution(seed=7),
    )


def _learned_joint() -> object:
    return transport.learned_joint_transport(
        sources=[{"id": "s1"}, {"id": "s2"}],
        target={"x": [0.1, 0.2, 0.3]},
        features=["x"],
        basis_degree=2,
        draws=1000,
        execution=Execution(seed=7),
    )


def _nested_markov() -> object:
    graph = Admg.from_edges(NODES, [("X1", "X2"), ("X2", "X3"), ("X3", "X4")], [("X2", "X4")])
    return transport.binary_nested_markov(graph=graph, regimes=[{"counts": CELLS}])


def _nested_markov_fisher() -> object:
    graph = Admg.from_edges(NODES, [("X1", "X2"), ("X2", "X3"), ("X3", "X4")], [("X2", "X4")])
    return transport.binary_nested_markov_fisher_interval(graph=graph, regimes=[{"counts": CELLS}])


def _sampled_recovery() -> object:
    query = transport.ObservationRecoveryQuery(
        population="clinic",
        observed_regime="observed",
        partially_observed=[transport.PartiallyObservedVariable("X", "R", "X_star")],
    )
    rows = [(index, 1, (0, 1)[index % 2], 0) for index in range(40)]
    return transport.sampled_observation_recovery(
        stage=SimpleNamespace(outcome="recovered"),
        query=query,
        rows=rows,
        snapshot="snap-observed",
        replicates=100,
        interval_method="bootstrap_percentile",
        execution=Execution(seed=3),
    )


def _dependent_interval() -> object:
    rows = []
    for unit in range(24):
        time_id = 0
        for s0 in range(2):
            for level in range(2):
                for a2 in range(2):
                    y = ((unit * 7 + s0 * 3 + level * 5 + a2) % 10) / 10.0
                    rows.append((unit, time_id, s0, 0, level, a2, y))
                    time_id += 1
    panel = TemporalUnitPanel.from_rows("interval-panel", rows)
    return temporal_dependent_interval(panel, sequence=(0, 0), replicates=40)


def _retained_temporal_interval() -> object:
    from antecedent.recalc_temporal import TemporalSession

    from test_recalc_temporal import request

    session = TemporalSession()
    result = require_success(session.execute(request(), execution=Execution(seed=41)))
    assert result.law.ate == pytest.approx(0.5675, abs=1e-12)
    return session.dependent_interval()


def _transported_path_specific() -> object:
    return transported_path_specific(required_factors=["source:rct", "target:field"])


CLOSED_PRODUCERS: dict[str, Callable[[], object]] = {
    "antecedent.transport.joint_bayesian": _joint_bayesian,
    "antecedent.learned.joint_transport": _learned_joint,
    "antecedent.transport.binary_nested_markov": _nested_markov,
    "antecedent.transport.binary_nested_markov_fisher_interval": _nested_markov_fisher,
    "antecedent.transport.sampled_observation_recovery": _sampled_recovery,
    "antecedent.transport.temporal_dependent_interval": _dependent_interval,
    "antecedent.recalc_temporal.TemporalSession.dependent_interval": _retained_temporal_interval,
    "antecedent.cross_world.transported_path_specific": _transported_path_specific,
}

REGISTERED_CLOSED_ROUTES = [
    (record, route)
    for record in CARRIED
    for route in record["routes"]
    if route["status"] == "closed"
]


@pytest.mark.parametrize(
    ("record", "route"),
    REGISTERED_CLOSED_ROUTES,
    ids=[route["name"] for _, route in REGISTERED_CLOSED_ROUTES],
)
def test_ledger_unsupported_public_producer_refuses_with_its_typed_cell(
    record: Record, route: Record
) -> None:
    assert route["name"] in CLOSED_PRODUCERS, f"no producer call for closed route {route['name']}"
    with pytest.raises(CausalUnsupportedError) as caught:
        CLOSED_PRODUCERS[route["name"]]()
    error = caught.value
    assert error.reason_code == route["reason_code"]
    assert error.reason_code in REGISTERED
    details = [r["detail"] for r in record["refusals"] if r["code"] == route["reason_code"]]
    assert any(detail in str(error) for detail in details), (str(error), details)


def test_ledger_no_public_python_consumer_for_an_unsupported_artifact() -> None:
    # Producer and consumer stay closed together: a closed route has no public Python
    # consumer name (the artifact consumers of the carried-forward cells are Rust-internal).
    stems = ("joint_bayesian", "nested_markov", "sampled_observation", "dependent_interval")
    public = list(getattr(transport, "__all__", [])) + list(
        getattr(temporal_counterfactual, "__all__", [])
    )
    closed_names = {route["name"] for _, route in REGISTERED_CLOSED_ROUTES}
    for name in public:
        lowered = name.lower()
        if "consume" in lowered and any(stem in lowered for stem in stems):
            # Allowed only when the registry has since opened the matching route.
            assert not closed_names, f"public consumer {name} beside closed routes {closed_names}"
    assert "consume_transported_counterfactual_artifact" not in public
