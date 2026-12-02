"""Composition exit: the closed producers the evidence ledger carries forward.

The registry consistency of every ledger cell (provenance, fixtures, oracle kinds, route
status and coverage records) is checked by the gates (``scripts/check_evidence_ledger.py``,
``scripts/gate_provenance_schema.py``) over committed data. This file calls the public producers
of the carried-forward closed routes, whose refusals hold in every build, and checks that a closed
artifact has no public Python consumer.

Composes the committed refusal tests ``test_advanced_producers.py``,
``test_temporal_extensions.py`` and ``test_temporal_counterfactual.py`` by copying their request
builders.
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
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

Record = dict[str, Any]


def load_toml(relative: str) -> dict[str, Any]:
    with (ROOT / relative).open("rb") as handle:
        return tomllib.load(handle)


CAPABILITY = load_toml("assurance/support/capability_records.toml")
LEDGER = load_toml("assurance/verification/evidence_ledger.toml")
LEDGER_IDS = {cell["id"] for cell in LEDGER["cell"]}
#: The not-supported records whose closed routes keep a named public producer to call.
CARRIED_IDS = frozenset({"counterfactual.transported_path_specific"})
CARRIED = [
    r
    for r in CAPABILITY["record"]
    if r["id"] in LEDGER_IDS and r["id"] in CARRIED_IDS
    and r["id"] not in load_toml("assurance/support/generated/capability_units.toml")["units"]
]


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
