"""Compile, run and replay a graph of declared-law operations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _native, _retained
from ._artifact_protocol import ExportedArtifact, artifact_consumer, container_bytes
from ._scientific import ScientificResult
from ._validate import name
from .decision import Contract
from .errors import CausalTypeError
from .execution import Execution, resolve_execution
from .joint_distribution import ScientificQuantity
from .nowcast import NowcastDeclaration, ReconciliationPlan, _dumps, _run

__all__ = [
    "DecideNode",
    "LawPlan",
    "PreparedLawPlan",
    "LawPlanNodeResult",
    "LawPlanResult",
    "NowcastNode",
    "ReconcileNode",
    "consume_law_plan_artifact",
]


@dataclass(frozen=True, slots=True)
class NowcastNode:
    """Produce the joint predictive law of the declared nowcast targets."""

    id: str
    declaration: NowcastDeclaration


@dataclass(frozen=True, slots=True)
class DecideNode:
    """Score a decision contract against the named input laws."""

    id: str
    inputs: Sequence[str]
    contract: Contract
    laws: Sequence[Sequence[ScientificQuantity]]
    assumed_regimes: Sequence[Sequence[str]] | None = None
    draws: int = 256
    seed: int = 0


def _decision_declaration(node: DecideNode) -> dict[str, Any]:
    exported = bytes(node.contract.export())
    regimes = node.assumed_regimes
    if regimes is not None and len(regimes) != len(node.laws):
        raise CausalTypeError("assumed regimes must name each input law")
    laws = []
    for index, quantities in enumerate(node.laws):
        binding: dict[str, Any] = {"quantities": [quantity._wire() for quantity in quantities]}
        if regimes is not None:
            binding["assumed_intervention_regimes"] = [
                name(regime, "regime") for regime in regimes[index]
            ]
        laws.append(binding)
    return {
        "contract": list(exported),
        "contract_identity": node.contract.identity,
        "laws": laws,
        "draws": node.draws,
        "seed": node.seed,
    }


@dataclass(frozen=True, slots=True)
class ReconcileNode:
    """Reconcile a previous node's law with a declared aggregation structure."""

    id: str
    input: str
    declaration: ReconciliationPlan


@dataclass(frozen=True, slots=True)
class LawPlan:
    """An ordered graph with node IDs for the inputs and the final output."""

    nodes: Sequence[NowcastNode | ReconcileNode | DecideNode]
    output: str

    def run(self, *, execution: Execution | None = None) -> LawPlanResult:
        """Compile and execute all nodes as one study."""
        payload, artifact = _run(execution, _native.law_plan_run, self._declaration())
        return _result(payload, bytes(artifact))

    def prepare(self, *, execution: Execution | None = None) -> PreparedLawPlan:
        """Check the graph and bind each node without running its operation."""
        policy = resolve_execution(execution)
        return PreparedLawPlan(_run(policy, _native.law_plan_prepare, self._declaration()), policy)

    def _declaration(self) -> str:
        nodes = []
        operation: dict[str, Any]
        for node in self.nodes:
            if isinstance(node, NowcastNode) and isinstance(node.declaration, NowcastDeclaration):
                operation = {"operation": "nowcast"}
            elif isinstance(node, ReconcileNode) and isinstance(
                node.declaration, ReconciliationPlan
            ):
                operation = {"operation": "reconcile", "input": name(node.input, "input node")}
            elif isinstance(node, DecideNode) and isinstance(node.contract, Contract):
                operation = {
                    "operation": "decide",
                    "inputs": [name(item, "input node") for item in node.inputs],
                }
                declaration = _decision_declaration(node)
            else:
                raise CausalTypeError("each node must have a supported operation and declaration")
            nodes.append(
                {
                    **operation,
                    "id": name(node.id, "node ID"),
                    "declaration": declaration
                    if isinstance(node, DecideNode)
                    else node.declaration.to_wire(),
                }
            )
        return _dumps({"nodes": nodes, "output": name(self.output, "output node")})


@dataclass(frozen=True, slots=True)
class PreparedLawPlan:
    """A retained checked graph. Execution publishes only after all nodes succeed."""

    _handle: _native.PreparedLawPlan
    _execution: Execution

    def run(self, *, execution: Execution | None = None) -> LawPlanResult:
        """Execute all nodes and export a fresh sealed graph result."""
        payload, artifact = _run(
            self._execution if execution is None else execution, self._handle.run
        )
        return _result(payload, bytes(artifact))


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class LawPlanNodeResult(ScientificResult):
    """A named law and its values in column order."""

    id: str
    unit: str
    names: tuple[str, ...]
    identity: str
    content_digest: str
    mean: np.ndarray | None
    covariance: np.ndarray | None
    draws: np.ndarray | None


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class LawPlanResult(ScientificResult):
    """The node laws and the compiled graph identity."""

    identity: str
    nodes: tuple[LawPlanNodeResult, ...]
    output_id: str
    _artifact_bytes: bytes = field(repr=False, compare=False)
    _measurement: Any | None = field(default=None, repr=False, compare=False)

    @property
    def output(self) -> LawPlanNodeResult:
        """The result of the declared output node."""
        return next(node for node in self.nodes if node.id == self.output_id)

    def export(self) -> bytes:
        """Return the artifact that replays the entire graph."""
        return self._artifact_bytes


def _result(payload: str, artifact: bytes) -> LawPlanResult:
    wire = json.loads(payload)
    nodes = tuple(
        LawPlanNodeResult(
            id=node["id"],
            unit=node["unit"],
            names=tuple(node["names"]),
            identity=node["identity"],
            content_digest=node["content_digest"],
            mean=np.asarray(node["mean"]) if "mean" in node else None,
            covariance=np.asarray(node["covariance"]) if "covariance" in node else None,
            draws=np.asarray(node["draws"]) if "draws" in node else None,
        )
        for node in wire["nodes"]
    )
    return LawPlanResult(
        wire["identity"], nodes, wire["output"], artifact, _measurement=wire.get("measurement")
    )


@artifact_consumer(
    proof="law_plan.consume_law_plan_artifact: recompiles the graph and verifies every replayed node identity and content digest",
    replayable=True,
)
def consume_law_plan_artifact(
    artifact: bytes | ExportedArtifact[LawPlanResult],
    expected_identity: str | None = None,
    *,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> LawPlanResult:
    """Replay the graph and verify its node commitments and any independently retained identity."""
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.law_plan.consume_law_plan_artifact",
        "consume_law_plan_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    data = container_bytes(artifact)
    return _result(_run(execution, _native.law_plan_consume, data, expected_identity), data)
