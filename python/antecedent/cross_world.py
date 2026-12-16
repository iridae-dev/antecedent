"""Path-specific edge interventions on a fixed Markovian DAG.

One cell: which edges of a supplied explicit DAG see the intervened treatment
value and which see the baseline, evaluated as ``E[Y_1] - E[Y_0]`` with one
abduced exogenous term per unit and variable shared by both worlds. The natural
direct effect is the edge set ``{treatment -> outcome}`` and the natural indirect
effect is ``{treatment -> mediator, mediator -> outcome}``.

The claim is a point. No sampling interval or posterior is published, and
accepted, uncertain, latent-confounded (``Admg``), equivalence-class and
temporal structures are refused. This is not general counterfactual
identification: an edge set with a recanting witness is refused with
``cross_world_not_identified``, and the artifact stores the derivation
(assumptions, rerouted edges, the counterfactual nodes the estimand needs) that
a consumer replays from the stored graph, query and table (same evaluator, plus a
separate closed-form recomputation for both mechanism families).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import _retained
from ._artifact_protocol import container_bytes
from ._columns import coerce_fields
from ._data import as_columns
from ._native import (
    NativeCrossWorldPlan as _NativePlan,
)
from ._native import (
    consume_cross_world_edge_contrast_artifact as _consume,
)
from ._native import evaluate_cross_world_edge_contrast as _evaluate
from ._native import (
    prepare_cross_world_edge_contrast as _prepare,
)
from ._validate import nonempty_name as _name
from .accepted_graph import AcceptedGraph
from .errors import CausalTypeError, CausalUnsupportedError, CausalValueError
from .execution import Execution, native_controls, resolve_execution
from .graph import Dag

__all__ = [
    "CrossWorldEffect",
    "PreparedCrossWorldEffect",
    "prepare",
    "EdgeIntervention",
    "consume_cross_world_artifact",
    "path_specific_effect",
]

_MECHANISMS = ("linear_gaussian", "non_separable_basis")


@dataclass(frozen=True, slots=True)
class EdgeIntervention:
    """Which edges see the intervened treatment value.

    ``edges`` lists the graph edges whose child reads its parent from the
    intervened world (treatment ``active``); every other edge reads the baseline
    world (treatment ``control``). The set is canonicalized, so its order does not
    matter.
    """

    treatment: str
    outcome: str
    control: float
    active: float
    edges: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _name(self.treatment, "treatment")
        _name(self.outcome, "outcome")
        if self.treatment == self.outcome:
            raise CausalValueError(
                "cross_world.invalid_query: treatment and outcome must be distinct",
                reason_code="invalid_argument",
            )
        control, active = float(self.control), float(self.active)
        if not (math.isfinite(control) and math.isfinite(active)) or control == active:
            raise CausalValueError(
                "cross_world.invalid_query: treatment levels must be finite and distinct",
                reason_code="invalid_argument",
            )
        edges = tuple(sorted({(_name(a, "edge"), _name(b, "edge")) for a, b in self.edges}))
        coerce_fields(self, control=control)
        coerce_fields(self, active=active)
        coerce_fields(self, edges=edges)

    @classmethod
    def natural_direct(
        cls,
        treatment: str,
        mediator: str,
        outcome: str,
        *,
        control: float = 0.0,
        active: float = 1.0,
    ) -> EdgeIntervention:
        """``Y(active, M(control)) - Y(control, M(control))``: the edge ``treatment -> outcome``."""
        _name(mediator, "mediator")
        return cls(treatment, outcome, control, active, ((treatment, outcome),))

    @classmethod
    def natural_indirect(
        cls,
        treatment: str,
        mediator: str,
        outcome: str,
        *,
        control: float = 0.0,
        active: float = 1.0,
    ) -> EdgeIntervention:
        """``Y(control, M(active)) - Y(control, M(control))``: the path through the mediator."""
        _name(mediator, "mediator")
        return cls(
            treatment, outcome, control, active, ((treatment, mediator), (mediator, outcome))
        )


@dataclass(frozen=True, slots=True)
class CrossWorldEffect:
    """The point, its per-unit contrasts, the derivation and the artifact.

    ``unit_effects`` holds one contrast per unit (row order), each computed from
    that unit's own abduced exogenous terms in both worlds; the point is their
    mean. ``data_digest`` identifies the factual table the point was computed on.
    ``independently_verified`` is true on a consumed artifact (either mechanism
    family) whose point a separate implementation (ordinary least squares for
    ``linear_gaussian``, a QR basis regression for ``non_separable_basis``)
    reproduced; it stays false for a singular or ill-conditioned design, which is
    replay-verified only. Consistency (a unit's observed values are its values
    under the treatment received) is a named assumption that holds by construction
    of abduction; it is not checked from the data.
    """

    point: float
    unit_effects: tuple[float, ...]
    witness: Mapping[str, Any]
    query_text: str
    mechanism: str
    artifact: bytes
    data_digest: str = ""
    independently_verified: bool = False


def _effect(payload: tuple[str, bytes]) -> CrossWorldEffect:
    body = json.loads(payload[0])
    return CrossWorldEffect(
        point=float(body["point"]),
        unit_effects=tuple(float(x) for x in body["unit_effects"]),
        witness=body["witness"],
        query_text=body["query_text"],
        mechanism=body["mechanism"],
        artifact=bytes(payload[1]),
        data_digest=str(body["data_digest"]),
        independently_verified=bool(body["independently_verified"]),
    )


def _refuse_structure(graph: object) -> None:
    if isinstance(graph, Dag):
        return
    if isinstance(graph, AcceptedGraph) or hasattr(graph, "nodes"):
        raise CausalUnsupportedError(
            "cross_world.graph_outside_contract: only a supplied explicit Dag is supported; "
            "accepted, uncertain, latent-confounded (Admg), equivalence-class and temporal "
            "structures are refused",
            reason_code="route_not_supported",
        )
    raise CausalTypeError("graph must be a Dag")


def path_specific_effect(
    graph: Dag,
    data: Any,
    intervention: EdgeIntervention,
    *,
    mechanism: str = "linear_gaussian",
    uncertainty: str | None = None,
    execution: Execution | None = None,
) -> CrossWorldEffect:
    """Evaluate a path-specific edge contrast on ``graph`` and ``data``.

    ``mechanism`` is ``"linear_gaussian"`` (separable) or ``"non_separable_basis"``
    (a cross-parent basis for the outcome, which makes each unit's abduced
    disturbance observable in the answer). ``uncertainty`` must be ``None``: any
    interval or Bayesian request is refused, the claim is point-only.
    """
    inputs = _edge_inputs(graph, data, intervention, mechanism)
    execution = resolve_execution(execution)
    return _effect(
        execution._call(
            _evaluate,
            *inputs,
            mechanism=mechanism,
            interval_requested=uncertainty is not None,
            seed=execution.seed,
        )
    )


def _edge_inputs(
    graph: Dag, data: Any, intervention: EdgeIntervention, mechanism: str
) -> tuple[Any, ...]:
    _refuse_structure(graph)
    if not isinstance(intervention, EdgeIntervention):
        raise CausalTypeError("intervention must be an EdgeIntervention")
    if mechanism not in _MECHANISMS:
        raise CausalValueError(f"mechanism must be one of {_MECHANISMS}")
    names, columns = as_columns(data)
    return (
        names,
        columns,
        list(graph.edges()),
        intervention.treatment,
        intervention.outcome,
        intervention.control,
        intervention.active,
        list(intervention.edges),
    )


def prepare(
    graph: Dag,
    data: Any,
    intervention: EdgeIntervention,
    *,
    mechanism: str = "linear_gaussian",
    uncertainty: str | None = None,
    execution: Execution | None = None,
) -> PreparedCrossWorldEffect:
    """Bind the DAG, factual table and edge intervention without fitting.

    Each run checks the witness and fits the mechanisms again.
    """
    inputs = _edge_inputs(graph, data, intervention, mechanism)
    execution = resolve_execution(execution)
    plan = execution._call(
        _prepare,
        *inputs,
        mechanism=mechanism,
        interval_requested=uncertainty is not None,
        seed=execution.seed,
    )
    return PreparedCrossWorldEffect(plan, execution)


@dataclass(frozen=True, slots=True)
class PreparedCrossWorldEffect:
    """A fixed factual table and cross-world edge declaration."""

    _plan: _NativePlan
    _execution: Execution

    def run(self, *, execution: Execution | None = None) -> CrossWorldEffect:
        """Fit and evaluate under the chosen execution policy."""
        policy = self._execution if execution is None else resolve_execution(execution)
        return _effect(policy._call(self._plan.run, policy.seed))


def consume_cross_world_artifact(
    artifact: bytes,
    *,
    expected_data_digest: str | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> CrossWorldEffect:
    """Replay an exported artifact from its stored premises and accept only an identical one.

    ``expected_data_digest`` (a result's ``data_digest``) additionally requires the artifact's
    factual table to be the caller's: an artifact computed on other data is refused.

    The replay uses the same evaluator plus a separate closed-form recomputation
    of the point for both mechanism families. It detects corruption and re-sealed
    edits that change the derivation or the point; it does not detect a producer
    that seals a wrong table or query on purpose.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.cross_world.consume_cross_world_artifact",
        "antecedent.cross_world.consume_cross_world_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_data_digest is not None,
    )
    artifact = container_bytes(artifact)
    if not isinstance(artifact, bytes | bytearray | memoryview):
        raise CausalTypeError("artifact must be bytes")
    if expected_data_digest is not None and not isinstance(expected_data_digest, str):
        raise CausalTypeError("expected_data_digest must be a string")
    execution = resolve_execution(execution)
    return _effect(
        execution._call(
            _consume,
            bytes(artifact),
            expected_data_digest=expected_data_digest,
            **native_controls(execution, seed="seed"),
        )
    )
