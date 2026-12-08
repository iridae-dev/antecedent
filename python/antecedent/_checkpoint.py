"""Checkpoint state of compiled operations made of independent work units.

A shared-row bootstrap covariance (one unit per replicate), a nested-Markov posterior (one unit
per chain) and a policy rollout (one unit per rollout stream) are long runs of independent
units: a unit's result depends on the declaration and the unit's index alone, each unit draws
from its own random stream, and the result reduces the units in index order. Those operations
accept ``work`` and ``checkpoint`` on their ordinary entry points, and the ordinary call is the
same native step asked for every unit not yet held; this module holds the retained state and
the native step dispatch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from . import _native
from . import _reason_details as reason_details
from ._refusal import raise_refusal
from .errors import CausalTypeError, StructuredRefusal

if TYPE_CHECKING:
    from .execution import Execution


SCENARIO_COVARIANCE = "scenario_covariance"
NESTED_MARKOV_POSTERIOR = "nested_markov_posterior"
POLICY_ROLLOUT = "policy_rollout"

OPERATIONS = frozenset({SCENARIO_COVARIANCE, NESTED_MARKOV_POSTERIOR, POLICY_ROLLOUT})
_INVARIANT_MAGIC = b"ANTCHECKPOINT1\0"
_BINDING_MISMATCH = reason_details.unit_checkpoint.BINDING_MISMATCH
_FAMILY = "unit_checkpoint."


class CheckpointRefusal(StructuredRefusal):
    """A typed refusal of a checkpointed operation (``unit_checkpoint.*`` details).

    ``detail`` is one of ``unit_checkpoint.not_eligible``, ``binding_mismatch``, ``malformed``,
    ``conflicting_delivery``, ``invalid_work``, ``resource_limit`` or ``cancelled``; the
    operation's own refusals keep their own details and their own refusal class.
    """


def _refusal(detail: str, message: str, code: str = "invalid_argument") -> CheckpointRefusal:
    return CheckpointRefusal(
        {"code": code, "detail": detail, "message": message, "stage": "unit_checkpoint"}
    )


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """The completed units of an unfinished operation, and what resuming it needs.

    ``data`` and ``identity`` are the retained state and the identity to retain apart from it;
    ``declaration`` is the canonical declaration the operation resumes from and ``stages`` the
    stage names the native operation reports its progress under. The checkpoint carries
    computation state only: it has no result and no claim standing.
    """

    operation: str
    data: bytes = field(repr=False)
    identity: str
    completed: int
    total: int
    work_unit: str
    stages: tuple[str, ...]
    declaration: bytes = field(repr=False)

    @property
    def remaining(self) -> int:
        """Units not yet completed."""
        return self.total - self.completed


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@cache
def _implementation() -> tuple[int, ...]:
    with open(_native.__file__, "rb") as extension:
        return tuple(hashlib.file_digest(extension, "sha256").digest())


def _positive(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CausalTypeError(f"{what} must be an integer")
    if value < 1:
        raise _refusal(
            reason_details.unit_checkpoint.INVALID_WORK, f"{what} must be at least one"
        )
    return value


def _covariance_step(
    declaration: bytes, work: int | None, deliveries: list[tuple[bytes, str]], execution: Execution
) -> tuple[Any, ...]:
    return cast(
        "tuple[Any, ...]",
        execution._call(
            _native.scenario_covariance_step,
            declaration.decode(),
            work,
            _implementation(),
            deliveries=deliveries,
        ),
    )


def _posterior_step(
    declaration: bytes, work: int | None, deliveries: list[tuple[bytes, str]], execution: Execution
) -> tuple[Any, ...]:
    wire = json.loads(declaration)
    return cast(
        "tuple[Any, ...]",
        execution._call(
            _native.nested_markov_posterior_step,
            wire["variables"],
            [tuple(edge) for edge in wire["directed"]],
            [tuple(edge) for edge in wire["bidirected"]],
            [(fixed, levels, cells) for fixed, levels, cells in wire["regimes"]],
            wire["max_iterations"],
            wire["tolerance"],
            wire["alpha"],
            wire["beta"],
            wire["seed"],
            work,
            _implementation(),
            deliveries=deliveries,
        ),
    )


def _rollout_step(
    declaration: bytes, work: int | None, deliveries: list[tuple[bytes, str]], execution: Execution
) -> tuple[Any, ...]:
    wire = json.loads(declaration)
    report, data, result, refusal = execution._call(
        _native.sequential_rollout_step,
        json.dumps(wire["model"]),
        json.dumps(wire["policy"]),
        wire["seed"],
        wire["rollouts"],
        work,
        _implementation(),
        deliveries=deliveries,
    )
    return report, data, result, refusal


_STEPS = {
    SCENARIO_COVARIANCE: _covariance_step,
    NESTED_MARKOV_POSTERIOR: _posterior_step,
    POLICY_ROLLOUT: _rollout_step,
}


def _publish(operation: str, result: Any) -> Any:
    if operation == SCENARIO_COVARIANCE:
        from .transport._cpdag_scenarios import _covariance_result

        return _covariance_result(json.loads(result.payload_json), run=result)
    if operation == POLICY_ROLLOUT:
        from .sequential_evaluation import RolloutEstimate

        return RolloutEstimate(**json.loads(result))
    from ._measured_inference import MeasuredInference

    return MeasuredInference._from_native(result)


def advance(
    operation: str,
    declaration: bytes,
    work: int | None,
    held: Sequence[Checkpoint],
    execution: Execution | None,
    refusal: type[StructuredRefusal] | None = None,
) -> Checkpoint | Any:
    """Run one native step of ``operation`` and return its result or its retained state.

    ``work`` is the most units to run, and ``None`` runs every unit not yet held, which is the
    ordinary call. ``refusal`` is the operation's own refusal class, which an unbounded call
    raises for every refusal the native step reports in JSON; a bounded or resumed call raises
    :class:`CheckpointRefusal` for the checkpoint mechanism's own ``unit_checkpoint.*`` details.
    """
    from .execution import resolve_execution

    execution = resolve_execution(execution)
    if work is not None:
        _positive(work, "work")
    for state in held:
        if not isinstance(state, Checkpoint):
            raise CausalTypeError("delivered state must be Checkpoint values")
        if state.operation != operation or state.declaration != declaration:
            raise _refusal(
                _BINDING_MISMATCH, "a delivered checkpoint belongs to another declared operation"
            )
    deliveries = [(state.data, state.identity) for state in held]
    bounded = work is not None or bool(held)

    def refusal_class(wire: Mapping[str, Any]) -> type[StructuredRefusal]:
        own = refusal is None or (bounded and str(wire.get("detail", "")).startswith(_FAMILY))
        return CheckpointRefusal if own else cast("type[StructuredRefusal]", refusal)

    report, data, result, native_refusal = _STEPS[operation](
        declaration, work, deliveries, execution
    )
    raise_refusal(native_refusal, refusal_class)
    wire = json.loads(report)
    if result is not None:
        return _publish(operation, result)
    return Checkpoint(
        operation=operation,
        data=bytes(data),
        identity=wire["identity"],
        completed=wire["completed"],
        total=wire["total"],
        work_unit=wire["work_unit"],
        stages=tuple(wire["stages"]),
        declaration=declaration,
    )


def states(checkpoint: Checkpoint | Sequence[Checkpoint]) -> tuple[Checkpoint, ...]:
    """The retained states a call resumes from: one checkpoint, or several deliveries."""
    if isinstance(checkpoint, Checkpoint):
        return (checkpoint,)
    held = tuple(checkpoint)
    if not held or any(not isinstance(state, Checkpoint) for state in held):
        raise CausalTypeError("checkpoint must be a Checkpoint or a non-empty sequence of them")
    return held


def canonical(value: Mapping[str, Any]) -> bytes:
    """The canonical declaration bytes a checkpoint binds."""
    return _canonical(value)
