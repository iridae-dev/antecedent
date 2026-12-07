"""Checkpoint state of compiled operations made of independent work units.

A shared-row bootstrap covariance (one unit per replicate) and a nested-Markov posterior (one
unit per chain) are long runs of independent units: a unit's result depends on the declaration
and the unit's index alone, each unit draws from its own random stream, and the result reduces
the units in index order. Those operations accept ``work`` and ``checkpoint`` on their ordinary
entry points; this module holds the retained state and the native step dispatch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any, cast

from . import _native
from ._refusal import raise_refusal
from .errors import CausalTypeError, CausalValueError, StructuredRefusal

if TYPE_CHECKING:
    from .execution import Execution


SCENARIO_COVARIANCE = "scenario_covariance"
NESTED_MARKOV_POSTERIOR = "nested_markov_posterior"

# The stages each operation declares, in order: restore, the unit stage, the reduction.
_STAGES = {
    SCENARIO_COVARIANCE: ("checkpoint_restore", "replicates", "reduce"),
    NESTED_MARKOV_POSTERIOR: ("checkpoint_restore", "chains", "reduce"),
}
_INVARIANT_MAGIC = b"ANTCHECKPOINT1\0"
_BINDING_MISMATCH = "unit_checkpoint.binding_mismatch"


class CheckpointRefusal(StructuredRefusal):
    """A typed refusal of a checkpointed operation (``unit_checkpoint.*`` details).

    ``detail`` is one of ``unit_checkpoint.not_eligible``, ``binding_mismatch``, ``malformed``,
    ``conflicting_delivery``, ``invalid_work``, ``resource_limit`` or ``cancelled``; the
    operation's own refusals keep their own details.
    """


def _refusal(detail: str, message: str, code: str = "invalid_argument") -> CheckpointRefusal:
    return CheckpointRefusal(
        {"code": code, "detail": detail, "message": message, "stage": "unit_checkpoint"}
    )


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """The completed units of an unfinished operation, and what resuming it needs.

    ``data`` and ``identity`` are the retained state and the identity to retain apart from it;
    ``declaration`` is the canonical declaration the operation resumes from. The checkpoint
    carries computation state only: it has no result and no claim standing.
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
        raise _refusal("unit_checkpoint.invalid_work", f"{what} must be at least one")
    return value


def _stage(execution: Execution, name: str, payload: dict[str, Any]) -> None:
    execution._report_stage(name, payload)


def _covariance_step(
    declaration: bytes, work: int, deliveries: list[tuple[bytes, str]], execution: Execution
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
    declaration: bytes, work: int, deliveries: list[tuple[bytes, str]], execution: Execution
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


def _publish(operation: str, result: Any) -> Any:
    if operation == SCENARIO_COVARIANCE:
        from .transport._cpdag_scenarios import _covariance_result

        return _covariance_result(json.loads(result.payload_json), run=result)
    from ._measured_inference import MeasuredInference

    return MeasuredInference._from_native(result)


def advance(
    operation: str,
    declaration: bytes,
    work: int,
    held: Sequence[Checkpoint],
    execution: Execution | None,
) -> Checkpoint | Any:
    from .execution import resolve_execution

    execution = resolve_execution(execution)
    _positive(work, "work")
    for state in held:
        if not isinstance(state, Checkpoint):
            raise CausalTypeError("delivered state must be Checkpoint values")
        if state.operation != operation or state.declaration != declaration:
            raise _refusal(
                _BINDING_MISMATCH, "a delivered checkpoint belongs to another declared operation"
            )
    stages = _STAGES[operation]
    deliveries = [(state.data, state.identity) for state in held]
    _stage(execution, stages[0], {"operation": operation, "deliveries": len(deliveries)})
    step = _covariance_step if operation == SCENARIO_COVARIANCE else _posterior_step
    report, data, result, refusal = step(declaration, work, deliveries, execution)
    raise_refusal(refusal, CheckpointRefusal)
    wire = json.loads(report)
    if tuple(wire["stages"]) != stages:
        raise CausalValueError("the native operation declares other stages than this module")
    counts = {"operation": operation, "completed": wire["completed"], "total": wire["total"]}
    _stage(execution, stages[1], counts)
    if result is not None:
        _stage(execution, stages[2], counts)
        return _publish(operation, result)
    return Checkpoint(
        operation=operation,
        data=bytes(data),
        identity=wire["identity"],
        completed=wire["completed"],
        total=wire["total"],
        work_unit=wire["work_unit"],
        stages=stages,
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
