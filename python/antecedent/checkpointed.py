"""Checkpoint, resume and reopen compiled operations made of independent work units.

Some compiled operations are long runs of independent units: the replicates of a shared-row
bootstrap, or the chains of a posterior sampler. A unit's result depends on the operation's
declaration and the unit's index alone, each unit draws from its own random stream, and the
published result reduces the units in index order. For those operations a run can stop after any
number of units, be retained, and finish later, in this process or another one, and publish the
same numbers an uninterrupted run publishes, bit for bit.

An operation that does not declare those guarantees is refused with
``unit_checkpoint.not_eligible``: a method with no unit boundary to resume at, units that share
one random stream, or a reduction that depends on completion order.

A :class:`Checkpoint` holds the completed units and no claim: no estimate, interval or decision.
It is bound to the compiled program, the input rows or counts, the exact native build and the
random stream scheme, so state from another declaration, input or build is refused. Retain
``identity`` apart from ``data``; resuming checks the bytes against it. A unit delivered twice
contributes once; two different payloads for one unit are refused. Cancellation before the result
is published leaves the retained checkpoint valid and publishes nothing.

:func:`save` stores a checkpoint and the declaration it resumes from as a compiled study;
:func:`open_operation` reopens it under the identity the writer returned, and :func:`resume`
continues it to completion.

Progress reports units completed over total units under the operation's declared stages
(``checkpoint_restore``, the unit stage, ``reduce``) through ``Execution.on_progress``; the
same stages arrive with their counts through ``Execution.on_stage`` and the
:func:`antecedent.aio.stream_operation` events.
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
from .compiled_study import StudyBody, open_study, write
from .errors import CausalTypeError, CausalValueError, StructuredRefusal
from .execution import Execution, resolve_execution

if TYPE_CHECKING:
    from .graph import Admg
    from .transport._cpdag_scenarios import (
        RowTable,
        ScenarioCovarianceResult,
        ScenarioEstimator,
    )
    from .transport._nested_posterior import NestedMarkovPosteriorCandidate, NestedMarkovPrior

__all__ = [
    "Checkpoint",
    "CheckpointRefusal",
    "NESTED_MARKOV_POSTERIOR",
    "SCENARIO_COVARIANCE",
    "SavedOperation",
    "nested_markov_posterior",
    "open_operation",
    "resume",
    "save",
    "scenario_covariance",
]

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


@dataclass(frozen=True, slots=True)
class SavedOperation:
    """A saved checkpoint: the container bytes and the identity retained apart from them."""

    data: bytes
    expected_identity: str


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
    from .transport._nested_posterior import NestedMarkovPosteriorCandidate as Candidate

    return Candidate._from_native(result)


def _advance(
    operation: str,
    declaration: bytes,
    work: int,
    held: Sequence[Checkpoint],
    execution: Execution | None,
) -> Checkpoint | Any:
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


def scenario_covariance(
    table: RowTable,
    scenarios: Sequence[ScenarioEstimator],
    *,
    method: str = "shared_row_bootstrap",
    replicates: int = 2000,
    max_failure_fraction: float = 0.0,
    max_compositions: int = 4_000_000,
    work: int | None = None,
    execution: Execution | None = None,
) -> Checkpoint | ScenarioCovarianceResult:
    """Run at most ``work`` replicates of the shared-row bootstrap covariance.

    The declaration is :func:`antecedent.transport.advanced.scenario_shared_covariance`'s, and
    the seed is the ``execution`` seed at this first step; later steps use the declaration's.
    Each replicate draws its rows from ``(seed, replicate)`` alone. With ``work`` omitted every
    replicate runs and the covariance is returned; otherwise a :class:`Checkpoint` is returned
    until the last replicate is held, and :func:`resume` publishes exactly the covariance
    :func:`~antecedent.transport.advanced.scenario_shared_covariance` returns under the same
    declaration.

    ``method="exact_enumeration"`` walks one composition tree with no unit boundary and is
    refused with ``unit_checkpoint.not_eligible``.
    """
    from .transport._cpdag_scenarios import (
        RowTable,
        ScenarioEstimator,
        _covariance_spec,
        _method_wire,
    )

    if not isinstance(table, RowTable):
        raise CausalTypeError("table must be a RowTable")
    declared = tuple(scenarios)
    if any(not isinstance(s, ScenarioEstimator) for s in declared):
        raise CausalTypeError("scenarios must be ScenarioEstimator values")
    execution = resolve_execution(execution)
    spec = _covariance_spec(
        table,
        declared,
        _method_wire(
            method, replicates, execution.seed, max_failure_fraction, max_compositions, 0.0
        ),
    )
    return _advance(
        SCENARIO_COVARIANCE,
        _canonical(spec),
        replicates if work is None else work,
        (),
        execution,
    )


def nested_markov_posterior(
    *,
    graph: Admg,
    regimes: Sequence[Mapping[str, Any]],
    max_iterations: int = 50_000,
    tolerance: float = 1e-11,
    prior: NestedMarkovPrior | None = None,
    work: int | None = None,
    execution: Execution | None = None,
) -> Checkpoint | NestedMarkovPosteriorCandidate:
    """Run at most ``work`` independently seeded chains of the nested-Markov posterior.

    The declaration is :func:`antecedent.transport.advanced.binary_nested_markov`'s, with its
    fixed sampler: four chains, each drawing from ``(seed, chain)`` alone. With ``work`` omitted
    every chain runs and the posterior candidate is returned; otherwise a :class:`Checkpoint` is
    returned until the last chain is held, and :func:`resume` publishes exactly the candidate an
    uninterrupted run publishes. The candidate keeps the standing of the direct candidate
    (``calibration`` is ``not_measured``).
    """
    from .transport._advanced_producers import _nested_arguments
    from .transport._nested_posterior import NestedMarkovPrior

    execution = resolve_execution(execution)
    names, directed, bidirected, tables = _nested_arguments(
        graph, regimes, max_iterations, tolerance
    )
    if prior is None:
        prior = NestedMarkovPrior()
    if not isinstance(prior, NestedMarkovPrior):
        raise CausalTypeError("prior must be a NestedMarkovPrior", reason_code="invalid_argument")
    if not 1 <= max_iterations <= 200_000:
        raise CausalValueError(
            "nested_markov.bayesian_invalid_options: max_iterations must lie in 1..=200000",
            reason_code="invalid_argument",
        )
    alpha, beta = prior._wire()
    declaration = _canonical(
        {
            "variables": list(names),
            "directed": [list(edge) for edge in directed],
            "bidirected": [list(edge) for edge in bidirected],
            "regimes": [[fixed, list(levels), list(cells)] for fixed, levels, cells in tables],
            "max_iterations": max_iterations,
            "tolerance": float(tolerance),
            "alpha": list(alpha),
            "beta": list(beta),
            "seed": execution.seed,
        }
    )
    return _advance(NESTED_MARKOV_POSTERIOR, declaration, 4 if work is None else work, (), execution)


def resume(
    checkpoint: Checkpoint,
    *,
    work: int | None = None,
    deliveries: Sequence[Checkpoint] = (),
    execution: Execution | None = None,
) -> Checkpoint | Any:
    """Continue a checkpointed operation, running at most ``work`` units not yet held.

    With ``work`` omitted every remaining unit runs and the result is returned. ``deliveries``
    are further checkpoints of the same operation (for example from another worker): a unit held
    more than once contributes once, and a unit held with two payloads is refused with
    ``unit_checkpoint.conflicting_delivery``. State bound to another declaration, input, native
    build or stream scheme, or whose bytes differ from ``identity``, is refused with
    ``unit_checkpoint.binding_mismatch``. The result is the uninterrupted run's, bit for bit.
    """
    if not isinstance(checkpoint, Checkpoint):
        raise CausalTypeError("checkpoint must be a Checkpoint")
    held = (checkpoint, *deliveries)
    remaining = max(1, checkpoint.remaining)
    return _advance(
        checkpoint.operation,
        checkpoint.declaration,
        remaining if work is None else work,
        held,
        execution,
    )


def save(checkpoint: Checkpoint) -> SavedOperation:
    """Store a checkpoint and its declaration as a compiled study.

    Retain ``expected_identity`` apart from ``data``: it binds the checkpoint's identity, the
    declaration and the operation, so another process reopens exactly this state and no other.
    """
    if not isinstance(checkpoint, Checkpoint):
        raise CausalTypeError("checkpoint must be a Checkpoint")
    invariant = _INVARIANT_MAGIC + _canonical(
        {
            "operation": checkpoint.operation,
            "identity": checkpoint.identity,
            "completed": checkpoint.completed,
            "total": checkpoint.total,
            "work_unit": checkpoint.work_unit,
            "declaration": hashlib.sha256(checkpoint.declaration).hexdigest(),
        }
    )
    written = write(
        invariant,
        [
            StudyBody("checkpoint", checkpoint.data),
            StudyBody("operation_declaration", checkpoint.declaration),
        ],
    )
    return SavedOperation(written.data, written.expected_identity)


def open_operation(data: bytes, expected_identity: str) -> Checkpoint:
    """Reopen a saved checkpoint under the identity :func:`save` returned.

    The container, its invariant and both bodies are checked; the declaration must be the one
    the invariant binds. The returned checkpoint continues with :func:`resume`, which checks
    its bytes against the retained checkpoint identity.
    """
    opened = open_study(bytes(data), expected_identity)
    invariant = opened.invariant
    bodies = opened.bodies
    if (
        opened.unresolved
        or not invariant.startswith(_INVARIANT_MAGIC)
        or "checkpoint" not in bodies
        or "operation_declaration" not in bodies
    ):
        raise _refusal(_BINDING_MISMATCH, "the saved study is not a checkpointed operation")
    info = json.loads(invariant[len(_INVARIANT_MAGIC) :])
    declaration = bodies["operation_declaration"]
    if info["operation"] not in _STAGES or (
        hashlib.sha256(declaration).hexdigest() != info["declaration"]
    ):
        raise _refusal(_BINDING_MISMATCH, "the saved declaration is not the one the study binds")
    return Checkpoint(
        operation=info["operation"],
        data=bytes(bodies["checkpoint"]),
        identity=info["identity"],
        completed=info["completed"],
        total=info["total"],
        work_unit=info["work_unit"],
        stages=_STAGES[info["operation"]],
        declaration=bytes(declaration),
    )
