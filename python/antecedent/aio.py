"""Asyncio entry points for synchronous Antecedent execution."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from contextvars import copy_context
from dataclasses import dataclass, replace
from functools import partial
from threading import Event, Lock
from typing import Any, Generic, TypeVar, overload

from . import _native, prepared
from ._batch import BatchResult, PreparedBatch
from .cyclic import CyclicResult, PreparedCyclicFamily, PreparedCyclicSystem
from .errors import CausalCancelledError, CausalTypeError, CausalUnsupportedError
from .execution import Execution, resolve_execution
from .exposure_measurement import MeasuredAnalysis, PreparedMeasuredAnalysis
from .outcomes import Outcome
from .prepared import PreparedAnalysis

__all__ = [
    "OperationResult",
    "Progress",
    "Result",
    "Stage",
    "analyze",
    "estimate",
    "prepare",
    "run",
    "stream",
    "stream_operation",
]

T = TypeVar("T")
_PreparedStudy = PreparedAnalysis[Any] | PreparedBatch | PreparedMeasuredAnalysis
_CyclicStudy = PreparedCyclicFamily | PreparedCyclicSystem
_Study = _PreparedStudy | _CyclicStudy
_StudyT = TypeVar("_StudyT", bound=_PreparedStudy)


@dataclass(frozen=True, slots=True)
class Progress:
    """The fraction and stage reported by the execution progress observer."""

    fraction: float
    stage: str


@dataclass(frozen=True, slots=True)
class Stage:
    """A scientific stage name and the payload from the stage observer."""

    name: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Result(Generic[T]):
    """The final outcome, including any scientific refusal."""

    outcome: Outcome[T]


@dataclass(frozen=True, slots=True)
class OperationResult(Generic[T]):
    """The result of a streamed callable, in its original return type."""

    value: T


class _Events:
    """Coalesce adjacent progress updates before waking the event loop."""

    def __init__(self) -> None:
        self.ready = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        self._pending: list[Progress | Stage] = []
        self._lock = Lock()

    def push(self, event: Progress | Stage) -> None:
        with self._lock:
            if self._loop is None:
                return
            if not self._pending:
                self._loop.call_soon_threadsafe(self.ready.set)
            elif isinstance(event, Progress) and isinstance(self._pending[-1], Progress):
                self._pending[-1] = event
                return
            self._pending.append(event)

    def take(self) -> list[Progress | Stage]:
        self.ready.clear()
        with self._lock:
            pending = self._pending
            self._pending = []
            return pending

    def close(self) -> None:
        with self._lock:
            self._loop = None
            self._pending.clear()
            # asyncio.Event may keep a reference to the loop after waiting on it.
            self.ready = asyncio.Event()


def _controls(
    execution: Execution,
    events: _Events | None = None,
    *,
    stages: bool = False,
) -> tuple[Execution, _native.CancellationToken]:
    token = _native.CancellationToken() if execution.cancel is None else execution.cancel._child()
    progress, stage = execution.on_progress, execution.on_stage
    if events is None:
        return execution._with_async_controls(token, progress, stage), token

    def report_progress(fraction: float, name: str) -> None:
        events.push(Progress(fraction, name))
        if progress is not None:
            progress(fraction, name)

    def report_stage(name: str, payload: dict[str, Any]) -> None:
        events.push(Stage(name, dict(payload)))
        if stage is not None:
            stage(name, payload)

    controls = execution._with_async_controls(
        token, report_progress, report_stage if stages or stage is not None else None
    )
    return controls, token


def _submit(
    operation: Callable[[Execution], T], execution: Execution, token: _native.CancellationToken
) -> tuple[asyncio.Future[T], Event]:
    started = Event()

    def work() -> T:
        started.set()
        if token.is_cancelled():
            raise CausalCancelledError("execution cancelled before starting")
        return operation(execution)

    # Match to_thread's context propagation while keeping the worker exception on a
    # Future, including BaseExceptions raised by synchronous user callbacks.
    worker = asyncio.get_running_loop().run_in_executor(None, copy_context().run, work)
    return worker, started


async def _stop(
    worker: asyncio.Future[Any], token: _native.CancellationToken, started: Event
) -> None:
    interrupted = None
    if not worker.done():
        token.cancel()
        if not started.is_set():
            # If the job claims its executor slot concurrently, it sees the
            # cancelled token before entering the operation.
            worker.cancel()
            return
        done = asyncio.Event()
        worker.add_done_callback(lambda _: done.set())
        while not worker.done():
            try:
                await done.wait()
            except asyncio.CancelledError as error:
                interrupted = error
    if not worker.cancelled():
        worker.exception()
    if interrupted is not None:
        raise interrupted


async def _run(operation: Callable[[Execution], T], execution: Execution) -> T:
    controls, token = _controls(execution)
    worker, started = _submit(operation, controls, token)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await _stop(worker, token, started)
        raise


async def run(
    operation: Callable[..., T],
    /,
    *args: Any,
    execution: Execution | None = None,
    **kwargs: Any,
) -> T:
    """Await a synchronous operation that accepts an `execution` keyword.

    The operation receives a per-call cancellation token and shares the supplied policy's
    native admission pool. With no supplied policy it receives a derived `Execution()`.
    Arguments, return values and exceptions follow the operation's own Python API.
    The operation's route determines which execution controls it supports.
    """
    policy = resolve_execution(execution)

    def invoke(controls: Execution) -> T:
        return operation(*args, execution=controls, **kwargs)

    return await _run(invoke, policy)


async def analyze(
    data: Any, *, query: Any, execution: Execution | None = None, **declarations: Any
) -> Outcome[Any]:
    """Await :func:`antecedent.analyze` with the same data and declarations."""
    policy = resolve_execution(execution)

    def analyze_on_worker(controls: Execution) -> Outcome[Any]:
        outcome = prepared.analyze(data, query=query, execution=controls, **declarations)
        return _restore_execution(outcome, policy)

    return await _run(analyze_on_worker, policy)


async def prepare(
    data: Any, *, query: Any, execution: Execution | None = None, **declarations: Any
) -> PreparedAnalysis[Any] | PreparedMeasuredAnalysis:
    """Await :func:`antecedent.prepare` with the same data and declarations."""
    policy = resolve_execution(execution)

    def prepare_on_worker(controls: Execution) -> PreparedAnalysis[Any] | PreparedMeasuredAnalysis:
        study = prepared.prepare(data, query=query, execution=controls, **declarations)
        return _with_execution(study, policy)

    return await _run(prepare_on_worker, policy)


def _study_execution(study: _Study) -> Execution:
    if not isinstance(
        study,
        (
            PreparedAnalysis,
            PreparedBatch,
            PreparedMeasuredAnalysis,
            PreparedCyclicFamily,
            PreparedCyclicSystem,
        ),
    ):
        raise CausalTypeError("async estimation requires a prepared study")
    return resolve_execution(study.execution)


def _with_execution(study: _StudyT, execution: Execution) -> _StudyT:
    if isinstance(study, PreparedMeasuredAnalysis):
        return replace(
            study,
            execution=execution,
            studies=tuple(replace(draw, execution=execution) for draw in study.studies),
        )
    return replace(study, execution=execution)


def _estimate(study: _Study, execution: Execution, *, retained: Execution) -> Outcome[Any]:
    if isinstance(study, (PreparedCyclicFamily, PreparedCyclicSystem)):
        if execution.on_stage is not None:
            raise CausalUnsupportedError(
                "prepared cyclic studies do not stream scientific stages",
                reason_code="stage_stream_unavailable",
            )
        outcome = study.execute(execution=execution)
        if isinstance(outcome.value, CyclicResult):
            return replace(outcome, value=replace(outcome.value, execution=retained))
        return outcome
    outcome = prepared.estimate(_with_execution(study, execution))
    return _restore_execution(outcome, retained)


@overload
async def estimate(study: PreparedAnalysis[T]) -> Outcome[T]: ...


@overload
async def estimate(study: PreparedBatch) -> Outcome[BatchResult]: ...


@overload
async def estimate(study: PreparedMeasuredAnalysis) -> Outcome[MeasuredAnalysis]: ...


@overload
async def estimate(study: _CyclicStudy) -> Outcome[CyclicResult]: ...


async def estimate(study: _Study) -> Outcome[Any]:
    """Await an estimate of a prepared analysis, measured study, batch or cyclic study."""
    execution = _study_execution(study)
    return await _run(partial(_estimate, study, retained=execution), execution)


async def stream(
    study: _Study, *, stages: bool = False
) -> AsyncGenerator[Progress | Stage | Result[Any], None]:
    """Yield progress and optional scientific stages, followed by one result.

    Existing execution observers still run on the worker. Set `stages=True` to request
    stage events even when the study has no stage observer. Unsupported stage requests
    follow the synchronous route's refusal behavior. Adjacent pending progress updates
    can be coalesced. Close the generator (for example with `contextlib.aclosing`) when
    stopping iteration early to cancel and drain its worker.
    """
    execution = _study_execution(study)
    operation = partial(_estimate, study, retained=execution)
    async with aclosing(_stream(operation, execution, stages=stages)) as events:
        async for event in events:
            yield Result(event.value) if isinstance(event, OperationResult) else event


def stream_operation(
    operation: Callable[..., T],
    /,
    *args: Any,
    execution: Execution | None = None,
    stages: bool = False,
    **kwargs: Any,
) -> AsyncGenerator[Progress | Stage | OperationResult[T], None]:
    """Stream a synchronous callable that accepts an ``execution`` keyword.

    The operation controls which events it emits. The final event retains its original
    result type. Close the generator when stopping early to cancel and drain the worker.
    """
    policy = resolve_execution(execution)

    def invoke(controls: Execution) -> T:
        return operation(*args, execution=controls, **kwargs)

    return _stream(invoke, policy, stages=stages)


async def _stream(
    operation: Callable[[Execution], T], execution: Execution, *, stages: bool
) -> AsyncGenerator[Progress | Stage | OperationResult[T], None]:
    events = _Events()
    controls, token = _controls(execution, events, stages=stages)
    worker, started = _submit(operation, controls, token)
    worker.add_done_callback(lambda _: events.ready.set())
    try:
        while not worker.done():
            await events.ready.wait()
            for event in events.take():
                yield event
        for event in events.take():
            yield event
        value = worker.result()
    finally:
        events.close()
        await _stop(worker, token, started)
    yield OperationResult(value)


def _restore_execution(outcome: Outcome[Any], execution: Execution) -> Outcome[Any]:
    """Restore the declared policy on public retained studies."""
    study = outcome.study
    value = outcome.value
    if isinstance(study, PreparedAnalysis):
        return replace(outcome, _study=replace(study, execution=execution))
    if isinstance(study, PreparedBatch):
        retained = replace(study, execution=execution)
        if isinstance(value, BatchResult):
            value = replace(
                value,
                study=retained,
                members=tuple(_restore_execution(member, execution) for member in value.members),
            )
        return replace(outcome, _study=retained, value=value)
    return outcome
