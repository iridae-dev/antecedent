"""Common execution boundary for immutable supplied-input programs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .errors import CausalCancelledError
from .execution import Execution, native_controls, resolve_execution

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class PreparedRequest(Generic[T]):
    """A retained native request. Each run publishes a fresh scientific result.

    Seeds used in the declaration (including fold plans) are bound at preparation.
    A run may override the physical execution controls.
    """

    _run: Callable[..., Any]
    _render: Callable[[Any], T]
    _execution: Execution
    _memory: str | None = None
    _pass_parallelism: bool = False

    def run(self, *, execution: Execution | None = None) -> T:
        """Execute with fresh controls, preserving the prepared declaration."""
        policy = self._execution if execution is None else resolve_execution(execution)
        controls = native_controls(
            policy,
            memory=self._memory,
            cancel="cancel" if self._memory else None,
            threads="threads" if self._pass_parallelism else None,
        )
        if self._memory is None and policy.cancel is not None and policy.cancel.is_cancelled():
            raise CausalCancelledError("cancelled before prepared execution")
        # Preserve native structured refusals, including route-specific cancellation.
        result = self._render(policy._call(self._run, **controls))
        if policy.cancel is not None and policy.cancel.is_cancelled():
            raise CausalCancelledError("cancelled during prepared execution")
        return result
