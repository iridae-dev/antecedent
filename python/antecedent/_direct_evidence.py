"""Evidence attached at the exact entry point that publishes a direct result."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar, cast

from . import _native

_P = ParamSpec("_P")
_R = TypeVar("_R")
_observed: ContextVar[list[object] | None] = ContextVar("direct_publications", default=None)


@dataclass(frozen=True, slots=True)
class DirectEvidence:
    """The exact direct producer and the standing of its result."""

    unit_id: str
    support_status: str
    calibration_state: str
    missing_evidence: tuple[str, ...]
    native: tuple[str, ...]
    #: Current standing of the declared performance assay, independent of interval calibration.
    performance_evidence: Literal["current", "flagged", "owed", "not_applicable"] = field(
        default="not_applicable", compare=False
    )


def producer(
    *,
    native: tuple[str, ...],
    calibration_reason: str,
    known_truth: tuple[str, str] | None = None,
    fixtures: tuple[str, ...] = (),
    performance: tuple[str, str] | None = None,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Bind one direct result factory to the unit derived from its own location."""

    def bind(factory: Callable[_P, _R]) -> Callable[_P, _R]:
        module = factory.__module__.removeprefix("antecedent.")
        path = ".".join(segment.lstrip("_").lower() for segment in factory.__qualname__.split("."))
        unit = f"direct.{module}.{path}"
        missing = ("::".join(known_truth),) if known_truth else ("independent_known_truth",)

        @wraps(factory)
        def execute(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            result = factory(*args, **kwargs)
            # Wheels without a direct snapshot can still return the result with evidence owed.
            lookup = getattr(_native, "direct_producer_evidence", None)
            row = lookup(unit) if lookup is not None else None
            status, calibration, owed = (
                ("not_supported", calibration_reason, missing) if row is None else row
            )
            performance_lookup = getattr(_native, "direct_producer_performance_evidence", None)
            performance_state = (
                performance_lookup(unit)
                if performance_lookup is not None
                else ("owed" if performance is not None else "not_applicable")
            )
            evidence = DirectEvidence(
                unit, status, calibration, tuple(owed), native, performance_state
            )
            fields: dict[str, object] = {"direct_evidence": evidence}
            if status == "supported":
                fields["support_status"] = status
            published = cast(_R, replace(cast(Any, result), **fields))
            if (observed := _observed.get()) is not None:
                observed.append(published)
            if trace := os.environ.get("ANTECEDENT_DIRECT_EVIDENCE_TRACE"):
                with Path(trace).open("a", encoding="utf-8") as output:
                    output.write(json.dumps({"unit": unit, "native": native}) + "\n")
            return published

        return execute

    return bind
