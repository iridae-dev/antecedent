"""Evidence attached at the exact entry point that publishes a direct result."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any, Literal, ParamSpec, TypeVar, cast

from . import _native

_P = ParamSpec("_P")
_R = TypeVar("_R")


@dataclass(frozen=True, slots=True)
class DirectEvidence:
    """The exact direct producer and the standing of its result."""

    #: Concrete Rust product that returned, when the running wheel recorded one.
    unit_id: str | None
    support_status: str
    calibration_state: str
    missing_evidence: tuple[str, ...]
    native: tuple[str, ...]
    #: Current standing of the declared performance assay, independent of interval calibration.
    performance_evidence: Literal[
        "current", "flagged", "owed", "not_applicable", "assay_specific"
    ] = field(default="not_applicable", compare=False)
    performance_assays: Mapping[str, str] = field(default_factory=dict, compare=False)


def producer(
    *,
    native: tuple[str, ...],
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Display the concrete Rust product returned by a deprecated utility."""

    def bind(factory: Callable[_P, _R]) -> Callable[_P, _R]:
        @wraps(factory)
        def execute(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            capture = getattr(_native, "capture_direct_publication", None)
            if capture is None:
                result, receipt = factory(*args, **kwargs), None
            else:
                result, receipt = capture(factory, args, kwargs)
            if receipt is not None and (receipt[0],) == native:
                _, unit, supported, calibration, performance, missing, *records = receipt
                evidence = DirectEvidence(
                    unit,
                    "supported" if supported else "not_supported",
                    calibration,
                    tuple(missing),
                    native,
                    "assay_specific" if performance == "current" and not records else performance,
                    records[0] if records else {},
                )
            else:
                calibration, performance, missing = _native.unpublished_direct_standing()
                evidence = DirectEvidence(
                    None,
                    "not_supported",
                    calibration,
                    tuple(missing),
                    native,
                    performance,
                )
            fields: dict[str, object] = {"direct_evidence": evidence}
            if (
                evidence.support_status == "supported"
                or getattr(result, "support_status", None) == "supported"
            ):
                fields["support_status"] = evidence.support_status
            return cast(_R, replace(cast(Any, result), **fields))

        return execute

    return bind
