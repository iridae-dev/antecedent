"""One prepared study over several compiled contrasts of the same design.

A contrast set is a query that names several coordinates of one design (the direct, spillover
and total effects of a saturation design; every level of a categorical difference-in-differences
against its reference). Preparing it prepares one compiled study per coordinate, each through
the ordinary route with the ordinary declarations, and estimating it executes each of them
under the study's execution and gathers their results in one object. Every coordinate keeps its
own identification, program, support and measurement; the set retains no fit, variance estimate
or covariance that its coordinates do not each have.

The set takes part in the shared lifecycle: :func:`antecedent.rebind` rebinds every coordinate
to the new rows (the coordinates are re-derived from them for a categorical level set),
:func:`antecedent.reconfigure` prepares them again or re-seeds them, and the coordinates are
reachable as ``study.members``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .errors import CausalUnsupportedError, CausalValueError
from .execution import Execution
from .outcomes import Outcome, capture_outcome, require_success

if TYPE_CHECKING:
    from ._artifact_protocol import ExportedArtifact
    from .prepared import PreparedAnalysis
    from .results._report import InspectionReport


@dataclass(frozen=True, slots=True)
class ContrastMembers:
    """The coordinates of one contrast set, derived from the declared query and the data.

    ``labels`` and ``queries`` are parallel: one compiled member query per coordinate.
    ``project(data, index)`` is the table member ``index`` reads (the whole table for a design
    shared by every coordinate, a row subset for a pairwise comparison). ``assemble(query,
    results)`` builds the combined result from the member results keyed by label.
    """

    labels: tuple[str, ...]
    queries: tuple[Any, ...]
    project: Callable[[Any, int], Any]
    assemble: Callable[[Any, Mapping[str, Any]], Any]

    def __post_init__(self) -> None:
        if not self.labels or len(self.labels) != len(self.queries):
            raise CausalValueError("a contrast set needs one member query per coordinate")
        if len(set(self.labels)) != len(self.labels):
            raise CausalValueError("the coordinates of a contrast set must be distinct")


def contrast_members(query: Any, data: Any) -> ContrastMembers | None:
    """The coordinates ``query`` declares over ``data``, or ``None`` for an ordinary query."""
    derive = getattr(query, "_contrast_members", None)
    return derive(data) if callable(derive) else None


def is_contrast_set(query: Any) -> bool:
    """Whether ``query`` declares several coordinates of one design."""
    declared = getattr(query, "_declares_contrast_set", None)
    return bool(declared()) if callable(declared) else False


def _unsupported_on_set(operation: str) -> CausalUnsupportedError:
    return CausalUnsupportedError(
        f"{operation} applies to one coordinate at a time; call it on a member of this contrast "
        "set (study.members[label])",
        reason_code="option_not_applicable",
    )


@dataclass(frozen=True, slots=True)
class PreparedContrastSet:
    """Private backend of the shared prepared-analysis lifecycle for a contrast set."""

    _members: tuple[Any, ...]
    _spec: ContrastMembers
    _query: Any
    execution: Execution
    _completed: bool = False

    @classmethod
    def prepare(
        cls, data: Any, *, query: Any, execution: Execution, **declarations: Any
    ) -> PreparedContrastSet:
        """Prepare one compiled study per coordinate of ``query`` over ``data``."""
        from .prepared import prepare

        spec = contrast_members(query, data)
        if spec is None:
            raise CausalValueError("the query declares no contrast set")
        members = []
        for index, member_query in enumerate(spec.queries):
            member = prepare(
                spec.project(data, index),
                query=member_query,
                execution=execution,
                **declarations,
            )
            if member._refused is not None:
                member._refused.refusal.raise_error()
            members.append(member)
        return cls(tuple(members), spec, query, execution)

    @property
    def members(self) -> Mapping[str, PreparedAnalysis[Any]]:
        """The prepared study of each coordinate, keyed by its label."""
        return MappingProxyType(dict(zip(self._spec.labels, self._members, strict=True)))

    @property
    def participants(self) -> None:
        return None

    @property
    def validator_names(self) -> tuple[str, ...]:
        names: dict[str, None] = {}
        for member in self._members:
            names.update(dict.fromkeys(member.validator_names))
        return tuple(names)

    def _branch(self, execution: Execution) -> PreparedContrastSet:
        from .prepared import reconfigure

        members = tuple(reconfigure(member, execution=execution) for member in self._members)
        return replace(self, _members=members, execution=execution, _completed=False)

    def _bind(self, data: Any, execution: Execution) -> PreparedContrastSet:
        from .prepared import rebind

        branch = self._branch(execution)
        members = tuple(
            rebind(member, data=self._spec.project(data, index))
            for index, member in enumerate(branch._members)
        )
        return replace(branch, _members=members)

    def estimate(self) -> Outcome[Any]:
        """Execute every coordinate and gather the results; a refused coordinate refuses the set."""
        return capture_outcome(self._estimate)

    def _estimate(self) -> Any:
        results: dict[str, Any] = {}
        for label, member in zip(self._spec.labels, self._members, strict=True):
            results[label] = require_success(member.estimate())
        return self._spec.assemble(self._query, results)

    def plan_view(self) -> Any:
        raise _unsupported_on_set("plan_view")

    def preflight(self) -> Any:
        raise _unsupported_on_set("preflight")

    def preview_transform(self, intent: str) -> Any:
        raise _unsupported_on_set("preview_transform")

    def inspect(self) -> InspectionReport:
        """The per-coordinate summary of this set; each member has its own full report."""
        from .results._report import InspectionReport, SlotModel

        reports = {
            label: member.inspect()
            for label, member in zip(self._spec.labels, self._members, strict=True)
        }

        def slot(name: str, summary: str) -> SlotModel:
            available = all(getattr(report, name).available for report in reports.values())
            return SlotModel(
                available=available,
                reason=None if available else "member_slot_unavailable",
                summary=summary,
                payload={
                    label: {
                        "available": getattr(report, name).available,
                        "summary": getattr(report, name).summary,
                    }
                    for label, report in reports.items()
                },
            )

        return InspectionReport(
            identification=slot("identification", "One identification per coordinate"),
            support=slot("support", "One support statement per coordinate"),
            uncertainty=slot("uncertainty", "One uncertainty statement per coordinate"),
            assumptions=slot("assumptions", "One assumption list per coordinate"),
            stage="prepared",
            family="contrast_set",
            details={"contrasts": list(self._spec.labels)},
            operations=("inspect", "estimate", "rebind", "reconfigure"),
        )

    def report(self, format: str = "markdown") -> str:
        if format not in ("markdown", "html"):
            raise CausalValueError("report format must be markdown or html")
        report = self.inspect()
        if format == "html":
            return report._repr_html_()
        return "Contrast set over " + ", ".join(self._spec.labels)


class ContrastSetResult:
    """Behaviour shared by the combined result of a contrast set.

    A subclass is a frozen dataclass holding ``members`` (the compiled result of each
    coordinate, keyed by label) and the declared ``query``; this class reads the members.
    """

    members: Mapping[str, Any]

    @property
    def labels(self) -> tuple[str, ...]:
        """The coordinate labels, in declaration order."""
        return tuple(self.members)

    def __getitem__(self, label: str) -> Any:
        try:
            return self.members[label]
        except KeyError:
            raise CausalValueError(f"no coordinate {label!r}; have {list(self.members)}") from None

    @property
    def answer(self) -> Any:
        """A set of coordinates has no single scalar answer; read each member's."""
        from .outcomes import Answer

        return Answer("structured", detail="one_answer_per_coordinate")

    def claim(self) -> str:
        """The claim of each coordinate, one per line."""
        return "\n".join(f"{label}: {member.claim()}" for label, member in self.members.items())

    def citations(self) -> tuple[Any, ...]:
        """The sources of every coordinate, de-duplicated in first-seen order."""
        seen: list[Any] = []
        for member in self.members.values():
            for citation in member.citations():
                if citation not in seen:
                    seen.append(citation)
        return tuple(seen)

    @property
    def measurements(self) -> Mapping[str, Any]:
        """What the measurement records say about each coordinate, keyed by its label."""
        return MappingProxyType(
            {label: member.measurement for label, member in self.members.items()}
        )

    @property
    def measurement(self) -> Any:
        """The measurement the coordinates share, when they run under one unit's records.

        Coordinates whose measurement differs have no single reading: use :attr:`measurements`.
        """
        readings = list(self.measurements.values())
        if any(repr(reading) != repr(readings[0]) for reading in readings[1:]):
            raise CausalUnsupportedError(
                "the coordinates of this contrast set differ in measurement; read "
                "result.measurements[label]",
                reason_code="option_not_applicable",
            )
        return readings[0]

    def export(self, **options: Any) -> Mapping[str, ExportedArtifact[Any]]:
        """Export every coordinate's execution as its own result artifact, keyed by label."""
        return MappingProxyType(
            {label: member.export(**options) for label, member in self.members.items()}
        )

    def inspect(self) -> InspectionReport:
        """The per-coordinate summary of this result; each member has its own full report."""
        from .results._report import InspectionReport, SlotModel

        reports = {label: member.inspect() for label, member in self.members.items()}

        def slot(name: str, summary: str) -> SlotModel:
            available = all(getattr(report, name).available for report in reports.values())
            return SlotModel(
                available=available,
                reason=None if available else "member_slot_unavailable",
                summary=summary,
                payload={
                    label: {
                        "available": getattr(report, name).available,
                        "summary": getattr(report, name).summary,
                    }
                    for label, report in reports.items()
                },
            )

        return InspectionReport(
            identification=slot("identification", "One identification per coordinate"),
            support=slot("support", "One support statement per coordinate"),
            uncertainty=slot("uncertainty", "One uncertainty statement per coordinate"),
            assumptions=slot("assumptions", "One assumption list per coordinate"),
            answer=self.answer,
            stage="executed",
            family="contrast_set",
            details={"contrasts": list(self.members)},
            operations=("inspect", "export"),
        )

    def _assumption_union(self) -> tuple[str, ...]:
        names: dict[str, None] = {}
        for member in self.members.values():
            names.update(dict.fromkeys(member.assumptions))
        return tuple(names)


def results_in_order(
    labels: Sequence[str], results: Mapping[str, Any]
) -> Mapping[str, Any]:
    """The member results as a read-only mapping in declaration order."""
    return MappingProxyType({label: results[label] for label in labels})


__all__ = [
    "ContrastMembers",
    "ContrastSetResult",
    "PreparedContrastSet",
    "contrast_members",
    "is_contrast_set",
    "results_in_order",
]
