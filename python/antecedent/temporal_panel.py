"""Bounded preparation of timestamped observations, without a scientific claim."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from .errors import CausalTypeError, CausalValueError

MAX_OPPORTUNITIES = 100_000
MAX_EVENTS = 300_000
MAX_PERIODS = 128
MAX_ACTIONS = 256


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        raise CausalValueError(f"{name} must be a non-empty bounded string")
    return value


def _int(value: object, name: str) -> int:
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise CausalValueError(f"{name} must be a signed 64-bit integer")
    return value


def _finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class Opportunity:
    """One eligibility and finite-action opportunity with an observation window.

    ``period`` is zero-based; times use the same caller-declared integer scale.
    Outcomes and deliveries are observed in ``(decision_time, outcome_end]``.
    """

    unit_id: str
    period: int
    decision_time: int
    outcome_end: int
    eligible: bool
    alternatives: tuple[int | str, ...]


@dataclass(frozen=True, slots=True)
class Event:
    """An assignment, delivery, pretreatment covariate or named outcome.

    Assignment is one of the declared integer or string actions.
    ``probability_one`` is the conditional probability of action 1 for a binary
    integer assignment if known. Delivery is a bool (False means failed
    delivery). Covariates and outcomes are finite numeric; ``name`` identifies the measure.
    A censor event has value True and marks follow-up as censored. Missing
    events stay unknown, never imputed.
    """

    event_id: str
    unit_id: str
    period: int
    time: int
    kind: Literal["assignment", "delivery", "covariate", "outcome", "censor"]
    value: int | float | bool | str
    name: str = ""
    probability_one: float | None = None


@dataclass(frozen=True, slots=True)
class PanelRow:
    opportunity: Opportunity
    assignment: int | str | None
    probability_one: float | None
    delivery: bool | None
    outcomes: tuple[tuple[str, float], ...]
    covariates: tuple[tuple[str, float], ...]
    censored: bool
    window_complete: bool

    def outcome_status(self, name: str) -> Literal["observed", "censored", "pending", "unobserved"]:
        """Whether the named outcome arrived, was censored, is pending or is missing."""
        _text(name, "outcome")
        if name in dict(self.outcomes):
            return "observed"
        if self.censored:
            return "censored"
        return "unobserved" if self.window_complete else "pending"


@dataclass(frozen=True, slots=True)
class LongitudinalInputs:
    """Complete subject-major arrays usable with existing longitudinal queries."""

    subject_ids: tuple[str, ...]
    treatment_history: tuple[tuple[int, ...], ...]
    treatment_probabilities: tuple[tuple[float, ...], ...]
    outcomes: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PreparedPanel:
    """Immutable arranged observations and their deterministic content identity.

    Identity binds snapshot, cutoff, origin, opportunities and event content; it
    does not authenticate the snapshot or validate the host's scientific design.
    """

    source_snapshot: str
    time_origin: int
    cutoff: int
    rows: tuple[PanelRow, ...]
    events: tuple[Event, ...]
    identity: str
    _native_request: str = field(repr=False, compare=False)

    def study_columns(
        self, period: int, outcome: str, *, covariates: Sequence[str] = ()
    ) -> dict[str, tuple[int | float | str, ...]]:
        """Complete eligible rows for a single-period ordinary tabular study.

        Units eligible at the requested period need assignment, outcome and covariates. No units are silently filtered for missing observations.
        The treatment column is named ``assignment``; choose a distinct outcome
        and distinct pretreatment covariate names.
        """
        _int(period, "period")
        _text(outcome, "outcome")
        names = tuple(covariates)
        if (
            any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)
            or outcome in names
            or outcome == "assignment"
            or "assignment" in names
        ):
            raise CausalValueError("outcome and covariates must be distinct from assignment")
        selected = [
            r for r in self.rows if r.opportunity.eligible and r.opportunity.period == period
        ]
        if not selected:
            raise CausalValueError("no eligible units at the requested period")
        columns: dict[str, list[int | float | str]] = {
            name: [] for name in ("assignment", outcome, *names)
        }
        for row in selected:
            observed, before = dict(row.outcomes), dict(row.covariates)
            if (
                row.assignment is None
                or outcome not in observed
                or any(name not in before for name in names)
            ):
                raise CausalValueError("assignment, outcome and covariates must all be observed")
            columns["assignment"].append(row.assignment)
            columns[outcome].append(observed[outcome])
            for name in names:
                columns[name].append(before[name])
        return {name: tuple(values) for name, values in columns.items()}

    def study_table(self, period: int, outcome: str, *, covariates: Sequence[str] = ()) -> object:
        """Bind a checked numeric projection to its source and preparation identity.

        Categorical assignment labels stay available via ``study_columns``; a
        numeric study requires a caller-declared coding before this route can bind it.
        """
        from ._table_snapshot import Table, table

        columns = self.study_columns(period, outcome, covariates=covariates)
        owned = table(columns)
        if owned._handle is None or owned._design:
            raise CausalValueError("bound study table requires a numeric assignment projection")
        handle = owned._handle.with_temporal_preparation(
            self._native_request, period, outcome, list(covariates)
        )
        return Table(handle, owned.column_names)

    def longitudinal_inputs(self, outcome: str) -> LongitudinalInputs:
        """Materialize complete eligible histories for a named terminal outcome.

        Refuse unbalanced or incomplete histories and unknown assignment
        probabilities rather than impute values or silently drop units. The
        caller still declares the query, regime and identification assumptions.
        """
        _text(outcome, "outcome")
        grouped: dict[str, list[PanelRow]] = {}
        for row in self.rows:
            if row.opportunity.eligible:
                grouped.setdefault(row.opportunity.unit_id, []).append(row)
        if not grouped:
            raise CausalValueError("no eligible units")
        expected = tuple(range(len(next(iter(grouped.values())))))
        histories: list[tuple[int, ...]] = []
        probabilities: list[tuple[float, ...]] = []
        outcomes: list[float] = []
        for rows in grouped.values():
            if tuple(row.opportunity.period for row in rows) != expected:
                raise CausalValueError("eligible histories must share contiguous periods from zero")
            if any(
                row.assignment is not None
                and (type(row.assignment) is not int or row.assignment not in (0, 1))
                for row in rows
            ):
                raise CausalValueError("longitudinal inputs require binary integer assignments")
            if any(row.assignment is None or row.probability_one is None for row in rows):
                raise CausalValueError("complete assignments and known probabilities are required")
            final = dict(rows[-1].outcomes)
            if outcome not in final:
                raise CausalValueError("terminal outcome is unobserved")
            histories.append(tuple(int(row.assignment) for row in rows))  # type: ignore[arg-type]
            probabilities.append(tuple(float(row.probability_one) for row in rows))  # type: ignore[arg-type]
            outcomes.append(final[outcome])
        return LongitudinalInputs(
            tuple(grouped), tuple(histories), tuple(probabilities), tuple(outcomes)
        )


def prepare_panel(
    opportunities: Sequence[Opportunity],
    events: Sequence[Event],
    *,
    source_snapshot: str,
    time_origin: int,
    cutoff: int,
) -> PreparedPanel:
    """Arrange bounded events under a declared snapshot and inclusive cutoff.

    Every event belongs to a declared opportunity. Duplicate identities or
    duplicate kinds (and outcome names) within an opportunity refuse, as do
    events after the cutoff, before the origin or outside their window. Assignment
    is at the decision instant; delivery and outcome are strictly later. No
    aggregation, carry-forward or missing-value filling occurs.
    """
    from . import _native

    if not 0 < len(opportunities) <= MAX_OPPORTUNITIES or len(events) > MAX_EVENTS:
        raise CausalValueError("panel input bounds exceeded")
    if any(not isinstance(item, Opportunity) for item in opportunities):
        raise CausalTypeError("opportunities must contain Opportunity values")
    if any(not isinstance(item, Event) for item in events):
        raise CausalTypeError("events must contain Event values")
    try:
        request = json.dumps(
            {
                "source_snapshot": source_snapshot,
                "time_origin": time_origin,
                "cutoff": cutoff,
                "opportunities": [asdict(item) for item in opportunities],
                "events": [asdict(item) for item in events],
            },
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise CausalValueError(f"invalid panel request: {exc}") from exc
    result = json.loads(_native.prepare_temporal_panel(request))
    rows = tuple(
        PanelRow(
            Opportunity(
                **{**row["opportunity"], "alternatives": tuple(row["opportunity"]["alternatives"])}
            ),
            row["assignment"],
            row["probability_one"],
            row["delivery"],
            tuple(tuple(value) for value in row["outcomes"]),
            tuple(tuple(value) for value in row["covariates"]),
            row["censored"],
            row["window_complete"],
        )
        for row in result["rows"]
    )
    ordered_events = tuple(Event(**event) for event in result["events"])
    return PreparedPanel(
        source_snapshot, time_origin, cutoff, rows, ordered_events, result["identity"], request
    )


__all__ = [
    "Event",
    "Opportunity",
    "PanelRow",
    "PreparedPanel",
    "LongitudinalInputs",
    "prepare_panel",
]
