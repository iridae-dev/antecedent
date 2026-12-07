"""Bounded preparation of timestamped observations, without a scientific claim."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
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
    _text(source_snapshot, "source_snapshot")
    _int(time_origin, "time_origin")
    _int(cutoff, "cutoff")
    if cutoff < time_origin:
        raise CausalValueError("cutoff must not precede time_origin")
    if not 0 < len(opportunities) <= MAX_OPPORTUNITIES or len(events) > MAX_EVENTS:
        raise CausalValueError("panel input bounds exceeded")
    by_key: dict[tuple[str, int], Opportunity] = {}
    grouped: dict[str, list[Opportunity]] = {}
    action_type: type | None = None
    for item in opportunities:
        if not isinstance(item, Opportunity):
            raise CausalTypeError("opportunities must contain Opportunity values")
        _text(item.unit_id, "unit_id")
        _int(item.period, "period")
        _int(item.decision_time, "decision_time")
        _int(item.outcome_end, "outcome_end")
        if (
            not 0 <= item.period < MAX_PERIODS
            or type(item.eligible) is not bool
            or not time_origin <= item.decision_time <= cutoff
            or item.outcome_end <= item.decision_time
        ):
            raise CausalValueError("invalid opportunity period, eligibility or window")
        alternatives = tuple(item.alternatives)
        if (
            not alternatives
            or len(alternatives) > MAX_ACTIONS
            or any(
                type(a) not in (int, str)
                or (type(a) is str and (not a.strip() or len(a) > 1024))
                or (type(a) is int and not -(2**63) <= a < 2**63)
                for a in alternatives
            )
            or len({type(a) for a in alternatives}) != 1
            or len(set(alternatives)) != len(alternatives)
        ):
            raise CausalValueError(
                "alternatives must be distinct bounded integer or string actions of one type"
            )
        if action_type is not None and type(alternatives[0]) is not action_type:
            raise CausalValueError("all opportunities must use the same action type")
        action_type = type(alternatives[0])
        key = (item.unit_id, item.period)
        if key in by_key:
            raise CausalValueError("duplicate unit-period opportunity")
        normalized = Opportunity(
            item.unit_id,
            item.period,
            item.decision_time,
            item.outcome_end,
            item.eligible,
            tuple(sorted(alternatives)),
        )
        by_key[key] = normalized
        grouped.setdefault(item.unit_id, []).append(normalized)
    for items in grouped.values():
        items.sort(key=lambda o: o.period)
        if any(a.decision_time >= b.decision_time for a, b in zip(items, items[1:], strict=False)):
            raise CausalValueError("decision times must increase with period")
    cells: dict[tuple[str, int, str, str], Event] = {}
    ids: set[str] = set()
    for event in events:
        if not isinstance(event, Event):
            raise CausalTypeError("events must contain Event values")
        _text(event.event_id, "event_id")
        _text(event.unit_id, "unit_id")
        _int(event.period, "period")
        _int(event.time, "event time")
        if not isinstance(event.name, str):
            raise CausalTypeError("event name must be a string")
        if event.event_id in ids:
            raise CausalValueError("duplicate event identity")
        ids.add(event.event_id)
        opportunity = by_key.get((event.unit_id, event.period))
        if opportunity is None or event.kind not in (
            "assignment",
            "delivery",
            "covariate",
            "outcome",
            "censor",
        ):
            raise CausalValueError("event names an unknown opportunity or kind")
        if not opportunity.eligible:
            raise CausalValueError("events for an ineligible opportunity are not supported")
        if event.time > cutoff or event.time < time_origin:
            raise CausalValueError("event outside the declared time cutoff")
        if event.kind == "assignment":
            if (
                event.name
                or event.time != opportunity.decision_time
                or type(event.value) is not type(opportunity.alternatives[0])
                or event.value not in opportunity.alternatives
            ):
                raise CausalValueError("assignment must be an available action at decision_time")
            if event.probability_one is not None and (
                type(event.value) is not int
                or any(a not in (0, 1) for a in opportunity.alternatives)
            ):
                raise CausalValueError("probability_one requires binary integer alternatives")
            if event.probability_one is not None and (
                not _finite(event.probability_one) or not 0 <= event.probability_one <= 1
            ):
                raise CausalValueError("probability_one must be finite and between zero and one")
            if event.probability_one is not None and (
                (event.value == 1 and event.probability_one == 0)
                or (event.value == 0 and event.probability_one == 1)
                or (opportunity.alternatives == (0,) and event.probability_one != 0)
                or (opportunity.alternatives == (1,) and event.probability_one != 1)
            ):
                raise CausalValueError(
                    "assignment probability conflicts with the available or observed action"
                )
        elif event.kind == "covariate":
            _text(event.name, "covariate name")
            if (
                event.time >= opportunity.decision_time
                or event.probability_one is not None
                or not _finite(event.value)
            ):
                raise CausalValueError("covariate must be finite and observed before decision_time")
        else:
            if (
                not opportunity.decision_time < event.time <= opportunity.outcome_end
                or event.probability_one is not None
            ):
                raise CausalValueError("event is outside its observation window")
            if event.kind == "delivery" and (event.name or type(event.value) is not bool):
                raise CausalValueError("delivery must be an unnamed bool")
            if event.kind == "censor" and (event.name or event.value is not True):
                raise CausalValueError("censor must be an unnamed True event")
            if event.kind == "outcome":
                _text(event.name, "outcome name")
                if not _finite(event.value):
                    raise CausalValueError("outcome must be finite numeric")
        cell_key = (event.unit_id, event.period, event.kind, event.name)
        if cell_key in cells:
            raise CausalValueError("duplicate events of the same kind for an opportunity")
        cells[cell_key] = event
    measurements: dict[tuple[str, int, str], list[tuple[str, float]]] = {}
    outcome_times: dict[tuple[str, int], set[int]] = {}
    for (unit, period, kind, name), event in cells.items():
        if kind == "outcome":
            outcome_times.setdefault((unit, period), set()).add(event.time)
        if kind in ("outcome", "covariate"):
            measurements.setdefault((unit, period, kind), []).append((name, float(event.value)))
    rows = []
    for (unit, period), opportunity in sorted(by_key.items()):
        assignment = cells.get((unit, period, "assignment", ""))
        delivery = cells.get((unit, period, "delivery", ""))
        if delivery is not None and (assignment is None or delivery.time <= assignment.time):
            raise CausalValueError("delivery requires a prior assignment")
        censor = cells.get((unit, period, "censor", ""))
        if censor is not None and any(
            t >= censor.time for t in outcome_times.get((unit, period), set())
        ):
            raise CausalValueError("an outcome cannot occur at or after censoring")
        outcomes = tuple(sorted(measurements.get((unit, period, "outcome"), ())))
        covariates = tuple(sorted(measurements.get((unit, period, "covariate"), ())))
        if delivery is not None and delivery.time in outcome_times.get((unit, period), set()):
            raise CausalValueError("delivery and outcome cannot tie")
        rows.append(
            PanelRow(
                opportunity,
                None if assignment is None else assignment.value,  # type: ignore[arg-type]
                None if assignment is None else assignment.probability_one,
                None if delivery is None else bool(delivery.value),
                outcomes,
                covariates,
                censor is not None,
                opportunity.outcome_end <= cutoff,
            )
        )
    payload = {
        "version": 1,
        "source_snapshot": source_snapshot,
        "time_origin": time_origin,
        "cutoff": cutoff,
        "opportunities": [
            [o.unit_id, o.period, o.decision_time, o.outcome_end, o.eligible, list(o.alternatives)]
            for o in sorted(by_key.values(), key=lambda o: (o.unit_id, o.period))
        ],
        "events": [
            [e.event_id, e.unit_id, e.period, e.time, e.kind, e.value, e.name, e.probability_one]
            for e in sorted(cells.values(), key=lambda e: (e.unit_id, e.period, e.kind, e.name))
        ],
    }
    identity = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    ordered_events = tuple(
        sorted(cells.values(), key=lambda e: (e.unit_id, e.period, e.kind, e.name))
    )
    return PreparedPanel(
        source_snapshot, time_origin, cutoff, tuple(rows), ordered_events, identity
    )


__all__ = [
    "Event",
    "Opportunity",
    "PanelRow",
    "PreparedPanel",
    "LongitudinalInputs",
    "prepare_panel",
]
