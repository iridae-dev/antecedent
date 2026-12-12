"""Bounded preparation of timestamped observations, without a scientific claim."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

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
    ``eligibility_determined_at`` is the time the eligibility of this opportunity was fixed from
    information; an eligibility that changes over a unit's periods is accepted only when every
    ineligible opportunity declares a determination no later than the unit's first decision
    (baseline information), and such a unit leaves the target population. Eligibility settled
    by later information refuses.
    """

    unit_id: str
    period: int
    decision_time: int
    outcome_end: int
    eligible: bool
    alternatives: tuple[int | str, ...]
    eligibility_determined_at: int | None = None


@dataclass(frozen=True, slots=True)
class Event:
    """An assignment, delivery, pretreatment covariate or named outcome.

    Assignment is one of the declared integer or string actions.
    ``probability_one`` is the conditional probability of action 1 for a binary
    integer assignment if known. Delivery is a bool (False means failed
    delivery). Covariates and outcomes are finite numeric; ``name`` identifies the measure.
    A censor event has value True and marks follow-up as censored. Missing
    events stay unknown, never imputed. A ``retention`` event, declared at the decision instant,
    is the caller's censoring model: the probability in ``(0, 1]`` that the unit remains
    observed through this opportunity's window given its history before the decision. Without
    retention events, censored or missing terminal outcomes cannot enter a longitudinal
    study, because their loss would be assumed ignorable rather than declared.
    """

    event_id: str
    unit_id: str
    period: int
    time: int
    kind: Literal["assignment", "delivery", "covariate", "outcome", "censor", "retention"]
    value: int | float | bool | str
    name: str = ""
    probability_one: float | None = None


@dataclass(frozen=True, slots=True)
class PanelRow:
    """One opportunity's assembled record: assignment, delivery, outcomes and covariates.

    ``censored`` and ``window_complete`` decide what :meth:`outcome_status` reports for an
    outcome that did not arrive.
    """

    opportunity: Opportunity
    assignment: int | str | None
    probability_one: float | None
    delivery: bool | None
    outcomes: tuple[tuple[str, float], ...]
    covariates: tuple[tuple[str, float], ...]
    censored: bool
    window_complete: bool
    retention: float | None = None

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
    """Subject-major arrays usable with existing longitudinal queries.

    ``outcomes`` holds a placeholder zero for a subject whose terminal outcome is not
    observed; ``outcome_observed`` tells the query to ignore it. Periods after a subject's
    censoring carry placeholder actions and probabilities that no estimator reads.
    ``outcome_status`` separates observed outcomes from censored follow-up and from a complete
    window with no recorded outcome. ``action_status`` separates a declared no action
    (assignment 0), a delivered assignment, a failed delivery, an unrecorded delivery and a
    period after censoring. ``excluded_units`` lists units whose baseline-fixed eligibility
    removes them from the target population.
    """

    subject_ids: tuple[str, ...]
    treatment_history: tuple[tuple[int, ...], ...]
    treatment_probabilities: tuple[tuple[float, ...], ...]
    outcomes: tuple[float, ...]
    censoring_probabilities: tuple[tuple[float, ...], ...] = ()
    outcome_observed: tuple[bool, ...] = ()
    observation_history: tuple[tuple[bool, ...], ...] = ()
    outcome_status: tuple[Literal["observed", "censored", "unobserved"], ...] = ()
    action_status: tuple[tuple[str, ...], ...] = ()
    excluded_units: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PeriodGrid:
    """Declared nominal decision times and outcome-window ends of each period.

    Irregular observation times are accepted by a longitudinal study only under this rule: each
    opportunity's decision time and window end must lie within ``tolerance`` of the nominal
    value of its period. Without a grid, units must share identical times in every period.
    """

    decision_times: tuple[int, ...]
    outcome_ends: tuple[int, ...]
    tolerance: int = 0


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
        """Materialize eligible histories for a named terminal outcome.

        Refuse unbalanced histories, unknown assignment probabilities, irregular times without
        a declared ``PeriodGrid``, eligibility changes settled after baseline, and any censored
        or unobserved terminal outcome that the panel does not cover with declared ``retention``
        events (informative censoring needs a declared model). Nothing is imputed or silently
        dropped. The caller still declares the query, regime and identification assumptions.
        """
        _text(outcome, "outcome")
        from . import _native

        result = json.loads(_native.temporal_longitudinal_histories(self._native_request, outcome))
        periods = result["periods"]

        def matrix(values: list[Any], cast: Any) -> tuple[tuple[Any, ...], ...]:
            return tuple(
                tuple(cast(value) for value in values[start : start + periods])
                for start in range(0, len(values), periods)
            )

        return LongitudinalInputs(
            tuple(result["subject_ids"]),
            matrix(result["actions"], int),
            matrix(result["probabilities"], float),
            tuple(float(value) for value in result["outcomes"]),
            matrix(result["censoring_probabilities"], float),
            tuple(bool(value) for value in result["outcome_observed"]),
            matrix(result["observation_history"], bool),
            tuple(result["outcome_status"]),
            matrix(result["action_status"], str),
            tuple((item["unit_id"], item["reason"]) for item in result["excluded_units"]),
        )

    def _projected_table(self, spec: dict[str, Any]) -> object:
        from . import _native
        from ._table_snapshot import Table, table

        encoded = json.dumps(spec, allow_nan=False, separators=(",", ":"))
        result = json.loads(_native.temporal_projection_columns(self._native_request, encoded))
        owned = table({name: tuple(values) for name, values in result["columns"]})
        if owned._handle is None or owned._design:
            raise CausalValueError("bound study table requires a numeric projection")
        handle = owned._handle.with_temporal_projection(self._native_request, encoded)
        return Table(handle, owned.column_names)

    def longitudinal_table(self, outcome: str, *, covariates: Sequence[str] = ()) -> object:
        """Bind a longitudinal study table that keeps censored and unobserved subjects.

        One row per eligible subject: the last-period action (zero after censoring), the
        terminal outcome (zero placeholder when unobserved, ignored through ``outcome_observed``)
        and any pretreatment covariates. The source snapshot, preparation identity and the
        digests of the realized histories and of the declared observation process are
        retained, so a query whose ``outcome_observed`` or ``censoring_probabilities`` differ
        from the prepared ones refuses at compile time.
        """
        _text(outcome, "outcome")
        names = tuple(covariates)
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise CausalValueError("covariates must be non-empty names")
        periods = len(self.longitudinal_inputs(outcome).treatment_history[0])
        return self._projected_table(
            {
                "kind": "longitudinal",
                "period": periods - 1,
                "outcome": outcome,
                "covariates": list(names),
            }
        )

    def survival_table(self, period: int, event: str) -> object:
        """Bind right-censored follow-up from the decision at ``period``.

        Columns ``assignment`` (binary), ``duration`` (time from the decision to the named
        outcome event, to a censor event, or to the earlier of the window end and the cutoff)
        and ``event`` (the event's positive integer cause code, zero when censored). Pass the
        table to a survival or competing-risks query naming those columns. Follow-up never
        extends past the declared cutoff, and a query horizon past it refuses.
        """
        _int(period, "period")
        _text(event, "event")
        return self._projected_table({"kind": "survival", "period": period, "event": event})

    def sequential_table(
        self, outcome: str, *, baseline: Sequence[str] = (), intermediate: Sequence[str] = ()
    ) -> object:
        """Bind a two-decision table for a sequential contrast, one row per subject.

        Columns ``first_assignment``, ``second_assignment``, the terminal ``outcome``, the
        ``baseline`` covariates observed before the first decision and the ``intermediate``
        covariates observed between the two decisions. Incomplete or censored histories refuse.
        """
        _text(outcome, "outcome")
        return self._projected_table(
            {
                "kind": "sequential",
                "outcome": outcome,
                "baseline": list(baseline),
                "intermediate": list(intermediate),
            }
        )


def prepare_panel(
    opportunities: Sequence[Opportunity],
    events: Sequence[Event],
    *,
    source_snapshot: str,
    time_origin: int,
    cutoff: int,
    period_grid: PeriodGrid | None = None,
) -> PreparedPanel:
    """Arrange bounded events under a declared snapshot and inclusive cutoff.

    Every event belongs to a declared opportunity. Duplicate identities or
    duplicate kinds (and outcome names) within an opportunity refuse, as do
    events after the cutoff, before the origin or outside their window. Assignment
    is at the decision instant; delivery and outcome are strictly later. No
    aggregation, carry-forward or missing-value filling occurs. ``period_grid`` declares the
    nominal period times that irregular observation times must stay within.
    """
    from . import _native

    if not 0 < len(opportunities) <= MAX_OPPORTUNITIES or len(events) > MAX_EVENTS:
        raise CausalValueError("panel input bounds exceeded")
    if any(not isinstance(item, Opportunity) for item in opportunities):
        raise CausalTypeError("opportunities must contain Opportunity values")
    if any(not isinstance(item, Event) for item in events):
        raise CausalTypeError("events must contain Event values")
    try:
        document: dict[str, Any] = {
            "source_snapshot": source_snapshot,
            "time_origin": time_origin,
            "cutoff": cutoff,
            "opportunities": [asdict(item) for item in opportunities],
            "events": [asdict(item) for item in events],
        }
        if period_grid is not None:
            document["period_grid"] = asdict(period_grid)
        request = json.dumps(document, allow_nan=False, separators=(",", ":"))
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
            row.get("retention"),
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
    "PeriodGrid",
    "prepare_panel",
]
