"""What the measurement records say about a result's published products.

Every result has a ``measurement``. It is read from the assurance records of the unit the result
ran under, never computed by the result's family: for each product the unit publishes, the kind
of measurement (interval coverage, a success rate such as effect or planted-graph recovery or
decision correctness, an exact comparison with hand-computed values), the target it is held to,
what was measured, the sample-size grid and replicates, the record, and whether that record is
current. When nothing is measured, ``reason`` says why: ``"not_measured_yet"``,
``"publishes_no_product"`` (a decision, derivation or receipt with no computed value to score),
``"owed_after_code_change"`` or ``"no_evidence_unit"``.

A measurement annotates a result and refuses nothing. A result that does not refuse is verified;
its measurement says how its products performed when measured.

A measurement is a trail of per-operation entries (``entries``). A result of one operation has a
trail of one entry, and ``unit``, ``products`` and ``reason`` read that entry. For a composed
result they read the terminal entry (``reason`` is the first entry's that has one, and
``is_measured`` and ``is_complete`` hold when they hold for every entry). The trail reports each
operation's own record and no calibration of the composition; ``composed_error`` is a bound
derived from those records, or the reason none is returned.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from . import _native

__all__ = [
    "ComposedError",
    "ErrorBound",
    "MeasuredGridPoint",
    "MeasuredProduct",
    "Measurement",
    "TrailEntry",
    "measurement_of",
]

Currency = Literal["current", "owed_after_change", "not_measured"]
Kind = Literal["interval_coverage", "one_sided_coverage", "success_rate", "exact_agreement"]
Reason = Literal[
    "not_measured_yet", "publishes_no_product", "owed_after_code_change", "no_evidence_unit"
]
Membership = Literal["inside", "outside", "determined_at_run"]
Treatment = Literal["exact", "non_expansive", "amplifying", "reset", "no_error_claim"]
ComposedReason = Literal[
    "no_record", "outside_design", "no_conditioning_factor", "statement_not_covered"
]


@dataclass(frozen=True)
class MeasuredGridPoint:
    """One sample-size point of a record: the rows it measured at and what it measured there."""

    rows: tuple[int, int]
    measured: float | None
    monte_carlo_error: float | None
    replicates: int
    below_target: bool


@dataclass(frozen=True)
class MeasuredProduct:
    """One assay of one published product.

    ``kind``, ``target``, ``measured`` and the rest are ``None`` until a record exists;
    ``currency`` says whether the record measured the current code.
    """

    product: str
    record_id: str
    currency: Currency
    kind: Kind | None = None
    #: Nominal coverage, the target rate of a one-sided criterion, or 1 for an exact comparison.
    target: float | None = None
    #: Achieved coverage, success rate or agreement.
    measured: float | None = None
    monte_carlo_error: float | None = None
    replicates: int | None = None
    measured_rows: tuple[int, int] | None = None
    dependence: str | None = None
    below_target: bool | None = None
    #: Commit the record was measured at.
    measured_at: str | None = None
    grid: tuple[MeasuredGridPoint, ...] = ()

    @property
    def is_current(self) -> bool:
        """Whether the record measured the current code."""
        return self.currency == "current"

    @classmethod
    def _from(cls, raw: Mapping[str, Any]) -> MeasuredProduct:
        rows = raw.get("measured_rows")
        return cls(
            product=str(raw["product"]),
            record_id=str(raw["record_id"]),
            currency=raw["currency"],
            kind=raw.get("kind"),
            target=raw.get("target"),
            measured=raw.get("measured"),
            monte_carlo_error=raw.get("monte_carlo_error"),
            replicates=raw.get("replicates"),
            measured_rows=(int(rows[0]), int(rows[1])) if rows else None,
            dependence=raw.get("dependence"),
            below_target=raw.get("below_target"),
            measured_at=raw.get("measured_at"),
            grid=tuple(
                MeasuredGridPoint(
                    rows=(int(point["rows"][0]), int(point["rows"][1])),
                    measured=point.get("measured"),
                    monte_carlo_error=point.get("monte_carlo_error"),
                    replicates=int(point["replicates"]),
                    below_target=bool(point["below_target"]),
                )
                for point in raw.get("grid", ())
            ),
        )

    def __repr__(self) -> str:
        head = f"{self.product} [{self.record_id}] {self.currency}"
        if self.kind is None or self.measured is None or self.target is None:
            return f"<MeasuredProduct {head}>"
        tail = f"{self.kind} {self.measured:.4g} against {self.target:.4g}"
        if self.replicates is not None:
            tail += f" over {self.replicates} replicates"
        return f"<MeasuredProduct {head}: {tail}>"


@dataclass(frozen=True)
class ErrorBound:
    """A bound on the total variation distance to the ideal law, with its confidences."""

    error: float
    exceedance: float
    confidence: float

    @classmethod
    def _from(cls, raw: Mapping[str, Any]) -> ErrorBound:
        return cls(
            error=float(raw["error"]),
            exceedance=float(raw["exceedance"]),
            confidence=float(raw["confidence"]),
        )


@dataclass(frozen=True)
class TrailEntry:
    """One operation of a trail: its own record, design membership and treatment of incoming error.

    An entry reports the operation's own record and says nothing about the operations around it.
    """

    #: Route or program cell name; ``None`` for the entry of a single-operation result.
    operation: str | None
    unit: str | None
    products: tuple[MeasuredProduct, ...]
    reason: Reason | None
    #: ``None`` when the entry does not state whether the run was inside the design.
    design: Membership | None = None
    #: The observable that put the run outside the design.
    outside_observable: str | None = None
    treatment: Treatment = "no_error_claim"
    #: Amplifying steps: the factor (``None`` while determined at run) and its run-time quantities.
    amplification_factor: float | None = None
    amplification_quantities: tuple[str, ...] = ()
    running_bound: ErrorBound | None = None

    @property
    def is_measured(self) -> bool:
        """Whether at least one product of this operation carries a current measurement."""
        return self.reason is None

    @property
    def is_complete(self) -> bool:
        """Whether every product of this operation carries a current measurement."""
        return bool(self.products) and all(row.is_current for row in self.products)

    def product(self, name: str) -> tuple[MeasuredProduct, ...]:
        """The assays of the product ``name``."""
        return tuple(row for row in self.products if row.product == name)

    @classmethod
    def _from(cls, raw: Mapping[str, Any]) -> TrailEntry:
        design = raw.get("design") or {}
        treatment = raw.get("incoming_error") or {}
        bound = raw.get("running_bound")
        return cls(
            operation=raw.get("operation"),
            unit=raw.get("unit"),
            products=tuple(MeasuredProduct._from(row) for row in raw.get("products", ())),
            reason=raw.get("reason"),
            design=design.get("membership"),
            outside_observable=design.get("observable"),
            treatment=treatment.get("kind", "no_error_claim"),
            amplification_factor=treatment.get("factor"),
            amplification_quantities=tuple(treatment.get("quantities", ())),
            running_bound=ErrorBound._from(bound) if bound else None,
        )


@dataclass(frozen=True)
class ComposedError:
    """The error of a composition, or the reason none is returned.

    Exactly one of ``bound`` and ``reason`` is set. The bound is derived from the records of the
    operations; it is not a calibration of the composition. A reason is not a refusal: the result
    stands with its trail.
    """

    bound: ErrorBound | None = None
    reason: ComposedReason | None = None
    #: The operation and quantity that caused ``reason``.
    operation: str | None = None
    quantity: str | None = None

    @classmethod
    def _from(cls, raw: Mapping[str, Any]) -> ComposedError:
        if raw.get("bound"):
            return cls(bound=ErrorBound._from(raw["bound"]))
        return cls(
            reason=raw.get("reason"), operation=raw.get("operation"), quantity=raw.get("quantity")
        )


@dataclass(frozen=True)
class Measurement:
    """What the measurement records say about the operations a result ran.

    The trail reports per-operation records and no calibration of the composition.
    """

    #: ``"<kind>:<record id>"`` of the unit (the terminal entry's), or ``None`` for a result
    #: decided under none.
    unit: str | None
    #: One entry per assay of each published product, ordered by product and record id (the
    #: terminal entry's).
    products: tuple[MeasuredProduct, ...]
    #: Why no product carries a current measurement; ``None`` when at least one does.
    reason: Reason | None
    #: The operations in the order they ran; a single-operation result has one.
    entries: tuple[TrailEntry, ...] = ()
    #: The composed bound or the reason none is returned; ``None`` for a single operation.
    composed_error: ComposedError | None = None

    def __post_init__(self) -> None:
        if not self.entries:
            object.__setattr__(
                self,
                "entries",
                (TrailEntry(None, self.unit, self.products, self.reason),),
            )

    @property
    def is_measured(self) -> bool:
        """Whether at least one published product carries a current measurement.

        For a longer trail, whether that holds for every entry.
        """
        return self.reason is None

    @property
    def is_complete(self) -> bool:
        """Whether every published product carries a current measurement.

        For a longer trail, whether that holds for every entry.
        """
        return all(entry.is_complete for entry in self.entries)

    def product(self, name: str) -> tuple[MeasuredProduct, ...]:
        """The assays of the product ``name``."""
        return tuple(row for row in self.products if row.product == name)

    @classmethod
    def from_json(cls, text: str) -> Measurement:
        """Read the JSON the native result carries."""
        return cls._from_mapping(json.loads(text))

    @classmethod
    def _from_mapping(cls, raw: Mapping[str, Any]) -> Measurement:
        entries = tuple(TrailEntry._from(row) for row in raw.get("entries", ()))
        composed = raw.get("composed_error")
        return cls(
            unit=raw.get("unit"),
            products=tuple(MeasuredProduct._from(row) for row in raw.get("products", ())),
            reason=raw.get("reason"),
            entries=entries,
            composed_error=ComposedError._from(composed) if composed else None,
        )

    @classmethod
    def of_unit(cls, unit: str) -> Measurement:
        """The measurement of the unit ``unit`` (``"<kind>:<record id>"``)."""
        return cls.from_json(_native.unit_measurement_json(unit))

    @classmethod
    def of_route(cls, route: str) -> Measurement:
        """The measurement of the unit that publishes the native measured route ``route``."""
        return cls.from_json(_native.route_measurement_json(route))

    @classmethod
    def without_unit(cls) -> Measurement:
        """The measurement of a result decided under no evidence unit."""
        return cls.from_json(_native.no_unit_measurement_json())

    def __repr__(self) -> str:
        unit = self.unit or "no unit"
        if len(self.entries) > 1:
            return (
                f"<Measurement trail of {len(self.entries)} operations, "
                f"terminal {unit}: no calibration of the composition>"
            )
        if self.reason is not None:
            return f"<Measurement {unit}: {self.reason}, {len(self.products)} product(s)>"
        current = sum(row.is_current for row in self.products)
        return f"<Measurement {unit}: {current} of {len(self.products)} current>"


def measurement_of(source: Any) -> Measurement:
    """The measurement a native result, its JSON or a JSON mapping carries.

    ``source`` is a :class:`Measurement`, the JSON text or mapping a native result emits
    under ``measurement``, or an object whose native handle carries ``measurement_json``.
    Anything else was decided under no evidence unit.
    """
    if isinstance(source, Measurement):
        return source
    if isinstance(source, str):
        return Measurement.from_json(source)
    if isinstance(source, Mapping):
        carried = source.get("measurement", source)
        return (
            measurement_of(carried) if carried is not source else Measurement._from_mapping(source)
        )
    carried_mapping = getattr(source, "_measurement", None)
    if isinstance(carried_mapping, (str, Mapping, Measurement)):
        return measurement_of(carried_mapping)
    body = getattr(source, "_body", None)
    if isinstance(body, Mapping) and isinstance(body.get("measurement"), Mapping):
        return Measurement._from_mapping(body["measurement"])
    performance = getattr(getattr(source, "_raw", None), "performance", None)
    measurement_json = getattr(performance, "measurement_json", None)
    if isinstance(measurement_json, str):
        return Measurement.from_json(measurement_json)
    names = ("_raw", "_inner", "_native", "_authority", "_handle")
    holders = (source, *(getattr(source, name, None) for name in names))
    for holder in holders:
        carried = getattr(holder, "measurement_json", None) if holder is not None else None
        if callable(carried):
            carried = carried()
        if isinstance(carried, str):
            return Measurement.from_json(carried)
    return Measurement.without_unit()
