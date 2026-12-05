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
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from . import _native

__all__ = ["MeasuredGridPoint", "MeasuredProduct", "Measurement", "measurement_of"]

Currency = Literal["current", "owed_after_change", "not_measured"]
Kind = Literal["interval_coverage", "one_sided_coverage", "success_rate", "exact_agreement"]
Reason = Literal[
    "not_measured_yet", "publishes_no_product", "owed_after_code_change", "no_evidence_unit"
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
class Measurement:
    """What the measurement records say about the products of the unit a result ran under."""

    #: ``"<kind>:<record id>"`` of the unit, or ``None`` for a result decided under none.
    unit: str | None
    #: One entry per assay of each published product, ordered by product and record id.
    products: tuple[MeasuredProduct, ...]
    #: Why no product carries a current measurement; ``None`` when at least one does.
    reason: Reason | None

    @property
    def is_measured(self) -> bool:
        """Whether at least one published product carries a current measurement."""
        return self.reason is None

    @property
    def is_complete(self) -> bool:
        """Whether every published product carries a current measurement."""
        return bool(self.products) and all(row.is_current for row in self.products)

    def product(self, name: str) -> tuple[MeasuredProduct, ...]:
        """The assays of the product ``name``."""
        return tuple(row for row in self.products if row.product == name)

    @classmethod
    def from_json(cls, text: str) -> Measurement:
        """Read the JSON the native result carries."""
        return cls._from_mapping(json.loads(text))

    @classmethod
    def _from_mapping(cls, raw: Mapping[str, Any]) -> Measurement:
        return cls(
            unit=raw.get("unit"),
            products=tuple(MeasuredProduct._from(row) for row in raw.get("products", ())),
            reason=raw.get("reason"),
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
