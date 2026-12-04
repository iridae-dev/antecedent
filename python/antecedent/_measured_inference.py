"""Measured scalar inference: every interval with its calibration status."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._columns import coerce_fields
from ._deprecation import accessor_deprecated
from ._transport_results import _freeze as freeze
from ._transport_results import _thaw as detached
from .errors import (
    CausalSerializationError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from .execution import Execution, native_controls, resolve_execution
from .measurement import Measurement, measurement_of

MAX_ARTIFACT_BYTES = 64 * 1024 * 1024

CalibrationStatus = Literal[
    "calibrated", "outside_measured_scope", "measured_below_nominal", "not_measured"
]
_STATUSES = frozenset(
    ("calibrated", "outside_measured_scope", "measured_below_nominal", "not_measured")
)


def _level(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CausalTypeError("level must be real")
    try:
        valid = math.isfinite(value) and 0 < value < 1
    except OverflowError:
        valid = False
    if not valid:
        raise CausalValueError("level must be finite and strictly between zero and one")


def _bounded_name(name: str, value: str) -> None:
    try:
        valid = isinstance(value, str) and bool(value.strip()) and len(value.encode()) <= 4096
    except UnicodeError:
        valid = False
    if not valid:
        raise CausalValueError(f"{name} must be a nonempty bounded string")


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasuredInferenceIdentity:
    """Independent caller expectation; constructing it supplies no calibration authority."""

    route: str
    candidate_digest: str
    premises_digest: str
    data_digest: str
    level: float
    scalars: tuple[str, ...]
    seal: str

    def __post_init__(self) -> None:
        _bounded_name("route", self.route)
        for name in ("candidate_digest", "premises_digest", "data_digest", "seal"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                raise CausalValueError(f"{name} requires 64 lowercase hexadecimal digits")
        _level(self.level)
        if not isinstance(self.scalars, (tuple, list)):
            raise CausalTypeError("scalars must be a sequence of names")
        if not 1 <= len(self.scalars) <= 32:
            raise CausalValueError("scalars must declare 1..=32 outputs")
        for name in self.scalars:
            _bounded_name("scalar", name)
        if len(set(self.scalars)) != len(self.scalars):
            raise CausalValueError("scalar names must be unique")
        coerce_fields(self, scalars=tuple(self.scalars))

    def _wire(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "candidate_digest": self.candidate_digest,
            "premises_digest": self.premises_digest,
            "data_digest": self.data_digest,
            "level": self.level,
            "scalars": list(self.scalars),
            "seal": self.seal,
        }

    @classmethod
    def _from_wire(cls, body: Mapping[str, Any]) -> MeasuredInferenceIdentity:
        return cls(
            **{
                name: body[name]
                for name in (
                    "route",
                    "candidate_digest",
                    "premises_digest",
                    "data_digest",
                    "level",
                    "scalars",
                    "seal",
                )
            }
        )


@dataclass(frozen=True, slots=True, init=False)
class MeasuredScalar:
    """One native-authorized scalar; its record applies only to this output and scope."""

    _authority: Any = field(repr=False)
    _body: Mapping[str, Any] = field(repr=False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise CausalTypeError("obtain measured scalars from an original MeasuredInference")

    @property
    def name(self) -> str:
        return str(self._body["name"])

    @property
    def point(self) -> float:
        return float(self._body["point"])

    @property
    def interval(self) -> tuple[float, float]:
        return float(self._body["lower"]), float(self._body["upper"])

    @property
    def level(self) -> float:
        return float(self._body["level"])

    @property
    def calibration(self) -> CalibrationStatus:
        """Calibration status annotating this interval. Deprecated: use :attr:`measurement`."""
        accessor_deprecated("MeasuredScalar.calibration", "MeasuredScalar.measurement")
        return cast(CalibrationStatus, self._body["calibration"]["status"])

    @property
    def calibration_reason(self) -> str | None:
        """Reason code when the interval is not ``calibrated``. Deprecated: use
        :attr:`measurement`, whose ``reason`` states why nothing is measured."""
        accessor_deprecated("MeasuredScalar.calibration_reason", "MeasuredScalar.measurement")
        reason = self._body["calibration"].get("reason")
        return None if reason is None else str(reason)

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about the products of the unit that publishes
        this route."""
        return measurement_of(self._authority)

    @property
    def record_id(self) -> str | None:
        """Governing coverage record, when one matches the construction."""
        value = self._body["calibration"].get("record_id")
        return None if value is None else str(value)

    @property
    def calibration_sha(self) -> str | None:
        """Git commit of the governing measurement; this is not a content checksum.
        Deprecated: use ``measurement.products[i].measured_at``."""
        accessor_deprecated("MeasuredScalar.calibration_sha", "MeasuredScalar.measurement")
        value = self._body["calibration"].get("calibration_sha")
        return None if value is None else str(value)

    @property
    def basis(self) -> dict[str, Any]:
        return dict(detached(self._body["calibration"].get("basis") or {}))

    def inspect(self) -> dict[str, Any]:
        return dict(detached(self._body))


@dataclass(frozen=True, slots=True, init=False)
class MeasuredInference:
    """Immutable measured scalar carrier, separate from its original not_measured source."""

    _native: Any = field(repr=False)
    _body: Mapping[str, Any] = field(repr=False)
    _identity: MeasuredInferenceIdentity = field(repr=False)
    _scalars: tuple[MeasuredScalar, ...] = field(repr=False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise CausalTypeError("use a measured native producer or load with retained identity")

    @classmethod
    def _from_native(cls, native: Any) -> MeasuredInference:
        kind = getattr(_native, "NativeMeasuredInference", None)
        if kind is None or not isinstance(native, kind):
            raise CausalTypeError("measured inference requires original native authority")
        body = json.loads(native.payload())
        if body.get("version") != 1 or body.get("calibration") not in _STATUSES:
            raise CausalSerializationError("unsupported measured inference standing")
        identity = MeasuredInferenceIdentity._from_wire(body["identity"])
        rows = body["scalars"]
        if (
            body["route"] != identity.route
            or tuple(row["name"] for row in rows) != identity.scalars
        ):
            raise CausalSerializationError("measured scalar declarations and identity differ")
        scalars = []
        for row in rows:
            slot = row["calibration"]
            status = slot.get("status")
            if (
                status not in _STATUSES
                or row["level"] != identity.level
                or (
                    status == "calibrated"
                    and not (
                        slot.get("record_id") and slot.get("calibration_sha") and slot.get("basis")
                    )
                )
            ):
                raise CausalSerializationError("measured scalar lacks its calibration slot")
            scalar = object.__new__(MeasuredScalar)
            coerce_fields(scalar, _authority=native)
            coerce_fields(scalar, _body=freeze(row))
            scalars.append(scalar)
        result = object.__new__(cls)
        coerce_fields(result, _native=native)
        coerce_fields(result, _body=freeze(body))
        coerce_fields(result, _identity=identity)
        coerce_fields(result, _scalars=tuple(scalars))
        return result

    @property
    def route(self) -> str:
        return self._identity.route

    @property
    def calibration(self) -> CalibrationStatus:
        """``calibrated`` only when every scalar is; otherwise the most severe status.
        Deprecated: use :attr:`measurement`."""
        accessor_deprecated("MeasuredInference.calibration", "MeasuredInference.measurement")
        return cast(CalibrationStatus, self._body["calibration"])

    @property
    def measurement(self) -> Measurement:
        """What the measurement records say about the products of the unit that publishes
        this route."""
        return measurement_of(self._native)

    @property
    def expected_identity(self) -> MeasuredInferenceIdentity:
        return self._identity

    @property
    def scalars(self) -> tuple[MeasuredScalar, ...]:
        return self._scalars

    def scalar(self, name: str) -> MeasuredScalar:
        for scalar in self._scalars:
            if scalar.name == name:
                return scalar
        raise CausalValueError(f"no measured scalar {name!r}")

    @property
    def validated_scope(self) -> dict[str, Any]:
        return dict(detached(self._body["validated_scope"]))

    def inspect(self) -> dict[str, Any]:
        return dict(detached(self._body))

    @artifact_export
    def export(self) -> ExportedArtifact:
        return artifact_from_receipt(self, bytes(self._native.export()))

    def source_report(self) -> dict[str, Any]:
        """Detached original candidate report; its calibration standing is unchanged."""
        return dict(json.loads(self._native.source_report()))

    def source_artifact(self) -> bytes:
        """Original candidate bytes, retaining their own not_measured calibration label."""
        return bytes(self._native.source_artifact())

    @classmethod
    def load(
        cls,
        artifact: bytes,
        *,
        expected: MeasuredInferenceIdentity,
        execution: Execution | None = None,
        retained_identity: str | None = None,
    ) -> MeasuredInference:
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent._measured_inference.MeasuredInference.load",
            "antecedent._measured_inference.MeasuredInference.load(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
            bound=True,
        )
        execution = resolve_execution(execution)
        artifact = container_bytes(artifact)
        if not isinstance(artifact, bytes):
            raise CausalTypeError("artifact must be bytes")
        if not isinstance(expected, MeasuredInferenceIdentity):
            raise CausalTypeError("expected must be a retained MeasuredInferenceIdentity")
        if len(artifact) > MAX_ARTIFACT_BYTES:
            raise CausalValueError("measured inference artifact exceeds the byte bound")
        consume = getattr(_native, "consume_measured_inference", None)
        if consume is None:
            raise CausalUnsupportedError(
                "measured inference native authority unavailable",
                reason_code="not_supported",
            )
        native = execution._call(
            consume,
            artifact,
            json.dumps(expected._wire(), allow_nan=False),
            max_bytes=MAX_ARTIFACT_BYTES,
            **native_controls(execution, cancel="cancel", memory="memory_limit_bytes"),
        )
        return cls._from_native(native)


__all__ = ["MeasuredInference", "MeasuredInferenceIdentity", "MeasuredScalar"]
