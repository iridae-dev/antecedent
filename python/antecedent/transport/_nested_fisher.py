"""Typed not_measured nested Fisher candidate lifecycle for internal acceptance builds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, cast

from .. import _retained
from .._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from .._columns import coerce_fields
from .._deprecation import fields_deprecated
from .._scientific import ScientificResult
from ..errors import CausalTypeError, CausalUnsupportedError
from ..measurement import Measurement

Matrix3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
Intervals3 = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


@fields_deprecated(calibration="measurement")
@dataclass(frozen=True, slots=True, init=False)
class NestedFisherCandidate(ScientificResult):
    """Original checked-ID Fisher/delta approximation, available in internal builds.

    Coordinates are the two intervention means and their difference. The full
    covariance retains the shared fitted mechanisms. Nominal 90%/95% intervals
    remain not_measured candidates; neither this object nor artifact replay supports
    repeated-sampling coverage. The graph and IID sampling model are declarations.
    """

    values: tuple[float, float, float]
    covariance: Matrix3
    intervals: Intervals3
    nominal_level: float
    calibration: Literal["not_measured"]
    inference: Literal["interval_candidates_calibration_annotated"]
    identification: Literal["nonparametrically_identified"]
    method: str
    identity: str
    _native: Any

    @property
    def measurement(self) -> Measurement:
        """What the measurement records of the nested Fisher unit say about its products."""
        return Measurement.of_route("nested_fisher")

    def __init__(self) -> None:
        raise CausalTypeError(
            "use binary_nested_markov_fisher_interval or load with retained identity"
        )

    @classmethod
    def _from_native(cls, native: Any) -> NestedFisherCandidate:
        from .. import _native

        native_type = getattr(_native, "NativeNestedFisherCandidate", None)
        if native_type is None or not isinstance(native, native_type):
            raise CausalTypeError("candidate requires an original native Fisher result")
        payload = json.loads(native.payload())
        contrast = payload["point"]["receipt"]["contrast"]
        means = contrast["model_means"]
        values = dict(
            values=(means[0], means[1], contrast["model_contrast"]),
            covariance=cast(Matrix3, tuple(tuple(row) for row in payload["effect_covariance"])),
            intervals=cast(Intervals3, tuple(tuple(row) for row in payload["interval_candidates"])),
            nominal_level=payload["nominal_level"],
            calibration=payload["calibration"],
            inference=payload["point"]["receipt"]["status"]["inference"],
            identification=payload["point"]["receipt"]["status"]["identification"],
            method=payload["method"],
            identity=native.identity,
            _native=native,
        )
        result = object.__new__(cls)
        coerce_fields(result, **values)
        return result

    @artifact_export
    def export(self) -> ExportedArtifact[Any]:
        """Export original graph, counts, fit settings, covariance and standing."""
        return artifact_from_receipt(self, bytes(self._native.export()))

    def to_dict(self) -> dict[str, Any]:
        """Inspect complete premises, eleven-parameter covariance and fit receipt."""
        return cast(dict[str, Any], json.loads(self._native.payload()))

    @classmethod
    @artifact_consumer(
        proof="native Fisher candidate consumer rechecks identification and refits all retained means, covariance and candidates under the independent identity",
        replayable=True,
        resumable=False,
        identity=("expected_identity",),
    )
    def load(
        cls, artifact: bytes, *, expected_identity: str, retained_identity: str | None = None
    ) -> NestedFisherCandidate:
        """Fresh consumer rechecks supported ID and refits every original output."""
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent.transport._nested_fisher.NestedFisherCandidate.load",
            "antecedent.transport._nested_fisher.NestedFisherCandidate.load(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
            bound=True,
        )
        artifact = container_bytes(artifact)
        from .. import _native

        if not isinstance(artifact, bytes) or not isinstance(expected_identity, str):
            raise CausalTypeError("artifact must be bytes and expected_identity must be str")
        consumer = getattr(_native, "consume_nested_markov_fisher_candidate", None)
        if consumer is None:
            raise CausalUnsupportedError(
                "nested_markov.native_hook_unavailable: this build has no interval consumer",
                reason_code="not_supported",
            )
        return cls._from_native(consumer(artifact, expected_identity))
