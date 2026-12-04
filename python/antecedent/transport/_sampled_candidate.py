"""Whole-row recovery acceptance lifecycle; candidate inference stays not_measured."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import BuiltinFunctionType
from typing import Any, Literal, cast

from .. import _native, _retained
from .._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from .._columns import coerce_fields
from .._deprecation import accessor_deprecated
from .._scientific import ScientificResult
from ..errors import CausalTypeError, CausalUnsupportedError, CausalValueError
from ..execution import Execution
from ..measurement import Measurement
from ._candidate_data import detached, freeze
from ._controls import call_native


@dataclass(frozen=True, slots=True)
class SampledRecoveryIdentity:
    """Consumer-retained scientific premises and original row identity."""

    premises_digest: str
    data_digest: str

    def __post_init__(self) -> None:
        for value in (self.premises_digest, self.data_digest):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise CausalValueError("sampled recovery identity requires 64 lowercase hex digits")


@dataclass(frozen=True, slots=True, init=False)
class SampledRecoveryCandidate(ScientificResult):
    """Checked whole-row bootstrap candidate, with no measured coverage support.

    Created through the private candidate hook.
    The standard public producer returns native-authorized measured inference.
    Export/load reruns original recovery and every replicate under retained identity.
    """

    _body: Mapping[str, Any]
    _artifact: bytes

    def __init__(self) -> None:
        raise CausalTypeError("use the internal candidate hook or load with retained identity")

    @classmethod
    def _from_native(cls, payload: str, artifact: bytes) -> SampledRecoveryCandidate:
        artifact = container_bytes(artifact)
        consume = getattr(_native, "consume_sampled_recovery_candidate", None)
        if (
            not isinstance(consume, BuiltinFunctionType)
            or consume.__module__ != _native.__name__
            or consume.__name__ != "consume_sampled_recovery_candidate"
        ):
            raise CausalUnsupportedError(
                "sampled_recovery.native_hook_unavailable: private candidate factory requires "
                "the original native hook",
                reason_code="not_supported",
            )
        decoded = json.loads(payload)
        if decoded.get("calibration") != "not_measured":
            raise CausalValueError("sampled recovery candidate must remain not_measured")
        result = object.__new__(cls)
        coerce_fields(result, _body=freeze(decoded))
        coerce_fields(result, _artifact=bytes(artifact))
        return result

    @property
    def calibration(self) -> str:
        """Deprecated: read :attr:`measurement`."""
        accessor_deprecated("SampledRecoveryCandidate.calibration", "measurement")
        return "not_measured"

    @property
    def measurement(self) -> Measurement:
        """What the measurement records of the sampled-recovery unit say about its products."""
        return Measurement.of_route("sampled_recovery")

    @property
    def interval_method(self) -> Literal["bootstrap_bca"]:
        """Actual supported method, bound to the independently replayed BCa receipt."""
        value = self._body["receipt"]["config"]["interval_method"]
        return cast(Literal["bootstrap_bca"], value)

    @property
    def effect(self) -> float:
        return float(self._body["result"]["effect"])

    @property
    def effect_standard_error(self) -> float:
        return float(self._body["result"]["effect_standard_error"])

    @property
    def interval(self) -> tuple[float, float]:
        interval = self._body["result"]["interval"]
        return float(interval["lower"]), float(interval["upper"])

    @property
    def level(self) -> float:
        return float(self._body["result"]["interval"]["level"])

    @property
    def expected_identity(self) -> SampledRecoveryIdentity:
        payload = self._body
        return SampledRecoveryIdentity(payload["premises_digest"], payload["data_digest"])

    def inspect(self) -> dict[str, Any]:
        """Detached original law, covariance, interval, diagnostics and work receipt."""
        return dict(detached(self._body))

    @artifact_export
    def export(self) -> ExportedArtifact[Any]:
        return artifact_from_receipt(self, self._artifact)

    @classmethod
    @artifact_consumer(
        proof="native sampled recovery consumer re-identifies and reruns the whole-row bootstrap under the independent model/data expectation",
        replayable=True,
        resumable=False,
        identity=("expected",),
    )
    def load(
        cls,
        artifact: bytes,
        *,
        expected: SampledRecoveryIdentity,
        max_rows: int = 100_000,
        max_replicates: int = 2000,
        execution: Execution | None = None,
        retained_identity: str | None = None,
    ) -> SampledRecoveryCandidate:
        """Independently re-identify and rerun whole-row bootstrap under expectations."""
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent.transport._sampled_candidate.SampledRecoveryCandidate.load",
            "antecedent.transport._sampled_candidate.SampledRecoveryCandidate.load(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
            bound=True,
        )
        artifact = container_bytes(artifact)
        if not isinstance(artifact, bytes):
            raise CausalTypeError("artifact must be bytes")
        if not isinstance(expected, SampledRecoveryIdentity):
            raise CausalTypeError("expected must be a retained SampledRecoveryIdentity")
        rows_ok = isinstance(max_rows, int) and not isinstance(max_rows, bool)
        if not rows_ok or not 0 < max_rows <= 100_000:
            raise CausalValueError("max_rows must be an integer in 1..=100000")
        replicates_ok = isinstance(max_replicates, int) and not isinstance(max_replicates, bool)
        if not replicates_ok or max_replicates < 1:
            raise CausalValueError("max_replicates must be a positive integer")
        consume = getattr(_native, "consume_sampled_recovery_candidate", None)
        if consume is None:
            raise CausalUnsupportedError(
                "sampled_recovery.native_hook_unavailable: private candidate replay requires the native hook",
                reason_code="not_supported",
            )
        payload = call_native(
            execution,
            consume,
            artifact,
            expected.premises_digest,
            expected.data_digest,
            max_rows=max_rows,
            max_replicates=max_replicates,
        )
        return cls._from_native(payload, artifact)
