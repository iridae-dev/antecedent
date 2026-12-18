"""Result view for explicitly dispatched Python providers."""

from __future__ import annotations

from typing import Any, Literal

from .._artifact_protocol import ExportedArtifact, artifact_export
from ._execution import Answer, CalibrationInfo, ResultAPI
from ._report import InspectionReport, ResultModel, SlotModel


class ProviderAnalysisResult(ResultModel, ResultAPI):
    """Provider output carried by the shared result API without native claims.

    The output remains family-shaped and externally attested. Antecedent does
    not reinterpret it as a point estimate, interval, or supported causal claim.
    """

    provider_name: str
    query_family: str
    provider_result: Any
    query: Any = None
    diagnostics: tuple[str, ...] = ()

    @property
    def answer(self) -> Answer:
        return Answer("structured", detail="provider_output_requires_family_interpretation")

    @property
    def claim_id(self) -> str | None:
        """A provider result carries no native execution-claim identity."""
        return None

    @property
    def program_id(self) -> str | None:
        """A provider result carries no native compiled-program identity."""
        return None

    @property
    def calibration(self) -> CalibrationInfo:
        """A provider result's calibration slot. Deprecated: use :attr:`measurement`."""
        from .._deprecation import accessor_deprecated

        accessor_deprecated("result.calibration", "result.measurement")
        return self._calibration_slot()

    def _calibration_slot(self) -> CalibrationInfo:
        reason = (
            "extension_fixture_verification_does_not_calibrate_inference"
            if self.provider_result.trust.value == "verified_extension"
            else "attested_not_reverifiable"
        )
        return CalibrationInfo(status="not_measured", reason=reason)

    @property
    def estimate(self) -> Any:
        return self.provider_result.estimate

    @property
    def uncertainty(self) -> Any:
        return self.provider_result.uncertainty

    @property
    def assumptions(self) -> tuple[str, ...]:
        return self.provider_result.assumptions

    @property
    def support(self) -> tuple[str, ...]:
        return (self.provider_result.trust.value,)

    @property
    def provenance(self) -> dict[str, Any]:
        return dict(self.provider_result.provenance)

    @property
    def provider_artifact(self) -> bytes | None:
        return self.provider_result.artifact

    @property
    def host_artifact(self) -> bytes | None:
        return self.provider_result.host_artifact

    def claim(self) -> str:
        return (
            f"Provider {self.provider_name!r} returned output for family "
            f"{self.query_family!r}. Antecedent preserves the provider's declared "
            "assumptions, uncertainty semantics, provenance, and artifact; it does "
            "not translate this output into a native supported causal claim."
        )

    def inspect(self) -> InspectionReport:
        provider = self.provider_result
        uncertainty = provider.uncertainty
        estimate = provider.estimate
        if hasattr(uncertainty, "tolist"):
            uncertainty = uncertainty.tolist()
        if hasattr(estimate, "tolist"):
            estimate = estimate.tolist()
        return InspectionReport(
            stage="executed",
            family="provider",
            operations=("inspect", "export"),
            identification=SlotModel(
                available=False,
                reason="provider_identification_not_independently_verified",
                summary="Provider-declared requirements only",
            ),
            support=SlotModel(
                available=True,
                summary=provider.trust.value,
                payload={
                    "trust": provider.trust.value,
                    "provider_reported_status": provider.support_status,
                },
            ),
            uncertainty=SlotModel(
                available=provider.uncertainty is not None,
                reason=None if provider.uncertainty is not None else "not_supplied",
                summary=provider.uncertainty_semantics,
                payload={"value": uncertainty, "estimate": estimate},
            ),
            assumptions=SlotModel(
                available=bool(provider.assumptions),
                reason=None if provider.assumptions else "not_supplied",
                summary="Provider-declared assumptions",
                payload={"assumptions": provider.assumptions},
            ),
            answer=self.answer,
            calibration=self._calibration_slot(),
            diagnostics=self.diagnostics,
            contract={
                "provider": self.provider_name,
                "query_family": self.query_family,
                "trust": provider.trust.value,
                "provenance": dict(provider.provenance),
                "artifact_present": provider.artifact is not None,
                "host_artifact_present": provider.host_artifact is not None,
            },
        )

    @artifact_export
    def export(
        self,
        *,
        quantity: Literal[
            "result", "posterior", "record", "query", "provider", "host"
        ] = "provider",
        artifact_id: str | None = None,
        source_data: Any = None,
    ) -> ExportedArtifact:
        if source_data is not None:
            from ..errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "The provider owns the execution inputs. Export its original receipt or host envelope.",
                reason_code="option_not_applicable",
            )
        if quantity == "host":
            return ExportedArtifact(self._host_bytes(), "provider_result_v1")
        if quantity not in ("provider", "result"):
            from ..errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "provider results export their provider receipt or host envelope",
                reason_code="option_not_applicable",
            )
        # A provider result carries a single opaque artifact; artifact_id is
        # accepted for API parity with the analysis result but does not select.
        if self.provider_artifact is None:
            from ..errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "provider result has no portable artifact; the provider returned none",
                reason_code="not_executed",
            )
        # The provider's artifact is opaque to Antecedent: it is not an Antecedent
        # container, so no family is inferred and no acceptance is claimed. The host
        # envelope (quantity="host") is the natively validated container.
        from .. import _native

        return ExportedArtifact(
            bytes(_native.provider_opaque_receipt_container(bytes(self.provider_artifact))),
            "provider_opaque_receipt",
            metadata={"provider": self.provider_name, "opaque": True},
        )

    def _host_bytes(self) -> bytes:
        """Export the native-validated host envelope and opaque provider receipt."""
        if self.host_artifact is None:
            from ..errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "provider result has no host artifact; the provider returned none",
                reason_code="not_executed",
            )
        return self.host_artifact

    def to_dict(self) -> dict[str, Any]:
        from ._slots import json_value

        result = self.provider_result
        result_dict = {
            "estimate": _portable_value(result.estimate),
            "uncertainty": _portable_value(result.uncertainty),
            "assumptions": list(result.assumptions),
            "support_status": result.trust.value,
            "provider_reported_support_status": result.support_status,
            "provenance": dict(result.provenance),
            "trust": result.trust.value,
            "uncertainty_semantics": result.uncertainty_semantics,
            "artifact_present": result.artifact is not None,
            "host_artifact_present": result.host_artifact is not None,
        }
        dumped = super().to_dict()
        dumped["provider_result"] = json_value(result_dict)
        return dumped


__all__ = ["ProviderAnalysisResult"]


def _portable_value(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return value
