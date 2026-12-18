"""Independent native-backed consumption of durable posterior records.

Historical posterior bytes retain summaries and optionally draws. They do not
retain the fitted model or its observations and cannot resume an analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import _native, _retained
from ._artifact_protocol import ArtifactAcceptance, ExportedArtifact, container_bytes
from ._scientific import ScientificResult
from .errors import CausalTypeError, CausalValueError
from .outcomes import Answer
from .results._report import InspectionReport, SlotModel


@dataclass(frozen=True, slots=True, repr=False)
class PosteriorQuantityRecord(ScientificResult):
    """One explicitly selected column of a retained native posterior record."""

    _native: Any = field(repr=False, compare=False)
    _index: int

    @property
    def name(self) -> str:
        return str(self._native._name_at(self._index))

    @property
    def n_draws(self) -> int:
        return int(self._native.n_draws)

    @property
    def mean(self) -> float:
        return float(self._native._mean_at(self._index))

    @property
    def sd(self) -> float:
        return float(self._native._sd_at(self._index))

    @property
    def q025(self) -> float:
        return float(self._native._q025_at(self._index))

    @property
    def q975(self) -> float:
        return float(self._native._q975_at(self._index))

    @property
    def draws(self) -> NDArray[np.float64]:
        """Read-only native column, empty when only summaries were retained."""
        start = self._index * self.n_draws
        return np.asarray(self._native)[start : start + self.n_draws]

    @property
    def answer(self) -> Answer:
        return Answer("structured", detail="posterior_quantity_record")

    def _summary_fields(self) -> dict[str, Any]:
        return {"quantity": self.name, "n_draws": self.n_draws, "mean": self.mean}

    def inspect(self) -> InspectionReport:
        return _inspection(
            self.answer,
            {
                "quantity": self.name,
                "n_draws": self.n_draws,
                "mean": self.mean,
                "sd": self.sd,
                "q025": self.q025,
                "q975": self.q975,
            },
            operations=("inspect", "to_dict"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.inspect().details,
            "draws": self.draws.tolist(),
        }


@dataclass(frozen=True, slots=True, repr=False)
class ConsumedPosterior(ScientificResult):
    """A sealed posterior record, with no live study, model or training data."""

    _native: Any = field(repr=False, compare=False)
    _artifact_bytes: bytes = field(repr=False)
    acceptance: ArtifactAcceptance

    @property
    def quantity_names(self) -> tuple[str, ...]:
        return tuple(self._native.quantity_names)

    @property
    def n_draws(self) -> int:
        return int(self._native.n_draws)

    @property
    def mean(self) -> tuple[float, ...]:
        return tuple(self._native.mean)

    @property
    def sd(self) -> tuple[float, ...]:
        return tuple(self._native.sd)

    @property
    def q025(self) -> tuple[float, ...]:
        return tuple(self._native.q025)

    @property
    def q975(self) -> tuple[float, ...]:
        return tuple(self._native.q975)

    @property
    def backend_id(self) -> str:
        return str(self._native.backend_id)

    @property
    def identification(self) -> str:
        """The stored status label; it is not independently reidentified on load."""
        return str(self._native.identification)

    @property
    def unidentified_mass(self) -> float:
        return float(self._native.unidentified_mass)

    @property
    def unevaluable_mass(self) -> float | None:
        """Unevaluable mass, or None when the historical record did not retain it."""
        value = self._native.unevaluable_mass
        return None if value is None else float(value)

    @property
    def subsampled_out_mass(self) -> float:
        return float(self._native.subsampled_out_mass)

    @property
    def converged(self) -> bool:
        return bool(self._native.converged)

    @property
    def hessian_condition(self) -> float:
        return float(self._native.hessian_condition)

    @property
    def treatment_contrast(self) -> float | None:
        return self._native.treatment_contrast

    @property
    def study(self) -> None:
        return None

    @property
    def answer(self) -> Answer:
        return Answer("structured", detail="sealed_posterior_record")

    def quantity(self, name: str | None = None) -> PosteriorQuantityRecord:
        """Select one recorded quantity; never infer a causal law from its mean."""
        if name is None:
            if self._native._quantity_count() != 1:
                raise CausalValueError("select quantity(name) explicitly for multiple quantities")
            return PosteriorQuantityRecord(self._native, 0)
        if not isinstance(name, str):
            raise CausalTypeError("quantity name must be a string")
        if type(name) is str:
            try:
                index = self._native._quantity_index(name)
            except UnicodeEncodeError:
                index = None
        else:
            # Honor custom string equality for subclasses.
            matches = [i for i, candidate in enumerate(self.quantity_names) if candidate == name]
            index = matches[0] if len(matches) == 1 else None
        if index is None:
            raise CausalValueError(f"quantity {name!r} is missing or ambiguous")
        return PosteriorQuantityRecord(self._native, index)

    def _summary_fields(self) -> dict[str, Any]:
        return {
            "kind": "causal_posterior",
            "n_draws": self.n_draws,
            "quantities": self._native._quantity_count(),
            "backend": self.backend_id,
            "status": self.acceptance.status,
        }

    def inspect(self) -> InspectionReport:
        return _inspection(
            self.answer,
            self._summary_fields(),
            operations=("inspect", "quantity", "export", "to_dict"),
        )

    def export(self) -> ExportedArtifact[ConsumedPosterior]:
        """The container this posterior was read from, forwarded unchanged."""
        return ExportedArtifact(self._artifact_bytes, "causal_posterior")

    def to_dict(self) -> dict[str, Any]:
        """Explicit summary serialization; draws are read from a selected quantity."""
        return {
            "quantity_names": self._native.quantity_names,
            "n_draws": self.n_draws,
            "mean": self._native.mean,
            "sd": self._native.sd,
            "q025": self._native.q025,
            "q975": self._native.q975,
            "backend_id": self.backend_id,
            "identification": self.identification,
            "unidentified_mass": self.unidentified_mass,
            "unevaluable_mass": self.unevaluable_mass,
            "subsampled_out_mass": self.subsampled_out_mass,
            "converged": self.converged,
            "hessian_condition": self.hessian_condition,
            "treatment_contrast": self.treatment_contrast,
            "acceptance": self.acceptance.to_dict(),
        }


def _inspection(
    answer: Answer, details: dict[str, Any], *, operations: tuple[str, ...]
) -> InspectionReport:
    unavailable = SlotModel(
        available=False,
        reason="model_and_observations_not_retained",
        summary="Stored posterior record; scientific claim is not replayed",
    )
    return InspectionReport(
        identification=unavailable,
        support=unavailable,
        uncertainty=SlotModel(
            available=True,
            summary="Recorded posterior summaries; no sampling law is reconstructed",
        ),
        assumptions=unavailable,
        answer=answer,
        stage="consumed",
        family="causal_posterior",
        details=details,
        operations=operations,
    )


def consume_posterior(
    data: Any, *, expected_encoding_sha256: str | None = None, retained_identity: str | None = None
) -> ConsumedPosterior:
    """Parse historical posterior bytes natively and retain loaded acceptance.

    An optional independently retained SHA-256 binds the encoding bytes only.
    It does not establish the posterior's identification or scientific validity.
    """
    _retained.admit(
        data,
        retained_identity,
        "antecedent._posterior_artifact.consume_posterior",
        "antecedent._posterior_artifact.consume_posterior(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_encoding_sha256 is not None,
    )
    held = container_bytes(data)
    # The family bytes only identify the encoding here; the native reader opens the container
    # itself, under the posterior kind or the analysis-result kind that nests one.
    from .compiled_study import open_family_payload

    # Bytes that are not a container reach the native reader, which refuses them as a retired
    # format.
    found = open_family_payload(held, None) if held.startswith(b"CAUSAL\0\0") else None
    raw = found[2] if found is not None else held
    if expected_encoding_sha256 is not None:
        if not isinstance(expected_encoding_sha256, str):
            raise CausalTypeError("expected_encoding_sha256 must be a hexadecimal string")
        if len(expected_encoding_sha256) != 64 or any(
            character not in "0123456789abcdefABCDEF" for character in expected_encoding_sha256
        ):
            raise CausalValueError("expected_encoding_sha256 must contain 64 hexadecimal digits")
        if sha256(raw).hexdigest() != expected_encoding_sha256.lower():
            raise CausalValueError("posterior encoding SHA-256 differs from expected encoding")
    native = _native.decode_posterior_artifact(held, _retained.native(retained_identity))
    return ConsumedPosterior(
        native,
        held,
        ArtifactAcceptance(
            "loaded",
            expected_encoding_sha256 is not None,
            False,
            False,
            proof="native posterior layout and retained encoding; no model or data replay",
            unresolved=("model_not_retained", "training_data_not_retained"),
        ),
    )


__all__ = ["ConsumedPosterior", "PosteriorQuantityRecord", "consume_posterior"]
