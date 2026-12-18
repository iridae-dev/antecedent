"""Typed design-native joint functionals, with the same scientific target in both modes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_export,
    container_bytes,
)
from ._panel_execution import run_panel
from ._unit_support import read_unit_support
from .errors import CausalTypeError
from .execution import Execution
from .measurement import Measurement, measurement_of


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


#: The kind of every design export: version-only CBOR, inspected as ``unregistered_cbor``.
_DESIGN_KIND = "unregistered_cbor"


@dataclass(frozen=True)
class JointDesignResult:
    """An actual design-native law with original proof and aligned uncertainty."""

    _handle: Any

    @property
    def program_identity(self) -> str:
        """The lowered program's identity as 64 hex characters."""
        return str(self._handle.program_identity())

    def report(self) -> dict[str, Any]:
        return json.loads(self._handle.report())

    def experiment_quantity(
        self, functional: Mapping[str, Any] | str = "terminal_mean"
    ) -> dict[str, Any]:
        """Exact assembled contrast quantity for a retained experiment bridge."""
        from ._joint_panel_experiment import quantity

        return quantity(self._handle, functional)

    def condition_experiment(self, **declaration: Any) -> Any:
        """Apply the explicit modular likelihood update to this genuine posterior law."""
        from ._joint_panel_experiment import condition

        return condition(self._handle, **declaration)

    def attempt_population_reference(
        self,
        *,
        baseline: int,
        strata: list[float],
        stratum_worlds: list[list[int]],
        before_weights: list[float],
        after_weights: list[float],
        exposure: list[int],
        saturation: list[int],
        mechanism: list[int],
        diagram: Mapping[str, Any],
        fallback: Mapping[str, Any],
        order: list[str] | None = None,
        require_identified: bool = True,
        execution: Execution | None = None,
    ) -> dict[str, Any]:
        """Population-standardized reference worlds, else the explicit coarser components.

        The declaration is that of :meth:`decompose_population_reference`. When the selection
        diagram does not earn the population transport (``route == "coarser_components"``) the
        original ``refusal`` is retained and ``fallback`` (the
        :meth:`decompose_reference_components` arguments: ``exposure``, ``saturation``,
        ``mechanism``, ``hybrids`` and optionally ``order``) is executed under the same scope.
        Invalid inputs, resource limits and cancellation raise; they are never a fallback.
        """
        declaration = {
            "baseline": baseline,
            "strata": strata,
            "stratum_worlds": stratum_worlds,
            "before_weights": before_weights,
            "after_weights": after_weights,
            "exposure": exposure,
            "saturation": saturation,
            "mechanism": mechanism,
            "diagram": dict(diagram),
            "order": order or ["exposure", "saturation", "population", "mechanism"],
            "require_identified": require_identified,
        }
        components = {
            "order": order or ["exposure", "saturation", "population", "mechanism"],
            "require_identified": require_identified,
            **dict(fallback),
        }
        return json.loads(
            run_panel(
                execution,
                self._handle.attempt_population_reference,
                _json(declaration),
                _json(components),
            )
        )

    def decompose_reference_components(
        self,
        *,
        exposure: list[int],
        saturation: list[int],
        mechanism: list[int],
        hybrids: list[int],
        order: list[str] | None = None,
        require_identified: bool = True,
        execution: Execution | None = None,
    ) -> dict[str, Any]:
        """Check sixteen genuine hybrid worlds and propagate original joint uncertainty."""
        declaration = {
            "exposure": exposure,
            "saturation": saturation,
            "mechanism": mechanism,
            "hybrids": hybrids,
            "order": order or ["exposure", "saturation", "population", "mechanism"],
            "require_identified": require_identified,
        }
        return json.loads(
            run_panel(execution, self._handle.decompose_reference_components, _json(declaration))
        )

    def decompose_population_reference(
        self,
        *,
        baseline: int,
        strata: list[float],
        stratum_worlds: list[list[int]],
        before_weights: list[float],
        after_weights: list[float],
        exposure: list[int],
        saturation: list[int],
        mechanism: list[int],
        diagram: Mapping[str, Any],
        order: list[str] | None = None,
        require_identified: bool = True,
        execution: Execution | None = None,
    ) -> dict[str, Any]:
        """Transport supported root-covariate strata under a checked selection diagram.

        ``diagram`` declares node_count, directed and bidirected edges, and
        selection_targets. Only the baseline root's distribution may change;
        all remaining response mechanisms are explicitly assumed invariant.
        The returned proof records these premises and every actual source world.
        """
        declaration = {
            "baseline": baseline,
            "strata": strata,
            "stratum_worlds": stratum_worlds,
            "before_weights": before_weights,
            "after_weights": after_weights,
            "exposure": exposure,
            "saturation": saturation,
            "mechanism": mechanism,
            "diagram": dict(diagram),
            "order": order or ["exposure", "saturation", "population", "mechanism"],
            "require_identified": require_identified,
        }
        return json.loads(
            run_panel(execution, self._handle.decompose_population_reference, _json(declaration))
        )

    def _export_reference_decomposition(
        self, declaration: Mapping[str, Any], *, execution: Execution | None = None
    ) -> bytes:
        """Retain an explicit hybrid component recipe and the original native design."""
        return bytes(
            run_panel(
                execution, self._handle.export_reference_decomposition, _json(dict(declaration))
            )
        )

    def consume_reference_decomposition_current(
        self,
        artifact: bytes,
        declaration: Mapping[str, Any],
        *,
        execution: Execution | None = None,
        retained_identity: str | None = None,
    ) -> dict[str, Any]:
        """Recheck a reference artifact against current data, bindings and scope."""
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent._joint_panel_designs.JointDesignResult.consume_reference_decomposition_current",
            "antecedent._joint_panel_designs.JointDesignResult.consume_reference_decomposition_current(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        )
        artifact = container_bytes(artifact)
        return json.loads(
            run_panel(
                execution,
                self._handle.consume_reference_decomposition_current,
                artifact,
                _json(dict(declaration)),
            )
        )

    def _export_population_reference(
        self, declaration: Mapping[str, Any], *, execution: Execution | None = None
    ) -> bytes:
        """Retain the complete design, component/population laws and transport diagram."""
        return bytes(
            run_panel(execution, self._handle.export_population_reference, _json(dict(declaration)))
        )

    def consume_population_reference_current(
        self,
        artifact: bytes,
        declaration: Mapping[str, Any],
        *,
        execution: Execution | None = None,
        retained_identity: str | None = None,
    ) -> dict[str, Any]:
        """Compare caller-current data, components, distributions, diagram and scope."""
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent._joint_panel_designs.JointDesignResult.consume_population_reference_current",
            "antecedent._joint_panel_designs.JointDesignResult.consume_population_reference_current(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        )
        artifact = container_bytes(artifact)
        return json.loads(
            run_panel(
                execution,
                self._handle.consume_population_reference_current,
                artifact,
                _json(dict(declaration)),
            )
        )

    @artifact_export
    def export(
        self,
        *,
        quantity: Literal[
            "execution", "reference_decomposition", "population_reference"
        ] = "execution",
        declaration: Mapping[str, Any] | None = None,
        execution: Execution | None = None,
    ) -> ExportedArtifact:
        """Retain this execution, or a named reference recipe with its actual declaration."""
        if quantity == "execution":
            if declaration is not None or execution:
                raise CausalTypeError(
                    "execution export does not accept a reference declaration or execution overrides"
                )
            return ExportedArtifact(bytes(self._handle.export()), _DESIGN_KIND)
        if declaration is None:
            raise CausalTypeError("reference export requires declaration")
        if quantity == "reference_decomposition":
            data = self._export_reference_decomposition(declaration, execution=execution)
        elif quantity == "population_reference":
            data = self._export_population_reference(declaration, execution=execution)
        else:
            raise CausalTypeError("unknown joint design export quantity")
        return ExportedArtifact(data, _DESIGN_KIND)

    def posterior_quantities(self) -> list[dict[str, Any]]:
        """Exact quantity bindings; frequentist covariance is never called a posterior."""
        return json.loads(self._handle.posterior_quantities())


@dataclass(frozen=True)
class PreparedJointDesign:
    """One checked complete-program design, separate from the nonlinear panel fitter."""

    _handle: Any

    def plan_view(self) -> dict[str, Any]:
        """The compiled program's layers, read without fitting or simulating."""
        return dict(json.loads(self._handle.plan_view()))

    def unit_support(self) -> dict[str, Any] | None:
        """The support decision of the unit this compiled program runs under.

        ``{"unit", "status", "supported", "missing_evidence"}``, read from the program's

        route; ``None`` while no unit is bound to it.
        """
        return read_unit_support(self._handle)

    @property
    def program_identity(self) -> str:
        """The lowered program's identity as 64 hex characters."""
        return str(self._handle.program_identity())

    def proof(self) -> dict[str, Any]:
        return json.loads(self._handle.proof())

    def execute(
        self,
        inference: Mapping[str, Any] | str = "frequentist",
        *,
        execution: Execution | None = None,
    ) -> JointDesignResult:
        declaration = {"inference": inference} if isinstance(inference, str) else inference
        return JointDesignResult(run_panel(execution, self._handle.execute, _json(declaration)))

    def consume_current(
        self,
        artifact: bytes,
        *,
        execution: Execution | None = None,
        retained_identity: str | None = None,
    ) -> JointDesignResult:
        """Match current source/design/target before consuming retained evidence."""
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent._joint_panel_designs.PreparedJointDesign.consume_current",
            "antecedent._joint_panel_designs.PreparedJointDesign.consume_current(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        )
        artifact = container_bytes(artifact)
        return JointDesignResult(run_panel(execution, self._handle.consume_current, artifact))


def prepare_joint_design(
    target: Mapping[str, Any], proof: Mapping[str, Any], *, execution: Execution | None = None
) -> PreparedJointDesign:
    """Compile a ScientificTargetWire and typed version-one joint-design proof.

    Recipes use ``kind=randomized`` or ``kind=longitudinal`` with their actual
    design and unit/episode data. World bindings retain ordered program keys and
    scientific world IDs. Statistical inference is selected only during execute.
    """
    return PreparedJointDesign(
        run_panel(execution, _native.prepare_joint_design, _json(target), _json(proof))
    )


def target_contrast(target: Mapping[str, Any], contrast: Mapping[str, Any]) -> dict[str, Any]:
    """Re-form a worlds target as one checked assembled contrast over the same worlds.

    ``contrast`` is ``{"kind": "difference", "plus": w, "minus": w0, "reference": w0}`` or
    ``{"kind": "linear", "terms": [[world, coefficient], ...], "reference": w0}`` using the
    target's numeric world IDs. Every world of the target must take part, with exactly one
    flagged baseline as ``reference``. The result is a new ScientificTargetWire with its own
    identity; a design executed for it can condition experiments on that contrast.
    """
    return dict(json.loads(_native.joint_target_contrast(_json(target), _json(contrast))))


def prepare_joint_design_for_panel(
    panel_result: Any, proof: Mapping[str, Any], *, execution: Execution | None = None
) -> PreparedJointDesign:
    """Compile a native design for the exact target of an existing panel result."""
    return PreparedJointDesign(
        run_panel(
            execution, _native.prepare_joint_design_for_panel, panel_result._handle, _json(proof)
        )
    )


def replay_joint_design(artifact: bytes, *, execution: Execution | None = None) -> dict[str, Any]:
    """Historical numerical replay, without caller-current scientific authority."""
    artifact = container_bytes(artifact)
    return json.loads(run_panel(execution, _native.replay_joint_design, artifact))


@dataclass(frozen=True)
class NativeJointDesignResult:
    """An actual structural/cohort/history/donor target, retaining its native meaning."""

    _handle: Any

    @property
    def program_identity(self) -> str:
        """The lowered program's identity as 64 hex characters."""
        return str(self._handle.program_identity())

    def report(self) -> dict[str, Any]:
        """The identification, law, dependencies and ``measurement``.

        ``support`` and ``calibration`` are deprecated until 4.0: support is the prepared
        design's, decided by the support model, and ``measurement`` is read from the records
        of the unit the design ran under.
        """
        return json.loads(self._handle.report())

    @property
    def measurement(self) -> Measurement:
        """What the measurement records of the unit the design ran under say about its products."""
        return measurement_of(self.report())

    def experiment_quantity(
        self,
        *,
        coefficients: list[float],
        outcome_units: str,
        local_ratio_regularization: dict[str, Any] | None = None,
    ) -> Any:
        """The exact native target projection, retaining structural/cohort/donor meaning."""
        from ._joint_panel_experiment import native_quantity

        return native_quantity(
            self._handle,
            {
                "coefficients": coefficients,
                "outcome_units": outcome_units,
                "local_ratio_regularization": local_ratio_regularization,
            },
        )

    def condition_experiment(
        self,
        *,
        coefficients: list[float],
        outcome_units: str,
        local_ratio_regularization: dict[str, Any] | None = None,
        **declaration: Any,
    ) -> Any:
        """Condition the actual native posterior without relabelling its target."""
        from ._joint_panel_experiment import condition_native

        return condition_native(
            self._handle,
            binding={
                "coefficients": coefficients,
                "outcome_units": outcome_units,
                "local_ratio_regularization": local_ratio_regularization,
            },
            **declaration,
        )

    @artifact_export
    def export(self) -> ExportedArtifact:
        return ExportedArtifact(bytes(self._handle.export()), _DESIGN_KIND)


@dataclass(frozen=True)
class PreparedNativeJointDesign:
    """Compiled exact native target; local effects remain local effects."""

    _handle: Any

    def plan_view(self) -> dict[str, Any]:
        """The compiled program's layers, read without fitting or simulating."""
        return dict(json.loads(self._handle.plan_view()))

    def unit_support(self) -> dict[str, Any] | None:
        """The support decision of the unit this compiled program runs under.

        ``{"unit", "status", "supported", "missing_evidence"}``, read from the program's

        route; ``None`` while no unit is bound to it.
        """
        return read_unit_support(self._handle)

    @property
    def program_identity(self) -> str:
        """The lowered program's identity as 64 hex characters."""
        return str(self._handle.program_identity())

    def identification(self) -> dict[str, Any]:
        return json.loads(self._handle.identification())

    def execute(
        self,
        inference: Mapping[str, Any] | str = "frequentist",
        *,
        execution: Execution | None = None,
    ) -> NativeJointDesignResult:
        declaration = {"inference": inference} if isinstance(inference, str) else inference
        return NativeJointDesignResult(
            run_panel(execution, self._handle.execute, _json(declaration))
        )

    def consume_current(
        self,
        artifact: bytes,
        *,
        execution: Execution | None = None,
        retained_identity: str | None = None,
    ) -> NativeJointDesignResult:
        _retained.admit(
            artifact,
            retained_identity,
            "antecedent._joint_panel_designs.PreparedNativeJointDesign.consume_current",
            "antecedent._joint_panel_designs.PreparedNativeJointDesign.consume_current(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        )
        artifact = container_bytes(artifact)
        return NativeJointDesignResult(run_panel(execution, self._handle.consume_current, artifact))


def prepare_native_joint_design(
    recipe: Mapping[str, Any], *, execution: Execution | None = None
) -> PreparedNativeJointDesign:
    """Compile any supported joint design through its actual native method owner.

    ``kind`` selects randomized, switchback, longitudinal, gaussian_longitudinal,
    instrumented, instrumented_local, difference_in_differences or synthetic_control. Source records and all
    design premises are explicit. Native targets preserve population, history,
    cohort and structural-feature meanings instead of converting them to ATEs.
    """
    return PreparedNativeJointDesign(
        run_panel(execution, _native.prepare_native_joint_design, _json(recipe))
    )


def replay_native_joint_design(
    artifact: bytes, *, execution: Execution | None = None
) -> dict[str, Any]:
    """Replay frozen native proof and evidence; current use requires consume_current."""
    artifact = container_bytes(artifact)
    return json.loads(run_panel(execution, _native.replay_native_joint_design, artifact))


def replay_population_reference(
    artifact: bytes, *, execution: Execution | None = None
) -> dict[str, Any]:
    """Independently replay historical population-reference numbers without current authority."""
    artifact = container_bytes(artifact)
    return json.loads(run_panel(execution, _native.replay_population_reference, artifact))


def replay_reference_decomposition(
    artifact: bytes, *, execution: Execution | None = None
) -> dict[str, Any]:
    """Independently replay historical component numbers without current authority."""
    artifact = container_bytes(artifact)
    return json.loads(run_panel(execution, _native.replay_reference_decomposition, artifact))
