"""Python declarations for native frozen modular experiment updates.

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import _native
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._defaults import METHOD
from ._panel_execution import run_panel
from ._unit_support import read_unit_support
from .errors import CausalTypeError, CausalValueError
from .execution import Execution


def acceptance_matrix() -> dict[str, Any]:
    """All advertised design/bridge/decision obligations, including implementation gaps.

    Rows describe required outcomes. They are never substituted for executed
    reference checks or release calibration measurements.
    """
    from . import _native

    return json.loads(_native.joint_panel_experiment_acceptance_matrix())


def quantity(handle: Any, functional: Any) -> Any:
    from .joint_distribution import ScientificQuantity

    return ScientificQuantity._from_wire(
        json.loads(handle.experiment_quantity(json.dumps(functional, allow_nan=False)))
    )


def condition(
    handle: Any,
    *,
    bridge: Any,
    ledger: Any,
    observed_mean: float,
    observation_variance: float,
    sample_size: int,
    mapping_dependency: str,
    intercepts: Sequence[float],
    slopes: Sequence[float],
    model: str,
    experiment: str,
    mapping: str,
    prior_origins: Sequence[str] = (),
    functional: Any = "terminal_mean",
    execution: Execution | None = None,
) -> PanelExperiment:
    from .evidence_ledger import EvidenceLedger
    from .scientific_bridge import BridgeContract

    if not isinstance(ledger, EvidenceLedger) or not isinstance(bridge, BridgeContract):
        raise CausalTypeError("condition_experiment needs a BridgeContract and an EvidenceLedger")
    declaration = {
        "bridge": bridge.to_wire(),
        "functional": functional,
        "observed_mean": observed_mean,
        "observation_variance": observation_variance,
        "sample_size": sample_size,
        "mapping_dependency": mapping_dependency,
        "intercepts": list(intercepts),
        "slopes": list(slopes),
        "model": model,
        "experiment": experiment,
        "mapping": mapping,
        "prior_origins": list(prior_origins),
    }
    return PanelExperiment(
        run_panel(
            execution,
            handle.condition_experiment,
            json.dumps(declaration, allow_nan=False),
            ledger._handle,
        )
    )


def condition_excursion(
    handle: Any, *, evidence: Any, component: str, likelihood_assumption_id: str, **declaration: Any
) -> PanelExperiment:
    """Condition a panel through an explicitly bridged compiled excursion source."""
    from .decision_evidence import JointEvidence

    if not isinstance(evidence, JointEvidence):
        raise CausalTypeError("condition_excursion needs retained JointEvidence")
    evidence_json = json.dumps(dict(evidence.wire), allow_nan=False)

    class BoundExcursion:
        def condition_experiment(self, payload: str, ledger: Any, **controls: Any) -> Any:
            return handle.condition_excursion(
                payload, evidence_json, component, likelihood_assumption_id, ledger, **controls
            )

    return condition(BoundExcursion(), **declaration)


def native_quantity(handle: Any, binding: Mapping[str, Any]) -> Any:
    """Bind a scalar projection while preserving the original method-native target kind."""
    from .joint_distribution import ScientificQuantity

    return ScientificQuantity._from_wire(
        json.loads(handle.experiment_quantity(json.dumps(dict(binding), allow_nan=False)))
    )


def condition_native(
    handle: Any, *, binding: Mapping[str, Any], **declaration: Any
) -> PanelExperiment:
    """Execute the target-preserving native experiment owner, with the ordinary bridge inputs."""
    binding_json = json.dumps(dict(binding), allow_nan=False)

    class BoundNativeTarget:
        def condition_experiment(self, payload: str, ledger: Any, **controls: Any) -> Any:
            # ``condition`` supplies the execution's native controls through ``run_panel``.
            return handle.condition_native_experiment(binding_json, payload, ledger, **controls)

    return condition(BoundNativeTarget(), **declaration)


@dataclass(frozen=True, slots=True)
class PanelJointComponent:
    """One measured quantity of a retained experiment and its supported map into the response.

    ``component`` names the evidence outcome; ``bridge`` is the supported
    :class:`~antecedent.scientific_bridge.BridgeContract` from that outcome's retained
    quantity to the response ``functional``; ``intercepts`` and ``slopes`` are the paired
    per-draw affine mapping over the fitted source ``mapping_dependency``.
    """

    component: str
    bridge: Any
    mapping_dependency: str
    intercepts: Sequence[float]
    slopes: Sequence[float]
    functional: Any = "terminal_mean"

    def _wire(self) -> dict[str, Any]:
        from .scientific_bridge import BridgeContract

        if not isinstance(self.bridge, BridgeContract):
            raise CausalTypeError("a joint component needs a BridgeContract")
        return {
            "component": self.component,
            "bridge": self.bridge.to_wire(),
            "functional": self.functional,
            "mapping_dependency": self.mapping_dependency,
            "intercepts": list(self.intercepts),
            "slopes": list(self.slopes),
        }


def condition_joint_excursion(
    handle: Any,
    *,
    evidence: Any,
    components: Sequence[PanelJointComponent],
    likelihood_assumption_id: str,
    ledger: Any,
    model: str,
    experiment: str,
    mapping: str,
    prior_origins: Sequence[str] = (),
    execution: Execution | None = None,
) -> PanelJointExperiment:
    """Condition a panel jointly on several components of one retained excursion.

    The observed contrasts and their joint sampling covariance come from ``evidence``; the
    caller cannot supply or replace them.
    """
    from .decision_evidence import JointEvidence
    from .evidence_ledger import EvidenceLedger

    if not isinstance(evidence, JointEvidence):
        raise CausalTypeError("condition_joint_excursion needs retained JointEvidence")
    if not isinstance(ledger, EvidenceLedger):
        raise CausalTypeError("condition_joint_excursion needs an EvidenceLedger")
    if not all(isinstance(c, PanelJointComponent) for c in components):
        raise CausalTypeError("components must be PanelJointComponent declarations")
    declaration = {
        "components": [c._wire() for c in components],
        "model": model,
        "experiment": experiment,
        "mapping": mapping,
        "prior_origins": list(prior_origins),
    }
    return PanelJointExperiment(
        run_panel(
            execution,
            handle.condition_joint_excursion,
            json.dumps(declaration, allow_nan=False),
            json.dumps(dict(evidence.wire), allow_nan=False),
            likelihood_assumption_id,
            ledger._handle,
        )
    )


def _expression(expression: Mapping[str, Any]) -> str:
    if not isinstance(expression, Mapping):
        raise CausalTypeError("a derived quantity is a decision-expression mapping")
    return json.dumps(dict(expression), allow_nan=False)


@dataclass(frozen=True, slots=True)
class PanelJointExperiment:
    """A panel posterior jointly updated on several components of one experiment.

    Every consumption takes the caller's current ledger. Evidence whose interference is only
    bounded is an assumption range: it supports :meth:`bias_sensitivity` and nothing else.
    """

    _handle: Any

    def plan_view(self) -> dict[str, Any]:
        """The layers of the compiled joint-experiment program this update executed."""
        return dict(json.loads(self._handle.plan_view()))

    def unit_support(self) -> dict[str, Any] | None:
        """The support decision of the unit this compiled program runs under.

        ``{"unit", "status", "supported", "missing_evidence"}``, read from the program's

        route; ``None`` while no unit is bound to it.
        """
        return read_unit_support(self._handle)

    @property
    def program_identity(self) -> str:
        """The executed program's identity as 64 hex characters."""
        return str(self._handle.program_identity())

    def report(self, ledger: Any) -> dict[str, Any]:
        """Scope, dependency identity, informed quantities and the weights (if a likelihood)."""
        return json.loads(self._handle.report(ledger._handle))

    def derived_quantity(self, expression: Mapping[str, Any], ledger: Any) -> dict[str, Any]:
        """Prior/posterior moments of an expression over component values, per retained draw."""
        return json.loads(self._handle.derived_quantity(_expression(expression), ledger._handle))

    def bias_sensitivity(self, expression: Mapping[str, Any], ledger: Any) -> dict[str, Any]:
        """Enumerated posterior means over assumed biases; not a statistical interval."""
        return json.loads(self._handle.bias_sensitivity(_expression(expression), ledger._handle))

    def rank_next_samples(
        self,
        component: int,
        *,
        actions: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
        ledger: Any,
        replicates: int = METHOD["joint_panel_experiment"]["replicates"],
        execution: Execution | None = None,
    ) -> dict[str, Any]:
        """Rank independent future samples of one component, as ``PanelExperiment`` does."""
        declaration = {"actions": list(actions), "candidates": list(candidates)}
        return json.loads(
            run_panel(
                execution,
                self._handle.rank_next_samples,
                component,
                json.dumps(declaration, allow_nan=False),
                ledger._handle,
                replicates=replicates,
            )
        )

    @artifact_export
    def export(self, ledger: Any, *, execution: Execution | None = None) -> ExportedArtifact:
        """Export the declared inputs and claimed weights, with the ledger history."""
        return artifact_from_receipt(
            self, bytes(run_panel(execution, self._handle.export, ledger._handle))
        )

    def verify_current(
        self,
        artifact: bytes,
        ledger: Any,
        *,
        component: int = 0,
        execution: Execution | None = None,
    ) -> None:
        """Bind a replayed artifact to this update and the caller's current evidence."""
        run_panel(
            execution,
            self._handle.verify_current,
            container_bytes(artifact),
            component,
            ledger._handle,
        )


@dataclass(frozen=True, slots=True)
class HistoricalJointExperiment:
    """A joint update replayed from its retained inputs alone (never current authority)."""

    posterior_weights: tuple[float, ...]
    dependency: str
    grants_current_authority: bool


def replay_joint_experiment(
    artifact: bytes, *, execution: Execution | None = None
) -> HistoricalJointExperiment:
    """Historical replay of an exported joint update."""
    raw = json.loads(
        run_panel(execution, _native.replay_joint_panel_experiment, container_bytes(artifact))
    )
    return HistoricalJointExperiment(
        posterior_weights=tuple(float(w) for w in raw["posterior_weights"]),
        dependency=raw["dependency"],
        grants_current_authority=bool(raw["grants_current_authority"]),
    )


@dataclass(frozen=True, slots=True)
class PanelFutureRegime:
    """The setting a future study would run in and how it connects to the retained response.

    ``bridge`` is the supported :class:`~antecedent.scientific_bridge.BridgeContract` from that
    study's population, window, dose, duration, exposure, recency and spend to the retained
    contrast, with its transport premise, mapping uncertainty and source dependence;
    ``functional`` is the time functional of the retained worlds that the study's estimand
    corresponds to. ``intercepts`` and ``slopes`` are the paired per-draw affine realization of
    its mapping (one per retained draw slot) over the fitted source ``mapping_dependency``, and
    ``mapping_evidence`` the current ledger source of that mapping evidence.
    """

    bridge: Any
    mapping_dependency: str
    intercepts: Sequence[float]
    slopes: Sequence[float]
    mapping_evidence: str
    functional: Any = "terminal_mean"

    def _wire(self) -> dict[str, Any]:
        from .scientific_bridge import BridgeContract

        if not isinstance(self.bridge, BridgeContract):
            raise CausalTypeError("a future regime needs a BridgeContract")
        return {
            "bridge": self.bridge.to_wire(),
            "functional": self.functional,
            "mapping_dependency": self.mapping_dependency,
            "intercepts": list(self.intercepts),
            "slopes": list(self.slopes),
            "mapping_evidence": self.mapping_evidence,
        }


@dataclass(frozen=True, slots=True)
class PanelFutureStudy:
    """A candidate future study: sampling model and cost, and optionally its own regime.

    ``sample_size``, ``observation_variance`` (of one future observation, in the original
    experimental source units) and ``cost_utility`` (already in the decision's utility unit, or
    ``None`` for an uncosted catalog) describe the Gaussian sample. ``regime=None`` is another
    sample of the already observed estimand; a :class:`PanelFutureRegime` measures a different
    functional of the same retained joint response through its own supported bridge and mapping.
    """

    id: str
    sample_size: int
    observation_variance: float
    cost_utility: float | None = None
    regime: PanelFutureRegime | None = None

    def _wire(self) -> dict[str, Any]:
        if self.regime is not None and not isinstance(self.regime, PanelFutureRegime):
            raise CausalTypeError("regime must be a PanelFutureRegime or None")
        return {
            "id": self.id,
            "sample_size": self.sample_size,
            "observation_variance": self.observation_variance,
            "cost_utility": self.cost_utility,
            "regime": None if self.regime is None else self.regime._wire(),
        }


@dataclass(frozen=True, slots=True)
class PanelExperiment:
    """Conditional posterior retaining aligned response and uncertain mapping slots.

    Every scientific consumption takes the caller's current evidence ledger.
    The update is frozen modular importance conditioning, never a joint refit.
    """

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

    def report(self, ledger: Any) -> dict[str, Any]:
        """Prior/posterior means, complete weights and exact scientific quantities."""
        return json.loads(self._handle.report(ledger._handle))

    def decide(self, contract: Mapping[str, Any] | Any, ledger: Any) -> dict[str, Any]:
        """Evaluate the existing decision contract under current evidence authority."""
        from .decision import Contract

        wire = contract._wire() if isinstance(contract, Contract) else contract
        return json.loads(self._handle.decide(json.dumps(wire, allow_nan=False), ledger._handle))

    def rank_next_samples(
        self,
        *,
        actions: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]],
        ledger: Any,
        replicates: int = METHOD["joint_panel_experiment"]["replicates"],
        execution: Execution | None = None,
    ) -> dict[str, Any]:
        """Rank Gaussian future samples using affine utilities over whole response rows.

        Each action declares id, intercept and coefficients in the report's exact
        quantity order. Every candidate declares id, sample_size,
        observation_variance and cost_utility (or None for an uncosted catalog).
        """
        declaration = {"actions": list(actions), "candidates": list(candidates)}
        return json.loads(
            run_panel(
                execution,
                self._handle.rank_next_samples,
                json.dumps(declaration, allow_nan=False),
                ledger._handle,
                replicates=replicates,
            )
        )

    def rank_next_studies(
        self,
        *,
        actions: Sequence[Mapping[str, Any]],
        studies: Sequence[PanelFutureStudy],
        ledger: Any,
        replicates: int = METHOD["joint_panel_experiment"]["replicates"],
        execution: Execution | None = None,
    ) -> dict[str, Any]:
        """Rank candidate studies, each possibly in a regime other than the observed one.

        Each study is valued through the actual update it would cause: the retained draws,
        their posterior weights and the terminal responses stay exactly those of this update,
        and only what each draw predicts the study will observe changes with its regime. A
        regime whose bridge is unsupported, whose mapping disagrees with the fitted source, or
        whose mapping evidence is missing, withdrawn or superseded in ``ledger`` is refused.
        ``actions`` are as for :meth:`rank_next_samples`. Every candidate reports its
        ``regime_identity`` (``None`` for the observed estimand).
        """
        rank = getattr(self._handle, "rank_next_studies", None)
        if rank is None:
            raise CausalValueError(
                "this experiment source cannot rank studies in another regime; use "
                "rank_next_samples for samples of the observed estimand"
            )
        wires = []
        for study in studies:
            if not isinstance(study, PanelFutureStudy):
                raise CausalTypeError("studies must be PanelFutureStudy declarations")
            wires.append(study._wire())
        declaration = {"actions": list(actions), "studies": wires}
        return json.loads(
            run_panel(
                execution,
                rank,
                json.dumps(declaration, allow_nan=False),
                ledger._handle,
                replicates=replicates,
            )
        )

    @artifact_export
    def export(self, ledger: Any, *, execution: Execution | None = None) -> ExportedArtifact:
        """Export the complete original frozen panel and declared experiment inputs."""
        return artifact_from_receipt(
            self, bytes(run_panel(execution, self._handle.export, ledger._handle))
        )

    def verify_current(
        self, artifact: bytes, ledger: Any, *, execution: Execution | None = None
    ) -> None:
        """Bind replay to this update and the caller's current evidence authority."""
        artifact = container_bytes(artifact)
        run_panel(execution, self._handle.verify_current, artifact, ledger._handle)


@dataclass(frozen=True, slots=True)
class HistoricalPanelExperiment:
    """An exported experimental update replayed from its retained inputs alone.

    The replay recomputes the weighted posterior law and its weighted coordinate means.
    ``grants_current_authority`` is always ``False``: consuming withdrawn or superseded
    evidence needs the caller's current ledger through ``verify_current`` on a live update.
    ``replays_original_design`` records whether the original design data and statistical
    recipe were re-executed (always for a method-native update).
    """

    draws: int
    coordinates: int
    posterior_weights: tuple[float, ...]
    posterior_means: tuple[float, ...]
    provider_id: str
    dependency: str
    replays_original_design: bool
    grants_current_authority: bool

    @classmethod
    def _from_json(cls, text: str) -> HistoricalPanelExperiment:
        raw = json.loads(text)
        return cls(
            draws=int(raw["draws"]),
            coordinates=int(raw["coordinates"]),
            posterior_weights=tuple(float(w) for w in raw["posterior_weights"]),
            posterior_means=tuple(float(m) for m in raw["posterior_means"]),
            provider_id=raw["provider_id"],
            dependency=raw["dependency"],
            replays_original_design=bool(raw["replays_original_design"]),
            grants_current_authority=bool(raw["grants_current_authority"]),
        )


def replay_design_experiment(
    artifact: bytes, *, execution: Execution | None = None
) -> HistoricalPanelExperiment:
    """Historical replay of an experiment exported from a population design result."""
    return HistoricalPanelExperiment._from_json(
        run_panel(execution, _native.replay_joint_law_experiment, container_bytes(artifact))
    )


def replay_native_experiment(
    artifact: bytes, *, execution: Execution | None = None
) -> HistoricalPanelExperiment:
    """Historical replay of a method-native experiment, re-executing its original design."""
    return HistoricalPanelExperiment._from_json(
        run_panel(execution, _native.replay_native_joint_experiment, container_bytes(artifact))
    )
