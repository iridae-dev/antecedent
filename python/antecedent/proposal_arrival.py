"""Actual finite transport proposal arrivals; structural checks stay in proposals.

Observed count tables are evaluated through the original checked transport program.
The exported artifact retains the original repair/ranking and complete raw providers;
its consumer reproduces every output without granting interval calibration.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

from antecedent import _reason_details

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from .errors import (
    CausalCancelledError,
    CausalError,
    CausalResourceError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from .execution import Execution, resolve_execution
from .graph import Admg
from .transport._impl import EvidenceCatalog, ExactDiscreteLaw

if TYPE_CHECKING:
    from .decision import Contract, Decision
    from .joint_distribution import ScientificQuantity
    from .propagation_chain import PropagationChain
    from .proposals import ProposalBundle
    from .repair import ArrivalRequirement, HedgeContract
    from .results.sources import MeanSource


_MAX_CHECKED_ARRIVAL_BYTES = 72 * 1024 * 1024


@dataclass(frozen=True, slots=True, kw_only=True)
class LongitudinalArrivalPlan:
    """Fixed full-history design, prior and ordered regime-mean coordinates.

    Variable names, units and the assignment-code mapping are declared by the
    caller; the native history recipe does not independently attest them.
    """

    treatment_variable: str
    history_variables: Sequence[str]
    design: Mapping[str, Any]
    prior: Mapping[str, Any]
    quantities: Sequence[ScientificQuantity]
    observation_namespace: str | None = None

    def _wire(self) -> dict[str, Any]:
        wire = {
            "treatment_variable": self.treatment_variable,
            "history_variables": list(self.history_variables),
            "design": dict(self.design),
            "prior": dict(self.prior),
            "quantities": [q._wire() for q in self.quantities],
        }
        if self.observation_namespace is not None:
            wire["observation_namespace"] = self.observation_namespace
        return wire

    @property
    def identity(self) -> str:
        return _native.longitudinal_arrival_plan_identity(json.dumps(self._wire(), allow_nan=False))

    def requirement(self) -> ArrivalRequirement:
        """Bind the exact protocol and genuinely aligned joint posterior."""
        from .repair import ArrivalRequirement

        return ArrivalRequirement(self.identity, tuple(self.quantities), "joint_draws", "exact")


@dataclass(frozen=True, slots=True, kw_only=True)
class LongitudinalArrivedStudy:
    """Retained native longitudinal execution and its independently kept byte identity."""

    plan: LongitudinalArrivalPlan
    artifact: bytes
    retained_artifact: str


@dataclass(frozen=True, slots=True)
class ArrivedStudy:
    """One independent, joint finite study, with actual count-bearing providers.

    The catalog includes the original unchanged catalog, one Available delivered
    regime and its actual snapshot binding. Distinct treatment worlds are disjoint
    study arms: their observed counts must sum to the planned study sample size.
    For a direct hedge experiment, the proposal and arrival must both declare
    independent fixed assignment, and the delivered treatment has binary arms 0 and 1.
    """

    graph: Admg
    catalog: EvidenceCatalog
    arrived_laws: Sequence[ExactDiscreteLaw]
    assignment: Mapping[str, float]
    base_laws: Sequence[ExactDiscreteLaw] = ()
    operations: int = 100_000
    depth: int = 128
    support_rows: int = 65_536
    independent_fixed_assignment: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaptiveArrivalPlan:
    """Prospective participant protocol and binary outcome contrast to deliver."""

    procedure_identity: str
    participant_namespace: str
    participant_cap: int
    control_arm: int
    active_arm: int
    quantity: ScientificQuantity
    active_quantity: ScientificQuantity | None = None
    control_quantity: ScientificQuantity | None = None
    include_contrast: bool = True

    def _wire(self) -> dict[str, Any]:
        wire = {
            "procedure_identity": self.procedure_identity,
            "participant_namespace": self.participant_namespace,
            "participant_cap": self.participant_cap,
            "control_arm": self.control_arm,
            "active_arm": self.active_arm,
            "quantity": self.quantity._wire(),
        }
        if self.active_quantity is not None:
            wire["active_quantity"] = self.active_quantity._wire()
        if self.control_quantity is not None:
            wire["control_quantity"] = self.control_quantity._wire()
        if not self.include_contrast:
            wire["include_contrast"] = False
        return wire

    @property
    def identity(self) -> str:
        return _native.adaptive_arrival_plan_identity(json.dumps(self._wire(), allow_nan=False))

    def requirement(
        self,
        *,
        sample_count: Literal["exact", "up_to_planned"] = "exact",
        representation: Literal["mean", "joint_draws"] = "mean",
    ) -> ArrivalRequirement:
        """Bind this protocol and quantity into a prospective candidate.

        ``joint_draws`` requests a finite approximation of the joint posterior of the
        arm rates under the retained procedure's declared or estimated correlation model.
        With estimated correlation, each row pairs both arms within the same shared
        correlation node and carries that node's posterior mass.
        Optional active and control coordinates must be declared together; their
        order is active, control, then contrast when included. This law does
        not represent realized future outcomes.
        """
        from .repair import ArrivalRequirement

        quantities = tuple(
            q for q in (self.active_quantity, self.control_quantity) if q is not None
        )
        if self.include_contrast:
            quantities += (self.quantity,)
        return ArrivalRequirement(
            protocol_identity=self.identity,
            quantities=quantities,
            representation=representation,
            sample_count=sample_count,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaptiveArrivedStudy:
    """Delivered participant artifact with independently retained identities."""

    plan: AdaptiveArrivalPlan
    artifact: bytes
    monitoring_identity: str
    source_identity: str
    retained_artifact: str


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaptiveChoicePlan:
    """Declared adaptive choice experiment: design space, selection rule, stopping and prior.

    ``profiles`` maps each profile id to its level on every attribute. ``tasks`` are the
    admissible choice sets as ascending profile indices; a participant answers each at most
    once. Selection is ``"balanced"`` (least-presented task) or ``"contested_first"`` (closest
    smoothed win rates among the participant's remaining tasks), each mixed with a uniform
    ``exploration`` share. The next task depends only on earlier recorded rows, so the choice
    likelihood is the fixed-design likelihood of the realized tasks; a log whose tasks need
    other information is refused. Responses follow a Luce choice model whose profile weights
    live on the grid of positive multiples of ``1 / prior_resolution`` with Dirichlet-shaped
    prior mass. ``looks`` are participant counts at which ``leader_margin`` may stop the study;
    the last look is the cap. ``prior_resolution`` defaults to the larger of eight and the
    profile count plus two, so the grid always holds one positive weight per profile.
    ``quantities`` are the posterior-mean weight of each profile.
    """

    label: str
    population: str
    participant_namespace: str
    attributes: Sequence[str]
    profiles: Mapping[str, Sequence[str]]
    tasks: Sequence[Sequence[int]]
    tasks_per_participant: int
    quantities: Sequence[ScientificQuantity]
    looks: Sequence[int]
    selection: Literal["balanced", "contested_first"] = "balanced"
    exploration: float = 0.0
    leader_margin: float | None = None
    prior_resolution: int | None = None
    prior_concentration: Sequence[float] | None = None

    def _wire(self) -> dict[str, Any]:
        stopping: dict[str, Any] = {"looks": [int(n) for n in self.looks]}
        if self.leader_margin is not None:
            stopping["leader_margin"] = float(self.leader_margin)
        concentration = (
            [1.0] * len(self.profiles)
            if self.prior_concentration is None
            else [float(a) for a in self.prior_concentration]
        )
        resolution = (
            max(8, len(self.profiles) + 2)
            if self.prior_resolution is None
            else self.prior_resolution
        )
        return {
            "label": self.label,
            "population": self.population,
            "participant_namespace": self.participant_namespace,
            "attributes": list(self.attributes),
            "profiles": [{"id": k, "levels": list(v)} for k, v in self.profiles.items()],
            "tasks": [[int(i) for i in task] for task in self.tasks],
            "tasks_per_participant": self.tasks_per_participant,
            "selection": {"kind": self.selection, "exploration": float(self.exploration)},
            "stopping": stopping,
            "prior": {"resolution": resolution, "concentration": concentration},
            "quantities": [q._wire() for q in self.quantities],
        }

    @property
    def identity(self) -> str:
        return _native.adaptive_choice_plan_identity(json.dumps(self._wire(), allow_nan=False))

    def requirement(
        self,
        *,
        sample_count: Literal["exact", "up_to_planned"] = "exact",
        representation: Literal["mean", "joint_draws"] = "mean",
    ) -> ArrivalRequirement:
        """Bind this experiment into a prospective candidate.

        ``joint_draws`` delivers the exact posterior over the weight grid, aligned across
        profiles; ``mean`` delivers its profile means. ``sample_count="up_to_planned"`` admits a
        replayed early stop at a declared look; the planned count is the last look.
        """
        from .repair import ArrivalRequirement

        return ArrivalRequirement(
            protocol_identity=self.identity,
            quantities=tuple(self.quantities),
            representation=representation,
            sample_count=sample_count,
        )


@dataclass(frozen=True, slots=True)
class ChoiceResponse:
    """One presented task and the profile index chosen from it.

    ``selection`` maps each task index the rule could have shown to its probability. It is
    required when the plan randomizes and optional for a deterministic rule.
    """

    participant: str
    position: int
    task: int
    chosen: int
    selection: Mapping[int, float] | None = None


@dataclass(frozen=True, slots=True)
class AdaptiveChoiceLog:
    """Participants in enrolment order and each of their task responses, in presentation order."""

    participants: Sequence[str]
    responses: Sequence[ChoiceResponse]

    def to_bytes(self) -> bytes:
        rows = []
        for r in self.responses:
            row: dict[str, Any] = {
                "participant": r.participant,
                "position": r.position,
                "task": r.task,
                "chosen": r.chosen,
            }
            if r.selection is not None:
                row["selection"] = [
                    {"task": int(t), "probability": float(p)}
                    for t, p in sorted(r.selection.items())
                ]
            rows.append(row)
        wire = {"participants": list(self.participants), "rows": rows}
        return json.dumps(wire, allow_nan=False, separators=(",", ":")).encode()


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaptiveChoiceArrivedStudy:
    """Delivered task and response log with its independently retained byte identity."""

    plan: AdaptiveChoicePlan
    artifact: bytes
    retained_artifact: str

    @classmethod
    def from_log(
        cls, plan: AdaptiveChoicePlan, log: AdaptiveChoiceLog
    ) -> AdaptiveChoiceArrivedStudy:
        """Serialize a log and retain its identity; the host should keep that identity itself."""
        from .artifacts import artifact_identity

        data = log.to_bytes()
        return cls(plan=plan, artifact=data, retained_artifact=artifact_identity(data))


@dataclass(frozen=True, slots=True)
class ArrivalResult:
    """Original checked atom masses, mean, source lineage and point-only status."""

    identity: str
    _report: str
    _artifact: bytes

    @property
    def mean(self) -> float | None:
        value = json.loads(self._report)["result"]["mean"]
        return None if value is None else float(value)

    @property
    def proposal_identity(self) -> str:
        return str(json.loads(self._report)["result"]["proposal_identity"])

    def to_dict(self) -> dict[str, Any]:
        return dict(json.loads(self._report)["result"])

    @artifact_export
    def export(self) -> ExportedArtifact:
        return artifact_from_receipt(self, self._artifact)


@dataclass(frozen=True, slots=True)
class ArrivalDecision:
    """Decision recomputed from evidence checked against its original proposal."""

    active: ArrivalResult | None
    control: ArrivalResult | None
    contrast: float | None
    contrast_program: PropagationChain | None
    decision: Decision
    _receipt: bytes | None = None
    _observations: tuple[str, ...] | None = None

    @property
    def observation_ids(self) -> tuple[str, ...] | None:
        """Ledger identities of the response rows the replay authenticated, when the producer
        is an adaptive choice experiment; ``None`` for every other producer."""
        return self._observations

    @property
    def currentness(self) -> str:
        """Artifact replay does not establish that the source is current."""
        return "not_checked"

    @artifact_export
    def export(self) -> ExportedArtifact:
        """Export the checked join, including the original producer artifacts."""
        if self._receipt is None:
            raise CausalValueError("recompute the arrived study to produce a checked receipt")
        return artifact_from_receipt(self, self._receipt)


def _check_cancelled(execution: Execution) -> None:
    if execution.cancel is not None and execution.cancel.is_cancelled():
        raise CausalCancelledError("proposal arrival cancelled")


def _replayed_mean(metadata: dict[str, Any]) -> MeanSource:
    from .joint_distribution import ScientificQuantity
    from .results.sources import MeanSource

    return MeanSource(
        coordinates=tuple(ScientificQuantity._from_wire(q) for q in metadata["coordinates"]),
        means=tuple(metadata["means"]),
        provider_id=metadata["provider_id"],
        snapshot_id=metadata["snapshot_id"],
        causal_contract_id=metadata["causal_contract_id"],
        rng_id=metadata["rng_id"],
        evidence=tuple(metadata["evidence"]),
    )


def _replayed_source(metadata: dict[str, Any]) -> Any:
    if "law_bytes" not in metadata:
        return _replayed_mean(metadata)
    from .joint_distribution import JointDistributionArtifact

    native = _native.JointDistributionArtifact.load(
        bytes(metadata["law_bytes"]), json.dumps(metadata["identity"])
    )
    return JointDistributionArtifact._from_native(native)


def _recompute_longitudinal_decision(
    candidate_id: str,
    study: LongitudinalArrivedStudy,
    contract: Contract,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    execution: Execution | None,
) -> ArrivalDecision:
    from .decision import Contract, Decision

    if not isinstance(study.plan, LongitudinalArrivalPlan) or not isinstance(contract, Contract):
        raise CausalTypeError("longitudinal arrival needs a plan and decision.Contract")
    policy = resolve_execution(execution)
    _check_cancelled(policy)
    delivery = {
        "candidate_id": candidate_id,
        "plan": study.plan._wire(),
        "retained_artifact_identity": study.retained_artifact,
    }
    report, artifact, metadata = policy._call(
        _native.checked_longitudinal_proposal_arrival_decision,
        repair_artifact,
        ranking_artifact,
        container_bytes(study.artifact),
        json.dumps(delivery, allow_nan=False),
        expected_proposal,
        json.dumps(contract._wire(), allow_nan=False),
        policy.seed,
    )
    _check_cancelled(policy)
    source = _replayed_source(json.loads(metadata))
    return ArrivalDecision(
        None, None, None, None, Decision(contract, source, json.loads(report)), bytes(artifact)
    )


def _recompute_adaptive_choice_decision(
    candidate_id: str,
    study: AdaptiveChoiceArrivedStudy,
    contract: Contract,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    execution: Execution | None,
) -> ArrivalDecision:
    from .decision import Contract, Decision

    if not isinstance(study.plan, AdaptiveChoicePlan) or not isinstance(contract, Contract):
        raise CausalTypeError(
            "adaptive choice arrival needs an AdaptiveChoicePlan and decision.Contract"
        )
    policy = resolve_execution(execution)
    _check_cancelled(policy)
    ordinary = contract._ordinary()
    delivery = {
        "candidate_id": candidate_id,
        "plan": study.plan._wire(),
        "retained_artifact_identity": study.retained_artifact,
    }
    report, artifact, metadata = policy._call(
        _native.checked_adaptive_choice_proposal_arrival_decision,
        repair_artifact,
        ranking_artifact,
        container_bytes(study.artifact),
        json.dumps(delivery, allow_nan=False),
        expected_proposal,
        json.dumps(ordinary._wire(), allow_nan=False),
        policy.seed,
    )
    _check_cancelled(policy)
    replayed = json.loads(metadata)
    source = _replayed_source(replayed)
    result = Decision(
        ordinary, source, json.loads(report), declared=None if ordinary is contract else contract
    )
    return ArrivalDecision(
        None,
        None,
        None,
        None,
        result,
        bytes(artifact),
        tuple(replayed["observations"]),
    )


def _recompute_adaptive_decision(
    candidate_id: str,
    study: AdaptiveArrivedStudy,
    contract: Contract,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    execution: Execution | None,
) -> ArrivalDecision:
    from .decision import Contract, Decision
    from .results.sources import MeanSource

    if not isinstance(study.plan, AdaptiveArrivalPlan) or not isinstance(contract, Contract):
        raise CausalTypeError("adaptive arrival needs an AdaptiveArrivalPlan and decision.Contract")
    policy = resolve_execution(execution)
    _check_cancelled(policy)
    ordinary = contract._ordinary()
    delivery = {
        "candidate_id": candidate_id,
        "plan": study.plan._wire(),
        "retained_artifact_identity": study.retained_artifact,
        "monitoring_identity": study.monitoring_identity,
        "source_identity": study.source_identity,
    }
    report, artifact, metadata = policy._call(
        _native.checked_adaptive_proposal_arrival_decision,
        repair_artifact,
        ranking_artifact,
        container_bytes(study.artifact),
        json.dumps(delivery, allow_nan=False),
        expected_proposal,
        json.dumps(ordinary._wire(), allow_nan=False),
        policy.seed,
    )
    _check_cancelled(policy)
    source = _replayed_source(json.loads(metadata))
    result = Decision(
        ordinary, source, json.loads(report), declared=None if ordinary is contract else contract
    )
    contrast = None
    if study.plan.include_contrast:
        if isinstance(source, MeanSource):
            contrast = source.means[0]
        else:
            contrast = source.mean(len(source.identity.quantities) - 1)
    return ArrivalDecision(None, None, contrast, None, result, bytes(artifact))


def _recompute_decision(
    bundle: ProposalBundle,
    candidate_id: str,
    study: ArrivedStudy,
    contract: Contract,
    failure: HedgeContract,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    execution: Execution | None,
) -> ArrivalDecision:
    from . import design, propagation_chain
    from .artifacts import artifact_identity
    from .decision import Contract, Decision
    from .outcomes import require_success
    from .repair import HedgeContract
    from .results.sources import MeanSource

    policy = resolve_execution(execution)

    def completed(fraction: float, stage: str, **payload: str) -> None:
        _check_cancelled(policy)
        name = f"proposal_arrival.{stage}"
        policy._report_stage(name, payload)
        policy._report_progress(fraction, name)
        _check_cancelled(policy)

    _check_cancelled(policy)
    if not isinstance(study, ArrivedStudy) or not isinstance(contract, Contract):
        raise CausalTypeError("recompute_decision needs an ArrivedStudy and a decision.Contract")
    if not isinstance(study.catalog, EvidenceCatalog):
        raise CausalTypeError("the delivered trial needs an EvidenceCatalog")
    study = replace(
        study,
        catalog=deepcopy(study.catalog),
        arrived_laws=tuple(study.arrived_laws),
        base_laws=tuple(study.base_laws),
    )
    receipt = bundle.proposal(candidate_id)
    if not isinstance(failure, HedgeContract) or receipt.base_failure.family != "hedge":
        raise CausalUnsupportedError(
            "recompute_decision requires a direct randomized hedge proposal",
            reason_code="route_not_supported",
        )
    if (
        receipt.base_failure.contract != failure.contract_id
        or failure.graph.nodes() != study.graph.nodes()
    ):
        raise CausalValueError("the hedge contract differs from the proposed trial")
    _native.require_arrival_variable_schema(repair_artifact, failure.graph.nodes())
    if contract.identity != receipt.decision.contract_identity:
        raise CausalValueError("the decision contract differs from the proposal's valuation")

    ranking = require_success(
        design.consume(
            ranking_artifact,
            expected_identity=design.Expectation(
                artifact_identity=receipt.ranking_digest,
                decision_contract_identity=contract.identity,
            ),
            retained_identity=_retained.ADMITTED,
        )
    )
    state = ranking.decision_state
    if state is None:
        raise CausalValueError("the ranking must retain the decision state quantity")
    units = next(
        (
            variable.unit
            for environment in study.catalog.environments
            if environment.identity == failure.population
            for variable in environment.variables
            if variable.name == failure.outcome
        ),
        None,
    )
    if units is None or units != state.units:
        raise CausalValueError("the trial outcome units must match the retained decision state")
    coordinate = failure.trial_contrast_quantity(outcome_units=units)
    if (
        replace(state, variable_name=coordinate.variable_name) != coordinate
        or contract.target_population != failure.population
        or contract.horizon != 0
    ):
        raise CausalValueError(
            "the decision state is not the proposed trial's static mean contrast"
        )

    def arm(level: float) -> ArrivalResult:
        return _estimate(
            repair_artifact,
            ranking_artifact,
            candidate_id,
            replace(study, assignment={failure.treatment: level}),
            bundle.identity,
            policy,
        )

    completed(0.25, "validated", proposal_identity=bundle.identity)
    active, control = arm(1.0), arm(0.0)
    active_mean, control_mean = active.mean, control.mean
    if active_mean is None or control_mean is None:
        raise CausalValueError("the arrived arms must each have one checked outcome mean")
    completed(0.5, "estimated", active_identity=active.identity, control_identity=control.identity)
    contrast_program = require_success(
        propagation_chain.propagate(
            [
                propagation_chain.point(active.identity, active_mean),
                propagation_chain.point(control.identity, control_mean),
            ],
            [
                propagation_chain.binary(
                    "contrast",
                    "derived_quantity",
                    [active.identity, control.identity],
                    "difference",
                )
            ],
            output="contrast",
            reading="point",
            execution=policy,
        )
    )
    contrast = contrast_program.answer.value("mean")
    completed(0.75, "contrast", program_identity=contrast_program.identity)
    ordinary = contract._ordinary()
    active_bytes, control_bytes = bytes(active.export()), bytes(control.export())
    report, joined, metadata_json = policy._call(
        _native.checked_proposal_arrival_decision,
        active_bytes,
        control_bytes,
        artifact_identity(active_bytes),
        artifact_identity(control_bytes),
        bundle.identity,
        json.dumps(ordinary._wire(), allow_nan=False),
        policy.seed,
    )
    metadata = json.loads(metadata_json)
    source = MeanSource(
        coordinates=(state,),
        means=(contrast,),
        provider_id=metadata["provider_id"],
        snapshot_id=metadata["snapshot_id"],
        causal_contract_id=metadata["causal_contract_id"],
        rng_id=metadata["rng_id"],
        evidence=(active.identity, control.identity),
    )
    result = Decision(
        ordinary, source, json.loads(report), declared=None if ordinary is contract else contract
    )
    completed(1.0, "decision", decision_identity=contract.identity)
    return ArrivalDecision(active, control, contrast, contrast_program, result, bytes(joined))


def _estimate(
    repair_artifact: bytes,
    ranking_artifact: bytes,
    candidate_id: str,
    study: ArrivedStudy,
    expected_proposal: str,
    execution: Execution | None,
) -> ArrivalResult:
    repair_artifact = container_bytes(repair_artifact)
    ranking_artifact = container_bytes(ranking_artifact)
    if not isinstance(study, ArrivedStudy):
        raise CausalTypeError("study must be an ArrivedStudy")
    if not isinstance(study.graph, Admg) or not isinstance(study.catalog, EvidenceCatalog):
        raise CausalTypeError("ArrivedStudy requires Admg and EvidenceCatalog")
    if len(study.arrived_laws) > 64 or len(study.base_laws) > 64:
        raise CausalValueError(
            _reason_details.proposal_arrival.BOUNDS_EXCEEDED, reason_code="route_not_supported"
        )
    names = study.graph.nodes()
    if len(names) > 12:
        raise CausalValueError(
            _reason_details.proposal_arrival.BOUNDS_EXCEEDED, reason_code="route_not_supported"
        )
    if any(name not in names for name in study.assignment):
        raise CausalValueError(
            _reason_details.proposal_arrival.ASSIGNMENT_MISMATCH, reason_code="invalid_argument"
        )
    request = {
        "repair_artifact": [],
        "ranking_artifact": [],
        "candidate_id": candidate_id,
        "catalog": {"environments": [], "regimes": [], "bindings": [], "target_sampling": None},
        "base_laws": [],
        "arrived_laws": [],
        "assignment": [
            (names.index(name), {"float64": float(value)})
            for name, value in study.assignment.items()
        ],
        "operations": study.operations,
        "depth": study.depth,
        "support_rows": study.support_rows,
        "independent_fixed_assignment": study.independent_fixed_assignment,
    }
    execution = resolve_execution(execution)
    _check_cancelled(execution)
    try:
        report, artifact = execution._call(
            _native.estimate_proposal_arrival,
            study.graph,
            study.catalog,
            list(study.base_laws),
            list(study.arrived_laws),
            repair_artifact,
            ranking_artifact,
            json.dumps(request, allow_nan=False),
            execution.seed,
        )
    except CausalError as error:
        if not getattr(error, "_antecedent_operational_callback", False):
            _check_cancelled(execution)
        raise
    _check_cancelled(execution)
    value = ArrivalResult(str(json.loads(report)["identity"]), report, bytes(artifact))
    if value.proposal_identity != expected_proposal:
        raise CausalValueError(
            _reason_details.proposal_arrival.EXPECTED_PROPOSAL_MISMATCH,
            reason_code="invalid_argument",
        )
    return value


def consume_arrival(
    data: bytes,
    *,
    expected_proposal: str,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> ArrivalResult:
    """Replay original consumers and actual raw count providers in a fresh process."""
    _retained.admit(
        data,
        retained_identity,
        "antecedent.proposal_arrival.consume_arrival",
        "antecedent.proposal_arrival.consume_arrival(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=True,
    )
    data = container_bytes(data)
    if not isinstance(data, bytes):
        raise CausalTypeError("data must be bytes from ArrivalResult.export()")
    if len(data) > 32 * 1024 * 1024:
        raise CausalValueError(
            _reason_details.proposal_arrival.BOUNDS_EXCEEDED, reason_code="route_not_supported"
        )
    execution = resolve_execution(execution)
    report = execution._call(
        _native.consume_proposal_arrival, data, expected_proposal, execution.seed
    )
    return ArrivalResult(str(json.loads(report)["identity"]), report, data)


def consume_arrival_decision(
    data: bytes,
    *,
    expected_proposal: str,
    retained_identity: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay the original decision and both sources, bound to retained receipt bytes.

    This checks artifact integrity and producer replay; source currentness is not checked.
    """
    data = container_bytes(data)
    if len(data) > _MAX_CHECKED_ARRIVAL_BYTES:
        raise CausalResourceError("checked arrival receipt exceeds bounds")
    _retained.admit(
        data,
        retained_identity,
        "antecedent.proposal_arrival.consume_arrival_decision",
        "retain the identity of the original exported arrival decision bytes",
        bound=True,
    )
    policy = resolve_execution(execution)
    report, contract_json, metadata_json = policy._call(
        _native.consume_checked_proposal_arrival_decision,
        data,
        retained_identity,
        expected_proposal,
        policy.seed,
    )
    from .decision import Contract, Decision

    metadata = json.loads(metadata_json)
    contract = Contract._from_wire(json.loads(contract_json))
    return Decision(contract, _replayed_source(metadata), json.loads(report))


__all__ = [
    "AdaptiveArrivalPlan",
    "AdaptiveArrivedStudy",
    "AdaptiveChoiceArrivedStudy",
    "AdaptiveChoiceLog",
    "AdaptiveChoicePlan",
    "ChoiceResponse",
    "LongitudinalArrivalPlan",
    "LongitudinalArrivedStudy",
    "ArrivalDecision",
    "ArrivedStudy",
    "ArrivalResult",
    "consume_arrival",
    "consume_arrival_decision",
]
