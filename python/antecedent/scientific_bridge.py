"""Typed bridges between scientific quantities.

A claim answers a question about one scientific quantity. A consumer often asks about another:
the construct a measurement stands for, the behavior a stated preference predicts, the terminal
outcome a surrogate tracks, the causal quantity a prediction approximates, the response a
parameter encodes, the utility an endpoint is scored against. The claim does not answer those
questions by being renamed. A bridge is the explicit, separately identified derivation that states
the extra assumptions under which the source answers the downstream question::

    from antecedent import scientific_bridge as sb
    from antecedent.joint_distribution import ScientificQuantity

    surrogate = ScientificQuantity.outcome(
        "trial:biomarker", units="mmol_per_l", population="adults",
        regime="do(t=1)", functional="average_effect",
    )
    terminal = ScientificQuantity.outcome(
        "trial:survival", units="log_hazard", population="adults",
        regime="do(t=1)", functional="average_effect",
    )
    contract = sb.BridgeContract(
        kind="surrogate_terminal_outcome",
        source=surrogate, source_class="surrogate_endpoint",
        target=terminal, target_class="terminal_outcome",
        evidence_scope=sb.Scope("adults", "do(t=1)"),
        mapping=sb.TrialLevelMapping(
            trials=[(0.0, 0.1), (0.5, 0.5), (1.0, 0.9), (1.5, 1.5)],
            min_trials=4, min_r_squared=0.9,
        ),
        assumptions=[sb.Assumption(
            "validation", "surrogate_validation",
            "the surrogate is validated at the trial level", evidence="meta-analysis:ckd-2024",
        )],
    )
    bridge = sb.prepare_scientific_bridge(contract)
    claim = bridge.derive(sb.SourceClaim.declared("effect-on-biomarker", 0.8, surrogate))
    claim.answer.value               # 0.796: 0.06 + 0.92 * 0.8 from the trial-level line
    exported = claim.export("surrogate-bridge")
    again = antecedent.load(exported, expected=exported.expectation)

A bridge produces a *new* claim with its own identity (binding the contract, every declared
assumption and the source claim), its own provenance, and a receipt of what it did not establish.
The source claim is not modified. A bridge carries one mean. The interval of that mean
(:meth:`BridgedClaim.interval` with a ``level``) carries the source claim's declared
``standard_error`` through the mapping together with the mapping's own estimation uncertainty, and
is published only inside a measured design; with no ``level``, a posterior, a predictive law, an
identified set or a joint law the request is refused
(:meth:`BridgedClaim.interval`, :meth:`BridgedClaim.require_value_kind`).

A point source whose ``standard_error`` is declared, through a mapping that declares its
:class:`MappingUncertainty` and :class:`SourceDependence`, also carries the first-order propagated
variance of the bridged value (:attr:`BridgedClaim.propagated_variance`,
:meth:`BridgedClaim.propagated_uncertainty`), read as an ``uncalibrated_spread`` whose calibration
is not_measured and never as an interval. The claim ``value`` stays the plug-in value; the propagated
mean (bias-corrected when ``SourceClaim.nonlinear`` asks for the expectation of a ``square``) is
reported beside it. The dependence is never assumed: a declared uncertainty with no declared
dependence is refused ``scientific_bridge.source_dependence_missing``.

A bridge whose source is the aligned draws of a posterior or a predictive law
(:func:`prepare_distribution_bridge`) derives the same draw table with the bridged column in
place of the source column, row for row and with the table's alignment identity unchanged, so the
bridged column still pairs by index with every column it was sampled with::

    contract = sb.BridgeContract(
        kind="surrogate_terminal_outcome",
        source=surrogate, source_class="surrogate_endpoint",
        target=terminal, target_class="terminal_outcome",
        evidence_scope=sb.Scope("adults", "do(t=1)"),
        mapping=sb.AffineMapping(intercept=0.5, slope=2.0),
        mapping_uncertainty=sb.MappingUncertainty("calibration-fit", slope_variance=0.04),
        source_dependence=sb.SourceDependence.independent("disjoint-samples"),
        source_value="posterior", target_value="posterior",
        assumptions=[...],
    )
    bridged = sb.prepare_distribution_bridge(contract).derive(posterior_draws, seed=7)
    bridged.distribution()      # the aligned draws of the terminal outcome
    bridged.reading             # "uncalibrated_spread": an interval needs a measured coverage record

An affine map with uncertain coefficients draws them jointly from its declared
:class:`MappingUncertainty` and :class:`SourceDependence`; a trial-level line draws them from the
Student-t law of its least-squares fit; a measurement correction draws its rates. The source's
spread comes only from its draws and the mapping's only from the mapping, so neither is counted
twice. :meth:`BridgedDistribution.chain_stage` expresses every bridge as a measurement-mapping stage
of a propagation chain: an affine map or trial-level line reads its slope and intercept as inputs, a
predictive law adds the new trial's residual as an input of its own, and a measurement correction is
the guarded ratio of the source and the drawn sensitivity and specificity.

Every support check, mapping, identity and refusal is computed in Rust; this module builds the
declaration and presents the result. Refusals are :class:`ScientificBridgeRefusal` (a
:class:`~antecedent.errors.CausalUnsupportedError`) with a registered ``reason_code``, a
``scientific_bridge.*`` ``detail`` and a ``remedy``.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .decision import Contract, Decision
    from .evidence_ledger import EvidenceLedger
    from .joint_distribution import JointDistributionArtifact, ScientificQuantity

from . import _native, _retained
from ._artifact_protocol import (
    ArtifactExpectation,
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._deprecation import fields_deprecated
from ._freeze import thaw
from ._mean_binding import bind_mean_reading
from ._prepare_compiler import FamilyPreparation as _FamilyPreparation
from ._refusal import StructuredRefusal, raise_refusal
from ._scientific import ScientificResult
from ._validate import count as _count
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, native_controls, resolve_execution
from .measurement_models import MeasurementModel
from .outcomes import Answer, Outcome, outcome_operation

__all__ = [
    "prepare",
    "finite_joint_decision",
    "consume_finite_joint_decision",
    "joint_participant_decision",
    "consume_joint_participant_decision",
    "ParticipantComposition",
    "joint_participant_composition",
    "JointParticipantEvidenceBinding",
    "register_joint_participant_decision",
    "current_joint_participant_decision",
    "FiniteJointEvidenceBinding",
    "register_finite_joint_decision",
    "current_finite_joint_decision",
    "ASSUMPTION_KINDS",
    "BRIDGE_KINDS",
    "QUANTITY_CLASSES",
    "VALUE_KINDS",
    "AffineMapping",
    "Assumption",
    "BridgeContract",
    "BridgeExport",
    "BridgedClaim",
    "BridgedClaimInterval",
    "BridgedDistribution",
    "ChainStageParts",
    "ConsumedBridge",
    "ConsumedBridgeDistribution",
    "EstimandBridge",
    "ExposureSetting",
    "Freshness",
    "IdentityMapping",
    "MappingUncertainty",
    "MeasurementCorrection",
    "PreparedBridge",
    "PreparedDistributionBridge",
    "CompiledSamplingBridge",
    "CompiledBridgeImage",
    "PosteriorBridgeInterval",
    "BridgeIntervalDecision",
    "IndependentTrialStudy",
    "SharedValidationTrials",
    "TrialBridgeConfidenceInterval",
    "compile_trial_bridge_confidence_interval",
    "compile_posterior_bridge_interval",
    "IdentifiedSetSource",
    "IdentifiedSetImage",
    "JointOutcomeImage",
    "OutcomeMapTerm",
    "compile_identified_set_image",
    "compile_joint_outcome_image",
    "consume_bridge_image",
    "PropagatedUncertainty",
    "Scope",
    "ScientificBridgeRefusal",
    "SourceClaim",
    "SourceDependence",
    "TransportabilityPremise",
    "TrialFit",
    "TrialLevelMapping",
    "consume_scientific_bridge_artifact",
    "contract_identity",
    "prepare_distribution_bridge",
    "prepare_scientific_bridge",
]

#: The six bridge kinds.
BRIDGE_KINDS: tuple[str, ...] = (
    "latent_measured_outcome",
    "preference_realized_behavior",
    "surrogate_terminal_outcome",
    "predictive_causal_quantity",
    "parameter_intervention_response",
    "scientific_decision_utility",
)

#: What a quantity is, for the purpose of a bridge.
QUANTITY_CLASSES: tuple[str, ...] = (
    "latent_construct",
    "measured_outcome",
    "stated_preference",
    "realized_behavior",
    "surrogate_endpoint",
    "terminal_outcome",
    "predictive_quantity",
    "predictive_importance",
    "model_score",
    "causal_quantity",
    "model_parameter",
    "intervention_response",
    "scientific_endpoint",
    "decision_utility",
    "associational_quantity",
)

#: The kinds of declared assumption.
ASSUMPTION_KINDS: tuple[str, ...] = (
    "measurement_model",
    "behavioral_linkage",
    "surrogate_validation",
    "identification",
    "parameter_interpretation",
    "utility_mapping",
    "additional",
)

#: The kinds of object a value can be. They are not interchangeable.
VALUE_KINDS: tuple[str, ...] = (
    "mean",
    "predictive_law",
    "posterior",
    "identified_set",
    "joint_outcome_law",
    "estimator_sampling",
    "bootstrap",
)

_CLAIM_KINDS = (
    "point",
    "bounds",
    "mixture",
    "response",
    "policy_value",
    "refusal",
    "incomplete",
    "associational",
)
_NONLINEAR_MAPS = ("square", "exponential")
_DOMAIN_STATUSES = (
    "identified",
    "supported",
    "evaluated",
    "outside_scope",
    "contradicted",
    "unknown",
    "not_claimed",
)


BridgeKindsName = Literal[
    "latent_measured_outcome",
    "preference_realized_behavior",
    "surrogate_terminal_outcome",
    "predictive_causal_quantity",
    "parameter_intervention_response",
    "scientific_decision_utility",
]
QuantityClassesName = Literal[
    "latent_construct",
    "measured_outcome",
    "stated_preference",
    "realized_behavior",
    "surrogate_endpoint",
    "terminal_outcome",
    "predictive_quantity",
    "predictive_importance",
    "model_score",
    "causal_quantity",
    "model_parameter",
    "intervention_response",
    "scientific_endpoint",
    "decision_utility",
    "associational_quantity",
]
AssumptionKindsName = Literal[
    "measurement_model",
    "behavioral_linkage",
    "surrogate_validation",
    "identification",
    "parameter_interpretation",
    "utility_mapping",
    "additional",
]
ValueKindsName = Literal[
    "mean",
    "predictive_law",
    "posterior",
    "identified_set",
    "joint_outcome_law",
    "estimator_sampling",
    "bootstrap",
]
ClaimKindsName = Literal[
    "point",
    "bounds",
    "mixture",
    "response",
    "policy_value",
    "refusal",
    "incomplete",
    "associational",
]
DomainStatusesName = Literal[
    "identified",
    "supported",
    "evaluated",
    "outside_scope",
    "contradicted",
    "unknown",
    "limited",
    "not_claimed",
]


def finite_joint_decision(
    request: Mapping[str, Any],
    contract: Contract,
    *,
    bridge_receipt: bytes | None = None,
    bridge_retained: str | None = None,
    measurement_mapping: Mapping[str, Any] | None = None,
    execution: Execution | None = None,
) -> tuple[Decision, bytes]:
    """Evaluate an original decision on a declared finite joint posterior.

    ``request`` names ``populations``, ``target_population``, explicit
    ``iid_assumption``, ``missingness_assumption`` and, for multiple populations,
    ``transport_assumption``. Each ``variables`` item has ``id``, ``role`` and ordered
    ``levels``. Each ``rows`` item has ``population``, ``namespace``, ``key`` and a
    ``values`` list of level indices or None; a participant appears only once.
    ``hypotheses`` contains one complete joint table per hypothesis and population,
    in the variables' lexicographic level order; ``prior`` weights those hypotheses.
    Each projection gives ``variable``, ``level`` and the matching probability
    ``quantity`` wire, with functional ``probability=<level>``. The declaration's size is
    bounded only by the execution's memory limit, admission and composition work limit.

    Missing values are marginalized under the stated assumptions. When a measurement
    bridge receipt is supplied, its transport is replayed and its survey and calibration
    rows must match the joint source. The transport's binary error-rate invariance is
    checked in every hypothesis. Returned finite support rows are aligned hypotheses,
    not Monte Carlo draws, and the observational law is conditional on the declared model.
    Retain the identity of the returned bytes independently for fresh-process replay.
    """
    from .decision import Contract, Decision
    from .joint_distribution import JointDistributionArtifact

    if not isinstance(request, Mapping) or not isinstance(contract, Contract):
        raise CausalTypeError(
            "finite joint decision requires a request mapping and decision.Contract"
        )
    policy = resolve_execution(execution)
    ordinary = contract._ordinary()
    supplied = None if bridge_receipt is None else container_bytes(bridge_receipt)
    mapping_json = None if measurement_mapping is None else _dumps(measurement_mapping)
    report, original, source, receipt = policy._call(
        _native.finite_joint_decision_produce,
        _dumps(request),
        _dumps(ordinary._wire()),
        policy.seed,
        supplied,
        bridge_retained,
        mapping_json,
    )
    law = JointDistributionArtifact._from_native(source)
    result = Decision(
        ordinary, law, json.loads(report), declared=None if ordinary is contract else contract
    )
    return result, bytes(receipt)


def consume_finite_joint_decision(
    receipt: bytes,
    *,
    retained_identity: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay the original finite model, retained measurement chain and decision."""
    decision, _ = _replay_finite_joint(receipt, retained_identity, execution)
    return decision


def _replay_finite_joint(
    receipt: bytes,
    retained_identity: str,
    execution: Execution | None,
    *,
    with_evidence: bool = False,
) -> tuple[Decision, str | None]:
    from .decision import Contract, Decision
    from .joint_distribution import JointDistributionArtifact

    data = container_bytes(receipt)
    policy = resolve_execution(execution)
    report, contract_json, source, evidence = policy._call(
        _native.finite_joint_decision_consume,
        data,
        retained_identity,
        policy.seed,
        with_evidence=with_evidence,
    )
    decision = Decision(
        Contract._from_wire(json.loads(contract_json)),
        JointDistributionArtifact._from_native(source),
        json.loads(report),
    )
    return decision, evidence


@dataclass(frozen=True, slots=True)
class FiniteJointEvidenceBinding:
    """Retained receipt and ledger result for one set of upstream evidence sources."""

    receipt: str
    sources: tuple[tuple[str, str], ...]
    result: str
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "receipt": self.receipt,
            "sources": dict(self.sources),
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, wire: Mapping[str, Any]) -> FiniteJointEvidenceBinding:
        if (
            set(wire) != {"version", "receipt", "sources", "result"}
            or type(wire["version"]) is not int
            or wire["version"] != 1
            or not isinstance(wire["receipt"], str)
            or not isinstance(wire["result"], str)
        ):
            raise CausalValueError("invalid finite joint evidence binding")
        return cls(wire["receipt"], _joint_source_items(wire["sources"]), wire["result"])

    @property
    def identity(self) -> str:
        """Identity to retain independently of this binding."""
        return hashlib.sha256(
            b"antecedent.finite_joint_evidence.v1\0" + _dumps(self.to_dict()).encode()
        ).hexdigest()


def _joint_source_items(sources: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    if not isinstance(sources, Mapping) or any(
        not isinstance(role, str) or not isinstance(source, str) for role, source in sources.items()
    ):
        raise CausalTypeError("finite joint sources must map evidence roles to ledger source IDs")
    return tuple(sorted(sources.items()))


def _check_joint_evidence_sources(
    ledger: EvidenceLedger,
    sources: dict[str, str],
    evidence: str | None,
) -> None:
    if evidence is None:
        raise CausalValueError("finite joint replay did not provide evidence membership")
    checked = json.loads(evidence)
    members = checked["membership"]
    transport = checked["transport_identity"]
    roles = set(members)
    if transport is not None:
        roles.add("transport")
    if set(sources) != roles:
        raise CausalValueError("ledger source roles differ from the replayed joint evidence")
    records = {record.id: record for record in ledger.sources}
    for role, ids in members.items():
        source = records.get(sources[role])
        if source is None or not ledger._handle.source_matches_original(
            source.id, source.label, source.kind, ids
        ):
            raise CausalValueError(
                f"{role} ledger membership differs from the replayed joint evidence"
            )
    if transport is not None and not ledger._handle.source_matches_transform(
        sources["transport"], sources["calibration"], transport
    ):
        raise CausalValueError(
            "transport ledger lineage differs from the replayed calibration transform"
        )


def register_finite_joint_decision(
    ledger: EvidenceLedger,
    receipt: bytes,
    *,
    retained_identity: str,
    sources: Mapping[str, str],
    execution: Execution | None = None,
) -> FiniteJointEvidenceBinding:
    """Link an independently retained decision to its existing upstream ledger sources."""
    from .evidence_ledger import EvidenceLedger

    if not isinstance(ledger, EvidenceLedger):
        raise CausalTypeError("finite joint registration needs an EvidenceLedger")
    items = _joint_source_items(sources)
    _, evidence = _replay_finite_joint(receipt, retained_identity, execution, with_evidence=True)
    _check_joint_evidence_sources(ledger, dict(items), evidence)
    label = "finite-joint-decision-v1:" + retained_identity
    dependencies = sorted(set(dict(items).values()))
    matches = [record for record in ledger.results if record.label == label]
    if matches:
        if (
            len(matches) != 1
            or not ledger._handle.result_matches_repeated_sources(
                matches[0].id, label, dependencies
            )
            or ledger.standing(matches[0].id) != "still_valid"
        ):
            raise CausalValueError(
                "finite joint ledger registration differs or is no longer current"
            )
        result = matches[0].id
    else:
        result = ledger.repeat_observations(label, dependencies, "decision")
    return FiniteJointEvidenceBinding(retained_identity, items, result)


def current_finite_joint_decision(
    ledger: EvidenceLedger,
    binding: FiniteJointEvidenceBinding,
    receipt: bytes,
    *,
    retained_binding: str,
    expected_head: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay the decision under a separately retained binding and trusted ledger head."""
    from .evidence_ledger import EvidenceLedger

    if not isinstance(ledger, EvidenceLedger) or not isinstance(
        binding, FiniteJointEvidenceBinding
    ):
        raise CausalTypeError("finite joint current use needs an EvidenceLedger and binding")
    sources = dict(binding.sources)
    if (
        binding.version != 1
        or binding.sources != _joint_source_items(sources)
        or binding.identity != retained_binding
    ):
        raise CausalValueError("finite joint ledger binding differs from the retained identity")
    if ledger.head != expected_head:
        raise CausalValueError("ledger head differs from the trusted current revision")
    label = "finite-joint-decision-v1:" + binding.receipt
    if not ledger._handle.result_matches_repeated_sources(
        binding.result, label, sorted(set(sources.values()))
    ):
        raise CausalValueError("finite joint binding does not match the ledger result lineage")
    if ledger.standing(binding.result) != "still_valid":
        raise CausalValueError("finite joint evidence is no longer current in the ledger")
    decision, evidence = _replay_finite_joint(
        receipt, binding.receipt, execution, with_evidence=True
    )
    _check_joint_evidence_sources(ledger, sources, evidence)
    if ledger.head != expected_head:
        raise CausalValueError("ledger head changed during current-use check")
    return decision


@dataclass(frozen=True)
class ParticipantComposition:
    """How evidence sources were merged into participants before the likelihood was formed."""

    participants: int
    contributions: int
    overlaps: tuple[tuple[str, str, int], ...]


def _composition(text: str) -> ParticipantComposition:
    body = json.loads(text)
    return ParticipantComposition(
        participants=int(body["participants"]),
        contributions=int(body["contributions"]),
        overlaps=tuple((o["first"], o["second"], int(o["shared"])) for o in body["overlaps"]),
    )


def joint_participant_decision(
    request: Mapping[str, Any],
    contract: Contract,
    *,
    execution: Execution | None = None,
) -> tuple[Decision, bytes]:
    """Evaluate an original decision on an exact joint posterior over mixed evidence.

    ``request`` declares ``fields`` (``kind`` ``categorical`` with ordered ``levels``, or
    ``gaussian`` with ``units``), ``sources`` and a ``support`` of retained prior draws or an
    exactly weighted grid. Each support point gives its continuous ``parameters``, the joint
    ``cells`` of the categorical fields in lexicographic order, and for every Gaussian field a
    ``[mean, sd]`` pair per cell. ``prior`` weights the points. Optionally a ``hierarchy``
    names exchangeable ``groups``, an ``exchangeability_assumption`` and, for each
    hyperparameter point, a ``population`` law over support points; the ``prior`` then weights
    the hyperparameter points and the delivered rows are (hyperparameter, support point) pairs
    for ``target_group``, or for a new group when none is named.

    Each source names its ``family`` (``measurement_survey``, ``behavioural_log``,
    ``trial_arm``, ``choice_responses`` or ``validation_sample``), identity ``namespace``,
    the model ``fields`` it records and its ``rows`` (``key``, optional ``group``, ``values``).
    The evidence ledger decides participant overlap by stable identity. With
    ``composition="joint_participants"`` a participant seen by several sources contributes one
    joint likelihood term; ``"independent_sources"`` refuses whenever sources share
    participants. Sources in different namespaces need a ``disjoint_assumption``. A participant
    row that disagrees across sources, a group that is not declared, a hierarchy without an
    exchangeability assumption and an unsupported field kind are refused.

    Gaussian fields are conditionally independent given the categorical cell: a participant's
    observed measurements multiply their per-cell densities. Categorical levels are JSON
    integers; a value written ``1.0`` is read as a measurement and refused as an observed level
    outside the declared variable.

    Projections read ``level`` probabilities of categorical fields, ``mean`` of Gaussian
    fields or declared ``parameter`` values; every aligned row carries the values of one
    support point, so nonlinear utilities use their joint uncertainty. The posterior is exact
    given the declared model and makes no calibration claim. Retain the identity of the
    returned receipt independently for fresh-process replay;
    :func:`joint_participant_composition` reads how participants were merged and
    :func:`register_joint_participant_decision` binds the receipt to the evidence ledger.
    """
    from .decision import Contract, Decision
    from .joint_distribution import JointDistributionArtifact

    if not isinstance(request, Mapping) or not isinstance(contract, Contract):
        raise CausalTypeError(
            "joint participant decision requires a request mapping and decision.Contract"
        )
    policy = resolve_execution(execution)
    ordinary = contract._ordinary()
    report, _, source, receipt, _composition_text = policy._call(
        _native.joint_participant_decision_produce,
        _dumps(request),
        _dumps(ordinary._wire()),
        policy.seed,
    )
    law = JointDistributionArtifact._from_native(source)
    result = Decision(
        ordinary, law, json.loads(report), declared=None if ordinary is contract else contract
    )
    return result, bytes(receipt)


def _replay_joint_participant(
    receipt: bytes,
    retained_identity: str,
    execution: Execution | None,
    *,
    with_evidence: bool = False,
) -> tuple[Decision, ParticipantComposition, str | None]:
    from .decision import Contract, Decision
    from .joint_distribution import JointDistributionArtifact

    data = container_bytes(receipt)
    policy = resolve_execution(execution)
    report, contract_json, source, composition, evidence = policy._call(
        _native.joint_participant_decision_consume,
        data,
        retained_identity,
        policy.seed,
        with_evidence=with_evidence,
    )
    decision = Decision(
        Contract._from_wire(json.loads(contract_json)),
        JointDistributionArtifact._from_native(source),
        json.loads(report),
    )
    return decision, _composition(composition), evidence


def consume_joint_participant_decision(
    receipt: bytes,
    *,
    retained_identity: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay sources, participant composition, joint posterior and decision from a receipt."""
    decision, _, _ = _replay_joint_participant(receipt, retained_identity, execution)
    return decision


def joint_participant_composition(
    receipt: bytes,
    *,
    retained_identity: str,
    execution: Execution | None = None,
) -> ParticipantComposition:
    """Replay a retained receipt and read how its sources were merged into participants."""
    _, composition, _ = _replay_joint_participant(receipt, retained_identity, execution)
    return composition


@dataclass(frozen=True, slots=True)
class JointParticipantEvidenceBinding:
    """Retained receipt and ledger result for the sources of one joint participant decision."""

    receipt: str
    sources: tuple[tuple[str, str], ...]
    result: str
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "receipt": self.receipt,
            "sources": dict(self.sources),
            "result": self.result,
        }

    @classmethod
    def from_dict(cls, wire: Mapping[str, Any]) -> JointParticipantEvidenceBinding:
        if (
            set(wire) != {"version", "receipt", "sources", "result"}
            or type(wire["version"]) is not int
            or wire["version"] != 1
            or not isinstance(wire["receipt"], str)
            or not isinstance(wire["result"], str)
        ):
            raise CausalValueError("invalid joint participant evidence binding")
        return cls(wire["receipt"], _joint_source_items(wire["sources"]), wire["result"])

    @property
    def identity(self) -> str:
        """Identity to retain independently of this binding."""
        return hashlib.sha256(
            b"antecedent.joint_participant_evidence.v1\0" + _dumps(self.to_dict()).encode()
        ).hexdigest()


def register_joint_participant_decision(
    ledger: EvidenceLedger,
    receipt: bytes,
    *,
    retained_identity: str,
    sources: Mapping[str, str],
    execution: Execution | None = None,
) -> JointParticipantEvidenceBinding:
    """Link a retained decision to the ledger sources that hold its participants.

    ``sources`` maps every source ``id`` of the declaration to the ledger source whose
    observations are exactly that source's participant keys in its namespace.
    """
    from .evidence_ledger import EvidenceLedger

    if not isinstance(ledger, EvidenceLedger):
        raise CausalTypeError("joint participant registration needs an EvidenceLedger")
    items = _joint_source_items(sources)
    _, _, evidence = _replay_joint_participant(
        receipt, retained_identity, execution, with_evidence=True
    )
    _check_joint_evidence_sources(ledger, dict(items), evidence)
    label = "joint-participant-decision-v1:" + retained_identity
    dependencies = sorted(set(dict(items).values()))
    matches = [record for record in ledger.results if record.label == label]
    if matches:
        if (
            len(matches) != 1
            or not ledger._handle.result_matches_repeated_sources(
                matches[0].id, label, dependencies
            )
            or ledger.standing(matches[0].id) != "still_valid"
        ):
            raise CausalValueError(
                "joint participant ledger registration differs or is no longer current"
            )
        result = matches[0].id
    else:
        result = ledger.repeat_observations(label, dependencies, "decision")
    return JointParticipantEvidenceBinding(retained_identity, items, result)


def current_joint_participant_decision(
    ledger: EvidenceLedger,
    binding: JointParticipantEvidenceBinding,
    receipt: bytes,
    *,
    retained_binding: str,
    expected_head: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay the decision under a separately retained binding and trusted ledger head."""
    from .evidence_ledger import EvidenceLedger

    if not isinstance(ledger, EvidenceLedger) or not isinstance(
        binding, JointParticipantEvidenceBinding
    ):
        raise CausalTypeError("joint participant current use needs an EvidenceLedger and binding")
    sources = dict(binding.sources)
    if (
        binding.version != 1
        or binding.sources != _joint_source_items(sources)
        or binding.identity != retained_binding
    ):
        raise CausalValueError(
            "joint participant ledger binding differs from the retained identity"
        )
    if ledger.head != expected_head:
        raise CausalValueError("ledger head differs from the trusted current revision")
    label = "joint-participant-decision-v1:" + binding.receipt
    if not ledger._handle.result_matches_repeated_sources(
        binding.result, label, sorted(set(sources.values()))
    ):
        raise CausalValueError("joint participant binding does not match the ledger result lineage")
    if ledger.standing(binding.result) != "still_valid":
        raise CausalValueError("joint participant evidence is no longer current in the ledger")
    decision, _, evidence = _replay_joint_participant(
        receipt, binding.receipt, execution, with_evidence=True
    )
    _check_joint_evidence_sources(ledger, sources, evidence)
    if ledger.head != expected_head:
        raise CausalValueError("ledger head changed during current-use check")
    return decision


class ScientificBridgeRefusal(StructuredRefusal):
    """A typed refusal of the scientific-bridge route.

    A :class:`~antecedent.errors.CausalUnsupportedError` with a registered ``reason_code`` and a
    ``scientific_bridge.*`` ``detail``; ``remedy`` names the declaration or evidence that would
    support the request when one is known.
    """


# --------------------------------------------------------------------------- validation


def _choice(value: object, what: str, allowed: Sequence[str]) -> str:
    text = _name(value, what)
    if text not in allowed:
        raise CausalValueError(f"{what} must be one of {tuple(allowed)}, got {text!r}")
    return text


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise CausalTypeError(f"{what} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise CausalValueError(f"{what} must be finite")
    return number


def _dumps(value: object) -> str:
    return json.dumps(thaw(value), allow_nan=False, separators=(",", ":"))


def _digest(*parts: str) -> str:
    """A 64-hex identity of length-framed text parts (a declared, not a native, identity)."""
    framed = "".join(f"{len(part)}:{part}" for part in parts)
    return hashlib.sha256(framed.encode("utf-8")).hexdigest()


def _quantity_wire(quantity: Any, what: str) -> dict[str, Any]:
    needed = (
        "variable_id",
        "variable_name",
        "role",
        "units",
        "population_id",
        "regime_id",
        "horizon",
        "functional_id",
        "conditioning",
        "transform_id",
    )
    if any(not hasattr(quantity, attribute) for attribute in needed):
        raise CausalTypeError(
            f"{what} must be a ScientificQuantity (see antecedent.joint_distribution)"
        )
    return {
        "version": 1,
        "variable_id": str(quantity.variable_id),
        "variable_name": str(quantity.variable_name),
        "role": str(quantity.role),
        "units": str(quantity.units),
        "population_id": str(quantity.population_id),
        "regime_id": str(quantity.regime_id),
        "horizon": int(quantity.horizon),
        "functional_id": str(quantity.functional_id),
        "conditioning": [
            {"variable_id": str(c.variable_id), "value_id": str(c.value_id)}
            for c in quantity.conditioning
        ],
        "transform_id": str(quantity.transform_id),
    }


def _unwrap(pair: tuple[Any, str | None]) -> Any:
    value, refusal = pair
    raise_refusal(refusal, ScientificBridgeRefusal)
    return value


# --------------------------------------------------------------------------- declarations


@dataclass(frozen=True, slots=True)
class Scope:
    """A population and a regime."""

    population_id: str
    regime_id: str

    def __post_init__(self) -> None:
        _name(self.population_id, "population_id")
        _name(self.regime_id, "regime_id")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {"population_id": self.population_id, "regime_id": self.regime_id}


@dataclass(frozen=True, slots=True)
class Assumption:
    """One declared assumption of a bridge, with its own identity.

    ``kind`` is one of :data:`ASSUMPTION_KINDS`. Assumptions of the measurement-model,
    surrogate-validation, identification and utility-mapping kinds must name the ``evidence``
    (the study, model identity, identification or utility function) they rest on.
    """

    id: str
    kind: str
    statement: str
    evidence: str | None = None

    def __post_init__(self) -> None:
        _name(self.id, "id")
        _choice(self.kind, "kind", ASSUMPTION_KINDS)
        _name(self.statement, "statement")
        if self.evidence is not None:
            _name(self.evidence, "evidence")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "id": self.id,
            "kind": self.kind,
            "statement": self.statement,
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class TransportabilityPremise:
    """The premise under which a relation established in one scope is carried to another.

    A declaration, not a check: the derived claim carries it as an unresolved obligation.
    """

    id: str
    statement: str
    established_in: Scope
    applies_to: Scope
    evidence: str | None = None

    def __post_init__(self) -> None:
        _name(self.id, "id")
        _name(self.statement, "statement")
        if not isinstance(self.established_in, Scope) or not isinstance(self.applies_to, Scope):
            raise CausalTypeError("established_in and applies_to must be Scope values")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "id": self.id,
            "statement": self.statement,
            "established_in": self.established_in.to_wire(),
            "applies_to": self.applies_to.to_wire(),
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class IdentityMapping:
    """The value is unchanged; supported only where the assumptions make the target equal it."""

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {"kind": "identity"}


@dataclass(frozen=True, slots=True)
class AffineMapping:
    """A declared ``intercept + slope * value`` (exact for a mean)."""

    intercept: float
    slope: float

    def __post_init__(self) -> None:
        _number(self.intercept, "intercept")
        _number(self.slope, "slope")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "kind": "affine",
            "intercept": float(self.intercept),
            "slope": float(self.slope),
        }


@dataclass(frozen=True, slots=True)
class TrialLevelMapping:
    """The trial-level surrogate relationship, fitted by least squares inside the validated range.

    ``trials`` are ``(surrogate_effect, terminal_effect)`` pairs, one per validation trial;
    ``min_trials`` (at least three) and ``min_r_squared`` are the declared minimums the evidence
    must meet.
    """

    trials: Sequence[tuple[float, float]]
    min_trials: int
    min_r_squared: float

    def __post_init__(self) -> None:
        if isinstance(self.min_trials, bool) or not isinstance(self.min_trials, int):
            raise CausalTypeError("min_trials must be an integer")
        if self.min_trials < 0:
            raise CausalValueError("min_trials must be non-negative")
        _number(self.min_r_squared, "min_r_squared")
        pairs = [tuple(pair) for pair in self.trials]
        if any(len(pair) != 2 for pair in pairs):
            raise CausalValueError("each trial is a (surrogate_effect, terminal_effect) pair")
        for pair in pairs:
            _number(pair[0], "a surrogate effect")
            _number(pair[1], "a terminal effect")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "kind": "trial_level_linear",
            "trials": [[float(s), float(t)] for s, t in self.trials],
            "min_trials": _count(
                self.min_trials,
                "min_trials",
                minimum=0,
                maximum=2**64 - 1,
                reason_code="invalid_argument",
            ),
            "min_r_squared": float(self.min_r_squared),
        }


@dataclass(frozen=True, slots=True)
class MeasurementCorrection:
    """The binary-misclassification correction of a prevalence or risk by a measurement model."""

    model: MeasurementModel

    def __post_init__(self) -> None:
        if not isinstance(self.model, MeasurementModel):
            raise CausalTypeError("model must be a measurement_models.MeasurementModel")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {"kind": "measurement_correction", "model": self.model.to_wire()}


_MappingDeclaration = IdentityMapping | AffineMapping | TrialLevelMapping | MeasurementCorrection


@dataclass(frozen=True, slots=True)
class MappingUncertainty:
    """The variance of a declared affine map's coefficients, apart from the source estimate.

    A variance of zero states the coefficient exact. ``intercept_slope_covariance`` of zero
    declares the two estimators independent; a regression calibration usually has a negative one
    (about ``-mean(x) * slope_variance``). Its square must not exceed the product of the variances.
    """

    id: str
    intercept_variance: float = 0.0
    slope_variance: float = 0.0
    intercept_slope_covariance: float = 0.0

    def __post_init__(self) -> None:
        _name(self.id, "id")
        for label, value in (
            ("intercept_variance", self.intercept_variance),
            ("slope_variance", self.slope_variance),
        ):
            if _number(value, label) < 0:
                raise CausalValueError(f"{label} must be non-negative")
        _number(self.intercept_slope_covariance, "intercept_slope_covariance")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "id": self.id,
            "intercept_variance": float(self.intercept_variance),
            "slope_variance": float(self.slope_variance),
            "intercept_slope_covariance": float(self.intercept_slope_covariance),
        }

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> MappingUncertainty:
        """The declaration a native summary reports."""
        return cls(
            wire["id"],
            float(wire["intercept_variance"]),
            float(wire["slope_variance"]),
            float(wire["intercept_slope_covariance"]),
        )


@dataclass(frozen=True, slots=True)
class SourceDependence:
    """How the source estimate and the mapping share information.

    Independence is a declaration naming its evidence; ``slope_covariance`` is a different
    declaration that states a number, the covariance of the slope estimator and the source
    estimator. An absent dependence is not a declaration of independence.
    """

    kind: Literal["independent", "slope_covariance", "shared_trial_mean"]
    evidence: str
    covariance: float | None = None

    def __post_init__(self) -> None:
        _choice(self.kind, "kind", ("independent", "slope_covariance", "shared_trial_mean"))
        _name(self.evidence, "evidence")
        if self.kind == "slope_covariance":
            if self.covariance is None:
                raise CausalValueError("a slope covariance declares its value")
            _number(self.covariance, "covariance")
        elif self.covariance is not None:
            raise CausalValueError("only a slope_covariance declaration takes a covariance")

    @classmethod
    def independent(cls, evidence: str) -> SourceDependence:
        """The source estimate and the mapping's evidence are disjoint."""
        return cls("independent", evidence)

    @classmethod
    def shared_trial_mean(cls, evidence: str) -> SourceDependence:
        """Estimate the source mean and fit the mapping on identical resampled trials."""
        return cls("shared_trial_mean", evidence)

    @classmethod
    def slope_covariance(cls, covariance: float, evidence: str) -> SourceDependence:
        """The covariance of the slope estimator and the source estimator."""
        return cls("slope_covariance", evidence, covariance)

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        if self.kind in ("independent", "shared_trial_mean"):
            return {"kind": self.kind, "evidence": self.evidence}
        return {
            "kind": "slope_covariance",
            "covariance": float(self.covariance or 0.0),
            "evidence": self.evidence,
        }

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> SourceDependence:
        """The declaration a native summary reports."""
        if wire["kind"] == "independent":
            return cls.independent(wire["evidence"])
        if wire["kind"] == "shared_trial_mean":
            return cls.shared_trial_mean(wire["evidence"])
        return cls.slope_covariance(float(wire["covariance"]), wire["evidence"])


@dataclass(frozen=True, slots=True)
class ExposureSetting:
    """One side of an estimand bridge: population, window, dose, duration and exposure regime."""

    population_id: str
    time_start: str
    time_end: str
    dose: float
    dose_units: str
    duration: float
    duration_units: str
    exposure_regime: str

    def __post_init__(self) -> None:
        for label in (
            "population_id",
            "time_start",
            "time_end",
            "dose_units",
            "duration_units",
            "exposure_regime",
        ):
            _name(getattr(self, label), label)
        _number(self.dose, "dose")
        if _number(self.duration, "duration") < 0:
            raise CausalValueError("duration must be non-negative")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "population_id": self.population_id,
            "time_start": self.time_start,
            "time_end": self.time_end,
            "dose": float(self.dose),
            "dose_units": self.dose_units,
            "duration": float(self.duration),
            "duration_units": self.duration_units,
            "exposure_regime": self.exposure_regime,
        }

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> ExposureSetting:
        """The declaration a native summary reports."""
        return cls(
            wire["population_id"],
            wire["time_start"],
            wire["time_end"],
            float(wire["dose"]),
            wire["dose_units"],
            float(wire["duration"]),
            wire["duration_units"],
            wire["exposure_regime"],
        )


@dataclass(frozen=True, slots=True)
class EstimandBridge:
    """The translation of an experiment's estimand into the estimand the bridge answers.

    Recency and spend are differences of the target relative to the experiment; zero declares that
    they do not differ. The spend difference must equal the target dose minus the experiment dose.
    """

    id: str
    experiment_id: str
    experiment: ExposureSetting
    target: ExposureSetting
    recency_delta: float
    recency_units: str
    spend_delta: float
    spend_units: str

    def __post_init__(self) -> None:
        _name(self.id, "id")
        _name(self.experiment_id, "experiment_id")
        if not isinstance(self.experiment, ExposureSetting) or not isinstance(
            self.target, ExposureSetting
        ):
            raise CausalTypeError("experiment and target must be ExposureSetting values")
        _number(self.recency_delta, "recency_delta")
        _name(self.recency_units, "recency_units")
        _number(self.spend_delta, "spend_delta")
        _name(self.spend_units, "spend_units")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "id": self.id,
            "experiment_id": self.experiment_id,
            "experiment": self.experiment.to_wire(),
            "target": self.target.to_wire(),
            "recency_delta": float(self.recency_delta),
            "recency_units": self.recency_units,
            "spend_delta": float(self.spend_delta),
            "spend_units": self.spend_units,
        }

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> EstimandBridge:
        """The declaration a native summary reports."""
        return cls(
            wire["id"],
            wire["experiment_id"],
            ExposureSetting.from_wire(wire["experiment"]),
            ExposureSetting.from_wire(wire["target"]),
            float(wire["recency_delta"]),
            wire["recency_units"],
            float(wire["spend_delta"]),
            wire["spend_units"],
        )


def _extension(contract: Mapping[str, Any]) -> dict[str, Any]:
    """The extended declarations a native contract summary reports, as typed values."""
    return {
        "mapping_uncertainty": (
            None
            if contract.get("mapping_uncertainty") is None
            else MappingUncertainty.from_wire(contract["mapping_uncertainty"])
        ),
        "source_dependence": (
            None
            if contract.get("source_dependence") is None
            else SourceDependence.from_wire(contract["source_dependence"])
        ),
        "estimand_bridge": (
            None
            if contract.get("estimand_bridge") is None
            else EstimandBridge.from_wire(contract["estimand_bridge"])
        ),
    }


@dataclass(frozen=True, slots=True)
class BridgeContract:
    """What is bridged, under which declared assumptions, by which mapping, for which scope.

    ``source`` and ``target`` are :class:`~antecedent.joint_distribution.ScientificQuantity`
    values; ``source_class`` and ``target_class`` say what each is (:data:`QUANTITY_CLASSES`).
    ``evidence_scope`` is the population and regime the bridge's own evidence was established
    for; when it is not the claim's, ``transport`` must state the premise.
    """

    kind: BridgeKindsName
    source: Any
    source_class: QuantityClassesName
    target: Any
    target_class: QuantityClassesName
    evidence_scope: Scope
    mapping: _MappingDeclaration
    assumptions: Sequence[Assumption] = ()
    transport: TransportabilityPremise | None = None
    source_value: ValueKindsName = "mean"
    target_value: ValueKindsName = "mean"
    mapping_uncertainty: MappingUncertainty | None = None
    source_dependence: SourceDependence | None = None
    estimand_bridge: EstimandBridge | None = None

    def __post_init__(self) -> None:
        _choice(self.kind, "kind", BRIDGE_KINDS)
        _choice(self.source_class, "source_class", QUANTITY_CLASSES)
        _choice(self.target_class, "target_class", QUANTITY_CLASSES)
        _choice(self.source_value, "source_value", VALUE_KINDS)
        _choice(self.target_value, "target_value", VALUE_KINDS)
        if not isinstance(self.evidence_scope, Scope):
            raise CausalTypeError("evidence_scope must be a Scope")
        if not isinstance(
            self.mapping,
            (IdentityMapping, AffineMapping, TrialLevelMapping, MeasurementCorrection),
        ):
            raise CausalTypeError("mapping must be one of the mapping declarations")
        if any(not isinstance(a, Assumption) for a in self.assumptions):
            raise CausalTypeError("assumptions must contain Assumption values")
        if self.transport is not None and not isinstance(self.transport, TransportabilityPremise):
            raise CausalTypeError("transport must be a TransportabilityPremise or None")
        for label, value, expected in (
            ("mapping_uncertainty", self.mapping_uncertainty, MappingUncertainty),
            ("source_dependence", self.source_dependence, SourceDependence),
            ("estimand_bridge", self.estimand_bridge, EstimandBridge),
        ):
            if value is not None and not isinstance(value, expected):
                raise CausalTypeError(f"{label} must be a {expected.__name__} or None")
        _quantity_wire(self.source, "source")
        _quantity_wire(self.target, "target")

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads.

        The extended declarations are listed only where the contract makes them, so a contract
        that declares none reads exactly as before.
        """
        wire: dict[str, Any] = {
            "kind": self.kind,
            "source": {
                "quantity": _quantity_wire(self.source, "source"),
                "class": self.source_class,
            },
            "target": {
                "quantity": _quantity_wire(self.target, "target"),
                "class": self.target_class,
            },
            "source_value": self.source_value,
            "target_value": self.target_value,
            "evidence_scope": self.evidence_scope.to_wire(),
            "mapping": self.mapping.to_wire(),
            "assumptions": [a.to_wire() for a in self.assumptions],
            "transport": None if self.transport is None else self.transport.to_wire(),
        }
        if self.mapping_uncertainty is not None:
            wire["mapping_uncertainty"] = self.mapping_uncertainty.to_wire()
        if self.source_dependence is not None:
            wire["source_dependence"] = self.source_dependence.to_wire()
        if self.estimand_bridge is not None:
            wire["estimand_bridge"] = self.estimand_bridge.to_wire()
        return wire


@dataclass(frozen=True, slots=True)
class SourceClaim:
    """A source claim: one point value about one quantity, with the identities it carries.

    Use :meth:`declared` for a value the caller states (its identities are content digests of the
    label, value and quantity, labelled as declared). A claim from an executed analysis supplies
    its own ``claim_id`` and identity layers. The identity mapping contains target,
    identification, inference_binding, observation and data_snapshot. Optional
    identification_product and program digests are retained independently. Unknown
    identity keys are rejected. Keep application metadata outside this mapping.
    """

    claim_id: str
    value: float | None
    quantity: Any
    units: str | None
    identities: Mapping[str, str | None]
    kind: str = "point"
    evaluated: str = "unknown"
    evidence: Sequence[str] = ()
    execution: str | None = None
    standard_error: float | None = None
    nonlinear: str | None = None

    def __post_init__(self) -> None:
        _name(self.claim_id, "claim_id")
        if self.standard_error is not None:
            _number(self.standard_error, "standard_error")
            if self.standard_error < 0:
                raise CausalValueError("standard_error must be non-negative")
        if self.nonlinear is not None:
            _choice(self.nonlinear, "nonlinear", _NONLINEAR_MAPS)
        _choice(self.kind, "kind", _CLAIM_KINDS)
        _choice(self.evaluated, "evaluated", _DOMAIN_STATUSES)
        if self.value is not None:
            _number(self.value, "value")
        _quantity_wire(self.quantity, "quantity")
        from .state import _LAYERS, _OPTIONAL_LAYERS

        for key in self.identities:
            if key not in _LAYERS:
                raise CausalValueError(f"unknown identity layer `{key}`")
        for key in _LAYERS:
            if key not in _OPTIONAL_LAYERS and key not in self.identities:
                raise CausalValueError(f"identities must carry `{key}`")

    @classmethod
    def declared(
        cls,
        label: str,
        value: float | None,
        quantity: Any,
        *,
        data_snapshot: str | None = None,
        kind: str = "point",
        evaluated: str = "evaluated",
        evidence: Iterable[str] = (),
        standard_error: float | None = None,
        nonlinear: str | None = None,
    ) -> SourceClaim:
        """A claim the caller declares, with deterministic content-digest identities.

        ``data_snapshot`` names the data the value came from (a label): two claims with the same
        snapshot share evidence, and a bridge of either shares it too. ``standard_error`` is the
        claim's own sampling standard error, declared with it: it is what
        :meth:`BridgedClaim.interval` carries through the bridge and, where the mapping declares
        its uncertainty and dependence, what the propagated variance is built from (then it binds
        the derived claim's identity). ``nonlinear`` (``"square"``) asks for the second-moment
        expectation of a nonlinear map of the bridged quantity under the propagated law.
        """
        _name(label, "label")
        wire = _quantity_wire(quantity, "quantity")
        text = "null" if value is None else repr(float(value))
        snapshot = _digest("declared.data_snapshot", data_snapshot or label)
        return cls(
            claim_id=_digest("declared.claim", label, text, _dumps(wire)),
            value=value,
            quantity=quantity,
            units=str(quantity.units),
            identities={
                "target": _digest("declared.target", _dumps(wire)),
                "identification": _digest("declared.identification", label),
                "identification_product": None,
                "inference_binding": _digest("declared.inference_binding", label),
                "observation": _digest("declared.observation", data_snapshot or label),
                "data_snapshot": snapshot,
            },
            kind=kind,
            evaluated=evaluated,
            evidence=tuple(evidence),
            standard_error=standard_error,
            nonlinear=nonlinear,
        )

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        return {
            "standard_error": None if self.standard_error is None else float(self.standard_error),
            "nonlinear": self.nonlinear,
            "claim": {
                "claim_id": self.claim_id,
                "kind": self.kind,
                "value": None if self.value is None else float(self.value),
                "units": self.units,
                "identities": dict(self.identities),
                "evaluated": self.evaluated,
                "evidence": list(self.evidence),
                "execution": self.execution,
            },
            "quantity": _quantity_wire(self.quantity, "quantity"),
        }


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class TrialFit:
    """The trial-level least-squares line and its coefficient of determination."""

    intercept: float
    slope: float
    r_squared: float
    trials: int
    surrogate_min: float
    surrogate_max: float


@dataclass(repr=False, frozen=True, slots=True)
class Freshness(ScientificResult):
    """Applicability of a bridged claim given the standing of its source."""

    historically_valid: bool
    currently_applicable: bool | None


@fields_deprecated(calibration="measurement")
@dataclass(repr=False, frozen=True, slots=True)
class BridgedClaimInterval(ScientificResult):
    """The interval of a bridged value.

    ``standard_error`` is the source claim's declared ``source_standard_error`` propagated through
    the mapping together with the mapping's own estimation uncertainty. ``degrees_of_freedom`` is
    ``None`` for the normal reference. ``supported_by`` is ``coverage_record`` (a current record,
    named by ``coverage_record``, measured the construction) or
    ``exact_transform_of_declared_source_interval`` (an identity or declared affine map adds no
    uncertainty, so the level is the declared source interval's own). ``assumptions`` states what
    the interval rests on. It is an interval for the value under the bridge's declared
    assumptions: those stay unresolved obligations.
    """

    lower: float
    upper: float
    level: float
    source_value: float
    value: float
    source_standard_error: float
    standard_error: float
    degrees_of_freedom: float | None
    mapping: str
    construction: str
    supported_by: str
    coverage_record: str
    calibration_sha: str
    assumptions: str
    calibration: Mapping[str, Any]
    #: The measurement of the unit the result was published under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)


@fields_deprecated(calibration="measurement")
@dataclass(repr=False, frozen=True, slots=True)
class PropagatedUncertainty(ScientificResult):
    """The first-order propagated uncertainty of a bridged value.

    ``plug_in_value`` is the claim value; ``mean`` is the propagated mean (the plug-in value plus
    the declared slope-source covariance) and ``propagated_mean`` is the bias-corrected expectation
    when a ``nonlinear`` map was asked for. ``variance`` is read as ``reading``
    (``uncalibrated_spread``) with ``calibration`` ``not_measured``: it is not an interval, which
    stays the separate, scoped :meth:`BridgedClaim.interval`. ``dependence`` is the declared
    dependence the variance was built from.
    """

    construction: str
    source_value: float
    source_standard_error: float
    plug_in_value: float
    mean: float
    variance: float
    propagated_mean: float
    reading: str
    calibration: str
    mapping_uncertainty: str | None
    dependence: Mapping[str, Any]
    nonlinear: Mapping[str, Any] | None
    #: The measurement of the unit the result was published under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)

    @property
    def standard_deviation(self) -> float:
        """The square root of the propagated variance."""
        return math.sqrt(self.variance)


def _propagation(wire: Mapping[str, Any] | None) -> PropagatedUncertainty | None:
    if wire is None:
        return None
    return PropagatedUncertainty(
        construction=str(wire["construction"]),
        source_value=float(wire["source_value"]),
        source_standard_error=float(wire["source_standard_error"]),
        plug_in_value=float(wire["plug_in_value"]),
        mean=float(wire["mean"]),
        variance=float(wire["variance"]),
        propagated_mean=float(wire["propagated_mean"]),
        reading=str(wire["reading"]),
        calibration=str(wire["calibration"]),
        mapping_uncertainty=wire["mapping_uncertainty"],
        dependence=dict(wire["dependence"]),
        nonlinear=None if wire["nonlinear"] is None else dict(wire["nonlinear"]),
        _measurement=wire.get("measurement"),
    )


@dataclass(frozen=True, slots=True)
class BridgeExport:
    """An exported bridge: the bytes and the artifact identity a consumer retains."""

    artifact: bytes
    identity: str


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class BridgedClaim(ScientificResult):
    """A claim derived across a bridge.

    ``claim_id`` is not ``source_claim_id``: the derived claim is a different claim whose identity
    binds the contract (``contract_identity``), every declared assumption and the source claim.
    ``unresolved`` lists the declared assumptions the bridge did not check; ``unavailable``
    lists what the claim cannot offer. Identification, support and calibrated uncertainty are
    never established for the target quantity by the bridge itself. ``propagation`` (and
    ``propagated_variance`` / ``propagated_mean``) is the first-order propagated uncertainty of the
    bridged value when the source declared a ``standard_error`` and the mapping declared its
    uncertainty and dependence; ``components`` lists the recorded uncertainty components.
    """

    _mean_binding: Any = field(default=None, init=False, repr=False, compare=False)

    kind: str
    value: float
    source_value: float
    value_kind: str
    mapping: str
    fit: TrialFit | None
    claim_id: str
    source_claim_id: str
    contract_identity: str
    transported: bool
    units: str | None
    assumptions: tuple[Assumption, ...]
    transportability_premise: str | None
    unresolved: tuple[str, ...]
    unavailable: tuple[str, ...]
    evidence: tuple[str, ...]
    domains: Mapping[str, str]
    identification_available: bool
    support_available: bool
    uncertainty_available: bool
    provenance: tuple[Mapping[str, Any], ...]
    _handle: Any = field(repr=False, compare=False)
    quantity: Any = None
    mapping_uncertainty: MappingUncertainty | None = None
    source_dependence: SourceDependence | None = None
    estimand_bridge: EstimandBridge | None = None
    propagation: PropagatedUncertainty | None = None
    components: tuple[Mapping[str, Any], ...] = ()

    @property
    def answer(self) -> Answer:
        return Answer("point", value=self.value, detail=self.value_kind)

    @property
    def identities(self) -> dict[str, str]:
        return {
            "claim_id": self.claim_id,
            "source_claim_id": self.source_claim_id,
            "contract_identity": self.contract_identity,
        }

    def inspect(self) -> Any:
        from .results._report import SlotModel

        propagation = self.propagation
        return ScientificResult.inspect(self).model_copy(
            update={
                "identification": SlotModel(
                    available=self.identification_available,
                    summary="bridge identification standing",
                ),
                "support": SlotModel(
                    available=self.support_available, summary="bridge support standing"
                ),
                "uncertainty": SlotModel(
                    available=self.uncertainty_available,
                    reason="no_calibrated_interval" if not self.uncertainty_available else None,
                    summary="point_only" if propagation is None else propagation.reading,
                    payload={}
                    if propagation is None
                    else {
                        "variance": propagation.variance,
                        "propagated_mean": propagation.propagated_mean,
                        "calibration": propagation.calibration,
                        "construction": propagation.construction,
                    },
                ),
                "assumptions": SlotModel(
                    available=True,
                    summary="declared bridge assumptions",
                    payload={"count": len(self.assumptions), "unresolved": self.unresolved},
                ),
            }
        )

    @property
    def propagated_variance(self) -> float | None:
        """The propagated variance of the bridged value, or ``None`` when none was carried."""
        return None if self.propagation is None else self.propagation.variance

    @property
    def propagated_mean(self) -> float | None:
        """The propagated mean (bias-corrected for a nonlinear map), or ``None``."""
        return None if self.propagation is None else self.propagation.propagated_mean

    @outcome_operation
    def propagated_uncertainty(self) -> PropagatedUncertainty:
        """The propagated variance and mean of the bridged value.

        Raises:
            ScientificBridgeRefusal: ``scientific_bridge.source_variance_invalid`` when the source
                claim declared no ``standard_error``;
                ``scientific_bridge.mapping_uncertainty_missing`` when an affine map declared no
                uncertainty; ``scientific_bridge.source_dependence_missing`` when the dependence
                the propagation needs is undeclared (it is never assumed independent).
        """
        if self.propagation is not None:
            return self.propagation
        payload = _unwrap(self._handle.propagated_uncertainty())
        found = _propagation(json.loads(payload))
        if found is None:  # pragma: no cover - the native layer refuses instead
            raise CausalValueError("the bridge carries no propagated uncertainty")
        return found

    def require_value_kind(self, requested: str) -> None:
        """Raise the refusal when a consumer requires another kind of object than a mean.

        Raises:
            ScientificBridgeRefusal: ``bridge_substitution_refused`` /
                ``scientific_bridge.value_kind_substitution``.
        """
        _choice(requested, "requested", VALUE_KINDS)
        raise_refusal(self._handle.require_value_kind(requested), ScientificBridgeRefusal)

    @outcome_operation
    def interval(
        self, level: float | None = None, *, execution: Execution | None = None
    ) -> BridgedClaimInterval:
        """The interval of the bridged value at ``level``.

        The source claim's declared ``standard_error`` is carried through the mapping together
        with the mapping's own estimation uncertainty (the trial-level line's prediction error,
        or the declared variances of the sensitivity and specificity). Its calibration status is ``calibrated`` only where
        a current coverage record measured this construction at this bridge kind, mapping,
        direction and validated trial count; it states what it rests on. With no ``level`` the
        request is unscoped and, like a posterior or joint law of a bridged claim, always raises.

        Raises:
            ScientificBridgeRefusal: ``route_not_supported`` /
                ``scientific_bridge.interval_not_supported`` for an unscoped request;
                ``required_option_missing`` /
                ``scientific_bridge.interval_source_uncertainty_required`` when the source claim
                declared no ``standard_error``; ``route_not_supported`` /
                ``scientific_bridge.interval_scope_outside_measured`` for a map the construction
                does not cover.
        """
        scoped = getattr(self._handle, "bridged_interval", None)
        if level is None or scoped is None:
            raise_refusal(self._handle.interval(), ScientificBridgeRefusal)
            raise AssertionError("an unscoped interval request always refuses")  # pragma: no cover
        controls = resolve_execution(execution)
        payload = _unwrap(
            controls._call(
                scoped, _number(level, "level"), seed=controls.seed, cancel=controls.cancel
            )
        )
        interval_fields = json.loads(payload)
        measurement = interval_fields.pop("measurement", None)
        return BridgedClaimInterval(**interval_fields, _measurement=measurement)

    @outcome_operation
    def freshness(
        self,
        *,
        source_withdrawn: bool = False,
        source_superseded: bool = False,
        current_snapshot: str | None = None,
    ) -> Freshness:
        """Applicability given the source's standing; history is preserved either way.

        ``current_snapshot`` is the hex identity of the receiver's current data snapshot. The
        claim is applicable when it equals the source's snapshot. Without it the receiver is
        offline and ``currently_applicable`` is ``None`` (unknown), unless the source is
        withdrawn or superseded, which is ``False``.
        """
        wire = json.loads(
            self._handle.freshness_json(
                bool(source_withdrawn), bool(source_superseded), current_snapshot
            )
        )
        return Freshness(wire["historically_valid"], wire["currently_applicable"])

    def source(self) -> dict[str, Any]:
        """The source claim as the derivation saw it."""
        return dict(json.loads(self._handle.source_json()))

    @artifact_export
    def export(self, artifact_id: str = "scientific_bridge") -> ExportedArtifact[ConsumedBridge]:
        """Write the ``scientific_bridge_v1`` artifact.

        Raises:
            ScientificBridgeRefusal: the bridge does not seal.
        """
        export = getattr(self._handle, "export", None)
        if export is None:
            raise CausalValueError(
                "a consumed bridge is re-exported from the bytes it was consumed from"
            )
        done = _unwrap(export(_name(artifact_id, "artifact_id")))
        data, identity = done
        return artifact_from_receipt(self, BridgeExport(bytes(data), identity))


def _fit(wire: Mapping[str, Any] | None) -> TrialFit | None:
    if wire is None:
        return None
    return TrialFit(
        intercept=float(wire["intercept"]),
        slope=float(wire["slope"]),
        r_squared=float(wire["r_squared"]),
        trials=int(wire["trials"]),
        surrogate_min=float(wire["surrogate_min"]),
        surrogate_max=float(wire["surrogate_max"]),
    )


@bind_mean_reading
def _claim(summary: Mapping[str, Any], handle: Any) -> BridgedClaim:
    from .joint_distribution import ScientificQuantity

    contract = summary["contract"]
    transport = contract["transport"]
    return BridgedClaim(
        kind=summary["kind"],
        value=float(summary["value"]),
        source_value=float(summary["source_value"]),
        value_kind=summary["value_kind"],
        mapping=summary["mapping"],
        fit=_fit(summary["fit"]),
        claim_id=summary["claim_id"],
        source_claim_id=summary["source_claim_id"],
        contract_identity=summary["contract_identity"],
        transported=bool(summary["transported"]),
        units=summary["units"],
        assumptions=tuple(
            Assumption(a["id"], a["kind"], a["statement"], a["evidence"])
            for a in contract["assumptions"]
        ),
        transportability_premise=None if transport is None else transport["id"],
        unresolved=tuple(summary["unresolved"]),
        unavailable=tuple(summary["unavailable"]),
        evidence=tuple(summary["evidence"]),
        domains=dict(summary["domains"]),
        identification_available=bool(summary["identification_available"]),
        support_available=bool(summary["support_available"]),
        uncertainty_available=bool(summary["uncertainty_available"]),
        provenance=tuple(summary["provenance"]),
        _handle=handle,
        quantity=ScientificQuantity.from_wire(contract["target"]["quantity"]),
        propagation=_propagation(summary.get("propagation")),
        components=tuple(summary.get("uncertainty_components", ())),
        **_extension(contract),
    )


# --------------------------------------------------------------------------- prepare


@dataclass(frozen=True, slots=True, eq=False)
class PreparedBridge:
    """A bridge contract checked once, with its support verdict kept.

    :meth:`derive` and :meth:`with_contract` return new values and leave this one untouched.
    """

    contract: BridgeContract
    contract_identity: str
    transported: bool
    _handle: Any = field(repr=False, compare=False)

    @outcome_operation
    def derive(self, source: SourceClaim, *, execution: Execution | None = None) -> BridgedClaim:
        """Derive the claim for ``source``.

        A source claim about the same quantity (a refreshed estimate) keeps the contract, its
        identity, the assumptions and the verdict, and recomputes the value, the fit and the
        claim identity.

        Raises:
            ScientificBridgeRefusal: a claim about another quantity or in other units, a claim
                that is not a finite point value, or a value outside the mapping's validated or
                attainable range.
        """
        if not isinstance(source, SourceClaim):
            raise CausalTypeError("source must be a SourceClaim")
        controls = resolve_execution(execution)
        handle = _unwrap(
            controls._call(
                self._handle.derive,
                _dumps(source.to_wire()),
                seed=controls.seed,
                cancel=controls.cancel,
            )
        )
        return _claim(json.loads(handle.summary_json()), handle)

    def derive_measurement(
        self,
        artifact: bytes,
        *,
        retained_identity: str,
        model_identity: str,
        models: Sequence[Any],
        analysis: Any,
        transport_identity: str,
        structure: Any = None,
    ) -> tuple[BridgedClaim, bytes]:
        """Replay measurement and transport, returning a claim and producer-bound receipt.

        Retain the identity of the receipt independently and use
        :meth:`consume_measurement` to replay the complete producer chain.
        The claim's ordinary bridge export alone does not include that chain.
        """
        from ._artifact_protocol import container_bytes
        from .measurement_models import _models_wire, _structure_wire

        data = container_bytes(artifact)
        handle, receipt = self._handle.derive_measurement(
            data,
            retained_identity,
            model_identity,
            _models_wire(models),
            _structure_wire(structure),
            _dumps(analysis.to_wire()),
            transport_identity,
        )
        return _claim(json.loads(handle.summary_json()), handle), bytes(receipt)

    def consume_measurement(self, receipt: bytes, *, retained_identity: str) -> BridgedClaim:
        """Replay the original producer, transport and bridge from a retained receipt."""
        from ._artifact_protocol import container_bytes

        data = container_bytes(receipt)
        handle = self._handle.consume_measurement(data, retained_identity)
        return _claim(json.loads(handle.summary_json()), handle)

    def with_contract(self, contract: BridgeContract) -> PreparedBridge:
        """A prepared bridge for a replacement contract, re-checked in full.

        Raises:
            ScientificBridgeRefusal: the first defect of the replacement; ``self`` is unchanged.
        """
        if not isinstance(contract, BridgeContract):
            raise CausalTypeError("contract must be a BridgeContract")
        handle = _unwrap(self._handle.with_contract(_dumps(contract.to_wire())))
        return _prepared(contract, handle)


def _prepared(contract: BridgeContract, handle: Any) -> PreparedBridge:
    return PreparedBridge(
        contract=contract,
        contract_identity=handle.contract_identity(),
        transported=bool(handle.transported()),
        _handle=handle,
    )


def prepare_scientific_bridge(contract: BridgeContract) -> PreparedBridge:
    """Check a bridge contract before any number is formed.

    Raises:
        ScientificBridgeRefusal: the first defect, with its registered ``reason_code``,
            ``scientific_bridge.*`` ``detail`` and the ``remedy`` that would support it: a
            missing or evidence-less assumption, a proxy offered as the construct, an
            association offered as an intervention, a stated preference offered as realized
            behavior, a predictive importance offered as a causal effect, a model score offered
            as a probability, a scientific endpoint offered as a utility, a population or regime
            mismatch, a transported bridge without its premise, or a value of another kind.
    """
    if not isinstance(contract, BridgeContract):
        raise CausalTypeError("contract must be a BridgeContract")
    handle = _unwrap(_native.scientific_bridge_prepare(_dumps(contract.to_wire())))
    return _prepared(contract, handle)


def contract_identity(contract: BridgeContract) -> str:
    """The identity of a contract declaration, without checking its support."""
    if not isinstance(contract, BridgeContract):
        raise CausalTypeError("contract must be a BridgeContract")
    return str(_native.scientific_bridge_contract_identity(_dumps(contract.to_wire())))


# --------------------------------------------------------------------------- consume


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class ConsumedBridge(ScientificResult):
    """A consumed artifact: the replayed derivation and the source claim as the bridge saw it.

    ``source`` reports the identity layers, value, units and evidence the bridge depended on;
    the replayed source never claims identification or support it cannot show
    (``identification_domain`` and ``support_domain`` are ``unknown``).
    """

    _mean_binding: Any = field(default=None, init=False, repr=False, compare=False)

    claim: BridgedClaim
    source: Mapping[str, Any]
    identity: str
    _handle: Any = field(repr=False, compare=False)

    @property
    def answer(self) -> Answer:
        return self.claim.answer

    def inspect(self) -> Any:
        return self.claim.inspect().model_copy(update={"stage": "consumed"})

    @outcome_operation
    def interval(self) -> None:
        """Always raises: a consumed bridge carries no interval support.

        Raises:
            ScientificBridgeRefusal: ``not_supported``.
        """
        raise_refusal(self._handle.interval(), ScientificBridgeRefusal)


@outcome_operation
@artifact_consumer(
    proof="scientific_bridge.consume_scientific_bridge_artifact: independent semantic consumer checks declarations, identities and stored result; recomputes the scientific result",
    replayable=True,
)
def consume_scientific_bridge_artifact(
    artifact: bytes, expected_identity: str | None = None, *, retained_identity: str | None = None
) -> ConsumedBridge | ConsumedBridgeDistribution:
    """Independently consume a scientific bridge artifact by replaying its derivation.

    A bridge of one mean returns a :class:`ConsumedBridge`; a bridge of draws maps its stored draws
    again and returns a :class:`ConsumedBridgeDistribution`. The artifact's container tells which.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.scientific_bridge.consume_scientific_bridge_artifact",
        "antecedent.scientific_bridge.consume_scientific_bridge_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    artifact = container_bytes(artifact)
    if not isinstance(artifact, (bytes, bytearray, memoryview)):
        raise CausalTypeError("artifact must be bytes")
    shape, refusal = _native.scientific_bridge_shape(bytes(artifact))
    raise_refusal(refusal, ScientificBridgeRefusal)
    if shape == "draws":
        return _consume_distribution(bytes(artifact), expected_identity)
    return _consume_point(bytes(artifact), expected_identity)


@bind_mean_reading
def _consume_point(artifact: bytes, expected_identity: str | None = None) -> ConsumedBridge:
    """Independently consume a scientific bridge artifact by replaying its derivation.

    ``expected_identity`` is the artifact identity the consumer retained independently of the
    bytes; a consistently resealed artifact of another bridge is refused. The consumer rebuilds
    the contract and the source claim, applies every support check again, derives the claim
    again and requires the stored identity, value bits, fit and transport flag to match.

    Raises:
        ScientificBridgeRefusal: ``route_not_supported`` for an identity mismatch,
            ``invalid_argument`` for corrupt or foreign bytes or a value that does not replay, or
            the library's own refusal of a stored declaration that no longer supports.
    """
    artifact = container_bytes(artifact)
    if not isinstance(artifact, (bytes, bytearray, memoryview)):
        raise CausalTypeError("artifact must be bytes")
    if expected_identity is not None:
        _name(expected_identity, "expected_identity")
    handle = _unwrap(_native.scientific_bridge_consume(bytes(artifact), expected_identity))
    summary = json.loads(handle.summary_json())
    return ConsumedBridge(
        claim=_claim(summary, handle),
        source=summary["source"],
        identity=summary["identity"],
        _handle=handle,
    )


# ------------------------------------------------------------------ bridges of distributions


def _seed(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**64:
        raise CausalValueError("seed must be an integer in [0, 2**64)")
    return value


@dataclass(frozen=True, slots=True)
class ChainStageParts:
    """A bridge as a stage of a propagation chain, with the sources it reads.

    ``sources`` are the source draws and the draws of the mapping (the drawn slope and intercept,
    plus the new trial's residual for a predictive law; or the drawn sensitivity and specificity
    of a measurement correction), columns of one aligned draw table; ``stage`` is the
    mapping stage that reads them. Pass both to
    :func:`antecedent.propagation_chain.propagate` together with the stages that read
    ``stage.id``.

    ``reading`` is the bridge output's reading, to pass as ``propagate(reading=...)``:
    ``"predictive"`` for a predictive or joint outcome law (its source and residual columns are
    predictive and innovation draws, which a chain publishes only as a predictive law),
    ``"posterior"`` for a posterior, and ``"spread"`` otherwise. ``output_quantity`` is the
    bridge target's :class:`~antecedent.joint_distribution.ScientificQuantity`, the
    ``output_quantity`` of a chain whose output is ``stage.id``.
    """

    sources: tuple[Any, ...]
    stage: Any
    reading: str
    output_quantity: Any


@fields_deprecated(calibration="measurement")
@dataclass(repr=False, frozen=True, slots=True, eq=False)
class BridgedDistribution(ScientificResult):
    """A claim derived across a bridge from the aligned draws of a posterior or a predictive law.

    :meth:`distribution` is the source draw table with the bridged column in place of the source
    column, row for row and with the source table's alignment identity (``alignment_identity``),
    so the bridged column still pairs by index with every column it was sampled with. ``mean`` and
    ``variance`` summarize it. ``reading`` is ``uncalibrated_spread`` and ``calibration`` is
    ``not_measured``: the spread is not an interval, and :meth:`interval` publishes one only inside
    a measured design. The bridge's declared assumptions stay in ``unresolved``, with the
    assumption that the mapping's evidence is independent of the other columns of the table.
    """

    kind: str
    mapping: str
    value_kind: str
    n_draws: int
    source_mean: float
    source_variance: float
    mean: float
    variance: float
    stream: int
    alignment_identity: str
    draws_digest: str
    claim_id: str
    source_claim_id: str
    contract_identity: str
    transported: bool
    reading: str
    calibration: str
    units: str | None
    assumptions: tuple[Assumption, ...]
    unresolved: tuple[str, ...]
    unavailable: tuple[str, ...]
    evidence: tuple[str, ...]
    domains: Mapping[str, str]
    provenance: tuple[Mapping[str, Any], ...]
    identity: str | None
    _handle: Any = field(repr=False, compare=False)
    quantity: Any = None
    mapping_uncertainty: MappingUncertainty | None = None
    source_dependence: SourceDependence | None = None
    estimand_bridge: EstimandBridge | None = None
    _measurement: Any = field(default=None, repr=False, compare=False)

    @property
    def answer(self) -> Answer:
        return Answer("distribution", detail=self.value_kind)

    @property
    def identities(self) -> dict[str, str]:
        return {
            "claim_id": self.claim_id,
            "source_claim_id": self.source_claim_id,
            "contract_identity": self.contract_identity,
            "draws_digest": self.draws_digest,
            "alignment_identity": self.alignment_identity,
        }

    def inspect(self) -> Any:
        from .results._report import SlotModel

        return ScientificResult.inspect(self).model_copy(
            update={
                "uncertainty": SlotModel(
                    available=True,
                    reason="no_calibrated_interval",
                    summary=self.reading,
                    payload={
                        "mean": self.mean,
                        "variance": self.variance,
                        "calibration": self.calibration,
                        "n_draws": self.n_draws,
                    },
                ),
                "assumptions": SlotModel(
                    available=True,
                    summary="declared bridge assumptions",
                    payload={"count": len(self.assumptions), "unresolved": self.unresolved},
                ),
            }
        )

    def distribution(self) -> Any:
        """The bridged draw table as a :class:`~antecedent.joint_distribution.JointDistributionArtifact`."""
        from .joint_distribution import JointDistributionArtifact

        return JointDistributionArtifact._from_native(self._handle.distribution())

    def source_distribution(self) -> Any:
        """The source draw table, unchanged."""
        from .joint_distribution import JointDistributionArtifact

        return JointDistributionArtifact._from_native(self._handle.source_distribution())

    def require_value_kind(self, requested: str) -> None:
        """Raise the refusal when a consumer requires another kind of object than these draws.

        Raises:
            ScientificBridgeRefusal: ``bridge_substitution_refused`` /
                ``scientific_bridge.value_kind_substitution``.
        """
        _choice(requested, "requested", VALUE_KINDS)
        raise_refusal(self._handle.require_value_kind(requested), ScientificBridgeRefusal)

    @outcome_operation
    def interval(
        self, level: float | None = None, *, execution: Execution | None = None
    ) -> BridgedClaimInterval:
        """The interval of the bridged value at ``level``, through the measured-coverage gate.

        The standard deviation of the source draws is carried through the mapping together with
        the mapping's own estimation uncertainty, at the source's mean: the construction the
        bridged-mean coverage records measured. Its calibration status is ``calibrated`` only where such a record exists.
        With no ``level`` the request is unscoped and always raises.

        Raises:
            ScientificBridgeRefusal: ``route_not_supported`` /
                ``scientific_bridge.interval_not_supported`` for an unscoped request, and ``route_not_supported`` /
                ``scientific_bridge.interval_scope_outside_measured`` for a map with uncertain
                coefficients, a declared source-mapping covariance, or a degenerate validation.
        """
        if level is None:
            raise_refusal(self._handle.interval(), ScientificBridgeRefusal)
            raise AssertionError("an unscoped interval request always refuses")  # pragma: no cover
        controls = resolve_execution(execution)
        payload = _unwrap(
            controls._call(
                self._handle.bridged_interval,
                _number(level, "level"),
                seed=controls.seed,
                cancel=controls.cancel,
            )
        )
        interval_fields = json.loads(payload)
        measurement = interval_fields.pop("measurement", None)
        return BridgedClaimInterval(**interval_fields, _measurement=measurement)

    def chain_stage(self, stage_id: str = "bridge") -> ChainStageParts:
        """The bridge as a measurement-mapping stage of a propagation chain.

        The stage reads the source draws and the draws of the mapping (columns of one aligned draw
        table) and reproduces the bridged column row by row, so a chain of bridge, transport and
        utility propagates the source, the mapping and every later stage jointly:

        * an affine map or trial-level line applies ``source * slope + intercept`` with the slope
          and the intercept as the stage's inputs;
        * a predictive law through a trial-level line adds the new trial's residual, an input of
          its own that declares its own disturbance, so the residual variance is added once;
        * a measurement correction applies ``(q + specificity - 1) / (sensitivity + specificity - 1)``
          over the source and the two drawn rates. The division refuses a Youden index that reaches
          zero (or falls below the model's smallest supported value) on any row, and a corrected rate
          outside ``[0, 1]`` is refused, never clipped.

        Raises:
            ScientificBridgeRefusal: the mapping has no draws propagation to express.
        """
        from . import propagation_chain as chain
        from .joint_distribution import ScientificQuantity

        payload = json.loads(_unwrap(self._handle.chain_stage_json(_name(stage_id, "stage_id"))))
        sources = tuple(
            chain.ChainSource(
                id=wire["id"],
                representation=wire["representation"],
                values=tuple(chain._float(bits) for bits in wire["values"]),
                meaning=wire["meaning"],
                alignment=wire["alignment"],
                complete_disclosure=bool(wire["complete_disclosure"]),
                factors=tuple((f["kind"], f["id"]) for f in wire["factors"]),
            )
            for wire in payload["sources"]
        )
        wire = payload["stage"]
        stage = chain.ChainStage(
            id=wire["id"],
            kind=wire["kind"],
            inputs=tuple(wire["inputs"]),
            op=wire["op"],
            own_factors=tuple((f["kind"], f["id"]) for f in wire["own_factors"]),
        )
        return ChainStageParts(
            sources,
            stage,
            reading=payload["reading"],
            output_quantity=ScientificQuantity._from_wire(payload["output_quantity"]),
        )

    @outcome_operation
    def freshness(
        self,
        *,
        source_withdrawn: bool = False,
        source_superseded: bool = False,
        current_snapshot: str | None = None,
    ) -> Freshness:
        """Applicability given the source's standing; history is preserved either way.

        ``current_snapshot`` is the hex identity of the receiver's current data snapshot. The
        claim is applicable when it equals the source's snapshot. Without it the receiver is
        offline and ``currently_applicable`` is ``None`` (unknown), unless the source is
        withdrawn or superseded, which is ``False``.
        """
        wire = json.loads(
            self._handle.freshness_json(
                bool(source_withdrawn), bool(source_superseded), current_snapshot
            )
        )
        return Freshness(wire["historically_valid"], wire["currently_applicable"])

    @artifact_export
    def export(
        self, artifact_id: str = "scientific_bridge"
    ) -> ExportedArtifact[ConsumedBridgeDistribution]:
        """Write the extended ``scientific_bridge_v1`` artifact: the contract, the source draw
        table, the seed and the summary of the mapped table.

        Raises:
            ScientificBridgeRefusal: the bridge does not seal.
        """
        done = _unwrap(self._handle.export(_name(artifact_id, "artifact_id")))
        data, identity = done
        return artifact_from_receipt(self, BridgeExport(bytes(data), identity))


def _distribution(summary: Mapping[str, Any], handle: Any) -> BridgedDistribution:
    from .joint_distribution import ScientificQuantity

    contract = summary["contract"]
    return BridgedDistribution(
        kind=summary["kind"],
        mapping=summary["mapping"],
        value_kind=summary["value_kind"],
        n_draws=int(summary["n_draws"]),
        source_mean=float(summary["source_mean"]),
        source_variance=float(summary["source_variance"]),
        mean=float(summary["mean"]),
        variance=float(summary["variance"]),
        stream=int(summary["stream"]),
        alignment_identity=summary["alignment_identity"],
        draws_digest=summary["draws_digest"],
        claim_id=summary["claim_id"],
        source_claim_id=summary["source_claim_id"],
        contract_identity=summary["contract_identity"],
        transported=bool(summary["transported"]),
        reading=summary["reading"],
        calibration=summary["calibration"],
        units=summary["units"],
        assumptions=tuple(
            Assumption(a["id"], a["kind"], a["statement"], a["evidence"])
            for a in contract["assumptions"]
        ),
        unresolved=tuple(summary["unresolved"]),
        unavailable=tuple(summary["unavailable"]),
        evidence=tuple(summary["evidence"]),
        domains=dict(summary["domains"]),
        provenance=tuple(summary["provenance"]),
        identity=summary.get("identity"),
        _handle=handle,
        quantity=ScientificQuantity.from_wire(contract["target"]["quantity"]),
        _measurement=summary.get("measurement"),
        **_extension(contract),
    )


@dataclass(frozen=True, slots=True, eq=False)
class CompiledSamplingBridge:
    """A fixed or fitted map bound to its source replicates and resampling design."""

    _handle: Any = field(repr=False, compare=False)
    _execution: Execution = field(repr=False, compare=False)

    @property
    def program_identity(self) -> str:
        """Digest of the six-layer program."""
        return self._handle.program_identity()

    def plan_view(self) -> dict[str, Any]:
        """Inspect the compiled scientific and statistical declaration."""
        return json.loads(self._handle.plan_json())

    def unit_support(self) -> dict[str, Any] | None:
        """Release support of the bound scientific operation."""
        from ._unit_support import read_unit_support

        return read_unit_support(self._handle)

    @outcome_operation
    def execute(self, *, execution: Execution | None = None) -> BridgedDistribution:
        """Map the bound replicates under the caller's runtime controls."""
        controls = self._execution if execution is None else resolve_execution(execution)
        handle = _unwrap(
            controls._call(
                self._handle.execute,
                **native_controls(
                    controls, seed="seed", threads="threads", cancel="cancel", memory="memory_bytes"
                ),
            )
        )
        return _distribution(json.loads(handle.summary_json()), handle)

    run = execute


@dataclass(frozen=True, slots=True, eq=False)
class PreparedDistributionBridge:
    """A bridge of draws whose contract was checked once, with its support verdict kept.

    :meth:`derive` and :meth:`with_contract` return new values and leave this one untouched.
    """

    contract: BridgeContract
    contract_identity: str
    transported: bool
    _handle: Any = field(repr=False, compare=False)

    def compile_sampling(
        self,
        draws: JointDistributionArtifact,
        *,
        seed: int,
        source_kind: str | None = None,
        execution: Execution | None = None,
    ) -> CompiledSamplingBridge:
        """Bind a sampling or bootstrap source and the seed selecting its mapping refits."""
        from .joint_distribution import JointDistributionArtifact
        from .outcomes import require_success

        draws = require_success(draws)
        if not isinstance(draws, JointDistributionArtifact):
            raise CausalTypeError("draws must be a JointDistributionArtifact")
        if source_kind is not None:
            _choice(source_kind, "source_kind", _CLAIM_KINDS)
        execution = resolve_execution(execution)
        handle = _unwrap(
            execution._call(
                self._handle.compile_sampling,
                draws._native,
                _seed(seed),
                source_kind,
                **native_controls(
                    execution,
                    seed="seed",
                    threads="threads",
                    cancel="cancel",
                    memory="memory_bytes",
                ),
            )
        )
        return CompiledSamplingBridge(handle, execution)

    @outcome_operation
    def shared_trial_bootstrap_source(
        self, draws: int, *, seed: int, execution: Execution | None = None
    ) -> JointDistributionArtifact:
        """Resample the mean surrogate effect from the validation trials fitted by this bridge."""
        from .joint_distribution import JointDistributionArtifact

        controls = resolve_execution(execution)
        return JointDistributionArtifact._from_native(
            _unwrap(
                controls._call(
                    self._handle.shared_trial_bootstrap_source,
                    draws,
                    _seed(seed),
                    cancel=controls.cancel,
                )
            )
        )

    @outcome_operation
    def derive(
        self,
        draws: Any,
        *,
        seed: int,
        source_kind: str | None = None,
        execution: Execution | None = None,
    ) -> BridgedDistribution:
        """Bridge the draws of ``draws``, a :class:`~antecedent.joint_distribution.JointDistributionArtifact`.

        ``draws`` is an aligned table with a column about the contract's source quantity, of a
        matching posterior, predictive, estimator-sampling or bootstrap meaning. ``source_kind`` is the kind of the claim the draws come from, when they
        come from one: an ``associational`` claim is never a bridge source. ``seed`` selects the
        random stream of the mapping's coefficients, so the result is a function of the contract,
        the table and the seed.

        Raises:
            ScientificBridgeRefusal: draws of another quantity or meaning, independent marginals,
                an associational source, a draw outside the range the mapping is supported for, a
                dependence no joint law has, or a mapped draw that is not finite.
        """
        from .joint_distribution import JointDistributionArtifact
        from .outcomes import require_success

        draws = require_success(draws)
        if not isinstance(draws, JointDistributionArtifact):
            raise CausalTypeError("draws must be a JointDistributionArtifact")
        if source_kind is not None:
            _choice(source_kind, "source_kind", _CLAIM_KINDS)
        if self.contract.source_value in ("estimator_sampling", "bootstrap"):
            plan = self.compile_sampling(
                draws, seed=seed, source_kind=source_kind, execution=execution
            )
            return require_success(plan.execute())
        controls = resolve_execution(execution)
        handle = _unwrap(
            controls._call(
                self._handle.derive,
                draws._native,
                _seed(seed),
                source_kind,
                cancel=controls.cancel,
            )
        )
        return _distribution(json.loads(handle.summary_json()), handle)

    def with_contract(self, contract: BridgeContract) -> PreparedDistributionBridge:
        """A prepared bridge for a replacement contract, re-checked in full.

        Raises:
            ScientificBridgeRefusal: the first defect of the replacement; ``self`` is unchanged.
        """
        if not isinstance(contract, BridgeContract):
            raise CausalTypeError("contract must be a BridgeContract")
        handle = _unwrap(self._handle.with_contract(_dumps(contract.to_wire())))
        return _prepared_distribution(contract, handle)


def _prepared_distribution(contract: BridgeContract, handle: Any) -> PreparedDistributionBridge:
    return PreparedDistributionBridge(
        contract=contract,
        contract_identity=handle.contract_identity(),
        transported=bool(handle.transported()),
        _handle=handle,
    )


def prepare_distribution_bridge(contract: BridgeContract) -> PreparedDistributionBridge:
    """Check a contract for a posterior, predictive, sampling or bootstrap distribution.

    Source and target must declare the same law. Fixed affine maps preserve sampling and
    bootstrap replicates. A bootstrap trial-level mapping refits the validation trials for each
    row under independent or shared-trial-mean resampling. An
    affine map with uncertain coefficients declares its ``mapping_uncertainty`` and its
    ``source_dependence``; a trial-level line and a measurement correction take their uncertainty
    from their own evidence and declare only the dependence.

    Raises:
        ScientificBridgeRefusal: the first defect, as for :func:`prepare_scientific_bridge`, a
            value kind that is neither a posterior nor a predictive law, an uncertain map with no
            declared dependence, or a mapping that declares its uncertainty a second time.
    """
    if not isinstance(contract, BridgeContract):
        raise CausalTypeError("contract must be a BridgeContract")
    handle = _unwrap(_native.scientific_bridge_distribution_prepare(_dumps(contract.to_wire())))
    return _prepared_distribution(contract, handle)


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class ConsumedBridgeDistribution(ScientificResult):
    """A consumed bridge-of-draws artifact: its stored draws mapped again, bit for bit."""

    claim: BridgedDistribution
    identity: str
    _handle: Any = field(repr=False, compare=False)

    @property
    def answer(self) -> Answer:
        return self.claim.answer

    def inspect(self) -> Any:
        return self.claim.inspect().model_copy(update={"stage": "consumed"})

    def interval(self, level: float | None = None) -> Outcome[BridgedClaimInterval]:
        """As :meth:`BridgedDistribution.interval`."""
        return self.claim.interval(level)


def _consume_distribution(
    artifact: bytes, expected_identity: str | None
) -> ConsumedBridgeDistribution:
    artifact = container_bytes(artifact)
    if expected_identity is not None:
        _name(expected_identity, "expected_identity")
    handle = _unwrap(_native.scientific_bridge_distribution_consume(artifact, expected_identity))
    summary = json.loads(handle.summary_json())
    return ConsumedBridgeDistribution(
        claim=_distribution(summary, handle), identity=summary["identity"], _handle=handle
    )


@dataclass(frozen=True, slots=True)
class IdentifiedSetSource:
    """A source claim's identified interval, coordinate, and retained scientific identity."""

    quantity: ScientificQuantity
    lower: float
    upper: float
    claim_identity: str


@dataclass(frozen=True, slots=True)
class OutcomeMapTerm:
    """One fixed bridge contributing to a target outcome on a declared input domain."""

    contract: BridgeContract
    domain: tuple[float, float]


@dataclass(frozen=True, slots=True)
class IdentifiedSetImage(ScientificResult):
    """Sharp bounds in the target coordinate."""

    quantity: ScientificQuantity
    lower: float
    upper: float
    identity: str


@dataclass(frozen=True, slots=True)
class JointOutcomeImage(ScientificResult):
    """Mapped outcomes retaining the source distribution's paired rows and weights."""

    distribution: JointDistributionArtifact
    identity: str


@dataclass(frozen=True, slots=True)
class PosteriorBridgeInterval(ScientificResult):
    """Equal-tailed posterior credible interval and its probability under the supplied joint law."""

    lower: float
    upper: float
    level: float
    attained_mass: float
    quantity: ScientificQuantity
    posterior: JointDistributionArtifact
    identity: str


@dataclass(frozen=True, slots=True)
class SharedValidationTrials:
    """The same validation trials estimate the source mean and the mapping."""


@dataclass(frozen=True, slots=True)
class IndependentTrialStudy:
    """Surrogate effects of independent trials supplying the source mean."""

    study_id: str
    surrogate_effects: tuple[float, ...]


@fields_deprecated(calibration_status="measurement")
@dataclass(frozen=True, slots=True)
class TrialBridgeConfidenceInterval(ScientificResult):
    """Trial-refit percentile interval with its current coverage reading.

    A numerically verified historical result can have a nominal reading if its
    current calibration record is unavailable.
    """

    estimate: float
    lower: float
    upper: float
    level: float
    design: str
    coverage_record: str | None
    calibration_sha: str | None
    quantity: ScientificQuantity
    bootstrap: JointDistributionArtifact
    identity: str
    reading: Literal["sampling_confidence", "sampling_nominal"]
    calibration_status: str
    #: The measurement of the unit the result was published under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)


@fields_deprecated(decision_calibration="measurement")
@dataclass(frozen=True, slots=True)
class BridgeIntervalDecision(ScientificResult):
    """Direction relative to a threshold, conditional on the source interval's interpretation."""

    quantity: ScientificQuantity
    threshold: float
    verdict: Literal["above", "below", "unresolved"]
    endpoints: tuple[float, float]
    reading: Literal["posterior_credible", "sampling_confidence", "sampling_nominal"]
    level: float
    attained_mass: float | None
    interval_coverage_record: str | None
    interval_calibration_sha: str | None
    interval_identity: str
    identity: str
    decision_calibration: str
    #: The measurement of the unit the result was published under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)


BridgeImage = (
    IdentifiedSetImage
    | JointOutcomeImage
    | PosteriorBridgeInterval
    | TrialBridgeConfidenceInterval
    | BridgeIntervalDecision
)


def _bridge_image(
    handle: Any,
) -> BridgeImage:
    from .joint_distribution import JointDistributionArtifact, ScientificQuantity

    decision = handle.threshold_decision_json()
    if decision is not None:
        fields = json.loads(decision)
        fields["quantity"] = ScientificQuantity.from_wire(fields["quantity"])
        fields["endpoints"] = tuple(fields["endpoints"])
        measurement = fields.pop("measurement", None)
        return BridgeIntervalDecision(**fields, _measurement=measurement)
    confidence = handle.confidence_interval_json()
    if confidence is not None:
        interval_fields = json.loads(confidence)
        measurement = interval_fields.pop("measurement", None)
        return TrialBridgeConfidenceInterval(
            **interval_fields,
            _measurement=measurement,
            quantity=ScientificQuantity.from_wire(json.loads(handle.interval_quantity_json())),
            bootstrap=JointDistributionArtifact._from_native(handle.distribution()),
            identity=handle.identity(),
        )
    mass = handle.credible_mass()
    if mass is not None:
        lower, upper, level, attained = mass
        return PosteriorBridgeInterval(
            lower,
            upper,
            level,
            attained,
            ScientificQuantity.from_wire(json.loads(handle.interval_quantity_json())),
            JointDistributionArtifact._from_native(handle.distribution()),
            handle.identity(),
        )
    bounds = handle.identified_set_json()
    if bounds is None:
        return JointOutcomeImage(
            JointDistributionArtifact._from_native(handle.distribution()), handle.identity()
        )
    fields = json.loads(bounds)
    return IdentifiedSetImage(
        ScientificQuantity.from_wire(fields["quantity"]),
        fields["lower"],
        fields["upper"],
        handle.identity(),
    )


def _image_controls(controls: Execution) -> dict[str, Any]:
    return native_controls(
        controls, seed="seed", threads="threads", cancel="cancel", memory="memory_bytes"
    )


@dataclass(frozen=True, slots=True, eq=False)
class CompiledBridgeImage:
    """A fixed mapping bound to its source set or joint distribution."""

    _handle: Any = field(repr=False, compare=False)
    _execution: Execution = field(repr=False, compare=False)

    @property
    def program_identity(self) -> str:
        return self._handle.program_identity()

    def plan_view(self) -> dict[str, Any]:
        return json.loads(self._handle.plan_json())

    def unit_support(self) -> dict[str, Any] | None:
        from ._unit_support import read_unit_support

        return read_unit_support(self._handle)

    def compile_threshold(
        self, quantity: ScientificQuantity, threshold: float, *, execution: Execution | None = None
    ) -> CompiledBridgeImage:
        """Compile a three-way decision at a cutoff in this interval's coordinate."""
        controls = self._execution if execution is None else resolve_execution(execution)
        handle = _unwrap(
            controls._call(
                self._handle.compile_threshold,
                _dumps(quantity._wire()),
                threshold,
                **_image_controls(controls),
            )
        )
        return CompiledBridgeImage(handle, controls)

    @outcome_operation
    def execute(self, *, execution: Execution | None = None) -> BridgeImage:
        """Evaluate the declared mapping on every compatible endpoint or paired row."""
        controls = self._execution if execution is None else resolve_execution(execution)
        return _bridge_image(
            _unwrap(controls._call(self._handle.execute, **_image_controls(controls)))
        )

    run = execute

    @artifact_export
    def export(
        self, *, artifact_id: str = "bridge-image", execution: Execution | None = None
    ) -> ExportedArtifact[BridgeImage]:
        """Retain the source, declarations and independent replay identities."""
        controls = self._execution if execution is None else resolve_execution(execution)
        data, result = _unwrap(
            controls._call(self._handle.export, artifact_id, **_image_controls(controls))
        )
        kind = "scientific_bridge_exact_image_v1"
        return ExportedArtifact(
            bytes(data),
            kind,
            ArtifactExpectation(
                kind, {"expected_program": self.program_identity, "expected_result": result}
            ),
        )


def compile_identified_set_image(
    contract: BridgeContract,
    source: IdentifiedSetSource,
    *,
    domain: tuple[float, float],
    execution: Execution | None = None,
) -> CompiledBridgeImage:
    """Compile the exact image of the complete source interval on the declared mapping domain."""
    controls = resolve_execution(execution)
    handle = _unwrap(
        controls._call(
            _native.compile_identified_set_image,
            _dumps(contract.to_wire()),
            _dumps(source.quantity._wire()),
            (source.lower, source.upper),
            source.claim_identity,
            domain,
            **_image_controls(controls),
        )
    )
    return CompiledBridgeImage(handle, controls)


def compile_joint_outcome_image(
    source: JointDistributionArtifact,
    outputs: Sequence[Sequence[OutcomeMapTerm]],
    *,
    execution: Execution | None = None,
) -> CompiledBridgeImage:
    """Compile one sum of mapped coordinates per output, retaining the joint source law."""
    from .outcomes import require_success

    controls = resolve_execution(execution)
    terms = [
        [(_dumps(term.contract.to_wire()), term.domain) for term in output] for output in outputs
    ]
    handle = _unwrap(
        controls._call(
            _native.compile_joint_outcome_image,
            require_success(source)._native,
            terms,
            **_image_controls(controls),
        )
    )
    return CompiledBridgeImage(handle, controls)


@outcome_operation
@artifact_consumer(
    proof="Recompile the source and declarations and reproduce the identified extrema or full weighted joint law.",
    replayable=True,
    identity=("expected_program", "expected_result"),
)
def consume_bridge_image(
    artifact: bytes,
    *,
    expected_program: str,
    expected_result: str,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> BridgeImage:
    """Replay the source under independently retained program and result identities.

    Supply ``retained_identity`` to verify the exact exported bytes before replay.
    """
    payload = container_bytes(artifact)
    _retained.admit(
        payload,
        retained_identity,
        "antecedent.scientific_bridge.consume_bridge_image",
        "antecedent.scientific_bridge.consume_bridge_image",
        bound=True,
    )
    controls = resolve_execution(execution)
    handle = _unwrap(
        controls._call(
            _native.consume_scientific_bridge_image,
            payload,
            expected_program,
            expected_result,
            **_image_controls(controls),
        )
    )
    return _bridge_image(handle)


def compile_posterior_bridge_interval(
    contract: BridgeContract,
    posterior: JointDistributionArtifact,
    *,
    intercept_shift: ScientificQuantity,
    slope_shift: ScientificQuantity,
    domain: tuple[float, float],
    level: float,
    execution: Execution | None = None,
) -> CompiledBridgeImage:
    """Map each joint posterior row with its own affine coefficients and take equal-tailed quantiles.

    The named shifts are deviations from the reference intercept and slope in the contract.
    The intercept shift has target units. Supply the slope shift in ``target/source`` units.
    """
    from .outcomes import require_success

    controls = resolve_execution(execution)
    handle = _unwrap(
        controls._call(
            _native.compile_posterior_bridge_interval,
            require_success(posterior)._native,
            _dumps(contract.to_wire()),
            _dumps(intercept_shift._wire()),
            _dumps(slope_shift._wire()),
            domain,
            level,
            **_image_controls(controls),
        )
    )
    return CompiledBridgeImage(handle, controls)


def compile_trial_bridge_confidence_interval(
    contract: BridgeContract,
    study: SharedValidationTrials | IndependentTrialStudy,
    *,
    replicates: int,
    level: float,
    seed: int,
    release_design: Literal["shared_uniform_gaussian_v1", "independent_shifted_uniform_v1"]
    | None = None,
    execution: Execution | None = None,
) -> CompiledBridgeImage:
    """Bind every trial in the refit experiment and name its calibration design.

    Specifying a release design also declares its distributional and independence
    premises. Publication requires the matching current coverage record.
    """
    source: tuple[str, list[float]] | None
    if isinstance(study, SharedValidationTrials):
        source = None
    elif isinstance(study, IndependentTrialStudy):
        source = (study.study_id, list(study.surrogate_effects))
    else:
        raise CausalTypeError("study must be SharedValidationTrials or IndependentTrialStudy")
    controls = resolve_execution(execution)
    handle = _unwrap(
        controls._call(
            _native.compile_trial_bridge_confidence_interval,
            _dumps(contract.to_wire()),
            source,
            replicates,
            level,
            _seed(seed),
            release_design,
            **_image_controls(controls),
        )
    )
    return CompiledBridgeImage(handle, controls)


prepare = _FamilyPreparation(
    compile_identified_set_image,
    compile_joint_outcome_image,
    compile_posterior_bridge_interval,
    compile_trial_bridge_confidence_interval,
)
