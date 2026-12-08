"""Bind a checked arrived decision to an evidence-ledger generation.

The host supplies row identities and separately retains the binding and ledger head. This
adapter checks the native proposal and arrival computations. The adaptive route additionally
matches identities to its replayed participant source; neither route establishes the external
truth of the host's rows or snapshot.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from . import _reason_details as reason_details
from . import evidence_ledger as el
from .artifacts import artifact_identity
from .decision import Contract, Decision
from .errors import CausalTypeError, CausalValueError, StructuredRefusal
from .evidence_generation import (
    EvidenceGenerationBinding,
    check_evidence_generation,
    register_evidence_generation,
)
from .execution import Execution, resolve_execution
from .outcomes import require_success
from .propagation_chain import consume_propagation_chain
from .proposal_arrival import (
    AdaptiveArrivedStudy,
    AdaptiveChoiceArrivedStudy,
    ArrivalDecision,
    ArrivedStudy,
    LongitudinalArrivedStudy,
    consume_arrival,
    consume_arrival_decision,
)
from .proposals import ProposalBundle
from .repair import HedgeContract
from .results.sources import MeanSource

__all__ = [
    "ArrivalLedgerBinding",
    "current_arrival_decision",
    "register_arrival_decision",
]


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ArrivalLedgerBinding:
    """Versioned host-retained binding to a ledger source and result."""

    generation: str
    source: str
    result: str
    proposal: str
    decision_contract: str
    failure_contract: str
    active_artifact: str
    control_artifact: str
    contrast_artifact: str
    active_identity: str
    control_identity: str
    contrast_identity: str
    choice: str | None
    snapshot: str
    version: int = 1
    receipt_artifact: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a portable declaration, to be retained with its separate identity."""
        wire = asdict(self)
        if self.receipt_artifact is None:
            del wire["receipt_artifact"]
        return wire

    @classmethod
    def from_dict(
        cls, wire: Mapping[str, Any]
    ) -> (
        ArrivalLedgerBinding
        | _AdaptiveArrivalLedgerBinding
        | _AdaptiveChoiceArrivalLedgerBinding
        | _LongitudinalArrivalLedgerBinding
    ):
        """Read a binding; :func:`current_arrival_decision` verifies it on use."""
        if wire.get("kind") == "adaptive":
            return _AdaptiveArrivalLedgerBinding.from_dict(wire)
        if wire.get("kind") == "adaptive_choice":
            return _AdaptiveChoiceArrivalLedgerBinding.from_dict(wire)
        if wire.get("kind") == "longitudinal":
            return _LongitudinalArrivalLedgerBinding.from_dict(wire)
        try:
            value = cls(**dict(wire))
        except (TypeError, ValueError) as error:
            raise CausalValueError(f"invalid arrival ledger binding: {error}") from error
        if value.version != 1:
            raise CausalValueError("unsupported arrival ledger binding version")
        return value

    @property
    def identity(self) -> str:
        """Digest to retain independently of this binding."""
        return _digest(self.to_dict())


def _register_fixed_arrival_decision(
    ledger: el.EvidenceLedger,
    bundle: ProposalBundle,
    candidate_id: str,
    study: ArrivedStudy,
    decision: Contract,
    *,
    failure: HedgeContract,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    retained_repair: str,
    retained_ranking: str,
    observations: Sequence[tuple[str, el.ObservationKey]],
    execution: Execution | None = None,
) -> tuple[ArrivalLedgerBinding, ArrivalDecision]:
    """Recompute the checked trial decision and register its declared rows with the ledger.

    The proposal and producer artifacts are independently retained by the caller. ``observations``
    are the host's row identities for the delivered trial; their count and uniqueness are checked,
    but their association with the snapshot is a host assertion. Registration is two native ledger
    operations; callers must serialize writes to the ledger.
    """
    if not isinstance(ledger, el.EvidenceLedger) or not isinstance(bundle, ProposalBundle):
        raise CausalTypeError("registration needs an EvidenceLedger and ProposalBundle")
    if bundle.identity != expected_proposal:
        raise CausalValueError("proposal identity differs from the retained identity")
    if (
        artifact_identity(repair_artifact) != retained_repair
        or artifact_identity(ranking_artifact) != retained_ranking
    ):
        raise CausalValueError("producer artifact differs from its retained identity")
    arrived = bundle.recompute_decision(
        candidate_id,
        study,
        decision,
        failure=failure,
        repair_artifact=repair_artifact,
        ranking_artifact=ranking_artifact,
        execution=execution,
    )
    if arrived.active is None or arrived.control is None or arrived.contrast_program is None:
        raise CausalValueError("this ledger binding requires two fixed trial arm artifacts")
    active, control = arrived.active.to_dict(), arrived.control.to_dict()
    if active["snapshot"] != control["snapshot"] or active["sample_size"] != control["sample_size"]:
        raise CausalValueError("arrived arms do not share a trial snapshot and sample size")
    rows = tuple(observations)
    ids = tuple(el.observation_id(domain, key) for domain, key in rows)
    if len(ids) != active["sample_size"] or len(set(ids)) != len(ids):
        raise CausalValueError(
            "declared trial row identities must be unique and match the sample size"
        )
    active_artifact = artifact_identity(bytes(arrived.active.export()))
    control_artifact = artifact_identity(bytes(arrived.control.export()))
    contrast_artifact = artifact_identity(bytes(arrived.contrast_program.export()))
    declaration = {
        "proposal": expected_proposal,
        "candidate": candidate_id,
        "decision_contract": decision.identity,
        "active_artifact": active_artifact,
        "control_artifact": control_artifact,
        "contrast_artifact": contrast_artifact,
        "active_identity": arrived.active.identity,
        "control_identity": arrived.control.identity,
        "contrast_identity": arrived.contrast_program.identity,
        "choice": arrived.decision.choice,
        "snapshot": active["snapshot"],
        "observations": sorted(ids),
    }
    generation = _digest(declaration)
    native_binding = register_evidence_generation(
        ledger,
        authority_identity=generation,
        source_kind="experiment",
        observations=rows,
        expected_count=active["sample_size"],
    )
    binding = ArrivalLedgerBinding(
        generation=generation,
        source=native_binding.source,
        result=native_binding.result,
        proposal=expected_proposal,
        decision_contract=decision.identity,
        failure_contract=failure.contract_id,
        active_artifact=active_artifact,
        control_artifact=control_artifact,
        contrast_artifact=contrast_artifact,
        active_identity=arrived.active.identity,
        control_identity=arrived.control.identity,
        contrast_identity=arrived.contrast_program.identity,
        choice=arrived.decision.choice,
        snapshot=active["snapshot"],
        receipt_artifact=artifact_identity(bytes(arrived.export())),
    )
    return binding, arrived


def _current_fixed_arrival_decision(
    ledger: el.EvidenceLedger,
    binding: ArrivalLedgerBinding,
    arrived: ArrivalDecision,
    *,
    retained_binding: str,
    expected_head: str,
    execution: Execution | None = None,
) -> Decision:
    """Return the decision only if the retained binding and current ledger standing agree.

    ``expected_head`` must come from the host's trusted current revision, not the artifact. The
    host must make this check and publication atomic with respect to ledger writes.
    """
    if (
        not isinstance(ledger, el.EvidenceLedger)
        or not isinstance(binding, ArrivalLedgerBinding)
        or not isinstance(arrived, ArrivalDecision)
    ):
        raise CausalTypeError("current use needs a ledger, binding and arrived decision")
    if binding.version != 1:
        raise CausalValueError("unsupported arrival ledger binding version")
    if binding.identity != retained_binding:
        raise CausalValueError("arrival binding differs from its retained identity")
    if arrived.active is None or arrived.control is None or arrived.contrast_program is None:
        raise CausalValueError("this ledger binding requires two fixed trial arm artifacts")
    native_binding = EvidenceGenerationBinding(
        binding.generation, binding.source, binding.result, "experiment"
    )
    check_evidence_generation(
        ledger,
        native_binding,
        retained_binding=native_binding.identity,
        expected_authority=binding.generation,
        expected_head=expected_head,
    )
    if (
        arrived.active.identity != binding.active_identity
        or arrived.control.identity != binding.control_identity
        or arrived.contrast_program.identity != binding.contrast_identity
        or artifact_identity(bytes(arrived.active.export())) != binding.active_artifact
        or artifact_identity(bytes(arrived.control.export())) != binding.control_artifact
        or artifact_identity(bytes(arrived.contrast_program.export())) != binding.contrast_artifact
        or arrived.active.proposal_identity != binding.proposal
        or arrived.control.proposal_identity != binding.proposal
        or arrived.active.to_dict()["snapshot"] != binding.snapshot
        or arrived.control.to_dict()["snapshot"] != binding.snapshot
        or arrived.decision.choice != binding.choice
        or arrived.decision._contract.identity != binding.decision_contract
        or tuple(arrived.decision.source.evidence)
        != (binding.active_identity, binding.control_identity)
    ):
        raise CausalValueError("arrived decision differs from the retained generation")
    if binding.receipt_artifact is not None:
        replayed = consume_arrival_decision(
            bytes(arrived.export()),
            expected_proposal=binding.proposal,
            retained_identity=binding.receipt_artifact,
            execution=execution,
        )
        if (
            replayed._body != arrived.decision._body
            or replayed.source != arrived.decision.source
            or replayed.contract.identity != binding.decision_contract
        ):
            raise CausalValueError("arrived decision report differs from the retained receipt")
        if ledger.head != expected_head:
            raise CausalValueError("ledger head changed during current-use check")
        return replayed
    active = consume_arrival(
        bytes(arrived.active.export()),
        expected_proposal=binding.proposal,
        retained_identity=binding.active_artifact,
        execution=execution,
    )
    control = consume_arrival(
        bytes(arrived.control.export()),
        expected_proposal=binding.proposal,
        retained_identity=binding.control_artifact,
        execution=execution,
    )
    program = require_success(
        consume_propagation_chain(
            bytes(arrived.contrast_program.export()),
            expected_identity=binding.contrast_identity,
            retained_identity=binding.contrast_artifact,
            execution=execution,
        )
    )
    contract = arrived.decision._contract
    state = arrived.decision.source.coordinates
    if len(state) != 1:
        raise CausalValueError("arrived decision has no single state coordinate")
    source = MeanSource(
        coordinates=state,
        means=(program.answer.value("mean"),),
        provider_id="antecedent.proposal_arrival",
        snapshot_id=binding.snapshot,
        causal_contract_id=binding.failure_contract,
        evidence=(active.identity, control.identity),
    )
    recomputed = require_success(contract.evaluate(source, execution=execution))
    if not isinstance(recomputed, Decision):
        raise CausalValueError("replayed decision is not an ordinary decision")
    if recomputed.choice != binding.choice:
        raise CausalValueError("replayed decision differs from the retained generation")
    if ledger.head != expected_head:
        raise CausalValueError("ledger head changed during current-use check")
    return recomputed


@dataclass(frozen=True, slots=True)
class _AdaptiveArrivalLedgerBinding:
    """Retained link from a replayed participant arrival to ledger standing."""

    generation: str
    source: str
    result: str
    proposal: str
    decision_contract: str
    receipt_artifact: str
    monitoring_identity: str
    source_identity: str
    snapshot: str
    version: int = 1
    kind: str = "adaptive"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, wire: Mapping[str, Any]) -> _AdaptiveArrivalLedgerBinding:
        try:
            value = cls(**dict(wire))
        except (TypeError, ValueError) as error:
            raise CausalValueError(f"invalid adaptive arrival ledger binding: {error}") from error
        if value.version != 1 or value.kind != "adaptive":
            raise CausalValueError("unsupported adaptive arrival ledger binding version or kind")
        return value

    @property
    def identity(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class _LongitudinalArrivalLedgerBinding:
    generation: str
    source: str
    result: str
    proposal: str
    decision_contract: str
    receipt_artifact: str
    plan_identity: str
    source_artifact: str
    observation_namespace: str
    version: int = 1
    kind: str = "longitudinal"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, wire: Mapping[str, Any]) -> _LongitudinalArrivalLedgerBinding:
        try:
            value = cls(**dict(wire))
        except (TypeError, ValueError) as error:
            raise CausalValueError(
                f"invalid longitudinal arrival ledger binding: {error}"
            ) from error
        if value.version != 1 or value.kind != "longitudinal":
            raise CausalValueError("unsupported longitudinal arrival ledger binding")
        return value

    @property
    def identity(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class _AdaptiveChoiceArrivalLedgerBinding:
    """Retained link from an authenticated choice-experiment log to ledger standing."""

    generation: str
    source: str
    result: str
    proposal: str
    decision_contract: str
    receipt_artifact: str
    plan_identity: str
    source_artifact: str
    observation_namespace: str
    version: int = 1
    kind: str = "adaptive_choice"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, wire: Mapping[str, Any]) -> _AdaptiveChoiceArrivalLedgerBinding:
        try:
            value = cls(**dict(wire))
        except (TypeError, ValueError) as error:
            raise CausalValueError(
                f"invalid adaptive choice arrival ledger binding: {error}"
            ) from error
        if value.version != 1 or value.kind != "adaptive_choice":
            raise CausalValueError("unsupported adaptive choice arrival ledger binding")
        return value

    @property
    def identity(self) -> str:
        return _digest(self.to_dict())


def _register_longitudinal_arrival_decision(
    ledger: el.EvidenceLedger,
    bundle: ProposalBundle,
    candidate_id: str,
    study: LongitudinalArrivedStudy,
    decision: Contract,
    *,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    retained_repair: str,
    retained_ranking: str,
    observations: Sequence[tuple[str, el.ObservationKey]],
    execution: Execution | None,
) -> tuple[_LongitudinalArrivalLedgerBinding, ArrivalDecision]:
    from . import _native

    if not isinstance(ledger, el.EvidenceLedger) or not isinstance(bundle, ProposalBundle):
        raise CausalTypeError("registration needs an EvidenceLedger and ProposalBundle")
    if bundle.identity != expected_proposal:
        raise CausalValueError("proposal identity differs from the retained identity")
    if (
        artifact_identity(repair_artifact) != retained_repair
        or artifact_identity(ranking_artifact) != retained_ranking
    ):
        raise CausalValueError("producer artifact differs from its retained identity")
    observation_namespace = study.plan.observation_namespace
    if not isinstance(observation_namespace, str) or not observation_namespace.strip():
        raise CausalValueError(
            "longitudinal registration needs the proposal-bound observation namespace"
        )
    policy = resolve_execution(execution)
    expected_ids = tuple(
        policy._call(
            _native.replay_longitudinal_episode_ids,
            study.artifact,
            study.retained_artifact,
            observation_namespace,
            policy.seed,
        )
    )
    rows = tuple(observations)
    ids = tuple(el.observation_id(domain, key) for domain, key in rows)
    if (
        len(set(expected_ids)) != len(expected_ids)
        or len(ids) != len(expected_ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(expected_ids)
    ):
        raise CausalValueError("ledger observation identities differ from the replayed episodes")
    arrived = bundle.recompute_decision(
        candidate_id,
        study,
        decision,
        repair_artifact=repair_artifact,
        ranking_artifact=ranking_artifact,
        expected_proposal=expected_proposal,
        execution=execution,
    )
    receipt = artifact_identity(bytes(arrived.export()))
    declaration = {
        "proposal": expected_proposal,
        "candidate": candidate_id,
        "decision_contract": decision.identity,
        "receipt": receipt,
        "plan": study.plan.identity,
        "source_artifact": study.retained_artifact,
        "observation_namespace": observation_namespace,
        "observations": sorted(expected_ids),
    }
    generation = _digest(declaration)
    native = register_evidence_generation(
        ledger,
        authority_identity=generation,
        source_kind="observation_set",
        observations=rows,
        expected_count=len(expected_ids),
    )
    return _LongitudinalArrivalLedgerBinding(
        generation,
        native.source,
        native.result,
        expected_proposal,
        decision.identity,
        receipt,
        study.plan.identity,
        study.retained_artifact,
        observation_namespace,
    ), arrived


def _register_adaptive_choice_arrival_decision(
    ledger: el.EvidenceLedger,
    bundle: ProposalBundle,
    candidate_id: str,
    study: AdaptiveChoiceArrivedStudy,
    decision: Contract,
    *,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    retained_repair: str,
    retained_ranking: str,
    observations: Sequence[tuple[str, el.ObservationKey]],
    execution: Execution | None,
) -> tuple[_AdaptiveChoiceArrivalLedgerBinding, ArrivalDecision]:
    """Authenticate the choice log, replay the decision and register its response rows.

    The ledger keys must be exactly the response identities of the authenticated log, one per
    presented task, in the plan's participant namespace. Rows and their snapshot remain host
    assertions; writes to the ledger must be serialized by the host.
    """
    if not isinstance(ledger, el.EvidenceLedger) or not isinstance(bundle, ProposalBundle):
        raise CausalTypeError("registration needs an EvidenceLedger and ProposalBundle")
    if bundle.identity != expected_proposal:
        raise CausalValueError("proposal identity differs from the retained identity")
    if (
        artifact_identity(repair_artifact) != retained_repair
        or artifact_identity(ranking_artifact) != retained_ranking
    ):
        raise CausalValueError("producer artifact differs from its retained identity")
    namespace = study.plan.participant_namespace
    arrived = bundle.recompute_decision(
        candidate_id,
        study,
        decision,
        repair_artifact=repair_artifact,
        ranking_artifact=ranking_artifact,
        expected_proposal=expected_proposal,
        execution=execution,
    )
    expected_ids = arrived.observation_ids
    if expected_ids is None:
        raise CausalValueError("the replayed decision has no authenticated response identities")
    rows = tuple(observations)
    ids = tuple(el.observation_id(domain, key) for domain, key in rows)
    if (
        len(set(expected_ids)) != len(expected_ids)
        or len(ids) != len(expected_ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(expected_ids)
    ):
        raise StructuredRefusal(
            {
                "code": "invalid_argument",
                "stage": "registration",
                "detail": reason_details.adaptive_choice.LEDGER_IDENTITY_MISMATCH,
                "message": "ledger observation identities differ from the replayed responses",
            }
        )
    receipt = artifact_identity(bytes(arrived.export()))
    declaration = {
        "proposal": expected_proposal,
        "candidate": candidate_id,
        "decision_contract": decision.identity,
        "receipt": receipt,
        "plan": study.plan.identity,
        "source_artifact": study.retained_artifact,
        "observation_namespace": namespace,
        "observations": sorted(expected_ids),
    }
    generation = _digest(declaration)
    native = register_evidence_generation(
        ledger,
        authority_identity=generation,
        source_kind="experiment",
        observations=rows,
        expected_count=len(expected_ids),
    )
    return _AdaptiveChoiceArrivalLedgerBinding(
        generation,
        native.source,
        native.result,
        expected_proposal,
        decision.identity,
        receipt,
        study.plan.identity,
        study.retained_artifact,
        namespace,
    ), arrived


def _register_adaptive_arrival_decision(
    ledger: el.EvidenceLedger,
    bundle: ProposalBundle,
    candidate_id: str,
    study: AdaptiveArrivedStudy,
    decision: Contract,
    *,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    retained_repair: str,
    retained_ranking: str,
    observations: Sequence[tuple[str, el.ObservationKey]],
    execution: Execution | None = None,
) -> tuple[_AdaptiveArrivalLedgerBinding, ArrivalDecision]:
    """Replay the adaptive source and checked arrival before registering its participants.

    The native source replay checks declared participant rows against the procedure's available
    aggregate history. The supplied ledger keys must produce exactly those replayed observation
    identities; they are not accepted solely on a caller-supplied count or digest. External row
    truth and concurrent serialization of the two ledger writes remain host responsibilities.
    """
    from .adaptive_inference import consume_adaptive_monitoring_contract_artifact

    if not isinstance(ledger, el.EvidenceLedger) or not isinstance(bundle, ProposalBundle):
        raise CausalTypeError("registration needs an EvidenceLedger and ProposalBundle")
    if not isinstance(study, AdaptiveArrivedStudy):
        raise CausalTypeError("adaptive registration needs an AdaptiveArrivedStudy")
    if bundle.identity != expected_proposal:
        raise CausalValueError("proposal identity differs from the retained identity")
    if (
        artifact_identity(repair_artifact) != retained_repair
        or artifact_identity(ranking_artifact) != retained_ranking
    ):
        raise CausalValueError("producer artifact differs from its retained identity")
    replay = require_success(
        consume_adaptive_monitoring_contract_artifact(
            study.artifact,
            study.monitoring_identity,
            retained_identity=study.retained_artifact,
            expected_source_identity=study.source_identity,
        )
    )
    source = replay.participant_source
    if source is None or source["identity"] != study.source_identity:
        raise CausalValueError("adaptive monitoring has no verified participant source")
    rows = tuple(observations)
    ids = tuple(el.observation_id(domain, key) for domain, key in rows)
    native_ids = tuple(source["observation_ids"])
    if len(ids) != len(native_ids) or len(set(ids)) != len(ids) or set(ids) != set(native_ids):
        raise CausalValueError("ledger participant identities differ from the replayed source")
    arrived = bundle.recompute_decision(
        candidate_id,
        study,
        decision,
        repair_artifact=repair_artifact,
        ranking_artifact=ranking_artifact,
        expected_proposal=expected_proposal,
        execution=execution,
    )
    receipt = artifact_identity(bytes(arrived.export()))
    declaration = {
        "proposal": expected_proposal,
        "candidate": candidate_id,
        "decision_contract": decision.identity,
        "receipt": receipt,
        "monitoring_identity": study.monitoring_identity,
        "source_identity": study.source_identity,
        "snapshot": source["snapshot"],
        "observations": sorted(native_ids),
    }
    generation = _digest(declaration)
    native = register_evidence_generation(
        ledger,
        authority_identity=generation,
        source_kind="experiment",
        observations=rows,
        expected_count=len(native_ids),
    )
    return _AdaptiveArrivalLedgerBinding(
        generation=generation,
        source=native.source,
        result=native.result,
        proposal=expected_proposal,
        decision_contract=decision.identity,
        receipt_artifact=receipt,
        monitoring_identity=study.monitoring_identity,
        source_identity=study.source_identity,
        snapshot=source["snapshot"],
    ), arrived


def _current_replayed_arrival_decision(
    ledger: el.EvidenceLedger,
    binding: _AdaptiveArrivalLedgerBinding
    | _AdaptiveChoiceArrivalLedgerBinding
    | _LongitudinalArrivalLedgerBinding,
    arrived: ArrivalDecision,
    *,
    retained_binding: str,
    expected_head: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay the retained decision only while its native ledger generation remains current."""
    if (
        not isinstance(ledger, el.EvidenceLedger)
        or not isinstance(
            binding,
            (
                _AdaptiveArrivalLedgerBinding,
                _AdaptiveChoiceArrivalLedgerBinding,
                _LongitudinalArrivalLedgerBinding,
            ),
        )
        or not isinstance(arrived, ArrivalDecision)
    ):
        raise CausalTypeError("current use needs a ledger, retained binding and arrived decision")
    if (
        binding.version != 1
        or binding.kind not in ("adaptive", "adaptive_choice", "longitudinal")
        or binding.identity != retained_binding
    ):
        raise CausalValueError("arrival binding differs from its retained identity")
    kind = (
        "observation_set"
        if isinstance(binding, _LongitudinalArrivalLedgerBinding)
        else "experiment"
    )
    native = EvidenceGenerationBinding(binding.generation, binding.source, binding.result, kind)
    check_evidence_generation(
        ledger,
        native,
        retained_binding=native.identity,
        expected_authority=binding.generation,
        expected_head=expected_head,
    )
    replayed = consume_arrival_decision(
        bytes(arrived.export()),
        expected_proposal=binding.proposal,
        retained_identity=binding.receipt_artifact,
        execution=execution,
    )
    from .joint_distribution import JointDistributionArtifact

    source, original = replayed.source, arrived.decision.source
    if isinstance(source, JointDistributionArtifact) and isinstance(
        original, JointDistributionArtifact
    ):
        source_matches = bytes(source.export("arrival")) == bytes(original.export("arrival"))
    else:
        source_matches = source == original
    if (
        replayed._body != arrived.decision._body
        or not source_matches
        or replayed.contract.identity != binding.decision_contract
    ):
        raise CausalValueError("arrived decision differs from the retained receipt")
    if ledger.head != expected_head:
        raise CausalValueError("ledger head changed during current-use check")
    return replayed


def register_arrival_decision(
    ledger: el.EvidenceLedger,
    bundle: ProposalBundle,
    candidate_id: str,
    study: ArrivedStudy
    | AdaptiveArrivedStudy
    | AdaptiveChoiceArrivedStudy
    | LongitudinalArrivedStudy,
    decision: Contract,
    *,
    failure: HedgeContract | None = None,
    repair_artifact: bytes,
    ranking_artifact: bytes,
    expected_proposal: str,
    retained_repair: str,
    retained_ranking: str,
    observations: Sequence[tuple[str, el.ObservationKey]],
    execution: Execution | None = None,
) -> tuple[
    ArrivalLedgerBinding
    | _AdaptiveArrivalLedgerBinding
    | _AdaptiveChoiceArrivalLedgerBinding
    | _LongitudinalArrivalLedgerBinding,
    ArrivalDecision,
]:
    """Recompute an arrival, then register its checked evidence generation."""
    if isinstance(study, AdaptiveChoiceArrivedStudy):
        return _register_adaptive_choice_arrival_decision(
            ledger,
            bundle,
            candidate_id,
            study,
            decision,
            repair_artifact=repair_artifact,
            ranking_artifact=ranking_artifact,
            expected_proposal=expected_proposal,
            retained_repair=retained_repair,
            retained_ranking=retained_ranking,
            observations=observations,
            execution=execution,
        )
    if isinstance(study, LongitudinalArrivedStudy):
        return _register_longitudinal_arrival_decision(
            ledger,
            bundle,
            candidate_id,
            study,
            decision,
            repair_artifact=repair_artifact,
            ranking_artifact=ranking_artifact,
            expected_proposal=expected_proposal,
            retained_repair=retained_repair,
            retained_ranking=retained_ranking,
            observations=observations,
            execution=execution,
        )
    if isinstance(study, AdaptiveArrivedStudy):
        return _register_adaptive_arrival_decision(
            ledger,
            bundle,
            candidate_id,
            study,
            decision,
            repair_artifact=repair_artifact,
            ranking_artifact=ranking_artifact,
            expected_proposal=expected_proposal,
            retained_repair=retained_repair,
            retained_ranking=retained_ranking,
            observations=observations,
            execution=execution,
        )
    if isinstance(study, ArrivedStudy) and isinstance(failure, HedgeContract):
        return _register_fixed_arrival_decision(
            ledger,
            bundle,
            candidate_id,
            study,
            decision,
            failure=failure,
            repair_artifact=repair_artifact,
            ranking_artifact=ranking_artifact,
            expected_proposal=expected_proposal,
            retained_repair=retained_repair,
            retained_ranking=retained_ranking,
            observations=observations,
            execution=execution,
        )
    raise CausalTypeError("fixed registration needs an ArrivedStudy and HedgeContract")


def current_arrival_decision(
    ledger: el.EvidenceLedger,
    binding: ArrivalLedgerBinding
    | _AdaptiveArrivalLedgerBinding
    | _AdaptiveChoiceArrivalLedgerBinding
    | _LongitudinalArrivalLedgerBinding,
    arrived: ArrivalDecision,
    *,
    retained_binding: str,
    expected_head: str,
    execution: Execution | None = None,
) -> Decision:
    """Replay an arrival only if its retained binding and ledger standing are current."""
    if isinstance(
        binding,
        (
            _AdaptiveArrivalLedgerBinding,
            _AdaptiveChoiceArrivalLedgerBinding,
            _LongitudinalArrivalLedgerBinding,
        ),
    ):
        return _current_replayed_arrival_decision(
            ledger,
            binding,
            arrived,
            retained_binding=retained_binding,
            expected_head=expected_head,
            execution=execution,
        )
    return _current_fixed_arrival_decision(
        ledger,
        binding,
        arrived,
        retained_binding=retained_binding,
        expected_head=expected_head,
        execution=execution,
    )
