"""Typed artifact dispatch. Family consumers retain their scientific authority."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from functools import wraps
from importlib import import_module
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar, overload

from . import _retained
from ._freeze import freeze, thaw
from ._scientific import ScientificResult
from .errors import CausalSerializationError, CausalTypeError, CausalValueError
from .execution import Execution

T = TypeVar("T")
# The result type is a read-only label: no result value is accepted or mutated.
ArtifactT_co = TypeVar("ArtifactT_co", covariant=True)
P = ParamSpec("P")

_PERIOD_ARTIFACT_KINDS = frozenset(
    {"ANTECEDENT-PERIOD-REFRESH", "ANTECEDENT-PERIOD-REFRESH-SUMMARY"}
)


if TYPE_CHECKING:
    from ._compiled_robust import CompiledRobustDecision
    from .recalc_composite import CompositeSession


@dataclass(repr=False, frozen=True, slots=True)
class ArtifactExpectation(ScientificResult):
    """A family-specific identity binding retained separately from container bytes."""

    kind: str
    identity: Any

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise CausalTypeError("ArtifactExpectation.kind must be a nonempty string")
        ScientificResult.__post_init__(self)


@dataclass(repr=False, frozen=True, slots=True)
class ArtifactAcceptance(ScientificResult):
    """How a consumer took up an artifact: what was checked and what can be done with it.

    Fields:

    * ``status`` -- ``"replayed"`` (the consumer recomputed the content), ``"loaded"`` (the
      recorded content was read and checked, not recomputed) or ``"unavailable"`` (nothing was
      accepted, as for a plain :func:`antecedent.artifacts.inspect`). Read it first, or use
      :attr:`replayed` and :attr:`answer_available`.
    * ``identity_bound`` -- whether the artifact was checked against an identity the consumer
      retained independently of the bytes.
    * ``replayable`` / ``resumable`` -- whether the artifact can be recomputed, or resumed, from
      what it carries.
    * ``recognized`` -- whether the consumer recognized the artifact kind. Default ``True``.
    * ``proof`` -- the consumer's proof record, when it produces one.
    * ``unresolved`` -- what the consumer could not resolve.
    """

    status: str
    identity_bound: bool
    replayable: bool
    resumable: bool
    recognized: bool = True
    proof: str | None = None
    unresolved: tuple[str, ...] = ()

    @property
    def replayed(self) -> bool:
        """True when the consumer recomputed the artifact (``status == "replayed"``)."""
        return self.status == "replayed"

    @property
    def answer_available(self) -> bool:
        """Whether the recorded answer is kept on load (loaded or replayed), as on ``Acceptance``."""
        return self.status in ("replayed", "loaded")


@dataclass(repr=False, frozen=True, slots=True)
class ExportedArtifact(ScientificResult, Generic[ArtifactT_co]):
    """A study container and the independently retainable expectation of its invariant.

    ``data`` is always a ``study`` container. A result's family artifact travels in it as one
    embedded node: ``kind`` names that artifact's family, ``family_data`` is its bytes as the
    family's own reader takes them, and ``family_identity`` is the identity the family retains.
    ``expectation`` is the container's: pass it to :func:`antecedent.load`, which verifies the
    node with the family's reader and returns what that reader returns.
    """

    data: bytes
    kind: str
    expectation: ArtifactExpectation | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    _family_data: bytes | None = field(default=None, repr=False)
    _family_identity: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.data, (bytes, bytearray, memoryview)):
            raise CausalTypeError("ExportedArtifact.data must be bytes")
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise CausalTypeError("ExportedArtifact.kind must be a nonempty string")
        if not isinstance(self.metadata, Mapping):
            raise CausalTypeError("ExportedArtifact.metadata must be a mapping")
        if self.expectation is not None and not isinstance(self.expectation, ArtifactExpectation):
            raise CausalTypeError(
                "ExportedArtifact.expectation must be ArtifactExpectation or None"
            )
        object.__setattr__(self, "data", bytes(self.data))
        if self._family_data is None:
            # Rust writes every saved artifact's study container at the native producer; Python
            # never wraps one. Bare family bytes are not an exportable artifact.
            if not _is_study(self.data):
                if self.data.startswith(b"CAUSAL\0\0"):
                    # A container that does not open is damaged, not a retired format: the
                    # container reader's own refusal says why.
                    inspect_artifact(self.data)
                    raise CausalSerializationError(
                        "the artifact container does not open as a study"
                    )
                if self.kind == "study":
                    raise CausalSerializationError("a study artifact is a study container")
                from .compiled_study import refuse_bare_artifact

                refuse_bare_artifact(self.kind)
            from .compiled_study import is_bundle_study, open_family_payload

            found = None if is_bundle_study(self.data) else open_family_payload(self.data, None)
            if found is not None:
                # The family node supplies ``family_data`` and ``family_identity``; the container's
                # own invariant is the expectation a consumer retains.
                from . import _native

                _, node_identity, raw = found
                _, sections = _native.open_study_container(self.data, None, None, None, None)
                retained = _retained.artifact_identity(bytes(sections["invariant"]))
                object.__setattr__(self, "_family_data", raw)
                object.__setattr__(self, "_family_identity", node_identity)
                if self.expectation is None or self.expectation.kind != "study":
                    object.__setattr__(self, "expectation", ArtifactExpectation("study", retained))
        ScientificResult.__post_init__(self)

    @property
    def family_data(self) -> bytes:
        """The family artifact the container embeds, as its own reader takes it."""
        return self.data if self._family_data is None else self._family_data

    @property
    def family_identity(self) -> Any:
        """The identity the family retains for its artifact (``None`` when it states none)."""
        return (
            self._family_identity
            if self._family_data is not None
            else (None if self.expectation is None else self.expectation.identity)
        )

    def __bytes__(self) -> bytes:
        return self.data

    def export(self) -> ExportedArtifact[ArtifactT_co]:
        return self


@dataclass(frozen=True, slots=True)
class LoadContext:
    """Explicit sources for bundle consumption; never invokes a provider."""

    supplied_sources: Any = None
    actual_claims: Mapping[str, Any] | None = None
    execution: Execution | None = None
    composite_source: CompositeSession | None = None
    robust_source: CompiledRobustDecision | None = None

    def __post_init__(self) -> None:
        from .execution import Execution

        if self.robust_source is not None:
            from ._compiled_robust import CompiledRobustDecision

            if not isinstance(self.robust_source, CompiledRobustDecision):
                raise CausalTypeError(
                    "LoadContext.robust_source must be an independently compiled CompiledRobustDecision or None"
                )
        if self.composite_source is not None:
            from .recalc_composite import CompositeSession

            if not isinstance(self.composite_source, CompositeSession):
                raise CausalTypeError(
                    "LoadContext.composite_source must be a CompositeSession or None"
                )
        if self.execution is not None and not isinstance(self.execution, Execution):
            raise CausalTypeError("LoadContext.execution must be an Execution or None")
        if self.actual_claims is not None and not isinstance(self.actual_claims, Mapping):
            raise CausalTypeError("LoadContext.actual_claims must be a mapping or None")
        object.__setattr__(self, "supplied_sources", freeze(self.supplied_sources))
        object.__setattr__(self, "actual_claims", freeze(self.actual_claims))


def _load_execution(context: LoadContext | None, execution: Execution | None) -> Execution | None:
    if context is not None and not isinstance(context, LoadContext):
        raise CausalTypeError("context must be a LoadContext or None")
    if execution is not None and not isinstance(execution, Execution):
        raise CausalTypeError("execution must be an Execution or None")
    retained = None if context is None else context.execution
    if execution is not None and retained is not None and execution is not retained:
        raise CausalTypeError(
            "supply one Execution policy, or the same object in context and execution"
        )
    return execution if execution is not None else retained


@dataclass(repr=False, frozen=True, slots=True)
class ArtifactInspection(ScientificResult):
    """What an artifact container declares about itself, read without accepting it.

    Returned by :func:`antecedent.artifacts.inspect`. ``kind`` names the artifact format,
    ``manifest`` and ``metadata`` are the container's own declarations, and ``acceptance`` is
    ``"unavailable"``: inspection recomputes nothing and binds no identity. Load the artifact with
    its owning consumer to accept it.
    """

    kind: str
    manifest: Mapping[str, Any]
    metadata: Mapping[str, Any]
    acceptance: ArtifactAcceptance
    _data: bytes = field(repr=False)

    def export(self) -> ExportedArtifact[Any]:
        """The inspected bytes as an :class:`ExportedArtifact`, unchanged."""
        return ExportedArtifact(self._data, self.kind, metadata={"manifest": self.manifest})


def _is_study(data: Any) -> bool:
    """Whether ``data`` is a study container (read from its manifest, trusting nothing)."""
    raw = bytes(data)
    if not raw.startswith(b"CAUSAL\0\0"):
        return False
    try:
        return inspect_artifact(raw).kind == "study"
    except (CausalSerializationError, CausalTypeError, CausalValueError):
        return False


def container_bytes(value: Any) -> bytes:
    from .outcomes import require_success

    value = require_success(value)
    if isinstance(value, ExportedArtifact):
        return value.data
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise CausalTypeError(
        "an artifact is bytes or ExportedArtifact; read paths with Path.read_bytes()"
    )


@overload
def artifact_export(fn: Callable[P, ExportedArtifact[T]]) -> Callable[P, ExportedArtifact[T]]: ...


@overload
def artifact_export(fn: Callable[P, Any]) -> Callable[P, ExportedArtifact[Any]]: ...


def artifact_export(fn: Callable[P, Any]) -> Callable[P, ExportedArtifact[Any]]:
    """Canonical typed export adapter for family receipts.

    The public return is an ExportedArtifact. Raw bytes require explicit bytes(...).
    """

    @wraps(fn)
    def call(*args: P.args, **kwargs: P.kwargs) -> ExportedArtifact[Any]:
        receipt = fn(*args, **kwargs)
        return artifact_from_receipt(args[0] if args else None, receipt)

    call.__dict__["__signature__"] = inspect.signature(fn).replace(
        return_annotation=ExportedArtifact
    )
    call.__annotations__ = {**fn.__annotations__, "return": ExportedArtifact}
    return call


def artifact_consumer(
    *,
    proof: str,
    replayable: bool = False,
    resumable: bool = False,
    status: str = "replayed",
    identity: tuple[str, ...] = ("expected_identity",),
    input: str = "artifact",
    unresolved: tuple[str, ...] = (),
    acceptance: Callable[[Any, bool], ArtifactAcceptance] | None = None,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Record the proof of one explicitly audited semantic consumer.

    Apply only to a consumer that already verifies the stated contract on every
    successful return. A format discriminator or successful parsing is not proof.
    This adapter executes no extra parse and retains the exact native-backed value.
    """
    if not proof:
        raise ValueError("a semantic consumer must name its actual verification proof")

    def decorate(fn: Callable[P, T]) -> Callable[P, T]:
        signature = inspect.signature(fn)

        @wraps(fn)
        def call(*args: P.args, **kwargs: P.kwargs) -> T:
            arguments = signature.bind(*args, **kwargs).arguments
            result = fn(*args, **kwargs)
            retained = arguments.get("retained_identity")
            bound = any(arguments.get(name) is not None for name in identity) or (
                retained is not None and retained is not _retained.ADMITTED
            )
            receipt = (
                acceptance(result, bound)
                if acceptance is not None
                else ArtifactAcceptance(
                    status, bound, replayable, resumable, proof=proof, unresolved=unresolved
                )
            )
            raw = arguments.get(input)
            data = raw.encode("utf-8") if isinstance(raw, str) else container_bytes(raw)
            object.__setattr__(result, "acceptance", receipt)
            object.__setattr__(result, "_artifact_bytes", data)
            return result

        return call

    return decorate


# Native source-lineage envelopes with their own bounded framing. Their family
# consumers re-derive every number; recognition here only names the kind.
_SOURCE_ENVELOPE_MAGICS = (
    b"ANTE-SOURCE-EVIDENCE-1",
    b"ANTE-SOURCE-PROJECTION-1",
    b"ANTE-LAW-FUNCTIONAL-1",
    b"ANTE-SENSITIVITY-SOURCE-1",
)


def inspect_artifact(value: Any) -> ArtifactInspection:
    """Read an artifact container's kind, manifest and metadata without accepting it.

    ``value`` is the artifact bytes or an :class:`ExportedArtifact` (a successful
    :class:`~antecedent.Outcome` of one is unwrapped). Returns an :class:`ArtifactInspection`
    whose acceptance is ``"unavailable"``. Raises :class:`~antecedent.errors.CausalTypeError` for
    any other value, and :class:`~antecedent.errors.CausalSerializationError` for a truncated or
    malformed container.
    """
    from . import _native

    data = container_bytes(value)
    for magic, kind, version in (
        (b"ANTE-PAG-ID-1\0", "pag_identification_v1", 1),
        (b"ANTE-RPCMCI-LEARNED-1\0", "learned_rpcmci_v1", 1),
        (b"ANTE-RPCMCI-LEARNED-2\0", "learned_rpcmci_v2", 2),
        (b"ANTE-JOINT-SCENARIOS-1", "joint_scenarios_v1", 1),
        (b"ANTE-COMPILED-ROBUST-1", "compiled_robust_decision_v1", 1),
        (b"ANTECEDENT-LATENT-SOFT-INTERVENTION-1", "latent_soft_intervention_forecast_v1", 1),
        (b"ANTNOWCAST1", "nowcast_v1", 1),
    ):
        if data.startswith(magic):
            return ArtifactInspection(
                kind,
                {"artifact_kind": kind, "format_version": version},
                {},
                ArtifactAcceptance("unavailable", False, False, False),
                data,
            )
    if data.startswith(b"ANTE-JOINT-INTERVAL-1"):
        return ArtifactInspection(
            "joint_sensitivity_interval_v1",
            {"artifact_kind": "joint_sensitivity_interval_v1", "format_version": 1},
            {},
            ArtifactAcceptance("unavailable", False, False, False),
            data,
        )
    if data.startswith(b"ANTPOLICYPROG"):
        return ArtifactInspection(
            "policy_program_v1",
            {"artifact_kind": "policy_program_v1"},
            {},
            ArtifactAcceptance("unavailable", False, False, False),
            data,
        )
    for magic in _SOURCE_ENVELOPE_MAGICS:
        if data.startswith(magic):
            kind = magic.decode("ascii")
            return ArtifactInspection(
                kind,
                {"artifact_kind": kind},
                {},
                ArtifactAcceptance("unavailable", False, False, False),
                data,
            )
    if data.startswith(b"ANTECEDENT-TRANSPORT-VIEW\x01"):
        from .transport._wrap import _parse_view_envelope

        payload, _, identification, snapshot, carried_artifacts = _parse_view_envelope(data)
        carried = [item for item in (identification, *carried_artifacts) if item is not None]
        readings = [inspect_artifact(item).to_dict() for item in carried]
        if snapshot is not None:
            # The native failure snapshot is schema-versioned JSON without a
            # format discriminator; its owning consumer rechecks it on load.
            kind = "z_transport_failure_snapshot"
            readings.append(
                ArtifactInspection(
                    kind,
                    {"artifact_kind": kind},
                    {},
                    ArtifactAcceptance("unavailable", False, False, False),
                    snapshot,
                ).to_dict()
            )
        return ArtifactInspection(
            "ANTECEDENT-TRANSPORT-VIEW",
            {"artifact_kind": "ANTECEDENT-TRANSPORT-VIEW"},
            {"envelope": payload, "carried": readings},
            ArtifactAcceptance("unavailable", False, False, False),
            data,
        )
    if data.startswith((b"CAUSAL\0\0", b"ANTECEDENT-", b"ANTBOUNDPRIOR1", b"ANTSTALEBASE1")) or (
        data and data[0] >> 5 == 5
    ):
        raw = json.loads(_native.inspect_artifact_container(data))
        manifest = raw["manifest"]
        kind = manifest["artifact_kind"]
        kind = kind.get("other", "unknown") if isinstance(kind, dict) else kind
        return ArtifactInspection(
            kind,
            manifest,
            raw["metadata"],
            ArtifactAcceptance("unavailable", False, False, False),
            data,
        )
    # The discretized model owner uses its own bounded binary format: an
    # exact length-prefixed tag followed by a layout version. This is only a
    # discriminator; the selected native consumer re-derives every number.
    discretized_tag = b"antecedent.model.discretized_scm_artifact"
    discretized_prefix = len(discretized_tag).to_bytes(8, "little") + discretized_tag
    if data.startswith(discretized_prefix):
        start = len(discretized_prefix)
        if len(data) < start + 4:
            raise CausalSerializationError("truncated discretized composition version")
        kind = discretized_tag.decode("ascii")
        return ArtifactInspection(
            kind,
            {
                "artifact_kind": kind,
                "format_version": int.from_bytes(data[start : start + 4], "little"),
            },
            {},
            ArtifactAcceptance("unavailable", False, False, False),
            data,
        )
    if data.lstrip().startswith(b"{"):
        from ._untrusted_text import admit_encoded_length

        admit_encoded_length(len(data), "artifact")
        try:
            body = json.loads(data)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise CausalSerializationError("artifact is not valid JSON") from error
        kind = body.get("format")
        if not isinstance(kind, str):
            raise CausalSerializationError("JSON artifact has no format discriminator")
        acceptance = ArtifactAcceptance("unavailable", False, False, False)
        if kind == "antecedent.repeated_measures_posterior":
            # The historical envelope omits the variance/correlation/assignment
            # declaration needed by the scientific replay owner. Recognition
            # alone cannot verify even a correctly framed retained posterior.
            acceptance = ArtifactAcceptance(
                "unavailable",
                False,
                False,
                False,
                unresolved=("declared_repeated_measures_procedure",),
            )
        return ArtifactInspection(
            kind,
            {"artifact_kind": kind},
            body,
            acceptance,
            data,
        )
    from . import artifacts

    decoded = artifacts.loads(
        data, retained_identity=_retained.ADMITTED
    )  # raises for malformed bytes
    return ArtifactInspection(
        decoded.payload_kind,
        {},
        decoded.to_dict(),
        ArtifactAcceptance("unavailable", False, False, False),
        data,
    )


def inspect_node(data: bytes, kind: str | None) -> ArtifactInspection:
    """Inspect one node a study container wraps, whose kind the container already declares.

    A family encoding with no discriminator of its own (plain JSON) is named by the container's
    node kind, when a consumer is registered for that kind; the consumer still verifies it.
    """
    try:
        return inspect_artifact(data)
    except CausalSerializationError:
        if kind is None or kind not in _CONSUMERS:
            raise
        return ArtifactInspection(
            kind,
            {"artifact_kind": kind},
            {},
            ArtifactAcceptance("unavailable", False, False, False),
            data,
        )


def exported_artifact(source: Any, *args: Any, **kwargs: Any) -> ExportedArtifact[Any]:
    """Export once, preserving an already typed artifact and family receipt."""
    return artifact_from_receipt(source, source.export(*args, **kwargs))


def artifact_from_receipt(source: Any, receipt: Any) -> ExportedArtifact[Any]:
    """Adapt a native export at the actual export boundary.

    The native producer wrote the study container, so the family kind and the identity it retains
    are read from the container's family node; nothing about the identity is derived here.
    """
    del source
    if isinstance(receipt, ExportedArtifact):
        return receipt
    data = container_bytes(
        receipt if isinstance(receipt, (bytes, bytearray, memoryview)) else receipt.artifact
    )
    metadata = (
        {}
        if isinstance(receipt, (bytes, bytearray, memoryview))
        else {f.name: getattr(receipt, f.name) for f in fields(receipt)}
    )
    metadata.pop("artifact", None)
    from .compiled_study import is_bundle_study, open_family_payload

    found = (
        None
        if not _is_study(data) or is_bundle_study(data)
        else open_family_payload(bytes(data), None)
    )
    kind = found[0] if found is not None else inspect_artifact(data).kind
    return ExportedArtifact(bytes(data), kind, None, metadata)


# No consumer is selected by trying families until one accepts. The native manifest is the discriminator.
_CONSUMERS: dict[str, tuple[str, str]] = {
    "patient_surrogate_identification_v1": ("patient_surrogate", "consume_patient_surrogate"),
    "pag_identification_v1": ("pag_identification", "consume_pag_identification"),
    "learned_rpcmci_v1": ("rpcmci_portable", "consume_learned_rpcmci"),
    "learned_rpcmci_v2": ("rpcmci_portable", "consume_learned_rpcmci"),
    "array_fit_replay_v1": ("nuisance_scores", "load_artifact"),
    "staleness_baseline_v1": ("drift", "consume_baseline"),
    "study": ("compiled_study", "consume_study"),
    "compiled_study_v1": ("compiled_study", "refuse_retired_study"),
    "causal_posterior": ("_posterior_artifact", "consume_posterior"),
    "ANTECEDENT-PERIOD-REFRESH": ("transport.advanced", "consume_period_refresh_artifact"),
    "ANTECEDENT-PERIOD-REFRESH-SUMMARY": ("transport.advanced", "PeriodRefreshSummary.consume"),
    "joint_scenarios_v1": ("decision_robust", "consume_joint_scenarios"),
    "compiled_robust_decision_v1": ("decision_robust", "consume_compiled_robust_decision"),
    "accepted_preferences_v1": ("decision_learning", "load"),
    "joint_sensitivity_interval_v1": ("transport.advanced", "consume_joint_sensitivity_interval"),
    "policy_program_v1": ("intervention_programs", "consume_policy_program"),
    "cyclic_equilibrium": ("cyclic", "consume_artifact"),
    "cyclic_family": ("cyclic", "consume_family_artifact"),
    "external_cyclic_equilibrium": ("external_mechanisms", "load_artifact"),
    "cyclic_evidence": ("cyclic", "consume_evidence"),
    "scientific_refusal_v1": ("outcomes", "_consume_refusal"),
    "conditional_study_ranking_v1": ("recalc_composite", "ConditionalStudyRanking.consume"),
    "antecedent.model.discretized_scm_artifact": (
        "discretized_composition",
        "consume_discretized_composition",
    ),
    "antecedent.repeated_measures_posterior_bundle": (
        "adaptive_inference",
        "consume_repeated_measures_posterior_artifact",
    ),
    "matched_case_control_v1": ("matched", "replay_matched_case_control"),
    "descriptive_comparison_v1": ("descriptive", "replay_descriptive_comparison"),
    "temporal_counterfactual_v1": (
        "temporal_counterfactual",
        "consume_temporal_counterfactual_artifact",
    ),
    "temporal_counterfactual_general_v1": (
        "temporal_counterfactual",
        "consume_temporal_worlds_artifact",
    ),
    "effect_constancy_v1": ("temporal", "consume_effect_constancy_artifact"),
    "categorical_treatment_v1": ("categorical_treatment", "consume_categorical_effects"),
    "nonlinear_mediation_v1": ("nonlinear_mediation", "consume_mediation_artifact"),
    "adaptive_monitoring_contract_v1": (
        "adaptive_inference",
        "consume_adaptive_monitoring_contract_artifact",
    ),
    "adaptive_inference_result_v1": (
        "adaptive_inference",
        "consume_adaptive_inference_result_artifact",
    ),
    "callback_result_v1": ("provider_callbacks", "consume_callback_result"),
    "cohort_decision_source_v1": ("cohort_decision", "consume_cohort_decision_source"),
    "composition_verification_v1": (
        "composition_verification",
        "consume_composition_verification_artifact",
    ),
    "cross_world_execution_v1": ("cross_world_execution", "consume_cross_world_execution_artifact"),
    "decision_reliability_v1": ("decision_reliability", "consume_decision_reliability_artifact"),
    "evidence_ledger_v1": ("evidence_ledger", "consume_evidence_ledger_artifact"),
    "interface_contract_v1": ("interface_contract", "consume_interface_contract_artifact"),
    "conformal_interval_v1": ("conformal_interval", "consume_conformal_interval_artifact"),
    "joint_law_propagation_v1": ("joint_law_propagation", "consume_joint_law_propagation_artifact"),
    "measurement_model_v1": ("measurement_models", "consume_measurement_model_artifact"),
    "mechanism_composition_v1": ("mechanism_composition", "consume_mechanism_composition_artifact"),
    "mechanism_revision_v1": ("mechanism_revision", "consume_mechanism_revision_artifact"),
    "observation_query_v1": ("observation_query", "consume_observation_query_artifact"),
    "nowcast_v1": ("nowcast", "consume_nowcast_artifact"),
    "predictive_assessment_v1": ("predictive_assessment", "consume_predictive_assessment_artifact"),
    "scientific_bridge_exact_image_v1": ("scientific_bridge", "consume_bridge_image"),
    "scientific_bridge_v1": ("scientific_bridge", "consume_scientific_bridge_artifact"),
    "longitudinal_joint_sensitivity": (
        "longitudinal_joint_sensitivity",
        "consume_longitudinal_joint_sensitivity",
    ),
    "selective_discovery_v1": ("selective_discovery", "consume_selective_discovery_artifact"),
    "sequential_evaluation_v1": ("sequential_evaluation", "consume_artifact"),
    "transported_counterfactual_v1": (
        "transported_counterfactual",
        "consume_transported_counterfactual_artifact",
    ),
    "composition_bundle_v1": ("compiled_study", "refuse_retired_bundle"),
    "composition_bundle": ("composition_bundle", "consume_bundle"),
    "compact_runtime_export_v1": ("compact_export", "CompactExport.consume"),
    "joint_distribution_v1": ("joint_distribution", "JointDistributionArtifact.load"),
    "latent_soft_intervention_forecast_v1": ("latent_soft_intervention", "replay_forecast"),
    "transported_decision_v1": ("transported_response", "consume_transported_decision"),
}


# Consumers without an ``expected_identity`` parameter bind identity through these named
# parameters instead. Every other consumer binds through ``expected_identity``. A parameter
# that is not listed here (a limit, a source or a dataset) is never an identity, so a
# mapping that names only such parameters binds nothing. The period artifact kinds bind the
# encoding digest and are handled separately.
_IDENTITY_PARAMETERS: dict[str, frozenset[str]] = {
    "scientific_bridge_exact_image_v1": frozenset({"expected_program", "expected_result"}),
    "longitudinal_joint_sensitivity": frozenset({"expected", "expected_program"}),
    "causal_posterior": frozenset({"expected_encoding_sha256"}),
    "patient_surrogate_identification_v1": frozenset({"expected_program", "expected_result"}),
    "pag_identification_v1": frozenset({"expected_program", "expected_result"}),
    "compiled_robust_decision_v1": frozenset({"expected_program_identity"}),
    "joint_sensitivity_interval_v1": frozenset(),
    "sequential_evaluation_v1": frozenset({"model", "policy", "evaluation"}),
    "decision_reliability_v1": frozenset(
        {
            "draws_digest",
            "candidate_set_digest",
            "selection_stream",
            "validation_stream",
            "utility_unit",
            "decided_id",
        }
    ),
}


def acceptance_from_consumer(result: Any, *, identity_bound: bool = False) -> ArtifactAcceptance:
    """Read explicit semantic acceptance; parsing or a family name proves no replay."""
    receipt = getattr(result, "acceptance", None)
    if receipt is None:
        receipt = getattr(result, "receipt", None)
    if isinstance(receipt, ArtifactAcceptance):
        return ArtifactAcceptance(
            receipt.status,
            identity_bound or receipt.identity_bound,
            receipt.replayable,
            receipt.resumable,
            receipt.recognized,
            receipt.proof,
            receipt.unresolved,
        )

    def read(name: str, default: Any = None) -> Any:
        return (
            receipt.get(name, default)
            if isinstance(receipt, Mapping)
            else getattr(receipt, name, default)
        )

    replayed = read("replayed") in (True, "true") or read("status") == "replayed"
    recognized = read("recognized") in (True, "true")
    replayable = read("replayable") is True or replayed
    return ArtifactAcceptance(
        "replayed" if replayed else "loaded" if recognized else "unavailable",
        identity_bound,
        replayable,
        read("resumable") is True,
        recognized,
    )


def _family_payload(data: bytes, expected: Any) -> tuple[str, Any, bytes] | None:
    """The family artifact a study container wraps, verified under the container's expectation.

    ``None`` when the container is not a single wrapped family artifact. The family's own reader
    still runs on the payload; the identity it is held to is the one the retained invariant covers.
    """
    from .compiled_study import is_bundle_study, open_family_payload

    if is_bundle_study(data):
        return None
    if expected is None:
        return open_family_payload(data, None)
    if isinstance(expected, str):
        # The caller retained either the container's invariant identity or the identity the
        # family retains for its node; the node's identity is what the second names.
        try:
            return open_family_payload(data, expected)
        except (CausalSerializationError, CausalValueError):
            found = open_family_payload(data, None)
            if found is not None and found[1] == expected:
                return found
            raise
    # Named identity fields belong to the family's own reader: the container is checked alone
    # and the caller's fields travel on to that reader unchanged.
    found = open_family_payload(data, None)
    return None if found is None else (found[0], expected, found[2])


class DamagedContainerError(CausalSerializationError, ValueError):
    """A saved-study container whose own checks (checksum, framing) refuse it."""


def damaged_refusal(error: BaseException, detail: str, *, offending: str = "artifact") -> str:
    """The refusal payload a family reports for a container its bytes cannot be read from.

    ``detail`` is the family's own malformed-artifact detail; the message keeps the container
    reader's reason (checksum, framing), which is what the caller needs to see.
    """
    return json.dumps(
        {
            "code": "invalid_argument",
            "stage": "consume",
            "detail": detail,
            "offending": offending,
            "message": f"reason=invalid_argument: {detail}: {error}",
            "remedy": "supply the intact saved-study container the family's export wrote",
        }
    )


def family_bytes(data: bytes) -> bytes:
    """The family artifact a one-family saved-study container wraps, for the family's own reader.

    Bytes that are not a study container, and studies that are not one family artifact (a
    bundle), are returned unchanged for their own reader. A damaged container is refused as the
    container reader refuses it: it is never handed on as if it were family bytes.
    """
    raw = bytes(data)
    if not raw.startswith(b"CAUSAL\0\0"):
        return data
    # A container whose manifest no longer reads is damaged: the reader's own refusal (checksum,
    # truncation) is the answer, never the bytes handed on to a family decoder.
    try:
        if inspect_artifact(raw).kind != "study":
            return data
        wrapped = _family_payload(data, None)
    except (CausalSerializationError, CausalValueError) as error:
        # A family reader refuses damaged bytes as a serialization failure, whether the damage
        # is in its own encoding or in the container around it.
        raise DamagedContainerError(str(error)) from error
    return data if wrapped is None else wrapped[2]


def load_scientific(
    value: Any,
    *,
    expected: Any = None,
    context: LoadContext | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
    _container: bytes | None = None,
    _kind: str | None = None,
) -> Any:
    policy = _load_execution(context, execution)
    data = container_bytes(value)
    # The caller (``antecedent.load``) has admitted the bytes or warned already; a retained
    # identity is bound again here (one hash) so this entry never trusts its caller, and the
    # family consumer is told the bytes are admitted so it neither binds nor warns a second time.
    retained_bound = retained_identity is not None and retained_identity is not _retained.ADMITTED
    if retained_bound:
        _retained.admit(data, retained_identity, "antecedent.load", "antecedent.load")
    retained_identity = _retained.ADMITTED
    view = inspect_node(data, _kind)
    if isinstance(expected, ArtifactExpectation):
        if expected.kind != view.kind:
            raise CausalValueError("expected artifact kind differs from the container kind")
        expected = expected.identity
    if view.kind == "study":
        from .compiled_study import is_bundle_study

        if is_bundle_study(data):
            # A bundle is a study whose graph carries the bundle's own digests; its consumer
            # takes the bundle identity, which the bundle's invariant is derived from.
            view = ArtifactInspection(
                "composition_bundle", view.manifest, view.metadata, view.acceptance, data
            )
    if view.kind == "study":
        wrapped = _family_payload(data, expected)
        if wrapped is not None:
            kind, identity, payload = wrapped
            return load_scientific(
                payload,
                expected=None if expected is None else identity,
                context=context,
                execution=execution,
                retained_identity=_retained.ADMITTED,
                _container=data if _container is None else _container,
                _kind=kind,
            )
    selected = _CONSUMERS.get(view.kind)
    if selected is None:
        return view
    module = import_module(f"antecedent.{selected[0]}")
    consumer: Any = module
    for name in selected[1].split("."):
        consumer = getattr(consumer, name)
    parameters = inspect.signature(consumer).parameters
    kwargs: dict[str, Any] = {}
    identity_compared = retained_bound
    if "retained_identity" in parameters:
        kwargs["retained_identity"] = retained_identity
    if "execution" in parameters and policy is not None:
        kwargs["execution"] = policy
    if "expected_identity" in parameters:
        if expected is None and parameters["expected_identity"].default is inspect.Parameter.empty:
            raise CausalValueError(
                f"{view.kind} requires expected=: retain its producer identity separately"
            )
        kwargs["expected_identity"] = (
            expected
            if hasattr(expected, "to_json") or hasattr(expected, "_wire")
            else thaw(expected)
        )
        identity_compared = identity_compared or expected is not None
    elif expected is not None:
        if not isinstance(expected, Mapping):
            raise CausalTypeError(f"{view.kind} requires named expected identity fields")
        if view.kind in _PERIOD_ARTIFACT_KINDS:
            from hashlib import sha256

            if set(expected) != {"expected_encoding_sha256"}:
                raise CausalValueError(
                    f"{view.kind} requires expected_encoding_sha256 as its identity expectation"
                )
            digest = expected["expected_encoding_sha256"]
            if not isinstance(digest, str):
                raise CausalTypeError("expected_encoding_sha256 must be a string")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise CausalValueError(
                    "expected_encoding_sha256 must be 64 lowercase hexadecimal characters"
                )
            if sha256(data).hexdigest() != digest:
                raise CausalValueError("artifact encoding differs from expected_encoding_sha256")
            identity_compared = True
        else:
            unknown = set(expected) - set(parameters)
            if unknown:
                raise CausalValueError(f"unknown expectation fields: {sorted(unknown)}")
            identity_fields = _IDENTITY_PARAMETERS.get(view.kind, frozenset())
            if not any(expected.get(name) is not None for name in identity_fields):
                raise CausalValueError(
                    f"{view.kind} expected must name at least one identity field: "
                    f"{sorted(identity_fields)}"
                )
            kwargs.update(expected)
            identity_compared = True
    required_identities = {
        name
        for name in _IDENTITY_PARAMETERS.get(view.kind, ())
        if name in parameters and parameters[name].default is inspect.Parameter.empty
    }
    missing_identities = sorted(name for name in required_identities if kwargs.get(name) is None)
    if missing_identities:
        raise CausalValueError(
            f"{view.kind} requires independent identity fields {missing_identities} in expected="
        )
    if view.kind == "compiled_robust_decision_v1":
        if context is None or context.robust_source is None:
            raise CausalValueError(
                "compiled robust results require context=LoadContext(robust_source=an_independently_compiled_owner)"
            )
        kwargs["compiled"] = context.robust_source
    elif context is not None and context.robust_source is not None:
        raise CausalValueError(f"{view.kind} does not consume a compiled robust source context")
    if context is not None:
        if context.composite_source is not None:
            if view.kind != "conditional_study_ranking_v1":
                raise CausalValueError(f"{view.kind} does not consume composite source context")
            kwargs["session"] = context.composite_source
        if "supplied" not in parameters and (
            context.supplied_sources is not None or context.actual_claims
        ):
            raise CausalValueError(f"{view.kind} does not consume bundle source context")
        if "supplied" in parameters:
            kwargs["supplied"] = context.supplied_sources
            if "actual_claims" in parameters:
                kwargs["actual_claims"] = context.actual_claims
            elif context.actual_claims:
                raise CausalValueError(f"{view.kind} does not consume claim context")
    from .outcomes import Outcome, require_success

    # The family's reader takes the study container the artifact was saved in and opens it
    # natively; the read model forwards that same container.
    given = data if _container is None else _container
    consumed = (
        consumer(given, **kwargs) if policy is None else policy._call(consumer, given, **kwargs)
    )
    if isinstance(consumed, Outcome) and consumed.refusal is not None:
        return consumed
    result = require_success(consumed)
    acceptance = acceptance_from_consumer(result, identity_bound=identity_compared)
    # Python read models own their forwarding bytes, never a restored callable or live study.
    if isinstance(result, ScientificResult) or not isinstance(result, Mapping):
        object.__setattr__(result, "_artifact_bytes", given)
        object.__setattr__(result, "acceptance", acceptance)
        if view.kind in _PERIOD_ARTIFACT_KINDS:
            object.__setattr__(result, "_inspection_stage", "consumed")
    return result
