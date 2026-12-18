"""Small convenience surface over existing preparation and artifact validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

from . import _retained
from ._api import describe_refusal
from ._artifact_protocol import ExportedArtifact, LoadContext
from ._freeze import freeze, thaw
from .errors import CausalSerializationError, CausalTypeError, CausalValueError
from .estimation import _PreparedEngine, _PreparedQuery, _PreparedResult
from .execution import Execution
from .ids import Estimator, Identifier, Latency, Refute
from .inference import Bayesian, ClassPrior, Frequentist
from .missing import MissingPolicy
from .outcomes import Outcome, outcome_operation
from .quasi import QuasiRolloutEstimate
from .results import AnalysisResult, CausalResponseView
from .results._execution import Answer, CalibrationInfo, ResultAPI, answer_from_artifact
from .results._report import InspectionReport, as_inspection
from .results._slots import ReasoningSlots
from .transport._impl import (
    ClassicalTransportIdentification,
    ExactTransportDistribution,
    LearnedTrialEstimate,
    StatisticalTransportDistribution,
    TransportResponseGrid,
)
from .transport._restricted import RestrictedTransportExecution

if TYPE_CHECKING:
    from ._prepared_policy import PreparedPolicyAnalysis


def prepare(
    data: Any,
    *,
    query: _PreparedQuery,
    graph: Any = None,
    discovery: Any = None,
    inference: Frequentist | Bayesian | Any | None = None,
    identifier: str | Identifier | None = None,
    estimator: str | Estimator | Any | None = None,
    estimator_config: Mapping[str, Any] | None = None,
    refute: bool | Refute | Literal["full", "placebo", "none", "cheap"] | None = None,
    seed: int = 1,
    bootstrap: int | None = None,
    threads: int | None = None,
    latency: Latency | Literal["interactive", "standard", "report"] | None = None,
    class_prior: ClassPrior | None = None,
    max_completions: int | None = None,
    participant: str | None = None,
    missing: str | MissingPolicy | None = None,
    population_registry: Any | None = None,
    cancel: Any | None = None,
    on_progress: Any | None = None,
    on_stage: Any | None = None,
    validators: Sequence[Any] | Mapping[str, Any] | None = None,
    accept_discovered: bool = True,
    regimes: Sequence[int] | None = None,
    provider: Any | None = None,
    controls: Any | None = None,
    sampling_design: Literal[
        "independent_subject_trajectories", "clustered_panel", "dependent_time_series"
    ]
    | None = None,
) -> _PreparedEngine[_PreparedResult] | PreparedPolicyAnalysis:
    """Prepare the same ordinary request as :func:`analyze`, stopping before estimation.

    Every argument :func:`analyze` accepts for a native query is accepted here,
    with the same meaning and the same refusals; ``analyze(...)`` is this call
    followed by ``.estimate()`` (plus ``return_posterior_artifact``). The one
    exception is ``extensibility.ProviderQuery``, which :func:`analyze` dispatches
    directly to its registered provider (it retains no prepared study to stop at).
    """
    return _PreparedEngine.prepare(
        data,
        query=query,
        graph=graph,
        discovery=discovery,
        inference=inference,
        identifier=identifier,
        estimator=estimator,
        estimator_config=estimator_config,
        refute=refute,
        seed=seed,
        bootstrap=bootstrap,
        threads=threads,
        latency=latency,
        class_prior=class_prior,
        max_completions=max_completions,
        participant=participant,
        missing=missing,
        population_registry=population_registry,
        cancel=cancel,
        on_progress=on_progress,
        on_stage=on_stage,
        validators=validators,
        accept_discovered=accept_discovered,
        regimes=regimes,
        provider=provider,
        controls=controls,
        sampling_design=sampling_design,
    )


def _split(receipt: Mapping[str, str], key: str) -> tuple[str, ...]:
    return tuple(item for item in receipt.get(key, "").split(",") if item)


@dataclass(frozen=True, slots=True)
class Acceptance:
    """What loading, and replay when it was asked for, established. It does not certify
    assumptions or execution readiness.

    Every Antecedent artifact is intact when it loads, so ``recognized`` (the contract
    section is present, understood, and agrees with its digests) is the whole load check;
    ``integrity`` names what failed it. ``replayed`` is true only after a replay recomputed
    every published part and each agreed. A replay that did not get that far says why:
    ``not_replayable`` names parts whose evidence the artifact does not carry, and
    ``mismatches`` names parts that were recomputed and differ.
    """

    recognized: bool
    details: Mapping[str, str]
    replayed: bool = False
    integrity: tuple[str, ...] = ()
    not_replayable: tuple[str, ...] = ()
    mismatches: tuple[str, ...] = ()
    identity_bound: bool = False
    resumable: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", freeze(self.details))

    def to_dict(self) -> dict[str, Any]:
        return thaw(self)

    @classmethod
    def from_receipt(cls, receipt: Mapping[str, str]) -> Acceptance:
        return cls(
            recognized=receipt.get("intact") == "true",
            details=dict(receipt),
            replayed=receipt.get("replayed") == "true",
            integrity=_split(receipt, "integrity"),
            not_replayable=_split(receipt, "not_replayable"),
            mismatches=_split(receipt, "mismatches"),
        )

    @property
    def answer_available(self) -> bool:
        """Whether the recorded answer is kept on load: the artifact is intact."""
        return self.recognized

    @property
    def status(self) -> Literal["replayed", "loaded", "unavailable"]:
        if self.replayed:
            return "replayed"
        if self.recognized:
            return "loaded"
        return "unavailable"


@dataclass(frozen=True)
class LoadedResult(ResultAPI):
    """Semantic view of a portable execution: loaded, replayed, or explicitly unavailable.

    A load checks that the artifact is intact and keeps the recorded answer; it recomputes
    nothing. :meth:`replay` recomputes the published numbers, for a result that did not come
    from your own authoring, and reports in ``acceptance`` what could not be replayed or
    disagreed.
    """

    decoded_artifact: Any
    acceptance: Acceptance
    _bytes: bytes = field(repr=False)
    #: JSON of the provenance section the artifact carries, checked against its contract.
    _method_provenance: str | None = field(default=None, repr=False)

    @property
    def method_provenance(self) -> Any:
        """Provenance records the producer cited for the route this result executed.

        Read from the artifact's ``analysis_result.method_provenance`` section, which must name
        the identifier and estimator its contract declares: sources, documented deviations,
        review scope limits, and each record's id and digest, as the producer's table had them
        at export. Empty when the artifact carries no such section. Descriptive: it takes no
        part in loading or replay. Deprecated: use :meth:`citations`.
        """
        from ._deprecation import accessor_deprecated

        accessor_deprecated("result.method_provenance", "result.citations()")
        return self._provenance_records()

    @property
    def measurement(self) -> Any:
        """What the measurement records of the unit the producer ran under say about its products.

        Read from the artifact's ``analysis_result.measurement_unit`` section. An artifact that
        records no unit, such as one written before the section existed, gives the measurement
        of a result decided under no unit (reason ``no_evidence_unit``).
        """
        from . import _native
        from .measurement import Measurement

        return Measurement.from_json(_native.analysis_result_measurement_json(self._bytes))

    def _provenance_records(self) -> Any:
        """The provenance section the artifact carries: the data behind :meth:`citations`."""
        from .citations import MethodProvenance, _provenance

        if self._method_provenance is None:
            return _provenance(None, None)
        return MethodProvenance._parse(self._method_provenance)

    @property
    def program_id(self) -> str | None:
        """Compiled program identity. Distinct from :attr:`claim_id`."""
        return self.inspect().program_id

    @property
    def claim_id(self) -> str | None:
        """Execution claim identity. Distinct from :attr:`program_id`."""
        return self.inspect().claim_id

    @property
    def calibration(self) -> CalibrationInfo:
        """The recorded claim's calibration slot. Deprecated: use :attr:`measurement`."""
        from ._deprecation import accessor_deprecated

        accessor_deprecated("result.calibration", "result.measurement")
        return self._calibration_slot()

    def _calibration_slot(self) -> CalibrationInfo:
        return CalibrationInfo.from_contract(self.decoded_artifact.contract)

    @property
    def answer(self) -> Answer:
        """The recorded answer of an intact load; otherwise unavailable."""
        if not self.acceptance.answer_available:
            return Answer("unavailable", detail="semantic_acceptance_unavailable")
        return answer_from_artifact(self.decoded_artifact.contract, self.decoded_artifact.payload)

    @property
    def quasi_rollout(self) -> QuasiRolloutEstimate | None:
        """The recorded rollout, conformal or multi-unit synthetic-panel, or optioned
        local-ratio result (unsupported, calibration not_measured), equal to the live
        ``result.quasi_rollout``; ``None`` when absent or the load is unavailable."""
        from ._quasi_rollout import quasi_rollout_from_wire

        if not self.acceptance.answer_available:
            return None
        payload = self.decoded_artifact.payload
        if not isinstance(payload, Mapping):
            return None
        return quasi_rollout_from_wire(payload.get("quasi_rollout"))

    @property
    def temporal_design(self) -> Any:
        """The recorded temporal-design result
        (:class:`antecedent.temporal_designs.TemporalDesignEstimate`, unsupported, calibration
        not_measured), equal to the live ``result.temporal_design``; ``None`` when absent or the
        load is unavailable."""
        from ._temporal_design import temporal_design_from_wire

        if not self.acceptance.answer_available:
            return None
        payload = self.decoded_artifact.payload
        if not isinstance(payload, Mapping):
            return None
        from .results._families import wire_section_with_stated_row

        return temporal_design_from_wire(wire_section_with_stated_row(payload, "temporal_design"))

    def _build_inspection(self) -> InspectionReport:
        overrides: dict[str, Any] = {
            "stage": "consumed",
            "family": "LoadedResult",
            "operations": ("inspect", "export", "artifact"),
        }
        if not self.acceptance.answer_available and not (
            self.acceptance.recognized and isinstance(self.decoded_artifact.contract, Mapping)
        ):
            return as_inspection(
                replace(
                    ReasoningSlots.from_contract({}),
                    answer=self.answer,
                    calibration=self._calibration_slot(),
                ),
                **overrides,
            )
        return as_inspection(
            ReasoningSlots.from_result_section(
                self.decoded_artifact.contract,
                self.decoded_artifact.payload,
                answer=self.answer,
                calibration=self._calibration_slot(),
            ),
            **overrides,
        )

    def export(
        self,
        *,
        artifact_id: str | None = None,
        quantity: Literal["result", "posterior", "record", "query"] = "result",
        source_data: Any = None,
    ) -> ExportedArtifact[LoadedResult]:
        if source_data is not None:
            from .errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "Embed the source table when exporting the original execution.",
                reason_code="not_executed",
            )
        if quantity != "result":
            from .errors import CausalUnsupportedError

            raise CausalUnsupportedError(
                "a consumed result forwards its retained artifact; it has no live posterior export",
                reason_code="not_executed",
            )
        if artifact_id is not None and artifact_id != self.decoded_artifact.artifact_id:
            raise CausalSerializationError(
                "A loaded execution is immutable; its artifact ID cannot be rewritten by forwarding."
            )
        from ._artifact_protocol import artifact_from_receipt

        return artifact_from_receipt(self, self._bytes)

    def replay(self) -> LoadedResult:
        """Recompute the published numbers from the evidence the artifact carries.

        Replay is for a result loaded from outside your own authoring; a result you just
        produced needs none. It runs under the replay bounds, never changes the recorded
        answer, and returns this result with ``acceptance`` updated: ``replayed`` when every
        part was recomputed and agrees, otherwise ``integrity``, ``not_replayable`` and
        ``mismatches`` say why not.
        """
        from . import artifacts

        receipt = Acceptance.from_receipt(
            artifacts.accept(self._bytes, replay=True, retained_identity=_retained.ADMITTED)
        )
        return replace(
            self,
            acceptance=replace(
                receipt,
                identity_bound=self.acceptance.identity_bound,
                resumable=self.acceptance.resumable,
            ),
        )

    def __repr__(self) -> str:
        return f"<LoadedResult {self.answer.kind} acceptance={self.acceptance.status}>"


@describe_refusal
def _load_analysis(
    data: bytes,
    *,
    replay: bool = False,
    container: bytes | None = None,
) -> (
    LoadedResult
    | AnalysisResult
    | CausalResponseView
    | ExactTransportDistribution
    | StatisticalTransportDistribution
    | TransportResponseGrid
    | ClassicalTransportIdentification
    | LearnedTrialEstimate
    | RestrictedTransportExecution
):
    """Load a contracted result through the Rust semantic consumer.

    Loading checks the artifact is intact and replays nothing; ``replay=True`` also
    recomputes its numbers. Missing/unknown contracts remain explicitly unavailable and
    can still be forwarded. Loading never creates a live study or upgrades an old artifact.
    """
    from . import artifacts

    encoded = bytes(data)
    if encoded.startswith(b"ANTECEDENT-TRANSPORT-VIEW\x01"):
        from .transport._wrap import decode_transport_view

        return decode_transport_view(encoded)
    if encoded.startswith(b"ANTECEDENT-LEARNED-TRIAL\x01"):
        from . import _native
        from .transport._impl import _learned_trial

        native = _native.consume_learned_trial(encoded)
        return _learned_trial(native, native.last_result_summary())
    if encoded.startswith(b"ANTECEDENT-EXACT-TRANSPORT\x01"):
        from .transport._impl import consume_exact

        return consume_exact(encoded, retained_identity=_retained.ADMITTED)
    if encoded.startswith(b"ANTECEDENT-STATISTICAL-TRANSPORT\x01"):
        from .transport._impl import consume_statistical

        return consume_statistical(encoded, retained_identity=_retained.ADMITTED)
    if encoded.startswith(b"ANTECEDENT-TRANSPORT-GRID\x01"):
        from .transport._impl import consume_response_grid

        return consume_response_grid(encoded, retained_identity=_retained.ADMITTED)
    if encoded.startswith(b"ANTECEDENT-Z-TRANSPORT\x01"):
        from .transport._restricted import consume_restricted_artifacts

        return consume_restricted_artifacts([encoded])
    if encoded.startswith(b"ANTECEDENT-TRANSPORT-CERTIFICATE\x01"):
        from .transport.advanced import consume_identification

        return consume_identification(encoded, retained_identity=_retained.ADMITTED)
    from . import _native

    # The analysis readers take the study container the result was saved in and open it natively.
    saved = encoded if container is None else container
    receipt = artifacts.accept(saved, replay=replay, retained_identity=_retained.ADMITTED)
    artifact = artifacts.loads(saved, retained_identity=_retained.ADMITTED)
    carried = _native.analysis_result_method_provenance_json(saved)
    return LoadedResult(artifact, Acceptance.from_receipt(receipt), encoded, carried)


def _consumed_transport_view(prepared: Any, result: Any) -> Any:
    """Keep native consumer proof when projecting an immutable answer view."""
    from ._artifact_protocol import acceptance_from_consumer

    # The specialized consumer can resume its prepared state. This read model
    # carries the checked answer and replay proof, with no public resume handle.
    receipt = replace(acceptance_from_consumer(prepared), resumable=False)
    object.__setattr__(result, "acceptance", receipt)
    return result


LoadedT = TypeVar("LoadedT")


@overload
def load(
    data: ExportedArtifact[LoadedT],
    *,
    expected: Any = None,
    context: LoadContext | None = None,
    execution: Execution | None = None,
    replay: bool = False,
    retained_identity: str | None = None,
) -> Outcome[LoadedT]: ...


@overload
def load(
    data: bytes | bytearray | memoryview,
    *,
    expected: Any = None,
    context: LoadContext | None = None,
    execution: Execution | None = None,
    replay: bool = False,
    retained_identity: str | None = None,
) -> Outcome[Any]: ...


@outcome_operation
@describe_refusal
def load(
    data: Any,
    *,
    expected: Any = None,
    context: LoadContext | None = None,
    execution: Execution | None = None,
    replay: bool = False,
    retained_identity: str | None = None,
) -> Any:
    """Load an exported artifact and return what it holds as an outcome.

    ``data`` is the :class:`ExportedArtifact` returned by an ``export()`` call, or its raw bytes.
    The artifact's family is recognized from its header and read by that family's consumer:
    analysis results, refusal records, and the other exportable scientific objects. Loading never
    restores a live study, runs a provider or invokes a callback, so the returned outcome has no
    ``study``.

    * ``expected`` -- an identity the artifact must match, kept separately from the bytes. For an
      analysis result: the ``expectation`` of the exported artifact, a ``claim_id`` string, or a
      mapping with any of ``program_id``, ``claim_id``, ``data_snapshot_id``, ``target_id``,
      ``identification_id``, ``identification_product_id``, ``inference_binding_id``,
      ``observation_id`` and ``execution_id``. Default ``None`` checks integrity only; the
      artifact's own metadata never binds an identity implicitly.
    * ``context`` -- a ``LoadContext`` naming the sources a composition bundle is checked
      against. Analysis results do not take one.
    * ``execution`` -- the :class:`~antecedent.Execution` (memory pool, cancellation, cache) the
      load runs under; default ``None``.
    * ``replay`` -- a saved study (kind ``study``) is loaded as its recorded outcome, and
      ``replay=True`` is refused with ``compiled_study.plan_replay_unavailable`` until the plan
      has a recomputation path. For an analysis result, also recompute its published numbers and report the
      comparison in ``outcome.acceptance`` (see :meth:`Outcome.replay
      <antecedent.outcomes.Outcome.replay>`). Default ``False``: the artifact is checked to be
      intact and nothing is recomputed. Other artifact families always recompute what they
      publish, so the flag does not change them.
    * ``retained_identity`` -- the identity you retained for these bytes when they were produced
      (``antecedent.artifacts.artifact_identity(data)``). The bytes are admitted only if they are
      that artifact, through the same native check every Rust ``*_expecting`` loader uses;
      otherwise the load raises with ``reason=external_binding_mismatch``. Loading with neither
      ``expected`` nor ``retained_identity`` is deprecated.

    Returns an :class:`~antecedent.outcomes.Outcome`. For an analysis result its value is a loaded
    result with the same ``answer`` and ``inspect()`` report as the original; read
    ``outcome.acceptance`` for what loading established. A loaded refusal record returns a refused
    outcome with the original code and fields.

    Raises:
        CausalSerializationError: when the bytes are malformed, or the artifact's kind or
            identity differs from ``expected``.
        CausalValueError: when ``expected`` names no identity or an unknown identity field, or
            ``context`` is given for an artifact that takes none.
        CausalCancelledError: when the execution's cancellation token is already cancelled.

    Example::

        artifact = outcome.export()
        path.write_bytes(artifact.data)

        loaded = antecedent.load(path.read_bytes(), expected=artifact.expectation)
        print(loaded.answer, loaded.acceptance.status)
    """
    from ._artifact_protocol import _load_execution

    policy = _load_execution(context, execution)
    return (
        _load(
            data,
            expected=expected,
            context=context,
            replay=replay,
            retained_identity=retained_identity,
        )
        if policy is None
        else policy._call(
            _load,
            data,
            expected=expected,
            context=context,
            execution=policy,
            replay=replay,
            retained_identity=retained_identity,
        )
    )


def _load(
    data: Any,
    *,
    expected: Any = None,
    context: LoadContext | None = None,
    execution: Execution | None = None,
    replay: bool = False,
    retained_identity: str | None = None,
    _wrapped: bool = False,
    _container: bytes | None = None,
    _kind: str | None = None,
) -> Any:
    """Consume a scientific artifact using its native family consumer.

    Expectations must be supplied separately; envelope metadata never binds an identity implicitly.
    Loading never executes callbacks or restores a live study.
    """
    from ._artifact_protocol import (
        ArtifactAcceptance,
        ArtifactExpectation,
        ArtifactInspection,
        container_bytes,
        inspect_artifact,
        inspect_node,
        load_scientific,
    )

    encoded = container_bytes(data)
    _retained.admit(
        encoded,
        retained_identity,
        "antecedent.load",
        "antecedent.load(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected is not None,
    )
    try:
        container = inspect_artifact(encoded)
    except (CausalSerializationError, CausalTypeError):
        container = None  # not a container at all: the family paths below raise their own error
        if not _wrapped and encoded.lstrip().startswith(b"{"):
            # A bare JSON family encoding is no longer a file format, whatever it declares.
            from .compiled_study import refuse_bare_artifact

            refuse_bare_artifact("family")
    if container is not None and container.kind != "study" and not _wrapped:
        from .compiled_study import refuse_bare_artifact

        refuse_bare_artifact(container.kind)
    if container is not None and container.kind == "study":
        from ._artifact_protocol import _family_payload

        wrapped = _family_payload(
            encoded, expected.identity if isinstance(expected, ArtifactExpectation) else expected
        )
        if wrapped is not None:
            family_kind, family_identity, payload = wrapped
            if isinstance(expected, ArtifactExpectation) and expected.kind not in (
                "study",
                family_kind,
            ):
                raise CausalValueError("expected artifact kind differs from the container kind")
            loaded = _load(
                payload,
                expected=None if expected is None else family_identity,
                context=context,
                execution=execution,
                replay=replay,
                retained_identity=_retained.ADMITTED,
                _wrapped=True,
                _container=encoded,
                _kind=family_kind,
            )
            if isinstance(loaded, ArtifactInspection):
                # An unconsumed family is read, not accepted: what it exports is the saved
                # container, never the bare family bytes it holds.
                object.__setattr__(loaded, "_data", encoded)
            if retained_identity is not None and retained_identity is not _retained.ADMITTED:
                # The container was bound to the identity the caller retained above, so what it
                # holds was read under that binding.
                acceptance = getattr(loaded, "acceptance", None)
                if isinstance(acceptance, ArtifactAcceptance) and not acceptance.identity_bound:
                    object.__setattr__(
                        loaded, "acceptance", replace(acceptance, identity_bound=True)
                    )
            return loaded
    legacy_transport = encoded.startswith(
        tuple(
            b"ANTECEDENT-" + marker + b"\x01"
            for marker in (
                b"TRANSPORT-VIEW",
                b"LEARNED-TRIAL",
                b"EXACT-TRANSPORT",
                b"STATISTICAL-TRANSPORT",
                b"TRANSPORT-GRID",
                b"Z-TRANSPORT",
                b"TRANSPORT-CERTIFICATE",
            )
        )
    )
    if not legacy_transport and (
        encoded.startswith(
            (
                b"CAUSAL\0\0",
                b"ANTECEDENT-",
                b"ANTBOUNDPRIOR1",
                b"ANTSTALEBASE1",
                b"ANTE-PAG-ID-1\0",
                b"ANTE-RPCMCI-LEARNED-1\0",
                b"ANTE-RPCMCI-LEARNED-2\0",
                b"ANTE-JOINT-INTERVAL-1",
                b"ANTE-JOINT-SCENARIOS-1",
                b"ANTE-COMPILED-ROBUST-1",
            )
        )
        or encoded.startswith(
            len(b"antecedent.model.discretized_scm_artifact").to_bytes(8, "little")
            + b"antecedent.model.discretized_scm_artifact"
        )
        or encoded.lstrip().startswith(b"{")
        or (encoded and encoded[0] >> 5 == 5)
    ):
        header = inspect_node(encoded, _kind)
        if replay and header.kind == "study":
            # The container holds the plan as an opaque payload: refuse, never skip silently.
            from .compiled_study import refuse_plan_replay

            refuse_plan_replay()
        if header.kind not in (
            "analysis_result",
            "causal_payload",
            "provider_result_v1",
            "external_callback_v1",
        ):
            return load_scientific(
                encoded,
                expected=expected,
                context=context,
                execution=execution,
                retained_identity=(
                    _retained.ADMITTED if retained_identity is None else retained_identity
                ),
                _container=_container,
                _kind=_kind,
            )
    if execution is not None and execution.cancel is not None and execution.cancel.is_cancelled():
        # Decoding an analysis result performs no admitted native work that could observe the
        # token, so a cancelled caller is refused before the artifact is consumed.
        from .errors import CausalCancelledError

        raise CausalCancelledError("cancelled before load")
    result = _load_analysis(encoded, replay=replay, container=_container)
    if _container is not None and isinstance(result, LoadedResult):
        # A loaded result forwards the container it was read from, byte for byte.
        result = replace(result, _bytes=_container)
    if isinstance(expected, ArtifactExpectation):
        actual_kind = (
            encoded.split(b"\x01", 1)[0].decode("ascii")
            if legacy_transport
            else result.decoded_artifact.payload_kind
            if isinstance(result, LoadedResult)
            else "analysis_result"
        )
        if expected.kind != actual_kind:
            raise CausalSerializationError(
                "expected artifact kind differs from the loaded execution"
            )
        expected = expected.identity
    if context is not None:
        raise CausalValueError("this artifact does not consume bundle source context")
    if expected is not None:
        bindings = expected if isinstance(expected, Mapping) else {"claim_id": expected}
        allowed = {
            "program_id",
            "claim_id",
            "data_snapshot_id",
            "target_id",
            "identification_id",
            "identification_product_id",
            "inference_binding_id",
            "observation_id",
            "execution_id",
        }
        if not bindings or not any(identity is not None for identity in bindings.values()):
            raise CausalValueError(
                "expected must contain at least one independent identity binding"
            )
        if set(bindings) - allowed:
            raise CausalValueError(
                f"unknown expected identity fields: {sorted(set(bindings) - allowed)}"
            )
        inspect_result = getattr(result, "inspect", None)
        if not callable(inspect_result):
            raise CausalValueError(
                "this legacy artifact exposes no independently bindable execution inspection; use its owning specialized consumer"
            )
        report = inspect_result()
        for name, identity in bindings.items():
            if identity is not None and getattr(report, name, None) != identity:
                raise CausalSerializationError(f"expected {name} differs from the loaded execution")
        if isinstance(result, LoadedResult):
            object.__setattr__(
                result, "acceptance", replace(result.acceptance, identity_bound=True)
            )
    if legacy_transport:
        from ._artifact_protocol import acceptance_from_consumer

        object.__setattr__(
            result,
            "acceptance",
            acceptance_from_consumer(
                result, identity_bound=expected is not None or retained_identity is not None
            ),
        )
    elif retained_identity is not None and isinstance(result, LoadedResult):
        # The bytes were admitted only as the artifact the caller retained.
        object.__setattr__(result, "acceptance", replace(result.acceptance, identity_bound=True))
    return result
