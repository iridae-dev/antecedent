"""One shared workflow for a retained native response and any number of attested mean callbacks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from . import _native, _retained
from ._artifact_protocol import (
    ArtifactAcceptance,
    ArtifactExpectation,
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    container_bytes,
)
from ._recalc_bounds import _columns
from ._refusal import raise_refusal
from ._scientific import ScientificResult
from .composition import SupportedDecision, _supported_from_wire
from .decision import Contract
from .design import StructuralCandidate, StructuralEntry
from .errors import CausalCancelledError, CausalTypeError, CausalValueError, StructuredRefusal
from .execution import Execution
from .outcomes import Answer, outcome_operation, require_success
from .program_claims import ProgramBinding
from .recalc import (
    RecalcPlan,
    RecalcReceipt,
    SessionStanding,
    _execution,
    _native_controls,
    session_standing,
)
from .recalc_external import CallbackProvider, ExternalCallbackRefusal, ExternalCallbackRequest
from .recalc_static import StaticResponseRequest, StaticResponseSession, _response_spec


@dataclass(frozen=True, slots=True)
class CompositeRequest:
    """Request for the shared workflow of one native response and attested mean callbacks.

    Holds the native response request and program binding, the external callback requests, the
    decision contract, the ``support_policy`` (``compare_supported`` or ``require_all``) and the
    input order.

    ``externals`` holds any number (at least one) of callback requests, each on its own
    ``branch``; the number is bounded by the execution context's memory limit, not by a count.
    ``input_order`` names exactly the declared inputs, ``"native"`` and ``"external.<branch>"``
    for each callback; ``None`` (the default) lists the native input and then the callbacks in
    the order of ``externals``.
    """

    native: StaticResponseRequest
    native_program: ProgramBinding
    externals: tuple[ExternalCallbackRequest, ...]
    decision_contract: Contract
    support_policy: Literal["compare_supported", "require_all"] = "require_all"
    input_order: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class CompositeResult:
    """A composite recalculation: its plan, receipt and the supported decision."""

    plan: RecalcPlan
    receipt: RecalcReceipt
    decision: SupportedDecision


def _native_payload(
    request: StaticResponseRequest,
    *,
    memory_limit_bytes: int | None = None,
    cancel: _native.CancellationToken | None = None,
) -> dict[str, object]:
    names, columns = _columns(request.data, memory_limit_bytes=memory_limit_bytes, cancel=cancel)
    return {
        "names": names,
        "columns": columns,
        "graph": request.graph,
        "specification": _response_spec(request),
    }


def _payload(
    request: CompositeRequest,
    *,
    memory_limit_bytes: int | None = None,
    cancel: _native.CancellationToken | None = None,
) -> dict[str, object]:
    if len(request.externals) == 0:
        raise CausalValueError(
            "at least one callback request is required", reason_code="invalid_argument"
        )
    if not all(isinstance(e, ExternalCallbackRequest) for e in request.externals):
        raise CausalTypeError("externals must be ExternalCallbackRequest")
    declared = [f"external.{e.branch}" for e in request.externals]
    if len(set(declared)) != len(declared):
        raise CausalValueError(
            "each callback request needs its own branch", reason_code="invalid_argument"
        )
    input_order = (
        ("native", *declared) if request.input_order is None else tuple(request.input_order)
    )
    # The count is checked here; which inputs the order names (one that repeats or omits an
    # input) is the compiler's to refuse, with its structured refusal.
    if len(input_order) != len(declared) + 1:
        raise CausalValueError(
            "input_order must name the native input and one external.<branch> input per "
            "callback request",
            reason_code="invalid_argument",
        )
    if not isinstance(request.decision_contract, Contract):
        raise CausalTypeError("decision_contract must be decision.Contract")
    branches = []
    for external in request.externals:
        names, columns = _columns(
            external.data, memory_limit_bytes=memory_limit_bytes, cancel=cancel
        )
        branches.append({"names": names, "columns": columns, "specification": external._wire()})
    return {
        **_native_payload(request.native, memory_limit_bytes=memory_limit_bytes, cancel=cancel),
        "program": json.dumps(request.native_program._wire()),
        "externals": branches,
        "contract": json.dumps(request.decision_contract._wire()),
        "policy": request.support_policy,
        "input_order": list(input_order),
    }


class ConditionalStudyRankingRefusal(StructuredRefusal):
    """A bounded policy, actual-source or independent projection refusal."""

    def __init__(self, wire: Mapping[str, Any]) -> None:
        super().__init__(wire, text=wire["message"])


@dataclass(frozen=True, slots=True)
class ConditionalStudyPolicy:
    """Explicit action→study tables. Supplied sufficiency verdicts remain caller owned."""

    policy_id: str
    branches: Mapping[str, tuple[StructuralCandidate, ...]]

    def _wire(self):
        if not isinstance(self.policy_id, str) or len(self.policy_id.encode()) > 256:
            raise CausalValueError("bounded policy_id required", reason_code="invalid_argument")
        if not isinstance(self.branches, Mapping) or not self.branches:
            raise CausalValueError("an action table is required", reason_code="invalid_argument")
        tables = []
        for action, candidates in self.branches.items():
            if not isinstance(action, str) or len(action.encode()) > 256 or not candidates:
                raise CausalValueError(
                    "a named action with at least one candidate is required",
                    reason_code="invalid_argument",
                )
            rows = []
            for candidate in candidates:
                if not isinstance(candidate, StructuralCandidate):
                    raise CausalTypeError("candidates must be StructuralCandidate")
                if not isinstance(candidate.id, str) or len(candidate.id.encode()) > 256:
                    raise CausalValueError(
                        "bounded candidate identity required", reason_code="invalid_argument"
                    )
                rows.append(
                    {
                        "semantic_id": candidate.id,
                        "verified_sufficient": candidate.verified_sufficient,
                        "cost_units": candidate.cost_units,
                        "sample_budget": candidate.sample_budget,
                    }
                )
            tables.append({"action": action, "candidates": rows})
        return {"policy_id": self.policy_id, "branches": tables}


def _conditional_acceptance(result: Any, bound: bool) -> ArtifactAcceptance:
    return ArtifactAcceptance(
        "replayed" if result.source_verified else "loaded",
        bound,
        result.source_verified,
        False,
        proof=(
            "ConditionalStudyRanking::consume: compare actual issued combined sources and rerank"
            if result.source_verified
            else "ConditionalStudyRanking::inspect_retained: validate identity, historical receipt and retained structural ranking"
        ),
        unresolved=() if result.source_verified else ("actual_executed_composite_sources",),
    )


def _conditional_bytes(data: Any) -> bytes:
    raw = container_bytes(data)
    # Keep the owning native consumer's typed artifact/limit refusals for
    # malformed historical bytes and malformed additive envelopes alike.
    if len(raw) > 8 * 1024 * 1024 + 1024:
        return raw
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError):
        return raw
    if not isinstance(body, dict) or body.get("format") != "conditional_study_ranking_v1":
        return raw
    if body.get("version") != 1 or not isinstance(body.get("payload"), str):
        return raw
    # The native owner applies the original 4 MiB limit before parsing this
    # historical payload, including when the additive wrapper is well formed.
    return body["payload"].encode("utf-8")


@dataclass(frozen=True, slots=True)
class ConditionalStudyRanking(ScientificResult):
    """Source-backed conditional point ranking, with no EVSI or joint-state inference."""

    identity: str
    selected_action: str
    entries: tuple[StructuralEntry, ...]
    source: Mapping[str, object]
    policy: Mapping[str, object]
    _bytes: bytes
    source_verified: bool = False

    @property
    def answer(self) -> Answer:
        return Answer(
            "structured",
            detail="conditional_structural_ranking",
            structured={
                "selected_action": self.selected_action,
                "study_ids": tuple(entry.id for entry in self.entries),
            },
        )

    @artifact_export
    def export(self) -> ExportedArtifact[ConditionalStudyRanking]:
        kind = "conditional_study_ranking_v1"
        data = json.dumps(
            {"format": kind, "version": 1, "payload": self._bytes.decode("utf-8")},
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return ExportedArtifact(data, kind, ArtifactExpectation(kind, self.identity))

    @classmethod
    @outcome_operation
    @artifact_consumer(
        proof="ConditionalStudyRanking owning consumer",
        input="data",
        acceptance=_conditional_acceptance,
    )
    def consume(
        cls,
        data: bytes,
        session: CompositeSession | None = None,
        *,
        expected_identity: str | None = None,
        retained_identity: str | None = None,
    ) -> ConditionalStudyRanking:
        """Match a historical projection against explicitly replayed actual combined state."""
        _retained.admit(
            data,
            retained_identity,
            "antecedent.recalc_composite.ConditionalStudyRanking.consume",
            "antecedent.recalc_composite.ConditionalStudyRanking.consume(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
            bound=expected_identity is not None,
        )
        data = _conditional_bytes(data)
        if session is None:
            return _conditional_result(
                _native.conditional_study_ranking_inspect(data, expected_identity)
            )
        session = require_success(session)
        if not isinstance(session, CompositeSession):
            raise CausalTypeError("consume requires an actually executed CompositeSession")
        return _conditional_result(
            session._handle.consume_conditional_studies(data, expected_identity)
        )


def _conditional_result(result):
    report, data, error, source_verified = result
    raise_refusal(error, ConditionalStudyRankingRefusal)
    assert report is not None and data is not None
    wire = json.loads(report)
    return ConditionalStudyRanking(
        wire["identity"],
        wire["source"]["selected_action"],
        tuple(
            StructuralEntry(
                row["semantic_id"],
                row["rank"],
                row["verified_sufficient"],
                row["cost_units"],
                row["sample_budget"],
            )
            for row in wire["entries"]
        ),
        wire["source"],
        wire["policy"],
        bytes(data),
        bool(source_verified),
    )


@dataclass(frozen=True, slots=True)
class PreparedConditionalRanking:
    """Reuse the policy, reading the actual selected action at each execution."""

    _policy: _native.PreparedConditionalPolicy
    _session: _native.CompositeSessionHandle

    @outcome_operation
    def run(self, *, execution: Execution | None = None) -> ConditionalStudyRanking:
        policy = _execution(execution)
        if policy.cancel is not None and policy.cancel.is_cancelled():
            raise CausalCancelledError("cancelled before conditional ranking")
        return _conditional_result(policy._call(self._policy.run, self._session))


class CompositeSession:
    """Hold actual issued native state; plan and publish branches as one transaction.

    Callback policies remain supplier declarations. Mean responses supply affine
    expectations and point rankings, without joint draws or calibrated intervals.
    """

    __slots__ = ("_handle", "_origin")

    def __init__(self, native: StaticResponseSession, request: StaticResponseRequest):
        if not isinstance(native, StaticResponseSession):
            raise CausalTypeError("native must be an executed StaticResponseSession")
        self._origin = native
        self._handle = _native.CompositeSessionHandle(native._handle, _native_payload(request))

    def plan(
        self,
        request: CompositeRequest,
        *,
        execution: Execution | None = None,
    ) -> RecalcPlan:
        run = _execution(execution)
        limit, cancel = run.limits.memory_bytes, run.cancel
        wire, error = run._call(
            self._handle.plan,
            _payload(request, memory_limit_bytes=limit, cancel=cancel),
            memory_limit_bytes=limit,
            cancel=cancel,
        )
        raise_refusal(error, ExternalCallbackRefusal)
        assert wire is not None
        return RecalcPlan.from_wire(json.loads(wire))

    @outcome_operation
    def execute(
        self,
        request: CompositeRequest,
        *,
        providers: Mapping[int, CallbackProvider],
        execution: Execution | None = None,
    ) -> CompositeResult:
        if any(not isinstance(value, CallbackProvider) for value in providers.values()):
            raise CausalTypeError("providers must map branches to CallbackProvider")
        run = _execution(execution)
        ctl = _native_controls(run)
        wire, receipt, error = run._call(
            self._handle.execute,
            _payload(request, memory_limit_bytes=ctl["memory_limit_bytes"], cancel=ctl["cancel"]),
            {branch: provider._handle for branch, provider in providers.items()},
            **ctl,
        )
        raise_refusal(error, ExternalCallbackRefusal)
        assert wire is not None and receipt is not None
        body = json.loads(wire)
        return CompositeResult(
            RecalcPlan.from_wire(body["plan"]),
            RecalcReceipt._from_wire(body["receipt"], body["plan"], receipt, loaded=False),
            _supported_from_wire(body["decision"]),
        )

    def prepare_ranking(self, policy: ConditionalStudyPolicy) -> PreparedConditionalRanking:
        """Bind a policy without freezing a mutable session's source or ranking."""
        if not isinstance(policy, ConditionalStudyPolicy):
            raise CausalTypeError("policy must be ConditionalStudyPolicy")
        return PreparedConditionalRanking(
            self._handle.prepare_conditional_studies(json.dumps(policy._wire())), self._handle
        )

    @outcome_operation
    def rank_studies(self, policy: ConditionalStudyPolicy) -> ConditionalStudyRanking:
        """Run original structural ranking for the actual unique selected terminal action.

        The complete explicit rule and actual native/provider source identities are bound.
        This operation executes no callbacks or model fits and supplies no EVSI.
        """
        if not isinstance(policy, ConditionalStudyPolicy):
            raise CausalTypeError("policy must be ConditionalStudyPolicy")
        return _conditional_result(
            self._handle.rank_conditional_studies(json.dumps(policy._wire()))
        )

    @property
    def standing(self) -> SessionStanding:
        """The standing inputs this session family's stage identities declare."""
        return session_standing("composite")

    @property
    def native_response(self):
        from .estimation import _wrap_prepared_response
        from .query import ResponseCurve

        raw = self._handle.native_response()
        if raw is None:
            return None
        basis = json.loads(raw.program_basis_json())
        view = _wrap_prepared_response(
            raw, ResponseCurve(basis["treatment"], basis["outcome"], grid=basis["grid"])
        )
        return view.model_copy(
            update={"data_snapshot_id": basis["snapshot_id"], "program_id": basis["program_id"]}
        )

    def export_native(self) -> bytes:
        """Original retained native result artifact with its actual producing context."""
        return bytes(self._handle.export_native())

    def export_callback(self, branch: int) -> bytes:
        """Original attested callback output envelope, containing no executable closure."""
        return bytes(self._handle.export_callback(branch))


__all__ = [
    "CompositeRequest",
    "CompositeResult",
    "CompositeSession",
    "PreparedConditionalRanking",
    "ConditionalStudyPolicy",
    "ConditionalStudyRanking",
    "ConditionalStudyRankingRefusal",
]
