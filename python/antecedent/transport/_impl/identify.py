from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal, TypedDict

import numpy as np

from ... import _deprecation, _retained
from ..._artifact_protocol import artifact_consumer, container_bytes
from ..._columns import coerce_fields
from ..._native import (
    consume_z_transport_artifact as _consume_z_transport_artifact,
)
from ..._native import (
    consume_z_transport_sensitivity_artifact as _consume_z_transport_sensitivity_artifact,
)
from ..._native import (
    estimate_trial_transport as _estimate_trial_transport,
)
from ..._native import (
    estimate_trial_weighted_target as _estimate_trial_weighted_target,
)
from ..._native import (
    identify_transport as _identify_transport,
)
from ..._native import (
    identify_z_transport_stage as _identify_z_transport_stage,
)
from ..._native import (
    replay_z_transport_proposal as _replay_z_transport_proposal,
)
from ..._native import (
    roundtrip_expr_arena as _roundtrip_expr_arena,
)
from ...errors import CausalTypeError, CausalValueError
from ...execution import Execution
from ...graph import Admg
from ...query import (
    AverageDerivative,
    DirectionalDerivative,
    Elasticity,
    PointDerivative,
    ResponseCurve,
    ResponseJacobian,
    SemiElasticity,
)
from .._consumption import TransportConsumption
from .._controls import call_native, resolve
from .._status import identification_status as _canonical_status
from .catalog import (
    EvidenceCatalog,
    SelectionDiagram,
    ZTransportCandidate,
    ZTransportQuery,
)
from .limits import _non_negative, _optional_non_negative


@dataclass(frozen=True, slots=True)
class TransportQuery:
    """Transport a response query under a single-source selection diagram.

    ``query`` is the response requested in the target population, ``diagram``
    the selection diagram's populations and mechanism-selection targets, and
    ``source_experiments`` the variables randomized in the source.

    :func:`antecedent.analyze` estimates the supported cell (explicit ``Admg``,
    Frequentist, validation ``none``): a mean :class:`antecedent.ResponseCurve`
    transported from trial to target by binary trial-to-target IPW. It reads
    three data columns named by the keyword-only fields: ``trial`` (source-trial
    membership, nonzero for trial rows), ``selection_probability``
    (``P(S=1 | X)`` on every row) and ``treatment_probability``
    (``P(A=1 | X, S=1)`` on trial rows). The selection diagram and these column
    bindings freeze at prepare; a refresh reads the columns from the new data.
    """

    query: object
    diagram: SelectionDiagram
    source_experiments: Sequence[str] = ()
    _: KW_ONLY
    catalog: EvidenceCatalog | None = None
    trial: str | None = None
    selection_probability: str | None = None
    treatment_probability: str | None = None
    #: A weighted target population (:func:`antecedent.population.target_kernel` or
    #: :func:`antecedent.population.target_row_weights`) over covariate columns of the analysed
    #: table. The target is then the non-participant rows reweighted by it, behind the overlap
    #: gates of the weighted target; ``None`` keeps the labelled target population.
    target: object | None = None
    #: Caller-supplied trial outcome regressions ``(control, treated)``: two columns holding
    #: ``E[Y | X, S=1, A=0]`` and ``E[Y | X, S=1, A=1]`` on every row. The study then also
    #: carries the augmented (AIPW) contrast beside the IPW contrast it publishes, stated in
    #: the ``estimate.transport.trial_aipw_supplied`` diagnostic; ``None`` reads none.
    outcome_regressions: tuple[str, str] | None = None
    kind: Literal["transport"] = field(default="transport", init=False, repr=False)

    def __post_init__(self) -> None:
        if self.query is None:
            raise CausalValueError("query must not be None")
        if len(set(self.source_experiments)) != len(self.source_experiments):
            raise CausalValueError("source_experiments must not contain duplicates")
        if any(not value.strip() for value in self.source_experiments):
            raise CausalValueError("source_experiments must contain variable names")
        if self.catalog is not None:
            derived = list(self.catalog.source_experiment_variables(self.diagram.source))
            explicit = list(self.source_experiments)
            if explicit and set(explicit) != set(derived):
                raise CausalValueError("source_experiments disagree with the evidence catalog")
            if not explicit:
                coerce_fields(self, source_experiments=tuple(derived))
        if self.target is not None:
            from ...population import WeightedPopulation

            if not isinstance(self.target, WeightedPopulation):
                raise CausalTypeError("target= takes target_kernel(...) or target_row_weights(...)")
            if self.trial is None:
                raise CausalValueError(
                    "a weighted target reads the trial columns: pass trial=, "
                    "selection_probability= and treatment_probability="
                )
        if self.outcome_regressions is not None:
            regressions = tuple(self.outcome_regressions)
            if len(regressions) != 2 or any(not str(name).strip() for name in regressions):
                raise CausalValueError(
                    "outcome_regressions names two columns: (control, treated) regressions"
                )
            if regressions[0] == regressions[1]:
                raise CausalValueError("the control and treated regressions must be distinct")
            if self.trial is None:
                raise CausalValueError(
                    "supplied outcome regressions are read with the trial columns: pass trial=, "
                    "selection_probability= and treatment_probability="
                )
            coerce_fields(self, outcome_regressions=(str(regressions[0]), str(regressions[1])))
        columns = (self.trial, self.selection_probability, self.treatment_probability)
        if any(column is not None for column in columns):
            if any(column is None for column in columns):
                raise CausalValueError(
                    "trial, selection_probability and treatment_probability name the trial "
                    "columns together; supply all three"
                )
            if any(not str(column).strip() for column in columns):
                raise CausalValueError("trial columns must be non-empty variable names")
            if len(set(columns)) != len(columns):
                raise CausalValueError("trial columns must be distinct")

    @property
    def trial_columns(self) -> tuple[str, str, str] | None:
        """``(trial, selection_probability, treatment_probability)`` when bound."""
        if self.trial is None or self.selection_probability is None:
            return None
        if self.treatment_probability is None:
            return None
        return (self.trial, self.selection_probability, self.treatment_probability)


@dataclass(frozen=True, slots=True)
class PopulationFactor:
    """One population-labelled distribution factor in a transport formula."""

    population: str
    variables: Sequence[str]
    conditioned_on: Sequence[str]
    interventions: Sequence[str]
    regime: int | None = None


@dataclass(frozen=True, slots=True)
class DirectFormula:
    """A transport formula that reads one population-labelled factor directly."""

    factor: PopulationFactor


@dataclass(frozen=True, slots=True)
class StandardizationFormula:
    """A transport formula that standardizes the source response over ``over``.

    ``source_response`` and ``target_law`` are the two :class:`PopulationFactor` terms.
    """

    over: Sequence[str]
    source_response: PopulationFactor
    target_law: PopulationFactor


@dataclass(frozen=True, slots=True)
class RecursiveFactorizationFormula:
    """A transport formula given as a sum over ``sum_out`` of a product of factors.

    ``factors`` are the population-labelled :class:`PopulationFactor` terms of the product.
    """

    sum_out: Sequence[str]
    factors: Sequence[PopulationFactor]


TransportFormula = DirectFormula | StandardizationFormula | RecursiveFactorizationFormula


@dataclass(frozen=True, slots=True)
class TransportCertificate:
    """Certificate that a transport formula was derived: the ``rule`` and the selection targets.

    ``selection_targets`` names the mechanism-selection variables the rule relies on.
    """

    rule: str
    selection_targets: Sequence[str]


@dataclass(frozen=True, slots=True)
class NotCertifiedCertificate:
    """Conservative refusal; this is not a general non-transportability claim."""

    reason: str
    witness: Sequence[str]
    message: str


# Historical name denotes an inconclusive result, never an impossibility proof.
NonTransportableCertificate = NotCertifiedCertificate


@dataclass(frozen=True, slots=True)
class MissingEvidenceCertificate:
    """Required available evidence was absent. Distinct from :class:`NotCertifiedCertificate`."""

    reason: str
    missing: Sequence[str]
    message: str


@dataclass(frozen=True, slots=True)
class TransportIdentification:
    """The result of identifying a transport query: a formula, if any, and its certificate.

    ``formula`` is ``None`` unless the effect is transportable (:attr:`transportable`);
    ``certificate`` then explains the refusal, and ``outcome`` keeps the earlier status
    spelling. Read :attr:`identification_status` for the canonical status.
    """

    formula: TransportFormula | None
    certificate: TransportCertificate | NotCertifiedCertificate | MissingEvidenceCertificate
    outcome: str = "not_certified"
    provenance: Mapping[str, Any] = field(
        default_factory=lambda: {"operation_ids": ["identify.transport_sid"]}
    )
    pretty: str | None = None
    latex: str | None = None
    leaf_bindings: tuple[tuple[str, int | None], ...] = ()
    expr_root: int | None = None
    expr_wire_json: str | None = None
    # The native `TransportIdentificationResult` this was built from. `estimate_trial_effect`
    # forwards it to the native estimator so the refusal gate keys off the certificate that was
    # actually produced by `identify(...)`, not off this frozen dataclass's own (re-derivable
    # but caller-editable) `transportable` property. Opaque outside this module.
    _native: Any = field(default=None, repr=False, compare=False)

    @property
    def transportable(self) -> bool:
        return self.formula is not None

    @property
    def identification_status(self) -> str:
        """Canonical identification status (``identified``, ``proven_non_transportable``,
        ``missing_evidence``, ``not_certified`` or ``budget_cancel``); ``outcome`` keeps
        its earlier spelling."""
        return _canonical_status(self.outcome)


@dataclass(frozen=True, slots=True)
class OverlapDiagnostic:
    probability_min: float
    probability_max: float
    effective_sample_size: float
    extreme_weight_count: int


@dataclass(frozen=True, slots=True)
class TransportOverlapReport:
    selection: OverlapDiagnostic
    treatment: OverlapDiagnostic


@dataclass(frozen=True, slots=True)
class TrialTransportEstimate:
    # Rule id of the transport certificate that authorized this estimate, so the result
    # carries its own identification provenance rather than relying on the caller to
    # remember which `TransportIdentification` it passed to `estimate_trial_effect`.
    """Inverse-probability-weighted trial-to-target contrast, with overlap diagnostics.

    ``ipw`` and ``aipw`` are the point contrasts (``aipw`` is ``None`` when not computed),
    ``rule`` names the certificate that authorized them and ``overlap`` reports the selection
    and treatment overlap. The ``*_se`` fields are set only for a weighted target.
    """

    rule: str
    ipw: float
    aipw: float | None
    overlap: TransportOverlapReport
    provenance: Mapping[str, Any] = field(
        default_factory=lambda: {"operation_ids": ["estimate.trial_to_target"]}
    )
    #: Delta-method standard errors of the IPW and AIPW contrasts for a weighted target;
    #: ``None`` for the unweighted target.
    ipw_se: float | None = None
    aipw_se: float | None = None
    #: The weighted target population the estimate is about, with its overlap diagnostics
    #: (:class:`antecedent.population.WeightedTargetReport`) and the overlap of the trial rows
    #: with it in ``trial_overlap``; ``None`` for the unweighted target.
    weighted_target: Any = None
    trial_overlap: Any = None


def _response_args(query: object) -> dict[str, Any]:
    supported = (
        ResponseCurve,
        AverageDerivative,
        PointDerivative,
        Elasticity,
        SemiElasticity,
        DirectionalDerivative,
        ResponseJacobian,
    )
    if not isinstance(query, supported):
        raise CausalTypeError("TransportQuery.query must be a response-family query")
    if getattr(query, "observation", None) is not None:
        raise CausalValueError("transport identification currently requires complete observation")
    if getattr(query, "observation_assumptions", ()):
        raise CausalValueError(
            "transport identification does not yet compose observation_assumptions"
        )
    if getattr(query, "target_population", None) is not None:
        raise CausalValueError(
            "TransportQuery owns its source/target populations; its embedded response "
            "must not set target_population"
        )
    at: list[float] | None
    if isinstance(query, (DirectionalDerivative, ResponseJacobian)):
        treatments = list(query.treatments)
        outcomes = list(query.outcomes)
        at = (
            [query.at[name] for name in treatments]
            if isinstance(query.at, Mapping)
            else list(query.at)
        )
    else:
        treatments = [query.treatment]
        outcomes = [query.outcome]
        at = [query.at] if hasattr(query, "at") else None
    direction = None
    if isinstance(query, DirectionalDerivative):
        direction = (
            [query.direction[name] for name in treatments]
            if isinstance(query.direction, Mapping)
            else list(query.direction)
        )
    scale = "identity"
    if isinstance(query, Elasticity):
        scale = "log_log"
    elif isinstance(query, SemiElasticity):
        scale = "log_treatment" if query.log_scale == "treatment" else "log_outcome"
    weighting = getattr(query, "weighting", None) or "observed"
    if not isinstance(weighting, str):
        raise CausalTypeError("AverageDerivative.weighting currently accepts 'observed'")
    return {
        "kind": query.kind,
        "treatments": treatments,
        "outcomes": outcomes,
        "grid": list(query.grid) if isinstance(query, ResponseCurve) else None,
        "at": at,
        "direction": direction,
        "order": getattr(query, "order", 1),
        "scale": scale,
        "weighting": weighting,
    }


def identify(*, graph: Admg, query: TransportQuery) -> TransportIdentification:
    """Identify a single-source graphical transport formula and its certificate."""

    if not isinstance(graph, Admg):
        raise CausalTypeError("transport.identify requires graph=Admg(...)")
    if not isinstance(query, TransportQuery):
        raise CausalTypeError("query must be a TransportQuery")
    raw = _identify_transport(
        graph,
        list(query.diagram.selections),
        query.diagram.source,
        query.diagram.target,
        list(query.source_experiments),
        catalog=query.catalog,
        **_response_args(query.query),
    )
    if not raw.transportable:
        if raw.reason is None or raw.message is None:
            raise RuntimeError("native transport refusal omitted its certificate")
        if raw.outcome == "missing_evidence":
            return TransportIdentification(
                None,
                MissingEvidenceCertificate(raw.reason, raw.selection_targets, raw.message),
                outcome=raw.outcome,
                _native=raw,
            )
        return TransportIdentification(
            None,
            NotCertifiedCertificate(raw.reason, raw.selection_targets, raw.message),
            outcome=raw.outcome,
            _native=raw,
        )
    factors = [
        PopulationFactor(population, variables, conditioned_on, interventions, regime)
        for population, variables, conditioned_on, interventions, regime in zip(
            raw.factor_populations,
            raw.factor_variables,
            raw.factor_conditioned_on,
            raw.factor_interventions,
            raw.factor_regimes,
            strict=True,
        )
    ]
    if raw.formula_kind == "direct":
        formula: TransportFormula = DirectFormula(factors[0])
    elif raw.formula_kind == "standardize":
        formula = StandardizationFormula(raw.marginalize, factors[0], factors[1])
    elif raw.formula_kind == "recursive_factorization":
        formula = RecursiveFactorizationFormula(raw.marginalize, factors)
    else:  # native result invariant
        raise RuntimeError(f"unknown native transport formula {raw.formula_kind!r}")
    if raw.rule is None:
        raise RuntimeError("native transport formula omitted its certificate rule")
    return TransportIdentification(
        formula,
        TransportCertificate(raw.rule, raw.selection_targets),
        outcome=raw.outcome,
        pretty=raw.expr_pretty,
        latex=raw.expr_latex,
        leaf_bindings=tuple(zip(raw.leaf_populations, raw.leaf_regimes, strict=True)),
        expr_root=raw.expr_root,
        expr_wire_json=raw.expr_wire_json,
        _native=raw,
    )


def identify_z_transport(
    *,
    graph: Admg,
    query: ZTransportQuery,
    max_steps: int = 100_000,
    max_depth: int = 256,
    max_support_rows: int = 1_000_000,
    execution: Execution | None = None,
) -> Any:
    """Create a native stage for bounded single-source z-transport search.

    The returned stage exposes ``outcome`` and ``reason``. Positive formulas
    are checked before binding evidence; a negative search is not treated as a
    theorem obstruction unless the complete experimental-family premises hold.
    Call ``stage.decide(catalog)`` to check those premises and obtain a
    replayable bounded obstruction or a precise missing-evidence result.
    On an identified result, call ``prepare_exact`` or ``prepare_empirical``
    to obtain a point-only execution. The limits are retained by the stage and
    inherited by every decision, preparation and proposal made from it.
    """
    if not isinstance(graph, Admg):
        raise CausalTypeError("transport.identify_z_transport requires graph=Admg(...)")
    if not isinstance(query, ZTransportQuery):
        raise CausalTypeError("query must be a ZTransportQuery")
    return call_native(
        execution,
        _identify_z_transport_stage,
        graph,
        list(query.diagram.selections),
        query.diagram.source,
        query.diagram.target,
        list(query.outcomes),
        list(query.treatments),
        list(query.controllable),
        dict(query.experiment_assignment),
        max_steps=_non_negative("max_steps", max_steps),
        max_depth=_non_negative("max_depth", max_depth),
        max_support_rows=_non_negative("max_support_rows", max_support_rows),
        cancel="cancel",
        memory="memory_bytes",
    )


class _ReplayLimits(TypedDict):
    """Validated replay limits, keeping the mandatory bounds int and the rest optional."""

    max_operations: int
    max_depth: int
    max_support_rows: int | None
    max_laws: int | None
    max_law_cells: int | None


def _consume_limits(
    max_operations: int,
    max_depth: int,
    max_support_rows: int | None,
    max_laws: int | None,
    max_law_cells: int | None,
) -> _ReplayLimits:
    """Validated consumer-side replay limits; ``None`` keeps the native default."""
    return {
        "max_operations": _non_negative("max_operations", max_operations),
        "max_depth": _non_negative("max_depth", max_depth),
        "max_support_rows": _optional_non_negative("max_support_rows", max_support_rows),
        "max_laws": _optional_non_negative("max_laws", max_laws),
        "max_law_cells": _optional_non_negative("max_law_cells", max_law_cells),
    }


@artifact_consumer(
    proof="ZTransportArtifactWire consumer: checks proof and provider bindings then replays the retained point",
    replayable=True,
    identity=(),
)
def consume_z_transport_artifact(
    artifact: bytes,
    *,
    max_operations: int = 10_000_000,
    max_depth: int = 256,
    max_support_rows: int | None = None,
    max_laws: int | None = None,
    max_law_cells: int | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> TransportConsumption:
    """Independently verify and recompute an exported point-only zTR result.

    The replay runs under the consumer's own limits (``max_operations``,
    ``max_depth``, ``max_support_rows``, ``max_laws``, ``max_law_cells``);
    nothing the artifact recorded raises them, and an artifact whose stored
    laws or recorded limits exceed them is refused.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.transport._impl.identify.consume_z_transport_artifact",
        "antecedent.transport._impl.identify.consume_z_transport_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
    )
    artifact = container_bytes(artifact)
    if not isinstance(artifact, bytes):
        raise CausalTypeError("artifact must be bytes")
    return TransportConsumption.from_checked_json(
        "consume_z_transport_artifact",
        call_native(
            execution,
            _consume_z_transport_artifact,
            artifact,
            **_consume_limits(max_operations, max_depth, max_support_rows, max_laws, max_law_cells),
            cancel="cancel",
            memory="memory_bytes",
        ),
    )


@dataclass(frozen=True, slots=True)
class PreparedZFailureSnapshot:
    """Retained z-transport failure question under the stage's search limits."""

    _program: Any
    _execution: Execution

    def run(self, *, execution: Execution | None = None) -> bytes:
        """Recompute and serialize the failure under the current execution policy."""
        policy = self._execution if execution is None else resolve(execution)
        return bytes(call_native(policy, self._program.run, memory=None))


def prepare_z_failure_snapshot(
    stage: Any, catalog: EvidenceCatalog, *, execution: Execution | None = None
) -> PreparedZFailureSnapshot:
    """Compile the snapshot question without assessing evidence."""
    policy = resolve(execution)
    return PreparedZFailureSnapshot(
        call_native(policy, stage.prepare_failure_snapshot, catalog, memory=None), policy
    )


@dataclass(frozen=True, slots=True)
class PreparedZEvidencePlan:
    """A verified failure snapshot and fixed candidate universe."""

    _program: Any
    _execution: Execution

    def run(self, *, execution: Execution | None = None) -> tuple[dict[str, Any], tuple[Any, ...]]:
        """Assess the candidates anew and return the budget receipt and proposals."""
        import json

        policy = self._execution if execution is None else resolve(execution)
        report, proposals = call_native(policy, self._program.run, memory=None)
        return json.loads(report), tuple(proposals)


def prepare_z_transport_evidence(
    stage: Any,
    catalog: EvidenceCatalog,
    candidates: Sequence[ZTransportCandidate],
    *,
    failure_snapshot: bytes | None = None,
    max_evaluated: int | None = None,
    execution: Execution | None = None,
) -> PreparedZEvidencePlan:
    """Bind the stage, verify its failure and compile the candidate assessments."""
    policy = resolve(execution)
    _validate_evidence_plan(stage, failure_snapshot, max_evaluated)
    program = call_native(
        policy,
        stage.prepare_evidence,
        catalog,
        list(candidates),
        failure_snapshot,
        max_evaluated=max_evaluated,
        cancel="cancel",
        memory=None,
    )
    return PreparedZEvidencePlan(program, policy)


def _validate_evidence_plan(
    stage: Any, failure_snapshot: bytes | None, max_evaluated: int | None
) -> None:
    if not hasattr(stage, "plan_evidence"):
        raise CausalTypeError("stage must be returned by identify_z_transport")
    if failure_snapshot is not None and not isinstance(failure_snapshot, bytes):
        raise CausalTypeError("failure_snapshot must be bytes")
    if max_evaluated is not None and _non_negative("max_evaluated", max_evaluated) == 0:
        raise CausalValueError("max_evaluated must be at least one")


def plan_z_transport_evidence(
    stage: Any,
    catalog: EvidenceCatalog,
    candidates: Sequence[ZTransportCandidate],
    *,
    failure_snapshot: bytes | None = None,
    max_evaluated: int | None = None,
    execution: Execution | None = None,
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    """Assess candidates against a stage's frozen failure and catalog.

    Passing ``failure_snapshot`` reuses an exported snapshot and verifies that
    it exactly matches this stage and catalog before planning. At most
    ``max_evaluated`` candidates are assessed (all of them by default); the
    report's ``candidate_universe_size``, ``search_limit``, ``evaluated``,
    ``unevaluated`` and ``truncated`` keys are the budget receipt.
    """
    import json

    _validate_evidence_plan(stage, failure_snapshot, max_evaluated)
    report, proposals = call_native(
        execution,
        stage.plan_evidence,
        catalog,
        list(candidates),
        failure_snapshot,
        max_evaluated=max_evaluated,
        cancel="cancel",
        memory=None,
    )
    return json.loads(report), tuple(proposals)


@artifact_consumer(
    proof="native sensitivity consumer replays the independently checked baseline and recomputes the discrete contamination assumption range",
    replayable=True,
    resumable=False,
    identity=(),
)
def consume_z_transport_sensitivity_artifact(
    artifact: bytes,
    *,
    max_operations: int = 10_000_000,
    max_depth: int = 256,
    max_support_rows: int | None = None,
    max_laws: int | None = None,
    max_law_cells: int | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> TransportConsumption:
    """Independently verify and recompute a portable zTR sensitivity range.

    The embedded baseline replays under the consumer's own limits, as in
    :func:`consume_z_transport_artifact`.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.transport._impl.identify.consume_z_transport_sensitivity_artifact",
        "antecedent.transport._impl.identify.consume_z_transport_sensitivity_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
    )
    artifact = container_bytes(artifact)
    if not isinstance(artifact, bytes):
        raise CausalTypeError("artifact must be bytes")
    return TransportConsumption.from_checked_mapping(
        "z_transport_sensitivity",
        call_native(
            execution,
            _consume_z_transport_sensitivity_artifact,
            artifact,
            **_consume_limits(max_operations, max_depth, max_support_rows, max_laws, max_law_cells),
            cancel="cancel",
            memory="memory_bytes",
        ),
    )


@artifact_consumer(
    proof="native Z proposal replay re-derives the original failure and verifies the hypothetical proof/catalog binding",
    replayable=True,
    resumable=False,
    identity=(),
    unresolved=(
        "hypothetical proof replay establishes no numerical effect or arriving-data acceptance",
    ),
)
def replay_z_transport_proposal(
    artifact: bytes,
    *,
    max_steps: int = 100_000,
    max_depth: int = 256,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> TransportConsumption:
    """Independently replay a portable hypothetical zTR study proposal.

    The frozen failure is re-derived under the caller's identification limits
    before the hypothetical proof is rebound.
    """
    artifact = container_bytes(artifact)
    _retained.admit(
        artifact, retained_identity, "replay_z_transport_proposal", "replay_z_transport_proposal"
    )
    if not isinstance(artifact, bytes):
        raise CausalTypeError("proposal artifact must be bytes")
    call_native(
        execution,
        _replay_z_transport_proposal,
        artifact,
        max_steps=_non_negative("max_steps", max_steps),
        max_depth=_non_negative("max_depth", max_depth),
        cancel="cancel",
        memory="memory_bytes",
    )
    return TransportConsumption.from_checked_mapping("z_transport_proposal", {})


def reload_lowered_expression(
    identification: TransportIdentification,
) -> tuple[str, str, tuple[tuple[str, int | None], ...], tuple[int, ...]]:
    """Reload a lowered arena from its artifact JSON and return display/bindings."""

    if identification.expr_wire_json is None or identification.expr_root is None:
        raise CausalValueError("identification has no lowered expression to reload")
    pretty, latex, populations, regimes, free = _roundtrip_expr_arena(
        identification.expr_wire_json,
        identification.expr_root,
    )
    return pretty, latex, tuple(zip(populations, regimes, strict=True)), tuple(free)


def reload_lowered_program(identification: TransportIdentification) -> Any:
    """Return a bounded, checked executable program for an identified expression.

    The returned native program owns the validated arena and semantic schema.
    Exact evaluation requires an explicit catalog and provider laws; this
    function does not infer or fetch them.
    """
    if not isinstance(identification, TransportIdentification):
        raise CausalTypeError("reload_lowered_program requires a TransportIdentification")
    if identification._native is None or not identification.transportable:
        raise CausalValueError("identification has no checked expression to reload")
    return identification._native.reload_checked_program()


def restore_lowered_program(identification: TransportIdentification, wire_json: str) -> Any:
    """Independently import and verify a checked program against its identification."""
    if not isinstance(identification, TransportIdentification):
        raise CausalTypeError("restore_lowered_program requires a TransportIdentification")
    if identification._native is None or not identification.transportable:
        raise CausalValueError("identification has no checked expression to reload")
    return identification._native.load_checked_program(wire_json)


def estimate_trial_effect(
    identification: TransportIdentification,
    treatment: Sequence[bool],
    outcome: Sequence[float],
    trial: Sequence[bool],
    selection_probability: Sequence[float],
    treatment_probability: Sequence[float],
    *,
    mu0: Sequence[float] | None = None,
    mu1: Sequence[float] | None = None,
    target: Any = None,
    covariates: Mapping[str, Sequence[float]] | None = None,
    execution: Execution | None = None,
) -> TrialTransportEstimate:
    """Estimate a trial-to-target binary-treatment contrast by IPW and optional AIPW.

    This computes IPW and, from the caller's own outcome regressions ``mu0`` and ``mu1``,
    AIPW. It returns bare numbers with their overlap diagnostics and carries no study,
    contract, export, interval, calibration slot or support claim; the only thing it checks is
    the identification certificate and the input shapes and ranges. ``execution`` supplies the
    memory, work and cancellation policy the numerical kernels obey.
    ``antecedent.analyze(data, graph=Admg, query=TransportQuery(..., trial=,
    selection_probability=, treatment_probability=))`` is the compiled, study-retaining
    path and the one to use for a claim.

    ``identification`` must be the result of :func:`identify` for this query.
    Identification and estimation stay separate operations, but the estimator
    now requires the certificate: when ``identification.transportable`` is
    ``False`` (a :class:`NotCertifiedCertificate`, i.e. ``identify``
    returned ``NotCertified``), this raises ``CausalEstimateError`` instead of
    returning a number for a quantity that was never shown to be identified.
    A refusal is a conservative "no rule applies", not a proof of
    non-transportability — see :class:`NotCertifiedCertificate`.

    The positional order is ``(treatment, outcome)``, matching Antecedent's
    scalar causal-query convention.

    ``target`` makes the target population a weighted target
    (:func:`antecedent.population.target_kernel` or
    :func:`antecedent.population.target_row_weights`): the non-participant rows reweighted by
    a kernel over covariate distance, or by declared row weights. ``covariates`` names the
    columns (one value per row, trial and target rows alike) the declaration reads. The
    estimate carries delta-method standard errors, the weighted target's overlap diagnostics
    and the overlap of the trial rows with it; a target with no overlap is refused with
    ``transport_target_overlap_failed`` and a next attempt.

    Deprecated: the compiled study computes the identical numbers. ``antecedent.analyze`` with
    ``TransportQuery(..., trial=, selection_probability=, treatment_probability=)`` publishes the
    IPW point and standard error; ``outcome_regressions=(mu0_column, mu1_column)`` adds the
    augmented contrast (the ``estimate.transport.trial_aipw_supplied`` diagnostic), and
    ``target=`` the weighted target with its AIPW standard error.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.transport.estimate_trial_effect",
        "antecedent.analyze(data, graph=Admg, query=TransportQuery(..., trial=, "
        "selection_probability=, treatment_probability=, outcome_regressions=, target=))",
    )
    if not isinstance(identification, TransportIdentification):
        raise CausalTypeError(
            "estimate_trial_effect requires identification=transport.identify(...)"
        )
    if (mu0 is None) != (mu1 is None):
        raise CausalValueError("mu0 and mu1 must be supplied together")
    if target is not None:
        return _weighted_target_estimate(
            identification,
            target,
            covariates,
            treatment=treatment,
            outcome=outcome,
            trial=trial,
            selection_probability=selection_probability,
            treatment_probability=treatment_probability,
            mu0=mu0,
            mu1=mu1,
            execution=execution,
        )
    if covariates is not None:
        raise CausalValueError("covariates are read only with a weighted target=")
    raw = call_native(
        execution,
        _estimate_trial_transport,
        identification._native,
        np.asarray(outcome, dtype=np.float64),
        list(treatment),
        list(trial),
        np.asarray(selection_probability, dtype=np.float64),
        np.asarray(treatment_probability, dtype=np.float64),
        memory=None,
        seed="seed",
        mu0=None if mu0 is None else np.asarray(mu0, dtype=np.float64),
        mu1=None if mu1 is None else np.asarray(mu1, dtype=np.float64),
    )
    return TrialTransportEstimate(
        raw.rule,
        raw.ipw,
        raw.aipw,
        TransportOverlapReport(
            OverlapDiagnostic(
                raw.selection_probability_min,
                raw.selection_probability_max,
                raw.selection_effective_sample_size,
                raw.selection_extreme_weight_count,
            ),
            OverlapDiagnostic(
                raw.treatment_probability_min,
                raw.treatment_probability_max,
                raw.treatment_effective_sample_size,
                raw.treatment_extreme_weight_count,
            ),
        ),
    )


def _weighted_target_estimate(
    identification: TransportIdentification,
    target: Any,
    covariates: Mapping[str, Sequence[float]] | None,
    *,
    treatment: Sequence[bool],
    outcome: Sequence[float],
    trial: Sequence[bool],
    selection_probability: Sequence[float],
    treatment_probability: Sequence[float],
    mu0: Sequence[float] | None,
    mu1: Sequence[float] | None,
    execution: Execution | None,
) -> TrialTransportEstimate:
    """The trial contrast for a weighted target; the native facade owns every number."""
    from ...population import WeightedPopulation, WeightedTargetReport

    if not isinstance(target, WeightedPopulation):
        raise CausalTypeError("target= takes target_kernel(...) or target_row_weights(...)")
    if not covariates:
        raise CausalValueError("a weighted target needs covariates= naming the columns it reads")
    names = [str(name) for name in covariates]
    arrays = [np.asarray(covariates[name], dtype=np.float64) for name in covariates]
    raw = call_native(
        execution,
        _estimate_trial_weighted_target,
        identification._native,
        np.asarray(outcome, dtype=np.float64),
        list(treatment),
        list(trial),
        np.asarray(selection_probability, dtype=np.float64),
        np.asarray(treatment_probability, dtype=np.float64),
        names,
        arrays,
        target._declaration(names),
        memory=None,
        cancel=None,
        mu0=None if mu0 is None else np.asarray(mu0, dtype=np.float64),
        mu1=None if mu1 is None else np.asarray(mu1, dtype=np.float64),
    )
    report = WeightedTargetReport._from_native(raw["report"], names)
    from ...priors import TargetOverlap

    return TrialTransportEstimate(
        raw["rule"],
        raw["ipw"],
        raw["aipw"],
        TransportOverlapReport(
            OverlapDiagnostic(
                raw["selection_probability_min"],
                raw["selection_probability_max"],
                raw["selection_effective_sample_size"],
                raw["selection_extreme_weight_count"],
            ),
            OverlapDiagnostic(
                raw["treatment_probability_min"],
                raw["treatment_probability_max"],
                raw["treatment_effective_sample_size"],
                raw["treatment_extreme_weight_count"],
            ),
        ),
        ipw_se=raw["ipw_se"],
        aipw_se=raw["aipw_se"],
        weighted_target=report,
        trial_overlap=TargetOverlap._from_native(raw["report"]["trial_overlap"]),
    )
