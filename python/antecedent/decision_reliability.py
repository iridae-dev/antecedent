"""Reliability of sampled and adaptively selected decisions.

Computing a decision from a supplied law is not the same as establishing that the decision is
reliable. :func:`assess` takes per-draw utilities of a finite candidate set
(:class:`DecisionDraws`, built from numpy arrays with the stream each came from and the declared
dependence) and reports three uncertainties **separately**, never summed::

    from antecedent import require_success

    import numpy as np
    from antecedent import decision_reliability as dr

    stream = dr.StreamId(run_seed=1, purpose="selection", replicate=0, label="posterior")
    draws = dr.DecisionDraws.from_arrays(
        {"a": a_utilities, "b": b_utilities},
        stream=stream,
        source="posterior",
        coupling="shared_simulation",
        within_stream="independent",
    )
    outcome = dr.assess(draws, dr.ReliabilityRequest(ranking=dr.RankingRequest(baseline="b")))
    result = require_success(outcome)
    result.report.source_uncertainty      # spread of the utility under the supplied law
    result.report.monte_carlo_error       # standard errors and effective sample sizes
    result.report.selection_uncertainty   # in-sample value, winner's-curse bound, validation

* **Source-distribution uncertainty** is the spread of the utility under the supplied law (none
  when the law is declared ``known_law``). It does not shrink with more draws.
* **Monte Carlo error** is the standard error and effective sample size of utility means,
  differences, threshold probabilities and risk measures (``cvar`` by its influence function,
  quantiles by Maritz-Jarrett), accounting for common random numbers, dependent streams (batch
  means) and importance weights (Kish).
* **Selection-induced uncertainty** labels the unadjusted maximum ``in_sample`` and reports a
  winner's-curse bound, a held-out re-evaluation on an independent stream, or a sample split, with
  the streams that selected and validated.

Everything is a point diagnostic labelled uncalibrated. Ranking probabilities (best, top-``k``,
better than a baseline) are Monte Carlo estimates under the supplied law over the candidates as
supplied, refused for adaptively generated candidates without a :class:`CandidateSearchRecord`.
:meth:`DecisionReliability.publish` and :func:`publish` always return the route's calibration
slot (``calibrated`` only where a current coverage record measured the route at its coordinate),
and
:meth:`DecisionReliability.combined_uncertainty` always raises
``uncertainty_components_not_combined``.

Every validation, number, identity and refusal is computed in Rust; this module builds the
declarations and presents the results. :meth:`DecisionReliability.export` writes
``decision_reliability_v1``; :func:`consume_decision_reliability_artifact` recomputes the report
from the carried draws and refuses any edited draw, stream, declaration or claimed value.

**Derived uncertainty.** :func:`derive_uncertainty` (or
:meth:`DecisionReliability.derive_uncertainty`) derives the three components as three separate blocks: the source-distribution spread
copied from the report, the Monte Carlo component (Wald intervals for utilities and differences, Wilson
intervals at the effective sample size for ranking probabilities) and the selection component (a
confidence set for the best candidate and a selection-corrected interval, next to the held-out
interval when the decision was re-evaluated). The derivation is a construction, not a claim:
:meth:`DerivedUncertainty.publish` always returns the route's calibration slot, and :func:`coverage_design`
returns the measurement design as data. A derivation is never stored beside the artifact: :func:`consume_derived_uncertainty`
recomputes it from the carried draws.

**Producer connection.** :func:`reach_carrier` takes per-draw utilities kept by a cohort decision
(:class:`CohortUtilityDraws`) or a sequential evaluation (:class:`RolloutUtilityDraws`,
:class:`OffPolicyReturnDraws`) to a carrier whose stream identity is built from the producer's own
semantic coordinates. A point-only output (:class:`PointOnlyOutput`) is refused with a typed
reason (``joint_law_required`` for a cohort mean, ``diagnostic_not_available`` for a rollout or
off-policy mean).

**Fixed sequential policies.** :func:`sequential_policy_reliability` compiles a declared
:mod:`~antecedent.sequential_evaluation` model, two or more fixed policies and an evaluation
mode (common-stream rollouts, or a whole-trajectory bootstrap of a logged behaviour policy) into
one program, evaluates every policy and assesses the decision among them. The result
(:class:`SequentialPolicyReliability`) exports the raw declaration, and
:func:`consume_sequential_policy_reliability` re-evaluates it from scratch. Its producer, draws
and diagnostic embed in a composition bundle with
:meth:`antecedent.composition_bundle.BundleBuilder.add_sequential_policy_reliability`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from inspect import signature
from typing import TYPE_CHECKING, Any, Generic, Literal, ParamSpec, TypeVar, cast

import numpy as np

from . import _native, _retained
from ._artifact_protocol import (
    ArtifactAcceptance,
    ArtifactExpectation,
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._defaults import METHOD
from ._freeze import freeze, thaw
from ._refusal import StructuredRefusal, raise_refusal
from ._reliability_records import (
    CalibrationCoordinate,
    CandidateRankStatement,
    DependenceStatement,
    FunctionalEstimate,
    McEstimate,
    MonteCarloErrorReport,
    SelectionUncertainty,
    SourceUncertainty,
    WinnersCurseBound,
)
from ._scientific import ScientificResult
from ._unit_support import read_unit_support
from ._validate import count as _count
from ._validate import finite_float_protocol as _real
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError
from .execution import Execution
from .outcomes import Outcome, capture_outcome, outcome_operation, require_success

if TYPE_CHECKING:
    from .sequential_evaluation import (
        FiniteModel,
        LearnedFromEvaluationData,
        LoggedTrajectory,
        Policy,
        ReweightedStaticScores,
    )

__all__ = [
    "PreparedReliability",
    "FunctionalEstimate",
    "McEstimate",
    "WinnersCurseBound",
    "sampled_decision_estimate",
    "selection_aware_winners_curse",
    "prepare",
    "MonteCarloErrorReport",
    "SourceUncertainty",
    "SelectionUncertainty",
    "CandidateRankStatement",
    "DependenceStatement",
    "CalibrationCoordinate",
    "BatchPlan",
    "CandidateSearchRecord",
    "ConsumedDecisionReliability",
    "DecisionDraws",
    "DecisionReliability",
    "DecisionReliabilityRefusal",
    "DrawSegment",
    "Functional",
    "RankingReport",
    "RankingRequest",
    "ReliabilityReport",
    "ReliabilityRequest",
    "StreamId",
    "CohortUtilityDraws",
    "CoverageDesign",
    "DerivedUncertainty",
    "IntervalRequest",
    "OffPolicyReturnDraws",
    "PointOnlyOutput",
    "ProducerCarrier",
    "RolloutUtilityDraws",
    "SequentialPolicyReliability",
    "assess",
    "consume_decision_reliability_artifact",
    "consume_derived_uncertainty",
    "consume_sequential_policy_reliability",
    "coverage_design",
    "derive_uncertainty",
    "publish",
    "rank",
    "reach_carrier",
    "sequential_policy_reliability",
]

_PURPOSES = ("source", "selection", "validation", "evaluation")
_SOURCES = ("posterior", "sampling_distribution", "known_law")
_COUPLINGS = ("shared_simulation", "declared_independent", "unknown")
_WITHIN = ("independent", "autocorrelated", "unknown")
_ROUTES = (
    "ranking_probability",
    "optimality_confidence_set",
    "utility_interval",
    "selection_corrected_interval",
)
_DEFAULT_ARTIFACT_ID = "decision_reliability"


PurposesName = Literal["source", "selection", "validation", "evaluation"]
SourcesName = Literal["posterior", "sampling_distribution", "known_law"]
CouplingsName = Literal["shared_simulation", "declared_independent", "unknown"]
WithinName = Literal["independent", "autocorrelated", "unknown"]
RoutesName = Literal[
    "ranking_probability",
    "optimality_confidence_set",
    "utility_interval",
    "selection_corrected_interval",
]


class DecisionReliabilityRefusal(StructuredRefusal):
    """A typed refusal of decision reliability.

    A :class:`~antecedent.errors.CausalUnsupportedError` with a registered ``reason_code``
    (``candidate_search_record_required``, ``validation_stream_not_independent``,
    ``uncertainty_components_not_combined``, ``joint_law_required``,
    ``sampling_dependence_unknown``, ``not_supported``, ...) and a
    ``decision_reliability.*`` ``detail``.
    """


def _execution_policy(value: Execution | None) -> Execution:
    if value is None:
        return Execution()
    if not isinstance(value, Execution):
        raise CausalTypeError("execution must be an Execution declaration")
    return value


def _refuse(payload: str | None) -> None:
    raise_refusal(payload, DecisionReliabilityRefusal)


def _check_choice(value: object, allowed: tuple[str, ...], what: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise CausalValueError(f"{what} must be one of {allowed}; got {value!r}")
    return value


def _dumps(value: object) -> str:
    return json.dumps(thaw(value), allow_nan=False, separators=(",", ":"))


# --------------------------------------------------------------------------- streams


@dataclass(frozen=True)
class StreamId:
    """Semantic coordinates of one random stream: seed, purpose, replicate and label.

    ``purpose`` is one of ``source``, ``selection``, ``validation`` and ``evaluation``; it is a
    coordinate of the stream's identity, so a selection stream and a validation stream never share
    noise.
    """

    run_seed: int
    purpose: str
    replicate: int = 0
    label: str = "draws"

    def __post_init__(self) -> None:
        _check_choice(self.purpose, _PURPOSES, "purpose")
        if not isinstance(self.label, str) or not self.label.strip():
            raise CausalTypeError("label must be a non-empty string")
        for name in ("run_seed", "replicate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CausalValueError(f"{name} must be a non-negative integer")

    def to_wire(self) -> dict[str, Any]:
        """The stream as a wire mapping."""
        return {
            "run_seed": self.run_seed,
            "purpose": self.purpose,
            "replicate": self.replicate,
            "label": self.label,
        }


@dataclass(frozen=True)
class DrawSegment:
    """Draws ``[start, start + length)`` of a stream."""

    stream: StreamId
    start: int = 0
    length: int | None = None


# --------------------------------------------------------------------------- functionals


@dataclass(frozen=True)
class Functional:
    """A functional of the utility distribution.

    Build one with :meth:`expected_utility`, :meth:`threshold_probability`, :meth:`quantile` or
    :meth:`cvar`.
    """

    _wire: Any = field(repr=False)
    kind: str = "expected_utility"

    @classmethod
    def expected_utility(cls) -> Functional:
        """The expected utility."""
        return cls("expected_utility", "expected_utility")

    @classmethod
    def threshold_probability(cls, threshold: float, side: str = "above") -> Functional:
        """``P(utility > threshold)`` (``side="above"``) or ``P(utility <= threshold)``."""
        side = _check_choice(side, ("above", "at_or_below"), "side")
        wire = {"threshold_probability": {"threshold": _real(threshold, "threshold"), "side": side}}
        return cls(wire, "threshold_probability")

    @classmethod
    def quantile(cls, p: float) -> Functional:
        """The ``p``-quantile, ``p`` in ``(0, 1)``."""
        level = _real(p, "p")
        if not 0.0 < level < 1.0:
            raise CausalValueError("p must lie in (0, 1)")
        return cls({"quantile": {"p": level}}, "quantile")

    @classmethod
    def cvar(cls, alpha: float, tail: str = "lower") -> Functional:
        """Conditional value at risk at tail mass ``alpha`` in ``(0, 1]``."""
        level = _real(alpha, "alpha")
        if not 0.0 < level <= 1.0:
            raise CausalValueError("alpha must lie in (0, 1]")
        tail = _check_choice(tail, ("lower", "upper"), "tail")
        return cls({"cvar": {"alpha": level, "tail": tail}}, "cvar")

    def to_wire(self) -> Any:
        """The functional as a wire value."""
        return self._wire


@dataclass(frozen=True)
class BatchPlan:
    """How many non-overlapping batches a dependent stream is cut into."""

    batches: int | None = None

    def to_wire(self) -> Any:
        """The plan as a wire value (``floor(sqrt(n))`` batches when ``batches`` is ``None``)."""
        if self.batches is None:
            return "square_root"
        if isinstance(self.batches, bool) or not isinstance(self.batches, int) or self.batches < 2:
            raise CausalValueError("batches must be an integer of at least 2")
        return {"fixed": self.batches}


# --------------------------------------------------------------------------- the carrier


@dataclass(frozen=True)
class CandidateSearchRecord:
    """The identity of an adaptive candidate search.

    ``generator`` names the algorithm and configuration, ``budget`` the most candidates it may
    evaluate, ``n_evaluated`` how many it did evaluate (retained or not) and ``selection_rule`` the
    rule that chose the reported decision (``maximize_expected_utility``,
    ``maximize_threshold_probability``, ``maximize_quantile``, ``maximize_cvar`` or any other
    label, declared as such).
    """

    generator: str
    budget: int
    n_evaluated: int
    selection_rule: str = "maximize_expected_utility"
    generator_stream: StreamId | None = None

    def to_wire(self) -> dict[str, Any]:
        """The record as a wire mapping."""
        known = {
            "maximize_expected_utility",
            "maximize_threshold_probability",
            "maximize_quantile",
            "maximize_cvar",
        }
        rule: Any = (
            self.selection_rule
            if self.selection_rule in known
            else {"declared": self.selection_rule}
        )
        return {
            "generator": self.generator,
            "budget": _count(
                self.budget, "budget", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"
            ),
            "n_evaluated": _count(
                self.n_evaluated,
                "n_evaluated",
                minimum=0,
                maximum=2**64 - 1,
                reason_code="invalid_argument",
            ),
            "selection_rule": rule,
            "generator_stream": None
            if self.generator_stream is None
            else self.generator_stream.to_wire(),
        }


def _segment_wire(stream: StreamId | DrawSegment, n: int) -> dict[str, Any]:
    if isinstance(stream, DrawSegment):
        length = n if stream.length is None else int(stream.length)
        return {"stream": stream.stream.to_wire(), "start": int(stream.start), "len": length}
    if isinstance(stream, StreamId):
        return {"stream": stream.to_wire(), "start": 0, "len": n}
    raise CausalTypeError("a stream must be a StreamId or a DrawSegment")


class DecisionDraws:
    """Per-draw utilities of a finite candidate set, with stream identities and declarations.

    Dependence is declared, never inferred: ``coupling`` and ``within_stream`` default to
    ``"unknown"``, which every assessment refuses. Build one with :meth:`from_arrays`.
    """

    def __init__(self, wire: Mapping[str, Any]) -> None:
        # Keep the immutable representation that the native consumer accepts.
        # Exporting a mapping always decodes an independent copy.
        self._encoded = _dumps(dict(wire))

    @classmethod
    def from_arrays(
        cls,
        utilities: Mapping[str, Any],
        *,
        stream: StreamId | DrawSegment | Mapping[str, StreamId | DrawSegment],
        utility_unit: str = "utility",
        producer: str = "python",
        source: str = "posterior",
        coupling: str = "unknown",
        within_stream: str = "unknown",
        weights: Any = None,
        repeated_evaluations: int = 0,
        origin: str = "enumerated",
        search_record: CandidateSearchRecord | None = None,
    ) -> DecisionDraws:
        """Build a carrier from ``{candidate id: 1-D array of per-draw utilities}``.

        ``stream`` is the one stream every candidate was evaluated on (a shared simulation) or a
        mapping from candidate id to that candidate's own stream (declared independent).
        """
        _check_choice(source, _SOURCES, "source")
        _check_choice(coupling, _COUPLINGS, "coupling")
        _check_choice(within_stream, _WITHIN, "within_stream")
        _check_choice(origin, ("enumerated", "adaptively_generated"), "origin")
        if not isinstance(utilities, Mapping) or not utilities:
            raise CausalTypeError("utilities must be a non-empty mapping of id -> array")
        candidates = []
        for candidate_id, values in utilities.items():
            array = np.asarray(values, dtype=np.float64)
            if array.ndim != 1:
                raise CausalValueError(f"utilities of {candidate_id!r} must be one-dimensional")
            if not np.all(np.isfinite(array)):
                raise CausalValueError(f"utilities of {candidate_id!r} must be finite")
            own = stream[candidate_id] if isinstance(stream, Mapping) else stream
            candidates.append(
                {
                    "id": str(candidate_id),
                    "utilities": array.tolist(),
                    "segment": _segment_wire(own, int(array.shape[0])),
                }
            )
        weight_list = None
        if weights is not None:
            warray = np.asarray(weights, dtype=np.float64)
            if warray.ndim != 1 or not np.all(np.isfinite(warray)):
                raise CausalValueError("weights must be a finite one-dimensional array")
            weight_list = warray.tolist()
        return cls(
            {
                "utility_unit": utility_unit,
                "producer": producer,
                "source": source,
                "coupling": coupling,
                "within_stream": within_stream,
                "weights": weight_list,
                "repeated_evaluations": _count(
                    repeated_evaluations,
                    "repeated_evaluations",
                    minimum=0,
                    maximum=2**64 - 1,
                    reason_code="invalid_argument",
                ),
                "origin": origin,
                "search_record": None if search_record is None else search_record.to_wire(),
                "candidates": candidates,
            }
        )

    def to_wire(self) -> dict[str, Any]:
        """The carrier as a wire mapping."""
        return json.loads(self._encoded)

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        """Candidate identities in the order supplied."""
        return self._ids

    @cached_property
    def _ids(self) -> tuple[str, ...]:
        return tuple(c["id"] for c in json.loads(self._encoded)["candidates"])

    def digests(self) -> tuple[str, str]:
        """``(draws digest, candidate-set digest)``; refuses an invalid or undeclared carrier."""
        digests, refusal = _native.decision_reliability_digests(self._encoded)
        _refuse(refusal)
        assert digests is not None
        return digests[0], digests[1]


def _draws_json(draws: DecisionDraws) -> str:
    if type(draws) is DecisionDraws:
        return draws._encoded
    return _dumps(draws.to_wire())


def _snapshot_draws(draws: DecisionDraws, encoded: str) -> DecisionDraws:
    # Plain carriers own only an immutable string and optional ID tuple.
    # A subclass may provide a custom to_wire, so retain what was compiled.
    if type(draws) is DecisionDraws:
        return copy(draws)
    return DecisionDraws(json.loads(encoded))


# --------------------------------------------------------------------------- requests


@dataclass(frozen=True)
class RankingRequest:
    """Which ranking statements to report: a baseline and top-``k`` sizes."""

    baseline: str | None = None
    top_k: Sequence[int] = ()
    batch_plan: BatchPlan = field(default_factory=BatchPlan)

    def to_wire(self) -> dict[str, Any]:
        """The request as a wire mapping."""
        return {
            "baseline": self.baseline,
            "top_k": [
                _count(k, "k", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument")
                for k in self.top_k
            ],
            "batch_plan": self.batch_plan.to_wire(),
        }


@dataclass(frozen=True)
class ReliabilityRequest:
    """What to assess.

    ``decision`` is ``None`` for the candidate maximizing ``functional`` on the supplied draws or
    the identity of a decision fixed independently of the draws. ``validation`` is ``None``,
    ``"provided"`` (re-evaluate on the ``validation`` carrier passed to :func:`assess`, with
    ``gap`` draws demanded between ranges of one shared stream) or ``"split"`` (select on the
    leading ``selection_fraction`` of the draws, validate on the rest after ``gap`` draws).
    ``reporting="combined"`` is refused.
    """

    functional: Functional = field(default_factory=Functional.expected_utility)
    decision: str | None = None
    batch_plan: BatchPlan = field(default_factory=BatchPlan)
    validation: str | None = None
    validation_kind: str = "independent_simulation_stream"
    selection_fraction: float = 0.5
    gap: int = 0
    ranking: RankingRequest | None = None
    reporting: str = "separate"

    def to_wire(self) -> dict[str, Any]:
        """The request as a wire mapping."""
        _check_choice(self.reporting, ("separate", "combined"), "reporting")
        if self.validation is None:
            validation: Any = "no_validation"
        elif self.validation == "provided":
            _check_choice(
                self.validation_kind,
                ("independent_simulation_stream", "split_of_selection_stream", "held_out_data"),
                "validation_kind",
            )
            validation = {
                "provided_stream": {
                    "kind": self.validation_kind,
                    "gap": _count(
                        self.gap,
                        "gap",
                        minimum=0,
                        maximum=2**64 - 1,
                        reason_code="invalid_argument",
                    ),
                }
            }
        elif self.validation == "split":
            validation = {
                "split_selection_draws": {
                    "selection_fraction": _real(self.selection_fraction, "selection_fraction"),
                    "gap": _count(
                        self.gap,
                        "gap",
                        minimum=0,
                        maximum=2**64 - 1,
                        reason_code="invalid_argument",
                    ),
                }
            }
        else:
            raise CausalValueError("validation must be None, 'provided' or 'split'")
        decision: Any = (
            "selected_by_rule" if self.decision is None else {"pre_specified": self.decision}
        )
        return {
            "functional": self.functional.to_wire(),
            "decision": decision,
            "batch_plan": self.batch_plan.to_wire(),
            "validation": validation,
            "ranking": None if self.ranking is None else self.ranking.to_wire(),
            "reporting": self.reporting,
        }


# --------------------------------------------------------------------------- results


class ReliabilityReport(ScientificResult):
    """The report: three uncertainty components as separate attributes.

    The attributes are plain decoded mappings; :attr:`raw` is the full wire report.
    """

    def __init__(self, wire: Mapping[str, Any]) -> None:
        self.raw: Mapping[str, Any] = freeze(wire)

    @property
    def decided_id(self) -> str:
        """The reported decision."""
        return str(self.raw["decided_id"])

    @property
    def source_uncertainty(self) -> SourceUncertainty | str:
        """Component one: spread under the supplied law (``"known_law"`` when declared known)."""
        value = self.raw["source_uncertainty"]
        return SourceUncertainty.from_wire(value) if isinstance(value, Mapping) else value

    @property
    def monte_carlo_error(self) -> MonteCarloErrorReport:
        """Component two: numerical error of the reported values."""
        return MonteCarloErrorReport.from_wire(self.raw["monte_carlo_error"])

    @property
    def selection_uncertainty(self) -> SelectionUncertainty | str:
        """Component three: selection-induced uncertainty (``"not_selected"`` or a mapping)."""
        value = self.raw["selection_uncertainty"]
        return SelectionUncertainty.from_wire(value) if isinstance(value, Mapping) else value

    @property
    def ranking(self) -> RankingReport | None:
        """Ranking statements, when requested."""
        value = self.raw.get("ranking")
        return None if value is None else RankingReport(value)

    @property
    def dependence(self) -> DependenceStatement:
        """The dependence the claim rests on."""
        return DependenceStatement.from_wire(self.raw["dependence"])

    @property
    def coordinate(self) -> CalibrationCoordinate:
        """The calibration coordinate the report sits at."""
        return CalibrationCoordinate.from_wire(self.raw["coordinate"])

    @property
    def label(self) -> dict[str, Any]:
        """Standing of every number: a point diagnostic, uncalibrated."""
        return dict(self.raw["label"])

    def __repr__(self) -> str:
        return f"ReliabilityReport(decided_id={self.decided_id!r}, label={self.label})"


class RankingReport(ScientificResult):
    """Ranking statements over a finite candidate set (uncalibrated diagnostics)."""

    def __init__(self, wire: Mapping[str, Any]) -> None:
        self.raw: Mapping[str, Any] = freeze(wire)

    @property
    def label(self) -> dict[str, Any]:
        """Paradigm, coupling, scope and calibration standing."""
        return dict(self.raw["label"])

    @property
    def best_by_expected_utility(self) -> str:
        """The candidate with the largest estimated expected utility."""
        return str(self.raw["best_by_expected_utility"])

    @property
    def statements(self) -> Mapping[str, CandidateRankStatement]:
        """Per-candidate statements, keyed by candidate id."""
        return freeze(
            {s["id"]: CandidateRankStatement.from_wire(s) for s in self.raw["statements"]}
        )

    def probability_best(self, candidate: str) -> float:
        """Monte Carlo probability that ``candidate`` is best (ties shared)."""
        return float(self.statements[candidate]["probability_best"]["value"])


class DecisionReliability(ScientificResult):
    """An assessed decision with the draws it was computed from."""

    def __init__(
        self,
        report: ReliabilityReport,
        inspection: Mapping[str, Any],
        artifact: bytes,
        draws: DecisionDraws,
        request: ReliabilityRequest,
        validation: DecisionDraws | None,
    ) -> None:
        #: The three-component report.
        artifact = container_bytes(artifact)
        self.report = report
        #: Plain-data summary of the assessment.
        self.inspection: Mapping[str, Any] = freeze(inspection)
        self._artifact = artifact
        self._draws = draws
        self._request = request
        self._validation = validation

    @artifact_export
    def export(self) -> ExportedArtifact[ConsumedDecisionReliability]:
        """The ``decision_reliability_v1`` artifact bytes."""
        return artifact_from_receipt(self, self._artifact)

    def digests(self) -> tuple[str, str]:
        """``(draws digest, candidate-set digest)`` of the selection draws."""
        return self._draws.digests()

    @outcome_operation
    def publish(self, route: str) -> dict[str, Any]:
        """Publish a ranking probability, confidence set or interval with its calibration slot.

        The route is always published; the returned slot has ``status`` ``calibrated`` only where
        a current coverage record measured the route at this report's coordinate (at the default
        level 0.95), and otherwise names why not.
        """
        return require_success(publish(route, self.report.coordinate))

    @outcome_operation
    def derive_uncertainty(
        self,
        interval: IntervalRequest | None = None,
        *,
        execution: Execution | None = None,
    ) -> DerivedUncertainty:
        """Derive the three components for this decision (derived, not_measured)."""
        return require_success(
            derive_uncertainty(
                self._draws,
                self._request,
                interval,
                validation=self._validation,
                execution=execution,
            )
        )

    @outcome_operation
    def combined_uncertainty(self) -> float:
        """One combined uncertainty number.

        Raises:
            DecisionReliabilityRefusal: always ``uncertainty_components_not_combined``.
        """
        request = ReliabilityRequest(
            functional=self._request.functional,
            decision=self._request.decision,
            batch_plan=self._request.batch_plan,
            reporting="combined",
        )
        require_success(assess(self._draws, request, validation=None))
        raise AssertionError("a combined request is always refused")  # pragma: no cover


@dataclass(repr=False, frozen=True)
class ConsumedDecisionReliability(ScientificResult):
    """A consumed ``decision_reliability_v1`` artifact: the report recomputed from its draws."""

    report: ReliabilityReport
    inspection: dict[str, Any]


# --------------------------------------------------------------------------- operations


@outcome_operation
def assess(
    draws: DecisionDraws,
    request: ReliabilityRequest | None = None,
    *,
    validation: DecisionDraws | None = None,
    execution: Execution | None = None,
    artifact_id: str = _DEFAULT_ARTIFACT_ID,
) -> DecisionReliability:
    """Assess the reliability of a decision from its draws.

    Raises:
        DecisionReliabilityRefusal: undeclared or contradicted dependence
            (``sampling_dependence_unknown``, ``joint_law_required``), adaptively generated
            candidates without a search record (``candidate_search_record_required``),
            validation draws that are not independent of the selection draws
            (``validation_stream_not_independent``), a combined request
            (``uncertainty_components_not_combined``) or a malformed carrier or request.
    """
    policy = _execution_policy(execution)
    if not isinstance(draws, DecisionDraws):
        raise CausalTypeError("draws must be a DecisionDraws")
    request = request or ReliabilityRequest()
    result, refusal = policy._call(
        _native.decision_reliability_assess,
        _draws_json(draws),
        None if validation is None else _draws_json(validation),
        _dumps(request.to_wire()),
        artifact_id,
        policy.seed,
        policy.cancel,
    )
    _refuse(refusal)
    assert result is not None
    artifact, report_json, inspection_json = result
    return DecisionReliability(
        ReliabilityReport(json.loads(report_json)),
        json.loads(inspection_json),
        bytes(artifact),
        draws,
        request,
        validation,
    )


@outcome_operation
def rank(
    draws: DecisionDraws,
    request: RankingRequest | None = None,
    *,
    execution: Execution | None = None,
) -> RankingReport:
    """Rank a finite candidate set: best, top-``k`` and better-than-baseline probabilities.

    Raises:
        DecisionReliabilityRefusal: as :func:`assess` for the carrier and its dependence.
    """
    policy = _execution_policy(execution)
    request = request or RankingRequest()
    report, refusal = policy._call(
        _native.decision_reliability_rank,
        _draws_json(draws),
        _dumps(request.to_wire()),
        policy.seed,
        policy.cancel,
    )
    _refuse(refusal)
    assert report is not None
    return RankingReport(json.loads(report))


@outcome_operation
def publish(route: str, coordinate: Mapping[str, Any]) -> dict[str, Any]:
    """Publish a ranking or optimality route at a calibration coordinate, with its slot.

    The route is always published. The returned calibration slot is ``calibrated`` only where a
    current coverage record measured it at its coordinate (candidate-set size, Monte Carlo
    budget, selection rule, coupling, serial dependence), and otherwise names why not.
    """
    _check_choice(route, _ROUTES, "route")
    payload, refusal = _native.decision_reliability_publish(route, _dumps(dict(coordinate)))
    _refuse(refusal)
    assert payload is not None
    return dict(json.loads(payload))


@outcome_operation
@artifact_consumer(
    proof="decision_reliability.consume_decision_reliability_artifact: independent semantic consumer checks declarations, identities and stored result; recomputes the scientific result",
    replayable=True,
    identity=(
        "draws_digest",
        "candidate_set_digest",
        "selection_stream",
        "validation_stream",
        "utility_unit",
        "decided_id",
    ),
)
def consume_decision_reliability_artifact(
    artifact: bytes,
    *,
    draws_digest: str | None = None,
    candidate_set_digest: str | None = None,
    selection_stream: StreamId | None = None,
    validation_stream: StreamId | None = None,
    utility_unit: str | None = None,
    decided_id: str | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> ConsumedDecisionReliability:
    """Independently consume ``decision_reliability_v1`` bytes by recomputation.

    The report is recomputed from the carried draws and compared bit for bit; every retained
    expectation that is given must equal the artifact's.

    Raises:
        DecisionReliabilityRefusal: a damaged container, an edited draw, stream, declaration or
            claimed value, or a retained expectation that differs.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.decision_reliability.consume_decision_reliability_artifact",
        "antecedent.decision_reliability.consume_decision_reliability_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=draws_digest is not None or candidate_set_digest is not None,
    )
    policy = _execution_policy(execution)
    artifact = container_bytes(artifact)
    expected = {
        "draws_digest": draws_digest,
        "candidate_set_digest": candidate_set_digest,
        "selection_stream": None if selection_stream is None else selection_stream.to_wire(),
        "validation_stream": None if validation_stream is None else validation_stream.to_wire(),
        "utility_unit": utility_unit,
        "decided_id": decided_id,
    }
    result, refusal = policy._call(
        _native.decision_reliability_consume,
        bytes(artifact),
        _dumps(expected),
        policy.seed,
        policy.cancel,
    )
    _refuse(refusal)
    assert result is not None
    return ConsumedDecisionReliability(
        ReliabilityReport(json.loads(result[0])), json.loads(result[1])
    )


# --------------------------------------------------------------------------- derived uncertainty


@dataclass(frozen=True)
class IntervalRequest:
    """What to derive: a nominal two-sided ``level`` in ``[0.5, 0.9999]`` and the multiplicity.

    ``multiplicity`` is ``"marginal"`` (each numerical interval at the level on its own) or
    ``"simultaneous"`` (Bonferroni over every reported numerical interval). The selection
    component is always simultaneous over the candidate set.
    """

    level: float = METHOD["decision_reliability"]["level"]
    multiplicity: str = "marginal"

    def to_wire(self) -> dict[str, Any]:
        """The request as a wire mapping."""
        _check_choice(self.multiplicity, ("marginal", "simultaneous"), "multiplicity")
        return {"level": _real(self.level, "level"), "multiplicity": self.multiplicity}


class DerivedUncertainty(ScientificResult):
    """Three separate derived uncertainty components, labelled derived and not_measured.

    The components are never summed. ``standing`` is always ``"derived_not_measured"``.
    """

    def __init__(self, wire: Mapping[str, Any]) -> None:
        self.raw: Mapping[str, Any] = freeze(wire)

    @property
    def decided_id(self) -> str:
        """The decided candidate."""
        return str(self.raw["decided_id"])

    @property
    def standing(self) -> str:
        """Always ``"derived_not_measured"``."""
        return str(self.raw["standing"])

    @property
    def source(self) -> Any:
        """Component one: the spread under the supplied law (``"known_law"`` when declared)."""
        return self.raw["source"]

    @property
    def numerical(self) -> Mapping[str, Any]:
        """Component two: Monte Carlo intervals at the reported effective sample size."""
        return self.raw["numerical"]

    @property
    def selection(self) -> Mapping[str, Any]:
        """Component three: confidence set for the best candidate and corrected interval."""
        return self.raw["selection"]

    @property
    def confidence_set(self) -> Mapping[str, Any]:
        """The confidence set for the best retained candidate."""
        return self.raw["selection"]["confidence_set"]

    @property
    def corrected_interval(self) -> Mapping[str, Any] | None:
        """The selection-corrected interval; ``None`` for a decision fixed ahead of the draws."""
        return self.raw["selection"].get("corrected")

    @property
    def coordinate(self) -> CalibrationCoordinate:
        """The coordinate a coverage record would have to measure."""
        return CalibrationCoordinate.from_wire(self.raw["coordinate"])

    @property
    def assumptions(self) -> tuple[str, ...]:
        """Assumptions the derivation rests on."""
        return tuple(self.raw["assumptions"])

    @outcome_operation
    def publish(self, route: str) -> dict[str, Any]:
        """Publish a route from this derivation with its calibration slot.

        The slot is ``calibrated`` only where a current coverage record measured the route at
        :attr:`coordinate` and at the derivation's level (ranking probabilities and utilities
        only for marginal intervals), and otherwise names why not.
        """
        _check_choice(route, _ROUTES, "route")
        payload, refusal = _native.decision_reliability_publish_derived(route, _dumps(self.raw))
        _refuse(refusal)
        assert payload is not None
        return dict(json.loads(payload))

    @outcome_operation
    def verify(self, artifact: bytes, *, execution: Execution | None = None) -> None:
        """Re-derive this derivation from an artifact's carried draws and compare.

        Raises:
            DecisionReliabilityRefusal: a damaged artifact or a derivation that does not
                recompute.
        """
        policy = _execution_policy(execution)
        artifact = container_bytes(artifact)
        _refuse(
            policy._call(
                _native.decision_reliability_verify_derived,
                bytes(artifact),
                _dumps(self.raw),
                None,
                policy.seed,
                policy.cancel,
            )
        )

    def __repr__(self) -> str:
        return f"DerivedUncertainty(decided_id={self.decided_id!r}, standing={self.standing!r})"


def _interval_wire(interval: IntervalRequest | None) -> str:
    return _dumps((interval or IntervalRequest()).to_wire())


@outcome_operation
def derive_uncertainty(
    draws: DecisionDraws,
    request: ReliabilityRequest | None = None,
    interval: IntervalRequest | None = None,
    *,
    validation: DecisionDraws | None = None,
    execution: Execution | None = None,
) -> DerivedUncertainty:
    """Derive the three uncertainty components (source, Monte Carlo, selection) from draws.

    The result is a construction; publishing it returns the calibration slot, which is
    ``calibrated`` only inside a measured record.

    Raises:
        DecisionReliabilityRefusal: anything :func:`assess` refuses, a level outside
            ``[0.5, 0.9999]``, or an effective sample size below the normal-approximation floor.
    """
    policy = _execution_policy(execution)
    if not isinstance(draws, DecisionDraws):
        raise CausalTypeError("draws must be a DecisionDraws")
    text, refusal = policy._call(
        _native.decision_reliability_derive,
        _draws_json(draws),
        None if validation is None else _draws_json(validation),
        _dumps((request or ReliabilityRequest()).to_wire()),
        _interval_wire(interval),
        policy.seed,
        policy.cancel,
    )
    _refuse(refusal)
    assert text is not None
    return DerivedUncertainty(json.loads(text))


@outcome_operation
def consume_derived_uncertainty(
    artifact: bytes,
    interval: IntervalRequest | None = None,
    *,
    draws_digest: str | None = None,
    candidate_set_digest: str | None = None,
    selection_stream: StreamId | None = None,
    validation_stream: StreamId | None = None,
    utility_unit: str | None = None,
    decided_id: str | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> DerivedUncertainty:
    """Consume ``decision_reliability_v1`` bytes and re-derive the components from its draws.

    Raises:
        DecisionReliabilityRefusal: as :func:`consume_decision_reliability_artifact`, or a
            derivation refusal.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.decision_reliability.consume_derived_uncertainty",
        "antecedent.decision_reliability.consume_derived_uncertainty(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=draws_digest is not None or candidate_set_digest is not None,
    )
    policy = _execution_policy(execution)
    artifact = container_bytes(artifact)
    expected = {
        "draws_digest": draws_digest,
        "candidate_set_digest": candidate_set_digest,
        "selection_stream": None if selection_stream is None else selection_stream.to_wire(),
        "validation_stream": None if validation_stream is None else validation_stream.to_wire(),
        "utility_unit": utility_unit,
        "decided_id": decided_id,
    }
    text, refusal = policy._call(
        _native.decision_reliability_consume_derived,
        bytes(artifact),
        _dumps(expected),
        _interval_wire(interval),
        policy.seed,
        policy.cancel,
    )
    _refuse(refusal)
    assert text is not None
    return DerivedUncertainty(json.loads(text))


# --------------------------------------------------------------------------- producer connection


@dataclass(frozen=True)
class CohortUtilityDraws:
    """Per-draw cohort utilities kept from one declared joint law.

    ``joint_law`` is ``"one_shared_law"`` (draw ``i`` of every action is one draw of the same
    law), ``"separate_marginals"`` (refused ``joint_law_required``) or ``"undeclared"`` (refused).
    ``reported_means`` optionally checks each action's mean against the point value the cohort
    route reported, within ``max_standard_errors``.
    """

    source_identity: str
    actions: Mapping[str, Any]
    run_seed: int = 0
    purpose: str = "selection"
    replicate: int = 0
    label: str = "posterior"
    utility_unit: str = "utility"
    source: str = "posterior"
    joint_law: str = "undeclared"
    within_stream: str = "independent"
    reported_means: Mapping[str, float] = field(default_factory=dict)
    max_standard_errors: float = 4.0

    def to_wire(self) -> dict[str, Any]:
        """The output as a tagged wire mapping."""
        _check_choice(self.purpose, _PURPOSES, "purpose")
        _check_choice(self.source, _SOURCES, "source")
        _check_choice(
            self.joint_law, ("one_shared_law", "separate_marginals", "undeclared"), "joint_law"
        )
        _check_choice(self.within_stream, _WITHIN, "within_stream")
        return {
            "cohort": {
                "source_identity": self.source_identity,
                "utility_unit": self.utility_unit,
                "run_seed": self.run_seed,
                "purpose": self.purpose,
                "replicate": self.replicate,
                "label": self.label,
                "source": self.source,
                "joint_law": self.joint_law,
                "within_stream": self.within_stream,
                "actions": _columns(self.actions),
                "reported_means": _reported(self.reported_means),
                "max_standard_errors": _real(self.max_standard_errors, "max_standard_errors"),
            }
        }


@dataclass(frozen=True)
class RolloutUtilityDraws:
    """Per-rollout utilities of policies rolled out on one model and seed.

    ``noise`` is ``"structural_exogenous"`` or ``"implementation_keyed"``; the latter shares
    noise for variance reduction only, so ranking is refused ``joint_law_required``.
    """

    model_identity: str
    stream_scheme: str
    policies: Mapping[str, Any]
    seed: int = 0
    purpose: str = "selection"
    replicate: int = 0
    utility_unit: str = "utility"
    noise: str = "implementation_keyed"
    reported_means: Mapping[str, float] = field(default_factory=dict)
    max_standard_errors: float = 4.0

    def to_wire(self) -> dict[str, Any]:
        """The output as a tagged wire mapping."""
        _check_choice(self.purpose, _PURPOSES, "purpose")
        _check_choice(self.noise, ("structural_exogenous", "implementation_keyed"), "noise")
        return {
            "rollout": {
                "model_identity": self.model_identity,
                "stream_scheme": self.stream_scheme,
                "seed": self.seed,
                "utility_unit": self.utility_unit,
                "purpose": self.purpose,
                "replicate": self.replicate,
                "noise": self.noise,
                "policies": _columns(self.policies),
                "reported_means": _reported(self.reported_means),
                "max_standard_errors": _real(self.max_standard_errors, "max_standard_errors"),
            }
        }


@dataclass(frozen=True)
class OffPolicyReturnDraws:
    """Per-trajectory importance-weighted returns of target policies on one logged data set.

    Only the expected utility of the contributions is a quantity of any policy; other functionals
    and ranking are refused.
    """

    model_identity: str
    log_identity: str
    policies: Mapping[str, Any]
    run_seed: int = 0
    purpose: str = "selection"
    replicate: int = 0
    utility_unit: str = "utility"
    reported_means: Mapping[str, float] = field(default_factory=dict)
    max_standard_errors: float = 4.0

    def to_wire(self) -> dict[str, Any]:
        """The output as a tagged wire mapping."""
        _check_choice(self.purpose, _PURPOSES, "purpose")
        return {
            "off_policy": {
                "model_identity": self.model_identity,
                "log_identity": self.log_identity,
                "run_seed": self.run_seed,
                "utility_unit": self.utility_unit,
                "purpose": self.purpose,
                "replicate": self.replicate,
                "policies": _columns(self.policies),
                "reported_means": _reported(self.reported_means),
                "max_standard_errors": _real(self.max_standard_errors, "max_standard_errors"),
            }
        }


@dataclass(frozen=True)
class PointOnlyOutput:
    """A producer output that holds only a point value: refused with a typed reason.

    ``producer`` is ``"cohort_mean_decision"``, ``"sequential_rollout"`` or
    ``"sequential_off_policy"``.
    """

    producer: str
    identity: str

    def to_wire(self) -> dict[str, Any]:
        """The output as a tagged wire mapping."""
        _check_choice(
            self.producer,
            ("cohort_mean_decision", "sequential_rollout", "sequential_off_policy"),
            "producer",
        )
        return {"point_only": {"producer": self.producer, "identity": self.identity}}


ProducerOutputs = CohortUtilityDraws | RolloutUtilityDraws | OffPolicyReturnDraws | PointOnlyOutput


def _reported(values: Mapping[str, float]) -> list[list[Any]]:
    return [[str(k), _real(v, "reported mean")] for k, v in values.items()]


def _columns(columns: Mapping[str, Any]) -> list[list[Any]]:
    if not isinstance(columns, Mapping) or not columns:
        raise CausalTypeError("utilities must be a non-empty mapping of id -> array")
    result = []
    for key, values in columns.items():
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            raise CausalValueError(f"utilities of {key!r} must be a finite one-dimensional array")
        result.append([str(key), array.tolist()])
    return result


class ProducerCarrier(ScientificResult):
    """The carrier a producer's per-draw utilities reach, with what the producer lets it claim.

    ``joint_law`` is ``{"standing": "one_shared_law"}`` or ``{"standing": "marginal_only",
    "reason": ...}``; a marginal-only carrier allows functional estimates and selection assessment
    and refuses ranking (``joint_law_required``).
    """

    def __init__(self, output: ProducerOutputs, wire: Mapping[str, Any]) -> None:
        self._output = output
        self.raw: Mapping[str, Any] = freeze(wire)

    @property
    def producer(self) -> str:
        """The producing route (``cohort_decision``, ``sequential_rollout``...)."""
        return str(self.raw["producer"])

    @property
    def joint_law(self) -> dict[str, Any]:
        """What the producer allows the carrier to claim."""
        return dict(self.raw["joint_law"])

    @property
    def draws(self) -> DecisionDraws:
        """The carrier's draws, with stream identity from the producer's semantic coordinates."""
        return DecisionDraws(thaw(self.raw["draws"]))

    @outcome_operation
    def assess(
        self,
        request: ReliabilityRequest | None = None,
        *,
        validation: DecisionDraws | None = None,
        execution: Execution | None = None,
        artifact_id: str = _DEFAULT_ARTIFACT_ID,
    ) -> DecisionReliability:
        """Assess the carrier's decision, honouring what the producer allows it to claim."""
        policy = _execution_policy(execution)
        request = request or ReliabilityRequest()
        result, refusal = policy._call(
            _native.decision_reliability_assess_producer,
            _dumps(self._output.to_wire()),
            None if validation is None else _draws_json(validation),
            _dumps(request.to_wire()),
            artifact_id,
            policy.seed,
            policy.cancel,
        )
        _refuse(refusal)
        assert result is not None
        artifact, report_json, inspection_json = result
        return DecisionReliability(
            ReliabilityReport(json.loads(report_json)),
            json.loads(inspection_json),
            bytes(artifact),
            self.draws,
            request,
            validation,
        )

    @outcome_operation
    def rank(
        self,
        request: RankingRequest | None = None,
        *,
        execution: Execution | None = None,
    ) -> RankingReport:
        """Rank the carrier's candidates.

        Ranking is refused ``joint_law_required`` when ``joint_law`` standing is ``marginal_only``.
        """
        policy = _execution_policy(execution)
        request = request or RankingRequest()
        report, refusal = policy._call(
            _native.decision_reliability_rank_producer,
            _dumps(self._output.to_wire()),
            _dumps(request.to_wire()),
            policy.seed,
            policy.cancel,
        )
        _refuse(refusal)
        assert report is not None
        return RankingReport(json.loads(report))

    @outcome_operation
    def derive_uncertainty(
        self,
        request: ReliabilityRequest | None = None,
        interval: IntervalRequest | None = None,
        *,
        validation: DecisionDraws | None = None,
        execution: Execution | None = None,
    ) -> DerivedUncertainty:
        """Derive the three components for the carrier's decision (derived, not_measured)."""
        policy = _execution_policy(execution)
        text, refusal = policy._call(
            _native.decision_reliability_derive_producer,
            _dumps(self._output.to_wire()),
            None if validation is None else _draws_json(validation),
            _dumps((request or ReliabilityRequest()).to_wire()),
            _interval_wire(interval),
            policy.seed,
            policy.cancel,
        )
        _refuse(refusal)
        assert text is not None
        return DerivedUncertainty(json.loads(text))

    def __repr__(self) -> str:
        return f"ProducerCarrier(producer={self.producer!r}, joint_law={self.joint_law})"


_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


@dataclass(frozen=True, slots=True)
class PreparedReliability(Generic[_Result]):
    """A retained reliability program. Execution rechecks the producer's standing."""

    _plan: Any
    _policy: Execution
    _render: Callable[[Any], _Result]

    def run(self, *, execution: Execution | None = None) -> Outcome[_Result]:
        """Run the kernel and return the same typed outcome as the supplied operation."""
        policy = self._policy if execution is None else _execution_policy(execution)
        return capture_outcome(self._execute, policy)

    def _execute(self, policy: Execution) -> _Result:
        value, refusal = policy._call(self._plan.run, policy.seed, policy.cancel)
        _refuse(refusal)
        return self._render(value)


def _utility_vector(values: Any, label: str) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise CausalValueError(f"{label} must be a finite one-dimensional array")
    return cast(list[float], array.tolist())


def _sampled_request(
    values: Any,
    *,
    dependence: str,
    weights: Any | None,
    functional: Functional | None,
    batch_plan: BatchPlan | None,
) -> str:
    if functional is not None and not isinstance(functional, Functional):
        raise CausalTypeError("functional must be a Functional")
    if batch_plan is not None and not isinstance(batch_plan, BatchPlan):
        raise CausalTypeError("batch_plan must be a BatchPlan")
    return _dumps(
        {
            "operation": "sampled",
            "values": _utility_vector(values, "values"),
            "weights": None if weights is None else _utility_vector(weights, "weights"),
            "dependence": _check_choice(dependence, _WITHIN, "dependence"),
            "functional": (functional or Functional.expected_utility()).to_wire(),
            "plan": (batch_plan or BatchPlan()).to_wire(),
        }
    )


def _selection_request(
    estimates: Sequence[McEstimate],
    *,
    n_considered: int,
    noise_dependence: str,
    in_sample_value: float,
) -> str:
    estimates = tuple(estimates)
    if not all(isinstance(item, McEstimate) for item in estimates):
        raise CausalTypeError("estimates must contain McEstimate records")
    return _dumps(
        {
            "operation": "selection",
            "estimates": estimates,
            "n_considered": _count(
                n_considered,
                "n_considered",
                minimum=0,
                maximum=2**64 - 1,
                reason_code="invalid_argument",
            ),
            "noise_dependence": _check_choice(
                noise_dependence,
                ("independent_streams", "sample_covariances_non_negative", "unassessed"),
                "noise_dependence",
            ),
            "in_sample_value": _real(in_sample_value, "in_sample_value"),
        }
    )


def _calculation(request: str, execution: Execution | None) -> Any:
    policy = _execution_policy(execution)
    text, refusal = policy._call(
        _native.decision_reliability_calculation, request, policy.seed, policy.cancel
    )
    _refuse(refusal)
    assert text is not None
    return json.loads(text)


@outcome_operation
def sampled_decision_estimate(
    values: Any,
    *,
    dependence: str,
    weights: Any | None = None,
    functional: Functional | None = None,
    batch_plan: BatchPlan | None = None,
    execution: Execution | None = None,
) -> FunctionalEstimate:
    """Estimate a functional and its Monte Carlo error from one utility stream.

    Declare dependence as ``independent`` or ``autocorrelated``. An ``unknown``
    declaration refuses estimation. The default functional is expected utility.
    """
    request = _sampled_request(
        values, dependence=dependence, weights=weights, functional=functional, batch_plan=batch_plan
    )
    return cast(FunctionalEstimate, FunctionalEstimate.from_wire(_calculation(request, execution)))


@outcome_operation
def selection_aware_winners_curse(
    estimates: Sequence[McEstimate],
    *,
    n_considered: int,
    noise_dependence: str,
    in_sample_value: float,
    execution: Execution | None = None,
) -> WinnersCurseBound:
    """Bound selection optimism using candidate estimates and the full search size.

    Supply the ``estimate`` records from sampled utility calculations. Declare
    ``independent_streams``, ``sample_covariances_non_negative`` or ``unassessed``
    for the noise dependence across candidates. The bound is a diagnostic.
    """
    request = _selection_request(
        estimates,
        n_considered=n_considered,
        noise_dependence=noise_dependence,
        in_sample_value=in_sample_value,
    )
    return cast(WinnersCurseBound, WinnersCurseBound.from_wire(_calculation(request, execution)))


def prepare(
    operation: Callable[_Args, Outcome[_Result]], /, *args: _Args.args, **kwargs: _Args.kwargs
) -> PreparedReliability[_Result]:
    """Prepare assessment, ranking, uncertainty, sampling, selection or policy evaluation.

    Pass a bound method for producer evidence, for example
    ``prepare(carrier.rank, request)``. Preparing directly from draws uses
    ``prepare(rank, draws, request)``. A run returns a fresh Outcome.
    """
    if operation is sampled_decision_estimate or operation is selection_aware_winners_curse:
        bound = signature(operation).bind(*args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        policy = _execution_policy(options.pop("execution"))
        if operation is sampled_decision_estimate:
            request_text = _sampled_request(**options)
            record = FunctionalEstimate.from_wire
        else:
            request_text = _selection_request(**options)
            record = WinnersCurseBound.from_wire
        plan, refusal = policy._call(
            _native.decision_reliability_calculation,
            request_text,
            policy.seed,
            policy.cancel,
            prepare_only=True,
        )
        _refuse(refusal)
        return PreparedReliability(plan, policy, lambda text: record(json.loads(text)))
    if operation is sequential_policy_reliability:
        build: Callable[..., Any] = _sequential_policy_reliability
        return cast(PreparedReliability[_Result], build(True, *args, **kwargs))
    carrier = getattr(operation, "__self__", None)
    function = getattr(operation, "__func__", operation)
    producer = isinstance(carrier, ProducerCarrier)
    choices = (
        (ProducerCarrier.assess, ProducerCarrier.rank, ProducerCarrier.derive_uncertainty)
        if producer
        else (assess, rank, derive_uncertainty)
    )
    if not any(function is valid for valid in choices):
        raise CausalTypeError("prepare requires a reliability operation or a bound producer method")
    bound = signature(operation).bind(*args, **kwargs)
    bound.apply_defaults()
    options = bound.arguments
    policy = _execution_policy(options["execution"])
    if isinstance(carrier, ProducerCarrier):
        source = _dumps(carrier._output.to_wire())
    else:
        draws = options["draws"]
        if not isinstance(draws, DecisionDraws):
            raise CausalTypeError("draws must be a DecisionDraws")
        source = _draws_json(draws)
    native: Callable[..., Any]
    render: Callable[[Any], Any]
    params: list[Any] = [source]
    if function is choices[1]:
        native = (
            _native.decision_reliability_rank_producer
            if producer
            else _native.decision_reliability_rank
        )
        params.append(_dumps((options["request"] or RankingRequest()).to_wire()))

        def render_rank(text: str) -> RankingReport:
            return RankingReport(json.loads(text))

        render = render_rank
    else:
        validation = options["validation"]
        request = deepcopy(options["request"] or ReliabilityRequest())
        params.extend(
            [
                None if validation is None else _draws_json(validation),
                _dumps(request.to_wire()),
            ]
        )
        if function is choices[0]:
            native = (
                _native.decision_reliability_assess_producer
                if producer
                else _native.decision_reliability_assess
            )
            params.append(options["artifact_id"])
            retained = (
                carrier.draws
                if isinstance(carrier, ProducerCarrier)
                else _snapshot_draws(options["draws"], source)
            )
            held_out = None if validation is None else _snapshot_draws(validation, params[1])

            def render_assessment(parts: tuple[bytes, str, str]) -> DecisionReliability:
                artifact, report, inspection = parts
                return DecisionReliability(
                    ReliabilityReport(json.loads(report)),
                    json.loads(inspection),
                    bytes(artifact),
                    retained,
                    request,
                    held_out,
                )

            render = render_assessment
        else:
            native = (
                _native.decision_reliability_derive_producer
                if producer
                else _native.decision_reliability_derive
            )
            params.append(_interval_wire(options["interval"]))

            def render_derivation(text: str) -> DerivedUncertainty:
                return DerivedUncertainty(json.loads(text))

            render = render_derivation
    plan, refusal = policy._call(
        cast(Callable[..., Any], native), *params, policy.seed, policy.cancel, prepare_only=True
    )
    _refuse(refusal)
    return PreparedReliability(plan, policy, cast(Callable[[Any], _Result], render))


def reach_carrier(output: ProducerOutputs) -> ProducerCarrier:
    """Take a cohort-decision or sequential-evaluation output to the reliability carrier.

    Raises:
        DecisionReliabilityRefusal: a point-only output (``joint_law_required`` for a cohort mean,
            ``diagnostic_not_available`` for a rollout or off-policy mean), cohort utilities
            without a declared shared law, or a reported value the draws disagree with
            (``decision_reliability.producer_mean_disagrees``).
    """
    if not isinstance(
        output, (CohortUtilityDraws, RolloutUtilityDraws, OffPolicyReturnDraws, PointOnlyOutput)
    ):
        raise CausalTypeError("output must be a producer output of this module")
    text, refusal = _native.decision_reliability_reach_carrier(_dumps(output.to_wire()))
    _refuse(refusal)
    assert text is not None
    return ProducerCarrier(output, json.loads(text))


# --------------------------------------------------------------------------- coverage design


class CoverageDesign(ScientificResult):
    """The coverage-measurement design of every derived interval and set, as inspectable data.

    Nothing here measures anything: each cell names the claim, the coordinate grid, the truth the
    replicates are scored against, the nominal levels and the boundary probes.
    """

    def __init__(self, cells: Sequence[Mapping[str, Any]]) -> None:
        self.cells: tuple[Mapping[str, Any], ...] = tuple(freeze(dict(c)) for c in cells)

    @property
    def routes(self) -> tuple[str, ...]:
        """The route each cell measures."""
        return tuple(str(c["route"]) for c in self.cells)

    def cell(self, route: str) -> Mapping[str, Any]:
        """The cell for ``route``."""
        for cell in self.cells:
            if cell["route"] == route:
                return cell
        raise CausalValueError(f"no coverage cell for route {route!r}; routes are {self.routes}")

    def to_dict(self) -> dict[str, Any]:
        """The design as plain data."""
        return {"cells": [thaw(c) for c in self.cells], "measured": False}

    def __repr__(self) -> str:
        return f"CoverageDesign(routes={self.routes})"


def coverage_design() -> CoverageDesign:
    """The coverage-measurement design for every derived interval and set (nothing measured)."""
    text, refusal = _native.decision_reliability_coverage_design_json()
    _refuse(refusal)
    assert text is not None
    return CoverageDesign(json.loads(text))


# --------------------------------------------------------------------------- sequential policies


_SEQUENTIAL_KIND = "sequential_policy_reliability_v1"


@dataclass(repr=False, frozen=True)
class SequentialPolicyReliability(ScientificResult):
    """The reliability diagnostic of a decision among fixed sequential policies.

    ``draws`` holds, for every policy, its aligned per-rollout utilities (common random streams
    from the declared model) or its whole-trajectory bootstrap estimates (logged trajectories
    under a logging policy). ``report`` is the expected-utility decision among the policies on
    those draws, with the three uncertainty components reported separately; every number is a
    point diagnostic and no coverage is claimed. ``program_identity`` identifies the compiled
    program a consumer retains to replay it; ``acceptance`` is set on a replayed result.
    """

    draws: DecisionDraws
    report: ReliabilityReport
    program_identity: str
    acceptance: ArtifactAcceptance | None = field(default=None, compare=False)
    _native: Any = field(default=None, repr=False, compare=False)
    _artifact_bytes: bytes | None = field(default=None, repr=False, compare=False)

    def unit_support(self) -> dict[str, Any] | None:
        """The support decision of the unit the compiled program runs under.

        ``{"unit", "status", "supported", "missing_evidence"}``, read from the program's

        route; ``None`` for a result replayed from an artifact, which retains no program.
        """
        return read_unit_support(self._native)

    @property
    def route(self) -> str | None:
        """The compiled route of a diagnostic computed here; ``None`` for a replayed one."""
        return None if self._native is None else str(self._native.route)

    def to_dict(self) -> dict[str, Any]:
        """The draws, the report and the program identity as plain data."""
        return {
            "draws": self.draws.to_wire(),
            "report": thaw(self.report.raw),
            "program_identity": self.program_identity,
        }

    def export(
        self, *, execution: Execution | None = None
    ) -> ExportedArtifact[SequentialPolicyReliability]:
        """The raw declaration and the diagnostic digests, for independent recomputation.

        The model, the policies and the evaluation mode are evaluated again and must reproduce
        these draws and this report before they are sealed. A replayed result exports the
        bytes it was consumed from. The expectation carries :attr:`program_identity`.
        """
        expectation = ArtifactExpectation(_SEQUENTIAL_KIND, self.program_identity)
        if self._native is None:
            if self._artifact_bytes is None:
                raise CausalValueError("this diagnostic holds neither a program nor its artifact")
            return ExportedArtifact(self._artifact_bytes, _SEQUENTIAL_KIND, expectation)
        policy = _execution_policy(execution)
        data, refusal = policy._call(self._native.export, policy.cancel)
        _refuse(refusal)
        assert data is not None
        return ExportedArtifact(bytes(data), _SEQUENTIAL_KIND, expectation)


def _sequential(parts: tuple[str, str, str], native: Any = None) -> SequentialPolicyReliability:
    draws, report, identity = parts
    return SequentialPolicyReliability(
        DecisionDraws(json.loads(draws)),
        ReliabilityReport(json.loads(report)),
        identity,
        _native=native,
    )


def _sequential_mode(
    seed: int,
    rollouts: int | None,
    behaviour: Policy | None,
    log: Sequence[LoggedTrajectory] | None,
    replicates: int | None,
    minimum_effective_sample_size: float | None,
) -> dict[str, Any]:
    off_policy = (behaviour, log, replicates, minimum_effective_sample_size)
    if all(value is None for value in off_policy):
        if rollouts is None:
            raise CausalValueError(
                "declare rollouts= for model rollouts, or behaviour=, log=, replicates= and "
                "minimum_effective_sample_size= for a bootstrap of logged trajectories"
            )
        count = _count(rollouts, "rollouts", minimum=0, reason_code="invalid_argument")
        return {"rollout": {"seed": seed, "rollouts": count}}
    if rollouts is not None or any(value is None for value in off_policy):
        raise CausalValueError(
            "a bootstrap of logged trajectories needs behaviour=, log=, replicates= and "
            "minimum_effective_sample_size=, and no rollouts="
        )
    from .sequential_evaluation import LoggedTrajectory, Policy

    if not isinstance(behaviour, Policy):
        raise CausalTypeError("behaviour must be a sequential_evaluation.Policy")
    trajectories = list(log or ())
    if any(not isinstance(item, LoggedTrajectory) for item in trajectories):
        raise CausalTypeError("log must hold sequential_evaluation.LoggedTrajectory records")
    return {
        "off_policy": {
            "behaviour": behaviour.to_wire(),
            "log": [item._wire() for item in trajectories],
            "seed": seed,
            "replicates": _count(
                replicates, "replicates", minimum=0, reason_code="invalid_argument"
            ),
            "minimum_effective_sample_size": _real(
                minimum_effective_sample_size, "minimum_effective_sample_size"
            ),
        }
    }


@outcome_operation
def sequential_policy_reliability(
    model: FiniteModel,
    policies: Sequence[Policy | ReweightedStaticScores | LearnedFromEvaluationData],
    *,
    unit: str,
    seed: int,
    rollouts: int | None = None,
    behaviour: Policy | None = None,
    log: Sequence[LoggedTrajectory] | None = None,
    replicates: int | None = None,
    minimum_effective_sample_size: float | None = None,
    execution: Execution | None = None,
) -> SequentialPolicyReliability:
    """Evaluate fixed sequential policies and assess the decision among them.

    ``model`` and ``policies`` are :mod:`antecedent.sequential_evaluation` declarations; every
    policy must be a fixed contingent policy (a static score table or a policy learned from the
    data being evaluated is refused by name) and at least two distinct policies are needed.
    ``unit`` names the utility unit. With ``rollouts``, each policy is simulated on the same
    common random streams of ``seed``; with ``behaviour``, ``log``, ``replicates`` and
    ``minimum_effective_sample_size``, whole logged trajectories are resampled under ``seed``
    and each policy's ordinary importance-weighted estimate is recomputed per replicate. Every
    reachable history is first enumerated, so an unsupported action refuses rather than going
    unsampled. The compiler binds the model, the policies and the mode into one program before
    any policy is evaluated.

    Raises:
        CausalTypeError: a declaration of the wrong type.
        CausalValueError: neither or both evaluation modes, or an incomplete one.
        DecisionReliabilityRefusal: a learned or static-score policy, duplicate policies, an
            invalid model or mode, an unsupported action, or a reliability refusal.
    """
    return _sequential_policy_reliability(
        False,
        model,
        policies,
        unit=unit,
        seed=seed,
        rollouts=rollouts,
        behaviour=behaviour,
        log=log,
        replicates=replicates,
        minimum_effective_sample_size=minimum_effective_sample_size,
        execution=execution,
    )


def _sequential_policy_reliability(
    prepare_only: bool,
    /,
    model: FiniteModel,
    policies: Sequence[Policy | ReweightedStaticScores | LearnedFromEvaluationData],
    *,
    unit: str,
    seed: int,
    rollouts: int | None = None,
    behaviour: Policy | None = None,
    log: Sequence[LoggedTrajectory] | None = None,
    replicates: int | None = None,
    minimum_effective_sample_size: float | None = None,
    execution: Execution | None = None,
) -> Any:
    from .sequential_evaluation import FiniteModel, _spec_wire

    if not isinstance(model, FiniteModel):
        raise CausalTypeError("model must be a sequential_evaluation.FiniteModel")
    if isinstance(policies, (str, bytes)) or not isinstance(policies, Sequence):
        raise CausalTypeError("policies must be a sequence of sequential policies")
    policy = _execution_policy(execution)
    mode = _sequential_mode(
        _count(seed, "seed", minimum=0, reason_code="invalid_argument"),
        rollouts,
        behaviour,
        log,
        replicates,
        minimum_effective_sample_size,
    )
    handle, refusal = policy._call(
        _native.sequential_policy_reliability_compile,
        _dumps(model.to_wire()),
        _dumps([_spec_wire(item) for item in policies]),
        _name(unit, "unit"),
        _dumps(mode),
        policy.seed,
        policy.cancel,
        prepare_only=prepare_only,
    )
    _refuse(refusal)
    assert handle is not None
    if prepare_only:
        return PreparedReliability(
            handle, policy, lambda value: _sequential(value.parts, native=value)
        )
    assert isinstance(handle, _native.SequentialPolicyReliabilityHandle)
    return _sequential(handle.parts, native=handle)


@outcome_operation
@artifact_consumer(
    proof="decision_reliability.consume_sequential_policy_reliability: the native consumer "
    "recompiles the raw model, policies and mode, re-evaluates them and compares the draws and "
    "report digests",
    replayable=True,
)
def consume_sequential_policy_reliability(
    artifact: bytes | ExportedArtifact[Any],
    *,
    expected_identity: str | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> SequentialPolicyReliability:
    """Independently recompute a sealed sequential reliability diagnostic.

    The raw model, policies and evaluation mode carried by ``artifact`` are compiled and
    evaluated again and the draws and report are compared with the sealed digests. With
    ``expected_identity`` (the :attr:`SequentialPolicyReliability.program_identity` retained
    beside the bytes) the recompiled program must also have that identity.

    Raises:
        CausalTypeError: ``artifact`` is not bytes or an exported artifact.
        CausalValueError: ``expected_identity`` is not 64 hexadecimal characters.
        DecisionReliabilityRefusal: another program identity (``external_binding_mismatch``),
            a diagnostic that does not replay, or an evaluation refusal.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.decision_reliability.consume_sequential_policy_reliability",
        "antecedent.decision_reliability.consume_sequential_policy_reliability(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    policy = _execution_policy(execution)
    parts, refusal = policy._call(
        _native.sequential_policy_reliability_consume,
        container_bytes(artifact),
        None if expected_identity is None else _name(expected_identity, "expected_identity"),
        policy.seed,
        policy.cancel,
    )
    _refuse(refusal)
    assert parts is not None
    # The consumer decorator records the acceptance and the consumed bytes on the result.
    return _sequential(parts)
