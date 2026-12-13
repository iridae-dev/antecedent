"""Conformal intervals for a predictive law, with the premise each one rests on.

An interval is calibrated from the laws of calibration cases, the outcomes realised for them and
the miscoverage level, and applied to the laws of test cases::

    from antecedent import conformal_interval as ci
    from antecedent import predictive_assessment as pa

    target = pa.Target("outcome", "cohort", "units")
    calibration = pa.Predictor("m", [pa.Gaussian(0.0, 1.0)] * 9, target,
                               fit=pa.FitDeclaration.not_fitted())
    test = pa.Predictor("m", [pa.Gaussian(10.0, 1.0)], target,
                        fit=pa.FitDeclaration.not_fitted())
    result = ci.conformal_interval(
        calibration,
        pa.Observations(target, pa.keys("cohort", range(9)), "real", outcomes),
        test,
        method=ci.Split(),
        alpha=0.2,
    )
    result.intervals[0]        # IntervalBounds(lower=2.0, upper=18.0, ...)
    result.premise             # 'exchangeable_fixed_predictor'
    result.standing            # 'not_measured'

What is decided here, and what is not:

* **Methods.** :class:`Split` (exchangeable rows, absolute residual about the declared mean),
  :class:`Rolling` (the latest ``window`` rows), :class:`Weighted` (declared per-row weights),
  :class:`Adaptive` (adaptive conformal inference for a dependent sequence, a long-run frequency
  and not a coverage of any one interval) and :class:`ConformalizedQuantile` (from the declared
  quantiles at two levels). Each reports the premise it rests on, the calibration count, the
  rank, and the coverage bound or gap the premise supports; a bound is ``None`` where the
  premises needed to compute it were not declared.
* **Calibration rows are held out of the fit.** The ledger identity of every calibration
  observation is compared with what the law was fitted on. A shared observation raises
  ``evidence_double_counted`` and an overlap the ledger cannot decide raises
  ``evidence_overlap_unknown``: calibrating on fitting rows narrows the interval with no signal
  in the result.
* **A fixed predictor.** The predictor is the mean (or the quantiles) a law declares; a law that
  retains draws and declares no mean is read through them, and :attr:`predictor` says
  ``empirical_draws``. A law with neither is refused by name.
* **Admission by declaration.** The calibration and test laws need compatible declarations (the
  same quantity coordinate and the same predictor chain), not one identity. A difference of
  population, regime or predictor is an assumption: the refusal
  (``conformal_interval.assumption_required``) names it, ``assumptions=[...]`` declares it on the
  test laws, and :attr:`obligations` lists it with the premise of the variant. A difference no
  assumption bridges (units, horizon, functional, variable, role, conditioning) is refused.
  :attr:`law_identity` is the identity of the test laws, :attr:`reading` and :attr:`regime` are
  what they declare, and :attr:`measurement` is the measurement of the variant's own unit.
* **Standing.** An interval is ``not_measured`` unless a coverage record exists at its own
  coordinate (:attr:`coordinate`); a record never changes the interval, and a scoped assessment
  of the law (:meth:`~antecedent.predictive_assessment.PredictiveAssessment.scope`) is attested
  about the law and never sets or raises the standing.
* **Artifact.** :meth:`ConformalInterval.export` writes ``conformal_interval_v1``;
  :func:`consume_conformal_interval_artifact` recalibrates from the stored values.

Every interval, premise, refusal and identity is computed in Rust; this module builds the
declarations and presents the results.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import _native, _retained
from ._artifact_protocol import ExportedArtifact, artifact_consumer, container_bytes
from ._refusal import StructuredRefusal, raise_refusal
from ._scientific import ScientificResult
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, native_controls, resolve_execution
from .predictive_assessment import (
    FitDeclaration,
    Observations,
    PredictiveAssessment,
    Predictor,
    Target,
    _target_from_wire,
)

if TYPE_CHECKING:
    from .evidence_ledger import EvidenceLedger

__all__ = [
    "Adaptive",
    "AdaptiveSummary",
    "AssessmentAttestation",
    "ConformalInterval",
    "ConformalIntervalRefusal",
    "ConformalizedQuantile",
    "IntervalBounds",
    "Rolling",
    "Split",
    "Weighted",
    "conformal_interval",
    "consume_conformal_interval_artifact",
]


class ConformalIntervalRefusal(StructuredRefusal):
    """A typed refusal of a conformal interval.

    A :class:`~antecedent.errors.CausalUnsupportedError` with a registered ``reason_code`` and a
    ``conformal_interval.*`` or ``predictive_assessment.*`` ``detail`` that says what was refused
    and what would support it.
    """


def _unwrap(pair: tuple[Any, str | None]) -> Any:
    value, refusal = pair
    raise_refusal(refusal, ConformalIntervalRefusal)
    return value


def _real(value: object, what: str) -> float:
    if isinstance(value, (bool, str)) or not hasattr(value, "__float__"):
        raise CausalTypeError(f"{what} must be a real number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise CausalValueError(f"{what} must be finite")
    return number


def _count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CausalTypeError(f"{what} must be a non-negative integer")
    return int(value)


def _reals(values: Sequence[object], what: str) -> list[float]:
    return [_real(v, what) for v in values]


# --------------------------------------------------------------------------- methods


@dataclass(frozen=True, slots=True)
class Split:
    """Split conformal: exchangeable calibration and test rows, absolute residual about the mean."""

    def to_wire(self) -> dict[str, Any]:
        """The method as sent to the route."""
        return {"kind": "split"}


@dataclass(frozen=True, slots=True)
class Rolling:
    """Fixed-weight conformal over the latest ``window`` calibration rows (time order, latest last).

    The window is fixed before the calibration outcomes are seen and the test point has weight
    one. Declared ``distances`` are total variations in ``[0, 1]``, one per calibration row: the
    total variation of that row's law from the test law. With them the coverage gap is
    ``sum(w_i d_i) / (sum(w) + 1)``; without them it is not computed. This is not a
    covariate-shift weight on the test point.
    """

    window: int
    distances: Sequence[float] | None = None

    def to_wire(self) -> dict[str, Any]:
        """The method as sent to the route."""
        return {
            "kind": "rolling",
            "window": _count(self.window, "window"),
            "distances": None if self.distances is None else _reals(self.distances, "distances"),
        }


@dataclass(frozen=True, slots=True)
class Weighted:
    """Fixed non-negative per-row weights, set before the calibration outcomes are seen.

    The test point has weight one. Optional ``distances`` are total variations in ``[0, 1]`` of
    each calibration row's law from the test law; when present the coverage gap is
    ``sum(w_i d_i) / (sum(w) + 1)``. A likelihood-ratio weight for a covariate shift is not this
    rule: the test point's own weight is not an input.
    """

    weights: Sequence[float]
    distances: Sequence[float] | None = None

    def to_wire(self) -> dict[str, Any]:
        """The method as sent to the route."""
        return {
            "kind": "weighted",
            "weights": _reals(self.weights, "weights"),
            "distances": None if self.distances is None else _reals(self.distances, "distances"),
        }


@dataclass(frozen=True, slots=True)
class Adaptive:
    """Adaptive conformal inference for a dependent sequence.

    The level moves by ``gamma`` at every step and the calibration set is the residuals of the
    last ``window`` steps. The guarantee is a long-run miss frequency, not the coverage of any one
    interval. ``initial_alpha`` defaults to the target level.
    """

    gamma: float
    window: int
    initial_alpha: float | None = None

    def to_wire(self) -> dict[str, Any]:
        """The method as sent to the route."""
        return {
            "kind": "adaptive",
            "gamma": _real(self.gamma, "gamma"),
            "window": _count(self.window, "window"),
            "initial_alpha": None
            if self.initial_alpha is None
            else _real(self.initial_alpha, "initial_alpha"),
        }


@dataclass(frozen=True, slots=True)
class ConformalizedQuantile:
    """Conformalized quantiles from the declared quantiles at ``lower_level`` and ``upper_level``.

    A law whose quantile is a certified bracket contributes its midpoint at ``tolerance``.
    """

    lower_level: float
    upper_level: float
    tolerance: float = 1e-9

    def to_wire(self) -> dict[str, Any]:
        """The method as sent to the route."""
        return {
            "kind": "conformalized_quantile",
            "lower_level": _real(self.lower_level, "lower_level"),
            "upper_level": _real(self.upper_level, "upper_level"),
            "tolerance": _real(self.tolerance, "tolerance"),
        }


Method = Split | Rolling | Weighted | Adaptive | ConformalizedQuantile


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class IntervalBounds:
    """One interval. ``shape`` is ``finite``, ``whole_line`` or ``empty``.

    A whole-line interval (the calibration is too small for the level) has ``lower = -inf`` and
    ``upper = +inf`` and carries no information; an empty one covers no point. ``crossed`` marks
    conformalized-quantile bounds whose correction was negative and larger than half the band;
    they are returned as computed.
    """

    lower: float
    upper: float
    shape: str
    crossed: bool

    def contains(self, value: float) -> bool:
        """Whether ``value`` lies in the interval."""
        return self.lower <= value <= self.upper


@dataclass(frozen=True, slots=True)
class AdaptiveSummary:
    """The adaptive recursion over the calibration sequence."""

    gamma: float
    window: int
    initial_alpha: float
    steps: int
    misses: int
    miss_frequency: float
    final_alpha: float
    long_run_bound: float


@dataclass(frozen=True, slots=True)
class AssessmentAttestation:
    """What a scoped assessment attested for the law an interval applies to.

    It is a statement about the law and never changes the interval's standing.
    """

    predictor: str
    assessment_digest: str
    record_digest: str
    scores: tuple[str, ...]


def _bounds(wire: Mapping[str, Any]) -> IntervalBounds:
    shape = str(wire["shape"])
    if shape == "whole_line":
        lower, upper = -math.inf, math.inf
    elif shape == "empty":
        lower, upper = math.inf, -math.inf
    else:
        lower, upper = float(wire["lower"]), float(wire["upper"])
    return IntervalBounds(lower, upper, shape, bool(wire["crossed"]))


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class ConformalInterval(ScientificResult):
    """The intervals, the premise they rest on, their counts and their standing.

    ``premise`` is one of ``exchangeable_fixed_predictor``, ``declared_weights``,
    ``declared_weights_and_distances`` and ``bounded_step_long_run_frequency``;
    :attr:`assumption` states it as a sentence with the limit on what is claimed (conditional
    coverage is not claimed). ``rank`` is the order statistic of the calibration scores taken (or
    ``None`` for a weighted or adaptive construction), ``width`` the half-width correction
    (``None`` when it is infinite). ``coverage_lower_bound`` and ``coverage_gap`` are ``None``
    where the premises needed to compute them were not declared. ``standing`` is ``not_measured``
    unless a coverage record at :attr:`coordinate` and :attr:`construction` exists.
    ``law_identity`` is the identity of the law the intervals apply to and ``identity`` the digest
    to retain to bind a stored interval to the law and observations it was calibrated from.
    """

    variant: str
    alpha: float
    level: float
    premise: str
    assumption: str
    calibration_count: int
    effective_rows: int
    rank: int | None
    width: float | None
    coverage_lower_bound: float | None
    coverage_gap: float | None
    adaptive: AdaptiveSummary | None
    intervals: tuple[IntervalBounds, ...]
    target: Target
    law_identity: str
    calibration_identity: str
    predictor: str
    reading: str
    regime: str
    obligations: tuple[tuple[str, str], ...]
    unit: str
    standing: str
    standing_record_id: str | None
    standing_level: float | None
    coordinate: str
    construction: str
    assessment: AssessmentAttestation | None
    identity: str
    _artifact_bytes: bytes = field(repr=False, default=b"")

    @property
    def measurement(self) -> Any:
        """What the measurement records say about this variant's own unit."""
        from .measurement import Measurement

        return Measurement.of_unit(f"capability:{self.unit}")


def _interval(payload: str, artifact: bytes) -> ConformalInterval:
    wire = json.loads(payload)
    adaptive = wire["adaptive"]
    attested = wire["assessment"]
    standing = wire["standing"]
    return ConformalInterval(
        variant=str(wire["variant"]),
        alpha=float(wire["alpha"]),
        level=float(wire["level"]),
        premise=str(wire["premise"]),
        assumption=str(wire["assumption"]),
        calibration_count=int(wire["calibration_count"]),
        effective_rows=int(wire["effective_rows"]),
        rank=None if wire["rank"] is None else int(wire["rank"]),
        width=None if wire["width"] is None else float(wire["width"]),
        coverage_lower_bound=wire["coverage_lower_bound"],
        coverage_gap=wire["coverage_gap"],
        adaptive=None
        if adaptive is None
        else AdaptiveSummary(
            gamma=float(adaptive["gamma"]),
            window=int(adaptive["window"]),
            initial_alpha=float(adaptive["initial_alpha"]),
            steps=int(adaptive["steps"]),
            misses=int(adaptive["misses"]),
            miss_frequency=float(adaptive["miss_frequency"]),
            final_alpha=float(adaptive["final_alpha"]),
            long_run_bound=float(adaptive["long_run_bound"]),
        ),
        intervals=tuple(_bounds(item) for item in wire["intervals"]),
        target=_target_from_wire(wire["target"]),
        law_identity=str(wire["law_identity"]),
        calibration_identity=str(wire["calibration_identity"]),
        predictor=str(wire["predictor"]),
        reading=str(wire["reading"]),
        regime=str(wire["regime"]),
        obligations=tuple((str(o["kind"]), str(o["digest"])) for o in wire["obligations"]),
        unit=str(wire["unit"]),
        standing=str(standing["label"]),
        standing_record_id=standing["record_id"],
        standing_level=standing["nominal_level"],
        coordinate=str(wire["coordinate"]),
        construction=str(wire["construction"]),
        assessment=None
        if attested is None
        else AssessmentAttestation(
            predictor=str(attested["predictor"]),
            assessment_digest=str(attested["assessment_digest"]),
            record_digest=str(attested["record_digest"]),
            scores=tuple(str(s) for s in attested["scores"]),
        ),
        identity=str(wire["identity"]),
        _artifact_bytes=artifact,
    )


# --------------------------------------------------------------------------- entry points


def conformal_interval(
    calibration: Predictor,
    observations: Observations,
    test: Predictor,
    *,
    method: Method,
    alpha: float,
    fit: FitDeclaration | None = None,
    target: Target | None = None,
    assumptions: Sequence[str] = (),
    assessment: PredictiveAssessment | None = None,
    assessment_predictor: str | None = None,
    ledger: EvidenceLedger | None = None,
    rolling_source: str | None = None,
    execution: Execution | None = None,
) -> ConformalInterval:
    """Calibrate ``method`` on the calibration cases and build an interval for every test case.

    ``calibration`` holds the law of every calibration case, fixed before its outcome, and
    ``observations`` the ledger identity and realised (real) outcome of each, in time order for
    the rolling, weighted and adaptive methods. ``test`` holds the laws of the cases an interval
    is wanted for; its declaration must be compatible with that of ``calibration`` (same
    quantity and same predictor chain). ``assumptions`` names the assumptions declared on the test
    laws where the population, regime or predictor differs
    (``conformal_score_exchangeability``, ``conformal_residual_invariance_across_regimes``,
    ``conformal_common_predictor``); each is listed in :attr:`~ConformalInterval.obligations`. ``fit`` is what the law was fitted on (default: ``calibration.fit``);
    :meth:`~antecedent.predictive_assessment.FitDeclaration.from_ledger` resolves it from the
    evidence ledger. ``target`` is the quantity, horizon, population and units the interval is
    about (default: the target of the observations). Supply ``ledger`` and ``rolling_source``
    to check each calibration observation against its registered training origin. The
    calibration keys must follow the source's test row order. ``alpha`` is the miscoverage level in
    ``(0, 1)``; the interval is at level ``1 - alpha``.

    An ``assessment`` (a :class:`~antecedent.predictive_assessment.PredictiveAssessment`) offered
    for the predictor ``assessment_predictor`` is checked against the law, population, horizon
    and quantity it names and recorded as an attestation about the law; it never sets or raises
    the interval's standing.

    Raises:
        ConformalIntervalRefusal: ``evidence_double_counted``
            (``conformal_interval.calibration_overlaps_fit``) for a calibration observation the
            law was fitted on; ``evidence_overlap_unknown`` (``conformal_interval.overlap_undecided``)
            for an overlap the ledger cannot decide; ``external_capability_missing``
            (``conformal_interval.operation_not_declared``) for a law that does not declare the
            mean or quantile the method needs; ``quantity_semantics_mismatch``
            (``conformal_interval.law_identity_mismatch``) for calibration and test laws of
            different units, horizon, functional, variable or role;
            ``bridge_assumption_missing`` (``conformal_interval.assumption_required``) for a
            population, regime or predictor that differs with no assumption declared, and ``predictive_assessment.scope_*`` for an assessment of
            another law, population, horizon or quantity or one that is not bound;
            ``invalid_argument`` for a malformed request; ``execution_resource_limit`` and
            cancellation.
    """
    if not isinstance(calibration, Predictor) or not isinstance(test, Predictor):
        raise CausalTypeError("calibration and test must be Predictor values")
    if not isinstance(observations, Observations):
        raise CausalTypeError("observations must be an Observations")
    if observations.family != "real":
        raise CausalValueError("the calibration outcomes of an interval are real numbers")
    if not isinstance(method, (Split, Rolling, Weighted, Adaptive, ConformalizedQuantile)):
        raise CausalTypeError(
            "method must be one of Split, Rolling, Weighted, Adaptive, ConformalizedQuantile"
        )
    if (assessment is None) != (assessment_predictor is None):
        raise CausalValueError(
            "offer an assessment together with the name of the predictor it is offered for"
        )
    if assessment is not None and not isinstance(assessment, PredictiveAssessment):
        raise CausalTypeError("assessment must be a PredictiveAssessment")
    declared_fit = (
        fit or calibration.fit or FitDeclaration.undeclared("no fit declaration was supplied")
    )
    spec = {
        "target": (target or observations.target).to_wire(),
        "calibration": calibration.to_wire(),
        "test": test.to_wire(),
        "calibration_keys": observations.to_wire()["ids"],
        "outcomes": _reals(observations.values, "outcomes"),
        "fit": declared_fit.wire,
        "method": method.to_wire(),
        "alpha": _real(alpha, "alpha"),
        "assumptions": [_name(item, "assumptions") for item in assumptions],
        "assessment_predictor": None
        if assessment_predictor is None
        else _name(assessment_predictor, "assessment_predictor"),
    }
    controls = resolve_execution(execution)
    ledger_handle = getattr(ledger, "_handle", None)
    if ledger is not None and ledger_handle is None:
        raise CausalTypeError("ledger must be an evidence_ledger.EvidenceLedger")
    payload, artifact = _unwrap(
        controls._call(
            _native.conformal_interval_calibrate,
            json.dumps(spec, allow_nan=False, separators=(",", ":")),
            None if assessment is None else assessment._handle,
            ledger=ledger_handle,
            rolling_source=rolling_source,
            **native_controls(controls, cancel="cancel", memory="memory_limit_bytes"),
        )
    )
    return _interval(payload, bytes(artifact))


@artifact_consumer(
    proof="conformal_interval.consume_conformal_interval_artifact: independent semantic consumer verifies the seal and the identity, rechecks that calibration and fitting observations are disjoint, and recalibrates from the stored values to identical interval bits",
    replayable=True,
)
def consume_conformal_interval_artifact(
    artifact: bytes | ExportedArtifact[Any],
    expected_identity: str | None = None,
    *,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> ConformalInterval:
    """Consume a ``conformal_interval_v1`` artifact by recalibrating from its stored values.

    ``expected_identity`` is an interval :attr:`~ConformalInterval.identity` the consumer retained
    independently of the bytes; with it a consistently resealed interval of another law or other
    observations is refused. The standing is derived again from the stored coverage record, if
    any; an assessment offered when the interval was made is not part of the artifact.

    Raises:
        ConformalIntervalRefusal: ``conformal_interval.invalid_artifact`` for corruption, another
            version or a changed seal; ``conformal_interval.replay_mismatch`` for a stored interval
            that does not replay; ``conformal_interval.calibration_overlaps_fit`` for calibration
            and fitting observations that overlap; and the typed refusal of a changed identity.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.conformal_interval.consume_conformal_interval_artifact",
        "antecedent.conformal_interval.consume_conformal_interval_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    data = container_bytes(artifact)
    controls = resolve_execution(execution)
    payload = _unwrap(
        controls._call(
            _native.conformal_interval_consume,
            bytes(data),
            expected_identity,
            **native_controls(controls, cancel="cancel", memory="memory_limit_bytes"),
        )
    )
    return _interval(payload, bytes(data))
