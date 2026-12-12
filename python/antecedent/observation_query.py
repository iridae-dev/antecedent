"""Observation-conditioned scientific queries.

Conditioning on an observation and intervening are different claims, also when both are computed
from the same causal model. On a composed finite model (see :mod:`antecedent.mechanism_composition`)
``P(Y | S = s)`` keeps every association between ``S`` and ``Y``, including the one a common cause
creates, while ``P(Y | do(S = s))`` cuts the arrows into ``S``::

    from antecedent import mechanism_composition as mc
    from antecedent import observation_query as oq

    claim = oq.condition_versus_intervene(composition, "Y", {"S": "1"})
    claim.paired.conditioning        # {"0": 0.22, "1": 0.78}   (hand-computed confounded model)
    claim.paired.intervention        # {"0": 0.4,  "1": 0.6}

What this is, and is not:

* **Exact given a declared model.** A value from mechanisms the analyst wrote down is exact for
  that declaration (``claim.inference_basis == "exact_given_declared_model"``). A value from
  declared Bayes models states whether its numbers were written down or fitted to a sample
  (``basis="sample_fitted"`` -> ``"point_only_sample_fitted"``). No interval and no calibration is
  made: :meth:`ObservationClaim.interval` and :meth:`ObservationClaim.calibrated_probability`
  raise ``uncertainty_representation_insufficient``.
* **Operation is part of the identity.** Conditioning, intervention and the paired comparison of
  the same variables and levels on the same model have three different identities.
* **A recorded value is not the construct it measures.** :class:`Recorded` values go in
  conditioning slots; an :class:`Assigned` value there is refused as an intervention smuggled into
  a conditioning slot. A :class:`Measured` indicator value used as the construct is refused
  (``observation_query.measured_as_construct``) unless its measurement model
  (:mod:`antecedent.measurement_models`) is declared and applies in the model's population,
  regime, arm and representation version; the construct's posterior is then the Bayes inversion of
  its confusion matrix against the model's own law.
* **A level no evidence reaches is refused**, with the supremum (raising) or infimum (lowering)
  that is reachable stated in ``supplied``.
* **Continuous variables** are conditioned with typed real values, never level strings:
  :func:`condition_on_values` answers ``P(outcome | observed values)`` and, with ``interventions=``,
  ``P(outcome | do(...), observed values)`` on a linear-Gaussian composition (the conditional mean
  and variance, by the Schur complement of the observed block of the joint law).
* **Observing after intervening** on a finite model, ``P(y | do(s), z)``, is
  ``intervene_on(..., given=...)``: the interventional law conditioned on the recorded values of
  variables that are not themselves intervened on. A variable that is both recorded and set, and a
  measured signal on an intervened variable, are refused
  (``observation_query.mixed_conditioning_and_intervention``).
* **Parameter uncertainty** is :func:`parameter_uncertainty`: the parameters of mechanisms whose
  fitting data was retained (:class:`RegressionData`, :class:`CountData`) are redrawn from their
  conjugate posterior (Normal-Inverse-Gamma, Dirichlet) and the query is re-answered under each
  draw. The result is aligned draws (:attr:`ObservationClaim.parameter_draws`); their spread is
  labelled ``uncalibrated_spread`` and an interval is returned by
  :meth:`ObservationClaim.parameter_interval` with its calibration status, which is
  ``calibrated`` only when a current coverage record governs the construction.

Every refusal is an :class:`ObservationQueryRefusal` with a registered ``reason_code``, an
``observation_query.*`` ``detail`` and a remedy. Every number, identity and the artifact is
computed in Rust; this module builds the request and presents the result.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _deprecation, _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._float_bits import float_bits as _bits
from ._freeze import thaw
from ._mean_binding import bind_mean_reading
from ._measured_inference import MeasuredInference
from ._refusal import StructuredRefusal, raise_refusal
from ._scientific import ScientificResult
from ._validate import listed_choice as _choice
from ._validate import name as _name
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, native_controls, resolve_execution

__all__ = [
    "Aggregate",
    "AggregateInterval",
    "AggregateSampling",
    "AggregateValue",
    "Assigned",
    "ConditionalLaw",
    "ConsumedObservationClaim",
    "CountData",
    "CountFittedObservation",
    "DrawEvidence",
    "ExactConditioning",
    "GaussianConditional",
    "Hypothetical",
    "Measured",
    "ObservationClaim",
    "ObservationQueryRefusal",
    "PairedLaw",
    "ParameterDraws",
    "ParameterInterval",
    "Recorded",
    "RedrawPrior",
    "RegressionData",
    "ThresholdRow",
    "condition_on",
    "condition_on_aggregates",
    "condition_on_values",
    "condition_versus_intervene",
    "conjugate_posterior",
    "consume_observation_query_artifact",
    "count_fitted_observation",
    "finite_posterior",
    "intervene_on",
    "parameter_uncertainty",
    "required_bayes_factor",
    "required_observations_binary_signal",
    "required_observations_conjugate",
    "threshold_crossing",
]

_BASES = ("declared_model", "sample_fitted")
_DIRECTIONS = ("raise", "lower")


class ObservationQueryRefusal(StructuredRefusal):
    """A typed refusal of an observation query.

    A :class:`~antecedent.errors.CausalUnsupportedError` carrying the first refusal's registered
    ``reason_code``, namespaced ``detail``, ``offending`` subject and ``remedy``. ``refusals``
    holds every refusal; :attr:`details` lists their details.
    """

    def __init__(self, refusal: Mapping[str, Any], *, text: str | None = None) -> None:
        super().__init__(refusal, text=text)
        listed = refusal.get("refusals")
        self.refusals: tuple[Mapping[str, Any], ...] = tuple(listed) if listed else (refusal,)
        #: Expected semantics (the requested level of an unreachable-level refusal), if any.
        self.expected: str | None = refusal.get("expected")
        #: Supplied semantics (the reachable extremum of an unreachable-level refusal), if any.
        self.supplied: str | None = refusal.get("supplied")

    @property
    def details(self) -> tuple[str, ...]:
        """The namespaced detail of every refusal."""
        return tuple(str(item["detail"]) for item in self.refusals)


# --------------------------------------------------------------------------- helpers


def _number(value: object, what: str) -> float:
    if isinstance(value, (bool, str)) or not hasattr(value, "__float__"):
        raise CausalTypeError(f"{what} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise CausalValueError(f"{what} must be finite")
    return number


def _count(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CausalTypeError(f"{what} must be a non-negative integer")
    return int(value)


def _dumps(value: object) -> str:
    return json.dumps(thaw(value), allow_nan=False, separators=(",", ":"))


def _unwrap(pair: tuple[Any, str | None]) -> Any:
    value, refusal = pair
    raise_refusal(refusal, ObservationQueryRefusal)
    return value


def _assignment(values: Mapping[str, Any], what: str) -> list[list[str]]:
    if not isinstance(values, Mapping) or not values:
        raise CausalTypeError(f"{what} must be a non-empty mapping of variable to level")
    return [[_name(v, f"{what} variable"), str(level)] for v, level in values.items()]


# --------------------------------------------------------------------------- slots


def _cancel(execution: Execution | None) -> Any:
    """The cancellation token of ``execution`` (the default execution has none)."""
    return resolve_execution(execution).cancel


@dataclass(frozen=True, slots=True)
class Recorded:
    """A value of a model variable recorded without error: the only value a slot may hold."""

    variable: str
    level: str

    def to_wire(self) -> dict[str, Any]:
        return {
            "variable": _name(self.variable, "variable"),
            "level": str(self.level),
            "provenance": "recorded",
            "measured": None,
        }


@dataclass(frozen=True, slots=True)
class Assigned:
    """A value assigned by an action. Placing it in a conditioning slot is refused."""

    variable: str
    level: str

    def to_wire(self) -> dict[str, Any]:
        return {
            "variable": _name(self.variable, "variable"),
            "level": str(self.level),
            "provenance": "assigned",
            "measured": None,
        }


@dataclass(frozen=True, slots=True)
class Hypothetical:
    """A what-if value that was never recorded. Refused in a conditioning slot."""

    variable: str
    level: str

    def to_wire(self) -> dict[str, Any]:
        return {
            "variable": _name(self.variable, "variable"),
            "level": str(self.level),
            "provenance": "hypothetical",
            "measured": None,
        }


@dataclass(frozen=True, slots=True)
class Measured:
    """The recorded value of an indicator of a construct (a model variable).

    ``construct`` is the model variable the value is offered for and ``level`` the recorded level
    in its level coding. ``model`` is the :class:`antecedent.measurement_models.MeasurementModel`
    relating the indicator to the construct; ``None`` states that the recorded value is being used
    as the construct, which is refused. ``positive_level`` names the positive class of a binary
    indicator. ``kind`` is the indicator's measurement kind.
    """

    construct: str
    level: str
    indicator_id: str
    model: Any = None
    positive_level: str | None = None
    kind: str = "noisy_misclassified"
    coordinate_system_id: str = "scalar"
    version: int = 1

    def to_wire(self) -> dict[str, Any]:
        return {
            "variable": _name(self.construct, "construct"),
            "level": str(self.level),
            "provenance": "recorded",
            "measured": {
                "indicator_id": _name(self.indicator_id, "indicator_id"),
                "kind": _name(self.kind, "kind"),
                "model": None if self.model is None else self.model.to_wire(),
                "positive_level": self.positive_level,
                "representation": {
                    "coordinate_system_id": _name(
                        self.coordinate_system_id, "coordinate_system_id"
                    ),
                    "version": _count(self.version, "version"),
                },
            },
        }


Slot = Recorded | Assigned | Hypothetical | Measured


def _slots(slots: Sequence[Slot] | Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if slots is None:
        return []
    if isinstance(slots, Mapping):
        return [Recorded(v, str(level)).to_wire() for v, level in slots.items()]
    out = []
    for slot in slots:
        if not isinstance(slot, (Recorded, Assigned, Hypothetical, Measured)):
            raise CausalTypeError("a slot must be Recorded, Assigned, Hypothetical or Measured")
        out.append(slot.to_wire())
    return out


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class PairedLaw:
    """Both laws of one assignment from one model."""

    conditioning: Mapping[str, float]
    intervention: Mapping[str, float]
    max_abs_difference: float
    evidence_probability: float


@dataclass(frozen=True, slots=True)
class ThresholdRow:
    """One observable level of a signal and what it does to the outcome probability."""

    level: str
    probability: float
    conditional: float
    crosses: bool


@dataclass(frozen=True, slots=True)
class GaussianConditional:
    """The conditional law of a continuous outcome given observed real values.

    ``evidence_log_density`` is the log density of the observed values under their marginal law.
    When it is ``None``, ``evidence_log_density_status`` distinguishes no observations from
    an out-of-range or undefined calculation.
    """

    mean: float
    variance: float
    evidence_log_density: float | None
    evidence_log_density_status: str = "finite"


@dataclass(frozen=True, slots=True)
class ParameterDraws:
    """Aligned posterior draws of the queried quantities.

    One row of :attr:`values` is one joint realization of every quantity in :attr:`quantities`
    (one parameter draw produced them all); rows are paired only under
    :attr:`alignment_identity`. :attr:`point` is each quantity under the composition's own fitted
    numbers. The spread (:meth:`spread`) is exact for the posterior but makes no coverage
    statement: :attr:`reading` is ``uncalibrated_spread``.
    """

    quantities: tuple[str, ...]
    point: tuple[float, ...]
    values: tuple[tuple[float, ...], ...]
    alignment_identity: str
    reading: str

    @property
    def draws(self) -> int:
        """Number of draws."""
        return len(self.values)

    def column(self, quantity: str) -> tuple[float, ...]:
        """The draws of one quantity."""
        index = self.quantities.index(quantity)
        return tuple(row[index] for row in self.values)

    def spread(self, quantity: str) -> tuple[float, float]:
        """``(mean, sample standard deviation)`` of one quantity over the draws."""
        from ._native import draws_spread

        return draws_spread(list(self.column(quantity)))


@dataclass(frozen=True, slots=True)
class ParameterInterval:
    """An interval of one redrawn quantity, annotated with its calibration.

    ``calibration`` is the calibration slot (its ``status`` is ``calibrated``,
    ``outside_measured_scope``, ``measured_below_nominal`` or ``not_measured``); ``record_id`` is
    the governing coverage record when one matched.
    """

    quantity: str
    coordinate_id: str
    record_id: str | None
    calibration: Mapping[str, Any]
    construction: str
    nominal_level: float
    label: str
    bounds: tuple[float, float] | None


def _levels(pairs: Any) -> dict[str, float]:
    return {str(level): float(p) for level, p in pairs}


@dataclass(repr=False, frozen=True, slots=True, eq=False)
class ObservationClaim(ScientificResult):
    """One answered query: the value, how to read it, and the identity binding the operation.

    ``operation`` is one of ``conditioning``, ``intervention``, ``conditional_intervention``,
    ``conditioning_and_intervention``, ``threshold_crossing``, ``posterior_update``,
    ``evidence_requirement`` or ``parameter_redraw``. ``artifact`` is the sealed
    ``observation_query_v1`` artifact (or, for the general queries, ``observation_query_general_v1``;
    an older reader refuses it by version), replayed by
    :func:`consume_observation_query_artifact`. Only the accessors of the claim's own kind carry a
    value; the others are ``None``.
    """

    _mean_binding: Any = field(default=None, init=False, repr=False, compare=False)

    identity: str
    operation: str
    inference_basis: str
    _artifact_bytes: bytes
    _result: Mapping[str, Any] = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        from ._freeze import thaw

        return {
            "identity": self.identity,
            "operation": self.operation,
            "inference_basis": self.inference_basis,
            **thaw(self._result),
        }

    @property
    def kind(self) -> str:
        """The result kind (``conditional``, ``interventional``, ``paired``, ...)."""
        return str(self._result["kind"])

    @property
    def evidence_probability(self) -> float | None:
        """Probability of the observed evidence under the model, when the claim has one."""
        value = self._result.get("evidence_probability", self._result.get("conditioning_evidence"))
        return None if value is None else float(value)

    @property
    def gaussian(self) -> GaussianConditional | None:
        """The conditional mean and variance of a claim on a linear-Gaussian composition."""
        if self.kind != "gaussian_conditional":
            return None
        r = self._result
        density = r.get("evidence_log_density")
        return GaussianConditional(
            mean=float(r["mean"]),
            variance=float(r["variance"]),
            evidence_log_density=None if density is None else float(density),
            evidence_log_density_status=str(r["evidence_log_density_status"]),
        )

    @property
    def conditional_law(self) -> ConditionalLaw | None:
        """The conditional joint law of an aggregate-evidence claim, with its identity."""
        if self.kind != "conditional_law":
            return None
        return _conditional_law(self._result, self._artifact_bytes)

    @property
    def parameter_draws(self) -> ParameterDraws | None:
        """The aligned posterior draws of a parameter-uncertainty claim."""
        if self.kind != "parameter_draws":
            return None
        r = self._result
        return ParameterDraws(
            quantities=tuple(str(q) for q in r["quantities"]),
            point=tuple(float(v) for v in r["point"]),
            values=tuple(tuple(float(v) for v in row) for row in r["values"]),
            alignment_identity=str(r["alignment_identity"]),
            reading=str(r["reading"]),
        )

    def parameter_interval(
        self, quantity: str, construction: str, *, evidence_rows: int
    ) -> ParameterInterval:
        """The interval of one redrawn quantity, annotated with its calibration slot.

        ``evidence_rows`` is declared, not authenticated: the number of observations behind the
        least-supported retained mechanism. Without a currently attesting record at this composed
        coordinate, construction, level and size the interval is still reported and its
        ``calibration`` says so; :meth:`ParameterDraws.spread` is the labelled
        ``uncalibrated_spread``.
        """
        raw = _unwrap(
            _native.observation_query_parameter_interval(
                self._artifact_bytes,
                _name(quantity, "quantity"),
                _name(construction, "construction"),
                _count(evidence_rows, "evidence_rows"),
            )
        )
        wire = json.loads(raw)
        bounds = wire.get("bounds")
        return ParameterInterval(
            quantity=str(wire["quantity"]),
            coordinate_id=str(wire["coordinate_id"]),
            record_id=None if wire.get("record_id") is None else str(wire["record_id"]),
            calibration=dict(wire["calibration"]),
            construction=str(wire["construction"]),
            nominal_level=float(wire["nominal_level"]),
            label=str(wire["label"]),
            bounds=None if bounds is None else (float(bounds[0]), float(bounds[1])),
        )

    @property
    def distribution(self) -> dict[str, float] | None:
        """The outcome distribution of a conditioning or interventional claim."""
        if self.kind in ("conditional", "interventional"):
            return _levels(self._result["levels"])
        return None

    @property
    def construct_posterior(self) -> dict[str, float] | None:
        """The construct's posterior given a measured value."""
        posterior = self._result.get("construct_posterior")
        return None if posterior is None else _levels(posterior)

    @property
    def paired(self) -> PairedLaw | None:
        """Conditioning and intervention side by side, for a paired claim."""
        if self.kind != "paired":
            return None
        return PairedLaw(
            conditioning=_levels(self._result["conditioning"]),
            intervention=_levels(self._result["intervention"]),
            max_abs_difference=float(self._result["max_abs_difference"]),
            evidence_probability=float(self._result["conditioning_evidence"]),
        )

    @property
    def threshold_rows(self) -> tuple[ThresholdRow, ...] | None:
        """The observed signal levels of a threshold-crossing claim."""
        if self.kind != "threshold_crossing":
            return None
        return tuple(
            ThresholdRow(
                r["level"], float(r["probability"]), float(r["conditional"]), bool(r["crosses"])
            )
            for r in self._result["rows"]
        )

    @property
    def crossing_probability(self) -> float | None:
        """Total probability of observing a level that crosses the threshold."""
        value = self._result.get("crossing_probability")
        return None if value is None else float(value)

    @property
    def posterior(self) -> dict[str, float] | None:
        """Posterior probabilities of a finite hypothesis space."""
        if self.kind != "finite_posterior":
            return None
        return _levels(self._result["posterior"])

    @property
    def predictive(self) -> dict[str, float] | None:
        """Posterior predictive distribution of the next observation."""
        if self.kind != "finite_posterior":
            return None
        return _levels(self._result["predictive"])

    @property
    def beta_posterior(self) -> tuple[float, float, float] | None:
        """``(alpha, beta, predictive success probability)`` of a conjugate claim."""
        if self.kind != "conjugate_posterior":
            return None
        r = self._result
        return float(r["alpha"]), float(r["beta"]), float(r["predictive_success"])

    @property
    def required_factor(self) -> float | None:
        """The representable Bayes factor; use ``required_log_factor`` for overflow.

        Raises ``CausalValueError`` when the ratio cannot be represented as a float.
        """
        if self.kind != "required_bayes_factor":
            return None
        if self._result["factor_status"] != "finite":
            raise CausalValueError(
                "required Bayes factor is not representable; use required_log_factor"
            )
        return float(self._result["factor"])

    @property
    def required_factor_status(self) -> str | None:
        """Whether the required factor is finite, overflowed, or underflowed."""
        return str(self._result["factor_status"]) if self.kind == "required_bayes_factor" else None

    @property
    def required_log_factor(self) -> float | None:
        """Natural logarithm of the required Bayes factor, including when it overflows."""
        return float(self._result["log_factor"]) if self.kind == "required_bayes_factor" else None

    @property
    def required_observations(self) -> int | None:
        """The minimal observation count of a required-observations claim."""
        return int(self._result["observations"]) if self.kind == "required_observations" else None

    @property
    def value_at_requirement(self) -> float | None:
        """The probability at the minimal observation count."""
        return float(self._result["value"]) if self.kind == "required_observations" else None

    @property
    def bayes_factor_per_observation_status(self) -> str | None:
        """Status of a binary signal's per-observation Bayes factor."""
        return (
            str(self._result["bayes_factor_status"])
            if self.kind == "required_observations"
            else None
        )

    @property
    def log_bayes_factor_per_observation(self) -> float | None:
        """Log per-observation factor when finite and applicable."""
        if self.kind != "required_observations":
            return None
        value = self._result["log_bayes_factor"]
        return None if value is None else float(value)

    @property
    def already_satisfied(self) -> bool | None:
        """Whether no evidence was needed."""
        value = self._result.get("already_satisfied")
        return None if value is None else bool(value)

    def interval(self) -> None:
        """An interval for any observation-conditioned value. Always refused.

        Raises:
            ObservationQueryRefusal: ``uncertainty_representation_insufficient`` with
                ``observation_query.declared_model_has_no_sampling_interval``.
        """
        raise_refusal(_native.observation_query_unsupported("interval"), ObservationQueryRefusal)

    def calibrated_probability(self) -> None:
        """A calibration claim for a posterior or decision probability. Always refused.

        Raises:
            ObservationQueryRefusal: ``uncertainty_representation_insufficient`` with
                ``observation_query.no_calibrated_probability``.
        """
        raise_refusal(
            _native.observation_query_unsupported("calibrated_probability"), ObservationQueryRefusal
        )


@dataclass(repr=False, frozen=True, slots=True)
class ConsumedObservationClaim(ScientificResult):
    """A consumed artifact: the verified identity, operation, reading and replayed result."""

    _mean_binding: Any = field(default=None, init=False, repr=False, compare=False)

    identity: str
    operation: str
    inference_basis: str
    claim: ObservationClaim


@bind_mean_reading
def _claim(pair: tuple[Any, str | None]) -> ObservationClaim:
    payload, artifact = _unwrap(pair)
    wire = json.loads(payload)
    return ObservationClaim(
        identity=wire["identity"],
        operation=wire["operation"],
        inference_basis=wire["inference_basis"],
        _artifact_bytes=bytes(artifact),
        _result=wire["result"],
    )


def _handle(composition: Any) -> Any:
    handle = getattr(composition, "_handle", None)
    if handle is None or getattr(composition, "family", None) is None:
        raise CausalTypeError("composition must be a PreparedMechanismComposition")
    return handle


# --------------------------------------------------------------------------- composed queries


def condition_on(
    composition: Any,
    outcome: str,
    given: Sequence[Slot] | Mapping[str, Any] | None = None,
    *,
    execution: Execution | None = None,
) -> ObservationClaim:
    """``P(outcome | recorded values)`` on a composed finite model.

    ``given`` is a mapping of variable to recorded level, or a sequence of :class:`Recorded` and
    :class:`Measured` slots. An :class:`Assigned` or :class:`Hypothetical` slot, and a
    :class:`Measured` slot without an applicable model, are refused.

    Raises:
        ObservationQueryRefusal: the slot refusals above, an unknown variable or level, evidence
            of probability zero, or a linear-Gaussian composition (use :func:`condition_on_values`).
    """
    wire = {
        "operation": "conditioning",
        "outcome": _name(outcome, "outcome"),
        "conditioning": _slots(given),
        "interventions": [],
    }
    return _claim(
        _native.observation_query_observe(
            _handle(composition), _dumps(wire), cancel=_cancel(execution)
        )
    )


def intervene_on(
    composition: Any,
    outcome: str,
    interventions: Mapping[str, Any],
    *,
    given: Sequence[Slot] | Mapping[str, Any] | None = None,
    execution: Execution | None = None,
) -> ObservationClaim:
    """``P(outcome | do(interventions))``, or ``P(outcome | do(interventions), given)``.

    With ``given`` the claim is the interventional law conditioned on recorded values of variables
    that are not themselves intervened on (its operation is ``conditional_intervention``).

    Raises:
        ObservationQueryRefusal: an unknown variable or level; a variable both recorded and
            intervened on, or a measured signal on an intervened variable
            (``observation_query.mixed_conditioning_and_intervention``); a linear-Gaussian
            composition (use :func:`condition_on_values`).
    """
    wire = {
        "operation": "intervention",
        "outcome": _name(outcome, "outcome"),
        "conditioning": _slots(given),
        "interventions": _assignment(interventions, "interventions"),
    }
    return _claim(
        _native.observation_query_observe(
            _handle(composition), _dumps(wire), cancel=_cancel(execution)
        )
    )


def condition_versus_intervene(
    composition: Any,
    outcome: str,
    assignment: Mapping[str, Any],
    *,
    execution: Execution | None = None,
) -> ObservationClaim:
    """Both laws of one assignment from one model, never substituted for each other."""
    return _claim(
        _native.observation_query_pair(
            _handle(composition),
            _name(outcome, "outcome"),
            _dumps(_assignment(assignment, "assignment")),
            cancel=_cancel(execution),
        )
    )


def _real_assignment(values: Mapping[str, Any] | None, what: str) -> list[list[Any]]:
    if values is None:
        return []
    if not isinstance(values, Mapping):
        raise CausalTypeError(f"{what} must be a mapping of variable to real value")
    return [[_name(v, f"{what} variable"), _number(x, f"{what} value")] for v, x in values.items()]


def condition_on_values(
    composition: Any,
    outcome: str,
    observed: Mapping[str, float] | None = None,
    *,
    interventions: Mapping[str, float] | None = None,
    execution: Execution | None = None,
) -> ObservationClaim:
    """``P(outcome | observed values)`` or ``P(outcome | do(...), observed values)`` on a
    linear-Gaussian composition.

    ``observed`` and ``interventions`` map variables to typed real values. The claim carries the
    conditional mean and variance of the outcome (:attr:`ObservationClaim.gaussian`), computed by
    the Schur complement of the observed block of the (possibly intervened) joint law, and the
    log density of the observed values. A variable cannot be both observed and intervened on.

    Raises:
        ObservationQueryRefusal: a non-finite value, a repeated or assigned outcome, a variable
            both observed and intervened on, observed values of singular covariance, or a finite
            composition (use :func:`condition_on`).
    """
    wire: dict[str, Any] = {
        "operation": "intervention" if interventions else "conditioning",
        "outcome": _name(outcome, "outcome"),
        "conditioning": [],
        "interventions": [],
        "continuous": {
            "observed": _real_assignment(observed, "observed"),
            "interventions": _real_assignment(interventions, "interventions"),
        },
    }
    return _claim(
        _native.observation_query_observe(
            _handle(composition), _dumps(wire), cancel=_cancel(execution)
        )
    )


# ------------------------------------------------------------ aggregate and interval evidence


@dataclass(frozen=True, slots=True)
class Aggregate:
    """A named linear combination of model variables: ``sum_j weight_j * variable_j``.

    A sum, a mean and a single variable are all of this form; the periods are the variables the
    caller names, in the order it names them. Build one with :meth:`sum`, :meth:`mean`,
    :meth:`of_variable` or directly from ``terms`` (variable to non-zero weight).
    """

    name: str
    terms: Mapping[str, float]

    @classmethod
    def sum(cls, name: str, variables: Sequence[str]) -> Aggregate:
        """The sum of ``variables`` under ``name``."""
        return cls(name, {v: 1.0 for v in variables})

    @classmethod
    def mean(cls, name: str, variables: Sequence[str]) -> Aggregate:
        """The mean of ``variables`` under ``name``: every weight is ``1 / len(variables)``."""
        weight = 1.0 / max(len(variables), 1)
        return cls(name, {v: weight for v in variables})

    @classmethod
    def of_variable(cls, variable: str) -> Aggregate:
        """The single variable ``variable``, named by it."""
        return cls(variable, {variable: 1.0})

    def _wire(self, kind: str) -> dict[str, Any]:
        if not isinstance(self.terms, Mapping):
            raise CausalTypeError("an aggregate's terms must map variable to weight")
        return {
            "kind": kind,
            "name": _name(self.name, "aggregate name"),
            "terms": [
                [_name(v, "aggregate variable"), _number(w, "aggregate weight")]
                for v, w in self.terms.items()
            ],
        }


@dataclass(frozen=True, slots=True)
class AggregateValue:
    """Evidence that ``aggregate`` was recorded at ``value``.

    ``noise_variance`` is the variance of the recording error: ``None`` states an exact
    recording (the law is then conditioned exactly), a positive variance a noisy one.
    """

    aggregate: Aggregate
    value: float
    noise_variance: float | None = None

    def to_wire(self) -> dict[str, Any]:
        wire = self.aggregate._wire("value")
        wire["value"] = _number(self.value, "aggregate value")
        wire["noise_variance"] = (
            None
            if self.noise_variance is None
            else _number(self.noise_variance, "noise_variance")
        )
        return wire


@dataclass(frozen=True, slots=True)
class AggregateInterval:
    """Evidence that ``aggregate`` lies in ``[lower, upper]``; ``None`` leaves a side open.

    Interval evidence is applied to draws, so the request must also give ``sampling``.
    """

    aggregate: Aggregate
    lower: float | None = None
    upper: float | None = None

    def to_wire(self) -> dict[str, Any]:
        def bound(value: float | None, what: str) -> float | None:
            if value is None or (isinstance(value, float) and math.isinf(value)):
                return None
            return _number(value, what)

        wire = self.aggregate._wire("interval")
        wire["lower"] = bound(self.lower, "lower")
        wire["upper"] = bound(self.upper, "upper")
        return wire


@dataclass(frozen=True, slots=True)
class AggregateSampling:
    """The draws interval evidence is applied to: how many, and the seed of their stream.

    Neither enters the identity of the conditional law.
    """

    draws: int
    seed: int = 0


@dataclass(frozen=True, slots=True)
class ExactConditioning:
    """The exact step of a Gaussian conditional law: rank and evidence log density."""

    rank: int
    log_evidence_density: float


@dataclass(frozen=True, slots=True)
class DrawEvidence:
    """What the last evidence weight of a sampled law estimates.

    ``kind`` is ``probability`` (interval evidence: the weighted fraction of draws satisfying
    it, with its binomial ``standard_error``) or ``log_marginal_likelihood`` (value evidence with
    declared noise; no standard error).
    """

    kind: str
    estimate: float
    standard_error: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ConditionalLaw:
    """The conditional joint law of every variable of a claim, with its own identity.

    ``form`` is ``gaussian`` (exact values: :attr:`mean` and :attr:`covariance` are declared by
    the model and :meth:`cdf` answers) or ``draws`` (interval evidence: weighted draws in
    :attr:`values` and :attr:`weights`; every statement from them is empirical with its Monte
    Carlo standard error, and :meth:`cdf` is refused because a draw set declares none).
    ``identity`` derives from the conditioned law and the evidence, not from the draw count or the
    seed. Rows of :attr:`values` are one joint realization under :attr:`alignment_digest` only.
    """

    identity: str
    base_identity: str
    variables: tuple[str, ...]
    outcome: str | None
    form: str
    exact: ExactConditioning | None
    mean: np.ndarray | None
    covariance: np.ndarray | None
    values: np.ndarray | None
    weights: np.ndarray | None
    alignment_digest: str | None
    effective_sample_size: float | None
    evidence: DrawEvidence | None
    empirical_means: np.ndarray | None
    standard_errors: np.ndarray | None
    _artifact_bytes: bytes = field(repr=False, default=b"")

    @property
    def draws(self) -> int:
        """Number of draws of a draw-set law (``0`` for a Gaussian law)."""
        return 0 if self.values is None else int(self.values.shape[0])

    def _index(self, variable: str) -> int:
        try:
            return self.variables.index(variable)
        except ValueError:
            raise CausalValueError(f"the law has no variable `{variable}`") from None

    def moments(self, variable: str | None = None) -> tuple[float, float]:
        """``(mean, variance)`` of one variable (default: the outcome).

        Declared for a Gaussian law; the weighted draws' estimates for a draw set.
        """
        name = variable if variable is not None else self.outcome
        if name is None:
            raise CausalValueError("name the variable: the law records no outcome")
        index = self._index(name)
        if self.mean is not None and self.covariance is not None:
            return float(self.mean[index]), float(self.covariance[index, index])
        assert self.values is not None and self.weights is not None
        column = self.values[:, index]
        mean = float(np.dot(self.weights, column))
        return mean, float(np.dot(self.weights, (column - mean) ** 2))

    def empirical_mean(self, variable: str) -> tuple[float, float]:
        """``(estimate, Monte Carlo standard error)`` of one variable of a draw-set law."""
        index = self._index(variable)
        if self.empirical_means is None or self.standard_errors is None:
            raise CausalValueError("the law is declared Gaussian: read its mean directly")
        return float(self.empirical_means[index]), float(self.standard_errors[index])

    def cdf(self, variable: str, t: float) -> float:
        """``P(variable <= t)`` of a Gaussian conditional law.

        Raises:
            CausalUnsupportedError: a draw-set law declares no CDF.
        """
        self._index(variable)
        return float(
            _unwrap(
                _native.observation_query_conditional_cdf(
                    self._artifact_bytes, variable, _number(t, "t")
                )
            )
        )


def _conditional_law(result: Mapping[str, Any], artifact: bytes) -> ConditionalLaw:
    wire = result["law"]
    variables = tuple(str(v) for v in result["variables"])
    exact = result.get("exact")
    gaussian = wire["kind"] == "gaussian"
    evidence = None if gaussian else wire["evidence"]

    def array(key: str) -> np.ndarray | None:
        if gaussian and key not in ("mean", "covariance"):
            return None
        if not gaussian and key in ("mean", "covariance"):
            return None
        out = np.array(wire[key], dtype=np.float64)
        out.setflags(write=False)
        return out

    return ConditionalLaw(
        identity=str(result["law_identity"]),
        base_identity=str(result["base_law_identity"]),
        variables=variables,
        outcome=result.get("outcome"),
        form=str(wire["kind"]),
        exact=None
        if exact is None
        else ExactConditioning(int(exact["rank"]), float(exact["log_evidence_density"])),
        mean=array("mean"),
        covariance=array("covariance"),
        values=array("values"),
        weights=array("weights"),
        alignment_digest=None if gaussian else str(wire["alignment_digest"]),
        effective_sample_size=None if gaussian else float(wire["effective_sample_size"]),
        evidence=None
        if evidence is None
        else DrawEvidence(
            kind=str(evidence["kind"]),
            estimate=float(evidence["estimate"]),
            standard_error=evidence.get("standard_error"),
        ),
        empirical_means=array("means"),
        standard_errors=array("standard_errors"),
        _artifact_bytes=artifact,
    )


def condition_on_aggregates(
    composition: Any,
    outcome: str,
    evidence: Sequence[AggregateValue | AggregateInterval] = (),
    *,
    observed: Mapping[str, float] | None = None,
    interventions: Mapping[str, float] | None = None,
    sampling: AggregateSampling | None = None,
    execution: Execution | None = None,
) -> ObservationClaim:
    """The conditional joint law of a linear-Gaussian composition given aggregate evidence.

    ``evidence`` holds :class:`AggregateValue` (a sum, mean or weighted combination recorded at a
    value, exactly or with a noise variance) and :class:`AggregateInterval` items; ``observed``
    holds single variables recorded exactly and ``interventions`` those set by ``do(...)``.
    Exact values give a Gaussian law on the declared-model basis. Interval evidence needs
    ``sampling`` and gives weighted draws: every statement from them is empirical, with its Monte
    Carlo standard error. The claim's :attr:`ObservationClaim.conditional_law` carries the law and
    its identity; the claim is a replayable artifact
    (:func:`consume_observation_query_artifact`).

    Raises:
        ObservationQueryRefusal: a finite composition; blank, duplicate, unknown or inconsistent
            evidence; an empty interval; interval evidence without ``sampling``; evidence of
            probability zero or no draw satisfying it; inadmissible work or memory.
    """
    items = []
    for item in evidence:
        if not isinstance(item, (AggregateValue, AggregateInterval)):
            raise CausalTypeError("evidence must hold AggregateValue and AggregateInterval items")
        items.append(item.to_wire())
    if sampling is not None and not isinstance(sampling, AggregateSampling):
        raise CausalTypeError("sampling must be an AggregateSampling")
    wire = {
        "outcome": _name(outcome, "outcome"),
        "interventions": _real_assignment(interventions, "interventions"),
        "observed": _real_assignment(observed, "observed"),
        "aggregates": items,
        "sampling": None
        if sampling is None
        else {"draws": _count(sampling.draws, "draws"), "seed": _count(sampling.seed, "seed")},
    }
    policy = resolve_execution(execution)
    return _claim(
        policy._call(
            _native.observation_query_observe_aggregates,
            _handle(composition),
            _dumps(wire),
            **native_controls(policy, cancel="cancel", memory="memory_limit_bytes"),
        )
    )


@dataclass(frozen=True, slots=True)
class RegressionData:
    """The data a linear-Gaussian mechanism was fitted from, retained for redraw.

    ``y`` is the mechanism's variable and ``parents`` maps each declared parent to its column,
    all of the same length; the regression has an intercept. The parents must be exactly the
    mechanism's declared parents.
    """

    variable: str
    y: Sequence[float]
    parents: Mapping[str, Sequence[float]] = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "regression",
            "variable": _name(self.variable, "variable"),
            "y": [_number(v, "y") for v in self.y],
            "parents": {
                _name(name, "parent"): [_number(v, "parent value") for v in column]
                for name, column in self.parents.items()
            },
        }


@dataclass(frozen=True, slots=True)
class CountData:
    """The counts a finite mechanism was fitted from, retained for redraw.

    ``rows`` holds one ``(parent configuration, level counts)`` pair per parent configuration of
    the mechanism's table: a mapping of parent to level and a mapping of level to count.
    """

    variable: str
    rows: Sequence[tuple[Mapping[str, str], Mapping[str, int]]]

    def to_wire(self) -> dict[str, Any]:
        return {
            "kind": "counts",
            "variable": _name(self.variable, "variable"),
            "rows": [
                [
                    [[_name(p, "parent"), str(level)] for p, level in config.items()],
                    [[str(level), _count(n, "count")] for level, n in counts.items()],
                ]
                for config, counts in self.rows
            ],
        }


@dataclass(frozen=True, slots=True)
class RedrawPrior:
    """Priors of the redraw: every parameter is finite and positive.

    ``dirichlet_alpha`` is added to every table count; ``coefficient_precision`` is the prior
    precision of each regression coefficient relative to the error variance; ``variance_shape``
    and ``variance_scale`` are the Inverse-Gamma prior of the error variance. The defaults are
    weak (a uniform Dirichlet, near-flat coefficients, a near-Jeffreys variance).
    """

    dirichlet_alpha: float = 1.0
    coefficient_precision: float = 1e-6
    variance_shape: float = 1e-3
    variance_scale: float = 1e-3

    def to_wire(self) -> dict[str, float]:
        return {
            "dirichlet_alpha": _number(self.dirichlet_alpha, "dirichlet_alpha"),
            "coefficient_precision": _number(self.coefficient_precision, "coefficient_precision"),
            "variance_shape": _number(self.variance_shape, "variance_shape"),
            "variance_scale": _number(self.variance_scale, "variance_scale"),
        }


def parameter_uncertainty(
    composition: Any,
    outcome: str,
    *,
    retained: Sequence[RegressionData | CountData],
    given: Sequence[Slot] | Mapping[str, Any] | None = None,
    interventions: Mapping[str, Any] | None = None,
    observed_values: Mapping[str, float] | None = None,
    draws: int = 2000,
    prior: RedrawPrior | None = None,
    execution: Execution | None = None,
) -> ObservationClaim:
    """The parameter uncertainty of a conditional query, by retained-data redraw.

    The mechanisms named in ``retained`` have their parameters redrawn from their conjugate
    posterior (Normal-Inverse-Gamma for a regression, Dirichlet for a table); the other
    mechanisms stay at their declared numbers. The query is re-answered under each draw, and the
    result is aligned draws (:attr:`ObservationClaim.parameter_draws`): a conditional mean and
    variance for a linear-Gaussian composition (``observed_values`` and real-valued
    ``interventions``), or the probability of every outcome level for a finite one (``given``
    and level ``interventions``).

    Draws are exact posterior draws given the priors and carry no coverage statement; their
    spread is the labelled ``uncalibrated_spread``. A measured signal is not redrawn.

    Raises:
        ObservationQueryRefusal: the refusals of the underlying query; retained data that does
            not match the composition (or a mechanism with declared shared latents); a prior or a
            draw count outside its range; evidence of probability zero under a draw.
    """
    if not retained:
        raise CausalValueError("retained must name at least one mechanism's data")
    finite = getattr(composition, "family", None) == "tabular"
    request: dict[str, Any] = {
        "operation": "intervention" if interventions else "conditioning",
        "outcome": _name(outcome, "outcome"),
        "conditioning": _slots(given) if finite else [],
        "interventions": (
            _assignment(interventions, "interventions") if finite and interventions else []
        ),
    }
    if not finite:
        request["continuous"] = {
            "observed": _real_assignment(observed_values, "observed_values"),
            "interventions": _real_assignment(interventions, "interventions"),
        }
    uncertainty = {
        "retained": [item.to_wire() for item in retained],
        "prior": (prior or RedrawPrior()).to_wire(),
        "draws": _count(draws, "draws"),
        "seed": resolve_execution(execution).seed,
    }
    return _claim(
        _native.observation_query_observe_with_uncertainty(
            _handle(composition), _dumps(request), _dumps(uncertainty), cancel=_cancel(execution)
        )
    )


def threshold_crossing(
    composition: Any,
    outcome: str,
    outcome_level: str,
    signal: str,
    *,
    threshold: float,
    direction: str = "raise",
    background: Sequence[Slot] | Mapping[str, Any] | None = None,
    execution: Execution | None = None,
) -> ObservationClaim:
    """The observed levels of ``signal`` that move ``P(outcome = outcome_level)`` to a level.

    Raises:
        ObservationQueryRefusal: ``evidence_cannot_reach_level`` when no observed level crosses,
            with the most extreme conditional probability attained in ``supplied``.
    """
    wire = {
        "outcome": _name(outcome, "outcome"),
        "outcome_level": str(outcome_level),
        "signal": _name(signal, "signal"),
        "background": _slots(background),
        "threshold": _number(threshold, "threshold"),
        "direction": _choice(direction, "direction", _DIRECTIONS),
    }
    return _claim(
        _native.observation_query_threshold(
            _handle(composition), _dumps(wire), cancel=_cancel(execution)
        )
    )


# --------------------------------------------------------------------------- declared models


def finite_posterior(
    hypotheses: Sequence[str],
    prior: Sequence[float],
    observation_levels: Sequence[str],
    likelihood: Sequence[Sequence[float]],
    observations: Sequence[str],
    *,
    basis: str = "declared_model",
    execution: Execution | None = None,
) -> ObservationClaim:
    """Posterior of a declared finite hypothesis space after exchangeable observations.

    ``likelihood[h][o]`` is ``P(observation o | hypothesis h)``. ``basis`` states whether the
    prior and likelihood were written down (``declared_model``) or fitted to a sample
    (``sample_fitted``, a labelled point value).
    """
    rows = [[_number(p, "likelihood") for p in row] for row in likelihood]
    wire = {
        "hypotheses": [_name(h, "hypothesis") for h in hypotheses],
        "prior": [_number(p, "prior") for p in prior],
        "observation_levels": [_name(o, "observation level") for o in observation_levels],
        "likelihood": [p for row in rows for p in row],
    }
    return _claim(
        _native.observation_query_finite_posterior(
            _dumps(wire),
            [_name(o, "observation") for o in observations],
            _choice(basis, "basis", _BASES),
            cancel=_cancel(execution),
        )
    )


def conjugate_posterior(
    alpha: float,
    beta: float,
    *,
    successes: int,
    failures: int,
    basis: str = "declared_model",
    execution: Execution | None = None,
) -> ObservationClaim:
    """Beta-Bernoulli posterior and the predictive probability of the next success."""
    return _claim(
        _native.observation_query_conjugate_posterior(
            _number(alpha, "alpha"),
            _number(beta, "beta"),
            _count(successes, "successes"),
            _count(failures, "failures"),
            _choice(basis, "basis", _BASES),
            cancel=_cancel(execution),
        )
    )


def required_bayes_factor(
    prior: float, level: float, *, direction: str = "raise", execution: Execution | None = None
) -> ObservationClaim:
    """The Bayes factor that moves a probability from ``prior`` to ``level``."""
    return _claim(
        _native.observation_query_required_bayes_factor(
            _number(prior, "prior"),
            _number(level, "level"),
            _choice(direction, "direction", _DIRECTIONS),
            cancel=_cancel(execution),
        )
    )


def required_observations_binary_signal(
    prior: float,
    level: float,
    *,
    rate_given_hypothesis: float,
    rate_given_complement: float,
    direction: str = "raise",
    max_observations: int = 10_000,
    basis: str = "declared_model",
    execution: Execution | None = None,
) -> ObservationClaim:
    """The fewest conditionally independent readings of a binary signal that reach ``level``.

    Raises:
        ObservationQueryRefusal: ``evidence_cannot_reach_level`` when the signal does not move the
            probability that way or needs more than ``max_observations``; the reachable extremum
            is in ``supplied``.
    """
    return _claim(
        _native.observation_query_required_observations_binary(
            _number(prior, "prior"),
            _number(level, "level"),
            _choice(direction, "direction", _DIRECTIONS),
            _number(rate_given_hypothesis, "rate_given_hypothesis"),
            _number(rate_given_complement, "rate_given_complement"),
            _count(max_observations, "max_observations"),
            _choice(basis, "basis", _BASES),
            cancel=_cancel(execution),
        )
    )


def required_observations_conjugate(
    alpha: float,
    beta: float,
    level: float,
    *,
    direction: str = "raise",
    max_observations: int = 10_000,
    basis: str = "declared_model",
    execution: Execution | None = None,
) -> ObservationClaim:
    """The fewest consecutive successes (raise) or failures (lower) that reach a predictive level."""
    return _claim(
        _native.observation_query_required_observations_conjugate(
            _number(alpha, "alpha"),
            _number(beta, "beta"),
            _number(level, "level"),
            _choice(direction, "direction", _DIRECTIONS),
            _count(max_observations, "max_observations"),
            _choice(basis, "basis", _BASES),
            cancel=_cancel(execution),
        )
    )


# --------------------------------------------------------------------------- consume


@bind_mean_reading
@artifact_consumer(
    proof="observation_query.consume_observation_query_artifact: independent semantic consumer checks declarations, identities and stored result; recomputes the scientific result",
    replayable=True,
)
def consume_observation_query_artifact(
    artifact: bytes,
    expected_identity: str | None = None,
    *,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> ConsumedObservationClaim:
    """Independently consume an ``observation_query_v1`` artifact.

    Recomputes the identity, recompiles the premises under the coherence checker and replays the
    query to identical result bits. ``expected_identity`` is the identity the consumer holds
    independently of the bytes; with it a consistently resealed edit is refused.

    Raises:
        ObservationQueryRefusal: ``observation_query.artifact_refused`` for an identity that is
            not the stored or the retained one or a result that does not replay,
            ``observation_query.artifact_invalid`` for corrupt bytes, or the structured defects of
            premises that no longer compose.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.observation_query.consume_observation_query_artifact",
        "antecedent.observation_query.consume_observation_query_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    artifact = container_bytes(artifact)
    if not isinstance(artifact, (bytes, bytearray, memoryview)):
        raise CausalTypeError("artifact must be bytes")
    raw = _unwrap(
        _native.observation_query_consume(
            bytes(artifact), expected_identity, cancel=_cancel(execution)
        )
    )
    wire = json.loads(raw)
    claim = ObservationClaim(
        identity=wire["identity"],
        operation=wire["operation"],
        inference_basis=wire["inference_basis"],
        _artifact_bytes=bytes(artifact),
        _result=wire["result"],
    )
    return ConsumedObservationClaim(
        identity=wire["identity"],
        operation=wire["operation"],
        inference_basis=wire["inference_basis"],
        claim=claim,
    )


# ------------------------------------------------------------------ count-fitted tables


@dataclass(repr=False, frozen=True, slots=True)
class CountFittedObservation(ScientificResult):
    """A conditional probability computed from tables fitted to counts.

    The retained per-parent-configuration counts and the row count give every fitted
    conditional an independent Dirichlet posterior. :attr:`point` is the labelled value under
    the posterior-mean tables. :meth:`interval` returns the equal-tailed posterior interval as
    a measured scalar carrying its calibration status, or raises the typed
    refusal. A declared model's probability, by contrast, is exact and has no sampling
    interval (:meth:`ObservationClaim.interval`).
    """

    _source: bytes = field(repr=False)

    @property
    def point(self) -> float:
        """The probability under the posterior-mean tables (uniform Dirichlet prior)."""
        value, refusal = _native.count_fitted_observation_point(self._source)
        raise_refusal(refusal, ObservationQueryRefusal)
        if value is None:  # pragma: no cover - the native contract
            raise CausalValueError("the native point value returned neither value nor refusal")
        return float(value)

    @artifact_export
    def export(self) -> ExportedArtifact[ConsumedObservationClaim]:
        """The retained counts and question (canonical bytes)."""
        return artifact_from_receipt(self, self._source)

    def interval(
        self, *, level: float = 0.95, execution: Execution | None = None
    ) -> MeasuredInference:
        """The posterior interval at ``level``, annotated with its calibration status.

        Deprecated: :meth:`compiled_interval` runs the same measured consumer through the
        compiled ``CountFittedInterval`` program and returns the identical interval.

        A level, draw count or sample size the coverage grid did not measure is computed and
        reported with ``outside_measured_scope`` or ``not_measured``; calibration never withholds it.

        Raises:
            ObservationQueryRefusal: when the Monte Carlo error of an endpoint is large against
                the interval width (use more draws).
        """
        _deprecation.direct_path_deprecated(
            "antecedent.observation_query.CountFittedObservation.interval",
            "antecedent.observation_query.CountFittedObservation.compiled_interval(level=...)",
        )
        return self._direct_interval(level, execution)

    def calibrated_probability(
        self, *, level: float = 0.95, execution: Execution | None = None
    ) -> MeasuredInference:
        """The calibration claim of the posterior probability: the same measured interval.

        Deprecated: :meth:`compiled_interval` returns the identical interval through the
        compiled ``CountFittedInterval`` program.
        """
        _deprecation.direct_path_deprecated(
            "antecedent.observation_query.CountFittedObservation.calibrated_probability",
            "antecedent.observation_query.CountFittedObservation.compiled_interval(level=...)",
        )
        return self._direct_interval(level, execution)

    def compiled_interval(
        self, *, level: float = 0.95, execution: Execution | None = None
    ) -> MeasuredInference:
        """The posterior interval at ``level`` through the compiled ``CountFittedInterval`` program.

        The retained counts, question, prior, draw count and seed and the level are bound into a
        lowered program whose execution replays the source with the native measured consumer:
        the equal-tailed posterior interval of the fitted conditional probability, annotated
        with the calibration status of its construction (calibration never withholds it).

        Raises:
            ObservationQueryRefusal: when the Monte Carlo error of an endpoint is large against
                the interval width (use more draws).
        """
        measured, refusal = _native.count_fitted_observation_compiled_interval(
            self._source, _number(level, "level"), cancel=_cancel(execution)
        )
        raise_refusal(refusal, ObservationQueryRefusal)
        if measured is None:  # pragma: no cover - the native contract
            raise CausalValueError("the native interval returned neither result nor refusal")
        return MeasuredInference._from_native(measured)

    def _direct_interval(self, level: float, execution: Execution | None) -> MeasuredInference:
        measured, refusal = _native.count_fitted_observation_interval(
            self._source, _number(level, "level"), cancel=_cancel(execution)
        )
        raise_refusal(refusal, ObservationQueryRefusal)
        if measured is None:  # pragma: no cover - the native contract
            raise CausalValueError("the native interval returned neither result nor refusal")
        return MeasuredInference._from_native(measured)


def count_fitted_observation(
    levels: Mapping[str, Sequence[str]],
    *,
    parents: Mapping[str, Sequence[str]] | None = None,
    counts: Mapping[str, Sequence[int]] | None = None,
    declared: Mapping[str, Sequence[float]] | None = None,
    rows: int,
    target: str,
    target_level: str,
    evidence: Mapping[str, str] | None = None,
    draws: int | None = None,
    execution: Execution | None = None,
) -> CountFittedObservation:
    """Retain tables fitted to counts and ask ``P(target = target_level | evidence)``.

    ``levels`` maps each variable, in topological order, to its level names. ``counts[v]`` is
    the flattened count table of a fitted variable (rows are parent configurations with the
    first parent varying slowest, columns its levels); ``declared[v]`` is a fixed conditional
    (for example a measured signal with known sensitivity and specificity), flattened the same
    way. Every fitted variable must have been counted from the same ``rows`` complete rows.
    ``draws`` is the number of posterior draws (default 2000, the measured minimum; 1 to 100000 run); the
    interval reports the Monte Carlo error of its endpoints and is refused when it is large
    against the interval width, in which case use more draws.
    """
    parents = parents or {}
    counts = counts or {}
    declared = declared or {}
    order = list(levels)
    nodes = []
    for name in order:
        in_counts, in_declared = name in counts, name in declared
        if in_counts == in_declared:
            raise CausalValueError(f"{name}: give exactly one of counts= and declared=")
        nodes.append(
            {
                "name": _name(name, "variable"),
                "levels": [_name(level, "level") for level in levels[name]],
                "parents": [order.index(p) for p in parents.get(name, ())],
                "counts": [_count(c, "count") for c in counts[name]] if in_counts else None,
                "declared_bits": [_bits(p) for p in declared[name]] if in_declared else None,
            }
        )
    source, refusal = _native.count_fitted_observation_build(
        _dumps(nodes),
        _count(rows, "rows"),
        _name(target, "target"),
        _name(target_level, "target_level"),
        _dumps([[k, v] for k, v in (evidence or {}).items()]),
        resolve_execution(execution).seed,
        None if draws is None else _count(draws, "draws"),
    )
    raise_refusal(refusal, ObservationQueryRefusal)
    if source is None:  # pragma: no cover - the native contract
        raise CausalValueError("the native builder returned neither a source nor a refusal")
    return CountFittedObservation(bytes(source))
