"""Checked incremental update of a retained likelihood state, with measured work.

A session keeps the likelihood state of a hierarchical normal (partial pooling) model or of a
Bayesian logistic or Poisson regression. New observations extend it without refitting:

* ``HierarchicalNormal`` keeps per-group sufficient statistics. An update adds the new
  observations and recomputes the group, grand-mean and between-group posteriors in closed form,
  so it equals batch recomputation over every observation absorbed.
* ``ReweightedGlm`` keeps draws from the Laplace approximation of the first fit, weighted
  against the exact posterior. An update multiplies each weight by the likelihood of the new
  observations: it equals batch recomputation at the same draws and a refit within Monte Carlo
  error, and it is refused with ``recalc.update_requires_refit`` when the effective sample size
  falls below ``min_ess_fraction`` of the draws.

An update is checked: the new observation identities must be disjoint from those absorbed, and
the model assumptions, prior and evidence lineage must be the ones the state was built under.
Each break is a typed refusal that leaves the session as it was. Starting again with changed
inputs is the refit. The receipt counts one retained-state solve for an update and no
identification; ``UpdateResult.ledger_observations`` gives the absorbed identities for the
evidence ledger, which refuses a source that re-enters them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from . import _native
from ._refusal import raise_refusal
from .errors import (
    CausalSerializationError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from .evidence_ledger import rows as _ledger_rows
from .execution import Execution
from .outcomes import outcome_operation
from .recalc import (
    Decision,
    RecalcPlan,
    RecalcReceipt,
    Utility,
    _execution,
    _native_controls,
    _refusal_type,
)
from .recalc_bayesian import PosteriorSummary
from .recalc_static import _Session


@dataclass(frozen=True, slots=True)
class HierarchicalNormal:
    """Partial pooling of group means with known within-group variance.

    ``y_gi ~ N(theta_g, within_variance)``, ``theta_g ~ N(mu, tau**2)``, a normal prior
    ``grand_mean_prior = (mean, variance)`` on ``mu`` (``None`` is flat) and a finite prior on
    ``tau`` given by ``tau_support`` and ``tau_probabilities``. ``target`` names the group whose
    effect the law summarizes; ``None`` summarizes the grand mean.
    """

    within_variance: float
    tau_support: Sequence[float]
    tau_probabilities: Sequence[float]
    grand_mean_prior: tuple[float, float] | None = None
    target: str | None = None

    def _wire(self) -> dict[str, Any]:
        return {
            "family": "hierarchical_normal",
            "within_variance": float(self.within_variance),
            "grand_mean_prior": None
            if self.grand_mean_prior is None
            else [float(self.grand_mean_prior[0]), float(self.grand_mean_prior[1])],
            "tau_support": [float(t) for t in self.tau_support],
            "tau_probabilities": [float(p) for p in self.tau_probabilities],
            "group_target": self.target,
        }


@dataclass(frozen=True, slots=True)
class ReweightedGlm:
    """Bayesian logistic or Poisson regression kept as importance-weighted draws.

    Independent normal priors ``N(prior_mean[j], prior_variance[j])`` on the coefficients; the
    design rows include the intercept. ``target`` is the coefficient the law summarizes.
    ``n_draws`` and ``min_ess_fraction`` are sent only when set; the engine supplies its own
    values otherwise.
    """

    family: Literal["logistic", "poisson"]
    prior_mean: Sequence[float]
    prior_variance: Sequence[float]
    n_draws: int | None = None
    min_ess_fraction: float | None = None
    target: int = 0

    def _wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "family": "reweighted_glm",
            "glm_family": self.family,
            "prior_mean": [float(v) for v in self.prior_mean],
            "prior_variance": [float(v) for v in self.prior_variance],
            "coefficient_target": int(self.target),
        }
        # The engine owns the defaults; a value the caller did not set is left out of the request.
        if self.n_draws is not None:
            wire["n_draws"] = int(self.n_draws)
        if self.min_ess_fraction is not None:
            wire["min_ess_fraction"] = float(self.min_ess_fraction)
        return wire


@dataclass(frozen=True, slots=True)
class GroupedObservations:
    """Grouped values, one identity per observation."""

    ids: Sequence[int]
    groups: Sequence[str]
    values: Sequence[float]

    def _wire(self) -> dict[str, Any]:
        return {
            "ids": [int(i) for i in self.ids],
            "groups": [str(g) for g in self.groups],
            "values": [float(v) for v in self.values],
        }


@dataclass(frozen=True, slots=True)
class GlmObservations:
    """Design rows (intercept included) and outcomes, one identity per observation."""

    ids: Sequence[int]
    design: Sequence[Sequence[float]]
    outcomes: Sequence[float]

    def _wire(self) -> dict[str, Any]:
        return {
            "ids": [int(i) for i in self.ids],
            "design": [[float(v) for v in row] for row in self.design],
            "outcomes": [float(v) for v in self.outcomes],
        }


@dataclass(frozen=True, slots=True)
class UpdateRequest:
    """One start or update of a retained likelihood state.

    ``step="start"`` builds the state from ``observations`` (with a state already retained it is
    a refit from these observations alone); ``step="append"`` adds the observations to the
    retained state, which requires new identities, the same ``model`` and the same ``lineage``.
    """

    model: HierarchicalNormal | ReweightedGlm
    lineage: str
    observations: GroupedObservations | GlmObservations
    utility: Utility
    step: Literal["start", "append"] = "start"
    summary: PosteriorSummary = field(default_factory=PosteriorSummary)

    def _spec(self) -> str:
        if not isinstance(self.model, (HierarchicalNormal, ReweightedGlm)):
            raise CausalTypeError("model must be a HierarchicalNormal or ReweightedGlm")
        if not isinstance(self.observations, (GroupedObservations, GlmObservations)):
            raise CausalTypeError("observations must be GroupedObservations or GlmObservations")
        if not isinstance(self.lineage, str) or not self.lineage.strip():
            raise CausalValueError("lineage must be a nonempty string")
        if self.step not in ("start", "append"):
            raise CausalValueError("step must be 'start' or 'append'")
        return json.dumps(
            {
                **self.model._wire(),
                **self.observations._wire(),
                "lineage": self.lineage,
                "step": self.step,
                "lower_probability": self.summary.lower_probability,
                "upper_probability": self.summary.upper_probability,
                "threshold": self.summary.threshold,
                "benefit_per_unit": self.utility.benefit_per_unit,
                "cost": self.utility.cost,
            },
            allow_nan=False,
        )


@dataclass(frozen=True, slots=True)
class UpdateLaw:
    """The target posterior: moments always; quantiles and weights for reweighted draws.

    ``kind`` is ``exact_mixture`` (the closed-form mixture over the between-group scale, with
    ``support_points``) or ``weighted_draws`` (``draws``, ``effective_sample_size`` and the
    weighted ``lower_quantile``, ``upper_quantile`` and ``probability_below``).
    """

    kind: Literal["exact_mixture", "weighted_draws"]
    mean: float
    standard_deviation: float
    support_points: int | None = None
    lower_quantile: float | None = None
    upper_quantile: float | None = None
    probability_below: float | None = None
    draws: int | None = None
    effective_sample_size: float | None = None


@dataclass(frozen=True, slots=True)
class UpdateWork:
    """What a call did to the retained state."""

    observations_absorbed: int
    observations_total: int
    refit: bool


@dataclass(frozen=True, slots=True)
class UpdateResult:
    """Plan, measured receipt, target posterior, decision and the absorbed identities."""

    plan: RecalcPlan
    receipt: RecalcReceipt
    law: UpdateLaw
    decision: Decision
    work: UpdateWork
    lineage: str
    observation_ids: tuple[int, ...]

    def ledger_observations(self) -> tuple[tuple[str, int | str | bytes], ...]:
        """Absorbed identities as evidence-ledger row identities under this lineage.

        Declaring them as a source makes the ledger refuse a second source that re-enters any
        of them.
        """
        return _ledger_rows(self.lineage, self.observation_ids)


def _result(payload: tuple[str | None, bytes | None, str | None], lineage: str) -> UpdateResult:
    result, artifact, error = payload
    raise_refusal(error, _refusal_type)
    if result is None or artifact is None:
        raise CausalSerializationError("incremental update native execution returned no result")
    wire = json.loads(result)
    return UpdateResult(
        RecalcPlan.from_wire(wire["plan"]),
        RecalcReceipt._from_wire(wire["receipt"], wire["plan"], artifact, loaded=False),
        UpdateLaw(**wire["law"]),
        Decision(**wire["decision"]),
        UpdateWork(**wire["work"]),
        lineage,
        tuple(int(i) for i in wire["observation_ids"]),
    )


class UpdateSession(_Session):
    """Retained hierarchical normal or reweighted GLM likelihood state."""

    __slots__ = ()

    _standing_kind = "incremental"

    @staticmethod
    def _native_type() -> Any:
        return _native.UpdateSessionHandle

    @property
    def observation_ids(self) -> tuple[int, ...] | None:
        """Identities of every absorbed observation, or ``None`` without a retained state."""
        ids = self._handle.observation_ids()
        return None if ids is None else tuple(ids)

    def check_against_batch(self) -> None:
        """Verify the retained state against batch recomputation from its observations.

        Raises the typed refusal for the first disagreement.
        """
        raise_refusal(self._handle.check_against_batch(), _refusal_type)

    def export(self, *, execution: Execution | None = None) -> Any:
        raise CausalUnsupportedError(
            "an incremental update session holds a likelihood state, not a result artifact; "
            "export the receipt of an update instead",
            reason_code="route_not_supported",
        )

    @outcome_operation
    def execute(
        self,
        request: UpdateRequest,
        *,
        execution: Execution | None = None,
    ) -> UpdateResult:
        """Start or extend the retained state under the execution's limits and cancellation.

        A refused update (reused observation identities, a changed model or lineage, degenerate
        reweighting, no retained state) raises its typed refusal and leaves the session as it
        was.
        """
        if not isinstance(request, UpdateRequest):
            raise CausalTypeError("request must be an UpdateRequest")
        run = _execution(execution)
        return _result(
            run._call(self._handle.execute, request._spec(), **_native_controls(run)),
            request.lineage,
        )


__all__ = [
    "GlmObservations",
    "GroupedObservations",
    "HierarchicalNormal",
    "ReweightedGlm",
    "UpdateLaw",
    "UpdateRequest",
    "UpdateResult",
    "UpdateSession",
    "UpdateWork",
]
