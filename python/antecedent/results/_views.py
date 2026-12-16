"""Result view dataclasses returned by :mod:`antecedent.estimation`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, PrivateAttr

from .._columns import coerce_fields
from .._posterior_row import PosteriorRowEstimate
from ..policy import DoublyRobustPolicyEvaluation
from ..survival import CumulativeIncidenceEstimate, SurvivalEstimate

if TYPE_CHECKING:
    from .._native import (
        AnomalyScores,
        ChangeAttributionResult,
        ScoreInferenceSection,
        ScoreTableSection,
        ValidationFailureSection,
    )
    from ..interference import InterferenceEstimate
    from ..transport._impl import TransportOverlapReport
else:
    AnomalyScores = Any
    ChangeAttributionResult = Any
    ScoreInferenceSection = Any
    ScoreTableSection = Any
    ValidationFailureSection = Any
    InterferenceEstimate = Any
    TransportOverlapReport = Any

from .._verdict import describe_status, verdict_for
from ._execution import ResultAPI
from ._format import fmt_float, fmt_pct, fmt_se
from ._report import ResultModel
from ._slots import (
    ReasoningSlots,
    describe_limitation,
    display_mass,
    mass_limitation,
)

__all__ = [
    "IdentificationView",
    "MediationView",
    "TemporalMediationSliceView",
    "TemporalMediationGridView",
    "ProbabilityIntervalView",
    "DistributionAtomView",
    "EstimateView",
    "ConflictSummaryView",
    "PosteriorView",
    "EffectEnvelope",
    "PredictiveCheckReport",
    "PriorSensitivityReport",
    "RefutationReport",
    "ValidationView",
    "PerformanceView",
    "PlanView",
    "PhysicalPlanView",
    "MissingVariableView",
    "DropReasonView",
    "GroupAccountingView",
    "RowAccountingView",
    "ImputationWaldView",
    "ImputationExtraView",
    "ImputationVectorView",
    "ImputationView",
    "MissingDataView",
    "AnalysisResult",
]


class IdentificationView(ResultModel):
    """The identification section of an :class:`AnalysisResult`.

    * ``status`` -- the engine's identification status, for example
      ``"NonparametricallyIdentified"``, ``"PartiallyIdentified"`` or ``"NotIdentified"``.
      ``bool(view)`` is ``True`` exactly when it reads as identified.
    * ``method`` -- the identification method used.
    * ``adjustment_set`` -- the adjustment variables, when the method adjusts.
    * ``assumption_count`` / ``derivation_step_count`` -- sizes of the certificate.
    * ``horizon_adjustment_sets`` -- one adjustment set per horizon of a temporal query, or
      ``None``.
    """

    status: str
    method: str
    adjustment_set: Sequence[str]
    assumption_count: int
    derivation_step_count: int
    horizon_adjustment_sets: tuple[tuple[str, ...], ...] | None = None

    def __bool__(self) -> bool:
        """``True`` when the single verdict table reports identified."""
        return verdict_for(self.status) == "identified"

    def __repr__(self) -> str:
        verdict = describe_status(self.status)
        adjustment = f" adjustment_set={self.adjustment_set!r}" if self.adjustment_set else ""
        return f"<IdentificationView {verdict} method={self.method!r}{adjustment}>"


class MediationView(ResultModel):
    """Total, natural direct and mediated (indirect) effects of a mediation analysis."""

    total: float | None
    direct: float | None
    mediated: float | None

    def __repr__(self) -> str:
        return (
            f"<MediationView total={fmt_float(self.total)} "
            f"direct={fmt_float(self.direct)} mediated={fmt_float(self.mediated)}>"
        )


class TemporalMediationSliceView(ResultModel):
    """One independently identified temporal mediation horizon."""

    horizon: int
    identification_status: str
    method: str
    adjustment: tuple[tuple[int, int], ...]
    effect: float
    total: float | None
    direct: float | None
    mediated: float | None
    uncertainty_kind: str
    standard_deviation: float | None = None
    q025: float | None = None
    q975: float | None = None
    identified_lower: float | None = None
    identified_upper: float | None = None


class TemporalMediationGridView(ResultModel):
    """Horizon-indexed decompositions; never an implicit joint posterior."""

    slices: tuple[TemporalMediationSliceView, ...]
    joint_posterior: bool = False

    def __len__(self) -> int:
        return len(self.slices)

    def __iter__(self) -> Iterator[TemporalMediationSliceView]:  # type: ignore[override]
        return iter(self.slices)


class ProbabilityIntervalView(ResultModel):
    """Bounded interval for one interventional probability.

    Frequentist distribution cells publish a logit-scale delta-method interval
    from the bootstrap SE, so both bounds lie in ``[0, 1]``. When the plug-in
    probability is exactly 0 or 1 (or the bootstrap failed) no interval exists:
    ``lower``/``upper``/``level`` are ``None`` and ``unavailable`` names why.
    Do not rebuild one as ``probability ± z * se``; that can leave ``[0, 1]``.
    """

    level: float | None
    lower: float | None
    upper: float | None
    unavailable: str | None = None

    @property
    def bounds(self) -> tuple[float, float] | None:
        """``(lower, upper)``, or ``None`` when no interval could be formed."""
        if self.lower is None or self.upper is None:
            return None
        return (self.lower, self.upper)

    def __repr__(self) -> str:
        return f"<ProbabilityIntervalView {fmt_probability_interval(self)}>"


def fmt_probability_interval(interval: ProbabilityIntervalView) -> str:
    """``ci95=[lo, hi]`` or ``ci=unavailable (reason)``."""
    bounds = interval.bounds
    if bounds is None or interval.level is None:
        return f"ci=unavailable ({interval.unavailable or 'unknown'})"
    return f"ci{round(interval.level * 100)}=[{fmt_float(bounds[0])}, {fmt_float(bounds[1])}]"


class DistributionAtomView(ResultModel):
    """One interventional-distribution atom ``P(outcomes | do(x)[, conditioning])``."""

    outcomes: tuple[tuple[str, float | None], ...]
    conditioning: tuple[tuple[str, float | None], ...]
    probability: float
    se_bootstrap: float | None = None
    interval: ProbabilityIntervalView | None = None

    def __repr__(self) -> str:
        cells = ", ".join(f"{name}={fmt_float(value)}" for name, value in self.outcomes)
        given = ", ".join(f"{name}={fmt_float(value)}" for name, value in self.conditioning)
        label = f"P({cells} | {given})" if given else f"P({cells})"
        parts = [f"{label}={fmt_float(self.probability)}"]
        if self.interval is not None:
            parts.append(fmt_probability_interval(self.interval))
        return f"<DistributionAtomView {' '.join(parts)}>"


class PenalizedFallback(ResultModel):
    """A declared GLM-to-penalized propensity fallback that ran.

    ``stage``, ``fold``, ``reason`` and ``message`` record the failed GLM propensity fit
    (``reason`` is ``separated``, ``non_converged``, ``boundary_saturated``,
    ``rank_deficient`` or ``fit_failed``); ``destination`` is the canonical key of the
    penalized route that produced the result. The result's claim is the destination's.
    """

    stage: str
    fold: int
    reason: str
    message: str
    destination: str


class PenalizedFoldSupport(ResultModel):
    """Covariates a lasso propensity kept on one cross-fit fold's training rows."""

    fold: int
    names: tuple[str, ...]


class ReplicatePenalties(ResultModel):
    """Penalties the refit bootstrap selected in one successful replicate (one per fold)."""

    replicate: int
    lambdas: tuple[float, ...]


class RefitBootstrapReport(ResultModel):
    """What the refit bootstrap of a penalized propensity did beside its scalar SE.

    Every replicate resamples the units and repeats the fold plan, the penalty (and lasso
    support) selection and all nuisance fits. ``se`` equals ``EstimateView.se_bootstrap``;
    ``influence_se`` is the cross-fitted influence-function SE of the out-of-fold scores,
    for comparison. ``uncertainty_kind`` names the construction; neither SE states a
    coverage (the calibration suite measures it).
    """

    uncertainty_kind: str
    se: float | None
    replicates_requested: int
    replicates_ok: int
    replicates_failed: int
    cancelled: bool
    replicate_penalties: tuple[ReplicatePenalties, ...]
    influence_se: float


class SamplingWeightsView(ResultModel):
    """What declared sampling weights did to an analysis.

    ``rows_used`` rows with positive weight were analysed; ``zero_weight_rows`` further rows
    passed every other selection but had weight zero and were excluded (counted here, never
    silently dropped). ``effective_sample_size`` is the Kish size ``(sum w)^2 / sum w^2`` of
    the rows used, and ``design_effect`` the factor ``rows_used / effective_sample_size`` by
    which unequal weights inflate the variance of a mean. ``weight_sum`` is the sum of the
    declared weights of the rows used, before normalization; it is not read as a population
    size. Estimates, standard errors and intervals depend on the weights only through their
    ratios (they are normalized to mean one). The estimate speaks for ``target_population``.
    """

    rows_used: int
    zero_weight_rows: int
    effective_sample_size: float
    weight_sum: float
    target_population: str = "the weighted population the declared sampling weights represent"

    @property
    def design_effect(self) -> float:
        """Kish design effect: ``rows_used / effective_sample_size``."""
        return self.rows_used / self.effective_sample_size


class CounterfactualContrastView(ResultModel):
    """One outcome's unit-level contrast of a multi-outcome or joint-baseline counterfactual.

    The fields are those the single-outcome result publishes on ``AnalysisResult``
    (``unit_effects``, ``unit_effect_intervals``, ``unit_extrapolative``) with the
    mean effect and its standard error, for the named ``outcome``.
    """

    outcome: str
    mean_effect: float
    standard_error: float | None = None
    unit_effects: Sequence[float]
    unit_effect_intervals: Sequence[tuple[float, float]] | None = None
    unit_extrapolative: Sequence[bool] | None = None
    unit_effects_homogeneous: bool = False


class PublishedIntervalView(ResultModel):
    """The interval a declared construction published, and what it assumes.

    ``construction`` names the declared interval construction (``population_linear``,
    ``population_linear_atc``, ``population_score`` or ``population_linear_score``);
    ``lower`` and ``upper`` are its endpoints at the nominal ``level``, and ``statement`` says
    what the construction assumes. The endpoints are the construction's own: they are not
    ``ate`` plus or minus a multiple of the standard error.
    """

    construction: str
    lower: float
    upper: float
    level: float
    statement: str

    def __repr__(self) -> str:
        return (
            f"<PublishedIntervalView {self.construction} "
            f"[{fmt_float(self.lower)}, {fmt_float(self.upper)}] level={self.level:g}>"
        )


class PointwiseProfileView(ResultModel):
    """Pointwise linear HC0 inference of a DR-learner at one prespecified profile.

    The bounds are uncalibrated. ``profile`` is in adjustment-set order; ``control_count`` and
    ``treated_count`` are the retained observed units at the exact profile. ``lower`` and
    ``upper`` are the normal-approximation bounds at ``level``, the declared interval level;
    ``lower_95`` and ``upper_95`` stay at the fixed 95% level.
    """

    profile: tuple[float, ...]
    estimate: float
    standard_error: float
    lower_95: float
    upper_95: float
    control_count: int
    treated_count: int
    lower: float
    upper: float
    level: float


class EstimateView(ResultModel):
    """The estimate section of an :class:`AnalysisResult`: the point value and its standard errors.

    Prefer ``result.answer`` for the answer and ``outcome.uncertainty`` for intervals; this view
    holds the estimator's raw outputs. Read first:

    * ``ate`` -- the primary scalar contrast (for counterfactual results, the mean unit effect),
      or ``None`` when the result has no scalar. When ``limitation`` is set it is not a point
      answer for the claim.
    * ``se_analytic`` / ``se_bootstrap`` -- the analytic (or influence-function) standard error,
      and the bootstrap one when a bootstrap ran.
    * ``estimator_id`` and ``method`` -- the estimator that ran (see
      :class:`~antecedent.Estimator`).
    * ``overlap_ess``, ``overlap_propensity_min`` and ``overlap_excluded_fraction`` -- overlap
      diagnostics of weighting estimators.

    The remaining fields are populated only by the estimators that produce them; each is
    documented where it is declared.
    """

    ate: float | None
    se_analytic: float
    se_bootstrap: float | None
    estimator_id: str
    method: str
    #: Why the published scalar standard error is withheld, when the estimator recorded a reason
    #: and no Anderson-Rubin set stands in for it; ``None`` otherwise.
    uncertainty_withheld_reason: str | None = None
    overlap_ess: float | None = None
    overlap_propensity_min: float | None = None
    overlap_excluded_fraction: float | None = None
    mediation: MediationView | None = None
    functional_means: tuple[float, ...] | None = None
    exceedance_cdf: tuple[float, ...] | None = None
    monotone_rearranged: bool = False
    interaction_structurally_zero: bool | None = None
    #: Counterfactual disclosure: the mechanisms selected on every treatment to
    #: outcome path admit no effect modification *and* no family that could have
    #: modified the effect was fit on those paths (none applied, e.g. a
    #: single-parent outcome, or every such family failed), so ``unit_effects`` is
    #: the same number for every unit by construction — not a measured finding.
    #: When a heterogeneity-capable family was fit and lost on validation score
    #: this stays ``False``: equal unit effects are then an empirical finding,
    #: recorded in ``gcm.counterfactual.heterogeneity_rejected``.
    unit_effects_homogeneous: bool | None = None
    score_table: ScoreTableSection | None = None
    joint_covariance: Sequence[Sequence[float]] | None = None
    score_inference: ScoreInferenceSection | None = None
    #: What declared sampling weights did to the analysis (``None`` when none were declared).
    sampling_weights: SamplingWeightsView | None = None
    scenario_effects: Sequence[float] | None = None
    scenario_intervals: Sequence[tuple[float, float]] | None = None
    simultaneous_interval: tuple[float, float, float] | None = None
    adjusted_p_values: tuple[float, float] | None = None
    family_contrast: tuple[float, float] | None = None
    family_contrast_interval: tuple[float, float, float] | None = None
    #: ``(posterior mean, standard deviation, (lower, upper), draws)`` of the family
    #: contrast when the batch requested it; draw ``d`` of every member is one joint
    #: realization of the shared row weights.
    family_contrast_posterior: tuple[float, float, tuple[float, float], list[float]] | None = None
    candidate_selection: Any = None
    evalue: float | None = None
    #: Threshold the ``sensitivity.evalue`` refuter judged :attr:`evalue` against.
    #: ``None`` (with ``evalue`` ``None``) when that refuter did not run.
    evalue_threshold: float | None = None
    #: Interventional-distribution atoms, each with its bounded probability
    #: interval (Frequentist) — ``None`` for other queries.
    distribution: tuple[DistributionAtomView, ...] | None = None
    #: Bounded interval for ``ate`` when it is the probability ``P(Y = 1 | do(x))``
    #: of a binary ``{0, 1}`` outcome; ``None`` otherwise.
    mean_interval: ProbabilityIntervalView | None = None
    #: Rendering-limitation id of the enclosing result (``identified_set``,
    #: ``unidentified_mass``, ...). When set, ``ate`` is not a point for the
    #: claim and displays withhold it behind the caveat.
    limitation: str | None = None
    #: Per-row CATE when a heterogeneous-effect estimator produced one.
    cate: tuple[float, ...] | None = None
    #: Pointwise CATE standard errors when a supported formula produced them.
    cate_se: tuple[float, ...] | None = None
    #: Causal-forest leaf-dispersion diagnostic per row: the root mean honest
    #: leaf variance. It is NOT a standard error (trees share half-samples, so
    #: the forest average is not this noisy); ``cate ± 1.96·cate_leaf_dispersion``
    #: is not a confidence interval.
    cate_leaf_dispersion: tuple[float, ...] | None = None
    outcome_oof_r2: float | None = None
    treatment_oof_logloss: float | None = None
    crossfit_folds: int | None = None
    crossfit_seed: int | None = None
    learner_provenance: tuple[tuple[str, str, str], ...] = ()
    #: The failed GLM propensity fit and the declared penalized fallback that replaced it.
    penalized_fallback: PenalizedFallback | None = None
    #: Per-fold selected support of a lasso propensity (empty for ridge / unpenalized).
    penalized_support: tuple[PenalizedFoldSupport, ...] = ()
    #: The refit bootstrap's record (per-replicate penalties, influence SE) when requested.
    penalized_bootstrap: RefitBootstrapReport | None = None
    #: The interval published under a declared construction (``None`` when none was declared).
    published_interval: PublishedIntervalView | None = None
    #: Pointwise inference at the prespecified DR-learner profiles (``None`` when none).
    pointwise_profiles: tuple[PointwiseProfileView, ...] | None = None

    def __repr__(self) -> str:
        if self.limitation is not None:
            return (
                f"<EstimateView {describe_limitation(self.limitation)} "
                f"estimator={self.estimator_id!r} method={self.method!r}>"
            )
        if self.mean_interval is not None:
            return (
                f"<EstimateView ate={fmt_float(self.ate)} "
                f"{fmt_probability_interval(self.mean_interval)} "
                f"estimator={self.estimator_id!r} method={self.method!r}>"
            )
        se = self.se_bootstrap if self.se_bootstrap is not None else self.se_analytic
        se_text = fmt_se(se)
        label = "mean_ite" if self.estimator_id == "gcm.fit" else "ate"
        point = f"{label}={fmt_float(self.ate)}"
        if label == "mean_ite" and self.unit_effects_homogeneous:
            point = f"{point} (homogeneous mechanism)"
        if se_text is None:
            return (
                f"<EstimateView {point} se=unavailable "
                f"estimator={self.estimator_id!r} method={self.method!r}>"
            )
        se_kind = "bootstrap" if self.se_bootstrap is not None else "analytic"
        return (
            f"<EstimateView {point} se={se_text} ({se_kind}) "
            f"estimator={self.estimator_id!r} method={self.method!r}>"
        )


class ConflictSummaryView(ResultModel):
    """Applied external-prior alphas after conflict shrink."""

    source_ids: Sequence[str]
    alphas_requested: Sequence[float]
    alphas_applied: Sequence[float]

    def __repr__(self) -> str:
        applied = ", ".join(fmt_float(a) for a in self.alphas_applied)
        return f"<ConflictSummaryView sources={self.source_ids!r} alphas_applied=[{applied}]>"


class PosteriorView(ResultModel):
    """The posterior section of a Bayesian :class:`AnalysisResult`.

    * ``effect_mean`` / ``effect_sd`` -- posterior mean and standard deviation of the effect.
    * ``q025`` / ``q975`` -- the 2.5% and 97.5% posterior quantiles (the 95% credible interval;
      see :meth:`interval`), constructed as ``interval_type`` states.
    * ``n_draws`` and ``backend`` -- the draw count and backend (``laplace``, ``conjugate`` or
      ``hmc``).
    * ``p_below_zero`` -- posterior probability that the effect is negative.
    * ``unidentified_mass`` -- posterior mass on structures under which the effect is not
      identified; ``envelope`` -- the mixture over weighted graphs, when there is one.
    * ``conflict`` -- applied external-prior weights after conflict shrinkage, or ``None``.

    When ``limitation`` is set, the moments and quantiles describe a mixture, not an interval
    for the claim. To keep the draws in portable form, export them with
    ``result.export(quantity="posterior")``.
    """

    effect_mean: float | None
    effect_sd: float | None
    q025: float | None
    q975: float | None
    n_draws: int | None
    p_below_zero: float | None
    backend: str | None
    #: Construction used for the published q025/q975 interval. New estimator
    #: routes must select this from their estimator identity rather than infer
    #: that every posterior-shaped result is an ordinary coefficient posterior.
    interval_type: str | None = None
    artifact: bytes | Sequence[int] | None = Field(default=None, exclude=True)
    unidentified_mass: float | None = None
    #: Graph mass whose requested posterior could not be evaluated.
    unevaluable_mass: float | None = None
    envelope: EffectEnvelope | None = None
    conflict: ConflictSummaryView | None = None
    #: Identified graph mass the Interactive latency tier left out of the
    #: envelope subsample. Those atoms were not evaluated, so this is neither
    #: unidentified mass nor part of the published mixture.
    subsampled_out_mass: float = 0.0
    #: Posterior predictive replicates retained at fit time when the declaration asked for them
    #: (``Bayesian(predictive_replicates=ReplicateBounds(...))``): an
    #: :class:`~antecedent.predictive_assessment.PosteriorReplicates`, otherwise ``None``. Not part
    #: of the serialized view; it is n_sims x n_rows values.
    predictive_replicates: Any = Field(default=None, exclude=True)
    #: Rendering-limitation id of the enclosing result. When set, the moments
    #: and quantiles describe a mixture, not an interval for the claim, and
    #: displays withhold them behind the caveat.
    limitation: str | None = None

    def __repr__(self) -> str:
        if self.limitation is not None:
            parts = [describe_limitation(self.limitation), f"n_draws={self.n_draws}"]
            parts.append(f"backend={self.backend!r}")
            if self.unidentified_mass is not None and self.unidentified_mass > 0:
                parts.append(f"unidentified_mass={fmt_pct(self.unidentified_mass)}")
            if self.unevaluable_mass is not None and self.unevaluable_mass > 0:
                parts.append(f"unevaluable_mass={fmt_pct(self.unevaluable_mass)}")
            if self.subsampled_out_mass > 0:
                parts.append(f"subsampled_out_mass={fmt_pct(self.subsampled_out_mass)}")
            return f"<PosteriorView {' '.join(parts)}>"
        if self.effect_mean is None:
            if self.n_draws is not None:
                return (
                    f"<PosteriorView n_draws={self.n_draws} backend={self.backend!r} "
                    "scalar_effect=unavailable>"
                )
            return "<PosteriorView empty>"
        parts = [
            f"mean={fmt_float(self.effect_mean)}",
            f"sd={fmt_float(self.effect_sd)}",
            f"ci95=[{fmt_float(self.q025)}, {fmt_float(self.q975)}]",
            f"n_draws={self.n_draws}",
            f"backend={self.backend!r}",
        ]
        if self.interval_type is not None:
            parts.append(f"interval={self.interval_type!r}")
        if self.unidentified_mass is not None and self.unidentified_mass > 0:
            parts.append(f"unidentified_mass={fmt_pct(self.unidentified_mass)}")
        if self.unevaluable_mass is not None and self.unevaluable_mass > 0:
            parts.append(f"unevaluable_mass={fmt_pct(self.unevaluable_mass)}")
        if self.subsampled_out_mass > 0:
            parts.append(f"subsampled_out_mass={fmt_pct(self.subsampled_out_mass)}")
        return f"<PosteriorView {' '.join(parts)}>"

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        """``np.asarray(result.posterior)``: the raw draws, decoded from ``artifact``.

        Raises ``ValueError`` when the view retains no ``artifact``; only the moments and
        quantiles are then available (:meth:`interval` gives the 95% credible interval). The
        draws travel portably as ``result.export(quantity="posterior")``, which
        :func:`antecedent.load` reads back.
        """
        import numpy as np

        if self.artifact is None:
            raise ValueError(
                "PosteriorView.artifact is None; call analyze(..., "
                "return_posterior_artifact=True) to retain draws for "
                "np.asarray(result.posterior)"
            )
        from .._native import decode_posterior_artifact

        decoded = decode_posterior_artifact(
            self.artifact if isinstance(self.artifact, bytes) else list(self.artifact)
        )
        return np.asarray(decoded, dtype=dtype, copy=copy)

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        """Return the equal-tailed credible interval ``(q025, q975)`` at ``level``.

        Only ``level=0.95`` is available, because this view retains only ``q025`` and ``q975``.
        Any other level needs the full draws; compute the quantile from them directly.

        Raises:
            ValueError: for another ``level``, or when the view has no scalar-effect quantiles.
        """
        if level != 0.95:
            raise ValueError(
                f"PosteriorView.interval() only supports level=0.95 (q025/q975 are "
                f"the only quantiles retained); level={level!r} requires the full "
                f"draws — use np.asarray(result.posterior) and np.quantile(...) instead"
            )
        if self.q025 is None or self.q975 is None:
            raise ValueError("PosteriorView has no scalar-effect quantiles")
        return (self.q025, self.q975)


class EffectEnvelope(ResultModel):
    """Mixture effect posterior over weighted graphs (PAG / graph-posterior path)."""

    effect_mean: float | None
    effect_sd: float | None
    q025: float | None
    q975: float | None
    unidentified_mass: float
    unevaluable_mass: float | None = None
    n_draws: int | None
    backend: str | None = None
    #: Identified graph mass the Interactive latency tier left out of the
    #: subsample (not evaluated; not unidentified).
    subsampled_out_mass: float = 0.0

    def __repr__(self) -> str:
        failed = (
            f" unevaluable_mass={fmt_pct(self.unevaluable_mass)}"
            if self.unevaluable_mass is not None and self.unevaluable_mass > 0
            else ""
        )
        skipped = (
            f" subsampled_out_mass={fmt_pct(self.subsampled_out_mass)}"
            if self.subsampled_out_mass > 0
            else ""
        )
        return (
            f"<EffectEnvelope mean={fmt_float(self.effect_mean)} sd={fmt_float(self.effect_sd)} "
            f"ci95=[{fmt_float(self.q025)}, {fmt_float(self.q975)}] "
            f"unidentified_mass={fmt_pct(self.unidentified_mass)}{failed}{skipped} "
            f"n_draws={self.n_draws}>"
        )


class PredictiveCheckReport(ResultModel):
    """Prior or posterior predictive check summary."""

    kind: str
    observed: float
    predictive_mean: float
    predictive_sd: float
    p_value: float
    n_sims: int
    #: Two-sided Monte Carlo p-value of the observed outcome spread (cross-row SD) under the
    #: simulated spread distribution; ``p_value`` is the location (outcome mean) axis only.
    dispersion_p_value: float | None = None
    #: How replicates carry observation noise: ``"likelihood"`` (draws from the full
    #: observation model) or ``"mean_only_improper_scale"`` (a prior predictive under a
    #: residual-variance prior with no finite mean: replicates are the fitted means only).
    noise: str | None = None

    def __repr__(self) -> str:
        return (
            f"<PredictiveCheckReport {self.kind!r} observed={fmt_float(self.observed)} "
            f"predictive={fmt_float(self.predictive_mean)}±{fmt_float(self.predictive_sd)} "
            f"p_value={fmt_float(self.p_value)} n_sims={self.n_sims}>"
        )


class PriorSensitivityReport(ResultModel):
    """Prior sensitivity grid (Bayesian + ``refute="full"``).

    ``family`` names the perturbed prior: ``"isotropic_scale"`` fills ``scales``
    (only when no prior was supplied, so the isotropic prior is the prior in
    force); ``"external_alpha"`` fills ``alphas`` (multipliers on post-conflict
    applied α); ``"resolved_prior_variance"`` fills ``variance_multipliers``
    (multipliers on the staged / transferred prior's coefficient variances).
    Exactly one mode is active.
    """

    scales: Sequence[float]
    effect_means: Sequence[float]
    effect_sds: Sequence[float]
    alphas: Sequence[float] | None = None
    variance_multipliers: Sequence[float] | None = None
    family: str = "isotropic_scale"

    def __repr__(self) -> str:
        if self.variance_multipliers is not None:
            mode = "variance_multipliers"
        elif self.alphas is not None:
            mode = "alphas"
        else:
            mode = "scales"
        return f"<PriorSensitivityReport mode={mode!r} n={len(self.effect_means)}>"


class RefutationReport(ResultModel):
    """One refuter's record (name, comparison statistic, pass/fail).

    Lets callers name which check ran and read its statistic, rather than only
    seeing an aggregate pass/fail across the whole suite.
    """

    refuter: str
    original_ate: float
    refuted_ate: float
    comparison: float
    informative: bool
    passed: bool
    failure_condition: str | None
    replicates: int
    scope_kind: str | None = None
    scope_target_identity: str | None = None
    scope_outer_atom: int | None = None
    scope_completion_digest: str | None = None
    scope_horizon_index: int | None = None
    scope_horizon: int | None = None

    def __repr__(self) -> str:
        verdict = "pass" if self.passed else "fail"
        if not self.informative and self.passed:
            verdict = "not informative"
        return (
            f"<RefutationReport {self.refuter!r} {verdict} "
            f"original={fmt_float(self.original_ate)} refuted={fmt_float(self.refuted_ate)} "
            f"comparison={fmt_float(self.comparison)}>"
        )


class ValidationView(ResultModel):
    """The validation section of an :class:`AnalysisResult`: refutation checks and their verdicts.

    Refutation checks try to falsify the estimate; passing them does not prove the identifying
    assumptions. Iterate the view, index it by position or by a report's ``refuter`` name, or
    read :attr:`failed` and :attr:`uninformative`.

    * ``ran`` -- whether any refutation ran; ``count`` -- how many checks.
    * ``passed`` -- whether every check passed; ``None`` when no whole-result verdict exists.
    * ``reports`` -- one ``RefutationReport`` per check.
    * ``prior_predictive`` / ``posterior_predictive`` / ``prior_sensitivity`` -- Bayesian
      checks, when run.
    * ``computation_failures`` -- checks that failed to compute, as opposed to failing.
    """

    passed: bool | None
    ran: bool
    count: int
    prior_predictive: PredictiveCheckReport | None = None
    posterior_predictive: PredictiveCheckReport | None = None
    prior_sensitivity: PriorSensitivityReport | None = None
    reports: Sequence[RefutationReport] = Field(default_factory=list)
    computation_failures: Sequence[ValidationFailureSection] = Field(default_factory=list)

    def __repr__(self) -> str:
        if not self.ran:
            return "<ValidationView not run>"
        verdict = "unknown" if self.passed is None else "pass" if self.passed else "fail"
        text = f"<ValidationView {verdict} {len(self)} refuters ({len(self.failed)} failed"
        if self.uninformative:
            text += f", {len(self.uninformative)} not informative"
        return text + ")>"

    def __len__(self) -> int:
        return len(self.reports)

    def __iter__(self) -> Iterator[RefutationReport]:  # type: ignore[override]
        return iter(self.reports)

    def __getitem__(self, key: int | str) -> RefutationReport:
        if isinstance(key, str):
            for report in self.reports:
                if report.refuter == key:
                    return report
            raise KeyError(key)
        return self.reports[key]

    @property
    def failed(self) -> list[RefutationReport]:
        """Reports that did not pass (empty when everything passed or nothing ran)."""
        return [r for r in self.reports if not r.passed]

    @property
    def uninformative(self) -> list[RefutationReport]:
        """Reports that ran nothing informative; their ``passed`` is not evidence."""
        return [r for r in self.reports if not r.informative]

    def to_columns(self) -> dict[str, list[Any]]:
        """One row per :class:`RefutationReport`, as name → column. No frame dep."""
        return {
            "refuter": [r.refuter for r in self.reports],
            "original_ate": [r.original_ate for r in self.reports],
            "refuted_ate": [r.refuted_ate for r in self.reports],
            "comparison": [r.comparison for r in self.reports],
            "informative": [r.informative for r in self.reports],
            "passed": [r.passed for r in self.reports],
            "failure_condition": [r.failure_condition for r in self.reports],
            "replicates": [r.replicates for r in self.reports],
        }

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError(
                "Arrow stream export requires pyarrow; install it with "
                "`pip install pyarrow` (or `uv add pyarrow`)"
            ) from exc
        return pa.table(self.to_columns()).__arrow_c_stream__(requested_schema)


class MissingVariableView(ResultModel):
    """Rows of the table that are missing one analysed variable."""

    variable: str
    rows: int


class DropReasonView(ResultModel):
    """Rows dropped for one reason: ``missing_value``, ``analysis_mask`` or ``unit_incomplete``."""

    reason: str
    rows: int


class GroupAccountingView(ResultModel):
    """One arm or treatment group: rows assigned, rows kept and rows with every value observed."""

    label: str
    total: int
    kept: int
    observed: int


class RowAccountingView(ResultModel):
    """What an execution did with the rows of its table.

    ``rows_total`` rows entered; ``rows_kept`` had every analysed value and entered the
    estimate. ``rows_in_denominator`` is what the estimate's denominators count: it equals
    ``rows_kept`` except under inverse-probability weighting, where every assigned participant
    stays in its arm's denominator. ``dropped_rows`` are zero-based positions in the
    submitted table (lag-window times for a series), ``dropped_digest`` is a BLAKE3 digest
    of exactly those positions, and ``dropped_labels`` maps them to the participant labels
    when ``participant=`` was given.
    """

    policy: str
    rows_total: int
    rows_kept: int
    rows_dropped: int
    rows_in_denominator: int
    missing_by_variable: tuple[MissingVariableView, ...] = ()
    reasons: tuple[DropReasonView, ...] = ()
    dropped_rows: tuple[int, ...] = ()
    dropped_digest: str = ""
    groups: tuple[GroupAccountingView, ...] = ()
    units_total: int | None = None
    units_dropped: int | None = None
    dropped_labels: tuple[str, ...] | None = None
    dropped_labels_digest: str | None = None

    @property
    def dropped_by_variable(self) -> Mapping[str, int]:
        """Rows missing each analysed variable, by name."""
        return {entry.variable: entry.rows for entry in self.missing_by_variable}

    @property
    def dropped_by_reason(self) -> Mapping[str, int]:
        """Rows dropped, by reason."""
        return {entry.reason: entry.rows for entry in self.reasons}

    def __repr__(self) -> str:
        return (
            f"<RowAccountingView policy={self.policy!r} total={self.rows_total} "
            f"kept={self.rows_kept} dropped={self.rows_dropped}>"
        )


class ImputationWaldView(ResultModel):
    """The pooled Wald test that every coordinate equals ``null``.

    It is Li, Raghunathan and Rubin's ``D1``, referred to an ``F`` law with ``df_numerator`` and
    ``df_denominator`` degrees of freedom (an infinite denominator is the chi-square reference
    over ``df_numerator``)."""

    null: tuple[float, ...]
    statistic: float
    df_numerator: float
    df_denominator: float


class ImputationExtraView(ResultModel):
    """A quantity with no published variance, pooled by its mean over the completed tables.

    ``between`` is its between-imputation variance, a lower bound on its pooled variance."""

    label: str
    points: tuple[float, ...]
    point: float
    between: float


class ImputationVectorView(ResultModel):
    """The joint pooling of an answer with several coordinates.

    ``labels`` name the coordinates and ``points[j]`` is table ``j``'s coordinates. ``within``,
    ``between`` and ``total`` are row-major ``p x p`` covariances (``total = within +
    (1 + 1/m) between`` under Rubin pooling; the covariance of the equal-weight mixture under a
    stacked posterior). ``covariance_basis`` says how the within-imputation covariance was
    formed: ``"joint_covariance"`` (a retained joint influence covariance),
    ``"published_variance"`` or ``"marginal_variances"`` (each coordinate's own variance on the
    diagonal, no cross-covariance) or ``"posterior_draws"`` (a stacked posterior).
    """

    labels: tuple[str, ...]
    covariance_basis: str
    points: tuple[tuple[float, ...], ...]
    point: tuple[float, ...]
    within: tuple[float, ...]
    between: tuple[float, ...]
    total: tuple[float, ...]
    coordinate_df: tuple[float | None, ...]
    coordinate_fraction_missing_information: tuple[float | None, ...]
    average_relative_increase: float | None = None
    wald: ImputationWaldView | None = None
    extras: tuple[ImputationExtraView, ...] = ()

    def covariance(self, which: str = "total") -> tuple[tuple[float, ...], ...]:
        """The ``within``, ``between`` or ``total`` covariance as a square tuple of rows."""
        if which not in ("within", "between", "total"):
            raise ValueError(f"which must be 'within', 'between' or 'total', got {which!r}")
        flat = getattr(self, which)
        p = len(self.labels)
        return tuple(tuple(flat[i * p : (i + 1) * p]) for i in range(p))


class ImputationView(ResultModel):
    """How a multiple-imputation result was formed.

    The declared specification (``model``, ``imputations``, ``iterations``, ``seed``,
    ``assumption``), the unit the parameter draws resampled, the cells imputed per variable,
    the estimator fitted on every completed table and its estimate on each (``points``), and
    the pooled variance components. ``pooling`` is ``"rubin"`` (Rubin's rules, Student-t
    reference with ``df`` degrees of freedom, Barnard-Rubin when ``df_complete`` is known) or
    ``"stacked_posterior"`` (equal-weight mixture of the completed tables' posteriors; the
    between-imputation variance is its own axis) or ``"stacked_graph_posterior"`` (the same
    stack when each table's posterior is already a weighted mixture over declared graphs: the
    graph weights are kept inside every table's draws and the graph posterior is held fixed).

    ``assumptions_digest`` is the identity of the model and design assumptions the pooled
    estimate rests on (the model, tables, sweeps, seed, missingness assumption, resampling
    unit, declared sampling design, the ``lags`` neighbouring steps a series is imputed from and
    every variable's kind and imputed-cell count). The scalar fields describe the first
    coordinate of the answer; ``vector`` carries every coordinate's pooling when the route's
    answer has several.
    """

    model: str
    imputations: int
    iterations: int
    seed: int
    assumption: str
    bootstrap_replicates: int
    unit: str
    units: int
    imputed_cells: Mapping[str, int]
    estimator: str
    pooling: str
    points: tuple[float, ...]
    within: float
    between: float
    total: float
    df: float | None = None
    df_complete: float | None = None
    fraction_missing_information: float | None = None
    relative_increase: float | None = None
    assumptions_digest: str | None = None
    domains: Mapping[str, str] = Field(default_factory=dict)
    binary_boundaries: Mapping[str, Mapping[str, str | int]] = Field(default_factory=dict)
    lags: int = 0
    vector: ImputationVectorView | None = None


class IntervalBindingView(ResultModel):
    """How one interval an execution reported was formed.

    Read from the facade's own derivation (what the execution reported, never what was
    requested). ``method`` is ``analytic_se``, ``bootstrap_se``, ``circular_block_se``,
    ``posterior_quantile``, ``unit_posterior_quantile``, ``identified_set``,
    ``simultaneous_band``, ``anderson_rubin``, ``declared_law_quantile`` or ``none``. ``dependence`` is the dependence
    rule of the construction: ``iid``, ``cluster``, ``panel_cluster``, ``serial_unmodelled``,
    ``serial_hac`` or ``circular_block:<family>`` with family ``single_window``, ``mediation``,
    ``sequential``, ``mixture`` or ``row_block``. ``level`` is ``None`` when no interval was
    formed.
    """

    method: str
    level: float | None
    dependence: str
    se_kind: str | None = None
    replicates_ok: int | None = None
    replicates_failed: int | None = None
    posterior_draws: int | None = None

    @property
    def block_family(self) -> str | None:
        """The circular-block family of a block-resampled interval, else ``None``."""
        prefix = "circular_block:"
        return self.dependence[len(prefix) :] if self.dependence.startswith(prefix) else None


class MissingDataView(ResultModel):
    """The missing-data policy of an execution, the assumption it needs, and the accounting."""

    declared: bool
    assumption: str
    accounting: RowAccountingView
    covariates: tuple[str, ...] = ()
    imputation: ImputationView | None = None

    @property
    def policy(self) -> str:
        """The policy the accounting was produced under."""
        return self.accounting.policy

    def __repr__(self) -> str:
        source = "declared" if self.declared else "default"
        return f"<MissingDataView {source} policy={self.policy!r} {self.accounting!r}>"


class PerformanceView(ResultModel):
    """What the execution cost and how it ran. Nothing here changes the estimate.

    * ``wall_time_ns``, ``peak_memory_bytes``, ``stage_timings`` and ``bytes_borrowed`` --
      measured cost.
    * ``latency_mode`` -- the budget profile that applied.
    * ``bootstrap_replicates_requested`` / ``bootstrap_replicates_ok`` -- replicates asked for
      and replicates that succeeded; ``n_draws`` -- posterior draws.
    * ``cancelled`` / ``early_stopped`` -- whether the run was cancelled or stopped early.
    * ``plan_id`` and ``modality`` -- the physical plan and data modality.
    """

    plan_id: str | None = None
    modality: str | None = None
    peak_memory_bytes: int | None = None
    latency_mode: str | None = None
    wall_time_ns: int | None = None
    bootstrap_replicates_requested: int | None = None
    bootstrap_replicates_ok: int | None = None
    n_draws: int | None = None
    cancelled: bool = False
    early_stopped: bool = False
    stage_timings: Mapping[str, int] | None = None
    bytes_borrowed: int | None = None
    #: The resampling procedure behind a requested bootstrap interval, or ``None``: the rule
    #: (``level``, ``wave_size``, ``min_replicates``, ``max_replicates``, tolerances), the
    #: ``interval``, the ``stop`` reason, ``attempted`` replicates, every wave as a mapping
    #: (``wave``, ``first_replicate``, ``attempted``, ``ok``, ``estimator_errors``,
    #: ``non_finite``, ``declined``) and the Monte Carlo errors at the stop.
    resampling: Mapping[str, Any] | None = None

    @property
    def bootstrap_requested(self) -> int | None:
        """Alias of ``bootstrap_replicates_requested``."""
        return self.bootstrap_replicates_requested

    def __repr__(self) -> str:
        bits: list[str] = []
        if self.wall_time_ns is not None:
            bits.append(f"wall={self.wall_time_ns / 1e6:.1f}ms")
        if self.peak_memory_bytes is not None:
            bits.append(f"peak_mem={self.peak_memory_bytes / 1e6:.1f}MB")
        if self.bytes_borrowed is not None:
            bits.append(f"borrowed={self.bytes_borrowed}")
        if self.cancelled:
            bits.append("cancelled")
        if self.early_stopped:
            bits.append("early_stopped")
        body = " ".join(bits) if bits else "no timing data"
        return f"<PerformanceView {body}>"


class PlanView(ResultModel):
    """Logical-plan summary (semantics; inspect before/after estimate)."""

    _method_provenance_json: str | None = PrivateAttr(default=None)

    plan_id: str
    modality: str | None = None
    discovery_algorithm: str | None = None
    structure_source: str | None = None
    graph_review_required: bool = False
    identifier: str | None = None
    estimator: str | None = None
    validation_suite: str | None = None

    def __repr__(self) -> str:
        return (
            f"<PlanView plan_id={self.plan_id!r} identifier={self.identifier!r} "
            f"estimator={self.estimator!r}>"
        )


class PhysicalPlanView(ResultModel):
    """Physical-plan highlights from prepare (layouts / threads / kernels)."""

    plan_id: str
    estimated_peak_memory_bytes: int | None = None
    workspace_bytes: int | None = None
    batch_size: int | None = None
    worker_threads: int = 0
    expected_python_crossings: int = 0
    deterministic_reductions: bool = True
    kernels: str | None = None

    def __repr__(self) -> str:
        return (
            f"<PhysicalPlanView plan_id={self.plan_id!r} "
            f"worker_threads={self.worker_threads} "
            f"expected_python_crossings={self.expected_python_crossings}>"
        )


class AnalysisResult(ResultModel, ResultAPI):
    """The result of an ordinary analysis: identification, estimate, uncertainty and validation.

    Held as ``outcome.value`` by :func:`antecedent.analyze` and :func:`antecedent.estimate`.
    Read in this order:

    1. ``answer`` -- the answer as an :class:`~antecedent.outcomes.Answer` (``kind``, then
       ``value`` or ``bounds``); ``claim()`` states it in one paragraph with identification and
       calibration.
    2. ``inspect()`` -- the identification, support, uncertainty and assumption slots.
    3. ``identification`` (:class:`IdentificationView`), ``estimate`` (:class:`EstimateView`),
       ``posterior`` (:class:`PosteriorView`, Bayesian only) and ``validation``
       (:class:`ValidationView`) -- the sections of the run.
    4. ``interval_bindings`` -- every interval reported, primary first, with its method and
       level; ``missing_data`` -- the missing-data policy and row accounting.
    5. ``measurement`` -- what the measurement records of the unit the result ran under say
       about each published product, or why nothing is measured.
    6. ``performance`` (:class:`PerformanceView`) and ``plan`` -- cost and plan.

    ``effect`` and ``ate`` return the primary scalar but warn when a point would misrepresent
    the claim (a partially identified or graph-dependent answer); ``answer`` never does.
    ``export()`` writes a portable artifact (``quantity="posterior"`` selects the Bayesian
    posterior). The remaining fields are populated by the routes that produce them and are
    documented where declared.
    """

    identification: IdentificationView
    estimate: EstimateView
    posterior: PosteriorView | None
    validation: ValidationView
    performance: PerformanceView
    diagnostics: Sequence[str]
    provenance: Mapping[str, Any]
    mediation: MediationView | None = None
    mediation_grid: TemporalMediationGridView | None = None
    #: Missing-data policy, the assumption it needs and the row accounting, for routes that
    #: read rows of a table; ``None`` for routes that account for none.
    missing_data: MissingDataView | None = None
    #: Every interval this execution reported, primary first: its method, level, dependence
    #: rule and replicate or draw counts.
    interval_bindings: tuple[IntervalBindingView, ...] = ()
    plan: PlanView | None = None
    evidence_status: str | None = None
    #: What a development build ran although a release build would have refused it: one
    #: ``{"code", "detail", "missing"}`` mapping per entry. Always empty in a release build.
    would_refuse: tuple[Mapping[str, Any], ...] = ()
    #: The supported evidence units (``"<kind>:<record id>"``) of the statements published beside
    #: the intervals the result's own unit decides, such as a simultaneous band or Holm-adjusted
    #: p-values; empty when the result publishes none.
    statement_units: tuple[str, ...] = ()
    structural_weight_basis: str | None = None
    structural_identified_mass: float | None = None
    structural_unidentified_mass: float | None = None
    structural_unevaluable_mass: float | None = None
    #: How identified graph atoms were combined: ``"same_estimand_weighted_mean"`` (one estimand,
    #: probability-weighted), ``"identified_set_envelope"`` (partially identified: the set, not a
    #: scalar mixture) or ``"graph_dependent_atoms"`` (atoms name different estimands: no scalar
    #: mixture). ``None`` when the route does not aggregate across graphs.
    structural_aggregation_policy: str | None = None
    #: Scalar identified set ``(lower, upper)`` over identified class completions.
    structural_identified_set: tuple[float, float] | None = None
    #: Interval for the identified set at ``structural_identified_set_interval_level``
    #: (C-3). With method ``"imbens_manski_shared_block"`` (Frequentist) it covers
    #: the true effect with asymptotic probability at least the level whenever that
    #: is one retained identified completion's effect; with
    #: ``"product_posterior_envelope_quantile"`` (Bayesian) every retained
    #: completion's posterior puts at most ``1 - Φ(c)`` of its mass outside each
    #: endpoint.
    structural_identified_set_interval: tuple[float, float] | None = None
    structural_identified_set_interval_level: float | None = None
    structural_identified_set_interval_method: str | None = None
    #: ``True`` when the completion enumeration (or its equivalence audit) was
    #: capped: the set spans retained completions only.
    structural_identified_set_interval_truncated: bool | None = None
    _raw: Any = PrivateAttr(default=None)
    _prepared: Any = PrivateAttr(default=None)
    _execution: Any = PrivateAttr(default=None)
    query: Any = None
    certificate: Mapping[str, Any] | None = None
    unit_effects: Sequence[float] | None = None
    #: Per-unit ``(lower, upper)`` intervals aligned with ``unit_effects``, at
    #: ``unit_effect_intervals_level`` and by ``unit_effect_intervals_method``.
    #: Bayesian counterfactuals publish the equal-tailed posterior quantiles of
    #: each unit's ITE draws (``"unit_posterior_quantile"``): a credible interval for
    #: that observed unit's contrast under the fitted mechanism, carrying
    #: mechanism-refit uncertainty only. Frequentist counterfactuals leave all
    #: three ``None`` by design (``gcm.counterfactual.uncertainty_unavailable``):
    #: a unit's ITE is not identified from data, only computed under the fitted
    #: SCM; it depends jointly on every path mechanism and on disturbances
    #: abducted with the same fitted parameters (or one seeded noise draw
    #: downstream of a discrete mechanism), and mechanism families are selected
    #: on the same data. The refit construction that carries this uncertainty is
    #: the Bayesian one above (``inference=Bayesian(...)``). For a frequentist
    #: pointwise interval on the conditional average effect ``tau(x)`` rather
    #: than a unit ITE, declare ``DRLearner(pointwise_profiles=[...])`` and read
    #: ``result.estimate.pointwise_profiles`` (uncalibrated; ``docs/guides/heterogeneous-effects-and-policies.md``).
    unit_effect_intervals: Sequence[tuple[float, float]] | None = None
    unit_effect_intervals_level: float | None = None
    unit_effect_intervals_method: str | None = None
    #: Per-unit flags aligned with ``unit_effects``: ``True`` where the unit's
    #: prediction into the arm it did not receive leaves that arm's observed
    #: support (covariate cell or abducted disturbance). Counts are in the
    #: ``gcm.counterfactual.support`` diagnostic.
    unit_extrapolative: Sequence[bool] | None = None
    #: One contrast per outcome, in the query's order, when a ``Counterfactual`` named
    #: ``also_outcomes`` or a joint baseline; the first is the one ``unit_effects`` and
    #: the other per-unit fields above publish. ``None`` for a single-outcome query.
    counterfactual_contrasts: tuple[CounterfactualContrastView, ...] | None = None
    #: How a ``Counterfactual`` obtained its noise: ``"Invertible"`` (exact inversion of the
    #: fitted mechanisms), ``"PosteriorNoise"`` (posterior draws for a categorical node, under
    #: its rank-preservation assumption) or ``"AssumedNoise"`` (independent assumed draws).
    #: ``None`` for every other query.
    noise_inference: str | None = None
    assumptions: Sequence[str] | None = None
    support: Sequence[str] | None = None
    reasoning: ReasoningSlots | None = None
    #: Compiled program identity. Distinct from ``claim_id``.
    program_id: str | None = None
    #: Execution claim identity. Distinct from ``program_id``.
    claim_id: str | None = None
    #: Identity of the data snapshot this execution ran on.
    data_snapshot_id: str | None = None
    #: TransportQuery: trial-selection and within-trial treatment overlap,
    #: reported separately (the transported IPW is ``estimate.ate``).
    transport_overlap: TransportOverlapReport | None = None
    #: A weighted target population (``target_row_weights`` / ``target_kernel``): the
    #: declaration, its identity and the overlap diagnostics (support, Kish ESS, largest
    #: single-row weight share) of the weighting over the analysed rows
    #: (:class:`antecedent.population.WeightedTargetReport`). ``None`` for every other
    #: target population.
    weighted_target: Any | None = None
    #: Transport lineage (formula, provider, bindings) when the query
    #: was ``transport.Transport``. Specialist views stay on ``transport.distribution``.
    transport: Any = None
    #: InterferenceQuery: Horvitz–Thompson / Hájek contrast, conservative
    #: variance and exposure-probability methods (HT is ``estimate.ate``).
    interference: InterferenceEstimate | None = None
    randomized_effect: Any | None = None
    panel_did: Any | None = None
    synthetic_control: Any | None = None
    synthetic_did: Any | None = None
    local_polynomial_ratio: Any | None = None
    policy_value: DoublyRobustPolicyEvaluation | None = None
    continuous_dose_response: Any | None = None
    survival: SurvivalEstimate | CumulativeIncidenceEstimate | None = None
    #: Bayesian randomized-design posterior (``bayesian.piecewise_survival`` or
    #: ``bayesian.continuous_dose_policy``); its support and calibration status are on the
    #: result's inspection.
    posterior_row: PosteriorRowEstimate | None = None
    longitudinal_regime: Any | None = None
    sequential_contrast: Any | None = None
    history_match: Any | None = None
    #: Sharp bounds on the average effect under a binary instrument
    #: (:class:`antecedent.quasi.IvBoundsEstimate`): an identified set, never a point; unsupported.
    iv_bounds: Any | None = None
    #: Noncausal association of the observed data
    #: (:class:`antecedent.descriptive.AssociationEstimate`): identification is not claimed, never
    #: an intervention effect, ranks no action; unsupported, calibration not_measured.
    association: Any | None = None
    #: Heterogeneity-robust or covariate-adjusted DiD, conformal or multi-unit synthetic panel,
    #: or optioned local ratio (:class:`antecedent.quasi.QuasiRolloutEstimate`); unsupported.
    quasi_rollout: Any | None = None
    #: Sequentially randomized unit-period design or regime survival
    #: (:class:`antecedent.temporal_designs.TemporalDesignEstimate`); unsupported, calibration
    #: not_measured.
    temporal_design: Any | None = None
    #: AnomalyAttribution: per-target GCM anomaly scores (per-unit IT scores,
    #: row indices, and the top-scoring row).
    anomaly: Sequence[AnomalyScores] | None = None
    #: ChangeAttribution: GCM distribution-change Shapley (``total_change``
    #: is also ``estimate.ate``).
    change_attribution: ChangeAttributionResult | None = None
    #: Route-native diagnostics on the result (the ``route.*`` diagnostics): one mapping per
    #: record with ``route``, ``outcome``, ``failed`` and ``unevaluable_mass`` (``None`` when
    #: the route did not report a mass). The same shape as ``CausalError.route_diagnostics``.
    route_diagnostics: Sequence[Mapping[str, Any]] = ()
    #: Structured ``key=value`` fields of each diagnostic, aligned with ``diagnostics`` (an
    #: empty mapping for a diagnostic that carries none).
    diagnostic_fields: Sequence[Mapping[str, str]] = ()
    #: Current standing of the declared performance assay. Deprecated until 4.0: read
    #: ``measurement``, which names each product, its record and whether that record is current.
    performance_evidence: Literal[
        "current", "flagged", "owed", "not_applicable", "assay_specific"
    ] = Field(default="not_applicable", exclude=True)

    #: Live currency of each named Rust performance record for the returning unit. Deprecated
    #: until 4.0: read ``measurement``.
    performance_assays: Mapping[str, Literal["current", "flagged", "owed"]] = Field(
        default_factory=dict, exclude=True
    )

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        # Nested views carry the claim's rendering limitation so that
        # ``result.estimate`` / ``result.posterior`` never display a lone
        # point and interval for a claim that has none.
        limitation = self.rendering_limitation()
        if isinstance(self.estimate, EstimateView) and self.estimate.limitation != limitation:
            coerce_fields(
                self, estimate=self.estimate.model_copy(update={"limitation": limitation})
            )
        if isinstance(self.posterior, PosteriorView) and self.posterior.limitation != limitation:
            coerce_fields(
                self, posterior=self.posterior.model_copy(update={"limitation": limitation})
            )

    @property
    def estimand_text(self) -> str | None:
        """The average effect as declared, naming the active and control levels.

        ``E[y | do(t='b')] - E[y | do(t='a')]`` for label-declared levels and
        ``E[y | do(t=2)] - E[y | do(t=1)]`` for numeric ones; ``None`` for queries that
        are not an average effect.
        """
        from .._treatment_labels import estimand_text

        return estimand_text(self.query)

    @property
    def effect(self) -> float | None:
        """Primary requested contrast, including mediation and mean ITE.

        Function-valued results omit a scalar; the response or mediation grid
        is authoritative. Prefer :attr:`answer` when identification may be
        partial; this field warns when a point display would misrepresent.
        """
        self._warn_legacy_scalar("effect")
        return self._scalar_effect()

    @property
    def ate(self) -> float | None:
        """Alias for :attr:`effect`.

        On counterfactual results this is mean unit ITE, not a population ATE.
        Prefer :attr:`mean_ite` or :attr:`effect` there. Function-valued
        results omit a scalar rather than publishing NaN.
        """
        self._warn_legacy_scalar("ate")
        return self._scalar_effect()

    @property
    def mean_ite(self) -> float:
        """The mean of the unit-level effects ``Y(a) - Y(a0)`` of a counterfactual result.

        Raises ``AttributeError`` when the result has no ``unit_effects`` or no scalar effect.
        """
        if self.unit_effects is None:
            raise AttributeError("mean_ite is only defined for counterfactual results")
        value = self._scalar_effect()
        if value is None:
            raise AttributeError("mean_ite requires a scalar effect")
        return value

    def __repr__(self) -> str:
        verdict = describe_status(self.identification.status)
        limitation = self.rendering_limitation()
        if limitation is not None:
            answer = self.answer
            parts = [verdict, f"answer={answer.kind}"]
            if answer.bounds is not None:
                parts.append(
                    f"bounds=[{fmt_float(answer.bounds[0])}, {fmt_float(answer.bounds[1])}]"
                )
            parts.append(f"limitation={limitation}")
            mass = self._display_mass()
            if mass is not None and mass > 0:
                parts.append(f"unidentified_mass={fmt_pct(mass)}")
            return f"<AnalysisResult {' '.join(parts)}>"
        se = (
            self.estimate.se_bootstrap
            if self.estimate.se_bootstrap is not None
            else self.estimate.se_analytic
        )
        se_text = fmt_se(se)
        effect = self._scalar_effect()
        if self.unit_effects is not None:
            parts = [verdict, f"mean_ite={fmt_float(effect)}"]
            if self.estimate.unit_effects_homogeneous:
                parts.append("(homogeneous mechanism)")
        elif self.estimate.mean_interval is not None:
            interval_text = fmt_probability_interval(self.estimate.mean_interval)
            parts = [verdict, f"effect={fmt_float(effect)} {interval_text}"]
        elif se_text is None:
            parts = [verdict, f"effect={fmt_float(effect)} se=unavailable"]
        else:
            parts = [verdict, f"effect={fmt_float(effect)} ±{se_text}"]
        if self.validation.ran:
            if self.validation.passed is None:
                parts.append(
                    f"refute=whole verdict unavailable ({len(self.validation)} scoped checks)"
                )
            else:
                informative = [
                    r
                    for r in self.validation
                    if r.scope_kind is None and (r.informative or not r.passed)
                ]
                n_passed = sum(1 for r in informative if r.passed)
                text = f"refute={n_passed}/{len(informative)} pass"
                if len(informative) < len(self.validation):
                    text += f" ({len(self.validation) - len(informative)} not informative)"
                parts.append(text)
        mass = self.posterior.unidentified_mass if self.posterior is not None else None
        if mass is not None and mass > 0:
            parts.append(f"unidentified_mass={fmt_pct(mass)}")
        if self.evidence_status == "not_supported":
            parts.append("unsupported")
        text = f"<AnalysisResult {' '.join(parts)}>"
        if self.would_refuse:
            banner = "; ".join(
                f"{entry['code']}: {entry['detail']}"
                + (f" (missing {', '.join(entry['missing'])})" if entry["missing"] else "")
                for entry in self.would_refuse
            )
            return f"development build: would have refused ({banner})\n{text}"
        return text

    def rendering_limitation(self) -> str | None:
        """Return why a single point would misrepresent this claim, or ``None``.

        A stable id such as ``"identified_set"`` or ``"unidentified_mass"``; when set, displays
        withhold the point estimate behind the caveat.
        """
        if self.reasoning is not None:
            limit = self.reasoning.rendering_limitation()
            if limit is not None:
                return limit
        mass = self._display_mass()
        return mass_limitation(mass, identified_set=self.structural_identified_set is not None)

    def _display_mass(self) -> float | None:
        """The unidentified mass every renderer of this result shows.

        One precedence rule, in :func:`._slots.display_mass`, so ``repr()`` and
        the notebook callout never quote different numbers for the same result.
        """
        return display_mass(
            self.structural_unidentified_mass,
            self.posterior.unidentified_mass if self.posterior is not None else None,
        )
