"""Quasi-experimental designs: difference in differences, synthetic control, discontinuities.

Each query names a design whose identifying assumption replaces randomization:
:class:`DifferenceInDifferences`, :class:`PanelDifferenceInDifferences`,
:class:`StaggeredAdoption`, :class:`StaggeredRollout`, :class:`CovariateAdjustedDiD` and
:class:`AugmentedPanelDiD` (parallel untreated trends); :class:`SyntheticControl` and
:class:`SyntheticDifferenceInDifferences` (weighted donors reproduce the untreated path);
:class:`SharpRegressionDiscontinuity`, :class:`FuzzyRegressionDiscontinuity` and
:class:`RegressionKink` (continuity at a cutoff); :class:`PeriodHistoryMatch`; and
:class:`IvBounds` (partial identification). Pass a query to :func:`antecedent.analyze`.

Every result states its ``assumptions``, what its ``uncertainty`` covers and its
``support_status``. The direct utilities :func:`estimate_did`,
:func:`estimate_group_time_att` and :func:`estimate_categorical_did` add no support or interval
guarantee.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

import numpy as np

from . import _deprecation, _direct_evidence, _direct_status, _native
from ._data import as_columns
from ._native import difference_in_differences as _difference_in_differences
from ._native import group_time_att as _group_time_att
from ._prepared_contrasts import ContrastSetResult as _ContrastSetResult
from .errors import CausalUnsupportedError, CausalValueError
from .execution import Execution


def _binary(values: Iterable[Any], name: str) -> list[bool]:
    if type(values) is np.ndarray and values.ndim == 1 and values.dtype.kind in "biuf":
        # Convert the same snapshot we checked, including strided input.
        column = values.copy()
        if np.all((column == 0) | (column == 1)):
            return list[bool](column.astype(bool, copy=False).tolist())
        values = column
    encoded: list[bool] = []
    for value in values:
        if (
            isinstance(value, (bool, np.bool_))
            or isinstance(value, (int, float, np.integer, np.floating))
            and value in (0, 1)
        ):
            encoded.append(bool(value))
        else:
            raise CausalValueError(
                f"{name} values must be bool or encoded as 0/1; a column with more than two "
                "levels is a multi-level contrast. Next attempt: "
                "CategoricalDifferenceInDifferences, which contrasts each level with a "
                "declared reference level",
                reason_code="treatment_level_undeclared",
            )
    return encoded


def _raw_columns(data: Any) -> tuple[list[str], list[np.ndarray]]:
    """Read aligned columns without coercing subject identifiers to numbers."""
    if isinstance(data, Mapping):
        names = [str(name) for name in data]
        columns = [np.asarray(data[name]) for name in data]
    elif hasattr(data, "columns") and hasattr(data, "__getitem__"):
        names = [str(name) for name in data.columns]
        columns = [np.asarray(data[name]) for name in data.columns]
    else:
        names, numeric = as_columns(data)
        columns = [np.asarray(column) for column in numeric]
    if len(set(names)) != len(names):
        raise CausalValueError("quasi-experimental input column names must be unique")
    if any(column.ndim != 1 for column in columns):
        raise CausalValueError("quasi-experimental inputs require one-dimensional columns")
    if columns and len({len(column) for column in columns}) != 1:
        raise CausalValueError("quasi-experimental input columns must have equal row counts")
    return names, columns


@dataclass(frozen=True, slots=True)
class DifferenceInDifferences:
    """A repeated-cross-section 2x2 DiD query with declared design columns.

    This point-only query assumes parallel untreated trends, no anticipation,
    stable treatment assignment, and no interference. The function cannot
    verify those assumptions from the observed table.
    """

    outcome: str
    treated: str
    post: str

    def __post_init__(self) -> None:
        for name in ("outcome", "treated", "post"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise CausalValueError(f"{name} must be a non-empty column name")
        if self.treated == self.post or self.outcome in (self.treated, self.post):
            raise CausalValueError("outcome, treated, and post must name distinct columns")


@dataclass(frozen=True, slots=True)
class DifferenceInDifferencesEstimate:
    """Point-only repeated-cross-section 2x2 DiD result."""

    estimate: float
    uncertainty: str = "point_only"
    design: str = "repeated_cross_section_2x2"
    assumptions: tuple[str, ...] = (
        "parallel_untreated_trends",
        "no_anticipation",
        "stable_treatment_assignment",
        "no_interference",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )


@dataclass(frozen=True, slots=True)
class PanelDifferenceInDifferences:
    """A two-period panel or repeated-cross-section DiD design.

    Subject IDs must identify the same unit at pre and post. Treatment is
    stable within subject. Repeated cross sections sample each subject once, so they need no
    subject column: with ``subject=None`` every row is its own sampled subject.
    Estimation reports a pointwise cluster-robust
    standard error, using subject IDs by default or an optional higher-level
    cluster column. Clusters must belong to one treatment group; a shared
    cluster across groups is refused. With two periods, parallel untreated
    trends is an identifying assumption and cannot be tested from pre-trends.
    The design does not support staggered adoption or missing waves.

    ``weights="w"`` names a column of sampling weights of the balanced panel (both rows of a
    subject carry the subject's weight). The estimate is the difference of the two groups'
    weighted mean change scores in the weighted population; the standard error is the cluster
    score sandwich over sampling-weighted scores, treating clusters as the independent primary
    sampling units. Weights are normalized to mean one (the estimate does not depend on their
    scale), subjects of weight zero are excluded and counted, the Kish effective sample size is
    reported, and no interval is published.
    """

    outcome: str
    subject: str | None
    treated: str
    post: str
    cluster: str | None = None
    sampling: Literal["balanced_panel", "repeated_cross_section"] = "balanced_panel"
    weights: str | None = None

    @classmethod
    def repeated_cross_section(
        cls,
        outcome: str,
        subject: str | None,
        treated: str,
        post: str,
        *,
        cluster: str | None = None,
    ) -> PanelDifferenceInDifferences:
        """Bind one sampled subject per row across two periods.

        ``subject`` names the column of sampled-unit IDs; ``None`` makes every row its own
        subject, as a repeated cross-section with no repeated units has.
        """
        return cls(outcome, subject, treated, post, cluster, "repeated_cross_section")

    def __post_init__(self) -> None:
        if self.subject is None and self.sampling != "repeated_cross_section":
            raise CausalValueError(
                "a balanced panel needs a subject column; only a repeated cross-section may "
                "leave subject=None"
            )
        fields = tuple(
            value
            for value in (self.outcome, self.subject, self.treated, self.post)
            if value is not None or self.sampling != "repeated_cross_section"
        )
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise CausalValueError(
                "outcome, subject, treated, and post must be non-empty column names"
            )
        if len(set(fields)) != len(fields):
            raise CausalValueError("outcome, subject, treated, and post must name distinct columns")
        if self.cluster is not None and (
            not isinstance(self.cluster, str) or not self.cluster.strip() or self.cluster in fields
        ):
            raise CausalValueError("cluster must be a distinct non-empty column name")
        if self.sampling not in ("balanced_panel", "repeated_cross_section"):
            raise CausalValueError("sampling must be balanced_panel or repeated_cross_section")
        if self.weights is not None:
            if (
                not isinstance(self.weights, str)
                or not self.weights.strip()
                or self.weights in fields
                or self.weights == self.cluster
            ):
                raise CausalValueError("weights must be a distinct non-empty column name")
            if self.sampling != "balanced_panel":
                raise CausalUnsupportedError(
                    "weights= are read by the balanced two-period panel DiD; a repeated "
                    "cross-section has no sampling-weighted contrast",
                    reason_code="option_not_applicable",
                )


@dataclass(frozen=True, slots=True)
class PanelDifferenceInDifferencesEstimate:
    """DiD estimate with a support-gated pointwise cluster interval."""

    estimate: float
    standard_error: float
    treated_subjects: int
    control_subjects: int
    clusters: int
    uncertainty: str = "cluster_robust_se_only_pointwise_cr1_unsupported"
    interval_95: tuple[float, float] | None = None
    design: str = "balanced_two_period_panel"
    assumptions: tuple[str, ...] = (
        "parallel_untreated_trends",
        "no_anticipation",
        "stable_treatment_assignment_within_subject",
        "complete_pre_post_panel",
        "no_interference",
        "independent_sampling_clusters",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    cohort: int | None = None
    period: int | None = None


@dataclass(frozen=True, slots=True)
class StaggeredAdoption:
    """Balanced-panel staggered-adoption design using cohort 0 as never treated."""

    outcome: str
    subject: str
    period: str
    cohort: str
    target_cohort: int | None = None
    target_period: int | None = None
    cluster: str | None = None
    event_study: bool = False

    def __post_init__(self) -> None:
        fields = (self.outcome, self.subject, self.period, self.cohort)
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise CausalValueError(
                "outcome, subject, period, and cohort must be non-empty column names"
            )
        if len(set(fields)) != len(fields):
            raise CausalValueError(
                "outcome, subject, period, and cohort must name distinct columns"
            )
        if self.event_study and (self.target_cohort is not None or self.target_period is not None):
            raise CausalValueError(
                "event study compares all cohorts and cannot select a single cohort-period target"
            )
        if (self.target_cohort is None) != (self.target_period is None):
            raise CausalValueError("target_cohort and target_period must be supplied together")
        if self.target_cohort is not None and (
            isinstance(self.target_cohort, bool)
            or not isinstance(self.target_cohort, int)
            or isinstance(self.target_period, bool)
            or not isinstance(self.target_period, int)
            or self.target_cohort <= 1
            or self.target_period < self.target_cohort
        ):
            raise CausalValueError(
                "selected staggered comparison needs cohort > 1 and period >= cohort"
            )
        if self.cluster is not None and (
            not isinstance(self.cluster, str) or not self.cluster.strip() or self.cluster in fields
        ):
            raise CausalValueError("cluster must be a distinct non-empty column name")


@dataclass(frozen=True, slots=True)
class GroupTimeATT:
    """One group-time average treatment effect on the treated, ``ATT(g, t)``.

    The effect at ``period`` on subjects first treated in ``cohort``, against the never-treated
    controls.

    Fields:

    * ``cohort`` / ``period`` / ``event_time`` -- the adoption cohort, the calendar period, and
      ``period - cohort``.
    * ``estimate`` and ``standard_error`` -- the ATT and its pointwise cluster-robust standard
      error.
    * ``treated_subjects``, ``control_subjects`` and ``clusters`` -- the support behind the cell.
    """

    cohort: int
    period: int
    event_time: int
    estimate: float
    standard_error: float
    treated_subjects: int
    control_subjects: int
    clusters: int


@dataclass(frozen=True, slots=True)
class StaggeredAdoptionEstimate:
    """Group-time effects of a balanced staggered-adoption panel.

    Returned by :func:`estimate_group_time_att`. Point estimates with pointwise standard errors;
    no p-values or confidence intervals, and pre-trends are not tested.

    * ``effects`` -- one :class:`GroupTimeATT` per cohort and period.
    * ``control_group`` -- the comparison group (never-treated, cohort ``0``).

    ``uncertainty``, ``design``, ``assumptions``, ``support_status`` and ``diagnostics`` are fixed
    labels: what the reported uncertainty covers, the design, the identifying premises, the
    support standing and what was and was not checked.
    """

    effects: tuple[GroupTimeATT, ...]
    control_group: str = "never_treated_cohort_0"
    uncertainty: str = "cluster_robust_se_only_pointwise_cr1_unsupported"
    design: str = "balanced_staggered_adoption_group_time_att"
    assumptions: tuple[str, ...] = (
        "cohort_specific_parallel_untreated_trends",
        "no_anticipation",
        "absorbing_treatment_after_adoption",
        "never_treated_controls_are_valid",
        "no_interference",
        "balanced_panel",
        "independent_sampling_clusters",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )
    diagnostics: tuple[str, ...] = (
        "comparison_support_counts_reported_per_cohort_period",
        "pretrend_not_tested",
        "positivity_not_inferred_from_counts",
        "pointwise_cluster_robust_se_uses_g_over_g_minus_one_correction",
        "no_p_values_or_confidence_intervals_reported",
    )


@dataclass(frozen=True, slots=True)
class StaggeredEventTimeEffect:
    """One cohort and event time of a staggered-adoption event study.

    Fields as :class:`GroupTimeATT`, plus ``interval_95``: the supported pointwise interval of a
    post-adoption cell, or ``None``.
    """

    cohort: int
    period: int
    event_time: int
    estimate: float
    standard_error: float
    treated_subjects: int
    control_subjects: int
    clusters: int
    interval_95: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class StaggeredEventStudyEstimate:
    """Cohort event times with supported post-adoption pointwise intervals."""

    effects: tuple[StaggeredEventTimeEffect, ...]
    control_group: str = "never_treated_cohort_0"
    uncertainty: str = "cluster_robust_se_only_pointwise_cr1_unsupported"
    design: str = "balanced_staggered_adoption_event_study"
    assumptions: tuple[str, ...] = (
        "cohort_specific_parallel_untreated_trends",
        "no_anticipation",
        "absorbing_treatment_after_adoption",
        "never_treated_controls_are_valid",
        "no_interference",
        "balanced_panel",
        "independent_sampling_clusters",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    diagnostics: tuple[str, ...] = (
        "cohort_specific_effects_reported_by_event_time",
        "event_time_minus_one_is_reference_and_omitted",
        "pre_adoption_estimates_are_descriptive_diagnostics_not_a_test",
        "comparison_support_counts_reported_per_cohort_event_time",
        "positivity_not_inferred_from_counts",
        "pointwise_cluster_robust_se_uses_g_over_g_minus_one_correction",
        "post_adoption_intervals_are_pointwise_not_simultaneous",
        "pre_adoption_contrasts_have_no_intervals_or_pretrend_test",
    )


@dataclass(frozen=True, slots=True)
class StaggeredRollout:
    """Heterogeneity-robust staggered rollout that never uses already-treated controls.

    ``cohort`` holds each row's first treated period (0 for never treated); the panel may
    be unbalanced for every estimator and is read as observed, with no observation invented
    and no unrelated period joined. ``estimator`` is
    ``callaway_santanna`` (group-time 2x2 comparisons), ``sun_abraham`` (interaction-weighted
    cohort-by-event-time contrasts; on an unbalanced panel the saturated cohort-by-period
    regression over the observed unit-periods, which uses a period only where a comparison
    unit is observed and linked to the cohort's base period) or ``imputation`` (untreated
    outcomes imputed from unit and period effects fitted on untreated rows).
    ``observation`` declares the process that decides which unit-periods are observed:
    ``ignorable_given_cohort`` (the default; being observed is unrelated to the untreated
    outcome trend within cohort, an untestable assumption recorded with the result) or
    ``informative``, which is refused unless ``attrition_shift_bound`` declares the largest
    amount (in outcome units) by which the treated units a cohort fails to observe may differ
    in change from those it observes; the result then reports an assumption-dependent range
    (``assumption_range_lower``/``assumption_range_upper`` diagnostics, with the slope and the
    tipping shift), which is not a confidence interval. Per-cohort
    support (units, rows, units observed at the base period, estimated and dropped cells) and
    the dropped unit-periods are reported as ``cohort_<g>_*`` and ``dropped_*`` diagnostics. ``comparison`` is ``never_treated`` or
    ``not_yet_treated``; ``nuisance`` says how the baseline ``covariates`` (read at each unit's
    first observed row) adjust a comparison; ``base_period`` is ``varying`` or ``universal``;
    ``aggregation`` (``simple``, ``dynamic``, ``group`` or ``calendar``) defines the scalar
    summary; ``anticipation`` is the number of periods units may respond before adoption.
    ``resampling`` (``cluster_bootstrap`` or ``cluster_multiplier``) refits the whole procedure
    on ``replicates`` reweightings of whole clusters and reports pointwise intervals and
    simultaneous bands. The result is ``result.quasi_rollout``; its support and calibration
    status are on the result's inspection. Under ``Bayesian`` inference the whole procedure is refit on flat-Dirichlet
    whole-unit weights (a Bayesian bootstrap): the section reports posterior means with
    credible intervals and bands beside the posterior; ``resampling=`` is frequentist and
    is refused there.
    """

    outcome: str
    subject: str
    period: str
    cohort: str
    cluster: str | None = None
    estimator: Literal["callaway_santanna", "sun_abraham", "imputation"] = "callaway_santanna"
    comparison: Literal["never_treated", "not_yet_treated"] = "never_treated"
    nuisance: Literal["outcome_regression", "inverse_probability_weighting", "doubly_robust"] = (
        "doubly_robust"
    )
    base_period: Literal["varying", "universal"] = "varying"
    aggregation: Literal["simple", "dynamic", "group", "calendar"] = "simple"
    anticipation: int = 0
    covariates: Sequence[str] = ()
    resampling: Literal["cluster_bootstrap", "cluster_multiplier"] | None = None
    replicates: int | None = None
    observation: Literal["ignorable_given_cohort", "informative"] = "ignorable_given_cohort"
    attrition_shift_bound: float | None = None

    def __post_init__(self) -> None:
        fields = (self.outcome, self.subject, self.period, self.cohort)
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise CausalValueError(
                "outcome, subject, period, and cohort must be non-empty column names"
            )
        if len(set(fields)) != len(fields):
            raise CausalValueError(
                "outcome, subject, period, and cohort must name distinct columns"
            )
        if self.cluster is not None and (
            not isinstance(self.cluster, str) or not self.cluster.strip() or self.cluster in fields
        ):
            raise CausalValueError("cluster must be a distinct non-empty column name")
        _check_choice(self.estimator, "estimator", _ROLLOUT_ESTIMATORS)
        _check_choice(self.comparison, "comparison", _DID_COMPARISONS)
        _check_choice(self.nuisance, "nuisance", _DID_NUISANCE)
        _check_choice(self.base_period, "base_period", _DID_BASE_PERIODS)
        _check_choice(self.aggregation, "aggregation", _DID_AGGREGATIONS)
        _check_choice(self.observation, "observation", _OBSERVATION_PROCESSES)
        if self.attrition_shift_bound is not None and (
            self.observation != "informative"
            or isinstance(self.attrition_shift_bound, (bool, np.bool_))
            or not isinstance(self.attrition_shift_bound, (int, float, np.integer, np.floating))
            or not np.isfinite(self.attrition_shift_bound)
            or self.attrition_shift_bound < 0
        ):
            raise CausalValueError(
                "attrition_shift_bound is a finite non-negative bound on an informative "
                "observation process"
            )
        if (
            isinstance(self.anticipation, (bool, np.bool_))
            or not isinstance(self.anticipation, (int, np.integer))
            or self.anticipation < 0
        ):
            raise CausalValueError("anticipation must be a non-negative integer")
        taken = (*fields, *((self.cluster,) if self.cluster is not None else ()))
        object.__setattr__(self, "covariates", _column_tuple(self.covariates, "covariates", taken))
        _check_resampling(self)


@dataclass(frozen=True, slots=True)
class CovariateAdjustedDiD:
    """Two-period panel DiD with parallel untreated trends conditional on baseline covariates.

    Columns follow :class:`PanelDifferenceInDifferences` (a balanced two-period panel of
    ``subject`` rows); ``covariates`` name the baseline covariates, read at each subject's
    first row. ``nuisance`` is ``outcome_regression``, ``inverse_probability_weighting`` or
    ``doubly_robust``. ``resampling`` refits the whole procedure on whole-cluster
    reweightings. The result is ``result.quasi_rollout``, with its support and calibration status.
    ``Bayesian`` inference refits it on flat-Dirichlet whole-unit weights (a Bayesian
    bootstrap) and reports credible intervals beside the posterior.
    """

    outcome: str
    subject: str
    treated: str
    post: str
    covariates: Sequence[str]
    cluster: str | None = None
    nuisance: Literal["outcome_regression", "inverse_probability_weighting", "doubly_robust"] = (
        "doubly_robust"
    )
    resampling: Literal["cluster_bootstrap", "cluster_multiplier"] | None = None
    replicates: int | None = None

    def __post_init__(self) -> None:
        fields = (self.outcome, self.subject, self.treated, self.post)
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise CausalValueError(
                "outcome, subject, treated, and post must be non-empty column names"
            )
        if len(set(fields)) != len(fields):
            raise CausalValueError("outcome, subject, treated, and post must name distinct columns")
        if self.cluster is not None and (
            not isinstance(self.cluster, str) or not self.cluster.strip() or self.cluster in fields
        ):
            raise CausalValueError("cluster must be a distinct non-empty column name")
        _check_choice(self.nuisance, "nuisance", _DID_NUISANCE)
        taken = (*fields, *((self.cluster,) if self.cluster is not None else ()))
        covariates = _column_tuple(self.covariates, "covariates", taken)
        if not covariates:
            raise CausalValueError(
                "CovariateAdjustedDiD needs at least one covariate; use "
                "PanelDifferenceInDifferences for an unadjusted two-period panel"
            )
        object.__setattr__(self, "covariates", covariates)
        _check_resampling(self)


@dataclass(frozen=True, slots=True)
class DesignEffect:
    """One reported effect of a rollout, synthetic-panel or local-ratio design.

    ``kind`` is ``overall`` (the scalar summary), ``group_time``, ``event_time``, ``group``,
    ``calendar``, ``pre_trend`` (a falsification contrast), ``period`` or ``unit``.
    ``interval`` is pointwise 95%; ``band`` is the simultaneous 95% band over the effects of
    the same kind. Neither is calibrated.
    """

    kind: str
    estimate: float
    standard_error: float | None = None
    interval: tuple[float, float] | None = None
    band: tuple[float, float] | None = None
    group: int | None = None
    period: int | None = None
    event_time: int | None = None
    unit: str | None = None
    treated: int = 0
    comparison: int = 0


@_deprecation.fields_deprecated(calibration="the result's measurement")
@dataclass(frozen=True, slots=True)
class QuasiRolloutEstimate:
    """Heterogeneity-robust or covariate-adjusted DiD, conformal or multi-unit synthetic panel,
    or optioned local ratio. The first effect is the scalar summary. ``supported`` is true
    only for a local-ratio design a support row admits; the calibration of every interval is
    not_measured."""

    design: str
    method: str
    effects: tuple[DesignEffect, ...]
    uncertainty: str
    replicates_requested: int = 0
    replicates_ok: int = 0
    replicates_failed: int = 0
    critical_value: float | None = None
    diagnostics: tuple[tuple[str, float], ...] = ()
    calibration: str = "not_measured"
    supported: bool = False

    @property
    def overall(self) -> DesignEffect | None:
        """The scalar summary."""
        return self.effects[0] if self.effects else None

    def effects_of(self, kind: str) -> tuple[DesignEffect, ...]:
        """The reported effects of one ``kind``."""
        return tuple(effect for effect in self.effects if effect.kind == kind)

    def diagnostic(self, name: str) -> float | None:
        """The named numeric diagnostic, when present."""
        for key, value in self.diagnostics:
            if key == name:
                return value
        return None


@dataclass(frozen=True, slots=True)
class SyntheticControl:
    """Synthetic control with one treated unit and donor pool.

    The panel is balanced by default. ``observed_window_support=True`` reads an unbalanced
    panel over the treated unit's observed window: the weights are fitted on the treated
    unit's observed pre-intervention periods, the effect averages its observed
    post-intervention periods, and the donors are the units observed in every one of those
    periods (the others are excluded and listed in the result's diagnostics). Nothing is
    imputed and no period the treated unit lacks is read. A treated unit with fewer than two
    observed pre-periods or no observed post-period, or fewer than three donors observed
    through the window, is refused. It applies to the simplex and ridge-augmented point fit; the
    randomization test, conformal or staggered intervals and the Bayesian posterior read a
    balanced panel and are refused with it. That being observed is unrelated to the untreated
    outcome is an untestable assumption recorded with the result.
    """

    outcome: str
    unit: str
    period: str
    treated_unit: str
    intervention_period: int
    uniform_unit_randomization: bool = False
    sharp_null_effect: float | None = None
    augmentation_ridge: float | None = None
    #: Conformal intervals for the single treated unit (unsupported, calibration not_measured);
    #: under ``Bayesian`` inference, posterior predictive per-period intervals instead.
    conformal: bool = False
    #: Staggered adoptions ``(unit, adoption period)`` fitted against never-treated donors,
    #: including ``(treated_unit, intervention_period)``; placebo-variance intervals.
    adoptions: Sequence[tuple[str, int]] | None = None
    placebo_replicates: int = 0
    observed_window_support: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.observed_window_support, bool):
            raise CausalValueError("observed_window_support must be boolean")
        if not isinstance(self.conformal, bool):
            raise CausalValueError("conformal must be boolean")
        if self.conformal and self.adoptions is not None:
            raise CausalValueError(
                "conformal intervals cover one treated unit; staggered adoptions use "
                "placebo-variance intervals, so declare one or the other"
            )
        _bind_adoptions(self)
        if not isinstance(self.uniform_unit_randomization, bool):
            raise CausalValueError("uniform_unit_randomization must be boolean")
        if self.sharp_null_effect is not None and (
            not self.uniform_unit_randomization
            or isinstance(self.sharp_null_effect, (bool, np.bool_))
            or not isinstance(self.sharp_null_effect, (int, float, np.integer, np.floating))
            or not np.isfinite(self.sharp_null_effect)
        ):
            raise CausalValueError("finite sharp_null_effect requires uniform_unit_randomization")
        if self.augmentation_ridge is not None and (
            not isinstance(self.augmentation_ridge, (int, float, np.integer, np.floating))
            or isinstance(self.augmentation_ridge, (bool, np.bool_))
            or not np.isfinite(self.augmentation_ridge)
            or self.augmentation_ridge <= 0
        ):
            raise CausalValueError("augmentation_ridge must be finite and positive")
        fields = (self.outcome, self.unit, self.period)
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise CausalValueError("outcome, unit, and period must be non-empty column names")
        if len(set(fields)) != len(fields):
            raise CausalValueError("outcome, unit, and period must name distinct columns")
        if not isinstance(self.treated_unit, str) or not self.treated_unit:
            raise CausalValueError("treated_unit must be a non-empty string unit ID")
        if (
            isinstance(self.intervention_period, (bool, np.bool_))
            or not isinstance(self.intervention_period, (int, np.integer))
            or self.intervention_period <= 0
        ):
            raise CausalValueError("intervention_period must be a positive integer")


@dataclass(frozen=True, slots=True)
class ObservedWindowSupport:
    """What a synthetic control read of an unbalanced panel.

    The weights were fitted on ``pre_periods`` (the treated unit's observed pre-intervention
    periods) and the effect averages ``post_periods``. ``donors_dropped`` lists each excluded
    unit with the number of window periods it misses; ``unread_rows`` counts observed
    unit-periods no estimate read. Nothing was imputed.
    """

    pre_periods: tuple[int, ...]
    post_periods: tuple[int, ...]
    donors_used: int
    donors_dropped: tuple[tuple[str, int], ...]
    unread_rows: int


@dataclass(frozen=True, slots=True)
class SyntheticControlEstimate:
    """The effect on one treated unit from a synthetic control built from donor units.

    The result of a :class:`SyntheticControl` query. Read ``estimate`` (the average post-period
    gap between the treated unit and its synthetic control), then ``pre_treatment_rmse`` (how
    well the donors reproduce the treated unit before the intervention) and ``donor_weights``.

    * ``placebo_effects`` and ``placebo_rank_p_value`` -- in-space placebos; the rank assumes
      exchangeable donors and is not calibrated.
    * ``effective_donors``, ``n_donors``, ``n_pre_periods`` and ``n_post_periods`` -- the
      support of the fit.
    * ``randomization_*`` -- the assignment test, when one was requested.
    * ``unadjusted_effect``, ``outcome_model_correction`` and ``augmentation_ridge`` -- the parts
      of an augmented (outcome-model corrected) synthetic control, when used.
    * ``observed_window`` -- the :class:`ObservedWindowSupport` of an unbalanced panel.

    ``uncertainty``, ``design``, ``assumptions``, ``support_status`` and ``diagnostics`` are fixed
    labels: what the reported uncertainty covers, the design, the identifying premises, the
    support standing and what was and was not checked.
    """

    estimate: float
    pre_treatment_rmse: float
    donor_weights: tuple[tuple[str, float], ...]
    placebo_effects: tuple[float, ...]
    placebo_rank_p_value: float
    effective_donors: float
    n_donors: int
    n_pre_periods: int
    n_post_periods: int
    randomization_p_value: float | None = None
    randomization_null_effect: float | None = None
    randomization_statistics: tuple[tuple[str, float], ...] = ()
    unadjusted_effect: float | None = None
    outcome_model_correction: float | None = None
    augmentation_ridge: float | None = None
    observed_window: ObservedWindowSupport | None = None
    uncertainty: str = "point_only_with_unsupported_placebo_rank"
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    diagnostics: tuple[str, ...] = (
        "placebo_rank_assumes_exchangeable_donors_and_is_not_calibrated",
    )
    design: str = "balanced_panel_synthetic_control"
    assumptions: tuple[str, ...] = (
        "no_anticipation",
        "stable_treatment_after_intervention",
        "convex_donor_combination_is_a_valid_counterfactual",
        "no_interference_between_units",
        "no_concurrent_treated_unit_specific_shock",
    )


@dataclass(frozen=True, slots=True)
class SyntheticDifferenceInDifferences:
    """Balanced-panel SDID with optional exact uniform-unit assignment test."""

    outcome: str
    unit: str
    period: str
    treated_unit: str
    intervention_period: int
    uniform_unit_randomization: bool = False
    sharp_null_effect: float | None = None
    #: Staggered adoptions ``(unit, adoption period)``, including
    #: ``(treated_unit, intervention_period)``; placebo-variance intervals.
    adoptions: Sequence[tuple[str, int]] | None = None
    placebo_replicates: int = 0

    def __post_init__(self) -> None:
        _bind_adoptions(self)
        if not isinstance(self.uniform_unit_randomization, bool):
            raise CausalValueError("uniform_unit_randomization must be boolean")
        if self.sharp_null_effect is not None and (
            not self.uniform_unit_randomization
            or isinstance(self.sharp_null_effect, (bool, np.bool_))
            or not isinstance(self.sharp_null_effect, (int, float, np.integer, np.floating))
            or not np.isfinite(self.sharp_null_effect)
        ):
            raise CausalValueError("finite sharp_null_effect requires uniform_unit_randomization")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.outcome, self.unit, self.period)
        ):
            raise CausalValueError("outcome, unit, and period must be non-empty column names")
        if len({self.outcome, self.unit, self.period}) != 3:
            raise CausalValueError("outcome, unit, and period must name distinct columns")
        if not isinstance(self.treated_unit, str) or not self.treated_unit:
            raise CausalValueError("treated_unit must be a non-empty string unit ID")
        if (
            isinstance(self.intervention_period, (bool, np.bool_))
            or not isinstance(self.intervention_period, (int, np.integer))
            or self.intervention_period <= 0
        ):
            raise CausalValueError("intervention_period must be a positive integer")


@dataclass(frozen=True, slots=True)
class SyntheticDifferenceInDifferencesEstimate:
    """The effect on a treated unit by synthetic difference in differences (unit and time weights).

    The result of a :class:`SyntheticDifferenceInDifferences` query. Read ``estimate``, then
    ``pre_treatment_rmse``, ``donor_weights`` and ``time_weights`` (both simplex-constrained).
    ``randomization_*`` holds the exact uniform-unit assignment test when it was requested. A point
    estimate: no interval or calibrated inference.

    ``uncertainty``, ``design``, ``assumptions``, ``support_status`` and ``diagnostics`` are fixed
    labels: what the reported uncertainty covers, the design, the identifying premises, the
    support standing and what was and was not checked.
    """

    estimate: float
    pre_treatment_rmse: float
    donor_weights: tuple[tuple[str, float], ...]
    time_weights: tuple[tuple[int, float], ...]
    n_donors: int
    n_pre_periods: int
    n_post_periods: int
    randomization_p_value: float | None = None
    randomization_null_effect: float | None = None
    randomization_statistics: tuple[tuple[str, float], ...] = ()
    randomization_ranking_tolerance: float | None = None
    uncertainty: str = "point_only"
    design: str = "balanced_panel_synthetic_difference_in_differences"
    assumptions: tuple[str, ...] = (
        "no_anticipation",
        "stable_treatment_after_intervention",
        "convex_unit_and_time_weights_represent_untreated_counterfactual_trends",
        "no_interference_between_units",
        "no_concurrent_treated_unit_specific_shock",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    diagnostics: tuple[str, ...] = (
        "balanced_panel_and_two_pre_periods_required",
        "unit_and_time_weights_are_simplex_constrained",
        "pre_fit_rmse_reported_without_acceptance_threshold",
        "no_interval_or_calibrated_inference",
    )


@dataclass(frozen=True, slots=True)
class AugmentedPanelDiD:
    """Panel ATT using supplied propensity and untreated-change predictions."""

    outcome_pre: str
    outcome_post: str
    subject: str
    treated: str
    propensity: str
    untreated_change_prediction: str
    predictions_cross_fitted: bool = False
    cluster: str | None = None
    #: Whole-cluster resample of the procedure (``cluster_bootstrap`` or
    #: ``cluster_multiplier``); the supplied nuisance columns are held fixed.
    resampling: Literal["cluster_bootstrap", "cluster_multiplier"] | None = None
    replicates: int | None = None

    def __post_init__(self) -> None:
        _check_resampling(self)
        names = (
            self.outcome_pre,
            self.outcome_post,
            self.subject,
            self.treated,
            self.propensity,
            self.untreated_change_prediction,
        )
        if any(not isinstance(value, str) or not value.strip() for value in names):
            raise CausalValueError("all augmented panel DiD column names must be non-empty")
        if len(set(names)) != len(names):
            raise CausalValueError("augmented panel DiD columns must be distinct")
        if not isinstance(self.predictions_cross_fitted, bool):
            raise CausalValueError("predictions_cross_fitted must be boolean")
        if self.cluster is not None and (
            not isinstance(self.cluster, str) or not self.cluster.strip() or self.cluster in names
        ):
            raise CausalValueError("cluster must be a distinct non-empty column name")


@dataclass(frozen=True, slots=True)
class AugmentedPanelDiDEstimate:
    """A panel ATT from caller-supplied propensity and untreated-change predictions (doubly robust).

    The result of an :class:`AugmentedPanelDiD` query. Consistent when either the propensity
    model or the untreated-change model is correct.

    * ``estimate`` -- the ATT.
    * ``treated_subjects`` / ``control_subjects`` / ``clusters`` -- the support.
    * ``propensity_min`` / ``propensity_max`` and ``effective_control_sample_size`` -- overlap
      diagnostics.
    * ``nuisance_predictions_cross_fitted`` -- the caller's declaration; it is not verified.
    * ``interval_95`` and ``standard_error`` -- present only when whole-cluster ``resampling`` was
      declared (calibration ``not_measured``, nuisance predictions held fixed).

    ``uncertainty``, ``design``, ``assumptions``, ``support_status`` and ``diagnostics`` are fixed
    labels: what the reported uncertainty covers, the design, the identifying premises, the
    support standing and what was and was not checked.
    """

    estimate: float
    treated_subjects: int
    control_subjects: int
    propensity_min: float
    propensity_max: float
    effective_control_sample_size: float
    nuisance_predictions_cross_fitted: bool
    clusters: int = 0
    uncertainty: str = "point_only"
    design: str = "augmented_panel_difference_in_differences"
    assumptions: tuple[str, ...] = (
        "conditional_parallel_untreated_trends_or_correct_untreated_change_model",
        "correct_propensity_model_or_correct_untreated_change_model",
        "no_anticipation",
        "no_interference",
        "strict_propensity_overlap",
        "supplied_nuisance_predictions_are_valid_for_the_evaluation_rows",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    diagnostics: tuple[str, ...] = (
        "propensity_range_and_weighted_control_effective_sample_size_reported",
        "cross_fitting_is_caller_declared_not_verified",
        "no_interval_or_calibrated_inference",
    )
    #: Whole-cluster resample interval when ``resampling`` was declared (calibration
    #: not_measured, nuisance predictions held fixed).
    interval_95: tuple[float, float] | None = None
    #: Whole-cluster resample standard error behind ``interval_95``; ``None`` without it.
    standard_error: float | None = None


@dataclass(frozen=True, slots=True)
class FuzzyRegressionDiscontinuity:
    """Fuzzy RD at a declared cutoff.

    ``bandwidth_rule="mse_optimal"`` selects the MSE-optimal plug-in window, capped at
    ``bandwidth``; ``temporal_replicates`` treats the running variable as calendar time and
    reports a block-bootstrap interval; ``density_test`` runs the manipulation test of the
    running variable at the cutoff; ``balance_covariates`` report their jumps at the cutoff.
    Any of these returns ``result.quasi_rollout``, with its support and calibration status.
    Under ``Bayesian`` inference ``mse_optimal`` selects the window and
    ``temporal_replicates`` gives a within-side block-bootstrap credible interval beside the
    posterior.
    """

    outcome: str
    treatment: str
    running: str
    cutoff: float
    bandwidth: float
    bandwidth_rule: Literal["declared", "mse_optimal"] = "declared"
    temporal_replicates: int | None = None
    density_test: bool = False
    balance_covariates: Sequence[str] = ()

    def __post_init__(self) -> None:
        _validate_rd_spec(self.outcome, self.treatment, self.running, self.cutoff, self.bandwidth)
        _bind_local_ratio_options(self)


@dataclass(frozen=True, slots=True)
class SharpRegressionDiscontinuity:
    """Sharp regression-discontinuity: treatment is a deterministic threshold rule.

    The design (the running variable is the treatment's only cause, and both act on
    the outcome) is fixed, so ``analyze`` needs neither a graph nor estimator/kwargs::

        ant.analyze(data, query=ant.quasi.SharpRegressionDiscontinuity(
            "outcome", "treatment", "running", cutoff=0.0, bandwidth=1.5))

    The effect is the local jump at the cutoff, reported as a
    ``local_at_cutoff`` target, not a population average. A treatment column that is
    not the threshold rule is refused rather than estimated as an ITT contrast (use
    :class:`FuzzyRegressionDiscontinuity` for imperfect compliance).

    ``se`` selects the analytic standard error of the jump coefficient: ``None``
    keeps the ``hc1`` residual-sandwich default; ``hc0`` / ``hc2`` / ``hc3`` are the
    other heteroskedasticity-robust variants and ``homoskedastic`` opts into the
    classical constant-variance formula.
    """

    _SE_KINDS = ("hc1", "homoskedastic", "hc0", "hc2", "hc3")

    outcome: str
    treatment: str
    running: str
    cutoff: float
    bandwidth: float
    se: str | None = None

    def __post_init__(self) -> None:
        _validate_rd_spec(self.outcome, self.treatment, self.running, self.cutoff, self.bandwidth)
        if self.se is not None and self.se not in self._SE_KINDS:
            raise CausalValueError(
                f"SharpRegressionDiscontinuity se must be one of {', '.join(self._SE_KINDS)}; "
                f"got {self.se!r}"
            )


@dataclass(frozen=True, slots=True)
class RegressionKink:
    """Regression kink at a declared cutoff; the options are those of
    :class:`FuzzyRegressionDiscontinuity`."""

    outcome: str
    treatment: str
    running: str
    cutoff: float
    bandwidth: float
    bandwidth_rule: Literal["declared", "mse_optimal"] = "declared"
    temporal_replicates: int | None = None
    density_test: bool = False
    balance_covariates: Sequence[str] = ()

    def __post_init__(self) -> None:
        _validate_rd_spec(self.outcome, self.treatment, self.running, self.cutoff, self.bandwidth)
        _bind_local_ratio_options(self)


@dataclass(frozen=True, slots=True)
class PeriodHistoryMatch:
    """Nearest-neighbor contrast on pre-outcome histories, matched inside calendar periods.

    ``history`` names the time-ordered history columns; their row-wise mean is the match score.
    A treated unit is matched only to a control of its own ``period`` (one period when absent), so
    a match never crosses a period. ``weight`` is a sampling-weight column and ``caliper`` a
    maximum absolute score distance. The estimand is the weighted effect on the matched treated
    units given the period and the history-mean score. The standard error is Abadie-Imbens for one
    match with replacement. With two or more matched periods the estimate also carries the
    fixed-b period interval, whose sampling units are the periods: an interval for the expected
    matched contrast, supported only when the fit meets the history-match support row (declared
    periods, no caliper, no weights, every treated unit matched, at least 8 matched periods of at
    least 25 pairs). A posterior of a
    matching contrast does not exist (a matching rule has no likelihood): ``Bayesian`` inference
    raises ``CausalUnsupportedError`` naming that premise and the next attempt. That attempt is
    ``estimator="bayesian.period_history_outcome_model"`` with ``Bayesian`` inference: the
    posterior of a Gaussian outcome model with period effects, the history-mean score and a
    treatment-by-score interaction centred at the treated mean, reported as the model-based
    effect on the treated units (a different estimand, equal sampling weights only). That
    posterior states its own support row in the result's diagnostics when the fit meets it (the
    default prior scale, at least 2,000 draws, 3 periods, 135 units and 50 units in each arm).
    """

    outcome: str
    treated: str
    history: Sequence[str]
    period: str | None = None
    weight: str | None = None
    caliper: float | None = None
    kind: Literal["period_history_match"] = field(
        default="period_history_match", init=False, repr=False
    )

    def __post_init__(self) -> None:
        names = [self.outcome, self.treated, *self.history]
        names.extend(name for name in (self.period, self.weight) if name is not None)
        if not self.history or any(not isinstance(name, str) or not name.strip() for name in names):
            raise CausalValueError("declare non-empty outcome, treated and history column names")
        if len(set(names)) != len(names):
            raise CausalValueError("outcome, treated, history, period and weight must be distinct")
        if self.caliper is not None and not (isfinite(self.caliper) and self.caliper >= 0.0):
            raise CausalValueError("caliper must be finite and non-negative")
        object.__setattr__(self, "history", tuple(self.history))


@_deprecation.fields_deprecated(calibration_measured="the result's measurement")
@dataclass(frozen=True, slots=True)
class PeriodHistoryMatchEstimate:
    """History-matched contrast with its matched pairs and its fixed-b period interval.

    The interval treats the calendar periods as the sampling units, so it is an interval for the
    expected matched contrast, not for the effect on the units this sample matched. ``supported``
    is ``True`` only when the fit meets the history-match support row: calendar periods declared,
    no caliper, no sampling weights, every treated unit matched, at least 8 matched periods and
    at least 25 matched pairs in each. Every other fit is unsupported.
    """

    contrast: float
    weight_total: float
    matched_queries: tuple[int, ...]
    matched_donors: tuple[int, ...]
    differences: tuple[float, ...]
    pair_weights: tuple[float, ...]
    unmatched_treated: tuple[int, ...]
    periods_matched: int
    uncertainty: str
    #: Abadie-Imbens standard error; ``None`` with fewer than two matched units.
    standard_error: float | None = None
    caliper: float | None = None
    #: Newey-West standard error over the matched periods; ``None`` with fewer than two.
    serial_standard_error: float | None = None
    #: Endpoints of the 95% Kiefer-Vogelsang fixed-b interval around the contrast.
    interval_lower: float | None = None
    interval_upper: float | None = None
    supported: bool = False
    calibration_measured: bool = False
    support_status: str = _direct_status.UNSUPPORTED_UNCALIBRATED
    #: Within-arm outcome variance of each matched treated unit and of the control it used, in
    #: pair order; empty exactly when ``standard_error`` is ``None``.
    query_variances: tuple[float, ...] = ()
    donor_variances: tuple[float, ...] = ()
    #: Calendar period of each matched treated unit, in pair order.
    pair_periods: tuple[int, ...] = ()
    #: Bartlett truncation lag of the Newey-West estimate; ``0`` when it is absent.
    serial_bandwidth: int = 0


@dataclass(frozen=True, slots=True)
class IvBounds:
    """Sharp bounds on the average effect of a binary treatment under a binary instrument.

    ``instrument``, ``treatment`` and ``outcome`` name 0/1 columns (``bool`` or ``0``/``1``);
    ``weight`` optionally names a non-negative sampling-weight column. The instrument is declared
    independent of the potential outcomes and excluded from the outcome; neither is checked.
    Those premises partially identify the effect, so the answer is an identified set
    (``result.answer.kind == "bounds"``), never a point. ``bootstrap=`` adds an Imbens-Manski
    interval about the set from row-bootstrap endpoint replicates; ``Bayesian`` inference reports
    the Bayesian-bootstrap posterior of the endpoints. Rows are independent subjects, so a
    declared dependent-series, trajectory or clustered sampling design refuses the row-level
    draw. The interval is stated for the endpoints of the identified set, not for a point effect;
    the result states ``supported`` when it comes from at least 500 unweighted complete rows and
    at least 399 bootstrap replicates (400 posterior draws), none left out, and is unsupported
    otherwise. The calibration label is not_measured.
    """

    outcome: str
    treatment: str
    instrument: str
    weight: str | None = None
    kind: Literal["iv_bounds"] = field(default="iv_bounds", init=False, repr=False)

    def __post_init__(self) -> None:
        names = [self.outcome, self.treatment, self.instrument]
        if self.weight is not None:
            names.append(self.weight)
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise CausalValueError("declare non-empty outcome, treatment and instrument names")
        if len(set(names)) != len(names):
            raise CausalValueError("outcome, treatment, instrument and weight must be distinct")


@dataclass(frozen=True, slots=True)
class IvBoundsInterval:
    """Sampling interval about the identified set of an :class:`IvBounds` study."""

    level: float
    lower: float
    upper: float
    lower_se: float
    upper_se: float
    critical_value: float
    width_retained: bool
    replicates: int
    infeasible: int
    method: str


@dataclass(frozen=True, slots=True)
class IvBoundsPosterior:
    """Bayesian-bootstrap posterior summary of the endpoints of an :class:`IvBounds` study."""

    n_draws: int
    infeasible_draws: int
    lower_mean: float
    upper_mean: float
    lower_sd: float
    upper_sd: float


@_deprecation.fields_deprecated(calibration="the result's measurement")
@dataclass(frozen=True, slots=True)
class IvBoundsEstimate:
    """Identified set of average effects under a binary instrument. Never a point.

    ``cells`` is the observed law ``P(Y=y, D=d | Z=z)``, instrument arm major, cell order
    ``(0,0) (1,0) (0,1) (1,1)``; the bounds are recomputable from it. ``supported`` is ``True``
    when the fit met a row of the graphless support table (family ``iv_bounds``): a 95% interval
    for the endpoints of the set from at least 500 unweighted complete rows and at least 399
    row-bootstrap replicates or 400 posterior draws, none left out. Every other fit is
    unsupported.
    """

    lower: float
    upper: float
    cells: tuple[float, ...]
    arm_weights: tuple[float, ...]
    rows: int
    rows_dropped: int
    uncertainty: str
    interval: IvBoundsInterval | None = None
    posterior: IvBoundsPosterior | None = None
    calibration: str = "not_measured"
    supported: bool = False


@dataclass(frozen=True, slots=True)
class LocalPolynomialRatioEstimate:
    """A fuzzy regression-discontinuity or kink effect: a ratio of two local-polynomial estimates.

    ``estimate`` is ``reduced_form_discontinuity / first_stage_discontinuity`` at the cutoff (jumps
    in level, or in slope for a kink),
    read as a local complier effect under the exclusion and monotonicity assumptions.

    * ``standard_error``, ``ci_lower`` and ``ci_upper`` -- the delta-method standard error and
      interval described by ``uncertainty`` (fixed bandwidth).
    * ``reduced_form_standard_error`` and ``first_stage_standard_error`` -- the two components.
    * ``observations_left`` / ``observations_right`` -- rows within the bandwidth on each side.
    * ``cutoff``, ``bandwidth`` and ``kink`` -- the design actually used.

    ``uncertainty``, ``design``, ``assumptions``, ``support_status`` and ``diagnostics`` are fixed
    labels: what the reported uncertainty covers, the design, the identifying premises, the
    support standing and what was and was not checked.
    """

    estimate: float
    reduced_form_discontinuity: float
    first_stage_discontinuity: float
    observations_left: int
    observations_right: int
    standard_error: float
    ci_lower: float | None
    ci_upper: float | None
    reduced_form_standard_error: float | None
    first_stage_standard_error: float | None
    cutoff: float | None = None
    bandwidth: float | None = None
    kink: bool | None = None
    uncertainty: str = "rbc_hc0_delta_normal_fixed_bandwidth"
    design: str = "fuzzy_regression_discontinuity_local_quadratic"
    assumptions: tuple[str, ...] = (
        "potential_outcome_regression_is_smooth_at_cutoff",
        "no_precise_manipulation_of_running_variable",
        "exclusion_restriction_for_threshold_instrument",
        "monotonicity_for_local_complier_interpretation",
        "independent_observations_within_bandwidth",
        "no_interference",
    )
    support_status: str = _direct_status.OFF_AXIS_INTERVAL_EVIDENCE
    diagnostics: tuple[str, ...] = (
        "local_quadratic_triangular_kernel",
        "left_right_window_counts_reported",
        "cubic_pilot_bias_correction_at_same_bandwidth",
        "hc0_sandwich_covariance_with_delta_method_ratio_se",
        "nominal_95_interval_calibrated_on_strong_first_stage_fixtures",
    )


def estimate_did(
    data: Any,
    query: DifferenceInDifferences,
    *,
    treated: Sequence[bool] | None = None,
    post: Sequence[bool] | None = None,
) -> DifferenceInDifferencesEstimate:
    """Estimate a 2x2 repeated-cross-section DiD using native Rust execution.

    Deprecated: this direct path runs without the causal compiler. Use
    ``analyze(data, query=PanelDifferenceInDifferences.repeated_cross_section(outcome, None,
    treated, post))``, which returns the same contrast with a cluster-robust standard error;
    ``None`` makes every row its own subject, so the data need no subject column.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.quasi.estimate_did",
        "antecedent.analyze(data, query=PanelDifferenceInDifferences.repeated_cross_section("
        "outcome, None, treated, post))",
    )
    return _estimate_did_direct(data, query, treated=treated, post=post)


@_direct_evidence.producer(
    native=("difference_in_differences",),
)
def _estimate_did_direct(
    data: Any,
    query: DifferenceInDifferences,
    *,
    treated: Sequence[bool] | None = None,
    post: Sequence[bool] | None = None,
) -> DifferenceInDifferencesEstimate:
    """Estimate a 2x2 repeated-cross-section DiD using native Rust execution.

    Optional explicit ``treated`` and ``post`` vectors override the named
    columns. Panel, staggered-adoption, weighted, and clustered-inference
    designs are outside this utility's contract.

    This is a low-level utility outside the central compiler. It checks the column shapes
    and that all four cells are populated; it does not check parallel trends, no anticipation or
    a graph, and the returned contrast carries no supported identification claim. The checked
    panel-DiD route answers a different (panel) design.
    """

    if not isinstance(query, DifferenceInDifferences):
        raise CausalValueError("query must be a DifferenceInDifferences")
    names, columns = _raw_columns(data)
    for name in (query.outcome, query.treated, query.post):
        if name not in names:
            raise CausalValueError(f"required difference-in-differences column {name!r} is missing")
    outcome = np.asarray(columns[names.index(query.outcome)], dtype=np.float64)
    group = list(columns[names.index(query.treated)]) if treated is None else list(treated)
    period = list(columns[names.index(query.post)]) if post is None else list(post)
    if len(group) != len(outcome) or len(period) != len(outcome):
        raise CausalValueError("treated and post must match the outcome row count")
    group_values = _binary(group, "treated")
    period_values = _binary(period, "post")
    try:
        value = _difference_in_differences(outcome, group_values, period_values)
    except ValueError as error:
        raise CausalValueError(str(error)) from error
    return DifferenceInDifferencesEstimate(float(value))


def _integer_column(values: Iterable[Any], name: str, *, minimum: int) -> list[int]:
    encoded: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise CausalValueError(f"{name} values must be integers")
        if not np.isfinite(value):
            raise CausalValueError(f"{name} values must be finite integers")
        integer = int(value)
        if value != integer:
            raise CausalValueError(f"{name} values must be integers")
        if integer > 2**63 - 1:
            raise CausalValueError(f"{name} values exceed the supported integer range")
        if integer < minimum:
            raise CausalValueError(f"{name} values must be at least {minimum}")
        encoded.append(integer)
    return encoded


def estimate_group_time_att(
    data: Any, query: StaggeredAdoption, *, cluster: str | None = None
) -> StaggeredAdoptionEstimate:
    """Estimate cohort-by-period ATT using never-treated controls and cohort-specific baselines.

    Deprecated: this direct path runs without the causal compiler. Use
    ``analyze(data, query=StaggeredAdoption(..., event_study=True))`` for the event-time curve
    (its post-adoption effects are these cells) or ``StaggeredAdoption(..., target_cohort=g,
    target_period=t)`` for one cell.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.quasi.estimate_group_time_att",
        "antecedent.analyze(data, query=StaggeredAdoption(outcome, subject, period, cohort, "
        "event_study=True))",
    )
    return _estimate_group_time_att_direct(data, query, cluster=cluster)


@_direct_evidence.producer(
    native=("group_time_att",),
)
def _estimate_group_time_att_direct(
    data: Any, query: StaggeredAdoption, *, cluster: str | None = None
) -> StaggeredAdoptionEstimate:
    """Estimate cohort-by-period ATT using never-treated controls and cohort-specific baselines.

    For adoption cohort ``g`` and each observed ``t >= g``, the kernel
    differences the cohort's mean change since ``g - 1`` from the never-treated
    mean change over the same periods. Periods are positive integers and cohort
    0 marks never treated. Balanced support is required; the returned counts
    describe sampled units, not propensity or inferential support. It also
    reports pointwise cluster-robust standard errors using subject IDs by
    default, or an optional higher-level cluster column.

    This is a specialized checked path outside the central compiler. It checks balanced
    support and cohort/period validity; it does not check parallel trends or no anticipation,
    which are assumptions of the estimate, and it is not the checked panel-DiD route's
    selected-target result.
    """

    if not isinstance(query, StaggeredAdoption):
        raise CausalValueError("query must be a StaggeredAdoption")
    if cluster is None:
        cluster = query.cluster
    names, columns = _raw_columns(data)
    for name in (query.outcome, query.subject, query.period, query.cohort):
        if name not in names:
            raise CausalValueError(f"required staggered-adoption column {name!r} is missing")
    if cluster is not None and (not isinstance(cluster, str) or cluster not in names):
        raise CausalValueError("cluster must name a present cluster column")
    outcome = np.asarray(columns[names.index(query.outcome)], dtype=np.float64)
    subjects = list(columns[names.index(query.subject)])
    if any(not isinstance(subject, str) or not subject for subject in subjects):
        raise CausalValueError("subject IDs must be non-empty strings")
    periods = _integer_column(columns[names.index(query.period)], "period", minimum=1)
    cohorts = _integer_column(columns[names.index(query.cohort)], "cohort", minimum=0)
    clusters = subjects if cluster is None else list(columns[names.index(cluster)])
    if any(not isinstance(value, str) or not value for value in clusters):
        raise CausalValueError("cluster IDs must be non-empty strings")
    try:
        raw_effects = _group_time_att(outcome, subjects, periods, cohorts, clusters)
    except ValueError as error:
        raise CausalValueError(str(error)) from error
    effects = tuple(
        GroupTimeATT(
            cohort=int(cohort),
            period=int(period),
            event_time=int(period - cohort),
            estimate=float(estimate),
            standard_error=float(se),
            treated_subjects=int(n_treated),
            control_subjects=int(n_control),
            clusters=int(n_clusters),
        )
        for cohort, period, estimate, n_treated, n_control, se, n_clusters in raw_effects
    )
    return StaggeredAdoptionEstimate(effects)


def _validate_rd_spec(
    outcome: str, treatment: str, running: str, cutoff: float, bandwidth: float
) -> None:
    fields = (outcome, treatment, running)
    if any(not isinstance(value, str) or not value.strip() for value in fields):
        raise CausalValueError("outcome, treatment, and running must be non-empty column names")
    if len(set(fields)) != len(fields):
        raise CausalValueError("outcome, treatment, and running must name distinct columns")
    if (
        isinstance(cutoff, (bool, np.bool_))
        or not isinstance(cutoff, (int, float, np.integer, np.floating))
        or not np.isfinite(cutoff)
    ):
        raise CausalValueError("cutoff must be finite")
    if (
        isinstance(bandwidth, (bool, np.bool_))
        or not isinstance(bandwidth, (int, float, np.integer, np.floating))
        or not np.isfinite(bandwidth)
        or bandwidth <= 0
    ):
        raise CausalValueError("bandwidth must be finite and positive")


_ROLLOUT_ESTIMATORS = ("callaway_santanna", "sun_abraham", "imputation")
_DID_COMPARISONS = ("never_treated", "not_yet_treated")
_DID_NUISANCE = ("outcome_regression", "inverse_probability_weighting", "doubly_robust")
_DID_BASE_PERIODS = ("varying", "universal")
_DID_AGGREGATIONS = ("simple", "dynamic", "group", "calendar")
_DID_RESAMPLING = ("cluster_bootstrap", "cluster_multiplier")
_OBSERVATION_PROCESSES = ("ignorable_given_cohort", "informative")
_LOCAL_BANDWIDTH_RULES = ("declared", "mse_optimal")


def _check_choice(value: Any, name: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise CausalValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")


def _positive_int(value: Any) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, np.integer))
        and bool(value > 0)
    )


def _check_resampling(query: Any) -> None:
    """Validate the resampling scheme and settle the replicate count it implies.

    ``replicates`` only describes a resampling scheme: naming a count without one is refused,
    and a scheme without a count resamples 999 times.
    """
    resampling, replicates = query.resampling, query.replicates
    if resampling is None:
        if replicates is not None:
            raise CausalValueError(
                "replicates only applies with resampling=; name a resampling scheme or drop it"
            )
        return
    _check_choice(resampling, "resampling", _DID_RESAMPLING)
    if replicates is None:
        replicates = 999
        object.__setattr__(query, "replicates", replicates)
    if not _positive_int(replicates) or replicates > 2**32 - 1:
        raise CausalValueError("replicates must be a positive integer")


def _column_tuple(values: Any, name: str, taken: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(values, str):
        raise CausalValueError(f"{name} must be a sequence of column names, not one string")
    columns = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in columns):
        raise CausalValueError(f"{name} must be non-empty column names")
    if len(set(columns)) != len(columns) or set(columns) & set(taken):
        raise CausalValueError(f"{name} must be distinct from each other and the design columns")
    return columns


def _bind_adoptions(query: Any) -> None:
    """Validate and freeze the staggered adoptions of a synthetic panel."""
    replicates = query.placebo_replicates
    if (
        isinstance(replicates, (bool, np.bool_))
        or not isinstance(replicates, (int, np.integer))
        or not 0 <= replicates <= 2**32 - 1
    ):
        raise CausalValueError("placebo_replicates must be a non-negative integer")
    if query.adoptions is None:
        if replicates:
            raise CausalValueError("placebo_replicates requires staggered adoptions")
        return
    if isinstance(query.adoptions, (str, Mapping)):
        raise CausalValueError("adoptions must be a sequence of (unit, adoption period) pairs")
    adoptions: list[tuple[str, int]] = []
    for pair in query.adoptions:
        if not isinstance(pair, Sequence) or isinstance(pair, str) or len(pair) != 2:
            raise CausalValueError("adoptions must be (unit, adoption period) pairs")
        unit, period = pair
        if not isinstance(unit, str) or not unit:
            raise CausalValueError("adoption units must be non-empty strings")
        if (
            isinstance(period, (bool, np.bool_))
            or not isinstance(period, (int, np.integer))
            or period <= 0
        ):
            raise CausalValueError("adoption periods must be positive integers")
        adoptions.append((unit, int(period)))
    if len({unit for unit, _ in adoptions}) != len(adoptions):
        raise CausalValueError("each adopting unit is listed once")
    if (query.treated_unit, int(query.intervention_period)) not in adoptions:
        raise CausalValueError("adoptions must include (treated_unit, intervention_period)")
    object.__setattr__(query, "adoptions", tuple(adoptions))


def _bind_local_ratio_options(query: Any) -> None:
    """Validate and freeze the design options of a fuzzy RD or regression kink."""
    _check_choice(query.bandwidth_rule, "bandwidth_rule", _LOCAL_BANDWIDTH_RULES)
    if query.temporal_replicates is not None and (
        not _positive_int(query.temporal_replicates) or query.temporal_replicates > 2**32 - 1
    ):
        raise CausalValueError("temporal_replicates must be a positive integer")
    if not isinstance(query.density_test, bool):
        raise CausalValueError("density_test must be boolean")
    taken = (query.outcome, query.treatment, query.running)
    object.__setattr__(
        query,
        "balance_covariates",
        _column_tuple(query.balance_covariates, "balance_covariates", taken),
    )


@dataclass(frozen=True, slots=True)
class CategoricalDidContrast:
    """One level's difference in differences against the reference level."""

    level: Any
    reference: Any
    estimate: float
    #: Cluster-robust standard error of the panel form; ``None`` for the point-only forms.
    standard_error: float | None
    #: Subjects (panel forms) or rows (2x2) of the level and of the reference.
    level_units: int
    reference_units: int


@dataclass(frozen=True, slots=True)
class CategoricalDidEstimate:
    """Pairwise multi-level difference in differences.

    Every contrast is the binary contrast of one level against the reference level, fitted on
    the rows of those two levels only (the rows of the other levels are not read by it), so a
    contrast, its standard error and its assumptions are exactly those of the binary form. The
    contrasts are not a joint model: no covariance between them is reported.
    """

    reference: Any
    contrasts: tuple[CategoricalDidContrast, ...]
    design: str
    assumptions: tuple[str, ...] = (
        "parallel_untreated_trends_between_each_level_and_the_reference",
        "no_anticipation",
        "stable_treatment_level_within_subject",
        "no_interference",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )

    def contrast(self, level: Any) -> CategoricalDidContrast:
        """The contrast of ``level`` against the reference."""
        for entry in self.contrasts:
            if entry.level == level:
                return entry
        raise CausalValueError(f"no contrast for level {level!r}")


def _level_key(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


_CATEGORICAL_DID_DESIGNS = {
    "DifferenceInDifferences": "categorical_repeated_cross_section_2x2",
    "PanelDifferenceInDifferences": "categorical_balanced_two_period_panel",
    "AugmentedPanelDiD": "categorical_augmented_panel",
}


@dataclass(frozen=True, slots=True)
class CategoricalDifferenceInDifferences:
    """The difference in differences of every level of a multi-level treated column against a reference.

    ``design`` is the 2x2 (:class:`DifferenceInDifferences`), two-period panel
    (:class:`PanelDifferenceInDifferences`) or augmented panel (:class:`AugmentedPanelDiD`)
    query whose ``treated`` field names the multi-level column. ``reference`` is the level every
    other level is contrasted with (the smallest observed level when omitted) and ``levels``
    the contrasted levels (every other observed level when omitted). Each contrast is the binary
    contrast of one level against the reference, fitted on the rows of those two levels only by
    the compiled panel contrast, so a contrast, its standard error and its assumptions are those
    of the binary form; the contrasts are not a joint model and no covariance between them is
    reported. The 2x2 design runs as a repeated cross-section (one sampled subject per row).
    The augmented panel needs ``nuisance``: a mapping from each contrasted level to the names of
    its propensity column (probability of that level against the reference) and its
    untreated-change prediction column, because one propensity cannot serve two contrasts.

    :func:`antecedent.analyze` returns a :class:`CategoricalDidResult`; ``prepare`` prepares one
    compiled study per level (reachable as ``study.members``) and ``rebind`` and ``reconfigure``
    act on all of them. A rebind keeps the prepared reference and levels: a level the new rows
    lack refuses, and a level it adds is refused rather than ignored.
    """

    design: DifferenceInDifferences | PanelDifferenceInDifferences | AugmentedPanelDiD
    reference: Any = None
    levels: Sequence[Any] | None = None
    nuisance: Mapping[Any, tuple[str, str]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(
            self.design, (DifferenceInDifferences, PanelDifferenceInDifferences, AugmentedPanelDiD)
        ):
            raise CausalValueError(
                "design must be a DifferenceInDifferences, PanelDifferenceInDifferences or "
                "AugmentedPanelDiD"
            )
        if self.levels is not None:
            if isinstance(self.levels, (str, bytes)):
                raise CausalValueError("levels must be a sequence of treatment levels")
            levels = tuple(_level_key(level) for level in self.levels)
            if not levels or len(set(levels)) != len(levels):
                raise CausalValueError("levels must be a non-empty sequence of distinct levels")
            object.__setattr__(self, "levels", levels)
        if isinstance(self.design, AugmentedPanelDiD):
            if self.nuisance is None:
                raise CausalUnsupportedError(
                    "the augmented panel contrast needs nuisance= mapping each non-reference "
                    "level to its (propensity, untreated-change prediction) columns. Next "
                    "attempt: declare it, or use the two-period panel contrast",
                    reason_code="required_option_missing",
                )
        elif self.nuisance is not None:
            raise CausalUnsupportedError(
                "nuisance= names the augmented panel's per-level columns; this design reads none",
                reason_code="option_not_applicable",
            )

    def _declares_contrast_set(self) -> bool:
        return True

    def _contrast_members(self, data: Any) -> Any:
        """One compiled panel contrast per level, each on the rows of that level and the reference."""
        from ._prepared_contrasts import ContrastMembers, results_in_order

        design = self.design
        names, columns = _raw_columns(data)
        if design.treated not in names:
            raise CausalValueError(
                f"required difference-in-differences column {design.treated!r} is missing"
            )
        observed = sorted({_level_key(value) for value in columns[names.index(design.treated)]})
        if len(observed) < 2:
            raise CausalValueError(
                "a categorical contrast needs at least two levels of the treated column",
                reason_code="arm_not_populated",
            )
        reference = observed[0] if self.reference is None else _level_key(self.reference)
        if reference not in observed:
            raise CausalValueError(
                f"the reference level {reference!r} is none of the observed levels {observed!r}",
                reason_code="treatment_level_undeclared",
            )
        contrasted = (
            tuple(level for level in observed if level != reference)
            if self.levels is None
            else self.levels
        )
        unknown = [level for level in contrasted if level not in observed or level == reference]
        if unknown:
            raise CausalValueError(
                f"levels {unknown!r} are the reference or none of the observed levels {observed!r}",
                reason_code="treatment_level_undeclared",
            )
        labels = tuple(str(level) for level in contrasted)
        codes = {level: index for index, level in enumerate(observed)}
        subject = "__row"
        while subject in names:
            subject += "_"
        queries: list[PanelDifferenceInDifferences | AugmentedPanelDiD] = []
        for level in contrasted:
            if isinstance(design, DifferenceInDifferences):
                queries.append(
                    PanelDifferenceInDifferences.repeated_cross_section(
                        design.outcome, subject, design.treated, design.post
                    )
                )
            elif isinstance(design, PanelDifferenceInDifferences):
                queries.append(design)
            else:
                nuisance = self.nuisance or {}
                if level not in nuisance:
                    raise CausalValueError(
                        f"nuisance= has no (propensity, prediction) columns for level {level!r}",
                        reason_code="required_option_missing",
                    )
                propensity, prediction = nuisance[level]
                queries.append(
                    AugmentedPanelDiD(
                        design.outcome_pre,
                        design.outcome_post,
                        design.subject,
                        design.treated,
                        propensity,
                        prediction,
                        design.predictions_cross_fitted,
                        design.cluster,
                        design.resampling,
                        design.replicates,
                    )
                )

        def project(table: Any, index: int) -> dict[str, Any]:
            columns_by_name = dict(zip(*_raw_columns(table), strict=True))
            if design.treated not in columns_by_name:
                raise CausalValueError(
                    f"required difference-in-differences column {design.treated!r} is missing"
                )
            raw = columns_by_name[design.treated]
            try:
                encoded = [codes[_level_key(value)] for value in raw]
            except KeyError as error:
                raise CausalValueError(
                    f"level {error.args[0]!r} is none of the prepared levels {observed!r}",
                    reason_code="treatment_level_undeclared",
                ) from None
            pairs = _native.categorical_did_groups(encoded, len(observed), codes[reference])
            rows, treated = pairs.pair(codes[contrasted[index]])
            subset = {name: column[rows] for name, column in columns_by_name.items()}
            subset[design.treated] = np.asarray(treated, dtype=bool)
            if isinstance(design, DifferenceInDifferences):
                subset[subject] = np.arange(len(rows))
            return subset

        def assemble(query: Any, results: Mapping[str, Any]) -> CategoricalDidResult:
            contrasts = []
            for level, label in zip(contrasted, labels, strict=True):
                fit = results[label].panel_did
                contrasts.append(
                    CategoricalDidContrast(
                        level,
                        reference,
                        float(fit.estimate),
                        getattr(fit, "standard_error", None),
                        fit.treated_subjects,
                        fit.control_subjects,
                    )
                )
            return CategoricalDidResult(
                results_in_order(labels, results),
                query=query,
                reference=reference,
                contrasts=tuple(contrasts),
                design=_CATEGORICAL_DID_DESIGNS[type(design).__name__],
            )

        return ContrastMembers(labels, tuple(queries), project, assemble)


@dataclass(frozen=True, slots=True)
class CategoricalDidResult(_ContrastSetResult):
    """Pairwise multi-level difference in differences from one compiled study.

    The result of a :class:`CategoricalDifferenceInDifferences` query. ``contrasts`` holds one
    :class:`CategoricalDidContrast` per level against ``reference``; ``members`` holds the
    compiled :class:`~antecedent.AnalysisResult` of each (keyed by the level's text), with its
    own support, interval and measurement. The contrasts are not a joint model: no covariance
    between them is reported.
    """

    members: Mapping[str, Any]
    query: Any = field(repr=False, compare=False)
    reference: Any = None
    contrasts: tuple[CategoricalDidContrast, ...] = ()
    design: str = ""
    assumptions: tuple[str, ...] = (
        "parallel_untreated_trends_between_each_level_and_the_reference",
        "no_anticipation",
        "stable_treatment_level_within_subject",
        "no_interference",
    )

    def contrast(self, level: Any) -> CategoricalDidContrast:
        """The contrast of ``level`` against the reference."""
        for entry in self.contrasts:
            if entry.level == level:
                return entry
        raise CausalValueError(f"no contrast for level {level!r}")


@_direct_evidence.producer(
    native=("categorical_did_groups",),
)
def estimate_categorical_did(
    data: Any,
    query: DifferenceInDifferences | PanelDifferenceInDifferences | AugmentedPanelDiD,
    *,
    reference: Any = None,
    nuisance: Mapping[Any, tuple[str, str]] | None = None,
    execution: Execution | None = None,
) -> CategoricalDidEstimate:
    """Contrast every level of a multi-level treated column with a reference level.

    The query names the multi-level column in its ``treated`` field (the 2x2, the two-period
    panel or the augmented panel). ``reference`` defaults to the smallest level. The augmented
    panel needs ``nuisance``: a mapping from each non-reference level to the names of its
    propensity column (probability of that level against the reference) and its untreated-change
    prediction column, because one propensity cannot serve two different contrasts.
    ``execution`` is the seed, threads, cancellation and memory limit of each compiled contrast.
    Deprecated: ``antecedent.analyze`` with a :class:`CategoricalDifferenceInDifferences` query
    returns the same contrasts from one prepared study.
    """

    _deprecation.direct_path_deprecated(
        "antecedent.quasi.estimate_categorical_did",
        "antecedent.analyze(data, query=CategoricalDifferenceInDifferences(design, "
        "reference=, nuisance=))",
    )
    if not isinstance(
        query, (DifferenceInDifferences, PanelDifferenceInDifferences, AugmentedPanelDiD)
    ):
        raise CausalValueError(
            "query must be a DifferenceInDifferences, PanelDifferenceInDifferences or AugmentedPanelDiD"
        )
    names, columns = _raw_columns(data)
    if query.treated not in names:
        raise CausalValueError(
            f"required difference-in-differences column {query.treated!r} is missing"
        )
    table = dict(zip(names, columns, strict=True))
    raw_group = table[query.treated]
    levels = sorted({_level_key(value) for value in raw_group})
    if len(levels) < 2:
        raise CausalValueError(
            "a categorical contrast needs at least two levels of the treated column",
            reason_code="arm_not_populated",
        )
    if reference is None:
        reference = levels[0]
    if reference not in levels:
        raise CausalValueError(
            f"the reference level {reference!r} is none of the observed levels {levels!r}",
            reason_code="treatment_level_undeclared",
        )
    if isinstance(query, AugmentedPanelDiD) and nuisance is None:
        raise CausalUnsupportedError(
            "the augmented panel contrast needs nuisance= mapping each non-reference level to "
            "its (propensity, untreated-change prediction) columns. Next attempt: declare it, "
            "or use the two-period panel contrast",
            reason_code="required_option_missing",
        )
    from . import analyze
    from .outcomes import require_success

    codes = {level: index for index, level in enumerate(levels)}
    pairs = _native.categorical_did_groups(
        [codes[_level_key(value)] for value in raw_group], len(levels), codes[reference]
    )
    contrasts: list[CategoricalDidContrast] = []
    for level in levels:
        if level == reference:
            continue
        rows, treated = pairs.pair(codes[level])
        subset = {name: column[rows] for name, column in table.items()}
        subset[query.treated] = np.asarray(treated, dtype=bool)
        standard_error: float | None = None
        if isinstance(query, DifferenceInDifferences):
            estimate = _estimate_did_direct(subset, query).estimate
            level_units = sum(treated)
            reference_units = len(rows) - level_units
        elif isinstance(query, PanelDifferenceInDifferences):
            fit = require_success(analyze(subset, query=query, execution=execution)).panel_did
            estimate, standard_error = fit.estimate, fit.standard_error
            level_units, reference_units = fit.treated_subjects, fit.control_subjects
        else:
            if nuisance is None or level not in nuisance:
                raise CausalValueError(
                    f"nuisance= has no (propensity, prediction) columns for level {level!r}",
                    reason_code="required_option_missing",
                )
            propensity, prediction = nuisance[level]
            level_query = AugmentedPanelDiD(
                query.outcome_pre,
                query.outcome_post,
                query.subject,
                query.treated,
                propensity,
                prediction,
                query.predictions_cross_fitted,
                query.cluster,
                query.resampling,
                query.replicates,
            )
            fit = require_success(analyze(subset, query=level_query, execution=execution)).panel_did
            estimate, standard_error = fit.estimate, getattr(fit, "standard_error", None)
            level_units, reference_units = fit.treated_subjects, fit.control_subjects
        contrasts.append(
            CategoricalDidContrast(
                level, reference, float(estimate), standard_error, level_units, reference_units
            )
        )
    design = {
        DifferenceInDifferences: "categorical_repeated_cross_section_2x2",
        PanelDifferenceInDifferences: "categorical_balanced_two_period_panel",
        AugmentedPanelDiD: "categorical_augmented_panel",
    }[type(query)]
    return CategoricalDidEstimate(reference, tuple(contrasts), design)


__all__ = [
    "PeriodHistoryMatch",
    "PeriodHistoryMatchEstimate",
    "IvBounds",
    "IvBoundsEstimate",
    "IvBoundsInterval",
    "IvBoundsPosterior",
    "DifferenceInDifferences",
    "DifferenceInDifferencesEstimate",
    "CategoricalDidContrast",
    "CategoricalDidEstimate",
    "CategoricalDidResult",
    "CategoricalDifferenceInDifferences",
    "estimate_categorical_did",
    "PanelDifferenceInDifferences",
    "PanelDifferenceInDifferencesEstimate",
    "StaggeredAdoption",
    "GroupTimeATT",
    "StaggeredAdoptionEstimate",
    "StaggeredEventStudyEstimate",
    "StaggeredEventTimeEffect",
    "SyntheticControl",
    "ObservedWindowSupport",
    "SyntheticControlEstimate",
    "SyntheticDifferenceInDifferences",
    "SyntheticDifferenceInDifferencesEstimate",
    "AugmentedPanelDiD",
    "AugmentedPanelDiDEstimate",
    "StaggeredRollout",
    "CovariateAdjustedDiD",
    "DesignEffect",
    "QuasiRolloutEstimate",
    "FuzzyRegressionDiscontinuity",
    "RegressionKink",
    "SharpRegressionDiscontinuity",
    "LocalPolynomialRatioEstimate",
    "estimate_did",
    "estimate_group_time_att",
]
