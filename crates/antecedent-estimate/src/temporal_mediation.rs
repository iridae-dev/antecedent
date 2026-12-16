//! Linear temporal mediation effects.
//!
//! Path-product decomposition on lagged samples: total = direct + mediated
//! under a linear SEM, with mediated = `Σ_j` `a_j` · `b_j` over the mediator set
//! (`a_j` the treatment slope of mediator `j` given the adjustment set, `b_j` its
//! slope in the outcome regression on the treatment, every mediator and the
//! adjustment set). One mediator is the single path product `a · b`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, Diagnostic, ExecutionContext, IdentificationStatus, Lag, MediationContrast,
    MediationQuery, TemporalNodeKey,
};
use antecedent_data::{LaggedColumn, TimeSeriesData};
use antecedent_expr::IdentifiedEstimand;
use antecedent_model::history_operators::{HistoryScan, SequentialRegression};
use antecedent_stats::{FaerBackend, LeastSquaresWorkspace};

use crate::adjustment::{EffectEstimate, intervention_f64};
use crate::error::EstimationError;
use crate::util::{ols_sigma2, xtx_inverse};

mod shared;
pub use shared::{
    PreparedTemporalMediation, SharedMediationBlockSe, shared_mediation_block_bootstrap,
};

/// Temporal mediation effect estimate with optional decomposition.
#[derive(Clone, Debug)]
pub struct TemporalMediationEstimate {
    /// Requested contrast estimate.
    pub effect: EffectEstimate,
    /// Total effect (when computed).
    pub total: Option<f64>,
    /// Direct effect (when computed).
    pub direct: Option<f64>,
    /// Mediated / indirect effect (when computed).
    pub mediated: Option<f64>,
}

/// One scalar posterior summary within a horizon-specific mediation decomposition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediationPosteriorSummary {
    /// Posterior mean.
    pub mean: f64,
    /// Posterior standard deviation.
    pub standard_deviation: f64,
    /// Equal-tail 2.5% quantile.
    pub q025: f64,
    /// Equal-tail 97.5% quantile.
    pub q975: f64,
}

/// Honest uncertainty retained for one temporal mediation horizon.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TemporalMediationUncertainty {
    /// Sampling standard error for the requested contrast. The decomposition
    /// components do not acquire unsupported iid uncertainty.
    FrequentistPointwise {
        /// Standard error, absent when the estimator cannot justify one.
        standard_error: Option<f64>,
    },
    /// Shared circular-block bootstrap SEs for every contrast at this horizon.
    ///
    /// One circular-block replicate of lag-aligned rows refits all three mechanism
    /// regressions, so Total, Direct and Mediated SEs are mutually consistent.
    /// `requested` repeats the requested contrast's SE.
    FrequentistBlockBootstrap {
        /// Requested contrast SE.
        requested: Option<f64>,
        /// Shared-replicate SEs for Total, Direct and Mediated.
        block: crate::temporal_mediation::TemporalMediationBlockSe,
    },
    /// Separate per-horizon posterior summaries. This is not a joint posterior
    /// over horizons.
    BayesianPointwise {
        /// Requested contrast.
        requested: MediationPosteriorSummary,
        /// Total effect.
        total: MediationPosteriorSummary,
        /// Direct effect.
        direct: MediationPosteriorSummary,
        /// Mediated effect.
        mediated: MediationPosteriorSummary,
        /// Draw count used at this horizon.
        n_draws: usize,
        /// Inference backend identifier.
        backend: Arc<str>,
    },
    /// No justified uncertainty was available.
    Unavailable,
}

/// Closed interval over completion-specific mediation point effects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalMediationIdentifiedSet {
    /// Minimum completion-specific point effect.
    pub lower: f64,
    /// Maximum completion-specific point effect.
    pub upper: f64,
}

/// One independently identified and estimated temporal mediation horizon.
#[derive(Clone, Debug)]
pub struct TemporalMediationSlice {
    /// Requested horizon.
    pub horizon: u32,
    /// Identification status at this horizon.
    pub identification_status: IdentificationStatus,
    /// Identifier/estimand method.
    pub method: Arc<str>,
    /// Horizon-specific unfolded adjustment set `S(h)` shared by the mediator,
    /// outcome and reduced-form regressions: the `T→Y` back-door set `I(h)` plus
    /// the mediator/outcome parents that confound `M→Y` (unfolded-window keys).
    pub adjustment: Arc<[TemporalNodeKey]>,
    /// Requested effect and decomposition.
    pub estimate: TemporalMediationEstimate,
    /// Pointwise uncertainty semantics for this horizon.
    pub uncertainty: TemporalMediationUncertainty,
    /// Structural completion range, when the input is an incomplete graph class.
    pub identified_set: Option<TemporalMediationIdentifiedSet>,
    /// Horizon-local identification and estimation diagnostics.
    pub diagnostics: Vec<Diagnostic>,
}

/// Durable multi-horizon temporal mediation result.
#[derive(Clone, Debug)]
pub struct TemporalMediationGrid {
    /// Slices in requested horizon order.
    pub slices: Arc<[TemporalMediationSlice]>,
    /// Always false until a shared dynamic posterior defines cross-horizon dependence.
    pub joint_posterior: bool,
}

/// Linear temporal mediation estimator (two-stage / path-product).
#[derive(Clone, Debug)]
pub struct TemporalMediationEstimator {
    /// Linear algebra backend.
    pub backend: FaerBackend,
    /// When true, [`MediationContrast::NaturalDirect`] / [`MediationContrast::NaturalIndirect`]
    /// are treated as their controlled counterparts (linear alias).
    pub allow_natural_controlled_alias: bool,
    /// When true, publish iid analytic SEs for every contrast (homoskedastic OLS
    /// coefficient SE for Total/Direct, Sobel for Mediated). Default false: lagged
    /// rows of one series are serially dependent, so `se_analytic` is NaN for all
    /// three contrasts unless this is set. The name is historical.
    pub allow_iid_sobel_se: bool,
    /// When true, a series with missing time points is fitted on its intact lag windows (each
    /// at its original time with its own lags) and the block bootstrap draws blocks on the
    /// original window axis, so no window and no block spans a gap. Default false: a missing
    /// value refuses.
    pub allow_gaps: bool,
}

impl Default for TemporalMediationEstimator {
    fn default() -> Self {
        Self {
            backend: FaerBackend,
            allow_natural_controlled_alias: false,
            allow_iid_sobel_se: false,
            allow_gaps: false,
        }
    }
}

impl TemporalMediationEstimator {
    /// Create with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether [`MediationContrast::NaturalDirect`] / [`MediationContrast::NaturalIndirect`]
    /// are treated as their controlled counterparts (linear alias).
    ///
    /// Defaults to `false`: natural contrasts are refused unless explicitly enabled, since
    /// they only alias the controlled direct/indirect effects under a linear SEM.
    #[must_use]
    pub const fn with_allow_natural_controlled_alias(mut self, allow: bool) -> Self {
        self.allow_natural_controlled_alias = allow;
        self
    }

    /// Publish iid analytic SEs for every contrast (anti-conservative under serial
    /// correlation). Default leaves `se_analytic` NaN for Total, Direct and Mediated.
    #[must_use]
    pub const fn with_allow_iid_sobel_se(mut self, allow: bool) -> Self {
        self.allow_iid_sobel_se = allow;
        self
    }

    /// Fit on the intact lag windows of a series with gaps; see [`Self::allow_gaps`].
    #[must_use]
    pub const fn with_allow_gaps(mut self, allow: bool) -> Self {
        self.allow_gaps = allow;
        self
    }

    /// Estimate mediation contrasts from lag-aligned series.
    ///
    /// Treatment at lag `h` (the query's first requested horizon; default 1),
    /// mediator and outcome contemporaneous unless the unfolded path says otherwise.
    ///
    /// # Errors
    ///
    /// Incompatible estimand, an empty or repeated mediator set, or OLS failures.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TemporalMediationCpdag route, which runs this kernel function with the same inputs"
    )]
    pub fn estimate(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        ctx: &ExecutionContext,
    ) -> Result<TemporalMediationEstimate, EstimationError> {
        self.estimate_kernel(data, estimand, query, ctx)
    }

    #[doc(hidden)]
    pub fn estimate_kernel(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        ctx: &ExecutionContext,
    ) -> Result<TemporalMediationEstimate, EstimationError> {
        self.estimate_with_extras_kernel(data, estimand, query, &[], ctx)
    }

    /// Refit the mediation contrast with additional contemporaneous covariates
    /// in both mechanism regressions (used by mediation-native sensitivity checks).
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TemporalMediationCpdag route, which runs this kernel function with the same inputs"
    )]
    pub fn estimate_with_extras(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        extra: &[antecedent_core::VariableId],
        ctx: &ExecutionContext,
    ) -> Result<TemporalMediationEstimate, EstimationError> {
        self.estimate_with_extras_kernel(data, estimand, query, extra, ctx)
    }

    #[doc(hidden)]
    pub fn estimate_with_extras_kernel(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        extra: &[antecedent_core::VariableId],
        ctx: &ExecutionContext,
    ) -> Result<TemporalMediationEstimate, EstimationError> {
        self.estimate_with_adjustment_kernel(data, estimand, query, &[], extra, ctx)
    }

    /// Fit with graph-derived lagged baseline covariates and optional RCC columns.
    ///
    /// Point estimates only, plus iid analytic SEs when [`Self::allow_iid_sobel_se`]
    /// is set (NaN otherwise, for every contrast). Dependence-honest uncertainty
    /// comes from [`Self::estimate_with_block_bootstrap`].
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TemporalMediationCpdag route, which runs this kernel function with the same inputs"
    )]
    pub fn estimate_with_adjustment(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        extra: &[antecedent_core::VariableId],
        ctx: &ExecutionContext,
    ) -> Result<TemporalMediationEstimate, EstimationError> {
        self.estimate_with_adjustment_kernel(data, estimand, query, adjustment, extra, ctx)
    }

    #[doc(hidden)]
    pub fn estimate_with_adjustment_kernel(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        extra: &[antecedent_core::VariableId],
        ctx: &ExecutionContext,
    ) -> Result<TemporalMediationEstimate, EstimationError> {
        let (mediators, delta) = self.validate(estimand, query)?;
        let design = Self::prepare_design_with_gaps(
            data,
            &mediators,
            query,
            adjustment,
            extra,
            ctx,
            self.allow_gaps,
        )?;
        let fit = self.fit_design(&design, None, delta)?;
        Ok(self.estimate_from_fit(query, &fit))
    }

    fn estimate_from_fit(
        &self,
        query: &MediationQuery,
        fit: &ContrastFit,
    ) -> TemporalMediationEstimate {
        let (total, direct, mediated) = (fit.total, fit.direct, fit.mediated);

        let point = match query.contrast {
            MediationContrast::Total => total,
            MediationContrast::Direct | MediationContrast::NaturalDirect => direct,
            MediationContrast::Mediated | MediationContrast::NaturalIndirect => mediated,
        };
        // Lagged rows of one series are serially dependent, so every iid analytic
        // SE (OLS coefficient SE for Total/Direct, Sobel for Mediated) is refused
        // unless the caller opts in.
        let se_analytic =
            if self.allow_iid_sobel_se { fit.iid_se(query.contrast) } else { f64::NAN };

        let mut assumptions = AssumptionSet::default();
        if matches!(
            query.contrast,
            MediationContrast::NaturalDirect | MediationContrast::NaturalIndirect
        ) {
            assumptions.push(antecedent_core::AssumptionRecord {
                assumption: antecedent_core::Assumption::Custom {
                    id: Arc::from("natural_controlled_alias"),
                    description: Arc::from(
                        "natural direct/indirect effects are aliased to controlled \
                         direct/mediated effects under linear temporal mediation",
                    ),
                },
                source: antecedent_core::AssumptionSource::AlgorithmDefault {
                    algorithm: Arc::from("temporal_mediation"),
                },
                scope: antecedent_core::AssumptionScope::Estimation,
                status: antecedent_core::AssumptionStatus::Declared,
            });
        }

        TemporalMediationEstimate {
            effect: EffectEstimate::new(
                point,
                se_analytic,
                assumptions,
                crate::overlap::OverlapPolicy::ExplicitOverride,
            ),
            total: Some(total),
            direct: Some(direct),
            mediated: Some(mediated),
        }
    }

    /// Point estimates plus one shared circular-block bootstrap for Total, Direct
    /// and Mediated.
    ///
    /// Each replicate resamples circular blocks of consecutive lag-aligned rows
    /// ([`crate::temporal_block::row_block_bootstrap_vec`]) and refits all three
    /// mechanism regressions on it, so the three contrast SEs come from the same
    /// replicates. The block length is
    /// [`crate::temporal_block::dependence_block_length`] over the Total, Direct
    /// and Mediated influence scores and every mechanism's normal-equation scores
    /// (structural span = deepest design lag + 1), the rule the single-window
    /// Pulse / Sustained and class-envelope paths use, and every SE carries the
    /// [`crate::temporal_block::circular_fixed_b_scale`] of that length and the
    /// [`crate::temporal_block::kernel_bias_scale`] of the contrast influences. The
    /// short-series effective-row count reads the persistence probes instead
    /// (see `MediationDesign::persistence_probes`).
    /// `effect.se_bootstrap` is the requested contrast's SE; iid analytic SEs keep
    /// the [`Self::allow_iid_sobel_se`] gate.
    ///
    /// # Errors
    ///
    /// Validation or point-fit failures. Failed replicates are counted, not raised.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TemporalMediationCpdag route, which runs this kernel function with the same inputs"
    )]
    pub fn estimate_with_block_bootstrap(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        bootstrap: crate::temporal_block::BlockBootstrap,
        ctx: &ExecutionContext,
    ) -> Result<(TemporalMediationEstimate, TemporalMediationBlockSe), EstimationError> {
        self.estimate_with_block_bootstrap_kernel(data, estimand, query, adjustment, bootstrap, ctx)
    }

    #[doc(hidden)]
    pub fn estimate_with_block_bootstrap_kernel(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        bootstrap: crate::temporal_block::BlockBootstrap,
        ctx: &ExecutionContext,
    ) -> Result<(TemporalMediationEstimate, TemporalMediationBlockSe), EstimationError> {
        let crate::temporal_block::BlockBootstrap { replicates, stream_base } = bootstrap;
        // A refit read only for its point publishes no interval; the point never reads it.
        let replicates = if ctx.point_only() { 0 } else { replicates };
        let (mediators, delta) = self.validate(estimand, query)?;
        let design = Self::prepare_design_with_gaps(
            data,
            &mediators,
            query,
            adjustment,
            &[],
            ctx,
            self.allow_gaps,
        )?;
        let point = self.fit_design(&design, None, delta)?;
        let mut estimate = self.estimate_from_fit(query, &point);
        let structural_span = mediation_design_max_lag(query, adjustment) as usize + 1;
        let scores = design.contrast_scores(self.backend, &point);
        let influence_refs: Vec<&[f64]> =
            scores.iter().flat_map(|s| s.iter().map(Vec::as_slice)).collect();
        // Every mechanism's normal-equation scores (intercept = residual series)
        // join the contrast scores, as on the single-window effect path. The scan
        // reads every score; without replicates no interval is published and the
        // rule length is reported instead.
        let block_length = if design.window_complete.is_some() {
            // The scores of compacted rows are not consecutive; the structural rule stands,
            // on the original window axis.
            let windows = design.window_complete.as_ref().map_or(design.n, Vec::len);
            antecedent_data::circular_block_length(structural_span, windows)
        } else if replicates > 0 {
            let normal_scores = shared::mechanism_normal_scores(&point);
            let score_refs: Vec<&[f64]> = influence_refs
                .iter()
                .copied()
                .chain(normal_scores.iter().map(Vec::as_slice))
                .collect();
            crate::temporal_block::dependence_block_length(structural_span, design.n, &score_refs)
        } else {
            antecedent_data::circular_block_length(structural_span, design.n)
        };
        // The short-series statistic reads persistence probes (residual × centred
        // regressor), not the partialled influence functions: the failure it
        // predicts is a persistent treatment or mediator, which partialling on
        // lagged design columns removes from the influence while the interval
        // still under-covers (docs/short-series-thresholds.md measures both).
        let probes = design.persistence_probes(&point);
        let contrast_scores: Vec<&[f64]> = probes.iter().map(Vec::as_slice).collect();
        let mut block = TemporalMediationBlockSe {
            total: None,
            direct: None,
            mediated: None,
            replicates_ok: 0,
            replicates_attempted: 0,
            block_length,
            rows: design.window_complete.as_ref().map_or(design.n, Vec::len),
            effective_rows: crate::temporal_block::score_effective_rows(
                &contrast_scores,
                block_length,
            ),
            kernel_bias: if design.window_complete.is_some() {
                1.0
            } else {
                crate::temporal_block::kernel_bias_scale(&influence_refs, block_length)
            },
        };
        if replicates > 0 {
            let fit_rows = |rows: &[usize]| {
                self.fit_design(&design, Some(rows), delta)
                    .ok()
                    .map(|fit| vec![fit.total, fit.direct, fit.mediated])
            };
            let boot = match &design.window_complete {
                Some(complete) => crate::temporal_block::gapped_row_block_bootstrap(
                    complete,
                    block.block_length,
                    replicates,
                    stream_base,
                    ctx,
                    fit_rows,
                ),
                None => crate::temporal_block::row_block_bootstrap_vec(
                    design.n,
                    block.block_length,
                    replicates,
                    stream_base,
                    ctx,
                    fit_rows,
                )
                .with_kernel_bias(&influence_refs),
            };
            boot.ensure_admitted()?;
            let [total, direct, mediated] = [0, 1, 2].map(|k| boot.se_result(k));
            block.total = total.se;
            block.direct = direct.se;
            block.mediated = mediated.se;
            block.replicates_ok = total.replicates_ok;
            block.replicates_attempted = boot.attempted;
            let requested = match query.contrast {
                MediationContrast::Total => total,
                MediationContrast::Direct | MediationContrast::NaturalDirect => direct,
                MediationContrast::Mediated | MediationContrast::NaturalIndirect => mediated,
            };
            estimate.effect = estimate.effect.with_bootstrap(Some(requested));
        }
        Ok((estimate, block))
    }

    /// Which lag windows of a series with gaps are intact for this horizon's design (window `w`
    /// ends at series time `first_time + w`), for the row accounting of a gap-aware fit.
    ///
    /// # Errors
    ///
    /// Validation failures or fewer than four intact windows.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TemporalMediationDag route, which runs this kernel function with the same inputs"
    )]
    pub fn window_selection(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        ctx: &ExecutionContext,
    ) -> Result<crate::GapSelection, EstimationError> {
        self.window_selection_kernel(data, estimand, query, adjustment, ctx)
    }

    #[doc(hidden)]
    pub fn window_selection_kernel(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        ctx: &ExecutionContext,
    ) -> Result<crate::GapSelection, EstimationError> {
        let (mediators, _) = self.validate(estimand, query)?;
        let design =
            Self::prepare_design_with_gaps(data, &mediators, query, adjustment, &[], ctx, true)?;
        Ok(crate::GapSelection {
            first_time: mediation_design_max_lag(query, adjustment) as usize,
            complete: design.window_complete.unwrap_or_default(),
        })
    }

    fn validate(
        &self,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
    ) -> Result<(Arc<[antecedent_core::VariableId]>, f64), EstimationError> {
        query.validate()?;
        // Every window is fitted with equal weight; a declared sub-population or retarget would
        // be answered as the all-observed question under its name.
        if query.target_population != antecedent_core::TargetPopulation::AllObserved {
            return Err(EstimationError::TargetPopulation);
        }
        if matches!(
            query.contrast,
            MediationContrast::NaturalDirect | MediationContrast::NaturalIndirect
        ) && !self.allow_natural_controlled_alias
        {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("required_option_missing"),
                "NaturalDirect/NaturalIndirect require allow_natural_controlled_alias; \
                 natural effects alias controlled effects in linear temporal mediation",
            ));
        }
        if !(estimand.method_kind().ok().is_some_and(|m| {
            m.is_temporal_mediation() || m == antecedent_expr::EstimandMethod::FrontDoor
        })) {
            return Err(EstimationError::IncompatibleEstimand {
                message: "TemporalMediationEstimator expects temporal_mediation.* or frontdoor",
            });
        }
        let mediators = &estimand.mediators;
        if mediators.is_empty()
            || mediators.iter().enumerate().any(|(index, m)| mediators[..index].contains(m))
        {
            return Err(EstimationError::unsupported(
                "TemporalMediationEstimator needs at least one mediator, each named once",
            ));
        }
        let active = intervention_f64(&query.active)?;
        let control = intervention_f64(&query.control)?;
        let delta = active - control;
        if delta == 0.0 {
            return Err(EstimationError::unsupported(
                "active and control treatment levels must differ",
            ));
        }
        Ok((Arc::clone(&estimand.mediators), delta))
    }

    /// Prepare the lag-aligned `[T, M₁…M_q, Y, adjustment…, extra…]` columns, optionally keeping
    /// only the intact windows of a series with gaps (and remembering which windows they are).
    fn prepare_design_with_gaps(
        data: &TimeSeriesData,
        mediators: &[antecedent_core::VariableId],
        query: &MediationQuery,
        adjustment: &[LaggedColumn],
        extra: &[antecedent_core::VariableId],
        ctx: &ExecutionContext,
        gaps: bool,
    ) -> Result<MediationDesign, EstimationError> {
        let q = mediators.len();
        let mut cols = vec![LaggedColumn {
            variable: query.treatment,
            lag: Lag::from_raw(treatment_lag(query)),
        }];
        cols.extend(
            mediators.iter().map(|&variable| LaggedColumn { variable, lag: Lag::CONTEMPORANEOUS }),
        );
        cols.push(LaggedColumn { variable: query.outcome, lag: Lag::CONTEMPORANEOUS });
        cols.extend_from_slice(adjustment);
        cols.extend(
            extra.iter().map(|&variable| LaggedColumn { variable, lag: Lag::CONTEMPORANEOUS }),
        );
        let ncols = cols.len();
        let max_lag = cols.iter().map(|c| c.lag.raw()).max().unwrap_or(1);
        let mut scan =
            HistoryScan::plan(data, max_lag, Arc::from(cols)).map_err(EstimationError::from)?;
        let (prep, window_complete) =
            scan.windows(data, &ctx.kernel_policy, gaps).map_err(EstimationError::from)?;
        // A series whose windows are all intact is the contiguous case.
        let window_complete =
            window_complete.filter(|complete| !complete.iter().all(|intact| *intact));
        let n = prep.n;
        if n < 4 {
            return Err(EstimationError::data_msg("insufficient effective samples for mediation"));
        }
        let mut columns = Vec::with_capacity(n * ncols);
        for c in 0..ncols {
            columns.extend_from_slice(prep.column(c));
        }
        Ok(MediationDesign { columns, n, n_extra: ncols - 2 - q, n_mediators: q, window_complete })
    }

    /// Fit the three mechanism regressions on the design, or on the replicate
    /// rows `rows` (`rows[r]` = source row of replicate row `r`).
    fn fit_design(
        &self,
        design: &MediationDesign,
        rows: Option<&[usize]>,
        delta: f64,
    ) -> Result<ContrastFit, EstimationError> {
        // A replicate may have a different number of rows than the design (a bootstrap on a
        // series with gaps keeps the intact windows its blocks cover).
        let source_rows = design.n;
        let n = rows.map_or(source_rows, <[usize]>::len);
        let gathered;
        let columns = match rows {
            None => &design.columns,
            Some(rows) => {
                gathered = design
                    .columns
                    .chunks_exact(source_rows)
                    .flat_map(|col| rows.iter().map(move |&r| col[r]))
                    .collect::<Vec<f64>>();
                &gathered
            }
        };
        let column = |c: usize| &columns[c * n..(c + 1) * n];
        let q = design.n_mediators;
        let (t, y) = (column(0), column(1 + q));
        let n_extra = design.n_extra;
        let extras: Vec<_> = (0..n_extra).map(|i| column(2 + q + i)).collect();
        // Stage 1, per mediator: M_j ~ [1, T] → a_j = β_T
        let mut a = Vec::with_capacity(q);
        let mut designs = Vec::with_capacity(q + 2);
        // The iid variance is only consumed by an opted-in analytic SE.
        // Bootstrap replicates read coefficients only.
        let iid = self.allow_iid_sobel_se && rows.is_none();
        let mut sigma2 = Vec::with_capacity(q + 2);
        let mut residuals = Vec::with_capacity(q + 2);
        for j in 0..q {
            let (slope, _intercept, design_a, sigma2_a, resid_a) =
                ols_two_col(self.backend, t, column(1 + j), &extras, iid)?;
            a.push(slope);
            designs.push(design_a);
            sigma2.push(sigma2_a);
            residuals.push(resid_a);
        }
        // Stage 2: Y ~ [1, T, M₁…M_q] → c' = β_T (direct), b_j = β_{M_j}
        let mut lead: Vec<&[f64]> = Vec::with_capacity(1 + q);
        lead.push(t);
        lead.extend((0..q).map(|j| column(1 + j)));
        let (coef_b, design_b, sigma2_b, resid_b) =
            ols_mechanism(self.backend, &lead, &extras, y, iid)?;
        let c_prime = coef_b[1];
        let b: Vec<f64> = coef_b[2..2 + q].to_vec();
        designs.push(design_b);
        sigma2.push(sigma2_b);
        residuals.push(resid_b);
        // Reduced form: Y ~ [1, T] → total
        let (c, _intercept_y, design_c, sigma2_c, resid_c) =
            ols_two_col(self.backend, t, y, &extras, iid)?;
        designs.push(design_c);
        sigma2.push(sigma2_c);
        residuals.push(resid_c);
        let mut product = a[0] * b[0];
        for j in 1..q {
            product += a[j] * b[j];
        }
        Ok(ContrastFit {
            total: c * delta,
            direct: c_prime * delta,
            mediated: product * delta,
            a,
            b,
            delta,
            n,
            n_extra,
            n_mediators: q,
            designs,
            sigma2,
            residuals,
            gram_inverse: (0..q + 2).map(|_| std::sync::OnceLock::new()).collect(),
        })
    }
}

/// Owned lag-aligned mediation columns `[T, M₁…M_q, Y, adjustment…, extra…]`, column-major.
struct MediationDesign {
    columns: Vec<f64>,
    n: usize,
    n_extra: usize,
    /// Mediators `q` (at least one): columns `1..=q`; the outcome is column `q + 1`.
    n_mediators: usize,
    /// `Some(complete)` when the series has gaps and the rows are its intact windows only.
    window_complete: Option<Vec<bool>>,
}

impl MediationDesign {
    fn column(&self, c: usize) -> &[f64] {
        &self.columns[c * self.n..(c + 1) * self.n]
    }

    /// Persistence probes of the Total, Direct and Mediated contrasts: each
    /// mechanism residual times the centred treatment (and, for the mediated
    /// path, the centred mediator), from the residuals of the point fit. They
    /// are not influence functions (see [`Self::contrast_scores`]);
    /// they feed only the short-series effective-row statistic, whose threshold
    /// was measured on them.
    fn persistence_probes(&self, fit: &ContrastFit) -> [Vec<f64>; 3] {
        let q = self.n_mediators;
        let t = self.column(0);
        let r_b = &fit.residuals[fit.outcome_fit()];
        let r_c = &fit.residuals[fit.reduced_fit()];
        let centered = |x: &[f64]| {
            let mean = x.iter().sum::<f64>() / x.len() as f64;
            x.iter().map(|v| v - mean).collect::<Vec<f64>>()
        };
        let tc = centered(t);
        let mc: Vec<Vec<f64>> = (0..q).map(|j| centered(self.column(1 + j))).collect();
        let total = r_c.iter().zip(&tc).map(|(e, x)| e * x).collect();
        let direct = r_b.iter().zip(&tc).map(|(e, x)| e * x).collect();
        let mediated = (0..self.n)
            .map(|r| {
                let path = |j: usize| {
                    fit.b[j] * fit.residuals[j][r] * tc[r] + fit.a[j] * r_b[r] * mc[j][r]
                };
                let mut acc = path(0);
                for j in 1..q {
                    acc += path(j);
                }
                acc
            })
            .collect();
        [total, direct, mediated]
    }

    /// OLS residuals of `outcome` on `[1, regressors…, extras…]` over the design's rows.
    fn partial_residuals(
        &self,
        backend: FaerBackend,
        regressors: &[&[f64]],
        outcome: &[f64],
    ) -> Option<Vec<f64>> {
        let mut design = Vec::with_capacity(self.n * (1 + regressors.len() + self.n_extra));
        design.resize(self.n, 1.0);
        for column in regressors {
            design.extend_from_slice(column);
        }
        for i in 0..self.n_extra {
            design.extend_from_slice(self.column(2 + self.n_mediators + i));
        }
        let ncols = design.len() / self.n;
        ols_fit_with_residuals(backend, &design, ncols, outcome)
            .ok()
            .map(|(_, residuals)| residuals)
    }

    /// Influence scores of the Total, Direct and Mediated contrasts on the
    /// lag-aligned rows, or `None` when a mechanism regression fails.
    ///
    /// A regression coefficient's score is its residual times the regressor
    /// residualized on the other regressors (Frisch–Waugh), over that
    /// residualized regressor's second moment: `T` on `[1, extras]` for the
    /// total effect and for each `a_j`, `T` on `[1, M₁…M_q, extras]` for the direct
    /// effect, `M_j` on `[1, T, the other mediators, extras]` for `b_j`. The path
    /// sum `Σ a_j·b_j` takes the delta method `Σ b_j·ψ_{a_j} + a_j·ψ_{b_j}`, which
    /// needs the second-moment scaling to weigh its terms correctly.
    fn contrast_scores(&self, backend: FaerBackend, fit: &ContrastFit) -> Option<[Vec<f64>; 3]> {
        let (q, t) = (self.n_mediators, self.column(0));
        let r_b = &fit.residuals[fit.outcome_fit()];
        let r_c = &fit.residuals[fit.reduced_fit()];
        // Coefficient score: residual × partialled regressor / its second moment.
        let second_moment = |partialled: &[f64]| {
            let moment = partialled.iter().map(|x| x * x).sum::<f64>() / self.n as f64;
            (moment > 0.0 && moment.is_finite()).then_some(moment)
        };
        let mediators: Vec<&[f64]> = (0..q).map(|j| self.column(1 + j)).collect();
        let t_given_extras = self.partial_residuals(backend, &[], t)?;
        let t_given_m = self.partial_residuals(backend, &mediators, t)?;
        let t_moment = second_moment(&t_given_extras)?;
        let direct_moment = second_moment(&t_given_m)?;
        let total = r_c.iter().zip(&t_given_extras).map(|(e, x)| e * x / t_moment).collect();
        let direct = r_b.iter().zip(&t_given_m).map(|(e, x)| e * x / direct_moment).collect();

        // Accumulate paths in mediator order without materializing two
        // score vectors per mediator. Assign the first term to preserve -0.
        let mut mediated = vec![0.0; self.n];
        for j in 0..q {
            let partialled;
            let m_given_others = if q == 1 {
                // M on [1, T, extras] was already fitted in stage one.
                &fit.residuals[0]
            } else {
                let mut others: Vec<&[f64]> = Vec::with_capacity(q);
                others.push(t);
                others
                    .extend(mediators.iter().enumerate().filter(|(l, _)| *l != j).map(|(_, m)| *m));
                partialled = self.partial_residuals(backend, &others, mediators[j])?;
                &partialled
            };
            let m_moment = second_moment(m_given_others)?;
            let (a, b) = (fit.a[j], fit.b[j]);
            let stage_a = fit.residuals[j].iter().zip(&t_given_extras);
            let stage_b = r_b.iter().zip(m_given_others);
            for (slot, ((e_a, x), (e_b, m))) in mediated.iter_mut().zip(stage_a.zip(stage_b)) {
                let path = b * (e_a * x / t_moment) + a * (e_b * m / m_moment);
                if j == 0 {
                    *slot = path;
                } else {
                    *slot += path;
                }
            }
        }
        Some([total, direct, mediated])
    }
}

/// Shared circular-block SEs for one temporal mediation horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalMediationBlockSe {
    /// Total-effect SE.
    pub total: Option<f64>,
    /// Direct-effect SE.
    pub direct: Option<f64>,
    /// Mediated-effect SE.
    pub mediated: Option<f64>,
    /// Replicates where all three contrasts were finite.
    pub replicates_ok: u32,
    /// Replicates evaluated.
    pub replicates_attempted: u32,
    /// Circular-block length in lag-aligned rows
    /// ([`crate::temporal_block::dependence_block_length`]; the plain rule
    /// length when [`Self::replicates_attempted`] is 0, since the score scan
    /// only runs for a bootstrap).
    pub block_length: usize,
    /// Lag-aligned rows resampled.
    pub rows: usize,
    /// Effective rows of the three contrasts' estimating scores at
    /// [`Self::block_length`] (the smallest,
    /// [`crate::temporal_block::score_effective_rows`]; `NaN` without scores).
    pub effective_rows: f64,
    /// Bartlett kernel-bias factor of the three contrast influences (and, for
    /// a mixture, their weighted mixtures) at [`Self::block_length`]
    /// ([`crate::temporal_block::kernel_bias_scale`]), applied to every SE
    /// together with the fixed-b factor.
    pub kernel_bias: f64,
}

fn treatment_lag(query: &MediationQuery) -> u32 {
    query.horizons.first().copied().filter(|&h| h >= 1).unwrap_or(1)
}

/// Deepest lag in the mediation design (treatment lag or an adjustment lag).
fn mediation_design_max_lag(query: &MediationQuery, adjustment: &[LaggedColumn]) -> u32 {
    adjustment.iter().map(|c| c.lag.raw()).fold(treatment_lag(query), u32::max)
}

/// The mechanism fits on one prepared design: one mediator regression per mediator, then the
/// outcome regression and the reduced form.
struct ContrastFit {
    total: f64,
    direct: f64,
    mediated: f64,
    /// Treatment slope of each mediator regression, in mediator order.
    a: Vec<f64>,
    /// Mediator slopes of the outcome regression, in mediator order.
    b: Vec<f64>,
    delta: f64,
    n: usize,
    n_extra: usize,
    n_mediators: usize,
    /// Column-major designs for `M_j ~ T` (each mediator), `Y ~ T + M₁…M_q`, `Y ~ T`.
    designs: Vec<Vec<f64>>,
    sigma2: Vec<f64>,
    /// OLS residuals of the same regressions, in the same order.
    residuals: Vec<Vec<f64>>,
    /// `(XᵀX)⁻¹` of each design, built on first use and shared by every contrast.
    gram_inverse: Vec<std::sync::OnceLock<Option<Vec<f64>>>>,
}

impl ContrastFit {
    /// Index of the outcome regression among the fits.
    const fn outcome_fit(&self) -> usize {
        self.n_mediators
    }

    /// Index of the reduced-form regression among the fits.
    const fn reduced_fit(&self) -> usize {
        self.n_mediators + 1
    }

    /// `σ² · [(XᵀX)⁻¹]_{col,col}` of design `which`, `NaN` when `XᵀX` is singular.
    fn coefficient_variance(&self, which: usize, ncols: usize, col: usize) -> f64 {
        let inverse = self.gram_inverse[which]
            .get_or_init(|| xtx_inverse(&self.designs[which], self.n, ncols));
        inverse
            .as_ref()
            .map_or(f64::NAN, |inv| self.sigma2[which] * inv[col * ncols + col].max(0.0))
    }

    /// `σ² · [(XᵀX)⁻¹]_{row,col}` of design `which`, `NaN` when `XᵀX` is singular.
    fn coefficient_covariance(
        &self,
        which: usize,
        ncols: usize,
        (row, col): (usize, usize),
    ) -> f64 {
        if row == col {
            return self.coefficient_variance(which, ncols, col);
        }
        let inverse = self.gram_inverse[which]
            .get_or_init(|| xtx_inverse(&self.designs[which], self.n, ncols));
        inverse.as_ref().map_or(f64::NAN, |inv| self.sigma2[which] * inv[row * ncols + col])
    }

    /// Homoskedastic iid SE for `contrast` (Sobel for the mediated path sum: the mediator
    /// slopes of the outcome regression keep their joint covariance, the treatment slopes of
    /// the separate mediator regressions are taken as independent).
    fn iid_se(&self, contrast: MediationContrast) -> f64 {
        let (k, q, delta) = (self.n_extra, self.n_mediators, self.delta);
        let var = match contrast {
            MediationContrast::Total => self.coefficient_variance(self.reduced_fit(), 2 + k, 1),
            MediationContrast::Direct | MediationContrast::NaturalDirect => {
                self.coefficient_variance(self.outcome_fit(), 2 + q + k, 1)
            }
            MediationContrast::Mediated | MediationContrast::NaturalIndirect => {
                // Sobel: Var(Σ a_j b_j) ≈ Σ b_j² Var(a_j) + aᵀ Cov(b) a.
                let mut from_a = self.b[0] * self.b[0] * self.coefficient_variance(0, 2 + k, 1);
                for j in 1..q {
                    from_a += self.b[j] * self.b[j] * self.coefficient_variance(j, 2 + k, 1);
                }
                let outcome = self.outcome_fit();
                let mut from_b = 0.0;
                for j in 0..q {
                    for l in 0..q {
                        from_b += self.a[j]
                            * self.a[l]
                            * self.coefficient_covariance(outcome, 2 + q + k, (2 + j, 2 + l));
                    }
                }
                from_a + from_b
            }
        };
        (var * delta * delta).max(0.0).sqrt()
    }
}

/// `(first coefficient, second coefficient, design, σ², residuals)` of a fitted two- or
/// three-column mediation regression.
type OlsColumns = (f64, f64, Vec<f64>, f64, Vec<f64>);
type OlsFit = (Vec<f64>, Vec<f64>, f64, Vec<f64>);

/// Column-major `[1 | lead… | extra…]` and its column count.
///
/// `lead` columns are written in order after the intercept. `extra` is appended with
/// `extend_from_slice`, the same layout the two- and three-column mechanism regressions used.
fn mediation_design(lead: &[&[f64]], extra: &[&[f64]], n: usize) -> (Vec<f64>, usize) {
    let lead_cols = 1 + lead.len();
    let mut design = Vec::with_capacity(n * (lead_cols + extra.len()));
    design.resize(n, 1.0);
    for column in lead.iter().chain(extra) {
        design.extend_from_slice(column);
    }
    (design, lead_cols + extra.len())
}

/// `(coefficients, design, σ², residuals)` of one intercept-plus-columns mechanism regression.
fn ols_mechanism(
    backend: FaerBackend,
    lead: &[&[f64]],
    extra: &[&[f64]],
    y: &[f64],
    iid: bool,
) -> Result<OlsFit, EstimationError> {
    let n = y.len();
    let (design, ncols) = mediation_design(lead, extra, n);
    let (coef, residuals) = ols_fit_with_residuals(backend, &design, ncols, y)?;
    let sigma2 = if iid { ols_sigma2(&design, n, ncols, y, &coef) } else { f64::NAN };
    Ok((coef, design, sigma2, residuals))
}

/// Returns `(slope_x, intercept, design [1,x], σ², residuals)`.
fn ols_two_col(
    backend: FaerBackend,
    x: &[f64],
    y: &[f64],
    extra: &[&[f64]],
    iid: bool,
) -> Result<OlsColumns, EstimationError> {
    let (coef, design, sigma2, residuals) = ols_mechanism(backend, &[x], extra, y, iid)?;
    Ok((coef[1], coef[0], design, sigma2, residuals))
}

/// Returns `(c' = β_T, b = β_M, design [1,T,M], σ², residuals)`.
#[cfg(test)]
fn ols_three_col(
    backend: FaerBackend,
    t: &[f64],
    m: &[f64],
    y: &[f64],
    extra: &[&[f64]],
) -> Result<OlsColumns, EstimationError> {
    let (coef, design, sigma2, residuals) = ols_mechanism(backend, &[t, m], extra, y, true)?;
    Ok((coef[1], coef[2], design, sigma2, residuals))
}

#[cfg(test)]
fn ols_fit(
    backend: FaerBackend,
    design_colmajor: &[f64],
    ncols: usize,
    y: &[f64],
) -> Result<Vec<f64>, EstimationError> {
    Ok(ols_fit_with_residuals(backend, design_colmajor, ncols, y)?.0)
}

/// `(coefficients, residuals)` of one least-squares fit.
fn ols_fit_with_residuals(
    _backend: FaerBackend,
    design_colmajor: &[f64],
    ncols: usize,
    y: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), EstimationError> {
    let mut ws = LeastSquaresWorkspace::default();
    let fit = SequentialRegression::solve_design(design_colmajor, y.len(), ncols, y, None, &mut ws)
        .map_err(crate::error::EstimationError::from)?;
    Ok((fit.coefficients, fit.residuals))
}

/// Temporal effect surface: direct, total, mediated, and (optional) conditional effects.
#[derive(Clone, Debug)]
pub struct TemporalEffectSurface {
    /// Total effect.
    pub total: f64,
    /// Direct effect.
    pub direct: f64,
    /// Mediated effect.
    pub mediated: f64,
    /// Optional conditional effect at a modifier level (same as total when unmodified).
    pub conditional: Option<f64>,
}

impl TemporalMediationEstimator {
    /// Convenience: return the full direct/total/mediated/conditional effect surface.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::estimate`].
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TemporalMediationDag route, which runs this kernel function with the same inputs"
    )]
    pub fn effect_surface(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        ctx: &ExecutionContext,
    ) -> Result<TemporalEffectSurface, EstimationError> {
        self.effect_surface_kernel(data, estimand, query, ctx)
    }

    #[doc(hidden)]
    pub fn effect_surface_kernel(
        &self,
        data: &TimeSeriesData,
        estimand: &IdentifiedEstimand,
        query: &MediationQuery,
        ctx: &ExecutionContext,
    ) -> Result<TemporalEffectSurface, EstimationError> {
        let est = self.estimate_kernel(data, estimand, query, ctx)?;
        TemporalEffectSurface::from_components(est.total, est.direct, est.mediated)
    }
}

impl TemporalEffectSurface {
    /// Assemble the surface from the estimator's optional components.
    ///
    /// A component the estimator did not compute is a refusal, never a value:
    /// substituting zero would publish "not estimated" as "no effect", and
    /// substituting the requested contrast would publish a Direct or Mediated
    /// estimate as the total.
    ///
    /// # Errors
    ///
    /// [`EstimationError::Unsupported`] when any of the three components is absent.
    pub fn from_components(
        total: Option<f64>,
        direct: Option<f64>,
        mediated: Option<f64>,
    ) -> Result<Self, EstimationError> {
        let (Some(total), Some(direct), Some(mediated)) = (total, direct, mediated) else {
            return Err(EstimationError::unsupported(
                "temporal effect surface needs the total, direct and mediated effects; \
                 the estimator did not compute all three",
            ));
        };
        Ok(Self { total, direct, mediated, conditional: None })
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::{
        CausalSchemaBuilder, ExecutionContext, MeasurementSpec, MediationContrast, RoleHint,
        SmallRoleSet, ValueType, VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        TimeSeriesData, ValidityBitmap,
    };
    use antecedent_expr::{CausalExprArena, IdentifiedEstimand};

    use super::*;

    fn mediated_series(n: usize) -> (TimeSeriesData, MediationQuery, IdentifiedEstimand) {
        let mut b = CausalSchemaBuilder::new();
        for name in ["t", "m", "y"] {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(RoleHint::Context),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        }
        let schema = b.build().unwrap();
        let mut t = vec![0.0; n];
        let mut m = vec![0.0; n];
        let mut y = vec![0.0; n];
        for (i, value) in t.iter_mut().enumerate() {
            *value = (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos();
        }
        for i in 1..n {
            m[i] = 0.8 * t[i - 1] + 0.12 * (0.43 * i as f64).sin();
            y[i] = 0.25 * t[i - 1] + 0.55 * m[i] + 0.09 * (0.29 * i as f64).cos();
        }
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(t),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(m),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(2),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        let data = TimeSeriesData::try_new(
            storage,
            TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
        )
        .unwrap();
        let q = MediationQuery::binary(
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            [VariableId::from_raw(1)],
            MediationContrast::Mediated,
        );
        let mut arena = CausalExprArena::new();
        let functional = arena.temporal_mediation_ate(
            q.treatment,
            q.outcome,
            &q.mediators,
            antecedent_core::Value::f64(1.0),
            antecedent_core::Value::f64(0.0),
        );
        let estimand = IdentifiedEstimand::temporal_mediation(
            "temporal_mediation.mediated",
            Arc::clone(&q.mediators),
            functional,
        );
        (data, q, estimand)
    }

    #[test]
    fn gaps_are_admitted_only_when_declared_and_use_the_intact_windows() {
        let n = 300;
        let (clean, query, estimand) = mediated_series(n);
        let gaps = [100usize, 101];
        let t: Vec<f64> =
            (0..n).map(|i| (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos()).collect();
        let mut gapped_t = t.clone();
        for &g in &gaps {
            gapped_t[g] = f64::NAN;
        }
        let data = clean.with_replaced_float(VariableId::from_raw(0), Arc::from(gapped_t)).unwrap();
        let ctx = ExecutionContext::for_tests(3);
        let refusing = TemporalMediationEstimator::new();
        assert!(refusing.estimate_kernel(&data, &estimand, &query, &ctx).is_err());

        let estimator = TemporalMediationEstimator::new().with_allow_gaps(true);
        let (_, block) = estimator
            .estimate_with_block_bootstrap_kernel(
                &data,
                &estimand,
                &query,
                &[],
                crate::temporal_block::BlockBootstrap { replicates: 80, stream_base: 7 },
                &ctx,
            )
            .unwrap();
        assert_eq!(block.rows, n - 1, "the bootstrap axis is the original window axis");
        assert!(block.total.is_some_and(f64::is_finite));

        let selection =
            estimator.window_selection_kernel(&data, &estimand, &query, &[], &ctx).unwrap();
        assert_eq!(selection.dropped_times(), [101, 102]);
    }

    #[test]
    fn recovers_positive_mediated_effect() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/temporal_mediation_grid/expected.json"
        ))
        .unwrap();
        let (data, q, estimand) = mediated_series(fixture["data"]["n"].as_u64().unwrap() as usize);
        let est = TemporalMediationEstimator::new()
            .estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(1))
            .unwrap();
        let tolerance = fixture["acceptance"]["atol"].as_f64().unwrap();
        for (actual, field) in [
            (est.total.unwrap(), "total"),
            (est.direct.unwrap(), "direct"),
            (est.mediated.unwrap(), "mediated"),
        ] {
            let expected = fixture["reference"][field].as_f64().unwrap();
            assert!((actual - expected).abs() <= tolerance, "{field}: {actual} != {expected}");
        }
        assert!(
            est.effect.se_analytic().is_nan(),
            "iid Sobel SE is refused on lagged rows unless allow_iid_sobel_se"
        );
        let with_sobel = TemporalMediationEstimator::new()
            .with_allow_iid_sobel_se(true)
            .estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(1))
            .unwrap();
        let expected_se = fixture["reference"]["se_mediated_sobel"].as_f64().unwrap();
        assert!(
            (with_sobel.effect.se_analytic() - expected_se).abs() <= tolerance,
            "se_mediated_sobel: {} != {expected_se}",
            with_sobel.effect.se_analytic()
        );
        // total = c*delta, direct = c'*delta, mediated = a*b*delta come from three separate
        // OLS fits, but T is identical across the reduced-form and full regressions, so
        // c = c' + a*b holds exactly in-sample by Frisch-Waugh-Lovell. This is a guaranteed
        // identity today, not a live bug -- pin it as a cheap guard against a future change
        // (switching to WLS, regularizing one fit, altering a design matrix) silently
        // breaking it.
        let total = est.total.unwrap();
        let direct = est.direct.unwrap();
        let mediated = est.mediated.unwrap();
        assert!(
            (total - (direct + mediated)).abs() < 1e-9,
            "FWL identity violated: total={total} direct={direct} mediated={mediated} \
             direct+mediated={}",
            direct + mediated
        );
    }

    #[test]
    fn effect_surface_refuses_an_absent_component_instead_of_reporting_zero() {
        let full = TemporalEffectSurface::from_components(Some(1.5), Some(0.5), Some(1.0))
            .expect("all three components present");
        assert_eq!((full.total, full.direct, full.mediated), (1.5, 0.5, 1.0));
        assert_eq!(full.conditional, None);
        for missing in 0..3 {
            let pick = |i: usize, v: f64| (i != missing).then_some(v);
            let err =
                TemporalEffectSurface::from_components(pick(0, 1.5), pick(1, 0.5), pick(2, 1.0))
                    .expect_err("an absent component must be refused, not zero-filled");
            assert!(matches!(err, EstimationError::Unsupported { .. }));
        }
    }

    #[test]
    fn natural_contrast_without_flag_errors() {
        let (data, mut q, estimand) = mediated_series(300);
        q.contrast = MediationContrast::NaturalIndirect;
        let err = TemporalMediationEstimator::new()
            .estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(1))
            .unwrap_err();
        assert!(matches!(err, EstimationError::UnsupportedCoded { .. }));
        assert_eq!(err.reason_code(), Some("required_option_missing"));
    }

    #[test]
    fn point_fit_residuals_feed_the_normal_equation_scores_without_a_refit() {
        let n = 40;
        let x: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin()).collect();
        let t: Vec<f64> = (0..n).map(|i| 0.8 * x[i] + 0.3 * (1.3 * i as f64).cos()).collect();
        let m: Vec<f64> =
            (0..n).map(|i| 0.6 * t[i] + 0.4 * x[i] + 0.2 * (2.1 * i as f64).sin()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 0.5 * t[i] + 0.7 * m[i] - 0.3 * x[i] + 0.25 * (0.9 * i as f64).cos())
            .collect();
        let design = MediationDesign {
            columns: [t.as_slice(), &m, &y, &x].concat(),
            n,
            n_extra: 1,
            n_mediators: 1,
            window_complete: None,
        };
        let estimator = TemporalMediationEstimator::new();
        let fit = estimator.fit_design(&design, None, 1.0).unwrap();
        let iid = TemporalMediationEstimator::new().with_allow_iid_sobel_se(true);
        let with_variance = iid.fit_design(&design, None, 1.0).unwrap();
        assert!(with_variance.sigma2.iter().all(|v| v.is_finite()));
        assert!(fit.sigma2.iter().all(|v| v.is_nan()));
        assert_eq!(fit.direct.to_bits(), with_variance.direct.to_bits());
        assert_eq!(fit.mediated.to_bits(), with_variance.mediated.to_bits());
        assert_eq!(fit.total.to_bits(), with_variance.total.to_bits());
        let ordinary = design.contrast_scores(estimator.backend, &fit).unwrap();
        let analytic = design.contrast_scores(iid.backend, &with_variance).unwrap();
        for (x, y) in ordinary.iter().flatten().zip(analytic.iter().flatten()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        let scores = shared::mechanism_normal_scores(&fit);
        // M ~ [1, T, X] (3 columns), Y ~ [1, T, M, X] (4), Y ~ [1, T, X] (3).
        assert_eq!(scores.len(), 10);
        // Normal equations: every score series of an OLS fit sums to zero, and each is the
        // column times the residual of *that* regression.
        let cols = |c: &[&[f64]]| -> Vec<Vec<f64>> {
            std::iter::once(vec![1.0; n]).chain(c.iter().map(|s| s.to_vec())).collect()
        };
        let regressions = [
            (cols(&[&t, &x]), &fit.residuals[0]),
            (cols(&[&t, &m, &x]), &fit.residuals[1]),
            (cols(&[&t, &x]), &fit.residuals[2]),
        ];
        let mut k = 0;
        for (columns, residual) in &regressions {
            for column in columns {
                let total: f64 = scores[k].iter().sum();
                assert!(total.abs() < 1e-8, "score {k} sums to {total}");
                for r in 0..n {
                    assert!((scores[k][r] - column[r] * residual[r]).abs() < 1e-12);
                }
                k += 1;
            }
        }
    }

    #[test]
    fn contrast_scores_are_the_partialled_coefficient_influence_functions() {
        // An extra regressor correlated with T: centring T alone is not the
        // coefficient's influence function, residualizing it on the extras is.
        let n = 40;
        let x: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin()).collect();
        let t: Vec<f64> = (0..n).map(|i| 0.8 * x[i] + 0.3 * (1.3 * i as f64).cos()).collect();
        let m: Vec<f64> =
            (0..n).map(|i| 0.6 * t[i] + 0.4 * x[i] + 0.2 * (2.1 * i as f64).sin()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 0.5 * t[i] + 0.7 * m[i] - 0.3 * x[i] + 0.25 * (0.9 * i as f64).cos())
            .collect();
        let design = MediationDesign {
            columns: [t.as_slice(), &m, &y, &x].concat(),
            n,
            n_extra: 1,
            n_mediators: 1,
            window_complete: None,
        };
        let estimator = TemporalMediationEstimator::new();
        let fit = estimator.fit_design(&design, None, 1.0).unwrap();
        let [total, direct, mediated] = design.contrast_scores(estimator.backend, &fit).unwrap();
        // ψ_i = n·[(X'X)⁻¹X']_{k,i}·e_i: the k-th coefficient of regressing the unit
        // vector e_i on the design, times row i's residual, times n.
        let influence = |regressors: &[&[f64]], outcome: &[f64], k: usize| -> Vec<f64> {
            let mut matrix = vec![1.0; n];
            for column in regressors {
                matrix.extend_from_slice(column);
            }
            let ncols = 1 + regressors.len();
            let coef = ols_fit(FaerBackend, &matrix, ncols, outcome).unwrap();
            (0..n)
                .map(|i| {
                    let fitted = (0..ncols).map(|c| matrix[c * n + i] * coef[c]).sum::<f64>();
                    let mut unit = vec![0.0; n];
                    unit[i] = 1.0;
                    let row = ols_fit(FaerBackend, &matrix, ncols, &unit).unwrap()[k];
                    n as f64 * row * (outcome[i] - fitted)
                })
                .collect()
        };
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(u, v)| (u - v).abs() < 1e-8);
        assert!(close(&total, &influence(&[&t, &x], &y, 1)));
        assert!(close(&direct, &influence(&[&t, &m, &x], &y, 1)));
        let psi_a = influence(&[&t, &x], &m, 1);
        let psi_b = influence(&[&t, &m, &x], &y, 2);
        let delta: Vec<f64> =
            psi_a.iter().zip(&psi_b).map(|(a, b)| fit.b[0] * a + fit.a[0] * b).collect();
        assert!(close(&mediated, &delta));
    }

    #[test]
    fn shared_mechanism_ols_matches_the_hand_built_design_bit_for_bit() {
        // y = 1 + 2x, exactly. The shared solver must return those coefficients and the
        // design the two-column loop used to build by hand.
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [1.0, 3.0, 5.0, 7.0];
        let (slope, intercept, design, sigma2, residuals) =
            ols_two_col(FaerBackend, &x, &y, &[], true).unwrap();
        assert_eq!(intercept.to_bits(), 1.0_f64.to_bits());
        assert_eq!(slope.to_bits(), 2.0_f64.to_bits());
        assert_eq!(sigma2.to_bits(), 0.0_f64.to_bits());
        assert!(residuals.iter().all(|r| r.to_bits() == 0.0_f64.to_bits()));
        let mut hand = vec![0.0; 8];
        for i in 0..4 {
            hand[i] = 1.0;
            hand[4 + i] = x[i];
        }
        assert!(design.iter().zip(&hand).all(|(a, b)| a.to_bits() == b.to_bits()));

        let t = [0.0, 1.0, 0.0, 1.0];
        let m = [1.0, 2.0, 3.0, 4.0];
        let outcome = [1.0, 3.0, 3.0, 5.0];
        let (treatment, mediator, design, _, _) =
            ols_three_col(FaerBackend, &t, &m, &outcome, &[]).unwrap();
        let mut hand = vec![0.0; 12];
        for i in 0..4 {
            hand[i] = 1.0;
            hand[4 + i] = t[i];
            hand[8 + i] = m[i];
        }
        let (coef, _) = ols_fit_with_residuals(FaerBackend, &hand, 3, &outcome).unwrap();
        assert_eq!(treatment.to_bits(), coef[1].to_bits());
        assert_eq!(mediator.to_bits(), coef[2].to_bits());
        assert!(design.iter().zip(&hand).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// Two ordered mediators `T → M₁ → M₂ → Y` (plus `T → Y`): the mediated effect is the sum of
    /// the path products `a₁b₁ + a₂b₂`, which equals total − direct exactly in sample, and the
    /// single-mediator column layout is the `q = 1` case.
    #[test]
    fn a_mediator_set_sums_the_path_products_and_total_is_direct_plus_mediated() {
        let n = 200;
        let t: Vec<f64> =
            (0..n).map(|i| (0.31 * i as f64).sin() + 0.4 * (0.77 * i as f64).cos()).collect();
        let m1: Vec<f64> = (0..n).map(|i| 0.5 * t[i] + 0.3 * (1.7 * i as f64).sin()).collect();
        let m2: Vec<f64> =
            (0..n).map(|i| 0.4 * m1[i] + 0.2 * t[i] + 0.3 * (2.3 * i as f64).cos()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 0.25 * t[i] + 0.6 * m1[i] + 0.8 * m2[i] + 0.2 * (0.9 * i as f64).sin())
            .collect();
        let design = MediationDesign {
            columns: [t.as_slice(), &m1, &m2, &y].concat(),
            n,
            n_extra: 0,
            n_mediators: 2,
            window_complete: None,
        };
        let estimator = TemporalMediationEstimator::new();
        let fit = estimator.fit_design(&design, None, 1.0).unwrap();
        assert_eq!(fit.a.len(), 2);
        assert_eq!(fit.b.len(), 2);
        let expected = fit.a[0] * fit.b[0] + fit.a[1] * fit.b[1];
        assert!((fit.mediated - expected).abs() < 1e-12);
        // Total effect of T on Y through every route equals direct + Σ a_j b_j.
        assert!(
            (fit.total - (fit.direct + fit.mediated)).abs() < 1e-9,
            "{} {} {}",
            fit.total,
            fit.direct,
            fit.mediated
        );
        // The true values: direct 0.25; a₁ = 0.5, a₂ = 0.2 + 0.4·0.5 = 0.4; b = (0.6, 0.8).
        assert!((fit.direct - 0.25).abs() < 0.1, "{}", fit.direct);
        assert!((fit.mediated - (0.5 * 0.6 + 0.4 * 0.8)).abs() < 0.15, "{}", fit.mediated);
        let [total, direct, mediated] = design.contrast_scores(estimator.backend, &fit).unwrap();
        assert!([total, direct, mediated].iter().all(|score| score.len() == n));
        assert!(
            estimator.fit_design(&design, Some(&(0..n).rev().collect::<Vec<_>>()), 1.0).is_ok()
        );
    }
}
