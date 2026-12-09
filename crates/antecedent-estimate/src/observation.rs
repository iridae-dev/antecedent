//! Estimator-side handling of explicit outcome-observation mechanisms.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::float_cmp,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_core::diagnostic::{RouteCheck, RouteKind, RouteMass, RouteNativeDiagnostic};
use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, CausalResponse, Diagnostic, DiagnosticKind, DiagnosticScope,
    DiagnosticSeverity, IdentificationStatus, ObservationAssumption, ObservationSpec,
    ParametricAssumption, ResponseFunctional, ResponseQuery, ResponseUncertainty,
    SupportDiagnostic, TemporalNodeKey, VariableId,
};
use antecedent_data::{TableView, TabularData, TimeSeriesData};
use antecedent_stats::{
    FaerBackend, GaussianObservation, GlmDesignRef, GlmFamily, GlmOptions, LeastSquaresWorkspace,
    fit_glm, fit_observation_logistic_admitting, gaussian_observation_log_likelihood,
    kaplan_meier_ipcw, selected_outcome_pseudo_values,
};

use crate::arm::TreatmentArm;
use crate::{ContinuousResponseEstimator, EstimationError};

/// Selected-outcome correction used after fitting the observation model.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SelectedOutcomeCorrection {
    /// Inverse-probability weighting, `R Y / p(X)`.
    Ipw,
    /// Augmented inverse-probability weighting with a Gaussian linear outcome nuisance.
    Aipw,
}

/// The refusal of a failed observation-model fit. A converged fit whose observation
/// probabilities reach within `1e-8` of 0 or 1 means some rows have essentially no chance of
/// being observed (or of being missing): a positivity problem in the data, so it refuses as
/// `positivity_violated`, keeping the fit's diagnostics. Every other failure keeps its own
/// refusal.
pub(crate) fn observation_fit_error(error: antecedent_stats::StatsError) -> EstimationError {
    let saturated = matches!(
        error,
        antecedent_stats::StatsError::GlmRefused {
            kind: antecedent_stats::GlmRefusalKind::BoundarySaturated,
            ..
        }
    );
    let refused = EstimationError::from(error);
    if !saturated {
        return refused;
    }
    let mut fields = refused.refusal_fields().map(std::borrow::Cow::into_owned).unwrap_or_default();
    let rows = fields.boundary_count.map_or_else(
        || "some rows".to_owned(),
        |count| format!("{count} row{}", if count == 1 { "" } else { "s" }),
    );
    fields.remedy = Some(
        "restrict the population or covariates to where both observed and unobserved rows \
         occur, or obtain data or a design that observes those rows"
            .to_owned(),
    );
    EstimationError::refused_detail_with_fields(
        antecedent_core::reason_code!("positivity_violated"),
        "observation.boundary_saturated",
        format!(
            "the observation model gives {rows} a probability of being observed within 1e-8 of \
             0 or 1, so those rows have essentially no chance of the other observation status \
             and an inverse-probability weight is unsupported there. Restrict the population to \
             where both occur"
        ),
        fields,
    )
}

/// Numerical choices for observation-mechanism estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObservationEstimatorOptions {
    /// Selected-outcome correction.
    pub selected_correction: SelectedOutcomeCorrection,
    /// Declared floor for fitted observation probabilities; `None` when the caller declared
    /// none.
    ///
    /// An undeclared floor computes, identifies and binds calibration exactly as the declared
    /// default [`DEFAULT_OBSERVATION_PROBABILITY_FLOOR`], but a fitted observation probability
    /// within `1e-8` of 0 or 1 refuses as `positivity_violated` instead of being clamped. A
    /// declared floor governs those rows. Read the resolved value with
    /// [`Self::observation_floor`].
    pub observation_probability_floor: Option<f64>,
    /// Floor for estimated censoring survival.
    pub censoring_survival_floor: f64,
    /// Deterministic row-index folds for augmented-path nuisance cross-fitting.
    ///
    /// Used by [`SelectedOutcomeCorrection::Aipw`] only; see [`ObservationMechanismEstimator`]
    /// for why the inverse-probability path keeps its in-sample fit.
    pub crossfit_folds: usize,
}

/// The observation-probability floor used when the caller declares none.
pub const DEFAULT_OBSERVATION_PROBABILITY_FLOOR: f64 = 0.01;

impl ObservationEstimatorOptions {
    /// The resolved observation-probability floor: the declared value, else the default.
    /// Identity, wire and calibration bindings use this value, so an undeclared floor and the
    /// same value declared explicitly are indistinguishable there.
    #[must_use]
    pub fn observation_floor(&self) -> f64 {
        self.observation_probability_floor.unwrap_or(DEFAULT_OBSERVATION_PROBABILITY_FLOOR)
    }

    /// Whether the caller declared the floor, so that it governs saturated observation
    /// probabilities rather than leaving them refused.
    #[must_use]
    pub const fn observation_floor_declared(&self) -> bool {
        self.observation_probability_floor.is_some()
    }
}

impl Default for ObservationEstimatorOptions {
    fn default() -> Self {
        Self {
            selected_correction: SelectedOutcomeCorrection::Aipw,
            observation_probability_floor: None,
            censoring_survival_floor: 0.01,
            crossfit_folds: 5,
        }
    }
}

/// Column roles of a recorded-outcome / censoring-time / event-indicator observation.
#[derive(Clone, Copy)]
struct CensoringColumns {
    observed: VariableId,
    censoring: VariableId,
    event: VariableId,
    delayed_entry: Option<VariableId>,
}

/// The values behind [`CensoringColumns`], with the conditioning covariates (`n_cov`
/// columns, row-major) the censoring model reads.
#[derive(Clone, Copy)]
struct CensoringValues<'a> {
    observed: &'a [f64],
    censoring: &'a [f64],
    event: &'a [f64],
    covariates: &'a [f64],
    n_cov: usize,
    delayed_entry: Option<&'a [f64]>,
}

/// Out-of-fold selected-outcome nuisances, one prediction per source row.
struct CrossFittedSelectedNuisances {
    probabilities: Vec<f64>,
    outcome_predictions: Vec<f64>,
}

/// How selected-AIPW cross-fitting folds are assigned to observation rows.
#[derive(Clone, Copy)]
enum FoldLayout<'a> {
    /// Row `i` of an exchangeable table goes to fold `i % folds`.
    Interleaved,
    /// Row `i` sits at series position `positions[i]` in `0..span` and goes to the
    /// contiguous time block `positions[i]·folds / span`. Repeated positions (a block
    /// bootstrap drawing the same tuple twice) share a fold, and a validation row's
    /// serial neighbours mostly share its fold rather than training its nuisances.
    TimeBlocks { positions: &'a [usize], span: usize },
}

impl FoldLayout<'_> {
    fn fold_of(self, row: usize, folds: usize) -> usize {
        match self {
            Self::Interleaved => row % folds,
            Self::TimeBlocks { positions, span } => (positions[row] * folds / span).min(folds - 1),
        }
    }
}

/// Extra selected-AIPW outcome-model regressors: the downstream design columns the
/// declared observation conditioning set does not already carry.
struct OutcomeModelExtras {
    /// Column-major `rows × ncols`, aligned with the observation table rows.
    values: Vec<f64>,
    ncols: usize,
    /// Leading table rows whose extra regressors fall before the series start. Those rows
    /// keep the conditioning-only outcome model.
    lead: usize,
}

/// Regressors of every horizon's lag-aligned response design, as offsets relative to
/// the outcome time: the treatment at the policy offset and each identified adjustment
/// node, for a curve or single Set / Shift / Soft temporal response.
///
/// These are the columns the selected-AIPW outcome nuisance must condition on for the
/// pseudo-outcome regression to stay orthogonal to the estimated selection probability
/// (see [`ObservationMechanismEstimator::adjust_temporal_series`]).
///
/// # Errors
///
/// A query without a temporal attachment or treatment/outcome pair, a horizon count that
/// differs from `identifications`, or an adjustment node missing from its indexer.
pub fn temporal_curve_outcome_regressors(
    query: &ResponseQuery,
    identifications: &[(&antecedent_expr::IdentifiedEstimand, &antecedent_data::TemporalIndexer)],
) -> Result<Vec<TemporalNodeKey>, EstimationError> {
    let temporal = query.temporal.as_ref().ok_or_else(|| {
        EstimationError::unsupported_coded(
            antecedent_core::reason_code!("required_option_missing"),
            "temporal observation correction requires ResponseQuery.temporal",
        )
    })?;
    if temporal.horizons.len() != identifications.len() {
        return Err(EstimationError::unsupported(
            "temporal observation regressors need one identification per horizon",
        ));
    }
    let (treatment, _) = query.functional.primary_pair().ok_or_else(|| {
        EstimationError::unsupported("response query has no treatment/outcome pair")
    })?;
    let treatment_offset = temporal.treatment_offset()?;
    let mut keys = Vec::new();
    for (&horizon, &(estimand, indexer)) in temporal.horizons.iter().zip(identifications) {
        let outcome_offset = i32::try_from(horizon.saturating_sub(1)).unwrap_or(i32::MAX);
        keys.push(TemporalNodeKey {
            variable: treatment,
            offset: treatment_offset.saturating_sub(outcome_offset),
        });
        for &dense in estimand.adjustment_set.iter() {
            let key = indexer.key_of(dense.raw())?;
            keys.push(TemporalNodeKey {
                variable: key.variable,
                offset: key.offset.saturating_sub(outcome_offset),
            });
        }
    }
    keys.sort();
    keys.dedup();
    Ok(keys)
}

/// Parents of the outcome's stationary mechanism in `graph`, as offsets relative to the
/// outcome time: the regressors of the unfolded sequential outcome regression that a
/// Sequence overlay refits.
///
/// The outcome itself is also listed at `−lag` for every lagged edge out of the outcome
/// into a mechanism that can reach the outcome (its own or an ancestor's), i.e. every lag
/// at which the outcome can enter the unfolded Sequence design as a regressor.
/// [`ObservationMechanismEstimator::adjust_temporal_series`] refuses regressors that carry
/// the outcome at a nonzero offset: the correction replaces the outcome column with
/// pseudo-outcomes, which would then be regressors (errors in variables).
/// The selected-AIPW outcome nuisance never conditions on outcome columns.
#[must_use]
pub fn temporal_sequence_outcome_regressors(
    graph: &antecedent_graph::TemporalDag,
    outcome: VariableId,
) -> Vec<TemporalNodeKey> {
    let mut keys = Vec::new();
    // Template variables with a directed path to the outcome (the outcome included).
    let mut reaches_outcome = vec![outcome];
    loop {
        let before = reaches_outcome.len();
        for edge in graph.edges() {
            let Some((from, to)) = edge.parent_child() else {
                continue;
            };
            let (Some(from_key), Some(to_key)) = (graph.temporal_key(from), graph.temporal_key(to))
            else {
                continue;
            };
            if reaches_outcome.contains(&to_key.variable)
                && !reaches_outcome.contains(&from_key.variable)
            {
                reaches_outcome.push(from_key.variable);
            }
        }
        if reaches_outcome.len() == before {
            break;
        }
    }
    for edge in graph.edges() {
        let Some((from, to)) = edge.parent_child() else {
            continue;
        };
        let (Some(from_key), Some(to_key)) = (graph.temporal_key(from), graph.temporal_key(to))
        else {
            continue;
        };
        if from_key.variable == outcome
            && from_key.offset < to_key.offset
            && reaches_outcome.contains(&to_key.variable)
        {
            keys.push(TemporalNodeKey {
                variable: outcome,
                offset: from_key.offset.saturating_sub(to_key.offset),
            });
        }
    }
    for (index, _) in graph.nodes().iter().enumerate() {
        let id = antecedent_graph::DenseNodeId::from_raw(u32::try_from(index).unwrap_or(u32::MAX));
        let Some(key) = graph.temporal_key(id) else {
            continue;
        };
        if key.variable != outcome {
            continue;
        }
        for &parent in graph.parents(id) {
            if let Some(parent_key) = graph.temporal_key(parent) {
                keys.push(TemporalNodeKey {
                    variable: parent_key.variable,
                    offset: parent_key.offset.saturating_sub(key.offset),
                });
            }
        }
    }
    keys.sort();
    keys.dedup();
    keys
}

/// Pseudo-outcome representation produced by a supported observation mechanism.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationAdjustedOutcome {
    /// One pseudo-value per source row.
    ///
    /// Values already incorporate inverse-probability weighting and must not be weighted a
    /// second time by [`Self::weights`].
    pub values: Arc<[f64]>,
    /// Observation/IPCW weights exposed for diagnostics only.
    /// Unobserved/censored rows have zero weight.
    pub weights: Vec<f64>,
    /// Stable method identifier.
    pub method: Arc<str>,
    /// Set for a censoring correction whose censoring survival reached the positivity
    /// floor within the observed follow-up: an administrative-censoring boundary, in the
    /// original outcome units, past which (for right censoring) or before which (for left
    /// censoring, see `method`) no event can ever be observed. [`Self::values`] then
    /// estimate a restricted mean — `E[Y · 1{Y < tau}]` for right censoring, `E[Y · 1{Y >
    /// tau}]` for left censoring — not the unrestricted `E[Y]`; the unrestricted mean is not
    /// identified from these data and callers must label the result as restricted. `None`
    /// for the selected-outcome mechanism (no such boundary applies) and for a censoring
    /// correction whose censoring survival never reached the floor.
    pub tail_restriction: Option<f64>,
    /// Share of rows at or past [`Self::tail_restriction`] (before it for left censoring):
    /// the mass whose events cannot be observed. `Some` exactly when `tail_restriction` is.
    pub tail_mass: Option<f64>,
    /// The censoring check a censoring correction passed: every observed row's censoring
    /// survival reached the positivity floor (a row below it is a refusal, never a pass).
    /// Its unevaluable mass is [`Self::tail_mass`], or a measured zero when no tail was
    /// restricted. `None` for the selected-outcome mechanism, which has no censoring.
    pub censoring: Option<RouteNativeDiagnostic>,
}

impl ObservationAdjustedOutcome {
    /// Result diagnostics for the censoring checks of this correction.
    ///
    /// The restricted-tail model restriction (when the censoring survival reached the floor
    /// within follow-up) and the passed censoring check, each carrying its unevaluable mass.
    /// Empty for the selected-outcome mechanism.
    #[must_use = "dropped diagnostics are not on the result"]
    pub fn censoring_diagnostics(&self) -> Vec<Diagnostic> {
        let mut diagnostics = Vec::new();
        if let Some(tau) = self.tail_restriction {
            diagnostics.push(
                Diagnostic::new(
                    "response.observation_censoring_tail_unidentified",
                    DiagnosticKind::Scientific,
                    DiagnosticSeverity::Warning,
                    format!(
                        "the censoring survival reaches the positivity floor at {tau}; every unit still at risk there was censored, so no event beyond that boundary is observable and the published mean is the restricted mean of the outcome up to it, not the unrestricted mean"
                    ),
                )
                .with_route(RouteNativeDiagnostic::model_restriction(
                    self.tail_mass
                        .and_then(|mass| RouteMass::new(mass).ok())
                        .unwrap_or_else(RouteMass::unreported),
                )),
            );
        }
        if let Some(check) = self.censoring {
            diagnostics.push(check.to_diagnostic());
        }
        diagnostics
    }
}

/// Explicit observation-mechanism estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ObservationMechanismEstimator {
    /// Numerical and method options.
    pub options: ObservationEstimatorOptions,
}

impl ObservationMechanismEstimator {
    /// Construct with explicit options.
    #[must_use]
    pub const fn new(options: ObservationEstimatorOptions) -> Self {
        Self { options }
    }

    /// Produce IPW/AIPW or IPCW pseudo-outcomes for a response query.
    ///
    /// Selected outcomes require exactly one explicit
    /// [`ObservationAssumption::OutcomeIndependentGiven`] claim and fit a logistic
    /// observation model on those variables. Right/left censoring uses Kaplan–Meier for an
    /// empty independence set and a log-linear Cox censoring hazard for nonempty sets. `delayed_entry` is supported for right censoring;
    /// left censoring with delayed entry and interval censoring/truncation are refused here.
    ///
    /// Under [`SelectedOutcomeCorrection::Aipw`] both nuisances are cross-fit over
    /// `crossfit_folds` deterministic row-index folds (row `i` in fold `i % folds`), so no
    /// row's pseudo-value is built from a model that saw it — the sample-splitting
    /// condition the AIPW double-robustness argument assumes. The temporal entry points
    /// ([`Self::adjust_temporal_series`], [`Self::adjust_temporal_anchors`]) use
    /// contiguous time-block folds keyed by series position instead. A fold that cannot support either model is refused, never silently
    /// refit in sample. [`SelectedOutcomeCorrection::Ipw`] deliberately keeps its in-sample
    /// maximum-likelihood propensity, which is the published estimator.
    ///
    /// Cross-fitting removes the in-sample nuisance bias; it does not by itself support an
    /// interval, and this path still publishes no standard error.
    ///
    /// # Errors
    ///
    /// Unsupported mechanism/assumption combinations, malformed columns, positivity failure,
    /// or nuisance-model failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn adjusted_outcome(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        delayed_entry: Option<VariableId>,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        self.adjusted_outcome_kernel(data, query, delayed_entry)
    }

    #[doc(hidden)]
    pub fn adjusted_outcome_kernel(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        delayed_entry: Option<VariableId>,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        self.adjusted_outcome_with_extras(data, query, delayed_entry, None, FoldLayout::Interleaved)
    }

    fn adjusted_outcome_with_extras(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        delayed_entry: Option<VariableId>,
        extras: Option<&OutcomeModelExtras>,
        layout: FoldLayout<'_>,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        query.validate()?;
        self.validate_options()?;
        match &query.observation {
            ObservationSpec::Selected { observed, indicator, .. } => {
                if delayed_entry.is_some() {
                    return Err(EstimationError::unsupported_coded(
                        antecedent_core::reason_code!("option_not_applicable"),
                        "delayed entry applies only to right-censoring IPCW",
                    ));
                }
                self.selected(data, query, *observed, *indicator, extras, layout)
            }
            ObservationSpec::RightCensored { observed, censoring, event, .. } => self.censored(
                data,
                query,
                &CensoringColumns {
                    observed: *observed,
                    censoring: *censoring,
                    event: *event,
                    delayed_entry,
                },
                false,
            ),
            ObservationSpec::LeftCensored { observed, censoring, event, .. } => {
                if delayed_entry.is_some() {
                    return Err(EstimationError::unsupported_coded(
                        antecedent_core::reason_code!("option_not_applicable"),
                        "delayed entry is not defined for left-censoring sign reversal",
                    ));
                }
                self.censored(
                    data,
                    query,
                    &CensoringColumns {
                        observed: *observed,
                        censoring: *censoring,
                        event: *event,
                        delayed_entry: None,
                    },
                    true,
                )
            }
            ObservationSpec::Complete => Err(EstimationError::unsupported(
                "complete outcomes do not require observation-mechanism correction",
            )),
            ObservationSpec::IntervalCensored { .. } | ObservationSpec::Truncated { .. } => {
                Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("required_option_missing"),
                    "interval censoring and truncation require the opt-in Gaussian likelihood",
                ))
            }
        }
    }

    /// Estimate an observation-adjusted scalar mean-response curve.
    ///
    /// This composition first constructs a selected-outcome or censoring-adjusted
    /// pseudo-outcome, then applies the continuous-treatment response estimator.
    ///
    /// Censoring IPCW and selected IPW use the Horvitz–Thompson transform
    /// `Y* = Y · W`. Censored or IPW-unselected rows remain with `Y* = 0`; that
    /// is the HT contribution, not a complete-case drop. Default selected
    /// correction is AIPW: unselected rows receive the outcome-regression
    /// prediction `m(X)`, not zero.
    ///
    /// For selected outcomes, the declared
    /// [`ObservationAssumption::OutcomeIndependentGiven`] set must include the treatment and
    /// every causal adjustment variable. This containment makes the observation correction
    /// conditionally valid for the downstream response regression. Marginal Kaplan–Meier IPCW
    /// continues to require the stronger unconditional observation-independence claim.
    ///
    /// The returned point curve does **not** carry the complete-data response bands: those bands
    /// omit uncertainty from the estimated observation mechanism and would overstate precision.
    /// Joint nuisance-and-curve uncertainty is therefore reported as [`ResponseUncertainty::None`]
    /// with an explicit diagnostic warning.
    ///
    /// # Errors
    ///
    /// Non-curve response functionals, unsupported observation mechanisms or assumptions,
    /// selected-outcome conditioning that omits treatment/adjustment variables, and any
    /// observation or response-estimation failure are refused.
    #[allow(
        clippy::too_many_lines,
        reason = "validate the observation model, run the response estimate on the adjusted outcome, then attach the selection assumptions and weight diagnostics"
    )]
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn estimate_mean_curve(
        &self,
        response_estimator: &ContinuousResponseEstimator,
        data: &TabularData,
        query: &ResponseQuery,
        delayed_entry: Option<VariableId>,
        identification_status: IdentificationStatus,
        assumptions: AssumptionSet,
    ) -> Result<CausalResponse, EstimationError> {
        self.estimate_mean_curve_kernel(
            response_estimator,
            data,
            query,
            delayed_entry,
            identification_status,
            assumptions,
        )
    }

    #[doc(hidden)]
    #[allow(
        clippy::too_many_lines,
        reason = "validate the observation model, run the response estimate on the adjusted outcome, then attach the selection assumptions and weight diagnostics"
    )]
    pub fn estimate_mean_curve_kernel(
        &self,
        response_estimator: &ContinuousResponseEstimator,
        data: &TabularData,
        query: &ResponseQuery,
        delayed_entry: Option<VariableId>,
        identification_status: IdentificationStatus,
        assumptions: AssumptionSet,
    ) -> Result<CausalResponse, EstimationError> {
        let (outcome, treatment) = match &query.functional {
            ResponseFunctional::MeanCurve { outcome, treatment } => (*outcome, treatment.variable),
            _ => {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("route_not_supported"),
                    "observation-adjusted response composition currently supports MeanCurve only",
                ));
            }
        };
        if let ObservationSpec::Selected { .. } = query.observation {
            let conditioning = exact_outcome_independence(query)?;
            if !conditioning.contains(&treatment)
                || response_estimator
                    .adjustment_set
                    .iter()
                    .any(|variable| !conditioning.contains(variable))
            {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("required_option_missing"),
                    "selected-outcome response correction requires OutcomeIndependentGiven to include the treatment and every causal adjustment variable",
                ));
            }
        }
        let conditional_censoring = matches!(
            query.observation,
            ObservationSpec::RightCensored { .. } | ObservationSpec::LeftCensored { .. }
        ) && !censoring_independence(query)?.is_empty();
        let mut assumptions = assumptions;
        if conditional_censoring {
            let conditioning = censoring_independence(query)?;
            if !conditioning.contains(&treatment)
                || response_estimator
                    .adjustment_set
                    .iter()
                    .any(|variable| !conditioning.contains(variable))
            {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("required_option_missing"),
                    "conditional censoring response requires IndependentGiven to include treatment and every causal adjustment variable",
                ));
            }
            assumptions.push(AssumptionRecord {
                assumption: Assumption::ParametricRestriction(ParametricAssumption {
                    id: Arc::from("observation.cox_proportional_hazards"),
                    description: Arc::from("Conditional censoring uses a proportional-hazards model with log-linear effects of the declared covariates and Breslow ties; correct conditional censoring survival and positivity are required."),
                }),
                source: AssumptionSource::AlgorithmDefault { algorithm: Arc::from("estimate.observation_cox_ipcw") },
                scope: AssumptionScope::Estimation, status: AssumptionStatus::Declared,
            });
        }
        if response_estimator.options.simultaneous_replicates.is_some() {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("estimator_inference_mismatch"),
                "simultaneous bands are unavailable for observation-adjusted response curves",
            ));
        }
        let adjusted = self.adjusted_outcome_kernel(data, query, delayed_entry)?;
        let censoring_diagnostics = adjusted.censoring_diagnostics();
        let adjusted_data =
            data.with_replaced_float(outcome, adjusted.values).map_err(EstimationError::from)?;
        let mut complete_query = query.clone();
        complete_query.observation = ObservationSpec::Complete;
        complete_query.observation_assumptions = Arc::from([]);
        let mut response = response_estimator.estimate_identified(
            &adjusted_data,
            &complete_query,
            identification_status,
            assumptions,
        )?;
        let (minimum_weight, maximum_weight, effective_sample_size) =
            diagnostic_weight_summary(&adjusted.weights);
        response.uncertainty = ResponseUncertainty::None;
        response.provenance_id = Arc::from("estimate.response.observation_adjusted");
        response.support.diagnostics.push(SupportDiagnostic {
            id: Arc::from("response.observation_adjustment_weights"),
            values: Arc::from([minimum_weight, maximum_weight, effective_sample_size]),
            detail: Arc::from(
                "minimum positive weight, maximum weight, and Kish effective sample size; weights are diagnostic only and were already incorporated into the pseudo-outcome",
            ),
            scope: DiagnosticScope::Global,
        });
        response.support.warnings.push(Diagnostic::new(
            "response.observation_joint_uncertainty_unavailable",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "point estimate includes observation correction; uncertainty is omitted because complete-data curve bands do not account for the estimated observation mechanism",
        ));
        response.support.warnings.push(Diagnostic::new(
            "response.observation_adjustment_method",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Info,
            adjusted.method.clone(),
        ));
        if adjusted.method.as_ref() == "observation.selected.complete_collapse.v1" {
            response.support.warnings.push(Diagnostic::new(
                "response.observation_selected_complete_collapse",
                DiagnosticKind::Scientific,
                DiagnosticSeverity::Warning,
                "every selection indicator is 1, so the selected-outcome correction is the raw recorded outcome; a mis-coded indicator would look like no selection",
            ));
        }
        response.support.warnings.extend(censoring_diagnostics);
        Ok(response)
    }

    /// Observation correction on a temporal curve: same static primitives, with
    /// nonempty `IndependentGiven` / `OutcomeIndependentGiven` lag-aligned at the
    /// policy treatment offset.
    ///
    /// `adjustment` is the union of identified horizon adjustment variables.
    /// Selected and conditional-censoring pairs must name the treatment and every
    /// such variable.
    ///
    /// `outcome_regressors` are the columns (offsets relative to the outcome time) of the
    /// downstream response regressions that will consume the pseudo-outcome
    /// ([`temporal_curve_outcome_regressors`] / [`temporal_sequence_outcome_regressors`]).
    /// The selected-AIPW outcome nuisance conditions on the declared set at the policy
    /// offset **and** on those columns. With the declared set alone, a downstream design
    /// that also regresses on, e.g., the treatment at a second lag leaves the pseudo-outcome
    /// residual `Y − m` correlated with that regressor, so the downstream coefficients are
    /// protected only by the selection model and are first-order sensitive to its
    /// estimation error (not orthogonal in `π̂`). With the downstream columns in `m`,
    /// `E[Y* | design] = E[Y | design, R = 1]` whatever `π̂`, which equals the latent
    /// regression when selection is ignorable given the design columns. The selection
    /// model keeps the declared set. Censoring IPCW and plain selected IPW ignore
    /// `outcome_regressors`; so do columns of the observed outcome or indicator (they are
    /// not completely observed) and columns already in the declared set at the policy
    /// offset. Rows whose extra regressors would fall before the series start keep the
    /// declared-set outcome model.
    ///
    /// # Errors
    ///
    /// Unsupported pair, missing containment, delayed entry, or primitive failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn adjust_temporal_series(
        &self,
        data: &TimeSeriesData,
        query: &ResponseQuery,
        adjustment: &[VariableId],
        outcome_regressors: &[TemporalNodeKey],
    ) -> Result<(TimeSeriesData, ObservationAdjustedOutcome), EstimationError> {
        self.adjust_temporal_series_kernel(data, query, adjustment, outcome_regressors)
    }

    #[doc(hidden)]
    pub fn adjust_temporal_series_kernel(
        &self,
        data: &TimeSeriesData,
        query: &ResponseQuery,
        adjustment: &[VariableId],
        outcome_regressors: &[TemporalNodeKey],
    ) -> Result<(TimeSeriesData, ObservationAdjustedOutcome), EstimationError> {
        query.validate()?;
        query.require_supported_temporal_observation()?;
        if query.observation == ObservationSpec::Complete {
            return Err(EstimationError::unsupported(
                "complete outcomes do not require observation-mechanism correction",
            ));
        }
        let temporal = query.temporal.as_ref().ok_or_else(|| {
            EstimationError::unsupported_coded(
                antecedent_core::reason_code!("required_option_missing"),
                "temporal observation correction requires ResponseQuery.temporal",
            )
        })?;
        let offset = temporal.treatment_offset()?;
        if offset > 0 {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "temporal observation conditioning cannot use a future treatment offset",
            ));
        }
        let (treatment, outcome) = query.functional.primary_pair().ok_or_else(|| {
            EstimationError::unsupported("response query has no treatment/outcome pair")
        })?;
        require_temporal_observation_containment(query, treatment, adjustment)?;
        require_unlagged_outcome_regressor(outcome, outcome_regressors)?;
        let conditioning = temporal_conditioning_ids(query)?;
        let (table, start) = if conditioning.is_empty() {
            (TabularData::new(data.storage().clone()), 0)
        } else {
            lag_aligned_observation_table(data, conditioning, offset)?
        };
        let extras = self.outcome_model_extras(
            data,
            query,
            offset,
            outcome_regressors,
            &(start..data.row_count()).collect::<Vec<_>>(),
        )?;
        // Contiguous time-block folds over the lag-aligned rows `start..n`.
        let positions: Vec<usize> = (0..table.row_count()).collect();
        let layout = FoldLayout::TimeBlocks { positions: &positions, span: positions.len().max(1) };
        let mut adjusted =
            self.adjusted_outcome_with_extras(&table, query, None, extras.as_ref(), layout)?;
        if start != 0 {
            let source = data.float64_cow(outcome)?;
            if adjusted.values.len() + start != source.len() {
                return Err(EstimationError::unsupported(
                    "temporal observation subset does not cover the lag-aligned series",
                ));
            }
            adjusted.values = (0..source.len())
                .map(|row| if row < start { source[row] } else { adjusted.values[row - start] })
                .collect();
            let mut weights = vec![0.0; start];
            weights.append(&mut adjusted.weights);
            adjusted.weights = weights;
        }
        let series = data.with_replaced_float(outcome, Arc::clone(&adjusted.values))?;
        Ok((series, adjusted))
    }

    /// Tuple-level replicate of [`Self::adjust_temporal_series`] for block bootstraps.
    ///
    /// `anchors` are outcome-time row indices of `data` (repeats allowed, in resample
    /// order). Each anchor contributes its whole lag-aligned observation row — the
    /// outcome and indicators at the anchor, the conditioning set at the policy treatment
    /// offset — so no replicate row pairs values from different resampled blocks. The
    /// observation nuisance is refit on exactly those rows; the returned pseudo-outcomes
    /// align with `anchors`. Selected-AIPW folds are the same contiguous time blocks as
    /// [`Self::adjust_temporal_series`], keyed by each anchor's source position, so a
    /// tuple drawn more than once lands in a single fold and never trains the nuisance
    /// that predicts its own copy. `outcome_regressors` are as in
    /// [`Self::adjust_temporal_series`]; every anchor must reach all of them
    /// ([`Self::observation_row_lag`]).
    ///
    /// # Errors
    ///
    /// The refusals of [`Self::adjust_temporal_series`], or an anchor whose lag-aligned
    /// row does not exist.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticResponseDag route, which runs this kernel function with the same inputs"
    )]
    pub fn adjust_temporal_anchors(
        &self,
        data: &TimeSeriesData,
        query: &ResponseQuery,
        adjustment: &[VariableId],
        outcome_regressors: &[TemporalNodeKey],
        anchors: &[usize],
    ) -> Result<Arc<[f64]>, EstimationError> {
        self.adjust_temporal_anchors_kernel(data, query, adjustment, outcome_regressors, anchors)
    }

    #[doc(hidden)]
    pub fn adjust_temporal_anchors_kernel(
        &self,
        data: &TimeSeriesData,
        query: &ResponseQuery,
        adjustment: &[VariableId],
        outcome_regressors: &[TemporalNodeKey],
        anchors: &[usize],
    ) -> Result<Arc<[f64]>, EstimationError> {
        query.validate()?;
        query.require_supported_temporal_observation()?;
        if query.observation == ObservationSpec::Complete {
            return Err(EstimationError::unsupported(
                "complete outcomes do not require observation-mechanism correction",
            ));
        }
        let temporal = query.temporal.as_ref().ok_or_else(|| {
            EstimationError::unsupported_coded(
                antecedent_core::reason_code!("required_option_missing"),
                "temporal observation correction requires ResponseQuery.temporal",
            )
        })?;
        let offset = temporal.treatment_offset()?;
        if offset > 0 {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "temporal observation conditioning cannot use a future treatment offset",
            ));
        }
        let (treatment, _) = query.functional.primary_pair().ok_or_else(|| {
            EstimationError::unsupported("response query has no treatment/outcome pair")
        })?;
        require_temporal_observation_containment(query, treatment, adjustment)?;
        let conditioning = temporal_conditioning_ids(query)?;
        let lag = if conditioning.is_empty() { 0 } else { offset.unsigned_abs() as usize };
        let n = data.row_count();
        if anchors.iter().any(|&anchor| anchor < lag || anchor >= n) {
            return Err(EstimationError::unsupported(
                "temporal observation anchor has no lag-aligned observation row",
            ));
        }
        let extras = self.outcome_model_extras(data, query, offset, outcome_regressors, anchors)?;
        if extras.as_ref().is_some_and(|extras| extras.lead > 0) {
            return Err(EstimationError::unsupported(
                "temporal observation anchor has no lag-aligned outcome-model row",
            ));
        }
        let covariates = gather_anchor_columns(data, conditioning, anchors, lag)?;
        match &query.observation {
            ObservationSpec::Selected { observed, indicator, .. } => {
                if conditioning.iter().any(|id| id == observed || id == indicator) {
                    return Err(EstimationError::unsupported(
                        "observation-model conditions cannot include observed outcome or indicator",
                    ));
                }
                let y = gather_anchor_column(data, *observed, anchors, 0)?;
                let r = gather_anchor_column(data, *indicator, anchors, 0)?;
                let positions: Vec<usize> = anchors.iter().map(|&anchor| anchor - lag).collect();
                let layout = FoldLayout::TimeBlocks { positions: &positions, span: n - lag };
                Ok(self
                    .selected_from_columns(
                        &y,
                        &r,
                        &covariates,
                        conditioning.len(),
                        extras.as_ref(),
                        layout,
                    )?
                    .values)
            }
            ObservationSpec::RightCensored { observed, censoring, event, .. }
            | ObservationSpec::LeftCensored { observed, censoring, event, .. } => {
                if conditioning.iter().any(|v| [observed, censoring, event].contains(&v)) {
                    return Err(EstimationError::unsupported(
                        "censoring conditioning cannot include recorded outcome, censoring time, or event indicator",
                    ));
                }
                let y = gather_anchor_column(data, *observed, anchors, 0)?;
                let c = gather_anchor_column(data, *censoring, anchors, 0)?;
                let d = gather_anchor_column(data, *event, anchors, 0)?;
                let reverse = matches!(query.observation, ObservationSpec::LeftCensored { .. });
                Ok(self
                    .censored_from_columns(
                        &CensoringValues {
                            observed: &y,
                            censoring: &c,
                            event: &d,
                            covariates: &covariates,
                            n_cov: conditioning.len(),
                            delayed_entry: None,
                        },
                        reverse,
                    )?
                    .values)
            }
            _ => Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "temporal observation correction supports selected and left/right censoring only",
            )),
        }
    }

    /// Largest lag (in rows before the outcome time) an observation row reads: the
    /// declared conditioning set at the policy offset and, for selected AIPW, every
    /// retained outcome-model regressor. Tuple bootstraps start their anchors at least
    /// this far into the series.
    ///
    /// # Errors
    ///
    /// A query without a supported observation assumption or temporal attachment.
    pub fn observation_row_lag(
        &self,
        query: &ResponseQuery,
        outcome_regressors: &[TemporalNodeKey],
    ) -> Result<usize, EstimationError> {
        if query.observation == ObservationSpec::Complete {
            return Ok(0);
        }
        let offset = query
            .temporal
            .as_ref()
            .ok_or_else(|| {
                EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("required_option_missing"),
                    "temporal observation correction requires ResponseQuery.temporal",
                )
            })?
            .treatment_offset()?;
        let conditioning = temporal_conditioning_ids(query)?;
        let base = if conditioning.is_empty() { 0 } else { offset.unsigned_abs() as usize };
        let extra = self
            .retained_outcome_regressors(query, offset, outcome_regressors)?
            .iter()
            .map(|key| key.offset.unsigned_abs() as usize)
            .max()
            .unwrap_or(0);
        Ok(base.max(extra))
    }

    /// Outcome-model regressors kept for the selected-AIPW nuisance (see
    /// [`Self::adjust_temporal_series`]); empty for every other correction.
    fn retained_outcome_regressors(
        &self,
        query: &ResponseQuery,
        offset: i32,
        outcome_regressors: &[TemporalNodeKey],
    ) -> Result<Vec<TemporalNodeKey>, EstimationError> {
        let ObservationSpec::Selected { latent, observed, indicator } = &query.observation else {
            return Ok(Vec::new());
        };
        if self.options.selected_correction != SelectedOutcomeCorrection::Aipw {
            return Ok(Vec::new());
        }
        let conditioning = exact_outcome_independence(query)?;
        let mut keys: Vec<TemporalNodeKey> = outcome_regressors
            .iter()
            .copied()
            .filter(|key| {
                key.offset <= 0
                    && ![*latent, *observed, *indicator].contains(&key.variable)
                    && !(key.offset == offset && conditioning.contains(&key.variable))
            })
            .collect();
        keys.sort();
        keys.dedup();
        Ok(keys)
    }

    /// Column-major extra outcome-model regressors for the observation rows whose outcome
    /// times are `rows` (series indices, in table order).
    fn outcome_model_extras(
        &self,
        data: &TimeSeriesData,
        query: &ResponseQuery,
        offset: i32,
        outcome_regressors: &[TemporalNodeKey],
        rows: &[usize],
    ) -> Result<Option<OutcomeModelExtras>, EstimationError> {
        let keys = self.retained_outcome_regressors(query, offset, outcome_regressors)?;
        if keys.is_empty() || rows.is_empty() {
            return Ok(None);
        }
        let reach = keys.iter().map(|key| key.offset.unsigned_abs() as usize).max().unwrap_or(0);
        let lead = rows.iter().take_while(|&&row| row < reach).count();
        if rows[lead..].iter().any(|&row| row < reach) {
            return Err(EstimationError::unsupported(
                "temporal observation rows must reach every outcome-model regressor",
            ));
        }
        let mut values = Vec::with_capacity(rows.len() * keys.len());
        for key in &keys {
            let lag = key.offset.unsigned_abs() as usize;
            let full = data.float64_cow(key.variable)?;
            for &row in rows {
                values.push(if row >= lag { full[row - lag] } else { f64::NAN });
            }
        }
        if values.chunks(rows.len()).any(|column| column[lead..].iter().any(|v| !v.is_finite())) {
            return Err(EstimationError::unsupported(
                "observation-model covariates must be completely observed and finite",
            ));
        }
        Ok(Some(OutcomeModelExtras { values, ncols: keys.len(), lead }))
    }

    /// Evaluate the opt-in Gaussian likelihood for the query's observation mechanism.
    ///
    /// The query must explicitly declare
    /// `ObservationAssumption::Structural("gaussian_observation_likelihood")`. `means` must
    /// contain one latent-outcome mean per source row. Selected outcomes are not supported by
    /// this likelihood path.
    ///
    /// # Errors
    ///
    /// Missing structural opt-in, unsupported mechanism, malformed data, or invalid likelihood.
    pub fn gaussian_log_likelihood(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        means: &[f64],
        sigma: f64,
    ) -> Result<f64, EstimationError> {
        query.validate()?;
        if means.len() != data.row_count() {
            return Err(EstimationError::unsupported(
                "Gaussian observation means must align with source rows",
            ));
        }
        let opted_in = query.observation_assumptions.iter().any(|assumption| {
            matches!(assumption, ObservationAssumption::Structural(name) if name.as_ref() == "gaussian_observation_likelihood")
        });
        if !opted_in {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("required_option_missing"),
                "Gaussian censoring/truncation likelihood requires an explicit structural opt-in",
            ));
        }
        let observations = gaussian_observations(data, &query.observation)?;
        Ok(gaussian_observation_log_likelihood(&observations, means, sigma)?)
    }

    fn validate_options(&self) -> Result<(), EstimationError> {
        let floor = self.options.observation_floor();
        if !floor.is_finite()
            || !(0.0..0.5).contains(&floor)
            || !self.options.censoring_survival_floor.is_finite()
            || !(0.0..1.0).contains(&self.options.censoring_survival_floor)
            || self.options.crossfit_folds < 2
        {
            return Err(EstimationError::unsupported("invalid observation-estimator options"));
        }
        Ok(())
    }

    fn selected(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        observed_id: VariableId,
        indicator_id: VariableId,
        extras: Option<&OutcomeModelExtras>,
        layout: FoldLayout<'_>,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        let conditioning = exact_outcome_independence(query)?;
        if conditioning.iter().any(|id| *id == observed_id || *id == indicator_id) {
            return Err(EstimationError::unsupported(
                "observation-model conditions cannot include observed outcome or indicator",
            ));
        }
        let observed = data.float64_values(observed_id)?;
        let indicator = data.float64_values(indicator_id)?;
        let covariates = read_complete_columns(data, conditioning)?;
        self.selected_from_columns(
            &observed,
            &indicator,
            &covariates,
            conditioning.len(),
            extras,
            layout,
        )
    }

    #[allow(
        clippy::float_cmp,
        reason = "the flag column is a 0/1 coding written by the data layer, so exact comparison against those two values is the intended test"
    )]
    fn selected_from_columns(
        &self,
        observed: &[f64],
        indicator: &[f64],
        covariates: &[f64],
        n_cov: usize,
        extras: Option<&OutcomeModelExtras>,
        layout: FoldLayout<'_>,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        if indicator.iter().all(|&r| TreatmentArm::exact(r).is_some_and(TreatmentArm::is_treated)) {
            if observed.iter().any(|value| !value.is_finite()) {
                return Err(EstimationError::unsupported("selected outcomes must be finite"));
            }
            return Ok(ObservationAdjustedOutcome {
                values: Arc::from(observed),
                weights: vec![1.0; observed.len()],
                method: Arc::from("observation.selected.complete_collapse.v1"),
                tail_restriction: None,
                tail_mass: None,
                censoring: None,
            });
        }
        let (probabilities, outcome_predictions) = match self.options.selected_correction {
            // Plain IPW keeps the in-sample maximum-likelihood propensity. That is the
            // published estimator, and estimating the propensity in sample is what makes it
            // efficient — cross-fitting here would deviate from the citation to no end.
            SelectedOutcomeCorrection::Ipw => {
                let fit = fit_observation_logistic_admitting(
                    indicator,
                    covariates,
                    n_cov,
                    self.options.observation_floor(),
                    self.options.observation_floor_declared(),
                )
                .map_err(observation_fit_error)?;
                (fit.probabilities, None)
            }
            // The augmented path is where sample splitting earns its keep: the AIPW
            // double-robustness and asymptotic-linearity arguments assume the nuisances were
            // not fit on the row they are evaluated at.
            SelectedOutcomeCorrection::Aipw => {
                let nuisances = self
                    .crossfit_selected_nuisances(observed, indicator, covariates, extras, layout)?;
                (nuisances.probabilities, Some(nuisances.outcome_predictions))
            }
        };
        let values = selected_outcome_pseudo_values(
            observed,
            indicator,
            &probabilities,
            outcome_predictions.as_deref(),
        )?;
        let weights = indicator
            .iter()
            .zip(&probabilities)
            .map(|(&r, &p)| if r == 1.0 { 1.0 / p } else { 0.0 })
            .collect();
        Ok(ObservationAdjustedOutcome {
            values: values.into(),
            weights,
            method: Arc::from(match self.options.selected_correction {
                SelectedOutcomeCorrection::Ipw => "observation.selected.logistic_ipw.v1",
                SelectedOutcomeCorrection::Aipw => "observation.selected.crossfit_logistic_aipw.v1",
            }),
            tail_restriction: None,
            tail_mass: None,
            censoring: None,
        })
    }

    /// Fit both selected-outcome nuisances out of fold.
    ///
    /// Folds follow `layout`: the deterministic row-index folds used elsewhere in this
    /// crate for exchangeable rows, contiguous time blocks for temporal rows. Every row
    /// receives a probability and an outcome prediction from a model fit without it (or any
    /// copy of it: repeated positions share a fold). A fold
    /// whose training rows cannot support either model is refused rather than quietly
    /// falling back to an in-sample fit, which would reintroduce exactly the bias the
    /// splitting removes.
    ///
    /// With `extras`, the outcome regression also conditions on those columns (the
    /// selection model does not); rows before `extras.lead` keep the conditioning-only
    /// outcome regression, fit on the same training fold.
    fn crossfit_selected_nuisances(
        &self,
        observed: &[f64],
        indicator: &[f64],
        covariates: &[f64],
        extras: Option<&OutcomeModelExtras>,
        layout: FoldLayout<'_>,
    ) -> Result<CrossFittedSelectedNuisances, EstimationError> {
        let n = indicator.len();
        let folds = self.options.crossfit_folds;
        let ncols = covariates.len().checked_div(n).unwrap_or(0);
        if extras.is_some_and(|extras| extras.values.len() != n * extras.ncols) {
            return Err(EstimationError::unsupported(
                "outcome-model regressors must align with observation rows",
            ));
        }
        // Declared conditioning columns followed by the extra outcome-model columns.
        let augmented = extras.map(|extras| {
            let mut values = covariates.to_vec();
            values.extend_from_slice(&extras.values);
            (values, ncols + extras.ncols, extras.lead)
        });
        if folds > n {
            return Err(EstimationError::unsupported(
                "cross-fitting folds cannot exceed observed rows",
            ));
        }
        let mut probabilities = vec![f64::NAN; n];
        let mut outcome_predictions = vec![f64::NAN; n];
        let fold_of: Vec<usize> = (0..n).map(|row| layout.fold_of(row, folds)).collect();
        for fold in 0..folds {
            let train: Vec<usize> = (0..n).filter(|&i| fold_of[i] != fold).collect();
            let valid: Vec<usize> = (0..n).filter(|&i| fold_of[i] == fold).collect();
            if valid.is_empty() {
                continue;
            }
            let train_indicator: Vec<f64> = train.iter().map(|&i| indicator[i]).collect();
            let train_covariates = subset_colmajor(covariates, n, ncols, &train);
            let fit = fit_observation_logistic_admitting(
                &train_indicator,
                &train_covariates,
                ncols,
                self.options.observation_floor(),
                self.options.observation_floor_declared(),
            )
            .map_err(|error| {
                if matches!(
                    error,
                    antecedent_stats::StatsError::GlmRefused {
                        kind: antecedent_stats::GlmRefusalKind::BoundarySaturated,
                        ..
                    }
                ) {
                    return observation_fit_error(error);
                }
                EstimationError::unsupported(
                    "a cross-fitting fold cannot support the observation model; reduce crossfit_folds or supply more rows covering both observed and unobserved outcomes",
                )
            })?;
            let lead = augmented.as_ref().map_or(0, |(_, _, lead)| *lead);
            let train_observed: Vec<f64> = train.iter().map(|&i| observed[i]).collect();
            let base = if augmented.is_none() || valid.iter().any(|&row| row < lead) {
                Some(fit_selected_outcome_regression(
                    &train_observed,
                    &train_indicator,
                    &train_covariates,
                    ncols,
                )?)
            } else {
                None
            };
            let augmented_fit = augmented
                .as_ref()
                .map(|(values, width, lead)| {
                    let rows: Vec<usize> = train.iter().copied().filter(|&i| i >= *lead).collect();
                    let train_values = subset_colmajor(values, n, *width, &rows);
                    let train_observed: Vec<f64> = rows.iter().map(|&i| observed[i]).collect();
                    let train_indicator: Vec<f64> = rows.iter().map(|&i| indicator[i]).collect();
                    fit_selected_outcome_regression(
                        &train_observed,
                        &train_indicator,
                        &train_values,
                        *width,
                    )
                })
                .transpose()?;
            for &row in &valid {
                let features = covariate_row(covariates, n, ncols, row);
                probabilities[row] = fit.probability_at(&features)?;
                outcome_predictions[row] = match (&augmented, &augmented_fit, &base) {
                    (Some((values, width, lead)), Some(coefficients), _) if row >= *lead => {
                        predict_linear(coefficients, &covariate_row(values, n, *width, row))
                    }
                    (_, _, Some(coefficients)) => predict_linear(coefficients, &features),
                    _ => f64::NAN,
                };
            }
        }
        if probabilities.iter().chain(&outcome_predictions).any(|value| !value.is_finite()) {
            return Err(EstimationError::unsupported(
                "cross-fitted observation nuisances produced a non-finite prediction",
            ));
        }
        Ok(CrossFittedSelectedNuisances { probabilities, outcome_predictions })
    }

    fn censored(
        &self,
        data: &TabularData,
        query: &ResponseQuery,
        columns: &CensoringColumns,
        reverse: bool,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        let CensoringColumns {
            observed: observed_id,
            censoring: censoring_id,
            event: event_id,
            delayed_entry,
        } = *columns;
        let conditioning = censoring_independence(query)?;
        if conditioning.iter().any(|v| [observed_id, censoring_id, event_id].contains(v)) {
            return Err(EstimationError::unsupported(
                "censoring conditioning cannot include recorded outcome, censoring time, or event indicator",
            ));
        }
        if !conditioning.is_empty() && delayed_entry.is_some() {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "conditional Cox IPCW does not support delayed entry",
            ));
        }
        for id in [observed_id, censoring_id, event_id] {
            if (0..data.row_count())
                .any(|row| !data.column(id).is_ok_and(|c| c.validity().is_valid(row)))
            {
                return Err(EstimationError::unsupported(
                    "censoring inputs must be completely observed",
                ));
            }
        }
        let observed = data.float64_values(observed_id)?;
        let censoring = data.float64_values(censoring_id)?;
        let event = data.float64_values(event_id)?;
        let covariates = if conditioning.is_empty() {
            Vec::new()
        } else {
            read_complete_columns(data, conditioning)?
        };
        let entry_values = delayed_entry.map(|id| data.float64_values(id)).transpose()?;
        self.censored_from_columns(
            &CensoringValues {
                observed: &observed,
                censoring: &censoring,
                event: &event,
                covariates: &covariates,
                n_cov: conditioning.len(),
                delayed_entry: entry_values.as_deref(),
            },
            reverse,
        )
    }

    #[allow(
        clippy::float_cmp,
        reason = "the flag column is a 0/1 coding written by the data layer, so exact comparison against those two values is the intended test"
    )]
    fn censored_from_columns(
        &self,
        values: &CensoringValues<'_>,
        reverse: bool,
    ) -> Result<ObservationAdjustedOutcome, EstimationError> {
        let CensoringValues { observed, censoring, event, covariates, n_cov, delayed_entry } =
            *values;
        if observed.iter().chain(censoring).any(|v| !v.is_finite()) {
            return Err(EstimationError::unsupported(
                "censoring times and recorded outcomes must be finite",
            ));
        }
        for i in 0..observed.len() {
            let compatible =
                if reverse { observed[i] >= censoring[i] } else { observed[i] <= censoring[i] };
            if !compatible || (event[i] == 0.0 && observed[i] != censoring[i]) {
                return Err(EstimationError::unsupported(
                    "recorded outcome is incompatible with its censoring value/event",
                ));
            }
        }
        let transformed: Vec<f64> =
            observed.iter().map(|&value| if reverse { -value } else { value }).collect();
        // Marginal (`n_cov == 0`) and conditional (Cox) IPCW both report zero weight for
        // censored rows and whether the marginal censoring survival reached the positivity
        // floor within the follow-up — the tell that the tail beyond that point cannot be
        // identified from these data (see `KaplanMeierIpcw`). Covariates cannot recover
        // it: every unit still at risk at that boundary was censored.
        let (weights, tail_restriction_transformed) = if n_cov == 0 {
            let fit = kaplan_meier_ipcw(
                &transformed,
                event,
                delayed_entry,
                self.options.censoring_survival_floor,
            )?;
            (fit.weights, fit.tail_restriction)
        } else {
            let fit = antecedent_stats::cox_ipcw(
                &transformed,
                event,
                covariates,
                n_cov,
                self.options.censoring_survival_floor,
            )?;
            let tail = antecedent_stats::censoring_tail_restriction(
                &transformed,
                event,
                self.options.censoring_survival_floor,
            )?;
            (fit.weights, tail)
        };
        // A left-censoring correction reverses the sign before fitting, so a transformed-
        // scale boundary `tau` (unidentified for `transformed >= tau`, i.e. `-observed >=
        // tau`) is the original-scale boundary `-tau` (unidentified for `observed <= -tau`).
        let tail_restriction =
            tail_restriction_transformed.map(|tau| if reverse { -tau } else { tau });
        let tail_mass = tail_restriction_transformed.map(|tau| {
            let beyond = transformed.iter().filter(|&&value| value >= tau).count();
            beyond as f64 / transformed.len().max(1) as f64
        });
        // Horvitz–Thompson transform: Y* = Y · (δ / G). Censored rows contribute
        // exactly 0; uncensored rows are upweighted by 1/G. The unweighted mean
        // of Y* is the IPCW mean. Dropping the zeros would be complete-case
        // analysis, not IPCW.
        let values = observed.iter().zip(&weights).map(|(&y, &w)| y * w).collect();
        let unevaluable_mass =
            RouteMass::new(tail_mass.unwrap_or(0.0)).unwrap_or_else(|_| RouteMass::unreported());
        Ok(ObservationAdjustedOutcome {
            values,
            weights,
            tail_restriction,
            tail_mass,
            censoring: Some(RouteNativeDiagnostic::check(
                RouteKind::Censoring,
                RouteCheck::new(false, unevaluable_mass),
            )),
            method: Arc::from(if n_cov > 0 {
                if reverse {
                    "observation.left_censored.cox_ipcw_sign_reversal.v1"
                } else {
                    "observation.right_censored.cox_ipcw.v1"
                }
            } else if reverse {
                "observation.left_censored.km_ipcw_sign_reversal.v1"
            } else if delayed_entry.is_some() {
                "observation.right_censored.km_ipcw_delayed_entry.v1"
            } else {
                "observation.right_censored.km_ipcw.v1"
            }),
        })
    }
}

/// Refusal for an observation-adjusted temporal response whose downstream design reads
/// the outcome at a nonzero lag.
pub const LAGGED_OUTCOME_REGRESSOR_REFUSAL: &str = "observation-adjusted temporal responses require the outcome to enter the unfolded design only at the outcome time; a lagged outcome regressor would be replaced by pseudo-outcomes (errors in variables)";

/// Refuse an observation-adjusted temporal response whose downstream design carries the
/// outcome at a nonzero lag: a Sequence overlay's unfolded outcome regression (see
/// [`temporal_sequence_outcome_regressors`]) or a curve / Set / Shift design whose
/// lag-aligned adjustment set holds a lagged outcome (see
/// [`temporal_curve_outcome_regressors`]). The correction replaces the outcome column by
/// pseudo-outcomes, so every lagged outcome regressor would be a noisy proxy of the latent
/// outcome and attenuate its coefficient.
fn require_unlagged_outcome_regressor(
    outcome: VariableId,
    outcome_regressors: &[TemporalNodeKey],
) -> Result<(), EstimationError> {
    if outcome_regressors.iter().any(|key| key.variable == outcome && key.offset != 0) {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            LAGGED_OUTCOME_REGRESSOR_REFUSAL,
        ));
    }
    Ok(())
}

fn temporal_conditioning_ids(query: &ResponseQuery) -> Result<&[VariableId], EstimationError> {
    match &query.observation {
        ObservationSpec::Selected { .. } => exact_outcome_independence(query),
        ObservationSpec::RightCensored { .. } | ObservationSpec::LeftCensored { .. } => {
            censoring_independence(query)
        }
        _ => Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "temporal observation correction supports selected and left/right censoring only",
        )),
    }
}

pub(crate) fn require_temporal_observation_containment(
    query: &ResponseQuery,
    treatment: VariableId,
    adjustment: &[VariableId],
) -> Result<(), EstimationError> {
    match &query.observation {
        ObservationSpec::Selected { .. } => {
            let conditioning = exact_outcome_independence(query)?;
            if !conditioning.contains(&treatment)
                || adjustment.iter().any(|variable| !conditioning.contains(variable))
            {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("required_option_missing"),
                    "selected-outcome response correction requires OutcomeIndependentGiven to include the treatment and every causal adjustment variable",
                ));
            }
        }
        ObservationSpec::RightCensored { .. } | ObservationSpec::LeftCensored { .. } => {
            let conditioning = censoring_independence(query)?;
            if !conditioning.is_empty()
                && (!conditioning.contains(&treatment)
                    || adjustment.iter().any(|variable| !conditioning.contains(variable)))
            {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("required_option_missing"),
                    "conditional censoring response requires IndependentGiven to include treatment and every causal adjustment variable",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

fn lag_aligned_observation_table(
    data: &TimeSeriesData,
    conditioning: &[VariableId],
    offset: i32,
) -> Result<(TabularData, usize), EstimationError> {
    let lag = offset.unsigned_abs() as usize;
    let n = data.row_count();
    if n <= lag {
        return Err(EstimationError::unsupported(
            "temporal observation conditioning requires more rows than the treatment lag",
        ));
    }
    let start = lag;
    let rows = n - start;
    let schema = data.schema().clone();
    let columns = schema
        .variables()
        .iter()
        .map(|var| {
            let values = match data.float64_slice(var.id) {
                Ok(values) => std::borrow::Cow::Borrowed(values),
                Err(_) => data.float64_cow(var.id)?,
            };
            let start = if conditioning.contains(&var.id) { 0 } else { start };
            let column = antecedent_data::Float64Column::new(
                var.id,
                Arc::<[f64]>::from(&values[start..start + rows]),
                antecedent_data::ValidityBitmap::all_valid(rows),
            )?;
            Ok(antecedent_data::OwnedColumn::Float64(column))
        })
        .collect::<Result<Vec<_>, antecedent_data::DataError>>()?;
    let table = TabularData::new(antecedent_data::OwnedColumnarStorage::try_new(
        schema, columns, None, None,
    )?);
    Ok((table, start))
}

fn diagnostic_weight_summary(weights: &[f64]) -> (f64, f64, f64) {
    let minimum =
        weights.iter().copied().filter(|weight| *weight > 0.0).fold(f64::INFINITY, f64::min);
    let maximum = weights.iter().copied().fold(0.0_f64, f64::max);
    let sum = weights.iter().sum::<f64>();
    let sum_squares = weights.iter().map(|weight| weight * weight).sum::<f64>();
    let effective_sample_size = if sum_squares > 0.0 { sum * sum / sum_squares } else { 0.0 };
    (if minimum.is_finite() { minimum } else { 0.0 }, maximum, effective_sample_size)
}

fn exact_outcome_independence(query: &ResponseQuery) -> Result<&[VariableId], EstimationError> {
    let mut claims =
        query.observation_assumptions.iter().filter_map(|assumption| match assumption {
            ObservationAssumption::OutcomeIndependentGiven(vars) => Some(vars.as_ref()),
            _ => None,
        });
    let Some(first) = claims.next() else {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("required_option_missing"),
            "selected-outcome correction requires OutcomeIndependentGiven",
        ));
    };
    if claims.next().is_some() || query.observation_assumptions.len() != 1 {
        return Err(EstimationError::unsupported(
            "selected-outcome correction requires exactly one supported observation assumption",
        ));
    }
    Ok(first)
}

fn censoring_independence(query: &ResponseQuery) -> Result<&[VariableId], EstimationError> {
    if query.observation_assumptions.len() != 1 {
        return Err(EstimationError::unsupported(
            "IPCW requires exactly one independence assumption",
        ));
    }
    match &query.observation_assumptions[0] {
        ObservationAssumption::IndependentGiven(vars) => Ok(vars),
        // Preserve the previously accepted empty outcome-independence spelling.
        ObservationAssumption::OutcomeIndependentGiven(vars) if vars.is_empty() => Ok(vars),
        _ => Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("required_option_missing"),
            "conditional censoring requires IndependentGiven(Z)",
        )),
    }
}

fn gather_anchor_column(
    data: &TimeSeriesData,
    id: VariableId,
    anchors: &[usize],
    shift: usize,
) -> Result<Vec<f64>, EstimationError> {
    let full = data.float64_cow(id)?;
    Ok(anchors.iter().map(|&anchor| full[anchor - shift]).collect())
}

fn gather_anchor_columns(
    data: &TimeSeriesData,
    ids: &[VariableId],
    anchors: &[usize],
    shift: usize,
) -> Result<Vec<f64>, EstimationError> {
    let mut values = Vec::with_capacity(anchors.len() * ids.len());
    for &id in ids {
        let full = data.float64_cow(id)?;
        for &anchor in anchors {
            let value = full[anchor - shift];
            if !value.is_finite() {
                return Err(EstimationError::unsupported(
                    "observation-model covariates must be completely observed and finite",
                ));
            }
            values.push(value);
        }
    }
    Ok(values)
}

fn read_complete_columns(
    data: &TabularData,
    variables: &[VariableId],
) -> Result<Vec<f64>, EstimationError> {
    let mut values = Vec::with_capacity(data.row_count() * variables.len());
    for &variable in variables {
        let column = data.float64_values(variable)?;
        if column.iter().any(|value| !value.is_finite())
            || (0..data.row_count())
                .any(|row| !data.column(variable).is_ok_and(|c| c.validity().is_valid(row)))
        {
            return Err(EstimationError::unsupported(
                "observation-model covariates must be completely observed and finite",
            ));
        }
        values.extend(column);
    }
    Ok(values)
}

/// Column-major covariates for a subset of rows, preserving column order.
fn subset_colmajor(covariates: &[f64], n: usize, ncols: usize, rows: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; rows.len() * ncols];
    for col in 0..ncols {
        for (position, &row) in rows.iter().enumerate() {
            out[col * rows.len() + position] = covariates[col * n + row];
        }
    }
    out
}

/// One row's covariate values, excluding the intercept.
fn covariate_row(covariates: &[f64], n: usize, ncols: usize, row: usize) -> Vec<f64> {
    (0..ncols).map(|col| covariates[col * n + row]).collect()
}

/// Linear prediction from an intercept-leading coefficient vector.
fn predict_linear(coefficients: &[f64], features: &[f64]) -> f64 {
    coefficients[0]
        + coefficients[1..].iter().zip(features).map(|(beta, value)| beta * value).sum::<f64>()
}

/// Selected-outcome regression coefficients, intercept first.
///
/// Returns coefficients rather than fitted values so the caller decides which rows the model
/// is evaluated on; returning in-sample predictions would make out-of-fold use impossible.
#[allow(
    clippy::float_cmp,
    reason = "the flag column is a 0/1 coding written by the data layer, so exact comparison against those two values is the intended test"
)]
fn fit_selected_outcome_regression(
    observed: &[f64],
    indicator: &[f64],
    covariates: &[f64],
    ncols: usize,
) -> Result<Vec<f64>, EstimationError> {
    let n = observed.len();
    let rows: Vec<usize> = (0..n)
        .filter(|&i| TreatmentArm::exact(indicator[i]).is_some_and(TreatmentArm::is_treated))
        .collect();
    if rows.len() <= ncols + 1 {
        return Err(EstimationError::unsupported(
            "too few selected rows for augmented outcome regression",
        ));
    }
    let train_n = rows.len();
    let mut train_x = vec![1.0; train_n * (ncols + 1)];
    for col in 0..ncols {
        for (r, &source) in rows.iter().enumerate() {
            train_x[(col + 1) * train_n + r] = covariates[col * n + source];
        }
    }
    let train_y: Vec<f64> = rows.iter().map(|&i| observed[i]).collect();
    if train_y.iter().any(|v| !v.is_finite()) {
        return Err(EstimationError::unsupported("selected outcomes must be finite"));
    }
    let mut workspace = LeastSquaresWorkspace::default();
    let fit = fit_glm(
        GlmFamily::GaussianIdentity,
        GlmDesignRef { x_colmajor: &train_x, nrows: train_n, ncols: ncols + 1, y: &train_y },
        &FaerBackend,
        &mut workspace,
        &GlmOptions::default(),
    )?;
    fit.require_ok()?;
    Ok(fit.coefficients)
}

#[allow(
    clippy::float_cmp,
    reason = "the flag column is a 0/1 coding written by the data layer, so exact comparison against those two values is the intended test"
)]
fn gaussian_observations(
    data: &TabularData,
    spec: &ObservationSpec,
) -> Result<Vec<GaussianObservation>, EstimationError> {
    Ok(match spec {
        ObservationSpec::Complete => {
            return Err(EstimationError::unsupported(
                "complete Gaussian outcomes use the ordinary complete-data likelihood",
            ));
        }
        ObservationSpec::Selected { .. } => {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "selected outcomes use logistic IPW/AIPW, not the Gaussian observation likelihood",
            ));
        }
        ObservationSpec::RightCensored { observed, event, .. } => {
            let y = data.float64_values(*observed)?;
            let delta = data.float64_values(*event)?;
            binary_events(&delta)?;
            y.into_iter()
                .zip(delta)
                .map(|(value, d)| {
                    if d == 1.0 {
                        GaussianObservation::Exact(value)
                    } else {
                        GaussianObservation::RightCensored(value)
                    }
                })
                .collect()
        }
        ObservationSpec::LeftCensored { observed, event, .. } => {
            let y = data.float64_values(*observed)?;
            let delta = data.float64_values(*event)?;
            binary_events(&delta)?;
            y.into_iter()
                .zip(delta)
                .map(|(value, d)| {
                    if d == 1.0 {
                        GaussianObservation::Exact(value)
                    } else {
                        GaussianObservation::LeftCensored(value)
                    }
                })
                .collect()
        }
        ObservationSpec::IntervalCensored { lower, upper, .. } => {
            let lower = data.float64_values(*lower)?;
            let upper = data.float64_values(*upper)?;
            lower
                .into_iter()
                .zip(upper)
                .map(|(lower, upper)| GaussianObservation::IntervalCensored { lower, upper })
                .collect()
        }
        ObservationSpec::Truncated { observed, lower, upper, .. } => {
            let value = data.float64_values(*observed)?;
            let lower = lower.map(|id| data.float64_values(id)).transpose()?;
            let upper = upper.map(|id| data.float64_values(id)).transpose()?;
            (0..data.row_count())
                .map(|i| GaussianObservation::Truncated {
                    value: value[i],
                    lower: lower.as_ref().map_or(f64::NEG_INFINITY, |v| v[i]),
                    upper: upper.as_ref().map_or(f64::INFINITY, |v| v[i]),
                })
                .collect()
        }
    })
}

#[allow(
    clippy::float_cmp,
    reason = "the flag column is a 0/1 coding written by the data layer, so exact comparison against those two values is the intended test"
)]
fn binary_events(events: &[f64]) -> Result<(), EstimationError> {
    if events.iter().all(|&event| event == 0.0 || event == 1.0) {
        Ok(())
    } else {
        Err(EstimationError::unsupported("censoring event indicators must be binary"))
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::{
        ContinuousDomain, GridSpec, ObservationAssumption, ResponseFunctional, ResponseQuery,
    };
    use antecedent_stats::fit_observation_logistic;

    use super::*;

    fn response_query(outcome: VariableId, treatment: VariableId) -> ResponseQuery {
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(treatment, GridSpec::Values(Arc::from([-0.1, 0.1]))),
        })
    }

    /// Selection depends on `x`, so a complete-case mean is biased and only a correction
    /// that uses the observation model recovers `E[Y] = 2 + 3 E[x]`.
    fn selection_biased_sample(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let r: Vec<f64> =
            x.iter().enumerate().map(|(i, &x)| f64::from(x > 0.25 || i % 3 == 0)).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&r)
            .map(|(&x, &r)| if r == 1.0 { 2.0 + 3.0 * x } else { f64::NAN })
            .collect();
        (x, r, y)
    }

    fn selected_query() -> ResponseQuery {
        response_query(VariableId::from_raw(1), VariableId::from_raw(0)).with_observation(
            ObservationSpec::Selected {
                latent: VariableId::from_raw(1),
                observed: VariableId::from_raw(1),
                indicator: VariableId::from_raw(2),
            },
            [ObservationAssumption::OutcomeIndependentGiven(Arc::from([VariableId::from_raw(3)]))],
        )
    }

    fn selected_table(x: &[f64], y: &[f64], r: &[f64]) -> TabularData {
        TabularData::from_f64_columns([("a", x), ("y", y), ("r", r), ("x", x)]).unwrap()
    }

    /// The passed censoring check and its unevaluable mass as the result diagnostics carry them.
    fn assert_passed_censoring(adjusted: &ObservationAdjustedOutcome) {
        let records: Vec<RouteNativeDiagnostic> = adjusted
            .censoring_diagnostics()
            .iter()
            .filter_map(RouteNativeDiagnostic::from_diagnostic)
            .collect();
        let passed = records
            .iter()
            .find(|record| record.kind() == Some(RouteKind::Censoring))
            .expect("a censoring correction states the censoring check it passed");
        assert!(!passed.failed(), "{passed:?}");
        assert_eq!(passed.unevaluable_mass().get(), Some(adjusted.tail_mass.unwrap_or(0.0)));
        assert_eq!(
            records.iter().any(|record| record.is_model_restriction()),
            adjusted.tail_restriction.is_some(),
            "the restricted tail is a model restriction, and only then: {records:?}"
        );
    }

    /// Observed iff `x > 0` except a few flips at the boundary: the converged, unseparated
    /// logistic fit saturates far from the flips.
    fn saturated_selection_sample() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let x: Vec<f64> = (0..400).map(|i| -3.0 + 6.0 * (f64::from(i) + 0.5) / 400.0).collect();
        let flips = [190, 193, 196, 198, 201, 203, 206, 209];
        let r: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| f64::from((v > 0.0) != flips.contains(&i)))
            .collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&r)
            .map(|(&x, &r)| if r == 1.0 { 2.0 + 3.0 * x } else { f64::NAN })
            .collect();
        (x, r, y)
    }

    #[test]
    fn a_saturated_observation_probability_refuses_unless_a_floor_is_declared() {
        let (x, r, y) = saturated_selection_sample();
        let data = selected_table(&x, &y, &r);
        for correction in [SelectedOutcomeCorrection::Ipw, SelectedOutcomeCorrection::Aipw] {
            let undeclared = ObservationMechanismEstimator::new(ObservationEstimatorOptions {
                selected_correction: correction,
                ..ObservationEstimatorOptions::default()
            });
            let err =
                undeclared.adjusted_outcome_kernel(&data, &selected_query(), None).unwrap_err();
            assert_eq!(err.reason_code(), Some("positivity_violated"), "{correction:?}: {err}");

            let declared = ObservationMechanismEstimator::new(ObservationEstimatorOptions {
                selected_correction: correction,
                observation_probability_floor: Some(0.01),
                ..ObservationEstimatorOptions::default()
            });
            let adjusted =
                declared.adjusted_outcome_kernel(&data, &selected_query(), None).unwrap();
            for (&weight, &seen) in adjusted.weights.iter().zip(&r) {
                if seen == 1.0 {
                    assert!(weight.is_finite() && weight <= 1.0 / 0.01 + 1e-9, "{weight}");
                }
            }
        }
    }

    #[test]
    fn selected_aipw_nuisances_are_fit_without_the_row_they_are_applied_to() {
        // The property cross-fitting exists to provide. Row 0 falls in fold 0, so the
        // probability used for it must come from a model fit on the rows outside fold 0 —
        // not from the all-rows fit, which is what this path used to do.
        let n = 100;
        let (x, r, y) = selection_biased_sample(n);
        let data = selected_table(&x, &y, &r);
        let estimator = ObservationMechanismEstimator::default();
        let adjusted = estimator.adjusted_outcome_kernel(&data, &selected_query(), None).unwrap();
        assert_eq!(adjusted.method.as_ref(), "observation.selected.crossfit_logistic_aipw.v1");

        let folds = estimator.options.crossfit_folds;
        let train: Vec<usize> = (0..n).filter(|i| i % folds != 0).collect();
        let train_indicator: Vec<f64> = train.iter().map(|&i| r[i]).collect();
        let train_covariates: Vec<f64> = train.iter().map(|&i| x[i]).collect();
        let out_of_fold = fit_observation_logistic(
            &train_indicator,
            &train_covariates,
            1,
            estimator.options.observation_floor(),
        )
        .unwrap()
        .probability_at(&[x[0]])
        .unwrap();

        let in_sample = fit_observation_logistic(&r, &x, 1, estimator.options.observation_floor())
            .unwrap()
            .probabilities[0];

        assert_eq!(r[0], 1.0, "row 0 must be selected for its weight to be 1/p");
        let used = 1.0 / adjusted.weights[0];
        assert!(
            (used - out_of_fold).abs() < 1e-9,
            "row 0 used p={used}, expected the out-of-fold p={out_of_fold}"
        );
        assert!(
            (used - in_sample).abs() > 1e-12,
            "out-of-fold and in-sample probabilities coincide; the test cannot tell them apart"
        );
    }

    #[test]
    fn crossfit_selected_aipw_recovers_the_latent_mean_under_biased_selection() {
        let n = 150;
        let (x, r, y) = selection_biased_sample(n);
        let data = selected_table(&x, &y, &r);
        let adjusted = ObservationMechanismEstimator::default()
            .adjusted_outcome_kernel(&data, &selected_query(), None)
            .unwrap();

        let truth = x.iter().map(|&x| 2.0 + 3.0 * x).sum::<f64>() / n as f64;
        let corrected = adjusted.values.iter().sum::<f64>() / n as f64;
        let complete_case = {
            let selected: Vec<f64> =
                y.iter().zip(&r).filter(|&(_, &r)| r == 1.0).map(|(&y, _)| y).collect();
            selected.iter().sum::<f64>() / selected.len() as f64
        };
        assert!(
            (corrected - truth).abs() < 1e-6,
            "cross-fitted AIPW gave {corrected}, truth {truth}"
        );
        assert!(
            (complete_case - truth).abs() > 0.1,
            "the complete-case mean must be visibly biased or this proves nothing"
        );
    }

    #[test]
    fn a_fold_that_cannot_support_the_observation_model_is_refused() {
        // Every unobserved row sits in one fold, so the other folds train on selected rows
        // only and the logistic model has no contrast. Refusing is the point: silently
        // refitting in sample would return exactly the biased answer cross-fitting removes.
        let n = 60usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let r: Vec<f64> = (0..n).map(|i| f64::from(i % 5 != 0)).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&r)
            .map(|(&x, &r)| if r == 1.0 { 2.0 + 3.0 * x } else { f64::NAN })
            .collect();
        let data = selected_table(&x, &y, &r);
        let error = ObservationMechanismEstimator::default()
            .adjusted_outcome_kernel(&data, &selected_query(), None)
            .unwrap_err();
        assert!(error.to_string().contains("cross-fitting fold"), "got {error}");
    }

    #[test]
    fn selected_aipw_requires_and_uses_explicit_outcome_independence() {
        let x: Vec<f64> = (0..80).map(|i| f64::from(i) / 79.0).collect();
        let r: Vec<f64> = (0..80).map(|i| f64::from(i % 3 != 0)).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&r)
            .map(|(&x, &r)| if r == 1.0 { 2.0 + 3.0 * x } else { f64::NAN })
            .collect();
        let data = TabularData::from_f64_columns([
            ("a", x.as_slice()),
            ("y", y.as_slice()),
            ("r", r.as_slice()),
            ("x", x.as_slice()),
        ])
        .unwrap();
        let mut query = response_query(VariableId::from_raw(1), VariableId::from_raw(0));
        query = query.with_observation(
            ObservationSpec::Selected {
                latent: VariableId::from_raw(1),
                observed: VariableId::from_raw(1),
                indicator: VariableId::from_raw(2),
            },
            [ObservationAssumption::OutcomeIndependentGiven(Arc::from([VariableId::from_raw(3)]))],
        );
        let adjusted = ObservationMechanismEstimator::default()
            .adjusted_outcome_kernel(&data, &query, None)
            .unwrap();
        assert!(
            adjusted.values.iter().zip(&x).all(|(&got, &x)| (got - (2.0 + 3.0 * x)).abs() < 1e-8)
        );
    }

    #[test]
    fn selected_aipw_composes_into_point_curve_without_invalid_bands() {
        let a: Vec<f64> = (0..80).map(|i| f64::from(i) / 79.0).collect();
        let r: Vec<f64> = (0..80).map(|i| f64::from(i % 3 != 0)).collect();
        let y: Vec<f64> = a
            .iter()
            .zip(&r)
            .map(|(&a, &r)| if r == 1.0 { 2.0 + 3.0 * a } else { f64::NAN })
            .collect();
        let data = TabularData::from_f64_columns([
            ("a", a.as_slice()),
            ("y", y.as_slice()),
            ("r", r.as_slice()),
        ])
        .unwrap();
        let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.2, 0.8])),
            ),
        })
        .with_observation(
            ObservationSpec::Selected {
                latent: VariableId::from_raw(1),
                observed: VariableId::from_raw(1),
                indicator: VariableId::from_raw(2),
            },
            [ObservationAssumption::OutcomeIndependentGiven(Arc::from([VariableId::from_raw(0)]))],
        );
        let response = ObservationMechanismEstimator::default()
            .estimate_mean_curve_kernel(
                &ContinuousResponseEstimator::new(Arc::from([])),
                &data,
                &query,
                None,
                IdentificationStatus::NonparametricallyIdentified,
                AssumptionSet::new(),
            )
            .unwrap();
        assert_eq!(response.uncertainty, ResponseUncertainty::None);
        assert_eq!(response.provenance_id.as_ref(), "estimate.response.observation_adjusted");
        assert!(
            response.support.warnings.iter().any(|warning| warning.code.as_ref()
                == "response.observation_joint_uncertainty_unavailable")
        );
    }

    #[test]
    fn selected_curve_refuses_missing_treatment_in_observation_conditioning() {
        let values: Vec<f64> = (0..40).map(f64::from).collect();
        let selected = vec![1.0; values.len()];
        let data = TabularData::from_f64_columns([
            ("a", values.as_slice()),
            ("y", values.as_slice()),
            ("r", selected.as_slice()),
            ("x", values.as_slice()),
        ])
        .unwrap();
        let query = response_query(VariableId::from_raw(1), VariableId::from_raw(0))
            .with_observation(
                ObservationSpec::Selected {
                    latent: VariableId::from_raw(1),
                    observed: VariableId::from_raw(1),
                    indicator: VariableId::from_raw(2),
                },
                [ObservationAssumption::OutcomeIndependentGiven(Arc::from([
                    VariableId::from_raw(3),
                ]))],
            );
        let error = ObservationMechanismEstimator::default()
            .estimate_mean_curve_kernel(
                &ContinuousResponseEstimator::new(Arc::from([])),
                &data,
                &query,
                None,
                IdentificationStatus::NonparametricallyIdentified,
                AssumptionSet::new(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("include the treatment"));
    }

    /// One right-censored fixture and what the IPCW fit must say about its tail.
    struct RestrictionCase {
        name: &'static str,
        observed: Vec<f64>,
        censoring: Vec<f64>,
        event: Vec<f64>,
        covariates: Vec<f64>,
        n_cov: usize,
        /// The tail restriction the fit must report.
        tail: Option<f64>,
        /// The method identifier the fit must carry, when the case pins it.
        method: Option<&'static str>,
        /// The restricted mean the fit returns, the tolerance, and the unrestricted truth it
        /// must not be mistaken for.
        restricted_mean: Option<(f64, f64, f64)>,
        /// How many censoring diagnostics the fit reports, when the case pins it.
        diagnostics: Option<usize>,
    }

    #[test]
    fn ipcw_flags_a_restricted_mean_only_when_the_censoring_survival_reaches_the_floor() {
        // Marginal case: four units with latent outcomes 0.5, 1.5, 2.5, 3.5, independently
        // known because this is a closed-form fixture, not a fitted model: true E[Y] = 2.0.
        // Administrative censoring at tau=3 means the last unit is recorded as censored at 3.0
        // (event=0) instead of at its true, larger latent value. Every unit still at risk at
        // tau=3 was censored there: the censoring survival is driven straight to zero, so no
        // event beyond tau=3 is ever observable and the fit must say so. What it returns is
        // the restricted mean E[Y * 1{Y<3}]: censored rows contribute zero, uncensored rows
        // their exact latent value with unit weight.
        //
        // Cox case: Y ~ Exp(1) on a deterministic quantile grid, administratively censored at
        // C = 1, with a covariate that does not drive censoring. E[Y] = 1 is not identified
        // past C; the covariate-adjusted correction must say so like the marginal one.
        //
        // Floor case: two censoring jumps, each leaving units at risk afterwards, so the
        // censoring survival never reaches the floor and nothing indicates an unidentified tail.
        let n = 60usize;
        let latent: Vec<f64> = (0..n).map(|i| -(1.0 - (i as f64 + 0.5) / n as f64).ln()).collect();
        let restricted_grid: f64 = latent.iter().filter(|&&y| y < 1.0).sum::<f64>() / n as f64;
        let cases = vec![
            RestrictionCase {
                name: "marginal administrative censoring",
                observed: vec![0.5, 1.5, 2.5, 3.0],
                censoring: vec![0.5, 1.5, 2.5, 3.0],
                event: vec![1.0, 1.0, 1.0, 0.0],
                covariates: vec![],
                n_cov: 0,
                tail: Some(3.0),
                method: None,
                restricted_mean: Some((
                    (0.5 + 1.5 + 2.5) / 4.0,
                    1e-12,
                    (0.5 + 1.5 + 2.5 + 3.5) / 4.0,
                )),
                diagnostics: None,
            },
            RestrictionCase {
                name: "Cox administrative censoring",
                observed: latent.iter().map(|&y| y.min(1.0)).collect(),
                censoring: vec![1.0; n],
                event: latent.iter().map(|&y| if y < 1.0 { 1.0 } else { 0.0 }).collect(),
                covariates: (0..n).map(|i| ((i * 7) % 11) as f64 / 11.0).collect(),
                n_cov: 1,
                tail: Some(1.0),
                method: Some("observation.right_censored.cox_ipcw.v1"),
                restricted_mean: Some((restricted_grid, 1e-9, 1.0)),
                diagnostics: None,
            },
            RestrictionCase {
                name: "censoring survival within the floor",
                observed: vec![1.0, 2.0, 3.0, 4.0],
                censoring: vec![1.0, 2.0, 3.0, 4.0],
                event: vec![0.0, 1.0, 0.0, 1.0],
                covariates: vec![],
                n_cov: 0,
                tail: None,
                method: None,
                restricted_mean: None,
                diagnostics: Some(1),
            },
        ];
        for case in cases {
            let adjusted = ObservationMechanismEstimator::default()
                .censored_from_columns(
                    &CensoringValues {
                        observed: &case.observed,
                        censoring: &case.censoring,
                        event: &case.event,
                        covariates: &case.covariates,
                        n_cov: case.n_cov,
                        delayed_entry: None,
                    },
                    false,
                )
                .unwrap();
            assert_eq!(adjusted.tail_restriction, case.tail, "{}", case.name);
            assert_passed_censoring(&adjusted);
            if let Some(method) = case.method {
                assert_eq!(adjusted.method.as_ref(), method, "{}", case.name);
            }
            if let Some((expected, tolerance, unrestricted)) = case.restricted_mean {
                let mean = adjusted.values.iter().sum::<f64>() / case.observed.len() as f64;
                assert!((mean - expected).abs() < tolerance, "{}: {mean} vs {expected}", case.name);
                // The restricted mean is not a stand-in for the unrestricted mean: they differ
                // by more than 0.5, so silently reporting one as the other would be a
                // materially wrong answer, not rounding noise.
                assert!((mean - unrestricted).abs() > 0.5, "{}", case.name);
            }
            if let Some(count) = case.diagnostics {
                assert_eq!(adjusted.censoring_diagnostics().len(), count, "{}", case.name);
            }
        }
    }
    #[test]
    fn conditional_cox_separation_fails_closed() {
        let values = [1.0, 2.0, 3.0, 4.0];
        let event = [0.0, 1.0, 1.0, 1.0];
        let data = TabularData::from_f64_columns([
            ("a", values.as_slice()),
            ("y", values.as_slice()),
            ("c", values.as_slice()),
            ("d", event.as_slice()),
        ])
        .unwrap();
        let query = response_query(VariableId::from_raw(1), VariableId::from_raw(0))
            .with_observation(
                ObservationSpec::RightCensored {
                    latent: VariableId::from_raw(1),
                    observed: VariableId::from_raw(1),
                    censoring: VariableId::from_raw(2),
                    event: VariableId::from_raw(3),
                },
                [ObservationAssumption::IndependentGiven(Arc::from([VariableId::from_raw(0)]))],
            );
        let error = ObservationMechanismEstimator::default()
            .adjusted_outcome_kernel(&data, &query, None)
            .unwrap_err();
        assert!(error.to_string().contains("Cox"), "{error}");
    }

    #[test]
    fn gaussian_interval_likelihood_is_explicitly_opt_in() {
        let lower = [-1.0, 0.0];
        let upper = [0.0, 1.0];
        let treatment = [0.0, 1.0];
        let data = TabularData::from_f64_columns([
            ("a", treatment.as_slice()),
            ("lo", lower.as_slice()),
            ("hi", upper.as_slice()),
        ])
        .unwrap();
        let base = response_query(VariableId::from_raw(1), VariableId::from_raw(0));
        let spec = ObservationSpec::IntervalCensored {
            latent: VariableId::from_raw(1),
            lower: VariableId::from_raw(1),
            upper: VariableId::from_raw(2),
        };
        let without = base.clone().with_observation(spec.clone(), Arc::from([]));
        assert!(
            ObservationMechanismEstimator::default()
                .gaussian_log_likelihood(&data, &without, &[0.0, 0.0], 1.0)
                .is_err()
        );
        let with = base.with_observation(
            spec,
            [ObservationAssumption::Structural(Arc::from("gaussian_observation_likelihood"))],
        );
        assert!(
            ObservationMechanismEstimator::default()
                .gaussian_log_likelihood(&data, &with, &[0.0, 0.0], 1.0)
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn no_selection_and_no_censoring_collapse_to_observed_values() {
        let values = [1.0, 2.0, 3.0, 4.0];
        let selected = [1.0; 4];
        let far_censor = [10.0; 4];
        let data = TabularData::from_f64_columns([
            ("a", values.as_slice()),
            ("y", values.as_slice()),
            ("r", selected.as_slice()),
            ("c", far_censor.as_slice()),
        ])
        .unwrap();
        let selected_query = response_query(VariableId::from_raw(1), VariableId::from_raw(0))
            .with_observation(
                ObservationSpec::Selected {
                    latent: VariableId::from_raw(1),
                    observed: VariableId::from_raw(1),
                    indicator: VariableId::from_raw(2),
                },
                [ObservationAssumption::OutcomeIndependentGiven(Arc::from([]))],
            );
        let right_query = response_query(VariableId::from_raw(1), VariableId::from_raw(0))
            .with_observation(
                ObservationSpec::RightCensored {
                    latent: VariableId::from_raw(1),
                    observed: VariableId::from_raw(1),
                    censoring: VariableId::from_raw(3),
                    event: VariableId::from_raw(2),
                },
                [ObservationAssumption::IndependentGiven(Arc::from([]))],
            );
        let estimator = ObservationMechanismEstimator::default();
        let selected_adjusted =
            estimator.adjusted_outcome_kernel(&data, &selected_query, None).unwrap();
        let right_adjusted = estimator.adjusted_outcome_kernel(&data, &right_query, None).unwrap();
        assert_eq!(selected_adjusted.values.as_ref(), values);
        assert_eq!(right_adjusted.values.as_ref(), values);
        assert_eq!(selected_adjusted.weights, vec![1.0; 4]);
        assert_eq!(right_adjusted.weights, vec![1.0; 4]);
        assert_eq!(selected_adjusted.method.as_ref(), "observation.selected.complete_collapse.v1");
        let n = 40;
        let large: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let ones = vec![1.0; n];
        let large_data = TabularData::from_f64_columns([
            ("a", large.as_slice()),
            ("y", large.as_slice()),
            ("r", ones.as_slice()),
        ])
        .unwrap();
        let collapse_query = ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.2, 0.8])),
            ),
        })
        .with_observation(
            ObservationSpec::Selected {
                latent: VariableId::from_raw(1),
                observed: VariableId::from_raw(1),
                indicator: VariableId::from_raw(2),
            },
            [ObservationAssumption::OutcomeIndependentGiven(Arc::from([VariableId::from_raw(0)]))],
        );
        let collapsed = ObservationMechanismEstimator::default()
            .estimate_mean_curve_kernel(
                &ContinuousResponseEstimator::new(Arc::from([])),
                &large_data,
                &collapse_query,
                None,
                IdentificationStatus::NonparametricallyIdentified,
                AssumptionSet::new(),
            )
            .unwrap();
        assert!(collapsed.support.warnings.iter().any(|warning| {
            warning.code.as_ref() == "response.observation_selected_complete_collapse"
        }));
    }

    #[test]
    fn selected_aipw_pseudo_values_match_observation_primitives_fixture() {
        let pin: serde_json::Value = serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/response/observation_primitives/expected.json"
        ))
        .unwrap();
        let sel = &pin["selected_outcome"];
        let nums = |key: &str| -> Vec<f64> {
            sel[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect()
        };
        let mu = nums("outcome_regression");
        let got = selected_outcome_pseudo_values(
            &nums("observed"),
            &nums("indicator"),
            &nums("probabilities"),
            Some(mu.as_slice()),
        )
        .unwrap();
        let expected = nums("expected_aipw_pseudo_values");
        let atol = pin["tolerance"]["atol"].as_f64().unwrap_or(1e-12);
        assert!(
            got.iter().zip(&expected).all(|(a, b)| (a - b).abs() <= atol),
            "ObservationMechanismEstimator primitives must consume observation_primitives, got {got:?} expected {expected:?}"
        );
    }

    /// Two-lag selected series: `Y_s = 1 + 2 T_{s-1} + 1.5 T_{s-2}` (no noise), selection
    /// on `T_{s-1}` only; unselected outcomes are recorded as 0.
    fn two_lag_selected_series(n: usize) -> TimeSeriesData {
        let t: Vec<f64> = (0..n).map(|i| ((i * 37 + 11) % 101) as f64 / 50.0 - 1.0).collect();
        let lag = |s: usize, l: usize| s.checked_sub(l).map_or(0.0, |i| t[i]);
        let r: Vec<f64> = (0..n).map(|s| f64::from(lag(s, 1) > -0.4 || (s * 13) % 7 < 3)).collect();
        let y: Vec<f64> = (0..n)
            .map(|s| if r[s] == 1.0 { 1.0 + 2.0 * lag(s, 1) + 1.5 * lag(s, 2) } else { 0.0 })
            .collect();
        TimeSeriesData::from_f64_columns(
            [("t", t.as_slice()), ("y", y.as_slice()), ("r", r.as_slice())],
            1,
        )
        .unwrap()
    }

    fn temporal_selected_query(horizons: Vec<u32>) -> ResponseQuery {
        response_query(VariableId::from_raw(1), VariableId::from_raw(0))
            .with_temporal(
                antecedent_core::TemporalResponseSpec::new(
                    horizons,
                    antecedent_core::TemporalPolicy::pulse(-1),
                    None,
                )
                .unwrap(),
            )
            .with_observation(
                ObservationSpec::Selected {
                    latent: VariableId::from_raw(1),
                    observed: VariableId::from_raw(1),
                    indicator: VariableId::from_raw(2),
                },
                [ObservationAssumption::OutcomeIndependentGiven(Arc::from([
                    VariableId::from_raw(0),
                ]))],
            )
    }

    #[test]
    fn selected_aipw_outcome_model_conditions_on_the_downstream_design_columns() {
        let data = two_lag_selected_series(240);
        let t = data.float64_values(VariableId::from_raw(0)).unwrap();
        let r = data.float64_values(VariableId::from_raw(2)).unwrap();
        let query = temporal_selected_query(vec![1]);
        let estimator = ObservationMechanismEstimator::default();
        let key = |offset| TemporalNodeKey { variable: VariableId::from_raw(0), offset };
        // An unselected row's pseudo-outcome is the outcome-model prediction. With T@-2 in
        // the outcome model it is the noiseless latent outcome; with the declared T@-1 alone
        // it cannot track T@-2.
        let (adjusted_series, with_design) = estimator
            .adjust_temporal_series_kernel(&data, &query, &[], &[key(-1), key(-2)])
            .unwrap();
        let (_, outcome) = query.functional.primary_pair().unwrap();
        assert_eq!(
            adjusted_series.float64_slice(outcome).unwrap().as_ptr(),
            with_design.values.as_ptr(),
        );
        let (_, declared_only) =
            estimator.adjust_temporal_series_kernel(&data, &query, &[], &[key(-1)]).unwrap();
        let mut worst_design = 0.0_f64;
        let mut worst_declared = 0.0_f64;
        for s in 2..t.len() {
            if r[s] == 0.0 {
                let latent = 1.0 + 2.0 * t[s - 1] + 1.5 * t[s - 2];
                worst_design = worst_design.max((with_design.values[s] - latent).abs());
                worst_declared = worst_declared.max((declared_only.values[s] - latent).abs());
            }
        }
        assert!(worst_design < 1e-8, "design-column outcome model misses: {worst_design}");
        assert!(worst_declared > 0.5, "declared-set outcome model cannot track T@-2");
        // Row 1 has no T@-2: it keeps the declared-set outcome model, never a NaN.
        assert!(with_design.values[1].is_finite());
        // The observation row now reaches two rows back; anchors must respect that.
        assert_eq!(estimator.observation_row_lag(&query, &[key(-1), key(-2)]).unwrap(), 2);
        assert_eq!(estimator.observation_row_lag(&query, &[key(-1)]).unwrap(), 1);
        let anchors: Vec<usize> = (1..t.len()).collect();
        assert!(
            estimator
                .adjust_temporal_anchors_kernel(&data, &query, &[], &[key(-1), key(-2)], &anchors)
                .is_err()
        );
        let anchors: Vec<usize> = (2..t.len()).collect();
        let replicate = estimator
            .adjust_temporal_anchors_kernel(&data, &query, &[], &[key(-1), key(-2)], &anchors)
            .unwrap();
        assert!(
            replicate.iter().zip(&with_design.values[2..]).all(|(a, b)| (a - b).abs() < 1e-8),
            "on noiseless rows the exact outcome model makes the replicate fold-invariant"
        );
    }

    /// Noisy one-lag selected series: `Y_s = 1 + 2 T_{s-1} + ε_s`, selection on `T_{s-1}`.
    fn noisy_selected_series(n: usize) -> TimeSeriesData {
        let t: Vec<f64> = (0..n).map(|i| ((i * 37 + 11) % 101) as f64 / 50.0 - 1.0).collect();
        let lag = |s: usize| s.checked_sub(1).map_or(0.0, |i| t[i]);
        let r: Vec<f64> = (0..n).map(|s| f64::from(lag(s) > -0.4 || (s * 13) % 7 < 3)).collect();
        let y: Vec<f64> = (0..n)
            .map(|s| {
                let noise = ((s * 53 + 7) % 97) as f64 / 48.0 - 1.0;
                if r[s] == 1.0 { 1.0 + 2.0 * lag(s) + noise } else { 0.0 }
            })
            .collect();
        TimeSeriesData::from_f64_columns(
            [("t", t.as_slice()), ("y", y.as_slice()), ("r", r.as_slice())],
            1,
        )
        .unwrap()
    }

    #[test]
    fn replicate_folds_follow_source_positions_so_duplicated_tuples_share_a_fold() {
        let n = 200;
        let data = noisy_selected_series(n);
        let query = temporal_selected_query(vec![1]);
        let estimator = ObservationMechanismEstimator::default();
        let (_, series) = estimator.adjust_temporal_series_kernel(&data, &query, &[], &[]).unwrap();
        // Every distinct anchor once, in order: the replicate uses the same time-block
        // folds as the full-series fit and reproduces it exactly.
        let anchors: Vec<usize> = (1..n).collect();
        let replicate =
            estimator.adjust_temporal_anchors_kernel(&data, &query, &[], &[], &anchors).unwrap();
        assert!(replicate.iter().zip(&series.values[1..]).all(|(a, b)| (a - b).abs() < 1e-10));
        // A block bootstrap that draws every tuple twice, adjacently: copies share a fold,
        // so both receive the same out-of-fold nuisances (a copy in the training fold
        // would make the two pseudo-values differ).
        let doubled: Vec<usize> = (1..n).flat_map(|anchor| [anchor, anchor]).collect();
        let replicate =
            estimator.adjust_temporal_anchors_kernel(&data, &query, &[], &[], &doubled).unwrap();
        for pair in replicate.chunks(2) {
            assert!((pair[0] - pair[1]).abs() < 1e-12, "duplicated tuple split across folds");
        }
        let folds = estimator.options.crossfit_folds;
        let positions: Vec<usize> = doubled.iter().map(|&anchor| anchor - 1).collect();
        let layout = FoldLayout::TimeBlocks { positions: &positions, span: n - 1 };
        let fold_of: Vec<usize> =
            (0..doubled.len()).map(|row| layout.fold_of(row, folds)).collect();
        assert!(fold_of.windows(2).all(|w| w[0] <= w[1]), "time-block folds are contiguous");
        assert_eq!(fold_of.last().copied(), Some(folds - 1));
    }

    #[test]
    fn sequence_regressors_flag_every_lag_at_which_the_outcome_feeds_its_ancestry() {
        // T@-1 → Y@0, Y@-2 → T@0 (lagged outcome into an ancestral mechanism), and
        // Y@-1 → Z@0 with Z a pure descendant (not in the outcome's design).
        let (t, y, z) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(3));
        let mut graph = antecedent_graph::TemporalDag::empty();
        let lagged = |graph: &mut antecedent_graph::TemporalDag, v, lag| {
            antecedent_graph::ensure_lagged(graph, v, antecedent_core::Lag::from_raw(lag)).unwrap()
        };
        let (t1, t0, y0, y1, y2, z0) = (
            lagged(&mut graph, t, 1),
            lagged(&mut graph, t, 0),
            lagged(&mut graph, y, 0),
            lagged(&mut graph, y, 1),
            lagged(&mut graph, y, 2),
            lagged(&mut graph, z, 0),
        );
        graph.insert_directed(t1, y0).unwrap();
        graph.insert_directed(y2, t0).unwrap();
        graph.insert_directed(y1, z0).unwrap();
        let keys = temporal_sequence_outcome_regressors(&graph, y);
        let key = |variable, offset| TemporalNodeKey { variable, offset };
        assert_eq!(keys, vec![key(t, -1), key(y, -2)]);
        let err = require_unlagged_outcome_regressor(y, &keys).unwrap_err();
        assert!(err.to_string().contains(LAGGED_OUTCOME_REGRESSOR_REFUSAL), "{err}");
        assert!(require_unlagged_outcome_regressor(y, &[key(t, -1), key(y, 0)]).is_ok());
    }

    #[test]
    fn sequence_parents_are_the_outcome_regressors_and_plain_ipw_keeps_the_declared_row_lag() {
        let mut graph = antecedent_graph::TemporalDag::empty();
        let y0 = antecedent_graph::ensure_lagged(
            &mut graph,
            VariableId::from_raw(1),
            antecedent_core::Lag::CONTEMPORANEOUS,
        )
        .unwrap();
        for lag in [1, 2] {
            let t = antecedent_graph::ensure_lagged(
                &mut graph,
                VariableId::from_raw(0),
                antecedent_core::Lag::from_raw(lag),
            )
            .unwrap();
            graph.insert_directed(t, y0).unwrap();
        }
        let key = |offset| TemporalNodeKey { variable: VariableId::from_raw(0), offset };
        assert_eq!(
            temporal_sequence_outcome_regressors(&graph, VariableId::from_raw(1)),
            vec![key(-2), key(-1)]
        );
        // Plain IPW and censoring never take extra outcome-model columns.
        let ipw = ObservationMechanismEstimator::new(ObservationEstimatorOptions {
            selected_correction: SelectedOutcomeCorrection::Ipw,
            ..ObservationEstimatorOptions::default()
        });
        let query = temporal_selected_query(vec![1]);
        assert_eq!(ipw.observation_row_lag(&query, &[key(-1), key(-2)]).unwrap(), 1);
    }
}
