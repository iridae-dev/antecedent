//! Design-based prepare routes (panel, dose, survival, policy).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::Study;
use antecedent::data::TableView;
use antecedent::query::CausalQuery;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use super::{PrepareRequest, PyPreparedAnalysis};
use crate::py_err;

#[pymethods]
impl PyPreparedAnalysis {
    /// Freeze a two-period panel or repeated-cross-section DiD with cluster uncertainty.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, treated, post, subjects, clusters, *, repeated_cross_section=false, accepted=false, seed=1, threads=None, options=None))]
    fn prepare_panel_did(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        treated: Vec<bool>,
        post: Vec<bool>,
        subjects: Vec<String>,
        clusters: Vec<String>,
        repeated_cross_section: bool,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("panel difference-in-differences")?;
            let data = req.load_weighted_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let subject_arc: Vec<Arc<str>> =
                    subjects.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let cluster_arc: Vec<Arc<str>> =
                    clusters.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let query = if repeated_cross_section {
                    antecedent::query::PanelDidQuery::repeated_cross_section(
                        outcome_id,
                        treated,
                        post,
                        subject_arc,
                        cluster_arc,
                    )
                } else {
                    antecedent::query::PanelDidQuery::new(
                        outcome_id,
                        treated,
                        post,
                        subject_arc,
                        cluster_arc,
                    )
                };
                query.validate().map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PanelDid(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a one-row-per-subject augmented panel ATT with supplied nuisance columns.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome_pre, outcome_post, propensity,
        untreated_change_prediction, treated, subjects, clusters, predictions_cross_fitted,
        *, resampling=None, replicates=None, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_augmented_panel_did(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome_pre: String,
        outcome_post: String,
        propensity: String,
        untreated_change_prediction: String,
        treated: Vec<bool>,
        subjects: Vec<String>,
        clusters: Vec<String>,
        predictions_cross_fitted: bool,
        resampling: Option<String>,
        replicates: Option<u32>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let resampling = did_resampling_scheme(resampling.as_deref())?;
            require_resampling_for_replicates(&resampling, replicates)?;
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("augmented panel difference-in-differences")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let variable = |name: &str| crate::graph_build::schema_var_id(data.schema(), name);
                let query = antecedent::query::PanelDidQuery::augmented_panel(
                    variable(&outcome_post)?,
                    variable(&outcome_pre)?,
                    variable(&propensity)?,
                    variable(&untreated_change_prediction)?,
                    treated,
                    subjects.iter().map(|s| Arc::<str>::from(s.as_str())).collect::<Vec<_>>(),
                    clusters.iter().map(|s| Arc::<str>::from(s.as_str())).collect::<Vec<_>>(),
                    predictions_cross_fitted,
                );
                let query = match resampling {
                    Some(scheme) => query.with_resampling(scheme, replicates.unwrap_or(999)),
                    None => query,
                };
                query.validate().map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PanelDid(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze one cohort-period comparison in a balanced staggered adoption panel.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, subjects, clusters, periods, cohorts,
        target_cohort, target_period, *, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_staggered_group_time(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        subjects: Vec<String>,
        clusters: Vec<String>,
        periods: Vec<i64>,
        cohorts: Vec<i64>,
        target_cohort: i64,
        target_period: i64,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("staggered difference-in-differences")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let subject_arc: Vec<Arc<str>> =
                    subjects.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let cluster_arc: Vec<Arc<str>> =
                    clusters.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let query = antecedent::query::PanelDidQuery::staggered_group_time(
                    outcome_id,
                    subject_arc,
                    cluster_arc,
                    periods,
                    cohorts,
                    target_cohort,
                    target_period,
                );
                query.validate().map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PanelDid(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze all cohort-specific event-time comparisons in one retained Study.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, subjects, clusters, periods, cohorts,
        *, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_staggered_event_study(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        subjects: Vec<String>,
        clusters: Vec<String>,
        periods: Vec<i64>,
        cohorts: Vec<i64>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("staggered event study")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let subject_arc: Vec<Arc<str>> =
                    subjects.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let cluster_arc: Vec<Arc<str>> =
                    clusters.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let query = antecedent::query::PanelDidQuery::staggered_event_study(
                    outcome_id,
                    subject_arc,
                    cluster_arc,
                    periods,
                    cohorts,
                );
                query
                    .validate()
                    .map_err(|error| py_err(antecedent::CausalError::rejected(error)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PanelDid(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a heterogeneity-robust staggered rollout (no already-treated controls).
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, subjects, clusters, periods, cohorts,
        *, estimator="callaway_santanna", comparison="never_treated", nuisance="doubly_robust",
        base_period="varying", aggregation="simple", anticipation=0, covariates=Vec::new(),
        resampling=None, replicates=None, observation="ignorable_given_cohort",
        attrition_shift_bound=None, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_rollout_did(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        subjects: Vec<String>,
        clusters: Vec<String>,
        periods: Vec<i64>,
        cohorts: Vec<i64>,
        estimator: &str,
        comparison: &str,
        nuisance: &str,
        base_period: &str,
        aggregation: &str,
        anticipation: u32,
        covariates: Vec<String>,
        resampling: Option<String>,
        replicates: Option<u32>,
        observation: &str,
        attrition_shift_bound: Option<f64>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let observation = observation_process(observation, attrition_shift_bound)?;
            let estimator = rollout_estimator(estimator)?;
            let comparison = did_comparison_group(comparison)?;
            let nuisance = did_nuisance_method(nuisance)?;
            let base_period = did_base_period(base_period)?;
            let aggregation = did_aggregation(aggregation)?;
            let resampling = did_resampling_scheme(resampling.as_deref())?;
            require_resampling_for_replicates(&resampling, replicates)?;
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("heterogeneity-robust staggered difference-in-differences")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let covariate_ids = covariates
                    .iter()
                    .map(|name| crate::graph_build::schema_var_id(data.schema(), name))
                    .collect::<Result<Vec<_>, _>>()?;
                let subject_arc: Vec<Arc<str>> =
                    subjects.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let cluster_arc: Vec<Arc<str>> =
                    clusters.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let robust = antecedent::query::HeterogeneityRobustDid {
                    estimator,
                    comparison,
                    nuisance,
                    base_period,
                    aggregation,
                    anticipation,
                    covariates: Arc::from(covariate_ids),
                    observation,
                };
                let query = antecedent::query::PanelDidQuery::heterogeneity_robust(
                    outcome_id,
                    subject_arc,
                    cluster_arc,
                    periods,
                    cohorts,
                    robust,
                );
                let query = match resampling {
                    Some(scheme) => query.with_resampling(scheme, replicates.unwrap_or(999)),
                    None => query,
                };
                query
                    .validate()
                    .map_err(|error| py_err(antecedent::CausalError::rejected(error)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PanelDid(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a two-period panel DiD with parallel trends conditional on baseline covariates.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, treated, post, subjects, clusters, covariates,
        *, nuisance="doubly_robust", resampling=None, replicates=None,
        accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_covariate_adjusted_did(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        treated: Vec<bool>,
        post: Vec<bool>,
        subjects: Vec<String>,
        clusters: Vec<String>,
        covariates: Vec<String>,
        nuisance: &str,
        resampling: Option<String>,
        replicates: Option<u32>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let nuisance = did_nuisance_method(nuisance)?;
            let resampling = did_resampling_scheme(resampling.as_deref())?;
            require_resampling_for_replicates(&resampling, replicates)?;
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("covariate-adjusted difference-in-differences")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let covariate_ids = covariates
                    .iter()
                    .map(|name| crate::graph_build::schema_var_id(data.schema(), name))
                    .collect::<Result<Vec<_>, _>>()?;
                let subject_arc: Vec<Arc<str>> =
                    subjects.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let cluster_arc: Vec<Arc<str>> =
                    clusters.iter().map(|s| Arc::<str>::from(s.as_str())).collect();
                let query = antecedent::query::PanelDidQuery::covariate_adjusted_two_period(
                    outcome_id,
                    treated,
                    post,
                    subject_arc,
                    cluster_arc,
                    covariate_ids,
                    nuisance,
                );
                let query = match resampling {
                    Some(scheme) => query.with_resampling(scheme, replicates.unwrap_or(999)),
                    None => query,
                };
                query
                    .validate()
                    .map_err(|error| py_err(antecedent::CausalError::rejected(error)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PanelDid(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze one treated unit and its balanced donor pool for native synthetic control.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, units, periods, treated_unit,
        intervention_period, *, difference_in_differences=false, uniform_unit_randomization=false, sharp_null_effect=None, augmentation_ridge=None,
        conformal=false, adoptions=None, placebo_replicates=0, observed_window_support=false,
        accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_synthetic_control(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        units: Vec<String>,
        periods: Vec<i64>,
        treated_unit: String,
        intervention_period: i64,
        difference_in_differences: bool,
        uniform_unit_randomization: bool,
        sharp_null_effect: Option<f64>,
        augmentation_ridge: Option<f64>,
        conformal: bool,
        adoptions: Option<Vec<(String, i64)>>,
        placebo_replicates: u32,
        observed_window_support: bool,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            if adoptions.is_none() && placebo_replicates != 0 {
                return Err(crate::value_err("placebo_replicates requires staggered adoptions"));
            }
            if conformal && adoptions.is_some() {
                return Err(crate::value_err(
                    "conformal intervals cover one treated unit; staggered adoptions use \
                 placebo-variance intervals, so declare one or the other",
                ));
            }
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("synthetic control")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let unit_arc: Vec<Arc<str>> =
                    units.iter().map(|unit| Arc::<str>::from(unit.as_str())).collect();
                let query = antecedent::query::SyntheticControlQuery::new(
                    outcome_id,
                    unit_arc,
                    periods,
                    Arc::<str>::from(treated_unit),
                    intervention_period,
                );
                let query = if difference_in_differences {
                    query.difference_in_differences()
                } else {
                    query
                };
                let query = if uniform_unit_randomization {
                    query.with_uniform_unit_randomization()
                } else {
                    query
                };
                let query = if let Some(effect) = sharp_null_effect {
                    query.with_sharp_null_effect(effect)
                } else {
                    query
                };
                let query = if let Some(ridge) = augmentation_ridge {
                    query.with_augmentation(ridge)
                } else {
                    query
                };
                let query = if observed_window_support {
                    query.with_observed_window_support()
                } else {
                    query
                };
                let query = if conformal { query.with_conformal_intervals() } else { query };
                let query = if let Some(adoptions) = adoptions {
                    let adoptions: Vec<(Arc<str>, i64)> = adoptions
                        .into_iter()
                        .map(|(unit, period)| (Arc::<str>::from(unit), period))
                        .collect();
                    query.with_staggered_adoptions(adoptions, placebo_replicates)
                } else {
                    query
                };
                query
                    .validate()
                    .map_err(|error| py_err(antecedent::CausalError::rejected(error)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::SyntheticControl(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a baseline-group continuous-dose response grid.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, dose, dose_density, baseline_groups,
        target_doses, bandwidth, density_provenance, *, min_local_support=3,
        policy_doses=None, reference_doses=None,
        accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_continuous_dose_response(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        dose: String,
        dose_density: String,
        baseline_groups: Vec<String>,
        target_doses: Vec<f64>,
        bandwidth: f64,
        density_provenance: String,
        min_local_support: usize,
        policy_doses: Option<Vec<(String, f64)>>,
        reference_doses: Option<Vec<(String, f64)>>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("continuous-dose response")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let fixed_policy = match (policy_doses, reference_doses) {
                    (None, None) => None,
                    (Some(policy), Some(reference)) => {
                        Some(antecedent::query::FixedGroupDosePolicy {
                            policy_doses: policy
                                .into_iter()
                                .map(|(group, dose)| (Arc::from(group), dose))
                                .collect::<Vec<_>>()
                                .into(),
                            reference_doses: reference
                                .into_iter()
                                .map(|(group, dose)| (Arc::from(group), dose))
                                .collect::<Vec<_>>()
                                .into(),
                        })
                    }
                    _ => {
                        return Err(py_err(antecedent::CausalError::Compile {
                            message:
                                "fixed dose policy requires both policy_doses and reference_doses"
                                    .into(),
                        }));
                    }
                };
                let query = antecedent::query::ContinuousDoseResponseQuery {
                    outcome: crate::graph_build::schema_var_id(data.schema(), &outcome)?,
                    dose: crate::graph_build::schema_var_id(data.schema(), &dose)?,
                    dose_density: crate::graph_build::schema_var_id(data.schema(), &dose_density)?,
                    baseline_groups: baseline_groups
                        .into_iter()
                        .map(Arc::<str>::from)
                        .collect::<Vec<_>>()
                        .into(),
                    target_doses: target_doses.into(),
                    bandwidth,
                    min_local_support,
                    density_provenance: Arc::from(density_provenance),
                    fixed_policy,
                };
                query
                    .validate()
                    .map_err(|error| py_err(antecedent::CausalError::rejected(error)))?;
                refuse_unused_accepted(accepted)?;
                let builder =
                    Study::tabular(data).query(CausalQuery::ContinuousDoseResponse(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a fixed-window fuzzy RD or regression-kink analysis.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, treatment, running, cutoff, bandwidth,
        *, kink=false, bandwidth_rule="declared", temporal_replicates=None, density_test=false,
        balance_covariates=Vec::new(), accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_local_polynomial_ratio(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        treatment: String,
        running: String,
        cutoff: f64,
        bandwidth: f64,
        kink: bool,
        bandwidth_rule: &str,
        temporal_replicates: Option<u32>,
        density_test: bool,
        balance_covariates: Vec<String>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let bandwidth_rule = local_bandwidth_rule(bandwidth_rule)?;
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("local polynomial ratio")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                // No declared option keeps the plain fixed-window query and its canonical bytes.
                let ratio_options = if bandwidth_rule
                    == antecedent::query::LocalBandwidthRule::Declared
                    && temporal_replicates.is_none()
                    && !density_test
                    && balance_covariates.is_empty()
                {
                    None
                } else {
                    let balance_ids = balance_covariates
                        .iter()
                        .map(|name| crate::graph_build::schema_var_id(data.schema(), name))
                        .collect::<Result<Vec<_>, _>>()?;
                    Some(antecedent::query::LocalRatioOptions {
                        bandwidth_rule,
                        temporal_replicates,
                        density_test,
                        balance_covariates: Arc::from(balance_ids),
                    })
                };
                let query = antecedent::query::LocalPolynomialRatioQuery {
                    outcome: crate::graph_build::schema_var_id(data.schema(), &outcome)?,
                    treatment: crate::graph_build::schema_var_id(data.schema(), &treatment)?,
                    running: crate::graph_build::schema_var_id(data.schema(), &running)?,
                    cutoff,
                    bandwidth,
                    kink,
                    options: ratio_options,
                };
                query
                    .validate()
                    .map_err(|error| py_err(antecedent::CausalError::rejected(error)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::LocalPolynomialRatio(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a known-randomization longitudinal regime value over whole subjects.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, periods, treatment_history, regime_actions,
        treatment_probabilities, censoring_probabilities, outcome_observed, subject_ids, fold_ids,
        excluded_fold_predictions, probabilities_known_by_design, minimum_probability,
        *, method="ipw", period_outcome_predictions=Vec::new(), known_fixed_outcome_predictions=false, fitted_q=None, schedule_family=None, calibration_design=None, stabilizing_numerator_probabilities=Vec::new(), q_predictions=Vec::new(), observation_history=Vec::new(), prediction_fold_ids=Vec::new(), rule_id=None, rule_version=None, rule_provenance=None, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prepare_longitudinal_regime(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        periods: usize,
        #[pyo3(from_py_with = regime_flags)] treatment_history: Vec<bool>,
        #[pyo3(from_py_with = regime_flags)] regime_actions: Vec<bool>,
        #[pyo3(from_py_with = crate::float_buffers::values)] treatment_probabilities: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] censoring_probabilities: Vec<f64>,
        outcome_observed: Vec<bool>,
        subject_ids: Vec<String>,
        fold_ids: Vec<u32>,
        excluded_fold_predictions: bool,
        probabilities_known_by_design: bool,
        minimum_probability: f64,
        method: &str,
        #[pyo3(from_py_with = crate::float_buffers::values)] period_outcome_predictions: Vec<f64>,
        known_fixed_outcome_predictions: bool,
        fitted_q: Option<(String, Option<u32>, u32)>,
        schedule_family: Option<(u8, u32, Option<(u8, u8)>, Option<u32>)>,
        calibration_design: Option<String>,
        stabilizing_numerator_probabilities: Vec<f64>,
        #[pyo3(from_py_with = crate::float_buffers::values)] q_predictions: Vec<f64>,
        #[pyo3(from_py_with = regime_flags)] observation_history: Vec<bool>,
        prediction_fold_ids: Vec<u32>,
        rule_id: Option<String>,
        rule_version: Option<String>,
        rule_provenance: Option<String>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("longitudinal regime")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                if fitted_q.is_some() != (method == "fitted_g_formula") {
                    return Err(crate::value_err(
                        "fitted Q declaration must match the fitted_g_formula method",
                    ));
                }
                if schedule_family.is_some()
                    != matches!(method, "compare_schedules" | "learn_schedule")
                {
                    return Err(crate::value_err(
                        "schedule class must match its longitudinal method",
                    ));
                }
                let method = match method {
                    "ipw" => antecedent::query::LongitudinalRegimeMethod::Ipw,
                    "g_formula" => antecedent::query::LongitudinalRegimeMethod::GFormula,
                    "fitted_g_formula" => {
                        let (baseline, external_training_fold, bootstrap_replicates) = fitted_q
                            .ok_or_else(|| {
                                crate::value_err("fitted_g_formula requires a fitted Q declaration")
                            })?;
                        antecedent::query::LongitudinalRegimeMethod::FittedGFormula(
                            antecedent::query::FittedRegimeQ {
                                baseline: crate::graph_build::schema_var_id(
                                    data.schema(),
                                    &baseline,
                                )?,
                                external_training_fold,
                                bootstrap_replicates,
                            },
                        )
                    }
                    "compare_schedules" | "learn_schedule" => {
                        use antecedent::query::{
                            LongitudinalScheduleFamily, LongitudinalScheduleTarget,
                        };
                        let (schedules, draws, contrast, training) =
                            schedule_family.ok_or_else(|| {
                                crate::value_err("the schedule class must be declared")
                            })?;
                        let target = match (method, contrast, training) {
                            ("compare_schedules", Some((reference, contrasts)), None) => {
                                LongitudinalScheduleTarget::Contrasts { reference, contrasts }
                            }
                            ("learn_schedule", None, Some(training_fold)) => {
                                LongitudinalScheduleTarget::Learn { training_fold }
                            }
                            _ => {
                                return Err(crate::value_err(
                                    "declare the fixed contrasts or the independent training fold",
                                ));
                            }
                        };
                        antecedent::query::LongitudinalRegimeMethod::ScheduleFamily(
                            LongitudinalScheduleFamily { schedules, draws, target },
                        )
                    }
                    "sequential_dr" => {
                        antecedent::query::LongitudinalRegimeMethod::SequentialDoublyRobust
                    }
                    "marginal_structural_model" => {
                        antecedent::query::LongitudinalRegimeMethod::MarginalStructuralModel
                    }
                    _ => {
                        return Err(py_err(antecedent::CausalError::Compile {
                            message: "unknown longitudinal regime method".into(),
                        }));
                    }
                };
                let calibration_design = calibration_design
                    .as_deref()
                    .map(|design| {
                        antecedent::query::LongitudinalCalibrationDesign::from_name(design)
                            .ok_or_else(|| {
                                crate::value_err("unknown longitudinal calibration design")
                            })
                    })
                    .transpose()?;
                let query = antecedent::query::LongitudinalRegimeQuery {
                    calibration_design,
                    outcome: outcome_id,
                    method,
                    period_outcome_predictions: if period_outcome_predictions.is_empty() {
                        None
                    } else {
                        Some(period_outcome_predictions.into())
                    },
                    known_fixed_outcome_predictions,
                    stabilizing_numerator_probabilities: if stabilizing_numerator_probabilities
                        .is_empty()
                    {
                        None
                    } else {
                        Some(stabilizing_numerator_probabilities.into())
                    },
                    q_predictions: if q_predictions.is_empty() {
                        None
                    } else {
                        Some(q_predictions.into())
                    },
                    observation_history: if observation_history.is_empty() {
                        None
                    } else {
                        Some(observation_history.into())
                    },
                    prediction_fold_ids: if prediction_fold_ids.is_empty() {
                        None
                    } else {
                        Some(prediction_fold_ids.into())
                    },
                    periods,
                    treatment_history: treatment_history.into(),
                    regime_actions: regime_actions.into(),
                    treatment_probabilities: treatment_probabilities.into(),
                    censoring_probabilities: censoring_probabilities.into(),
                    outcome_observed: outcome_observed.into(),
                    subject_ids: subject_ids
                        .into_iter()
                        .map(Arc::<str>::from)
                        .collect::<Vec<_>>()
                        .into(),
                    fold_ids: fold_ids.into(),
                    excluded_fold_predictions,
                    probabilities_known_by_design,
                    minimum_probability,
                    rule_id: rule_id.as_deref().map(Arc::<str>::from),
                    rule_version: rule_version.as_deref().map(Arc::<str>::from),
                    rule_provenance: rule_provenance.as_deref().map(Arc::<str>::from),
                };
                query.validate().map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::LongitudinalRegime(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a graphless randomized survival or competing-risk analysis.
    #[staticmethod]
    #[pyo3(signature = (names, columns, duration, event, treatment, tau, target_cause=None, delayed_entry=None, *, independent_given=Vec::new(), censoring_times=Vec::new(), censoring_columns=Vec::new(), censoring_probability_floor=None, stratified_censoring=None, randomized=true, independent_given_declared=true, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_survival(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        duration: String,
        event: String,
        treatment: String,
        tau: f64,
        target_cause: Option<i64>,
        delayed_entry: Option<String>,
        independent_given: Vec<String>,
        censoring_times: Vec<f64>,
        censoring_columns: Vec<String>,
        censoring_probability_floor: Option<f64>,
        stratified_censoring: Option<(String, String, [f64; 2], f64)>,
        randomized: bool,
        independent_given_declared: bool,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            if !randomized {
                return Err(crate::refusal(
                    "route_not_supported",
                    "randomized survival requires randomized=True for individual assignment",
                ));
            }
            if !independent_given_declared
                || (censoring_probability_floor.is_none()
                    && stratified_censoring.is_none()
                    && !independent_given.is_empty())
            {
                return Err(crate::refusal(
                    "route_not_supported",
                    "survival requires IndependentGiven; conditional censoring also requires \
                     known censoring survival",
                ));
            }
            if censoring_probability_floor.is_none()
                && (!censoring_times.is_empty() || !censoring_columns.is_empty())
            {
                return Err(crate::value_err(
                    "censoring times and columns require censoring_probability_floor",
                ));
            }
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            if let Some((entry, censor, _, _)) = &stratified_censoring {
                let missing = [entry, censor]
                    .into_iter()
                    .filter(|name| !req.names.contains(*name))
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    return Err(crate::detail_refusal(
                        antecedent::reason::reason_details::survival::CONDITIONAL_OBSERVATION_IDENTIFICATION_INPUTS,
                        &format!("conditional survival identification columns are missing: {missing:?}"),
                    ));
                }
            }
            if censoring_probability_floor.is_some() {
                let missing = censoring_columns
                    .iter()
                    .chain(&independent_given)
                    .filter(|name| !req.names.contains(*name))
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    return Err(crate::refusal(
                        "route_not_supported",
                        format!("known censoring or conditioning columns are missing: {missing:?}"),
                    ));
                }
            }
            req.refuse_design("randomized survival")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let id = |name: &str| crate::graph_build::schema_var_id(data.schema(), name);
                let censoring_ids =
                    censoring_columns.iter().map(|name| id(name)).collect::<Result<Vec<_>, _>>()?;
                let conditioning_ids =
                    independent_given.iter().map(|name| id(name)).collect::<Result<Vec<_>, _>>()?;
                let query = antecedent::query::SurvivalQuery {
                    duration: id(&duration)?,
                    event: id(&event)?,
                    treatment: id(&treatment)?,
                    tau,
                    delayed_entry: delayed_entry.as_deref().map(id).transpose()?,
                    stratified_censoring: if let Some((entry, censor, weights, floor)) =
                        stratified_censoring
                    {
                        Some(antecedent::query::StratifiedCensoringSurvival {
                            entry_stratum: id(&entry)?,
                            censoring_stratum: id(&censor)?,
                            population_weights: weights,
                            minimum_probability: floor,
                        })
                    } else {
                        None
                    },
                    known_censoring: censoring_probability_floor.map(|minimum_probability| {
                        antecedent::query::KnownCensoringSurvival {
                            times: Arc::from(censoring_times),
                            columns: Arc::from(censoring_ids),
                            minimum_probability,
                        }
                    }),
                    observation_assumption:
                        antecedent::query::ObservationAssumption::IndependentGiven(Arc::from(
                            conditioning_ids,
                        )),
                    functional: target_cause.map_or(
                        antecedent::query::SurvivalFunctional::SurvivalAndRmst,
                        |target_cause| antecedent::query::SurvivalFunctional::CumulativeIncidence {
                            target_cause,
                        },
                    ),
                };
                query.validate().map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::Survival(query));
                req.finish_applied(builder, false)
            })
        })
    }

    /// Freeze a randomized held-out doubly robust policy-value study.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, assignment, propensity, actions, reference,
        mu0, mu1, costs, reference_costs, evaluation_subject_ids, disjoint_training_subjects,
        crossfit_fold_ownership_valid, *, uplift_bins=vec![], uplift_bin_count=0,
        uplift_training_subject_ids=vec![], global_constraints_present=false,
        regret_candidates=vec![], regret_selected_index=None, regret_training_subject_ids=vec![],
        capacity=None, budget=None, reference_capacity=None, reference_budget=None,
        available=None, accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_policy_value(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        assignment: Vec<bool>,
        propensity: Vec<f64>,
        actions: Vec<bool>,
        reference: Vec<bool>,
        mu0: Vec<f64>,
        mu1: Vec<f64>,
        costs: Vec<f64>,
        reference_costs: Vec<f64>,
        evaluation_subject_ids: Vec<String>,
        disjoint_training_subjects: bool,
        crossfit_fold_ownership_valid: bool,
        uplift_bins: Vec<usize>,
        uplift_bin_count: usize,
        uplift_training_subject_ids: Vec<String>,
        global_constraints_present: bool,
        regret_candidates: Vec<Vec<bool>>,
        regret_selected_index: Option<usize>,
        regret_training_subject_ids: Vec<String>,
        capacity: Option<usize>,
        budget: Option<f64>,
        reference_capacity: Option<usize>,
        reference_budget: Option<f64>,
        available: Option<Vec<bool>>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("held-out policy value")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
            let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
            if regret_selected_index.is_some() == regret_candidates.is_empty()
                || (regret_selected_index.is_none() && !regret_training_subject_ids.is_empty())
            {
                return Err(py_err(antecedent::CausalError::Compile {
                    message: "finite-class regret candidates, selected index, and training subjects must be supplied together".into(),
                }));
            }
            let query = antecedent::query::PolicyValueQuery {
                outcome: outcome_id,
                assignment: assignment.into(),
                propensity: propensity.into(),
                actions: actions.into(),
                reference: reference.into(),
                mu0: mu0.into(),
                mu1: mu1.into(),
                costs: costs.into(),
                reference_costs: reference_costs.into(),
                evaluation_subject_ids: evaluation_subject_ids
                    .into_iter()
                    .map(Arc::<str>::from)
                    .collect::<Vec<_>>()
                    .into(),
                disjoint_training_subjects,
                crossfit_fold_ownership_valid,
                global_constraints_present,
                multi_action: None,
                uplift_bins: uplift_bins.into(),
                uplift_bin_count,
                uplift_training_subject_ids: uplift_training_subject_ids
                    .into_iter()
                    .map(Arc::<str>::from)
                    .collect::<Vec<_>>()
                    .into(),
                regret: regret_selected_index.map(|selected_index| {
                    antecedent::query::FixedCandidateRegretInputs {
                        candidates: regret_candidates
                            .into_iter()
                            .map(Arc::<[bool]>::from)
                            .collect::<Vec<_>>()
                            .into(),
                        selected_index,
                        training_subject_ids: regret_training_subject_ids
                            .into_iter()
                            .map(Arc::<str>::from)
                            .collect::<Vec<_>>()
                            .into(),
                    }
                }),
            };
            query
                .validate()
                .map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
            refuse_unused_accepted(accepted)?;
            let mut builder = Study::tabular(data).query(CausalQuery::PolicyValue(query));
            if capacity.is_some()
                || budget.is_some()
                || reference_capacity.is_some()
                || reference_budget.is_some()
                || available.is_some()
            {
                // Declared only when the caller states a limit, so a study without limits keeps
                // its program identity.
                let mut constraints =
                    antecedent::analysis::binary_policy_constraints::BinaryPolicyConstraints::new();
                if let Some(limit) = capacity {
                    constraints = constraints.with_capacity(limit);
                }
                if let Some(limit) = budget {
                    constraints = constraints.with_budget(limit);
                }
                if let Some(limit) = reference_capacity {
                    constraints = constraints.with_reference_capacity(limit);
                }
                if let Some(limit) = reference_budget {
                    constraints = constraints.with_reference_budget(limit);
                }
                if let Some(rows) = available {
                    constraints = constraints.with_available(rows);
                }
                builder = builder.binary_policy_constraints(constraints);
            }
            req.finish_applied(builder, false)
        })
        })
    }

    /// Freeze a fixed multi-action policy under known randomized probabilities.
    #[staticmethod]
    #[pyo3(signature = (names, columns, outcome, action_labels, assignment, propensities,
        actions, reference, costs, reference_costs, available, capacities,
        reference_capacities, budget, reference_budget, evaluation_subject_ids, *,
        cate_groups=vec![],
        accepted=false, seed=1, threads=None, options=None))]
    #[allow(clippy::too_many_arguments)]
    fn prepare_multi_action_policy_value(
        py: Python<'_>,
        names: Vec<String>,
        columns: Vec<Bound<'_, PyAny>>,
        outcome: String,
        action_labels: Vec<String>,
        assignment: Vec<usize>,
        propensities: Vec<f64>,
        actions: Vec<usize>,
        reference: Vec<usize>,
        costs: Vec<f64>,
        reference_costs: Vec<f64>,
        available: Vec<bool>,
        capacities: Vec<usize>,
        reference_capacities: Vec<usize>,
        budget: Option<f64>,
        reference_budget: Option<f64>,
        evaluation_subject_ids: Vec<String>,
        cate_groups: Vec<String>,
        accepted: bool,
        seed: u64,
        threads: Option<u32>,
        options: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let req = PrepareRequest::parse(names, options.as_ref(), seed, threads)?;
            req.refuse_design("multi-action policy value")?;
            let data = req.load_columns(py, columns)?;
            req.off_gil(py, move |req| {
                let outcome_id = crate::graph_build::schema_var_id(data.schema(), &outcome)?;
                let multi_action = antecedent::query::MultiActionPolicyInputs {
                    action_labels: action_labels
                        .into_iter()
                        .map(Arc::<str>::from)
                        .collect::<Vec<_>>()
                        .into(),
                    assignment: assignment.into(),
                    actions: actions.into(),
                    reference: reference.into(),
                    propensities: propensities.into(),
                    available: available.into(),
                    costs: costs.into(),
                    reference_costs: reference_costs.into(),
                    capacities: capacities.into(),
                    reference_capacities: reference_capacities.into(),
                    budget,
                    reference_budget,
                    cate_groups: cate_groups
                        .into_iter()
                        .map(Arc::<str>::from)
                        .collect::<Vec<_>>()
                        .into(),
                };
                let query = antecedent::query::PolicyValueQuery {
                    outcome: outcome_id,
                    assignment: Vec::new().into(),
                    propensity: Vec::new().into(),
                    actions: Vec::new().into(),
                    reference: Vec::new().into(),
                    mu0: Vec::new().into(),
                    mu1: Vec::new().into(),
                    costs: Vec::new().into(),
                    reference_costs: Vec::new().into(),
                    evaluation_subject_ids: evaluation_subject_ids
                        .into_iter()
                        .map(Arc::<str>::from)
                        .collect::<Vec<_>>()
                        .into(),
                    disjoint_training_subjects: false,
                    crossfit_fold_ownership_valid: false,
                    global_constraints_present: false,
                    multi_action: Some(multi_action),
                    uplift_bins: Arc::from([]),
                    uplift_bin_count: 0,
                    uplift_training_subject_ids: Arc::from([]),
                    regret: None,
                };
                query.validate().map_err(|e| py_err(antecedent::CausalError::rejected(e)))?;
                refuse_unused_accepted(accepted)?;
                let builder = Study::tabular(data).query(CausalQuery::PolicyValue(query));
                req.finish_applied(builder, false)
            })
        })
    }
}

fn unknown_name(what: &str, got: &str, expected: &str) -> PyErr {
    crate::value_err(format!("unknown {what} {got:?}; expected one of {expected}"))
}

fn rollout_estimator(name: &str) -> PyResult<antecedent::query::RolloutDidEstimator> {
    use antecedent::query::RolloutDidEstimator as Estimator;
    match name {
        "callaway_santanna" => Ok(Estimator::CallawaySantAnna),
        "sun_abraham" => Ok(Estimator::SunAbraham),
        "imputation" => Ok(Estimator::Imputation),
        other => Err(unknown_name(
            "rollout estimator",
            other,
            "callaway_santanna, sun_abraham, imputation",
        )),
    }
}

fn observation_process(
    name: &str,
    shift_bound: Option<f64>,
) -> PyResult<antecedent::query::PanelObservationProcess> {
    use antecedent::query::PanelObservationProcess as Process;
    match (name, shift_bound) {
        ("ignorable_given_cohort", None) => Ok(Process::IgnorableGivenCohort),
        ("informative", None) => Ok(Process::Informative),
        ("informative", Some(bound)) => antecedent::query::AttritionShiftBound::new(bound)
            .map(Process::InformativeBounded)
            .ok_or_else(|| {
                crate::value_err("attrition_shift_bound must be finite and non-negative")
            }),
        ("ignorable_given_cohort", Some(_)) => Err(crate::value_err(
            "attrition_shift_bound bounds an informative observation process; declare \
             observation=\"informative\" with it",
        )),
        (other, _) => {
            Err(unknown_name("observation process", other, "ignorable_given_cohort, informative"))
        }
    }
}

fn did_comparison_group(name: &str) -> PyResult<antecedent::query::DidComparisonGroup> {
    use antecedent::query::DidComparisonGroup as Comparison;
    match name {
        "never_treated" => Ok(Comparison::NeverTreated),
        "not_yet_treated" => Ok(Comparison::NotYetTreated),
        other => Err(unknown_name("comparison group", other, "never_treated, not_yet_treated")),
    }
}

fn did_nuisance_method(name: &str) -> PyResult<antecedent::query::DidNuisanceMethod> {
    use antecedent::query::DidNuisanceMethod as Nuisance;
    match name {
        "outcome_regression" => Ok(Nuisance::OutcomeRegression),
        "inverse_probability_weighting" => Ok(Nuisance::InverseProbabilityWeighting),
        "doubly_robust" => Ok(Nuisance::DoublyRobust),
        other => Err(unknown_name(
            "nuisance method",
            other,
            "outcome_regression, inverse_probability_weighting, doubly_robust",
        )),
    }
}

fn did_base_period(name: &str) -> PyResult<antecedent::query::DidBasePeriod> {
    use antecedent::query::DidBasePeriod as Base;
    match name {
        "varying" => Ok(Base::Varying),
        "universal" => Ok(Base::Universal),
        other => Err(unknown_name("base period", other, "varying, universal")),
    }
}

fn did_aggregation(name: &str) -> PyResult<antecedent::query::DidAggregation> {
    use antecedent::query::DidAggregation as Aggregation;
    match name {
        "simple" => Ok(Aggregation::Simple),
        "dynamic" => Ok(Aggregation::Dynamic),
        "group" => Ok(Aggregation::Group),
        "calendar" => Ok(Aggregation::Calendar),
        other => Err(unknown_name("aggregation", other, "simple, dynamic, group, calendar")),
    }
}

/// A replicate count only describes a resampling scheme.
#[allow(clippy::ref_option, reason = "the binding shares the parsed option by reference")]
#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "the binding shares the parsed option by reference"
)]
fn require_resampling_for_replicates(
    resampling: &Option<antecedent::query::DidResamplingScheme>,
    replicates: Option<u32>,
) -> PyResult<()> {
    if resampling.is_none() && replicates.is_some() {
        return Err(crate::value_err(
            "replicates only applies with a resampling scheme; name resampling or drop replicates",
        ));
    }
    Ok(())
}

/// These routes carry their own design; an accepted graph has nothing to bind to.
fn refuse_unused_accepted(accepted: bool) -> PyResult<()> {
    if accepted {
        return Err(crate::value_err(
            "accepted applies to routes that take a graph; this design route reads none",
        ));
    }
    Ok(())
}

fn did_resampling_scheme(
    name: Option<&str>,
) -> PyResult<Option<antecedent::query::DidResamplingScheme>> {
    use antecedent::query::DidResamplingScheme as Scheme;
    match name {
        None => Ok(None),
        Some("cluster_bootstrap") => Ok(Some(Scheme::ClusterBootstrap)),
        Some("cluster_multiplier") => Ok(Some(Scheme::ClusterMultiplier)),
        Some(other) => {
            Err(unknown_name("resampling scheme", other, "cluster_bootstrap, cluster_multiplier"))
        }
    }
}

fn local_bandwidth_rule(name: &str) -> PyResult<antecedent::query::LocalBandwidthRule> {
    use antecedent::query::LocalBandwidthRule as Rule;
    match name {
        "declared" => Ok(Rule::Declared),
        "mse_optimal" => Ok(Rule::MseOptimal),
        other => Err(unknown_name("bandwidth rule", other, "declared, mse_optimal")),
    }
}

/// A detached NumPy bool snapshot has one byte per element. Interpret each
/// byte logically, including noncanonical true bytes, without casting to bool.
fn regime_flags(obj: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    if let Ok(bytes) = obj.cast_exact::<pyo3::types::PyBytes>() {
        return Ok(bytes.as_bytes().iter().map(|&v| v != 0).collect());
    }
    obj.extract()
}
