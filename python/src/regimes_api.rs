//! Sequential inverse-probability value for prespecified longitudinal regimes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use std::collections::HashSet;

use crate::detach_catch;

/// Retained sequential randomized regime value with bounded IPW inference.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct LongitudinalRegimeSection {
    pub method: String,
    pub graphless_support_status: Option<String>,
    pub rule_id: Option<String>,
    pub rule_version: Option<String>,
    pub rule_provenance: Option<String>,
    pub value: f64,
    pub value_standard_error: Option<f64>,
    pub value_interval_95: Option<(f64, f64)>,
    pub fitted_q_bootstrap_replicates_ok: Option<usize>,
    pub schedule_family_json: Option<String>,
    pub period_intervals_95: Option<Vec<(f64, f64)>>,
    pub interval_reason: Option<String>,
    pub effective_sample_size: f64,
    pub matched_observed_fraction: f64,
    pub maximum_weight: f64,
    pub minimum_action_probability: f64,
    pub minimum_censoring_probability: f64,
    pub uncertainty: String,
    pub probability_ownership: String,
    pub period_effects: Option<Vec<f64>>,
    pub standard_errors: Option<Vec<f64>>,
    pub stabilizing_numerator_probabilities: Option<Vec<f64>>,
    pub observed_subjects: Option<usize>,
}

impl From<&antecedent::LongitudinalRegimeEstimate> for LongitudinalRegimeSection {
    fn from(value: &antecedent::LongitudinalRegimeEstimate) -> Self {
        Self {
            method: value.method.to_string(),
            graphless_support_status: value
                .graphless_support_status
                .map(|status| status.as_str().to_string()),
            rule_id: value.rule_id.as_ref().map(ToString::to_string),
            rule_version: value.rule_version.as_ref().map(ToString::to_string),
            rule_provenance: value.rule_provenance.as_ref().map(ToString::to_string),
            value: value.value,
            value_standard_error: value.value_standard_error,
            value_interval_95: value.value_interval_95.map(|bounds| (bounds[0], bounds[1])),
            fitted_q_bootstrap_replicates_ok: value.fitted_q_bootstrap_replicates_ok,
            schedule_family_json: value
                .schedule_family
                .as_ref()
                .and_then(|family| serde_json::to_string(family).ok()),
            period_intervals_95: value
                .period_intervals_95
                .as_ref()
                .map(|intervals| intervals.iter().map(|bounds| (bounds[0], bounds[1])).collect()),
            interval_reason: value.interval_reason.as_ref().map(ToString::to_string),
            effective_sample_size: value.effective_sample_size,
            matched_observed_fraction: value.matched_observed_fraction,
            maximum_weight: value.maximum_weight,
            minimum_action_probability: value.minimum_action_probability,
            minimum_censoring_probability: value.minimum_censoring_probability,
            uncertainty: value.uncertainty.to_string(),
            probability_ownership: value.probability_ownership.to_string(),
            period_effects: value.period_effects.as_ref().map(|v| v.to_vec()),
            standard_errors: value.standard_errors.as_ref().map(|v| v.to_vec()),
            stabilizing_numerator_probabilities: value
                .stabilizing_numerator_probabilities
                .as_ref()
                .map(|v| v.to_vec()),
            observed_subjects: value.observed_subjects,
        }
    }
}

/// Point-only Horvitz--Thompson value of a static or dynamic regime.
#[pyfunction]
fn evaluate_longitudinal_regime_value(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    treatment: PyReadonlyArray2<'_, bool>,
    regime: PyReadonlyArray2<'_, bool>,
    treatment_probability: PyReadonlyArray2<'_, f64>,
    outcome_observed: PyReadonlyArray1<'_, bool>,
    censoring_survival: PyReadonlyArray2<'_, f64>,
) -> PyResult<(f64, f64, f64, f64)> {
    let y = outcome.as_array();
    let a = treatment.as_array();
    let d = regime.as_array();
    let p = treatment_probability.as_array();
    let r = outcome_observed.as_array();
    let g = censoring_survival.as_array();
    let (n, periods) = a.dim();
    if n == 0
        || periods == 0
        || y.len() != n
        || r.len() != n
        || d.dim() != (n, periods)
        || p.dim() != (n, periods)
        || g.dim() != (n, periods)
    {
        return Err(crate::value_err(
            "regime arrays must have matching subject and period dimensions",
        ));
    }
    let y = y.iter().copied().collect::<Vec<_>>();
    let a = a.iter().copied().collect::<Vec<_>>();
    let p = p.iter().copied().collect::<Vec<_>>();
    let r = r.iter().copied().collect::<Vec<_>>();
    let g = g.iter().copied().collect::<Vec<_>>();
    let d = d.iter().copied().collect::<Vec<_>>();
    #[allow(
        deprecated,
        reason = "the deprecated Python direct path calls the deprecated facade evaluator"
    )]
    let returned = detach_catch(py, move || {
        antecedent::support::raw_native::evaluate_longitudinal_regime_value(
            &y,
            &antecedent::estimate::longitudinal_regime::SubjectHistories {
                treatment: &a,
                treatment_probability: &p,
                outcome_observed: &r,
                censoring_probability: &g,
                periods,
                minimum_probability: f64::EPSILON,
            },
            &d,
        )
        .map_err(|error| match error {
            antecedent::support::raw_native::RawNativeError::Evaluation(message)
                if message.as_ref().contains("no observed subjects") =>
            {
                crate::value_err("no observed trajectories followed the requested regime")
            }
            error => crate::direct_publication::map_error(crate::value_err)(error),
        })
    })?;
    let summary = crate::direct_publication::capture(returned);
    Ok((
        summary.value,
        summary.effective_sample_size,
        summary.matched_observed_fraction,
        summary.maximum_weight,
    ))
}

/// Plug-in sequential g-formula value for caller-supplied conditional rewards.
#[pyfunction]
fn evaluate_sequential_gformula(
    py: Python<'_>,
    period_outcome_predictions: PyReadonlyArray2<'_, f64>,
    regime_actions: PyReadonlyArray2<'_, bool>,
    treatment_probability: PyReadonlyArray2<'_, f64>,
    censoring_survival: PyReadonlyArray2<'_, f64>,
    subject_ids: Vec<String>,
    fold_ids: Vec<i64>,
    minimum_probability: f64,
) -> PyResult<(f64, usize, f64, f64)> {
    let q = period_outcome_predictions.as_array();
    let actions = regime_actions.as_array();
    let p = treatment_probability.as_array();
    let g = censoring_survival.as_array();
    let (n, periods) = q.dim();
    if n == 0
        || periods == 0
        || actions.dim() != (n, periods)
        || p.dim() != (n, periods)
        || g.dim() != (n, periods)
        || subject_ids.len() != n
        || fold_ids.len() != n
    {
        return Err(crate::value_err(
            "prediction, regime, probability, subject, and fold inputs must have matching non-zero subject-period dimensions",
        ));
    }
    if !minimum_probability.is_finite() || minimum_probability <= 0.0 || minimum_probability > 0.5 {
        return Err(crate::value_err("minimum_probability must be finite and in (0, 0.5]"));
    }
    if subject_ids.iter().any(|id| id.trim().is_empty()) {
        return Err(crate::value_err("subject_ids must be non-empty strings"));
    }
    let unique_subjects: HashSet<&str> = subject_ids.iter().map(String::as_str).collect();
    if unique_subjects.len() != n {
        return Err(crate::value_err(
            "g-formula inputs require one row per unique subject to preserve fold ownership",
        ));
    }
    if fold_ids.iter().any(|&fold| fold < 0) {
        return Err(crate::value_err(
            "fold_ids must be non-negative to preserve subject-level fold ownership",
        ));
    }

    let q = q.iter().copied().collect::<Vec<_>>();
    let actions = actions.iter().copied().collect::<Vec<_>>();
    let p = p.iter().copied().collect::<Vec<_>>();
    let g = g.iter().copied().collect::<Vec<_>>();
    #[allow(
        deprecated,
        reason = "the deprecated Python direct path calls the deprecated facade evaluator"
    )]
    let returned = detach_catch(py, move || {
        antecedent::support::raw_native::evaluate_sequential_gformula(
            &q,
            &actions,
            &p,
            &g,
            n,
            periods,
            minimum_probability,
        )
        .map_err(crate::direct_publication::map_error(crate::value_err))
    })?;
    let summary = crate::direct_publication::capture(returned);
    Ok((
        summary.value,
        n,
        summary.minimum_action_probability,
        summary.minimum_censoring_probability,
    ))
}

/// Sequentially augmented regime value from caller-supplied cross-fitted Q predictions.
#[pyfunction]
fn evaluate_sequential_doubly_robust(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    outcome_observed: PyReadonlyArray1<'_, bool>,
    observation_history: PyReadonlyArray2<'_, bool>,
    treatment: PyReadonlyArray2<'_, bool>,
    regime: PyReadonlyArray2<'_, bool>,
    q_prediction: PyReadonlyArray2<'_, f64>,
    treatment_probability: PyReadonlyArray2<'_, f64>,
    censoring_probability: PyReadonlyArray2<'_, f64>,
    subject_ids: Vec<String>,
    fold_ids: Vec<i64>,
    prediction_fold_ids: Vec<i64>,
    minimum_probability: f64,
) -> PyResult<(f64, usize, f64, f64)> {
    let y = outcome.as_array();
    let observed_y = outcome_observed.as_array();
    let observed = observation_history.as_array();
    let a = treatment.as_array();
    let d = regime.as_array();
    let q = q_prediction.as_array();
    let p = treatment_probability.as_array();
    let g = censoring_probability.as_array();
    let (n, periods) = a.dim();
    if n == 0
        || periods == 0
        || y.len() != n
        || observed_y.len() != n
        || observed.dim() != (n, periods)
        || d.dim() != (n, periods)
        || q.dim() != (n, periods)
        || p.dim() != (n, periods)
        || g.dim() != (n, periods)
        || subject_ids.len() != n
        || fold_ids.len() != n
        || prediction_fold_ids.len() != n
    {
        return Err(crate::value_err(
            "outcome, history, regime, Q, probability, subject, and fold inputs must have matching non-zero dimensions",
        ));
    }
    if !minimum_probability.is_finite() || minimum_probability <= 0.0 || minimum_probability > 0.5 {
        return Err(crate::value_err("minimum_probability must be finite and in (0, 0.5]"));
    }
    if subject_ids.iter().any(|id| id.trim().is_empty()) {
        return Err(crate::value_err("subject_ids must be non-empty strings"));
    }
    let unique_subjects: HashSet<&str> = subject_ids.iter().map(String::as_str).collect();
    if unique_subjects.len() != n {
        return Err(crate::value_err(
            "doubly robust inputs require one row per unique subject to preserve fold ownership",
        ));
    }
    if fold_ids.iter().any(|&fold| fold < 0)
        || fold_ids.iter().zip(&prediction_fold_ids).any(|(fold, owner)| fold != owner)
    {
        return Err(crate::value_err(
            "Q prediction fold ownership must match the non-negative subject fold IDs",
        ));
    }
    if !observed_y.iter().any(|&is_observed| is_observed) {
        return Err(crate::value_err(
            "at least one terminal outcome must be observed for sequential augmentation",
        ));
    }

    let y = y.iter().copied().collect::<Vec<_>>();
    let a = a.iter().copied().collect::<Vec<_>>();
    let p = p.iter().copied().collect::<Vec<_>>();
    let observed_y = observed_y.iter().copied().collect::<Vec<_>>();
    let g = g.iter().copied().collect::<Vec<_>>();
    let d = d.iter().copied().collect::<Vec<_>>();
    let observed = observed.iter().copied().collect::<Vec<_>>();
    let q = q.iter().copied().collect::<Vec<_>>();
    #[allow(
        deprecated,
        reason = "the deprecated Python direct path calls the deprecated facade evaluator"
    )]
    let returned = detach_catch(py, move || {
        antecedent::support::raw_native::evaluate_sequential_doubly_robust(
            &y,
            &antecedent::estimate::longitudinal_regime::SubjectHistories {
                treatment: &a,
                treatment_probability: &p,
                outcome_observed: &observed_y,
                censoring_probability: &g,
                periods,
                minimum_probability,
            },
            &antecedent::estimate::longitudinal_regime::SequentialDrInputs {
                actions: &d,
                observation_history: &observed,
                q_predictions: &q,
            },
        )
        .map_err(crate::direct_publication::map_error(crate::value_err))
    })?;
    let summary = crate::direct_publication::capture(returned);
    Ok((
        summary.value,
        n,
        summary.minimum_action_probability,
        summary.minimum_censoring_probability,
    ))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LongitudinalRegimeSection>()?;
    module.add_function(wrap_pyfunction!(evaluate_longitudinal_regime_value, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_sequential_gformula, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_sequential_doubly_robust, module)?)?;
    Ok(())
}
