//! Held-out binary treatment-policy value under known randomized assignment.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::detach_catch;

/// One descending frozen-score uplift bin: index, uplift, cost, rows, interval.
type UpliftBin = (usize, f64, f64, usize, Option<(f64, f64)>);
/// One conditional contrast: group, action, effect, total and observed rows,
/// standard error, and optional interval.
type MultiActionContrast = (String, String, f64, usize, usize, usize, f64, Option<(f64, f64)>);
/// Finite-class regret: gap, simultaneous bounds, values, paired SEs, index.
type FiniteClassRegret = (f64, (f64, f64), Vec<f64>, Vec<f64>, usize);
/// One conditional continuous-dose grid point: group, target, response, local
/// rows, effective N, minimum density, maximum normalized weight, local SD.
type DoseResponsePoint = (String, f64, f64, usize, f64, f64, f64, f64);
/// The scalar policy-value summary returned to Python.
type PolicyValueScalars = (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64);

/// Typed held-out policy answer. It is deliberately separate from an ATE.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct PolicyValueSection {
    /// Net policy value per subject.
    pub policy_value: f64,
    /// Net reference value per subject.
    pub reference_value: f64,
    /// Paired incremental net value.
    pub incremental_value: f64,
    /// Reference minus policy value.
    pub relative_value_gap: f64,
    /// Fraction recommended treatment.
    pub treatment_rate: f64,
    /// Total policy cost.
    pub total_cost: f64,
    /// Policy and reference standard errors from independent-subject row scores.
    pub policy_standard_error: f64,
    /// Reference standard error.
    pub reference_standard_error: f64,
    /// Paired incremental standard error.
    pub incremental_standard_error: f64,
    /// Pointwise 95% policy value interval, if supported.
    pub policy_interval_95: Option<(f64, f64)>,
    /// Paired pointwise 95% incremental-value interval, if supported.
    pub incremental_interval_95: Option<(f64, f64)>,
    /// Caller-declared prediction ownership.
    pub prediction_ownership: String,
    /// Propensity support range.
    pub propensity_min: f64,
    /// Propensity support maximum.
    pub propensity_max: f64,
    /// Native estimator uncertainty semantics.
    pub uncertainty: String,
    /// Exact graphless support, when its policy row matches.
    pub graphless_support_status: Option<String>,
    /// Held-out randomized uplift by descending frozen score bin.
    pub uplift_bins: Vec<UpliftBin>,
    /// Conditional contrasts: group, action, effect, total and observed rows, SE, interval.
    pub multi_action_cate: Vec<MultiActionContrast>,
    /// Finite-class regret: gap, simultaneous bounds, values, paired SEs, selected index.
    pub regret: Option<FiniteClassRegret>,
}

/// Fixed group-dose policy value under a kernel-smoothed intervention.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct DosePolicyValueSection {
    pub policy_doses: Vec<(String, f64)>,
    pub reference_doses: Vec<(String, f64)>,
    pub policy_value: f64,
    pub reference_value: f64,
    pub incremental_value: f64,
    pub policy_variance: f64,
    pub reference_variance: f64,
    pub incremental_variance: f64,
    pub policy_interval_95: Option<(f64, f64)>,
    pub reference_interval_95: Option<(f64, f64)>,
    pub incremental_interval_95: Option<(f64, f64)>,
    pub minimum_local_rows: usize,
    pub minimum_effective_sample_size: f64,
    pub maximum_normalized_weight: f64,
    pub minimum_dose_density: f64,
}

/// Retained conditional continuous-dose grid and optional fixed policy value.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct ContinuousDoseResponseSection {
    /// Group, target, response, local rows, effective N, minimum density,
    /// maximum normalized weight, and descriptive local outcome SD.
    pub points: Vec<DoseResponsePoint>,
    /// Prespecified kernel bandwidth.
    pub bandwidth: f64,
    /// Caller-declared density provenance.
    pub density_provenance: String,
    /// Point-only uncertainty semantics.
    pub uncertainty: String,
    /// Kernel-smoothed policy and reference value when group-dose rules were supplied.
    pub fixed_policy: Option<DosePolicyValueSection>,
    /// Exact graphless support, absent for off-axis dose results.
    pub graphless_support_status: Option<String>,
}

impl From<&antecedent::ContinuousDoseResponseEstimate> for ContinuousDoseResponseSection {
    fn from(value: &antecedent::ContinuousDoseResponseEstimate) -> Self {
        Self {
            points: value
                .points
                .iter()
                .map(|point| {
                    (
                        point.baseline_group.clone(),
                        point.target_dose,
                        point.response,
                        point.local_rows,
                        point.effective_sample_size,
                        point.minimum_dose_density,
                        point.maximum_normalized_weight,
                        point.local_outcome_sd,
                    )
                })
                .collect(),
            bandwidth: value.bandwidth,
            density_provenance: value.density_provenance.to_string(),
            uncertainty: value.uncertainty.to_string(),
            graphless_support_status: None,
            fixed_policy: value.fixed_policy.as_ref().map(|policy| DosePolicyValueSection {
                policy_doses: policy.policy_doses.clone(),
                reference_doses: policy.reference_doses.clone(),
                policy_value: policy.policy_value,
                reference_value: policy.reference_value,
                incremental_value: policy.incremental_value,
                policy_variance: policy.policy_variance,
                reference_variance: policy.reference_variance,
                incremental_variance: policy.incremental_variance,
                policy_interval_95: policy.policy_interval_95.map(|[a, b]| (a, b)),
                reference_interval_95: policy.reference_interval_95.map(|[a, b]| (a, b)),
                incremental_interval_95: policy.incremental_interval_95.map(|[a, b]| (a, b)),
                minimum_local_rows: policy.minimum_local_rows,
                minimum_effective_sample_size: policy.minimum_effective_sample_size,
                maximum_normalized_weight: policy.maximum_normalized_weight,
                minimum_dose_density: policy.minimum_dose_density,
            }),
        }
    }
}

impl From<&antecedent::PolicyValueEstimate> for PolicyValueSection {
    fn from(value: &antecedent::PolicyValueEstimate) -> Self {
        Self {
            policy_value: value.policy_value,
            reference_value: value.reference_value,
            incremental_value: value.incremental_value,
            relative_value_gap: value.relative_value_gap,
            treatment_rate: value.treatment_rate,
            total_cost: value.total_cost,
            policy_standard_error: value.policy_standard_error,
            reference_standard_error: value.reference_standard_error,
            incremental_standard_error: value.incremental_standard_error,
            policy_interval_95: value.policy_interval_95.map(|bounds| (bounds[0], bounds[1])),
            incremental_interval_95: value
                .incremental_interval_95
                .map(|bounds| (bounds[0], bounds[1])),
            prediction_ownership: value.prediction_ownership.to_string(),
            propensity_min: value.propensity_min,
            propensity_max: value.propensity_max,
            uncertainty: value.uncertainty.to_string(),
            graphless_support_status: None,
            uplift_bins: value
                .uplift_bins
                .iter()
                .map(|bin| {
                    (
                        bin.rank,
                        bin.effect,
                        bin.standard_error,
                        bin.evaluation_rows,
                        bin.interval_95.map(|bounds| (bounds[0], bounds[1])),
                    )
                })
                .collect(),
            multi_action_cate: value
                .multi_action_cate
                .iter()
                .map(|point| {
                    (
                        point.group.clone(),
                        point.action.clone(),
                        point.effect,
                        point.evaluation_rows,
                        point.observed_action_rows,
                        point.observed_control_rows,
                        point.standard_error,
                        point.interval_95.map(|bounds| (bounds[0], bounds[1])),
                    )
                })
                .collect(),
            regret: value.regret.as_ref().map(|regret| {
                (
                    regret.regret,
                    (regret.interval_95[0], regret.interval_95[1]),
                    regret.candidate_values.clone(),
                    regret.contrast_standard_errors.clone(),
                    regret.selected_index,
                )
            }),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (
    outcome, assignment, actions, propensity, *, reference=None, costs=vec![0.0], reference_costs=None,
    available=None, capacity=None, budget=None, reference_capacity=None,
    reference_budget=None
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn evaluate_binary_policy(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    assignment: Vec<bool>,
    actions: Vec<bool>,
    propensity: PyReadonlyArray1<'_, f64>,
    reference: Option<Vec<bool>>,
    costs: Vec<f64>,
    reference_costs: Option<Vec<f64>>,
    available: Option<Vec<bool>>,
    capacity: Option<usize>,
    budget: Option<f64>,
    reference_capacity: Option<usize>,
    reference_budget: Option<f64>,
) -> PyResult<(f64, f64, f64, f64, f64, f64)> {
    let outcome = outcome.as_array().iter().copied().collect::<Vec<_>>();
    let propensity = propensity.as_array().iter().copied().collect::<Vec<_>>();
    let fit = detach_catch(py, move || {
        antecedent::estimate::policy_value::evaluate_binary_ipw_policy(
            &outcome,
            &antecedent::estimate::policy_value::BinaryIpwDesign {
                assignment: &assignment,
                actions: &actions,
                propensity: &propensity,
                reference: reference.as_deref(),
                costs: &costs,
                reference_costs: reference_costs.as_deref(),
                available: available.as_deref(),
            },
            &antecedent::estimate::policy_value::BinaryPolicyLimits {
                capacity,
                budget,
                reference_capacity,
                reference_budget,
            },
        )
        .map_err(crate::value_err)
    })?;
    Ok((
        fit.policy_net,
        fit.reference_net,
        fit.incremental_value,
        fit.regret,
        fit.treatment_rate,
        fit.total_cost,
    ))
}

/// Doubly robust held-out binary policy value with a paired pointwise standard error.
#[pyfunction]
#[pyo3(signature = (
    outcome, assignment, actions, propensity, mu0, mu1, *, reference=None,
    costs=vec![0.0], reference_costs=None
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn evaluate_binary_policy_doubly_robust(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    assignment: Vec<bool>,
    actions: Vec<bool>,
    propensity: PyReadonlyArray1<'_, f64>,
    mu0: PyReadonlyArray1<'_, f64>,
    mu1: PyReadonlyArray1<'_, f64>,
    reference: Option<Vec<bool>>,
    costs: Vec<f64>,
    reference_costs: Option<Vec<f64>>,
) -> PyResult<PolicyValueScalars> {
    let y = outcome.as_array().iter().copied().collect::<Vec<_>>();
    let p = propensity.as_array();
    let mu0 = mu0.as_array();
    let mu1 = mu1.as_array();
    let n = y.len();
    if n < 2 || assignment.len() != n || actions.len() != n || mu0.len() != n || mu1.len() != n {
        return Err(crate::value_err(
            "outcome, assignment, policy, and both nuisance predictions must align on at least two rows",
        ));
    }
    if p.len() != 1 && p.len() != n {
        return Err(crate::value_err("propensity must be scalar or one value per row"));
    }
    let reference = reference.unwrap_or_else(|| vec![false; n]);
    if reference.len() != n {
        return Err(crate::value_err("reference policy must match evaluation rows"));
    }
    if y.iter().chain(mu0.iter()).chain(mu1.iter()).any(|value| !value.is_finite()) {
        return Err(crate::value_err("outcomes and nuisance predictions must be finite"));
    }
    let probability = |i: usize| p[if p.len() == 1 { 0 } else { i }];
    if (0..n).any(|i| !probability(i).is_finite() || probability(i) <= 0.0 || probability(i) >= 1.0)
    {
        return Err(crate::value_err(
            "randomized treatment propensities must be strictly between zero and one",
        ));
    }
    if costs.len() != 1 && costs.len() != n {
        return Err(crate::value_err("policy costs must be scalar or one per row"));
    }
    let reference_costs = reference_costs.unwrap_or_else(|| costs.clone());
    if reference_costs.len() != 1 && reference_costs.len() != n {
        return Err(crate::value_err("reference costs must be scalar or one per row"));
    }
    if costs.iter().chain(&reference_costs).any(|cost| !cost.is_finite() || *cost < 0.0) {
        return Err(crate::value_err("policy costs must be finite and non-negative"));
    }
    let propensity = p.iter().copied().collect::<Vec<_>>();
    let (mu0, mu1) = (mu0.to_vec(), mu1.to_vec());
    let returned = detach_catch(py, move || {
        antecedent::support::raw_native::evaluate_binary_policy_doubly_robust(
            &y,
            &antecedent::estimate::policy_value::BinaryPolicyDesign {
                assignment: &assignment,
                actions: &actions,
                propensity: &propensity,
                reference: &reference,
                costs: &costs,
                reference_costs: &reference_costs,
            },
            &mu0,
            &mu1,
        )
        .map_err(crate::direct_publication::map_error(crate::value_err))
    })?;
    let scores = &returned.0;
    let policy_value = scores.policy_value;
    let reference_value = scores.reference_value;
    let incremental = scores.incremental_value;
    let policy_se = scores.policy_standard_error;
    let reference_se = scores.reference_standard_error;
    let incremental_se = scores.incremental_standard_error;
    let propensity_min = scores.propensity_min;
    let propensity_max = scores.propensity_max;
    if [
        policy_value,
        reference_value,
        incremental,
        policy_se,
        reference_se,
        incremental_se,
        propensity_min,
        propensity_max,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::value_err("doubly robust policy score overflowed finite precision"));
    }
    let scores = crate::direct_publication::capture(returned);
    Ok((
        policy_value,
        reference_value,
        incremental,
        -incremental,
        scores.treatment_rate,
        scores.total_cost,
        policy_se,
        reference_se,
        incremental_se,
        propensity_min,
        propensity_max,
    ))
}

/// Held-out multi-action policy value under known randomized action probabilities.
#[pyfunction]
#[pyo3(signature = (
    outcome, assigned, actions, probabilities, *, reference=None, costs=None, reference_costs=None,
    available=None, capacities=None, reference_capacities=None, budget=None,
    reference_budget=None
))]
#[allow(clippy::too_many_arguments)]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn evaluate_multi_action_policy(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    assigned: Vec<usize>,
    actions: Vec<usize>,
    probabilities: PyReadonlyArray2<'_, f64>,
    reference: Option<Vec<usize>>,
    costs: Option<Vec<f64>>,
    reference_costs: Option<Vec<f64>>,
    available: Option<Vec<Vec<bool>>>,
    capacities: Option<Vec<usize>>,
    reference_capacities: Option<Vec<usize>>,
    budget: Option<f64>,
    reference_budget: Option<f64>,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    let probabilities = probabilities.as_array();
    let outcome = outcome.as_array().iter().copied().collect::<Vec<_>>();
    let (probability_rows, action_count) = (probabilities.nrows(), probabilities.ncols());
    let probabilities = probabilities.iter().copied().collect::<Vec<_>>();
    let fit = detach_catch(py, move || {
        antecedent::estimate::policy_value::evaluate_multi_action_ipw_policy(
            &outcome,
            &antecedent::estimate::policy_value::MultiActionIpwDesign {
                assigned: &assigned,
                actions: &actions,
                probabilities: &probabilities,
                probability_rows,
                action_count,
                reference: reference.as_deref(),
                costs: costs.as_deref(),
                reference_costs: reference_costs.as_deref(),
                available: available.as_deref(),
            },
            &antecedent::estimate::policy_value::MultiActionLimits {
                capacities: capacities.as_deref(),
                reference_capacities: reference_capacities.as_deref(),
                budget,
                reference_budget,
            },
        )
        .map_err(crate::value_err)
    })?;
    Ok((
        fit.policy_value,
        fit.reference_value,
        fit.incremental_value,
        fit.non_control_rate,
        fit.policy_cost,
    ))
}

/// Held-out uplift by precomputed score rank bins under known randomization.
#[pyfunction]
#[allow(
    deprecated,
    reason = "the Python binding of the deprecated direct path; the Python function warns"
)]
fn uplift_by_score(
    py: Python<'_>,
    outcome: PyReadonlyArray1<'_, f64>,
    assignment: Vec<bool>,
    score_bin: Vec<usize>,
    propensity: PyReadonlyArray1<'_, f64>,
    bin_count: usize,
) -> PyResult<Vec<(usize, f64, f64, usize)>> {
    let outcome = outcome.as_array().iter().copied().collect::<Vec<_>>();
    let propensity = propensity.as_array().iter().copied().collect::<Vec<_>>();
    let bins = detach_catch(py, move || {
        antecedent::estimate::policy_value::uplift_by_score_bin(
            &outcome,
            &assignment,
            &score_bin,
            &propensity,
            bin_count,
        )
        .map_err(crate::value_err)
    })?;
    Ok(bins.into_iter().map(|bin| (bin.index, bin.effect, bin.standard_error, bin.rows)).collect())
}

/// Descending-score rank bin of every row, ties by input order.
#[pyfunction]
fn descending_score_bins(scores: PyReadonlyArray1<'_, f64>, bins: usize) -> PyResult<Vec<usize>> {
    let scores = scores.as_array().iter().copied().collect::<Vec<_>>();
    antecedent::estimate::policy_value::descending_score_bins(&scores, bins)
        .map_err(crate::value_err)
}

/// Top-`k` available rows by score, ties by input order.
///
/// `k` must be a non-negative integer; a negative or non-integer `k` is a `ValueError`. A
/// non-negative `k` too large for a machine word exceeds every row count, so it is refused as
/// any other `k` above the number of scores.
#[pyfunction]
#[pyo3(signature = (scores, k, available=None))]
fn top_k_actions(
    scores: PyReadonlyArray1<'_, f64>,
    k: &Bound<'_, PyAny>,
    available: Option<Vec<bool>>,
) -> PyResult<Vec<bool>> {
    let k = match k.extract::<usize>() {
        Ok(k) => k,
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(k.py()) => {
            if k.lt(0)? {
                return Err(crate::value_err("k must be a non-negative integer"));
            }
            usize::MAX
        }
        Err(_) => return Err(crate::value_err("k must be a non-negative integer")),
    };
    let scores = scores.as_array().iter().copied().collect::<Vec<_>>();
    antecedent::estimate::policy_value::top_k_actions(&scores, k, available.as_deref())
        .map_err(crate::value_err)
}

/// The default descending-score uplift bin count for `rows` evaluation rows.
#[pyfunction]
fn default_uplift_bin_count(rows: usize) -> usize {
    antecedent::estimate::policy_value::default_uplift_bin_count(rows)
}

/// Validate a randomized multi-action propensity matrix: every entry in `(0, 1]` and every
/// row totalling one within the engine's declaration tolerance.
#[pyfunction]
fn require_propensity_rows(rows: Vec<Vec<f64>>) -> PyResult<()> {
    if rows.iter().any(|row| {
        row.iter().any(|p| *p <= 0.0 || *p > 1.0)
            || !antecedent::estimate::assignment_row_totals_one(row)
    }) {
        return Err(crate::value_err(
            "each randomized action probability must be positive and rows must sum to one",
        ));
    }
    Ok(())
}

/// Per-row highest-score available action index; the first maximum wins.
#[pyfunction]
#[pyo3(signature = (scores, available=None))]
fn argmax_available_actions(
    scores: PyReadonlyArray2<'_, f64>,
    available: Option<Vec<Vec<bool>>>,
) -> PyResult<Vec<usize>> {
    let view = scores.as_array();
    let actions = view.ncols();
    let flat = view.iter().copied().collect::<Vec<_>>();
    let mask = available.map(|rows| rows.into_iter().flatten().collect::<Vec<_>>());
    antecedent::estimate::policy_value::argmax_available_actions(&flat, mask.as_deref(), actions)
        .map_err(crate::value_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PolicyValueSection>()?;
    module.add_class::<ContinuousDoseResponseSection>()?;
    module.add_class::<DosePolicyValueSection>()?;
    module.add_function(wrap_pyfunction!(evaluate_binary_policy, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_binary_policy_doubly_robust, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_multi_action_policy, module)?)?;
    module.add_function(wrap_pyfunction!(uplift_by_score, module)?)?;
    module.add_function(wrap_pyfunction!(descending_score_bins, module)?)?;
    module.add_function(wrap_pyfunction!(top_k_actions, module)?)?;
    module.add_function(wrap_pyfunction!(default_uplift_bin_count, module)?)?;
    module.add_function(wrap_pyfunction!(require_propensity_rows, module)?)?;
    module.add_function(wrap_pyfunction!(argmax_available_actions, module)?)?;
    Ok(())
}
