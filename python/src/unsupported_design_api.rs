//! Result sections of the observational sequential contrast and the within-period history match.
//!
//! Both sections carry the retained scores or matched pairs a consumer recomputes from, the
//! standing of the reported uncertainty, and whether the published interval meets its graphless
//! support row. The runtime calibration slot stays `not_measured`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use pyo3::prelude::*;

/// Observational two-decision contrast of two static regimes, with its cross-fit scores.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct SequentialContrastSection {
    pub active_regime: (u8, u8),
    pub control_regime: (u8, u8),
    pub contrast: f64,
    pub active_mean: f64,
    pub control_mean: f64,
    pub evaluated_rows: u64,
    pub minimum_action_probability: f64,
    pub min_probability: f64,
    pub standard_error: Option<f64>,
    pub interval: Option<(f64, f64)>,
    pub posterior_symmetric_interval: Option<(f64, f64)>,
    pub coverage: f64,
    pub active_scores: Vec<f64>,
    pub control_scores: Vec<f64>,
    pub contrast_scores: Vec<f64>,
    pub uncertainty: String,
    pub supported: bool,
    pub fits_computed: u64,
    pub fits_reused: u64,
}

impl From<&antecedent::SequentialContrastEstimate> for SequentialContrastSection {
    fn from(value: &antecedent::SequentialContrastEstimate) -> Self {
        Self {
            active_regime: (value.active_regime[0], value.active_regime[1]),
            control_regime: (value.control_regime[0], value.control_regime[1]),
            contrast: value.contrast,
            active_mean: value.active_mean,
            control_mean: value.control_mean,
            evaluated_rows: value.evaluated_rows,
            minimum_action_probability: value.minimum_action_probability,
            min_probability: value.min_probability,
            standard_error: value.standard_error,
            interval: value.interval.map(|bounds| (bounds[0], bounds[1])),
            posterior_symmetric_interval: value.posterior_symmetric_interval.map(Into::into),
            coverage: value.coverage,
            active_scores: value.active_scores.to_vec(),
            control_scores: value.control_scores.to_vec(),
            contrast_scores: value.contrast_scores.to_vec(),
            uncertainty: value.uncertainty.to_string(),
            // Set by the caller from the result's support-row diagnostic.
            supported: false,
            fits_computed: value.fits_computed,
            fits_reused: value.fits_reused,
        }
    }
}

/// Within-period history-matched contrast with its matched pairs.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct HistoryMatchSection {
    pub contrast: f64,
    pub standard_error: Option<f64>,
    pub weight_total: f64,
    pub matched_queries: Vec<usize>,
    pub matched_donors: Vec<usize>,
    pub differences: Vec<f64>,
    pub pair_weights: Vec<f64>,
    pub query_variances: Vec<f64>,
    pub donor_variances: Vec<f64>,
    pub unmatched_treated: Vec<usize>,
    pub periods_matched: usize,
    pub pair_periods: Vec<i64>,
    pub serial_bandwidth: usize,
    pub serial_standard_error: Option<f64>,
    pub interval_lower: Option<f64>,
    pub interval_upper: Option<f64>,
    pub caliper: Option<f64>,
    pub uncertainty: String,
    pub supported: bool,
}

impl From<&antecedent::HistoryMatchEstimate> for HistoryMatchSection {
    fn from(value: &antecedent::HistoryMatchEstimate) -> Self {
        Self {
            contrast: value.contrast,
            standard_error: value.standard_error,
            weight_total: value.weight_total,
            matched_queries: value.matched_queries.to_vec(),
            matched_donors: value.matched_donors.to_vec(),
            differences: value.differences.to_vec(),
            pair_weights: value.pair_weights.to_vec(),
            query_variances: value.query_variances.to_vec(),
            donor_variances: value.donor_variances.to_vec(),
            unmatched_treated: value.unmatched_treated.to_vec(),
            periods_matched: value.periods_matched,
            pair_periods: value.pair_periods.to_vec(),
            serial_bandwidth: value.serial_bandwidth,
            serial_standard_error: value.serial_standard_error,
            interval_lower: value.interval_lower,
            interval_upper: value.interval_upper,
            caliper: value.caliper,
            uncertainty: value.uncertainty.to_string(),
            // Set by the caller from the result's support-row diagnostic.
            supported: false,
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SequentialContrastSection>()?;
    m.add_class::<HistoryMatchSection>()
}
