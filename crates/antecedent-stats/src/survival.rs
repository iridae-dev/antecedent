//! Native risk-set summaries for randomized survival outcomes.
//!
//! These point estimators consume an already identified randomized contrast.
//! Independent censoring and entry are scientific assumptions supplied by the
//! query; this module cannot verify them from observed follow-up.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_core::splitmix64;

mod conditional_observation;
mod counts;
use counts::CountDraws;

pub use conditional_observation::{
    ConditionalObservationEstimate, ConditionalObservationRows, STRATIFIED_CENSORING_BAND,
    STRATIFIED_CENSORING_PROVENANCE, standardized_conditional_survival,
};

/// Convert a numeric survival event code without rounding or saturating it.
/// Code zero means censoring.
#[doc(hidden)]
#[must_use]
#[allow(clippy::cast_possible_truncation, reason = "validated finite integral code in i64 range")]
pub fn survival_event_code(value: f64) -> Option<i64> {
    // i64::MAX rounds up to 2^63 in f64. That boundary is excluded.
    (value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value < i64::MAX as f64)
        .then_some(value as i64)
}

/// Outcome summarized over randomized treatment arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurvivalEndpoint {
    /// Kaplan–Meier survival and restricted mean survival time.
    Survival,
    /// Aalen–Johansen cumulative incidence for one event cause.
    CumulativeIncidence {
        /// Positive event-cause code whose incidence is requested.
        target_cause: i64,
    },
}

/// Subject rows of a randomized survival evaluation, aligned by row.
///
/// Event code zero means censoring.
#[derive(Clone, Copy, Debug)]
pub struct SurvivalRows<'a> {
    /// Follow-up time per subject.
    pub duration: &'a [f64],
    /// Event cause per subject (zero is censored).
    pub event_code: &'a [i64],
    /// Randomized arm per subject.
    pub treated: &'a [bool],
    /// Left-truncation (delayed-entry) time per subject, when entry is delayed.
    pub delayed_entry: Option<&'a [f64]>,
}

/// A caller-supplied subject-specific censoring survival grid, known independently of
/// the outcomes it weights.
#[derive(Clone, Copy, Debug)]
pub struct KnownCensoring<'a> {
    /// Increasing time grid from zero through the restriction horizon.
    pub times: &'a [f64],
    /// Row-major left-limit censoring survival `G(t−) = P(C >= t)`, one value per
    /// subject and grid time. Events take priority over censoring at tied times.
    pub survival: &'a [f64],
    /// Declared positivity floor the survival values must stay above.
    pub minimum_probability: f64,
}

/// Arm curves on one event-time grid and, for survival, restricted means.
#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedSurvivalSummary {
    /// Event-time grid, including time zero and the restriction horizon.
    pub times: Vec<f64>,
    /// Control-arm survival or target-cause cumulative incidence.
    pub control: Vec<f64>,
    /// Treated-arm survival or target-cause cumulative incidence.
    pub treated: Vec<f64>,
    /// Control restricted mean survival time, absent for cumulative incidence.
    pub rmst_control: Option<f64>,
    /// Treated restricted mean survival time, absent for cumulative incidence.
    pub rmst_treated: Option<f64>,
    /// Smallest positive risk set at an observed event time in either arm.
    pub minimum_event_risk_set: Option<usize>,
    /// Smallest positive event risk set by control and treated arm.
    pub minimum_event_risk_set_by_arm: [Option<usize>; 2],
}

/// Pointwise, percentile subject-bootstrap intervals for the randomized contrasts.
///
/// The two treatment arms are resampled separately. A caller-supplied censoring
/// grid is held fixed with each subject: its nuisance function is not refitted.
/// These intervals do not cover the entire curve simultaneously.
#[derive(Clone, Debug, PartialEq)]
pub struct SurvivalBootstrapIntervals {
    /// RMST treatment minus control interval, for a survival endpoint.
    pub rmst_difference: Option<[f64; 2]>,
    /// Treatment minus control curve at the restriction horizon. This is a
    /// survival difference or a target-cause cumulative-incidence difference.
    pub difference_at_tau: [f64; 2],
    /// Requested number of subject-bootstrap replicates.
    pub replicates_requested: u32,
    /// Replicates meeting the original estimator's support contract.
    pub replicates_ok: u32,
}

/// Simultaneous 95% band for the randomized treatment-minus-control curve.
///
/// The band is evaluated on the observed event-time grid, including zero and
/// the requested horizon. Its common radius comes from the 95th percentile
/// of bootstrap suprema of centered curve differences. The admitted designs
/// use independent randomized subjects and may include delayed entry with
/// unweighted risk sets or fixed known censoring survival.
#[derive(Clone, Debug, PartialEq)]
pub struct SurvivalDifferenceBand {
    /// Observed event-time grid used to evaluate every bootstrap curve.
    pub times: Vec<f64>,
    /// Estimated treatment-minus-control curve on that grid.
    pub difference: Vec<f64>,
    /// Simultaneous lower endpoints aligned with `times`.
    pub lower: Vec<f64>,
    /// Simultaneous upper endpoints aligned with `times`.
    pub upper: Vec<f64>,
    /// Bootstrap draws whose estimator satisfied the support contract.
    pub replicates_ok: u32,
    /// Smallest arm risk set at the horizon, for bands with delayed entry.
    pub minimum_horizon_risk_set: Option<usize>,
}

/// Minimum event-time and horizon risk-set size for delayed-entry bands.
pub const DELAYED_ENTRY_BAND_MIN_RISK_SET: usize = 25;
/// Minimum requested draws that enter a whole-grid survival band design.
pub const SURVIVAL_BAND_MIN_REPLICATES: u32 = 399;
/// Fewest valid draws from which a subject-stratified pointwise bootstrap interval is
/// published. A fixed design choice: 199 draws leave about five in each tail of a 95%
/// percentile interval. No coverage record in this crate measures the count.
pub const SURVIVAL_POINTWISE_MIN_REPLICATES: u32 = 199;
/// A survival bootstrap loses at most one requested draw in this many to lost support (a loss
/// share of 10%) before its interval is refused. A fixed design choice, not a measured one.
pub const SURVIVAL_BOOTSTRAP_LOSS_DIVISOR: u32 = 10;

/// Whether `ok` valid draws of `requested` keep the survival bootstrap's loss share within its
/// bound.
#[must_use]
pub const fn survival_bootstrap_loss_ok(ok: u32, requested: u32) -> bool {
    ok >= requested.saturating_sub(requested / SURVIVAL_BOOTSTRAP_LOSS_DIVISOR)
}

/// Smallest observed arm risk set at the horizon under strict delayed entry.
///
/// Returns `None` when the sample has no delayed-entry column.
#[must_use]
pub fn delayed_entry_horizon_risk_set(rows: &SurvivalRows<'_>, tau: f64) -> Option<usize> {
    let entry = rows.delayed_entry?;
    let mut counts = [0_usize; 2];
    for ((&duration, &entered), &treated) in rows.duration.iter().zip(entry).zip(rows.treated) {
        if entered < tau && duration >= tau {
            counts[usize::from(treated)] += 1;
        }
    }
    counts.into_iter().min()
}
/// Minimum observed subjects per arm for a delayed-entry band with marginal or fixed-G observation.
#[must_use]
pub const fn delayed_entry_band_min_arm(fixed_known_censoring: bool) -> usize {
    if fixed_known_censoring { 200 } else { 160 }
}

/// Visit each within-arm bootstrap draw in arm order, advancing the caller's stream once per draw.
#[doc(hidden)]
pub fn for_each_resampled_subject(
    arms: &[Vec<usize>; 2],
    rng: &mut u64,
    mut visit: impl FnMut(usize, bool),
) {
    for (arm_index, arm) in arms.iter().enumerate() {
        for _ in 0..arm.len() {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "u64 PRNG output is reduced modulo arm length to a valid index"
            )]
            let i = arm[(splitmix64(rng) as usize) % arm.len()];
            visit(i, arm_index == 1);
        }
    }
}

/// Build a simultaneous curve-difference band by subject resampling within arms.
///
/// At least 80 subjects per arm and 399 valid replicates are required. The
/// pointwise scalar intervals remain a separate construction with their own
/// support and calibration.
pub fn randomized_survival_bootstrap_difference_band(
    duration: &[f64],
    event_code: &[i64],
    treated: &[bool],
    tau: f64,
    endpoint: SurvivalEndpoint,
    replicates: u32,
    seed: u64,
) -> Result<SurvivalDifferenceBand, &'static str> {
    randomized_survival_bootstrap_difference_band_with_observation(
        &SurvivalRows { duration, event_code, treated, delayed_entry: None },
        None,
        tau,
        endpoint,
        replicates,
        seed,
        || false,
    )
}

/// Simultaneous subject-resampled difference band on the observed analysis grid.
///
/// Delayed-entry bands carry entry times and any fixed known censoring probabilities
/// together with each subject in every resample. Both observed arms need at least
/// 25 at-risk subjects through the horizon and every observed event risk set must
/// meet the same threshold. The original unweighted no-entry design keeps its
/// existing admission rule.
///
/// # Errors
///
/// The observed design or its bootstrap draws cannot support the band, or the caller cancels.
pub fn randomized_survival_bootstrap_difference_band_with_observation(
    rows: &SurvivalRows<'_>,
    known_censoring: Option<&KnownCensoring<'_>>,
    tau: f64,
    endpoint: SurvivalEndpoint,
    replicates: u32,
    seed: u64,
    cancelled: impl Fn() -> bool,
) -> Result<SurvivalDifferenceBand, &'static str> {
    let SurvivalRows { duration, event_code, delayed_entry, .. } = *rows;
    if replicates < SURVIVAL_BAND_MIN_REPLICATES {
        return Err("survival simultaneous band requires at least 399 replicates");
    }
    let arms = band_arms(rows, known_censoring, &cancelled)?;
    let summarize =
        |sample: &SurvivalRows<'_>, censoring: Option<&KnownCensoring<'_>>| match censoring {
            Some(known) => randomized_survival_ipcw_summary(sample, known, tau, endpoint)
                .map(|(summary, _)| summary),
            None => randomized_survival_summary(sample, tau, endpoint),
        };
    let original = summarize(rows, known_censoring)?;
    let minimum_horizon_risk_set = delayed_entry_horizon_risk_set(rows, tau);
    if let Some(entry) = delayed_entry
        && (original.minimum_event_risk_set.is_none()
            || !band_grid_has_risk_sets(
                rows,
                entry,
                &original.times,
                DELAYED_ENTRY_BAND_MIN_RISK_SET,
            ))
    {
        return Err(
            "simultaneous survival band with delayed entry requires 25 at-risk subjects through each observed event and the horizon",
        );
    }
    let difference = original
        .treated
        .iter()
        .zip(&original.control)
        .map(|(active, control)| active - control)
        .collect::<Vec<_>>();
    let mut rng = seed ^ 0x7D0C_0B41_5752_5A3D;
    let mut suprema = Vec::with_capacity(replicates as usize);
    let mut counts = if known_censoring.is_none() {
        CountDraws::new(rows, &original.times, endpoint)
    } else {
        None
    };
    let weights = known_censoring.map(|known| BootstrapWeights::new(rows, known));
    // One set of resample buffers serves every replicate; each is emptied before it is refilled.
    let mut d = Vec::with_capacity(duration.len());
    let mut e = Vec::with_capacity(duration.len());
    // Stratified draws always emit control subjects first.
    let a: Vec<_> = (0..duration.len()).map(|i| i >= arms[0].len()).collect();
    let mut left = delayed_entry.map(|_| Vec::with_capacity(duration.len()));
    let mut indices = Vec::with_capacity(duration.len());
    for _ in 0..replicates {
        if cancelled() {
            return Err("survival simultaneous band was cancelled");
        }
        if let Some(plan) = &mut counts {
            if let Some(draw) = plan.sample(&arms, &mut rng, Some(&difference)) {
                suprema.push(draw.supremum);
            }
            continue;
        }
        d.clear();
        e.clear();
        if let Some(out) = &mut left {
            out.clear();
        }
        indices.clear();
        for_each_resampled_subject(&arms, &mut rng, |i, _| {
            d.push(duration[i]);
            e.push(event_code[i]);
            if let (Some(entry), Some(out)) = (delayed_entry, &mut left) {
                out.push(entry[i]);
            }
            if weights.is_some() {
                indices.push(i);
            }
        });
        let rows = SurvivalRows {
            duration: &d,
            event_code: &e,
            treated: &a,
            delayed_entry: left.as_deref(),
        };
        let estimate = match known_censoring.zip(weights.as_ref()) {
            Some((known, w)) => ipcw_curve(&rows, known, tau, endpoint, Some((w, &indices))),
            None => randomized_survival_summary(&rows, tau, endpoint),
        };
        let Ok(sample) = estimate else {
            continue;
        };
        if let Some(entry) = &left
            && !sampled_grid_supported(&d, entry, arms[0].len(), &original.times)
        {
            continue;
        }
        suprema.push(band_supremum(&original.times, &difference, &sample));
    }
    let ok = bootstrap_support_count(
        suprema.len(),
        replicates,
        SURVIVAL_BAND_MIN_REPLICATES,
        "too many survival band draws",
        "survival simultaneous band lost more than 10% of subject draws to support failures",
    )?;
    let (lower, upper) = supremum_endpoints(&difference, &mut suprema);
    Ok(SurvivalDifferenceBand {
        times: original.times,
        difference,
        lower,
        upper,
        replicates_ok: ok,
        minimum_horizon_risk_set,
    })
}

fn band_arms(
    rows: &SurvivalRows<'_>,
    known_censoring: Option<&KnownCensoring<'_>>,
    cancelled: &dyn Fn() -> bool,
) -> Result<[Vec<usize>; 2], &'static str> {
    let SurvivalRows { duration, event_code, treated, delayed_entry } = *rows;
    if duration.len() != event_code.len()
        || duration.len() != treated.len()
        || delayed_entry.is_some_and(|entry| entry.len() != duration.len())
    {
        return Err("survival band subject arrays must be row-aligned");
    }
    if known_censoring.is_some() && delayed_entry.is_none() {
        return Err(
            "simultaneous survival band with fixed censoring weights requires delayed entry",
        );
    }
    if cancelled() {
        return Err("survival simultaneous band was cancelled");
    }
    let arms = [false, true].map(|arm| {
        treated.iter().enumerate().filter_map(|(i, &a)| (a == arm).then_some(i)).collect::<Vec<_>>()
    });
    let minimum_arm = if delayed_entry.is_some() {
        delayed_entry_band_min_arm(known_censoring.is_some())
    } else {
        80
    };
    if arms.iter().any(|arm| arm.len() < minimum_arm) {
        if delayed_entry.is_some() {
            return Err(
                "simultaneous survival band with delayed entry has insufficient subjects in an arm",
            );
        }
        return Err(
            "survival simultaneous band requires at least 80 subjects in each randomized arm",
        );
    }
    Ok(arms)
}

fn band_supremum(times: &[f64], difference: &[f64], sample: &RandomizedSurvivalSummary) -> f64 {
    times
        .iter()
        .zip(difference)
        .map(|(&time, &point)| {
            let position = sample.times.partition_point(|event_time| *event_time <= time);
            let j = position.saturating_sub(1);
            (sample.treated[j] - sample.control[j] - point).abs()
        })
        .fold(0.0_f64, f64::max)
}

fn band_grid_has_risk_sets(
    rows: &SurvivalRows<'_>,
    entry: &[f64],
    grid: &[f64],
    minimum_at_risk: usize,
) -> bool {
    grid.iter().skip(1).all(|&time| {
        let mut counts = [0; 2];
        for ((&duration, &left), &treated) in rows.duration.iter().zip(entry).zip(rows.treated) {
            if left < time && time <= duration {
                counts[usize::from(treated)] += 1;
            }
        }
        counts.into_iter().all(|count| count >= minimum_at_risk)
    })
}

// Resampling emits each arm contiguously. One witness per arm suffices for
// each grid point, and the same subject can cover several successive points.
fn sampled_grid_supported(duration: &[f64], entry: &[f64], split: usize, grid: &[f64]) -> bool {
    [0..split, split..duration.len()].into_iter().all(|arm| {
        let mut witness = arm.start;
        grid.iter().skip(1).all(|&time| {
            let covers = |i: usize| entry[i] < time && time <= duration[i];
            if !covers(witness) {
                let Some(i) = arm.clone().find(|&i| covers(i)) else { return false };
                witness = i;
            }
            true
        })
    })
}

fn supremum_endpoints(difference: &[f64], suprema: &mut [f64]) -> (Vec<f64>, Vec<f64>) {
    suprema.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ceil of a positive quantile position yields a small nonnegative rank index"
    )]
    let index = ((suprema.len() as f64 + 1.0) * 0.95).ceil() as usize;
    let radius = suprema[index.saturating_sub(1).min(suprema.len() - 1)];
    let lower = difference.iter().map(|point| (point - radius).max(-1.0)).collect();
    let upper = difference.iter().map(|point| (point + radius).min(1.0)).collect();
    (lower, upper)
}

/// Resample individual subjects within randomized arms and recompute the
/// complete product-limit or Aalen-Johansen estimator on each draw.
///
/// A replicate that loses required cause or horizon support is omitted. At
/// least 90% of requested draws and at least 199 valid draws are required for
/// a two-sided 95% interval; otherwise the interval is refused. The resampling
/// seed is an explicit input so results are independent of execution threads.
pub fn randomized_survival_bootstrap_intervals(
    rows: &SurvivalRows<'_>,
    known_censoring: Option<&KnownCensoring<'_>>,
    tau: f64,
    endpoint: SurvivalEndpoint,
    replicates: u32,
    seed: u64,
) -> Result<SurvivalBootstrapIntervals, &'static str> {
    randomized_survival_bootstrap_intervals_controlled(
        rows,
        known_censoring,
        tau,
        endpoint,
        replicates,
        seed,
        || false,
    )
}

/// The subject bootstrap with a cancellation checkpoint before every replicate.
///
/// # Errors
///
/// Refuses unsupported input or a cancelled calculation.
#[doc(hidden)]
pub fn randomized_survival_bootstrap_intervals_controlled(
    rows: &SurvivalRows<'_>,
    known_censoring: Option<&KnownCensoring<'_>>,
    tau: f64,
    endpoint: SurvivalEndpoint,
    replicates: u32,
    seed: u64,
    cancelled: impl Fn() -> bool,
) -> Result<SurvivalBootstrapIntervals, &'static str> {
    let SurvivalRows { duration, event_code, treated, delayed_entry } = *rows;
    if replicates < SURVIVAL_POINTWISE_MIN_REPLICATES {
        return Err("survival pointwise bootstrap requires at least 199 replicates");
    }
    if duration.len() != event_code.len()
        || duration.len() != treated.len()
        || delayed_entry.is_some_and(|entry| entry.len() != duration.len())
        || known_censoring.is_some_and(|known| {
            known.survival.len() != duration.len().saturating_mul(known.times.len())
        })
    {
        return Err("survival bootstrap subject arrays must be row-aligned");
    }
    let arms = [false, true].map(|arm| {
        treated.iter().enumerate().filter_map(|(i, &a)| (a == arm).then_some(i)).collect::<Vec<_>>()
    });
    if arms.iter().any(|arm| arm.len() < 8) {
        return Err("survival bootstrap requires at least eight subjects in each randomized arm");
    }
    // Keep per-draw validation for malformed source rows. Some draws may omit them.
    let validated =
        known_censoring.is_some_and(|known| validate_ipcw_grid(rows, known, tau, endpoint).is_ok());
    let mut counts = if known_censoring.is_none() {
        randomized_survival_summary(rows, tau, endpoint)
            .ok()
            .and_then(|summary| CountDraws::new(rows, &summary.times, endpoint))
    } else {
        None
    };
    let grid_width = known_censoring.map_or(0, |known| known.times.len());
    let mut rng = seed ^ 0x8BB8_E832_F975_6D5D;
    let mut draws_rmst = Vec::with_capacity(replicates as usize);
    let mut draws_tau = Vec::with_capacity(replicates as usize);
    // One set of resample buffers serves every replicate; each is emptied before it is refilled.
    let mut d = Vec::with_capacity(duration.len());
    let mut e = Vec::with_capacity(duration.len());
    // Stratified draws always emit control subjects first.
    let a: Vec<_> = (0..duration.len()).map(|i| i >= arms[0].len()).collect();
    let mut left = delayed_entry.map(|_| Vec::with_capacity(duration.len()));
    let weights =
        known_censoring.filter(|_| validated).map(|known| BootstrapWeights::new(rows, known));
    let mut indices = Vec::with_capacity(duration.len());
    let mut g = known_censoring
        .filter(|_| !validated)
        .map(|_| Vec::with_capacity(duration.len() * grid_width));
    for _ in 0..replicates {
        if cancelled() {
            return Err("survival subject bootstrap was cancelled");
        }
        if let Some(plan) = &mut counts {
            if let Some(draw) = plan.sample(&arms, &mut rng, None) {
                draws_tau.push(draw.horizon);
                if endpoint == SurvivalEndpoint::Survival {
                    draws_rmst.push(draw.rmst);
                }
            }
            continue;
        }
        d.clear();
        e.clear();
        if let Some(out) = &mut left {
            out.clear();
        }
        indices.clear();
        if let Some(out) = &mut g {
            out.clear();
        }
        for_each_resampled_subject(&arms, &mut rng, |i, _| {
            d.push(duration[i]);
            e.push(event_code[i]);
            if let (Some(source), Some(out)) = (delayed_entry, left.as_mut()) {
                out.push(source[i]);
            }
            if weights.is_some() {
                indices.push(i);
            }
            if let (Some(known), Some(out)) = (known_censoring, g.as_mut()) {
                out.extend_from_slice(&known.survival[i * grid_width..(i + 1) * grid_width]);
            }
        });
        let replicate = SurvivalRows {
            duration: &d,
            event_code: &e,
            treated: &a,
            delayed_entry: left.as_deref(),
        };
        let estimate = match known_censoring {
            Some(known) => {
                let sampled = KnownCensoring { survival: g.as_deref().unwrap_or(&[]), ..*known };
                if let Some(w) = &weights {
                    ipcw_curve(&replicate, known, tau, endpoint, Some((w, &indices)))
                } else {
                    randomized_survival_ipcw_summary(&replicate, &sampled, tau, endpoint)
                        .map(|(summary, _)| summary)
                }
            }
            None => randomized_survival_summary(&replicate, tau, endpoint),
        };
        let Ok(estimate) = estimate else { continue };
        let last = estimate.treated.last().zip(estimate.control.last());
        if let Some((&treated_tau, &control_tau)) = last {
            draws_tau.push(treated_tau - control_tau);
            if let (Some(t), Some(c)) = (estimate.rmst_treated, estimate.rmst_control) {
                draws_rmst.push(t - c);
            }
        }
    }
    let ok = bootstrap_support_count(
        draws_tau.len(),
        replicates,
        SURVIVAL_POINTWISE_MIN_REPLICATES,
        "too many survival bootstrap draws",
        "survival bootstrap lost more than 10% of subject draws to support failures",
    )?;
    if endpoint == SurvivalEndpoint::Survival && draws_rmst.len() != draws_tau.len() {
        return Err("survival bootstrap lost RMST estimates");
    }
    Ok(SurvivalBootstrapIntervals {
        rmst_difference: (endpoint == SurvivalEndpoint::Survival)
            .then(|| percentile_95(&mut draws_rmst)),
        difference_at_tau: percentile_95(&mut draws_tau),
        replicates_requested: replicates,
        replicates_ok: ok,
    })
}

/// The 95% bootstrap percentile interval of `draws`: type-7 quantiles at 2.5% and 97.5%,
/// the crate's rule for resampling percentiles (`statistical_transport::percentile_interval`).
#[doc(hidden)]
pub fn percentile_95(draws: &mut [f64]) -> [f64; 2] {
    draws.sort_by(f64::total_cmp);
    let (lower, upper) =
        crate::equal_tail_interval_sorted(draws, 0.95, crate::QuantileRule::Interpolated);
    [lower, upper]
}

/// Apply the survival bootstrap's minimum count and maximum support-loss policy.
#[doc(hidden)]
pub fn bootstrap_support_count(
    draws: usize,
    requested: u32,
    minimum: u32,
    overflow_error: &'static str,
    support_error: &'static str,
) -> Result<u32, &'static str> {
    let ok = u32::try_from(draws).map_err(|_| overflow_error)?;
    if ok < minimum || !survival_bootstrap_loss_ok(ok, requested) {
        return Err(support_error);
    }
    Ok(ok)
}

/// Compute randomized arm curves with optional left truncation.
///
/// Event code zero means censoring. `Survival` accepts only codes zero and one;
/// cumulative incidence requires at least two observed positive causes. All
/// observations must have follow-up to a common `tau` in each arm. No interval
/// is constructed by this kernel.
pub fn randomized_survival_summary(
    rows: &SurvivalRows<'_>,
    tau: f64,
    endpoint: SurvivalEndpoint,
) -> Result<RandomizedSurvivalSummary, &'static str> {
    let SurvivalRows { duration, event_code, treated, delayed_entry } = *rows;
    let n = duration.len();
    if n == 0
        || event_code.len() != n
        || treated.len() != n
        || delayed_entry.is_some_and(|entry| entry.len() != n)
    {
        return Err("duration, event, treatment, and entry must have equal nonzero length");
    }
    if !tau.is_finite() || tau <= 0.0 {
        return Err("tau must be finite and positive");
    }
    if duration.iter().any(|&time| !time.is_finite() || time < 0.0) {
        return Err("durations must be finite and nonnegative");
    }
    if let Some(entry) = delayed_entry
        && entry
            .iter()
            .zip(duration)
            .any(|(&left, &right)| !left.is_finite() || left < 0.0 || left >= right)
    {
        return Err("entry times must be finite, nonnegative, and earlier than exit");
    }
    match endpoint {
        SurvivalEndpoint::Survival => {
            if event_code.iter().any(|&code| code != 0 && code != 1) {
                return Err("survival events must be encoded as zero or one");
            }
        }
        SurvivalEndpoint::CumulativeIncidence { target_cause } => {
            if target_cause <= 0 || event_code.iter().any(|&code| code < 0) {
                return Err("event causes must be nonnegative and target cause positive");
            }
            let causes: BTreeSet<i64> =
                event_code.iter().copied().filter(|&code| code > 0).collect();
            if causes.len() < 2 || !causes.contains(&target_cause) {
                return Err(
                    "cumulative incidence requires two observed causes including the target",
                );
            }
        }
    }
    for arm in [false, true] {
        let rows: Vec<usize> = treated
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value == arm).then_some(index))
            .collect();
        if rows.is_empty() {
            return Err("both randomized arms require observed units");
        }
        if rows.iter().all(|&index| duration[index] < tau) {
            return Err("tau exceeds observed follow-up in one arm");
        }
        if let Some(entry) = delayed_entry
            && rows.iter().all(|&index| entry[index] != 0.0)
        {
            return Err("RMST or incidence from zero requires a time-zero entrant in each arm");
        }
    }

    let control = arm_curve(duration, event_code, treated, false, delayed_entry, tau, endpoint)?;
    let active = arm_curve(duration, event_code, treated, true, delayed_entry, tau, endpoint)?;
    let mut times = control.0.clone();
    times.extend(active.0.iter().copied());
    times.push(tau);
    times.sort_by(f64::total_cmp);
    times.dedup();
    let align = |arm_times: &[f64], values: &[f64]| -> Vec<f64> {
        times
            .iter()
            .map(|&time| {
                let position = arm_times.partition_point(|&event_time| event_time <= time);
                values[position.saturating_sub(1)]
            })
            .collect()
    };
    Ok(RandomizedSurvivalSummary {
        control: align(&control.0, &control.1),
        treated: align(&active.0, &active.1),
        times,
        rmst_control: control.2,
        rmst_treated: active.2,
        minimum_event_risk_set: control.3.into_iter().chain(active.3).min(),
        minimum_event_risk_set_by_arm: [control.3, active.3],
    })
}

/// The first defect found in a supplied censoring survival grid.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CensoringSurvivalDefect {
    /// A value is below the declared positivity floor.
    BelowPositivityFloor {
        /// The smallest value found, over the whole grid.
        minimum: f64,
        /// The declared positivity floor.
        floor: f64,
    },
    /// A value is not finite or exceeds one.
    OutsideUnitInterval,
    /// A row does not start at one.
    NotStartingAtOne,
    /// A row increases along the grid.
    NotNonincreasing,
}

impl CensoringSurvivalDefect {
    /// A fixed description of the defect.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::BelowPositivityFloor { .. } => {
                "censoring survival values violate the declared positivity floor"
            }
            Self::OutsideUnitInterval => "censoring survival values must be finite and at most one",
            Self::NotStartingAtOne => "censoring survival rows must start at one",
            Self::NotNonincreasing => "censoring survival rows must be nonincreasing",
        }
    }
}

/// Check a row-major censoring survival grid and return its smallest value.
///
/// Each row of `width` values must stay within `[minimum_probability, 1]`, start at one and not
/// increase. The checks run row by row in that order, so a value below the floor is reported
/// before a row that fails to start at one.
///
/// # Errors
///
/// Returns the first defect found. A grid with no rows or a zero `width` has none.
pub fn validate_censoring_survival(
    survival: &[f64],
    width: usize,
    minimum_probability: f64,
) -> Result<f64, CensoringSurvivalDefect> {
    let mut minimum_g = 1.0_f64;
    if width == 0 {
        return Ok(minimum_g);
    }
    for row in survival.chunks_exact(width) {
        if row.iter().any(|value| !value.is_finite() || *value > 1.0) {
            return Err(CensoringSurvivalDefect::OutsideUnitInterval);
        }
        if row.iter().any(|value| *value < minimum_probability) {
            let minimum = survival.iter().copied().fold(f64::INFINITY, f64::min);
            return Err(CensoringSurvivalDefect::BelowPositivityFloor {
                minimum,
                floor: minimum_probability,
            });
        }
        if (row[0] - 1.0).abs() > 1e-10 {
            return Err(CensoringSurvivalDefect::NotStartingAtOne);
        }
        if row.windows(2).any(|pair| pair[1] > pair[0] + 1e-10) {
            return Err(CensoringSurvivalDefect::NotNonincreasing);
        }
        minimum_g = minimum_g.min(row.iter().copied().fold(1.0_f64, f64::min));
    }
    Ok(minimum_g)
}

/// Evaluate arm curves with a caller supplied, subject-specific censoring survival grid.
///
/// [`KnownCensoring::survival`] is row-major with one value per subject and time;
/// each value is `P(C >= t)` so subjects censored at `t` remain in the event risk set.
/// The probabilities must be known independently of the outcomes used here; this
/// point kernel does not fit or verify a censoring model. No interval is
/// constructed by this function. Optional marginally independent left entry
/// ([`SurvivalRows::delayed_entry`]) and censoring probabilities remain attached
/// to their subject in a subject-resampling interval; conditional or informative
/// entry is not adjusted.
///
/// # Errors
///
/// Returns an error for misaligned rows or times, invalid event codes, absent
/// arm support through `tau`, or censoring probabilities that violate the
/// declared positivity and monotonicity contract.
#[allow(
    clippy::too_many_lines,
    reason = "validate the rows, then per arm build the censoring-weighted curve and risk-set diagnostics that the contrast reads"
)]
pub fn randomized_survival_ipcw_summary(
    rows: &SurvivalRows<'_>,
    censoring: &KnownCensoring<'_>,
    tau: f64,
    endpoint: SurvivalEndpoint,
) -> Result<(RandomizedSurvivalSummary, f64), &'static str> {
    let minimum = validate_ipcw_grid(rows, censoring, tau, endpoint)?;
    ipcw_curve(rows, censoring, tau, endpoint, None).map(|summary| (summary, minimum))
}

// Fixed censoring probabilities and row-local conditions survive resampling.
// A draw can still lose a cause, a time-zero entrant or horizon support.
fn validate_ipcw_grid(
    rows: &SurvivalRows<'_>,
    censoring: &KnownCensoring<'_>,
    tau: f64,
    endpoint: SurvivalEndpoint,
) -> Result<f64, &'static str> {
    let SurvivalRows { duration, event_code, treated, delayed_entry } = *rows;
    let KnownCensoring { times, survival: censoring_survival, minimum_probability } = *censoring;
    let n = duration.len();
    let m = times.len();
    if n == 0
        || event_code.len() != n
        || treated.len() != n
        || delayed_entry.is_some_and(|entry| entry.len() != n)
        || m < 2
        || censoring_survival.len()
            != n.checked_mul(m).ok_or("censoring grid dimensions overflow")?
    {
        return Err(
            "duration, event, treatment, and censoring grid must have aligned nonzero rows",
        );
    }
    if !tau.is_finite()
        || tau <= 0.0
        || !minimum_probability.is_finite()
        || minimum_probability <= 0.0
        || minimum_probability > 1.0
    {
        return Err("tau and censoring positivity floor must be finite and positive");
    }
    if times[0] != 0.0
        || (times[m - 1] - tau).abs() > 1e-10
        || times.iter().any(|time| !time.is_finite())
        || times.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err("censoring times must increase from zero through tau");
    }
    if duration.iter().any(|time| !time.is_finite() || *time < 0.0)
        || duration.iter().any(|&time| {
            time <= tau && times.binary_search_by(|grid| grid.total_cmp(&time)).is_err()
        })
    {
        return Err("durations must be finite and represented on the censoring grid through tau");
    }
    if delayed_entry.is_some_and(|entry| {
        entry
            .iter()
            .zip(duration)
            .any(|(&left, &right)| !left.is_finite() || left < 0.0 || left >= right)
    }) {
        return Err("entry times must be finite, nonnegative, and earlier than exit");
    }
    match endpoint {
        SurvivalEndpoint::Survival if event_code.iter().any(|code| *code != 0 && *code != 1) => {
            return Err("survival events must be encoded as zero or one");
        }
        SurvivalEndpoint::CumulativeIncidence { target_cause } => {
            let causes: BTreeSet<i64> =
                event_code.iter().copied().filter(|code| *code > 0).collect();
            if target_cause <= 0
                || event_code.iter().any(|code| *code < 0)
                || causes.len() < 2
                || !causes.contains(&target_cause)
            {
                return Err(
                    "cumulative incidence requires two observed causes including the positive target",
                );
            }
        }
        SurvivalEndpoint::Survival => {}
    }
    validate_censoring_survival(censoring_survival, m, minimum_probability)
        .map_err(CensoringSurvivalDefect::message)
}

// Keep each time slice contiguous for risk-set scans. Index in draw order
// so repeated subjects contribute separately at their original sum positions.
struct BootstrapWeights {
    values: Vec<f64>,
    event_grid: Vec<Option<usize>>,
    arm_rows: [Vec<usize>; 2],
}
impl BootstrapWeights {
    fn new(rows: &SurvivalRows<'_>, known: &KnownCensoring<'_>) -> Self {
        let m = known.times.len();
        let mut weights = Vec::with_capacity(known.survival.len());
        for j in 0..m {
            let time = known.times[j];
            // Zero is an unambiguous exclusion marker: every admitted
            // reciprocal probability is at least one.
            weights.extend(known.survival.chunks_exact(m).enumerate().map(|(i, row)| {
                if rows.duration[i] >= time
                    && rows.delayed_entry.is_none_or(|entry| entry[i] < time)
                {
                    1.0 / row[j]
                } else {
                    0.0
                }
            }));
        }
        let event_grid = event_positions(rows, known.times);
        let split = rows.treated.iter().filter(|&&arm| !arm).count();
        let arm_rows = [(0..split).collect(), (split..rows.duration.len()).collect()];
        Self { values: weights, event_grid, arm_rows }
    }
}

fn event_positions(rows: &SurvivalRows<'_>, times: &[f64]) -> Vec<Option<usize>> {
    rows.duration
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            if rows.event_code[i] == 0 {
                return None;
            }
            // Numeric comparison groups signed zeros and ignores exits beyond
            // the actual grid (the last knot may differ slightly from tau).
            times.binary_search_by(|v| (v + 0.0).total_cmp(&(t + 0.0))).ok()
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
struct EventTotals {
    all: f64,
    target: f64,
}

fn ipcw_curve(
    rows: &SurvivalRows<'_>,
    censoring: &KnownCensoring<'_>,
    tau: f64,
    endpoint: SurvivalEndpoint,
    bootstrap: Option<(&BootstrapWeights, &[usize])>,
) -> Result<RandomizedSurvivalSummary, &'static str> {
    let SurvivalRows { duration, event_code, treated, delayed_entry } = *rows;
    let KnownCensoring { times, survival: censoring_survival, .. } = *censoring;
    let n = duration.len();
    let m = times.len();
    if let SurvivalEndpoint::CumulativeIncidence { target_cause } = endpoint
        && (!event_code.contains(&target_cause)
            || !event_code.iter().any(|&code| code > 0 && code != target_cause))
    {
        return Err(
            "cumulative incidence requires two observed causes including the positive target",
        );
    }
    for arm in [false, true] {
        if !(0..n).any(|i| treated[i] == arm && duration[i] >= tau) {
            return Err("both randomized arms require observed follow-up through tau");
        }
        if delayed_entry.is_some_and(|entry| !(0..n).any(|i| treated[i] == arm && entry[i] == 0.0))
        {
            return Err("RMST or incidence from zero requires a time-zero entrant in each arm");
        }
    }
    let mut curves: [Vec<f64>; 2] = [Vec::with_capacity(m), Vec::with_capacity(m)];
    let mut restricted_means = [0.0_f64; 2];
    let mut minimum_risk_set: Option<usize> = None;
    let mut minimum_risk_set_by_arm = [None; 2];
    let direct = bootstrap.is_none().then(|| event_positions(rows, times));
    let mut totals = vec![EventTotals::default(); m];
    for (arm_index, arm) in [false, true].into_iter().enumerate() {
        let mut survival = 1.0;
        let mut incidence = 0.0;
        let mut previous_time = 0.0;
        let direct_rows: Vec<usize>;
        let arm_rows = if let Some((w, _)) = bootstrap {
            &w.arm_rows[arm_index]
        } else {
            direct_rows = (0..n).filter(|&i| treated[i] == arm).collect();
            &direct_rows
        };
        // Accumulate into grid buckets in row order, preserving tie order
        // and counting each duplicate at its position in the draw.
        totals.fill(EventTotals::default());
        for &i in arm_rows {
            let position = match bootstrap {
                Some((w, indices)) => w.event_grid[indices[i]],
                None => direct.as_ref().and_then(|v| v[i]),
            };
            if let Some(j) = position {
                let weight = match bootstrap {
                    Some((w, indices)) => w.values[j * n + indices[i]],
                    None => 1.0 / censoring_survival[i * m + j],
                };
                totals[j].all += weight;
                if let SurvivalEndpoint::CumulativeIncidence { target_cause } = endpoint
                    && event_code[i] == target_cause
                {
                    totals[j].target += weight;
                }
            }
        }
        for (j, &time) in times.iter().enumerate() {
            restricted_means[arm_index] += (time - previous_time) * survival;
            let event_weight = totals[j].all;
            if event_weight > 0.0 {
                // Risk weights are strictly positive. Adding zero for an excluded
                // row preserves the sum while avoiding a data-dependent branch.
                let mut risk_count = 0;
                let mut risk_weight = 0.0;
                if let Some((w, indices)) = bootstrap {
                    // Both arms are contiguous in a stratified resample.
                    let start = arm_rows[0];
                    let range = start..start + arm_rows.len();
                    let weights = &w.values[j * n..(j + 1) * n];
                    for &index in &indices[range] {
                        let value = weights[index];
                        risk_count += usize::from(value > 0.0);
                        risk_weight += value;
                    }
                } else {
                    for &i in arm_rows {
                        if duration[i] >= time && delayed_entry.is_none_or(|entry| entry[i] < time)
                        {
                            risk_count += 1;
                            risk_weight += 1.0 / censoring_survival[i * m + j];
                        }
                    }
                }

                if !risk_weight.is_finite()
                    || risk_weight <= 0.0
                    || !event_weight.is_finite()
                    || event_weight > risk_weight * (1.0 + 1e-10)
                {
                    return Err("IPCW event weight exceeds its finite positive weighted risk set");
                }
                let hazard = (event_weight / risk_weight).min(1.0);
                if matches!(endpoint, SurvivalEndpoint::CumulativeIncidence { .. }) {
                    incidence += survival * totals[j].target / risk_weight;
                }
                survival *= 1.0 - hazard;
                minimum_risk_set =
                    Some(minimum_risk_set.map_or(risk_count, |old| old.min(risk_count)));
                minimum_risk_set_by_arm[arm_index] = Some(
                    minimum_risk_set_by_arm[arm_index]
                        .map_or(risk_count, |old: usize| old.min(risk_count)),
                );
            }
            curves[arm_index].push(if endpoint == SurvivalEndpoint::Survival {
                survival
            } else {
                incidence
            });
            previous_time = time;
        }
    }
    Ok(RandomizedSurvivalSummary {
        times: times.to_vec(),
        control: curves[0].clone(),
        treated: curves[1].clone(),
        rmst_control: (endpoint == SurvivalEndpoint::Survival).then_some(restricted_means[0]),
        rmst_treated: (endpoint == SurvivalEndpoint::Survival).then_some(restricted_means[1]),
        minimum_event_risk_set: minimum_risk_set,
        minimum_event_risk_set_by_arm: minimum_risk_set_by_arm,
    })
}

type ArmCurve = (Vec<f64>, Vec<f64>, Option<f64>, Option<usize>);

fn arm_curve(
    duration: &[f64],
    event_code: &[i64],
    treated: &[bool],
    arm: bool,
    delayed_entry: Option<&[f64]>,
    tau: f64,
    endpoint: SurvivalEndpoint,
) -> Result<ArmCurve, &'static str> {
    // The arm's exits and entries are sorted once and the event rows by exit; two pointers then
    // read the risk-set and event counts at each increasing event time. The counts are exact
    // integers, so the curve is bit-identical to a rescan of every row per event time. Entries
    // are strictly earlier than exits here, so a row with exit before `time` also entered
    // before it, and the risk set is `#(entry < time) - #(exit < time)`.
    let mut exits: Vec<f64> = Vec::new();
    let mut entries: Vec<f64> = Vec::new();
    let mut events: Vec<(f64, i64)> = Vec::new();
    for (index, ((&exit, &cause), &assignment)) in
        duration.iter().zip(event_code).zip(treated).enumerate()
    {
        if assignment != arm {
            continue;
        }
        exits.push(exit);
        if let Some(entry) = delayed_entry {
            entries.push(entry[index]);
        }
        if cause > 0 && exit <= tau {
            events.push((exit, cause));
        }
    }
    exits.sort_by(f64::total_cmp);
    entries.sort_by(f64::total_cmp);
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let arm_size = exits.len();
    let mut times: Vec<f64> = events.iter().map(|&(time, _)| time).collect();
    times.dedup();
    let mut curve_times = vec![0.0];
    let initial = if endpoint == SurvivalEndpoint::Survival { 1.0 } else { 0.0 };
    let mut values = vec![initial];
    let mut survival = 1.0;
    let mut incidence = 0.0;
    let mut previous = 0.0;
    let mut rmst = 0.0;
    let mut minimum_risk_set: Option<usize> = None;
    let mut exited = 0usize;
    let mut entered = 0usize;
    let mut cursor = 0usize;
    for time in times {
        rmst += (time - previous) * survival;
        while exited < arm_size && exits[exited] < time {
            exited += 1;
        }
        while entered < entries.len() && entries[entered] < time {
            entered += 1;
        }
        let at_risk = if delayed_entry.is_some() { entered - exited } else { arm_size - exited };
        if at_risk == 0 {
            return Err("observed event has an empty risk set");
        }
        let mut all_events = 0;
        let mut target_events = 0;
        while cursor < events.len()
            && events[cursor].0.partial_cmp(&time).is_some_and(std::cmp::Ordering::is_eq)
        {
            let cause = events[cursor].1;
            all_events += 1;
            if endpoint == SurvivalEndpoint::Survival
                || matches!(endpoint, SurvivalEndpoint::CumulativeIncidence { target_cause } if cause == target_cause)
            {
                target_events += 1;
            }
            cursor += 1;
        }
        if all_events > at_risk {
            return Err("event count exceeds the risk set");
        }
        if endpoint == SurvivalEndpoint::Survival {
            survival *= 1.0 - all_events as f64 / at_risk as f64;
            values.push(survival);
        } else {
            incidence += survival * f64::from(target_events) / at_risk as f64;
            survival *= 1.0 - all_events as f64 / at_risk as f64;
            values.push(incidence);
        }
        curve_times.push(time);
        previous = time;
        minimum_risk_set = Some(minimum_risk_set.map_or(at_risk, |prior| prior.min(at_risk)));
    }
    rmst += (tau - previous) * survival;
    Ok((
        curve_times,
        values,
        (endpoint == SurvivalEndpoint::Survival).then_some(rmst),
        minimum_risk_set,
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        ArmCurve, CensoringSurvivalDefect, SurvivalEndpoint, arm_curve, validate_censoring_survival,
    };

    #[test]
    fn censoring_survival_defects_are_typed() {
        let ok = [1.0, 0.8, 0.5, 1.0, 0.9, 0.9];
        assert_eq!(validate_censoring_survival(&ok, 3, 0.05), Ok(0.5));
        let floor = [1.0, 0.8, 0.5, 1.0, 0.001, 0.001];
        assert_eq!(
            validate_censoring_survival(&floor, 3, 0.01),
            Err(CensoringSurvivalDefect::BelowPositivityFloor { minimum: 0.001, floor: 0.01 })
        );
        assert_eq!(
            validate_censoring_survival(&[0.9, 0.8, 0.5], 3, 0.01),
            Err(CensoringSurvivalDefect::NotStartingAtOne)
        );
        assert_eq!(
            validate_censoring_survival(&[1.0, 0.5, 0.7], 3, 0.01),
            Err(CensoringSurvivalDefect::NotNonincreasing)
        );
        assert_eq!(
            validate_censoring_survival(&[1.0, 1.5, 0.7], 3, 0.01),
            Err(CensoringSurvivalDefect::OutsideUnitInterval)
        );
        assert_eq!(
            validate_censoring_survival(&[1.0, f64::NAN, 0.7], 3, 0.01),
            Err(CensoringSurvivalDefect::OutsideUnitInterval)
        );
        assert_eq!(validate_censoring_survival(&[], 0, 0.01), Ok(1.0));
    }

    /// The per-event-time rescan of every row that the pointer sweep replaces.
    fn rescanning_arm_curve(
        duration: &[f64],
        event_code: &[i64],
        treated: &[bool],
        arm: bool,
        delayed_entry: Option<&[f64]>,
        tau: f64,
        endpoint: SurvivalEndpoint,
    ) -> Result<ArmCurve, &'static str> {
        let mut times: Vec<f64> = duration
            .iter()
            .zip(event_code)
            .zip(treated)
            .filter_map(|((&time, &cause), &assignment)| {
                (assignment == arm && cause > 0 && time <= tau).then_some(time)
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let mut curve_times = vec![0.0];
        let mut values = vec![if endpoint == SurvivalEndpoint::Survival { 1.0 } else { 0.0 }];
        let (mut survival, mut incidence, mut previous, mut rmst) = (1.0, 0.0, 0.0, 0.0);
        let mut minimum_risk_set: Option<usize> = None;
        for time in times {
            rmst += (time - previous) * survival;
            let at_risk = duration
                .iter()
                .zip(treated)
                .enumerate()
                .filter(|&(index, (exit, assignment))| {
                    *assignment == arm
                        && *exit >= time
                        && delayed_entry.is_none_or(|entry| entry[index] < time)
                })
                .count();
            if at_risk == 0 {
                return Err("observed event has an empty risk set");
            }
            let (mut all_events, mut target_events) = (0, 0);
            for ((&exit, &cause), &assignment) in duration.iter().zip(event_code).zip(treated) {
                if assignment == arm && exit.to_bits() == time.to_bits() && cause > 0 {
                    all_events += 1;
                    if endpoint == SurvivalEndpoint::Survival
                        || matches!(endpoint, SurvivalEndpoint::CumulativeIncidence { target_cause } if cause == target_cause)
                    {
                        target_events += 1;
                    }
                }
            }
            if all_events > at_risk {
                return Err("event count exceeds the risk set");
            }
            if endpoint == SurvivalEndpoint::Survival {
                survival *= 1.0 - all_events as f64 / at_risk as f64;
                values.push(survival);
            } else {
                incidence += survival * f64::from(target_events) / at_risk as f64;
                survival *= 1.0 - all_events as f64 / at_risk as f64;
                values.push(incidence);
            }
            curve_times.push(time);
            previous = time;
            minimum_risk_set = Some(minimum_risk_set.map_or(at_risk, |prior| prior.min(at_risk)));
        }
        rmst += (tau - previous) * survival;
        Ok((
            curve_times,
            values,
            (endpoint == SurvivalEndpoint::Survival).then_some(rmst),
            minimum_risk_set,
        ))
    }

    #[test]
    fn the_pointer_sweep_arm_curve_equals_the_rescan_bit_for_bit() {
        let n = 400usize;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize
        };
        let mut duration = Vec::new();
        let mut entry = Vec::new();
        let mut event_code = Vec::new();
        let mut treated = Vec::new();
        for _ in 0..n {
            let exit = 1.0 + (next() % 40) as f64 * 0.5;
            duration.push(exit);
            entry.push(if next() % 3 == 0 { 0.0 } else { (next() % 30) as f64 * 0.5 * 0.9 });
            event_code.push(i64::try_from(next() % 4).unwrap() % 3);
            treated.push(next() % 2 == 0);
        }
        for (e, x) in entry.iter_mut().zip(&duration) {
            if *e >= *x {
                *e = 0.0;
            }
        }
        for tau in [10.0, 20.0, 21.5] {
            for endpoint in [
                SurvivalEndpoint::Survival,
                SurvivalEndpoint::CumulativeIncidence { target_cause: 1 },
            ] {
                let codes: Vec<i64> = if endpoint == SurvivalEndpoint::Survival {
                    event_code.iter().map(|&c| i64::from(c > 0)).collect()
                } else {
                    event_code.clone()
                };
                for arm in [false, true] {
                    for entries in [None, Some(entry.as_slice())] {
                        let fast =
                            arm_curve(&duration, &codes, &treated, arm, entries, tau, endpoint);
                        let slow = rescanning_arm_curve(
                            &duration, &codes, &treated, arm, entries, tau, endpoint,
                        );
                        assert_eq!(fast, slow, "tau {tau} arm {arm} entry {}", entries.is_some());
                    }
                }
            }
        }
    }
}
