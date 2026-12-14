//! Overlap / positivity policy and reports.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::TargetPopulation;

use crate::arm::TreatmentArm;
use crate::error::{EstimationError, ExactF64, RefusalFields};

/// Library-default propensity clip: propensities are clamped into `[0.01, 0.99]` unless a
/// policy says otherwise. Also the reference bound of the weighted-support gate, which asks how
/// much target mass sits where a default fit would have re-weighted.
pub(crate) const DEFAULT_PROPENSITY_CLIP: f64 = 0.01;

// Clamp one propensity into `[clip, 1 − clip]`. This is the only propensity clip; it is
// defined with the cross-fit nuisance computation and re-exported here.
pub(crate) use antecedent_learn::aipw_crossfit::clip_propensity;

/// Overlap / positivity handling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OverlapPolicy {
    /// Explicitly skip propensity-based overlap (linear adjustment path).
    ExplicitOverride,
    /// Require propensity diagnostics; optional clip/trim thresholds in `(0, 0.5)`, declared
    /// by the caller.
    RequireDiagnostics {
        /// Clip propensities into `[clip, 1 - clip]` when `Some`.
        clip: Option<f64>,
        /// Drop units outside `[trim, 1 - trim]` when `Some`.
        trim: Option<f64>,
    },
    /// The estimator's default when the caller declares no overlap policy: diagnostics
    /// required and propensities clipped into `[0.01, 0.99]`, exactly as the equivalent
    /// declared policy ([`Self::canonical`]). It differs in one respect: an undeclared default
    /// does not decide a positivity question, so propensities that reach within `1e-8` of 0
    /// or 1 refuse as `positivity_violated` instead of being clipped.
    Default,
}

impl OverlapPolicy {
    /// The declared policy this one computes as: [`Self::Default`] becomes the declared
    /// default clip, every other policy is itself. Identity, wire forms and calibration
    /// bindings read this, so an undeclared default and the same bounds declared explicitly
    /// name one analysis.
    #[must_use]
    pub const fn canonical(self) -> Self {
        match self {
            Self::Default => {
                Self::RequireDiagnostics { clip: Some(DEFAULT_PROPENSITY_CLIP), trim: None }
            }
            other => other,
        }
    }

    /// The clip and trim bounds this policy applies, or `None` for [`Self::ExplicitOverride`]
    /// (no propensity-based overlap). [`Self::Default`] reports the default clip.
    #[must_use]
    pub const fn bounds(self) -> Option<(Option<f64>, Option<f64>)> {
        match self {
            Self::ExplicitOverride => None,
            Self::RequireDiagnostics { clip, trim } => Some((clip, trim)),
            Self::Default => Some((Some(DEFAULT_PROPENSITY_CLIP), None)),
        }
    }

    /// The bounds this policy applies as the learner layer's replay declares them, or `None`
    /// for [`Self::ExplicitOverride`], which has no propensity-based overlap to replay.
    #[must_use]
    pub const fn replay_overlap(self) -> Option<antecedent_learn::dr_replay::DrOverlap> {
        match self.bounds() {
            Some((clip, trim)) => Some(antecedent_learn::dr_replay::DrOverlap {
                clip,
                trim,
                declared: self.is_declared(),
            }),
            None => None,
        }
    }

    /// Whether the caller declared this policy rather than receiving the default.
    #[must_use]
    pub const fn is_declared(self) -> bool {
        !matches!(self, Self::Default)
    }

    /// Require diagnostics with no clipping or trimming.
    #[must_use]
    pub const fn require_diagnostics() -> Self {
        Self::RequireDiagnostics { clip: None, trim: None }
    }

    /// Check that clip / trim thresholds lie in `(0, 0.5)`.
    ///
    /// A threshold at or above one half makes `clamp(clip, 1 − clip)` an empty interval, and
    /// a non-finite one poisons every comparison, so both are refused before any fit.
    ///
    /// # Errors
    ///
    /// A threshold outside `(0, 0.5)` or not finite.
    pub fn validate(self) -> Result<(), EstimationError> {
        if let Self::RequireDiagnostics { clip, trim } = self.canonical() {
            for (name, bound) in [("clip", clip), ("trim", trim)] {
                if let Some(v) = bound
                    && !(v.is_finite() && v > 0.0 && v < 0.5)
                {
                    return Err(EstimationError::data_msg(format!(
                        "overlap {name} must lie in (0, 0.5), got {v}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Probabilities at which refused propensity scores are summarized (nearest rank), the
/// levels `diagnose_fit` reports.
const REFUSAL_PROPENSITY_QUANTILES: [f64; 7] = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];

/// Structured fields of a positivity refusal raised on fitted propensity scores: the extrema
/// and nearest-rank quantiles of the finite scores. Only what the scores themselves give:
/// arm effective sizes need the treatment and weights, so they stay absent, and with no
/// finite score nothing numeric is reported.
pub(crate) fn propensity_score_fields(scores: &[f64]) -> RefusalFields {
    let mut sorted: Vec<f64> = scores.iter().copied().filter(|e| e.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let mut fields = RefusalFields {
        stage: Some("positivity".to_string()),
        reason: Some("propensity_not_interior".to_string()),
        remedy: Some(
            "set an overlap clip, or drop the columns that determine treatment".to_string(),
        ),
        ..RefusalFields::default()
    };
    if let (Some(&min), Some(&max)) = (sorted.first(), sorted.last()) {
        fields.propensity_min = Some(ExactF64(min));
        fields.propensity_max = Some(ExactF64(max));
        fields.propensity_quantiles = nearest_rank_quantiles(&sorted);
    }
    fields
}

/// Nearest-rank quantiles of ascending-sorted, finite, nonempty `sorted` at the levels refusals
/// report; empty for an empty slice (nothing is invented).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a probability times a score count is a small non-negative rank"
)]
pub(crate) fn nearest_rank_quantiles(sorted: &[f64]) -> Vec<(ExactF64, ExactF64)> {
    if sorted.is_empty() {
        return Vec::new();
    }
    REFUSAL_PROPENSITY_QUANTILES
        .iter()
        .map(|&p| {
            let rank = ((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
            (ExactF64(p), ExactF64(sorted[rank - 1]))
        })
        .collect()
}

/// Closed propensity interval excluded from the target population.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropensityInterval {
    /// Inclusive lower bound in `[0, 1]`.
    pub low: f64,
    /// Inclusive upper bound in `[0, 1]`.
    pub high: f64,
}

/// Sensitivity of ESS / extreme weights to neighboring clip thresholds.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipSensitivity {
    /// Neighboring clip thresholds evaluated (typically `{clip/2, clip, 2·clip}` capped).
    pub thresholds: Arc<[f64]>,
    /// Kish ESS at each threshold (same order as [`Self::thresholds`]).
    pub ess: Arc<[f64]>,
    /// Kish ESS among treated units (`T > 0.5`) at each threshold.
    pub treated_ess: Arc<[f64]>,
    /// Kish ESS among control units (`T ≤ 0.5`) at each threshold.
    pub control_ess: Arc<[f64]>,
    /// Extreme-weight counts (`w > 10`) at each threshold.
    pub extreme_weight_counts: Arc<[u32]>,
}

/// Propensity overlap / positivity report retained on estimates.
#[derive(Clone, Debug, PartialEq)]
pub struct OverlapReport {
    /// Minimum fitted propensity (before clipping).
    pub propensity_min: f64,
    /// Maximum fitted propensity (before clipping).
    pub propensity_max: f64,
    /// Kish effective sample size of the applied weights (`None` when weights were not supplied).
    pub ess: Option<f64>,
    /// Count of weights above the extreme-weight threshold (default 10).
    pub extreme_weight_count: u32,
    /// Fraction of rows excluded by trimming (0 if no trim).
    pub excluded_fraction: f64,
    /// Fraction of units whose propensity lies in the retained common-support band.
    ///
    /// Band is `[clip, 1 - clip]` when clip is set, else `[trim, 1 - trim]` when trim is set,
    /// else the full unit interval (support = 1).
    pub target_population_support: f64,
    /// Propensity intervals excluded by trimming (empty when no trim).
    pub excluded_regions: Arc<[PropensityInterval]>,
    /// Clip threshold applied, if any.
    pub clip: Option<f64>,
    /// Trim threshold applied, if any.
    pub trim: Option<f64>,
    /// Fraction of units retained after trim / caliper / empty-stratum attrition
    /// (1.0 when nothing was dropped beyond propensity trim already in `excluded_fraction`).
    pub retained_fraction: f64,
    /// ESS / extreme-weight sensitivity across neighboring clip thresholds.
    pub clip_sensitivity: Option<ClipSensitivity>,
}

/// Production IPW estimand for observed-arm weights (shared by estimators and overlap diagnostics).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IpwTarget {
    /// Average treatment effect on the observed population.
    Ate,
    /// Average treatment effect on the treated.
    Att,
    /// Average treatment effect on the controls.
    Atc,
    /// ATE-style IPW reweighted by `CustomDistribution` observation weights.
    Custom,
}

impl IpwTarget {
    /// Map a [`TargetPopulation`] to the corresponding IPW weight formula.
    ///
    /// # Errors
    ///
    /// Unsupported target population variants.
    pub fn from_population(pop: &TargetPopulation) -> Result<Self, EstimationError> {
        match pop {
            TargetPopulation::AllObserved | TargetPopulation::Predicate(_) => Ok(Self::Ate),
            TargetPopulation::CustomDistribution(_) => Ok(Self::Custom),
            TargetPopulation::Treated => Ok(Self::Att),
            TargetPopulation::Untreated => Ok(Self::Atc),
            _ => Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "propensity weighting supports AllObserved, Treated, Untreated, Predicate, or CustomDistribution",
            )),
        }
    }

    /// Observed-arm IPW weight for binary treatment `t` and propensity `e`.
    #[must_use]
    pub fn weight(self, t: f64, e: f64) -> f64 {
        match self {
            Self::Ate | Self::Custom => {
                if TreatmentArm::is_treated_indicator(t) {
                    1.0 / e
                } else {
                    1.0 / (1.0 - e)
                }
            }
            Self::Att => {
                if TreatmentArm::is_treated_indicator(t) {
                    1.0
                } else {
                    e / (1.0 - e)
                }
            }
            Self::Atc => {
                if TreatmentArm::is_treated_indicator(t) {
                    (1.0 - e) / e
                } else {
                    1.0
                }
            }
        }
    }
}

impl OverlapReport {
    /// Build a report from fitted propensities and optional IPW weights.
    ///
    /// Clip-sensitivity ESS is computed only when `clip` is set **and** both `treatment` and
    /// `target` are provided, so diagnostics use the same estimand-specific observed weights as
    /// production estimators. When `observation_weights` is set (`CustomDistribution`), those
    /// weights are multiplied into the sensitivity grid the same way as production IPW.
    #[must_use]
    pub fn from_propensities(
        propensities: &[f64],
        weights: Option<&[f64]>,
        policy: OverlapPolicy,
        treatment: Option<&[f64]>,
        target: Option<IpwTarget>,
        observation_weights: Option<&[f64]>,
    ) -> Self {
        let (clip, trim) = match policy.canonical() {
            OverlapPolicy::RequireDiagnostics { clip, trim } => (clip, trim),
            OverlapPolicy::ExplicitOverride | OverlapPolicy::Default => (None, None),
        };
        let mut min_p = f64::INFINITY;
        let mut max_p = f64::NEG_INFINITY;
        let mut excluded = 0u32;
        let mut in_support = 0u32;
        let support_lo = clip.or(trim).unwrap_or(0.0);
        let support_hi = 1.0 - support_lo;
        for &p in propensities {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            if let Some(t) = trim
                && (p < t || p > 1.0 - t)
            {
                excluded = excluded.saturating_add(1);
            }
            if p >= support_lo && p <= support_hi {
                in_support = in_support.saturating_add(1);
            }
        }
        if propensities.is_empty() {
            min_p = f64::NAN;
            max_p = f64::NAN;
        }
        let n = propensities.len().max(1) as f64;
        let excluded_fraction = f64::from(excluded) / n;
        let target_population_support =
            if propensities.is_empty() { f64::NAN } else { f64::from(in_support) / n };
        let excluded_regions: Arc<[PropensityInterval]> = match trim {
            Some(t) if t > 0.0 => Arc::from([
                PropensityInterval { low: 0.0, high: t },
                PropensityInterval { low: 1.0 - t, high: 1.0 },
            ]),
            _ => Arc::from([]),
        };
        let (ess, extreme_weight_count) = match weights {
            Some(w) if !w.is_empty() => {
                let (e, c, _) = weight_summary(w);
                (Some(e), c)
            }
            _ => (None, 0),
        };
        let clip_sensitivity = match (clip, treatment, target) {
            (Some(c), Some(treat), Some(ipw_target)) if treat.len() == propensities.len() => {
                Some(clip_sensitivity_grid(propensities, treat, ipw_target, c, observation_weights))
            }
            _ => None,
        };
        Self {
            propensity_min: min_p,
            propensity_max: max_p,
            ess,
            extreme_weight_count,
            excluded_fraction,
            target_population_support,
            excluded_regions,
            clip,
            trim,
            retained_fraction: 1.0 - excluded_fraction,
            clip_sensitivity,
        }
    }
}

fn weight_summary(weights: &[f64]) -> (f64, u32, bool) {
    let sum: f64 = weights.iter().sum();
    let sum_sq: f64 = weights.iter().map(|x| x * x).sum();
    let ess = diagnostic_ess(weights.iter().copied(), sum, sum_sq);
    let extreme = weights.iter().filter(|&&x| x > 10.0).count();
    (ess, u32::try_from(extreme).unwrap_or(u32::MAX), !sum_sq.is_finite())
}

fn arm_ess(weights: &[f64], treatment: &[f64], treated: bool) -> f64 {
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for (&w, &t) in weights.iter().zip(treatment) {
        let is_treated = TreatmentArm::is_treated_indicator(t);
        if is_treated != treated {
            continue;
        }
        sum += w;
        sum_sq += w * w;
    }
    let arm_weights = weights
        .iter()
        .zip(treatment)
        .filter(move |&(_, &t)| TreatmentArm::is_treated_indicator(t) == treated)
        .map(|(&w, _)| w);
    diagnostic_ess(arm_weights, sum, sum_sq)
}

// Preserve the callers' ordered finite reductions. Only revisit the weights
// when their original sums cannot evaluate the scale-free ratio.
pub(crate) fn diagnostic_ess(
    weights: impl Iterator<Item = f64> + Clone,
    sum: f64,
    sum_sq: f64,
) -> f64 {
    let squared_sum = sum * sum;
    if squared_sum.is_finite() && sum_sq.is_finite() && sum_sq > 0.0 {
        return squared_sum / sum_sq;
    }
    if (sum != 0.0 || sum_sq != 0.0) && weights.clone().all(f64::is_finite) {
        return antecedent_kernels::scalar::rescaled_kish_ess(weights);
    }
    if sum_sq > 0.0 { squared_sum / sum_sq } else { 0.0 }
}

/// Rebuild estimand-specific observed-arm weights at a clip threshold.
///
/// Uses the same clip bounds as production [`crate::propensity::prepare::clamp_scores`]
/// (no artificial floor/ceiling on `clip`). When `observation_weights` is set, multiplies
/// each arm weight the same way as `CustomDistribution` IPW.
pub(crate) fn observed_ipw_weights(
    treatment: &[f64],
    propensities: &[f64],
    target: IpwTarget,
    clip: f64,
    observation_weights: Option<&[f64]>,
) -> Vec<f64> {
    let lo = clip;
    treatment
        .iter()
        .zip(propensities)
        .enumerate()
        .map(|(i, (&t, &p_raw))| {
            let e = clip_propensity(p_raw, lo);
            let mut w = target.weight(t, e);
            if let Some(ow) = observation_weights {
                w *= ow.get(i).copied().unwrap_or(1.0);
            }
            w
        })
        .collect()
}

fn clip_sensitivity_grid(
    propensities: &[f64],
    treatment: &[f64],
    target: IpwTarget,
    clip: f64,
    observation_weights: Option<&[f64]>,
) -> ClipSensitivity {
    // Neighbor grid stays in (0, 0.5); the applied clip itself is not remapped.
    let candidates = [clip * 0.5, clip, (clip * 2.0).min(0.49)];
    let mut thresholds = Vec::with_capacity(3);
    let mut ess_vals = Vec::with_capacity(3);
    let mut treated_ess = Vec::with_capacity(3);
    let mut control_ess = Vec::with_capacity(3);
    let mut extreme_counts = Vec::with_capacity(3);
    for &thr in &candidates {
        if thresholds.last().is_some_and(|&prev: &f64| (prev - thr).abs() < 1e-15) {
            continue;
        }
        let rebuilt =
            observed_ipw_weights(treatment, propensities, target, thr, observation_weights);
        let (ess, extreme, check_weight_overflow) = weight_summary(&rebuilt);
        let rescaled = observation_weights
            .filter(|weights| {
                check_weight_overflow
                    && rebuilt.iter().any(|w| w.is_infinite())
                    && weights.iter().all(|w| w.is_finite())
            })
            .map(|weights| {
                // Implicit observation weights of one participate in the same scaling.
                let default = if weights.len() < rebuilt.len() { 1.0_f64 } else { 0.0_f64 };
                let scale = weights.iter().map(|w| w.abs()).fold(default, f64::max);
                let mut scaled: Vec<_> = weights.iter().map(|w| w / scale).collect();
                scaled.resize(rebuilt.len(), 1.0 / scale);
                observed_ipw_weights(treatment, propensities, target, thr, Some(&scaled))
            });
        let (ess, ess_weights) = rescaled.as_ref().map_or((ess, rebuilt.as_slice()), |scaled| {
            (weight_summary(scaled).0, scaled.as_slice())
        });
        thresholds.push(thr);
        ess_vals.push(ess);
        treated_ess.push(arm_ess(ess_weights, treatment, true));
        control_ess.push(arm_ess(ess_weights, treatment, false));
        extreme_counts.push(extreme);
    }
    ClipSensitivity {
        thresholds: Arc::from(thresholds),
        ess: Arc::from(ess_vals),
        treated_ess: Arc::from(treated_ess),
        control_ess: Arc::from(control_ess),
        extreme_weight_counts: Arc::from(extreme_counts),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::propensity::weighting::compute_ipw_weights;

    #[test]
    fn guide_ate_clip_sensitivity_ess() {
        let e = [0.01, 0.20, 0.50, 0.80, 0.99];
        let t = [0.0, 0.0, 0.0, 1.0, 1.0];
        let report = OverlapReport::from_propensities(
            &e,
            None,
            OverlapPolicy::RequireDiagnostics { clip: Some(0.01), trim: None },
            Some(&t),
            Some(IpwTarget::Ate),
            None,
        );
        let sens = report.clip_sensitivity.as_ref().expect("clip sensitivity");
        // Threshold list includes the applied clip; find ESS at clip = 0.01.
        let idx = sens.thresholds.iter().position(|&c| (c - 0.01).abs() < 1e-12).expect("0.01");
        assert!((sens.ess[idx] - 4.6383).abs() < 5e-4, "ess={}", sens.ess[idx]);
        assert_eq!(sens.extreme_weight_counts[idx], 0);
        let w = observed_ipw_weights(&t, &e, IpwTarget::Ate, 0.01, None);
        let expected = [1.010_101_010_101_01, 1.25, 2.0, 1.25, 1.010_101_010_101_01];
        for (got, exp) in w.iter().zip(expected) {
            assert!((got - exp).abs() < 1e-9, "w={got} expected={exp}");
        }
    }

    #[test]
    fn diagnostic_weights_match_estimator_for_ate_att_atc() {
        let e = [0.05_f64, 0.2, 0.4, 0.7, 0.95];
        let t = [0.0, 1.0, 0.0, 1.0, 1.0];
        let clip = 0.05_f64;
        for target in [IpwTarget::Ate, IpwTarget::Att, IpwTarget::Atc] {
            let lo = clip;
            let hi = 1.0 - clip;
            let clipped: Vec<f64> = e.iter().map(|&p| p.clamp(lo, hi)).collect();
            let est = compute_ipw_weights(&t, &clipped, &e, target, None);
            let diag = observed_ipw_weights(&t, &e, target, clip, None);
            assert_eq!(est.len(), diag.len());
            for (a, b) in est.iter().zip(&diag) {
                assert!((a - b).abs() < 1e-12, "target={target:?} est={a} diag={b}");
            }
        }
    }

    #[test]
    fn att_swaps_to_atc_under_label_flip() {
        let e = [0.1, 0.3, 0.6, 0.85];
        let t = [0.0, 0.0, 1.0, 1.0];
        let clip = 0.05;
        let weights_treated = observed_ipw_weights(&t, &e, IpwTarget::Att, clip, None);
        let t_flip: Vec<f64> = t.iter().map(|&x| 1.0 - x).collect();
        let e_flip: Vec<f64> = e.iter().map(|&x| 1.0 - x).collect();
        let weights_control_flip =
            observed_ipw_weights(&t_flip, &e_flip, IpwTarget::Atc, clip, None);
        for (a, b) in weights_treated.iter().zip(&weights_control_flip) {
            assert!((a - b).abs() < 1e-12, "att={a} atc_flipped={b}");
        }
        let overlap_treated = OverlapReport::from_propensities(
            &e,
            None,
            OverlapPolicy::RequireDiagnostics { clip: Some(clip), trim: None },
            Some(&t),
            Some(IpwTarget::Att),
            None,
        );
        let overlap_control_flip = OverlapReport::from_propensities(
            &e_flip,
            None,
            OverlapPolicy::RequireDiagnostics { clip: Some(clip), trim: None },
            Some(&t_flip),
            Some(IpwTarget::Atc),
            None,
        );
        let sa = overlap_treated.clip_sensitivity.as_ref().unwrap();
        let sc = overlap_control_flip.clip_sensitivity.as_ref().unwrap();
        for (a, b) in sa.ess.iter().zip(sc.ess.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn clip_sensitivity_absent_without_treatment() {
        let ps = [0.1, 0.5, 0.9];
        let report = OverlapReport::from_propensities(
            &ps,
            None,
            OverlapPolicy::RequireDiagnostics { clip: Some(0.05), trim: None },
            None,
            None,
            None,
        );
        assert!(report.clip_sensitivity.is_none());
    }

    #[test]
    fn tiny_clip_matches_production_clamp_scores() {
        // Production clamp_scores uses clip as-is; diagnostics must not floor to 1e-6.
        let e = [1e-8_f64, 0.2, 0.5, 0.8, 1.0 - 1e-8];
        let t = [1.0, 0.0, 0.0, 1.0, 1.0];
        let clip = 1e-8_f64;
        let mut clipped = e.to_vec();
        for s in &mut clipped {
            *s = clip_propensity(*s, clip);
        }
        assert_eq!(clip_propensity(1e-12, clip).to_bits(), clip.to_bits());
        assert_eq!(clip_propensity(1.0 - 1e-12, clip).to_bits(), (1.0 - clip).to_bits());
        let est = compute_ipw_weights(&t, &clipped, &e, IpwTarget::Ate, None);
        let diag = observed_ipw_weights(&t, &e, IpwTarget::Ate, clip, None);
        for (a, b) in est.iter().zip(&diag) {
            assert!((a - b).abs() < 1e-12, "est={a} diag={b}");
        }
        let report = OverlapReport::from_propensities(
            &e,
            None,
            OverlapPolicy::RequireDiagnostics { clip: Some(clip), trim: None },
            Some(&t),
            Some(IpwTarget::Ate),
            None,
        );
        let sens = report.clip_sensitivity.as_ref().unwrap();
        assert!(
            sens.thresholds.iter().any(|&c| (c - clip).abs() < 1e-20),
            "thresholds={:?}",
            sens.thresholds
        );
    }

    #[test]
    fn overlap_ess_is_finite_after_squares_or_applied_weights_overflow() {
        let t = [0.0, 0.0, 1.0, 1.0];
        let e = [0.5; 4];
        let weights = [8e153; 4];
        assert_eq!(weight_summary(&weights), (4.0, 4, true));
        for w in [8e153, 1e308] {
            let sensitivity = clip_sensitivity_grid(&e, &t, IpwTarget::Custom, 0.05, Some(&[w; 4]));
            assert_eq!(sensitivity.ess.as_ref(), &[4.0; 3]);
            assert_eq!(sensitivity.treated_ess.as_ref(), &[2.0; 3]);
            assert_eq!(sensitivity.control_ess.as_ref(), &[2.0; 3]);
            assert_eq!(sensitivity.extreme_weight_counts.as_ref(), &[4; 3]);
        }
    }

    #[test]
    fn custom_clip_grid_includes_observation_weights() {
        let e = [0.05_f64, 0.2, 0.4, 0.7, 0.95];
        let t = [0.0, 1.0, 0.0, 1.0, 1.0];
        let ow = [2.0_f64, 0.5, 1.0, 3.0, 0.25];
        let clip = 0.05_f64;
        let mut clipped = e.to_vec();
        for s in &mut clipped {
            *s = clip_propensity(*s, clip);
        }
        let mut est = compute_ipw_weights(&t, &clipped, &e, IpwTarget::Custom, None);
        for (w, &o) in est.iter_mut().zip(&ow) {
            *w *= o;
        }
        let (ess_prod, extreme_prod, _) = weight_summary(&est);
        let report = OverlapReport::from_propensities(
            &e,
            Some(&est),
            OverlapPolicy::RequireDiagnostics { clip: Some(clip), trim: None },
            Some(&t),
            Some(IpwTarget::Custom),
            Some(&ow),
        );
        let sens = report.clip_sensitivity.as_ref().unwrap();
        let idx = sens.thresholds.iter().position(|&c| (c - clip).abs() < 1e-12).unwrap();
        assert!(
            (sens.ess[idx] - ess_prod).abs() < 1e-10,
            "grid ess={} production ess={ess_prod}",
            sens.ess[idx]
        );
        assert_eq!(sens.extreme_weight_counts[idx], extreme_prod);
        // Without observation weights the Custom grid would disagree.
        let bare = observed_ipw_weights(&t, &e, IpwTarget::Custom, clip, None);
        let (ess_bare, _, _) = weight_summary(&bare);
        assert!((ess_bare - ess_prod).abs() > 1e-6);
    }

    #[test]
    fn overlap_thresholds_outside_the_open_half_interval_are_refused() {
        assert!(OverlapPolicy::require_diagnostics().validate().is_ok());
        assert!(OverlapPolicy::ExplicitOverride.validate().is_ok());
        let ok = OverlapPolicy::RequireDiagnostics { clip: Some(0.01), trim: Some(0.49) };
        assert!(ok.validate().is_ok());
        for bad in [0.0, 0.5, 0.6, -0.1, f64::NAN, f64::INFINITY] {
            let clip = OverlapPolicy::RequireDiagnostics { clip: Some(bad), trim: None };
            let trim = OverlapPolicy::RequireDiagnostics { clip: None, trim: Some(bad) };
            assert!(clip.validate().is_err(), "clip {bad}");
            assert!(trim.validate().is_err(), "trim {bad}");
        }
    }
    /// Refused-score fields are the finite scores' own extrema and nearest-rank quantiles;
    /// with no finite score nothing numeric is reported (absent, never zero).
    #[test]
    fn propensity_score_fields_summarize_only_finite_scores() {
        let fields = propensity_score_fields(&[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, f64::NAN]);
        assert_eq!(fields.stage.as_deref(), Some("positivity"));
        assert_eq!(fields.reason.as_deref(), Some("propensity_not_interior"));
        assert_eq!(
            (fields.propensity_min, fields.propensity_max),
            (Some(ExactF64(0.0)), Some(ExactF64(1.0)))
        );
        // Nearest rank over the six finite scores: ceil(p * 6) - 1.
        let expected = [0.0, 0.0, 0.2, 0.4, 0.8, 1.0, 1.0];
        let levels = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
        assert_eq!(fields.propensity_quantiles.len(), 7);
        for ((p, v), (want_p, want_v)) in
            fields.propensity_quantiles.iter().zip(levels.iter().zip(expected))
        {
            assert_eq!((p.0, v.0), (*want_p, want_v));
        }
        assert!(fields.arm_ess.is_empty(), "arm sizes need the treatment, not the scores");

        let none = propensity_score_fields(&[f64::NAN, f64::INFINITY]);
        assert!(none.propensity_min.is_none() && none.propensity_max.is_none());
        assert!(none.propensity_quantiles.is_empty());
    }
}
