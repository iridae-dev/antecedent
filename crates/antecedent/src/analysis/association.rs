//! The result of the associational route and the proper scores of its predictive model.
//!
//! An association describes the observed law of the columns. It is never the effect of an
//! intervention and ranks no action. Its calibration label is the state of the result's
//! evidence unit ([`crate::StudyResult::measurement`]); a fit that met a row of the
//! graphless support table (family `association`, the slope of a linear regression of a real
//! outcome on one numeric predictor) states it in the result's
//! `estimate.association.graphless_support` diagnostic. A predictive model is scored on held-out
//! cases with the proper scores of the predictive-assessment contract (the Gaussian logarithmic
//! score and CRPS for a real outcome, the Brier score for a 0/1 outcome, the Poisson logarithmic
//! score and the finite-law CRPS for a count), against the training-mean baseline on the same
//! cases. A score is a point value; no interval is published for it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_estimate::{AssociationEstimate, HeldOutCase, OutcomeKind};
use antecedent_validate::predictive_assessment::{
    brier_binary, crps_gaussian, crps_weighted_atoms, log_score_gaussian,
};

/// Most atoms a count forecast's finite law keeps; the window `rate +- (12 sd + 20)` fits this
/// bound for every rate below about 2.7e10.
const MAX_COUNT_ATOMS: usize = 4_000_000;

/// Mean held-out proper score of a predictive model and of the training-mean baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionScores {
    /// Held-out cases scored.
    pub cases: usize,
    /// Name of the proper score (`log_score_gaussian`, `brier_binary`, `poisson_log_score`).
    pub score: &'static str,
    /// Weighted mean score of the model (lower is better).
    pub mean_score: f64,
    /// Weighted mean score of the training-mean baseline on the same cases.
    pub baseline_score: f64,
    /// Weighted mean CRPS of the model, for a real or count outcome.
    pub mean_crps: Option<f64>,
}

/// An association result: the estimate, the scores of a predictive model, and the refusal of
/// the causal query it follows.
#[derive(Clone, Debug, PartialEq)]
pub struct AssociationPayload {
    /// The description and the evidence behind it.
    pub estimate: AssociationEstimate,
    /// Held-out scores, when the analysis is a predictive model.
    pub scores: Option<PredictionScores>,
    /// Reason code of the refused causal query this association follows.
    pub refused_after: Option<Arc<str>>,
}

impl AssociationPayload {
    /// The label of the uncertainty the result reports: `posterior`, `resampling_standard_error`,
    /// `analytic_standard_error` or `none`. No label claims a calibration.
    #[must_use]
    pub fn uncertainty_label(&self) -> &'static str {
        if self.estimate.posterior.is_some() {
            "posterior"
        } else if self.estimate.resampling.is_some() {
            "resampling_standard_error"
        } else if self.estimate.terms.iter().any(|term| term.standard_error.is_some()) {
            "analytic_standard_error"
        } else {
            "none"
        }
    }
}

fn weighted_mean(values: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut sum, mut total) = (0.0, 0.0);
    for (value, weight) in values {
        sum += value * weight;
        total += weight;
    }
    sum / total
}

/// `ln(k!)`, through the log-gamma function so the cost does not grow with `k`.
fn ln_factorial(k: u64) -> f64 {
    if k < 2 { 0.0 } else { antecedent_stats::ln_gamma(k as f64 + 1.0) }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a Poisson count outcome is a non-negative integer far below u64::MAX"
)]
fn count_of(outcome: f64) -> u64 {
    outcome.round().max(0.0) as u64
}

fn poisson_log_score(rate: f64, outcome: f64) -> f64 {
    if rate == 0.0 || rate.max(outcome) >= 1e8 {
        return -antecedent_stats::special::poisson_log_mass(rate, outcome.round());
    }
    rate - outcome * rate.ln() + ln_factorial(count_of(outcome))
}

/// The finite law over a complete central window, renormalized after dropping
/// negligible tail mass. A window that exceeds the budget uses the large-rate
/// CRPS formula instead of discarding one side of the mode.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "window endpoints are nonnegative and outside the large-rate lane"
)]
fn poisson_atoms(rate: f64) -> Option<Vec<(f64, f64)>> {
    if rate <= 0.0 {
        return Some(vec![(0.0, 1.0)]);
    }
    let half_width = 12.0 * rate.sqrt() + 20.0;
    if 2.0 * half_width + 3.0 > MAX_COUNT_ATOMS as f64 {
        return None;
    }
    let lower = (rate - half_width).floor().max(0.0) as u64;
    let upper = (rate + half_width).ceil() as u64;
    let log_pmf = |k: u64| -poisson_log_score(rate, k as f64);
    let mode = rate.floor() as u64;
    let reference = log_pmf(mode);
    let mut atoms: Vec<(f64, f64)> =
        (lower..=upper).map(|k| (k as f64, (log_pmf(k) - reference).exp())).collect();
    let total: f64 = atoms.iter().map(|atom| atom.1).sum();
    for atom in &mut atoms {
        atom.1 /= total;
    }
    Some(atoms)
}

fn poisson_crps(rate: f64, outcome: f64) -> f64 {
    if let Some(atoms) = poisson_atoms(rate) {
        return crps_weighted_atoms(&atoms, outcome);
    }
    let k = outcome.floor();
    let cdf = antecedent_stats::gamma_q(k + 1.0, rate);
    let pmf = antecedent_stats::special::poisson_log_mass(rate, k).exp();
    // E|X-y| = (y-rate)(2F(y)-1) + 2 rate P(X=floor(y)).
    let first = (outcome - rate) * (2.0 * cdf - 1.0) + 2.0 * (rate * pmf);
    // Half the mean absolute difference of two independent copies is
    // rate*exp(-2*rate)*(I₀(2*rate)+I₁(2*rate)). On this lane rate exceeds
    // 2e10. The next relative term after 1/(16*rate) is below 2e-24.
    let half_pair = (rate.sqrt() / std::f64::consts::PI.sqrt()) * (1.0 - 0.0625 / rate);
    first - half_pair
}

fn score_case(kind: OutcomeKind, case: &HeldOutCase, baseline: bool) -> (f64, Option<f64>) {
    let (mean, sd) = if baseline {
        (case.baseline, case.baseline_sd)
    } else {
        (case.predicted, case.predicted_sd)
    };
    match kind {
        OutcomeKind::Continuous => (
            log_score_gaussian(mean, sd, case.outcome),
            Some(crps_gaussian(mean, sd, case.outcome)),
        ),
        OutcomeKind::Binary => (brier_binary(mean, case.outcome > 0.5), None),
        OutcomeKind::Count => {
            (poisson_log_score(mean, case.outcome), Some(poisson_crps(mean, case.outcome)))
        }
    }
}

/// Score the held-out cases of a predictive analysis.
///
/// # Panics
///
/// Never in practice: every case weight is finite and non-negative and at least one case has
/// positive weight (the estimator refuses otherwise).
#[must_use]
pub(crate) fn score_predictions(kind: OutcomeKind, cases: &[HeldOutCase]) -> PredictionScores {
    let score = match kind {
        OutcomeKind::Continuous => "log_score_gaussian",
        OutcomeKind::Binary => "brier_binary",
        OutcomeKind::Count => "poisson_log_score",
    };
    let model = |case: &HeldOutCase| score_case(kind, case, false);
    let baseline = |case: &HeldOutCase| score_case(kind, case, true);
    let mean_score = weighted_mean(cases.iter().map(|c| (model(c).0, c.weight)));
    let baseline_score = weighted_mean(cases.iter().map(|c| (baseline(c).0, c.weight)));
    let mean_crps = (kind != OutcomeKind::Binary)
        .then(|| weighted_mean(cases.iter().map(|c| (model(c).1.unwrap_or(f64::NAN), c.weight))));
    PredictionScores { cases: cases.len(), score, mean_score, baseline_score, mean_crps }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(outcome: f64, predicted: f64, baseline: f64) -> HeldOutCase {
        HeldOutCase {
            outcome,
            weight: 1.0,
            predicted,
            predicted_sd: 1.0,
            baseline,
            baseline_sd: 1.0,
        }
    }

    #[test]
    fn a_gaussian_score_is_the_negative_log_density_and_a_better_forecast_scores_lower() {
        let cases = vec![case(1.0, 1.0, 0.0), case(2.0, 2.0, 0.0)];
        let scores = score_predictions(OutcomeKind::Continuous, &cases);
        // -ln N(0; 0, 1) = 0.5 ln(2 pi).
        let at_mode = 0.5 * (2.0 * std::f64::consts::PI).ln();
        assert!((scores.mean_score - at_mode).abs() < 1e-12);
        assert!(scores.mean_score < scores.baseline_score);
        assert_eq!(scores.score, "log_score_gaussian");
        assert!(scores.mean_crps.unwrap() < 0.25);
    }

    #[test]
    fn a_brier_score_and_a_poisson_score_match_their_closed_forms() {
        let binary = vec![case(1.0, 0.8, 0.5), case(0.0, 0.2, 0.5)];
        let scores = score_predictions(OutcomeKind::Binary, &binary);
        assert!((scores.mean_score - 0.04).abs() < 1e-12);
        assert!((scores.baseline_score - 0.25).abs() < 1e-12);
        assert!(scores.mean_crps.is_none());
        let counts = vec![case(2.0, 2.0, 1.0)];
        let scores = score_predictions(OutcomeKind::Count, &counts);
        // -ln Poisson(2; 2) = 2 - 2 ln 2 + ln 2.
        let expected = 2.0 - 2.0 * 2.0_f64.ln() + 2.0_f64.ln();
        assert!((scores.mean_score - expected).abs() < 1e-12);
        assert!(scores.mean_crps.unwrap() > 0.0);
        assert_eq!(scores.score, "poisson_log_score");
    }

    #[test]
    fn large_poisson_forecasts_keep_the_log_mass_and_both_crps_tails() {
        let rate = 1e16_f64;
        let mode_loss = poisson_log_score(rate, rate);
        let reference = 0.5 * (rate.ln() + (2.0 * std::f64::consts::PI).ln());
        assert!((mode_loss - reference).abs() < 1e-14);

        let rate = 1e12_f64;
        assert!(poisson_atoms(rate).is_none());
        let reference = rate.sqrt() * (2.0_f64.sqrt() - 1.0) / std::f64::consts::PI.sqrt();
        let crps = poisson_crps(rate, rate);
        assert!((crps / reference - 1.0).abs() < 1e-11, "{crps}");
    }

    #[test]
    fn a_large_rate_poisson_law_is_normalised_and_centred_on_the_rate() {
        for rate in [1_000.0, 50_000.0] {
            let atoms = poisson_atoms(rate).unwrap();
            let total: f64 = atoms.iter().map(|a| a.1).sum();
            let mean: f64 = atoms.iter().map(|a| a.0 * a.1).sum();
            assert!((total - 1.0).abs() < 1e-12);
            assert!((mean - rate).abs() < 1e-6 * rate);
        }
        assert_eq!(poisson_atoms(0.0), Some(vec![(0.0, 1.0)]));
    }
}
