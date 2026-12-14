//! Trial-to-target transport toward a weighted target population.
//!
//! The target is the non-participant rows reweighted by `v(x)`, a function of covariates (a
//! kernel neighbourhood, or declared row weights). The effect for that population is
//! `E[(1 - S) v(X) tau(X)] / E[(1 - S) v(X)]`; the trial rows reach it through the same
//! selection odds as the unweighted contrast, multiplied by `v`:
//!
//! ```text
//! ipw  = sum_{S=1} v_i sign_i (1 - s_i)/(s_i arm_i) Y_i / sum_{S=0} v_i
//! aipw = [ sum_{S=1} v_i sign_i (1 - s_i)/(s_i arm_i) (Y_i - mu_i)
//!          + sum_{S=0} v_i (mu1_i - mu0_i) ] / sum_{S=0} v_i
//! ```
//!
//! Two overlap gates guard it, both the shared [`antecedent_prob::check_weights_overlap`]:
//! the weights over the target rows (the target must rest on enough of the target sample) and
//! the weights `odds_i v_i` the trial rows carry toward it (the trial must cover the target).
//! With `v` constant the estimate is the unweighted contrast.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_identify::TransportIdentification;
use antecedent_prob::{TargetOverlap, check_weights_overlap};

use super::{
    TransportEffectEstimate, TransportOverlapReport, diagnostic,
    require_dahabreh_compatible_formula, validate_trial_to_target_inputs,
};
use crate::EstimationError;

/// The transported contrast for a weighted target, with its overlap and standard errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedTargetTransportEstimate {
    /// The IPW and optional AIPW contrast for the weighted target, with the selection and
    /// treatment overlap of the trial rows.
    pub effect: TransportEffectEstimate,
    /// Delta-method standard error of the IPW contrast, conditional on the supplied
    /// probabilities and the fixed target weights.
    pub ipw_se: f64,
    /// The same for the AIPW contrast.
    pub aipw_se: Option<f64>,
    /// Overlap of the target weights over the target rows.
    pub target_overlap: TargetOverlap,
    /// Overlap of the weights the trial rows carry toward the target.
    pub trial_overlap: TargetOverlap,
}

/// Transport a randomized binary-treatment contrast from trial participants to the weighted
/// target.
///
/// `target_weights` holds one finite non-negative weight per row (trial and target rows), a
/// function of covariates the transport identification licenses. Everything else is as for
/// [`super::trial_to_target_effect`].
///
/// # Errors
///
/// The refusals of [`super::trial_to_target_effect`]; a weight vector of the wrong length or
/// with a non-finite or negative entry; and `transport_target_overlap_failed` when either
/// overlap gate fails.
#[allow(
    clippy::too_many_arguments,
    reason = "the seven inputs of `trial_to_target_effect`, the weights and the floor"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one weighted transport contrast with its two overlap gates and both standard errors"
)]
pub fn trial_to_weighted_target_effect(
    identification: &TransportIdentification,
    outcome: &[f64],
    treatment: &[bool],
    trial: &[bool],
    selection_probability: &[f64],
    treatment_probability: &[f64],
    outcome_regressions: Option<(&[f64], &[f64])>,
    target_weights: &[f64],
    min_ess_fraction: f64,
) -> Result<WeightedTargetTransportEstimate, EstimationError> {
    weighted_target_effect::<false>(
        identification,
        outcome,
        treatment,
        trial,
        selection_probability,
        treatment_probability,
        outcome_regressions,
        target_weights,
        min_ess_fraction,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the same weighted contrast and gates serve original and range-adjusted weights"
)]
fn weighted_target_effect<const EFFECTIVE_WEIGHTS: bool>(
    identification: &TransportIdentification,
    outcome: &[f64],
    treatment: &[bool],
    trial: &[bool],
    selection_probability: &[f64],
    treatment_probability: &[f64],
    outcome_regressions: Option<(&[f64], &[f64])>,
    target_weights: &[f64],
    min_ess_fraction: f64,
    original_overlap: Option<(TargetOverlap, TargetOverlap)>,
) -> Result<WeightedTargetTransportEstimate, EstimationError> {
    require_dahabreh_compatible_formula(identification, "weighted-target trial-to-target effect")?;
    let n = outcome.len();
    if target_weights.len() != n {
        return Err(EstimationError::data_msg("target weights need one entry per row"));
    }
    if let Some((mu0, mu1)) = outcome_regressions
        && (mu0.len() != n || mu1.len() != n)
    {
        return Err(EstimationError::data_msg("transport outcome-regression length mismatch"));
    }
    validate_trial_to_target_inputs(
        outcome,
        treatment,
        trial,
        selection_probability,
        treatment_probability,
    )?;
    if target_weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(EstimationError::data_msg("target weights must be finite and >= 0"));
    }

    let retry = |failure| {
        if EFFECTIVE_WEIGHTS {
            return Err(failure);
        }
        with_rescaled_target_weights(
            target_weights,
            trial,
            selection_probability,
            min_ess_fraction,
            failure,
            |scaled, overlap| {
                if overlap.is_some() {
                    weighted_target_effect::<true>(
                        identification,
                        outcome,
                        treatment,
                        trial,
                        selection_probability,
                        treatment_probability,
                        outcome_regressions,
                        scaled,
                        min_ess_fraction,
                        overlap,
                    )
                } else {
                    weighted_target_effect::<false>(
                        identification,
                        outcome,
                        treatment,
                        trial,
                        selection_probability,
                        treatment_probability,
                        outcome_regressions,
                        scaled,
                        min_ess_fraction,
                        None,
                    )
                }
            },
        )
    };
    let mut target_rows = Vec::new();
    let mut trial_rows = Vec::new();
    for i in 0..n {
        if trial[i] {
            let odds = (1.0 - selection_probability[i]) / selection_probability[i];
            trial_rows.push(if EFFECTIVE_WEIGHTS {
                target_weights[i]
            } else {
                odds * target_weights[i]
            });
        } else {
            target_rows.push(target_weights[i]);
        }
    }
    let (target_overlap, trial_overlap) = if let Some(overlap) = original_overlap {
        overlap
    } else {
        let target_overlap = check_weights_overlap(&target_rows, min_ess_fraction)?;
        let trial_overlap = match check_weights_overlap(&trial_rows, min_ess_fraction) {
            Ok(overlap) => overlap,
            Err(failure) if trial_rows.iter().any(|w| !w.is_finite()) => {
                return retry(failure.into());
            }
            Err(failure) => return Err(failure.into()),
        };
        (target_overlap, trial_overlap)
    };
    let denominator: f64 = target_rows.iter().sum();
    if !denominator.is_finite() {
        return retry(EstimationError::stats_msg(
            "weighted-target effect has non-finite target mass",
        ));
    }

    let mut ipw_sum = 0.0;
    let mut augmentation_sum = 0.0;
    let mut selection_weights = Vec::new();
    let mut treatment_weights = Vec::new();
    let mut trial_selection_probabilities = Vec::new();
    let mut trial_treatment_probabilities = Vec::new();
    // Per-row numerators of the two contrasts, for the delta-method standard errors.
    let mut ipw_terms = vec![0.0; n];
    let mut aipw_terms = vec![0.0; n];
    for i in 0..n {
        let v = target_weights[i];
        if trial[i] {
            let s = selection_probability[i];
            let e = treatment_probability[i];
            let odds = (1.0 - s) / s;
            let arm = if treatment[i] { e } else { 1.0 - e };
            let sign = if treatment[i] { 1.0 } else { -1.0 };
            let weight = if EFFECTIVE_WEIGHTS { 1.0 / arm } else { odds / arm };
            let ipw_term = v * sign * weight * outcome[i];
            ipw_sum += ipw_term;
            ipw_terms[i] = ipw_term;
            selection_weights.push(odds);
            treatment_weights.push(1.0 / arm);
            trial_selection_probabilities.push(s);
            trial_treatment_probabilities.push(e);
            if let Some((mu0, mu1)) = outcome_regressions {
                let mu = if treatment[i] { mu1[i] } else { mu0[i] };
                if !mu.is_finite() {
                    return Err(EstimationError::data_msg("outcome regressions must be finite"));
                }
                let multiplier = v * sign * weight;
                let term = multiplier * (outcome[i] - mu);
                let term = if term.is_finite() {
                    term
                } else {
                    antecedent_kernels::scalar::weighted_deviation(multiplier, outcome[i], mu)
                };
                augmentation_sum += term;
                aipw_terms[i] = term;
            }
        } else if let Some((mu0, mu1)) = outcome_regressions {
            if !mu0[i].is_finite() || !mu1[i].is_finite() {
                return Err(EstimationError::data_msg("outcome regressions must be finite"));
            }
            let term = v * (mu1[i] - mu0[i]);
            let term = if term.is_finite() {
                term
            } else {
                antecedent_kernels::scalar::weighted_deviation(v, mu1[i], mu0[i])
            };
            augmentation_sum += term;
            aipw_terms[i] = term;
        }
    }
    let ipw = ipw_sum / denominator;
    let aipw = outcome_regressions.map(|_| augmentation_sum / denominator);
    let standard_error = |terms: &[f64], estimate: f64| -> f64 {
        let centered =
            (0..n).map(|i| terms[i] - if trial[i] { 0.0 } else { estimate * target_weights[i] });
        let sum_sq: f64 = centered.clone().map(|value| value * value).sum();
        if sum_sq == 0.0 || !sum_sq.is_finite() {
            return scaled_standard_error(centered, denominator);
        }
        sum_sq.sqrt() / denominator
    };
    // Target rows are centred at `estimate * v`: the denominator `sum_{S=0} v` is the only
    // estimated nuisance when the probabilities and weights are taken as given.
    let ipw_se = standard_error(&ipw_terms, ipw);
    let aipw_se = aipw.map(|value| standard_error(&aipw_terms, value));
    if [Some(ipw), aipw, Some(ipw_se), aipw_se].into_iter().flatten().any(|v| !v.is_finite()) {
        return retry(EstimationError::stats_msg("weighted-target effect has non-finite moments"));
    }
    Ok(WeightedTargetTransportEstimate {
        effect: TransportEffectEstimate {
            ipw,
            aipw,
            overlap: TransportOverlapReport {
                selection: diagnostic(&trial_selection_probabilities, &selection_weights),
                treatment: diagnostic(&trial_treatment_probabilities, &treatment_weights),
            },
        },
        ipw_se,
        aipw_se,
        target_overlap,
        trial_overlap,
    })
}

/// Bayesian-bootstrap draws of the trial-to-target IPW contrast for a weighted target.
///
/// Each draw puts a `Dirichlet(1, ..., 1)` law on the observed trial rows and keeps the
/// supplied probabilities, the target weights and the target rows fixed:
/// `draw = n_trial * sum_r w_r v_r score_r / (sum_r w_r * sum_{S=0} v)`, with `score_r` the
/// signed inverse-odds score of the row. It propagates the uncertainty in the trial outcome
/// law conditional on the target; with constant weights it is the unweighted construction.
/// Both overlap gates apply, as for the point estimate.
///
/// # Errors
///
/// The refusals of [`trial_to_weighted_target_effect`], fewer than two draws, or a trial
/// without observed units in both arms.
#[allow(
    clippy::too_many_arguments,
    reason = "the inputs of the weighted contrast and its draw specification"
)]
pub fn trial_to_weighted_target_bayesian_bootstrap(
    identification: &TransportIdentification,
    outcome: &[f64],
    treatment: &[bool],
    trial: &[bool],
    selection_probability: &[f64],
    treatment_probability: &[f64],
    target_weights: &[f64],
    min_ess_fraction: f64,
    sampling: crate::util::DrawSpec,
) -> Result<Vec<f64>, EstimationError> {
    weighted_target_draws::<false>(
        identification,
        outcome,
        treatment,
        trial,
        selection_probability,
        treatment_probability,
        target_weights,
        min_ess_fraction,
        sampling,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "the same weighted bootstrap serves original and range-adjusted weights"
)]
#[allow(
    clippy::too_many_lines,
    reason = "keeps paired resampling, weighting and admission checks in draw order"
)]
fn weighted_target_draws<const EFFECTIVE_WEIGHTS: bool>(
    identification: &TransportIdentification,
    outcome: &[f64],
    treatment: &[bool],
    trial: &[bool],
    selection_probability: &[f64],
    treatment_probability: &[f64],
    target_weights: &[f64],
    min_ess_fraction: f64,
    sampling: crate::util::DrawSpec,
) -> Result<Vec<f64>, EstimationError> {
    let crate::util::DrawSpec { draws: n_draws, seed } = sampling;
    require_dahabreh_compatible_formula(identification, "Bayesian weighted-target effect")?;
    let n = outcome.len();
    if target_weights.len() != n {
        return Err(EstimationError::data_msg("target weights need one entry per row"));
    }
    validate_trial_to_target_inputs(
        outcome,
        treatment,
        trial,
        selection_probability,
        treatment_probability,
    )?;
    if target_weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(EstimationError::data_msg("target weights must be finite and >= 0"));
    }
    if n_draws < 2 {
        return Err(EstimationError::data_msg(
            "Bayesian weighted-target effect requires at least two draws",
        ));
    }
    let source_rows: Vec<usize> = (0..n).filter(|&i| trial[i]).collect();
    if !source_rows.iter().any(|&i| treatment[i]) || !source_rows.iter().any(|&i| !treatment[i]) {
        return Err(EstimationError::data_msg(
            "Bayesian weighted-target effect requires both observed treatment arms",
        ));
    }
    let retry = |failure| {
        if EFFECTIVE_WEIGHTS {
            return Err(failure);
        }
        with_rescaled_target_weights(
            target_weights,
            trial,
            selection_probability,
            min_ess_fraction,
            failure,
            |scaled, overlap| {
                if overlap.is_some() {
                    weighted_target_draws::<true>(
                        identification,
                        outcome,
                        treatment,
                        trial,
                        selection_probability,
                        treatment_probability,
                        scaled,
                        min_ess_fraction,
                        sampling,
                    )
                } else {
                    weighted_target_draws::<false>(
                        identification,
                        outcome,
                        treatment,
                        trial,
                        selection_probability,
                        treatment_probability,
                        scaled,
                        min_ess_fraction,
                        sampling,
                    )
                }
            },
        )
    };
    let target_rows: Vec<f64> = (0..n).filter(|&i| !trial[i]).map(|i| target_weights[i]).collect();
    let trial_rows: Vec<f64> = source_rows
        .iter()
        .map(|&i| (1.0 - selection_probability[i]) / selection_probability[i] * target_weights[i])
        .collect();
    if !EFFECTIVE_WEIGHTS {
        check_weights_overlap(&target_rows, min_ess_fraction)?;
        if let Err(failure) = check_weights_overlap(&trial_rows, min_ess_fraction) {
            if trial_rows.iter().any(|w| !w.is_finite()) {
                return retry(failure.into());
            }
            return Err(failure.into());
        }
    }
    let denominator: f64 = target_rows.iter().sum();
    if !denominator.is_finite() {
        return retry(EstimationError::stats_msg(
            "Bayesian weighted-target effect has non-finite target mass",
        ));
    }
    let scores: Vec<f64> = source_rows
        .iter()
        .map(|&i| {
            let s = selection_probability[i];
            let e = treatment_probability[i];
            let arm = if treatment[i] { e } else { 1.0 - e };
            let sign = if treatment[i] { 1.0 } else { -1.0 };
            let odds = if EFFECTIVE_WEIGHTS { 1.0 } else { (1.0 - s) / s };
            target_weights[i] * sign * odds * outcome[i] / arm
        })
        .collect();
    let mut rng = antecedent_core::CausalRng::from_seed(seed);
    let admitted = crate::util::admit_bound_array::<f64>(n_draws, 1)?;
    let mut draws = Vec::with_capacity(n_draws);
    for _ in 0..n_draws {
        let weights =
            antecedent_kernels::bayesian_bootstrap_weights(&mut rng, source_rows.len(), false);
        let normalizer: f64 = weights.iter().sum();
        if !normalizer.is_finite() || normalizer <= 0.0 {
            return Err(EstimationError::stats_msg(
                "Bayesian weighted-target row weights failed to normalize",
            ));
        }
        let numerator: f64 = weights.iter().zip(&scores).map(|(w, score)| w * score).sum();
        let scaled_denominator = normalizer * denominator;
        let draw = numerator * source_rows.len() as f64 / scaled_denominator;
        if !draw.is_finite() || !scaled_denominator.is_finite() {
            drop(draws);
            drop(admitted);
            return retry(EstimationError::stats_msg(
                "Bayesian weighted-target effect has a non-finite draw",
            ));
        }
        draws.push(draw);
    }
    Ok(draws)
}

#[cold]
fn scaled_standard_error(centered: impl Iterator<Item = f64> + Clone, denominator: f64) -> f64 {
    let scale = centered.clone().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let scatter: f64 = centered.map(|value| (value / scale).powi(2)).sum();
    let root = scatter.sqrt();
    let norm = scale * root;
    if norm.is_finite() { norm / denominator } else { (scale / denominator) * root }
}

// All point, uncertainty and overlap ratios are homogeneous of degree zero in
// the declared row weights. Retry exceptional arithmetic on the same weights
// in units of their largest member. The retry has maximum one, so it cannot
// recursively normalize again if its effect or variance is unrepresentable.
#[cold]
fn with_rescaled_target_weights<T>(
    weights: &[f64],
    trial: &[bool],
    selection_probability: &[f64],
    min_ess_fraction: f64,
    failure: EstimationError,
    retry: impl FnOnce(&[f64], Option<(TargetOverlap, TargetOverlap)>) -> Result<T, EstimationError>,
) -> Result<T, EstimationError> {
    let largest = weights.iter().copied().fold(0.0_f64, f64::max);
    if largest <= 1.0 {
        return Err(failure);
    }
    let mut scaled: Vec<_> = weights.iter().map(|w| w / largest).collect();
    let loses_trial_weight =
        (0..trial.len()).any(|i| trial[i] && weights[i] > 0.0 && !scaled[i].is_normal());
    if !loses_trial_weight {
        return retry(&scaled, None);
    }

    // Applying a small row weight to the odds can bring it back into range.
    // In that case compute observed trial weights before dividing by the common scale.
    let mut target = Vec::new();
    let mut source = Vec::new();
    let effective: Vec<_> = (0..trial.len())
        .map(|i| {
            let w = weights[i];
            if trial[i] {
                let odds = (1.0 - selection_probability[i]) / selection_probability[i];
                let weight = w * odds;
                source.push(weight);
                weight
            } else {
                target.push(w);
                w
            }
        })
        .collect();
    let overlap = (
        check_weights_overlap(&target, min_ess_fraction)?,
        check_weights_overlap(&source, min_ess_fraction)?,
    );
    let largest = effective.iter().copied().fold(0.0_f64, f64::max);
    for (weight, scaled_weight) in effective.into_iter().zip(&mut scaled) {
        *scaled_weight = weight / largest;
        if weight > 0.0 && *scaled_weight == 0.0 {
            return Err(failure);
        }
    }
    retry(&scaled, Some(overlap))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use antecedent_identify::{PopulationFactor, TransportCertificate, TransportFormula};

    use super::*;

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the oracle compares both weighting routes on the same data"
    )]
    fn weighted_target_recovers_the_same_estimates_under_overflowing_weight_scales() {
        let identification = TransportIdentification::Transportable {
            formula: TransportFormula::Direct(PopulationFactor {
                regime: None,
                population: Arc::from("source"),
                variables: Arc::from([]),
                conditioned_on: Arc::from([]),
                interventions: Arc::from([]),
            }),
            certificate: TransportCertificate {
                rule: Arc::from("transport.sid.direct"),
                selection_targets: Arc::from([]),
                premises: Arc::from([]),
            },
        };
        let outcome: Vec<_> = (0..80).map(|i| if i % 2 == 0 { 2.0 } else { 0.5 }).collect();
        let treatment: Vec<_> = (0..80).map(|i| i % 2 == 0).collect();
        let trial: Vec<_> = (0..80).map(|i| i < 40).collect();
        let fit = |weights: &[f64]| {
            trial_to_weighted_target_effect(
                &identification,
                &outcome,
                &treatment,
                &trial,
                &[0.5; 80],
                &[0.5; 80],
                Some((&[0.5; 80], &[2.0; 80])),
                weights,
                0.2,
            )
            .unwrap()
        };
        let draws = |weights: &[f64], values: &[f64]| {
            trial_to_weighted_target_bayesian_bootstrap(
                &identification,
                values,
                &treatment,
                &trial,
                &[0.5; 80],
                &[0.5; 80],
                weights,
                0.2,
                crate::util::DrawSpec { draws: 4, seed: 27 },
            )
            .unwrap()
        };
        let unit = fit(&[1.0; 80]);
        assert_eq!(unit.effect.ipw.to_bits(), 1.5_f64.to_bits());
        let high = fit(&[8e153; 80]);
        assert!((high.effect.ipw - unit.effect.ipw).abs() < 4e-15);
        assert!((high.ipw_se - unit.ipw_se).abs() < 4e-15);
        assert_eq!(fit(&[1e308; 80]), unit);
        let unit_draws = draws(&[1.0; 80], &outcome);
        assert!(
            draws(&[8e153; 80], &outcome)
                .iter()
                .zip(&unit_draws)
                .all(|(a, b)| (a - b).abs() < 4e-15)
        );
        assert_eq!(draws(&[1e308; 80], &outcome), unit_draws);

        let varied: Vec<_> = (0..80).map(|i| f64::from(i % 4 + 1)).collect();
        for weights in [&[1.0; 80] as &[f64], &varied] {
            let tiny: Vec<_> = weights.iter().map(|w| w * 1e-200).collect();
            let expected = fit(weights);
            let scaled = fit(&tiny);
            assert!(scaled.ipw_se > 0.0);
            assert!((scaled.ipw_se - expected.ipw_se).abs() < 4e-15);
            assert!((scaled.effect.ipw - expected.effect.ipw).abs() < 4e-15);
        }

        // Even when the numerator is finite, an overflowing draw denominator
        // cannot be accepted as a zero-valued draw.
        let small: Vec<_> = outcome.iter().map(|y| y * 0.001).collect();
        assert_eq!(draws(&[2e305; 80], &small), draws(&[1.0; 80], &small));

        let large: Vec<_> = outcome.iter().map(|&y| if y > 1.0 { 1e155 } else { 0.0 }).collect();
        let recovered = trial_to_weighted_target_effect(
            &identification,
            &large,
            &treatment,
            &trial,
            &[0.5; 80],
            &[0.5; 80],
            None,
            &[1.0; 80],
            0.2,
        )
        .unwrap();
        assert!((recovered.effect.ipw / 1e155 - 1.0).abs() < 4e-15);
        assert!((recovered.ipw_se / (120.0_f64.sqrt() / 40.0 * 1e155) - 1.0).abs() < 4e-15);

        let wide_weights: Vec<_> =
            trial.iter().map(|&source| if source { 1e-200 } else { 1e308 }).collect();
        let wide_selection: Vec<_> =
            trial.iter().map(|&source| if source { 1e-200 } else { 0.5 }).collect();
        let recovered = trial_to_weighted_target_effect(
            &identification,
            &outcome,
            &treatment,
            &trial,
            &wide_selection,
            &[0.5; 80],
            None,
            &wide_weights,
            0.2,
        )
        .unwrap();
        assert!((recovered.effect.ipw / 1.5e-308 - 1.0).abs() < 4e-15);
        assert_eq!(recovered.trial_overlap.n_support, 40);
        assert_eq!(recovered.target_overlap.max_weight_share.to_bits(), (1.0_f64 / 40.0).to_bits());
        let recovered = trial_to_weighted_target_bayesian_bootstrap(
            &identification,
            &outcome,
            &treatment,
            &trial,
            &wide_selection,
            &[0.5; 80],
            &wide_weights,
            0.2,
            crate::util::DrawSpec { draws: 4, seed: 27 },
        )
        .unwrap();
        for (scaled, ordinary) in recovered.iter().zip(&unit_draws) {
            assert!((*scaled / (*ordinary * 1e-308) - 1.0).abs() < 4e-15);
        }

        let mut mu0 = [0.0; 80];
        let mut mu1 = [0.0; 80];
        let mut one_small_weight = [1.0; 80];
        mu0[40] = -f64::MAX;
        mu1[40] = f64::MAX;
        one_small_weight[40] = 1e-10;
        let recovered = trial_to_weighted_target_effect(
            &identification,
            &[0.0; 80],
            &treatment,
            &trial,
            &[0.5; 80],
            &[0.5; 80],
            Some((&mu0, &mu1)),
            &one_small_weight,
            0.2,
        )
        .unwrap();
        let expected = 2.0 * (1e-10 * f64::MAX) / (39.0 + 1e-10);
        assert!((recovered.effect.aipw.unwrap() / expected - 1.0).abs() < 4e-15);
        assert!(recovered.aipw_se.unwrap().is_finite());

        let unrepresentable = trial_to_weighted_target_effect(
            &identification,
            &[f64::MAX; 80],
            &treatment,
            &trial,
            &[0.5; 80],
            &[0.5; 80],
            None,
            &[1e308; 80],
            0.2,
        );
        assert!(unrepresentable.is_err());
    }
}
