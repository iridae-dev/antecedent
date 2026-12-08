//! Replay decision values and retained signal laws for ranking artifacts.

use antecedent_kernels::numeric::CompensatedSum;

use crate::evsi::{IntegrationMethod, coherent_action_means, coherent_affine_branches};
use crate::preposterior::{
    ConstrainedBelief, GaussianMeanSignal, StatewiseConstraint, constrained_monte_carlo_value,
    expected_max_affine, posterior_constrained_value, update_finite_belief,
};
use crate::signal::state_key;
use antecedent_stats::Welford;

use super::{
    DecisionWire, EvsiCandidateWire, LawWire, MASS_TOLERANCE, PriorWire, ReplayKind, UtilityWire,
};

/// What the stored decision implies before any information.
pub(super) struct Baseline {
    pub(super) bayes: usize,
    pub(super) prior_best: f64,
    pub(super) evpi: f64,
    /// Lines `(c_a, d_a)` of the conjugate-normal analysis (normal belief only).
    lines: Vec<(f64, f64)>,
}

fn finite_rows(decision: &DecisionWire) -> Option<(&[Vec<f64>], usize)> {
    match (&decision.prior, &decision.utility) {
        (
            PriorWire::Draws { states }
            | PriorWire::WeightedDraws { states, .. }
            | PriorWire::StackedStructures { states, .. },
            UtilityWire::Table { rows },
        ) => Some((rows.as_slice(), states.len())),
        _ => None,
    }
}

fn prior_weights(decision: &DecisionWire, k: usize) -> Vec<f64> {
    match &decision.prior {
        PriorWire::WeightedDraws { weights, .. } => {
            let sum: f64 = weights.iter().sum();
            weights.iter().map(|w| w / sum).collect()
        }
        PriorWire::StackedStructures { .. } => {
            let masses = decision.prior.stacked_row_masses().unwrap_or_default();
            let sum: f64 = masses.iter().sum();
            masses.iter().map(|w| w / sum).collect()
        }
        _ => vec![1.0 / k as f64; k],
    }
}

pub(super) fn aligned_constraints(decision: &DecisionWire) -> Option<Vec<StatewiseConstraint>> {
    let aligned = decision.aligned_prior.as_ref()?;
    let state = decision.state_quantity.as_ref()?;
    aligned
        .lower_with_rows(
            &decision.contract_identity,
            &decision.utility_unit,
            &decision.action_ids,
            state,
        )
        .ok()
        .map(|(_, _, _, constraints)| constraints)
}

fn admissible_indices(decision: &DecisionWire) -> Vec<usize> {
    decision.admissible.iter().enumerate().filter(|(_, ok)| **ok).map(|(a, _)| a).collect()
}

pub(super) fn baseline(decision: &DecisionWire) -> Baseline {
    if let Some((rows, k)) = finite_rows(decision) {
        let weights = prior_weights(decision, k);
        if let Some(constraints) = aligned_constraints(decision).filter(|c| !c.is_empty()) {
            let (bayes, prior_best) = posterior_constrained_value(rows, &constraints, &weights)
                .expect("validated prior feasibility");
            let mut perfect = 0.0;
            for (i, weight) in weights.iter().enumerate() {
                if *weight > 0.0 {
                    let mut point = vec![0.0; k];
                    point[i] = 1.0;
                    perfect += weight
                        * posterior_constrained_value(rows, &constraints, &point)
                            .expect("validated perfect-information feasibility")
                            .1;
                }
            }
            return Baseline { bayes, prior_best, evpi: perfect - prior_best, lines: Vec::new() };
        }
        let adm = admissible_indices(decision);
        let mut bayes = adm[0];
        let mut prior_best = f64::NEG_INFINITY;
        for &a in &adm {
            let eu = rows[a].iter().zip(&weights).map(|(u, w)| u * w).sum::<f64>();
            if eu > prior_best {
                prior_best = eu;
                bayes = a;
            }
        }
        let evpi = (0..k)
            .map(|draw| {
                weights[draw]
                    * adm
                        .iter()
                        .map(|&a| rows[a][draw] - rows[bayes][draw])
                        .fold(f64::NEG_INFINITY, f64::max)
            })
            .sum::<f64>();
        return Baseline { bayes, prior_best, evpi, lines: Vec::new() };
    }
    let (PriorWire::Normal { mean, variance }, UtilityWire::Affine { coefficients }) =
        (&decision.prior, &decision.utility)
    else {
        return Baseline { bayes: 0, prior_best: 0.0, evpi: 0.0, lines: Vec::new() };
    };
    let mut bayes = 0;
    let mut prior_best = f64::NEG_INFINITY;
    for (a, (alpha, beta)) in coefficients.iter().enumerate() {
        let eu = alpha + beta * mean;
        if eu > prior_best {
            prior_best = eu;
            bayes = a;
        }
    }
    let (alpha_star, beta_star) = coefficients[bayes];
    let lines: Vec<(f64, f64)> = coefficients
        .iter()
        .map(|&(alpha, beta)| {
            let slope = beta - beta_star;
            ((alpha - alpha_star + slope * mean).min(0.0), slope)
        })
        .collect();
    let evpi = expected_max_affine(&lines, variance.sqrt());
    Baseline { bayes, prior_best, evpi, lines }
}

/// Binomial likelihood `[y][k]` over the prior draws.
fn binomial_table(states: &[f64], n: usize) -> Vec<Vec<f64>> {
    let mut ln_choose = 0.0_f64;
    let mut rows = Vec::with_capacity(n + 1);
    for y in 0..=n {
        if y > 0 {
            ln_choose += ((n - y + 1) as f64 / y as f64).ln();
        }
        rows.push(
            states
                .iter()
                .map(|&theta| {
                    let success = if y > 0 { y as f64 * theta.ln() } else { 0.0 };
                    let failure = if y < n { (n - y) as f64 * (1.0 - theta).ln() } else { 0.0 };
                    (ln_choose + success + failure).exp()
                })
                .collect(),
        );
    }
    rows
}

pub(super) fn rectangular(rows: &[Vec<f64>], n_rows: usize, n_cols: usize) -> bool {
    rows.len() == n_rows && rows.iter().all(|r| r.len() == n_cols)
}

fn probabilities(values: &[f64]) -> bool {
    values.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p))
}

/// Expected value of the information, `Σ_y max_{a ∈ F} E[P(y | θ) (U(a, θ) − U(a*, θ))]` for the
/// Bayes action `a*`, with the likelihood mass checked.
///
/// Utilities enter only as gaps to the Bayes action, so a common utility offset cannot enter the
/// cancellation `E[max after] − max E[prior]` (the evaluator that produced the stored value uses
/// the same form); `bayes` is the Bayes action of [`baseline`].
fn value_after(decision: &DecisionWire, likelihood: &[Vec<f64>], bayes: usize) -> Option<f64> {
    let (rows, k) = finite_rows(decision)?;
    let weights = prior_weights(decision, k);
    if let Some(constraints) = aligned_constraints(decision).filter(|c| !c.is_empty()) {
        let current = posterior_constrained_value(rows, &constraints, &weights).ok()?.1;
        let mut total = 0.0;
        let mut mass = 0.0;
        for likelihood_row in likelihood {
            let joint: Vec<f64> = likelihood_row.iter().zip(&weights).map(|(p, w)| p * w).collect();
            let probability: f64 = joint.iter().sum();
            if probability > 0.0 {
                total +=
                    probability * posterior_constrained_value(rows, &constraints, &joint).ok()?.1;
                mass += probability;
            }
        }
        return ((mass - 1.0).abs() <= MASS_TOLERANCE).then_some(total - current);
    }
    let adm = admissible_indices(decision);
    let mut total = 0.0;
    let mut mass = 0.0;
    for prow in likelihood {
        mass += prow.iter().zip(&weights).map(|(p, w)| p * w).sum::<f64>();
        total += adm
            .iter()
            .map(|&a| {
                rows[a]
                    .iter()
                    .zip(&rows[bayes])
                    .zip(prow)
                    .zip(&weights)
                    .map(|(((u, best), p), w)| (u - best) * p * w)
                    .sum::<f64>()
            })
            .fold(f64::NEG_INFINITY, f64::max);
    }
    ((mass - 1.0).abs() <= MASS_TOLERANCE).then_some(total)
}

fn column_masses_ok(likelihood: &[Vec<f64>], k: usize) -> bool {
    (0..k).all(|col| {
        let mass: f64 = likelihood.iter().map(|row| row[col]).sum();
        (mass - 1.0).abs() <= MASS_TOLERANCE
    })
}

/// Likelihood `[y][k]` implied by an attested posterior, with coherence checked.
fn posterior_to_likelihood(
    prior: &[f64],
    predictive: &[f64],
    posterior: &[Vec<f64>],
) -> Option<Vec<Vec<f64>>> {
    let k = prior.len();
    if !probabilities(predictive)
        || !rectangular(posterior, predictive.len(), k)
        || !posterior.iter().all(|row| probabilities(row))
        || (predictive.iter().sum::<f64>() - 1.0).abs() > MASS_TOLERANCE
        || !posterior.iter().all(|row| (row.iter().sum::<f64>() - 1.0).abs() <= MASS_TOLERANCE)
    {
        return None;
    }
    for col in 0..k {
        let recovered: f64 = predictive.iter().zip(posterior).map(|(p, row)| p * row[col]).sum();
        if (recovered - prior[col]).abs() > MASS_TOLERANCE {
            return None;
        }
    }
    Some(
        predictive
            .iter()
            .zip(posterior)
            .map(|(p, row)| {
                row.iter().zip(prior).map(|(q, w)| if *w > 0.0 { p * q / w } else { 0.0 }).collect()
            })
            .collect(),
    )
}

/// What the consumer could recompute for one candidate.
pub(super) struct Recomputed {
    /// Recomputed EVSI, when the law is replayable.
    pub(super) evsi: Option<f64>,
    pub(super) evpi: f64,
    pub(super) replay: ReplayKind,
    /// Standard error and replicate count of a recomputed Monte Carlo value.
    pub(super) error: Option<(f64, u64)>,
}

/// Re-simulate a native Monte Carlo value over a constrained joint prior from the retained
/// table, constraints, signal parameters, seed and replicate count. `None` when the value is
/// not of that kind or is too large to replay within the consumer's bounds.
fn resimulate_constrained(
    candidate: &EvsiCandidateWire,
    decision: &DecisionWire,
    base: &Baseline,
    noise_variance: f64,
    seed: u64,
    work_limit: u64,
) -> std::result::Result<Option<Recomputed>, &'static str> {
    let (Some((rows, k)), Some(constraints)) =
        (finite_rows(decision), aligned_constraints(decision).filter(|c| !c.is_empty()))
    else {
        return Ok(None);
    };
    let (PriorWire::Draws { states }
    | PriorWire::WeightedDraws { states, .. }
    | PriorWire::StackedStructures { states, .. }) = &decision.prior
    else {
        return Ok(None);
    };
    // Each replicate values every action on every state and re-checks every constraint, so
    // the work of the replay is replicates times that table, charged in checked arithmetic
    // against the execution's work ceiling; a larger replay is bound but not re-simulated.
    let work = u128::from(candidate.replicates)
        .saturating_mul(rows.len() as u128)
        .saturating_mul(k as u128)
        .saturating_mul(constraints.len() as u128 + 1);
    if candidate.replicates == 0 || work > u128::from(work_limit) {
        return Ok(None);
    }
    let weights =
        update_finite_belief(&prior_weights(decision, k), &vec![0.0; k]).map_err(|_| "law")?;
    let signal = GaussianMeanSignal::new(noise_variance).map_err(|_| "law")?;
    let belief =
        ConstrainedBelief { states, utilities: rows, constraints: &constraints, weights: &weights };
    let (mean, stderr) = constrained_monte_carlo_value(
        &belief,
        &signal,
        candidate.sample_size,
        seed,
        candidate.replicates,
    )
    .map_err(|_| "law")?;
    Ok(Some(Recomputed {
        evsi: Some(mean),
        evpi: base.evpi,
        replay: ReplayKind::MonteCarloRecomputed,
        error: Some((stderr, candidate.replicates)),
    }))
}

/// EVSI of retained provider posteriors over the original prior rows: the terminal decision is
/// re-optimized on each posterior under the original utilities and statewise constraints.
/// Also returns the standard error and replicate count of a simulated (non-enumerated) value.
fn posterior_rows_value(
    decision: &DecisionWire,
    base: &Baseline,
    states: &[f64],
    weights: &[f64],
    n_statistics: usize,
    branch_masses: Option<&[f64]>,
    posterior: &[Vec<f64>],
) -> Option<(f64, Option<(f64, u64)>)> {
    let (rows, k) = finite_rows(decision)?;
    let prior = prior_weights(decision, k);
    // The posterior columns are the decision prior's rows, in its order.
    let (PriorWire::Draws { states: prior_states }
    | PriorWire::WeightedDraws { states: prior_states, .. }
    | PriorWire::StackedStructures { states: prior_states, .. }) = &decision.prior
    else {
        return None;
    };
    if states.len() != k
        || states.iter().zip(prior_states).any(|(a, b)| state_key(*a) != state_key(*b))
        || weights.len() != k
        || !probabilities(weights)
        || weights.iter().zip(&prior).any(|(a, b)| (a - b).abs() > 1e-9)
        || n_statistics == 0
        || !rectangular(posterior, n_statistics, k)
        || !posterior.iter().all(|row| probabilities(row))
        || !posterior.iter().all(|row| (row.iter().sum::<f64>() - 1.0).abs() <= MASS_TOLERANCE)
        || posterior.iter().any(|row| row.iter().zip(&prior).any(|(q, w)| *w <= 0.0 && *q > 0.0))
    {
        return None;
    }
    if let Some(masses) = branch_masses {
        if masses.len() != n_statistics
            || !probabilities(masses)
            || (masses.iter().sum::<f64>() - 1.0).abs() > MASS_TOLERANCE
        {
            return None;
        }
        for (col, w) in prior.iter().enumerate() {
            let recovered: f64 = masses.iter().zip(posterior).map(|(p, row)| p * row[col]).sum();
            if (recovered - w).abs() > MASS_TOLERANCE {
                return None;
            }
        }
    }
    let constraints = aligned_constraints(decision).filter(|c| !c.is_empty());
    let adm = admissible_indices(decision);
    let value = |q: &[f64]| -> Option<f64> {
        if let Some(constraints) = &constraints {
            return Some(
                posterior_constrained_value(rows, constraints, q).ok()?.1 - base.prior_best,
            );
        }
        Some(
            adm.iter()
                .map(|&a| {
                    rows[a]
                        .iter()
                        .zip(&rows[base.bayes])
                        .zip(q)
                        .map(|((u, best), p)| (u - best) * p)
                        .sum::<f64>()
                })
                .fold(0.0, f64::max),
        )
    };
    if let Some(masses) = branch_masses {
        let mut total = 0.0;
        for (mass, q) in masses.iter().zip(posterior) {
            if *mass > 0.0 {
                total += mass * value(q)?;
            }
        }
        Some((total, None))
    } else {
        let mut acc = Welford::new();
        for q in posterior {
            acc.push(value(q)?);
        }
        Some((acc.mean(), Some((acc.stderr_of_mean(), acc.count()))))
    }
}

pub(super) fn is_native(law: &LawWire) -> bool {
    matches!(law, LawWire::GaussianMean { .. } | LawWire::Binomial)
}

pub(super) fn recompute(
    candidate: &EvsiCandidateWire,
    decision: &DecisionWire,
    base: &Baseline,
    method: IntegrationMethod,
    max_states: usize,
    work_limit: u64,
    seed: u64,
) -> std::result::Result<Recomputed, &'static str> {
    let n = candidate.sample_size;
    let k = finite_rows(decision).map_or(0, |(_, k)| k);
    match (&candidate.law, method) {
        (LawWire::GaussianMean { noise_variance }, IntegrationMethod::Exact) => {
            let PriorWire::Normal { variance, .. } = &decision.prior else {
                return Err("law");
            };
            if !(noise_variance.is_finite() && *noise_variance > 0.0) {
                return Err("law");
            }
            let nf = n as f64;
            let preposterior = variance * (nf * variance) / (nf * variance + noise_variance);
            let after = expected_max_affine(&base.lines, preposterior.sqrt());
            Ok(Recomputed {
                evsi: Some(after),
                evpi: base.evpi,
                replay: ReplayKind::NativeExactRecomputed,
                error: None,
            })
        }
        (LawWire::GaussianMean { noise_variance }, IntegrationMethod::MonteCarlo) => {
            if !(noise_variance.is_finite() && *noise_variance > 0.0) || k == 0 {
                return Err("law");
            }
            if let Some(simulated) = resimulate_constrained(
                candidate,
                decision,
                base,
                *noise_variance,
                seed,
                work_limit,
            )? {
                return Ok(simulated);
            }
            Ok(Recomputed {
                evsi: None,
                evpi: base.evpi,
                replay: ReplayKind::MonteCarloNotReplayed,
                error: None,
            })
        }
        (LawWire::Binomial, IntegrationMethod::Exact) => {
            let (PriorWire::Draws { states }
            | PriorWire::WeightedDraws { states, .. }
            | PriorWire::StackedStructures { states, .. }) = &decision.prior
            else {
                return Err("law");
            };
            let Ok(n_us) = usize::try_from(n) else {
                return Err("law");
            };
            if !states.iter().all(|s| (0.0..=1.0).contains(s)) || n_us >= max_states {
                return Err("law");
            }
            let table = binomial_table(states, n_us);
            let gain = value_after(decision, &table, base.bayes).ok_or("law")?;
            Ok(Recomputed {
                evsi: Some(gain),
                evpi: base.evpi,
                replay: ReplayKind::NativeExactRecomputed,
                error: None,
            })
        }
        (
            LawWire::FiniteLikelihood { statistics, probabilities: table },
            IntegrationMethod::Exact,
        ) => {
            if statistics.is_empty()
                || !rectangular(table, statistics.len(), k)
                || !table.iter().all(|row| probabilities(row))
                || !column_masses_ok(table, k)
            {
                return Err("law");
            }
            let gain = value_after(decision, table, base.bayes).ok_or("law")?;
            Ok(Recomputed {
                evsi: Some(gain),
                evpi: base.evpi,
                replay: ReplayKind::AttestedLawArithmetic,
                error: None,
            })
        }
        (
            LawWire::FinitePosterior { statistics, predictive, posterior },
            IntegrationMethod::Exact,
        ) => {
            if matches!(
                decision.prior,
                PriorWire::WeightedDraws { .. } | PriorWire::StackedStructures { .. }
            ) {
                return Err("weighted_external_posterior");
            }
            if statistics.len() != predictive.len() || statistics.is_empty() {
                return Err("law");
            }
            let table = posterior_to_likelihood(&prior_weights(decision, k), predictive, posterior)
                .ok_or("law")?;
            let gain = value_after(decision, &table, base.bayes).ok_or("law")?;
            Ok(Recomputed {
                evsi: Some(gain),
                evpi: base.evpi,
                replay: ReplayKind::AttestedLawArithmetic,
                error: None,
            })
        }
        (
            LawWire::PosteriorRows { states, weights, statistics, branch_masses, posterior },
            IntegrationMethod::Exact | IntegrationMethod::MonteCarlo,
        ) => {
            if branch_masses.is_some() != (method == IntegrationMethod::Exact) {
                return Err("integration");
            }
            let (evsi, error) = posterior_rows_value(
                decision,
                base,
                states,
                weights,
                statistics.len(),
                branch_masses.as_deref(),
                posterior,
            )
            .ok_or("law")?;
            Ok(Recomputed {
                evsi: Some(evsi),
                evpi: base.evpi,
                replay: ReplayKind::AttestedLawArithmetic,
                error,
            })
        }
        (
            LawWire::DecisionValues { branch_probabilities, action_ids, values },
            IntegrationMethod::ExternallyComputed,
        ) => {
            let (rows, kk) = finite_rows(decision).ok_or("law")?;
            let n_actions = decision.action_ids.len();
            let mut left: Vec<&String> = action_ids.iter().collect();
            let mut right: Vec<&String> = decision.action_ids.iter().collect();
            left.sort();
            right.sort();
            if left != right {
                return Err("law");
            }
            if branch_probabilities.is_empty()
                || !probabilities(branch_probabilities)
                || !rectangular(values, branch_probabilities.len(), n_actions)
                || !values.iter().all(|row| row.iter().all(|v| v.is_finite()))
                || (branch_probabilities.iter().sum::<f64>() - 1.0).abs() > MASS_TOLERANCE
            {
                return Err("law");
            }
            let column: Vec<usize> = decision
                .action_ids
                .iter()
                .filter_map(|id| action_ids.iter().position(|v| v == id))
                .collect();
            let PriorWire::Draws { states } = &decision.prior else {
                return Err("law");
            };
            if !coherent_affine_branches(
                states,
                n_actions,
                |action, draw| rows[action][draw],
                branch_probabilities,
                |branch, action| values[branch][column[action]],
            ) {
                return Err("law");
            }
            let adm = admissible_indices(decision);
            let anchor = rows[adm[0]][0];
            let value = |branch: usize, action: usize| values[branch][column[action]] - anchor;
            let prior = coherent_action_means(
                kk,
                n_actions,
                |action, draw| rows[action][draw] - anchor,
                branch_probabilities,
                value,
            )
            .ok_or("law")?;
            let prior_best =
                adm.iter().map(|&action| prior[action]).fold(f64::NEG_INFINITY, f64::max);
            let after = CompensatedSum::of(
                branch_probabilities.iter().enumerate().filter(|(_, p)| **p > 0.0).map(|(y, p)| {
                    p * adm.iter().map(|&a| value(y, a)).fold(f64::NEG_INFINITY, f64::max)
                }),
            );
            Ok(Recomputed {
                evsi: Some(after - prior_best),
                evpi: base.evpi,
                replay: ReplayKind::AttestedValuesCombined,
                error: None,
            })
        }
        _ => Err("integration"),
    }
}
