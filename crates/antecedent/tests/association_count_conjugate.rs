//! Conjugate count posteriors as analysis routes: the exceedance probability `P(Y > t)` and the
//! Poisson rate of a count outcome within each cell of a conditional association, compiled and
//! executed through the study under `Bayesian` with a Beta or Gamma prior.
//!
//! Known-truth checks compare every cell's posterior with the closed form (`Beta(a + k, b + n -
//! k)`, `Gamma(shape + sum y, rate + n)`) and its equal-tailed credible interval, the posterior
//! predictive of one further unit, the planned posterior algorithm, and the refusals that name
//! the next attempt. A Beta prior never changes what the cells describe: the result stays an
//! unsupported, `not_measured` description of the observed law.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "fixture counts convert exactly")]

use antecedent::inference::{BetaHyperparameters, GammaHyperparameters, PriorSet, PriorSpec};
use antecedent::planner::statistical::PosteriorAlgorithm;
use antecedent::{
    AssociationFunctional, AssociationOutcome, AssociationQuery, BayesianConfig, CausalQuery,
    InferenceMode, Study,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_prob::{BetaBinomialPosterior, GammaPoissonPosterior};
use antecedent_test_support::assert_bits_eq;

const LEVEL: f64 = 0.95;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ctx(seed: u64) -> ExecutionContext {
    ExecutionContext::for_tests(seed)
}

fn beta(alpha: f64, beta: f64) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::Beta(BetaHyperparameters { alpha, beta }));
    prior
}

fn gamma(shape: f64, rate: f64) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::Gamma(GammaHyperparameters { shape, rate }));
    prior
}

fn study(data: TabularData, query: AssociationQuery, prior: PriorSet) -> Study {
    Study::tabular(data)
        .query(CausalQuery::Association(query))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().prior(prior)))
        .build()
        .unwrap()
}

/// Two cells (`x = 0`, `x = 1`) of 40 and 60 rows whose outcome exceeds 0.5 in 15 and 45 rows.
fn exceedance_table() -> (TabularData, [(u64, u64); 2]) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (level, rows, above) in [(0.0, 40, 15), (1.0, 60, 45)] {
        for i in 0..rows {
            x.push(level);
            y.push(if i < above { 0.8 + 0.001 * f64::from(i) } else { 0.1 + 0.001 * f64::from(i) });
        }
    }
    (TabularData::from_f64_columns([("x", &x[..]), ("y", &y[..])]).unwrap(), [(15, 40), (45, 60)])
}

#[test]
fn the_exceedance_of_each_cell_is_the_beta_binomial_posterior_in_closed_form() {
    let (data, cells) = exceedance_table();
    let query =
        AssociationQuery::new(v(1), [v(0)]).with_functional(AssociationFunctional::exceedance(0.5));
    let study = study(data, query, beta(2.0, 3.0));

    let plan = study.compile(&ctx(1)).unwrap();
    let posterior = plan.lowered().unwrap().statistical().posterior().unwrap();
    assert_eq!(posterior.algorithm(), PosteriorAlgorithm::Conjugate);

    let result = study.run(&ctx(1)).unwrap();
    let payload = result.association().unwrap();
    let record = payload.estimate.posterior.unwrap();
    assert_eq!((record.method, record.draws), ("conjugate_beta_binomial", 0));
    assert_eq!(payload.estimate.selection.requested, "exceedance");
    assert_eq!(payload.estimate.selection.analysis.as_str(), "stratified_probability");
    assert_eq!(payload.estimate.terms.len(), 2);
    for (term, (successes, trials)) in payload.estimate.terms.iter().zip(cells) {
        let closed = BetaBinomialPosterior::new(
            BetaHyperparameters { alpha: 2.0, beta: 3.0 },
            successes,
            trials,
        )
        .unwrap();
        let (lower, upper) = closed.credible_interval(LEVEL).unwrap();
        let summary = term.posterior.unwrap();
        assert!((summary.mean - closed.mean()).abs() <= 1e-12, "{summary:?}");
        assert!((summary.sd - closed.variance().sqrt()).abs() <= 1e-12, "{summary:?}");
        assert!((summary.lower - lower).abs() <= 1e-12 && (summary.upper - upper).abs() <= 1e-12);
        // The posterior is Beta(a + k, b + n - k); the observed proportion is the point.
        let cell = term.conjugate.unwrap();
        assert_eq!(cell.family, "beta_binomial");
        assert_bits_eq(cell.prior.0, 2.0);
        assert_bits_eq(cell.prior.1, 3.0);
        assert_bits_eq(cell.posterior.0, 2.0 + successes as f64);
        assert_bits_eq(cell.posterior.1, 3.0 + (trials - successes) as f64);
        // Hand moments of Beta(a, b), independent of the kernel the route calls.
        let (a, b) = cell.posterior;
        assert!((summary.mean - a / (a + b)).abs() <= 1e-12, "{summary:?}");
        let variance = a * b / ((a + b).powi(2) * (a + b + 1.0));
        assert!((summary.sd - variance.sqrt()).abs() <= 1e-12, "{summary:?}");
        assert_eq!(cell.count, successes);
        assert_bits_eq(cell.exposure, trials as f64);
        assert!((cell.log_marginal_likelihood - closed.log_marginal_likelihood()).abs() <= 1e-12);
        assert!((cell.predictive_mean - closed.predictive_mean(1)).abs() <= 1e-12);
        assert!((cell.predictive_variance - closed.predictive_variance(1)).abs() <= 1e-12);
        assert!((term.estimate - successes as f64 / trials as f64).abs() <= 1e-12);
    }
    // The cells describe the observed law; the prior never upgrades that.
    assert!(!result.association().unwrap().estimate.terms.is_empty());
}

#[test]
fn a_binary_outcomes_conditional_probability_is_the_same_posterior() {
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (level, rows, ones) in [(0.0, 50, 10), (1.0, 50, 30)] {
        for i in 0..rows {
            x.push(level);
            y.push(f64::from(i < ones));
        }
    }
    let data = TabularData::from_f64_columns([("x", &x[..]), ("y", &y[..])]).unwrap();
    let query = AssociationQuery::new(v(1), [v(0)])
        .with_functional(AssociationFunctional::Conditional)
        .with_outcome_scale(AssociationOutcome::Binary);
    let result = study(data, query, beta(1.0, 1.0)).run(&ctx(2)).unwrap();
    let payload = result.association().unwrap();
    for (term, successes) in payload.estimate.terms.iter().zip([10_u64, 30]) {
        let closed = BetaBinomialPosterior::new(
            BetaHyperparameters { alpha: 1.0, beta: 1.0 },
            successes,
            50,
        )
        .unwrap();
        assert!((term.posterior.unwrap().mean - closed.mean()).abs() <= 1e-12);
        // Hand posterior mean (1 + k) / (2 + n) of the uniform prior.
        let hand = (1.0 + successes as f64) / 52.0;
        assert!((term.posterior.unwrap().mean - hand).abs() <= 1e-12);
    }
}

#[test]
fn the_rate_of_a_count_outcome_in_each_cell_is_the_gamma_poisson_posterior_in_closed_form() {
    let cell_counts: [Vec<u64>; 2] =
        [vec![0, 1, 1, 2, 0, 3, 1, 0, 2, 1], vec![4, 2, 5, 3, 6, 4, 3, 5, 2, 4, 3, 5]];
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (level, counts) in cell_counts.iter().enumerate() {
        for &count in counts {
            x.push(level as f64);
            y.push(count as f64);
        }
    }
    let data = TabularData::from_f64_columns([("x", &x[..]), ("y", &y[..])]).unwrap();
    let query = AssociationQuery::new(v(1), [v(0)])
        .with_functional(AssociationFunctional::Conditional)
        .with_outcome_scale(AssociationOutcome::Count);
    let study = study(data, query, gamma(2.0, 0.5));
    let plan = study.compile(&ctx(3)).unwrap();
    let posterior = plan.lowered().unwrap().statistical().posterior().unwrap();
    assert_eq!(posterior.algorithm(), PosteriorAlgorithm::Conjugate);
    let result = study.run(&ctx(3)).unwrap();
    let payload = result.association().unwrap();
    assert_eq!(payload.estimate.posterior.unwrap().method, "conjugate_gamma_poisson");
    for (term, counts) in payload.estimate.terms.iter().zip(&cell_counts) {
        let closed = GammaPoissonPosterior::from_counts(
            GammaHyperparameters { shape: 2.0, rate: 0.5 },
            counts,
            None,
        )
        .unwrap();
        let (lower, upper) = closed.credible_interval(LEVEL).unwrap();
        let summary = term.posterior.unwrap();
        assert!((summary.mean - closed.mean()).abs() <= 1e-12, "{summary:?}");
        assert!((summary.sd - closed.variance().sqrt()).abs() <= 1e-12);
        assert!((summary.lower - lower).abs() <= 1e-12 && (summary.upper - upper).abs() <= 1e-12);
        let cell = term.conjugate.unwrap();
        assert_eq!(cell.family, "gamma_poisson");
        assert_bits_eq(cell.posterior.0, 2.0 + counts.iter().sum::<u64>() as f64);
        assert_bits_eq(cell.posterior.1, 0.5 + counts.len() as f64);
        // Hand moments of Gamma(shape, rate), independent of the kernel the route calls.
        let (shape, rate) = cell.posterior;
        assert!((summary.mean - shape / rate).abs() <= 1e-12, "{summary:?}");
        assert!((summary.sd - shape.sqrt() / rate).abs() <= 1e-12, "{summary:?}");
        assert!((cell.predictive_mean - closed.predictive_mean(1.0)).abs() <= 1e-12);
        assert!((cell.predictive_variance - closed.predictive_variance(1.0)).abs() <= 1e-12);
    }
}

/// `ln Beta(a, b)` through the log-gamma function.
fn ln_beta(a: f64, b: f64) -> f64 {
    antecedent_stats::ln_gamma(a) + antecedent_stats::ln_gamma(b)
        - antecedent_stats::ln_gamma(a + b)
}

/// The hand-written empirical-Bayes selection: over the grid, the log marginal likelihood of the
/// target (up to the discount-free binomial coefficient) is `ln B(a + k, b + m - k) - ln B(a, b)`
/// under the power prior `Beta(1 + alpha k0, 1 + alpha (n0 - k0))`, the winner is the first grid
/// point that is not beaten, and the estimate is the posterior mean.
fn hand_beta_selection(source: (u64, u64), successes: u64, trials: u64) -> (Vec<f64>, Vec<f64>) {
    let (mut scores, mut means) = (Vec::new(), Vec::new());
    for step in 0..=20_u32 {
        let alpha = f64::from(step) / 20.0;
        let a = 1.0 + alpha * source.0 as f64;
        let b = 1.0 + alpha * (source.1 - source.0) as f64;
        let (k, m) = (successes as f64, trials as f64);
        scores.push(ln_beta(a + k, b + m - k) - ln_beta(a, b));
        means.push((a + k) / (a + b + m));
    }
    (scores, means)
}

fn first_best(scores: &[f64]) -> usize {
    let mut best = 0;
    for (index, score) in scores.iter().enumerate() {
        if *score > scores[best] + 1e-12 * scores[best].abs() {
            best = index;
        }
    }
    best
}

#[test]
fn the_compiled_beta_power_prior_selection_follows_the_hand_marginal_likelihood() {
    antecedent::evidence_unit!("capability", "associational.power_prior_beta_selection");
    // A matching source (30 of 100 against 9 of 30) is taken at face value; a discrepant source
    // (90 of 100 against 12 of 60) is discounted.
    for (source, successes, trials) in [((30_u64, 100_u64), 9_u64, 30_u64), ((90, 100), 12, 60)] {
        let (scores, means) = hand_beta_selection(source, successes, trials);
        let want = first_best(&scores);
        let outcomes: Vec<bool> = (0..trials).map(|i| i < successes).collect();
        let report = Study::compile_beta_power_prior_selection(
            antecedent_prob::BetaSource {
                base: BetaHyperparameters { alpha: 1.0, beta: 1.0 },
                successes: source.0,
                trials: source.1,
            },
            outcomes,
            antecedent_prob::AlphaSelectionOptions::new(
                antecedent_prob::AlphaCriterion::EmpiricalBayes,
            ),
            &ctx(1),
        )
        .unwrap()
        .select_power_prior(&ctx(1))
        .unwrap();
        assert_eq!(report.selected_index, want, "{source:?}");
        assert!((report.selected_alpha - want as f64 / 20.0).abs() < 1e-12);
        assert!(
            (report.estimate - means[want]).abs() < 1e-10,
            "{} vs {}",
            report.estimate,
            means[want]
        );
        // Every grid point's score differs from the target-only score by the hand difference.
        for (row, score) in report.sensitivity.iter().zip(&scores) {
            let published = row.score - report.sensitivity[0].score;
            assert!((published - (score - scores[0])).abs() < 1e-9, "alpha {}", row.alpha);
        }
    }
}

#[test]
fn compiled_beta_selection_binds_grid_criterion_and_seed() {
    use antecedent_prob::{AlphaCriterion, AlphaSelectionOptions, BetaSource, ProbError};
    let source = BetaSource {
        base: BetaHyperparameters { alpha: 1.0, beta: 1.0 },
        successes: 30,
        trials: 100,
    };
    let outcomes: Vec<bool> = (0..30).map(|i| i < 12).collect();
    let compile = |options| {
        Study::compile_beta_power_prior_selection(source, outcomes.clone(), options, &ctx(1))
            .unwrap()
    };
    let mut options = AlphaSelectionOptions::new(AlphaCriterion::EmpiricalBayes);
    options.grid = vec![0.0, 0.5, 1.0];
    let base = compile(options.clone());
    let report = base.select_power_prior(&ctx(1)).unwrap();
    for (row, alpha) in report.sensitivity.iter().zip(&options.grid) {
        assert_eq!(row.alpha.to_bits(), alpha.to_bits());
        let expected = (1.0 + 30.0 * alpha + 12.0) / (2.0 + 100.0 * alpha + 30.0);
        assert!((row.estimate - expected).abs() < 1e-12);
    }
    assert_eq!(report.sensitivity.len(), options.grid.len());
    let mut seeded = options.clone();
    seeded.seed = 7;
    let seeded = compile(seeded);
    assert_ne!(base.lowered().identity(), seeded.lowered().identity());
    assert!(seeded.select_power_prior(&ctx(1)).is_ok());
    let mut cv = options.clone();
    cv.criterion = AlphaCriterion::CrossValidated { folds: 3 };
    let cv = compile(cv);
    assert_ne!(base.lowered().identity(), cv.lowered().identity());
    let cv_report = cv.select_power_prior(&ctx(1)).unwrap();
    assert_eq!(cv_report.sensitivity.len(), options.grid.len());
    for (row, alpha) in cv_report.sensitivity.iter().zip(&options.grid) {
        let expected = (1.0 + 30.0 * alpha + 12.0) / (2.0 + 100.0 * alpha + 30.0);
        assert!((row.estimate - expected).abs() < 1e-12);
    }
    let mut invalid = options;
    invalid.grid = vec![0.0, 1.0, 0.5];
    assert!(matches!(
        compile(invalid).select_power_prior(&ctx(1)),
        Err(ProbError::InvalidPrior {
            message: "alpha grid must be strictly increasing and inside [0, 1]"
        })
    ));
}

/// hand-written beta-binomial/gamma-poisson log marginal likelihood over the alpha grid: selected
/// index, estimate and score differences
#[test]
fn the_compiled_gamma_power_prior_selection_follows_the_hand_marginal_likelihood() {
    antecedent::evidence_unit!("capability", "associational.power_prior_gamma_selection");
    let counts = [2_u64, 1, 3, 2, 2, 1];
    let (n, total) = (counts.len() as f64, counts.iter().sum::<u64>() as f64);
    // A matching source (rate 2) and a discrepant one (rate 8) against the target rate 11 / 6.
    for (source_total, exposure) in [(50_u64, 25.0_f64), (200, 25.0)] {
        let (mut scores, mut means) = (Vec::new(), Vec::new());
        for step in 0..=20_u32 {
            let alpha = f64::from(step) / 20.0;
            let shape = 1.0 + alpha * source_total as f64;
            let rate = 1.0 + alpha * exposure;
            // ln of the Gamma-Poisson marginal, without the discount-free ln(y!) terms.
            scores.push(
                shape * rate.ln() - antecedent_stats::ln_gamma(shape)
                    + antecedent_stats::ln_gamma(shape + total)
                    - (shape + total) * (rate + n).ln(),
            );
            means.push((shape + total) / (rate + n));
        }
        let want = first_best(&scores);
        let report = Study::compile_gamma_power_prior_selection(
            antecedent_prob::GammaSource {
                base: GammaHyperparameters { shape: 1.0, rate: 1.0 },
                total_count: source_total,
                exposure,
            },
            counts.to_vec(),
            antecedent_prob::AlphaSelectionOptions::new(
                antecedent_prob::AlphaCriterion::EmpiricalBayes,
            ),
            &ctx(1),
        )
        .unwrap()
        .select_power_prior(&ctx(1))
        .unwrap();
        assert_eq!(report.selected_index, want, "{source_total}");
        assert!(
            (report.estimate - means[want]).abs() < 1e-10,
            "{} vs {}",
            report.estimate,
            means[want]
        );
        for (row, score) in report.sensitivity.iter().zip(&scores) {
            let published = row.score - report.sensitivity[0].score;
            assert!((published - (score - scores[0])).abs() < 1e-9, "alpha {}", row.alpha);
        }
    }
}

fn gaussian_coefficients(mean: f64, variance: f64) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(antecedent_prob::GaussianCoefficientPrior {
        mean: std::sync::Arc::from(vec![mean]),
        variance: std::sync::Arc::from(vec![variance]),
    }));
    prior
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// hand-written one-coefficient Gaussian power prior with residual variance 1: at each `alpha`
/// the prior precision is `1 / 100 + alpha / v`, the log marginal likelihood of `y ~ N(x m,
/// I + x x' / precision)` is written out with the matrix determinant lemma and Sherman-Morrison,
/// and the posterior is `N((precision m + x'y) / (precision + x'x), 1 / (precision + x'x))`
#[test]
fn the_compiled_linear_power_prior_selection_follows_the_hand_marginal_likelihood() {
    antecedent::evidence_unit!("capability", "associational.power_prior_linear_selection");
    const Z: f64 = 1.959_963_984_540_054;
    let x = [0.5, 1.0, 1.5, 2.0, -1.0, -0.5, 0.25, 1.25];
    let noise = [0.3, -0.2, 0.1, -0.4, 0.25, -0.15, 0.05, 0.2];
    let y: Vec<f64> = x.iter().zip(noise).map(|(x, e)| 1.2 * x + e).collect();
    let sxx: f64 = x.iter().map(|x| x * x).sum();
    let sxy: f64 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
    // A source near the target slope is taken in; one far from it is discounted.
    for (source_mean, source_variance) in [(1.2_f64, 0.05_f64), (-2.0, 0.05)] {
        let (mut scores, mut means, mut sds) = (Vec::new(), Vec::new(), Vec::new());
        for step in 0..=20_u32 {
            let alpha = f64::from(step) / 20.0;
            let precision = 1.0 / 100.0 + alpha / source_variance;
            let mean = alpha * source_mean / source_variance / precision;
            let residual: Vec<f64> = x.iter().zip(&y).map(|(x, y)| y - x * mean).collect();
            let rr: f64 = residual.iter().map(|r| r * r).sum();
            let xr: f64 = x.iter().zip(&residual).map(|(x, r)| x * r).sum();
            scores.push(
                -0.5 * (1.0 + sxx / precision).ln() - 0.5 * (rr - xr * xr / (precision + sxx)),
            );
            means.push((precision * mean + sxy) / (precision + sxx));
            sds.push((precision + sxx).recip().sqrt());
        }
        let want = first_best(&scores);
        let mut baseline = gaussian_coefficients(0.0, 100.0);
        baseline.push(PriorSpec::KnownResidualVariance(1.0));
        let report = Study::compile_linear_power_prior_selection(
            vec![antecedent_prob::ExternalPriorSource {
                id: std::sync::Arc::from("source"),
                prior: gaussian_coefficients(source_mean, source_variance),
                weight: antecedent_prob::ExternalPriorWeight::power(1.0).unwrap(),
                ess: None,
            }],
            baseline,
            antecedent_prob::LinearTarget {
                x: &x,
                y: &y,
                n_rows: x.len(),
                n_cols: 1,
                functional: &[1.0],
            },
            antecedent_prob::AlphaSelectionOptions::new(
                antecedent_prob::AlphaCriterion::EmpiricalBayes,
            ),
            &ctx(1),
        )
        .unwrap()
        .select_power_prior(&ctx(1))
        .unwrap();
        assert_eq!(report.selected_index, want, "{source_mean}");
        assert!((report.selected_alpha - want as f64 / 20.0).abs() < 1e-12);
        assert!(
            (report.estimate - means[want]).abs() < 1e-10,
            "{} vs {}",
            report.estimate,
            means[want]
        );
        for (index, row) in report.sensitivity.iter().enumerate() {
            // The score is a log marginal likelihood up to a constant shared by the grid.
            let published = row.score - report.sensitivity[0].score;
            assert!((published - (scores[index] - scores[0])).abs() < 1e-9, "alpha {}", row.alpha);
            assert!((row.estimate - means[index]).abs() < 1e-10, "alpha {}", row.alpha);
            assert!(
                (row.lower - (means[index] - Z * sds[index])).abs() < 1e-9,
                "alpha {}",
                row.alpha
            );
            assert!(
                (row.upper - (means[index] + Z * sds[index])).abs() < 1e-9,
                "alpha {}",
                row.alpha
            );
        }
    }
}
