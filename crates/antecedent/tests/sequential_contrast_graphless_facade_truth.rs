//! The sequential contrast rows checked through the study facade against the exact
//! uncertainty laws the kernel checks use.
//!
//! The kernel checks hand ten frozen scores to the interval and posterior kernels. The facade
//! takes a panel, cross-fits the scores and publishes them with the uncertainty, so the same
//! truth is applied to the published scores:
//!
//! * Wald: centre `mean(d)`, standard error `sqrt(sum (d_i - centre)^2 / (n (n - 1)))` and the
//!   interval `centre -/+ z se` with `z = 1.959963984540054` (the 0.975 normal quantile).
//! * Posterior: the contrast draw is the Dirichlet(1, ..., 1)-weighted mean of the contrast
//!   scores, whose exact law has mean `mean(d)` and variance `sum (d_i - mean)^2 / (n (n + 1))`.
//!   The published draw mean and standard deviation are compared with those exact moments at
//!   five Monte Carlo standard errors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "simulation dimensions are small counts"
)]

use std::sync::Arc;

use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult};
use antecedent_core::{CausalQuery, ExecutionContext, SequentialContrastQuery, VariableId};
use antecedent_data::TabularData;
use antecedent_io_core::graphless_support::{GraphlessSupportKey, graphless_missing_evidence};

const FAMILY: &str = "sequential_contrast";
const DESIGN: &str = "two_decision_always_versus_never";
const WALD_METHOD: &str = "crossfit_augmented_scores_wald";
const WALD_CLAIM: &str = "pointwise_95_normal_interval";
const POSTERIOR_METHOD: &str = "crossfit_augmented_scores_bayesian_bootstrap";
const POSTERIOR_CLAIM: &str = "pointwise_95_posterior_quantiles";
const POSTERIOR_ROW_CODE: &str = "estimate.design_posterior.graphless_support";
const SUBJECTS: usize = 400;
const FOLDS: usize = 5;
const DRAWS: usize = 20_000;
/// The 0.975 quantile of the standard normal.
const Z_975: f64 = 1.959_963_984_540_054;

/// A fixed-seed generator for the simulated panel.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }

    /// Mean zero, unit variance, bounded.
    fn bounded(&mut self) -> f64 {
        3.0_f64.sqrt() * (2.0 * self.uniform() - 1.0)
    }
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Columns `l0, a0, l1, a1, y`: bounded histories, logistic action probabilities close to one
/// half, `l1 = .5 l0 + .8 a0 + .5 u` and `y = 1 + .5 l0 + a0 + 1.5 a1 + .4 l1 + e`.
fn panel(n: usize, seed: u64) -> TabularData {
    let mut stream = Stream(seed);
    let (mut l0s, mut a0s, mut l1s, mut a1s, mut ys) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let l0 = stream.bounded();
        let a0 = f64::from(stream.uniform() < expit(0.2 * l0));
        let l1 = 0.5 * l0 + 0.8 * a0 + 0.5 * stream.bounded();
        let a1 = f64::from(stream.uniform() < expit(0.2 * (l1 - 0.4)));
        ys.push(1.0 + 0.5 * l0 + a0 + 1.5 * a1 + 0.4 * l1 + stream.normal());
        l0s.push(l0);
        a0s.push(a0);
        l1s.push(l1);
        a1s.push(a1);
    }
    TabularData::from_f64_columns([
        ("l0", l0s.as_slice()),
        ("a0", a0s.as_slice()),
        ("l1", l1s.as_slice()),
        ("a1", a1s.as_slice()),
        ("y", ys.as_slice()),
    ])
    .unwrap()
}

/// Always treat against never treat, five balanced folds.
fn query() -> SequentialContrastQuery {
    SequentialContrastQuery {
        outcome: v(4),
        first_treatment: v(1),
        second_treatment: v(3),
        baseline: Arc::from([v(0)]),
        intermediate: Arc::from([v(2)]),
        active: [1, 1],
        control: [0, 0],
        fold_of_row: (0..SUBJECTS).map(|row| (row % FOLDS) as u32).collect(),
        fold_count: FOLDS as u32,
        min_probability: 0.05,
    }
}

fn run(inference: Option<InferenceMode>) -> StudyResult {
    let data = panel(SUBJECTS, 31);
    let builder = Study::tabular(data.clone()).query(CausalQuery::SequentialContrast(query()));
    let builder = match inference {
        Some(mode) => builder.inference(mode),
        None => builder,
    };
    let ctx = ExecutionContext::for_tests(0x7E57);
    let prepared = builder.build().unwrap().prepare(&ctx).unwrap();
    prepared.estimate(&data, &ctx).unwrap()
}

/// Whether this build admits the row: a development build every row with an admitted compile
/// recipe, a release build only a row whose records are current.
fn admits(method: &str, inference_claim: &str) -> bool {
    cfg!(feature = "development")
        || graphless_missing_evidence(GraphlessSupportKey {
            family: FAMILY,
            design: DESIGN,
            method,
            inference_claim,
        })
        .is_empty()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn sum_of_squares(values: &[f64]) -> f64 {
    let centre = mean(values);
    values.iter().map(|value| (value - centre) * (value - centre)).sum()
}

/// Existing declaration; SE and normal interval against the exact formulas over the published
/// scores (scores themselves come from the estimator).
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_wald_interval_is_the_exact_standard_error_and_normal_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "sequential_contrast:two_decision_always_versus_never:crossfit_augmented_scores_wald:pointwise_95_normal_interval"
    );
    let result = run(None);
    let fit = result.sequential_contrast().expect("a sequential contrast");
    if admits(WALD_METHOD, WALD_CLAIM) {
        assert!(result.states_section_row(), "five folds, 400 subjects, probabilities in floor");
    }
    let scores = &fit.contrast_scores;
    assert_eq!(scores.len(), SUBJECTS);
    for ((d, a), c) in scores.iter().zip(fit.active_scores.iter()).zip(fit.control_scores.iter()) {
        assert!((d - (a - c)).abs() < 1e-12);
    }
    let n = scores.len() as f64;
    let centre = mean(scores);
    let standard_error = (sum_of_squares(scores) / ((n - 1.0) * n)).sqrt();
    let rel = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
    assert!(rel(fit.contrast, centre), "{} vs {centre}", fit.contrast);
    assert!(rel(fit.active_mean, mean(&fit.active_scores)));
    assert!(rel(fit.control_mean, mean(&fit.control_scores)));
    assert_eq!(fit.coverage.to_bits(), 0.95_f64.to_bits());
    let published = fit.standard_error.expect("a normal-interval report");
    assert!(rel(published, standard_error), "{published} vs {standard_error}");
    let [lower, upper] = fit.interval.expect("a normal interval");
    assert!(rel(lower, centre - Z_975 * standard_error), "{lower}");
    assert!(rel(upper, centre + Z_975 * standard_error), "{upper}");
}

/// Existing declaration; posterior moments against the exact Dirichlet moments of the published
/// scores.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_posterior_has_the_exact_moments_of_the_dirichlet_weighted_contrast() {
    antecedent::evidence_unit!(
        "graphless",
        "sequential_contrast:two_decision_always_versus_never:crossfit_augmented_scores_bayesian_bootstrap:pointwise_95_posterior_quantiles"
    );
    let result = run(Some(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS))));
    if admits(POSTERIOR_METHOD, POSTERIOR_CLAIM) {
        let row = result
            .diagnostics
            .iter()
            .find(|diagnostic| diagnostic.code.as_ref() == POSTERIOR_ROW_CODE)
            .expect("the fit states its support row");
        assert!(
            row.fields.iter().any(
                |(name, value)| name.as_ref() == "method" && value.as_ref() == POSTERIOR_METHOD
            ),
            "{:?}",
            row.fields
        );
    }
    let fit = result.sequential_contrast().expect("a sequential contrast");
    let scores = &fit.contrast_scores;
    let n = scores.len() as f64;
    let exact_mean = mean(scores);
    let exact_variance = sum_of_squares(scores) / (n * (n + 1.0));
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().expect("the contrast column");
    let summaries = &posterior.summaries;
    assert_eq!(summaries.n_draws, DRAWS);
    let draws = DRAWS as f64;
    let sd = exact_variance.sqrt();
    let mean_tolerance = 5.0 * sd / draws.sqrt();
    assert!(
        (summaries.mean[column] - exact_mean).abs() < mean_tolerance,
        "posterior mean {} vs exact {exact_mean} (tolerance {mean_tolerance})",
        summaries.mean[column]
    );
    let sd_tolerance = 5.0 * sd / (2.0 * draws).sqrt();
    assert!(
        (summaries.sd[column] - sd).abs() < sd_tolerance,
        "posterior sd {} vs exact {sd} (tolerance {sd_tolerance})",
        summaries.sd[column]
    );
    assert!(summaries.q025[column] < exact_mean && exact_mean < summaries.q975[column]);
}
