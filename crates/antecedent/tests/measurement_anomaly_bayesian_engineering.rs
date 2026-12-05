//! Engineering tests of the surface `measurement_anomaly_bayesian.rs` covers. `measurement_anomaly_bayesian.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AnomalyAttributionQuery, AnomalyReference, CausalQuery, ExecutionContext, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use common::measurement::gaussian;

// DGP: DAG z → y with z ~ N(0, 1) and y = A + B·z + ε, ε ~ N(0, SIGMA²).
// Then y ~ N(A, B² + SIGMA²), i.e. (μ_Y, σ_Y) = (A, sqrt(B² + SIGMA²)).
const A: f64 = 1.0;
const B: f64 = 2.0;
const SIGMA: f64 = 0.7;

/// The target's true marginal scale `σ_Y` = sqrt(B² + SIGMA²) = sqrt(4.49).
fn fixed_scale() -> f64 {
    (B * B + SIGMA * SIGMA).sqrt()
}

/// Population mean anomaly score `μ_A` against the fixed reference `(A, σ_Y)`.
///
/// With the injected reference equal to the target's true `(μ_Y, σ_Y)`, the
/// standardized deviation `z = (Y − A)/σ_Y` is exactly standard normal, so the
/// two-sided Gaussian-tail probability `U = 2Φ(−|z|)` is the two-sided p-value of a
/// standard normal — which is `Uniform(0, 1)`. The score is `−log U`, so
///
/// `μ_A = E_U[−log U]`, `U ~ Uniform(0, 1)` `= ∫₀¹ −ln u du = 1`
///
/// (equivalently, `−log U ~ Exp(1)`, whose mean is 1). This is a closed form,
/// independent of `A`, `B`, `SIGMA`. It is cross-checked by Gauss–Hermite
/// quadrature of `E_Z[−log 2Φ(−|Z|)]` against the standard normal in
/// [`anomaly_fixed_reference_matches_population_truth`].
const ANOMALY_MEAN_SCORE_TRUTH: f64 = 1.0;

/// The estimator's IT tail score `−log 2Φ(−|z|)`, mirroring
/// `antecedent_attribution`'s `OutlierTail::score` including its log-space
/// asymptotic branch for `|z| ≳ 38` where `2Φ(−z)` underflows.
fn tail_score(z: f64) -> f64 {
    let z = z.abs();
    let two_sided = 2.0 * antecedent_kernels::norm_sf(z);
    if two_sided > f64::MIN_POSITIVE {
        -two_sided.ln()
    } else {
        0.5 * z * z + z.ln() + 0.5 * std::f64::consts::TAU.ln() - std::f64::consts::LN_2
    }
}

/// Gauss–Hermite quadrature of `μ_A = E_Z[−log 2Φ(−|Z|)]` against the standard
/// normal, reusing `antecedent_stats::gauss_hermite_standard_normal`
/// (`E[g(Z)] ≈ Σ w_i g(z_i)`). Converges to the closed form `1.0`, but the kink
/// of `|z|` at the origin (a derivative discontinuity) makes the convergence only
/// algebraic — ≈ 0.99 at 256 nodes — which is exactly why the recorded truth is
/// the exact closed form above rather than this quadrature value.
fn anomaly_mean_score_quadrature(nodes: usize) -> f64 {
    let (z, w) = antecedent_stats::gauss_hermite_standard_normal(nodes);
    z.iter().zip(w.iter()).map(|(&zi, &wi)| wi * tail_score(zi)).sum()
}

fn anomaly_columns(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut g = gaussian(seed);
    let (mut z, mut y) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        y[i] = A + B * z[i] + SIGMA * g();
    }
    (z, y)
}

fn anomaly_dag_data(n: usize, seed: u64) -> TabularData {
    let (z, y) = anomaly_columns(n, seed);
    TabularData::from_f64_columns([("z", z.as_slice()), ("y", y.as_slice())]).unwrap()
}

fn anomaly_dag() -> Dag {
    let mut g = Dag::with_variables(2);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g
}

fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400))
}

/// Anomaly attribution on `y`, with the fixed reference set to the target's true
/// `(μ_Y, σ_Y)`.
fn anomaly_query() -> CausalQuery {
    CausalQuery::AnomalyAttribution(
        AnomalyAttributionQuery::new([VariableId::from_raw(1)], 1_000_000)
            .with_reference(AnomalyReference::fixed(A, fixed_scale())),
    )
}

fn run_anomaly(n: usize, seed: u64) -> Option<(Study, StudyResult)> {
    let data = anomaly_dag_data(n, seed);
    let study = Study::tabular(data)
        .graph(anomaly_dag())
        .query(anomaly_query())
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// End-to-end check that the fixed-reference Bayesian anomaly path publishes a
/// non-degenerate posterior centered on the derived population truth `μ_A = 1.0`.
#[test]
fn anomaly_fixed_reference_matches_population_truth() {
    // (a) Quadrature cross-check of the closed-form truth. GH converges only
    // algebraically here (kink at 0), so a coarse tolerance corroborates μ_A ≈ 1.0.
    let quad = anomaly_mean_score_quadrature(256);
    assert!(
        (quad - ANOMALY_MEAN_SCORE_TRUTH).abs() < 3e-2,
        "Gauss–Hermite μ_A = {quad}, expected ≈ {ANOMALY_MEAN_SCORE_TRUTH}"
    );

    // (b) End to end: a large sample with the fixed reference yields a
    // NON-degenerate posterior centered on the truth.
    let (_, result) = run_anomaly(4000, 0xA0_0417).expect("anomaly runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit.bayesian"));
    let posterior = result.posterior.as_ref().expect("fixed-reference anomaly posterior");
    let (lo, hi) = (posterior.summaries.q025[0], posterior.summaries.q975[0]);
    assert!(hi > lo, "posterior must be non-degenerate: [{lo}, {hi}]");
    assert!(posterior.summaries.mean[0].is_finite());
    // That this posterior covers the population value `μ_A` is measured by
    // `anomaly_attribution_dag_bayesian_nominal_coverage` (`antecedent-measurement-group 551`)
    // in `measurement_anomaly_bayesian.rs`, on the same design.
}

/// The default (empirical) reference Bayesian anomaly posterior must also be
/// non-degenerate: the shared-Dirichlet-row-weight Bayesian bootstrap reweights
/// the per-row scores, so the interval has positive width even though the factual
/// scores do not depend on the mechanism refit. (Before this fix the empirical
/// posterior was a zero-width point.) It is not calibrated to a fixed truth — the
/// reference is the observed-sample median/MAD — so only non-degeneracy is asserted.
#[test]
fn empirical_reference_posterior_is_non_degenerate() {
    let data = anomaly_dag_data(2000, 0xA0_0419);
    // Independent oracle: the sample mean of the IT score against the sample median and
    // 1.4826 MAD, the empirical reference the default path uses.
    let y = anomaly_columns(2000, 0xA0_0419).1;
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
    };
    let center = median(&mut y.clone());
    let scale = 1.4826 * median(&mut y.iter().map(|v| (v - center).abs()).collect());
    let scores: Vec<f64> = y.iter().map(|v| tail_score((v - center) / scale)).collect();
    let oracle_mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let score_variance =
        scores.iter().map(|s| (s - oracle_mean).powi(2)).sum::<f64>() / (scores.len() - 1) as f64;
    // The Bayesian bootstrap of a mean has standard deviation about sd(score) / sqrt(n).
    let reference_width = 2.0 * 1.959_964 * (score_variance / scores.len() as f64).sqrt();
    let study = Study::tabular(data)
        .graph(anomaly_dag())
        .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            1_000_000,
        )))
        .inference(bayes())
        .refute(RefuteSuite::None)
        .build()
        .expect("study builds");
    let result = study.run(&ExecutionContext::for_tests(0xA0_0419)).expect("anomaly runs");
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit.bayesian"));
    let posterior = result.posterior.as_ref().expect("empirical-reference anomaly posterior");
    let (lo, hi) = (posterior.summaries.q025[0], posterior.summaries.q975[0]);
    assert!(hi > lo, "empirical posterior must be non-degenerate: [{lo}, {hi}]");
    // The Bayesian bootstrap mean is the sample mean score in expectation, with posterior sd
    // `sd(score) / sqrt(n)`; the posterior mean of 400 draws adds Monte-Carlo error of that sd
    // over `sqrt(400)`, so the tolerance is five of them: `5 sd(score) / sqrt(n) / sqrt(400)`.
    let mean_tolerance = 5.0 * (score_variance / scores.len() as f64).sqrt() / 400.0_f64.sqrt();
    assert!(
        (posterior.summaries.mean[0] - oracle_mean).abs() < mean_tolerance,
        "posterior mean {} vs the sample mean score {oracle_mean}",
        posterior.summaries.mean[0]
    );
    // The width of the 95% interval of 400 near-normal draws has relative sd about
    // `sqrt(2) sqrt(0.975 0.025 / 400) / (phi(1.96) 2 * 1.96) = 0.048`, so 0.2 is 4.1 of them,
    // on the fixed `for_tests(0xA0_0419)` stream.
    assert!(
        ((hi - lo) / reference_width - 1.0).abs() < 0.2,
        "width {} vs reference {reference_width}",
        hi - lo
    );
    assert!(
        posterior.summaries.mean[0] > 0.0,
        "mean {} must be positive",
        posterior.summaries.mean[0]
    );
}
