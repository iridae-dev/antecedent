//! Coverage test for `AnomalyAttribution / Dag / explicit / Bayesian`.
//!
//! The IT anomaly score is `−log 2Φ(−|y − center|/scale)` against a reference
//! `(center, scale)`. With the default *empirical* reference the reference is the
//! observed sample's robust median / `1.4826·MAD`, so the mean anomaly score has
//! no fixed population value to cover. Injecting a **fixed** reference equal to the
//! target's true `(μ_Y, σ_Y)` turns the mean anomaly score into a fixed functional
//! of the target's law, and the Bayesian path publishes its Bayesian-bootstrap
//! (shared Dirichlet row-weight) posterior — a genuine credible interval for that
//! functional rather than a degenerate point.
//!
//! Ignored tests run via `assurance/measurement.sh`. The non-ignored test
//! checks the population truth end to end and does not emit a coverage record.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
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
use common::measurement::{
    CoverageTally, RecordKey, SampleGrid, gaussian, map_replicates, n_sim, stream_seed,
};
use common::measurement_bind::bind_all;
use common::reported::{GATE_LEVEL, REPORTED_LEVEL, gate, posterior_pair, record_pair, skip_pair};

// DGP: DAG z → y with z ~ N(0, 1) and y = A + B·z + ε, ε ~ N(0, SIGMA²).
// Then y ~ N(A, B² + SIGMA²), i.e. (μ_Y, σ_Y) = (A, sqrt(B² + SIGMA²)).
const A: f64 = 1.0;
const B: f64 = 2.0;
const SIGMA: f64 = 0.7;
const ANOMALY_N: usize = 1000;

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

fn keyed(test: &'static str, level: f64) -> CoverageTally {
    CoverageTally::for_record(
        RecordKey { test, dgp: "anomaly_dag_data", interval: "posterior_quantile" },
        level,
    )
}

#[doc = "antecedent-measurement-group 551 grid"]
#[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_bayesian_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn anomaly_attribution_dag_bayesian_nominal_coverage() {
    let mut tallies = [
        keyed("anomaly_attribution_dag_bayesian_nominal_coverage", REPORTED_LEVEL),
        keyed("anomaly_attribution_dag_bayesian_nominal_coverage", GATE_LEVEL),
    ];
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0xA0_0417, rep);
        let (study, result) = run_anomaly(SampleGrid::HEAVY.n(ANOMALY_N), seed)?;
        let intervals = posterior_pair(&result, 0);
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some("gcm.fit.bayesian"));
            assert!(
                intervals[0].is_some(),
                "the fixed-reference anomaly posterior must publish an interval"
            );
            // The whole point of the fixed-reference Bayesian bootstrap: the
            // interval is not the degenerate point the empirical reference gives.
            let (lo, hi) = intervals[0].expect("interval present");
            assert!(hi > lo, "posterior interval must be non-degenerate: [{lo}, {hi}]");
        }
        Some((study, result, intervals))
    });
    for scored in &runs {
        let Some((study, result, intervals)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        let [first, second] = &mut tallies;
        bind_all(&mut [first, second], study, result);
        // Truth μ_A = 1.0, derived on `ANOMALY_MEAN_SCORE_TRUTH` (uniform two-sided
        // p-value ⇒ −log U ~ Exp(1), mean 1; Gauss–Hermite cross-check above).
        record_pair(&mut tallies, *intervals, ANOMALY_MEAN_SCORE_TRUTH);
    }
    gate(&tallies, &[None, None]);
}
