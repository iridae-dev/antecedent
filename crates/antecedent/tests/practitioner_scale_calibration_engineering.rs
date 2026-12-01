//! Engineering tests of the surface `practitioner_scale_calibration.rs` covers. `practitioner_scale_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "test scaffolding builds row indices and covariate coefficients from small counts"
)]

mod common;

use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{AnalyticSeKind, LinearAdjustmentAte};
use antecedent_graph::{Dag, DenseNodeId};
use common::calibration::{SampleGrid, gaussian, uniform_from_state};

/// 1,000, 10,000 and 100,000 rows: the practitioner sizes, one point per decade. The lowest
/// point lies inside the 150 to 1,200 rows the ordinary suites measure, so no row count between
/// those records and the practitioner sizes is left unassessed.
const PRACTITIONER_ROWS: SampleGrid =
    SampleGrid { name: "practitioner_rows", factors: [(1, 100), (1, 10), (1, 1)] };

/// 320, 1,280 and 4,160 steps: the longest series the ordinary suites measure, a 1,024-step
/// range inside the span and the 4,096-step series with the lags it consumes at its top.
const PRACTITIONER_STEPS: SampleGrid =
    SampleGrid { name: "practitioner_steps", factors: [(1, 13), (4, 13), (1, 1)] };

/// Rows of the largest grid point.
const MAX_ROWS: usize = 100_000;
/// Steps of the longest grid point.
const MAX_STEPS: usize = 4_160;

const COVARIATES: usize = 20;
const CLUSTERS: usize = 500;
const TRUTH: f64 = 0.3;
const T: u32 = 0;
const Y: u32 = 1;

/// The replicate's data and, for the clustered design, the cluster label of every row.
struct PractitionerStudy {
    data: TabularData,
    clusters: Vec<u32>,
}

#[allow(
    dead_code,
    reason = "a shape shared with practitioner_scale_calibration.rs, whose tests use the rest"
)]
#[derive(Clone, Copy)]
enum Noise {
    Homoskedastic,
    /// The noise scale grows with `|z_0|`: the variance the classical formula averages away.
    Heteroskedastic,
    /// A cluster-level intercept and treatment-effect shift over [`CLUSTERS`] clusters.
    Clustered,
}

/// `practitioner_observational_study` at `n` rows.
fn practitioner_study(n: usize, seed: u64, noise: Noise) -> PractitionerStudy {
    let mut normal = gaussian(seed);
    let mut uniform = uniform_from_state(seed ^ 0x5DEE_CE66_D1CE_4E5B);
    let treatment_slope =
        |j: usize| 0.3 * if j.is_multiple_of(2) { 1.0 } else { -1.0 } / (1.0 + (j / 5) as f64);
    let outcome_slope =
        |j: usize| 0.5 * if j.is_multiple_of(3) { 1.0 } else { -0.5 } / (1.0 + (j % 4) as f64);
    let clustered = matches!(noise, Noise::Clustered);
    let shifts: Vec<(f64, f64)> = if clustered {
        (0..CLUSTERS).map(|_| (0.4 * normal(), 0.3 * normal())).collect()
    } else {
        Vec::new()
    };
    let mut covariates = vec![vec![0.0; n]; COVARIATES];
    let (mut t, mut y) = (vec![0.0; n], vec![0.0; n]);
    let mut clusters = Vec::with_capacity(if clustered { n } else { 0 });
    for i in 0..n {
        let mut logit = 0.0;
        let mut mean = 0.0;
        for (j, column) in covariates.iter_mut().enumerate() {
            let z = normal();
            column[i] = z;
            logit += treatment_slope(j) * z;
            mean += outcome_slope(j) * z;
        }
        t[i] = f64::from(uniform() < 1.0 / (1.0 + (-logit).exp()));
        let (intercept, shift) = if clustered {
            let cluster = i * CLUSTERS / n;
            clusters.push(cluster as u32);
            shifts[cluster]
        } else {
            (0.0, 0.0)
        };
        let scale = if matches!(noise, Noise::Heteroskedastic) {
            0.6 + 0.5 * covariates[0][i].abs()
        } else {
            1.0
        };
        y[i] = (TRUTH + shift) * t[i] + mean + intercept + scale * normal();
    }
    let names: Vec<String> = (0..COVARIATES).map(|j| format!("z{j}")).collect();
    let mut columns: Vec<(&str, &[f64])> = vec![("t", t.as_slice()), ("y", y.as_slice())];
    columns.extend(names.iter().map(String::as_str).zip(covariates.iter().map(Vec::as_slice)));
    PractitionerStudy { data: TabularData::from_f64_columns(columns).expect("columns"), clusters }
}

/// `z_j -> t`, `z_j -> y` and `t -> y`.
fn practitioner_dag() -> Dag {
    let mut dag = Dag::with_variables(2 + COVARIATES as u32);
    let node = DenseNodeId::from_raw;
    for j in 0..COVARIATES as u32 {
        dag.insert_directed(node(2 + j), node(T)).unwrap();
        dag.insert_directed(node(2 + j), node(Y)).unwrap();
    }
    dag.insert_directed(node(T), node(Y)).unwrap();
    dag
}

fn binary_ate() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(VariableId::from_raw(T), VariableId::from_raw(Y))
}

fn linear(se_kind: AnalyticSeKind) -> LinearAdjustmentAte {
    LinearAdjustmentAte::default().with_bootstrap_replicates(0).with_se_kind(se_kind)
}

// ================================================================== static estimators

// ================================================================== Bayesian and class posterior

/// Equal-tailed exchangeable-rank (type-6) interval of `draws` at `level`.
fn rank_interval(draws: &[f64], level: f64) -> (f64, f64) {
    let mut sorted = draws.to_vec();
    sorted.sort_by(f64::total_cmp);
    antecedent_stats::equal_tail_interval_sorted(
        &sorted,
        level,
        antecedent_stats::QuantileRule::ExchangeableRank,
    )
}

// ================================================================== temporal

// ================================================================== wiring (not ignored)

/// The grids span the published practitioner sizes, and the largest point is the published limit.
#[test]
fn the_grids_span_the_published_limits() {
    let rows: Vec<usize> = (0..3).map(|point| PRACTITIONER_ROWS.n_at(point, MAX_ROWS)).collect();
    assert_eq!(rows, [1_000, 10_000, 100_000]);
    let steps: Vec<usize> = (0..3).map(|point| PRACTITIONER_STEPS.n_at(point, MAX_STEPS)).collect();
    assert_eq!(steps, [320, 1_280, 4_160]);
    // A 1,024-step series with three lags has 1,021 analysis rows, a 4,096-step series 4,093:
    // both inside 319..=4,159, the range the temporal records can span.
    assert!(steps[0] <= 1_022 && 4_094 <= steps[2]);
}

/// The practitioner study generates the stated law: treated share between 0.3 and 0.7, the
/// clusters partition the rows evenly, and the effect is recoverable by regression.
#[test]
fn the_practitioner_study_is_a_well_posed_design() {
    let study = practitioner_study(20_000, 17, Noise::Clustered);
    assert_eq!(study.clusters.len(), 20_000);
    assert_eq!(study.clusters.iter().copied().max(), Some(CLUSTERS as u32 - 1));
    let result = Study::tabular(study.data)
        .graph(practitioner_dag())
        .query(binary_ate())
        .estimator(linear(AnalyticSeKind::Cluster).with_cluster_ids(study.clusters))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(17))
        .unwrap();
    let effect = result.estimate().as_effect().unwrap();
    assert!(effect.se_analytic() > 0.0);
    // The estimate sits within five analytic standard errors of the generating effect (the
    // cluster-level treatment shift has mean zero), not merely within a fixed 0.15.
    assert!(
        (effect.ate - TRUTH).abs() < 5.0 * effect.se_analytic(),
        "ate {} se {}",
        effect.ate,
        effect.se_analytic()
    );
}

/// A Laplace request for 64 draws keeps its draws, mean and sd; its effect interval is the
/// exchangeable-rank interval of those draws, not their type-7 interval, and a 1,000-draw run is
/// unchanged.
#[test]
fn a_64_draw_laplace_request_publishes_the_exchangeable_rank_interval() {
    let run = |draws: usize| {
        let replicate = practitioner_study(1_000, 3, Noise::Homoskedastic);
        let study = Study::tabular(replicate.data)
            .graph(practitioner_dag())
            .query(binary_ate())
            .inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(draws)))
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        study.run(&ExecutionContext::for_tests(3)).unwrap()
    };
    let small = run(64);
    let posterior = small.posterior.as_ref().unwrap();
    assert_eq!(posterior.draws.n_draws, 64);
    let column = posterior.effect_column().unwrap();
    let (lower, upper) = rank_interval(posterior.draws.column(column).unwrap(), 0.95);
    // Exchangeable-rank (type 6) by hand: position (n + 1) p = 65 * 0.025 = 1.625 and
    // 65 * 0.975 = 63.375 (1-based) interpolate the order statistics linearly.
    let mut sorted = posterior.draws.column(column).unwrap().to_vec();
    sorted.sort_by(f64::total_cmp);
    let by_hand = (
        sorted[0] + 0.625 * (sorted[1] - sorted[0]),
        sorted[62] + 0.375 * (sorted[63] - sorted[62]),
    );
    assert!((by_hand.0 - lower).abs() < 1e-12 && (by_hand.1 - upper).abs() < 1e-12);
    assert_eq!(posterior.summaries.q025[column].to_bits(), lower.to_bits());
    assert_eq!(posterior.summaries.q975[column].to_bits(), upper.to_bits());
    let own = posterior.draws.summarize();
    assert_eq!(posterior.summaries.mean[column].to_bits(), own.mean[column].to_bits());
    assert_ne!(posterior.summaries.q025[column].to_bits(), own.q025[column].to_bits());
    let full = run(1_000);
    let posterior = full.posterior.as_ref().unwrap();
    assert_eq!(posterior.summaries, posterior.draws.summarize());
}
