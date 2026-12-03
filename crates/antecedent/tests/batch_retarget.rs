//! Configured batches and batch retarget (joint covariance, contrasts, max-t
//! simultaneous interval, score-table lifetime, tidy export).
//!
//! The independent oracles here are written from the raw score tables with plain sums: the
//! weighted mean `θ = Σ w φ / Σ w`, the weighted influence value
//! `ξ_r = sqrt(n/(n-1)) (w_r/Σw)(φ_r − θ)` and the covariance `Σ_r ξ_kr ξ_lr`, never the
//! library's own helpers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "configured parity and order invariance are bit-for-bit statements"
)]

use antecedent::{
    BatchRetargetError, BatchRetargetReport, BatchRetargetRequest, BatchScores, BatchStudy,
    EstimatorId, PreparedBatch, RefuteSuite, RetargetClaim, RetargetContrast, ScoreSource,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::ScoreTable;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use antecedent_test_support::dot;

const T1: u32 = 0;
const T2: u32 = 1;
const Y1: u32 = 2;
const Y2: u32 = 3;
const Z: u32 = 4;

struct Fixture {
    data: TabularData,
    graph: Dag,
    z: Vec<f64>,
}

/// Two binary treatments and two outcomes, all confounded by one `z`.
fn fixture(n: usize, seed: u64) -> Fixture {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xE3);
    let (mut t1, mut t2, mut y1, mut y2, mut z) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        let p1 = 1.0 / (1.0 + (-(-0.2 + 0.8 * zi)).exp());
        let p2 = 1.0 / (1.0 + (-(0.1 - 0.6 * zi)).exp());
        t1[i] = f64::from(rng.next_f64() < p1);
        t2[i] = f64::from(rng.next_f64() < p2);
        y1[i] = 2.0 * t1[i] + 0.5 * t2[i] + zi + 0.3 * standard_normal(&mut rng);
        y2[i] = -t1[i] + 1.5 * t2[i] - 0.5 * zi + 0.3 * standard_normal(&mut rng);
    }
    let pairs = [("t1", t1), ("t2", t2), ("y1", y1), ("y2", y2), ("z", z.clone())];
    let borrowed: Vec<(&str, &[f64])> = pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = Dag::with_variables(5);
    for (from, to) in [(Z, T1), (Z, T2), (Z, Y1), (Z, Y2), (T1, Y1), (T1, Y2), (T2, Y1), (T2, Y2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    Fixture { data, graph, z }
}

fn ate(treatment: u32, outcome: u32) -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(VariableId::from_raw(treatment), VariableId::from_raw(outcome))
}

fn z_id() -> VariableId {
    VariableId::from_raw(Z)
}

fn plain_batch(fx: &Fixture) -> BatchStudy {
    BatchStudy::new(fx.data.clone(), fx.graph.clone())
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
}

fn prepare(fx: &Fixture, queries: &[AverageEffectQuery], seed: u64) -> PreparedBatch {
    plain_batch(fx).prepare(queries, &ExecutionContext::for_tests(seed)).unwrap()
}

/// Target weights `exp(sign · 0.4 · z)` on the snapshot rows.
fn exp_weights(fx: &Fixture, rows: &[antecedent_data::GlobalId], sign: f64) -> Vec<f64> {
    rows.iter().map(|r| (sign * 0.4 * fx.z[usize::try_from(r.get()).expect("row")]).exp()).collect()
}

fn retarget(
    prepared: &PreparedBatch,
    scores: &BatchScores,
    request: &BatchRetargetRequest,
) -> Result<BatchRetargetReport, BatchRetargetError> {
    prepared.retarget(scores, request, &ExecutionContext::for_tests(1))
}

fn claim(name: &str, query_index: usize, weights: Vec<f64>) -> RetargetClaim {
    RetargetClaim { name: name.into(), query_index, weights, depends_on: vec![z_id()] }
}

fn contrast(name: &str, terms: &[(&str, f64)]) -> RetargetContrast {
    RetargetContrast {
        name: name.into(),
        coefficients: terms.iter().map(|(n, c)| ((*n).to_string(), *c)).collect(),
    }
}

fn close(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs().max(b.abs())), "{what}: {a} vs {b}");
}

/// `(θ, ξ)` of the arm-1 minus arm-0 contrast score of `table` under `weights`.
fn oracle(table: &ScoreTable, weights: &[f64]) -> (f64, Vec<f64>) {
    let column = |arm: u32| {
        let at = table.columns.iter().position(|c| c.arm == arm && c.threshold.is_none()).unwrap();
        table.column(at).unwrap().to_vec()
    };
    let (control, active) = (column(0), column(1));
    let phi: Vec<f64> = active.iter().zip(&control).map(|(a, c)| a - c).collect();
    let n = phi.len() as f64;
    let total: f64 = weights.iter().sum();
    let theta = phi.iter().zip(weights).map(|(f, w)| f * w).sum::<f64>() / total;
    let correction = (n / (n - 1.0)).sqrt();
    let xi = phi.iter().zip(weights).map(|(f, w)| correction * (w / total) * (f - theta)).collect();
    (theta, xi)
}

#[test]
fn the_joint_score_covariance_matches_an_independent_calculation() {
    antecedent::evidence_unit!("capability", "design_based.batch_retarget_covariance");
    let fx = fixture(600, 63);
    let queries = [ate(T1, Y1), ate(T1, Y2), ate(T2, Y1)];
    let prepared = prepare(&fx, &queries, 63);
    let scores = prepared.prepared_scores();
    assert_eq!(scores.source(), ScoreSource::Prepared);
    let rows = scores.common_rows().unwrap().unwrap();
    let (plus, minus) = (exp_weights(&fx, &rows, 1.0), exp_weights(&fx, &rows, -1.0));
    let request = BatchRetargetRequest {
        claims: vec![
            claim("a_y1", 0, plus.clone()),
            claim("b_y1", 0, minus.clone()),
            claim("a_y2", 1, plus.clone()),
            claim("c_y1", 2, plus.clone()),
        ],
        contrasts: vec![
            contrast("route_a_minus_route_b", &[("a_y1", 1.0), ("b_y1", -1.0)]),
            contrast("mixed", &[("a_y1", 2.0), ("a_y2", -1.0), ("c_y1", 0.5)]),
        ],
        expected_snapshot: scores.snapshot_id().unwrap(),
    };
    let report = retarget(&prepared, &scores, &request).unwrap();
    let covariance = report.complete_family().expect("every member succeeded with covariance");
    assert_eq!(report.scores_source, ScoreSource::Prepared);
    assert_eq!(covariance.names, ["a_y1", "b_y1", "a_y2", "c_y1"]);

    let truth: Vec<(f64, Vec<f64>)> = [(0, &plus), (0, &minus), (1, &plus), (2, &plus)]
        .iter()
        .map(|(q, w)| oracle(scores.table(*q).unwrap(), w))
        .collect();
    let names = ["a_y1", "b_y1", "a_y2", "c_y1"];
    for (i, name) in names.iter().enumerate() {
        let point = report.claims[i].outcome.as_ref().unwrap();
        close(point.value, truth[i].0, name);
        close(point.std_error.unwrap(), dot(&truth[i].1, &truth[i].1).sqrt(), name);
        for (j, other) in names.iter().enumerate() {
            let entry = covariance.get(name, other).unwrap();
            close(entry, dot(&truth[i].1, &truth[j].1), &format!("cov({name},{other})"));
            // Symmetric to the last bit.
            assert_eq!(entry.to_bits(), covariance.get(other, name).unwrap().to_bits());
            // Cauchy-Schwarz: positive semidefinite on every 2x2 principal minor.
            let bound = (covariance.get(name, name).unwrap()
                * covariance.get(other, other).unwrap())
            .sqrt();
            assert!(entry.abs() <= bound * (1.0 + 1e-12), "cov({name},{other}) breaks CS");
        }
    }
    // Positive semidefinite: v' S v >= 0 for a spread of directions.
    for k in 0..16 {
        let v: Vec<f64> = (0..4).map(|i| f64::from(k * 7 + i * 3).sin()).collect();
        let mut form = 0.0;
        for (i, a) in names.iter().enumerate() {
            for (j, b) in names.iter().enumerate() {
                form += v[i] * v[j] * covariance.get(a, b).unwrap();
            }
        }
        assert!(form >= -1e-14, "quadratic form {form} is negative");
    }

    // A one-claim retarget is the same number through the single-query route.
    let single = prepared.plans()[0].retarget(&plus, &[z_id()], &ExecutionContext::for_tests(63));
    let single = single.unwrap();
    let first = report.claims[0].outcome.as_ref().unwrap();
    close(single.estimate().as_effect().unwrap().ate, first.value, "single-query point");
    close(
        single.estimate().as_effect().unwrap().se_analytic(),
        first.std_error.unwrap(),
        "single-query se",
    );

    // Contrast algebra against the influence values: value c'θ, variance Σ_r (Σ_k c_k ξ_kr)².
    let route = report.contrasts[0].outcome.as_ref().unwrap();
    close(route.value, truth[0].0 - truth[1].0, "route contrast value");
    let diff: Vec<f64> = truth[0].1.iter().zip(&truth[1].1).map(|(a, b)| a - b).collect();
    close(route.std_error.unwrap(), dot(&diff, &diff).sqrt(), "route contrast se");
    let mixed = report.contrasts[1].outcome.as_ref().unwrap();
    close(mixed.value, 2.0 * truth[0].0 - truth[2].0 + 0.5 * truth[3].0, "mixed value");
    let combo: Vec<f64> = (0..rows.len())
        .map(|r| 2.0 * truth[0].1[r] - truth[2].1[r] + 0.5 * truth[3].1[r])
        .collect();
    close(mixed.std_error.unwrap(), dot(&combo, &combo).sqrt(), "mixed se");
}
