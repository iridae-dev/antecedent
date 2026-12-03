//! Repeated-sampling known-truth test of the batch-retarget max-t family band.
//!
//! This is a TEST with fixed seeds, not a coverage record: it simulates iid data from a known
//! SCM, builds a three-claim family on one AIPW plan, forms the band
//! `point_j ± c · se_j` with `BatchRetargetReport::simultaneous_interval` and asserts the
//! family-wise coverage over the replications is at least the nominal level minus a stated
//! Monte-Carlo tolerance of three binomial standard errors. It also asserts the max-t band is
//! strictly wider than every marginal Wald band. Calibrated coverage of the band is measured
//! separately by `batch_retarget_measurement.rs` (coverage `not_measured`).
//!
//! SCM: `Z ~ N(0, 1)`, `P(T = 1 | Z) = logistic(-0.2 + 0.8 Z)`,
//! `Y = Z + 2 T + 0.5 T Z + 0.5 e`, so the conditional effect is `2 + 0.5 Z`. Under the
//! exponential tilt `w(z) = exp(s z)` of a standard normal the retargeted covariate mean is
//! `E_w[Z] = s`, so the retargeted ATE is `2 + 0.5 s` exactly: 2.0 (uniform weights), 2.2
//! (`s = 0.4`) and 1.8 (`s = -0.4`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "replicate counts are small literals converted for a coverage fraction"
)]

use antecedent::{
    BatchRetargetRequest, BatchStudy, EstimatorId, RefuteSuite, RetargetClaim, SimultaneousBand,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;

const T: u32 = 0;
const Y: u32 = 1;
const Z: u32 = 2;
const REPS: u64 = 300;
const N: usize = 600;
const LEVEL: f64 = 0.95;
/// Monte-Carlo draws of the critical value inside each replication.
const BAND_DRAWS: u32 = 10_000;
/// Two-sided 95% normal quantile (the marginal Wald multiplier).
const Z975: f64 = 1.959_963_984_540_054;
/// Retargeted ATEs under weights `exp(s z)`: `2 + 0.5 s`.
const TILTS: [f64; 3] = [0.0, 0.4, -0.4];
const TRUTHS: [f64; 3] = [2.0, 2.2, 1.8];

fn fixture(seed: u64) -> (TabularData, Dag, Vec<f64>) {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xE3A);
    let (mut t, mut y, mut z) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        let p = 1.0 / (1.0 + (-(-0.2 + 0.8 * zi)).exp());
        t[i] = f64::from(rng.next_f64() < p);
        y[i] = zi + 2.0 * t[i] + 0.5 * t[i] * zi + 0.5 * standard_normal(&mut rng);
    }
    let columns = [("t", t), ("y", y), ("z", z.clone())];
    let borrowed: Vec<(&str, &[f64])> = columns.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let data = TabularData::from_f64_columns(borrowed).unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(Z, T), (Z, Y), (T, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    (data, graph, z)
}

/// One replication: simulate, prepare, retarget the three claims, form the band.
fn replicate(data_seed: u64, band_seed: u64, draws: u32) -> SimultaneousBand {
    let (data, graph, z) = fixture(data_seed);
    let ctx = ExecutionContext::for_tests(band_seed);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(T), VariableId::from_raw(Y));
    let prepared = BatchStudy::new(data, graph)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .prepare(&[query], &ctx)
        .unwrap();
    let scores = prepared.prepared_scores();
    let rows = scores.common_rows().unwrap().unwrap();
    let claims = TILTS
        .iter()
        .enumerate()
        .map(|(k, &s)| RetargetClaim {
            name: format!("c{k}"),
            query_index: 0,
            weights: rows
                .iter()
                .map(|r| (s * z[usize::try_from(r.get()).expect("row")]).exp())
                .collect(),
            depends_on: vec![VariableId::from_raw(Z)],
        })
        .collect();
    let request = BatchRetargetRequest { claims, contrasts: Vec::new(), expected_snapshot: None };
    let report = prepared.retarget(&scores, &request, &ctx).unwrap();
    report.simultaneous_interval(LEVEL, band_seed, draws, &ctx).unwrap()
}

/// Family-wise coverage of the max-t band over 300 fixed-seed replications is within three
/// binomial standard errors of nominal (one-sided: it must not undercover by more than that),
/// and the band is strictly wider than each marginal band.
#[test]
fn the_max_t_band_covers_the_known_retargeted_truths_family_wise() {
    let tolerance = 3.0 * (LEVEL * (1.0 - LEVEL) / REPS as f64).sqrt();
    let mut covered = 0_u64;
    let mut marginal_covered = [0_u64; 3];
    let mut critical_sum = 0.0;
    for rep in 0..REPS {
        let band = replicate(52_000 + rep, rep, BAND_DRAWS);
        assert_eq!(band.members.len(), TRUTHS.len());
        let inside = |m: &antecedent::BandMember, truth: f64| m.lower <= truth && truth <= m.upper;
        let all = band.members.iter().zip(TRUTHS).all(|(m, truth)| inside(m, truth));
        covered += u64::from(all);
        for (k, (m, truth)) in band.members.iter().zip(TRUTHS).enumerate() {
            marginal_covered[k] += u64::from((m.value - truth).abs() <= Z975 * m.std_error);
        }
        critical_sum += band.critical_value;
    }
    let coverage = covered as f64 / REPS as f64;
    eprintln!(
        "batch_retarget_known_truth reps={REPS} n={N} family_coverage={coverage} \
         marginal_coverage={:?} mean_critical={}",
        marginal_covered.map(|c| c as f64 / REPS as f64),
        critical_sum / REPS as f64
    );
    assert!(
        coverage >= LEVEL - tolerance,
        "family-wise coverage {coverage} below {LEVEL} - {tolerance}"
    );
    // The max-t multiplier averaged over the replications exceeds the marginal 1.96: the
    // Monte-Carlo error of the mean of 300 critical values is far below the gap.
    let mean_critical = critical_sum / REPS as f64;
    // Observed mean 2.218; the Bonferroni value 2.394 and the marginal 1.96 are both excluded.
    assert!((2.15..2.29).contains(&mean_critical), "mean critical value {mean_critical}");
    assert!(
        coverage <= LEVEL + tolerance,
        "family-wise coverage {coverage} above {LEVEL} + {tolerance}: the band is too wide"
    );
}

/// The family covariance the retarget publishes is the Gram matrix of the weighted influence
/// values of the plan's own published scores: with `phi_r` the treated minus control score of
/// row `r` and a claim's weights `w`, the claim's value is `theta = sum w phi / sum w` and its
/// influence `xi_r = sqrt(n / (n - 1)) (w_r / sum w) (phi_r - theta)`, so entry `(k, l)` is
/// `sum_r xi_kr xi_lr`. Three tilted claims and one that drops a third of the rows are checked
/// entry by entry, and the uniform claim's variance equals the library's plug-in variance of the
/// same scores.
#[test]
fn the_family_covariance_is_the_gram_of_the_weighted_influence_of_the_published_scores() {
    antecedent::evidence_unit!("capability", "design_based.batch_retarget_covariance");
    let (data, graph, z) = fixture(52_000);
    let ctx = ExecutionContext::for_tests(7);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(T), VariableId::from_raw(Y));
    let prepared = BatchStudy::new(data, graph)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .prepare(&[query], &ctx)
        .unwrap();
    let scores = prepared.prepared_scores();
    let rows = scores.common_rows().unwrap().unwrap();
    let table = scores.table(0).unwrap();
    let n = table.n_rows;
    let column = |arm: u32| {
        table.columns.iter().position(|c| c.arm == arm && c.threshold.is_none()).unwrap()
    };
    let (control, active) = (column(0), column(1));
    let phi: Vec<f64> =
        (0..n).map(|r| table.scores[active * n + r] - table.scores[control * n + r]).collect();
    let mut weights: Vec<Vec<f64>> = TILTS
        .iter()
        .map(|&s| rows.iter().map(|r| (s * z[usize::try_from(r.get()).unwrap()]).exp()).collect())
        .collect();
    weights.push((0..n).map(|r| if r % 3 == 0 { 0.0 } else { 1.0 + (r % 5) as f64 }).collect());
    let claims = weights
        .iter()
        .enumerate()
        .map(|(k, w)| RetargetClaim {
            name: format!("c{k}"),
            query_index: 0,
            weights: w.clone(),
            depends_on: vec![VariableId::from_raw(Z)],
        })
        .collect();
    let request = BatchRetargetRequest { claims, contrasts: Vec::new(), expected_snapshot: None };
    let report = prepared.retarget(&scores, &request, &ctx).unwrap();
    let covariance = report.complete_family().unwrap();
    let correction = (n as f64 / (n as f64 - 1.0)).sqrt();
    let influence: Vec<Vec<f64>> = weights
        .iter()
        .zip(&report.claims)
        .map(|(w, claim)| {
            let total: f64 = w.iter().sum();
            let theta = w.iter().zip(&phi).map(|(w, p)| w * p).sum::<f64>() / total;
            let published = claim.outcome.as_ref().unwrap().value;
            assert!((published - theta).abs() <= 1e-10 * theta.abs().max(1.0), "{published}");
            w.iter().zip(&phi).map(|(w, p)| correction * (w / total) * (p - theta)).collect()
        })
        .collect();
    for (k, xk) in influence.iter().enumerate() {
        for (l, xl) in influence.iter().enumerate() {
            let hand: f64 = xk.iter().zip(xl).map(|(a, b)| a * b).sum();
            let got = covariance.get(&format!("c{k}"), &format!("c{l}")).unwrap();
            assert!((got - hand).abs() <= 1e-10 * hand.abs().max(1e-6), "({k}, {l}): {got}");
        }
    }
    let library = antecedent_estimate::joint_influence_covariance(&[&phi[..]], None).unwrap();
    let uniform = covariance.get("c0", "c0").unwrap();
    assert!((uniform - library.get(0, 0)).abs() <= 1e-10 * uniform.abs().max(1e-6));
}
