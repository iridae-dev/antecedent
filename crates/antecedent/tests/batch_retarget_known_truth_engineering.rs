//! Engineering tests of the surface `batch_retarget_known_truth.rs` covers. `batch_retarget_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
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
const N: usize = 600;
const LEVEL: f64 = 0.95;
/// Two-sided 95% normal quantile (the marginal Wald multiplier).
const Z975: f64 = 1.959_963_984_540_054;
/// Retargeted ATEs under weights `exp(s z)`: `2 + 0.5 s`.
const TILTS: [f64; 3] = [0.0, 0.4, -0.4];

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

/// The family band is strictly wider than each marginal Wald band on a replication with enough
/// draws that the Monte-Carlo error of `c` is negligible.
#[test]
fn the_max_t_band_is_strictly_wider_than_each_marginal_band() {
    let band = replicate(52_000, 0, 400_000);
    assert!(band.critical_value > Z975, "c = {} vs {Z975}", band.critical_value);
    for member in &band.members {
        let marginal_half = Z975 * member.std_error;
        assert!(member.upper - member.value > marginal_half, "{}", member.name);
        assert!(member.value - member.lower > marginal_half, "{}", member.name);
    }
    // Three correlated claims need no more than the independent three-claim multiplier (about
    // 2.39; the Sidak inequality for Gaussian vectors makes this exact up to Monte-Carlo error
    // of `c`, negligible at these draws). That the family band attains its nominal coverage is
    // measured by `batch_retarget_max_t_simultaneous_band` in `batch_retarget_measurement.rs`.
    assert!(band.critical_value < 2.39, "c = {}", band.critical_value);
}
