//! Engineering tests of the surface `batch_retarget_calibration.rs` covers. `batch_retarget_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::{
    BatchRetargetRequest, BatchStudy, EstimatorId, PreparedBatch, RefuteSuite, RetargetClaim,
    SimultaneousBand,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::standard_normal;
use common::calibration::{
    Construction, REPORTED_LEVEL,
};

const INTERVAL: &str = "simultaneous_band";
/// Monte-Carlo draws of the critical value.
const BAND_DRAWS: u32 = 10_000;
const T1: u32 = 0;
const T2: u32 = 1;
const Y1: u32 = 2;
const Y2: u32 = 3;
const Z: u32 = 4;
/// Truth of each claim, in query order: `(T1, Y1)`, `(T2, Y1)`, `(T1, Y2)`, `(T2, Y2)`.
const TRUTHS: [f64; 4] = [2.0, 0.5, -1.0, 1.5];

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

fn prepare(fx: &Fixture, ctx: &ExecutionContext) -> PreparedBatch {
    BatchStudy::new(fx.data.clone(), fx.graph.clone())
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .prepare(&[ate(T1, Y1), ate(T2, Y1), ate(T1, Y2), ate(T2, Y2)], ctx)
        .unwrap()
}

/// The four claims on the snapshot's rows: two unweighted and two reweighted by
/// `exp(± 0.4 z)`. Constant effects make the truth the same under every weighting.
fn request(fx: &Fixture, rows: &[antecedent_data::GlobalId]) -> BatchRetargetRequest {
    let tilt = |sign: f64| -> Vec<f64> {
        rows.iter()
            .map(|r| (sign * 0.4 * fx.z[usize::try_from(r.get()).expect("row")]).exp())
            .collect()
    };
    let claim = |name: &str, query_index: usize, weights: Vec<f64>| RetargetClaim {
        name: name.into(),
        query_index,
        weights,
        depends_on: vec![VariableId::from_raw(Z)],
    };
    BatchRetargetRequest {
        claims: vec![
            claim("c0", 0, vec![1.0; rows.len()]),
            claim("c1", 1, tilt(1.0)),
            claim("c2", 2, tilt(-1.0)),
            claim("c3", 3, vec![1.0; rows.len()]),
        ],
        contrasts: Vec::new(),
        expected_snapshot: None,
    }
}

/// One replicate: simulate, prepare, retarget the four claims and return the band's row count.
fn replicate(n: usize, data_seed: u64, band_seed: u64) -> Option<(SimultaneousBand, usize)> {
    let fx = fixture(n, data_seed);
    let ctx = ExecutionContext::for_tests(band_seed);
    let prepared = prepare(&fx, &ctx);
    let scores = prepared.prepared_scores();
    let rows = scores.common_rows().ok()??;
    let report = prepared.retarget(&scores, &request(&fx, &rows), &ctx).ok()?;
    let band = report.simultaneous_interval(REPORTED_LEVEL, band_seed, BAND_DRAWS, &ctx).ok()?;
    Some((band, rows.len()))
}

fn construction(band: &SimultaneousBand) -> Construction {
    let owner = band.evidence_unit();
    Construction {
        query: "AverageEffect".into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "aipw".into(),
        interval_method: band.interval_method().into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "all_observed.mean".into(),
        identification: "point".into(),
        reported_level: band.level,
        unit: Some(format!("{}\t{}", owner.kind(), owner.record_id())),
    }
}

/// The band's structure on one replicate at a large sample: four members in claim order,
/// each within four standard errors of the known truth, with `c` between the pointwise and the
/// independent four-claim critical value.
#[test]
fn the_unpublished_band_has_the_declared_members_and_a_max_t_critical_value() {
    let (band, rows) = replicate(2_000, 90_001, 5).expect("a complete covariance-bearing family");
    let scored = construction(&band);
    assert_eq!(scored.unit.as_deref(), Some("capability\testimate.batch_retarget_covariance"));
    assert_eq!(scored.interval_method, INTERVAL);
    assert_eq!(scored.reported_level.to_bits(), REPORTED_LEVEL.to_bits());
    assert_eq!(rows, 2_000);
    assert_eq!(band.members.len(), TRUTHS.len());
    for (i, (member, truth)) in band.members.iter().zip(TRUTHS).enumerate() {
        assert_eq!(member.name, format!("c{i}"));
        assert!(
            (member.value - truth).abs() < 4.0 * member.std_error,
            "{}: {} vs {truth} (se {})",
            member.name,
            member.value,
            member.std_error
        );
        assert!(member.std_error > 0.0 && member.std_error.is_finite());
        assert!(
            (member.upper - member.value - band.critical_value * member.std_error).abs() < 1e-12
        );
        assert!(
            (member.value - member.lower - band.critical_value * member.std_error).abs() < 1e-12
        );
    }
    // 1.96 is the single-claim value and about 2.57 the independent four-claim value.
    // The upper bound is the independent four-claim value at level 0.95, 2.4909 (Sidak: positive
    // or negative correlation can only lower the max-t critical value), plus 0.05 for the
    // 10,000-draw Monte-Carlo error of the critical value; observed 2.399.
    assert!(band.critical_value > 1.96 && band.critical_value < 2.54, "CV {}", band.critical_value);
}

