//! Sampled observation recovery against an enumerated binary
//! missingness SCM, its refusals and its replayable receipt. Interval calibration
//! is `not_measured` here: nothing below asserts a coverage claim.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test counts and indices are small and nonnegative"
)]

mod support {
    pub mod recovery_scm;
}

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent_core::{EvidenceCatalog, ExecutionContext};
use antecedent_estimate::{
    ObservationPattern, ObservationRow, SampledObservationInput, SampledRecoveryConfig, derive_sampled_recovery, estimate_sampled_recovery,
};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{
    RecoveredEffectQuery, RecoveryDerivation, RecoveryLimits,
};
use support::recovery_scm::{MModel, Rng, SNAPSHOT, v};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

// The SCM. Nodes: X0 = 0, X1 = 1, O = 2, R0 = 3, R1 = 4 (proxies 5, 6).
// O -> X0, O -> X1, X0 -> X1 (treatment X0, outcome X1, confounder O);
// R0 depends on O and R1 on X0. Every probability is a multiple of 0.1, so
// pattern probabilities are multiples of 1e-5.
const EDGES: [(u32, u32); 3] = [(0, 1), (2, 0), (2, 1)];
const P_O: f64 = 0.4;
const P_X0: [f64; 2] = [0.3, 0.7]; // by O
const P_X1: [f64; 4] = [0.2, 0.5, 0.6, 0.8]; // by 2 * X0 + O
const P_R0: [f64; 2] = [0.5, 0.8]; // by O
const P_R1: [f64; 2] = [0.6, 0.9]; // by X0

fn bern(p1: f64, level: u8) -> f64 {
    if level == 1 { p1 } else { 1.0 - p1 }
}

fn model() -> MModel {
    let mut model = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 5).unwrap();
    let parents = |n: u32| -> Vec<u32> {
        model.graph.parents(DenseNodeId::from_raw(n)).iter().map(|p| p.raw()).collect()
    };
    assert_eq!(parents(0), vec![2]);
    assert_eq!(parents(1), vec![0, 2], "X1 mechanism is indexed by 2 * X0 + O");
    assert_eq!(parents(3), vec![2]);
    assert_eq!(parents(4), vec![0]);
    model.mechanisms.insert(2, vec![P_O]);
    model.mechanisms.insert(0, P_X0.to_vec());
    model.mechanisms.insert(1, P_X1.to_vec());
    model.mechanisms.insert(3, P_R0.to_vec());
    model.mechanisms.insert(4, P_R1.to_vec());
    model
}

/// Observed-pattern probabilities, enumerated by hand from the mechanisms.
/// Pattern bit `i` is the `i`-th partially observed variable (X0, X1); `fully`
/// bit 0 is O.
fn pattern_probabilities() -> BTreeMap<ObservationPattern, f64> {
    let mut out = BTreeMap::new();
    for o in 0..2u8 {
        for x0 in 0..2u8 {
            for x1 in 0..2u8 {
                for r0 in 0..2u8 {
                    for r1 in 0..2u8 {
                        let p = bern(P_O, o)
                            * bern(P_X0[usize::from(o)], x0)
                            * bern(P_X1[usize::from(2 * x0 + o)], x1)
                            * bern(P_R0[usize::from(o)], r0)
                            * bern(P_R1[usize::from(x0)], r1);
                        let pattern = ObservationPattern {
                            responses: r0 | (r1 << 1),
                            proxies: (r0 & x0) | ((r1 & x1) << 1),
                            fully: o,
                        };
                        *out.entry(pattern).or_insert(0.0) += p;
                    }
                }
            }
        }
    }
    out
}

/// Independent seeded draws from the declared observation-pattern law.
fn seeded_rows(n: usize, seed: u64) -> Vec<ObservationRow> {
    let table: Vec<(ObservationPattern, f64)> = pattern_probabilities().into_iter().collect();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let mut acc = 0.0;
            let mut chosen = table[table.len() - 1].0;
            for (pattern, p) in &table {
                acc += p;
                if u < acc {
                    chosen = *pattern;
                    break;
                }
            }
            ObservationRow { id: i as u64, pattern: chosen }
        })
        .collect()
}

fn input(rows: Vec<ObservationRow>) -> SampledObservationInput {
    SampledObservationInput { snapshot_id: SNAPSHOT.to_string(), rows }
}

fn effect_graph(model: &MModel, edges: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(n))).unwrap();
    }
    for (a, b) in edges {
        graph.insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
    }
    graph
}

fn effect_query(model: &MModel, edges: &[(u32, u32)], t: u32, y: u32) -> RecoveredEffectQuery {
    RecoveredEffectQuery {
        graph: effect_graph(model, edges),
        outcomes: Arc::from([v(y)]),
        treatments: Arc::from([v(t)]),
    }
}

fn derive_with(model: &MModel, catalog: &EvidenceCatalog) -> Box<RecoveryDerivation> {
    derive_sampled_recovery(
        &model.graph,
        &model.query(),
        catalog,
        &effect_query(model, &EDGES, 0, 1),
        RecoveryLimits::default(),
        &ctx(),
    )
    .unwrap()
}

fn derive(model: &MModel) -> Box<RecoveryDerivation> {
    derive_with(model, &model.catalog())
}

// Independent inverse-response/standardization formula for this fixture only.
// It never calls recovery/effect evaluation, so it detects a wrong delete-one
// normalization or conditioning set in the production compressed jackknife.
fn independent_effect(rows: &[ObservationRow]) -> f64 {
    let n = rows.len() as f64;
    let mut o_count = [0.0; 2];
    let mut rt_count = [0.0; 2];
    let mut t_observed = [0.0; 2];
    let mut ry_observed = [0.0; 2];
    let mut complete = [[[0.0; 2]; 2]; 2];
    for row in rows {
        let p = row.pattern;
        let o = usize::from(p.fully);
        let t = usize::from(p.proxies & 1);
        let y = usize::from((p.proxies >> 1) & 1);
        o_count[o] += 1.0;
        if p.responses & 1 != 0 {
            rt_count[o] += 1.0;
            t_observed[t] += 1.0;
            if p.responses & 2 != 0 {
                ry_observed[t] += 1.0;
                complete[t][y][o] += 1.0;
            }
        }
    }
    let mut q = [[[0.0; 2]; 2]; 2];
    for t in 0..2 {
        for y in 0..2 {
            for o in 0..2 {
                q[t][y][o] = complete[t][y][o]
                    / n
                    / (rt_count[o] / o_count[o])
                    / (ry_observed[t] / t_observed[t]);
            }
        }
    }
    let total: f64 = q.iter().flatten().flatten().sum();
    (0..2)
        .map(|o| {
            let weight = (q[0][0][o] + q[0][1][o] + q[1][0][o] + q[1][1][o]) / total;
            weight
                * (q[1][1][o] / (q[1][0][o] + q[1][1][o]) - q[0][1][o] / (q[0][0][o] + q[0][1][o]))
        })
        .sum()
}

// Independent normal integration/inversion: Simpson quadrature and bisection,
// not the Acklam/error-function kernels used by the estimator.
fn reference_normal_cdf(x: f64) -> f64 {
    let steps = 4000;
    let h = x.abs() / f64::from(steps);
    let density = |z: f64| (-z * z / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let mut integral = density(0.0) + density(x.abs());
    for i in 1..steps {
        integral += if i % 2 == 0 { 2.0 } else { 4.0 } * density(f64::from(i) * h);
    }
    0.5 + x.signum() * integral * h / 3.0
}
fn reference_normal_inverse(p: f64) -> f64 {
    let (mut lo, mut hi) = (-8.0, 8.0);
    for _ in 0..60 {
        let mid = f64::midpoint(lo, hi);
        if reference_normal_cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

#[test]
#[allow(clippy::float_cmp, reason = "reference reproduces the declared exact-tie BCa convention")]
fn sampled_bca_grouped_delete_one_matches_independent_every_row_reference() {
    let model = model();
    let derivation = derive(&model);
    let data = input(seeded_rows(2000, 8123));
    let result =
        estimate_sampled_recovery(&derivation, &data, &SampledRecoveryConfig::bca(7142), &ctx())
            .unwrap();
    let bca = result.receipt.bca.as_ref().unwrap();
    assert_eq!(result.failed_replicates, 0);
    assert_eq!(result.receipt.replicates.len(), 2000);
    assert_eq!(bca.jackknife.iter().map(|r| r.multiplicity).sum::<u64>(), 2000);
    assert!((result.effect - independent_effect(&data.rows)).abs() < 1e-12);
    let mut every_row = Vec::with_capacity(data.rows.len());
    let mut reduced = data.rows.clone();
    for i in 0..data.rows.len() {
        let row = reduced.remove(i);
        let effect = independent_effect(&reduced);
        let grouped = bca.jackknife.iter().find(|r| r.pattern == row.pattern).unwrap();
        assert!((effect - grouped.effect).abs() < 1e-12);
        every_row.push(effect);
        reduced.insert(i, row);
    }
    let mean = every_row.iter().sum::<f64>() / every_row.len() as f64;
    let sum2 = every_row.iter().map(|x| (mean - x).powi(2)).sum::<f64>();
    let sum3 = every_row.iter().map(|x| (mean - x).powi(3)).sum::<f64>();
    assert!((bca.acceleration - sum3 / (6.0 * sum2.powf(1.5))).abs() < 1e-10);
    let below = result.replicate_effects.iter().filter(|x| **x < result.effect).count();
    let ties = result.replicate_effects.iter().filter(|x| **x == result.effect).count();
    let z0 = reference_normal_inverse((below as f64 + 0.5 * ties as f64) / 2000.0);
    assert!((bca.bias_correction - z0).abs() < 1e-7);
    let mut sorted = result.replicate_effects.clone();
    sorted.sort_by(f64::total_cmp);
    for (i, tail) in [0.025, 0.975].into_iter().enumerate() {
        let z = z0 + reference_normal_inverse(tail);
        let adjusted = reference_normal_cdf(z0 + z / (1.0 - bca.acceleration * z));
        assert!((bca.adjusted_probabilities[i] - adjusted).abs() < 1e-7);
        let index = adjusted * 1999.0;
        let lower = index.floor() as usize;
        let endpoint = sorted[lower] + (index - lower as f64) * (sorted[lower + 1] - sorted[lower]);
        let actual = if i == 0 { result.interval.lower } else { result.interval.upper };
        assert!((actual - endpoint).abs() < 1e-7);
    }
    assert!(result.receipt.verify_digest());
}

