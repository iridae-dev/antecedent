//! Observation-recovery publishers through the facade, against the enumerated truths their
//! lower-crate kernel checks use.
//!
//! The binary m-graph SCMs are the enumerated ones of
//! `antecedent-estimate/tests/support/recovery_scm.rs` (included by path): the observed pattern
//! law and the target law are marginals of a joint written out independently of the library.
//! The ordered-response chain SCM is written out here as in
//! `ordered_response_recovery_chain_truth.rs`. The sampled recovery is compared with the
//! every-row delete-one reference, the independent effect formula and the Simpson/bisection
//! normal of `recovery_sampled.rs`; its measured replay's point is compared with the same
//! independent effect formula. The Bayesian routes are fed the exact Dirichlet preimage of
//! the observed law, so the posterior mean is the law itself and the route must return the
//! enumerated truth.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the BCa reference reproduces the declared exact-tie convention; fixture counts are small"
)]

#[path = "../../antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::posterior_point;
use antecedent::planner::PlanView;
use antecedent::{RecoveryEvaluation, Study, StudyBuilder};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest};
use antecedent_estimate::{
    ChainPatternLaw, ChainRecoveredLaw, ObservationPattern, ObservationRow,
    SampledObservationInput, SampledRecoveryConfig, derive_sampled_recovery,
};
use antecedent_expr::{ExactDiscreteLaw, ExactEvaluationLimits, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryPlan, ChainRecoveryQuery,
    RecoveredEffectQuery, RecoveryLimits, decide_chain_recovery,
};
use antecedent_io::sampled_recovery_artifact::{
    SampledRecoveryArtifactInput, SampledRecoveryArtifactWire, SampledRecoveryConsumeLimits,
    SampledRecoveryExpectation,
};
use recovery_scm::{MModel, Rng, SNAPSHOT, v};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn assert_unit(view: &PlanView, unit: &str) {
    let support = view.unit_support().expect("the route is bound to its capability record");
    assert_eq!(support.unit(), unit);
}

/// Exact recovery of `model`'s observed law through the facade's prepared lifecycle.
fn prepared(model: &MModel) -> antecedent::PreparedObservationRecovery {
    StudyBuilder::observation_recovery(
        model.graph.clone(),
        &model.query(),
        model.catalog(),
        None,
        RecoveryLimits::default(),
        RecoveryEvaluation {
            observed: model.observed_law(),
            requests: Vec::new(),
            limits: ExactEvaluationLimits::default(),
        },
        &ctx(),
    )
    .expect("a recoverable m-graph")
}

// -- design_based.observation_recovery_estimate ----------------------------------------------------------------

#[test]
fn cross_censoring_recovered_through_the_facade_matches_the_enumerated_truth() {
    // X0 -> X1, X0 -> R1, X1 -> R0: each missingness depends on the other variable.
    let model = MModel::new(2, 0, &[(0, 1)], &[vec![1], vec![0]], 8).expect("a model");
    let result = prepared(&model).estimate(&ctx()).expect("the recovered law is published");
    antecedent::evidence_unit!("capability", "design_based.observation_recovery_estimate");
    let recovered = result.recovered().law().probabilities();
    let truth = model.truth();
    assert_eq!(recovered.len(), truth.len());
    for (got, want) in recovered.iter().zip(&truth) {
        assert!((got - want).abs() < 1e-12, "{got} vs enumerated {want}");
    }
    // Hand-derived: P(x0, x1) = P(R = 11, x0, x1) / [p(R0 = 1 | x1) p(R1 = 1 | x0)] with
    // p(R0 = 1 | x1) = P(R0 = 1, R1 = 1, X*1 = x1) / P(R1 = 1, X*1 = x1).
    let law = model.observed_law();
    let p = law.probabilities(); // axes R0, R1, X*0, X*1
    let at = |r0: usize, r1: usize, a: usize, b: usize| p[((r0 * 2 + r1) * 3 + a) * 3 + b];
    let sum = |f: &dyn Fn(usize, usize, usize, usize) -> bool| -> f64 {
        let mut total = 0.0;
        for r0 in 0..2 {
            for r1 in 0..2 {
                for a in 0..3 {
                    for b in 0..3 {
                        if f(r0, r1, a, b) {
                            total += at(r0, r1, a, b);
                        }
                    }
                }
            }
        }
        total
    };
    for x0 in 0..2 {
        for x1 in 0..2 {
            let p_r0 = sum(&|r0, r1, _, b| r0 == 1 && r1 == 1 && b == x1)
                / sum(&|_, r1, _, b| r1 == 1 && b == x1);
            let p_r1 = sum(&|r0, r1, a, _| r0 == 1 && r1 == 1 && a == x0)
                / sum(&|r0, _, a, _| r0 == 1 && a == x0);
            let hand = at(1, 1, x0, x1) / (p_r0 * p_r1);
            assert!((hand - truth[x0 * 2 + x1]).abs() < 1e-12);
            assert!((recovered[x0 * 2 + x1] - hand).abs() < 1e-12);
        }
    }
}

// -- design_based.binary_observation_recovery_bayesian -------------------------------------------------------

/// Counts whose Dirichlet posterior mean (concentration `c` per positive cell) is `u`.
fn binary_preimage(u: &[f64], c: f64) -> Vec<f64> {
    let k = u.iter().filter(|p| **p > 0.0).count() as f64;
    u.iter()
        .map(|&p| {
            if p > 0.0 {
                let w = p * (1.0 + k * c) - c;
                assert!(w >= 0.0, "cell {p} is below the update floor");
                w
            } else {
                0.0
            }
        })
        .collect()
}

/// The binary-recovery Dirichlet posterior mean, fed the exact preimage of the observed law,
/// is that law to 1e-12, and the law recovered from it equals the enumerated m-graph truth to
/// 1e-9.
#[test]
fn the_published_binary_posterior_mean_recovers_the_enumerated_truth() {
    let c = 1e-3;
    let mut ran = 0;
    for seed in [21_u64, 5] {
        let Some(model) = MModel::new(1, 1, &[(1, 0)], &[vec![1]], seed) else { continue };
        let observed = model.observed_law();
        let counts = binary_preimage(observed.probabilities(), c);
        let moved = counts
            .iter()
            .zip(observed.probabilities())
            .map(|(w, u)| (w - u).abs())
            .fold(0.0, f64::max);
        assert!(moved > 1e-4, "the update must be nontrivial: {moved}");
        let mean = posterior_point::dirichlet_supported(
            &counts,
            PosteriorRequest::IndependentNormal { scale: c },
            DirichletNamespace::BinaryRecovery,
            &ctx(),
        )
        .expect("the posterior mean is published");
        antecedent::evidence_unit!(
            "capability",
            "design_based.binary_observation_recovery_bayesian"
        );
        for (m, u) in mean.iter().zip(observed.probabilities()) {
            assert!((m - u).abs() < 1e-12, "{m} vs {u}");
        }
        // The updated law, under the observed law's own population, regime and snapshot,
        // recovered through the prepared lifecycle.
        let updated = ExactDiscreteLaw::try_new(
            observed.population(),
            observed.regime(),
            observed.interventions().to_vec(),
            observed.axes().to_vec(),
            mean,
            observed.snapshot_identity(),
            LawTolerance::default(),
        )
        .expect("a law");
        let recovered = prepared(&model)
            .refresh(updated, &ctx())
            .expect("the updated law is under the frozen contract")
            .estimate(&ctx())
            .expect("the recovered law");
        let truth = model.truth();
        assert_eq!(recovered.recovered().law().probabilities().len(), truth.len());
        for (got, want) in recovered.recovered().law().probabilities().iter().zip(&truth) {
            assert!((got - want).abs() < 1e-9, "seed {seed}: {got} vs {want}");
        }
        ran += 1;
    }
    assert!(ran > 0, "at least one seeded model is recoverable");
}

// -- structural.chain_observation_recovery -----------------------------------------------------------------

const IDS: [u32; 6] = [0, 1, 2, 3, 4, 5];

/// Enumerated SCM: `(pattern law, truth)` with axes in declaration order. `P(X1 = 1) = 0.37`,
/// `P(X2 = 1 | X1) = (0.2, 0.7)`, `P(R_h = 1) = 0.65`, and the tail response
/// `[[0.4, 0.55], [0.3, 0.8]][R_h][X_h]` (dependent) or `(0.3, 0.8)[R_h]` (independent).
fn chain_scm(head: usize, dependent: bool) -> (ChainPatternLaw, [[f64; 2]; 2]) {
    let tail = 1 - head;
    let mut both = [[0.0; 2]; 2];
    let mut only = [[0.0; 2]; 2];
    let mut neither = 0.0;
    let mut truth = [[0.0; 2]; 2];
    for cell in 0..16usize {
        let x = [(cell >> 3) & 1, (cell >> 2) & 1];
        let r = [(cell >> 1) & 1, cell & 1];
        let p_x1 = if x[0] == 1 { 0.37 } else { 0.63 };
        let p_x2_one = if x[0] == 1 { 0.7 } else { 0.2 };
        let p_x2 = if x[1] == 1 { p_x2_one } else { 1.0 - p_x2_one };
        let p_head = if r[head] == 1 { 0.65 } else { 0.35 };
        let tail_one = if dependent {
            [[0.4, 0.55], [0.3, 0.8]][r[head]][x[head]]
        } else {
            [0.3, 0.8][r[head]]
        };
        let p_tail = if r[tail] == 1 { tail_one } else { 1.0 - tail_one };
        let mass = p_x1 * p_x2 * p_head * p_tail;
        truth[x[0]][x[1]] += mass;
        match (r[0], r[1]) {
            (1, 1) => both[x[0]][x[1]] += mass,
            (1, 0) => only[0][x[0]] += mass,
            (0, 1) => only[1][x[1]] += mass,
            _ => neither += mass,
        }
    }
    (ChainPatternLaw::new(both, only[0], only[1], neither).expect("a pattern law"), truth)
}

fn chain_plan(head: usize, dependent: bool) -> ChainRecoveryPlan {
    let [x1, x2, r1, r2, p1, p2] = IDS;
    let mut edges = vec![(x1, x2), (x1, p1), (r1, p1), (x2, p2), (r2, p2)];
    let (rh, rt, xh) = if head == 0 { (r1, r2, x1) } else { (r2, r1, x2) };
    edges.push((rh, rt));
    if dependent {
        edges.push((xh, rt));
    }
    let mut graph = Admg::empty();
    let mut dense: BTreeMap<u32, DenseNodeId> = BTreeMap::new();
    for raw in IDS {
        dense.insert(raw, graph.add_node(NodeRef::Static(VariableId::from_raw(raw))).unwrap());
    }
    for (a, b) in edges {
        graph.insert_directed(dense[&a], dense[&b]).unwrap();
    }
    let query = ChainRecoveryQuery {
        first: ChainPartial { variable: v(x1), response: v(r1), proxy: v(p1) },
        second: ChainPartial { variable: v(x2), response: v(r2), proxy: v(p2) },
    };
    match decide_chain_recovery(&graph, &query, &ctx()).expect("a decision") {
        ChainRecoveryDecision::Recovered(plan) => *plan,
        ChainRecoveryDecision::NonRecoverable(_) => panic!("expected a recovery plan"),
    }
}

fn assert_chain_truth(law: &ChainRecoveredLaw, truth: &[[f64; 2]; 2], tolerance: f64) {
    for (x1, row) in truth.iter().enumerate() {
        for (x2, expected) in row.iter().enumerate() {
            let got = law.cells()[x1][x2];
            assert!((got - expected).abs() < tolerance, "cell ({x1},{x2}): {got} vs {expected}");
        }
    }
}

#[test]
fn the_compiled_chain_recovery_equals_the_enumerated_truth_for_every_chain_shape() {
    antecedent::evidence_unit!("capability", "structural.chain_observation_recovery");
    for head in 0..2 {
        for dependent in [true, false] {
            let (observed, truth) = chain_scm(head, dependent);
            let compiled = Study::compile_chain_observation_recovery(
                chain_plan(head, dependent),
                observed,
                &ctx(),
            )
            .expect("the chain recovery compiles");
            assert_unit(&compiled.plan_view(), "structural.chain_observation_recovery");
            let recovered = compiled.evaluate(&ctx()).expect("the recovered law is published");
            assert_chain_truth(&recovered, &truth, 1e-12);
            let total: f64 = recovered.cells().iter().flatten().sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
    }
}

// -- design_based.chain_observation_recovery_bayesian --------------------------------------------------------

fn chain_cells(law: &ChainPatternLaw) -> Vec<f64> {
    law.both()
        .iter()
        .flatten()
        .copied()
        .chain(law.only_first().iter().copied())
        .chain(law.only_second().iter().copied())
        .chain(std::iter::once(law.neither()))
        .collect()
}

fn chain_from(cells: &[f64]) -> ChainPatternLaw {
    ChainPatternLaw::new(
        [[cells[0], cells[1]], [cells[2], cells[3]]],
        [cells[4], cells[5]],
        [cells[6], cells[7]],
        cells[8],
    )
    .expect("a pattern law")
}

/// The chain-recovery Dirichlet posterior mean, fed the exact preimage of the observed pattern
/// law, is that law to 1e-12, and the compiled chain recovery of it equals the enumerated
/// chain SCM truth to 1e-12 for every chain shape.
#[test]
fn the_published_chain_posterior_mean_recovers_the_enumerated_truth() {
    // `w = u (1 + 9 c) - c` has Dirichlet posterior mean exactly `u` at concentration `c`.
    let c = 1e-3;
    for head in 0..2 {
        for dependent in [true, false] {
            let (observed, truth) = chain_scm(head, dependent);
            let u = chain_cells(&observed);
            let k = u.len() as f64;
            let counts: Vec<f64> = u.iter().map(|&p| p * (1.0 + k * c) - c).collect();
            assert!(counts.iter().all(|w| *w >= 0.0));
            let moved = counts.iter().zip(&u).map(|(w, p)| (w - p).abs()).fold(0.0, f64::max);
            assert!(moved > 1e-4, "the update must be nontrivial: {moved}");
            let mean = posterior_point::dirichlet_mean(
                &counts,
                PosteriorRequest::IndependentNormal { scale: c },
                DirichletNamespace::ChainRecovery,
                &ctx(),
            )
            .expect("the posterior mean is published");
            antecedent::evidence_unit!(
                "capability",
                "design_based.chain_observation_recovery_bayesian"
            );
            for (m, p) in mean.iter().zip(&u) {
                assert!((m - p).abs() < 1e-12, "{m} vs {p}");
            }
            let recovered = Study::compile_chain_observation_recovery(
                chain_plan(head, dependent),
                chain_from(&mean),
                &ctx(),
            )
            .expect("the chain recovery compiles")
            .evaluate(&ctx())
            .expect("the recovered law");
            assert_chain_truth(&recovered, &truth, 1e-12);
        }
    }
}

// -- structural.sampled_observation_recovery ---------------------------------------------------------------

// Nodes: X0 = 0, X1 = 1, O = 2, R0 = 3, R1 = 4 (proxies 5, 6).
const EDGES: [(u32, u32); 3] = [(0, 1), (2, 0), (2, 1)];
const P_O: f64 = 0.4;
const P_X0: [f64; 2] = [0.3, 0.7]; // by O
const P_X1: [f64; 4] = [0.2, 0.5, 0.6, 0.8]; // by 2 * X0 + O
const P_R0: [f64; 2] = [0.5, 0.8]; // by O
const P_R1: [f64; 2] = [0.6, 0.9]; // by X0

fn bern(p1: f64, level: u8) -> f64 {
    if level == 1 { p1 } else { 1.0 - p1 }
}

fn sampled_model() -> MModel {
    let mut model = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 5).expect("a model");
    model.mechanisms.insert(2, vec![P_O]);
    model.mechanisms.insert(0, P_X0.to_vec());
    model.mechanisms.insert(1, P_X1.to_vec());
    model.mechanisms.insert(3, P_R0.to_vec());
    model.mechanisms.insert(4, P_R1.to_vec());
    model
}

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

fn effect_query(model: &MModel) -> RecoveredEffectQuery {
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(n))).unwrap();
    }
    for (a, b) in EDGES {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    RecoveredEffectQuery { graph, outcomes: Arc::from([v(1)]), treatments: Arc::from([v(0)]) }
}

/// The recovered effect of X0 on X1 from row counts alone, never calling the recovery or the
/// effect evaluation: it detects a wrong delete-one normalization or conditioning set.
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

/// Simpson quadrature of the normal density, not the estimator's error-function kernel.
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

/// Bisection on the Simpson distribution function.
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

#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
#[test]
fn the_compiled_sampled_bca_interval_matches_the_every_row_delete_one_reference() {
    antecedent::evidence_unit!("capability", "structural.sampled_observation_recovery");
    let model = sampled_model();
    let derivation = derive_sampled_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        &effect_query(&model),
        RecoveryLimits::default(),
        &ctx(),
    )
    .expect("a sampled recovery derivation");
    let data = SampledObservationInput {
        snapshot_id: SNAPSHOT.to_string(),
        rows: seeded_rows(2000, 8123),
    };
    let compiled = Study::compile_sampled_observation_recovery(
        (*derivation).clone(),
        data.clone(),
        SampledRecoveryConfig::bca(7142),
        &ctx(),
    )
    .expect("the sampled recovery compiles");
    assert_unit(&compiled.plan_view(), "structural.sampled_observation_recovery");
    let result = compiled.estimate(&ctx()).expect("the interval is published");
    let bca = result.receipt.bca.as_ref().expect("a BCa receipt");
    assert_eq!(result.failed_replicates, 0);
    assert_eq!(result.receipt.replicates.len(), 2000);
    assert_eq!(bca.jackknife.iter().map(|r| r.multiplicity).sum::<u64>(), 2000);
    assert!((result.effect - independent_effect(&data.rows)).abs() < 1e-12);
    // Every row deleted in turn, its effect recomputed from the remaining rows.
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
    let ties =
        result.replicate_effects.iter().filter(|x| x.to_bits() == result.effect.to_bits()).count();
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
}

// -- structural.measured_sampled_observation_recovery --------------------------------------------

/// The compiled measured replay of a sampled-recovery source publishes one scalar,
/// `recovered_effect`, whose point equals to 1e-12 the effect of X0 on X1 recomputed here from
/// the row counts alone (`independent_effect`: the delete-one normalized complete-case table
/// standardized over the fully observed O), on the enumerated m-graph SCM's 2000 seeded rows. Its
/// interval is the source's `BCa` interval (which the sampled-recovery truth test checks against
/// the every-row delete-one reference) and brackets the point; with weighted rows declared the
/// replay reports calibration `not_measured`.
#[test]
fn the_measured_sampled_replay_publishes_the_effect_recomputed_from_the_row_counts() {
    let model = sampled_model();
    let catalog = model.catalog();
    let effect = effect_query(&model);
    let derivation = derive_sampled_recovery(
        &model.graph,
        &model.query(),
        &catalog,
        &effect,
        RecoveryLimits::default(),
        &ctx(),
    )
    .expect("a sampled recovery derivation");
    let data = SampledObservationInput {
        snapshot_id: SNAPSHOT.to_string(),
        rows: seeded_rows(2000, 8123),
    };
    let source = Study::compile_sampled_observation_recovery(
        (*derivation).clone(),
        data.clone(),
        SampledRecoveryConfig::bca(7142),
        &ctx(),
    )
    .expect("the sampled recovery compiles")
    .estimate(&ctx())
    .expect("the source estimate");

    // The source artifact with the weighted row binding of `sampled_recovery_artifact.rs`.
    let mut weighted = catalog.clone();
    Arc::make_mut(&mut weighted.bindings)[0].weights =
        Some(antecedent_core::SupportedWeights { snapshot_identity: Arc::from(SNAPSHOT) });
    let wire = SampledRecoveryArtifactWire::checked(&SampledRecoveryArtifactInput {
        graph: &model.graph,
        effect: &effect,
        derivation: &derivation,
        catalog: &weighted,
        input: &data,
        result: &source,
        variable_names: &[],
    })
    .expect("a checked source artifact");
    let bytes = wire.export().expect("the source bytes");
    let expected = SampledRecoveryExpectation {
        premises_digest: Some(wire.premises_digest.clone()),
        data_digest: Some(wire.data_digest.clone()),
    };
    let compiled = Study::compile_measured_sampled_observation_recovery(
        &bytes,
        expected,
        SampledRecoveryConsumeLimits::default(),
        &ctx(),
    )
    .expect("the measured replay compiles");
    assert_unit(&compiled.plan_view(), "structural.measured_sampled_observation_recovery");
    let measured = compiled.measure(&ctx()).expect("the measured replay");
    antecedent::evidence_unit!("capability", "structural.measured_sampled_observation_recovery");

    let report = measured.report();
    assert_eq!(report.scalars.len(), 1);
    let scalar = &report.scalars[0];
    assert_eq!(scalar.name, "recovered_effect");
    let truth = independent_effect(&data.rows);
    assert!((scalar.point - truth).abs() < 1e-12, "{} vs hand {truth}", scalar.point);
    assert_eq!(scalar.level.to_bits(), 0.95_f64.to_bits());
    assert_eq!(scalar.lower.to_bits(), source.interval.lower.to_bits());
    assert_eq!(scalar.upper.to_bits(), source.interval.upper.to_bits());
    assert!(scalar.lower < scalar.point && scalar.point < scalar.upper);
    assert_eq!(report.calibration, "not_measured");
}
