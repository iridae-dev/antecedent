//! Engineering tests of the surface `recovery_facade_truth.rs` covers. `recovery_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "the BCa reference reproduces the declared exact-tie convention; fixture counts are small"
)]

#[path = "../../antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use std::collections::BTreeMap;

use antecedent::analysis::posterior_point;
use antecedent::{RecoveryEvaluation, Study, StudyBuilder};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest};
use antecedent_estimate::{ChainPatternLaw, ChainRecoveredLaw};
use antecedent_expr::{ExactDiscreteLaw, ExactEvaluationLimits, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{
    ChainPartial, ChainRecoveryDecision, ChainRecoveryPlan, ChainRecoveryQuery, RecoveryLimits,
    decide_chain_recovery,
};
use recovery_scm::{MModel, v};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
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
