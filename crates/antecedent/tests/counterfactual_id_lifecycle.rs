//! The counterfactual-identification facade end to end: prepare once,
//! evaluate and refresh on laws (exact and counted), export and consume the
//! `counterfactual_id_admg_v1` artifact (replay plus an independent direct-sum
//! recomputation), typed and re-sealed artifact mutations, consumer limits, the
//! refusal boundary, and the Markovian regression against the fixed-DAG edge
//! contrast.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::type_complexity,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::result_large_err,
    reason = "test fixtures: small exact indices, levels and enumerated probabilities; exact bit comparisons are the assertion"
)]

#[path = "../../antecedent-identify/tests/support/latent_scm.rs"]
mod latent_scm;

use antecedent::counterfactual_id::{
    CounterfactualIdOptions, PreparedCounterfactualId, prepare_counterfactual_id,
};
use antecedent_core::{CounterfactualEventQuery, ExecutionContext, RegimeId, Value, VariableId};
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId};
use latent_scm::{LatentScm, Rng};

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn admg(n: u32, directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut g = Admg::with_variables(n);
    for &(a, b) in directed {
        g.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    for &(a, b) in bidirected {
        g.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    g
}

fn names(n: usize) -> Vec<String> {
    ["x", "m", "y", "w", "z", "u"][..n].iter().map(|s| (*s).to_string()).collect()
}

fn levels(cards: &[usize]) -> Vec<Vec<f64>> {
    cards.iter().map(|&c| (0..c).map(|l| l as f64).collect()).collect()
}

fn axes(cards: &[usize]) -> Vec<DiscreteAxis> {
    cards
        .iter()
        .enumerate()
        .map(|(i, &c)| DiscreteAxis {
            variable: v(u32::try_from(i).unwrap()),
            values: (0..c).map(|l| Value::f64(l as f64)).collect::<Vec<_>>().into(),
        })
        .collect()
}

fn exact(cards: &[usize], probabilities: Vec<f64>, snapshot: &str) -> ExactDiscreteLaw {
    ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(0),
        [],
        axes(cards),
        probabilities,
        snapshot,
        LawTolerance::default(),
    )
    .unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * (1.0 + a.abs().max(b.abs()))
}

const FRONT_DIRECTED: [(u32, u32); 2] = [(0, 1), (1, 2)];
const FRONT_BIDIRECTED: [(u32, u32); 1] = [(0, 2)];

fn frontdoor_scm(seed: u64, cards: &[usize]) -> LatentScm {
    LatentScm::random(&mut Rng::new(seed), cards, &[(0, 1), (1, 2)], &[(0, 2)], 3)
}

fn prepare_frontdoor(cards: &[usize]) -> PreparedCounterfactualId {
    prepare_counterfactual_id(
        admg(3, &FRONT_DIRECTED, &FRONT_BIDIRECTED),
        names(3),
        levels(cards),
        &CounterfactualEventQuery::effect_on_treated(v(0), 1.0, 0.0, v(2), 1.0).unwrap(),
        CounterfactualIdOptions::default(),
        &ctx(),
    )
    .unwrap()
}

#[test]
fn prepare_once_and_evaluate_every_law_against_the_enumerated_truth() {
    antecedent::evidence_unit!("capability", "structural.counterfactual_id_evaluation");
    let cards = [2, 3, 2];
    let prepared = prepare_frontdoor(&cards);
    let derivation = prepared.derivation().clone();
    for seed in [1, 2, 3] {
        let scm = frontdoor_scm(seed, &cards);
        // The compiled CounterfactualIdEvaluation route, the unit this test asserts about.
        let effect = prepared
            .compile_evaluation(exact(&cards, scm.observational(), "s"), &ctx())
            .unwrap()
            .execute(&ctx())
            .unwrap();
        // Refresh keeps the derivation: no re-identification.
        assert_eq!(effect.derivation(), &derivation);
        let truths = scm.ett_numerators(0, 1, 0, 2);
        let total: f64 = truths.iter().sum();
        for ((level, p), truth) in effect.outcome_distribution.iter().zip(&truths) {
            assert!(close(*p, truth / total), "level {level}: {p} vs {}", truth / total);
        }
        assert!(close(effect.probability, truths[1] / total));
        // The contrast: E[Y_x | x'] - E[Y | x'] from the enumerated model.
        let observed = scm.ett_numerators(0, 0, 0, 2);
        let obs_total: f64 = observed.iter().sum();
        let truth_effect = truths[1] / total - observed[1] / obs_total;
        assert!(
            close(effect.effect.unwrap(), truth_effect),
            "{:?} vs {truth_effect}",
            effect.effect
        );
        assert!(!effect.independently_verified);
    }
}

// ---------------------------------------------------------------- artifact

// ---------------------------------------------------------------- refusals
