//! Engineering tests of the surface `graph_posterior_weighted_target.rs` covers. `graph_posterior_weighted_target.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_possible_truncation, reason = "small graph node counts")]
#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "integration test with a planted truth and a hand-composed reference"
)]

mod common;

use antecedent::inference::{KernelFamily, TransportKernel};
use antecedent::{AverageEffectQuery, RefuteSuite, Study, StudyResult, WeightedTargetDeclaration};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{AdjacencyMask, set_edge};
use antecedent_discovery::{GraphPosterior, SamplingSummary};
use antecedent_estimate::AipwAte;
use antecedent_prob::InferenceDiagnostics;
use common::measurement::{gaussian, uniform};

const ROWS: usize = 3_000;
const Z: usize = 0;
const T: usize = 1;
const Y: usize = 2;
const CENTRE: f64 = 0.5;
const BANDWIDTH: f64 = 0.7;
/// Masses of the three structures: estimated, no path, refused for the target.
const MASSES: [f64; 3] = [0.6, 0.3, 0.1];

fn v(raw: usize) -> VariableId {
    VariableId::from_raw(u32::try_from(raw).unwrap())
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(17)
}

fn tau(z: f64) -> f64 {
    1.0 + 0.5 * z
}

fn data() -> TabularData {
    let mut normal = gaussian(91);
    let mut next = uniform(91, 1);
    let z: Vec<f64> = (0..ROWS).map(|_| normal()).collect();
    let t: Vec<f64> =
        z.iter().map(|&zi| f64::from(u8::from(next() < 1.0 / (1.0 + (-0.8 * zi).exp())))).collect();
    let y: Vec<f64> = (0..ROWS).map(|i| 0.5 * z[i] + t[i] * tau(z[i]) + 0.5 * normal()).collect();
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

fn target() -> WeightedTargetDeclaration {
    WeightedTargetDeclaration::kernel(
        TransportKernel::new(KernelFamily::Gaussian, BANDWIDTH).unwrap(),
        vec![v(Z)],
        vec![CENTRE],
        None,
    )
    .unwrap()
}

/// The directed edges of the three structures.
fn structures() -> [Vec<(usize, usize)>; 3] {
    [vec![(Z, T), (Z, Y), (T, Y)], vec![(Z, T), (Z, Y)], vec![(T, Y)]]
}

fn mask_of(edges: &[(usize, usize)]) -> AdjacencyMask {
    let mut mask = set_edge(0_u64, 3, edges[0].0, edges[0].1, true);
    for &(a, b) in &edges[1..] {
        mask = set_edge(mask, 3, a, b, true);
    }
    mask
}

fn posterior() -> GraphPosterior {
    let masks: Vec<AdjacencyMask> = structures().iter().map(|edges| mask_of(edges)).collect();
    let mut marginals = vec![0.0; 9];
    for (edges, weight) in structures().iter().zip(MASSES) {
        for &(a, b) in edges {
            marginals[a * 3 + b] += weight;
        }
    }
    GraphPosterior::from_atoms(
        3,
        MASSES.to_vec(),
        masks,
        marginals.clone(),
        marginals,
        SamplingSummary {
            ess: 1.0 / MASSES.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: InferenceDiagnostics::analytic("weighted_target_known_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_algorithm("weighted_target_known_truth")
}

fn estimator() -> AipwAte {
    AipwAte::new().with_bootstrap_replicates(0)
}

fn query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(v(T), v(Y))
}

fn route() -> StudyResult {
    Study::tabular(data())
        .graph_posterior(posterior())
        .estimator(estimator())
        .refute(RefuteSuite::None)
        .weighted_target(target())
        .query(query())
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap()
}

#[test]
fn the_route_names_the_target_and_the_mixture_in_its_record() {
    let result = route();
    let unit = result.unit().expect("the weighted posterior has an exact owner");
    assert_eq!(
        (unit.kind(), unit.record_id().as_str()),
        ("capability", "design_based.weighted_target_effect")
    );
    let effect = result.estimate().as_effect().unwrap();
    let ids: Vec<String> = effect
        .provenance
        .assumptions
        .entries
        .iter()
        .filter_map(|record| match &record.assumption {
            antecedent_core::Assumption::ParametricRestriction(declared) => {
                Some(declared.id.to_string())
            }
            _ => None,
        })
        .collect();
    assert!(ids.iter().any(|id| id == "estimate.weighted_target_population"), "{ids:?}");
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref()
            == "estimate.graph_posterior.weighted_target_mixture"
            && d.fields.iter().any(|(key, value)| {
                key.as_ref() == "unanswered_mass" && value.as_ref() == "0.1"
            })),
        "the mixture note states the unanswered mass"
    );
}

#[test]
fn a_study_without_a_target_keeps_the_default_mixture_rule() {
    // Without a declared population the structures disagree on their adjustment sets and the
    // scalar is withheld, exactly as before the target seam existed.
    let result = Study::tabular(data())
        .graph_posterior(posterior())
        .refute(RefuteSuite::None)
        .query(query())
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap();
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.code.as_ref() != "estimate.graph_posterior.weighted_target_mixture")
    );
}

// ---- the Bayesian path ----------------------------------------------------------------------

fn bayesian() -> antecedent::inference::InferenceMode {
    antecedent::inference::InferenceMode::Bayesian(
        antecedent::inference::BayesianConfig::conjugate().n_draws(2_000).prior_scale(100.0),
    )
}

/// A posterior whose one structure identifies the planted effect with the target's covariate in
/// the adjustment set, so every refuter replicate has that structure to re-estimate.
fn refutable_posterior() -> GraphPosterior {
    let masks = [mask_of(&structures()[0])];
    let mut marginals = vec![0.0; 9];
    for &(a, b) in &structures()[0] {
        marginals[a * 3 + b] = 1.0;
    }
    GraphPosterior::from_atoms(
        3,
        vec![1.0],
        masks,
        marginals.clone(),
        marginals,
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("weighted_target_refuters"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_algorithm("weighted_target_refuters")
}

fn refuted(bayes: bool, suite: RefuteSuite) -> StudyResult {
    let builder = Study::tabular(data())
        .graph_posterior(refutable_posterior())
        .refute(suite)
        .weighted_target(target())
        .query(query());
    let builder =
        if bayes { builder.inference(bayesian()) } else { builder.estimator(estimator()) };
    builder.build().unwrap().run(&ctx()).unwrap()
}

#[test]
fn the_cheap_and_placebo_suites_run_for_a_target_too() {
    for bayes in [false, true] {
        for suite in [RefuteSuite::Cheap, RefuteSuite::PlaceboAndRcc] {
            let result = refuted(bayes, suite);
            assert!(!result.refutations.is_empty(), "{suite:?} under bayes={bayes}");
        }
    }
}
