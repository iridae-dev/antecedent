//! CPDAG/PAG graph-posterior `AverageEffect`: policy, mass, and weight basis.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::{InferenceMode, RefuteSuite, StructuralAggregationPolicy, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::adjacency_mask_from_cpdag;
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{Cpdag, Dag, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::CustomEffectValidator;

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn ate() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
}

fn known_truth_mixture_pin() -> serde_json::Value {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap();
    expected["static_average_effect"].clone()
}

/// Balanced `(z, t)` design from `known_truth_mixtures`: `Y = 2T + 2Z ± 0.2`.
fn mixture_data(n: usize) -> TabularData {
    let mut treatment = Vec::with_capacity(n);
    let mut outcome = Vec::with_capacity(n);
    let mut confounder = Vec::with_capacity(n);
    for _ in 0..(n / 16) {
        for (z, t, count) in [(0.0, 0.0, 6), (0.0, 1.0, 2), (1.0, 0.0, 2), (1.0, 1.0, 6)] {
            for row in 0..count {
                let epsilon = if row % 2 == 0 { -0.2 } else { 0.2 };
                treatment.push(t);
                confounder.push(z);
                outcome.push(2.0 * t + 2.0 * z + epsilon);
            }
        }
    }
    TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", confounder.as_slice()),
    ])
    .unwrap()
}

fn reverse_causal_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(3);
    g.insert_directed(d(1), d(0)).unwrap();
    g
}

fn oriented(from_z: bool) -> Cpdag {
    let mut g = Dag::with_variables(3);
    g.insert_directed(d(0), d(1)).unwrap();
    if from_z {
        g.insert_directed(d(2), d(0)).unwrap();
        g.insert_directed(d(2), d(1)).unwrap();
    }
    Cpdag::from_dag(&g)
}

/// `t → y`, `z → y`: different mask from `oriented(false)`, same empty adjustment.
fn outcome_parent_cpdag() -> Cpdag {
    let mut g = Dag::with_variables(3);
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_directed(d(2), d(1)).unwrap();
    Cpdag::from_dag(&g)
}

fn cpdag_posterior(weights: &[f64], graphs: &[Cpdag]) -> GraphPosterior {
    let n = graphs[0].node_count();
    let masks: Vec<antecedent_discovery::AdjacencyMask> =
        graphs.iter().map(|graph| adjacency_mask_from_cpdag(graph).unwrap()).collect();
    GraphPosterior::from_atoms(
        n,
        weights.to_vec(),
        masks,
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("class_posterior_ate"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
}

fn run(data: TabularData, gp: GraphPosterior, inference: InferenceMode) -> antecedent::StudyResult {
    run_with(data, gp, inference, RefuteSuite::None, &[])
}

fn run_with(
    data: TabularData,
    gp: GraphPosterior,
    inference: InferenceMode,
    refute: RefuteSuite,
    validators: &[Arc<dyn CustomEffectValidator>],
) -> antecedent::StudyResult {
    let ctx = ExecutionContext::for_tests(1);
    Study::tabular(data)
        .graph_posterior(gp)
        .query(ate())
        .refute(refute)
        .inference(inference)
        .custom_validators(validators.to_vec())
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap()
}

fn has_policy(result: &antecedent::StudyResult, policy: StructuralAggregationPolicy) -> bool {
    result.diagnostics.iter().any(|d| {
        d.code.as_ref() == "estimate.graph_posterior.structural_aggregation"
            && d.message.contains(policy.as_str())
    })
}

/// Independent check previously cited by the claim of matrix
/// `AverageEffect/Cpdag/graph_posterior/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn class_posterior_frequentist_numeric_pins() {
    // Supported evidence entry covering both the disagreeing-estimand fixture
    // (identified set + retained unidentified mass) and the same-estimand
    // two-atom mixture scalar + joint IF SE pin.
    let pin = known_truth_mixture_pin();
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let atom_effects: Vec<f64> = pin["identified_atom_effects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let weights: Vec<f64> =
        pin["posterior_weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let unidentified_truth = pin["expected_unidentified_mass"].as_f64().unwrap();
    // The design is balanced with zero-mean noise in every cell, so the estimates equal the
    // closed forms 3 and 2 to rounding (observed gap far below 1e-9); the pin's published
    // tolerance is far wider than the 1.0 spacing of the atoms needs.
    let tolerance = 1e-9;
    let direct_effect = atom_effects[0];
    let data = mixture_data(n);
    let disagree =
        cpdag_posterior(&weights, &[oriented(false), oriented(true), reverse_causal_cpdag()]);
    let disagree_result = run(data.clone(), disagree, InferenceMode::Frequentist);
    assert!(has_policy(&disagree_result, StructuralAggregationPolicy::GraphDependentAtoms));
    assert!(!disagree_result.estimate().as_effect().unwrap().ate.is_finite());
    let disagree_mix = disagree_result.structural_response.as_ref().unwrap();
    assert!((disagree_mix.unidentified_mass - unidentified_truth).abs() < 1e-12);
    // The two identified completions-of-atoms estimate the closed-form effects 3 (no
    // adjustment) and 2 (adjusting for z); the published set is exactly their span.
    let set = disagree_mix.identified_set.as_ref().expect("identified set");
    assert!(
        (set.lower[0] - atom_effects[1]).abs() < 1e-6
            && (set.upper[0] - atom_effects[0]).abs() < 1e-6,
        "identified set [{}, {}] vs closed-form [{}, {}]",
        set.lower[0],
        set.upper[0],
        atom_effects[1],
        atom_effects[0]
    );
    let same = cpdag_posterior(&[0.6, 0.4], &[oriented(false), outcome_parent_cpdag()]);
    let same_result = run(data, same, InferenceMode::Frequentist);
    assert!(has_policy(&same_result, StructuralAggregationPolicy::SameEstimandWeightedMean));
    assert!((same_result.estimate().as_effect().unwrap().ate - direct_effect).abs() < tolerance);
    assert!(same_result.estimate().as_effect().unwrap().se_analytic().is_finite());
}
