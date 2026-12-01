//! Engineering tests of the surface `conditional_effect_admg_validation_truth.rs` covers. `conditional_effect_admg_validation_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{AcceptedGraph, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ConditionalEffectQuery, ExecutionContext, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_admg, set_edge};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;

const FIXTURE: &str = include_str!(
    "../../../assurance/verification/conformance/estimate/admg_conditional_strata/expected.json"
);

#[allow(
    dead_code,
    reason = "a shape shared with conditional_effect_admg_validation_truth.rs, whose tests use the rest"
)]
struct Truth {
    cells: Vec<(Vec<f64>, usize)>,
    expected: f64,
    bayes_tolerance: f64,
    null_tolerance: f64,
    stability_tolerance: f64,
    unidentified_mass: f64,
    document: serde_json::Value,
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn truth() -> Truth {
    let document: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let cells = document["table"]
        .as_array()
        .unwrap()
        .iter()
        .map(|cell| {
            let at = |key: &str| cell[key].as_f64().unwrap();
            (vec![at("z"), at("x"), at("y")], cell["count"].as_u64().unwrap() as usize)
        })
        .collect();
    let tolerance = |key: &str| document["tolerance"][key].as_f64().unwrap();
    Truth {
        cells,
        expected: document["expected_ate"].as_f64().unwrap(),
        bayes_tolerance: tolerance("bayesian_posterior_mean"),
        null_tolerance: tolerance("placebo_null"),
        stability_tolerance: tolerance("stability"),
        unidentified_mass: document["graph_posterior"]["unidentified_mass"].as_f64().unwrap(),
        document,
    }
}

fn var(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn node(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn table(truth: &Truth) -> TabularData {
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 3];
    for (levels, count) in &truth.cells {
        for (column, level) in columns.iter_mut().zip(levels) {
            column.extend(std::iter::repeat_n(*level, *count));
        }
    }
    TabularData::from_f64_columns(
        ["z", "x", "y"].iter().zip(&columns).map(|(name, column)| (*name, column.as_slice())),
    )
    .unwrap()
}

fn conditional() -> CausalQuery {
    CausalQuery::ConditionalEffect(
        ConditionalEffectQuery::try_new(
            AverageEffectQuery::binary_ate(var(1), var(2)).with_effect_modifiers(vec![var(0)]),
        )
        .unwrap(),
    )
}

/// `Z -> X`, `Z -> Y`, `X -> Y`, `Z <-> X`: a latent common cause of the modifier and the
/// treatment. Conditioning on `Z` closes the back door of `X -> Y`.
fn bow_graph() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(0), node(2)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(0), node(1)).unwrap();
    graph
}

/// `Z -> X`, `X -> Y`, `Z <-> Y`: latent-confounded without a bow, so an ADMG posterior
/// adjacency can encode it; conditioning on `Z` closes `X <- Z <-> Y`.
fn posterior_graph() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(0), node(2)).unwrap();
    graph
}

fn posterior(kind: GraphPosteriorAtomKind, unidentified: bool, truth: &Truth) -> GraphPosterior {
    let weights: Vec<f64> = truth.document["graph_posterior"]["weights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|weight| weight.as_f64().unwrap())
        .collect();
    let identified = adjacency_mask_from_admg(&posterior_graph()).unwrap();
    // A directed cycle is not an ADMG: the atom stays unidentified.
    let mut cycle = set_edge(0, 3, 0, 1, true);
    cycle = set_edge(cycle, 3, 1, 2, true);
    cycle = set_edge(cycle, 3, 2, 0, true);
    let second = if unidentified { cycle } else { identified.clone() };
    GraphPosterior::from_atoms(
        3,
        weights,
        vec![identified, second],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("conditional_effect_admg_validation_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
}

fn effect(result: &StudyResult) -> f64 {
    result.estimate().as_effect().unwrap().ate
}

const SUITES: [RefuteSuite; 3] = [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full];

/// The retained plan runs every explicit, accepted and graph-posterior cell with the builder
/// dropped; the plan names the IDC identifier and the functional estimator.
#[test]
#[allow(
    clippy::unnecessary_map_or,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn conditional_effect_admg_cells_execute_from_the_retained_plan_with_the_builder_dropped() {
    let truth = truth();
    let data = table(&truth);
    let context = ExecutionContext::for_tests(43);
    let temporal = TemporalAdmg::from_static_contemporaneous(&bow_graph()).unwrap();
    for suite in SUITES {
        for variant in 0..4 {
            let base = Study::tabular(data.clone())
                .query(conditional())
                .inference(InferenceMode::Frequentist)
                .refute(suite)
                .bootstrap_replicates(0);
            let builder = match variant {
                0 => base.graph(bow_graph()),
                1 => base.graph(AcceptedGraph::from(temporal.clone())),
                2 => base.graph_posterior(posterior(GraphPosteriorAtomKind::Admg, false, &truth)),
                _ => base.graph_posterior(posterior(
                    GraphPosteriorAtomKind::TemporalAdmg,
                    true,
                    &truth,
                )),
            };
            let study = builder.clone().build().unwrap();
            let prepared = study.prepare(&context).unwrap();
            drop(builder);
            drop(study);
            let plan = &prepared.plan().logical.record;
            assert_eq!(plan.identifier.as_deref(), Some("general.id"), "variant {variant}");
            assert_eq!(plan.estimator.as_deref(), Some("functional.effect"), "variant {variant}");
            let click = prepared.estimate(&data, &context).unwrap();
            // Frequentist publishes the point only; the Bayesian arm below publishes the
            // posterior-quantile interval of the same contrast.
            assert!(
                click
                    .interval()
                    .as_ref()
                    .map_or(true, |b| b.method == antecedent_core::IntervalMethod::None)
            );
            assert!(
                (effect(&click) - truth.expected).abs() < 1e-9,
                "variant {variant}: {}",
                effect(&click)
            );
            assert_eq!(click.refutations.is_empty(), suite == RefuteSuite::None);
        }
    }
}
