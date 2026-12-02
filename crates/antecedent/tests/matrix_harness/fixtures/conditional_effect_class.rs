//! The conditional effect on an equivalence class (a Cpdag) and on a partial ancestral graph
//! (a Pag), explicit, accepted and as a graph posterior. Factored from
//! `class_explicit_known_truth.rs` (explicit and accepted) and `class_posterior_known_truth.rs`
//! (graph posterior); the closed forms are those recorded in
//! `assurance/verification/conformance/bayesian/known_truth_mixtures`.
//!
//! The design is modifier-heterogeneous: `Y = 2T + 2Z + T Z +/- 0.2`, so the effect of `T` at
//! modifier value `z` is `tau(z) = 2 + z` (the fixture's structural slope 2 plus an interaction
//! of 1). The Cpdag reads the fixture's confounded 6/2/2/6 `(z, t)` counts, where `z - t` has two
//! equally weighted completions, the Pag the design with `Z` independent of `T`. The `z = 1` cells
//! are repeated `z1_scale` times, which moves `P(z = 1)`. The modifier-averaged conditional
//! effect is `tau(0) + P(z = 1) = 2 + P(z = 1)`: two modifier mixes recover `tau(0)` and
//! `tau(1)`, so the published value at the second mix is higher by the closed-form 0.25, which a
//! modifier-free effect (crude 2.75 or adjusted 2.5) cannot satisfy. A graph posterior mixes
//! atoms that each answer this way and states the reverse-causal atom's mass as unidentified.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::SupportGraphClass as G;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyBuilder,
    StudyResult,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ConditionalEffectQuery, ExecutionContext, ResponseValue,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_cpdag, adjacency_masks_from_pag};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{Cpdag, Dag, DenseNodeId, Pag};
use antecedent_prob::InferenceDiagnostics;

use crate::matrix_harness::{Case, Run};

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap()
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn sampling(weights: &[f64]) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
        diagnostics: InferenceDiagnostics::analytic("class_posterior_known_truth"),
        rejected_invalid: 0,
    }
}

/// Exact equality of two indicator values (the design only holds literal 0/1 levels).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// The modifier-heterogeneous table and its `P(z = 1)`.
fn heterogeneous_data(confounded: bool, z1_scale: usize) -> (TabularData, f64) {
    let counts: [(f64, f64, usize); 4] = if confounded {
        [(0.0, 0.0, 6), (0.0, 1.0, 2), (1.0, 0.0, 2), (1.0, 1.0, 6)]
    } else {
        [(0.0, 0.0, 4), (0.0, 1.0, 4), (1.0, 0.0, 4), (1.0, 1.0, 4)]
    };
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..20 {
        for (zi, ti, count) in counts {
            let copies = if same(zi, 1.0) { z1_scale } else { 1 };
            for row in 0..(count * copies) {
                let epsilon = if row % 2 == 0 { -0.2 } else { 0.2 };
                t.push(ti);
                z.push(zi);
                y.push(2.0 * ti + 2.0 * zi + ti * zi + epsilon);
            }
        }
    }
    let share = z.iter().sum::<f64>() / z.len() as f64;
    (
        TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap(),
        share,
    )
}

fn conditional_query() -> CausalQuery {
    CausalQuery::ConditionalEffect(
        ConditionalEffectQuery::try_new(
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_effect_modifiers([VariableId::from_raw(2)]),
        )
        .unwrap(),
    )
}

/// `z - t` undirected with `z -> y`, `t -> y`: completions `z -> t` (effect 2) and `t -> z` (3).
fn two_completion_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(3);
    g.insert_directed(d(2), d(1)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_undirected(d(2), d(0)).unwrap();
    g
}

/// `z -> t -> y` with `z` not adjacent to `y`: a visible edge, one completion.
fn visible_pag() -> Pag {
    let mut g = Pag::with_variables(3);
    g.insert_directed(d(2), d(0)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g
}

fn dag_cpdag(edges: &[(u32, u32)]) -> Cpdag {
    let mut g = Dag::with_variables(3);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    Cpdag::from_dag(&g)
}

fn cpdag_posterior(weights: &[f64], graphs: &[Cpdag]) -> GraphPosterior {
    let masks: Vec<_> = graphs.iter().map(|g| adjacency_mask_from_cpdag(g).unwrap()).collect();
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
}

fn pag_of(edges: &[(u32, u32)]) -> Pag {
    let mut g = Pag::with_variables(3);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    g
}

fn pag_posterior(weights: &[f64], graphs: &[Pag]) -> GraphPosterior {
    let (mut masks, mut marks) = (Vec::new(), Vec::new());
    for graph in graphs {
        let (adj, mark) = adjacency_masks_from_pag(graph).unwrap();
        masks.push(adj);
        marks.push(mark);
    }
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_mark_atoms(marks)
    .unwrap()
}

/// The fixture's three disagreeing atoms: `T -> Y` (direct), `Z -> T, Z -> Y, T -> Y`
/// (adjusted) and the reverse-causal `Y -> T` (unidentified), as Cpdag atoms.
fn cpdag_atoms(weights: &[f64]) -> GraphPosterior {
    cpdag_posterior(
        weights,
        &[dag_cpdag(&[(0, 1)]), dag_cpdag(&[(0, 1), (2, 0), (2, 1)]), dag_cpdag(&[(1, 0)])],
    )
}

/// One identified Pag atom (`Z -> T -> Y`, `Z` not adjacent to `Y`) and the unidentified
/// reverse-causal `Y -> T`.
fn pag_atoms(weights: &[f64]) -> GraphPosterior {
    pag_posterior(weights, &[pag_of(&[(2, 0), (0, 1)]), pag_of(&[(1, 0)])])
}

/// The inference mode and the tolerance each is held to: the frequentist fit is exact on the
/// noise-balanced cells, the Bayesian posterior mean within the posterior band.
fn inference(case: &Case) -> (InferenceMode, f64) {
    if case.bayesian() {
        let draws = 256;
        let config = BayesianConfig::conjugate().n_draws(draws).prior_scale(1_000_000.0);
        (InferenceMode::Bayesian(config), 0.01)
    } else {
        (InferenceMode::Frequentist, 1e-6)
    }
}

/// The case's study at the modifier mix `z1_scale`, and the table's `P(z = 1)`.
fn study_builder(case: &Case, z1_scale: usize) -> Result<(StudyBuilder, f64), String> {
    let cpdag = matches!(case.graph_class(), G::Cpdag);
    if !cpdag && !matches!(case.graph_class(), G::Pag) {
        return Err(format!("{}: no class design", case.unit_id()));
    }
    let weights = floats(&fixture()["static_average_effect"]["posterior_weights"]);
    let (data, share) = heterogeneous_data(cpdag, z1_scale);
    let base = Study::tabular(data);
    let builder = if case.graph_posterior() {
        base.graph_posterior(if cpdag {
            cpdag_atoms(&weights)
        } else {
            pag_atoms(&[weights[0] + weights[1], weights[2]])
        })
    } else {
        match (cpdag, case.accepted()) {
            (true, false) => base.graph(two_completion_cpdag()),
            (true, true) => base.graph(AcceptedGraph::from(two_completion_cpdag())),
            (false, false) => base.graph(visible_pag()),
            (false, true) => base.graph(AcceptedGraph::from(visible_pag())),
        }
    };
    let (mode, _) = inference(case);
    Ok((builder.query(conditional_query()).inference(mode).bootstrap_replicates(0), share))
}

/// The atoms that identified the query publish `tau(0) + P(z = 1)`.
fn identified_atoms(result: &StudyResult) -> Vec<f64> {
    result
        .structural_response
        .as_ref()
        .expect("structural response")
        .atoms
        .iter()
        .filter_map(|atom| match atom.value.as_ref() {
            Some(ResponseValue::Scalar(v)) => Some(*v),
            Some(other) => panic!("expected a scalar response, got {other:?}"),
            None => None,
        })
        .collect()
}

/// The conditional-effect cases of a Cpdag or a Pag.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let expected = if case.bayesian() {
        EstimatorId::BayesianConditional
    } else {
        EstimatorId::ConditionalLinearAdjustment
    };
    if case.estimator.as_str() != expected.as_str() {
        return Err(case.no_design());
    }
    let (builder, share) = study_builder(case, 1)?;
    let pin = fixture();
    let tau0 = floats(&pin["static_average_effect"]["identified_atom_effects"])[1];
    let unidentified = pin["static_average_effect"]["expected_unidentified_mass"].as_f64().unwrap();
    // The explicit and accepted cells and the graph posterior cells were pinned under two seeds.
    let seed = if case.graph_posterior() { 12 } else { 3 };
    Ok(Run::new(builder, seed, move |case, result| {
        let (_, tolerance) = inference(case);
        let truth = tau0 + share;
        let cpdag = matches!(case.graph_class(), G::Cpdag);
        let published = if case.graph_posterior() {
            // Every identified atom publishes the same value; the reverse-causal atom's mass
            // stays unidentified and is not redistributed.
            let atoms = identified_atoms(result);
            assert_eq!(atoms.len(), if cpdag { 2 } else { 1 });
            for atom in &atoms {
                assert!((atom - truth).abs() < tolerance, "atom {atom} vs {truth}");
            }
            let mass = result.structural_response.as_ref().unwrap().unidentified_mass;
            assert!((mass - unidentified).abs() < 1e-9, "unidentified mass {mass}");
            atoms[0]
        } else {
            let ate = result.estimate().as_effect().unwrap().ate;
            assert!((ate - truth).abs() < tolerance, "effect {ate} vs {truth}");
            ate
        };
        // The effect moves with the modifier distribution: P(z = 1) is 0.5 then 0.75.
        let (second, second_share) = study_builder(case, 3).unwrap();
        let again = second
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(seed))
            .unwrap();
        let moved = if case.graph_posterior() {
            identified_atoms(&again)[0]
        } else {
            again.estimate().as_effect().unwrap().ate
        };
        assert!((moved - (tau0 + second_share)).abs() < tolerance, "effect {moved}");
        assert!(
            (moved - published - 0.25).abs() < 2.0 * tolerance,
            "modifier dependence {published} then {moved}"
        );
    }))
}
