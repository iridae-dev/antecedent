//! The conditional effect on an ADMG and on a `TemporalAdmg` (explicit, accepted and graph
//! posterior) against the stratified difference of an exact table. Factored from
//! `conditional_effect_admg_validation_truth.rs` and
//! `conditional_effect_admg_bayesian_interval.rs`.
//!
//! The fixture `assurance/verification/conformance/estimate/admg_conditional_strata` counts eight
//! `(z, x, y)` cells with different effects in the two strata of the modifier `z`; the
//! modifier-conditioned contrast is `sum_z P(z) (E[y | x = 1, z] - E[y | x = 0, z]) = 7/27`. A
//! `TemporalAdmg` is read through the contemporaneous projection of its template, so it answers
//! with the same number. A graph posterior mixes atoms that each answer with the executor a
//! supplied ADMG has and states the mass of an atom the identifier refuses: here a directed
//! cycle, which is no ADMG. The functional refuter state runs the placebo treatment (exact null
//! 0), subset stability and, under full, the placebo outcome and bootstrap stability of the whole
//! procedure; the Bayesian arm refits at each prior-grid point. The Bayesian cells publish the
//! posterior-quantile interval of the Dirichlet row posterior from the retained plan with the
//! builder dropped.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::support::SupportGraphClass as G;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyBuilder,
    StudyResult,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ConditionalEffectQuery, ExecutionContext, IntervalMethod,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_admg, set_edge};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;

use crate::matrix_harness::{Case, Run};

const FIXTURE: &str = include_str!(
    "../../../../../assurance/verification/conformance/estimate/admg_conditional_strata/expected.json"
);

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
    reason = "the fixture is bounded and its exact scientific assertions stay together"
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

/// The identified atom and a directed cycle, which is no ADMG: that atom stays unidentified.
fn posterior(kind: GraphPosteriorAtomKind, truth: &Truth) -> GraphPosterior {
    let weights: Vec<f64> = truth.document["graph_posterior"]["weights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|weight| weight.as_f64().unwrap())
        .collect();
    let identified = adjacency_mask_from_admg(&posterior_graph()).unwrap();
    let mut cycle = set_edge(0, 3, 0, 1, true);
    cycle = set_edge(cycle, 3, 1, 2, true);
    cycle = set_edge(cycle, 3, 2, 0, true);
    GraphPosterior::from_atoms(
        3,
        weights,
        vec![identified, cycle],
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

fn inference(case: &Case) -> InferenceMode {
    if case.bayesian() {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(256).prior_scale(1_000.0))
    } else {
        InferenceMode::Frequentist
    }
}

fn inference_name(case: &Case) -> &'static str {
    if case.bayesian() { "Bayesian" } else { "Frequentist" }
}

fn suite_name(suite: RefuteSuite) -> &'static str {
    match suite {
        RefuteSuite::Cheap => "cheap",
        RefuteSuite::Full => "full",
        _ => "none",
    }
}

/// The case's study: a bow ADMG (or its `TemporalAdmg` projection) explicit or accepted, or the
/// two-atom posterior of the same class.
fn study_builder(case: &Case, truth: &Truth) -> Result<StudyBuilder, String> {
    let temporal = matches!(case.graph_class(), G::TemporalAdmg);
    if !temporal && !matches!(case.graph_class(), G::Admg) {
        return Err(format!("{}: no ADMG design", case.unit_id()));
    }
    let base = Study::tabular(table(truth));
    let builder = if case.graph_posterior() {
        let kind = if temporal {
            GraphPosteriorAtomKind::TemporalAdmg
        } else {
            GraphPosteriorAtomKind::Admg
        };
        base.graph_posterior(posterior(kind, truth))
    } else if temporal {
        let graph = TemporalAdmg::from_static_contemporaneous(&bow_graph()).unwrap();
        if case.accepted() { base.graph(AcceptedGraph::from(graph)) } else { base.graph(graph) }
    } else if case.accepted() {
        base.graph(AcceptedGraph::from(bow_graph()))
    } else {
        base.graph(bow_graph())
    };
    Ok(builder.query(conditional()).inference(inference(case)).bootstrap_replicates(0))
}

/// The published effect, and the refuters the fixture's contract names for this inference mode
/// and depth, each passing with the null or the original as its expectation.
fn assert_cell(case: &Case, result: &StudyResult, truth: &Truth) {
    let tolerance = if case.bayesian() {
        truth.bayes_tolerance
    } else {
        truth.document["tolerance"]["frequentist"].as_f64().unwrap()
    };
    let effect = result.estimate().as_effect().unwrap().ate;
    assert!(
        (effect - truth.expected).abs() < tolerance,
        "{effect} vs stratified difference {}",
        truth.expected
    );
    if case.suite() == RefuteSuite::None {
        assert!(result.refutations.is_empty());
        return;
    }
    let wanted: Vec<&str> = truth.document["refuter_contract"][inference_name(case)]
        [suite_name(case.suite())]
    .as_array()
    .unwrap()
    .iter()
    .map(|name| name.as_str().unwrap())
    .collect();
    let mut names: Vec<&str> =
        result.refutations.iter().map(|report| report.refuter.as_ref()).collect();
    names.sort_unstable();
    let mut wanted = wanted;
    wanted.sort_unstable();
    assert_eq!(names, wanted, "the refuters that ran");
    for report in &result.refutations {
        assert!(report.passed, "{} flags the exact table", report.refuter);
        match report.refuter.as_ref() {
            "target.placebo_treatment" | "target.placebo_outcome" => assert!(
                report.refuted_ate.abs() < truth.null_tolerance,
                "{} must sit at the null 0, got {}",
                report.refuter,
                report.refuted_ate
            ),
            "target.subset_stability" | "target.bootstrap_stability" => assert!(
                (report.refuted_ate - truth.expected).abs() < truth.stability_tolerance,
                "{} moved the effect to {}",
                report.refuter,
                report.refuted_ate
            ),
            _ => {}
        }
    }
}

/// The conditional-effect cases of an ADMG or a `TemporalAdmg`.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.estimator.as_str() != EstimatorId::FunctionalEffect.as_str() {
        return Err(case.no_design());
    }
    let truth = truth();
    let builder = study_builder(case, &truth)?;
    let seed = if case.graph_posterior() { 42 } else { 41 };
    Ok(Run::new(builder, seed, move |case, result| {
        assert_cell(case, result, &truth);
        if case.graph_posterior() {
            let mixture = result.structural_response.as_ref().expect("atom mixture");
            assert!((mixture.unidentified_mass - truth.unidentified_mass).abs() < 1e-12);
        } else {
            assert!(
                result.diagnostics.iter().all(|d| d.code.as_ref() != "refute.skipped"),
                "no refuter was skipped"
            );
        }
        if case.bayesian() && !case.graph_posterior() && !case.accepted() {
            // The posterior-quantile interval of the Dirichlet row posterior, from the retained
            // plan with the builder dropped.
            let data = table(&truth);
            let context = ExecutionContext::for_tests(44);
            let builder = study_builder(case, &truth).unwrap().refute(case.suite());
            let study = builder.clone().build().unwrap();
            let prepared = study.prepare(&context).unwrap();
            drop(builder);
            drop(study);
            assert!(prepared.plan().logical.record.estimator.is_some());
            let click = prepared.estimate(&data, &context).unwrap();
            assert_eq!(
                click.interval().as_ref().map(|binding| binding.method),
                Some(IntervalMethod::PosteriorQuantile)
            );
            let ate = click.estimate().as_effect().unwrap().ate;
            assert!((ate - truth.expected).abs() < truth.bayes_tolerance);
        }
    }))
}
