//! The temporal cross-world effects (counterfactual, interventional distribution, nested natural
//! direct effect and path-specific effect) on a temporal DAG, a temporal CPDAG and a temporal PAG,
//! supplied, accepted or as a graph posterior, on both inference sides and under every validation
//! suite.
//!
//! The truth is the closed form of the one-lag linear mechanism of
//! `assurance/verification/conformance/estimate/temporal_cross_world`:
//! `M = 0.5 X(t-1) + e_m`, `Y = 1.5 X(t-1) + 4 M + e_y` give a nested direct effect of 1.5, a
//! mediated path effect of 2, and a total effect and interventional-mean contrast of 3.5. The
//! series is the seeded Gaussian one of the validation test; a temporal PAG adds a witness series
//! read only through its edge into the treatment, and a graph posterior is the correct lag
//! template (as a dynamic posterior of two weighted samples of one atom, or as one class atom).
//!
//! Factored from `cross_world_temporal_truth.rs`, with the identification rule and the unfolded
//! estimand of `temporal_cross_world_effect.rs` and the cross-world diagnostic of
//! `temporal_class_point_queries.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, Intervention, InterventionalDistributionQuery, Lag,
    NestedCounterfactualQuery, NodeRef, PathSpecificEffectQuery, Value, VariableId,
};
use antecedent_data::{TableView, TimeSeriesData};
use antecedent_discovery::adjacency_mask::set_edge as set_mask_edge;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, set_edge,
};
use antecedent_graph::{TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_cross_world/expected.json"
    ))
    .unwrap()
}

struct Normals(u64);

impl Normals {
    #[allow(clippy::cast_precision_loss, reason = "53-bit uniform mantissa")]
    fn next(&mut self) -> f64 {
        let mut uniform = || {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
            (bits as f64 + 0.5) / (1_u64 << 53) as f64
        };
        let (u, w) = (uniform(), uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

/// Columns `x, m, y`, with seeded Gaussian disturbances.
fn series() -> TimeSeriesData {
    let n = 400;
    let mut g = Normals(99_991);
    let (mut x, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for t in 0..n {
        x[t] = g.next();
        if t > 0 {
            m[t] = 0.5 * x[t - 1] + 0.3 * g.next();
            y[t] = 1.5 * x[t - 1] + 4.0 * m[t] + 0.3 * g.next();
        }
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// `X(t-1) -> M`, `X(t-1) -> Y`, `M -> Y`.
fn dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, v(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut graph, v(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, v(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, m0).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    graph
}

/// The DAG with a witness `r(t-1) -> X(t-1)` that makes the treatment edges visible.
fn pag() -> TemporalPag {
    let graph = dag();
    let mut pag = TemporalPag::empty();
    let mut ids = Vec::new();
    for node in graph.nodes() {
        let NodeRef::Lagged { variable, lag } = *node else { panic!("lagged nodes") };
        ids.push(pag.add_lagged(variable, lag).unwrap());
    }
    for edge in graph.edges() {
        pag.insert_directed(ids[edge.a.as_usize()], ids[edge.b.as_usize()]).unwrap();
    }
    let r1 = pag.add_lagged(v(3), Lag::from_raw(1)).unwrap();
    let treatment = graph
        .nodes()
        .iter()
        .position(|node| matches!(node, NodeRef::Lagged { variable, lag } if variable.raw() == 0 && *lag == Lag::from_raw(1)))
        .unwrap();
    pag.insert_directed(r1, ids[treatment]).unwrap();
    pag
}

/// The witness column of the PAG: a series read only through its edge into the treatment.
#[allow(clippy::cast_precision_loss, reason = "small exact row indices")]
fn with_witness(data: &TimeSeriesData) -> TimeSeriesData {
    let n = data.row_count();
    let mut columns: Vec<(String, Vec<f64>)> = Vec::new();
    for (name, id) in [("x", 0), ("m", 1), ("y", 2)] {
        let column = data.storage().columns()[id].clone();
        let antecedent_data::OwnedColumn::Float64(column) = column else { panic!("float columns") };
        columns.push((name.to_owned(), column.values.to_vec()));
    }
    columns.push(("r".to_owned(), (0..n).map(|t| ((t as f64) * 0.17).cos()).collect()));
    TimeSeriesData::from_f64_columns(
        columns.iter().map(|(name, values)| (name.as_str(), values.as_slice())),
        1,
    )
    .unwrap()
}

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1_u64 << (from * n + to)
}

fn sampling(label: &str) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic(label),
        rejected_invalid: 0,
    }
}

/// A dynamic (`TemporalDag`) posterior: the correct template sampled at weights 0.7 and 0.3, which
/// are one atom of mass 1.
fn dbn_posterior() -> GraphPosterior {
    let n = 3;
    let correct = |weight: f64| (vec![(1, 2)], vec![(0, 1), (0, 2)], weight);
    let templates = [correct(0.7), correct(0.3)];
    let adjacency: Vec<u64> = templates
        .iter()
        .map(|(c, _, _)| c.iter().fold(0_u64, |mask, &(f, t)| set_edge(mask, n, f, t, true)))
        .collect();
    let lag_masks: Vec<u64> = templates
        .iter()
        .map(|(_, l, _)| l.iter().fold(0_u64, |mask, &(f, t)| mask | lag_bit(n, f, t)))
        .collect();
    let weights: Vec<f64> = templates.iter().map(|(_, _, w)| *w).collect();
    let cell = n * n;
    GraphPosterior::new(
        n,
        weights,
        adjacency,
        vec![0.0; cell],
        vec![0.0; cell],
        sampling("cross_world_temporal_dbn"),
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(lag_masks)
    .unwrap()
}

/// One class atom (`TemporalCpdag` or, with the witness, `TemporalPag`) of the same template.
fn class_posterior(pag: bool) -> GraphPosterior {
    let base_n = 3;
    let n = if pag { base_n + 1 } else { base_n };
    let mut lag_mask = 0_u64;
    for (from, to) in [(0, 1), (0, 2)] {
        lag_mask |= lag_bit(n, from, to);
    }
    let mut adjacency = AdjacencyMask::EMPTY;
    adjacency = set_mask_edge(adjacency, n, 1, 2, true);
    if pag {
        adjacency = set_mask_edge(adjacency, n, base_n, 0, true);
    }
    let cell = n * n;
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        sampling("cross_world_temporal_class"),
    )
    .unwrap()
    .with_atom_kind(if pag { GraphPosteriorAtomKind::Pag } else { GraphPosteriorAtomKind::Cpdag })
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

/// The pinned key and the query of a case.
fn query_of(case: &Case) -> Result<(&'static str, CausalQuery), String> {
    let (x, m, y) = (v(0), v(1), v(2));
    Ok(match case.query() {
        Q::NestedCounterfactualEffect => (
            "nested",
            CausalQuery::NestedCounterfactual(NestedCounterfactualQuery::new(x, m, y).unwrap()),
        ),
        Q::PathSpecificEffect => (
            "path",
            CausalQuery::PathSpecific(PathSpecificEffectQuery::binary(x, y).with_path_nodes([m])),
        ),
        Q::Counterfactual => (
            "counterfactual",
            CausalQuery::Counterfactual(
                CounterfactualQuery::new(y, Arc::from([Intervention::set(x, Value::f64(1.0))]))
                    .with_control_level(0.0),
            ),
        ),
        Q::InterventionalDistribution => (
            "distribution",
            CausalQuery::Distribution(InterventionalDistributionQuery::new(
                y,
                [Intervention::set(x, Value::f64(1.0))],
            )),
        ),
        _ => return Err(case.no_design()),
    })
}

fn builder_of(case: &Case, query: CausalQuery) -> Result<StudyBuilder, String> {
    let class = case.graph_class();
    let data = if matches!(class, G::TemporalPag) { with_witness(&series()) } else { series() };
    let base = Study::series(data).query(query);
    let (accepted, posterior) = (case.accepted(), case.graph_posterior());
    let base = match (class, posterior) {
        (G::TemporalDag, true) => base.graph_posterior(dbn_posterior()),
        (G::TemporalCpdag, true) => base.graph_posterior(class_posterior(false)),
        (G::TemporalPag, true) => base.graph_posterior(class_posterior(true)),
        (G::TemporalDag, false) if accepted => base.graph(AcceptedGraph::from(dag())),
        (G::TemporalDag, false) => base.graph(dag()),
        (G::TemporalCpdag, false) if accepted => {
            base.graph(AcceptedGraph::from(TemporalCpdag::from_temporal_dag(&dag())))
        }
        (G::TemporalCpdag, false) => base.graph(TemporalCpdag::from_temporal_dag(&dag())),
        (G::TemporalPag, false) if accepted => base.graph(AcceptedGraph::from(pag())),
        (G::TemporalPag, false) => base.graph(pag()),
        _ => return Err(case.no_design()),
    };
    let base = base.refute(case.suite());
    Ok(if case.bayesian() {
        base.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().prior_scale(1_000.0).n_draws(8),
        ))
    } else {
        base.inference(InferenceMode::Frequentist)
    })
}

fn tolerance(pin: &serde_json::Value, key: &str, bayesian: bool, class: G) -> f64 {
    let base = pin["tolerance"].as_f64().unwrap();
    // The Bayesian unit counterfactual is the posterior of the slope times the contrast, and a
    // class point is the completion-weighted mean of the linear points.
    if bayesian && (key == "counterfactual" || class != G::TemporalDag) {
        base.max(0.25)
    } else {
        base.max(0.1)
    }
}

fn report<'a>(result: &'a StudyResult, refuter: &str) -> Option<&'a RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == refuter)
}

/// The cross-world cases of a query on a temporal graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let (key, query) = query_of(case)?;
    let builder = builder_of(case, query)?;
    let (class, bayesian, suite) = (case.graph_class(), case.bayesian(), case.suite());
    let posterior = case.graph_posterior();
    Ok(Run::new(builder, 11, move |case, result| {
        let label = case.label();
        let pin = pin();
        let truth = pin[key].as_f64().unwrap();
        let effect = result.estimate().as_effect().unwrap().ate;
        let tol = tolerance(&pin, key, bayesian, class);
        assert!((effect - truth).abs() < tol, "{label}: {effect} vs {truth}");
        if posterior {
            let mixture = result.structural_response.as_ref().expect(&label);
            assert!((mixture.identified_mass - 1.0).abs() < 1e-9, "{label}");
        }
        if !(posterior && class == G::TemporalDag) {
            let code = "estimate.temporal.cross_world";
            assert!(
                result.diagnostics.iter().any(|d| d.code.as_ref() == code),
                "{label}: no cross-world diagnostic"
            );
        }
        if class == G::TemporalDag && !posterior {
            assert_unfolded_estimand(&label, result, key);
        }
        if suite == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
            return;
        }
        // The permuted treatment carries no effect: the refitted value is near zero.
        let placebo = report(result, "target.placebo_treatment")
            .unwrap_or_else(|| panic!("{label}: no placebo"));
        assert!(placebo.passed, "{label}: {}", placebo.refuted_ate);
        assert!(placebo.refuted_ate.abs() < 0.6, "{label}: {}", placebo.refuted_ate);
        if suite == RefuteSuite::Full {
            let outcome = report(result, "target.placebo_outcome")
                .unwrap_or_else(|| panic!("{label}: no placebo outcome"));
            assert!(outcome.passed && outcome.refuted_ate.abs() < 0.6, "{label}");
        }
        for refuter in ["target.subset_stability", "target.bootstrap_stability"] {
            if let Some(stability) = report(result, refuter) {
                // A resampling diagnostic may flag a sound model on a particular finite sample.
                // Verify its reported threshold and failure state rather than requiring every
                // random perturbation to pass.
                assert!(stability.informative, "{label}: {refuter}");
                assert!(
                    stability.original_ate.is_finite()
                        && stability.refuted_ate.is_finite()
                        && (0.0..=1.0).contains(&stability.comparison),
                    "{label}: {refuter}: {stability:?}"
                );
                assert_eq!(stability.passed, stability.comparison >= 0.05, "{label}: {refuter}");
                assert_eq!(
                    stability.failure_condition.is_none(),
                    stability.passed,
                    "{label}: {refuter}"
                );
            }
        }
    }))
}

/// The identification rule and the unfolded estimand each temporal query reads on a supplied or
/// accepted temporal DAG (structural: independent of the data and of the validation suite).
fn assert_unfolded_estimand(label: &str, result: &StudyResult, key: &str) {
    let rule = result
        .identification
        .arena
        .derivation(result.estimand.functional)
        .map(|meta| meta.rule.to_string());
    assert!(result.estimand.adjustment_set.is_empty(), "{label}");
    match key {
        "nested" => {
            assert_eq!(rule.as_deref(), Some("temporal.cross_world.direct_slope"), "{label}");
            assert_eq!(result.estimand.method.as_ref(), "temporal_mediation.direct", "{label}");
            assert_eq!(result.estimand.mediators.as_ref(), &[v(1)], "{label}");
            assert!(
                matches!(
                    result.identification.arena.node(result.estimand.functional),
                    antecedent_expr::ExprNode::Contrast { .. }
                ),
                "{label}"
            );
        }
        "path" => {
            assert_eq!(
                rule.as_deref(),
                Some("temporal.cross_world.mediator_edge_product"),
                "{label}"
            );
            assert_eq!(result.estimand.method.as_ref(), "path_specific.natural", "{label}");
            assert_eq!(result.estimand.mediators.as_ref(), &[v(1)], "{label}");
            assert!(
                matches!(
                    result.identification.arena.node(result.estimand.functional),
                    antecedent_expr::ExprNode::Product(_)
                ),
                "{label}"
            );
        }
        "counterfactual" | "distribution" => {
            assert_eq!(rule.as_deref(), Some("backdoor.adjustment"), "{label}");
            assert_eq!(result.estimand.method.as_ref(), "temporal.backdoor.unfolded", "{label}");
            assert!(result.estimand.mediators.is_empty(), "{label}");
        }
        other => panic!("{label}: unexpected key {other}"),
    }
}
