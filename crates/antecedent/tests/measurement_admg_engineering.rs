//! Engineering tests of the surface `measurement_admg.rs` covers. `measurement_admg.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::discovery::{GraphPosterior, SamplingSummary};
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, Intervention,
    InterventionalDistributionQuery, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::GraphPosteriorAtomKind;
use antecedent_discovery::adjacency_mask::adjacency_mask_from_admg;
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;
use common::reported::{posterior_pair, scalar_normal_pair};

// ---------------------------------------------------------------- emission

// ---------------------------------------------------------------- DGP

/// This suite's uniform stream. The tag names the stream; the body is the
/// harness's one LCG, so the draws are unchanged.
fn uniform(seed: u64) -> impl FnMut() -> f64 {
    common::measurement::uniform(seed, 0xF0_0D00_0F0D)
}

fn frontdoor_data(n: usize, seed: u64) -> TabularData {
    let (t, m, y) = frontdoor_columns(n, seed);
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// The plug-in front-door `P(Y = 1 | do(T = t))`, by counting the rows:
/// `sum_m P(m | t) sum_t' P(Y = 1 | t', m) P(t')`.
fn counted_frontdoor(cols: &(Vec<f64>, Vec<f64>, Vec<f64>), t_level: f64) -> f64 {
    let (t, m, y) = cols;
    let n = t.len() as f64;
    let count = |tv: Option<f64>, mv: Option<f64>, yv: Option<f64>| -> f64 {
        (0..t.len())
            .filter(|&i| {
                tv.is_none_or(|v| t[i] == v)
                    && mv.is_none_or(|v| m[i] == v)
                    && yv.is_none_or(|v| y[i] == v)
            })
            .count() as f64
    };
    [0.0, 1.0]
        .into_iter()
        .map(|mv| {
            let p_m = count(Some(t_level), Some(mv), None) / count(Some(t_level), None, None);
            let inner: f64 = [0.0, 1.0]
                .into_iter()
                .map(|tp| {
                    count(Some(tp), Some(mv), Some(1.0)) / count(Some(tp), Some(mv), None)
                        * count(Some(tp), None, None)
                        / n
                })
                .sum();
            p_m * inner
        })
        .sum()
}

fn frontdoor_columns(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut u01 = uniform(seed);
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let u = f64::from(u01() < 0.5);
        t[i] = f64::from(u01() < 0.3 + 0.4 * u);
        m[i] = f64::from(u01() < 0.2 + 0.6 * t[i]);
        y[i] = f64::from(u01() < 0.1 + 0.4 * m[i] + 0.3 * u);
    }
    (t, m, y)
}

fn frontdoor_admg() -> Admg {
    let mut g = Admg::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    g.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    g
}

/// One fully identified ADMG graph-posterior atom (weight 1) over the
/// front-door graph: the study reports structure `graph_posterior` and the
/// single atom publishes its own interval.
fn frontdoor_admg_gp() -> GraphPosterior {
    let graph = frontdoor_admg();
    let n = graph.node_count();
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![adjacency_mask_from_admg(&graph).unwrap()],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("admg_graph_posterior_average_effect"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Admg)
}

/// The facade's default Bayesian configuration (Python `Bayesian()`).
fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace())
}

/// How the front-door structure reaches the study.
#[allow(dead_code, reason = "a shape shared with measurement_admg.rs, whose tests use the rest")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Structure {
    Explicit,
    Accepted,
    /// One identified atom, so the study reports structure `graph_posterior`.
    GraphPosterior,
}

/// Build and run the study, returning it beside its result so the scored
/// execution can be bound to a record-keyed tally.
fn run(
    data: &TabularData,
    query: CausalQuery,
    inference: InferenceMode,
    structure: Structure,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let builder = Study::tabular(data.clone());
    let builder = match structure {
        Structure::Explicit => builder.graph(frontdoor_admg()),
        Structure::Accepted => builder.graph(AcceptedGraph::from(frontdoor_admg())),
        Structure::GraphPosterior => builder.graph_posterior(frontdoor_admg_gp()),
    };
    let study = builder.query(query).inference(inference).refute(suite).build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn ate_query() -> CausalQuery {
    CausalQuery::AverageEffect(AverageEffectQuery::with_levels(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        0.0,
        1.0,
    ))
}

fn distribution_query() -> CausalQuery {
    CausalQuery::Distribution(InterventionalDistributionQuery::new(
        VariableId::from_raw(2),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    ))
}

/// Each coordinate publishes the interval its coverage test scores.
#[test]
fn admg_frontdoor_coordinates_publish_the_scored_interval() {
    let data = frontdoor_data(600, 3);
    let cols = frontdoor_columns(600, 3);
    let plug_in_do1 = counted_frontdoor(&cols, 1.0);
    let plug_in_ate = plug_in_do1 - counted_frontdoor(&cols, 0.0);
    // The plug-in is the oracle both checks below compare against, so a wrong adjustment
    // cannot pass them. That the front-door estimate lands on the generating effect is
    // measured over repeated samples by `average_effect_admg_frontdoor_frequentist_nominal_coverage`
    // and `average_effect_admg_frontdoor_bayesian_nominal_coverage` in `measurement_admg.rs`
    // (`antecedent-measurement-group 500 grid`, `501 grid`).
    assert!(plug_in_ate.is_finite(), "{plug_in_ate}");
    let (_, freq) = run(
        &data,
        ate_query(),
        InferenceMode::Frequentist,
        Structure::Explicit,
        RefuteSuite::None,
        3,
    )
    .expect("the Frequentist coordinate runs");
    assert!(
        freq.estimate().as_effect().unwrap().se_analytic().is_nan(),
        "functional.effect has no analytic SE"
    );
    assert_eq!(
        freq.estimate().as_effect().unwrap().uncertainty.bootstrap.replicates_ok,
        Some(199),
        "Study default bootstrap"
    );
    assert!(scalar_normal_pair(&freq)[0].is_some());
    let ate = freq.estimate().as_effect().unwrap().ate;
    assert!((ate - plug_in_ate).abs() < 1e-12, "functional ate {ate} vs counted {plug_in_ate}");
    let (_, dist) =
        run(&data, distribution_query(), bayes(), Structure::Explicit, RefuteSuite::None, 3)
            .expect("the Bayesian distribution coordinate runs");
    let posterior = dist.posterior.as_ref().unwrap();
    let col = posterior.effect_column().unwrap();
    let atoms = &dist.distribution().unwrap().atoms;
    let one = atoms.iter().position(|a| a.outcomes[0].1.as_f64() == Some(1.0)).unwrap();
    assert_eq!(
        posterior.draws.column(col).unwrap(),
        posterior.draws.column(col + 1 + one).unwrap(),
        "the effect column is the P(Y = 1) atom"
    );
    // The reported atom mass is the Dirichlet posterior mean of the front-door mass, which is
    // centred on the counted plug-in (the row-law prior shifts it by O(1/n)).
    assert!(
        (atoms[one].probability - plug_in_do1).abs() < 0.02,
        "atom {} vs counted {plug_in_do1}",
        atoms[one].probability
    );
    assert!(posterior_pair(&dist, col)[0].is_some());
}
