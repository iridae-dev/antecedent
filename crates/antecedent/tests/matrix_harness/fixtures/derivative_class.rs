//! The derivative queries on a supplied or accepted latent-confounded ADMG, CPDAG and PAG, and
//! over a graph posterior of their atoms (and of temporal ADMG atoms read on the contemporaneous
//! projection).
//!
//! The data are the confounded linear law of
//! `assurance/verification/conformance/response/class_derivative_states`: the observed confounder
//! `z` of the treatment `a` and the outcomes makes the structural derivative the coefficient of
//! `a` in the regression on `(1, a, z)`, which the fixture's reference solves in exact rational
//! arithmetic, so the published value is compared with the fixture and never with the confounded
//! slope. The refuter states (support, the finite difference of the identified levels,
//! whole-procedure resampling stability, Bayesian predictive checks and prior sensitivity) are the
//! ones of `class_derivative_known_truth.rs` and `class_graph_posterior_derivative_known_truth.rs`.
//!
//! The semi-elasticity is read on the log-treatment scale.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds small fixtures and one scenario is kept in one body"
)]

use std::sync::Arc;

use antecedent::support::SupportGraphClass as G;
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, ResponseFunctional as F, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, adjacency_mask_from_admg, set_edge,
};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Admg, Cpdag, DenseNodeId, Pag};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

use super::derivative_common::{
    Key, assert_predictive_checks, assert_support_and_difference, number, published, report,
    require_static,
};
use crate::matrix_harness::{Case, Run};

const N: usize = 800;

fn pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/class_derivative_states/expected.json"
    ))
    .expect("class_derivative_states fixture parses")
}

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

/// Columns `a, z, y, r, v, w` (indices 0..=5).
///
/// `r` is an exogenous cause of `a`; `w` is exogenous to `z`; a latent `l` moves both `w` and
/// `y`. `z = cos(.41 i) + .5 w`, `a = 2 + .6 z + .5 r + sin(.71 i) + .2 cos(.13 i)`,
/// `y = 5 + 2 a + 3 z + .7 l + e`, `v = 1 + .25 a - 1.5 z + e`.
fn table() -> TabularData {
    // The fixture's noise: twelve uniforms of one 64-bit LCG stream minus six, drawn for `y`
    // then `v` on each row.
    let mut state = 20_240_607_u64;
    let mut gauss = || {
        let mut sum = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            sum += (state >> 11) as f64 / 9_007_199_254_740_992.0;
        }
        sum - 6.0
    };
    let (mut a, mut z, mut y, mut r, mut v, mut w) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..N {
        let t = i as f64;
        let latent = (t * 0.77 + 2.0).cos();
        let wi = (t * 1.7 + 0.3).sin() + 0.8 * latent;
        let ri = (t * 0.29 + 1.0).sin();
        let zi = (t * 0.41).cos() + 0.5 * wi;
        let ai = 2.0 + 0.6 * zi + 0.5 * ri + (t * 0.71).sin() + 0.2 * (t * 0.13).cos();
        let yi = 5.0 + 2.0 * ai + 3.0 * zi + 0.7 * latent + 0.5 * gauss();
        let vi = 1.0 + 0.25 * ai - 1.5 * zi + 0.5 * gauss();
        a.push(ai);
        z.push(zi);
        y.push(yi);
        r.push(ri);
        v.push(vi);
        w.push(wi);
    }
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("z", z.as_slice()),
        ("y", y.as_slice()),
        ("r", r.as_slice()),
        ("v", v.as_slice()),
        ("w", w.as_slice()),
    ])
    .unwrap()
}

/// Edges of the class `r -> a <- z`, `a -> y`, `z -> y`, `a -> v`, `z -> v` over the columns
/// `a, z, y, r, v, w` (a v-structure, so every edge is compelled and the class has one
/// completion).
const CLASS_EDGES: [(u32, u32); 6] = [(3, 0), (1, 0), (0, 2), (1, 2), (0, 4), (1, 4)];

fn cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(6);
    for (from, to) in CLASS_EDGES {
        g.insert_directed(d(from), d(to)).unwrap();
    }
    g
}

/// The same edges as a PAG with no circles: `a -> y` is visible because `r` points into `a`
/// and is not adjacent to `y`.
fn pag() -> Pag {
    let mut g = Pag::with_variables(6);
    for (from, to) in CLASS_EDGES {
        g.insert_directed(d(from), d(to)).unwrap();
    }
    g
}

/// The same edges plus `w -> z` and a latent common cause of `w` and `y` (`w <-> y`). The
/// observed confounder `z` still separates `a` from that latent cause.
fn admg() -> Admg {
    let mut g = Admg::with_variables(6);
    for (from, to) in CLASS_EDGES.into_iter().chain([(5, 1)]) {
        g.insert_directed(d(from), d(to)).unwrap();
    }
    g.insert_bidirected(d(5), d(2)).unwrap();
    g
}

fn point(scale: DerivativeScale, at: f64) -> F {
    F::PointDerivative { outcome: v(2), treatment: v(0), at, order: 1, scale }
}

fn ids(xs: &[u32]) -> Arc<[VariableId]> {
    xs.iter().map(|&x| v(x)).collect()
}

fn functional(key: Key, at: f64) -> F {
    match key {
        Key::Point => point(DerivativeScale::Identity, at),
        Key::Elasticity => point(DerivativeScale::LogLog, at),
        Key::SemiTreatment => point(DerivativeScale::LogTreatment, at),
        Key::Average => F::AverageDerivative {
            outcome: v(2),
            treatment: v(0),
            weighting: DerivativeWeighting::Observed,
        },
        Key::Jacobian => F::Jacobian {
            outcomes: ids(&[2, 4]),
            treatments: ids(&[0]),
            at: Arc::from([at]),
            scale: DerivativeScale::Identity,
        },
        Key::Directional => F::DirectionalDerivative {
            outcomes: ids(&[2, 4]),
            treatments: ids(&[0]),
            at: Arc::from([at]),
            direction: Arc::from([1.0]),
        },
    }
}

/// The reference values the fixture implies, and whether the unit-step difference of the
/// identified levels applies (an identity-scale or observed-weight first derivative, or a scale
/// of a scalar derivative).
fn truths(pin: &Value, key: Key) -> (Vec<f64>, bool) {
    let slope = number(pin, "slope_y");
    match key {
        Key::Point | Key::Average => (vec![slope], true),
        Key::Elasticity => (vec![number(pin, "elasticity")], true),
        Key::SemiTreatment => (vec![number(pin, "semi_treatment")], true),
        Key::Jacobian | Key::Directional => (vec![slope, number(pin, "slope_v")], false),
    }
}

fn options() -> ContinuousResponseOptions {
    ContinuousResponseOptions { bandwidth: Some(0.35), ..ContinuousResponseOptions::default() }
}

fn bind(builder: StudyBuilder, case: &Case) -> Result<StudyBuilder, String> {
    macro_rules! with {
        ($graph:expr) => {
            if case.accepted() {
                builder.graph(AcceptedGraph::from($graph))
            } else {
                builder.graph($graph)
            }
        };
    }
    Ok(match case.graph_class() {
        G::Cpdag => with!(cpdag()),
        G::Pag => with!(pag()),
        G::Admg => with!(admg()),
        _ => return Err(case.no_design()),
    })
}

fn posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let class_mask = CLASS_EDGES
        .iter()
        .fold(0_u64, |mask, &(from, to)| set_edge(mask, 6, from as usize, to as usize, true));
    let mask = match kind {
        GraphPosteriorAtomKind::Cpdag | GraphPosteriorAtomKind::Pag => class_mask,
        _ => adjacency_mask_from_admg(&admg()).unwrap(),
    };
    GraphPosterior::from_atoms(
        6,
        vec![1.0],
        vec![mask],
        vec![0.0; 36],
        vec![0.0; 36],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("class_graph_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
}

/// The atom kind a posterior of a graph class is drawn over.
fn atom_kind(class: G) -> Option<GraphPosteriorAtomKind> {
    Some(match class {
        G::Admg => GraphPosteriorAtomKind::Admg,
        G::Cpdag => GraphPosteriorAtomKind::Cpdag,
        G::Pag => GraphPosteriorAtomKind::Pag,
        G::TemporalAdmg => GraphPosteriorAtomKind::TemporalAdmg,
        _ => return None,
    })
}

/// The cases of a fixed structure and of a graph posterior: the posterior reads the one-atom
/// class of the same edges, with the 0.15 floor the posterior test keeps for every functional.
fn run(case: &Case, key: Key, builder: StudyBuilder, seed: u64, draws: usize) -> Run {
    let pin = pin();
    let at = number(&pin, "at");
    let (truths, has_difference) = truths(&pin, key);
    let builder = builder
        .query(CausalQuery::Response(ResponseQuery::new(functional(key, at))))
        .response_options(options())
        .bootstrap_replicates(12)
        .inference(if case.bayesian() {
            InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(draws))
        } else {
            InferenceMode::Frequentist
        });
    let band = number(&pin, "value_relative_tolerance");
    let difference_band = number(&pin, "finite_difference_relative_tolerance");
    let confounded = number(&pin, "naive_y");
    Run::new(builder, seed, move |case, result| {
        let label = case.label();
        let suite = case.suite();
        let posterior = case.graph_posterior();
        let values = published(result, &label);
        assert_eq!(values.len(), truths.len(), "{label}");
        // The fixture's 10% relative band. On a fixed structure the 0.1 absolute floor is kept
        // only for the vector functionals, whose second outcome `v` has a small slope (0.29)
        // with the same noise as `y`; on the ratio scales (elasticity 0.44, semi-elasticities) a
        // 0.1 floor would admit errors of 25-45%. Over a posterior the floor is 0.15 throughout.
        let floor = if posterior {
            0.15
        } else if matches!(key, Key::Jacobian | Key::Directional) {
            0.1
        } else {
            0.0
        };
        for (value, truth) in values.iter().zip(&truths) {
            assert!(
                (value - truth).abs() <= (band * truth.abs()).max(floor),
                "{label}: published {value} vs fixture {truth}"
            );
        }
        // The confounded slope is not what a route publishes.
        if matches!(key, Key::Point | Key::Average) {
            assert!((values[0] - confounded).abs() > 0.3, "{label}");
        }
        if posterior {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(case.estimator.as_str()),
                "{label}"
            );
        }
        if suite == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
            return;
        }
        assert_support_and_difference(result, &label, has_difference, truths[0], difference_band);
        let stability = report(result, "derivative.bootstrap_stability");
        assert_eq!(stability.is_some(), suite == RefuteSuite::Full, "{label}");
        if let Some(stability) = stability {
            assert!(stability.passed && stability.replicates >= 2, "{label}");
        }
        if case.bayesian() {
            assert_predictive_checks(result, &label, suite, true, true);
        }
    })
}

/// The graph-posterior cases of a static class and of the temporal ADMG read as a static table.
///
/// # Errors
///
/// The class has no atom kind here, or the case's estimator is not the functional's.
pub fn prepare_posterior(case: &Case) -> Result<Run, String> {
    let key = Key::of(case.query()).ok_or_else(|| case.no_design())?;
    require_static(case, key)?;
    let kind = atom_kind(case.graph_class()).ok_or_else(|| case.no_design())?;
    let builder = Study::tabular(table()).graph_posterior(posterior(kind));
    Ok(run(case, key, builder, 824, 99))
}

/// The derivative cases of the ADMG, CPDAG and PAG classes.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.graph_posterior() {
        return prepare_posterior(case);
    }
    let key = Key::of(case.query()).ok_or_else(|| case.no_design())?;
    require_static(case, key)?;
    let builder = bind(Study::tabular(table()), case)?;
    Ok(run(case, key, builder, 814, 24))
}
