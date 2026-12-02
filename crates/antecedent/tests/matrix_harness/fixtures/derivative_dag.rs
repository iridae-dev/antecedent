//! The derivative queries on a DAG, explicit, accepted and as a posterior of DAG atoms.
//!
//! Three designs share the structural law `y = 5 + 2 a - 0.5 b`, `v = 1 + 0.25 a + 1.5 b`, whose
//! closed-form derivatives, elasticity (at `a = 2`, `b = 0`), semi-elasticities, Jacobian and
//! directional derivative are the pins of the conformance fixtures:
//!
//! * validation none, fixed structure: the noise-free law of
//!   `assurance/verification/conformance/response/staged_derivatives` (800 rows frequentist, as
//!   `staged_derivatives.rs`; 400 rows Bayesian with the credible interval required to bracket the
//!   truth, as `bayesian_functional_routes.rs::derivative_bayesian_pins`);
//! * validation cheap and full, fixed structure: the noisy law of
//!   `assurance/verification/conformance/response/derivative_refuter_states` and the refuter
//!   states of `derivative_refuter_known_truth.rs` (support, the finite difference of the
//!   identified levels, whole-procedure resampling stability, predictive checks);
//! * a graph posterior: the law of
//!   `assurance/verification/conformance/response/graph_posterior_derivative_states` over two DAG
//!   atoms that both identify the slope, with the per-atom refuter mixture of
//!   `graph_posterior_derivative_known_truth.rs`.
//!
//! The semi-elasticity is read on the log-treatment scale.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, ResponseFunctional as F, ResponseQuery,
    ResponseUncertainty, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{GraphPosterior, SamplingSummary, set_edge};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

use super::derivative_common::{
    Key, assert_predictive_checks, assert_support_and_difference, number, numbers, published,
    report, require_static,
};
use crate::matrix_harness::{Case, Run};

const ROWS: u32 = 800;
const PLAIN_EDGES: [(usize, usize); 4] = [(0, 2), (0, 3), (1, 2), (1, 3)];
const CONFOUNDED_EDGES: [(usize, usize); 5] = [(0, 2), (0, 3), (1, 2), (1, 3), (1, 0)];

fn staged_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/staged_derivatives/expected.json"
    ))
    .expect("staged_derivatives fixture parses")
}

fn refuter_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/derivative_refuter_states/expected.json"
    ))
    .expect("derivative_refuter_states fixture parses")
}

fn posterior_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/graph_posterior_derivative_states/expected.json"
    ))
    .expect("graph_posterior_derivative_states fixture parses")
}

/// The noise-free linear law: `y = 5 + 2 a - 0.5 b`, `v = 1 + 0.25 a + 1.5 b`.
fn staged_table(rows: u32) -> TabularData {
    let a: Vec<f64> = (0..rows)
        .map(|i| 2.0 + (f64::from(i) * 0.71).sin() + 0.2 * (f64::from(i) * 0.13).cos())
        .collect();
    let b: Vec<f64> = (0..rows).map(|i| (f64::from(i) * 1.13).cos()).collect();
    let y: Vec<f64> = a.iter().zip(&b).map(|(a, b)| 5.0 + 2.0 * a - 0.5 * b).collect();
    let v: Vec<f64> = a.iter().zip(&b).map(|(a, b)| 1.0 + 0.25 * a + 1.5 * b).collect();
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
        ("v", v.as_slice()),
    ])
    .unwrap()
}

/// The fixture's linear-Gaussian law: the Irwin-Hall stream is drawn for `B` over every row, then
/// `Y`, then `V` (the order the fixture's reference regenerates).
fn refuter_table() -> TabularData {
    let mut state = 20_240_607_u64;
    let mut gauss = || {
        let mut sum = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss, reason = "a 53-bit uniform is exact in f64")]
            let uniform = (state >> 11) as f64 / 9_007_199_254_740_992.0;
            sum += uniform;
        }
        sum - 6.0
    };
    let a: Vec<f64> = (0..ROWS)
        .map(|i| 2.0 + (f64::from(i) * 0.71).sin() + 0.2 * (f64::from(i) * 0.13).cos())
        .collect();
    let b: Vec<f64> =
        (0..ROWS).map(|i| 0.7 * (f64::from(i) * 1.13).cos() + 0.4 * gauss()).collect();
    let y: Vec<f64> =
        a.iter().zip(&b).map(|(a, b)| 5.0 + 2.0 * a - 0.5 * b + 0.3 * gauss()).collect();
    let v: Vec<f64> =
        a.iter().zip(&b).map(|(a, b)| 1.0 + 0.25 * a + 1.5 * b + 0.9 * gauss()).collect();
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
        ("v", v.as_slice()),
    ])
    .unwrap()
}

/// The posterior design's law: `b` is Gaussian noise, `y = 5 + 2 a - 0.2 b`,
/// `v = 1 + 0.25 a + 0.3 b`.
fn posterior_table() -> TabularData {
    let mut state = 20_240_607_u64;
    let mut gauss = || {
        let mut sum = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss, reason = "a 53-bit uniform is exact in f64")]
            let uniform = (state >> 11) as f64 / 9_007_199_254_740_992.0;
            sum += uniform;
        }
        sum - 6.0
    };
    let a: Vec<f64> = (0..ROWS)
        .map(|i| 2.0 + (f64::from(i) * 0.71).sin() + 0.2 * (f64::from(i) * 0.13).cos())
        .collect();
    let b: Vec<f64> = (0..ROWS).map(|_| 0.7 * gauss()).collect();
    let y: Vec<f64> =
        a.iter().zip(&b).map(|(a, b)| 5.0 + 2.0 * a - 0.2 * b + 0.3 * gauss()).collect();
    let w: Vec<f64> =
        a.iter().zip(&b).map(|(a, b)| 1.0 + 0.25 * a + 0.3 * b + 0.3 * gauss()).collect();
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
        ("v", w.as_slice()),
    ])
    .unwrap()
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ids(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(VariableId::from_raw).collect()
}

fn dag() -> Dag {
    let mut graph = Dag::with_variables(4);
    for (source, target) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    graph
}

fn point(scale: DerivativeScale, at: f64) -> F {
    F::PointDerivative { outcome: v(2), treatment: v(0), at, order: 1, scale }
}

/// The functional of a fixed structure: the Jacobian and the directional derivative over both
/// treatments and both outcomes, evaluated at `(2, 0)`.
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
            outcomes: ids(&[2, 3]),
            treatments: ids(&[0, 1]),
            at: Arc::from([2.0, 0.0]),
            scale: DerivativeScale::Identity,
        },
        Key::Directional => F::DirectionalDerivative {
            outcomes: ids(&[2, 3]),
            treatments: ids(&[0, 1]),
            at: Arc::from([2.0, 0.0]),
            direction: Arc::from([1.0, 2.0]),
        },
    }
}

/// The functional over a posterior of atoms: one treatment, two outcomes.
fn posterior_functional(key: Key, at: f64) -> F {
    match key {
        Key::Jacobian => F::Jacobian {
            outcomes: ids(&[2, 3]),
            treatments: ids(&[0]),
            at: Arc::from([at]),
            scale: DerivativeScale::Identity,
        },
        Key::Directional => F::DirectionalDerivative {
            outcomes: ids(&[2, 3]),
            treatments: ids(&[0]),
            at: Arc::from([at]),
            direction: Arc::from([1.0]),
        },
        other => functional(other, at),
    }
}

fn options() -> ContinuousResponseOptions {
    ContinuousResponseOptions { bandwidth: Some(0.35), ..Default::default() }
}

fn posterior(atoms: &[&[(usize, usize)]], weights: &[f64]) -> GraphPosterior {
    let masks: Vec<u64> = atoms
        .iter()
        .map(|edges| {
            edges.iter().fold(0_u64, |mask, &(from, to)| set_edge(mask, 4, from, to, true))
        })
        .collect();
    GraphPosterior::new(
        4,
        weights.to_vec(),
        masks,
        vec![0.0; 16],
        vec![0.0; 16],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("graph_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn bind(builder: StudyBuilder, case: &Case) -> StudyBuilder {
    if case.accepted() { builder.graph(AcceptedGraph::from(dag())) } else { builder.graph(dag()) }
}

fn inference(case: &Case, config: BayesianConfig) -> InferenceMode {
    if case.bayesian() { InferenceMode::Bayesian(config) } else { InferenceMode::Frequentist }
}

/// The noise-free law on a fixed structure, no refuters: every published component within the
/// measured band of the closed form, and a Bayesian credible interval that brackets it.
fn staged(case: &Case, key: Key) -> Run {
    let bayesian = case.bayesian();
    let pin = staged_pin();
    let rows = if bayesian { 400 } else { ROWS };
    let builder = bind(Study::tabular(staged_table(rows)), case)
        .query(CausalQuery::Response(ResponseQuery::new(functional(key, number(&pin, "at")))))
        .response_options(options())
        .bootstrap_replicates(0)
        .inference(inference(case, BayesianConfig::laplace().n_draws(64)));
    let truths = numbers(&pin, key.pin());
    let tolerance = number(&pin, "tolerance");
    let seed = if bayesian { 18 } else { 13 };
    Run::new(builder, seed, move |case, result| {
        let label = case.label();
        let got = published(result, &label);
        assert_eq!(got.len(), truths.len(), "{label}: every pinned component is published");
        // Measured deviations on this noise-free law: Jacobian and directional values within
        // 1e-10 (1e-8 Bayesian), point-type scales within 0.003, the observed-weight average
        // within 0.04 (0.05 Bayesian); the fixture band (0.15) is wider than any of them.
        let key_tolerance = match (key, bayesian) {
            (Key::Jacobian | Key::Directional, false) => 1e-8,
            (Key::Jacobian | Key::Directional, true) => 1e-6,
            (Key::Average, false) => 0.08,
            (Key::Average, true) => 0.1,
            _ => 0.02,
        };
        for (got, want) in got.iter().zip(&truths) {
            assert!((got - want).abs() < tolerance.min(key_tolerance), "{label}: {got} != {want}");
        }
        assert!(result.refutations.is_empty(), "{label}");
        if bayesian {
            let (lower, upper): (Vec<f64>, Vec<f64>) =
                match &result.response().expect("response payload").uncertainty {
                    ResponseUncertainty::Scalar { lower, upper, .. } => {
                        (vec![*lower], vec![*upper])
                    }
                    ResponseUncertainty::PointwiseBand { lower, upper, .. } => {
                        (lower.to_vec(), upper.to_vec())
                    }
                    other => panic!("{label}: Bayesian derivative needs an interval: {other:?}"),
                };
            for (j, truth) in truths.iter().enumerate() {
                // The law is noise-free, so a credible interval may be a numerical sliver:
                // allow one ulp-scale slack around the truth.
                let slack = 1e-9 * truth.abs().max(1.0);
                assert!(
                    lower[j] - slack <= *truth && *truth <= upper[j] + slack,
                    "{label}[{j}]: credible interval [{}, {}] misses truth {truth}",
                    lower[j],
                    upper[j]
                );
            }
        }
    })
}

/// The noisy law on a fixed structure under the cheap or full suite: the published value within
/// the fixture's band of the closed form and every refuter state of the clean design.
fn refuted(case: &Case, key: Key) -> Run {
    let pin = refuter_pin();
    let builder = bind(Study::tabular(refuter_table()), case)
        .query(CausalQuery::Response(ResponseQuery::new(functional(key, number(&pin, "at")))))
        .response_options(options())
        .bootstrap_replicates(0)
        .inference(inference(case, BayesianConfig::laplace().n_draws(48)));
    let truths = numbers(&pin, key.pin());
    let value_band = number(&pin, "value_relative_tolerance");
    let difference_band = number(&pin, "finite_difference_relative_tolerance");
    Run::new(builder, 809, move |case, result| {
        let label = case.label();
        let suite = case.suite();
        let truth = truths[0];
        let published = published(result, &label);
        assert_eq!(published.len(), truths.len(), "{label}");
        for (value, truth) in published.iter().zip(&truths) {
            let band = (value_band * truth.abs()).max(0.1);
            assert!(
                (value - truth).abs() <= band,
                "{label}: published {value} vs closed-form {truth}"
            );
        }
        // The contrast-shaped finite difference has no plug-in for a vector.
        assert_support_and_difference(result, &label, truths.len() == 1, truth, difference_band);
        let stability = report(result, "derivative.bootstrap_stability");
        assert_eq!(stability.is_some(), suite == RefuteSuite::Full, "{label}");
        if let Some(stability) = stability {
            assert!(stability.passed && stability.replicates >= 2, "{label}");
            assert!(
                (stability.refuted_ate - truth).abs() <= (value_band * truth.abs()).max(0.1),
                "{label}"
            );
        }
        if case.bayesian() {
            assert_predictive_checks(result, &label, suite, true, true);
        }
    })
}

/// A posterior of two DAG atoms that identify the slope with weights summing to one: the
/// posterior-weighted mean over the identified atoms equals the structural derivative whatever
/// the weights, and the per-atom refuter reports are mixed by weight.
fn mixture(case: &Case, key: Key) -> Run {
    let pin = posterior_pin();
    let weights = numbers(&pin["atoms"], "fully_identified_weights");
    let at = number(&pin, "at");
    let gp = posterior(&[&PLAIN_EDGES, &CONFOUNDED_EDGES], &weights);
    let builder = Study::tabular(posterior_table())
        .graph_posterior(gp)
        .query(CausalQuery::Response(ResponseQuery::new(posterior_functional(key, at))))
        .response_options(options())
        .bootstrap_replicates(0)
        .inference(inference(case, BayesianConfig::laplace().n_draws(24)));
    let truths = numbers(&pin, key.pin());
    let value_band = number(&pin, "value_relative_tolerance");
    let difference_band = number(&pin, "finite_difference_relative_tolerance");
    let atoms = weights.len();
    Run::new(builder, 818, move |case, result| {
        let label = case.label();
        let suite = case.suite();
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some(case.estimator.as_str()),
            "{label}"
        );
        let mixture = result.structural_response.as_ref().expect("a structural mixture");
        assert!((mixture.identified_mass - 1.0).abs() < 1e-9, "{label}");
        assert!(mixture.unidentified_mass.abs() < 1e-9, "{label}");
        assert_eq!(mixture.atoms.len(), atoms, "{label}");
        let values = published(result, &label);
        assert_eq!(values.len(), truths.len(), "{label}");
        for (value, truth) in values.iter().zip(&truths) {
            assert!(
                (value - truth).abs() <= (value_band * truth.abs()).max(0.15),
                "{label}: mixture {value} vs fixture {truth}"
            );
        }
        if suite == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
            return;
        }
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "refute.graph_posterior.per_atom"),
            "{label}: per-atom refuter mixture"
        );
        let scalar_level = !matches!(key, Key::Jacobian | Key::Directional);
        assert_support_and_difference(result, &label, scalar_level, truths[0], difference_band);
        assert_eq!(
            report(result, "derivative.bootstrap_stability").is_some(),
            suite == RefuteSuite::Full,
            "{label}"
        );
        if case.bayesian() {
            assert_predictive_checks(result, &label, suite, false, false);
        }
    })
}

/// The derivative cases of the DAG class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let key = Key::of(case.query()).ok_or_else(|| case.no_design())?;
    require_static(case, key)?;
    Ok(if case.graph_posterior() {
        mixture(case, key)
    } else if case.suite() == RefuteSuite::None {
        staged(case, key)
    } else {
        refuted(case, key)
    })
}
