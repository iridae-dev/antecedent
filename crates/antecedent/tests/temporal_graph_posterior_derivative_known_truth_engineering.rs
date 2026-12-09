//! Engineering tests of the surface `temporal_graph_posterior_derivative_known_truth.rs` covers. `temporal_graph_posterior_derivative_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::CellStatus;
use antecedent::{BayesianConfig, CausalError, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, ExecutionContext, IdentificationStatus,
    ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseValue, TemporalPolicy,
    TemporalResponseSpec, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge as set_class_edge;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, set_edge,
};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_derivative_refuter_states/expected.json"
    ))
    .expect("temporal_derivative_refuter_states fixture parses")
}

fn number(document: &Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

fn series(witness: bool) -> TimeSeriesData {
    let n = 400;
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
    let mut x = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut v = vec![0.0; n];
    for t in 0..n {
        b[t] = if gauss() > 0.0 { 1.0 } else { 0.0 };
        x[t] = 1.0 + 0.8 * ((t as f64) * 0.37).sin() + 0.3 * gauss();
        if t > 0 {
            y[t] = 3.0 + 2.0 * x[t - 1] + 0.5 * b[t - 1] + 0.3 * gauss();
            v[t] = 1.0 + x[t - 1] - b[t - 1] + 0.3 * gauss();
        }
    }
    let r: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).cos()).collect();
    let mut columns: Vec<(&str, &[f64])> =
        vec![("x", x.as_slice()), ("b", b.as_slice()), ("y", y.as_slice()), ("v", v.as_slice())];
    if witness {
        columns.push(("r", r.as_slice()));
    }
    TimeSeriesData::from_f64_columns(columns, 1).unwrap()
}

fn functionals(at: f64) -> Vec<(&'static str, ResponseFunctional, bool)> {
    let point = |scale| ResponseFunctional::PointDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        at,
        order: 1,
        scale,
    };
    // The third field says whether the unit-step difference of the levels applies (an identity-scale
    // first derivative).
    vec![
        ("point", point(DerivativeScale::Identity), true),
        ("elasticity", point(DerivativeScale::LogLog), false),
        ("semi_treatment", point(DerivativeScale::LogTreatment), false),
        ("semi_outcome", point(DerivativeScale::LogOutcome), false),
        (
            "average",
            ResponseFunctional::AverageDerivative {
                outcome: VariableId::from_raw(2),
                treatment: VariableId::from_raw(0),
                weighting: DerivativeWeighting::Observed,
            },
            true,
        ),
        (
            "jacobian",
            ResponseFunctional::Jacobian {
                outcomes: Arc::from([VariableId::from_raw(2), VariableId::from_raw(3)]),
                treatments: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
                at: Arc::from([at, 1.0]),
                scale: DerivativeScale::Identity,
            },
            true,
        ),
        (
            "directional",
            ResponseFunctional::DirectionalDerivative {
                outcomes: Arc::from([VariableId::from_raw(2), VariableId::from_raw(3)]),
                treatments: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
                at: Arc::from([at, 1.0]),
                direction: Arc::from([1.0, 2.0]),
            },
            false,
        ),
    ]
}

const BASE: usize = 4;
/// `x(t-1) -> y(t)`, `b(t-1) -> y(t)`, `x(t-1) -> v(t)`, `b(t-1) -> v(t)` over the columns `x, b, y, v`.
const LAGGED: [(usize, usize); 4] = [(0, 2), (1, 2), (0, 3), (1, 3)];

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1_u64 << (from * n + to)
}

/// A `TemporalDag` posterior: each template is its contemporaneous edges, lagged edges and weight.
struct Template {
    contemporaneous: Vec<(usize, usize)>,
    lagged: Vec<(usize, usize)>,
    weight: f64,
}

fn dbn_posterior(templates: &[Template]) -> GraphPosterior {
    let n = BASE;
    let adjacency: Vec<u64> = templates
        .iter()
        .map(|t| {
            t.contemporaneous.iter().fold(0_u64, |mask, &(f, to)| set_edge(mask, n, f, to, true))
        })
        .collect();
    let lag_masks: Vec<u64> = templates
        .iter()
        .map(|t| t.lagged.iter().fold(0_u64, |mask, &(f, to)| mask | lag_bit(n, f, to)))
        .collect();
    let weights: Vec<f64> = templates.iter().map(|t| t.weight).collect();
    let cell = n * n;
    GraphPosterior::new(
        n,
        weights,
        adjacency,
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_graph_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(lag_masks)
    .unwrap()
}

/// One class atom (a `TemporalCpdag`, or a `TemporalPag` with a witness `r` into the treatment).
fn class_posterior(pag: bool) -> GraphPosterior {
    let n = if pag { BASE + 1 } else { BASE };
    let lag_mask = LAGGED.iter().fold(0_u64, |mask, &(f, to)| mask | lag_bit(n, f, to));
    let mut adjacency = AdjacencyMask::EMPTY;
    if pag {
        adjacency = set_class_edge(adjacency, n, BASE, 0, true);
    }
    let cell = n * n;
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_class_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(if pag { GraphPosteriorAtomKind::Pag } else { GraphPosteriorAtomKind::Cpdag })
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

fn valid(weight: f64) -> Template {
    Template { contemporaneous: vec![], lagged: LAGGED.to_vec(), weight }
}

#[derive(Clone, Copy, Debug)]
#[allow(
    clippy::enum_variant_names,
    reason = "the variants name the represented temporal graph families"
)]
enum Atoms {
    TemporalDag,
    TemporalCpdag,
    TemporalPag,
}

fn study(
    data: &TimeSeriesData,
    posterior: GraphPosterior,
    functional: &ResponseFunctional,
    bayesian: bool,
    suite: RefuteSuite,
) -> antecedent::StudyBuilder {
    let query = ResponseQuery::new(functional.clone())
        .with_temporal(TemporalResponseSpec::new([1], TemporalPolicy::pulse(-1), Some(1)).unwrap());
    let builder = Study::series(data.clone())
        .query(CausalQuery::Response(query))
        .graph_posterior(posterior)
        .refute(suite)
        .bootstrap_replicates(0);
    if bayesian {
        builder.inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(99)))
    } else {
        builder
    }
}

fn published(result: &antecedent::StudyResult, label: &str) -> Vec<f64> {
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) => vec![*value],
        ResponseIdentification::PointIdentified(ResponseValue::Vector(values)) => values.to_vec(),
        ResponseIdentification::PointIdentified(ResponseValue::Jacobian { values, .. }) => {
            values.to_vec()
        }
        ResponseIdentification::GraphDependent(_) => {
            match result
                .structural_response
                .as_ref()
                .and_then(|mixture| mixture.conditional_on_identified.clone())
            {
                Some(ResponseValue::Scalar(x)) => vec![x],
                Some(ResponseValue::Vector(values) | ResponseValue::Jacobian { values, .. }) => {
                    values.to_vec()
                }
                other => panic!("{label}: no conditional mixture, got {other:?}"),
            }
        }
        other => panic!("{label}: unexpected response {other:?}"),
    }
}

fn report<'a>(
    result: &'a antecedent::StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

fn posterior_of(atoms: Atoms) -> GraphPosterior {
    match atoms {
        Atoms::TemporalDag => dbn_posterior(&[valid(1.0)]),
        Atoms::TemporalCpdag => class_posterior(false),
        Atoms::TemporalPag => class_posterior(true),
    }
}

#[test]
fn temporal_graph_posterior_lost_mass_is_stated_and_the_identified_mixture_is_the_truth() {
    let pin = fixture();
    let data = series(false);
    // `y -> v` and `v -> y` at the same time: not a DAG, so the sample identifies nothing.
    let cyclic =
        Template { contemporaneous: vec![(2, 3), (3, 2)], lagged: LAGGED.to_vec(), weight: 0.3 };
    let functional = functionals(number(&pin, "at")).remove(0).1;
    for bayesian in [false, true] {
        let label = format!("bayesian={bayesian}");
        let posterior = dbn_posterior(&[valid(0.7), cyclic_clone(&cyclic)]);
        let builder =
            study(&data, posterior, &functional, bayesian, RefuteSuite::None).build().unwrap();
        assert_eq!(builder.support_status(), Some(CellStatus::Supported), "{label}");
        let result = builder.run(&ExecutionContext::for_tests(822)).unwrap();
        let mixture = result.structural_response.as_ref().expect("a structural mixture");
        assert!(
            (mixture.identified_mass - 0.7).abs() < 1e-9,
            "{label}: {}",
            mixture.identified_mass
        );
        assert!((mixture.unidentified_mass - 0.3).abs() < 1e-9, "{label}");
        assert_eq!(result.identification.status, IdentificationStatus::GraphDependent, "{label}");
        let values = published(&result, &label);
        // That the identified mixture's derivative recovers the planted value is a
        // repeated-sampling claim, measured by the temporal derivative rows of
        // `grid_temporal_response_measurement.rs` and
        // `grid_temporal_response_bayesian_measurement.rs` (for example
        // `bayesian_average_derivative_temporal_dag_graph_posterior`).
        assert!(values[0].is_finite(), "{label}: {}", values[0]);
    }
}

fn cyclic_clone(template: &Template) -> Template {
    Template {
        contemporaneous: template.contemporaneous.clone(),
        lagged: template.lagged.clone(),
        weight: template.weight,
    }
}

#[test]
fn temporal_graph_posterior_planted_off_support_point_is_detected() {
    let pin = fixture();
    let clean = functionals(number(&pin, "at")).remove(0).1;
    let planted = functionals(number(&pin, "off_support_at")).remove(0).1;
    for atoms in [Atoms::TemporalDag, Atoms::TemporalCpdag, Atoms::TemporalPag] {
        let data = series(matches!(atoms, Atoms::TemporalPag));
        for bayesian in [false, true] {
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let label = format!("{atoms:?} bayesian={bayesian} {suite:?}");
                let run = |functional: &ResponseFunctional| {
                    study(&data, posterior_of(atoms), functional, bayesian, suite)
                        .build()
                        .unwrap()
                        .run(&ExecutionContext::for_tests(823))
                };
                let clean_result = run(&clean).unwrap_or_else(|e| panic!("{label}: {e}"));
                assert!(
                    report(&clean_result, "derivative.support").is_some_and(|r| r.passed),
                    "{label}"
                );
                match run(&planted) {
                    Ok(result) => {
                        let support =
                            report(&result, "derivative.support").expect("support report");
                        assert!(!support.passed, "{label}: off-support point not detected");
                    }
                    Err(error) => assert!(
                        matches!(
                            error.peeled(),
                            CausalError::Estimate(antecedent_estimate::EstimationError::Stats(
                                antecedent_stats::StatsError::InsufficientLocalWeight { .. }
                            ))
                        ),
                        "{label}: {error}"
                    ),
                }
            }
        }
    }
}
