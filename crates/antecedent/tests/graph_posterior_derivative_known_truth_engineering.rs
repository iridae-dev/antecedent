//! Engineering tests of the surface `graph_posterior_derivative_known_truth.rs` covers. `graph_posterior_derivative_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::CellStatus;
use antecedent::{BayesianConfig, CausalError, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, ExecutionContext, IdentificationStatus,
    ResponseFunctional as F, ResponseIdentification, ResponseQuery, ResponseValue, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{GraphPosterior, SamplingSummary, set_edge};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

const ROWS: u32 = 800;
const PLAIN_EDGES: [(usize, usize); 4] = [(0, 2), (0, 3), (1, 2), (1, 3)];
const CONFOUNDED_EDGES: [(usize, usize); 5] = [(0, 2), (0, 3), (1, 2), (1, 3), (1, 0)];
/// `a -> y` and `y -> a`: not a DAG, so the sample is not a member of the posterior's class.
const CYCLIC_EDGES: [(usize, usize); 2] = [(0, 2), (2, 0)];

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/graph_posterior_derivative_states/expected.json"
    ))
    .expect("graph_posterior_derivative_states fixture parses")
}

fn number(document: &Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

fn numbers(document: &Value, key: &str) -> Vec<f64> {
    document[key].as_array().map_or_else(
        || vec![number(document, key)],
        |items| items.iter().map(|item| item.as_f64().unwrap()).collect(),
    )
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// The fixture's linear-Gaussian law: the Irwin-Hall stream is drawn for `B` over every row, then
/// `Y`, then `V`.
fn table() -> TabularData {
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

fn point(scale: DerivativeScale, at: f64) -> F {
    F::PointDerivative { outcome: v(2), treatment: v(0), at, order: 1, scale }
}

fn cases(at: f64) -> Vec<(&'static str, F, bool)> {
    let outcomes: Arc<[VariableId]> = Arc::from([v(2), v(3)]);
    vec![
        ("point", point(DerivativeScale::Identity, at), true),
        ("elasticity", point(DerivativeScale::LogLog, at), true),
        ("semi_treatment", point(DerivativeScale::LogTreatment, at), true),
        ("semi_outcome", point(DerivativeScale::LogOutcome, at), true),
        (
            "average",
            F::AverageDerivative {
                outcome: v(2),
                treatment: v(0),
                weighting: DerivativeWeighting::Observed,
            },
            true,
        ),
        (
            "jacobian",
            F::Jacobian {
                outcomes: outcomes.clone(),
                treatments: Arc::from([v(0)]),
                at: Arc::from([at]),
                scale: DerivativeScale::Identity,
            },
            false,
        ),
        (
            "directional",
            F::DirectionalDerivative {
                outcomes,
                treatments: Arc::from([v(0)]),
                at: Arc::from([at]),
                direction: Arc::from([1.0]),
            },
            false,
        ),
    ]
}

fn study(
    gp: GraphPosterior,
    functional: &F,
    bayesian: bool,
    suite: RefuteSuite,
) -> antecedent::StudyBuilder {
    let builder = Study::tabular(table())
        .graph_posterior(gp)
        .query(CausalQuery::Response(ResponseQuery::new(functional.clone())))
        .response_options(ContinuousResponseOptions {
            bandwidth: Some(0.35),
            ..ContinuousResponseOptions::default()
        })
        .refute(suite)
        .bootstrap_replicates(0);
    if bayesian {
        builder.inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(24)))
    } else {
        builder
    }
}

fn published(result: &StudyResult, label: &str) -> Vec<f64> {
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(x)) => vec![*x],
        ResponseIdentification::PointIdentified(
            ResponseValue::Vector(values) | ResponseValue::Jacobian { values, .. },
        ) => values.to_vec(),
        // Lost posterior mass makes the response graph dependent: the mixture over the atoms
        // that identify it is carried by the structural response.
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
    result: &'a StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

#[test]
fn frequentist_dag_posterior_vector_derivative_uncertainty_is_not_measured() {
    let pin = fixture();
    let weights = numbers(&pin["atoms"], "fully_identified_weights");
    for (key, functional, _) in cases(number(&pin, "at")) {
        if !matches!(key, "jacobian" | "directional") {
            continue;
        }
        let gp = posterior(&[&PLAIN_EDGES, &CONFOUNDED_EDGES], &weights);
        let ctx = ExecutionContext::for_tests(818);
        let result = study(gp, &functional, false, RefuteSuite::None)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate(&table(), &ctx)
            .unwrap();
        assert!(
            matches!(
                result.response().unwrap().uncertainty,
                antecedent_core::ResponseUncertainty::None
                    | antecedent_core::ResponseUncertainty::PointwiseBand {
                        interpretation: antecedent_core::IntervalInterpretation::Confidence,
                        ..
                    }
            ),
            "{key}: {:?}",
            result.response().unwrap().uncertainty
        );
    }
}

#[test]
fn graph_posterior_derivative_lost_mass_is_stated_and_the_identified_mixture_is_the_truth() {
    let pin = fixture();
    let weights = numbers(&pin["atoms"], "weights");
    let (identified, unidentified) =
        (number(&pin["atoms"], "identified_mass"), number(&pin["atoms"], "unidentified_mass"));
    for bayesian in [false, true] {
        let label = format!("bayesian={bayesian}");
        let gp = posterior(&[&PLAIN_EDGES, &CONFOUNDED_EDGES, &CYCLIC_EDGES], &weights);
        let functional = point(DerivativeScale::Identity, number(&pin, "at"));
        let builder = study(gp, &functional, bayesian, RefuteSuite::None).build().unwrap();
        assert_eq!(builder.support_status(), Some(CellStatus::Supported), "{label}");
        let result = builder.run(&ExecutionContext::for_tests(819)).unwrap();
        let mixture = result.structural_response.as_ref().expect("a structural mixture");
        assert!((mixture.identified_mass - identified).abs() < 1e-9, "{label}");
        assert!((mixture.unidentified_mass - unidentified).abs() < 1e-9, "{label}");
        assert_eq!(result.identification.status, IdentificationStatus::GraphDependent, "{label}");
        let values = published(&result, &label);
        // That the mixture over the identified atoms lands near the fixture's structural
        // derivative is asserted against the fixture's pinned tolerance by
        // `graph_posterior_derivative_mixtures_and_refuter_states_known_truth` in
        // `graph_posterior_derivative_known_truth.rs`.
        assert_eq!(values.len(), 1, "{label}");
        assert!(values[0].is_finite(), "{label}: {}", values[0]);
    }
}

#[test]
fn graph_posterior_derivative_planted_off_support_point_is_detected() {
    let pin = fixture();
    let weights = numbers(&pin["atoms"], "fully_identified_weights");
    for bayesian in [false, true] {
        for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
            let label = format!("bayesian={bayesian} {suite:?}");
            let run = |at: f64| {
                let gp = posterior(&[&PLAIN_EDGES, &CONFOUNDED_EDGES], &weights);
                study(gp, &point(DerivativeScale::Identity, at), bayesian, suite)
                    .build()
                    .unwrap()
                    .run(&ExecutionContext::for_tests(820))
            };
            let clean = run(number(&pin, "at")).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(report(&clean, "derivative.support").is_some_and(|r| r.passed), "{label}");
            match run(number(&pin, "off_support_at")) {
                Ok(result) => {
                    let support = report(&result, "derivative.support").expect("support report");
                    assert!(!support.passed, "{label}: off-support point not detected");
                }
                Err(error) => assert!(thin_local_window(&error), "{label}: {error}"),
            }
        }
    }
}

/// `a -> v`, `b -> y`, `b -> v` and no path from `a` to `y`.
const NO_PATH_EDGES: [(usize, usize); 3] = [(0, 3), (1, 2), (1, 3)];

#[test]
fn a_posterior_atom_without_a_directed_path_contributes_the_structural_zero() {
    let functional = point(DerivativeScale::Identity, 2.0);
    let ctx = ExecutionContext::for_tests(826);
    // One atom with no path: the mixture is exactly the structural zero.
    let lone = study(posterior(&[&NO_PATH_EDGES], &[1.0]), &functional, false, RefuteSuite::None)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    assert_eq!(published(&lone, "lone"), vec![0.0]);
    // Beside an atom that carries the slope, the mixture is the hand-weighted mean of that
    // atom's explicit value and zero.
    let mut graph = antecedent_graph::Dag::with_variables(4);
    for (from, to) in PLAIN_EDGES {
        graph
            .insert_directed(
                antecedent_graph::DenseNodeId::from_raw(u32::try_from(from).unwrap()),
                antecedent_graph::DenseNodeId::from_raw(u32::try_from(to).unwrap()),
            )
            .unwrap();
    }
    let explicit = Study::tabular(table())
        .graph(graph)
        .query(CausalQuery::Response(ResponseQuery::new(functional.clone())))
        .response_options(ContinuousResponseOptions {
            bandwidth: Some(0.35),
            ..ContinuousResponseOptions::default()
        })
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let carried = published(&explicit, "explicit")[0];
    let mixed = study(
        posterior(&[&PLAIN_EDGES, &NO_PATH_EDGES], &[0.6, 0.4]),
        &functional,
        false,
        RefuteSuite::None,
    )
    .build()
    .unwrap()
    .run(&ctx)
    .unwrap();
    let got = published(&mixed, "mixed")[0];
    assert!((got - 0.6 * carried).abs() < 1e-9, "{got} vs {}", 0.6 * carried);
}

/// The refusal of a local fit whose window around an off-support point holds too little weight.
fn thin_local_window(error: &CausalError) -> bool {
    use antecedent_estimate::EstimationError;
    use antecedent_stats::StatsError;
    use antecedent_validate::ValidationError;
    matches!(
        error.peeled(),
        CausalError::Stats(StatsError::InsufficientLocalWeight { .. })
            | CausalError::Estimate(EstimationError::Stats(
                StatsError::InsufficientLocalWeight { .. }
            ))
            | CausalError::Validate(
                ValidationError::Stats(StatsError::InsufficientLocalWeight { .. })
                    | ValidationError::Estimation(EstimationError::Stats(
                        StatsError::InsufficientLocalWeight { .. }
                    ))
            )
    )
}
