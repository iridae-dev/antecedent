//! Engineering tests of the surface `derivative_refuter_known_truth.rs` covers. `derivative_refuter_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, ExecutionContext, ResponseFunctional as F,
    ResponseIdentification, ResponseQuery, ResponseValue, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Dag, DenseNodeId};
use serde_json::Value;

const ROWS: u32 = 800;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/derivative_refuter_states/expected.json"
    ))
    .expect("derivative_refuter_states fixture parses")
}

fn number(document: &Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

/// The fixture's linear-Gaussian law: the Irwin-Hall stream is drawn for `B` over every row, then
/// `Y`, then `V` (the order the fixture's reference regenerates).
fn table(noise_free_outcome: bool) -> TabularData {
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
    let scale = if noise_free_outcome { 0.0 } else { 0.3 };
    let y: Vec<f64> =
        a.iter().zip(&b).map(|(a, b)| 5.0 + 2.0 * a - 0.5 * b + scale * gauss()).collect();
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
    F::PointDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        at,
        order: 1,
        scale,
    }
}

fn average() -> F {
    F::AverageDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        weighting: DerivativeWeighting::Observed,
    }
}

fn study(
    data: &TabularData,
    functional: &F,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
) -> antecedent::StudyBuilder {
    let base = Study::tabular(data.clone());
    let builder = if accepted { base.graph(AcceptedGraph::from(dag())) } else { base.graph(dag()) };
    let builder = builder
        .query(CausalQuery::Response(ResponseQuery::new(functional.clone())))
        .response_options(ContinuousResponseOptions { bandwidth: Some(0.35), ..Default::default() })
        .refute(suite)
        .bootstrap_replicates(0);
    if bayesian {
        builder.inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(48)))
    } else {
        builder
    }
}

fn values(result: &antecedent::StudyResult, label: &str) -> Vec<f64> {
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) => vec![*value],
        ResponseIdentification::PointIdentified(ResponseValue::Vector(values)) => values.to_vec(),
        ResponseIdentification::PointIdentified(ResponseValue::Jacobian { values, .. }) => {
            values.to_vec()
        }
        other => panic!("{label}: unexpected response {other:?}"),
    }
}

fn ids(raw: &[u32]) -> std::sync::Arc<[VariableId]> {
    raw.iter().copied().map(VariableId::from_raw).collect()
}

fn report<'a>(
    result: &'a antecedent::StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

#[test]
fn derivative_refuter_planted_violations_are_detected() {
    let pin = fixture();
    let data = table(false);
    let clean = number(&pin, "at");
    let off_support = number(&pin, "off_support_at");
    for bayesian in [false, true] {
        for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
            let label = format!("bayesian={bayesian} {suite:?}");
            let run = |at: f64| {
                study(&data, &point(DerivativeScale::Identity, at), false, bayesian, suite)
                    .build()
                    .unwrap()
                    .run(&ExecutionContext::for_tests(810))
                    .unwrap_or_else(|e| panic!("{label} at {at}: {e}"))
            };
            // The clean case passes the support check; a point beyond the observed treatment range is
            // detected although the plug-in still returns a number there.
            assert!(report(&run(clean), "derivative.support").is_some_and(|r| r.passed), "{label}");
            let planted = run(off_support);
            let support = report(&planted, "derivative.support").expect("support report");
            assert!(!support.passed, "{label}: off-support point not detected");
        }
    }
    // A residual law that is not Gaussian (the outcome has no noise at all, so its residuals are
    // the deterministic misfit of the regression) fails the Bayesian posterior predictive check
    // that the Gaussian-noise data passed above.
    let planted = study(&table(true), &average(), false, true, RefuteSuite::Cheap)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(811))
        .unwrap();
    let check = report(&planted, "posterior_predictive").expect("posterior predictive check");
    assert!(!check.passed, "non-Gaussian residuals not detected");
}

#[test]
fn derivative_bootstrap_stability_runs_under_declared_independent_subjects() {
    let pin = fixture();
    let data = table(false);
    let result = study(
        &data,
        &point(DerivativeScale::Identity, number(&pin, "at")),
        false,
        false,
        RefuteSuite::Full,
    )
    .sampling_design(antecedent_core::DeclaredSamplingDesign::IndependentSubjectTrajectories)
    .build()
    .unwrap()
    .run(&ExecutionContext::for_tests(812))
    .unwrap();
    let stability = report(&result, "derivative.bootstrap_stability")
        .expect("independent subjects resample by row");
    // The stability mean's closeness to the closed-form derivative is asserted per route in
    // `derivative_refuter_known_truth.rs` (fixed-sample check against the pinned truth).
    assert!(stability.replicates >= 2 && stability.passed && stability.refuted_ate.is_finite());
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "refute.derivative.bootstrap_stability_not_applicable")
    );
}

/// `a -> v`, `b -> y`, `b -> v` and no path from `a` to `y`: whatever association the data hold
/// between `a` and `y` (slope 2 in the fixture's law), the do-effect of `a` on `y` is exactly 0.
fn graph_without_a_path_to_the_outcome() -> Dag {
    let mut graph = Dag::with_variables(4);
    for (source, target) in [(0, 3), (1, 2), (1, 3)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    graph
}

#[test]
fn a_derivative_without_a_directed_path_is_the_exact_structural_zero() {
    let data = table(false);
    let linear = [
        ("point", point(DerivativeScale::Identity, 2.0)),
        ("elasticity", point(DerivativeScale::LogLog, 2.0)),
        ("average", average()),
    ];
    for (key, functional) in &linear {
        for bayesian in [false, true] {
            for (route, prepared_route) in [("fresh", false), ("prepared", true)] {
                let label = format!("{key} bayesian={bayesian} {route}");
                let mut builder = Study::tabular(data.clone())
                    .graph(graph_without_a_path_to_the_outcome())
                    .query(CausalQuery::Response(ResponseQuery::new(functional.clone())))
                    .response_options(ContinuousResponseOptions {
                        bandwidth: Some(0.35),
                        ..Default::default()
                    })
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(0);
                if bayesian {
                    builder = builder
                        .inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(24)));
                }
                let context = ExecutionContext::for_tests(830);
                let study = builder.build().unwrap();
                let result = if prepared_route {
                    study.prepare(&context).unwrap().estimate(&data, &context).unwrap()
                } else {
                    study.run(&context).unwrap()
                };
                let zero = values(&result, &label);
                assert!(zero.len() == 1 && zero[0].abs().to_bits() == 0, "{label}: {zero:?}");
                let response = result.response().unwrap();
                assert!(
                    matches!(
                        response.uncertainty,
                        antecedent_core::ResponseUncertainty::Scalar {
                            standard_error,
                            lower,
                            upper,
                            ..
                        } if standard_error.abs().to_bits() == 0
                            && lower.abs().to_bits() == 0
                            && upper.abs().to_bits() == 0
                    ),
                    "{label}: {:?}",
                    response.uncertainty
                );
                assert!(
                    response
                        .support
                        .warnings
                        .iter()
                        .any(|w| w.code.as_ref() == "response.dag.no_directed_path"),
                    "{label}: the typed note"
                );
            }
        }
    }
    // A Jacobian zeroes the unreachable cell only: `a -> y` has no path, `a -> v` does.
    let jacobian = F::Jacobian {
        outcomes: ids(&[2, 3]),
        treatments: ids(&[0]),
        at: std::sync::Arc::from([2.0]),
        scale: DerivativeScale::Identity,
    };
    let result = Study::tabular(data.clone())
        .graph(graph_without_a_path_to_the_outcome())
        .query(CausalQuery::Response(ResponseQuery::new(jacobian)))
        .response_options(ContinuousResponseOptions { bandwidth: Some(0.35), ..Default::default() })
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(831))
        .unwrap();
    let cells = values(&result, "jacobian");
    assert_eq!(cells[0].abs().to_bits(), 0, "dy/da has no path");
    assert!(cells[1].is_finite() && cells[1].abs() > 0.0, "dv/da keeps its estimate: {}", cells[1]);
}

/// `refuted_ate` bits of the Frequentist stability check at the default 49 replicates, read from
/// the check before it had its own replicate count (when it borrowed `bootstrap_replicates`, zero
/// meaning 49): the Frequentist replicates were point fits then and are unchanged.
const FREQUENTIST_STABILITY_BITS: [(&str, u64); 2] =
    [("point", 4_611_352_101_894_966_362), ("average", 4_611_640_183_105_253_641)];

fn stability(
    result: &antecedent::StudyResult,
    label: &str,
) -> antecedent_validate::RefutationReport {
    report(result, "derivative.bootstrap_stability")
        .unwrap_or_else(|| panic!("{label}: stability report"))
        .clone()
}

#[test]
fn derivative_stability_replicates_are_point_fits_under_either_inference() {
    let pin = fixture();
    let data = table(false);
    let functionals =
        [("point", point(DerivativeScale::Identity, number(&pin, "at"))), ("average", average())];
    for (key, functional) in &functionals {
        let run = |bayesian: bool, replicates: Option<u32>| {
            let builder = study(&data, functional, false, bayesian, RefuteSuite::Full);
            let builder = match replicates {
                Some(n) => builder.stability_replicates(n),
                None => builder,
            };
            builder.build().unwrap().run(&ExecutionContext::for_tests(812)).unwrap()
        };
        // The default count, apart from the interval's (zero) bootstrap replicates; the
        // Frequentist replicates are the point fits the check always ran.
        let frequentist = stability(&run(false, None), key);
        assert_eq!(frequentist.replicates, 49, "{key}: default stability replicates");
        let pinned = FREQUENTIST_STABILITY_BITS.iter().find(|(name, _)| name == key).unwrap().1;
        assert_eq!(frequentist.refuted_ate.to_bits(), pinned, "{key}: {}", frequentist.refuted_ate);
        // Under Bayesian inference every replicate is the same single point fit on the same
        // resample, not a posterior over draws: the replicates' mean is bit-identical to the
        // Frequentist one, and only the published value compared against them differs.
        let n = 7;
        let frequentist = stability(&run(false, Some(n)), key);
        let bayesian = stability(&run(true, Some(n)), key);
        assert_eq!(frequentist.replicates, n, "{key}");
        assert_eq!(bayesian.replicates, n, "{key}");
        assert_eq!(
            frequentist.refuted_ate.to_bits(),
            bayesian.refuted_ate.to_bits(),
            "{key}: Bayesian stability replicates are the Frequentist point fits"
        );
        assert_ne!(frequentist.original_ate.to_bits(), bayesian.original_ate.to_bits(), "{key}");
    }
    let refused = study(&data, &average(), false, false, RefuteSuite::Full)
        .stability_replicates(1)
        .build()
        .expect_err("a 95% range needs at least 2 replicates");
    assert_eq!(refused.reason_code(), Some("invalid_argument"), "{refused}");
    assert_eq!(
        refused.detail(),
        Some(antecedent_core::reason_details::study_settings::STABILITY_REPLICATES_TOO_FEW),
        "{refused}"
    );
}
