//! End-to-end continuous-response facade coverage.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "these tests call the direct discovery functions the compiled route is compared with"
)]

use std::sync::Arc;

use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    ObservationAssumption, ObservationSpec, ResponseFunctional, ResponseIdentification,
    ResponseQuery, ResponseUncertainty, ResponseValue, SupportStatus, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Dag, DenseNodeId};

#[test]
fn response_curve_runs_through_public_study_facade() {
    let n = 240;
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| z[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 13.0).sin() * 0.05)
        .collect();
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", z.as_slice()),
    ])
    .unwrap();

    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    });

    let study = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let result = study.run(&ExecutionContext::for_tests(50)).unwrap();
    let response = result.response().expect("response payload");

    assert_eq!(result.logical_plan.plan_id.as_ref(), "static_response");
    assert_eq!(result.logical_plan.identifier.as_deref(), Some("response.backdoor"));
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.kennedy_dr"));
    assert_eq!(response.support.status, SupportStatus::Supported);
    assert_eq!(response.provenance_id.as_ref(), "estimate.response.kennedy_dr");
    assert!(result.provenance.get("identify.response").is_some());
    assert!(result.provenance.get("estimate.response.kennedy_dr").is_some());
    let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
        &response.estimate
    else {
        panic!("expected a point-identified response surface");
    };
    assert_eq!(mean.len(), 3);
    // The structural curve is E[Y | do(t)] = 1 + 2 t + 0.8 E[z] + 0.05 E[sin(i / 13)], linear in
    // t, with the sample means of the confounder and the noise term computed here.
    let mean_z = z.iter().sum::<f64>() / n as f64;
    let mean_noise = (0..n).map(|i| (i as f64 / 13.0).sin() * 0.05).sum::<f64>() / n as f64;
    for (value, t) in mean.iter().zip([-0.5, 0.0, 0.5]) {
        let truth = 1.0 + 2.0 * t + 0.8 * mean_z + mean_noise;
        assert!((value - truth).abs() < 1e-1, "curve at {t}: {value} vs {truth}");
    }
}

#[test]
fn simultaneous_curve_band_runs_through_public_study_facade() {
    let n = 240i32;
    let treatment: Vec<f64> = (0..n).map(|i| (f64::from(i) / 17.0).sin()).collect();
    // A noiseless outcome makes every influence contribution exactly zero, and the
    // multiplier band correctly refuses a degenerate standard error. The band is the
    // subject of this test, so the fixture carries residual variation.
    let outcome: Vec<f64> = treatment
        .iter()
        .enumerate()
        .map(|(i, value)| 1.0 + 2.0 * value + 0.15 * (i as f64 / 7.0).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    });
    let options = ContinuousResponseOptions {
        bandwidth: Some(0.3),
        simultaneous_replicates: Some(100),
        multiplier_seed: 17,
        ..ContinuousResponseOptions::default()
    };
    let result = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .response_options(options)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(50))
        .unwrap();
    let response = result.response().unwrap();
    let ResponseUncertainty::SimultaneousBand { lower, upper, replicates: 100, .. } =
        &response.uncertainty
    else {
        panic!("expected a 100-replicate simultaneous band, got {:?}", response.uncertainty);
    };
    let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
        &response.estimate
    else {
        panic!("expected a point-identified response surface");
    };
    // The structural curve is 1 + 2 t plus the sample mean of the residual term; the band must
    // bracket the estimate and the truth at every grid point, with a positive width.
    let mean_noise = (0..n).map(|i| 0.15 * (f64::from(i) / 7.0).sin()).sum::<f64>() / f64::from(n);
    for (g, t) in [-0.5, 0.0, 0.5].into_iter().enumerate() {
        let truth = 1.0 + 2.0 * t + mean_noise;
        assert!(
            lower[g] < truth && truth < upper[g],
            "grid {g}: [{}, {}] vs {truth}",
            lower[g],
            upper[g]
        );
        assert!(lower[g] < mean[g] && mean[g] < upper[g]);
        assert!(upper[g] - lower[g] < 0.2, "band at {g} is unreasonably wide");
    }
    assert!(result.provenance.get("estimate.response.kennedy_dr_simultaneous").is_some());
}

#[test]
fn selected_outcome_curve_runs_through_facade_without_complete_data_bands() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/observation_primitives/expected.json"
    ))
    .unwrap();
    let sel = &pin["selected_outcome"];
    let nums = |key: &str| -> Vec<f64> {
        sel[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect()
    };
    let mu = nums("outcome_regression");
    let got = antecedent_stats::selected_outcome_pseudo_values(
        &nums("observed"),
        &nums("indicator"),
        &nums("probabilities"),
        Some(mu.as_slice()),
    )
    .unwrap();
    let expected = nums("expected_aipw_pseudo_values");
    let atol = pin["tolerance"]["atol"].as_f64().unwrap_or(1e-12);
    assert!(
        got.iter().zip(&expected).all(|(a, b)| (a - b).abs() <= atol),
        "facade ObservationSpec::Selected run must consume observation_primitives, got {got:?} expected {expected:?}"
    );

    let n = 120;
    let confounder: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| confounder[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> =
        (0..n).map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * confounder[i]).collect();
    let selected = vec![1.0; n];
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", confounder.as_slice()),
        ("selected", selected.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(4);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    })
    .with_observation(
        ObservationSpec::Selected {
            latent: VariableId::from_raw(1),
            observed: VariableId::from_raw(1),
            indicator: VariableId::from_raw(3),
        },
        [ObservationAssumption::OutcomeIndependentGiven(Arc::from([
            VariableId::from_raw(0),
            VariableId::from_raw(2),
        ]))],
    );
    let result = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(50))
        .unwrap();
    let response = result.response().unwrap();
    assert_eq!(response.uncertainty, ResponseUncertainty::None);
    assert_eq!(response.provenance_id.as_ref(), "estimate.response.observation_adjusted");
    // Every row is selected and the outcome is noiseless, so the adjusted curve is the
    // structural curve 1 + 2 t + 0.8 E[confounder].
    let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
        &response.estimate
    else {
        panic!("expected a point-identified response surface");
    };
    let mean_c = confounder.iter().sum::<f64>() / n as f64;
    for (value, t) in mean.iter().zip([-0.5, 0.0, 0.5]) {
        let truth = 1.0 + 2.0 * t + 0.8 * mean_c;
        eprintln!("DBG4 {value} {truth}");
        assert!((value - truth).abs() < 1e-1, "selected curve at {t}: {value} vs {truth}");
    }
    assert!(result.provenance.get("estimate.response.observation_adjusted").is_some());
}

#[test]
fn intervention_response_runs_through_public_study_facade_with_its_own_strategy() {
    let n = 240;
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> = (0..n).map(|i| z[i] + (i as f64 / 11.0).cos()).collect();
    let outcome: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i]).collect();
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.25))]),
    });

    let result = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(52))
        .unwrap();
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("response.intervention_gcomp"));
    let response = result.response().unwrap();
    assert_eq!(response.provenance_id.as_ref(), "estimate.response.intervention_gcomp");
    let ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) = response.estimate
    else {
        panic!("expected scalar intervention response");
    };
    let mean_z = z.iter().sum::<f64>() / n as f64;
    let truth = 1.0 + 2.0 * 0.25 + 0.8 * mean_z;
    assert!((value - truth).abs() < 1e-2, "value={value} truth={truth}");
}

/// Known-truth pin for `response.intervention_gcomp`: see
/// `assurance/verification/conformance/response/intervention_response/expected.json`. Same deterministic
/// generator as `intervention_response_runs_through_public_study_facade_with_its_own_strategy`
/// above (zero outcome noise), but checked against the fixture's analytically pinned
/// `true_response` rather than a hand-typed literal in the test body.
#[test]
fn intervention_response_conforms_to_known_truth_fixture() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/intervention_response/expected.json"
    ))
    .unwrap();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> = (0..n).map(|i| z[i] + (i as f64 / 11.0).cos()).collect();
    let outcome: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i]).collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let set_value = fixture["contract"]["intervention"]["value"].as_f64().unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(
            VariableId::from_raw(0),
            Value::f64(set_value),
        )]),
    });

    // Exercise both the direct `Study::run` path and the prepared handle (which is
    // what the supported cell actually uses on the Python `PreparedAnalysis` surface),
    // on the explicit and the accepted structure axis, and pin every run against the
    // same fixture truth.
    let truth = fixture["contract"]["true_response"].as_f64().unwrap();
    let tolerance = fixture["tolerance"]["truth_absolute"].as_f64().unwrap();
    for accepted in [false, true] {
        let builder = Study::tabular(data.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::dag(graph.clone()))
        } else {
            builder.graph(graph.clone())
        };
        let study = builder
            .query(CausalQuery::Response(query.clone()))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        assert_eq!(
            study.structure_source().as_str(),
            if accepted { "accepted" } else { "explicit" }
        );
        let direct = study.run(&ExecutionContext::for_tests(52)).unwrap();
        let prepared = study.prepare(&ExecutionContext::for_tests(52)).unwrap();
        let via_prepared = prepared.estimate(&data, &ExecutionContext::for_tests(52)).unwrap();
        for (label, result) in [("direct", &direct), ("prepared", &via_prepared)] {
            assert_eq!(result.support_status().unwrap().as_str(), "supported");
            let response = result.response().unwrap();
            assert_eq!(response.provenance_id.as_ref(), "estimate.response.intervention_gcomp");
            let ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) =
                response.estimate
            else {
                panic!("{label}: expected scalar intervention response");
            };
            assert!(
                (value - truth).abs() <= tolerance,
                "{label} accepted={accepted}: value={value} truth={truth} tolerance={tolerance}"
            );
        }
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for two point curve contrast conforms to average effect under shared linear contract"
)]
fn two_point_curve_contrast_conforms_to_average_effect_under_shared_linear_contract() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/two_point_curve_average_effect/expected.json"
    ))
    .unwrap();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| 0.6 * z[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 13.0).sin() * 0.02)
        .collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let control = fixture["contract"]["control_level"].as_f64().unwrap();
    let active = fixture["contract"]["active_level"].as_f64().unwrap();
    let curve_query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![control, active].into()),
        ),
    });

    let bayes_pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/response_surfaces/expected.json"
    ))
    .unwrap();
    for accepted in [false, true] {
        for intervention in [false, true] {
            let query = if intervention {
                ResponseQuery::new(ResponseFunctional::InterventionResponse {
                    outcome: VariableId::from_raw(1),
                    interventions: Arc::from([Intervention::set(
                        VariableId::from_raw(0),
                        Value::f64(active),
                    )]),
                })
            } else {
                curve_query.clone()
            };
            let builder = Study::tabular(data.clone());
            let builder = if accepted {
                builder.graph(antecedent::AcceptedGraph::dag(graph.clone()))
            } else {
                builder.graph(graph.clone())
            };
            let study = builder
                .query(query)
                .inference(antecedent::InferenceMode::Bayesian(
                    antecedent::BayesianConfig::conjugate().n_draws(4096),
                ))
                .refute(RefuteSuite::None)
                .build()
                .unwrap();
            let result = study
                .prepare(&ExecutionContext::for_tests(51))
                .unwrap()
                .estimate(&data, &ExecutionContext::for_tests(51))
                .unwrap();
            let response = result.response().cloned().unwrap();
            assert_eq!(response.provenance_id.as_ref(), "estimate.response.bayesian");
            let values = match response.estimate {
                ResponseIdentification::PointIdentified(ResponseValue::Surface {
                    mean, ..
                }) => mean.to_vec(),
                ResponseIdentification::PointIdentified(ResponseValue::Scalar(mean)) => vec![mean],
                _ => panic!("response shape"),
            };
            let truth = if intervention { vec![2.0] } else { vec![0.0, 2.0] };
            for (value, truth) in values.iter().zip(truth) {
                assert!((value - truth).abs() < bayes_pin["static_tolerance"].as_f64().unwrap());
            }
            assert!(!matches!(response.uncertainty, ResponseUncertainty::None));
        }
    }
    let average = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(AverageEffectQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            control,
            active,
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(51))
        .unwrap();
    let average_effect = average.effect();
    let contrast_tolerance = fixture["tolerance"]["contrast_absolute"].as_f64().unwrap();
    let truth_tolerance = fixture["tolerance"]["truth_absolute"].as_f64().unwrap();
    let truth = fixture["contract"]["true_contrast"].as_f64().unwrap();
    assert!((average_effect - truth).abs() <= truth_tolerance);
    // Frequentist curve on the explicit and the accepted structure axis, through the
    // prepared handle: both must reproduce the shared linear contract.
    for accepted in [false, true] {
        let builder = Study::tabular(data.clone());
        let builder = if accepted {
            builder.graph(antecedent::AcceptedGraph::dag(graph.clone()))
        } else {
            builder.graph(graph.clone())
        };
        let study = builder
            .query(CausalQuery::Response(curve_query.clone()))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        assert_eq!(
            study.structure_source().as_str(),
            if accepted { "accepted" } else { "explicit" }
        );
        let ctx = ExecutionContext::for_tests(51);
        let fresh = study.clone().run(&ctx).unwrap();
        let click = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
        for curve in [&fresh, &click] {
            assert_eq!(curve.support_status().unwrap().as_str(), "supported");
            let ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) =
                &curve.response().unwrap().estimate
            else {
                panic!("expected a point-identified two-point response");
            };
            let curve_contrast = mean[1] - mean[0];
            assert!(
                (curve_contrast - average_effect).abs() <= contrast_tolerance,
                "accepted={accepted}: curve contrast {curve_contrast} and AverageEffect {average_effect} exceed the documented tolerance {contrast_tolerance}"
            );
            assert!(
                (curve_contrast - truth).abs() <= truth_tolerance,
                "accepted={accepted}: curve contrast {curve_contrast} vs truth {truth}"
            );
        }
    }
}

fn mean_curve_study() -> (antecedent_data::TabularData, Dag, ResponseQuery) {
    let n = 240;
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> =
        (0..n).map(|i| z[i] + (i as f64 / 11.0).cos() + (i % 7) as f64 * 0.03).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 13.0).sin() * 0.05)
        .collect();
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    });
    (data, graph, query)
}

#[test]
fn prepared_response_curve_reuses_identification() {
    let (data, graph, query) = mean_curve_study();
    let ctx = ExecutionContext::for_tests(50);
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let click = prepared.estimate(&data, &ctx).unwrap();
    assert!(click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    assert!(fresh.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    assert_eq!(click.estimand.adjustment_set, fresh.estimand.adjustment_set);
    let click_mean = match &click.response().unwrap().estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) => mean,
        other => panic!("expected surface, got {other:?}"),
    };
    let fresh_mean = match &fresh.response().unwrap().estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) => mean,
        other => panic!("expected surface, got {other:?}"),
    };
    assert_eq!(click_mean.len(), fresh_mean.len());
    for (a, b) in click_mean.iter().zip(fresh_mean.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn graph_posterior_response_retains_probability_atoms_and_mass() {
    let (data, _graph, query) = mean_curve_study();
    let ctx = ExecutionContext::for_tests(1);
    let vars: Vec<VariableId> = data.schema().variables().iter().map(|v| v.id).collect();
    let gp = antecedent::discovery::discover_exact_dag_posterior(
        &data,
        &vars,
        &antecedent::discovery::BayesianDiscoverParams::default(),
        &ctx,
    )
    .unwrap();
    for inference in [
        InferenceMode::Frequentist,
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(128)),
    ] {
        let study = Study::tabular(data.clone())
            .graph_posterior(gp.clone())
            .query(CausalQuery::Response(query.clone()))
            .inference(inference)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let result = study.run(&ctx).unwrap();
        let structural = result.structural_response.as_ref().expect("structural response");
        assert_eq!(
            structural.weight_basis,
            antecedent::result::StructuralWeightBasis::PosteriorProbability
        );
        // The mean exists only where the contributing atoms share one point-identified
        // estimand; otherwise the atoms keep their own values.
        assert_eq!(
            structural.conditional_on_identified.is_some(),
            matches!(
                structural.aggregation_policy,
                Some(antecedent::StructuralAggregationPolicy::SameEstimandWeightedMean)
            ),
            "{:?}",
            structural.aggregation_policy
        );
        assert!((structural.identified_mass + structural.unidentified_mass - 1.0).abs() < 1e-10);
        assert_eq!(structural.atoms.len(), gp.n_graphs());
        assert!(result.response().is_some());
    }
}

#[test]
fn prepared_graph_posterior_response_reuses_identification() {
    let (data, _graph, query) = mean_curve_study();
    let ctx = ExecutionContext::for_tests(1);
    let vars: Vec<VariableId> = data.schema().variables().iter().map(|v| v.id).collect();
    let gp = antecedent::discovery::discover_exact_dag_posterior(
        &data,
        &vars,
        &antecedent::discovery::BayesianDiscoverParams::default(),
        &ctx,
    )
    .unwrap();
    let study = Study::tabular(data.clone())
        .graph_posterior(gp)
        .query(CausalQuery::Response(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();
    // A one-shot graph-posterior response executes its retained prepared plan,
    // so the fresh result reports the identification it reused from that plan.
    assert_eq!(
        fresh.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count(),
        1
    );
    assert_eq!(
        first.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count(),
        1
    );
    assert_eq!(
        second.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count(),
        1
    );
    let structural = first.structural_response.as_ref().expect("structural");
    assert!(fresh.diagnostics.iter().any(|d| d.message.contains("unevaluable_mass")
        || d.code.as_ref() == "estimate.response.graph_posterior"));
    assert!(
        first
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "estimate.response.graph_posterior.joint_if_se"
                || d.code.as_ref() == "estimate.response.graph_posterior.no_uncertainty_method")
    );
    assert!((structural.identified_mass + structural.unidentified_mass - 1.0).abs() <= 1.0 + 1e-9);
}

#[test]
fn graph_posterior_intervention_response_cheap_and_full_run_plugin_refuters() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap();
    let pin = &expected["static_response"];
    let weights: Vec<f64> =
        pin["posterior_weights"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let data = known_truth_response_data(pin);
    let t = VariableId::from_raw(0);
    let y = VariableId::from_raw(1);
    let active = pin["intervention_level"].as_f64().unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: y,
        interventions: Arc::from([Intervention::set(t, Value::f64(active))]),
    });
    let ctx = ExecutionContext::for_tests(pin["seed"].as_u64().unwrap());
    for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
        let result = Study::tabular(data.clone())
            .graph_posterior(known_truth_mixture_posterior(&weights))
            .query(CausalQuery::Response(query.clone()))
            .inference(InferenceMode::Frequentist)
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        assert!(
            !result.refutations.is_empty(),
            "graph-posterior InterventionResponse {suite:?} must run plugin-level refuters"
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| { diagnostic.code.as_ref() == "refute.evalue.not_a_contrast" })
        );
        assert!(result.refutations.iter().any(|r| r.refuter.contains("overlap")));
        assert!(result.structural_response.is_some());
    }
}

/// The plugin-level refuters of an exceedance level refit the exceedance target, not the raw
/// outcome mean, so every refuted value stays on the probability scale.
#[test]
#[allow(
    clippy::explicit_iter_loop,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn exceedance_level_refutation_refits_the_exceedance_target() {
    let n = 240;
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> = (0..n).map(|i| z[i] + (i as f64 / 11.0).cos()).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| 10.0 + 2.0 * treatment[i] + 0.8 * z[i] + (i as f64 / 5.0).sin() * 0.3)
        .collect();
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("confounder", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.25))]),
    })
    .with_outcome_functional(antecedent_core::OutcomeFunctional::exceedance(10.5));

    let result = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::Full)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(53))
        .unwrap();
    assert!(!result.refutations.is_empty(), "the exceedance level must be refuted");
    for report in result.refutations.iter() {
        assert!(
            (-1e-9..=1.0 + 1e-9).contains(&report.original_ate),
            "{} original {} is not a probability",
            report.refuter,
            report.original_ate
        );
        assert!(
            report.refuted_ate.is_nan() || (-1.0..=2.0).contains(&report.refuted_ate),
            "{} refuted value {} is not on the exceedance scale",
            report.refuter,
            report.refuted_ate
        );
    }
}

#[test]
fn prepared_response_refute_is_refused() {
    let (data, graph, query) = mean_curve_study();
    let ctx = ExecutionContext::for_tests(50);
    let prepared = Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let prior = prepared.estimate(&data, &ctx).unwrap();
    let err = prepared.refute(&prior, &data, RefuteSuite::Cheap, &ctx).unwrap_err();
    let msg = err.to_string();
    assert!(msg.starts_with("reason=route_not_supported:"), "{msg}");
    assert!(msg.contains("AverageEffect and scalar InterventionResponse"), "{msg}");
}

#[test]
fn curve_joint_influence_has_sample_mean_scaling() {
    let (data, _, query) = mean_curve_study();
    let mut est =
        antecedent_estimate::ContinuousResponseEstimator::new(
            std::sync::Arc::<[VariableId]>::from([VariableId::from_raw(2)]),
        );
    est.options.export_row_diagnostics = true;
    let (response, scores) = est
        .estimate_identified_scored(
            &data,
            &query,
            antecedent_core::IdentificationStatus::NonparametricallyIdentified,
            antecedent_core::AssumptionSet::default(),
        )
        .unwrap();
    let scores = scores.unwrap();
    let n = scores.row_index.len();
    let exported = &response
        .support
        .diagnostics
        .iter()
        .find(|d| d.id.as_ref() == "response.row_influence")
        .unwrap()
        .values;
    for (g, col) in scores.columns.iter().enumerate() {
        for (i, value) in col.iter().enumerate() {
            assert!((value - n as f64 * exported[g * n + i]).abs() < 1e-12);
        }
    }
    let refs: Vec<_> = scores.columns.iter().map(Vec::as_slice).collect();
    let cov = antecedent_estimate::joint_influence_covariance(&refs, None).unwrap();
    let degrees = &response
        .support
        .diagnostics
        .iter()
        .find(|d| d.id.as_ref() == "response.local_variance_degrees_of_freedom")
        .expect("pointwise curve supplies its variance df")
        .values;
    if let ResponseUncertainty::PointwiseBand { lower, upper, .. } = response.uncertainty {
        for g in 0..lower.len() {
            let critical = antecedent_stats::student_t_ppf(0.975, degrees[g]);
            let se = (upper[g] - lower[g]) / (2.0 * critical);
            let row = &exported[g * n..(g + 1) * n];
            let sum_squares = row.iter().map(|v| v * v).sum::<f64>();
            assert!((se * se - sum_squares).abs() < 1e-12);
            let mean = row.iter().sum::<f64>() / n as f64;
            let centered = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
            let expected_cov = centered * n as f64 / (n - 1) as f64;
            assert!((cov.values[g * cov.dim + g] - expected_cov).abs() < 1e-12);
        }
    } else {
        panic!("expected pointwise curve band");
    }
}

/// Frozen continuous-treatment law of `known_truth_mixtures.static_response`:
/// every treatment level carries four rows `Z = slope·T ± offset`,
/// `Y = 1 + 2T + 1.5Z ± noise`, so within-level deviations cancel exactly and
/// both atoms' regressions are exact.
fn known_truth_response_data(pin: &serde_json::Value) -> TabularData {
    let levels = usize::try_from(pin["treatment_levels"].as_u64().unwrap()).unwrap();
    let span = pin["treatment_span"].as_f64().unwrap();
    let slope = pin["z_slope"].as_f64().unwrap();
    let offset = pin["z_offset"].as_f64().unwrap();
    let noise = pin["outcome_noise"].as_f64().unwrap();
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..levels {
        let tv = -span + 2.0 * span * k as f64 / (levels - 1) as f64;
        for (z_sign, e_sign) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let zv = slope * tv + z_sign * offset;
            t.push(tv);
            z.push(zv);
            y.push(1.0 + 2.0 * tv + 1.5 * zv + e_sign * noise);
        }
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn known_truth_mixture_posterior(weights: &[f64]) -> antecedent_discovery::GraphPosterior {
    use antecedent_discovery::adjacency_mask::set_edge;
    let direct = set_edge(0, 3, 0, 1, true);
    let adjusted = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true), 3, 2, 1, true);
    let unidentified = set_edge(0, 3, 1, 0, true);
    antecedent_discovery::GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        vec![direct, adjusted, unidentified],
        vec![0.0; 9],
        vec![0.0; 9],
        antecedent_discovery::SamplingSummary {
            ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("known_truth_mixtures"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn response_values(value: &ResponseValue) -> Vec<f64> {
    match value {
        ResponseValue::Scalar(v) => vec![*v],
        ResponseValue::Surface { mean, .. } => mean.to_vec(),
        other => panic!("expected a scalar or surface response, got {other:?}"),
    }
}

/// D-2: numeric known-truth pin of the static graph-posterior response atoms and
/// identified set for `InterventionResponse` and `ResponseCurve`, Frequentist and
/// Bayesian. The two identified atoms name different estimands, so no mean and no
/// aggregate interval is published; these cells carry numeric pins, not coverage.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for graph posterior response known truth conditional on identified"
)]
fn graph_posterior_response_known_truth_conditional_on_identified() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap();
    let pin = &expected["static_response"];
    let floats = |key: &str| -> Vec<f64> {
        pin[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let weights = floats("posterior_weights");
    let grid = floats("treatment_grid");
    let atom_curves =
        [floats("identified_atom_curve_direct"), floats("identified_atom_curve_adjusted")];
    let expected_curve = floats("expected_conditional_on_identified_curve");
    let identified_mass = weights[0] + weights[1];
    for (g, value) in expected_curve.iter().enumerate() {
        let recomputed =
            (weights[0] * atom_curves[0][g] + weights[1] * atom_curves[1][g]) / identified_mass;
        assert!((recomputed - value).abs() < 1e-12, "fixture arithmetic at grid point {g}");
    }
    let data = known_truth_response_data(pin);
    let t = VariableId::from_raw(0);
    let y = VariableId::from_raw(1);
    let curve = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: y,
        treatment: ContinuousDomain::new(t, GridSpec::Values(grid.clone().into())),
    });
    let active = pin["intervention_level"].as_f64().unwrap();
    let level_index = grid.iter().position(|&v| (v - active).abs() < 1e-12).unwrap();
    let level = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: y,
        interventions: Arc::from([Intervention::set(t, Value::f64(active))]),
    });
    let draws = usize::try_from(pin["bayesian_n_draws"].as_u64().unwrap()).unwrap();
    for (mode, inference, tolerance) in [
        (
            "frequentist",
            InferenceMode::Frequentist,
            pin["frequentist_abs_tolerance"].as_f64().unwrap(),
        ),
        (
            "bayesian",
            InferenceMode::Bayesian(
                BayesianConfig::conjugate()
                    .n_draws(draws)
                    .prior_scale(pin["bayesian_prior_scale"].as_f64().unwrap()),
            ),
            pin["bayesian_abs_tolerance"].as_f64().unwrap(),
        ),
    ] {
        for (label, query, expected_values) in [
            ("ResponseCurve", curve.clone(), expected_curve.clone()),
            ("InterventionResponse", level.clone(), vec![expected_curve[level_index]]),
        ] {
            let result = Study::tabular(data.clone())
                .graph_posterior(known_truth_mixture_posterior(&weights))
                .query(CausalQuery::Response(query))
                .inference(inference.clone())
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(pin["seed"].as_u64().unwrap()))
                .unwrap();
            let structural = result.structural_response.as_ref().expect("structural response");
            assert!(
                (structural.unidentified_mass
                    - pin["expected_unidentified_mass"].as_f64().unwrap())
                .abs()
                    < 1e-12,
                "{mode} {label}: unidentified mass must stay out of the mean"
            );
            // The direct and the Z-adjusted atom name different estimands, so no mean is
            // formed: the atoms keep their own values and the identified set is their range.
            assert!(
                structural.conditional_on_identified.is_none(),
                "{mode} {label}: a mean across different estimands is withheld"
            );
            let atom_values: Vec<Vec<f64>> = structural
                .atoms
                .iter()
                .filter_map(|atom| atom.value.as_ref().map(response_values))
                .collect();
            assert_eq!(atom_values.len(), 2, "{mode} {label}: two identified atoms");
            for (atom, pinned) in atom_values.iter().zip(&atom_curves) {
                let pinned: Vec<f64> = if label == "ResponseCurve" {
                    pinned.clone()
                } else {
                    vec![pinned[level_index]]
                };
                for (a, b) in atom.iter().zip(&pinned) {
                    assert!((a - b).abs() < tolerance, "{mode} {label} atom value {a} vs {b}");
                }
            }
            let set = structural.identified_set.as_ref().expect("identified set");
            assert_eq!(set.lower.len(), expected_values.len(), "{mode} {label}");
            let range = |g: usize| {
                let (a, b) = if label == "ResponseCurve" {
                    (atom_curves[0][g], atom_curves[1][g])
                } else {
                    (atom_curves[0][level_index], atom_curves[1][level_index])
                };
                (a.min(b), a.max(b))
            };
            for g in 0..expected_values.len() {
                let (lo, hi) = range(g);
                assert!(
                    (set.lower[g] - lo).abs() < tolerance && (set.upper[g] - hi).abs() < tolerance,
                    "{mode} {label} identified_set[{g}]=[{}, {}], pinned [{lo}, {hi}]",
                    set.lower[g],
                    set.upper[g]
                );
            }
            assert!(
                matches!(result.response().unwrap().uncertainty, ResponseUncertainty::None),
                "{mode} {label}: no aggregate uncertainty without an aggregate"
            );
            assert!(
                result.diagnostics.iter().any(|diagnostic| diagnostic.code.as_ref()
                    == "estimate.response.graph_posterior.no_uncertainty_method"),
                "{mode} {label}: the withheld aggregate is disclosed"
            );
        }
    }
    // Frequentist InterventionResponse cheap/full: plugin-level refuters run on each
    // atom's own level, retained per atom.
    for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
        let result = Study::tabular(data.clone())
            .graph_posterior(known_truth_mixture_posterior(&weights))
            .query(CausalQuery::Response(level.clone()))
            .inference(InferenceMode::Frequentist)
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(pin["seed"].as_u64().unwrap()))
            .unwrap();
        assert!(!result.refutations.is_empty(), "{suite:?} must run plugin-level refuters");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "refute.response.graph_posterior.per_atom")
        );
    }
}

/// E-4: the static class-envelope response discloses
/// `estimate.envelope.response_posterior_not_mixed` only when per-completion
/// posterior uncertainty was actually dropped, not for a single completion.
#[test]
fn class_response_posterior_not_mixed_fires_only_when_uncertainty_is_dropped() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap();
    let data = known_truth_response_data(&expected["static_response"]);
    let (t, y, z) = (DenseNodeId::from_raw(0), DenseNodeId::from_raw(1), DenseNodeId::from_raw(2));
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    });
    let run = |undirected: bool| {
        let mut cpdag = antecedent_graph::Cpdag::with_variables(3);
        cpdag.insert_directed(z, y).unwrap();
        cpdag.insert_directed(t, y).unwrap();
        if undirected {
            cpdag.insert_undirected(z, t).unwrap();
        } else {
            cpdag.insert_directed(z, t).unwrap();
        }
        Study::tabular(data.clone())
            .graph(cpdag)
            .query(CausalQuery::Response(query.clone()))
            .inference(InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(128).prior_scale(1_000.0),
            ))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(4))
            .unwrap()
    };
    let fires = |result: &antecedent::StudyResult| {
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "estimate.envelope.response_posterior_not_mixed")
    };
    let single = run(false);
    assert!(
        !matches!(single.response().unwrap().uncertainty, ResponseUncertainty::None),
        "a single completion keeps its own posterior band"
    );
    assert!(!fires(&single), "nothing is omitted for a single completion");
    let multi = run(true);
    assert!(matches!(multi.response().unwrap().uncertainty, ResponseUncertainty::None));
    assert!(fires(&multi), "dropped per-completion bands must be disclosed");
}

/// `t`, `y`, `z1`, `z2` with `Y = 1 + 2T + 1.5·Z1 + 0.5·Z2 + e` and `T` driven
/// by both covariates; `valid[k](i)` marks `z{k+1}` observed at row `i`.
fn two_covariate_response_data(n: usize, valid: [&dyn Fn(usize) -> bool; 2]) -> TabularData {
    use antecedent_core::{CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet};
    use antecedent_data::{Float64Column, OwnedColumn, OwnedColumnarStorage, ValidityBitmap};
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "z1", "z2"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let (mut t, mut y, mut z1, mut z2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let a = (0.37 * i as f64).sin();
        let c = (0.23 * i as f64 + 1.0).cos();
        let tv = 0.6 * a + 0.4 * c + 0.5 * (0.91 * i as f64).sin();
        // A missing cell is both invalid in the bitmap and NaN in the buffer.
        z1.push(if valid[0](i) { a } else { f64::NAN });
        z2.push(if valid[1](i) { c } else { f64::NAN });
        t.push(tv);
        y.push(1.0 + 2.0 * tv + 1.5 * a + 0.5 * c + 0.3 * (1.7 * i as f64).cos());
    }
    let bitmap = |valid: &dyn Fn(usize) -> bool| {
        let mut bytes = vec![0u8; n.div_ceil(8)];
        for i in (0..n).filter(|&i| valid(i)) {
            bytes[i / 8] |= 1 << (i % 8);
        }
        let bitmap = ValidityBitmap::from_bytes(bytes, n).unwrap();
        for i in 0..n {
            assert_eq!(bitmap.is_valid(i), valid(i), "bitmap bit order");
        }
        bitmap
    };
    let columns = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(z1), bitmap(valid[0])).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(3), Arc::from(z2), bitmap(valid[1])).unwrap(),
        ),
    ];
    TabularData::new(OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap())
}

/// Two identified DAG atoms: `z1` confounds `t → y` in the first, `z2` in the second.
fn two_adjustment_posterior(weights: [f64; 2]) -> antecedent_discovery::GraphPosterior {
    use antecedent_discovery::adjacency_mask::set_edge;
    let first = set_edge(set_edge(set_edge(0, 4, 0, 1, true), 4, 2, 0, true), 4, 2, 1, true);
    let second = set_edge(set_edge(set_edge(0, 4, 0, 1, true), 4, 3, 0, true), 4, 3, 1, true);
    antecedent_discovery::GraphPosterior::from_atoms(
        4,
        weights.to_vec(),
        vec![first, second],
        vec![0.0; 16],
        vec![0.0; 16],
        antecedent_discovery::SamplingSummary {
            ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic(
                "two_adjustment_posterior",
            ),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

/// Atoms that adjust for different covariates (and so drop different complete-case
/// rows) name different estimands: each keeps its own independently fitted value and
/// no frozen-weight mean or joint-IF interval is formed across them.
#[test]
fn graph_posterior_response_different_adjustments_publish_atoms_not_a_mean() {
    let n = 160;
    let data = two_covariate_response_data(n, [&|i| i >= 12, &|i| i < n - 12]);
    let t = VariableId::from_raw(0);
    let y = VariableId::from_raw(1);
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: y,
        interventions: Arc::from([Intervention::set(t, Value::f64(0.25))]),
    });
    let options = ContinuousResponseOptions { confidence_level: 0.9, ..Default::default() };
    let weights = [0.55, 0.45];
    let result = Study::tabular(data.clone())
        .graph_posterior(two_adjustment_posterior(weights))
        .query(CausalQuery::Response(query.clone()))
        .inference(InferenceMode::Frequentist)
        .response_options(options.clone())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(9))
        .unwrap();

    // Independent per-atom fits with each atom's own adjustment set.
    let atoms: Vec<(f64, antecedent_estimate::ResponseInfluence)> = [2u32, 3]
        .iter()
        .map(|&z| {
            let mut est =
                antecedent_estimate::ContinuousResponseEstimator::new(vec![VariableId::from_raw(
                    z,
                )]);
            est.options = options.clone();
            let (response, scores) = est
                .estimate_identified_scored(
                    &data,
                    &query,
                    antecedent_core::IdentificationStatus::NonparametricallyIdentified,
                    antecedent_core::AssumptionSet::default(),
                )
                .unwrap();
            let ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) =
                response.estimate
            else {
                panic!("scalar atom response expected");
            };
            (value, scores.unwrap())
        })
        .collect();
    assert_eq!(atoms[0].1.row_index.len(), n - 12);
    assert_eq!(atoms[1].1.row_index.len(), n - 12);
    assert_ne!(atoms[0].1.row_index, atoms[1].1.row_index);
    let structural = result.structural_response.as_ref().unwrap();
    let published: Vec<f64> = structural
        .atoms
        .iter()
        .map(|atom| match atom.value.as_ref() {
            Some(ResponseValue::Scalar(v)) => *v,
            other => panic!("identified scalar atom expected, got {other:?}"),
        })
        .collect();
    for ((value, _), got) in atoms.iter().zip(&published) {
        assert!((value - got).abs() < 1e-12, "atom value {got} vs independent fit {value}");
    }

    // The atoms adjust for different covariates, so they name different estimands: no
    // mean and no joint-IF interval is published, and the atoms span the identified set.
    assert!(structural.conditional_on_identified.is_none());
    let set = structural.identified_set.as_ref().unwrap();
    let (low, high) = (atoms[0].0.min(atoms[1].0), atoms[0].0.max(atoms[1].0));
    assert!((set.lower[0] - low).abs() < 1e-12 && (set.upper[0] - high).abs() < 1e-12);
    assert!(matches!(result.response().unwrap().uncertainty, ResponseUncertainty::None));
    let codes: Vec<&str> = result.diagnostics.iter().map(|d| d.code.as_ref()).collect();
    assert!(codes.contains(&"estimate.response.graph_posterior.no_uncertainty_method"));
    assert!(!codes.contains(&"estimate.response.graph_posterior.joint_if_se"));
}

/// An identified atom whose estimation fails is unevaluable: its mass is
/// reported separately, the atom keeps its identification status, and the
/// result is graph-dependent rather than point-identified.
#[test]
fn graph_posterior_response_failed_atom_is_graph_dependent() {
    let n = 160;
    let data = two_covariate_response_data(n, [&|_| true, &|_| false]);
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.25))]),
    });
    let result = Study::tabular(data)
        .graph_posterior(two_adjustment_posterior([0.6, 0.4]))
        .query(CausalQuery::Response(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(4))
        .unwrap();
    let structural = result.structural_response.as_ref().unwrap();
    assert!((structural.identified_mass - 0.6).abs() < 1e-12);
    assert!((structural.unevaluable_mass - 0.4).abs() < 1e-12);
    assert!(structural.unidentified_mass.abs() < 1e-15);
    let failed = &structural.atoms[1];
    assert!(failed.value.is_none());
    assert_ne!(failed.status, antecedent_core::IdentificationStatus::NotIdentified);
    let graph_dependent = antecedent_core::IdentificationStatus::GraphDependent;
    assert_eq!(result.identification.status, graph_dependent);
    let response = result.response().unwrap();
    assert_eq!(response.identification_status, graph_dependent);
    assert!(
        matches!(response.estimate, ResponseIdentification::GraphDependent(_)),
        "{:?}",
        response.estimate
    );
}

struct CancelAfterIdentification {
    token: antecedent_core::CancellationToken,
}

impl antecedent_core::ProgressSink for CancelAfterIdentification {
    fn report(&self, _fraction: f64, stage: &str) {
        if stage == "identify.compute" {
            self.token.cancel();
        }
    }
}

/// A cancellation raised while the atoms are fitted ends the run as a cancellation; it is not
/// absorbed into unevaluable posterior mass.
#[test]
fn graph_posterior_response_cancellation_is_not_unevaluable_mass() {
    let data = two_covariate_response_data(160, [&|_| true, &|_| true]);
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.25))]),
    });
    let mut ctx = ExecutionContext::for_tests(5);
    let token = ctx.cancellation.clone();
    ctx.progress = Some(Arc::new(CancelAfterIdentification { token }));
    let outcome = Study::tabular(data)
        .graph_posterior(two_adjustment_posterior([0.6, 0.4]))
        .query(CausalQuery::Response(query))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx);
    match outcome {
        Err(antecedent::CausalError::Cancelled { .. }) => {}
        other => panic!(
            "a cancelled run must report cancellation, got {:?}",
            other.map(|r| r.structural_response.clone())
        ),
    }
}

/// The prepared handle does not refuse a several-coordinate level of a graph-posterior response:
/// each atom answers it with its own executor, and identification waits for the estimate.
#[test]
fn prepared_graph_posterior_response_answers_multi_coordinate_intervention_atom_by_atom() {
    let data = two_covariate_response_data(80, [&|_| true, &|_| true]);
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([
            Intervention::set(VariableId::from_raw(0), Value::f64(0.25)),
            Intervention::set(VariableId::from_raw(2), Value::f64(0.0)),
        ]),
    });
    let study = Study::tabular(data.clone())
        .graph_posterior(two_adjustment_posterior([0.5, 0.5]))
        .query(CausalQuery::Response(query))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(1);
    // A several-coordinate level is answered atom by atom through each atom's own executor, so
    // preparing it is not refused up front.
    let prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let mixture = result.structural_response.as_ref().expect("a structural mixture");
    assert_eq!(mixture.atoms.len(), 2);
    assert!((mixture.identified_mass - 1.0).abs() < 1e-12, "{}", mixture.identified_mass);
}

/// Graph posterior with twice as many distinct backdoor-identified atoms as the
/// default execution budget pays for, plus one reverse-causal (unidentified)
/// atom, all equally weighted.
fn interactive_budget_fixture() -> (TabularData, antecedent_discovery::GraphPosterior, usize) {
    use antecedent::analysis::INTERACTIVE_MAX_ENVELOPE_GRAPHS;
    use antecedent_discovery::adjacency_mask::set_edge;

    let n = 200;
    let wave = |i: usize, period: f64| (i as f64 / period).sin();
    let z: Vec<f64> = (0..n).map(|i| wave(i, 17.0)).collect();
    let covariates: Vec<Vec<f64>> =
        [5.0, 7.0, 9.0, 13.0].iter().map(|p| (0..n).map(|i| wave(i, *p)).collect()).collect();
    let treatment: Vec<f64> = (0..n).map(|i| z[i] + (i as f64 / 11.0).cos()).collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 2.0 * treatment[i]
                + 0.8 * z[i]
                + covariates.iter().map(|c| 0.2 * c[i]).sum::<f64>()
        })
        .collect();
    let data = TabularData::from_f64_columns([
        ("treatment", treatment.as_slice()),
        ("outcome", outcome.as_slice()),
        ("z", z.as_slice()),
        ("c1", covariates[0].as_slice()),
        ("c2", covariates[1].as_slice()),
        ("c3", covariates[2].as_slice()),
        ("c4", covariates[3].as_slice()),
    ])
    .unwrap();
    // T -> Y, an optional confounder Z -> {T, Y}, and any subset of four
    // outcome-only parents: 32 distinct backdoor-identified atoms (no
    // instrument or front-door candidates), past the default budget's count.
    let n_vars = 7;
    let mut masks: Vec<antecedent_discovery::AdjacencyMask> = (0u32..32)
        .map(|subset| {
            let mut mask = set_edge(0, n_vars, 0, 1, true);
            if subset & 1 != 0 {
                mask = set_edge(mask, n_vars, 2, 0, true);
                mask = set_edge(mask, n_vars, 2, 1, true);
            }
            for covariate in 0..4 {
                if subset & (2 << covariate) != 0 {
                    mask = set_edge(mask, n_vars, 3 + covariate, 1, true);
                }
            }
            mask
        })
        .collect();
    let n_identified = masks.len();
    assert!(n_identified >= 2 * INTERACTIVE_MAX_ENVELOPE_GRAPHS);
    // One reverse-causal Y -> T atom: structurally unidentified, never subsampled.
    masks.push(set_edge(0, n_vars, 1, 0, true));
    let weight = 1.0 / masks.len() as f64;
    let gp = antecedent_discovery::GraphPosterior::from_atoms(
        n_vars,
        vec![weight; masks.len()],
        masks,
        vec![0.0; n_vars * n_vars],
        vec![0.0; n_vars * n_vars],
        antecedent_discovery::SamplingSummary {
            ess: 32.0,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("test"),
            rejected_invalid: 0,
        },
    )
    .unwrap();
    (data, gp, n_identified)
}

const SUBSAMPLE_DIAGNOSTIC: &str = "estimate.envelope.interactive_subsample";

/// Interactive latency caps the graph-posterior response mixture at the same
/// stratified subsample as the graph-posterior ATE. Identified atoms left out
/// of the subsample are reported as subsampled-out mass: not unidentified, not
/// unevaluable, never renormalized away.
#[test]
fn interactive_graph_posterior_response_subsamples_like_the_ate_path() {
    use antecedent::analysis::interactive_admitted_envelope_atoms;

    let (data, gp, n_identified) = interactive_budget_fixture();
    let n_atoms = n_identified + 1;
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.25))]),
    });
    let ctx = ExecutionContext::for_tests(9);
    let run = |latency: antecedent::LatencyMode| {
        Study::tabular(data.clone())
            .graph_posterior(gp.clone())
            .query(CausalQuery::Response(query.clone()))
            .inference(InferenceMode::Frequentist)
            .latency_mode(latency)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap()
    };
    let unidentified = 1.0 / n_atoms as f64;
    let full = run(antecedent::LatencyMode::Standard);
    assert!(full.diagnostics.iter().all(|d| d.code.as_ref() != SUBSAMPLE_DIAGNOSTIC));
    let full_mix = full.structural_response.as_ref().unwrap();
    assert!((full_mix.unidentified_mass - unidentified).abs() < 1e-12);
    assert!(full_mix.subsampled_out_mass.abs() < 1e-12);

    let interactive = run(antecedent::LatencyMode::Interactive);
    assert!(
        interactive.diagnostics.iter().any(|d| d.code.as_ref() == SUBSAMPLE_DIAGNOSTIC),
        "the subsample is disclosed"
    );
    let admitted = interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes());
    let dropped = n_identified - admitted;
    let mix = interactive.structural_response.as_ref().unwrap();
    let evaluated = mix.atoms.iter().filter(|atom| atom.value.is_some()).count();
    assert_eq!(evaluated, admitted);
    // Dropped atoms are identified but carry no value; the reverse-causal atom
    // is the only NotIdentified one, exactly as in the Standard run.
    let not_identified = mix
        .atoms
        .iter()
        .filter(|atom| atom.status == antecedent_core::IdentificationStatus::NotIdentified)
        .count();
    assert_eq!(not_identified, 1);
    let skipped = mix
        .atoms
        .iter()
        .filter(|atom| {
            atom.value.is_none()
                && atom.status != antecedent_core::IdentificationStatus::NotIdentified
        })
        .count();
    assert_eq!(skipped, dropped);
    assert!((mix.unidentified_mass - unidentified).abs() < 1e-12, "{}", mix.unidentified_mass);
    assert!(mix.unevaluable_mass.abs() < 1e-12);
    assert!(
        (mix.subsampled_out_mass - dropped as f64 / n_atoms as f64).abs() < 1e-12,
        "{}",
        mix.subsampled_out_mass
    );
    assert!(
        (mix.identified_mass
            + mix.unidentified_mass
            + mix.unevaluable_mass
            + mix.subsampled_out_mass
            - 1.0)
            .abs()
            < 1e-9
    );
    assert_eq!(
        interactive.identification.status,
        antecedent_core::IdentificationStatus::GraphDependent
    );
}

/// The graph-posterior ATE reports atoms the Interactive subsample dropped as subsampled-out
/// mass, separate from structural unidentified mass, and stays graph-dependent: under
/// Frequentist inference through its envelope diagnostic, and under Bayesian inference as
/// posterior subsampled-out mass that the posterior artifact carries.
#[test]
#[allow(clippy::too_many_lines, reason = "one scenario compared across both inference modes")]
fn interactive_graph_posterior_ate_reports_subsampled_out_mass_separately() {
    use antecedent::analysis::interactive_admitted_envelope_atoms;

    // Frequentist inference.
    {
        let (data, gp, n_identified) = interactive_budget_fixture();
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let ctx = ExecutionContext::for_tests(9);
        let run = |latency: antecedent::LatencyMode| {
            Study::tabular(data.clone())
                .graph_posterior(gp.clone())
                .query(query.clone())
                .inference(InferenceMode::Frequentist)
                .latency_mode(latency)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap()
        };
        let envelope_masses = |result: &antecedent::StudyResult| {
            let message = &result
                .diagnostics
                .iter()
                .find(|d| d.code.as_ref() == "estimate.graph_posterior.envelope")
                .expect("envelope diagnostic")
                .message;
            let field = |name: &str| -> f64 {
                let tail = message.split(&format!(" {name}=")).nth(1).expect(name);
                tail.split([',', ' ']).next().unwrap().parse().unwrap()
            };
            (field("unidentified_mass"), field("subsampled_out_mass"))
        };
        let unidentified = 1.0 / (n_identified + 1) as f64;

        let full = run(antecedent::LatencyMode::Standard);
        let (full_unidentified, full_dropped) = envelope_masses(&full);
        assert!((full_unidentified - unidentified).abs() < 1e-12);
        assert!(full_dropped.abs() < 1e-12);

        let interactive = run(antecedent::LatencyMode::Interactive);
        assert!(interactive.diagnostics.iter().any(|d| d.code.as_ref() == SUBSAMPLE_DIAGNOSTIC));
        let (interactive_unidentified, dropped_mass) = envelope_masses(&interactive);
        let admitted = interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes());
        let dropped = n_identified - admitted;
        assert!(
            (interactive_unidentified - unidentified).abs() < 1e-12,
            "dropped atoms must not be reported as unidentified: {interactive_unidentified}"
        );
        assert!((dropped_mass - dropped as f64 / (n_identified + 1) as f64).abs() < 1e-12);
        assert_eq!(
            interactive.identification.status,
            antecedent_core::IdentificationStatus::GraphDependent
        );
    }

    // Bayesian inference.
    {
        let (data, gp, n_identified) = interactive_budget_fixture();
        let n_atoms = n_identified + 1;
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let ctx = ExecutionContext::for_tests(9);
        let run = |latency: antecedent::LatencyMode| {
            Study::tabular(data.clone())
                .graph_posterior(gp.clone())
                .query(query.clone())
                .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
                .latency_mode(latency)
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap()
        };
        let unidentified = 1.0 / n_atoms as f64;

        let full = run(antecedent::LatencyMode::Standard);
        assert!(full.diagnostics.iter().all(|d| d.code.as_ref() != SUBSAMPLE_DIAGNOSTIC));
        let full_post = full.posterior.as_ref().unwrap();
        assert!((full_post.unidentified_mass - unidentified).abs() < 1e-12);
        assert!(full_post.subsampled_out_mass.abs() < 1e-12);

        let interactive = run(antecedent::LatencyMode::Interactive);
        let note = interactive
            .diagnostics
            .iter()
            .find(|d| d.code.as_ref() == SUBSAMPLE_DIAGNOSTIC)
            .expect("subsample diagnostic");
        assert!(note.message.contains("reported as subsampled_out_mass"), "{}", note.message);
        assert!(
            note.message.contains(&format!(
                "admitted_identified={}",
                interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes())
            )),
            "{}",
            note.message
        );
        assert!(!note.message.contains("folds"), "{}", note.message);
        let post = interactive.posterior.as_ref().unwrap();
        let admitted = interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes());
        let dropped = n_identified - admitted;
        assert!(
            (post.unidentified_mass - unidentified).abs() < 1e-12,
            "dropped atoms must not be reported as unidentified: {}",
            post.unidentified_mass
        );
        assert!(
            (post.subsampled_out_mass - dropped as f64 / n_atoms as f64).abs() < 1e-12,
            "{}",
            post.subsampled_out_mass
        );
        let mixed = admitted as f64 / n_atoms as f64;
        assert!((mixed + post.unidentified_mass + post.subsampled_out_mass - 1.0).abs() < 1e-12);
        assert_eq!(post.identification, antecedent_core::IdentificationStatus::GraphDependent);
        let envelope = interactive
            .diagnostics
            .iter()
            .find(|d| d.code.as_ref() == "estimate.graph_posterior.envelope")
            .expect("envelope diagnostic");
        assert!(
            envelope.message.contains(&format!("subsampled_out_mass={}", post.subsampled_out_mass)),
            "{}",
            envelope.message
        );

        // The posterior artifact carries the split.
        let bytes = antecedent_io::encode_causal_posterior_bytes(post, "subsampled").unwrap();
        let (wire, _) = antecedent_io::decode_causal_posterior_bytes(&bytes).unwrap();
        assert!((wire.subsampled_out_mass - post.subsampled_out_mass).abs() < f64::EPSILON);
        assert!((wire.unidentified_mass - post.unidentified_mass).abs() < f64::EPSILON);
        // The result's status follows the posterior's: uncovered mass of either
        // kind leaves the mixture graph-dependent, at every tier.
        for result in [&full, &interactive] {
            assert_eq!(
                result.identification.status,
                antecedent_core::IdentificationStatus::GraphDependent
            );
        }
    }
}

/// CPDAG whose Markov equivalence class has more completions than the default
/// execution budget pays for: an undirected star centred on the treatment, with
/// the outcome and seventeen covariates as leaves (one completion per root).
fn interactive_star_cpdag_fixture() -> (TabularData, antecedent_graph::Cpdag) {
    let n = 200_usize;
    let n_leaves = 17_u32;
    let wave = |i: usize, period: f64| (i as f64 / period).sin();
    let leaves: Vec<Vec<f64>> = (0..n_leaves)
        .map(|k| (0..n).map(|i| wave(i, 3.0 + f64::from(k) * 1.7)).collect())
        .collect();
    let noise = |i: usize, salt: usize| ((i * 7919 + salt * 104_729) % 101) as f64 / 101.0 - 0.5;
    let treatment: Vec<f64> =
        (0..n).map(|i| 0.3 * leaves[0][i] + 0.2 * leaves[1][i] + 0.5 * noise(i, 1)).collect();
    let outcome: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * treatment[i] + 0.3 * noise(i, 2)).collect();
    let names: Vec<String> = (0..n_leaves).map(|k| format!("l{k}")).collect();
    let mut columns: Vec<(&str, &[f64])> =
        vec![("treatment", treatment.as_slice()), ("outcome", outcome.as_slice())];
    for (name, values) in names.iter().zip(&leaves) {
        columns.push((name.as_str(), values.as_slice()));
    }
    let data = TabularData::from_f64_columns(columns).unwrap();
    let n_vars = 2 + n_leaves;
    let mut cpdag = antecedent_graph::Cpdag::with_variables(n_vars);
    let centre = DenseNodeId::from_raw(0);
    for leaf in 1..n_vars {
        cpdag.insert_undirected(centre, DenseNodeId::from_raw(leaf)).unwrap();
    }
    (data, cpdag)
}

/// The Bayesian CPDAG class envelope at Interactive latency reports the
/// completions its subsample skipped as subsampled-out mass, keeps
/// unidentified mass at the full class's share, and stays graph-dependent.
#[test]
fn interactive_bayesian_cpdag_envelope_reports_subsampled_out_mass_separately() {
    use antecedent::analysis::interactive_admitted_envelope_atoms;

    let (data, cpdag) = interactive_star_cpdag_fixture();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let ctx = ExecutionContext::for_tests(5);
    let run = |latency: antecedent::LatencyMode| {
        Study::tabular(data.clone())
            .graph(cpdag.clone())
            .query(query.clone())
            .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
            .latency_mode(latency)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap()
    };
    let class_masses = |result: &antecedent::StudyResult| {
        let message = &result
            .diagnostics
            .iter()
            .find(|d| d.code.as_ref() == "identify.cpdag.envelope")
            .expect("class envelope diagnostic")
            .message;
        let field = |name: &str| -> f64 {
            let tail = message.split(&format!(" {name}=")).nth(1).expect(name);
            tail.split([',', ' ']).next().unwrap().parse().unwrap()
        };
        let cases = message.split("cases=").nth(1).unwrap().trim().parse::<usize>().unwrap();
        (field("identified_mass"), field("unidentified_mass"), cases)
    };

    let full = run(antecedent::LatencyMode::Standard);
    assert!(full.diagnostics.iter().all(|d| d.code.as_ref() != SUBSAMPLE_DIAGNOSTIC));
    let (identified_weight, unidentified_weight, cases) = class_masses(&full);
    let total = identified_weight + unidentified_weight;
    let unidentified = unidentified_weight / total;
    let full_post = full.posterior.as_ref().unwrap();
    assert!((full_post.unidentified_mass - unidentified).abs() < 1e-12);
    assert!(full_post.subsampled_out_mass.abs() < 1e-12);

    let interactive = run(antecedent::LatencyMode::Interactive);
    let note = interactive
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == SUBSAMPLE_DIAGNOSTIC)
        .expect("subsample diagnostic");
    assert!(note.message.contains("reported as subsampled_out_mass"), "{}", note.message);
    let post = interactive.posterior.as_ref().unwrap();
    // Every completion carries equal enumeration weight.
    let n_identified = (0..=cases)
        .find(|k| (*k as f64 / cases as f64 - identified_weight / total).abs() < 1e-9)
        .expect("equal completion weights");
    let admitted = interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes());
    assert!(n_identified > admitted, "{n_identified} identified completions, {admitted} admitted");
    let dropped = n_identified - admitted;
    assert!(note.message.contains(&format!("subsampled_out_atoms={dropped}")), "{}", note.message);
    assert!(note.message.contains(&format!("admitted_identified={admitted}")), "{}", note.message);
    assert!(
        (post.unidentified_mass - unidentified).abs() < 1e-12,
        "skipped completions must not be reported as unidentified: {}",
        post.unidentified_mass
    );
    assert!(
        (post.subsampled_out_mass - dropped as f64 / cases as f64).abs() < 1e-12,
        "{}",
        post.subsampled_out_mass
    );
    let mixed = admitted as f64 / cases as f64;
    assert!((mixed + post.unidentified_mass + post.subsampled_out_mass - 1.0).abs() < 1e-12);
    assert_eq!(post.identification, antecedent_core::IdentificationStatus::GraphDependent);
    let envelope = interactive
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == "estimate.cpdag.envelope")
        .expect("envelope mass diagnostic");
    assert!(
        envelope.message.contains(&format!("subsampled_out_mass={}", post.subsampled_out_mass)),
        "{}",
        envelope.message
    );
    assert_eq!(
        interactive.identification.status,
        antecedent_core::IdentificationStatus::GraphDependent
    );
}

/// A posterior past the default budget admits more atoms when the pool pays for
/// them, and names that count. A pool that cannot pay for one atom stops with a
/// memory receipt and does not fit a smaller substitute.
#[test]
fn interactive_graph_posterior_reports_the_count_the_budget_admitted() {
    use antecedent::analysis::{
        INTERACTIVE_ENVELOPE_ATOM_BYTES, INTERACTIVE_MAX_ENVELOPE_GRAPHS,
        interactive_admitted_envelope_atoms,
    };

    let (data, gp, n_identified) = interactive_budget_fixture();
    let extra = INTERACTIVE_MAX_ENVELOPE_GRAPHS + 4;
    assert!(n_identified > extra);
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: VariableId::from_raw(1),
        interventions: Arc::from([Intervention::set(VariableId::from_raw(0), Value::f64(0.25))]),
    });
    let run = |ctx: &ExecutionContext| {
        Study::tabular(data.clone())
            .graph_posterior(gp.clone())
            .query(CausalQuery::Response(query.clone()))
            .inference(InferenceMode::Frequentist)
            .latency_mode(antecedent::LatencyMode::Interactive)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(ctx)
    };
    let paid = u64::try_from(extra).expect("atom count") * INTERACTIVE_ENVELOPE_ATOM_BYTES;
    let ctx = ExecutionContext::for_tests(9).with_memory_limit(Some(paid));
    let admitted = interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes());
    assert_eq!(admitted, extra);
    let interactive = run(&ctx).unwrap();
    let note = interactive
        .diagnostics
        .iter()
        .find(|d| d.code.as_ref() == SUBSAMPLE_DIAGNOSTIC)
        .expect("subsample diagnostic");
    let dropped = n_identified - admitted;
    assert!(note.message.contains(&format!("admitted_identified={admitted}")), "{}", note.message);
    assert!(note.message.contains(&format!("subsampled_out_atoms={dropped}")), "{}", note.message);
    let mix = interactive.structural_response.as_ref().unwrap();
    let evaluated = mix.atoms.iter().filter(|atom| atom.value.is_some()).count();
    assert_eq!(evaluated, admitted);
    assert!(
        (mix.subsampled_out_mass - dropped as f64 / (n_identified + 1) as f64).abs() < 1e-12,
        "{}",
        mix.subsampled_out_mass
    );

    let tight =
        ExecutionContext::for_tests(9).with_memory_limit(Some(INTERACTIVE_ENVELOPE_ATOM_BYTES - 1));
    let message = run(&tight).unwrap_err().to_string();
    assert!(message.contains("search.memory"), "{message}");
    assert!(message.contains("not entered"), "{message}");
    assert!(message.contains("interactive envelope atoms were not entered"), "{message}");
}
