//! Numeric pins for supported PAG and ADMG ATE cells.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, EstimatorId, IdentifierId, InferenceMode, PreparedStudy, RefuteSuite, Study,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention,
    InterventionalDistributionQuery, ResponseFunctional, ResponseIdentification, ResponseQuery,
    ResponseValue, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_validate::PredictiveCheckKind;

fn admg_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap()
}

fn expand_contingency(pin: &serde_json::Value) -> TabularData {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            let value = cell[*name].as_f64().unwrap();
            values[i].extend(std::iter::repeat_n(value, count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(columns: &[&str], name: &str) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap())
}

fn admg_from_pin(pin: &serde_json::Value) -> Admg {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut admg = Admg::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        admg.insert_directed(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        admg.insert_bidirected(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    admg
}

fn query_from_pin(pin: &serde_json::Value) -> AverageEffectQuery {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let treatment = node(&columns, pin["query"]["treatment"].as_str().unwrap());
    let outcome = node(&columns, pin["query"]["outcome"].as_str().unwrap());
    AverageEffectQuery::with_levels(
        VariableId::from_raw(treatment.raw()),
        VariableId::from_raw(outcome.raw()),
        pin["query"]["control_level"].as_f64().unwrap(),
        pin["query"]["active_level"].as_f64().unwrap(),
    )
}

/// Records every progress label so a test can prove identification was
/// computed exactly where the contract says (fresh run, prepare) and never on
/// a prepared estimate or refresh click.
#[derive(Default)]
struct RecordingProgress(std::sync::Mutex<Vec<String>>);

impl antecedent_core::ProgressSink for RecordingProgress {
    fn report(&self, _fraction: f64, stage: &str) {
        self.0.lock().unwrap().push(stage.to_owned());
    }
}

fn recording_ctx(seed: u64) -> (ExecutionContext, Arc<RecordingProgress>) {
    let sink = Arc::new(RecordingProgress::default());
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.progress = Some(Arc::clone(&sink) as Arc<dyn antecedent_core::ProgressSink>);
    (ctx, sink)
}

fn identify_computations(sink: &RecordingProgress) -> usize {
    sink.0.lock().unwrap().iter().filter(|stage| stage.as_str() == "identify.compute").count()
}

fn cached_count(result: &antecedent::StudyResult) -> usize {
    result.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count()
}

fn assert_validation_presence(
    result: &antecedent::StudyResult,
    suite: RefuteSuite,
    bayesian: bool,
) {
    match suite {
        RefuteSuite::None => {
            assert!(result.refutations.is_empty(), "validation none must emit no reports");
            assert!(result.predictive_checks.is_empty(), "validation none must not run PPC");
        }
        RefuteSuite::Cheap | RefuteSuite::PlaceboAndRcc | RefuteSuite::Full => {
            assert!(!result.refutations.is_empty(), "{suite:?} must execute a refuter");
            if bayesian {
                assert!(
                    result.predictive_checks.iter().any(|c| c.kind == PredictiveCheckKind::Prior),
                    "{suite:?} must attach prior PPC"
                );
                assert!(
                    result
                        .predictive_checks
                        .iter()
                        .any(|c| c.kind == PredictiveCheckKind::Posterior),
                    "{suite:?} must attach posterior PPC"
                );
            }
        }
    }
}

fn assert_prepared_reuse(
    fresh: &antecedent::StudyResult,
    click: &antecedent::StudyResult,
    refreshed: &antecedent::StudyResult,
    expected: f64,
    tolerance: f64,
) {
    assert!((click.estimate().as_effect().unwrap().ate - expected).abs() < tolerance);
    assert!((fresh.estimate().as_effect().unwrap().ate - expected).abs() < tolerance);
    assert!((refreshed.estimate().as_effect().unwrap().ate - expected).abs() < tolerance);
    assert!(
        (click.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert!(
        (refreshed.estimate().as_effect().unwrap().ate - click.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert_eq!(click.support_status().unwrap().as_str(), "supported");
    assert_eq!(cached_count(fresh), 0);
    assert_eq!(cached_count(click), 1);
    assert_eq!(cached_count(refreshed), 1, "same-schema refresh must reuse identification");
}

fn run_prepared(
    study: &Study,
    data: &TabularData,
    seed: u64,
    expected_identifier: &str,
    expected_estimator: &str,
) -> (antecedent::StudyResult, antecedent::StudyResult, antecedent::StudyResult) {
    let (ctx, sink) = recording_ctx(seed);
    let fresh = study.clone().run(&ctx).unwrap();
    assert_eq!(identify_computations(&sink), 1, "a fresh run identifies exactly once");
    let mut prepared: PreparedStudy = study.prepare(&ctx).unwrap();
    assert_eq!(identify_computations(&sink), 2, "prepare identifies exactly once");
    assert_eq!(
        prepared.plan().logical.record.identifier.as_deref(),
        Some(expected_identifier),
        "prepared plan must record the pinned identifier"
    );
    assert_eq!(
        prepared.plan().logical.record.estimator.as_deref(),
        Some(expected_estimator),
        "prepared plan must record the pinned estimator"
    );
    let click = prepared.estimate(data, &ctx).unwrap();
    let refreshed = rebind_estimate(&mut prepared, data.clone(), &ctx).unwrap();
    assert_eq!(
        identify_computations(&sink),
        2,
        "estimate and refresh clicks must reuse the prepared identification"
    );
    (fresh, click, refreshed)
}

/// Independent check previously cited by the claim of matrix
/// `AverageEffect/Admg/accepted/Frequentist/cheap`, matrix
/// `AverageEffect/Admg/accepted/Frequentist/full`, matrix
/// `AverageEffect/Admg/accepted/Frequentist/none`, matrix
/// `AverageEffect/Admg/explicit/Frequentist/cheap`, matrix
/// `AverageEffect/Admg/explicit/Frequentist/full`, matrix
/// `AverageEffect/Admg/explicit/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn admg_frontdoor_functional_effect_numeric_pin() {
    let pin = admg_pin();
    let data = expand_contingency(&pin);
    let admg = admg_from_pin(&pin);
    let query = query_from_pin(&pin);
    let identifier = pin["identification"]["identifier"].as_str().unwrap();
    let estimator = pin["frequentist"]["estimator"].as_str().unwrap();
    let expected = pin["frequentist"]["expected_ate"].as_f64().unwrap();
    let tolerance = pin["frequentist"]["absolute_tolerance"].as_f64().unwrap();
    assert_eq!(pin["identification"]["status"], "NonparametricallyIdentified");

    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let mut builder = Study::tabular(data.clone());
            builder = if accepted {
                builder.graph(AcceptedGraph::from(admg.clone()))
            } else {
                builder.graph(admg.clone())
            };
            let study =
                builder.query(query.clone()).refute(suite).bootstrap_replicates(0).build().unwrap();
            let (fresh, click, refreshed) = run_prepared(&study, &data, 1, identifier, estimator);
            assert_eq!(format!("{:?}", fresh.identification.status), "NonparametricallyIdentified");
            for result in [&fresh, &click, &refreshed] {
                assert_validation_presence(result, suite, false);
                assert!(result.posterior.is_none());
            }
            assert_prepared_reuse(&fresh, &click, &refreshed, expected, tolerance);
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = fresh.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
        }
    }
}

/// The point-identified response value; any other response shape is a failure, not a value
/// to be replaced by the scalar `estimate.ate` (which would compare the wrong quantity).
fn response_mean(result: &antecedent::StudyResult) -> f64 {
    let response = result.response().expect("response payload");
    let value = match &response.estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(v)) => *v,
        ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) => mean[0],
        other => panic!("expected a point-identified response, got {other:?}"),
    };
    assert!(value.is_finite(), "response mean {value} is not finite");
    value
}

fn surface_means(result: &antecedent::StudyResult) -> Vec<f64> {
    let response = result.response().expect("response payload");
    match &response.estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Surface { mean, .. }) => {
            mean.to_vec()
        }
        other => panic!("expected a point-identified surface, got {other:?}"),
    }
}

/// Bidirected front-door ADMG: `InterventionResponse` / `ResponseCurve` means at
/// do(T=0) and do(T=1) match the supported `InterventionalDistribution` / ATE
/// functional on the same graph.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for admg frontdoor response pins against distribution"
)]
fn admg_frontdoor_response_pins_against_distribution() {
    let pin = admg_pin();
    let data = expand_contingency(&pin);
    let admg = admg_from_pin(&pin);
    let query = query_from_pin(&pin);
    let expected_ate = pin["frequentist"]["expected_ate"].as_f64().unwrap();
    let tolerance = pin["frequentist"]["absolute_tolerance"].as_f64().unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let t = query.treatment;
    let y = query.outcome;

    let ate = Study::tabular(data.clone())
        .graph(admg.clone())
        .query(query.clone())
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalEffect)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    assert!((ate.estimate().as_effect().unwrap().ate - expected_ate).abs() < tolerance);
    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = ate.unit() {
        antecedent::evidence_unit!("matrix", &unit.record_id());
    }

    let mut dist_means = Vec::new();
    let mut ir_means = Vec::new();
    for level in [0.0, 1.0] {
        let dist_query =
            InterventionalDistributionQuery::new(y, [Intervention::set(t, Value::f64(level))]);
        let dist = Study::tabular(data.clone())
            .graph(admg.clone())
            .query(CausalQuery::Distribution(dist_query))
            .identifier(IdentifierId::GeneralId)
            .estimator(EstimatorId::FunctionalDistribution)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        let dist_mean = dist.distribution().expect("distribution").mean;
        dist_means.push(dist_mean);
        if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = dist.unit() {
            antecedent::evidence_unit!("matrix", &unit.record_id());
        }

        let ir = ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: y,
            interventions: Arc::from([Intervention::set(t, Value::f64(level))]),
        });
        for accepted in [false, true] {
            for bayesian in [false, true] {
                let mut builder = Study::tabular(data.clone());
                builder = if accepted {
                    builder.graph(AcceptedGraph::from(admg.clone()))
                } else {
                    builder.graph(admg.clone())
                };
                let study = builder
                    .query(CausalQuery::Response(ir.clone()))
                    .identifier(IdentifierId::GeneralId)
                    .estimator(EstimatorId::FunctionalEffect)
                    .inference(if bayesian {
                        InferenceMode::Bayesian(antecedent::BayesianConfig::conjugate().n_draws(64))
                    } else {
                        InferenceMode::Frequentist
                    })
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(0)
                    .build()
                    .unwrap();
                let (fresh, click, _) = run_prepared(
                    &study,
                    &data,
                    1,
                    IdentifierId::GeneralId.as_str(),
                    EstimatorId::FunctionalEffect.as_str(),
                );
                for result in [&fresh, &click] {
                    assert!(
                        result
                            .diagnostics
                            .iter()
                            .any(|d| d.code.as_ref() == "identify.response.general_id"),
                        "accepted={accepted} bayesian={bayesian} level={level}"
                    );
                    let mean = response_mean(result);
                    let bound = if bayesian { 0.015 } else { 1e-9 };
                    assert!(
                        (mean - dist_mean).abs() < bound,
                        "IR mean {mean} != dist {dist_mean} at do(T={level}) accepted={accepted} bayesian={bayesian}"
                    );
                    if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                        antecedent::evidence_unit!("matrix", &unit.record_id());
                    }
                }
                if !bayesian && !accepted {
                    ir_means.push(response_mean(&fresh));
                }
            }
        }
    }
    // The levels themselves, not only their difference: the front-door adjustment on the
    // eight-cell table, in exact rationals, gives E[Y | do(T=0)] = 0.314 and
    // E[Y | do(T=1)] = 0.596 (difference 0.282). A product shift common to both levels would
    // leave the difference, and the cross-check against the distribution route, unchanged.
    for (mean, truth) in dist_means.iter().zip([0.314, 0.596]) {
        assert!((mean - truth).abs() < 1e-9, "distribution mean {mean} vs exact {truth}");
    }
    for (mean, truth) in ir_means.iter().zip([0.314, 0.596]) {
        assert!((mean - truth).abs() < 1e-9, "response mean {mean} vs exact {truth}");
    }
    assert!(((ir_means[1] - ir_means[0]) - expected_ate).abs() < tolerance);
    assert!(((dist_means[1] - dist_means[0]) - expected_ate).abs() < tolerance);

    let curve = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: y,
        treatment: ContinuousDomain::new(t, GridSpec::Values(Arc::from([0.0, 1.0]))),
    });
    for accepted in [false, true] {
        for bayesian in [false, true] {
            let mut builder = Study::tabular(data.clone());
            builder = if accepted {
                builder.graph(AcceptedGraph::from(admg.clone()))
            } else {
                builder.graph(admg.clone())
            };
            let curve_result = builder
                .query(CausalQuery::Response(curve.clone()))
                .identifier(IdentifierId::GeneralId)
                .estimator(EstimatorId::FunctionalEffect)
                .inference(if bayesian {
                    InferenceMode::Bayesian(antecedent::BayesianConfig::conjugate().n_draws(64))
                } else {
                    InferenceMode::Frequentist
                })
                .refute(RefuteSuite::None)
                .bootstrap_replicates(0)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap();
            let means = surface_means(&curve_result);
            let bound = if bayesian { 0.015 } else { 1e-9 };
            assert_eq!(means.len(), 2);
            for (mean, dist_mean) in means.iter().zip(&dist_means) {
                assert!(
                    (mean - dist_mean).abs() < bound,
                    "curve mean {mean} != dist {dist_mean} accepted={accepted} bayesian={bayesian}"
                );
            }
            if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = curve_result.unit() {
                antecedent::evidence_unit!("matrix", &unit.record_id());
            }
        }
    }
}

/// Bind `data` on a new branch, materialize and estimate it, then adopt the branch as the handle.
/// A failure leaves the handle unchanged, as the immutable lifecycle does.
fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: antecedent_data::TabularData,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}
