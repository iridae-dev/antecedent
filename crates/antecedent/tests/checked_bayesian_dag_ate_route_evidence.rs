//! Builder-independent evidence for the Bayesian DAG mean ATE operation.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::too_many_lines, reason = "one loop covers every supported coordinate")]

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, StructureSource, Study,
};
use antecedent_contract::SlotAvailability;
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::replay_analysis_result;
use antecedent_prob::BayesLikelihood;

#[path = "fixtures_common/mod.rs"]
mod common;

use common::fixtures::confounded_scm;

#[test]
fn bayesian_dag_ate_retains_proof_prior_validation_and_draws_across_refresh() {
    let ctx = ExecutionContext::for_tests(271);
    let (data, graph, query) = confounded_scm(512, 271);
    for accepted in [false, true] {
        for (label, suite) in [
            ("none", RefuteSuite::None),
            ("cheap", RefuteSuite::Cheap),
            ("full", RefuteSuite::Full),
        ] {
            let config = BayesianConfig::conjugate().n_draws(96).prior_scale(30.0);
            let base = Study::tabular(data.clone())
                .query(query.clone())
                .estimator(EstimatorId::BayesianGcomp)
                .inference(InferenceMode::Bayesian(config.clone()))
                .refute(suite);
            let builder = if accepted {
                base.graph(AcceptedGraph::from(graph.clone()))
            } else {
                base.graph(graph.clone())
            };
            let study = builder.clone().build().unwrap();
            let one_shot = if !accepted && suite == RefuteSuite::None {
                Some(study.run(&ctx).unwrap())
            } else {
                None
            };
            let mut prepared = study.prepare(&ctx).unwrap();
            drop(builder);
            drop(study);

            let coordinate = format!(
                "AverageEffect:Dag:{}:Bayesian:{label}",
                if accepted { "accepted" } else { "explicit" }
            );
            assert_eq!(prepared.support_status(), Some(antecedent::CellStatus::Supported));
            assert_eq!(
                prepared.structure_source(),
                if accepted { StructureSource::Accepted } else { StructureSource::Explicit }
            );
            let contract = prepared.contract().unwrap();
            match &contract.reasoning.support {
                SlotAvailability::Available(slot) => {
                    assert_eq!(slot.matrix_coordinate.as_deref(), Some(coordinate.as_str()));
                }
                other => panic!("{coordinate}: support was not available: {other:?}"),
            }
            let RetainedOperation::BayesianGcomp { operation: plan, validation } =
                prepared.retained_operation()
            else {
                panic!("retained Bayesian DAG operation")
            };
            assert_eq!(validation, suite);
            assert_eq!(plan.query(), &query);
            assert_eq!(plan.identification().average_effect(), Some(&query));
            assert!(
                plan.identification()
                    .estimands
                    .iter()
                    .any(|candidate| { candidate.functional == plan.estimand().functional })
            );
            assert_eq!(plan.inference(), &InferenceMode::Bayesian(config));
            assert_eq!(prepared.plan().logical.record.estimator.as_deref(), Some("bayesian.gcomp"));

            let result = prepared.estimate(&data, &ctx).unwrap();
            if let Some(one_shot) = one_shot {
                assert!(
                    one_shot.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
                    "one-shot DAG Bayesian path must execute the retained proof"
                );
                assert_eq!(
                    one_shot.estimate().as_effect().unwrap().ate.to_bits(),
                    result.estimate().as_effect().unwrap().ate.to_bits()
                );
            }
            // The independent fixture is y = 2*t + z + noise under a complete
            // back-door graph. The posterior must estimate the known effect.
            assert!(
                (result.estimate().as_effect().unwrap().ate - 2.0).abs() < 0.08, // observed 0.040
                "{coordinate}: {}",
                result.estimate().as_effect().unwrap().ate
            );
            assert_eq!(result.posterior.as_ref().unwrap().draws.n_draws, 96);
            assert_eq!(
                result.posterior.as_ref().unwrap().diagnostics.backend_id.as_ref(),
                "conjugate_gaussian"
            );
            assert!(result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
            if suite != RefuteSuite::None {
                assert!(!result.predictive_checks.is_empty(), "{coordinate}: missing PPC");
            }
            if suite == RefuteSuite::Full {
                assert!(
                    result.posterior.as_ref().unwrap().prior_sensitivity.is_some(),
                    "{coordinate}: missing prior-sensitivity grid"
                );
            }
            let refreshed = rebind_estimate(&mut prepared, data.clone(), &ctx).unwrap();
            assert_eq!(
                refreshed.estimate().as_effect().unwrap().ate.to_bits(),
                result.estimate().as_effect().unwrap().ate.to_bits()
            );
            let RetainedOperation::BayesianGcomp { operation, .. } = prepared.retained_operation()
            else {
                panic!("retained Bayesian DAG operation after refresh")
            };
            assert_eq!(operation.query(), &query);

            let artifact = prepared
                .encode_contracted_result(
                    &refreshed,
                    &format!("checked-bayesian-dag-{label}"),
                    &ctx,
                )
                .unwrap();
            let consumed = replay_analysis_result(&artifact).unwrap();
            assert!(consumed.acceptance.unresolved.iter().any(|reason| {
                reason.as_ref() == "dependencies.checked_bayesian_dag_ate_operation"
            }));
            assert!(!consumed.acceptance.accepts_as_replayed_program());
        }
    }
}

fn non_gaussian_data() -> (TabularData, Dag, AverageEffectQuery) {
    let mut treatment = Vec::new();
    let mut outcome = Vec::new();
    let mut confounder = Vec::new();
    for i in 0..600usize {
        let z = (i % 10) as f64 / 10.0;
        let t = f64::from((i * 13 % 17) < 9);
        treatment.push(t);
        confounder.push(z);
        outcome.push(f64::from((i * 19 % 29) as f64 / 29.0 < 1.0 / (1.0 + (0.3 - t - z).exp())));
    }
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", confounder.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (data, graph, query)
}

#[test]
fn bayesian_dag_ate_keeps_non_gaussian_likelihood_on_outcome_scale() {
    let (data, graph, query) = non_gaussian_data();
    let ctx = ExecutionContext::for_tests(91);
    for likelihood in [BayesLikelihood::BernoulliLogit, BayesLikelihood::BernoulliProbit] {
        let config = BayesianConfig::laplace().likelihood(likelihood).n_draws(64);
        let builder = Study::tabular(data.clone())
            .graph(graph.clone())
            .query(query.clone())
            .inference(InferenceMode::Bayesian(config.clone()))
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let prepared = builder.prepare(&ctx).unwrap();
        drop(builder);
        let RetainedOperation::BayesianGcomp { operation: plan, .. } =
            prepared.retained_operation()
        else {
            panic!("retained Bayesian DAG operation")
        };
        assert_eq!(plan.inference(), &InferenceMode::Bayesian(config));
        let result = prepared.estimate(&data, &ctx).unwrap();
        // Outcome-scale truth: the mean over z of sigmoid(1 + z - 0.3) - sigmoid(z - 0.3) on the
        // ten-point grid is 0.2190 (observed 0.2033 logit, 0.2037 probit; the log-odds
        // contrast would be ~1).
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - 0.2190).abs() < 0.03, "{likelihood:?}: {ate}");
        assert_eq!(result.posterior.as_ref().unwrap().draws.n_draws, 64);
        assert_eq!(result.posterior.as_ref().unwrap().diagnostics.backend_id.as_ref(), "laplace");
    }
}

#[test]
fn bayesian_dag_ate_poisson_mean_contrast_uses_the_count_scale() {
    let mut treatment = Vec::new();
    let mut outcome = Vec::new();
    for row in 0..800usize {
        let t = f64::from(row % 4 >= 2);
        treatment.push(t);
        // Exact arm means are 1 and 2. The Poisson log-link g-computation
        // target is E[Y(1)] - E[Y(0)] = 1, not the log-rate contrast.
        outcome.push(if t == 0.0 { (row % 2) as f64 * 2.0 } else { 1.0 + (row % 2) as f64 * 2.0 });
    }
    let data =
        TabularData::from_f64_columns([("t", treatment.as_slice()), ("y", outcome.as_slice())])
            .unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let config = BayesianConfig::laplace().likelihood(BayesLikelihood::PoissonLog).n_draws(96);
    let builder = Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Bayesian(config.clone()))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = builder.prepare(&ExecutionContext::for_tests(309)).unwrap();
    drop(builder);
    let RetainedOperation::BayesianGcomp { operation: plan, .. } = prepared.retained_operation()
    else {
        panic!("retained Bayesian DAG operation")
    };
    assert_eq!(plan.inference(), &InferenceMode::Bayesian(config));
    let result = prepared.estimate(&data, &ExecutionContext::for_tests(309)).unwrap();
    assert!(
        (result.estimate().as_effect().unwrap().ate - 1.0).abs() < 0.02,
        "{}",
        result.estimate().as_effect().unwrap().ate
    );
    assert_eq!(result.posterior.as_ref().unwrap().diagnostics.backend_id.as_ref(), "laplace");
}

#[test]
fn bayesian_dag_ate_hmc_draw_floor_keeps_scope_visible() {
    let (data, graph, query) = confounded_scm(256, 11);
    let ctx = ExecutionContext::for_tests(3);
    let config = BayesianConfig::hmc().n_draws(50);
    let builder = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(query.clone())
        .inference(InferenceMode::Bayesian(config.clone()))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = builder.prepare(&ctx).unwrap();
    drop(builder);
    let RetainedOperation::BayesianGcomp { operation, .. } = prepared.retained_operation() else {
        panic!("retained Bayesian DAG operation")
    };
    assert_eq!(operation.inference(), &InferenceMode::Bayesian(config));
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(result.posterior.as_ref().unwrap().diagnostics.backend_id.as_ref(), "hmc");
    assert!(result.posterior.as_ref().unwrap().draws.n_draws >= 3_000);
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref() == "estimate.bayesian.hmc_draw_floor")
    );
}

#[test]
fn bayesian_dag_ate_refuses_a_population_it_cannot_estimate() {
    let (data, graph, query) = confounded_scm(256, 11);
    let ctx = ExecutionContext::for_tests(3);
    let mut other_population = query;
    other_population.target_population =
        antecedent_core::TargetPopulation::Environment(antecedent_core::EnvironmentId::from_raw(1));
    let maybe_study = Study::tabular(data.clone())
        .graph(graph)
        .query(other_population)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .refute(RefuteSuite::None)
        .build();
    let error = match maybe_study {
        Ok(study) => {
            study.prepare(&ctx).and_then(|prepared| prepared.estimate(&data, &ctx)).unwrap_err()
        }
        Err(error) => error,
    };
    assert_eq!(error.reason_code(), Some("population_not_estimable"), "{error}");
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

#[test]
fn deferred_bayesian_dag_retains_its_checked_operation_before_data_fit() {
    let ctx = ExecutionContext::for_tests(883);
    let (data, graph, query) = confounded_scm(120, 883);
    let builder = Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .estimator(EstimatorId::BayesianGcomp)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(96)))
        .refute(RefuteSuite::None);
    let study = builder.build().unwrap();
    let deferred = study.prepare_deferred(&ctx).unwrap();
    assert!(matches!(deferred.retained_operation(), RetainedOperation::BayesianGcomp { .. }));
    let result = deferred.estimate(&data, &ctx).unwrap();
    assert!(result.estimate().as_effect().unwrap().ate.is_finite());
}
