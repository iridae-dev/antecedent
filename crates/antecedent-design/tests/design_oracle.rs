//! Frozen exact-enumeration and Monte Carlo calibration fixtures for design methods.

use std::sync::Arc;

use antecedent_core::{EnvironmentId, ExecutionContext, VariableId};
use antecedent_design::{
    CandidateDesign, DesignCost, DesignEvaluationContext, DesignObjective, DesignRankConfig,
    DesignRanker, EnvironmentPlan, ExperimentPlan, MeasurementPlan, SamplingPlan, ScoreEvaluation,
};
use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};
use serde_json::Value;

const EIG_FIXTURE: &str = include_str!(
    "../../../assurance/verification/conformance/design/expected_information_gain/expected.json"
);
const RANKING_FIXTURE: &str = include_str!(
    "../../../assurance/verification/conformance/design/candidate_ranking/expected.json"
);

fn fixture_graphs() -> WeightedGraphSamples {
    WeightedGraphSamples::new(
        [0.5, 0.3, 0.2],
        [GraphIdentFlag::Unidentified, GraphIdentFlag::Unidentified, GraphIdentFlag::Unidentified],
        [10, 20, 30],
    )
    .expect("valid fixture posterior")
}

fn fixture_candidates() -> Vec<CandidateDesign> {
    vec![
        CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 1,
        }),
        CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
            cost: DesignCost::zero(),
            tag: 2,
        }),
        CandidateDesign::Intervene(ExperimentPlan {
            targets: Arc::from([VariableId::from_raw(0)]),
            cost: DesignCost::zero(),
            tag: 3,
        }),
        CandidateDesign::ObserveEnvironment(EnvironmentPlan {
            environment: EnvironmentId::from_raw(0),
            additional_rows: 50,
            cost: DesignCost::zero(),
            tag: 4,
        }),
        CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: 1,
            cost: DesignCost::zero(),
            tag: 5,
        }),
        CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: 100,
            cost: DesignCost::zero(),
            tag: 6,
        }),
    ]
}

fn candidate_names() -> [&'static str; 6] {
    [
        "measure_one",
        "measure_two",
        "intervene_one",
        "observe_fifty",
        "sample_one",
        "sample_one_hundred",
    ]
}

fn evaluation_context(graphs: &WeightedGraphSamples) -> DesignEvaluationContext<'_, (), ()> {
    DesignEvaluationContext {
        graphs,
        effect_width: None,
        model_loglik: None,
        decisions: None,
        query_id_unlock: None,
        env_id_unlock: None,
        identified_under_intervention: None,
        graph_features: Some(&[0, 1, 2]),
    }
}

#[test]
fn fixed_budget_scores_match_exact_expected_information_gain() {
    let fixture: Value = serde_json::from_str(EIG_FIXTURE).expect("EIG fixture JSON");
    let samples = fixture["acceptance"]["fixed_budget_samples"].as_u64().expect("samples");
    let atol = fixture["acceptance"]["score_atol"].as_f64().expect("score_atol");
    let graphs = fixture_graphs();
    let candidates = fixture_candidates();
    let eval = evaluation_context(&graphs);
    let config = DesignRankConfig {
        min_batches: 2_000,
        max_batches: 2_000,
        rank_uncertainty_threshold: 0.0,
        batch_size: u32::try_from(samples / 2_000).expect("batch size"),
    };

    let ranking = DesignRanker::new()
        .with_config(config)
        .rank_kernel(
            &DesignObjective::ReduceGraphEntropy,
            &candidates,
            &eval,
            &ExecutionContext::for_tests(1_701),
        )
        .expect("fixed-budget rank");
    assert_eq!(ranking.ranked[0].evaluation, ScoreEvaluation::Exact);
    assert_eq!(ranking.budget.samples, 1);

    let cases = fixture["cases"].as_array().expect("cases");
    for ranked in ranking.ranked.iter() {
        let name = candidate_names()[ranked.candidate_index];
        let case =
            cases.iter().find(|case| case["name"].as_str() == Some(name)).expect("candidate case");
        let exact_target = case["expected_information_gain"].as_f64().expect("exact target");
        assert!((ranked.score - exact_target).abs() <= atol, "{name}: {ranked:?}");
    }

    let ranking_fixture: Value = serde_json::from_str(RANKING_FIXTURE).expect("ranking JSON");
    let expected_order: Vec<&str> = ranking_fixture["expected_native_order"]
        .as_array()
        .expect("expected native order")
        .iter()
        .map(|name| name.as_str().expect("candidate name"))
        .collect();
    let actual_order: Vec<&str> =
        ranking.ranked.iter().map(|ranked| candidate_names()[ranked.candidate_index]).collect();
    assert_eq!(actual_order, expected_order);
}
