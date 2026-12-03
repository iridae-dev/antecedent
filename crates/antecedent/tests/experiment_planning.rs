//! Experiment planning through the compiler: the lowered program carries the
//! planning request, analytic power agrees with whole-procedure simulation of
//! each design within Monte Carlo error, the Bayesian closed forms agree with
//! simulation, the simulation is the same at every thread count, the admission
//! pool refuses a store it cannot hold, unplannable designs are refused with
//! the next attempt named, and a plan's sample size feeds design ranking.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::planning::compile_planning;
use antecedent::design::{
    CandidateDesign, PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal,
    PlanningRequest, PlanningResult,
};
use antecedent::{BayesianConfig, InferenceMode, Study};
use antecedent_core::{ExecutionContext, Lag, TemporalEffectQuery, TemporalPolicy, VariableId};
use antecedent_data::{SamplingRegularity, TabularData, TimeIndex, TimeSeriesData};
use antecedent_graph::{TemporalDag, ensure_lagged};

fn power(target: f64) -> PlanningCriterion {
    PlanningCriterion::Power { target }
}

fn lag1_series() -> (TimeSeriesData, TemporalDag) {
    let n = 60usize;
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = (t as f64 * 0.05).sin();
        y[t] = 0.5 * x[t - 1];
    }
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    let series = TimeSeriesData::try_new(
        data.storage().clone(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    (series, graph)
}

/// Two plans' sample sizes are the candidates' samples of a bound decision
/// ranking, and each scores the conjugate-normal value of sample information of
/// its planned size.
#[test]
fn planned_sample_sizes_feed_bound_design_ranking() {
    use antecedent::design::{
        AffineUtility, DecisionPrior, DecisionProblem, DecisionProblemId, DecisionRegistry,
        DesignObjective, DesignRankConfig, DesignRanker, GaussianMeanSignal,
    };
    antecedent::evidence_unit!("capability", "planning.contract_bound_design_ranking");

    let ctx = ExecutionContext::for_tests(1);
    let plans: Vec<PlanningResult> = [0.5, 0.25]
        .into_iter()
        .map(|effect| {
            let request = PlanningRequest::new(
                PlannedDesign::Complete,
                PlanningAssumptions::continuous(1.0).with_effect(effect),
                power(0.8),
                PlanningGoal::SampleSize { max_units: 100_000 },
            );
            compile_planning(&request, &ctx).unwrap().execute(&ctx).unwrap().result
        })
        .collect();
    let candidates: Vec<CandidateDesign> = plans
        .iter()
        .enumerate()
        .map(|(tag, plan)| plan.sampling_candidate(0.0, tag as u64))
        .collect();
    let (series, graph) = lag1_series();
    let prepared = Study::series(series)
        .graph(graph)
        .temporal_query(
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_policy(TemporalPolicy::pulse(-1))
                .with_horizon_steps(1),
        )
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)))
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let utility = AffineUtility::new(vec![1.0, -0.5], vec![0.2, 1.1]).unwrap();
    let registry = DecisionRegistry {
        problems: vec![Some(DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]))],
        prior: DecisionPrior::Normal { mean: 1.0, variance: 2.0 },
        signal: Arc::new(GaussianMeanSignal::new(3.0).unwrap()),
    };
    let graphs = antecedent_prob::WeightedGraphSamples::new(
        vec![1.0],
        vec![antecedent_prob::GraphIdentFlag::Identified],
        vec![1],
    )
    .unwrap();
    let eval = antecedent::design::DesignEvaluationContext {
        graphs: &graphs,
        effect_width: None,
        model_loglik: None,
        decisions: Some(&registry),
        query_id_unlock: None,
        env_id_unlock: None,
        identified_under_intervention: None,
        graph_features: None,
    };
    let ranker = DesignRanker::new().with_config(DesignRankConfig {
        min_batches: 1,
        max_batches: 2,
        batch_size: 2,
        rank_uncertainty_threshold: 0.5,
    });
    let objective =
        DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) };
    let ranking =
        prepared.rank_designs_bound(&ranker, &objective, &candidates, &eval, &ctx, None).unwrap();
    assert_eq!(ranking.ranked.len(), 2);
    for ranked in ranking.ranked.iter() {
        let n = plans[ranked.candidate_index].sample_size() as f64;
        let s = (4.0 * n / (2.0 * n + 3.0_f64)).sqrt();
        let u = (1.5_f64 / 0.9 - 1.0).abs() / s;
        let g = antecedent_kernels::norm_pdf(u) - u * antecedent_kernels::norm_sf(u);
        assert!((ranked.score - 0.9 * s * g).abs() < 1e-12, "{ranked:?}");
    }
    assert!(plans[1].sample_size() > plans[0].sample_size());
}
