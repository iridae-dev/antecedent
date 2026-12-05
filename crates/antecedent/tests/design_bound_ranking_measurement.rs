//! Fixed design-ranking fixtures.
//!
//! Contract-bound regret is the conjugate-normal expected value of sample
//! information. Keep `U = 1 + 0.2θ` or switch `U = -0.5 + 1.1θ`, with
//! `θ ~ N(1, 2)` and noise variance 3:
//! `EVSI(n) = 0.9 s G(|1.5/0.9 - 1| / s)`, `s² = 4n / (2n + 3)`,
//! `G(u) = φ(u) - u(1 - Φ(u))`.
//! Repair ranking credits only the study the search verified: measuring the
//! confounder. The same column in another population, and extra rows alone,
//! stay unverified.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::design::{
    AffineUtility, CandidateDesign, DecisionPrior, DecisionProblem, DecisionProblemId,
    DecisionRegistry, DesignCost, DesignEvaluationContext, DesignObjective, DesignRankConfig,
    DesignRanker, GaussianMeanSignal, MeasurementPlan, SamplingPlan, ScoreEvaluation,
    StudyDeclarations, StudyKind, generate_candidates, rank_designs_bound, rank_studies_bound,
};
use antecedent::{RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, QueryId, SearchLimits, VariableId};
use antecedent_data::TabularData;
use antecedent_design::{
    BackdoorRepairFamily, DurableStudyCandidate, RepairFamily, RepairLimits, RepairObjective,
    StudyCostDeclaration, UnitRules, repair,
};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_kernels::{norm_pdf, norm_sf};
use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn noise(index: usize) -> f64 {
    ((index as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 0.5
}

fn prepared_contract(ctx: &ExecutionContext) -> antecedent::analysis::CausalContract {
    let n = 160;
    let x: Vec<f64> = (0..n).map(|i| f64::from(u8::from(noise(i) > 0.0))).collect();
    let y: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * x[i] + noise(i + 900)).collect();
    let z: Vec<f64> = (0..n).map(|i| noise(i + 40)).collect();
    let data =
        TabularData::from_f64_columns([("z", &z[..]), ("x", &x[..]), ("y", &y[..])]).unwrap();
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(v(1), v(2)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
        .contract()
        .unwrap()
}

fn tiny_ranker() -> DesignRanker {
    DesignRanker::new().with_config(DesignRankConfig {
        min_batches: 1,
        max_batches: 2,
        batch_size: 2,
        rank_uncertainty_threshold: 0.5,
    })
}

fn evsi(n: f64) -> f64 {
    let scale = (4.0 * n / (2.0 * n + 3.0)).sqrt();
    let standardized = (1.5_f64 / 0.9 - 1.0).abs() / scale;
    let gain = norm_pdf(standardized) - standardized * norm_sf(standardized);
    0.9 * scale * gain
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

#[doc = "antecedent-measurement-group 2013 once"]
#[doc = "antecedent-measurement-assay capability:planning.contract_bound_design_ranking design.contract_bound_ranking.product.1 cov.contract_bound_ranking.not_applicable.frequentist.none.l95.contract_bound_matches_the_fixture.v2_validation_not_applicable.preposterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn contract_bound_matches_the_fixture() {
    let truth = [
        (1.0, 0.0),
        (evsi(64.0), 1e-14),
        (1.0, 0.0),
        (0.0, 0.0),
        (evsi(4.0), 1e-14),
        (1.0, 0.0),
        (1.0, 0.0),
        (2.0, 0.0),
    ];
    score(
        "contract_bound_matches_the_fixture",
        "preposterior",
        "planning.contract_bound_design_ranking",
        "design.contract_bound_ranking.product.1",
        "conjugate_normal_two_sample_sizes",
        "ContractBoundRanking",
        3,
        || {
            let ctx = ExecutionContext::for_tests(1);
            let contract = prepared_contract(&ctx);
            let utility = AffineUtility::new(vec![1.0, -0.5], vec![0.2, 1.1]).unwrap();
            let registry = DecisionRegistry {
                problems: vec![Some(DecisionProblem::new(
                    vec![0_usize, 1],
                    Arc::new(utility),
                    vec![],
                ))],
                prior: DecisionPrior::Normal { mean: 1.0, variance: 2.0 },
                signal: Arc::new(GaussianMeanSignal::new(3.0).unwrap()),
            };
            let graphs =
                WeightedGraphSamples::new(vec![1.0], vec![GraphIdentFlag::Identified], vec![1])
                    .unwrap();
            let eval = DesignEvaluationContext {
                graphs: &graphs,
                effect_width: None,
                model_loglik: None,
                decisions: Some(&registry),
                query_id_unlock: None,
                env_id_unlock: None,
                identified_under_intervention: None,
                graph_features: None,
            };
            let sampling = |n: u64| {
                CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                    additional_samples: n,
                    cost: DesignCost::zero(),
                    tag: n,
                })
            };
            let candidates = vec![
                sampling(4),
                sampling(64),
                CandidateDesign::Measure(MeasurementPlan {
                    variables: Arc::from([v(0)]),
                    cost: DesignCost::zero(),
                    tag: 3,
                }),
            ];
            let ranking = rank_designs_bound(
                &contract,
                &tiny_ranker(),
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &candidates,
                &eval,
                &ctx,
                None,
            )
            .unwrap();
            let exact = |ranked: &antecedent::design::RankedCandidate| {
                f64::from(u8::from(ranked.evaluation == ScoreEvaluation::Exact))
            };
            vec![
                ranking.ranked[0].candidate_index as f64,
                ranking.ranked[0].score,
                exact(&ranking.ranked[0]),
                ranking.ranked[1].candidate_index as f64,
                ranking.ranked[1].score,
                exact(&ranking.ranked[1]),
                ranking.violations.len() as f64,
                ranking.violations[0].candidate_index as f64,
            ]
        },
        &truth,
    );
}

fn declarations(cost: u64) -> StudyDeclarations {
    StudyDeclarations {
        label: None,
        sample_size: 200,
        recruitment: Arc::from("census"),
        timing: Arc::from("one wave"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration {
            units: cost,
            unit_label: Arc::from("usd"),
            sample_budget: 200,
        },
        feasible: true,
        feasibility_notes: Arc::from([]),
        external_provider: None,
    }
}

fn family() -> BackdoorRepairFamily {
    let mut dag = Dag::with_variables(3);
    for (from, to) in [(0, 1), (2, 0), (2, 1)] {
        dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    BackdoorRepairFamily::try_new(dag, v(0), v(1), "pop", [v(0), v(1)], &[]).unwrap()
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2014 once"]
#[doc = "antecedent-measurement-assay capability:planning.repair_bound_design_ranking design.repair_bound_ranking.product.1 cov.repair_bound_ranking.not_applicable.frequentist.none.l95.repair_bound_matches_the_fixture.v2_validation_not_applicable.confounder"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn repair_bound_matches_the_fixture() {
    let truth = [(1.0, 0.0); 8];
    score(
        "repair_bound_matches_the_fixture",
        "confounder",
        "planning.repair_bound_design_ranking",
        "design.repair_bound_ranking.product.1",
        "verified_confounder_measurement",
        "RepairBoundRanking",
        3,
        || {
            let ctx = ExecutionContext::for_tests(3);
            let contract = prepared_contract(&ctx);
            let repair_family = family();
            let generation = generate_candidates(&repair_family.unresolved_obligations());
            let good: DurableStudyCandidate =
                generation.templates[0].complete(declarations(5)).unwrap();
            let mut elsewhere = good.clone();
            elsewhere.label = Arc::from("other clinic");
            elsewhere.population = Arc::from("other");
            elsewhere.expected_evidence = elsewhere
                .expected_evidence
                .iter()
                .cloned()
                .map(|mut evidence| {
                    evidence.population = Arc::from("other");
                    evidence
                })
                .collect();
            let more_rows = DurableStudyCandidate {
                label: Arc::from("more rows"),
                kind: StudyKind::SampleIncrease,
                expected_evidence: Arc::from([]),
                ..good.clone()
            };
            let studies = vec![elsewhere, good, more_rows];
            let report = repair(
                &repair_family,
                &studies,
                RepairObjective::MinimizeCost,
                RepairLimits {
                    search: SearchLimits { operations: 1000, depth: 2 },
                    memory_limit_bytes: 16 * 1024 * 1024,
                },
                &ctx,
            )
            .unwrap();
            let graphs = WeightedGraphSamples::new(
                vec![0.5, 0.5],
                vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
                vec![1, 2],
            )
            .unwrap();
            let eval = DesignEvaluationContext::<(), ()> {
                graphs: &graphs,
                effect_width: None,
                model_loglik: None,
                decisions: None,
                query_id_unlock: None,
                env_id_unlock: None,
                identified_under_intervention: None,
                graph_features: None,
            };
            let query = QueryId::from_raw(0);
            let ranked = rank_studies_bound(
                &contract,
                &tiny_ranker(),
                &DesignObjective::IncreaseIdentificationProbability { query },
                &studies,
                &report,
                &[v(0), v(1)],
                query,
                &eval,
                &ctx,
                None,
            )
            .unwrap();
            let mut unverified: Vec<usize> =
                ranked.unverified.iter().map(|study| study.index).collect();
            unverified.sort_unstable();
            let credited: Vec<usize> = ranked
                .ranking
                .violations
                .iter()
                .filter(|item| item.constraint.as_ref() == "unsupported_candidate")
                .map(|item| item.candidate_index)
                .collect();
            vec![
                f64::from(u8::from(ranked.verified == vec![1])),
                f64::from(u8::from(ranked.unlock == vec![v(2)])),
                f64::from(u8::from(unverified == vec![0, 2])),
                ranked.ranking.ranked.len() as f64,
                f64::from(u8::from(
                    ranked.ranking.ranked.first().map(|item| item.candidate_index) == Some(1),
                )),
                f64::from(u8::from(
                    ranked.ranking.ranked.first().is_some_and(|item| item.score > 0.0),
                )),
                f64::from(u8::from(credited.contains(&0))),
                f64::from(u8::from(credited.contains(&2))),
            ]
        },
        &truth,
    );
}
