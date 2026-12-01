//! Evidence plans: verified options from several theorem routes, ordered by the
//! identification gate and then by value net of a declared cost map, the value of
//! measuring a confounder under a declared prior, budget versus scientific
//! impossibility, equal cost units, and the replayable `evidence_plan_v1` artifact.
//!
//! Independent oracles: the two-point binomial bet of the EVSI tests (prior
//! `theta in {1/4, 3/4}`, bet pays `theta - 1/2`): `EVSI(n = 2) = 1/16` and
//! `EVSI(n = 4) = 11/128`, written out by hand, never read from the code under test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{
    CancellationToken, DistributionAvailability, ExecutionContext, SearchLimits, VariableId,
};
use antecedent_design::evsi::{
    CostToUtilityMap, EvsiCandidate, EvsiReport, EvsiRequest, StudyCostSpec, evaluate_evsi,
};
use antecedent_design::ranking::RankingRecord;
use antecedent_design::signal::{
    NativeBinomialSignal, SignalLimits, SignalProvider, SignalRequest,
};
use antecedent_design::{
    AffineUtility, BackdoorRepairFamily, CandidateDesign, DecisionPrior, DecisionProblem,
    DesignCost, DesignRankConfig, DurableStudyCandidate, EvidencePlan, ExpectedEvidence,
    PlanInputs, PlanOutcome, PlanValue, RepairClassification, RepairFamily, RepairLimits,
    RepairObjective, RepairReport, SamplingPlan, StudyCostDeclaration, StudyKind, UnitRules,
    repair,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_test_support::within as near;

mod common;

const T: u32 = 0;
const Y: u32 = 1;
const Z: u32 = 2;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn dag(nodes: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(nodes);
    for (a, b) in edges {
        graph.insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
    }
    graph
}

/// A candidate with the sample size `n` (it feeds the binomial signal) and `cost` in `unit`.
fn study(
    label: &str,
    kind: StudyKind,
    interventions: &[u32],
    measured: &[u32],
    n: u64,
    cost: u64,
    unit: &str,
) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind,
        population: Arc::from("pop"),
        interventions: vars(interventions),
        measured: vars(measured),
        joint_measurement: true,
        sample_size: n,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units: cost, unit_label: Arc::from(unit), sample_budget: n },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: if kind == StudyKind::SampleIncrease {
            Arc::from([])
        } else {
            Arc::from([ExpectedEvidence {
                population: Arc::from("pop"),
                interventions: vars(interventions),
                intervention_values: Arc::from([]),
                conditioned_on: Arc::from([]),
                measured: vars(measured),
                distribution: DistributionAvailability::Joint,
            }])
        },
        external_provider: None,
    }
}

fn observation(label: &str, measured: &[u32], n: u64, cost: u64) -> DurableStudyCandidate {
    study(label, StudyKind::Observation, &[], measured, n, cost, "usd")
}

fn limits(operations: usize, depth: usize) -> RepairLimits {
    RepairLimits {
        search: SearchLimits { operations, depth },
        memory_limit_bytes: 16 * 1024 * 1024,
    }
}

fn run(
    family: &dyn RepairFamily,
    candidates: &[DurableStudyCandidate],
    limits: RepairLimits,
) -> RepairReport {
    repair(family, candidates, RepairObjective::MinimizeCost, limits, &ctx()).unwrap()
}

fn plan_of(
    reports: &[RepairReport],
    candidates: &[DurableStudyCandidate],
    value: Option<&PlanValue>,
) -> EvidencePlan {
    EvidencePlan::build(PlanInputs { reports, candidates, value }, Vec::new()).unwrap()
}

// ----------------------------------------------------------------- value fixtures

fn quantity(role: QuantityRole, id: &str) -> ScientificQuantity {
    ScientificQuantity {
        role,
        units: "dimensionless".into(),
        functional_id: "state".into(),
        ..common::quantity(id)
    }
}

fn evsi_candidate(study: &DurableStudyCandidate) -> EvsiCandidate {
    let id = study.semantic_id().to_string();
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeBinomialSignal);
    EvsiCandidate {
        semantic_id: id.clone(),
        design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: study.sample_size,
            cost: DesignCost::zero(),
            tag: 0,
        }),
        signal_request: SignalRequest {
            candidate_id: id,
            prior_id: "prior-1".into(),
            state_quantity: quantity(QuantityRole::Outcome, "schema:theta"),
            observation_quantity: quantity(QuantityRole::Outcome, "schema:signal"),
            sample_size: study.sample_size,
            rng_seed: 11,
            evidence_lineage: vec!["snapshot:a".into()],
            conditional_independence: "iid_given_state".into(),
            limits: SignalLimits::default(),
        },
        provider,
        cost: StudyCostSpec {
            amount: study.cost.units as f64,
            unit: study.cost.unit_label.to_string(),
        },
        reused_observation_ids: vec![],
    }
}

fn request(candidates: Vec<EvsiCandidate>, per_cost: f64) -> EvsiRequest {
    EvsiRequest {
        decision_contract_identity: "contract-1".into(),
        utility_unit: "utility".into(),
        action_ids: vec!["abstain".into(), "bet".into()],
        candidates,
        cost_map: Some(CostToUtilityMap {
            cost_unit: "usd".into(),
            utility_unit: "utility".into(),
            utility_per_cost: per_cost,
        }),
        require_net_value: false,
        prior_observation_ids: vec![],
        rank_config: DesignRankConfig {
            min_batches: 4,
            max_batches: 4,
            batch_size: 4,
            rank_uncertainty_threshold: 0.0,
        },
        rng_seed: 5,
        mc_error_tolerance: 1e-3,
        tie_tolerance: 1e-12,
        max_candidates: 16,
    }
}

fn bet() -> (DecisionProblem<usize, f64>, DecisionPrior<f64>) {
    let utility = AffineUtility::new(vec![0.0, -0.5], vec![0.0, 1.0]).unwrap();
    (
        DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![]),
        DecisionPrior::Draws(vec![0.25, 0.75]),
    )
}

fn evaluate(studies: &[&DurableStudyCandidate], per_cost: f64) -> EvsiReport {
    let (problem, prior) = bet();
    let candidates = studies.iter().map(|s| evsi_candidate(s)).collect();
    evaluate_evsi(&problem, &prior, &request(candidates, per_cost), &CancellationToken::new())
        .unwrap()
}

fn value_of(report: &EvsiReport) -> PlanValue {
    let record = RankingRecord::from_evsi(report, &[]).unwrap();
    PlanValue::from_ranking(&record, "value-1").unwrap()
}

fn backdoor() -> BackdoorRepairFamily {
    BackdoorRepairFamily::try_new(
        dag(3, &[(T, Y), (Z, T), (Z, Y)]),
        v(T),
        v(Y),
        "pop",
        [v(T), v(Y)],
        &[],
    )
    .unwrap()
}

// ------------------------------------------------------------------------ tests

#[test]
fn verified_options_come_first_and_are_ordered_by_net_value_under_the_declared_cost_map() {
    let family = backdoor();
    let cheap = observation("cheap cohort", &[T, Y, Z], 2, 1);
    let large = observation("large cohort", &[T, Y, Z], 4, 3);
    let blind = observation("blind registry", &[T, Y], 4, 1);
    let candidates = vec![cheap.clone(), large.clone(), blind.clone()];
    let report = run(&family, &candidates, limits(1000, 2));

    // 0.01 utility per usd: net(cheap) = 1/16 - 0.01, net(large) = 11/128 - 0.03.
    let cheap_price = 0.01;
    let value = value_of(&evaluate(&[&cheap, &large], cheap_price));
    let plan = plan_of(std::slice::from_ref(&report), &candidates, Some(&value));
    assert_eq!(plan.outcome, PlanOutcome::Closing);
    assert_eq!(plan.status(), None);
    let order: Vec<&str> = plan.options.iter().map(|o| o.labels[0].as_ref()).collect();
    assert_eq!(order, ["large cohort", "cheap cohort", "blind registry"]);
    let first = plan.options[0].value.as_ref().unwrap();
    assert!(near(first.evsi, 11.0 / 128.0, 1e-12), "{}", first.evsi);
    assert!(near(first.net_value.unwrap(), 11.0 / 128.0 - 0.03, 1e-12));
    assert!(plan.options[0].resolves.len() == 1 && plan.options[0].unresolved.is_empty());
    // The gate comes first: the study that cannot identify is last whatever it promises.
    assert_eq!(plan.options[2].gate, RepairClassification::Insufficient);
    assert_eq!(plan.options[2].unresolved.len(), 1);
    assert_eq!(plan.ranking_guarantee(), "point_only");
    assert_eq!(plan.calibration(), "not_measured");

    // A dearer cost map reverses the verified pair, never the gate.
    let dear = value_of(&evaluate(&[&cheap, &large], 0.02));
    let plan = plan_of(std::slice::from_ref(&report), &candidates, Some(&dear));
    let order: Vec<&str> = plan.options.iter().map(|o| o.labels[0].as_ref()).collect();
    assert_eq!(order, ["cheap cohort", "large cohort", "blind registry"]);
}
