//! Study-planning products scored against hand-derived values.
//!
//! * Choice study ranking: under a uniform Dirichlet posterior with equal option values the
//!   value of acting today is the largest posterior mean share. The outcome of `n` more
//!   choices is uniform over the compositions, and the best posterior mean after each one is
//!   `(max count + 1) / (n + k)`. Two options with `n = 1` give `2/3`, so the EVSI is
//!   `2/3 - 1/2 = 1/6`; with `n = 3` the outcomes `0..3` give `(4/5 + 3/5 + 3/5 + 4/5) / 4 =
//!   7/10`, so the EVSI is `1/5`. Three options with `n = 2` give `(3/5 + 2/5) / 2 = 1/2`
//!   against `1/3`, so `1/6`.
//! * Conditional study ranking: native means of `y` over the doses 0, 1, 2 are 2.8, 4.0, 5.2
//!   (`P(m = 1 | t) = 0.2, 0.5, 0.8` and `y = 2 + 4 m`); a foreign provider returns an intercept
//!   plus `0.5 dose`; utilities are the mean less the costs 0, 1, 3. The selected action and the
//!   declared study order (sufficiency, then cost, then sample budget, then id) follow.
//! * Fallback evidence needs: the hedge `t -> w -> y` with `t <-> y` and `w <-> y` is not
//!   identified by any observational data; only an experiment on `t` verifiably closes it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    reason = "fixture indices and bounded counts convert exactly into f64"
)]

mod common;
#[path = "common/external_callback_fixture.rs"]
mod reference;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::conditional_study_ranking::{
    ConditionalBranch, ConditionalCandidate, ConditionalStudyPolicy, ConditionalStudyRanking,
};
use antecedent::analysis::design_planning_programs::{
    ChoicePosterior, compile_choice_study_ranking,
};
use antecedent::analysis::evidence_plan::{EvidencePlanRequest, STUDY_POPULATION};
use antecedent::analysis::fallback::{FallbackOutcome, FallbackRequest, RankedPlan};
use antecedent::analysis::recalc_composite::*;
use antecedent::analysis::recalc_external::{CallbackPolicy, ExternalMeanProvider};
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_static::{
    StaticResponseRequest, StaticResponseSession, execute_static_response_with_receipt,
};
use antecedent::{RefuteSuite, Study};
use antecedent_contract::{ExternalProgramClaim, ProgramBinding};
use antecedent_core::recalc::Branch;
use antecedent_core::{
    AverageEffectQuery, DistributionAvailability, ExecutionContext, SearchLimits, SupportStatus,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::choice_evsi::{EvsiMethod, StudyCandidate as ChoiceStudyCandidate};
use antecedent_design::composition_boundary::SupportPolicy;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::{
    DurableStudyCandidate, ExpectedEvidence, RepairClassification, RepairLimits, RepairObjective,
    StudyCostDeclaration, StudyKind, UnitRules,
};
use antecedent_graph::{Admg, DenseNodeId};

use antecedent::analysis::planning::compile_planning;
use antecedent::design::{
    ArmComparison, FactorialContrast, FamilyPower, Multiplicity, NormalPrior, PlannedDesign,
    PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningRequest, SpendingFunction,
    StratumSpec, SuccessCriterion,
};
use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_seed, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;

fn score(
    test: &'static str,
    unit: &'static str,
    product: &'static str,
    query: &str,
    got: &[f64],
    want: &[f64],
) {
    let matched = got.len() == want.len()
        && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12 * b.abs().max(1.0));
    assert!(matched, "{test}: {got:?} vs {want:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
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
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got.to_vec(), matched);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

// --- choice study ranking --------------------------------------------------------------------

fn exact_compositions(method: EvsiMethod) -> f64 {
    match method {
        EvsiMethod::Exact { compositions } => compositions as f64,
        other => panic!("a small enumeration is exact: {other:?}"),
    }
}

#[doc = "antecedent-measurement-group 2529 once"]
#[doc = "antecedent-measurement-assay capability:planning.choice_study_ranking choice_inference.pooled_study_ranking.product.1 cov.choice_study_ranking.not_applicable.frequentist.none.l95.choice_study_ranking_matches_the_dirichlet_enumeration.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn choice_study_ranking_matches_the_dirichlet_enumeration() {
    antecedent::evidence_unit!("capability", "planning.choice_study_ranking");
    let ctx = ExecutionContext::for_tests(5);
    let candidates = vec![
        ChoiceStudyCandidate { label: "one".into(), observations: 1, cost: 0.0 },
        ChoiceStudyCandidate { label: "three".into(), observations: 3, cost: 0.05 },
    ];
    let two_options = compile_choice_study_ranking(
        ChoicePosterior::Pooled { alpha: vec![1.0, 1.0], seed: 17 },
        vec![1.0, 1.0],
        candidates,
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let three_options = compile_choice_study_ranking(
        ChoicePosterior::Pooled { alpha: vec![1.0, 1.0, 1.0], seed: 17 },
        vec![1.0, 1.0, 1.0],
        vec![ChoiceStudyCandidate { label: "two".into(), observations: 2, cost: 0.0 }],
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let mut got = vec![f64::from(u8::from(two_options[0].candidate.label == "one"))];
    for row in &two_options {
        got.extend([
            row.evsi,
            row.standard_error,
            row.net_value,
            exact_compositions(row.method),
            f64::from(u8::from(row.rank_uncertain)),
        ]);
    }
    got.extend([
        three_options[0].evsi,
        three_options[0].standard_error,
        exact_compositions(three_options[0].method),
    ]);
    // `one`: net 1/6 with 2 compositions; `three`: 1/5 - 0.05 = 0.15 with 4; the order is
    // `one` then `three`, which the gap of 1/60 over a zero error settles. Three options: 1/6.
    let want =
        [1.0, 1.0 / 6.0, 0.0, 1.0 / 6.0, 2.0, 0.0, 0.2, 0.0, 0.15, 4.0, 0.0, 1.0 / 6.0, 0.0, 6.0];
    score(
        "choice_study_ranking_matches_the_dirichlet_enumeration",
        "planning.choice_study_ranking",
        "choice_inference.pooled_study_ranking.product.1",
        "ChoiceStudyRanking",
        &got,
        &want,
    );
}

// --- conditional study ranking ---------------------------------------------------------------

fn conditional_fixture()
-> (CompositeSession, CompositeRequest, reference::Provider, reference::Provider) {
    let ctx = ExecutionContext::for_tests(7);
    let mut columns: Vec<(String, Vec<f64>)> =
        ["t", "m", "y"].iter().map(|name| ((*name).into(), Vec::new())).collect();
    for (t, ones) in [20_u32, 50, 80].into_iter().enumerate() {
        for row in 0..100_u32 {
            let m = f64::from(u32::from(row < ones));
            columns[0].1.push(f64::from(u32::try_from(t).unwrap()));
            columns[1].1.push(m);
            columns[2].1.push(2.0 + 4.0 * m);
        }
    }
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let request = StaticResponseRequest {
        columns: columns.into(),
        graph,
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(2),
        support: vec![0.0, 1.0, 2.0],
        actions: vec![0.0, 1.0, 2.0],
        baseline: 0,
        active: 1,
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    };
    let mut native = StaticResponseSession::new();
    execute_static_response_with_receipt(&mut native, &request, &ctx).unwrap();
    let result = native.result().unwrap();
    let contract = result.executed_contract().unwrap();
    let graph_id = format!("graph:{}", contract.identities.identification);
    let binding = ProgramBinding {
        contract_id: antecedent_io::external_binding_wire::native_contract_identity(
            &graph_id,
            result.response().unwrap().identification_status.as_str(),
            None,
        )
        .unwrap(),
        graph_id,
        treatment_id: "t".into(),
        outcome_id: "y".into(),
        population_id: "target".into(),
        intervention_kind: "do".into(),
        horizon: 0,
        dose_grid: vec![0.0, 1.0, 2.0],
        dose_units: "dimensionless".into(),
        outcome_units: "dimensionless".into(),
        functional_id: "mean".into(),
        transform_id: "identity".into(),
    };
    let mut externals = Vec::new();
    for branch in [0, 1] {
        let mut e = reference::request(branch, CallbackPolicy::Deterministic);
        e.program = binding.clone();
        e.claim = ExternalProgramClaim::declared_by(&binding);
        e.contract.graph_id.clone_from(&binding.graph_id);
        e.contract.estimand = binding.expected_quantities();
        e.descriptor.identity.request_id = binding.identity();
        e.descriptor.identity.provider_id = format!("provider-{branch}");
        externals.push(e);
    }
    let p1 = reference::Provider::new(&externals[0]);
    let p2 = reference::Provider::new(&externals[1]);
    let decision_contract = conditional_contract(&binding);
    let session = CompositeSession::from_native(native, &request, &ctx).unwrap();
    (
        session,
        CompositeRequest {
            native: request,
            native_program: binding,
            externals,
            decision_contract,
            support_policy: SupportPolicy::require_all(),
            input_order: vec!["native".into(), "external.0".into(), "external.1".into()],
        },
        p1,
        p2,
    )
}

fn conditional_contract(binding: &ProgramBinding) -> DecisionContract {
    let costs = [0.0, 1.0, 3.0];
    let names = ["wait", "treat", "extend"];
    DecisionContract {
        actions: binding
            .expected_quantities()
            .into_iter()
            .enumerate()
            .map(|(i, q)| DecisionAction {
                id: names[i].into(),
                kind: ActionKind::Intervention,
                inputs: vec![q],
                utility: UtilityExpr::difference(
                    UtilityExpr::Input(0),
                    UtilityExpr::Const(costs[i]),
                ),
            })
            .collect(),
        utility_units: "net benefit".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::RequireInvariantBestAction,
    }
}

fn run_session(
    session: &mut CompositeSession,
    request: &CompositeRequest,
    p1: &mut reference::Provider,
    p2: &mut reference::Provider,
) {
    let mut providers: BTreeMap<Branch, &mut dyn ExternalMeanProvider> = BTreeMap::new();
    providers.insert(request.externals[0].branch, &mut *p1);
    providers.insert(request.externals[1].branch, &mut *p2);
    session.execute(request, &mut providers, &ExecutionContext::for_tests(7)).unwrap();
}

fn study_policy(candidates: &[(&str, bool, u64, u64)]) -> ConditionalStudyPolicy {
    ConditionalStudyPolicy {
        policy_id: "hand-policy".into(),
        branches: ["wait", "treat", "extend"]
            .into_iter()
            .map(|action| ConditionalBranch {
                action: action.into(),
                candidates: candidates
                    .iter()
                    .map(|(id, sufficient, cost, budget)| ConditionalCandidate {
                        semantic_id: format!("{action}-{id}"),
                        verified_sufficient: *sufficient,
                        cost_units: *cost,
                        sample_budget: *budget,
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// Sufficiency first, then cost 5 < 10, then budget 200 < 300 and the id `a` < `z` within the
/// tie, and the insufficient study last although it is the cheapest.
const TABLE: [(&str, bool, u64, u64); 5] = [
    ("b", true, 10, 300),
    ("z", true, 10, 200),
    ("a", true, 10, 200),
    ("d", true, 5, 500),
    ("e", false, 0, 1),
];

/// The index of the selected action among wait, treat and extend, one when the declared study
/// order of that action is the hand order, and the leading study's cost.
fn read_ranking(ranking: &ConditionalStudyRanking, action: &str) -> [f64; 4] {
    let selected = ["wait", "treat", "extend"]
        .iter()
        .position(|name| *name == ranking.selected_action())
        .map_or(-1.0, |index| index as f64);
    let ids: Vec<String> = ranking.entries().iter().map(|e| e.semantic_id.clone()).collect();
    let hand: Vec<String> =
        ["d", "a", "z", "b", "e"].iter().map(|id| format!("{action}-{id}")).collect();
    let ranks: Vec<usize> = ranking.entries().iter().map(|e| e.rank).collect();
    [
        selected,
        f64::from(u8::from(ids == hand)),
        f64::from(u8::from(ranks == [0, 1, 2, 3, 4])),
        ranking.entries()[0].cost_units as f64,
    ]
}

#[doc = "antecedent-measurement-group 2530 once"]
#[doc = "antecedent-measurement-assay capability:planning.conditional_study_ranking design.conditional_study_ranking.product.1 cov.conditional_study_ranking.not_applicable.frequentist.none.l95.conditional_study_ranking_follows_the_hand_utilities.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn conditional_study_ranking_follows_the_hand_utilities() {
    antecedent::evidence_unit!("capability", "planning.conditional_study_ranking");
    let (mut session, mut request, mut p1, mut p2) = conditional_fixture();
    request.input_order = vec!["external.0".into(), "external.1".into(), "native".into()];
    p1.support = vec![
        SupportStatus::OutsideEmpiricalSupport,
        SupportStatus::Supported,
        SupportStatus::OutsideEmpiricalSupport,
    ];
    p2.support = vec![
        SupportStatus::OutsideEmpiricalSupport,
        SupportStatus::OutsideEmpiricalSupport,
        SupportStatus::Supported,
    ];
    let ctx = ExecutionContext::for_tests(7);
    let mut got = Vec::new();
    // wait 2.8 > treat 3.5 - 1 = 2.5 > extend 4.0 - 3 = 1.0.
    run_session(&mut session, &request, &mut p1, &mut p2);
    let first = ConditionalStudyRanking::execute_in(&session, study_policy(&TABLE), &ctx).unwrap();
    got.extend(read_ranking(&first, "wait"));
    // External.0 intercept 4.5: treat 5.0 - 1 = 4.0 beats wait 2.8.
    request.externals[0].model_parameters[0].1 = 4.5;
    run_session(&mut session, &request, &mut p1, &mut p2);
    let second = ConditionalStudyRanking::execute_in(&session, study_policy(&TABLE), &ctx).unwrap();
    got.extend(read_ranking(&second, "treat"));
    // External.1 intercept 9.0: extend 9.0 + 1.0 - 3 = 7.0 beats treat 4.0.
    request.externals[1].model_parameters[0].1 = 9.0;
    run_session(&mut session, &request, &mut p1, &mut p2);
    let third = ConditionalStudyRanking::execute_in(&session, study_policy(&TABLE), &ctx).unwrap();
    got.extend(read_ranking(&third, "extend"));
    let want = [0.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 5.0, 2.0, 1.0, 1.0, 5.0];
    score(
        "conditional_study_ranking_follows_the_hand_utilities",
        "planning.conditional_study_ranking",
        "design.conditional_study_ranking.product.1",
        "ConditionalStudyRanking",
        &got,
        &want,
    );
}

// --- fallback evidence needs -----------------------------------------------------------------

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

/// Deterministic pseudo-noise in `[-0.5, 0.5)`.
fn noise(i: usize) -> f64 {
    ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 0.5
}

/// Columns `t`, `w`, `y`: `t -> w -> y` with `t <-> y` and `w <-> y`, all observed: a hedge.
fn twy() -> TabularData {
    let n = 160;
    let t: Vec<f64> = (0..n).map(|i| f64::from(u8::from(noise(i) > 0.0))).collect();
    let w: Vec<f64> = (0..n).map(|i| f64::from(u8::from(t[i] + noise(i + 300) > 0.4))).collect();
    let y: Vec<f64> = (0..n).map(|i| 0.5 + 1.5 * w[i] + noise(i + 700)).collect();
    TabularData::from_f64_columns([("t", &t[..]), ("w", &w[..]), ("y", &y[..])]).unwrap()
}

fn hedge() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(0), node(2)).unwrap();
    graph.insert_bidirected(node(1), node(2)).unwrap();
    graph
}

fn study_candidate(
    label: &str,
    kind: StudyKind,
    interventions: &[u32],
    measured: &[u32],
    cost: u64,
) -> DurableStudyCandidate {
    let ids = |raw: &[u32]| raw.iter().copied().map(v).collect::<Arc<[VariableId]>>();
    DurableStudyCandidate {
        label: Arc::from(label),
        kind,
        population: Arc::from(STUDY_POPULATION),
        interventions: ids(interventions),
        measured: ids(measured),
        joint_measurement: true,
        sample_size: 100,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration {
            units: cost,
            unit_label: Arc::from("usd"),
            sample_budget: 100,
        },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(STUDY_POPULATION),
            interventions: ids(interventions),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: ids(measured),
            distribution: DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

#[doc = "antecedent-measurement-group 2531 once"]
#[doc = "antecedent-measurement-assay capability:planning.fallback_evidence_needs evidence_obligations.fallback_needs.product.1 cov.fallback_evidence_needs.not_applicable.frequentist.none.l95.fallback_evidence_needs_name_the_experiment_a_hedge_requires.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fallback_evidence_needs_name_the_experiment_a_hedge_requires() {
    antecedent::evidence_unit!("capability", "planning.fallback_evidence_needs");
    let ctx = ExecutionContext::for_tests(2);
    let study = Study::tabular(twy())
        .graph(hedge())
        .query(AverageEffectQuery::binary_ate(v(0), v(2)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let trial = study_candidate("randomized trial", StudyKind::Experiment, &[0], &[2], 9);
    let survey = study_candidate("bigger survey", StudyKind::Observation, &[], &[0, 1, 2], 1);
    let request = FallbackRequest {
        evidence: Some(EvidencePlanRequest {
            candidates: vec![trial, survey],
            objective: RepairObjective::MinimizeCost,
            limits: RepairLimits {
                search: SearchLimits { operations: 1000, depth: 2 },
                memory_limit_bytes: 16 * 1024 * 1024,
            },
            sensitivity: None,
            value: None,
        }),
    };
    let FallbackOutcome::Described(fallback) = study.analyze_with_fallback(&request, &ctx).unwrap()
    else {
        panic!("a hedge is refused by identification and described")
    };
    let needs = fallback.evidence.as_ref().expect("the evidence needs are published");
    let RankedPlan::Ranked(plan) = &needs.ranking else {
        panic!("candidates were declared, so the plan is ranked")
    };
    let best = &plan.plan.options[0];
    let flag = |condition: bool| f64::from(u8::from(condition));
    let got = [
        flag(best.labels[0].as_ref() == "randomized trial"),
        flag(best.gate == RepairClassification::VerifiedSufficient),
        // The survey measures but never intervenes, so it cannot close a hedge at any price.
        flag(plan.plan.options.iter().any(|option| {
            option.labels[0].as_ref() == "bigger survey"
                && option.gate != RepairClassification::VerifiedSufficient
        })),
        flag(needs.next_actions.iter().any(|action| action.id.as_ref() == "run_experiment:t")),
        // A study supplies data and never an assumption.
        flag(
            needs
                .obligations
                .iter()
                .filter(|o| {
                    o.kind == antecedent_contract::EvidenceObligationKind::EstablishAssumption
                })
                .all(|o| !o.satisfiable_by_study()),
        ),
        flag(!needs.obligations.is_empty()),
    ];
    score(
        "fallback_evidence_needs_name_the_experiment_a_hedge_requires",
        "planning.fallback_evidence_needs",
        "evidence_obligations.fallback_needs.product.1",
        "FallbackEvidenceNeeds",
        &got,
        &[1.0; 6],
    );
}

// --- experiment planning: analytic criterion against whole-procedure simulation -------------------

/// A declared planned design whose analytic criterion is scored against simulation of the declared
/// data-generating process, the real analysis estimator and the planned decision.
struct PlanCase {
    units: u64,
    request: PlanningRequest,
    replicates: u32,
    /// The planned law is the exact law of the simulated statistic (see [`plan_cases`]): the
    /// criterion is then held to Monte Carlo error alone and `slack` is zero.
    exact_law: bool,
    /// Approximation allowance of an inexact law, absolute in criterion units, or a share of the
    /// analytic value when `relative`. Not derived from the design (see [`plan_cases`]).
    slack: f64,
    relative: bool,
    /// Multiples of the simulated criterion's Monte Carlo standard error the gap may use.
    mc_multiplier: f64,
    /// The effect the simulated estimates must average to, when the design states one.
    mean_effect: Option<f64>,
    /// Allowance in enrolled units for the sequential expected size, when the design is sequential.
    sequential_slack: Option<f64>,
}

fn plan_case(
    units: u64,
    request: PlanningRequest,
    replicates: u32,
    slack: f64,
    criterion: PlanningCriterion,
) -> PlanCase {
    let request = PlanningRequest { criterion, ..request };
    PlanCase {
        units,
        request,
        replicates,
        exact_law: false,
        slack,
        relative: false,
        mc_multiplier: 4.0,
        mean_effect: None,
        sequential_slack: None,
    }
}

impl PlanCase {
    /// Mark the case as one whose planned law is exact: no allowance beyond Monte Carlo error.
    fn exact(mut self) -> Self {
        self.exact_law = true;
        self.slack = 0.0;
        self
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// The planned designs, each scored against whole-procedure simulation.
///
/// Exact cases (`exact()`, scored in their own tally at four Monte Carlo standard errors with no
/// allowance). The simulation draws Gaussian outcomes, assigns by complete randomization into
/// equal arms or cells and analyses with the crate's two-sample contrast whose estimated variance
/// is the sum of the arm variances over their sizes; with equal sizes and a common variance that
/// is the pooled `t`, so the planner's noncentral `t` or `F` is the exact law of the simulated
/// statistic: the two-by-two factorial interaction (four equal cells, `n - 4` df), the cluster
/// design with constant cluster size (`cluster_size_cv = 0`: equal totals variance in both arms,
/// `k - 2` df) and the omnibus comparison of four equal arms (pooled `F`).
///
/// Approximation-law cases (own tally, `slack` inherited). Each allowance below is
/// "approximation allowance, not derived: <reason>"; none is derived from the design:
///
/// * Bernoulli with covariates (0.025): not derived, the analysis uses an HC0 variance with
///   random arm sizes against a planned noncentral `t`, and no finite-sample error bound for that
///   studentized sandwich statistic is derived here.
/// * Complete, binary outcome with attrition (0.025): not derived, a Wald statistic of
///   binomial proportions against the normal law; a Berry-Esseen bound would apply to the
///   unstudentized sum only, and the studentized discrete law has no bound derived here.
/// * Stratified, unequal within-stratum variances (0.025): not derived, a weighted unpooled
///   variance against a planned `t` with `n - 2H` df (no Satterthwaite correction).
/// * Cluster, variable sizes (cv 0.4; 0.03): not derived, the planner's design effect is a first
///   order approximation to the ratio of random sizes.
/// * Many-to-one multi-arm (Dunnett, Holm, Bonferroni; 0.025 each): not derived, the simulated
///   statistics use two-arm variances while the planned critical values are for a pooled
///   multivariate `t`; the Bonferroni/Sidak slack bounds the family critical value, not this
///   variance difference.
/// * Switchback (0.03): not derived, a sequence-clustered estimator against a planned `t` with
///   `S - 1` df and an autocorrelation inflation factor.
/// * Group-sequential (0.025, expected size 8 units): not derived, estimated variance against
///   the canonical known-variance joint law.
/// * Bayesian assurance, correct decision (0.02) and posterior precision (2% relative): not
///   derived, the closed forms use the planned estimator's normal law with its variance
///   treated as known.
fn plan_cases() -> Vec<PlanCase> {
    let power = PlanningCriterion::Power { target: 0.8 };
    let request = |design: PlannedDesign, assumptions: PlanningAssumptions, units: u64| {
        PlanningRequest::new(design, assumptions, power, PlanningGoal::Evaluate { units })
    };
    let mut cases = vec![
        plan_case(
            200,
            request(
                PlannedDesign::Bernoulli,
                PlanningAssumptions::continuous(1.0).with_effect(0.3).with_covariates(0.4, 1),
                200,
            ),
            2_000,
            0.025,
            power,
        ),
        plan_case(
            300,
            request(
                PlannedDesign::Complete,
                PlanningAssumptions::binary(0.3).with_effect(0.15).with_attrition(0.05),
                300,
            ),
            2_000,
            0.025,
            power,
        ),
        plan_case(
            300,
            request(
                PlannedDesign::Stratified {
                    strata: vec![
                        StratumSpec { share: 0.5, within: 1.0 },
                        StratumSpec { share: 0.5, within: 2.0 },
                    ],
                },
                PlanningAssumptions::continuous(1.5).with_effect(0.4),
                300,
            ),
            2_000,
            0.025,
            power,
        ),
        plan_case(
            400,
            request(
                PlannedDesign::Factorial { contrast: FactorialContrast::Interaction },
                PlanningAssumptions::continuous(1.0).with_effect(0.6),
                400,
            ),
            2_000,
            0.0,
            power,
        )
        .exact(),
        plan_case(
            40,
            request(
                PlannedDesign::Cluster { mean_cluster_size: 10.0, icc: 0.05, cluster_size_cv: 0.0 },
                PlanningAssumptions::continuous(1.0).with_effect(0.3),
                40,
            ),
            2_000,
            0.0,
            power,
        )
        .exact(),
        plan_case(
            40,
            request(
                PlannedDesign::Cluster { mean_cluster_size: 30.0, icc: 0.03, cluster_size_cv: 0.4 },
                PlanningAssumptions::continuous(1.0).with_effect(0.25).with_control_mean(1.0),
                40,
            ),
            1_500,
            0.03,
            power,
        ),
    ];
    for comparison in [
        ArmComparison::ManyToOne { multiplicity: Multiplicity::Dunnett, power: FamilyPower::Any },
        ArmComparison::ManyToOne {
            multiplicity: Multiplicity::Holm,
            power: FamilyPower::PerComparison,
        },
        ArmComparison::ManyToOne {
            multiplicity: Multiplicity::Bonferroni,
            power: FamilyPower::All,
        },
        ArmComparison::Omnibus,
    ] {
        let case = plan_case(
            240,
            request(
                PlannedDesign::MultiArm { treatment_arms: 3, comparison },
                PlanningAssumptions::continuous(1.0).with_effect(0.45),
                240,
            ),
            2_000,
            0.025,
            power,
        );
        cases.push(if matches!(comparison, ArmComparison::Omnibus) { case.exact() } else { case });
    }
    let mut switchback = plan_case(
        40,
        request(
            PlannedDesign::Switchback {
                sequences: 12,
                periods_per_block: 4,
                autocorrelation: 0.5,
                carryover: 0.3,
                washout_periods: 1,
            },
            PlanningAssumptions::continuous(1.0).with_effect(0.5).with_control_mean(2.0),
            40,
        ),
        1_500,
        0.03,
        power,
    );
    switchback.mean_effect = Some(0.5);
    cases.push(switchback);
    let mut sequential = plan_case(
        400,
        request(
            PlannedDesign::GroupSequential {
                information_fractions: vec![1.0 / 3.0, 2.0 / 3.0, 1.0],
                spending: SpendingFunction::OBrienFlemingType,
            },
            PlanningAssumptions::continuous(1.0).with_effect(0.3),
            400,
        ),
        2_000,
        0.025,
        power,
    );
    sequential.sequential_slack = Some(8.0);
    cases.push(sequential);
    let design_prior = NormalPrior { mean: 0.3, sd: 0.15 };
    let analysis_prior = NormalPrior { mean: 0.0, sd: 1.0 };
    for criterion in [
        PlanningCriterion::Assurance {
            design_prior,
            success: SuccessCriterion::Posterior {
                analysis_prior,
                threshold: 0.0,
                probability: 0.95,
            },
            target: 0.6,
        },
        PlanningCriterion::Assurance {
            design_prior,
            success: SuccessCriterion::Significance,
            target: 0.6,
        },
        PlanningCriterion::CorrectDecision {
            design_prior,
            analysis_prior,
            threshold: 0.1,
            probability: 0.8,
            target: 0.6,
        },
    ] {
        cases.push(plan_case(
            200,
            request(PlannedDesign::Complete, PlanningAssumptions::continuous(1.0), 200),
            4_000,
            0.02,
            criterion,
        ));
    }
    let mut precision = plan_case(
        200,
        request(PlannedDesign::Complete, PlanningAssumptions::continuous(1.0), 200),
        1_000,
        0.02,
        PlanningCriterion::PosteriorPrecision {
            analysis_prior: NormalPrior { mean: 0.0, sd: 0.5 },
            max_posterior_sd: 0.15,
        },
    );
    precision.relative = true;
    precision.mc_multiplier = 0.0;
    cases.push(precision);
    cases
}

/// The simulated and analytic criterion of one independent simulation of `case`, and whether they
/// agree: within `mc_multiplier` Monte Carlo standard errors plus the declared allowance for the
/// analytic law's normal approximation, the simulated estimates average to the stated effect
/// within four standard errors of their mean, and a sequential design's simulated expected size
/// is within four standard errors plus its allowance of the analytic one.
fn simulated_plan_agrees(case: &PlanCase, seed: u64) -> Option<(f64, f64, bool)> {
    let ctx = ExecutionContext::for_tests(11);
    let request = case.request.clone().with_simulation(case.replicates, seed);
    let result = compile_planning(&request, &ctx).ok()?.execute(&ctx).ok()?.result;
    let simulated = result.simulation.as_ref()?;
    let gap = (simulated.value - result.analytic.value).abs();
    let slack = if case.relative { case.slack * result.analytic.value } else { case.slack };
    let mut agrees = gap <= case.mc_multiplier * simulated.monte_carlo_se + slack;
    if let Some(effect) = case.mean_effect {
        let se = simulated.estimate_sd / f64::from(case.replicates).sqrt();
        agrees &= (simulated.mean_estimate - effect).abs() <= 4.0 * se;
    }
    if let (Some(allowance), Some(analytic), Some(sequential)) =
        (case.sequential_slack, result.analytic.sequential.as_ref(), simulated.sequential.as_ref())
    {
        agrees &= (sequential.expected_units - analytic.expected_units_alternative).abs()
            <= 4.0 * sequential.expected_units_se + allowance;
    }
    Some((simulated.value, result.analytic.value, agrees))
}

/// The analytic criterion of each planned design agrees with the whole-procedure simulation of
/// that design, at every replicate seed.
///
/// A simulated rate has Monte Carlo standard error `sqrt(p (1 - p) / R)` (reported by the plan),
/// so four standard errors fail an exact analytic value with probability about 6e-5 per
/// replicate. Cases whose planned law is exact are scored in their own tally with no allowance
/// beyond that. The cases whose planned law only approximates the simulated statistic are scored
/// in a second tally with the inherited approximation allowance, which is not derived from the
/// design (see [`plan_cases`] for each case's reason); its record therefore states agreement
/// within that declared allowance, not a derived bound.
#[doc = "antecedent-measurement-group 2591 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn planned_criteria_agree_with_whole_procedure_simulation() {
    antecedent::evidence_unit!("capability", "planning.experiment_planning");
    let tally_of = |label: &'static str| {
        CoverageTally::for_record(
            RecordKey {
                test: "planned_criteria_agree_with_whole_procedure_simulation",
                dgp: "declared_design_simulation",
                interval: "none",
            },
            LEVEL,
        )
        .labelled(label)
        .measures("capability", "planning.experiment_planning")
        .for_product("planning.experiment_planning.simulation_agreement")
    };
    let mut exact = tally_of("declared_design_simulation");
    let mut approximate = tally_of("declared_design_simulation_approximate_law");
    let construction = Construction {
        query: "experiment_planning".into(),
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
        unit: Some("capability\tplanning.experiment_planning".into()),
    };
    for case in plan_cases() {
        let tally = if case.exact_law { &mut exact } else { &mut approximate };
        let runs = map_replicates(n_sim(), |replicate| {
            simulated_plan_agrees(&case, grid_seed(0x91a0_0000 + replicate))
        });
        for run in runs {
            let Some((simulated, analytic, agrees)) = run else {
                tally.skip();
                continue;
            };
            tally.bind_validation(
                &construction,
                ScopeFacts {
                    row_count: case.units,
                    replicates_ok: None,
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
            tally.record_performance(&[simulated, analytic][..], agrees);
        }
    }
    exact.assert_performance("analytic_criterion_agrees_with_whole_procedure_simulation");
    approximate.assert_performance(
        "analytic_criterion_agrees_with_whole_procedure_simulation_within_declared_allowance",
    );
}
