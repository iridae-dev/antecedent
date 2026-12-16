//! Design capabilities through their public routes, against the same independent truth the
//! kernel tests use: textbook back-door and front-door sets worked out by hand, the closed-form
//! normal linear-loss EVSI, the two-point binomial bet (`EVSI(n = 2) = 1/16`,
//! `EVSI(n = 4) = 11/128`), the enumerated three-state guessing decision, the stratified
//! quantiles of equally weighted prior sources, and the hand-derived sufficient subsets of a
//! failed back-door contract.
//!
//! The external signal and update (a supplied likelihood and a supplied posterior, each valued
//! by the ranking: predictive 1/2, posteriors 3/4 and 1/4, EVSI 1/4, EVPI 1/2), the durable
//! study candidate (its hand-derived evidence offer and canonical identity) and the proposal
//! receipt (a sufficient study ranked ahead of a cheaper-net insufficient one, verified against
//! the retained artifacts, re-identified on arrival) are exercised the same way.
//!
//! Each test reaches a facade route (a compiled program of `antecedent::analysis`, the design
//! ranking, the evidence plan or the repair receipt consumer) and never the kernel. The routes
//! return plain data, so each test names the unit its assertions are about.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::design_planning_programs::compile_identification_repair;
use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent::analysis::evidence_plan::{
    EvidencePlanRequest, EvidenceValueRequest, PlanOutcome, STUDY_POPULATION, plan_over_routes,
};
use antecedent::analysis::input_decision_programs::{
    compile_evidence_obligations, compile_prior_signal_adaptation,
};
use antecedent::analysis::repair::{consume_repair_artifact, unresolved_obligations};
use antecedent::design::failure_routes;
use antecedent::design::proposal_receipt as receipts;
use antecedent::{BayesianConfig, Dag as StudyDag, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{
    EvidenceObligation, EvidenceObligationKind, EvidenceObligationSpec, ExternalCapability,
    ExternalScientificObject, ExternalTrustState, ObligationProvenance, ObligationRegime,
    ObligationScope, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
    SignalProviderContract,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalQuery, CausalSchemaBuilder, DistributionAvailability,
    ExecutionContext, SearchLimits, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::design_ranking_artifact::{DesignRankingArtifactWire, SealInputs, seal};
use antecedent_design::evsi::{CostToUtilityMap, evaluate_evsi};
use antecedent_design::evsi::{
    EvsiCandidate, EvsiRequest, IntegrationMethod, RankingBasis, StudyCostSpec,
};
use antecedent_design::prior_signal::{
    CandidateSignalSource, NativeSignalFamily, PriorSignalRequest, PriorSourceInput, SourceToTarget,
};
use antecedent_design::ranking::DesignRankingBasis;
use antecedent_design::signal::{ExternalLaw, ExternalSignal, ExternalSignalBody};
use antecedent_design::signal::{
    NativeGaussianMeanSignal, SignalLimits, SignalProvider, SignalRequest, SignalTrustLabel,
    SignalUpdateMode,
};
use antecedent_design::{
    AffineUtility, BackdoorRepairFamily, CandidateDesign, DecisionPrior, DecisionProblem,
    DesignCost, DesignRankConfig, DurableStudyCandidate, ExpectedEvidence, FailureRoute,
    RepairClassification, RepairConsumeLimits, RepairFamilyRef, RepairLimits, RepairObjective,
    RepairReportArtifact, SamplingPlan, StudyCostDeclaration, StudyKind, UnitRules,
};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_identify::{DerivationTrace, IdentificationPerformanceRecord, IdentificationResult};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::{
    DesignVariableRole, DesignVariableSummary, EstimandFingerprint, PriorCatalog, PriorSourceMeta,
    PriorSourceRef, TargetDesign,
};
use serde_json::json;

/// `EVSI = s * G(1)` with `s = 1/2` and `G(z) = phi(z) - z (1 - Phi(z))`.
const EVSI_GAUSSIAN: f64 = 0.041_657_735_293_843_15;
/// `EVPI = tau * G(1/2)` with `tau = 1`.
const EVPI_GAUSSIAN: f64 = 0.197_796_557_401_306_07;
const STATES: [f64; 3] = [0.2, 0.5, 0.8];

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

fn routed_unit(view: &antecedent::planner::PlanView) -> String {
    view.unit_support().expect("the route is bound to a unit").unit().to_owned()
}

fn dag(nodes: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(nodes);
    for (from, to) in edges {
        graph.insert_directed(DenseNodeId::from_raw(*from), DenseNodeId::from_raw(*to)).unwrap();
    }
    graph
}

fn failed(treatment: u32, outcome: u32) -> IdentificationResult {
    IdentificationResult::not_identified(
        CausalQuery::average_effect(AverageEffectQuery::binary_ate(v(treatment), v(outcome))),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    )
}

fn quantity(id: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: id.into(),
        variable_name: id.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn quantity_json(id: &str) -> serde_json::Value {
    serde_json::to_value(ScientificQuantityWire::from(&quantity(id))).unwrap()
}

fn monte_carlo() -> serde_json::Value {
    json!({"min_batches": 4, "max_batches": 4, "batch_size": 4, "rank_uncertainty_threshold": 0.0})
}

/// A jointly measured observational study in `population`.
fn observation(
    label: &str,
    population: &str,
    measured: &[u32],
    n: u64,
    units: u64,
    unit_label: &str,
) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind: StudyKind::Observation,
        population: Arc::from(population),
        interventions: vars(&[]),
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
        cost: StudyCostDeclaration { units, unit_label: Arc::from(unit_label), sample_budget: n },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(population),
            interventions: vars(&[]),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: vars(measured),
            distribution: DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

// ------------------------------------------------------------------ evidence obligations

/// T=0, Y=1; Z=2 and W=3 each cause both T and Y; I=4 only causes Z; D=5 is a child of T. The
/// minimal back-door set is {Z, W}: I is upstream of an already-blocked path and D is a
/// descendant of the treatment, which must never be adjusted for.
#[test]
fn compiled_obligations_name_the_minimal_backdoor_set_and_not_the_irrelevant_nodes() {
    antecedent::evidence_unit!("capability", "planning.evidence_obligations");
    let graph =
        Admg::from_dag(&dag(6, &[(0, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 2), (0, 5)])).unwrap();
    let ctx = ctx();
    let program =
        compile_evidence_obligations(failed(0, 1), graph, vec![v(0), v(1)], "pop", None, &ctx)
            .unwrap();
    assert_eq!(routed_unit(&program.plan_view()), "planning.evidence_obligations");
    let obligations = program.execute(&ctx).unwrap();
    let backdoor: Vec<_> =
        obligations.iter().filter(|o| o.provenance.family.as_ref() == "backdoor").collect();
    assert_eq!(backdoor.len(), 1);
    let joint = backdoor[0];
    assert_eq!(joint.kind, EvidenceObligationKind::ProvideJointLaw);
    assert_eq!(joint.provenance.proof_step.as_deref(), Some("backdoor.adjustment_set:0,1,2,3"));
    let raw: Vec<u32> = joint.variables.iter().map(|x| x.raw()).collect();
    assert_eq!(raw, vec![0, 1, 2, 3]);
}

// ------------------------------------------------------------------ identification repair

/// T=0 -> M=1 -> Y=2 with U=3 confounding T and Y; only T and Y are observed. By the front-door
/// theorem the route owes one joint law over (T, M, Y) with the mediator set {M} as proof step,
/// so a study measuring (T, M, Y) jointly repairs it and one measuring (T, Y) does not.
#[test]
fn compiled_repair_owes_the_front_door_mediator_as_a_joint_law_and_verifies_the_mediator_study() {
    antecedent::evidence_unit!("capability", "planning.identification_repair");
    let graph = Admg::from_dag(&dag(4, &[(0, 1), (1, 2), (3, 0), (3, 2)])).unwrap();
    let routes = failure_routes(&failed(0, 2), &graph, &[v(0), v(2)], "pop", None).unwrap();
    let front = routes
        .routes
        .into_iter()
        .find(|route| matches!(route, FailureRoute::FrontDoor(_)))
        .expect("the front-door route is open");
    let mediator = observation("mediator cohort", "pop", &[0, 1, 2], 200, 4, "USD");
    let blind = observation("blind registry", "pop", &[0, 2], 200, 1, "USD");
    let ctx = ctx();
    let program = compile_identification_repair(
        front,
        vec![mediator.clone(), blind.clone()],
        RepairObjective::MinimizeCost,
        RepairLimits::default(),
        &ctx,
    )
    .unwrap();
    assert_eq!(routed_unit(&program.plan_view()), "planning.identification_repair");

    let owed = unresolved_obligations(program.contract().family());
    let steps: Vec<_> = owed
        .iter()
        .filter(|o| o.provenance.family.as_ref() == "frontdoor")
        .map(|o| o.provenance.proof_step.as_deref().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(steps, vec!["frontdoor.mediator_set:1"]);
    let joint = owed.iter().find(|o| o.provenance.family.as_ref() == "frontdoor").unwrap();
    assert_eq!(joint.kind, EvidenceObligationKind::ProvideJointLaw);
    assert_eq!(joint.variables.iter().map(|x| x.raw()).collect::<Vec<_>>(), vec![0, 1, 2]);

    let report = program.execute(&ctx).unwrap();
    let single = |study: &DurableStudyCandidate| {
        let id = study.semantic_id();
        report.outcomes.iter().find(|o| o.candidates == [id.clone()]).unwrap().classification
    };
    assert_eq!(single(&mediator), RepairClassification::VerifiedSufficient);
    assert_eq!(single(&blind), RepairClassification::Insufficient);
    assert_eq!(report.best().unwrap().candidates, [mediator.semantic_id()]);
}

// ------------------------------------------------------------------ repair search receipt

/// Nodes T=0, Y=1, Z1=2, Z2=3, W=4, D=5; edges Z1->T, Z1->Y, Z2->T, Z2->Y, T->Y, W->Z1, T->D.
/// The only minimal adjustment set is {Z1, Z2}, read from one joint law, so a subset repairs the
/// contract exactly when it contains `full` (T,Y,Z1,Z2,W,D; cost 30, budget 100) or `minimal`
/// (T,Y,Z1,Z2; cost 20, budget 200). The cheapest repair is {minimal} (20) and, by sample
/// budget, {full} (100), although `decoy` (cost 1) is the cheapest single study.
#[test]
fn consumed_repair_receipt_replays_exactly_the_hand_derived_sufficient_subsets_and_best() {
    antecedent::evidence_unit!("capability", "design_based.repair_search_receipt");
    let family = || {
        BackdoorRepairFamily::try_new(
            dag(6, &[(2, 0), (2, 1), (3, 0), (3, 1), (0, 1), (4, 2), (0, 5)]),
            v(0),
            v(1),
            "pop",
            [v(0), v(1)],
            &[],
        )
        .unwrap()
    };
    let mut full = observation("full", "pop", &[0, 1, 2, 3, 4, 5], 200, 30, "USD");
    full.cost.sample_budget = 100;
    let candidates = vec![
        full,
        observation("minimal", "pop", &[0, 1, 2, 3], 200, 20, "USD"),
        observation("cheap", "pop", &[0, 1, 2], 200, 5, "USD"),
        observation("decoy", "pop", &[0, 1, 4, 5], 200, 1, "USD"),
    ];
    let id = |label: &str| {
        candidates.iter().find(|c| &*c.label == label).unwrap().semantic_id().to_string()
    };
    let ctx = ctx();
    for (objective, best_label, best_cost, best_budget) in [
        (RepairObjective::MinimizeCost, "minimal", 20, 200),
        (RepairObjective::MinimizeSampleBudget, "full", 30, 100),
    ] {
        let report = compile_identification_repair(
            family(),
            candidates.clone(),
            objective,
            RepairLimits::default(),
            &ctx,
        )
        .unwrap()
        .execute(&ctx)
        .unwrap();
        let artifact =
            RepairReportArtifact::build(RepairFamilyRef::Backdoor(&family()), &candidates, &report)
                .unwrap();
        let (_, replayed) = consume_repair_artifact(
            &artifact.to_bytes("repair-receipt").unwrap(),
            RepairConsumeLimits::default(),
            &ctx,
        )
        .unwrap();
        let (full, minimal) = (id("full"), id("minimal"));
        for outcome in &replayed.outcomes {
            let has = |id: &String| outcome.candidates.iter().any(|c| &**c == id.as_str());
            let expected = if has(&full) || has(&minimal) {
                RepairClassification::VerifiedSufficient
            } else {
                RepairClassification::Insufficient
            };
            assert_eq!(outcome.classification, expected, "{:?}", outcome.candidates);
        }
        let best = replayed.best().expect("a verified repair exists");
        assert_eq!(best.candidates.len(), 1);
        assert_eq!(&*best.candidates[0], id(best_label).as_str());
        assert_eq!(best.cost_units, best_cost);
        assert_eq!(best.sample_budget, best_budget);
        assert!(best.derivation.as_ref().unwrap().verified);
    }
}

// ------------------------------------------------------------------ evsi

/// A Bayesian study of a binary treatment's effect: the parameter-posterior belief an EVSI
/// program compiles against. Nothing is fitted; `execute` scores the declared prior.
fn evsi_belief_study() -> Study {
    let schema = CausalSchemaBuilder::new()
        .continuous("t")
        .treatment()
        .continuous("y")
        .outcome()
        .build()
        .unwrap();
    let columns: [(&str, &[f64]); 2] = [
        ("t", &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        ("y", &[1.1, 3.0, 0.9, 3.1, 1.0, 2.9, 1.0, 3.0]),
    ];
    let data = TabularData::try_from_schema_f64(schema.clone(), columns).unwrap();
    let graph = StudyDag::from_named_edges(&schema, &[("t", "y")]).unwrap();
    let query =
        AverageEffectQuery::binary_ate(schema.id_of("t").unwrap(), schema.id_of("y").unwrap());
    Study::tabular(data)
        .graph(graph)
        .query(query)
        .inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(256).prior_scale(1.0e6),
        ))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// Stay pays 0 and treat pays theta; prior N(1/2, 1); n = 4 observations of noise variance 12.
/// The posterior mean is preposteriorly N(1/2, 1/4), the break-even state is 0, so
/// `EVSI = (1/2) G(1)` and `EVPI = G(1/2)`, integrated exactly.
#[test]
fn compiled_evsi_program_matches_the_closed_form_normal_linear_loss_value() {
    antecedent::evidence_unit!("capability", "propagation_chain.evsi_attached_decision");
    let utility = AffineUtility::new(vec![0.0, 0.0], vec![0.0, 1.0]).unwrap();
    let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
    let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
    let provider: Arc<dyn SignalProvider> = Arc::new(NativeGaussianMeanSignal::new(12.0).unwrap());
    let request = EvsiRequest {
        decision_contract_identity: "contract-1".into(),
        utility_unit: "utility".into(),
        action_ids: vec!["stay".into(), "treat".into()],
        candidates: vec![EvsiCandidate {
            semantic_id: "gauss".into(),
            design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples: 4,
                cost: DesignCost::zero(),
                tag: 0,
            }),
            signal_request: SignalRequest {
                candidate_id: "gauss".into(),
                prior_id: "prior-1".into(),
                state_quantity: quantity("schema:theta"),
                observation_quantity: quantity("schema:signal"),
                sample_size: 4,
                rng_seed: 11,
                evidence_lineage: vec!["snapshot:a".into()],
                conditional_independence: "iid_given_state".into(),
                limits: SignalLimits::default(),
            },
            provider,
            cost: StudyCostSpec { amount: 0.0, unit: "utility".into() },
            reused_observation_ids: vec!["obs-future".into()],
        }],
        cost_map: None,
        require_net_value: false,
        prior_observation_ids: vec!["obs-prior".into()],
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
    };
    let ctx = ctx();
    let program = evsi_belief_study().compile_evsi_program(&problem, &request, &ctx).unwrap();
    assert_eq!(routed_unit(&program.plan_view()), "propagation_chain.evsi_attached_decision");
    let evaluated = program.execute(&problem, &prior, &ctx).unwrap();
    let report = evaluated.report();
    let row = &report.candidates[0];
    close(row.evsi, EVSI_GAUSSIAN, 1e-7, "EVSI");
    close(row.evpi, EVPI_GAUSSIAN, 1e-7, "EVPI");
    assert_eq!(row.integration.method, IntegrationMethod::Exact);
    assert!(row.integration.converged);
    close(row.integration.stderr, 0.0, 0.0, "integration standard error");
    assert_eq!(row.sample_size, 4);
    assert_eq!(row.provider_trust, SignalTrustLabel::NativeSupported);
    assert_eq!(row.update_mode, SignalUpdateMode::NativeUpdate);
    // The prior value of treating is mu0 = 1/2 > 0, so the Bayes action is "treat".
    assert_eq!(report.bayes_action, 1);
    close(report.prior_expected_utility, 0.5, 1e-12, "prior expected utility");
    assert!(row.net_value.is_none() && row.study_cost_utility.is_none());
    assert_eq!(report.basis, RankingBasis::Evsi);
}

// ------------------------------------------------------------------ ranking artifact

/// Guess 0 (utility `1 - theta`) or 1 (utility `theta`) under the uniform prior on
/// {1/5, 1/2, 4/5}. `EVSI` of a one-observation binary signal with `P(y = 1 | theta) = f(theta)`,
/// enumerated over the states and both observations.
fn enumerated_evsi(f: impl Fn(f64) -> f64) -> f64 {
    let utility = |action: usize, theta: f64| if action == 0 { 1.0 - theta } else { theta };
    let prior_value = (0..2)
        .map(|a| STATES.iter().map(|t| utility(a, *t)).sum::<f64>() / 3.0)
        .fold(f64::MIN, f64::max);
    let posterior_value: f64 = [1_u8, 0]
        .into_iter()
        .map(|y| {
            let likelihood = |t: f64| if y == 1 { f(t) } else { 1.0 - f(t) };
            (0..2)
                .map(|a| STATES.iter().map(|t| likelihood(*t) * utility(a, *t)).sum::<f64>() / 3.0)
                .fold(f64::MIN, f64::max)
        })
        .sum();
    posterior_value - prior_value
}

/// The externally computed posterior law for `f`, by Bayes over the three equal states.
fn posterior_law(f: impl Fn(f64) -> f64) -> serde_json::Value {
    let predictive_one = STATES.iter().map(|t| f(*t)).sum::<f64>() / 3.0;
    let row = |y: u8| -> Vec<f64> {
        let likelihood = |t: f64| if y == 1 { f(t) } else { 1.0 - f(t) };
        let predictive = STATES.iter().map(|t| likelihood(*t)).sum::<f64>() / 3.0;
        STATES.iter().map(|t| likelihood(*t) / 3.0 / predictive).collect()
    };
    json!({
        "mode": "posterior",
        "states": STATES,
        "statistics": [0.0, 1.0],
        "predictive": [1.0 - predictive_one, predictive_one],
        "posterior": [row(0), row(1)],
    })
}

fn step(t: f64) -> f64 {
    if t < 0.4 {
        0.1
    } else if t > 0.6 {
        0.9
    } else {
        0.5
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn external_candidate(id: &str, law: serde_json::Value, cost: f64) -> serde_json::Value {
    json!({
        "semantic_id": id,
        "sample_size": 1,
        "cost": {"amount": cost, "unit": "utility"},
        "reused_observation_ids": ["obs-future"],
        "signal": {
            "prior_id": "prior-1",
            "state_quantity": quantity_json("schema:state"),
            "observation_quantity": quantity_json("schema:signal"),
            "rng_seed": 3,
            "evidence_lineage": ["snapshot:a"],
            "conditional_independence": "iid_given_state",
        },
        "provider": {
            "kind": "external",
            "provider_id": "lab",
            "object_id": format!("signal-{id}"),
            "version_id": "v1",
            "snapshot_id": "snap",
            "attestor": "lab-qa",
            "law": law,
        },
    })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn ranking_wire(candidates: Vec<serde_json::Value>) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": {
            "contract_identity": "contract-1",
            "utility_unit": "utility",
            "action_ids": ["guess0", "guess1"],
            "intercepts": [1.0, 0.0],
            "slopes": [-1.0, 1.0],
            "prior": {"kind": "draws", "states": STATES},
        },
        "candidates": candidates,
        "cost_map": {"cost_unit": "utility", "utility_unit": "utility", "utility_per_cost": 1.0},
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "monte_carlo": monte_carlo(),
    }))
    .unwrap()
}

fn three_signals() -> Vec<serde_json::Value> {
    vec![
        external_candidate("A", posterior_law(|t| t), 0.02),
        external_candidate("B", posterior_law(step), 0.09),
        external_candidate("C", posterior_law(|t| 0.25 + t / 2.0), 0.01),
    ]
}

/// Signals A (`f = theta`, EVSI 3/25), B (a step, 4/25) and C (`1/4 + theta/2`, 3/50) cost
/// 1/50, 9/100 and 1/100: the nets 1/10, 7/100 and 1/20 order them A, B, C, whereas EVSI alone
/// orders them B, A, C. EVPI is 1/5. The declaration order does not change the ranking.
#[test]
fn design_ranking_orders_by_net_value_matching_the_enumerated_evsi_and_cost() {
    antecedent::evidence_unit!("capability", "planning.design_ranking_evaluation");
    close(enumerated_evsi(|t| t), 3.0 / 25.0, 1e-12, "A by enumeration");
    close(enumerated_evsi(step), 4.0 / 25.0, 1e-12, "B by enumeration");
    close(enumerated_evsi(|t| 0.25 + t / 2.0), 3.0 / 50.0, 1e-12, "C by enumeration");

    let ctx = ctx();
    let forward = evaluate(ranking_wire(three_signals()), &ctx).unwrap();
    let prepared =
        antecedent::analysis::design_ranking::prepare(ranking_wire(three_signals()), &ctx).unwrap();
    let expected = forward.export("ranking").unwrap();
    for _ in 0..2 {
        let repeated = prepared.run(&ctx).unwrap();
        assert_eq!(repeated.export("ranking").unwrap(), expected);
        assert_eq!(repeated.identity(), forward.identity());
    }
    let mut reversed_input = three_signals();
    reversed_input.reverse();
    let reversed = evaluate(ranking_wire(reversed_input), &ctx).unwrap();

    let ranking = forward.ranking();
    assert_eq!(ranking.basis, DesignRankingBasis::NetValue);
    let mut entries = ranking.entries.clone();
    entries.sort_by_key(|row| row.rank);
    let ids: Vec<&str> = entries.iter().map(|e| e.semantic_id.as_str()).collect();
    assert_eq!(ids, vec!["A", "B", "C"], "ordered by net value, not by EVSI");
    let expected = [
        ("A", enumerated_evsi(|t| t), 0.02),
        ("B", enumerated_evsi(step), 0.09),
        ("C", enumerated_evsi(|t| 0.25 + t / 2.0), 0.01),
    ];
    for (entry, (id, evsi, cost)) in entries.iter().zip(expected) {
        assert_eq!(entry.semantic_id, id);
        close(entry.evsi, evsi, 1e-12, id);
        close(entry.net_value.unwrap(), evsi - cost, 1e-12, id);
        close(entry.evpi, 0.2, 1e-12, "EVPI");
    }
    assert!(entries[1].evsi > entries[0].evsi);
    assert_eq!(forward.ranking(), reversed.ranking());
    assert_eq!(forward.identity(), reversed.identity());
}

/// A belief of weighted draws: `theta` is 1/4 with weight 3/5 and 3/4 with weight 2/5. Abstain
/// pays 0 and bet pays `theta - 1/2`. The prior mean 9/20 puts the prior value at 0, so EVPI is
/// 2/5 * 1/4 = 1/10. One binomial trial has P(1) = 9/20 and E[theta^2] = 21/80, so after a
/// success the posterior mean is 7/12 and betting is worth 9/20 * 1/12 = 3/80, whereas after a
/// failure the posterior mean 15/44 does not bet: EVSI = 3/80. A candidate that names another
/// belief is refused.
#[test]
fn design_ranking_values_a_weighted_draws_belief_by_the_enumerated_evsi() {
    antecedent::evidence_unit!("capability", "planning.design_ranking_evaluation");
    let wire = |prior_id: &str| -> DesignRankingRequestWire {
        serde_json::from_value(json!({
            "decision": {
                "contract_identity": "contract-1",
                "utility_unit": "utility",
                "action_ids": ["abstain", "bet"],
                "intercepts": [0.0, -0.5],
                "slopes": [0.0, 1.0],
                "prior": {
                    "kind": "weighted_draws",
                    "states": [0.25, 0.75],
                    "weights": [0.6, 0.4],
                    "identity": "belief-1",
                },
            },
            "candidates": [{
                "semantic_id": "trial",
                "sample_size": 1,
                "cost": {"amount": 0.0, "unit": "utility"},
                "reused_observation_ids": ["obs-future"],
                "signal": {
                    "prior_id": prior_id,
                    "state_quantity": quantity_json("schema:theta"),
                    "observation_quantity": quantity_json("schema:signal"),
                    "rng_seed": 11,
                    "evidence_lineage": ["snapshot:a"],
                    "conditional_independence": "iid_given_state",
                },
                "provider": {"kind": "binomial"},
            }],
            "prior_observation_ids": ["obs-prior"],
            "rng_seed": 5,
            "monte_carlo": monte_carlo(),
        }))
        .unwrap()
    };
    let evaluation = evaluate(wire("belief-1"), &ctx()).unwrap();
    let entry = &evaluation.ranking().entries[0];
    close(entry.evsi, 3.0 / 80.0, 1e-12, "EVSI");
    close(entry.evpi, 1.0 / 10.0, 1e-12, "EVPI");
    let refusal = evaluate(wire("another-belief"), &ctx()).unwrap_err();
    assert!(
        matches!(
            &refusal,
            antecedent::analysis::design_ranking::DesignRankingError::SignalBeliefMismatch(_)
        ),
        "{refusal:?}"
    );
    let typed = refusal.refusal().expect("a typed refusal");
    assert_eq!(typed.code, "invalid_argument");
    assert_eq!(
        typed.detail,
        antecedent_core::reason_details::design_ranking::SIGNAL_BELIEF_MISMATCH
    );
}

// ------------------------------------------------------------------ evidence plan

/// The bet: abstain pays 0 and bet pays `theta - 1/2` under the two-point prior
/// `theta in {1/4, 3/4}`, valued with one binomial study of the declared sample size.
fn bet_value(per_cost: f64) -> EvidenceValueRequest {
    let study = |label: &str| {
        json!({
            "label": label,
            "signal": {
                "prior_id": "prior-1",
                "state_quantity": quantity_json("schema:theta"),
                "observation_quantity": quantity_json("schema:signal"),
                "rng_seed": 11,
                "evidence_lineage": ["snapshot:a"],
                "conditional_independence": "iid_given_state",
            },
            "provider": {"kind": "binomial"},
        })
    };
    serde_json::from_value(json!({
        "decision": {
            "contract_identity": "contract-1",
            "utility_unit": "utility",
            "action_ids": ["abstain", "bet"],
            "intercepts": [0.0, -0.5],
            "slopes": [0.0, 1.0],
            "prior": {"kind": "draws", "states": [0.25, 0.75]},
        },
        "studies": [study("cheap cohort"), study("large cohort")],
        "cost_map": {"cost_unit": "usd", "utility_unit": "utility", "utility_per_cost": per_cost},
        "rng_seed": 5,
        "monte_carlo": monte_carlo(),
    }))
    .unwrap()
}

/// T=0, Y=1, Z=2 with Z confounding T -> Y and only T and Y observed: a study measuring Z with T
/// and Y repairs the back-door route, one measuring only T and Y does not. Under the bet,
/// `EVSI(n = 2) = 1/16` and `EVSI(n = 4) = 11/128`, so at 0.01 utility per usd the nets are
/// `1/16 - 0.01` (cheap, 1 usd) and `11/128 - 0.03` (large, 3 usd): large first. At 0.02 the
/// verified pair reverses; the study that cannot identify is last either way.
#[test]
#[allow(deprecated)] // covers the deprecated calibration slot, kept until 4.0
fn evidence_plan_puts_verified_studies_first_ordered_by_net_value_under_the_cost_map() {
    antecedent::evidence_unit!("capability", "planning.evidence_plan_over_routes");
    let graph = Admg::from_dag(&dag(3, &[(0, 1), (2, 0), (2, 1)])).unwrap();
    let routes =
        failure_routes(&failed(0, 1), &graph, &[v(0), v(1)], STUDY_POPULATION, None).unwrap();
    let cheap = observation("cheap cohort", STUDY_POPULATION, &[0, 1, 2], 2, 1, "usd");
    let large = observation("large cohort", STUDY_POPULATION, &[0, 1, 2], 4, 3, "usd");
    let blind = observation("blind registry", STUDY_POPULATION, &[0, 1], 4, 1, "usd");
    let names = || vec!["t".to_owned(), "y".to_owned(), "z".to_owned()];
    let request = |per_cost: f64| EvidencePlanRequest {
        candidates: vec![cheap.clone(), large.clone(), blind.clone()],
        objective: RepairObjective::MinimizeCost,
        limits: RepairLimits {
            search: SearchLimits { operations: 1000, depth: 2 },
            memory_limit_bytes: 16 * 1024 * 1024,
        },
        sensitivity: None,
        value: Some(bet_value(per_cost)),
    };
    let ctx = ctx();
    let backdoor_order = |plan: &antecedent::analysis::evidence_plan::EvidencePlan| {
        plan.options
            .iter()
            .filter(|o| o.route == "backdoor")
            .map(|o| o.labels[0].to_string())
            .collect::<Vec<_>>()
    };

    let result = plan_over_routes(&routes, names(), &request(0.01), &ctx).unwrap();
    let prepared = antecedent::analysis::evidence_plan::prepare_over_routes(
        routes.clone(),
        names(),
        request(0.01),
        &ctx,
    )
    .unwrap();
    let expected = result.export("evidence").unwrap();
    for _ in 0..2 {
        assert_eq!(prepared.run(&ctx).unwrap().export("evidence").unwrap(), expected);
    }
    let plan = &result.plan;
    assert_eq!(plan.outcome, PlanOutcome::Closing);
    assert_eq!(plan.status(), None);
    assert_eq!(backdoor_order(plan), ["large cohort", "cheap cohort", "blind registry"]);
    // The identification gate comes first: no verified option follows an unverified one.
    let gates: Vec<bool> =
        plan.options.iter().map(|o| o.gate == RepairClassification::VerifiedSufficient).collect();
    assert!(gates.windows(2).all(|pair| pair[0] || !pair[1]), "{gates:?}");
    let option = |label: &str| {
        plan.options.iter().find(|o| o.route == "backdoor" && &*o.labels[0] == label).unwrap()
    };
    let large_value = option("large cohort").value.as_ref().unwrap();
    close(large_value.evsi, 11.0 / 128.0, 1e-12, "EVSI(n = 4)");
    close(large_value.net_value.unwrap(), 11.0 / 128.0 - 0.03, 1e-12, "net(large)");
    let cheap_value = option("cheap cohort").value.as_ref().unwrap();
    close(cheap_value.evsi, 1.0 / 16.0, 1e-12, "EVSI(n = 2)");
    close(cheap_value.net_value.unwrap(), 1.0 / 16.0 - 0.01, 1e-12, "net(cheap)");
    let large_option = option("large cohort");
    assert!(large_option.resolves.len() == 1 && large_option.unresolved.is_empty());
    let blind_option = option("blind registry");
    assert_eq!(blind_option.gate, RepairClassification::Insufficient);
    assert_eq!(blind_option.unresolved.len(), 1);
    assert_eq!(plan.ranking_guarantee(), "point_only");
    assert_eq!(plan.calibration(), "not_measured");

    // A dearer cost map reverses the verified pair, never the gate.
    let dear = plan_over_routes(&routes, names(), &request(0.02), &ctx).unwrap();
    assert_eq!(backdoor_order(&dear.plan), ["cheap cohort", "large cohort", "blind registry"]);
}

// ------------------------------------------------------------------ prior signal planning

fn source_meta(id: &str) -> PriorSourceRef {
    PriorSourceRef::from_meta(
        PriorSourceMeta::new(
            id,
            EstimandFingerprint::new("ate", "t", "y"),
            "NonparametricallyIdentified",
        )
        .with_design(vec![
            DesignVariableSummary::new("t", DesignVariableRole::Treatment),
            DesignVariableSummary::new("y", DesignVariableRole::Outcome),
        ]),
    )
}

fn prior_source(id: &str, draws: &[f64], observations: &[&str]) -> PriorSourceInput {
    PriorSourceInput {
        artifact_id: id.into(),
        source_population: "target".into(),
        draws: draws.to_vec(),
        weight: 1.0,
        prior_strength: 1.0,
        conflict_shrinkage: 0.0,
        lineage: vec![format!("lineage:{id}")],
        observation_ids: observations.iter().copied().map(str::to_owned).collect(),
        source_to_target: SourceToTarget::Identity,
    }
}

/// Two equally weighted sources A {0.2, 0.4} and B {0.6, 0.8} at resolution 4 get quotas 2 and
/// 2; each contributes the stratified quantiles `sorted[floor((2j + 1) len / (2 count))]`, i.e.
/// indices 0 and 1, so the pooled draws are 0.2, 0.4, 0.6, 0.8 and the pooled mean is
/// `0.5 * 0.3 + 0.5 * 0.7 = 1/2`. Three source observations are checked and none overlaps.
#[test]
fn compiled_prior_signal_adaptation_pools_equal_sources_into_the_enumerated_draws_and_a_signal() {
    antecedent::evidence_unit!("capability", "planning.prior_signal_adaptation");
    let catalog = PriorCatalog::from_sources(vec![source_meta("A"), source_meta("B")]);
    let target = TargetDesign::new(EstimandFingerprint::new("ate", "t", "y"), ["t", "y"]);
    let request = PriorSignalRequest {
        prior_id: "prior-1".into(),
        sources: vec![
            prior_source("A", &[0.2, 0.4], &["obs-a1", "obs-a2"]),
            prior_source("B", &[0.6, 0.8], &["obs-b1"]),
        ],
        signal: CandidateSignalSource::Native(NativeSignalFamily::Binomial),
        target_population: "target".into(),
        transport: None,
        candidate_observation_ids: vec!["future-1".into()],
        resolution: 4,
    };
    let ctx = ctx();
    let program = compile_prior_signal_adaptation(catalog, target, request, &ctx).unwrap();
    assert_eq!(routed_unit(&program.plan_view()), "planning.prior_signal_adaptation");
    let adapted = program.execute(&ctx).unwrap();
    let DecisionPrior::Draws(draws) = &adapted.prior else {
        panic!("the adapter emits equally weighted draws");
    };
    assert_eq!(draws.len(), 4);
    for (got, want) in draws.iter().zip([0.2, 0.4, 0.6, 0.8]) {
        close(*got, want, 1e-12, "pooled draw");
    }
    let d = &adapted.diagnostics;
    assert_eq!(d.source_ids, vec!["A".to_owned(), "B".to_owned()]);
    assert_eq!(d.effective_weights.len(), 2);
    for weight in &d.effective_weights {
        close(*weight, 0.5, 1e-12, "effective weight");
    }
    assert_eq!(d.draws_allocated, vec![2, 2]);
    close(d.pooled_mean, 0.5, 1e-12, "pooled mean");
    assert_eq!(d.lineage, vec!["lineage:A".to_owned(), "lineage:B".to_owned()]);
    assert_eq!(d.observations_checked, 3);
    assert!(d.overlapping_observations.is_empty());
    assert_eq!(adapted.prior_id, "prior-1");
    // The prior is paired with a real signal provider that answers an exact request.
    let signal_request = SignalRequest {
        candidate_id: "study".into(),
        prior_id: adapted.prior_id.clone(),
        state_quantity: quantity("schema:p"),
        observation_quantity: quantity("schema:k"),
        sample_size: 10,
        rng_seed: 1,
        evidence_lineage: d.lineage.clone(),
        conditional_independence: "iid_given_state".into(),
        limits: SignalLimits::default(),
    };
    assert!(adapted.provider.prepare(&signal_request).is_ok());
}

// ------------------------------------------------------------------ external signal

/// The frozen external signal: a binary state with prior 1/2 and a signal of sensitivity and
/// specificity 3/4. `lik[y][k] = P(signal = y | state_k)`.
const SIGNAL_LIK: [[f64; 2]; 2] = [[0.75, 0.25], [0.25, 0.75]];

/// Guessing utility 1 for the right state: by enumeration over the two states and two signals,
/// the prior value is 1/2 and the post-signal value is 3/4, so EVSI = 1/4 and EVPI = 1 - 1/2.
fn frozen_signal_truth() -> (f64, f64) {
    let utility = |action: usize, state: usize| if action == state { 1.0 } else { 0.0 };
    let prior_value =
        (0..2).map(|a| (0..2).map(|k| 0.5 * utility(a, k)).sum::<f64>()).fold(f64::MIN, f64::max);
    let posterior_value: f64 = (0..2)
        .map(|y| {
            (0..2)
                .map(|a| (0..2).map(|k| 0.5 * SIGNAL_LIK[y][k] * utility(a, k)).sum::<f64>())
                .fold(f64::MIN, f64::max)
        })
        .sum();
    let perfect_value: f64 = (0..2).map(|k| 0.5 * utility(k, k)).sum();
    (posterior_value - prior_value, perfect_value - prior_value)
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn guess_ranking_wire(candidate: serde_json::Value) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": {
            "contract_identity": "contract-1",
            "utility_unit": "utility",
            "action_ids": ["guess0", "guess1"],
            "intercepts": [1.0, 0.0],
            "slopes": [-1.0, 1.0],
            "prior": {"kind": "draws", "states": [0.0, 1.0]},
        },
        "candidates": [candidate],
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a"],
        "rng_seed": 5,
        "monte_carlo": monte_carlo(),
    }))
    .unwrap()
}

#[test]
fn external_likelihood_and_posterior_signals_give_the_frozen_update_values() {
    antecedent::evidence_unit!("capability", "planning.design_external_signal");
    let (evsi, evpi) = frozen_signal_truth();
    close(evsi, 0.25, 1e-15, "enumerated EVSI");
    close(evpi, 0.5, 1e-15, "enumerated EVPI");
    let likelihood = json!({
        "mode": "likelihood",
        "states": [0.0, 1.0],
        "statistics": [0.0, 1.0],
        "probabilities": SIGNAL_LIK,
    });
    // The posterior the supplier computes by Bayes from the same law: P(signal = 1) = 1/2,
    // P(theta = 1 | signal = 1) = 3/4 and P(theta = 1 | signal = 0) = 1/4.
    let posterior = json!({
        "mode": "posterior",
        "states": [0.0, 1.0],
        "statistics": [0.0, 1.0],
        "predictive": [0.5, 0.5],
        "posterior": [[0.75, 0.25], [0.25, 0.75]],
    });
    let values = json!({
        "mode": "decision_values",
        "branch_probabilities": [0.5, 0.5],
        "action_ids": ["guess0", "guess1"],
        "values": [[0.75, 0.25], [0.25, 0.75]],
    });
    let ctx = ctx();
    for (law, mode, method) in [
        (likelihood, SignalUpdateMode::NativeUpdate, IntegrationMethod::Exact),
        (posterior, SignalUpdateMode::ExternalPosterior, IntegrationMethod::Exact),
        (
            values.clone(),
            SignalUpdateMode::ExternalDecisionValues,
            IntegrationMethod::ExternallyComputed,
        ),
    ] {
        let evaluated =
            evaluate(guess_ranking_wire(external_candidate("study", law, 0.0)), &ctx).unwrap();
        let report = evaluated.report();
        close(report.prior_expected_utility, 0.5, 1e-12, "prior expected utility");
        let row = &report.candidates[0];
        close(row.evsi, evsi, 1e-12, "EVSI");
        close(row.evpi, evpi, 1e-12, "EVPI");
        assert_eq!(row.integration.method, method);
        assert_eq!(row.update_mode, mode);
        assert_eq!(row.provider_trust, SignalTrustLabel::ExternallyAttested);
        assert_eq!(row.sample_size, 1);
    }
    let mut incoherent = values;
    incoherent["values"] = json!([[1.0, 0.3], [0.0, 0.7]]);
    // Both actions still average to 1/2, but neither branch can come from
    // the same posterior for both actions: the action values always sum to 1.
    let Err(error) =
        evaluate(guess_ranking_wire(external_candidate("study", incoherent, 0.0)), &ctx)
    else {
        panic!("a prospective posterior cannot give these two action values");
    };
    assert_eq!(
        error.refusal().unwrap().detail,
        antecedent_core::reason_details::evsi::DECISION_VALUES_INCOHERENT,
    );
}

// ------------------------------------------------------------------ durable study candidate

fn joint_candidate() -> DurableStudyCandidate {
    let evidence = |measured: &[u32], joint: bool| ExpectedEvidence {
        population: Arc::from("T"),
        interventions: vars(&[0]),
        intervention_values: Arc::from([antecedent_core::InterventionAssignment {
            variable: v(0),
            value: antecedent_core::Value::f64(1.0),
        }]),
        conditioned_on: Arc::from([]),
        measured: vars(measured),
        distribution: if joint {
            DistributionAvailability::Joint
        } else {
            DistributionAvailability::SeparateMarginals { variables: vars(measured) }
        },
    };
    DurableStudyCandidate {
        label: Arc::from("trial-1"),
        kind: StudyKind::Experiment,
        population: Arc::from("T"),
        interventions: vars(&[0]),
        measured: vars(&[1, 2]),
        joint_measurement: true,
        sample_size: 100,
        recruitment: Arc::from("randomized recruitment at three sites"),
        timing: Arc::from("12 week follow-up"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: Some(Arc::from("site")),
            whole_cluster_sampling: true,
        },
        cost: StudyCostDeclaration { units: 10, unit_label: Arc::from("USD"), sample_budget: 100 },
        feasible: true,
        feasibility_notes: Arc::from([Arc::from("treatment is manipulable")]),
        expected_evidence: Arc::from([evidence(&[1, 2], true)]),
        external_provider: None,
    }
}

/// The joint law of (Y, Z) under do(A) in population T, as an evidence obligation.
fn joint_obligation() -> EvidenceObligation {
    EvidenceObligation::try_new(EvidenceObligationSpec {
        quantities: std::collections::BTreeMap::new(),
        kind: EvidenceObligationKind::ProvideJointLaw,
        scope: ObligationScope::Factor,
        variables: vars(&[1, 2]),
        population: Some(Arc::from("T")),
        regime: ObligationRegime {
            interventions: vars(&[0]),
            conditioned_on: Arc::from([]),
            joint: true,
        },
        reason: Arc::from("joint (Y, Z) under do(A) is required"),
        required_slots: Arc::from([Arc::from("factor:joint_yz")]),
        min_additional_samples: None,
        provenance: ObligationProvenance {
            family: Arc::from("transport"),
            source: Arc::from("contract:test"),
            proof_step: Some(Arc::from("leaf:2")),
        },
    })
    .unwrap()
}

/// Candidate C observes the joint (Y, Z) under do(A = 1) in population T with n = 100 and cost
/// 10 USD, so it offers one joint law with 100 additional samples that addresses the joint
/// obligation; its identity ignores order and label, and a candidate that claims a joint law
/// while observing separate regimes is refused.
#[test]
fn declared_joint_candidate_offers_the_joint_law_its_obligation_needs() {
    antecedent::evidence_unit!("capability", "planning.design_study_candidate");
    let wrong =
        ("design_signal_invalid", antecedent_core::reason_details::study_candidate::WRONG_CONTRACT);
    let candidate = joint_candidate();
    let (id, offers) = antecedent::design::declare_study_candidate(
        &candidate,
        &antecedent::prelude::ExecutionContext::production_default(0),
    )
    .unwrap();
    assert!(id.starts_with("sc1:"));
    assert_eq!(offers.len(), 1);
    assert!(offers[0].joint);
    assert_eq!(offers[0].additional_samples, Some(100));
    assert!(joint_obligation().addressed_by(&offers[0]));

    // The identity ignores the label and the order of the measured variables.
    let mut shuffled = candidate.clone();
    shuffled.label = Arc::from("renamed");
    shuffled.measured = vars(&[2, 1]);
    let (shuffled_id, _) = antecedent::design::declare_study_candidate(
        &shuffled,
        &antecedent::prelude::ExecutionContext::production_default(0),
    )
    .unwrap();
    assert_eq!(id, shuffled_id);
    // It tracks the sample size.
    let mut larger = candidate.clone();
    larger.sample_size = 101;
    let (larger_id, _) = antecedent::design::declare_study_candidate(
        &larger,
        &antecedent::prelude::ExecutionContext::production_default(0),
    )
    .unwrap();
    assert_ne!(id, larger_id);

    // Claiming a joint law while observing separate regimes is refused.
    let mut separate = candidate.clone();
    separate.joint_measurement = false;
    let error = antecedent::design::declare_study_candidate(
        &separate,
        &antecedent::prelude::ExecutionContext::production_default(0),
    )
    .unwrap_err();
    assert_eq!((error.code, error.detail), wrong);
    // A free study has no cost semantics and is refused.
    let mut free = candidate;
    free.cost.units = 0;
    let error = antecedent::design::declare_study_candidate(
        &free,
        &antecedent::prelude::ExecutionContext::production_default(0),
    )
    .unwrap_err();
    assert_eq!((error.code, error.detail), wrong);
}

// ------------------------------------------------------------------ proposal receipt

/// Back-door contract T=0, Y=1 with confounders Z1=2, Z2=3, an irrelevant cause I=4 of Z1 and a
/// descendant D=5 of T. The only minimal adjustment set is {Z1, Z2}.
fn receipt_family() -> BackdoorRepairFamily {
    let graph = dag(6, &[(2, 0), (2, 1), (3, 0), (3, 1), (0, 1), (4, 2), (0, 5)]);
    BackdoorRepairFamily::try_new(graph, v(0), v(1), "pop", [v(0), v(1)], &[]).unwrap()
}

fn receipt_signal_request(candidate: &str, n: u64) -> SignalRequest {
    SignalRequest {
        candidate_id: candidate.into(),
        prior_id: "prior-1".into(),
        state_quantity: quantity("schema:state"),
        observation_quantity: quantity("schema:signal"),
        sample_size: n,
        rng_seed: 3,
        evidence_lineage: vec!["snapshot:a".into()],
        conditional_independence: "iid_given_state".into(),
        limits: SignalLimits::default(),
    }
}

/// An externally attested signal of the given accuracy for a binary state with prior 1/2.
fn accuracy_signal(request: &SignalRequest, accuracy: f64) -> Arc<dyn SignalProvider> {
    let object = ExternalScientificObject::Signal(SignalProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "lab".into(),
            object_id: format!("signal-{}", request.candidate_id),
            version_id: "v1".into(),
            snapshot_id: "snap".into(),
            request_id: request.fingerprint(),
        },
        candidate_id: request.candidate_id.clone(),
        prior_id: request.prior_id.clone(),
        observation: request.observation_quantity.clone(),
        capabilities: vec![ExternalCapability::Sample, ExternalCapability::Update],
    });
    let trust = ExternalTrustState::attest(&object, "lab-qa").unwrap();
    let body = ExternalSignalBody {
        sample_size: request.sample_size,
        state_quantity: request.state_quantity.clone(),
        observation_quantity: request.observation_quantity.clone(),
        law: ExternalLaw::Posterior {
            states: vec![0.0, 1.0],
            statistics: vec![0.0, 1.0],
            predictive: vec![0.5, 0.5],
            posterior: vec![vec![accuracy, 1.0 - accuracy], vec![1.0 - accuracy, accuracy]],
        },
    };
    Arc::new(ExternalSignal::new(object, trust, body).unwrap())
}

fn ranked_study(study: &DurableStudyCandidate, accuracy: f64) -> EvsiCandidate {
    let id = study.semantic_id().to_string();
    let request = receipt_signal_request(&id, study.sample_size);
    EvsiCandidate {
        semantic_id: id,
        design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
            additional_samples: study.sample_size,
            cost: DesignCost::zero(),
            tag: 0,
        }),
        provider: accuracy_signal(&request, accuracy),
        signal_request: request,
        cost: StudyCostSpec {
            amount: f64::from(u32::try_from(study.cost.units).unwrap()),
            unit: study.cost.unit_label.to_string(),
        },
        reused_observation_ids: vec!["obs-future".into()],
    }
}

/// Guess the binary state (utility 1 when right) at 0.01 utility per USD.
fn seal_study_ranking(candidates: Vec<EvsiCandidate>) -> DesignRankingArtifactWire {
    let utility = AffineUtility::new(vec![1.0, 0.0], vec![-1.0, 1.0]).unwrap();
    let problem: DecisionProblem<usize, f64> =
        DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![]);
    let prior = DecisionPrior::Draws(vec![0.0, 1.0]);
    let request = EvsiRequest {
        decision_contract_identity: "contract-1".into(),
        utility_unit: "utility".into(),
        action_ids: vec!["guess0".into(), "guess1".into()],
        candidates,
        cost_map: Some(CostToUtilityMap {
            cost_unit: "USD".into(),
            utility_unit: "utility".into(),
            utility_per_cost: 0.01,
        }),
        require_net_value: false,
        prior_observation_ids: vec!["obs-prior".into()],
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
    };
    let report =
        evaluate_evsi(&problem, &prior, &request, &antecedent_core::CancellationToken::new())
            .unwrap();
    seal(&SealInputs {
        problem: &problem,
        prior: &prior,
        request: &request,
        report: &report,
        source_digests: &["digest-b".to_owned(), "digest-a".to_owned()],
    })
    .unwrap()
}

struct ReceiptFixture {
    family: BackdoorRepairFamily,
    minimal: DurableStudyCandidate,
    irrelevant: DurableStudyCandidate,
    repair: RepairReportArtifact,
    ranking: DesignRankingArtifactWire,
}

fn receipt_fixture() -> ReceiptFixture {
    let family = receipt_family();
    let minimal = observation("minimal", "pop", &[0, 1, 2, 3], 200, 20, "USD");
    let irrelevant = observation("irrelevant", "pop", &[0, 1, 4, 5], 200, 5, "USD");
    let candidates = [minimal.clone(), irrelevant.clone()];
    let report = antecedent_design::repair(
        &family,
        &candidates,
        RepairObjective::MinimizeCost,
        RepairLimits::default(),
        &ctx(),
    )
    .unwrap();
    let repair =
        RepairReportArtifact::build(RepairFamilyRef::Backdoor(&family), &candidates, &report)
            .unwrap();
    let ranking =
        seal_study_ranking(vec![ranked_study(&minimal, 0.75), ranked_study(&irrelevant, 0.625)]);
    ReceiptFixture { family, minimal, irrelevant, repair, ranking }
}

fn arrived_law(measured: &[u32]) -> receipts::Arrival {
    receipts::Arrival {
        snapshot_id: "snapshot:delivered".into(),
        sample_size: 200,
        evidence: receipts::ArrivedEvidence::ObservedLaw(receipts::ObservedLaw {
            population: Arc::from("pop"),
            measured: measured.iter().copied().map(v).collect(),
            joint: true,
        }),
    }
}

/// Only the study of (T, Y, Z1, Z2) repairs the contract (minimal back-door set {Z1, Z2}); the
/// study of (T, Y, I, D) is insufficient yet has the larger net value 1/8 - 1/20 = 3/40 against
/// 1/4 - 1/5 = 1/20, so by net value alone it would lead. The receipts put the sufficient study
/// first (rank 0, insufficient rank 1), the bundle verifies against the retained artifacts and
/// refuses a different ranking, and on arrival the checker derives adjustment set {Z1, Z2}.
#[test]
fn proposal_receipts_rank_sufficiency_before_net_value_and_reidentify_on_arrival() {
    antecedent::evidence_unit!("capability", "planning.proposal_receipt_arrival");
    let fx = receipt_fixture();
    let bundle = receipts::build_bundle_in(
        &fx.repair,
        &fx.ranking,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let minimal = bundle.proposal(fx.minimal.semantic_id().as_ref()).expect("minimal proposed");
    let irrelevant =
        bundle.proposal(fx.irrelevant.semantic_id().as_ref()).expect("irrelevant proposed");
    assert_eq!(minimal.hypothetical.classification, "verified_sufficient");
    assert!(minimal.hypothetical.derivation_verified);
    assert_eq!(irrelevant.hypothetical.classification, "insufficient");
    assert!(irrelevant.hypothetical.derivation_digest.is_none());
    assert!(!irrelevant.hypothetical.unmet.is_empty());
    let net = |r: &receipts::ProposalReceipt| f64::from_bits(r.valuation.net_value_bits.unwrap());
    let evsi = |r: &receipts::ProposalReceipt| f64::from_bits(r.valuation.evsi_bits);
    close(evsi(minimal), 0.25, 1e-12, "EVSI of the 3/4 signal");
    close(evsi(irrelevant), 0.125, 1e-12, "EVSI of the 5/8 signal");
    close(net(minimal), 0.05, 1e-12, "net value of the 20 USD study");
    close(net(irrelevant), 0.075, 1e-12, "net value of the 5 USD study");
    assert_eq!((minimal.valuation.rank, irrelevant.valuation.rank), (0, 1));

    // The retained artifacts verify the bundle; a ranking that values the studies differently
    // does not.
    receipts::verify_in(
        &bundle,
        &fx.repair,
        &fx.ranking,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let revalued = seal_study_ranking(vec![
        ranked_study(&fx.minimal, 0.8),
        ranked_study(&fx.irrelevant, 0.625),
    ]);
    let error = receipts::verify_in(
        &bundle,
        &fx.repair,
        &revalued,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap_err();
    assert!(error.detail.starts_with("proposal_receipt."), "{}", error.detail);

    let family = RepairFamilyRef::Backdoor(&fx.family);
    let ctx = ctx();
    match receipts::on_arrival(minimal, family, &fx.minimal, &arrived_law(&[0, 1, 2, 3]), &ctx)
        .unwrap()
    {
        receipts::ArrivalVerdict::Verified { steps, exact, .. } => {
            assert_eq!(steps[1], "adjustment_set:[2,3]");
            assert!(exact);
        }
        other => panic!("expected Verified, got {other:?}"),
    }
    // A law over the irrelevant nodes does not close the back-door paths.
    let verdict =
        receipts::on_arrival(minimal, family, &fx.minimal, &arrived_law(&[0, 1, 4, 5]), &ctx)
            .unwrap();
    assert!(matches!(verdict, receipts::ArrivalVerdict::StillInsufficient { .. }), "{verdict:?}");
}

/// Textbook planning truths through the compiled planning route: Cohen (1988), two-sided 0.05
/// and power 0.80, needs 64 units per group for `d = 0.5` and 26 for `d = 0.8` (exact
/// noncentral t); two proportions 0.5 against 0.6 need `(z_{0.975} + z_{0.8})^2
/// (0.5 * 0.5 + 0.6 * 0.4) / 0.1^2 = 384.6`, so 385 per group by the unpooled Wald formula.
#[test]
fn compiled_planning_reproduces_the_textbook_two_sample_sizes() {
    use antecedent::analysis::planning::compile_planning;
    use antecedent::design::{
        PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningRequest,
    };
    antecedent::evidence_unit!("capability", "planning.experiment_planning");
    let ctx = ctx();
    let plan = |assumptions: PlanningAssumptions| {
        let request = PlanningRequest::new(
            PlannedDesign::Complete,
            assumptions,
            PlanningCriterion::Power { target: 0.8 },
            PlanningGoal::SampleSize { max_units: 100_000 },
        );
        compile_planning(&request, &ctx).unwrap().execute(&ctx).unwrap().result
    };
    for (effect, per_group) in [(0.5, 64_i64), (0.8, 26)] {
        let result = plan(PlanningAssumptions::continuous(1.0).with_effect(effect));
        let total = i64::try_from(result.units).unwrap();
        assert!((total - 2 * per_group).abs() <= 1, "d = {effect}: {:?}", result.arm_units);
        assert!(result.analytic.value >= 0.8, "{}", result.analytic.value);
    }
    let binary = plan(PlanningAssumptions::binary(0.5).with_effect(0.1));
    assert!((384..=386).contains(&binary.arm_units[0]), "{:?}", binary.arm_units);
}
