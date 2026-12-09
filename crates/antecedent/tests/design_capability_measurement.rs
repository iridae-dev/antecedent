//! Exact fixtures for design capabilities that publish a product and have no assay.
//!
//! Each test calls the capability's public producer and scores the product the record
//! names against a value derived beside the generator. None of these products is a
//! sampling interval: the comparison is one execution of a fixed law.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::design_planning_programs::compile_identification_repair;
use antecedent::analysis::design_ranking::{
    CandidateDeclWire, CostDeclWire, DesignRankingRequestWire, ExternalDeclWire,
    ExternalLawDeclWire, PriorDeclWire, ProviderDeclWire, SignalDeclWire, evaluate,
};
use antecedent::analysis::input_decision_programs::{
    compile_evidence_obligations, compile_finite_action_decision, compile_prior_signal_adaptation,
};
use antecedent::analysis::repair::consume_repair_artifact;
use antecedent::design::proposal_receipt::{ProposalBundle, verify_in};
use antecedent::{BayesianConfig, Dag as StudyDag, InferenceMode, RefuteSuite, Study};
use antecedent_contract::{
    EvidenceObligation, EvidenceObligationKind, EvidenceObligationSpec, ObligationProvenance,
    ObligationRegime, ObligationScope, QuantityRole, ScientificQuantity,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CancellationToken, CausalQuery, CausalSchemaBuilder,
    DistributionAvailability, ExecutionContext, InterventionAssignment, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::evsi::{
    CostToUtilityMap, EvsiCandidate, EvsiRequest, StudyCostSpec, evaluate_evsi,
};
use antecedent_design::preposterior::DecisionSignal;
use antecedent_design::prior_signal::{
    CandidateSignalSource, NativeSignalFamily, PriorSignalRequest, PriorSourceInput, SourceToTarget,
};
use antecedent_design::signal::{
    NativeGaussianMeanSignal, PreparedLaw, SignalLimits, SignalProvider, SignalRequest,
    SignalTrustLabel, SignalUpdateMode,
};
use antecedent_design::{
    AffineUtility, BackdoorRepairFamily, CandidateDesign, DecisionPrior, DecisionProblem,
    DesignCost, DesignRankConfig, DurableStudyCandidate, ExpectedEvidence, RepairClassification,
    RepairConsumeLimits, RepairFamilyRef, RepairLimits, RepairObjective, RepairReport,
    RepairReportArtifact, SamplingPlan, StudyCostDeclaration, StudyKind, UnitRules,
};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_identify::{DerivationTrace, IdentificationPerformanceRecord, IdentificationResult};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_io_core::{
    DesignVariableRole, DesignVariableSummary, EstimandFingerprint, PriorCatalog, PriorSourceMeta,
    PriorSourceRef, TargetDesign,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};
use serde_json::json;

const LEVEL: f64 = 0.95;
/// Closed form for the Gaussian-mean decision below: `EVSI = s * G(1)` with `s = 1/2`.
const EVSI_GAUSSIAN: f64 = 0.041_657_735_293_843_15;
/// `EVPI = tau * G(1/2)` with `tau = 1`.
const EVPI_GAUSSIAN: f64 = 0.197_796_557_401_306_07;
const STUDY_COST: f64 = 0.01;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn flag(matched: bool) -> f64 {
    if matched { 1.0 } else { 0.0 }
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
    compute: impl Fn() -> Vec<f64>,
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
    let returned = compute();
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{label}: {returned:?} vs {truth:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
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

fn backdoor_dag() -> Dag {
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(2, 0), (2, 1), (3, 0), (3, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

fn backdoor_family() -> BackdoorRepairFamily {
    BackdoorRepairFamily::try_new(backdoor_dag(), v(0), v(1), "pop", [v(0), v(1)], &[]).unwrap()
}

fn observation(label: &str, measured: &[u32], units: u64) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind: StudyKind::Observation,
        population: Arc::from("pop"),
        interventions: vars(&[]),
        measured: vars(measured),
        joint_measurement: true,
        sample_size: 200,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units, unit_label: Arc::from("USD"), sample_budget: 200 },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from("pop"),
            interventions: vars(&[]),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: vars(measured),
            distribution: DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

fn singleton<'a>(
    report: &'a RepairReport,
    candidates: &[DurableStudyCandidate],
    label: &str,
) -> &'a antecedent_design::RepairOutcome {
    let id = candidates.iter().find(|c| &*c.label == label).unwrap().semantic_id();
    report.outcomes.iter().find(|outcome| outcome.candidates == [id.clone()]).unwrap()
}

/// `T -> Y` with confounders `Z` and `W`, an upstream cause of `Z`, and a child of `T`.
/// The minimal back-door set is `{Z, W}`.
fn obligation_graph() -> Admg {
    let mut dag = Dag::with_variables(6);
    for (from, to) in [(0, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 2), (0, 5)] {
        dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    Admg::from_dag(&dag).unwrap()
}

fn rank_config() -> DesignRankConfig {
    DesignRankConfig {
        min_batches: 4,
        max_batches: 4,
        batch_size: 4,
        rank_uncertainty_threshold: 0.0,
    }
}

fn accuracy_law(accuracy: f64) -> serde_json::Value {
    json!({
        "mode": "posterior",
        "states": [0.0, 1.0],
        "statistics": [0.0, 1.0],
        "predictive": [0.5, 0.5],
        "posterior": [[accuracy, 1.0 - accuracy], [1.0 - accuracy, accuracy]],
    })
}

fn external_candidate(
    id: &str,
    accuracy: f64,
    amount: f64,
    unit: &str,
    sample_size: u64,
) -> serde_json::Value {
    let state =
        serde_json::to_value(ScientificQuantityWire::from(&quantity("schema:state"))).unwrap();
    let signal =
        serde_json::to_value(ScientificQuantityWire::from(&quantity("schema:signal"))).unwrap();
    json!({
        "semantic_id": id,
        "sample_size": sample_size,
        "cost": {"amount": amount, "unit": unit},
        "reused_observation_ids": ["obs-future"],
        "signal": {
            "prior_id": "prior-1",
            "state_quantity": state,
            "observation_quantity": signal,
            "rng_seed": 5,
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
            "law": accuracy_law(accuracy),
        },
    })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn ranking_wire(
    candidates: Vec<serde_json::Value>,
    cost_unit: &str,
    utility_per_cost: f64,
) -> DesignRankingRequestWire {
    serde_json::from_value(json!({
        "decision": {
            "contract_identity": "contract-1",
            "utility_unit": "utility",
            "action_ids": ["guess0", "guess1"],
            "intercepts": [1.0, 0.0],
            "slopes": [-1.0, 1.0],
            "prior": {"kind": "draws", "states": [0.0, 1.0]},
        },
        "candidates": candidates,
        "cost_map": {
            "cost_unit": cost_unit,
            "utility_unit": "utility",
            "utility_per_cost": utility_per_cost,
        },
        "prior_observation_ids": ["obs-prior"],
        "source_digests": ["digest-a", "digest-b"],
        "rng_seed": 5,
    }))
    .unwrap()
}

/// `P(theta = 1 | y)` under the equal prior, from the provider's likelihood.
fn posterior_of_one(signal: &dyn DecisionSignal<f64>, y: f64) -> f64 {
    let mut log_lik = [0.0; 2];
    signal.log_likelihood(y, 1, &[0.0, 1.0], &mut log_lik).unwrap();
    let (w0, w1) = (log_lik[0].exp(), log_lik[1].exp());
    w1 / (w0 + w1)
}

#[doc = "antecedent-measurement-group 2207 once"]
#[doc = "antecedent-measurement-assay capability:planning.evidence_obligations evidence_obligations.1 cov.evidence_obligations.not_applicable.frequentist.none.l95.backdoor_obligation_names_the_adjustment_set.v2_validation_not_applicable.minimal"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn backdoor_obligation_names_the_adjustment_set() {
    let truth = [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0)];
    score(
        "backdoor_obligation_names_the_adjustment_set",
        "minimal",
        "planning.evidence_obligations",
        "evidence_obligations.1",
        "two_confounders_and_two_irrelevant_nodes",
        "EvidenceObligations",
        6,
        || {
            let failed = IdentificationResult::not_identified(
                CausalQuery::average_effect(AverageEffectQuery::binary_ate(v(0), v(1))),
                DerivationTrace::default(),
                AssumptionSet::new(),
                IdentificationPerformanceRecord::default(),
            );
            let obligations = compile_evidence_obligations(
                failed,
                obligation_graph(),
                vec![v(0), v(1)],
                "pop",
                None,
                &ctx(),
            )
            .unwrap()
            .execute(&ctx())
            .unwrap();
            let backdoor: Vec<_> = obligations
                .iter()
                .filter(|obligation| obligation.provenance.family.as_ref() == "backdoor")
                .collect();
            let variables = backdoor.first().map(|obligation| {
                let mut raw: Vec<u32> = obligation.variables.iter().map(|id| id.raw()).collect();
                raw.sort_unstable();
                raw
            });
            vec![
                flag(backdoor.len() == 1),
                flag(
                    backdoor
                        .first()
                        .and_then(|obligation| obligation.provenance.proof_step.as_deref())
                        == Some("backdoor.adjustment_set:0,1,2,3"),
                ),
                flag(variables.as_deref() == Some(&[0, 1, 2, 3][..])),
            ]
        },
        &truth,
    );
}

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

fn level(value: f64) -> Arc<[InterventionAssignment]> {
    Arc::from([InterventionAssignment { variable: v(0), value: Value::f64(value) }])
}

fn study_candidate(
    label: &str,
    population: &str,
    interventions: &[u32],
    measured: &[u32],
    joint: bool,
    cost: u64,
) -> DurableStudyCandidate {
    let kind =
        if interventions.is_empty() { StudyKind::Observation } else { StudyKind::Experiment };
    DurableStudyCandidate {
        label: Arc::from(label),
        kind,
        population: Arc::from(population),
        interventions: vars(interventions),
        measured: vars(measured),
        joint_measurement: joint || measured.len() == 1,
        sample_size: 100,
        recruitment: Arc::from("randomized recruitment at three sites"),
        timing: Arc::from("12 week follow-up"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: Some(Arc::from("site")),
            whole_cluster_sampling: true,
        },
        cost: StudyCostDeclaration {
            units: cost,
            unit_label: Arc::from("USD"),
            sample_budget: 100,
        },
        feasible: true,
        feasibility_notes: Arc::from([Arc::from("treatment is manipulable")]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(population),
            interventions: vars(interventions),
            intervention_values: if interventions.is_empty() { Arc::from([]) } else { level(1.0) },
            conditioned_on: Arc::from([]),
            measured: vars(measured),
            distribution: if joint {
                DistributionAvailability::Joint
            } else {
                DistributionAvailability::SeparateMarginals { variables: vars(measured) }
            },
        }]),
        external_provider: None,
    }
}

#[doc = "antecedent-measurement-group 2208 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_study_candidate study_candidate.1 cov.study_candidate.not_applicable.frequentist.none.l95.cheapest_joint_study_addresses_the_obligation.v2_validation_not_applicable.cost"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cheapest_joint_study_addresses_the_obligation() {
    // Hand table: the joint in T under do(A) and its superset address the obligation.
    // Separate marginals, another population, no intervention, and a law missing Z do not.
    // The cheapest addressing study therefore costs 10, not the 15 of the superset.
    let truth =
        [(1.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (10.0, 0.0)];
    score(
        "cheapest_joint_study_addresses_the_obligation",
        "cost",
        "planning.design_study_candidate",
        "study_candidate.1",
        "joint_law_under_do_a",
        "StudyCandidate",
        6,
        || {
            let obligation = joint_obligation();
            let table = [
                study_candidate("exact", "T", &[0], &[1, 2], true, 10),
                study_candidate("superset", "T", &[0], &[1, 2, 3], true, 15),
                study_candidate("marginals", "T", &[0], &[1, 2], false, 5),
                study_candidate("other_population", "S", &[0], &[1, 2], true, 3),
                study_candidate("observational", "T", &[], &[1, 2], true, 2),
                study_candidate("y_only", "T", &[0], &[1], true, 1),
            ];
            let mut cheapest = u64::MAX;
            let mut flags = Vec::with_capacity(7);
            for candidate in &table {
                let (_, offers) = antecedent::design::declare_study_candidate(
                    candidate,
                    &antecedent::prelude::ExecutionContext::production_default(0),
                )
                .unwrap();
                let addressed = offers.iter().any(|offer| obligation.addressed_by(offer));
                if addressed {
                    cheapest = cheapest.min(candidate.cost.units);
                }
                flags.push(flag(addressed));
            }
            flags.push(cheapest as f64);
            flags
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2209 once"]
#[doc = "antecedent-measurement-assay capability:planning.identification_repair identification_repair.1 cov.identification_repair.not_applicable.frequentist.none.l95.joint_confounder_study_ranks_first.v2_validation_not_applicable.cost"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_confounder_study_ranks_first() {
    // Z1 and Z2 each confound T -> Y, so only a joint law over (T, Y, Z1, Z2) repairs
    // the contract. That study costs 20. Each confounder alone costs 5 and stays insufficient.
    let truth = [(1.0, 0.0), (20.0, 0.0), (1.0, 0.0), (1.0, 0.0)];
    score(
        "joint_confounder_study_ranks_first",
        "cost",
        "planning.identification_repair",
        "identification_repair.1",
        "two_confounders",
        "IdentificationRepair",
        3,
        || {
            let alone_z1 = observation("z1", &[0, 1, 2], 5);
            let alone_z2 = observation("z2", &[0, 1, 3], 5);
            let joint = observation("joint", &[0, 1, 2, 3], 20);
            let candidates = vec![alone_z1.clone(), alone_z2.clone(), joint.clone()];
            let report = compile_identification_repair(
                backdoor_family(),
                candidates.clone(),
                RepairObjective::MinimizeCost,
                RepairLimits::default(),
                &ctx(),
            )
            .unwrap()
            .execute(&ctx())
            .unwrap();
            let best = report.best().unwrap();
            vec![
                flag(best.candidates == [joint.semantic_id()]),
                best.cost_units as f64,
                flag(
                    singleton(&report, &candidates, "z1").classification
                        == RepairClassification::Insufficient,
                ),
                flag(
                    singleton(&report, &candidates, "z2").classification
                        == RepairClassification::Insufficient,
                ),
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2210 once"]
#[doc = "antecedent-measurement-assay capability:design_based.repair_search_receipt repair_search_receipt.1 cov.repair_search_receipt.not_applicable.frequentist.none.l95.replayed_receipt_keeps_the_joint_repair.v2_validation_not_applicable.replay"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn replayed_receipt_keeps_the_joint_repair() {
    let truth = [(1.0, 0.0), (20.0, 0.0), (1.0, 0.0), (100.0, 0.0)];
    score(
        "replayed_receipt_keeps_the_joint_repair",
        "replay",
        "design_based.repair_search_receipt",
        "repair_search_receipt.1",
        "two_confounders",
        "RepairSearchReceipt",
        4,
        || {
            let mut full = observation("full", &[0, 1, 2, 3], 30);
            full.cost.sample_budget = 100;
            let minimal = observation("minimal", &[0, 1, 2, 3], 20);
            let cheap = observation("cheap", &[0, 1, 2], 5);
            let decoy = observation("decoy", &[0, 1], 1);
            let candidates = vec![full.clone(), minimal.clone(), cheap, decoy];
            let limits = RepairLimits::default();
            let by_cost = compile_identification_repair(
                backdoor_family(),
                candidates.clone(),
                RepairObjective::MinimizeCost,
                limits,
                &ctx(),
            )
            .unwrap()
            .execute(&ctx())
            .unwrap();
            let by_budget = compile_identification_repair(
                backdoor_family(),
                candidates.clone(),
                RepairObjective::MinimizeSampleBudget,
                limits,
                &ctx(),
            )
            .unwrap()
            .execute(&ctx())
            .unwrap();
            let cost_artifact = RepairReportArtifact::build(
                RepairFamilyRef::Backdoor(&backdoor_family()),
                &candidates,
                &by_cost,
            )
            .unwrap();
            let budget_artifact = RepairReportArtifact::build(
                RepairFamilyRef::Backdoor(&backdoor_family()),
                &candidates,
                &by_budget,
            )
            .unwrap();
            let (_, replayed_cost) = consume_repair_artifact(
                &cost_artifact.to_bytes("repair-by-cost").unwrap(),
                RepairConsumeLimits::default(),
                &ctx(),
            )
            .unwrap();
            let (_, replayed_budget) = consume_repair_artifact(
                &budget_artifact.to_bytes("repair-by-budget").unwrap(),
                RepairConsumeLimits::default(),
                &ctx(),
            )
            .unwrap();
            let cost_best = replayed_cost.best().unwrap();
            let budget_best = replayed_budget.best().unwrap();
            vec![
                flag(cost_best.candidates == [minimal.semantic_id()]),
                cost_best.cost_units as f64,
                flag(budget_best.candidates == [full.semantic_id()]),
                budget_best.sample_budget as f64,
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2211 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_external_signal external_signal.1 cov.external_signal.not_applicable.frequentist.none.l95.frozen_signal_updates_the_binary_state.v2_validation_not_applicable.posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn frozen_signal_updates_the_binary_state() {
    // Prior 1/2, sensitivity and specificity 3/4. Then P(y = 1) = 1/2,
    // P(theta = 1 | y = 1) = 3/4 and P(theta = 1 | y = 0) = 1/4.
    let truth = [(0.5, 1e-12), (0.75, 1e-12), (0.25, 1e-12), (1.0, 0.0), (1.0, 0.0)];
    score(
        "frozen_signal_updates_the_binary_state",
        "posterior",
        "planning.design_external_signal",
        "external_signal.1",
        "binary_state_accuracy_three_quarters",
        "ExternalSignal",
        1,
        || {
            let candidate = EvsiCandidate::try_from(CandidateDeclWire {
                semantic_id: "study-a".into(),
                sample_size: 1,
                cost: CostDeclWire { amount: STUDY_COST, unit: "study_cost".into() },
                signal: SignalDeclWire {
                    prior_id: "prior-1".into(),
                    state_quantity: ScientificQuantityWire::from(&quantity("schema:theta")),
                    observation_quantity: ScientificQuantityWire::from(&quantity("schema:signal")),
                    rng_seed: 7,
                    evidence_lineage: vec!["snapshot:a".into()],
                    conditional_independence: "iid_given_state".into(),
                    max_sample_size: None,
                    max_support: None,
                },
                provider: ProviderDeclWire::External(Box::new(ExternalDeclWire {
                    provider_id: "lab".into(),
                    object_id: "signal".into(),
                    version_id: "v1".into(),
                    snapshot_id: "snap".into(),
                    attestor: "lab-qa".into(),
                    law: ExternalLawDeclWire::Posterior {
                        states: vec![0.0, 1.0],
                        statistics: vec![0.0, 1.0],
                        predictive: vec![0.5, 0.5],
                        posterior: vec![vec![0.75, 0.25], vec![0.25, 0.75]],
                    },
                    attested_candidate_id: None,
                    attested_prior_id: None,
                    attested_sample_size: None,
                    attested_request_fingerprint: None,
                    attested_state: Some(ScientificQuantityWire::from(&quantity("schema:theta"))),
                    attested_observation: Some(ScientificQuantityWire::from(&quantity(
                        "schema:signal",
                    ))),
                })),
                reused_observation_ids: vec![],
            })
            .unwrap();
            let prepared = candidate.provider.prepare(&candidate.signal_request).unwrap();
            let PreparedLaw::Likelihood(signal) = &prepared.law else {
                panic!("an external posterior is consumed as a likelihood");
            };
            let mut log_lik = [0.0; 2];
            signal.log_likelihood(1.0, 1, &[0.0, 1.0], &mut log_lik).unwrap();
            vec![
                0.5 * (log_lik[0].exp() + log_lik[1].exp()),
                posterior_of_one(signal.as_ref(), 1.0),
                posterior_of_one(signal.as_ref(), 0.0),
                flag(prepared.receipt.trust == SignalTrustLabel::ExternallyAttested),
                flag(prepared.receipt.update_mode == SignalUpdateMode::ExternalPosterior),
            ]
        },
        &truth,
    );
}

/// A Bayesian study of a binary treatment's effect, the parameter-posterior belief an EVSI
/// program compiles against. Its data never enter the scored values: `execute` scores the
/// declared prior.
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

#[doc = "antecedent-measurement-group 2212 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.evsi_attached_decision evsi.1 cov.evsi.not_applicable.frequentist.none.l95.gaussian_evsi_matches_the_linear_loss.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn gaussian_evsi_matches_the_linear_loss() {
    // Stay pays 0 and treat pays theta. Prior N(1/2, 1), n = 4, noise variance 12.
    // The posterior mean is preposteriorly N(1/2, 1/4). A utility-unit cost of 0.01
    // leaves net = EVSI - 0.01. The exact integration has standard error 0.
    //
    // The request runs through the unit's compiled route: `Study::compile_evsi_program` over a
    // Bayesian study (the state belief it compiles against) and the program's `execute`, which
    // gates `propagation_chain.evsi_attached_decision` before the engine scores the declared prior.
    let truth = [
        (EVSI_GAUSSIAN, 1e-7),
        (EVPI_GAUSSIAN, 1e-7),
        (EVSI_GAUSSIAN - STUDY_COST, 1e-7),
        (0.0, 0.0),
        (0.5, 1e-12),
    ];
    score(
        "gaussian_evsi_matches_the_linear_loss",
        "closed_form",
        "propagation_chain.evsi_attached_decision",
        "evsi.1",
        "normal_linear_loss",
        "Evsi",
        4,
        || {
            let utility = AffineUtility::new(vec![0.0, 0.0], vec![0.0, 1.0]).unwrap();
            let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
            let prior = DecisionPrior::Normal { mean: 0.5, variance: 1.0 };
            let provider: Arc<dyn SignalProvider> =
                Arc::new(NativeGaussianMeanSignal::new(12.0).unwrap());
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
                    cost: StudyCostSpec { amount: STUDY_COST, unit: "utility".into() },
                    reused_observation_ids: vec!["obs-future".into()],
                }],
                cost_map: Some(CostToUtilityMap {
                    cost_unit: "utility".into(),
                    utility_unit: "utility".into(),
                    utility_per_cost: 1.0,
                }),
                require_net_value: true,
                prior_observation_ids: vec!["obs-prior".into()],
                rank_config: rank_config(),
                rng_seed: 5,
                mc_error_tolerance: 1e-3,
                tie_tolerance: 1e-12,
                max_candidates: 16,
            };
            let ctx = ctx();
            let program =
                evsi_belief_study().compile_evsi_program(&problem, &request, &ctx).unwrap();
            let evaluated = program.execute(&problem, &prior, &ctx).unwrap();
            let report = evaluated.report();
            let row = &report.candidates[0];
            vec![
                row.evsi,
                row.evpi,
                row.net_value.unwrap(),
                row.integration.stderr,
                report.prior_expected_utility,
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2213 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_ranking_evaluation design_ranking_artifact.1 cov.design_ranking_artifact.not_applicable.frequentist.none.l95.ranking_net_values_match_the_frozen_signals.v2_validation_not_applicable.net"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn ranking_net_values_match_the_frozen_signals() {
    // Guess the binary state. Accuracy 3/4 has EVSI 1/4 and accuracy 5/8 has EVSI 1/8.
    // Each costs 1/10 utility, so the nets are 3/20 and 1/40, in that order either way
    // the candidates are declared.
    let truth =
        [(0.15, 1e-12), (0.025, 1e-12), (0.25, 1e-12), (0.125, 1e-12), (0.5, 1e-12), (1.0, 0.0)];
    score(
        "ranking_net_values_match_the_frozen_signals",
        "net",
        "planning.design_ranking_evaluation",
        "design_ranking_artifact.1",
        "two_signal_accuracies",
        "DesignRankingArtifact",
        2,
        || {
            let forward = evaluate(
                ranking_wire(
                    vec![
                        external_candidate("cand-1", 0.75, 0.1, "utility", 1),
                        external_candidate("cand-2", 0.625, 0.1, "utility", 1),
                    ],
                    "utility",
                    1.0,
                ),
                &ctx(),
            )
            .unwrap();
            let reversed = evaluate(
                ranking_wire(
                    vec![
                        external_candidate("cand-2", 0.625, 0.1, "utility", 1),
                        external_candidate("cand-1", 0.75, 0.1, "utility", 1),
                    ],
                    "utility",
                    1.0,
                ),
                &ctx(),
            )
            .unwrap();
            let mut entries = forward.ranking().entries.clone();
            entries.sort_by_key(|row| row.rank);
            vec![
                entries[0].net_value.unwrap(),
                entries[1].net_value.unwrap(),
                entries[0].evsi,
                entries[1].evsi,
                entries[0].evpi,
                flag(forward.identity() == reversed.identity()),
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2713 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_ranking_evaluation design_ranking_artifact.1 cov.design_ranking_artifact.not_applicable.frequentist.none.l95.ranking_values_a_weighted_draws_belief_by_enumeration.v2_validation_not_applicable.weighted"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn ranking_values_a_weighted_draws_belief_by_enumeration() {
    // Guess the binary state with weights 1/4 on 0 and 3/4 on 1. The prior value is 3/4 and
    // perfect information is worth 1 - 3/4 = 1/4. A signal that matches the state with
    // probability 9/10 reads 0 with probability 3/10 and then leaves the state 1 with
    // probability 1/4 (value 3/4), and reads 1 with probability 7/10 and then leaves it 1 with
    // probability 27/28 (value 27/28), so the expected value is 9/10 and EVSI is 3/20. The
    // study costs nothing, so the net is 3/20.
    let truth = [(0.15, 1e-12), (0.25, 1e-12), (0.15, 1e-12), (1.0, 0.0)];
    score(
        "ranking_values_a_weighted_draws_belief_by_enumeration",
        "weighted",
        "planning.design_ranking_evaluation",
        "design_ranking_artifact.1",
        "weighted_binary_state_belief",
        "DesignRankingArtifact",
        1,
        || {
            let weighted = |identity: &str| {
                let mut wire = ranking_wire(
                    vec![external_candidate("cand-1", 0.9, 0.0, "utility", 1)],
                    "utility",
                    1.0,
                );
                wire.decision.prior = PriorDeclWire::WeightedDraws {
                    states: vec![0.0, 1.0],
                    weights: vec![0.25, 0.75],
                    identity: Some(identity.to_owned()),
                };
                wire
            };
            let evaluated = evaluate(weighted("prior-1"), &ctx()).unwrap();
            let entry = &evaluated.ranking().entries[0];
            let named_elsewhere = evaluate(weighted("another-belief"), &ctx()).is_err();
            vec![entry.evsi, entry.evpi, entry.net_value.unwrap(), flag(named_elsewhere)]
        },
        &truth,
    );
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

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2214 once"]
#[doc = "antecedent-measurement-assay capability:planning.prior_signal_adaptation prior_signal_decision_planning.1 cov.prior_signal_decision_planning.not_applicable.frequentist.none.l95.pooled_prior_evsi_matches_the_enumeration.v2_validation_not_applicable.draws"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn pooled_prior_evsi_matches_the_enumeration() {
    // Equal weights put the four source draws through unchanged: 0.2, 0.4, 0.6, 0.8,
    // pooled mean 1/2. Abstain pays 0 and bet pays theta - 1/2, so the prior value is 0
    // and EVPI is (0 + 0 + 0.1 + 0.3) / 4 = 0.1. One binomial trial has P(y = 1) = 1/2.
    // E[theta | y = 1] = 0.6 and E[theta | y = 0] = 0.4, so only y = 1 bets, for value
    // 0.1, and EVSI = 0.05. A utility-unit cost of 0.01 leaves net 0.04.
    let truth = [
        (0.2, 1e-12),
        (0.4, 1e-12),
        (0.6, 1e-12),
        (0.8, 1e-12),
        (0.5, 1e-12),
        (0.05, 1e-12),
        (0.1, 1e-12),
        (0.04, 1e-12),
        (0.0, 0.0),
    ];
    score(
        "pooled_prior_evsi_matches_the_enumeration",
        "draws",
        "planning.prior_signal_adaptation",
        "prior_signal_decision_planning.1",
        "two_equal_weight_sources",
        "PriorSignalDecisionPlanning",
        4,
        || {
            let catalog = PriorCatalog::from_sources(vec![
                PriorSourceRef::from_meta(
                    PriorSourceMeta::new(
                        "A",
                        EstimandFingerprint::new("ate", "t", "y"),
                        "NonparametricallyIdentified",
                    )
                    .with_design(vec![
                        DesignVariableSummary::new("t", DesignVariableRole::Treatment),
                        DesignVariableSummary::new("y", DesignVariableRole::Outcome),
                    ]),
                ),
                PriorSourceRef::from_meta(
                    PriorSourceMeta::new(
                        "B",
                        EstimandFingerprint::new("ate", "t", "y"),
                        "NonparametricallyIdentified",
                    )
                    .with_design(vec![
                        DesignVariableSummary::new("t", DesignVariableRole::Treatment),
                        DesignVariableSummary::new("y", DesignVariableRole::Outcome),
                    ]),
                ),
            ]);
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
            let adapted = compile_prior_signal_adaptation(catalog, target, request, &ctx())
                .unwrap()
                .execute(&ctx())
                .unwrap();
            let DecisionPrior::Draws(draws) = &adapted.prior else {
                panic!("the adapter emits equally weighted draws");
            };
            let utility = AffineUtility::new(vec![0.0, -0.5], vec![0.0, 1.0]).unwrap();
            let problem = DecisionProblem::new(vec![0_usize, 1], Arc::new(utility), vec![]);
            let evsi_request = EvsiRequest {
                decision_contract_identity: "contract-1".into(),
                utility_unit: "utility".into(),
                action_ids: vec!["abstain".into(), "bet".into()],
                candidates: vec![EvsiCandidate {
                    semantic_id: "pooled".into(),
                    design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                        additional_samples: 1,
                        cost: DesignCost::zero(),
                        tag: 0,
                    }),
                    signal_request: SignalRequest {
                        candidate_id: "pooled".into(),
                        prior_id: "prior-1".into(),
                        state_quantity: quantity("schema:theta"),
                        observation_quantity: quantity("schema:signal"),
                        sample_size: 1,
                        rng_seed: 11,
                        evidence_lineage: vec!["snapshot:a".into()],
                        conditional_independence: "iid_given_state".into(),
                        limits: SignalLimits::default(),
                    },
                    provider: Arc::clone(&adapted.provider),
                    cost: StudyCostSpec { amount: STUDY_COST, unit: "utility".into() },
                    reused_observation_ids: vec!["future-1".into()],
                }],
                cost_map: Some(CostToUtilityMap {
                    cost_unit: "utility".into(),
                    utility_unit: "utility".into(),
                    utility_per_cost: 1.0,
                }),
                require_net_value: true,
                prior_observation_ids: vec!["obs-prior".into()],
                rank_config: rank_config(),
                rng_seed: 5,
                mc_error_tolerance: 1e-3,
                tie_tolerance: 1e-12,
                max_candidates: 16,
            };
            let report =
                evaluate_evsi(&problem, &adapted.prior, &evsi_request, &CancellationToken::new())
                    .unwrap();
            let row = &report.candidates[0];
            let mut returned = draws.clone();
            returned.push(adapted.diagnostics.pooled_mean);
            returned.extend([row.evsi, row.evpi, row.net_value.unwrap(), row.integration.stderr]);
            returned
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2215 once"]
#[doc = "antecedent-measurement-assay capability:planning.proposal_receipt_arrival proposal_receipt.1 cov.proposal_receipt.not_applicable.frequentist.none.l95.receipt_binds_the_repair_and_the_net_value.v2_validation_not_applicable.wide"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn receipt_binds_the_repair_and_the_net_value() {
    // The joint study costs 20 USD and has accuracy 3/4, so EVSI = 1/4 and, at 0.01
    // utility per USD, net = 1/4 - 1/5 = 1/20. The single-confounder study costs 5 USD
    // and has accuracy 5/8, so EVSI = 1/8 and net = 1/8 - 1/20 = 3/40. Its net is larger,
    // and the receipt still ranks the verified repair first.
    let truth = [
        (1.0, 0.0),
        (20.0, 0.0),
        (0.25, 1e-12),
        (0.05, 1e-12),
        (0.0, 0.0),
        (1.0, 0.0),
        (0.075, 1e-12),
        (1.0, 0.0),
        (1.0, 0.0),
    ];
    score(
        "receipt_binds_the_repair_and_the_net_value",
        "wide",
        "planning.proposal_receipt_arrival",
        "proposal_receipt.1",
        "two_confounders",
        "ProposalReceipt",
        2,
        || {
            let cheap = observation("cheap", &[0, 1, 2], 5);
            let wide = observation("wide", &[0, 1, 2, 3], 20);
            let candidates = vec![cheap.clone(), wide.clone()];
            let family = backdoor_family();
            let report = compile_identification_repair(
                backdoor_family(),
                candidates.clone(),
                RepairObjective::MinimizeCost,
                RepairLimits::default(),
                &ctx(),
            )
            .unwrap()
            .execute(&ctx())
            .unwrap();
            let repair = RepairReportArtifact::build(
                RepairFamilyRef::Backdoor(&family),
                &candidates,
                &report,
            )
            .unwrap();
            let ranking = evaluate(
                ranking_wire(
                    vec![
                        external_candidate(&cheap.semantic_id(), 0.625, 5.0, "USD", 200),
                        external_candidate(&wide.semantic_id(), 0.75, 20.0, "USD", 200),
                    ],
                    "USD",
                    STUDY_COST,
                ),
                &ctx(),
            )
            .unwrap();
            let bundle = ProposalBundle::build(&repair, ranking.artifact()).unwrap();
            verify_in(
                &bundle,
                &repair,
                ranking.artifact(),
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
            let wide_receipt = bundle.proposal(&wide.semantic_id()).unwrap();
            let cheap_receipt = bundle.proposal(&cheap.semantic_id()).unwrap();
            vec![
                flag(wide_receipt.hypothetical.classification == "verified_sufficient"),
                wide_receipt.cost.units as f64,
                f64::from_bits(wide_receipt.valuation.evsi_bits),
                f64::from_bits(wide_receipt.valuation.net_value_bits.unwrap()),
                wide_receipt.valuation.rank as f64,
                flag(cheap_receipt.hypothetical.classification == "insufficient"),
                f64::from_bits(cheap_receipt.valuation.net_value_bits.unwrap()),
                cheap_receipt.valuation.rank as f64,
                flag(wide_receipt.identity == wide_receipt.compute_identity()),
            ]
        },
        &truth,
    );
}

/// `P(Z <= x)` by a composite Simpson integral of the standard normal density, independent of
/// the posterior-weight implementation.
fn normal_probability(x: f64) -> f64 {
    let panels = 4096;
    let h = x / f64::from(panels);
    let density = |z: f64| (-z * z / 2.0).exp() / std::f64::consts::TAU.sqrt();
    let mut sum = density(0.0) + density(x);
    for i in 1..panels {
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * density(f64::from(i) * h);
    }
    0.5 + h * sum / 3.0
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2303 once"]
#[doc = "antecedent-measurement-assay capability:planning.prior_signal_adaptation prior_signal_decision_planning.2 cov.prior_signal_decision_planning.not_applicable.frequentist.none.l95.adaptive_rank_selects_the_separated_best_design.v2_validation_not_applicable.separated"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn adaptive_rank_selects_the_separated_best_design() {
    // Sources A {-1, -1} and B {1, 1} pool into the equally weighted two-point prior on
    // theta in {-1, 1}. Treat pays theta and stay pays 0, so a Gaussian sample mean of
    // variance 1/n has EVSI = Phi(sqrt(n)) - 1/2: 0.3413 at n = 1 and 0.4772 at n = 4.
    // The adaptive paired common-random-number ranker selects n = 4 in at least 95% of
    // independently seeded rankings, and flags two identical candidates as rank-uncertain
    // with identical scores.
    use antecedent_design::{
        DecisionProblemId, DecisionRegistry, DesignEvaluationContext, DesignObjective,
        DesignRanker, GaussianMeanSignal, ScoreEvaluation,
    };
    use antecedent_prob::{GraphIdentFlag, WeightedGraphSamples};
    use common::measurement::{grid_seed, map_replicates, n_sim};

    let test = "adaptive_rank_selects_the_separated_best_design";
    let unit = "planning.prior_signal_adaptation";
    let draws = 4096_usize;
    let catalog = PriorCatalog::from_sources(
        ["A", "B"]
            .into_iter()
            .map(|id| {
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
            })
            .collect(),
    );
    let target = TargetDesign::new(EstimandFingerprint::new("ate", "t", "y"), ["t", "y"]);
    let request = PriorSignalRequest {
        prior_id: "prior-2".into(),
        sources: vec![
            prior_source("A", &[-1.0, -1.0], &["obs-a1", "obs-a2"]),
            prior_source("B", &[1.0, 1.0], &["obs-b1", "obs-b2"]),
        ],
        signal: CandidateSignalSource::Native(NativeSignalFamily::GaussianMean {
            noise_variance: 1.0,
        }),
        target_population: "target".into(),
        transport: None,
        candidate_observation_ids: vec!["future-1".into()],
        resolution: 4,
    };
    let adapted = compile_prior_signal_adaptation(catalog, target, request, &ctx())
        .unwrap()
        .execute(&ctx())
        .unwrap();
    let DecisionPrior::Draws(pooled) = &adapted.prior else {
        panic!("{test}: the adapter emits equally weighted draws");
    };
    let mut sorted = pooled.clone();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(sorted, vec![-1.0, -1.0, 1.0, 1.0], "{test}: pooled draws");
    let truths = [1.0_f64, 4.0].map(|n| normal_probability(n.sqrt()) - 0.5);
    let rank = |sizes: [u64; 2], seed: u64| {
        let graphs =
            WeightedGraphSamples::new(vec![1.0], vec![GraphIdentFlag::Identified], vec![0])
                .unwrap();
        let registry = DecisionRegistry {
            problems: vec![Some(DecisionProblem::new(
                vec![0_usize, 1],
                Arc::new(AffineUtility::new(vec![0.0, 0.0], vec![0.0, 1.0]).unwrap()),
                vec![],
            ))],
            prior: DecisionPrior::Draws(pooled.clone()),
            signal: Arc::new(GaussianMeanSignal::new(1.0).unwrap()),
        };
        let eval = DesignEvaluationContext {
            graphs: &graphs,
            decisions: Some(&registry),
            effect_width: None,
            model_loglik: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: None,
            graph_features: None,
        };
        let candidates = sizes.map(|n| {
            CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples: n,
                cost: DesignCost::zero(),
                tag: 0,
            })
        });
        DesignRanker::new()
            .with_config(DesignRankConfig {
                min_batches: 4,
                max_batches: u32::try_from(draws / 64).unwrap(),
                batch_size: 64,
                rank_uncertainty_threshold: 0.0,
            })
            .rank_kernel(
                &DesignObjective::ReduceDecisionRegret { decision: DecisionProblemId::from_raw(0) },
                &candidates,
                &eval,
                &ExecutionContext::for_tests(seed),
            )
            .unwrap()
    };
    let tie = rank([4, 4], grid_seed(0x3405_7000));
    assert!(tie.ranked[0].rank_uncertain, "{test}: identical candidates are rank-uncertain");
    assert!(
        (tie.ranked[0].score - tie.ranked[1].score).abs() < f64::EPSILON,
        "{test}: identical candidates share their common random numbers"
    );
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "two_point_prior_gaussian_mean", interval: "none" },
        LEVEL,
    )
    .labelled("separated")
    .measures("capability", unit)
    .for_product("prior_signal_decision_planning.2");
    let construction = Construction {
        query: "PriorSignalDecisionPlanning".into(),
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
    let runs = map_replicates(n_sim(), |replicate| {
        let ranked = rank([1, 4], grid_seed(0x3405_0000 + replicate));
        let top = &ranked.ranked[0];
        assert_eq!(top.evaluation, ScoreEvaluation::MonteCarlo, "{test}: Monte Carlo scores");
        assert_eq!(ranked.budget.evaluations, 2 * ranked.budget.samples, "{test}: paired draws");
        (top.candidate_index, top.score, top.monte_carlo.stderr, top.rank_uncertain)
    });
    for (index, score, stderr, uncertain) in &runs {
        tally.bind_validation(
            &construction,
            ScopeFacts {
                row_count: u64::try_from(draws).unwrap(),
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        let output = [*index as f64, *score, *stderr, flag(*uncertain), truths[1]];
        tally.record_performance(&output[..], *index == 1);
    }
    tally.assert_performance("the_larger_design_has_the_larger_closed_form_evsi");
}

/// `U(a, theta) = a * theta` over actions `{1, 2}`.
struct ProportionalUtility;

impl antecedent_design::Utility<f64, f64> for ProportionalUtility {
    fn evaluate_batch(
        &self,
        actions: &[f64],
        outcomes: &[f64],
        out: &mut [f64],
    ) -> Result<(), antecedent_design::DesignError> {
        for (i, action) in actions.iter().enumerate() {
            for (j, outcome) in outcomes.iter().enumerate() {
                out[i * outcomes.len() + j] = action * outcome;
            }
        }
        Ok(())
    }
}

#[doc = "antecedent-measurement-group 2499 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.finite_action_decision finite_action_decision.1 cov.finite_action_decision.not_applicable.frequentist.none.l95.finite_action_decision_matches_the_hand_expected_utilities.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn finite_action_decision_matches_the_hand_expected_utilities() {
    // Equally weighted state draws `[-1, 3]`: `E[U(1)] = 1`, `E[U(2)] = 2`, so the Bayes action
    // is `a = 2` (index 1) and its expected regret is the EVPI
    // `(max(-1, -2) + max(3, 6)) / 2 - 2 = 0.5`.
    score(
        "finite_action_decision_matches_the_hand_expected_utilities",
        "closed_form",
        "propagation_chain.finite_action_decision",
        "finite_action_decision.1",
        "two_state_draws_linear_utility",
        "FiniteActionDecision",
        2,
        || {
            let problem =
                DecisionProblem::new(vec![1.0, 2.0], Arc::new(ProportionalUtility), vec![]);
            let decision = compile_finite_action_decision(problem, vec![-1.0, 3.0], &ctx())
                .unwrap()
                .execute(&ctx())
                .unwrap();
            vec![
                decision.expected_utility,
                decision.posterior_regret,
                decision.chosen_action as f64,
            ]
        },
        &[(2.0, 1e-12), (0.5, 1e-12), (1.0, 0.0)],
    );
}
