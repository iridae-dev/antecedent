//! Closed-form transported constructors.
//!
//! Each compiled publisher returns one point: the policy value, the period
//! shift, the adaptive-trial contrast, the pooled estimate, the borrowed
//! posterior, the transported-prior update, or the bridged terminal. Each
//! record scores only that publisher's numbers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent::analysis::transported_constructors::{
    AdaptiveTransportRequest, BridgeSelectionDiagram, HistoryAlphabet, MechanismStatus,
    ModelMechanism, SelectionDiagram, TemporalPolicyRequest, TemporalTarget, TimeInvariance,
    TransportedContribution, TransportedPolicyRequest, TransportedSurrogateBridge,
    TransportedSynthesisMethod, TrialMechanism, TrialSelectionDiagram,
};
use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, DelayMechanism,
    InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch,
    ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_contract::bridge::{BridgeScope, TrialEffectPair, TrialLevelValidation};
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, SourceDeclaration, SourceId, SourceKind,
    TransportIdentity,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{ContractIdentities, ExecutionContext, SemanticDigest};
use antecedent_stats::synthesis::{MeanPrior, TauPrior};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const INSPECT: usize = 0;
const SHIP: usize = 1;
const HOLD: usize = 2;
const PROVIDER: &str = "transport-constructors";

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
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
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: population.into(),
        regime_id: "do(treatment=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn alarm_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "inspection_alarm".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "alarm".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "category".into(),
        },
        construct: MeasurementVariable {
            id: "unit_condition".into(),
            kind: MeasurementKind::LatentScientific,
            units: "category".into(),
        },
        binding: MeasurementBinding {
            population_id: "plant_a".into(),
            regime_id: "operations".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.75,
                specificity: 0.75,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion {
            coordinate_system_id: "alarm_panel".into(),
            version: 1,
        },
        evidence: ParameterEvidence::Declared { declarer: "reliability_engineering".into() },
    }
}

fn commit(label: &str, immediate: [f64; 2]) -> ActionSpec {
    ActionSpec {
        label: label.into(),
        role: ActionRole::Commit,
        utility_cost: 0.0,
        resource_use: 0.0,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        channel: None,
        immediate_utility: immediate.to_vec(),
        delayed: None,
    }
}

fn inspection_model() -> FiniteSequentialModel {
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: vec!["sound".into(), "faulty".into()],
        initial: vec![0.5, 0.5],
        horizon: 2,
        actions: vec![
            ActionSpec {
                label: "inspect".into(),
                role: ActionRole::Continue,
                utility_cost: 0.0,
                resource_use: 0.0,
                transition: vec![1.0, 0.0, 0.0, 1.0],
                channel: Some(ObservationChannel { measurement: alarm_model() }),
                immediate_utility: vec![0.0, 0.0],
                delayed: None,
            },
            commit("ship", [10.0, -10.0]),
            commit("hold", [0.0, 0.0]),
        ],
        terminal_utility: vec![0.0, 0.0],
        censoring: CensoringRule::Refuse,
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(3),
    }
}

fn policy() -> ContingentPolicy {
    let after =
        |observation: usize| HistoryKey::from_steps([HistoryStep { action: INSPECT, observation }]);
    ContingentPolicy::new("inspect_then_ship_on_quiet")
        .decide(HistoryKey::root(), INSPECT)
        .decide(after(0), SHIP)
        .decide(after(1), HOLD)
}

fn shifted_initial(model: &FiniteSequentialModel) -> Vec<(ModelMechanism, MechanismStatus)> {
    let mut rows = vec![
        (ModelMechanism::InitialState, MechanismStatus::Shifted),
        (ModelMechanism::Utility, MechanismStatus::Invariant),
    ];
    for (action, spec) in model.actions.iter().enumerate() {
        rows.push((ModelMechanism::Transition { action }, MechanismStatus::Invariant));
        if spec.channel.is_some() {
            rows.push((ModelMechanism::Observation { action }, MechanismStatus::Invariant));
        }
    }
    rows
}

fn rows(start: u32, end: u32) -> Vec<ObservationId> {
    (start..end).map(|i| ObservationId::from_key("registry", &i.to_le_bytes())).collect()
}

fn transport(source: &str, byte: u8) -> TransportIdentity {
    TransportIdentity {
        source_populations: vec![source.to_owned()],
        target_population: "registry".to_owned(),
        selection_diagram: digest(byte),
        assumptions: vec!["outcome mechanism invariant".to_owned()],
    }
}

fn contribution(
    source: SourceId,
    estimate: f64,
    transport: Option<f64>,
) -> TransportedContribution {
    TransportedContribution {
        source,
        estimate,
        sampling_variance: 1.0,
        transport_variance: transport,
    }
}

#[doc = "antecedent-measurement-group 2075 once"]
#[doc = "antecedent-measurement-assay capability:structural.transported_policy_evaluation transport.policy_evaluation.values.1 cov.policy_value.not_applicable.frequentist.none.l95.policy_value_matches_the_hand_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn policy_value_matches_the_hand_law() {
    score(
        "structural.transported_policy_evaluation",
        "transport.policy_evaluation.values.1",
        "policy_value_matches_the_hand_law",
        "PolicyValue",
        2,
        || {
            let source = inspection_model();
            let policy = policy();
            let diagram = SelectionDiagram {
                source_population: "plant_a".into(),
                target_population: "plant_b".into(),
                mechanisms: shifted_initial(&source),
            };
            let law = [0.2, 0.8];
            let request = TransportedPolicyRequest {
                source: &source,
                policy: &policy,
                target_population: "plant_b",
                target_initial: Some(&law),
                diagram: Some(&diagram),
                target_utility: None,
                limits: EvaluationLimits::default(),
            };
            let Ok(compiled) = Study::compile_transported_policy(&request, &ctx()) else {
                return (Vec::new(), false);
            };
            let Ok(evaluated) = compiled.execute(&ctx()) else { return (Vec::new(), false) };
            // 7.5 - 10 p: source p = 0.5 is 2.5, target p = 0.8 is -0.5.
            let values = vec![evaluated.target_value, evaluated.source_value];
            let passed = close(values[0], -0.5) && close(values[1], 2.5);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2076 once"]
#[doc = "antecedent-measurement-assay capability:structural.temporal_policy_evaluation transport.period_shift_policy.values.1 cov.period_value.not_applicable.frequentist.none.l95.period_shift_matches_the_hand_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn period_shift_matches_the_hand_law() {
    score(
        "structural.temporal_policy_evaluation",
        "transport.period_shift_policy.values.1",
        "period_shift_matches_the_hand_law",
        "PeriodValue",
        2,
        || {
            let source = inspection_model();
            let policy = policy();
            let invariance = TimeInvariance {
                source_period: "2026".into(),
                target_period: "2027".into(),
                horizon: source.horizon,
                mechanisms: shifted_initial(&source),
            };
            let target = TemporalTarget {
                period: "2027".into(),
                horizon: source.horizon,
                alphabet: HistoryAlphabet::of_model(&source).expect("alphabet"),
            };
            let law = [0.4, 0.6];
            let request = TemporalPolicyRequest {
                source: &source,
                policy: &policy,
                target: &target,
                target_initial: Some(&law),
                invariance: Some(&invariance),
                limits: EvaluationLimits::default(),
            };
            let Ok(compiled) = Study::compile_temporal_policy(&request, &ctx()) else {
                return (Vec::new(), false);
            };
            let Ok(evaluated) = compiled.execute(&ctx()) else { return (Vec::new(), false) };
            // 7.5 - 10 * 0.6 = 1.5; the model's own law stays 2.5.
            let values = vec![evaluated.target_value, evaluated.source_value];
            let passed = close(values[0], 1.5) && close(values[1], 2.5);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2077 once"]
#[doc = "antecedent-measurement-assay capability:structural.adaptive_trial_transport transport.adaptive_trial_source.values.1 cov.trial_contrast.not_applicable.frequentist.none.l95.adaptive_trial_matches_the_stratum_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn adaptive_trial_matches_the_stratum_law() {
    score(
        "structural.adaptive_trial_transport",
        "transport.adaptive_trial_source.values.1",
        "adaptive_trial_matches_the_stratum_law",
        "TrialContrast",
        8,
        || {
            let cell = ProcedureCell {
                assignment: AssignmentFamily::EpsilonGreedy,
                outcome: OutcomeStructure::SingleOutcome,
                monitoring: MonitoringStrategy::FixedInterimLooks,
                stopping: StoppingRuleKind::Efficacy,
            };
            let assigned_arm = vec![0, 1, 0, 1, 1, 0, 1, 0];
            let probabilities = (0..8)
                .map(|unit| match unit {
                    4 | 5 => vec![0.2, 0.8],
                    6 | 7 => vec![0.4, 0.6],
                    _ => vec![0.5, 0.5],
                })
                .collect();
            let declaration = AdaptiveDesignDeclaration {
                label: "trial".to_owned(),
                cell,
                arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
                assigned_arm: assigned_arm.clone(),
                policy_history: Some(vec![
                    PolicyEpoch { first_unit: 0, policy_identity: digest(1) },
                    PolicyEpoch { first_unit: 4, policy_identity: digest(2) },
                ]),
                assignment_probabilities: Some(probabilities),
                exposure: Some(assigned_arm),
                availability: Some(OutcomeAvailability {
                    available_at_look: (0..8).map(|unit| Some(u32::from(unit >= 4))).collect(),
                    delay: DelayMechanism::Immediate,
                }),
                outcomes: [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
                    .iter()
                    .map(|&y| vec![y])
                    .collect(),
                interim_analyses: Some(vec![
                    InterimAnalysis { units_enrolled: 4, information_fraction: 0.5 },
                    InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 },
                ]),
                stopping_rule: Some(StoppingRuleDeclaration {
                    kind: StoppingRuleKind::Efficacy,
                    spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
                    ended_by_rule: false,
                }),
                probability_floor: 0.05,
            };
            let Ok(contract) = AdaptiveDesignContract::new(declaration) else {
                return (Vec::new(), false);
            };
            let unit_strata: Vec<usize> = (0..8).map(|unit| unit % 2).collect();
            let labels = vec!["mild".to_owned(), "severe".to_owned()];
            let diagram = TrialSelectionDiagram {
                source_population: "trial_sites".into(),
                target_population: "clinic_network".into(),
                mechanisms: vec![
                    (TrialMechanism::StratumLaw, MechanismStatus::Shifted),
                    (TrialMechanism::OutcomeGivenStratumAndArm, MechanismStatus::Invariant),
                ],
            };
            let law = [0.25, 0.75];
            let request = AdaptiveTransportRequest {
                contract: Some(&contract),
                trial_population: "trial_sites",
                unit_strata: &unit_strata,
                stratum_labels: &labels,
                target_stratum_law: Some(&law),
                diagram: Some(&diagram),
                treatment_arm: 1,
                control_arm: 0,
            };
            let Ok(compiled) = Study::compile_adaptive_trial(&request, &ctx()) else {
                return (Vec::new(), false);
            };
            let Ok(evaluated) = compiled.execute(&ctx()) else { return (Vec::new(), false) };
            // 0.25 * 4/7 + 0.75 * 1/2 = 29/56; control 0.25 * 1 + 0.75 * 1/3 = 1/2.
            let values = vec![evaluated.treatment_mean, evaluated.control_mean, evaluated.contrast];
            let passed = close(values[0], 29.0 / 56.0)
                && close(values[1], 0.5)
                && close(values[2], 1.0 / 56.0);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2078 once"]
#[doc = "antecedent-measurement-assay capability:structural.synthesis_pooling transport.synthesis_pooling.values.1 cov.pooled_estimate.not_applicable.frequentist.none.l95.pooled_estimate_matches_the_inverse_variance.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn pooled_estimate_matches_the_inverse_variance() {
    score(
        "structural.synthesis_pooling",
        "transport.synthesis_pooling.values.1",
        "pooled_estimate_matches_the_inverse_variance",
        "PooledEstimate",
        200,
        || {
            let mut ledger = EvidenceLedger::new();
            let cohort = ledger
                .add_source(
                    SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                        .with_observations(rows(0, 100)),
                )
                .expect("cohort");
            let carried = ledger
                .add_source(
                    SourceDeclaration::new("trial a claim", SourceKind::ExternalClaim)
                        .with_observations(rows(1_000, 1_100))
                        .with_lineage(Lineage::Original)
                        .with_transport(transport("trial_a", 1)),
                )
                .expect("claim");
            let method = TransportedSynthesisMethod::Pool { sampling_covariance: None };
            let contributions =
                [contribution(cohort, 1.0, None), contribution(carried, 2.0, Some(0.5))];
            let Ok(compiled) = Study::compile_transported_synthesis(
                &ledger,
                "pooled effect",
                &contributions,
                &method,
                Some("registry"),
                quantity("pooled", "registry"),
                PROVIDER,
                &ctx(),
            ) else {
                return (Vec::new(), false);
            };
            let Ok(built) = compiled.execute(&mut ledger, &ctx()) else {
                return (Vec::new(), false);
            };
            // Precisions 1 and 2/3: mean 1.4, variance 0.6, transport adds 0.1.
            let added = built.evaluation.transport_variance_added.unwrap_or(f64::NAN);
            let values = vec![built.evaluation.estimate, built.evaluation.variance, added];
            let passed = close(values[0], 1.4) && close(values[1], 0.6) && close(values[2], 0.1);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2079 once"]
#[doc = "antecedent-measurement-assay capability:structural.synthesis_borrowing transport.synthesis_borrowing.values.1 cov.borrowed_posterior.not_applicable.frequentist.none.l95.borrowed_posterior_matches_the_point_mass.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn borrowed_posterior_matches_the_point_mass() {
    score(
        "structural.synthesis_borrowing",
        "transport.synthesis_borrowing.values.1",
        "borrowed_posterior_matches_the_point_mass",
        "BorrowedPosterior",
        300,
        || {
            let mut ledger = EvidenceLedger::new();
            let cohort = ledger
                .add_source(
                    SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                        .with_observations(rows(0, 100)),
                )
                .expect("cohort");
            let first = ledger
                .add_source(
                    SourceDeclaration::new("trial a", SourceKind::ExternalClaim)
                        .with_observations(rows(1_000, 1_100))
                        .with_lineage(Lineage::Original)
                        .with_transport(transport("trial_a", 1)),
                )
                .expect("a");
            let second = ledger
                .add_source(
                    SourceDeclaration::new("trial b", SourceKind::ExternalClaim)
                        .with_observations(rows(2_000, 2_100))
                        .with_lineage(Lineage::Original)
                        .with_transport(transport("trial_b", 2)),
                )
                .expect("b");
            let method = TransportedSynthesisMethod::Borrow {
                mean_prior: MeanPrior::Flat,
                tau_prior: TauPrior { support: vec![0.0], probabilities: vec![1.0] },
            };
            let contributions = [
                contribution(cohort, 1.0, None),
                contribution(first, 2.0, Some(0.5)),
                contribution(second, 3.0, Some(0.5)),
            ];
            let Ok(compiled) = Study::compile_transported_synthesis(
                &ledger,
                "borrowed effect",
                &contributions,
                &method,
                Some("registry"),
                quantity("borrowed", "registry"),
                PROVIDER,
                &ctx(),
            ) else {
                return (Vec::new(), false);
            };
            let Ok(built) = compiled.execute(&mut ledger, &ctx()) else {
                return (Vec::new(), false);
            };
            // Effective variances 1, 1.5, 1.5: mean 13/7, variance 3/7.
            let values = vec![built.evaluation.estimate, built.evaluation.variance];
            let passed = close(values[0], 13.0 / 7.0) && close(values[1], 3.0 / 7.0);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2080 once"]
#[doc = "antecedent-measurement-assay capability:structural.synthesis_transported_prior transport.synthesis_transported_prior.values.1 cov.transported_prior.not_applicable.frequentist.none.l95.transported_prior_matches_the_precision_update.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transported_prior_matches_the_precision_update() {
    score(
        "structural.synthesis_transported_prior",
        "transport.synthesis_transported_prior.values.1",
        "transported_prior_matches_the_precision_update",
        "TransportedPrior",
        110,
        || {
            let mut ledger = EvidenceLedger::new();
            let native = ledger
                .add_source(
                    SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                        .with_observations(rows(0, 100)),
                )
                .expect("native");
            let prior = ledger
                .add_source(
                    SourceDeclaration::new("transported prior", SourceKind::Prior)
                        .with_observations(rows(3_000, 3_010))
                        .with_lineage(Lineage::Original)
                        .with_transport(transport("trial_a", 3)),
                )
                .expect("prior");
            let method = TransportedSynthesisMethod::TransportedPrior { prior };
            let contributions =
                [contribution(prior, 2.0, Some(0.5)), contribution(native, 1.0, None)];
            let Ok(compiled) = Study::compile_transported_synthesis(
                &ledger,
                "updated effect",
                &contributions,
                &method,
                Some("registry"),
                quantity("updated", "registry"),
                PROVIDER,
                &ctx(),
            ) else {
                return (Vec::new(), false);
            };
            let Ok(built) = compiled.execute(&mut ledger, &ctx()) else {
                return (Vec::new(), false);
            };
            // Prior N(2, 1.5) and native N(1, 1): mean 1.4, variance 0.6.
            let values = vec![built.evaluation.estimate, built.evaluation.variance];
            let passed = close(values[0], 1.4) && close(values[1], 0.6);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2081 once"]
#[doc = "antecedent-measurement-assay capability:structural.surrogate_bridge transport.surrogate_bridge_premise.values.1 cov.bridged_value.not_applicable.frequentist.none.l95.bridged_value_matches_the_trial_line.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn bridged_value_matches_the_trial_line() {
    score(
        "structural.surrogate_bridge",
        "transport.surrogate_bridge_premise.values.1",
        "bridged_value_matches_the_trial_line",
        "BridgedValue",
        4,
        || {
            let claim = ClaimEnvelope::new(
                digest(1),
                ContractIdentities::new(
                    digest(10),
                    digest(11),
                    Some(digest(12)),
                    Some(digest(13)),
                    digest(14),
                    digest(15),
                    digest(16),
                ),
                ClaimKind::Point,
                Some(0.8),
                Some(Arc::from("mmol_per_l")),
                ReasoningView::new(
                    SlotAvailability::unavailable("fixture"),
                    SlotAvailability::unavailable("fixture"),
                    SlotAvailability::unavailable("fixture"),
                    SlotAvailability::unavailable("fixture"),
                ),
                ClaimDomains::new(
                    DomainStatus::Identified,
                    DomainStatus::Supported,
                    DomainStatus::Evaluated,
                ),
                None,
                [Arc::<str>::from("prior:p0")],
            );
            let bridge = TransportedSurrogateBridge {
                surrogate: ScientificQuantity {
                    units: "mmol_per_l".into(),
                    ..quantity("trial:biomarker", "children")
                },
                terminal: ScientificQuantity {
                    units: "log_hazard".into(),
                    ..quantity("trial:survival", "children")
                },
                validation: TrialLevelValidation {
                    trials: [(0.0, 0.1), (0.5, 0.5), (1.0, 0.9), (1.5, 1.5)]
                        .into_iter()
                        .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
                            surrogate_effect,
                            terminal_effect,
                        })
                        .collect(),
                    min_trials: 4,
                    min_r_squared: 0.9,
                },
                validated_in: BridgeScope {
                    population_id: "adults".into(),
                    regime_id: "do(treatment=1)".into(),
                },
                validation_evidence: "meta-analysis:ckd-2024".into(),
                diagram: BridgeSelectionDiagram {
                    source_population: "adults".into(),
                    target_population: "children".into(),
                    selection_targets: vec!["biomarker".into()],
                },
                terminal_variable: "survival".into(),
                relation_modifiers: vec!["age".into()],
            };
            let Ok(compiled) = Study::compile_surrogate_bridge(&bridge, &claim, PROVIDER, &ctx())
            else {
                return (Vec::new(), false);
            };
            let Ok(built) = compiled.execute(&ctx()) else { return (Vec::new(), false) };
            // 0.06 + 0.92 * 0.8 = 0.796.
            let values = vec![built.evaluation.value, built.evaluation.source_value];
            let passed = close(values[0], 0.796) && close(values[1], 0.8);
            (values, passed)
        },
    );
}
