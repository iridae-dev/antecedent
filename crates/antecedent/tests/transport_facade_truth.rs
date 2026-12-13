//! Transport publishers checked through the facade against the independent truth their kernel
//! checks use.
//!
//! Each test calls the route a user reaches (a compiled `Study` program, a `StudyBuilder`
//! preparation, or an `antecedent::analysis` route) and asserts the published value against
//! the same closed form, enumeration, hand value or frozen reference the lower-crate check
//! reads. A compiled program names its unit in its plan view; a route that returns plain data
//! declares the unit it publishes with `evidence_unit!`.
//!
//! Oracles:
//!
//! * Inspection policy (`antecedent-design/tests/transported_evaluation.rs`): with
//!   `p = P(faulty)` the source policy is worth `7.5 - 10 p`; a target-native utility is
//!   evaluated by explicit two-stage dynamic programming; a period shift to `p = 0.6` is
//!   worth `1.5`.
//! * Adaptive trial: equal recorded probabilities give the stratum-0 treatment mean `1/2`,
//!   the recorded adaptive probabilities give `4/7`.
//! * Synthesis: two distinct transports pool or borrow (point-mass `tau`) to `13/7` with
//!   variance `3/7`; a transported prior `N(2, 1.5)` against `y = 1, v = 1` gives `1.4` and
//!   `0.6`.
//! * Surrogate bridge: the trial-level line `0.06 + 0.92 x` maps `0.8` to `0.796`.
//! * Assumption range: a point `-4` under a proportional shift bounded by `0.5` has the band
//!   `[-4 - 4 s, -4 + 4 s]` on the grid `{0, 0.25, 0.5}`.
//! * Exact transport routes (ADMG conditional, multi-source, two-step temporal, CPDAG
//!   completions, scenario invariance): every law and every truth is enumerated from the
//!   structural models of the shared fixtures; Dirichlet routes are fed the exact preimage of
//!   the enumerated laws.
//! * Scenario covariance: the closed-form multinomial covariance `(E[ab] - E[a]E[b]) / n`
//!   and, for the posterior, the hand values of the two-row enumeration.
//! * Joint transport: the closed-form Gaussian posterior (Gauss-Jordan inverse of the
//!   posterior precision).
//! * Learned continuous trial: the frozen 40-digit reference of the cross-fitted AIPW.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "closed-form oracles over small dense fixtures; one scenario per test"
)]

#[path = "../../antecedent-estimate/tests/common/admg_conditional_scm.rs"]
mod admg_conditional_scm;
#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod transport_fixture;

use std::sync::Arc;

use antecedent::analysis::posterior_point;
use antecedent::analysis::transport_identification::{
    TransportIdentificationOutcome, TransportIdentificationRequest,
    compile_transport_identification,
};
use antecedent::analysis::{CpdagEvaluation, EvidenceSearch, SequenceEndpoints};
use antecedent::planner::PlanView;
use antecedent::{Study, StudyBuilder};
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
use antecedent_core::{
    ContinuousDomain, ContractIdentities, DistributionAvailability, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, GridSpec, RegimeId, RegimeKind, ResponseFunctional,
    ResponseQuery, SearchLimits, SemanticDigest, TransportQuery, Value, VariableDomain, VariableId,
};
use antecedent_design::adaptive_trial_transport::{
    AdaptiveTransportRequest, TrialMechanism, TrialSelectionDiagram,
};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent_design::temporal_policy_transport::{
    HistoryAlphabet, TemporalPolicyRequest, TemporalTarget, TimeInvariance,
};
use antecedent_design::transport_sensitivity::{
    TransportPremise, TransportRoute, TransportSensitivitySpec, ViolationFamily,
};
use antecedent_design::transported_bridge::{BridgeSelectionDiagram, TransportedSurrogateBridge};
use antecedent_design::transported_policy::{
    ActionUtility, MechanismStatus, ModelMechanism, SelectionDiagram, TargetUtility,
    TransportedPolicyRequest, UtilityProvenance,
};
use antecedent_design::transported_synthesis::{
    TransportedContribution, TransportedSynthesisMethod,
};
use antecedent_estimate::joint_bayesian_transport::{
    DataIdentity, GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions,
    PriorProvenance, SourceData, SourceDependence, SourceSharing, TargetData, TransportGraphClass,
    VaryingBlock,
};
use antecedent_estimate::learned_joint_transport::LearnedJointModel;
use antecedent_estimate::posterior_mean::{DirichletNamespace, PosteriorRequest};
use antecedent_estimate::{
    LearnedContinuousOptions, LearnerSpec, LogisticSpec, RidgeSpec, TrialAipwInput, TrialSampling,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, Cpdag, DenseNodeId};
use antecedent_identify::sid::cpdag_completion::{CpdagCompletionInput, CpdagEvidence};
use antecedent_identify::sid::scenarios::{
    ScenarioCoordinate, TransportScenario, TransportScenarioSet,
};
use antecedent_identify::{
    ADMG_CONDITIONAL_DEFAULT_LIMITS, ClassicalTransportQuery, ConditionalTransportDecision,
    MZ_TRANSPORT_DEFAULT_LIMITS, MzTransportDecision, PopulationFactor, TransportCertificate,
    TransportFormula, TransportIdentification, decide_admg_conditional_transport,
};
use antecedent_io::scenario_covariance_artifact::{
    CovarianceMethodWire, CovarianceScenarioWire, CovarianceSpec, FunctionalWire, RowTableWire,
    ScoreTermWire,
};
use antecedent_stats::synthesis::{MeanPrior, TauPrior};

// ---------------------------------------------------------------------------
// Publication
// ---------------------------------------------------------------------------

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

/// Whether this build publishes the capability `unit`: a development build runs every
/// admitted route, a release build only a unit whose records are current.
fn publishes(unit: &str) -> bool {
    cfg!(feature = "development")
        || antecedent_io_core::unit_support::capability_status(unit)
            .is_some_and(|(admitted, missing)| admitted && missing.is_empty())
}

/// The published value, or `None` when a release build refuses an unsupported `unit`.
#[track_caller]
fn published<T, E: std::fmt::Debug>(unit: &str, result: Result<T, E>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            assert!(!publishes(unit), "{unit} refused although it publishes: {error:?}");
            None
        }
    }
}

/// The unit a compiled program's plan view binds.
#[track_caller]
fn assert_unit(view: &PlanView, unit: &str) {
    let support = view.unit_support().expect("the route is bound to its capability record");
    assert_eq!(support.unit(), unit);
}

#[track_caller]
fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() < tolerance, "{actual} vs {expected}");
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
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

// ---------------------------------------------------------------------------
// The inspection model and policy
// ---------------------------------------------------------------------------

const INSPECT: usize = 0;
const SHIP: usize = 1;
const HOLD: usize = 2;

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

fn inspection_policy() -> ContingentPolicy {
    let after =
        |observation: usize| HistoryKey::from_steps([HistoryStep { action: INSPECT, observation }]);
    ContingentPolicy::new("inspect_then_ship_on_quiet")
        .decide(HistoryKey::root(), INSPECT)
        .decide(after(0), SHIP)
        .decide(after(1), HOLD)
}

fn all_invariant_but_initial(
    model: &FiniteSequentialModel,
) -> Vec<(ModelMechanism, MechanismStatus)> {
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

const TARGET_UTILITY_DIGEST: &str =
    "5d41402abc4b2a76b9719d911017c5925d41402abc4b2a76b9719d911017c592";

fn target_utility() -> TargetUtility {
    let action = |cost, immediate: [f64; 2]| ActionUtility {
        cost,
        immediate: immediate.to_vec(),
        delayed: None,
    };
    TargetUtility {
        provenance: UtilityProvenance {
            source: "plant_b_loss_schedule".into(),
            digest: TARGET_UTILITY_DIGEST.into(),
        },
        terminal: vec![0.0, 0.0],
        actions: vec![
            action(0.5, [0.4, -0.4]),
            action(0.0, [6.0, -14.0]),
            action(0.0, [-1.0, -1.0]),
        ],
    }
}

/// The target-utility value by explicit dynamic programming over the two-stage tree: the sum
/// over the latent state and the panel outcome, no library code.
fn target_value_by_hand(p_faulty: f64) -> f64 {
    let mut total = 0.0;
    for (faulty, mass) in [(false, 1.0 - p_faulty), (true, p_faulty)] {
        let alarm = if faulty { 0.75 } else { 0.25 };
        let state = usize::from(faulty);
        let first = -0.5 + [0.4, -0.4][state];
        let ship = [6.0, -14.0][state];
        let hold = -1.0;
        total += mass * (first + (1.0 - alarm) * ship + alarm * hold);
    }
    total
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_target_native_utility_is_published_at_its_hand_dynamic_programming_value() {
    antecedent::evidence_unit!("capability", "structural.transported_policy_evaluation");
    const UNIT: &str = "structural.transported_policy_evaluation";
    let source = inspection_model();
    let policy = inspection_policy();
    let mut mechanisms = all_invariant_but_initial(&source);
    for row in &mut mechanisms {
        if row.0 == ModelMechanism::Utility {
            row.1 = MechanismStatus::Shifted;
        }
    }
    let diagram = SelectionDiagram {
        source_population: "plant_a".into(),
        target_population: "plant_b".into(),
        mechanisms,
    };
    let utility = target_utility();
    near(target_value_by_hand(0.2), 2.29, 1e-12);
    for faulty in [0.0, 0.2, 0.5, 0.8, 1.0] {
        let law = [1.0 - faulty, faulty];
        let request = TransportedPolicyRequest {
            source: &source,
            policy: &policy,
            target_population: "plant_b",
            target_initial: Some(&law),
            diagram: Some(&diagram),
            target_utility: Some(&utility),
            limits: EvaluationLimits::default(),
        };
        let compiled = Study::compile_transported_policy(&request, &ctx()).unwrap();
        assert_unit(&compiled.plan_view(), UNIT);
        let Some(evaluation) = published(UNIT, compiled.execute(&ctx())) else {
            return;
        };
        near(evaluation.target_value, target_value_by_hand(faulty), 1e-12);
        // The source keeps its own utility: 7.5 - 10 * 0.5 = 2.5.
        near(evaluation.source_value, 2.5, 1e-12);
        assert_eq!(
            evaluation.shifted_mechanisms,
            vec![ModelMechanism::InitialState, ModelMechanism::Utility]
        );
        assert_eq!(evaluation.target_utility.as_ref(), Some(&utility));
    }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_period_shift_is_published_at_the_hand_value_of_the_target_period() {
    antecedent::evidence_unit!("capability", "structural.temporal_policy_evaluation");
    const UNIT: &str = "structural.temporal_policy_evaluation";
    let source = inspection_model();
    let policy = inspection_policy();
    let invariance = TimeInvariance {
        source_period: "2026".into(),
        target_period: "2027".into(),
        horizon: source.horizon,
        mechanisms: all_invariant_but_initial(&source),
    };
    let target = TemporalTarget {
        period: "2027".into(),
        horizon: source.horizon,
        alphabet: HistoryAlphabet::of_model(&source).unwrap(),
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
    let compiled = Study::compile_temporal_policy(&request, &ctx()).unwrap();
    assert_unit(&compiled.plan_view(), UNIT);
    let Some(evaluation) = published(UNIT, compiled.execute(&ctx())) else {
        return;
    };
    // 7.5 - 10 * 0.6 on the target period, 7.5 - 10 * 0.5 on the source.
    near(evaluation.target_value, 1.5, 1e-12);
    near(evaluation.source_value, 2.5, 1e-12);
    assert_eq!(evaluation.horizon, 2);
}

// ---------------------------------------------------------------------------
// Adaptive trial
// ---------------------------------------------------------------------------

/// Eight units, arms {control, treatment}; units 0-3 at (0.5, 0.5), 4-5 at (0.2, 0.8) and
/// 6-7 at (0.4, 0.6) under an epsilon-greedy cell.
fn adaptive_declaration() -> AdaptiveDesignDeclaration {
    let assigned_arm = vec![0, 1, 0, 1, 1, 0, 1, 0];
    AdaptiveDesignDeclaration {
        label: "trial".to_owned(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::EpsilonGreedy,
            outcome: OutcomeStructure::SingleOutcome,
            monitoring: MonitoringStrategy::FixedInterimLooks,
            stopping: StoppingRuleKind::Efficacy,
        },
        arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
        assigned_arm: assigned_arm.clone(),
        policy_history: Some(vec![
            PolicyEpoch { first_unit: 0, policy_identity: digest(1) },
            PolicyEpoch { first_unit: 4, policy_identity: digest(2) },
        ]),
        assignment_probabilities: Some(
            (0..8)
                .map(|unit| match unit {
                    4 | 5 => vec![0.2, 0.8],
                    6 | 7 => vec![0.4, 0.6],
                    _ => vec![0.5, 0.5],
                })
                .collect(),
        ),
        exposure: Some(assigned_arm),
        availability: Some(OutcomeAvailability {
            available_at_look: (0..8).map(|unit| Some(u32::from(unit >= 4))).collect(),
            delay: DelayMechanism::Immediate,
        }),
        outcomes: [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0].iter().map(|&y| vec![y]).collect(),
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
    }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_adaptive_arm_means_weight_by_the_recorded_probabilities() {
    antecedent::evidence_unit!("capability", "structural.adaptive_trial_transport");
    const UNIT: &str = "structural.adaptive_trial_transport";
    let mut flat = adaptive_declaration();
    flat.assignment_probabilities = Some(vec![vec![0.5, 0.5]; 8]);
    let flat = AdaptiveDesignContract::new(flat).unwrap();
    let adaptive = AdaptiveDesignContract::new(adaptive_declaration()).unwrap();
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
    let law = [1.0, 0.0];
    let mut treatment_means = Vec::new();
    for contract in [&flat, &adaptive] {
        let request = AdaptiveTransportRequest {
            contract: Some(contract),
            trial_population: "trial_sites",
            unit_strata: &unit_strata,
            stratum_labels: &labels,
            target_stratum_law: Some(&law),
            diagram: Some(&diagram),
            treatment_arm: 1,
            control_arm: 0,
        };
        let compiled = Study::compile_adaptive_trial(&request, &ctx()).unwrap();
        assert_unit(&compiled.plan_view(), UNIT);
        let Some(estimate) = published(UNIT, compiled.execute(&ctx())) else {
            return;
        };
        // Control units 0 and 2 of stratum 0 carry equal probabilities under both contracts.
        near(estimate.control_mean, 1.0, 1e-12);
        treatment_means.push(estimate.treatment_mean);
    }
    // Equal recorded probabilities weight every unit equally: stratum-0 treatment units 4
    // (y 0) and 6 (y 1) average to 1/2.
    let (equal, weighted) = (treatment_means[0], treatment_means[1]);
    near(equal, 0.5, 1e-12);
    // The recorded adaptive probabilities 0.8 and 0.6 weight them 1.25 and 5/3:
    // (5/3) / (35/12) = 4/7, not the arm-count average 1/2.
    near(weighted, 4.0 / 7.0, 1e-12);
    assert!((weighted - equal).abs() > 0.05);
}

// ---------------------------------------------------------------------------
// Synthesis and the surrogate bridge
// ---------------------------------------------------------------------------

const PROVIDER: &str = "transport-facade-truth";

fn rows(start: u32, end: u32) -> Vec<ObservationId> {
    (start..end).map(|i| ObservationId::from_key("registry", &i.to_le_bytes())).collect()
}

fn transport(byte: u8) -> TransportIdentity {
    TransportIdentity {
        source_populations: vec!["trial_a".to_owned()],
        target_population: "registry".to_owned(),
        selection_diagram: digest(byte),
        assumptions: vec!["outcome mechanism invariant".to_owned()],
    }
}

fn native_source(ledger: &mut EvidenceLedger) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                .with_observations(rows(0, 100)),
        )
        .unwrap()
}

fn carried_source(
    ledger: &mut EvidenceLedger,
    label: &str,
    kind: SourceKind,
    start: u32,
    selection: u8,
) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, kind)
                .with_observations(rows(start, start + 100))
                .with_lineage(Lineage::Original)
                .with_transport(transport(selection)),
        )
        .unwrap()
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

/// Run one synthesis through its compiled cell and return the published estimate and variance.
fn synthesize(
    unit: &str,
    ledger: &mut EvidenceLedger,
    contributions: &[TransportedContribution],
    method: &TransportedSynthesisMethod,
) -> Option<(f64, f64)> {
    let compiled = Study::compile_transported_synthesis(
        ledger,
        "transported synthesis",
        contributions,
        method,
        Some("registry"),
        quantity("synthesis", "registry"),
        PROVIDER,
        &ctx(),
    )
    .unwrap();
    assert_unit(&compiled.plan_view(), unit);
    let built = published(unit, compiled.execute(ledger, &ctx()))?;
    Some((built.evaluation.estimate, built.evaluation.variance))
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn two_distinct_transports_pool_with_independent_transport_errors() {
    antecedent::evidence_unit!("capability", "structural.synthesis_pooling");
    let mut ledger = EvidenceLedger::new();
    let cohort = native_source(&mut ledger);
    let first = carried_source(&mut ledger, "claim one", SourceKind::ExternalClaim, 1_000, 1);
    let second = carried_source(&mut ledger, "claim two", SourceKind::ExternalClaim, 2_000, 2);
    let Some((estimate, variance)) = synthesize(
        "structural.synthesis_pooling",
        &mut ledger,
        &[
            contribution(cohort, 1.0, None),
            contribution(first, 2.0, Some(0.5)),
            contribution(second, 3.0, Some(0.5)),
        ],
        &TransportedSynthesisMethod::Pool { sampling_covariance: None },
    ) else {
        return;
    };
    // Diagonal (1, 1.5, 1.5): precisions 1, 2/3, 2/3.
    near(estimate, 13.0 / 7.0, 1e-12);
    near(variance, 3.0 / 7.0, 1e-12);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn borrowing_with_a_point_mass_tau_publishes_inverse_variance_on_inflated_variances() {
    antecedent::evidence_unit!("capability", "structural.synthesis_borrowing");
    let mut ledger = EvidenceLedger::new();
    let cohort = native_source(&mut ledger);
    let first = carried_source(&mut ledger, "claim one", SourceKind::ExternalClaim, 1_000, 1);
    let second = carried_source(&mut ledger, "claim two", SourceKind::ExternalClaim, 2_000, 2);
    let Some((estimate, variance)) = synthesize(
        "structural.synthesis_borrowing",
        &mut ledger,
        &[
            contribution(cohort, 1.0, None),
            contribution(first, 2.0, Some(0.5)),
            contribution(second, 3.0, Some(0.5)),
        ],
        &TransportedSynthesisMethod::Borrow {
            mean_prior: MeanPrior::Flat,
            tau_prior: TauPrior { support: vec![0.0], probabilities: vec![1.0] },
        },
    ) else {
        return;
    };
    // A point mass at tau = 0 leaves the effective variances (1, 1.5, 1.5).
    near(estimate, 13.0 / 7.0, 1e-12);
    near(variance, 3.0 / 7.0, 1e-12);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_transported_prior_carries_its_extra_variance_once() {
    antecedent::evidence_unit!("capability", "structural.synthesis_transported_prior");
    let mut ledger = EvidenceLedger::new();
    let cohort = native_source(&mut ledger);
    let prior = carried_source(&mut ledger, "transported prior", SourceKind::Prior, 3_000, 3);
    let Some((estimate, variance)) = synthesize(
        "structural.synthesis_transported_prior",
        &mut ledger,
        &[contribution(prior, 2.0, Some(0.5)), contribution(cohort, 1.0, None)],
        &TransportedSynthesisMethod::TransportedPrior { prior },
    ) else {
        return;
    };
    // Prior N(2, 1 + 0.5), native y = 1, v = 1: precision 1/1.5 + 1 = 5/3, variance 0.6,
    // mean 0.6 (2/1.5 + 1) = 1.4.
    near(estimate, 1.4, 1e-12);
    near(variance, 0.6, 1e-12);
}

fn surrogate_claim(value: f64) -> ClaimEnvelope {
    ClaimEnvelope::new(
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
        Some(value),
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
    )
}

fn surrogate_bridge(
    claim_population: &str,
    selection_targets: &[&str],
) -> TransportedSurrogateBridge {
    TransportedSurrogateBridge {
        surrogate: ScientificQuantity {
            units: "mmol_per_l".into(),
            ..quantity("trial:biomarker", claim_population)
        },
        terminal: ScientificQuantity {
            units: "log_hazard".into(),
            ..quantity("trial:survival", claim_population)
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
            target_population: claim_population.into(),
            selection_targets: selection_targets.iter().map(|s| (*s).to_owned()).collect(),
        },
        terminal_variable: "survival".into(),
        relation_modifiers: vec!["age".into()],
    }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The kernel check derives a claim in the validated population; the published route is a
/// transported response, so it carries a claim into `children` and refuses the native claim as
/// not transported. The truth is the same trial-level line.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_bridge_value_is_the_hand_trial_level_line() {
    antecedent::evidence_unit!("capability", "structural.surrogate_bridge");
    const UNIT: &str = "structural.surrogate_bridge";
    // Sxx = 1.25, Sxy = 1.15: slope 0.92, intercept 0.06.
    for (surrogate, terminal) in [(0.8, 0.06 + 0.92 * 0.8), (1.5, 0.06 + 0.92 * 1.5)] {
        let compiled = Study::compile_surrogate_bridge(
            &surrogate_bridge("children", &["biomarker"]),
            &surrogate_claim(surrogate),
            PROVIDER,
            &ctx(),
        )
        .unwrap();
        assert_unit(&compiled.plan_view(), UNIT);
        let Some(built) = published(UNIT, compiled.execute(&ctx())) else {
            return;
        };
        near(built.evaluation.value, terminal, 1e-12);
        assert!(built.evaluation.transported);
    }
    near(0.06 + 0.92 * 0.8, 0.796, 1e-12);
    // A claim already in the validated population is a native bridged claim, not a transport.
    let native = Study::compile_surrogate_bridge(
        &surrogate_bridge("adults", &[]),
        &surrogate_claim(0.8),
        PROVIDER,
        &ctx(),
    )
    .unwrap()
    .execute(&ctx());
    assert!(native.is_err());
}

// ---------------------------------------------------------------------------
// Assumption range
// ---------------------------------------------------------------------------

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_proportional_range_scales_with_the_magnitude_of_a_negative_point() {
    antecedent::evidence_unit!("capability", "propagation_chain.transport_assumption_range");
    const UNIT: &str = "propagation_chain.transport_assumption_range";
    let spec = TransportSensitivitySpec {
        route: TransportRoute::MeasurementTransport,
        quantity: ScientificQuantity {
            units: "mmHg".into(),
            regime_id: "do(a=1)".into(),
            functional_id: "mean".into(),
            ..quantity("effect", "target")
        },
        point_value: -4.0,
        family: ViolationFamily::ProportionalShift { bound: 0.5 },
        grid_points: 3,
        source_population: "source".into(),
        target_population: "target".into(),
        query_binding: "derivation:1".into(),
        provider_snapshot: "snapshot:1".into(),
        causal_contract_id: "contract:1".into(),
    };
    let compiled =
        antecedent::analysis::transport_assumption_program::compile_transport_assumption_range(
            spec,
            &ctx(),
        )
        .unwrap();
    assert_unit(&compiled.plan_view(), UNIT);
    let Some(range) = published(UNIT, compiled.execute(&ctx())) else {
        return;
    };
    // [v - s |v|, v + s |v|] at s in {0, 0.25, 0.5}.
    assert_eq!(range.grid(), &[0.0, 0.25, 0.5]);
    assert_eq!(range.lower(), &[-4.0, -5.0, -6.0]);
    assert_eq!(range.upper(), &[-4.0, -3.0, -2.0]);
    assert_eq!(range.coordinate().units, "fraction");
    assert_eq!(range.premise(), TransportPremise::MeasurementInvariance);
}

// ---------------------------------------------------------------------------
// ADMG conditional transport
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Every level of `x ∪ w`, one representative each.
fn conditional_levels(n: usize, x: &[usize], w: &[usize]) -> Vec<usize> {
    (0..(1usize << n))
        .filter(|level| (0..n).all(|i| (level >> i) & 1 == 0 || x.contains(&i) || w.contains(&i)))
        .collect()
}

#[allow(
    clippy::option_option,
    reason = "The outer option represents unavailable evidence and the inner option represents a refused answer."
)]
/// Decide `P*(y | do(x), w)` and, when identified, publish it through the prepared facade
/// route on `data` at every level of `x ∪ w`. `None` when not identified; `Some(None)` when a
/// release build refuses the unit.
fn conditional_published(
    scm: &admg_conditional_scm::Scm,
    data: ExactTransportData,
    (y, x, w): (&[usize], &[usize], &[usize]),
) -> Option<Option<Vec<antecedent_expr::ExactDistribution>>> {
    let (catalog, _) = scm.catalog_and_laws();
    let ConditionalTransportDecision::Identified(functional) = decide_admg_conditional_transport(
        &scm.diagram(),
        &admg_conditional_scm::query(y, x, w),
        &catalog,
        ADMG_CONDITIONAL_DEFAULT_LIMITS,
        &ExecutionContext::for_tests(3),
    )
    .unwrap() else {
        return None;
    };
    let requests = conditional_levels(scm.n, x, w)
        .into_iter()
        .map(|level| admg_conditional_scm::request(x, w, level))
        .collect();
    let prepared = StudyBuilder::admg_conditional_transport(
        scm.diagram(),
        *functional,
        ADMG_CONDITIONAL_DEFAULT_LIMITS,
        data,
        requests,
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    Some(
        published("structural.admg_conditional_transport", prepared.estimate(&ctx()))
            .map(|result| result.distributions().to_vec()),
    )
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_seeded_four_node_sample_is_published_at_the_enumerated_conditional_truth() {
    antecedent::evidence_unit!("capability", "structural.admg_conditional_transport");
    let pairs: Vec<(usize, usize)> = (0..4).flat_map(|a| (a + 1..4).map(move |b| (a, b))).collect();
    let mut rng = Rng(0x2A2B_B1C0);
    let mut identified = 0usize;
    for _ in 0..400 {
        let directed = rng.below(64);
        let bidirected = rng.below(64);
        let scm = admg_conditional_scm::Scm {
            n: 4,
            directed: pairs
                .iter()
                .enumerate()
                .filter(|(i, _)| directed & (1 << i) != 0)
                .map(|(_, e)| *e)
                .collect(),
            bidirected: pairs
                .iter()
                .enumerate()
                .filter(|(i, _)| bidirected & (1 << i) != 0)
                .map(|(_, e)| *e)
                .collect(),
            selected: (0..4).filter(|_| rng.below(3) == 0).collect(),
            params: rng.below(3),
            target_zero: Vec::new(),
        };
        let (mut y, mut x, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for node in 0..4 {
            match rng.below(4) {
                0 => y.push(node),
                1 => x.push(node),
                2 => w.push(node),
                _ => {}
            }
        }
        if y.is_empty() || w.is_empty() {
            continue;
        }
        let (_, data) = scm.catalog_and_laws();
        let Some(outcome) = conditional_published(&scm, data, (&y, &x, &w)) else {
            continue;
        };
        let Some(distributions) = outcome else {
            return;
        };
        identified += 1;
        for (point, level) in distributions.iter().zip(conditional_levels(scm.n, &x, &w)) {
            let truth = scm.truth(&y, &x, &w, level).expect("positive parameterization");
            assert_eq!(point.probabilities.len(), truth.len());
            for (actual, expected) in point.probabilities.iter().zip(&truth) {
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "y={y:?} x={x:?} w={w:?} level={level} directed={:?} bidirected={:?} \
                     selected={:?}: {actual} != {expected}",
                    scm.directed,
                    scm.bidirected,
                    scm.selected
                );
            }
        }
    }
    assert!(identified > 150, "identified {identified}");
}

/// Laws whose Dirichlet posterior mean (concentration `c`), taken through the facade's
/// posterior route, is exactly the supplied ones. Returns the updated laws and the largest
/// cell the update moved; `None` when a release build refuses the unit.
fn dirichlet_preimage(
    unit: &str,
    data: &ExactTransportData,
    c: f64,
    namespace: DirichletNamespace,
) -> Option<(ExactTransportData, f64)> {
    let mut moved = 0.0_f64;
    let mut laws = Vec::new();
    for law in data.laws() {
        let u = law.probabilities();
        let k = u.iter().filter(|p| **p > 0.0).count() as f64;
        let counts: Vec<f64> = u
            .iter()
            .map(|&p| {
                if p > 0.0 {
                    let w = p * (1.0 + k * c) - c;
                    assert!(w >= 0.0, "cell {p} is below the update floor");
                    moved = moved.max((w - p).abs());
                    w
                } else {
                    0.0
                }
            })
            .collect();
        let mean = published(
            unit,
            posterior_point::dirichlet_supported(
                &counts,
                PosteriorRequest::IndependentNormal { scale: c },
                namespace,
                &ctx(),
            ),
        )?;
        for (m, p) in mean.iter().zip(u) {
            near(*m, *p, 1e-12);
        }
        laws.push(
            ExactDiscreteLaw::try_new(
                law.population(),
                law.regime(),
                law.interventions().to_vec(),
                law.axes().to_vec(),
                mean,
                law.snapshot_identity(),
                law.tolerance(),
            )
            .unwrap(),
        );
    }
    Some((ExactTransportData::try_new(laws, data.max_support_rows()).unwrap(), moved))
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn conditional_transport_on_published_dirichlet_means_is_the_enumerated_truth() {
    const UNIT: &str = "structural.admg_conditional_bayesian";
    antecedent::evidence_unit!("capability", UNIT);
    let chain = admg_conditional_scm::Scm {
        n: 3,
        directed: vec![(0, 1), (1, 2)],
        bidirected: vec![],
        selected: vec![0],
        params: 0,
        target_zero: vec![],
    };
    let confounded =
        |params| admg_conditional_scm::Scm { bidirected: vec![(1, 2)], params, ..chain.clone() };
    let mut chain_checked = false;
    for (is_chain, scm) in [(true, chain.clone()), (false, confounded(0)), (false, confounded(1))] {
        let (_, data) = scm.catalog_and_laws();
        let Some((updated, moved)) =
            dirichlet_preimage(UNIT, &data, 1e-6, DirichletNamespace::AdmgConditional)
        else {
            return;
        };
        assert!(moved > 1e-8, "the update must be nontrivial: {moved}");
        let (y, x, w): (&[usize], &[usize], &[usize]) = (&[2], &[1], &[0]);
        let Some(outcome) = conditional_published(&scm, updated, (y, x, w)) else {
            assert!(!is_chain, "the selected-root chain is identified");
            continue;
        };
        let Some(distributions) = outcome else {
            return;
        };
        chain_checked |= is_chain;
        for (point, level) in distributions.iter().zip(conditional_levels(scm.n, x, w)) {
            let truth = scm.truth(y, x, w, level).expect("positive parameterization");
            for (actual, expected) in point.probabilities.iter().zip(&truth) {
                near(*actual, *expected, 1e-9);
            }
        }
    }
    assert!(chain_checked);
}

// ---------------------------------------------------------------------------
// Multi-source limited experiments
// ---------------------------------------------------------------------------

/// Identify the multi-source formula through its compiled identification, bind it to the
/// catalog, and publish `P*(y | do(x))` for both `x` through the prepared exact route.
fn multi_source_risks(data: ExactTransportData) -> Option<[f64; 2]> {
    use transport_fixture::mz_fixture::{X, evidence, graph, query, sources};
    use transport_fixture::z_scm::{risk_of, vid};
    const UNIT: &str = "design_based.mz_transport_identification";
    let (catalog, _) = evidence();
    let decide = compile_transport_identification(
        TransportIdentificationRequest::MzTransport {
            graph: graph(),
            query: query(sources()),
            catalog: catalog.clone(),
            limits: MZ_TRANSPORT_DEFAULT_LIMITS,
        },
        &ctx(),
    )
    .unwrap();
    assert_unit(&decide.plan_view(), UNIT);
    let TransportIdentificationOutcome::MzTransport(MzTransportDecision::Identified {
        derivation,
        ..
    }) = published(UNIT, decide.identify(&ctx()))?
    else {
        panic!("the complementary catalog identifies");
    };
    let bind = compile_transport_identification(
        TransportIdentificationRequest::MzTransportBinding { graph: graph(), derivation, catalog },
        &ctx(),
    )
    .unwrap();
    assert_unit(&bind.plan_view(), UNIT);
    let TransportIdentificationOutcome::MzTransportBinding(functional) =
        published(UNIT, bind.identify(&ctx()))?
    else {
        panic!("a bound multi-source functional");
    };
    let prepared = StudyBuilder::mz_transport(
        graph(),
        *functional,
        MZ_TRANSPORT_DEFAULT_LIMITS,
        data,
        [false, true].map(|x| Assignment::from_pairs([(vid(X), Value::Bool(x))])).to_vec(),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    let result = published("design_based.mz_transport_point", prepared.estimate(&ctx()))?;
    let distributions = result.distributions();
    Some([risk_of(&distributions[0]), risk_of(&distributions[1])])
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_identified_multi_source_formula_is_published_at_the_target_interventional_truth() {
    use transport_fixture::mz_fixture::{X, Y, evidence, source_b_scm, target_scm};
    antecedent::evidence_unit!("capability", "design_based.mz_transport_point");
    antecedent::evidence_unit!("capability", "design_based.mz_transport_identification");
    let (_, data) = evidence();
    let Some(risks) = multi_source_risks(data) else {
        return;
    };
    for x in [0u8, 1] {
        let truth = target_scm().risk(&[(X, x)], Y);
        near(risks[usize::from(x)], truth, 1e-12);
    }
    // The fixture is not trivial: the target's observational conditional and a source's own
    // interventional law both differ from the target truth.
    let observational = target_scm().law(&[], &[X, Y]);
    let naive = observational[3] / (observational[2] + observational[3]);
    assert!((naive - target_scm().risk(&[(X, 1)], Y)).abs() > 1e-3);
    assert!((source_b_scm().risk(&[(X, 1)], Y) - target_scm().risk(&[(X, 1)], Y)).abs() > 1e-3);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_multi_source_formula_on_published_dirichlet_means_is_the_target_truth() {
    use transport_fixture::mz_fixture::{X, Y, evidence, target_scm};
    const UNIT: &str = "structural.multi_source_limited_experiment_bayesian";
    antecedent::evidence_unit!("capability", UNIT);
    let (_, data) = evidence();
    let Some((updated, moved)) =
        dirichlet_preimage(UNIT, &data, 1e-5, DirichletNamespace::MultiSource)
    else {
        return;
    };
    assert!(moved > 1e-8, "the update must be nontrivial: {moved}");
    let Some(risks) = multi_source_risks(updated) else {
        return;
    };
    for x in [0u8, 1] {
        near(risks[usize::from(x)], target_scm().risk(&[(X, x)], Y), 1e-9);
    }
}

// ---------------------------------------------------------------------------
// Two-step temporal transport
// ---------------------------------------------------------------------------

const TEMPORAL_BUDGET: SearchLimits = SearchLimits { operations: 100_000, depth: 256 };

/// The whole-sequence value published by the prepared temporal route on `data`.
fn temporal_published(data: &ExactTransportData, a1: u8, a2: u8) -> Option<f64> {
    use transport_fixture::temporal_fixture::{catalog, sequence, spec};
    let seq = sequence(f64::from(a1), f64::from(a2));
    let prepared = StudyBuilder::temporal_transport_sequence(
        &spec(),
        SequenceEndpoints { sequence: &seq, source: "source", target: "target" },
        EvidenceSearch { catalog: catalog(), budget: TEMPORAL_BUDGET },
        data.clone(),
        ExactEvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    published("structural.two_step_temporal_estimate", prepared.estimate(&ctx()))
        .map(|report| report.mean)
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_sequence_is_one_intervention_and_never_per_step_products() {
    use transport_fixture::temporal_fixture::{A1, A2, L2, Y, laws, source_scm, target_scm, truth};
    antecedent::evidence_unit!("capability", "structural.two_step_temporal_estimate");
    let (source, target) = (source_scm(), target_scm());
    let data = laws(&source, &target, &[]);
    let mut narrowest_step = f64::MAX;
    for (a1, a2) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
        let expected = truth(&target, [a1, a2]);
        let Some(mean) = temporal_published(&data, a1, a2) else {
            return;
        };
        near(mean, expected, 1e-12);
        // Transporting each step alone: the target's own P*(l2 | a1) times the source's
        // response to do(a2) given l2 in its natural course.
        let l2_given_a1 = target.law(&[(A1, a1)], &[L2]);
        let by_step = source.law(&[(A2, a2)], &[L2, Y]);
        let per_step: f64 = (0..2usize)
            .map(|l2| {
                let mass = by_step[l2 * 2] + by_step[l2 * 2 + 1];
                l2_given_a1[l2] * by_step[l2 * 2 + 1] / mass
            })
            .sum();
        narrowest_step = narrowest_step.min((per_step - expected).abs());
    }
    assert!(narrowest_step > 0.05, "per-step product gap {narrowest_step}");
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_two_step_sequence_on_published_dirichlet_means_is_the_target_truth() {
    use transport_fixture::temporal_fixture::{laws, source_scm, target_scm, truth};
    const UNIT: &str = "structural.two_step_temporal_bayesian";
    antecedent::evidence_unit!("capability", UNIT);
    let data = laws(&source_scm(), &target_scm(), &[]);
    let Some((updated, moved)) =
        dirichlet_preimage(UNIT, &data, 1e-6, DirichletNamespace::TwoStepTemporal)
    else {
        return;
    };
    assert!(moved > 1e-8, "the update must be nontrivial: {moved}");
    for (a1, a2) in [(0_u8, 0_u8), (0, 1), (1, 0), (1, 1)] {
        let Some(mean) = temporal_published(&updated, a1, a2) else {
            return;
        };
        near(mean, truth(&target_scm(), [a1, a2]), 1e-9);
    }
}

// ---------------------------------------------------------------------------
// CPDAG completions
// ---------------------------------------------------------------------------

type Edges = Vec<(u32, u32)>;

struct CpdagCase {
    name: &'static str,
    nodes: u32,
    undirected: Edges,
    directed: Edges,
    total: usize,
}

fn cpdag_cases() -> Vec<CpdagCase> {
    let case = |name, nodes, undirected: &[(u32, u32)], directed: &[(u32, u32)], total| CpdagCase {
        name,
        nodes,
        undirected: undirected.to_vec(),
        directed: directed.to_vec(),
        total,
    };
    vec![
        case("chain", 3, &[(0, 1), (1, 2)], &[], 3),
        case("collider", 3, &[], &[(0, 1), (2, 1)], 1),
        case("triangle", 3, &[(0, 1), (1, 2), (0, 2)], &[], 6),
        case("star_five", 5, &[(0, 1), (0, 2), (0, 3), (0, 4)], &[], 5),
        case("collider_and_pair", 5, &[(3, 4)], &[(0, 2), (1, 2)], 2),
        case("six_nodes", 6, &[(0, 1), (1, 2), (3, 4), (4, 5), (3, 5)], &[], 18),
    ]
}

fn acyclic(nodes: u32, edges: &[(u32, u32)]) -> bool {
    let mut indegree = vec![0_usize; nodes as usize];
    for (_, child) in edges {
        indegree[*child as usize] += 1;
    }
    let mut ready = (0..nodes).filter(|i| indegree[*i as usize] == 0).collect::<Vec<_>>();
    let mut seen = 0;
    while let Some(node) = ready.pop() {
        seen += 1;
        for (parent, child) in edges {
            if *parent == node {
                indegree[*child as usize] -= 1;
                if indegree[*child as usize] == 0 {
                    ready.push(*child);
                }
            }
        }
    }
    seen == nodes as usize
}

/// Every orientation of the skeleton that keeps the CPDAG's directed edges, has no directed
/// cycle and has exactly the CPDAG's unshielded colliders: a brute force that never calls the
/// library's enumeration.
fn completion_oracle(case: &CpdagCase) -> std::collections::BTreeSet<Edges> {
    let skeleton = case
        .undirected
        .iter()
        .chain(&case.directed)
        .map(|(a, b)| (*a.min(b), *a.max(b)))
        .collect::<Vec<_>>();
    let adjacent = |x: u32, y: u32| skeleton.contains(&(x.min(y), x.max(y)));
    let colliders = |edges: &[(u32, u32)]| {
        let mut out = std::collections::BTreeSet::new();
        for (x, y) in edges {
            for (z, y2) in edges {
                if y == y2 && x < z && !adjacent(*x, *z) {
                    out.insert((*x, *y, *z));
                }
            }
        }
        out
    };
    let target = colliders(&case.directed);
    let mut result = std::collections::BTreeSet::new();
    for mask in 0..(1_u32 << skeleton.len()) {
        let edges = skeleton
            .iter()
            .enumerate()
            .map(|(i, (a, b))| if (mask >> i) & 1 == 1 { (*a, *b) } else { (*b, *a) })
            .collect::<Vec<_>>();
        let keeps_directed = case.directed.iter().all(|e| edges.contains(e));
        if keeps_directed && colliders(&edges) == target && acyclic(case.nodes, &edges) {
            let mut sorted = edges;
            sorted.sort_unstable();
            result.insert(sorted);
        }
    }
    result
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn binary_axis(variable: u32) -> DiscreteAxis {
    DiscreteAxis { variable: v(variable), values: Arc::from([Value::f64(0.0), Value::f64(1.0)]) }
}

fn binary_coordinates(names: &[(u32, &str)]) -> Arc<[ScenarioCoordinate]> {
    names
        .iter()
        .map(|(id, name)| ScenarioCoordinate {
            variable: v(*id),
            name: Arc::from(*name),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect::<Vec<_>>()
        .into()
}

fn regime(id: u32, population: &str, interventions: &[u32], measured: &[u32]) -> EvidenceRegime {
    EvidenceRegime::try_new(
        RegimeId::from_raw(id),
        if interventions.is_empty() { RegimeKind::Observational } else { RegimeKind::Experimental },
        EvidenceKind::Available,
        interventions.iter().copied().map(v).collect::<Vec<_>>(),
        [],
        measured.iter().copied().map(v).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .unwrap()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_completions_are_the_brute_force_truth_sets() {
    const UNIT: &str = "structural.cpdag_completion_estimate";
    antecedent::evidence_unit!("capability", UNIT);
    for case in cpdag_cases() {
        let expected = completion_oracle(&case);
        assert_eq!(expected.len(), case.total, "{}: the oracle count", case.name);
        let mut graph = Cpdag::with_variables(case.nodes);
        for (a, b) in &case.undirected {
            graph.insert_undirected(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
        }
        for (a, b) in &case.directed {
            graph.insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
        }
        let nodes: Vec<u32> = (0..case.nodes).collect();
        let names: Vec<String> = nodes.iter().map(|i| format!("v{i}")).collect();
        let named: Vec<(u32, &str)> =
            nodes.iter().copied().zip(names.iter().map(String::as_str)).collect();
        // A uniform joint law of the target over every node: each completion's do(v1) -> v2 is
        // identified, so every completion is reported.
        let cells = 1usize << case.nodes;
        let law = ExactDiscreteLaw::try_new(
            "target",
            RegimeId::from_raw(0),
            [],
            nodes.iter().copied().map(binary_axis).collect::<Vec<_>>(),
            vec![1.0 / cells as f64; cells],
            "target",
            LawTolerance::default(),
        )
        .unwrap();
        let evidence = CpdagEvidence::Shared {
            evidence_identity: Arc::from("target-law"),
            catalog: EvidenceCatalog::try_new([], vec![regime(0, "target", &[], &nodes)], [], None)
                .unwrap(),
        };
        let prepared = StudyBuilder::cpdag_completion_scenarios(
            CpdagCompletionInput::new(graph),
            binary_coordinates(&named),
            ClassicalTransportQuery {
                outcomes: Arc::from([v(2)]),
                treatments: Arc::from([v(1)]),
                source: Arc::from("source"),
                target: Arc::from("target"),
            },
            evidence,
            SearchLimits { operations: 10_000_000, depth: 256 },
            CpdagEvaluation {
                data: ExactTransportData::try_new(vec![law], 1000).unwrap(),
                request: Assignment::from_pairs([(v(1), Value::f64(1.0))]),
                limits: ExactEvaluationLimits::default(),
            },
            &ctx(),
        )
        .unwrap();
        let Some(report) = published(UNIT, prepared.estimate(&ctx())) else {
            return;
        };
        assert!(report.receipt.is_none(), "{}: no budget stop", case.name);
        assert_eq!(report.not_enumerated, 0, "{}", case.name);
        assert_eq!(report.total(), case.total, "{}", case.name);
        let found: std::collections::BTreeSet<Edges> = report
            .completions
            .iter()
            .map(|completion| completion.edges.iter().map(|(a, b)| (a.raw(), b.raw())).collect())
            .collect();
        assert_eq!(found, expected, "{}: completion sets", case.name);
        assert_eq!(report.completions.len(), case.total, "{}", case.name);
    }
}

// ---------------------------------------------------------------------------
// Scenario invariance
// ---------------------------------------------------------------------------

const Z: u32 = 0;
const X: u32 = 1;
const Y: u32 = 2;

/// Binary SCM: `z ~ Bern(pz)`, `u ~ Bern(pu)` independent; `x | z, u ~ Bern(px[z][u])`;
/// `y | x, z, u ~ Bern(py[x][z][u])`.
#[derive(Clone, Copy)]
struct InvarianceScm {
    pz: f64,
    pu: f64,
    px: [[f64; 2]; 2],
    py: [[[f64; 2]; 2]; 2],
}

fn base_scm() -> InvarianceScm {
    InvarianceScm {
        pz: 0.3,
        pu: 0.4,
        px: [[0.2, 0.7], [0.5, 0.9]],
        py: [[[0.1, 0.4], [0.3, 0.6]], [[0.5, 0.8], [0.35, 0.95]]],
    }
}

/// The target population: the source with the selected nodes' mechanisms changed.
fn shifted_scm(selected: &[u32]) -> InvarianceScm {
    let mut t = base_scm();
    if selected.contains(&Z) {
        t.pz = 0.7;
    }
    if selected.contains(&X) {
        t.px = [[0.6, 0.1], [0.3, 0.45]];
    }
    if selected.contains(&Y) {
        t.py = [[[0.7, 0.2], [0.55, 0.15]], [[0.25, 0.5], [0.65, 0.05]]];
    }
    t
}

fn pr(p: f64, one: usize) -> f64 {
    if one == 1 { p } else { 1.0 - p }
}

/// `P(y = 1 | do(x), z)` in the SCM.
fn y_do_x_given_z(s: &InvarianceScm, x: usize, z: usize) -> f64 {
    (0..2).map(|u| pr(s.pu, u) * s.py[x][z][u]).sum()
}

/// `P(y = 1 | do(x))` in the SCM.
fn y_do_x(s: &InvarianceScm, x: usize) -> f64 {
    (0..2).map(|z| pr(s.pz, z) * y_do_x_given_z(s, x, z)).sum()
}

/// The source experiment `P_s(z, y | do(x = 1))` (axes z, y) and the target's observational
/// joint `P*(z, x, y)`, both enumerated from their SCMs.
fn invariance_laws(source: &InvarianceScm, target: &InvarianceScm) -> ExactTransportData {
    let mut experiment = Vec::new();
    for z in 0..2 {
        for y in 0..2 {
            experiment.push(pr(source.pz, z) * pr(y_do_x_given_z(source, 1, z), y));
        }
    }
    let mut joint = Vec::new();
    for z in 0..2 {
        for x in 0..2 {
            for y in 0..2 {
                joint.push(
                    (0..2)
                        .map(|u| {
                            pr(target.pz, z)
                                * pr(target.pu, u)
                                * pr(target.px[z][u], x)
                                * pr(target.py[x][z][u], y)
                        })
                        .sum::<f64>(),
                );
            }
        }
    }
    ExactTransportData::try_new(
        vec![
            ExactDiscreteLaw::try_new(
                "source",
                RegimeId::from_raw(1),
                [InterventionAssignment::concrete(v(X), Value::f64(1.0))],
                vec![binary_axis(Z), binary_axis(Y)],
                experiment,
                "trial",
                LawTolerance::default(),
            )
            .unwrap(),
            ExactDiscreteLaw::try_new(
                "target",
                RegimeId::from_raw(0),
                [],
                vec![binary_axis(Z), binary_axis(X), binary_axis(Y)],
                joint,
                "target",
                LawTolerance::default(),
            )
            .unwrap(),
        ],
        1000,
    )
    .unwrap()
}

fn invariance_scenario(name: &str, selections: &[u32]) -> TransportScenario {
    let mut graph = Admg::with_variables(3);
    for (a, b) in [(Z, X), (Z, Y), (X, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    graph.insert_bidirected(DenseNodeId::from_raw(X), DenseNodeId::from_raw(Y)).unwrap();
    TransportScenario {
        name: Arc::from(name),
        diagram: antecedent_graph::SelectionDiagram::try_new(
            graph,
            Arc::<[VariableId]>::from(selections.iter().copied().map(v).collect::<Vec<_>>()),
        )
        .unwrap(),
        weight: None,
        coordinates: binary_coordinates(&[(Z, "z"), (X, "x"), (Y, "y")]),
    }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_invariance_factors_rebuild_the_target_interventional_truth() {
    antecedent::evidence_unit!("capability", "structural.scenario_envelope_estimate");
    antecedent::evidence_unit!("capability", "structural.transport_scenario_set");
    const UNIT: &str = "structural.scenario_invariance_report";
    antecedent::evidence_unit!("capability", UNIT);
    let catalog = EvidenceCatalog::try_new(
        [],
        vec![regime(1, "source", &[X], &[Z, Y]), regime(0, "target", &[], &[Z, X, Y])],
        [],
        None,
    )
    .unwrap();
    let placements: [(&str, &[u32]); 3] = [("direct", &[]), ("on_x", &[X]), ("on_z", &[Z])];
    for (name, selected) in placements {
        let (source, target) = (base_scm(), shifted_scm(selected));
        let set = TransportScenarioSet::try_new(vec![invariance_scenario(name, selected)]).unwrap();
        let prepared = StudyBuilder::transport_scenarios(
            &set,
            ClassicalTransportQuery {
                outcomes: Arc::from([v(Y)]),
                treatments: Arc::from([v(X)]),
                source: Arc::from("source"),
                target: Arc::from("target"),
            },
            EvidenceSearch {
                catalog: catalog.clone(),
                budget: SearchLimits { operations: 100_000, depth: 256 },
            },
            invariance_laws(&source, &target),
            Assignment::from_pairs([(v(X), Value::f64(1.0))]),
            ExactEvaluationLimits::default(),
            &ctx(),
        )
        .unwrap();
        let compiled =
            antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile(prepared.clone()).expect("transport scenario set");
        assert_unit(&compiled.plan_view(), "structural.transport_scenario_set");
        let Some(scenario_run) =
            published("structural.transport_scenario_set", compiled.execute(&ctx()))
        else {
            return;
        };
        let set_envelope =
            scenario_run.report.envelope.as_ref().expect("an identified scenario set");
        near(set_envelope.means[0].lower, y_do_x(&target, 1), 1e-12);
        near(set_envelope.means[0].upper, y_do_x(&target, 1), 1e-12);
        let Some(report) =
            published("structural.scenario_envelope_estimate", prepared.estimate(&ctx()))
        else {
            return;
        };
        let Some(invariance) = published(
            UNIT,
            StudyBuilder::scenario_invariance(prepared.prepared(), &report, &ctx()),
        ) else {
            return;
        };
        let listed = &invariance.scenario(name).expect("the scenario is reported").report;
        assert_eq!(listed.status(), "identified", "{name}");
        // The answer rebuilt from nothing but the factors the published report lists, each
        // enumerated from the source or the target SCM.
        let invariances = listed.invariances().expect("an identified report lists them");
        assert_eq!(invariances.len(), 1, "{name}");
        let target_factors = listed.target_factors().unwrap();
        for x in 0..2 {
            let rebuilt = match invariances[0].conditioned_on.as_slice() {
                [] => {
                    assert!(target_factors.is_empty(), "{name}");
                    y_do_x(&source, x)
                }
                [only] if *only == v(Z) => {
                    assert_eq!(target_factors.len(), 1, "{name}");
                    assert_eq!(target_factors[0].variables, [v(Z)], "{name}");
                    (0..2).map(|z| pr(target.pz, z) * y_do_x_given_z(&source, x, z)).sum()
                }
                other => panic!("{name}: unexpected conditioning {other:?}"),
            };
            near(rebuilt, y_do_x(&target, x), 1e-12);
        }
        // The published point of the one scenario is the target truth at do(x = 1).
        let envelope = report.envelope.as_ref().expect("an identified scenario");
        near(envelope.means[0].lower, y_do_x(&target, 1), 1e-12);
        near(envelope.means[0].upper, y_do_x(&target, 1), 1e-12);
    }
    // Selection on z matters: the source population's own answer is a different number.
    assert!((y_do_x(&base_scm(), 0) - y_do_x(&shifted_scm(&[Z]), 0)).abs() > 0.05);
}

// ---------------------------------------------------------------------------
// Score posteriors
// ---------------------------------------------------------------------------

/// scores 1,3 give posterior mean 1 by hand shrinkage
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_score_posterior_means_are_the_hand_shrinkage_of_two_scores() {
    const LEARNED: &str = "structural.learned_continuous_trial_bayesian";
    const DOSE: &str = "structural.smoothed_dose_response_bayesian";
    antecedent::evidence_unit!("capability", "structural.learned_continuous_trial_bayesian");
    antecedent::evidence_unit!("capability", "structural.smoothed_dose_response_bayesian");
    // Scores 1 and 3: n = 2, mean 2, unbiased variance 2, so the standard-normal prior shrinks
    // the mean by (n / v) / (n / v + 1) = 1 / 2 to exactly 1.
    let hand = 1.0;
    let request = PosteriorRequest::IndependentNormal { scale: 1.0 };
    if let Some(mean) =
        published(LEARNED, posterior_point::learned_continuous(&[1.0, 3.0], request, &ctx()))
    {
        near(mean, hand, 1e-12);
    }
    if let Some(means) =
        published(DOSE, posterior_point::smoothed_dose(&[vec![1.0, 3.0]], request, &ctx()))
    {
        assert_eq!(means.len(), 1);
        near(means[0], hand, 1e-12);
    }
}

// ---------------------------------------------------------------------------
// Shared-scenario covariance
// ---------------------------------------------------------------------------

type Row = (i64, i64, i64);

/// `(z, x, y)` of six units.
const COVARIANCE_ROWS: [Row; 6] =
    [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1), (1, 1, 0)];

fn score_a(r: Row) -> f64 {
    match (r.1, r.2) {
        (1, 1) => 1.0,
        (0, 1) => -1.0,
        _ => 0.0,
    }
}

fn score_b(r: Row) -> f64 {
    match (r.1, r.2) {
        (1, 1) => 1.0,
        (1, 0) => -1.0,
        _ => 0.0,
    }
}

/// Closed form `Cov(a, b)` of the empirical-proportion functionals under multinomial
/// whole-row resampling.
fn closed_form(sa: fn(Row) -> f64, sb: fn(Row) -> f64) -> f64 {
    let n = COVARIANCE_ROWS.len() as f64;
    let a: Vec<f64> = COVARIANCE_ROWS.iter().copied().map(sa).collect();
    let b: Vec<f64> = COVARIANCE_ROWS.iter().copied().map(sb).collect();
    let mean = |values: &[f64]| values.iter().sum::<f64>() / n;
    let ab: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
    (mean(&ab) - mean(&a) * mean(&b)) / n
}

fn term(coefficient: f64, pattern: &[(&str, i64)]) -> ScoreTermWire {
    ScoreTermWire {
        coefficient,
        pattern: pattern.iter().map(|&(column, code)| (column.to_owned(), code)).collect(),
    }
}

fn linear_scenario(id: &str, snapshot: &str, terms: Vec<ScoreTermWire>) -> CovarianceScenarioWire {
    CovarianceScenarioWire {
        id: id.to_owned(),
        snapshot: snapshot.to_owned(),
        dependence: "shared_rows".into(),
        unit_ids: None,
        functional: FunctionalWire::LinearScore { terms },
    }
}

/// Two linear scores over the six shared rows of `COVARIANCE_ROWS`, exactly enumerated.
fn shared_row_spec() -> CovarianceSpec {
    CovarianceSpec {
        table: RowTableWire {
            columns: vec!["z".into(), "x".into(), "y".into()],
            unit_ids: (0..COVARIANCE_ROWS.len()).map(|i| format!("u{i}")).collect(),
            rows: COVARIANCE_ROWS.iter().map(|&(z, x, y)| vec![z, x, y]).collect(),
        },
        scenarios: vec![
            linear_scenario(
                "a",
                "snapshot:rows-v1",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 0), ("y", 1)])],
            ),
            linear_scenario(
                "b",
                "snapshot:rows-v1",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 1), ("y", 0)])],
            ),
        ],
        method: CovarianceMethodWire::ExactEnumeration {
            max_compositions: 10_000,
            max_failure_mass: 0.0,
        },
    }
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_shared_row_covariance_is_the_closed_form() {
    antecedent::evidence_unit!("capability", "structural.shared_scenario_covariance");
    const UNIT: &str = "structural.shared_scenario_covariance";
    let spec = CovarianceSpec {
        table: RowTableWire {
            columns: vec!["z".into(), "x".into(), "y".into()],
            unit_ids: (0..COVARIANCE_ROWS.len()).map(|i| format!("u{i}")).collect(),
            rows: COVARIANCE_ROWS.iter().map(|&(z, x, y)| vec![z, x, y]).collect(),
        },
        scenarios: vec![
            linear_scenario(
                "a",
                "snapshot:rows-v1",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 0), ("y", 1)])],
            ),
            linear_scenario(
                "b",
                "snapshot:rows-v1",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 1), ("y", 0)])],
            ),
        ],
        method: CovarianceMethodWire::ExactEnumeration {
            max_compositions: 10_000,
            max_failure_mass: 0.0,
        },
    };
    let compiled = Study::compile_scenario_covariance(spec, &ctx()).unwrap();
    assert_unit(&compiled.plan_view(), UNIT);
    let Some(out) = published(UNIT, compiled.covariance(&ctx())) else {
        return;
    };
    assert_eq!(out.replicates_total, 462, "C(11, 6) count vectors of six rows");
    assert_eq!(out.failed_replicates, 0);
    let ids: Vec<&str> = out.scenario_ids.iter().map(|s| &**s).collect();
    assert_eq!(ids, ["a", "b"]);
    let scores: [fn(Row) -> f64; 2] = [score_a, score_b];
    for (i, si) in scores.iter().enumerate() {
        for (j, sj) in scores.iter().enumerate() {
            near(out.entry(i, j), closed_form(*si, *sj), 1e-12);
        }
    }
    near(out.entry(0, 0), 17.0 / 216.0, 1e-12);
    near(out.entry(1, 1), 17.0 / 216.0, 1e-12);
    near(out.entry(0, 1), 11.0 / 216.0, 1e-12);
    near(out.means[0], 1.0 / 6.0, 1e-12);
    near(out.means[1], 1.0 / 6.0, 1e-12);
}
#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The declared-scenario route (`StudyBuilder::scenario_shared_covariance`) on the same six
/// shared rows: every entry is the multinomial covariance of the two scores, written out as
/// `17/216` on the diagonal and `11/216` off it, and both means are `1/6`.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_declared_scenario_covariance_is_the_multinomial_closed_form() {
    antecedent::evidence_unit!("capability", "structural.declared_scenario_covariance");
    const UNIT: &str = "structural.declared_scenario_covariance";
    let Some(out) =
        published(UNIT, StudyBuilder::scenario_shared_covariance(&shared_row_spec(), &ctx()))
    else {
        return;
    };
    assert_eq!(out.replicates_total, 462, "C(11, 6) count vectors of six rows");
    assert_eq!(out.failed_replicates, 0);
    let scores: [fn(Row) -> f64; 2] = [score_a, score_b];
    for (i, si) in scores.iter().enumerate() {
        for (j, sj) in scores.iter().enumerate() {
            near(out.entry(i, j), closed_form(*si, *sj), 1e-12);
        }
    }
    near(out.entry(0, 0), 17.0 / 216.0, 1e-12);
    near(out.entry(1, 1), 17.0 / 216.0, 1e-12);
    near(out.entry(0, 1), 11.0 / 216.0, 1e-12);
    near(out.entry(1, 0), 11.0 / 216.0, 1e-12);
    near(out.means[0], 1.0 / 6.0, 1e-12);
    near(out.means[1], 1.0 / 6.0, 1e-12);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_covariance_posterior_is_the_hand_value_of_the_two_row_enumeration() {
    const UNIT: &str = "structural.shared_scenario_covariance_bayesian";
    antecedent::evidence_unit!("capability", UNIT);
    // Two rows; `a` is the share of draws equal to row 0 and `b` the share equal to row 1.
    // The count vectors (2,0), (1,1), (0,2) have probabilities 1/4, 1/2, 1/4: covariance
    // [[1/8, -1/8], [-1/8, 1/8]] and entry sampling variance 1/128.
    let spec = CovarianceSpec {
        table: RowTableWire {
            columns: vec!["r".into()],
            unit_ids: vec!["u0".into(), "u1".into()],
            rows: vec![vec![0], vec![1]],
        },
        scenarios: vec![
            linear_scenario("a", "snapshot:two-rows", vec![term(1.0, &[("r", 0)])]),
            linear_scenario("b", "snapshot:two-rows", vec![term(1.0, &[("r", 1)])]),
        ],
        method: CovarianceMethodWire::ExactEnumeration {
            max_compositions: 100,
            max_failure_mass: 0.0,
        },
    };
    let compiled = Study::compile_scenario_covariance(spec, &ctx()).unwrap();
    let Some(out) = published("structural.shared_scenario_covariance", compiled.covariance(&ctx()))
    else {
        return;
    };
    let want = [0.125, -0.125, -0.125, 0.125];
    let variance = 1.0 / 128.0;
    assert_eq!(out.covariance.len(), 4);
    for (got, want) in out.covariance.iter().zip(&want) {
        near(*got, *want, 1e-12);
    }
    for got in &out.entry_sampling_variance {
        near(*got, variance, 1e-12);
    }
    for scale in [0.1, 0.5] {
        let precision = 1.0 / variance;
        let weight = precision / (precision + 1.0 / (scale * scale));
        let Some(posterior) = published(
            UNIT,
            posterior_point::covariance_entries(
                &out.covariance,
                &out.entry_sampling_variance,
                PosteriorRequest::IndependentNormal { scale },
                &ctx(),
            ),
        ) else {
            return;
        };
        for (got, entry) in posterior.iter().zip(&want) {
            near(*got, weight * entry, 1e-12);
        }
        assert!(posterior[0] < 0.125 - 1e-3, "the prior must shrink the entries");
    }
}

// ---------------------------------------------------------------------------
// Joint source-target transport
// ---------------------------------------------------------------------------

const FEATURE: u32 = 7;

struct Raw {
    x: Vec<f64>,
    a: Vec<bool>,
    y: Vec<f64>,
    noise: f64,
}

/// `E[Y | a, x] = intercept + 0.5 x + a (effect + slope x)` with a bounded deterministic
/// perturbation (the joint Gaussian fixture).
fn linear_raw(n: usize, offset: usize, intercept: f64, effect: f64, slope: f64, noise: f64) -> Raw {
    let mut r = Raw { x: vec![], a: vec![], y: vec![], noise };
    for i in 0..n {
        let k = (i + offset) as f64;
        let x = 1.5 * (0.37 * k).sin() + 0.2;
        let a = i % 2 == 0;
        let treat = if a { 1.0 } else { 0.0 };
        r.y.push(intercept + 0.5 * x + treat * (effect + slope * x) + 0.3 * (1.3 * k).cos());
        r.x.push(x);
        r.a.push(a);
    }
    r
}

/// Quadratic truth `b0 + 0.5 x + 0.4 x^2 + a (2 + 1.5 x + 1.2 x^2)` with a bounded
/// deterministic perturbation of size 0.3 (the learned fixture).
fn wiggly_raw(n: usize, offset: usize, b0: f64, noise: f64) -> Raw {
    let mut r = Raw { x: vec![], a: vec![], y: vec![], noise };
    for i in 0..n {
        let k = (i + offset) as f64;
        let x = 1.5 * (0.37 * k).sin() + 0.2;
        let a = i % 2 == 0;
        let t = if a { 1.0 } else { 0.0 };
        r.y.push(
            b0 + 0.5 * x + 0.4 * x * x + t * (2.0 + 1.5 * x + 1.2 * x * x) + 0.3 * (1.3 * k).cos(),
        );
        r.x.push(x);
        r.a.push(a);
    }
    r
}

fn to_source(id: &str, r: &Raw) -> SourceData {
    SourceData {
        id: id.into(),
        identity: DataIdentity {
            snapshot_digest: format!("snap-{id}"),
            datum_ids: (0..r.y.len()).map(|i| format!("{id}-{i}")).collect(),
        },
        treatment: r.a.clone(),
        outcome: r.y.clone(),
        covariates: vec![r.x.clone()],
        noise_variance: r.noise,
    }
}

fn target_x(rows: i32) -> Vec<f64> {
    (0..rows).map(|j| 0.4 * (0.21 * f64::from(j)).cos() + 0.3).collect()
}

fn joint_target(rows: i32) -> TargetData {
    TargetData {
        identity: DataIdentity {
            snapshot_digest: "target-snapshot".into(),
            datum_ids: (0..rows).map(|j| format!("t-{j}")).collect(),
        },
        rows: rows as usize,
        covariates: vec![target_x(rows)],
    }
}

fn identified_standardization() -> TransportIdentification {
    let factor = || PopulationFactor {
        population: Arc::from("source"),
        regime: None,
        variables: Arc::from([]),
        conditioned_on: Arc::from([]),
        interventions: Arc::from([]),
    };
    TransportIdentification::Transportable {
        formula: TransportFormula::Standardize {
            over: Arc::from([v(FEATURE)]),
            source_response: factor(),
            target_law: factor(),
        },
        certificate: TransportCertificate {
            rule: Arc::from("standardization"),
            selection_targets: Arc::from([]),
            premises: Arc::from([]),
        },
    }
}

fn invert(mut a: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut inv: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for col in 0..n {
        let mut pivot = col;
        for r in col..n {
            if a[r][col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let d = a[col][col];
        for j in 0..n {
            a[col][j] /= d;
            inv[col][j] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = a[r][col];
                for j in 0..n {
                    a[r][j] -= f * a[col][j];
                    inv[r][j] -= f * inv[col][j];
                }
            }
        }
    }
    inv
}

/// Polynomial basis `x, x^2, .., x^degree`, written out by hand.
fn phi(x: f64, degree: usize) -> Vec<f64> {
    (1..=degree).map(|k| (0..k).fold(1.0, |acc, _| acc * x)).collect()
}

fn iso(dim: usize, var: f64) -> Vec<Vec<f64>> {
    (0..dim).map(|i| (0..dim).map(|j| if i == j { var } else { 0.0 }).collect()).collect()
}

struct Oracle {
    mean: Vec<f64>,
    cov: Vec<Vec<f64>>,
    dim: usize,
}

struct Spec<'a> {
    degree: usize,
    vc: bool,
    shared: bool,
    theta_mean: f64,
    theta_var: f64,
    raws: &'a [&'a Raw],
}

/// The closed-form posterior: invariant coefficients `(a, a phi(x), phi(x))` (or `(a, a phi)`
/// with covariate-varying blocks), a varying intercept (and slopes) per source or shared, an
/// isotropic Gaussian prior on each block (varying variance 4) and known noise variances.
fn oracle(spec: &Spec<'_>) -> Oracle {
    let m = spec.degree;
    let (q, r) = if spec.vc { (1 + m, 1 + m) } else { (1 + 2 * m, 1) };
    let blocks = if spec.shared { 1 } else { spec.raws.len() };
    let dim = q + blocks * r;
    let mut precision = vec![vec![0.0; dim]; dim];
    let mut rhs = vec![0.0; dim];
    let theta_precision = invert(iso(q, spec.theta_var));
    for i in 0..q {
        for j in 0..q {
            precision[i][j] = theta_precision[i][j];
            rhs[i] += theta_precision[i][j] * spec.theta_mean;
        }
    }
    for i in q..dim {
        precision[i][i] = 1.0 / 4.0;
    }
    for (s, rw) in spec.raws.iter().enumerate() {
        let off = q + if spec.shared { 0 } else { s } * r;
        for i in 0..rw.y.len() {
            let a = if rw.a[i] { 1.0 } else { 0.0 };
            let p = phi(rw.x[i], m);
            let mut z = vec![0.0; dim];
            z[0] = a;
            for k in 0..m {
                z[1 + k] = a * p[k];
                if !spec.vc {
                    z[1 + m + k] = p[k];
                }
            }
            z[off] = 1.0;
            if spec.vc {
                for k in 0..m {
                    z[off + 1 + k] = p[k];
                }
            }
            for j in 0..dim {
                rhs[j] += z[j] * rw.y[i] / rw.noise;
                for k in 0..dim {
                    precision[j][k] += z[j] * z[k] / rw.noise;
                }
            }
        }
    }
    let cov = invert(precision);
    let mean = (0..dim).map(|i| (0..dim).map(|j| cov[i][j] * rhs[j]).sum()).collect();
    Oracle { mean, cov, dim }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn quad(cov: &[Vec<f64>], a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..a.len() {
        for j in 0..b.len() {
            s += a[i] * cov[i][j] * b[j];
        }
    }
    s
}

/// The effect contrast `(1, mean phi)` over the rows `xs`, padded to the parameter dimension.
fn effect_vec(dim: usize, degree: usize, xs: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; dim];
    c[0] = 1.0;
    for x in xs {
        for (k, value) in phi(*x, degree).iter().enumerate() {
            c[1 + k] += value / xs.len() as f64;
        }
    }
    c
}

/// The published posterior moments.
struct Moments<'a> {
    posterior_mean: &'a [f64],
    posterior_covariance: &'a [f64],
    effect_means: &'a [f64],
    effect_covariance: &'a [f64],
    target_effect_mean: f64,
    target_effect_variance: f64,
}

/// Every published moment against the closed form: parameters, each source's effect, then
/// the target's.
fn assert_moments(fit: &Moments<'_>, o: &Oracle, degree: usize, raws: &[&Raw], target: &[f64]) {
    let d = o.dim;
    assert_eq!(fit.posterior_mean.len(), d);
    for i in 0..d {
        near(fit.posterior_mean[i], o.mean[i], 1e-9);
        for j in 0..d {
            near(fit.posterior_covariance[i * d + j], o.cov[i][j], 1e-9);
        }
    }
    let mut vectors: Vec<Vec<f64>> = raws.iter().map(|r| effect_vec(d, degree, &r.x)).collect();
    vectors.push(effect_vec(d, degree, target));
    let e = vectors.len();
    for i in 0..e {
        near(fit.effect_means[i], dot(&vectors[i], &o.mean), 1e-9);
        for j in 0..e {
            near(fit.effect_covariance[i * e + j], quad(&o.cov, &vectors[i], &vectors[j]), 1e-9);
        }
    }
    let t = &vectors[e - 1];
    near(fit.target_effect_mean, dot(t, &o.mean), 1e-9);
    near(fit.target_effect_variance, quad(&o.cov, t, t), 1e-9);
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// The compiled Gaussian route measures a four-row target (its declared input bound); the
/// kernel check's target has forty rows. The closed form reads the target only through its
/// covariate mean, so the same oracle applies.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_joint_posterior_moves_toward_a_tighter_prior_by_the_analytic_amount() {
    antecedent::evidence_unit!("capability", "structural.joint_bayesian_transport");
    const UNIT: &str = "structural.joint_bayesian_transport";
    let r1 = linear_raw(30, 0, 1.0, 2.0, 1.5, 0.25);
    let sources = vec![to_source("s1", &r1)];
    let raws = [&r1];
    let prior_mean = 5.0;
    let xs = target_x(4);
    let c = effect_vec(3, 1, &xs);
    // Every invariant coordinate has prior mean `prior_mean`.
    let prior_effect = c[0] * prior_mean + c[1] * prior_mean;
    let mut effects = Vec::new();
    for theta_var in [100.0, 1.0, 0.01] {
        let model = JointTransportModel {
            graph: TransportGraphClass::FixedDag,
            features: vec![FEATURE],
            varying: VaryingBlock::Intercept,
            sharing: SourceSharing::IndependentVaryingBlocks,
            dependence: SourceDependence::IndependentSamples,
            priors: JointPriors {
                invariant: GaussianPrior::isotropic(
                    3,
                    prior_mean,
                    theta_var,
                    PriorProvenance::Declared,
                ),
                varying: GaussianPrior::isotropic(1, 0.0, 4.0, PriorProvenance::Declared),
            },
            max_unsupported_mass: 0.0,
            conflict_z_threshold: 3.0,
        };
        let compiled = Study::compile_joint_bayesian_transport(
            identified_standardization(),
            model,
            sources.clone(),
            joint_target(4),
            JointTransportOptions { draws: 4096, seed: 20_230_903 },
            &ctx(),
        )
        .unwrap();
        assert_unit(&compiled.plan_view(), UNIT);
        let Some((_, fit, _)) = published(UNIT, compiled.measure(0.95, &ctx())) else {
            return;
        };
        let o = oracle(&Spec {
            degree: 1,
            vc: false,
            shared: false,
            theta_mean: prior_mean,
            theta_var,
            raws: &raws,
        });
        assert_moments(
            &Moments {
                posterior_mean: &fit.posterior_mean,
                posterior_covariance: &fit.posterior_covariance,
                effect_means: &fit.effect_means,
                effect_covariance: &fit.effect_covariance,
                target_effect_mean: fit.target_effect_mean,
                target_effect_variance: fit.target_effect_variance,
            },
            &o,
            1,
            &raws,
            &xs,
        );
        effects.push(fit.target_effect_mean);
    }
    // A tighter prior pulls the target effect strictly closer to the prior's effect mean.
    let gaps: Vec<f64> = effects.iter().map(|e| (e - prior_effect).abs()).collect();
    assert!(gaps[0] > gaps[1] && gaps[1] > gaps[2], "gaps {gaps:?}");
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
/// With a degree-one basis the learned provider is the joint Gaussian model; its published
/// moments are checked against the hand-written closed form (the kernel check's independent
/// anchor), for every varying-block and sharing configuration.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_learned_linear_basis_publishes_the_closed_form_joint_moments() {
    antecedent::evidence_unit!("capability", "structural.learned_joint_transport");
    const UNIT: &str = "structural.learned_joint_transport";
    let r1 = wiggly_raw(50, 0, 1.0, 0.09);
    let r2 = wiggly_raw(45, 200, -0.5, 0.16);
    let sources = vec![to_source("s1", &r1), to_source("s2", &r2)];
    let raws = [&r1, &r2];
    let xs = target_x(40);
    for varying in [VaryingBlock::Intercept, VaryingBlock::InterceptAndCovariates] {
        for sharing in [SourceSharing::IndependentVaryingBlocks, SourceSharing::SharedVaryingBlock]
        {
            let vc = varying == VaryingBlock::InterceptAndCovariates;
            let (q, r) = if vc { (2, 2) } else { (3, 1) };
            let model = LearnedJointModel {
                graph: TransportGraphClass::FixedDag,
                features: vec![FEATURE],
                basis_degree: 1,
                varying,
                sharing,
                dependence: SourceDependence::IndependentSamples,
                priors: JointPriors {
                    invariant: GaussianPrior::isotropic(q, 0.0, 4.0, PriorProvenance::Declared),
                    varying: GaussianPrior::isotropic(r, 0.0, 4.0, PriorProvenance::Declared),
                },
                max_unsupported_mass: 0.0,
                conflict_z_threshold: 3.0,
            };
            let compiled = Study::compile_learned_joint_transport(
                identified_standardization(),
                model,
                sources.clone(),
                joint_target(40),
                JointTransportOptions { draws: 100, seed: 5 },
                &ctx(),
            )
            .unwrap();
            assert_unit(&compiled.plan_view(), UNIT);
            let Some((_, fit)) = published(UNIT, compiled.fit(&ctx())) else {
                return;
            };
            let shared = sharing == SourceSharing::SharedVaryingBlock;
            let o = oracle(&Spec {
                degree: 1,
                vc,
                shared,
                theta_mean: 0.0,
                theta_var: 4.0,
                raws: &raws,
            });
            assert_moments(
                &Moments {
                    posterior_mean: &fit.posterior_mean,
                    posterior_covariance: &fit.posterior_covariance,
                    effect_means: &fit.effect_means,
                    effect_covariance: &fit.effect_covariance,
                    target_effect_mean: fit.target_effect_mean,
                    target_effect_variance: fit.target_effect_variance,
                },
                &o,
                1,
                &raws,
                &xs,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Learned continuous trial
// ---------------------------------------------------------------------------

fn json_floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn json_bools(value: &serde_json::Value) -> Vec<bool> {
    value.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect()
}

#[track_caller]
fn close_relative(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-6 * want.abs().max(1e-6), "{what}: got {got} want {want}");
}

/// A selection diagram whose certificate standardizes over exactly `features`: treatment 0,
/// each feature a selected parent of the outcome, the outcome last.
fn standardizing_diagram(
    features: &[u32],
) -> (antecedent_graph::SelectionDiagram, TransportQuery, Vec<String>) {
    let outcome = features.iter().copied().max().unwrap_or(0) + 1;
    let mut graph = Admg::with_variables(outcome + 1);
    for parent in std::iter::once(0).chain(features.iter().copied()) {
        graph
            .insert_directed(DenseNodeId::from_raw(parent), DenseNodeId::from_raw(outcome))
            .unwrap();
    }
    let diagram = antecedent_graph::SelectionDiagram::try_new(
        graph,
        features.iter().copied().map(v).collect::<Vec<_>>(),
    )
    .unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(outcome),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0., 1.]))),
        }),
        "trial",
        "target",
        [v(0)],
    );
    let names = (0..=outcome).map(|i| format!("v{i}")).collect();
    (diagram, query, names)
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_point_scores_and_nuisances_match_the_recorded_reference() {
    antecedent::evidence_unit!("capability", "design_based.learned_continuous_trial_point");
    const UNIT: &str = "design_based.learned_continuous_trial_point";
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/learned_trial_reference.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let want = &case["expected"];
        let features: Vec<u32> = case["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| u32::try_from(f.as_u64().unwrap()).unwrap())
            .collect();
        let input = TrialAipwInput {
            features: features.clone(),
            covariates: case["covariates"].as_array().unwrap().iter().map(json_floats).collect(),
            outcome: json_floats(&case["outcome"]),
            treatment: json_bools(&case["treatment"]),
            source: json_bools(&case["source"]),
            randomization: json_floats(&case["randomization"]),
            sampling: if case["sampling"] == "nested_cohort" {
                TrialSampling::NestedCohort
            } else {
                TrialSampling::IndependentSamples
            },
        };
        let options = LearnedContinuousOptions {
            outcome: LearnerSpec::Ridge(RidgeSpec {
                lambda: case["ridge_lambda"].as_f64().unwrap(),
            }),
            membership: LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 }),
            folds: case["n_folds"].as_u64().unwrap() as usize,
            bootstrap: 0,
            coverage_level: case["coverage_level"].as_f64().unwrap(),
            ..LearnedContinuousOptions::default()
        };
        let (diagram, query, names) = standardizing_diagram(&features);
        let seeded = ExecutionContext::for_tests(31);
        let prepared = StudyBuilder::learned_continuous_transport(
            diagram, query, input, options, names, &seeded,
        )
        .unwrap();
        let Some(result) = published(UNIT, prepared.estimate(&seeded)) else {
            return;
        };
        assert_eq!(result.publication_unit(), Some(UNIT));
        let got = result.estimate();
        close_relative(
            got.estimate,
            want["estimate"].as_f64().unwrap(),
            &format!("{name} estimate"),
        );
        for (label, values, expected) in [
            ("scores", &got.scores, json_floats(&want["scores"])),
            ("membership", &got.membership, json_floats(&want["membership"])),
            ("mu0", &got.mu0, json_floats(&want["mu0"])),
            ("mu1", &got.mu1, json_floats(&want["mu1"])),
        ] {
            assert_eq!(values.len(), expected.len(), "{name} {label}");
            for (row, (a, b)) in values.iter().zip(&expected).enumerate() {
                close_relative(*a, *b, &format!("{name} {label} {row}"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Covariate-shift cohort transport
// ---------------------------------------------------------------------------

/// The exported analysis result of a DR-learner fit of `tau(z) = 2 + 0.5 z` on the fitted
/// box `z in [-1, 1]` (160 noiseless rows), carrying the source table.
fn dr_learner_fit() -> Vec<u8> {
    use antecedent::RefuteSuite;
    use antecedent_core::AverageEffectQuery;
    use antecedent_data::TabularData;
    use antecedent_estimate::DrLearner;
    use antecedent_graph::Dag;
    use antecedent_learn::LinearSpec;
    let (mut t, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..40 {
        for treatment in [0.0, 1.0] {
            for confounder in [-1.0, 1.0] {
                t.push(treatment);
                z.push(confounder);
                y.push(1.0 + confounder + treatment * (2.0 + 0.5 * confounder));
            }
        }
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let fit_ctx = ExecutionContext::for_tests(97);
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(v(0), v(1)))
        .estimator(
            DrLearner::new()
                .with_outcome(antecedent_learn::LearnerSpec::Linear(LinearSpec::default()))
                .with_folds(4),
        )
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(&fit_ctx).unwrap();
    let result = prepared.estimate(&data, &fit_ctx).unwrap();
    prepared.encode_contracted_result_with_source(&result, &data, "dr-fit", &fit_ctx).unwrap()
}

/// The kernel check assesses overlap directly; the published route issues the transported
/// mean only for a cohort inside the fitted box and reports the same overlap record (rows
/// outside, mass outside, per-feature target range) in its receipt, and refuses a partially
/// covered cohort naming the rows outside.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_published_transport_reports_overlap_mass_and_ranges_by_hand() {
    use antecedent::analysis::cohort_decision::{CohortBinding, CohortColumn};
    use antecedent::analysis::transported_cohort::{
        SelectionShiftDeclaration, transport_cohort_effect_from_result,
    };
    const UNIT: &str = "design_based.cohort_transport_from_result";
    antecedent::evidence_unit!("capability", UNIT);
    let bytes = dr_learner_fit();
    let cohort = |z: &[f64], w: &[f64]| {
        CohortBinding::new(
            "clinic-b-2026-q1",
            "clinic_b",
            (0..z.len()).map(|i| format!("patient-{i}")).collect(),
            vec!["z".into()],
            vec![CohortColumn::Numeric(z.to_vec())],
            w.to_vec(),
        )
        .unwrap()
    };
    let declaration = SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z"]);
    let Some(transported) = published(
        UNIT,
        transport_cohort_effect_from_result(
            &bytes,
            None,
            "clinic_a",
            &cohort(&[-1.0, 0.5, 1.0], &[0.2, 0.3, 0.5]),
            Some(&declaration),
            &ctx(),
        ),
    ) else {
        return;
    };
    // Row contrasts (1.5, 2.25, 2.5); weighted mean 0.2 * 1.5 + 0.3 * 2.25 + 0.5 * 2.5.
    near(transported.mean_contrast(), 2.225, 1e-8);
    for (got, want) in transported.row_contrasts().iter().zip([1.5, 2.25, 2.5]) {
        near(*got, want, 1e-8);
    }
    let overlap = transported.receipt().overlap;
    assert_eq!(overlap.rows_checked, 3);
    assert_eq!(overlap.rows_outside, 0);
    assert_eq!(overlap.mass_outside.to_bits(), 0.0_f64.to_bits());
    assert_eq!(overlap.first_row, None);
    assert_eq!(overlap.source_rows, 160);
    assert!(!overlap.any_disjoint());
    let feature = &overlap.features[0];
    assert_eq!((feature.target_lo, feature.target_hi), (-1.0, 1.0));
    near(feature.source_lo, -1.0, 1e-12);
    near(feature.source_hi, 1.0, 1e-12);
    assert_eq!(feature.rows_outside, 0);

    // z = (0.5, 1.5): the second row lies outside the fitted box, so the transport is refused
    // with that one row named.
    let refusal = transport_cohort_effect_from_result(
        &bytes,
        None,
        "clinic_a",
        &cohort(&[0.5, 1.5], &[0.5, 0.5]),
        Some(&declaration),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(refusal.detail, antecedent_core::reason_details::transported_effect::OUT_OF_SUPPORT);
    assert!(refusal.subject.ends_with("feature=z rows_outside=1"), "{}", refusal.subject);
}

/// `structural.transported_cohort_effect`: the compiled `TransportedCohortEffect` program
/// (`antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort::compile`) on the DR-learner fit of the planted contrast
/// `tau(z) = 2 + 0.5 z` publishes the hand standardization over a target cohort with a
/// covariate law of its own. The cohort `z = (-1, 0, 0.5, 1)` carries the raw weights
/// `(1, 2, 1, 4)`, normalized by hand to `(1/8, 1/4, 1/8, 1/2)`; each row's contrast is the
/// planted `2 + 0.5 z = (1.5, 2, 2.25, 2.5)` and the transported mean is the weighted sum
/// `1.5/8 + 2/4 + 2.25/8 + 2.5/2 = 2.21875`, which equals `2 + 0.5 E_target[z]` with
/// `E_target[z] = 0.4375` (the source's `E[z] = 0` would give `2`). The fit is a least-squares
/// solve on noiseless rows, so the tolerance is `1e-8`, as in the kernel check.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_compiled_cohort_transport_is_the_hand_standardization_of_the_planted_contrast() {
    use antecedent::analysis::cohort_decision::{CohortBinding, CohortColumn};
    use antecedent::analysis::compiled_transported_cohort::TransportedCohortRequest;
    use antecedent::analysis::transported_cohort::SelectionShiftDeclaration;
    const UNIT: &str = "structural.transported_cohort_effect";
    let z = [-1.0, 0.0, 0.5, 1.0];
    let raw = [1.0, 2.0, 1.0, 4.0];
    let total: f64 = raw.iter().sum();
    let weights: Vec<f64> = raw.iter().map(|w| w / total).collect();
    assert_eq!(weights, vec![0.125, 0.25, 0.125, 0.5]);
    let cohort = CohortBinding::new(
        "clinic-b-standardized",
        "clinic_b",
        (0..z.len()).map(|i| format!("patient-{i}")).collect(),
        vec!["z".into()],
        vec![CohortColumn::Numeric(z.to_vec())],
        weights.clone(),
    )
    .unwrap();
    let declaration = SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z"]);
    let compiled =
        antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort::compile(
            TransportedCohortRequest::new(dr_learner_fit(), "clinic_a", cohort, Some(declaration)),
        )
        .unwrap();
    assert_unit(&compiled.plan_view(), UNIT);
    let Some(transported) = published(UNIT, compiled.execute(&ctx())) else {
        return;
    };
    antecedent::evidence_unit!("capability", UNIT);
    let planted: Vec<f64> = z.iter().map(|z| 2.0 + 0.5 * z).collect();
    assert_eq!(transported.row_contrasts().len(), z.len());
    for (got, want) in transported.row_contrasts().iter().zip(&planted) {
        near(*got, *want, 1e-8);
    }
    let by_hand: f64 = planted.iter().zip(&weights).map(|(c, w)| c * w).sum();
    near(by_hand, 2.21875, 1e-15);
    let target_mean_z: f64 = z.iter().zip(&weights).map(|(z, w)| z * w).sum();
    near(by_hand, 2.0 + 0.5 * target_mean_z, 1e-15);
    near(transported.mean_contrast(), by_hand, 1e-8);
}

// ---------------------------------------------------------------------------
// Measurement-model transport
// ---------------------------------------------------------------------------

/// `structural.measurement_model_transport`: a misclassification model established in
/// `clinic_a` (sensitivity `0.85`, specificity `0.95`), carried to `clinic_b` under a declared
/// invariance of both rates by the compiled `MeasurementModelTransport` program
/// (`antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile`), corrects `300` positives in `1000` to the true
/// prevalence the inverse misclassification matrix gives by hand. The observed law is
/// `(q, 1 - q) = M (pi, 1 - pi)` with `M = [[se, 1 - sp], [1 - se, sp]]`; inverting `M`
/// (determinant `se + sp - 1 = 0.8`) gives `pi = (sp q - (1 - sp)(1 - q)) / 0.8 =
/// (0.285 - 0.035) / 0.8 = 0.3125`. The arithmetic is a few roundings of dyadic-adjacent
/// decimals, so the tolerance is `1e-12`.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_compiled_measurement_transport_is_the_hand_inverse_of_the_misclassification_matrix() {
    use antecedent::analysis::compiled_measurement_transport::MeasurementTransportRequest;
    use antecedent::analysis::transported_measurement::{
        ErrorParameter, InvarianceDeclaration, PopulationErrorStructure,
    };
    use antecedent::{MeasurementAnalysisBinding, MeasurementInput};
    const UNIT: &str = "structural.measurement_model_transport";
    let (se, sp) = (0.85, 0.95);
    let screen = MeasurementModel {
        model_id: "screen-clinic_a".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "schema:flag".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "construct:disease".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: "clinic_a".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: se,
                specificity: sp,
                sensitivity_variance: 1e-4,
                specificity_variance: 1e-4,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: "val-clinic_a".into(),
            units: 500,
        },
    };
    let premise = PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
        "clinic_a",
        "clinic_b",
        "analyst",
        &[ErrorParameter::Sensitivity, ErrorParameter::Specificity],
    ));
    let binding = MeasurementAnalysisBinding {
        construct_id: "construct:disease".into(),
        population_id: "clinic_b".into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        representation_mapping: None,
        assumed_structure: ErrorStructure::NonDifferential,
    };
    let compiled = antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile(
        MeasurementTransportRequest::new(
            vec![screen],
            Some(premise),
            binding,
            MeasurementInput::BinaryPrevalence { events: 300, total: 1000 },
        ),
        &ctx(),
    )
    .unwrap();
    assert_unit(&compiled.plan_view(), UNIT);
    let Some(estimate) = published(UNIT, compiled.execute(&ctx())) else {
        return;
    };
    antecedent::evidence_unit!("capability", UNIT);
    // The misclassification matrix and its inverse, written out.
    let q = 300.0 / 1000.0;
    let m = [[se, 1.0 - sp], [1.0 - se, sp]];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    near(det, se + sp - 1.0, 1e-15);
    let inverse = [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]];
    let pi = inverse[0][0] * q + inverse[0][1] * (1.0 - q);
    let one_minus_pi = inverse[1][0] * q + inverse[1][1] * (1.0 - q);
    near(pi, 0.3125, 1e-12);
    near(pi + one_minus_pi, 1.0, 1e-12);
    near(estimate.point(), pi, 1e-12);
}

// ---------------------------------------------------------------------------
// Envelope over a discovered class
// ---------------------------------------------------------------------------

mod discovered_envelope {
    use std::sync::Arc;

    use antecedent::Study;
    use antecedent::analysis::compiled_discovered_transport::{
        DiscoveredClassStage, DiscoveredClassTransportRequest,
    };
    use antecedent::analysis::discovered_transport::{
        EnvelopeStatus, MemberVerdict, formula_kind, transport_discovered_structure_with_context,
    };
    use antecedent_core::{
        ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
        TransportQuery, VariableId,
    };
    use antecedent_data::TabularData;
    use antecedent_discovery::selective::{CiTestSpec, StaticAlgorithm, StaticDiscoveryContract};
    use antecedent_stats::{
        CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
        PreparedCiTest, StatsError,
    };

    use super::{published, v};

    const SEED: u64 = 4_417;

    /// d-separation of `x` and `y` given `z` by moralization of the ancestral set, on parent
    /// lists (independent of the library's graphs).
    fn d_separated(parents: &[Vec<usize>], x: usize, y: usize, z: &[usize]) -> bool {
        let n = parents.len();
        let mut ancestral = vec![false; n];
        let mut stack: Vec<usize> = vec![x, y];
        stack.extend_from_slice(z);
        for &s in &stack {
            ancestral[s] = true;
        }
        while let Some(node) = stack.pop() {
            for &p in &parents[node] {
                if !ancestral[p] {
                    ancestral[p] = true;
                    stack.push(p);
                }
            }
        }
        let mut adj = vec![vec![false; n]; n];
        for node in 0..n {
            if !ancestral[node] {
                continue;
            }
            for &p in &parents[node] {
                adj[node][p] = true;
                adj[p][node] = true;
                for &q in &parents[node] {
                    if p != q {
                        adj[p][q] = true;
                        adj[q][p] = true;
                    }
                }
            }
        }
        let mut seen = vec![false; n];
        let mut frontier = vec![x];
        seen[x] = true;
        while let Some(node) = frontier.pop() {
            if node == y {
                return false;
            }
            for u in 0..n {
                if adj[node][u] && ancestral[u] && !seen[u] && !z.contains(&u) {
                    seen[u] = true;
                    frontier.push(u);
                }
            }
        }
        true
    }

    /// The conditional-independence test that answers by d-separation in the planted DAG.
    struct DsepOracle {
        parents: Vec<Vec<usize>>,
    }

    impl ConditionalIndependenceTest for DsepOracle {
        fn test_batch(
            &self,
            prepared: &PreparedCiTest,
            request: &CiBatchRequest<'_>,
            _workspace: &mut CiWorkspace,
            _ctx: &ExecutionContext,
        ) -> Result<CiBatchResult, StatsError> {
            prepared.ensure_compatible(request)?;
            let results = request
                .queries
                .iter()
                .map(|q| {
                    let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
                    let separated = d_separated(&self.parents, q.x, q.y, z);
                    CiResult {
                        statistic: if separated { 0.0 } else { 1.0 },
                        p_value: if separated { 1.0 } else { 0.0 },
                        df: 0.0,
                        ci: None,
                    }
                })
                .collect();
            Ok(CiBatchResult { results })
        }
    }

    /// Three named columns; the oracle ignores the values, so the table fixes only the shape.
    fn table() -> TabularData {
        let columns: Vec<(String, Vec<f64>)> = (0..3_u32)
            .map(|j| {
                (
                    format!("v{j}"),
                    (0..60_u32).map(|i| f64::from((i * (j + 7)) % 13) * 0.25).collect(),
                )
            })
            .collect();
        TabularData::from_f64_columns(columns.iter().map(|(n, c)| (n.as_str(), c.as_slice())))
            .unwrap()
    }

    /// `E[v2 | do(v0)]` from an experiment on `v0`, trial to clinic.
    fn query() -> TransportQuery {
        TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: v(2),
                treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
            }),
            "trial",
            "clinic",
            [v(0)],
        )
    }

    /// The Markov equivalence class of the chain `v0 - v1 - v2` by brute force: every
    /// orientation of the two skeleton edges that creates no v-structure (`v0` and `v2` are
    /// not adjacent, so only `v0 -> v1 <- v2` is excluded). Each member is its ascending
    /// `(parent, child)` edge list.
    fn chain_class_by_hand() -> Vec<Vec<(u32, u32)>> {
        let mut class = Vec::new();
        for forward_01 in [true, false] {
            for forward_12 in [true, false] {
                let a = if forward_01 { (0, 1) } else { (1, 0) };
                let b = if forward_12 { (1, 2) } else { (2, 1) };
                if a == (0, 1) && b == (2, 1) {
                    continue;
                }
                let mut edges = vec![a, b];
                edges.sort_unstable();
                class.push(edges);
            }
        }
        class.sort();
        class
    }

    /// Whether the source experiment transports unchanged in `member`: `S _||_ v2` in the
    /// selection diagram (selection node `S -> v1`) with the arrows into `v0` removed
    /// (s-admissibility with the empty set).
    fn s_admissible(member: &[(u32, u32)]) -> bool {
        const S: usize = 3;
        let mut parents = vec![Vec::new(); 4];
        for &(p, c) in member {
            if c != 0 {
                parents[c as usize].push(p as usize);
            }
        }
        parents[1].push(S);
        d_separated(&parents, S, 2, &[])
    }

    /// `structural.discovered_transport_envelope`: the envelope
    /// `transport_discovered_structure_with_context` publishes over the class that the
    /// compiled static search (`antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile`, PC with a
    /// d-separation oracle of the planted chain `v0 -> v1 -> v2`) returns, for `E[v2 | do(v0)]`
    /// with a selection node on `v1`. Its members are exactly the brute-force Markov
    /// equivalence class of the chain (three orientations, no v-structure; the enumeration is
    /// complete and both skeleton edges stay unresolved); every member is a Markovian DAG, so
    /// the query is identified in each; and a member gets the direct (source-equals-target)
    /// formula exactly when the hand d-separation check `S _||_ v2` in the selection diagram
    /// with the arrows into `v0` cut holds (only `v0 <- v1 <- v2`), so the formulas disagree
    /// across the class.
    #[test]
    #[ignore = "verification: earn through assurance/verification/verification_records.py"]
    fn the_published_envelope_is_the_hand_class_with_s_admissibility_verdicts() {
        const UNIT: &str = "structural.discovered_transport_envelope";
        let ctx = ExecutionContext::for_tests(SEED);
        let mut contract = StaticDiscoveryContract::new(
            StaticAlgorithm::Pc,
            (0..3).map(VariableId::from_raw).collect(),
            CiTestSpec::declared(
                "dsep:chain3",
                Arc::new(DsepOracle { parents: vec![vec![], vec![0], vec![1]] }),
            ),
            SEED,
        );
        contract.fdr = None;
        let request = DiscoveredClassTransportRequest::new(
            contract,
            table(),
            vec![v(1)],
            query(),
            DiscoveredClassStage::Envelope,
        )
        .with_member_bound(64);
        let compiled = antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile(request, &ctx).unwrap();
        let Some(run) =
            published("design_based.discovered_class_transport", compiled.execute(&ctx))
        else {
            return;
        };
        let Some(report) = published(
            UNIT,
            transport_discovered_structure_with_context(&run.outcome, &[v(1)], &query(), 64, &ctx),
        ) else {
            return;
        };
        antecedent::evidence_unit!("capability", UNIT);
        let envelope = report.envelope();
        assert_eq!(report.selection_targets(), &[v(1)]);
        assert!(envelope.enumeration_complete());
        assert_eq!(envelope.unresolved().len(), 2, "both skeleton edges are unoriented");

        let mut published_members: Vec<Vec<(u32, u32)>> = envelope
            .members()
            .iter()
            .map(|m| {
                assert!(m.bidirected_edges.is_empty() && m.confounded_edges.is_empty());
                let mut edges: Vec<(u32, u32)> =
                    m.directed_edges.iter().map(|(p, c)| (p.raw(), c.raw())).collect();
                edges.sort_unstable();
                edges
            })
            .collect();
        published_members.sort();
        assert_eq!(published_members, chain_class_by_hand());

        assert_eq!(envelope.status(), EnvelopeStatus::IdentifiedInEveryMember);
        let mut direct_members = 0;
        for member in envelope.members() {
            let edges: Vec<(u32, u32)> =
                member.directed_edges.iter().map(|(p, c)| (p.raw(), c.raw())).collect();
            let MemberVerdict::Identified { formula, .. } = &member.verdict else {
                panic!("{edges:?}: a Markovian member is identified: {:?}", member.verdict);
            };
            let direct = formula_kind(formula) == "direct";
            assert_eq!(direct, s_admissible(&edges), "{edges:?}: {}", formula_kind(formula));
            direct_members += usize::from(direct);
        }
        assert_eq!(direct_members, 1, "only v0 <- v1 <- v2 is s-admissible");
        assert!(!envelope.formulas_agree());
    }
}

/// A bootstrap run stopped after 15 and again after 30 of its 40 replicates, with one replicate
/// state delivered twice, publishes the covariance, replicate digest and means of the
/// uninterrupted run bit for bit, and each stopped state holds exactly the replicates run.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_resumed_shared_row_bootstrap_covariance_equals_the_uninterrupted_run_bit_for_bit() {
    use antecedent::analysis::kernel_programs::scenario_covariance::CovarianceStep;
    const UNIT: &str = "structural.shared_scenario_covariance";
    const IMPLEMENTATION: [u8; 32] = [5; 32];
    antecedent::evidence_unit!("capability", "structural.shared_scenario_covariance");
    let spec = CovarianceSpec {
        table: RowTableWire {
            columns: vec!["z".into(), "x".into(), "y".into()],
            unit_ids: (0..COVARIANCE_ROWS.len()).map(|i| format!("u{i}")).collect(),
            rows: COVARIANCE_ROWS.iter().map(|&(z, x, y)| vec![z, x, y]).collect(),
        },
        scenarios: vec![
            linear_scenario(
                "a",
                "snapshot:rows-v1",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 0), ("y", 1)])],
            ),
            linear_scenario(
                "b",
                "snapshot:rows-v1",
                vec![term(1.0, &[("x", 1), ("y", 1)]), term(-1.0, &[("x", 1), ("y", 0)])],
            ),
        ],
        method: CovarianceMethodWire::SharedRowBootstrap {
            replicates: 40,
            seed: 7,
            max_failure_fraction: 0.0,
        },
    };
    let ctx = ctx();
    let compiled = Study::compile_scenario_covariance(spec, &ctx).unwrap();
    assert_unit(&compiled.plan_view(), UNIT);
    let Some(direct) = published(UNIT, compiled.covariance(&ctx)) else {
        return;
    };
    let step = |work: Option<u64>, held: &[(&[u8], &str)]| {
        published(UNIT, compiled.advance(work, &IMPLEMENTATION, held, &ctx))
    };
    let Some(CovarianceStep::Pending(first)) = step(Some(15), &[]) else {
        return;
    };
    assert_eq!((first.completed, first.total), (15, 40));
    let held = [(first.bytes.as_slice(), first.identity.as_str())];
    let Some(CovarianceStep::Pending(second)) = step(Some(15), &held) else {
        panic!("30 of 40 replicates are held");
    };
    assert_eq!(second.completed, 30);
    let held = [
        (second.bytes.as_slice(), second.identity.as_str()),
        (first.bytes.as_slice(), first.identity.as_str()),
        (second.bytes.as_slice(), second.identity.as_str()),
    ];
    let Some(CovarianceStep::Complete(resumed)) = step(None, &held) else {
        panic!("every replicate is held");
    };
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&resumed.covariance), bits(&direct.covariance));
    assert_eq!(bits(&resumed.means), bits(&direct.means));
    assert_eq!(resumed.replicate_digest, direct.replicate_digest);
    assert_eq!(resumed.replicates_total, direct.replicates_total);

    // The hand reduction: the replicate estimates a stopped state holds, read from its bytes
    // by the documented layout (header of digest, total and count, then unit, length and a
    // tag byte with one little-endian f64 per scenario), reduced by the textbook mean and
    // divisor R - 1 covariance. A state holding 39 replicates, plus the last replicate
    // recovered from the published mean, are the 40 replicates the covariance came from.
    let Some(CovarianceStep::Pending(almost)) = step(Some(39), &[]) else {
        panic!("39 of 40 replicates are held");
    };
    let word = |at: usize| {
        usize::try_from(u64::from_le_bytes(almost.bytes[at..at + 8].try_into().unwrap())).unwrap()
    };
    let mut rows: Vec<[f64; 2]> = Vec::new();
    let mut at = 48;
    for _ in 0..word(40) {
        let length = word(at + 8);
        let payload = &almost.bytes[at + 16..at + 16 + length];
        assert_eq!(payload[0], 1);
        let value = |k: usize| {
            f64::from_bits(u64::from_le_bytes(payload[1 + 8 * k..9 + 8 * k].try_into().unwrap()))
        };
        rows.push([value(0), value(1)]);
        at += 16 + length;
    }
    assert_eq!(rows.len(), 39);
    let last = [0, 1].map(|j| 40.0 * direct.means[j] - rows.iter().map(|row| row[j]).sum::<f64>());
    rows.push(last);
    let mean = |j: usize| rows.iter().map(|row| row[j]).sum::<f64>() / 40.0;
    for i in 0..2 {
        assert!((mean(i) - direct.means[i]).abs() < 1e-12);
        for j in 0..2 {
            let hand: f64 =
                rows.iter().map(|row| (row[i] - mean(i)) * (row[j] - mean(j))).sum::<f64>() / 39.0;
            assert!(
                (hand - resumed.entry(i, j)).abs() <= 1e-12 * (1.0 + hand.abs()),
                "entry ({i}, {j}): hand {hand}, published {}",
                resumed.entry(i, j)
            );
        }
    }
}
