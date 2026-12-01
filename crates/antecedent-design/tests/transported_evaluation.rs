//! Transported policy evaluation, temporal transport of a policy value and
//! adaptive-trial transport against hand-computed values.
//!
//! The decision problem is a two-state inspection. A unit is `sound` or
//! `faulty`. Actions: 0 `inspect` (continue, free, state unchanged, a binary
//! alarm with sensitivity and specificity three quarters), 1 `ship` (commit,
//! +10 sound, -10 faulty), 2 `hold` (commit, zero). Horizon two. The policy
//! inspects, ships on no alarm and holds on an alarm.
//!
//! With `p = P(faulty)` at the start the value is worked out by hand:
//! the no-alarm joint masses are `0.75 (1 - p)` (sound) and `0.25 p`
//! (faulty), so `V = 10 * 0.75 (1 - p) - 10 * 0.25 p = 7.5 - 10 p`.
//! The alarm branch holds and is worth zero. At `p = 1/2` the value is
//! `2.5`; at `p = 0.8` it is `-0.5`.
//!
//! The adaptive trial has eight units, two arms and strata `unit % 2`.
//! Weighted cell means are worked out in the test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "the oracles compare dyadic constants and each test is one scenario"
)]

use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, DelayMechanism,
    InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure, PolicyEpoch,
    ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
};
use antecedent_core::ExecutionContext;
use antecedent_core::SemanticDigest;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_design::adaptive_trial_transport::{
    AdaptiveTransportRequest, TrialMechanism, TrialSelectionDiagram, transport_adaptive_trial,
};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent_design::temporal_policy_transport::{
    HistoryAlphabet, TemporalPolicyRequest, TemporalTarget, TimeInvariance,
    evaluate_temporal_policy, verify_temporal_policy,
};
use antecedent_design::transported_policy::{
    ActionUtility, MechanismStatus, ModelMechanism, SelectionDiagram, TargetUtility,
    TransportedPolicyRequest, UtilityProvenance, evaluate_transported_policy,
    verify_transported_policy,
};

const INSPECT: usize = 0;
const SHIP: usize = 1;
const HOLD: usize = 2;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

// ---------------------------------------------------------------------------
// The inspection model and policy
// ---------------------------------------------------------------------------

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

fn model(initial: [f64; 2]) -> FiniteSequentialModel {
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: vec!["sound".into(), "faulty".into()],
        initial: initial.to_vec(),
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

fn diagram(model: &FiniteSequentialModel) -> SelectionDiagram {
    SelectionDiagram {
        source_population: "plant_a".into(),
        target_population: "plant_b".into(),
        mechanisms: all_invariant_but_initial(model),
    }
}

// ---------------------------------------------------------------------------
// Transported policy evaluation
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Target-native utility
// ---------------------------------------------------------------------------
//
// The target values the outcomes differently: shipping a sound unit is worth
// +6 and a faulty one costs -14, holding costs 1 whatever the unit, inspecting
// costs 0.5 and has a small state-dependent immediate value (+0.4 sound,
// -0.4 faulty). The policy inspects once, ships on a quiet panel and holds on
// an alarm.
//
// Dynamic programming over the two-stage tree, by hand. With prior faulty
// mass p, the alarm fires with probability 1/4 on a sound unit and 3/4 on a
// faulty one. Stage one (inspect) earns -0.5 + 0.4 (1 - p) - 0.4 p whatever
// is observed. Stage two earns, by branch,
//   quiet:  ship, 6 (sound) or -14 (faulty), weights 3/4 (1 - p) and 1/4 p;
//   alarm:  hold, -1 either way, weight 1/4 (1 - p) + 3/4 p.
// So V(p) = -0.5 + 0.4 (1 - 2p) + 4.5 (1 - p) - 3.5 p - (1/4 (1 - p) + 3/4 p).
// At p = 0.2 the first stage is -0.5 + 0.24 = -0.26, the quiet branch is
// 3.6 - 0.7 = 2.9 and the alarm branch is -(0.2 + 0.15) = -0.35, so V = 2.29.

const TARGET_DIGEST: &str = "5d41402abc4b2a76b9719d911017c5925d41402abc4b2a76b9719d911017c592";

fn target_utility(digest: &str) -> TargetUtility {
    let action = |cost, immediate: [f64; 2]| ActionUtility {
        cost,
        immediate: immediate.to_vec(),
        delayed: None,
    };
    TargetUtility {
        provenance: UtilityProvenance {
            source: "plant_b_loss_schedule".into(),
            digest: digest.into(),
        },
        terminal: vec![0.0, 0.0],
        actions: vec![
            action(0.5, [0.4, -0.4]),
            action(0.0, [6.0, -14.0]),
            action(0.0, [-1.0, -1.0]),
        ],
    }
}

/// The value by explicit dynamic programming over the two-stage tree: the
/// sum over the latent state and the panel outcome, no library code.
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

fn diagram_with_shifted_utility(model: &FiniteSequentialModel) -> SelectionDiagram {
    let mut diagram = diagram(model);
    for row in &mut diagram.mechanisms {
        if row.0 == ModelMechanism::Utility {
            row.1 = MechanismStatus::Shifted;
        }
    }
    diagram
}

#[test]
fn a_target_native_utility_is_evaluated_against_hand_dynamic_programming() {
    let source = model([0.5, 0.5]);
    let policy = policy();
    let diagram = diagram_with_shifted_utility(&source);
    let utility = target_utility(TARGET_DIGEST);
    assert!((target_value_by_hand(0.2) - 2.29).abs() < 1e-12);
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
        let evaluation = evaluate_transported_policy(&request, &ctx()).unwrap();
        let hand = target_value_by_hand(faulty);
        assert!(
            (evaluation.target_value - hand).abs() < 1e-12,
            "p = {faulty}: {} vs {hand}",
            evaluation.target_value
        );
        // The source keeps its own utility: 7.5 - 10 * 0.5 = 2.5.
        assert!((evaluation.source_value - 2.5).abs() < 1e-12);
        assert_eq!(
            evaluation.shifted_mechanisms,
            vec![ModelMechanism::InitialState, ModelMechanism::Utility]
        );
        assert_eq!(evaluation.target_utility.as_ref(), Some(&utility));
        verify_transported_policy(&evaluation, &request, &ctx()).unwrap();
    }

    // The utility alone shifts: with the source's law as the target's initial
    // law the value is the source model's under the target's valuation.
    let mut utility_only = diagram.clone();
    utility_only.mechanisms[0].1 = MechanismStatus::Invariant;
    let same = [0.5, 0.5];
    let request = TransportedPolicyRequest {
        source: &source,
        policy: &policy,
        target_population: "plant_b",
        target_initial: Some(&same),
        diagram: Some(&utility_only),
        target_utility: Some(&utility),
        limits: EvaluationLimits::default(),
    };
    let evaluation = evaluate_transported_policy(&request, &ctx()).unwrap();
    assert!((evaluation.target_value - target_value_by_hand(0.5)).abs() < 1e-12);
    assert_eq!(evaluation.shifted_mechanisms, vec![ModelMechanism::Utility]);
}

// ---------------------------------------------------------------------------
// Temporal transport
// ---------------------------------------------------------------------------

fn invariance(model: &FiniteSequentialModel) -> TimeInvariance {
    TimeInvariance {
        source_period: "2026".into(),
        target_period: "2027".into(),
        horizon: model.horizon,
        mechanisms: all_invariant_but_initial(model),
    }
}

fn target(model: &FiniteSequentialModel) -> TemporalTarget {
    TemporalTarget {
        period: "2027".into(),
        horizon: model.horizon,
        alphabet: HistoryAlphabet::of_model(model).unwrap(),
    }
}

#[test]
fn a_period_shift_under_time_invariant_mechanisms_has_the_hand_value() {
    let source = model([0.5, 0.5]);
    let policy = policy();
    let invariance = invariance(&source);
    let target = target(&source);
    let law = [0.4, 0.6];
    let request = TemporalPolicyRequest {
        source: &source,
        policy: &policy,
        target: &target,
        target_initial: Some(&law),
        invariance: Some(&invariance),
        limits: EvaluationLimits::default(),
    };
    let evaluation = evaluate_temporal_policy(&request, &ctx()).unwrap();
    // 7.5 - 10 * 0.6
    assert!((evaluation.target_value - 1.5).abs() < 1e-12);
    assert!((evaluation.source_value - 2.5).abs() < 1e-12);
    assert_eq!(evaluation.horizon, 2);
    assert_eq!(evaluation.inference, "point_only");
    verify_temporal_policy(&evaluation, &request, &ctx()).unwrap();

    let law_changed = [0.45, 0.55];
    let changed = evaluate_temporal_policy(
        &TemporalPolicyRequest { target_initial: Some(&law_changed), ..request },
        &ctx(),
    )
    .unwrap();
    assert_ne!(evaluation.identity, changed.identity);
}

// ---------------------------------------------------------------------------
// Adaptive trial as a transport source
// ---------------------------------------------------------------------------

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn cell(
    assignment: AssignmentFamily,
    monitoring: MonitoringStrategy,
    stopping: StoppingRuleKind,
) -> ProcedureCell {
    ProcedureCell { assignment, outcome: OutcomeStructure::SingleOutcome, monitoring, stopping }
}

fn epsilon_greedy() -> ProcedureCell {
    cell(
        AssignmentFamily::EpsilonGreedy,
        MonitoringStrategy::FixedInterimLooks,
        StoppingRuleKind::Efficacy,
    )
}

/// Eight units, arms {control, treatment}. Units 0-3 are assigned at
/// (0.5, 0.5), units 4-5 at (0.2, 0.8) and units 6-7 at (0.4, 0.6) under an
/// adaptive cell; every unit is at (0.5, 0.5) under fixed randomization.
fn declaration(cell: ProcedureCell) -> AdaptiveDesignDeclaration {
    let assigned_arm = vec![0, 1, 0, 1, 1, 0, 1, 0];
    let adaptive = cell.assignment != AssignmentFamily::FixedRandomization;
    let probabilities = (0..8)
        .map(|unit| match (adaptive, unit) {
            (true, 4 | 5) => vec![0.2, 0.8],
            (true, 6 | 7) => vec![0.4, 0.6],
            _ => vec![0.5, 0.5],
        })
        .collect();
    let final_only = cell.monitoring == MonitoringStrategy::FinalAnalysisOnly;
    let looks = if final_only {
        vec![InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 }]
    } else {
        vec![
            InterimAnalysis { units_enrolled: 4, information_fraction: 0.5 },
            InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 },
        ]
    };
    let available_at_look = (0..8).map(|unit| Some(u32::from(!(final_only || unit < 4)))).collect();
    let outcomes = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0].iter().map(|&y| vec![y]).collect();
    let spec = match cell.stopping {
        StoppingRuleKind::Efficacy => StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        _ => StoppingSpec::NoStopping,
    };
    AdaptiveDesignDeclaration {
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
            available_at_look,
            delay: DelayMechanism::Immediate,
        }),
        outcomes,
        interim_analyses: Some(looks),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: cell.stopping,
            spec,
            ended_by_rule: false,
        }),
        probability_floor: 0.05,
    }
}

fn trial_diagram() -> TrialSelectionDiagram {
    TrialSelectionDiagram {
        source_population: "trial_sites".into(),
        target_population: "clinic_network".into(),
        mechanisms: vec![
            (TrialMechanism::StratumLaw, MechanismStatus::Shifted),
            (TrialMechanism::OutcomeGivenStratumAndArm, MechanismStatus::Invariant),
        ],
    }
}

fn strata() -> (Vec<usize>, Vec<String>) {
    ((0..8).map(|unit| unit % 2).collect(), vec!["mild".into(), "severe".into()])
}

#[test]
fn the_weighting_uses_the_recorded_probabilities_not_the_arm_counts() {
    // The same data under fixed (0.5, 0.5) recorded probabilities, relabelled
    // as an adaptive cell, weights every unit equally: the stratum 0
    // treatment mean is the plain average 1/2 rather than 4/7.
    let mut flat = declaration(epsilon_greedy());
    flat.assignment_probabilities = Some(vec![vec![0.5, 0.5]; 8]);
    let contract = AdaptiveDesignContract::new(flat).unwrap();
    let (unit_strata, labels) = strata();
    let diagram = trial_diagram();
    let law = [1.0, 0.0];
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
    let estimate = transport_adaptive_trial(&request).unwrap();
    assert!((estimate.treatment_mean - 0.5).abs() < 1e-12);
    assert!((estimate.control_mean - 1.0).abs() < 1e-12);
    // The same units under their recorded adaptive probabilities (unit 4 at 0.8, unit 6 at
    // 0.6) weight 1.25 and 5/3: the mean is (5/3) / (35/12) = 4/7, not the arm-count
    // average 1/2 that equal weights give. Only the recorded probabilities move it.
    let adaptive = AdaptiveDesignContract::new(declaration(epsilon_greedy())).unwrap();
    let weighted = transport_adaptive_trial(&AdaptiveTransportRequest {
        contract: Some(&adaptive),
        ..request
    })
    .unwrap();
    assert!((weighted.treatment_mean - 4.0 / 7.0).abs() < 1e-12, "{}", weighted.treatment_mean);
    assert!((weighted.treatment_mean - estimate.treatment_mean).abs() > 0.05);
}
