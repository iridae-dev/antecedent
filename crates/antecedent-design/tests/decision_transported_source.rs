//! A transported response as a decision source: hand-calculated expected utilities, the
//! transport identity in the decision claim, and an executed refusal for every request a
//! transported point cannot answer.
//!
//! Oracles.
//!
//! - Declared point. The transported mean of `effect` in `clinic_b` is `2.0`. The utility of
//!   `treat` is `4 x - 1.5`, so its expected utility is `6.5`; `wait` is `0 * x = 0`.
//! - Transported policy. The inspection model of the transported-evaluation tests: the policy
//!   inspects, ships on a quiet alarm and holds on an alarm, worth `7.5 - 10 p` where `p` is
//!   the target probability of a faulty unit (`5.5` at `p = 0.2`, `-0.5` at `p = 0.8`); the
//!   `hold` policy is worth `0` everywhere.
//! - Transported law. Four equiprobable draws of the outcome under `a` are `1, 1, 0, 0` and
//!   under `b` are `1, 1, 1, 0`, so `P(Y >= 1)` is `1/2` and `3/4`.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "dyadic oracles; one scenario per test"
)]

use antecedent_contract::ScientificQuantity;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{ExecutionContext, SupportStatus};
use antecedent_design::composition_boundary::{
    SupportPolicy, SupportedVerdict, UnsupportedActionPolicy,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::Verdict;
use antecedent_design::decision_transported_source::{
    TransportDeclaration, TransportedDemand,
    TransportedRefusal, TransportedRepresentation, TransportedResponse, TransportedRoute, evaluate_transported_decision,
};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
};
use antecedent_design::transported_policy::{
    MechanismStatus, ModelMechanism, SelectionDiagram, TransportedPolicyRequest,
    evaluate_transported_policy,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

fn declaration() -> TransportDeclaration {
    TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    }
}

fn accepting() -> SupportPolicy {
    SupportPolicy {
        unsupported: UnsupportedActionPolicy::RequireAllActions,
        weakest_support: SupportStatus::Extrapolative,
    }
}

fn outcome(arm: &str) -> ScientificQuantity {
    ScientificQuantity {
        population_id: "clinic_b".into(),
        regime_id: format!("do({arm})"),
        functional_id: "outcome".into(),
        ..common::quantity("y")
    }
}

fn transported_law(
    calibration: DistributionCalibration,
    trust: DistributionTrust,
) -> DistributionArtifact {
    let columns = [outcome("a"), outcome("b")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "transported-law".into(),
            provider_id: "transport-provider".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .unwrap();
    // rows: (a, b) = (1,1), (1,1), (0,1), (0,0)
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 2],
            weights: None,
            supported: None,
            calibration,
            trust,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    )
    .unwrap()
}

fn law_contract() -> DecisionContract {
    let action = |id: &str, arm: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![outcome(arm)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("a", "a"), action("b", "b")],
        utility_units: "units".into(),
        criterion: DecisionCriterion::ThresholdProbability { threshold: 1.0 },
        constraints: vec![],
        target_population: "clinic_b".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

#[test]
fn a_transported_law_answers_a_probability_criterion_and_refuses_an_interval() {
    let law = transported_law(DistributionCalibration::PointOnly, DistributionTrust::Unverified);
    let response = TransportedResponse::declared_law(law, &declaration()).unwrap();
    assert_eq!(response.representation(), TransportedRepresentation::Law);
    let decision = evaluate_transported_decision(
        &law_contract(),
        &response,
        TransportedDemand::Law,
        &accepting(),
    )
    .unwrap();
    // P(Y_a >= 1) = 2/4 and P(Y_b >= 1) = 3/4.
    assert!((decision.decision.outcomes[0].value - 0.5).abs() < 1e-12);
    assert!((decision.decision.outcomes[1].value - 0.75).abs() < 1e-12);
    assert_eq!(
        decision.decision.verdict,
        SupportedVerdict::Compared(Verdict::UniquelyOptimal("b".into()))
    );
    assert_eq!(decision.receipt.representation, TransportedRepresentation::Law);
    // Even a law carries no interval: the transport step has no measured coverage.
    let error = evaluate_transported_decision(
        &law_contract(),
        &response,
        TransportedDemand::Interval,
        &accepting(),
    )
    .unwrap_err();
    assert_eq!(error, TransportedRefusal::IntervalNotSupported);
}

// ---------------------------------------------------------------------------
// Transported policy values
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

fn inspect_policy() -> ContingentPolicy {
    let after =
        |observation: usize| HistoryKey::from_steps([HistoryStep { action: INSPECT, observation }]);
    ContingentPolicy::new("inspect_then_ship_on_quiet")
        .decide(HistoryKey::root(), INSPECT)
        .decide(after(0), SHIP)
        .decide(after(1), HOLD)
}

fn hold_policy() -> ContingentPolicy {
    ContingentPolicy::new("hold_always").decide(HistoryKey::root(), HOLD)
}

fn policy_value_coordinate(policy: &str) -> ScientificQuantity {
    ScientificQuantity {
        population_id: "plant_b".into(),
        regime_id: format!("policy:{policy}"),
        functional_id: "mean".into(),
        ..common::quantity("policy_value")
    }
}

/// Both policies' transported values at target faulty probability `faulty`, merged into one
/// grid carried by one selection diagram.
fn transported_policies(faulty: f64) -> TransportedResponse {
    let source = inspection_model();
    let mut rows = vec![
        (ModelMechanism::InitialState, MechanismStatus::Shifted),
        (ModelMechanism::Utility, MechanismStatus::Invariant),
    ];
    for (action, spec) in source.actions.iter().enumerate() {
        rows.push((ModelMechanism::Transition { action }, MechanismStatus::Invariant));
        if spec.channel.is_some() {
            rows.push((ModelMechanism::Observation { action }, MechanismStatus::Invariant));
        }
    }
    let diagram = SelectionDiagram {
        source_population: "plant_a".into(),
        target_population: "plant_b".into(),
        mechanisms: rows,
    };
    let law = [1.0 - faulty, faulty];
    let ctx = ExecutionContext::for_tests(5);
    let members: Vec<TransportedResponse> = [inspect_policy(), hold_policy()]
        .iter()
        .map(|policy| {
            let request = TransportedPolicyRequest {
                source: &source,
                policy,
                target_population: "plant_b",
                target_initial: Some(&law),
                diagram: Some(&diagram),
                target_utility: None,
                limits: EvaluationLimits::default(),
            };
            let evaluation = evaluate_transported_policy(&request, &ctx).unwrap();
            TransportedResponse::from_transported_policy(
                &evaluation,
                policy_value_coordinate(&policy_label(policy)),
                "sequential_evaluation",
            )
            .unwrap()
        })
        .collect();
    TransportedResponse::merge_points(&members).unwrap()
}

fn policy_label(policy: &ContingentPolicy) -> String {
    policy.version().to_owned()
}

fn policy_contract() -> DecisionContract {
    let action = |id: &str, policy: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Policy,
        inputs: vec![policy_value_coordinate(policy)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![
            action("inspect", "inspect_then_ship_on_quiet"),
            action("hold", "hold_always"),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "plant_b".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

#[test]
fn a_transported_policy_value_decides_between_policies_and_keeps_the_diagram() {
    for (faulty, best, inspect_value) in [(0.2, "inspect", 5.5), (0.8, "hold", -0.5)] {
        let response = transported_policies(faulty);
        assert_eq!(response.receipt().route, TransportedRoute::Policy);
        assert_eq!(response.receipt().target_population, "plant_b");
        assert_eq!(response.receipt().source_populations, vec!["plant_a".to_owned()]);
        assert_eq!(response.receipt().transport_identities.len(), 1);
        let decision = evaluate_transported_decision(
            &policy_contract(),
            &response,
            TransportedDemand::ExpectedUtility,
            &accepting(),
        )
        .unwrap();
        // V = 7.5 - 10 p for the inspecting policy; 0 for holding.
        assert!((decision.decision.outcomes[0].expected_utility - inspect_value).abs() < 1e-12);
        assert!(decision.decision.outcomes[1].expected_utility.abs() < 1e-12);
        assert_eq!(
            decision.decision.verdict,
            SupportedVerdict::Compared(Verdict::UniquelyOptimal(best.into()))
        );
        assert_eq!(decision.receipt.transport_identities, response.receipt().transport_identities);
    }
}

// ---------------------------------------------------------------------------
// Transported synthesis
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

