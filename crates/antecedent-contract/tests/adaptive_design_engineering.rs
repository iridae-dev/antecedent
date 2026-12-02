//! Engineering tests of the surface `adaptive_design.rs` covers. `adaptive_design.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::adaptive_design::{
    AdaptiveDesignContract, AdaptiveDesignDeclaration, AssignmentFamily, BoundarySidedness,
    DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability,
    OutcomeStructure, PolicyEpoch, ProcedureCell, SpendingKind, StoppingRuleDeclaration,
    StoppingRuleKind, StoppingSpec,
};
use antecedent_core::SemanticDigest;

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn cell(
    assignment: AssignmentFamily,
    outcome: OutcomeStructure,
    monitoring: MonitoringStrategy,
    stopping: StoppingRuleKind,
) -> ProcedureCell {
    ProcedureCell { assignment, outcome, monitoring, stopping }
}

fn thompson_cell() -> ProcedureCell {
    cell(
        AssignmentFamily::ThompsonBetaBernoulli,
        OutcomeStructure::SingleOutcome,
        MonitoringStrategy::FixedInterimLooks,
        StoppingRuleKind::Efficacy,
    )
}

fn rule_for(cell: ProcedureCell) -> StoppingRuleDeclaration {
    let spec = match cell.stopping {
        StoppingRuleKind::Efficacy if cell.monitoring == MonitoringStrategy::GroupSequential => {
            StoppingSpec::AlphaSpending {
                spending: SpendingKind::OBrienFlemingType,
                total_alpha: 0.05,
                sidedness: BoundarySidedness::TwoSidedSymmetric,
            }
        }
        StoppingRuleKind::Efficacy => StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
        StoppingRuleKind::DecisionTheoretic => {
            StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 }
        }
        StoppingRuleKind::Resource => StoppingSpec::ResourceCap { max_units: 8 },
        StoppingRuleKind::Futility => {
            StoppingSpec::PosteriorFutility { margin: 0.05, threshold: 0.1 }
        }
        _ => StoppingSpec::NoStopping,
    };
    StoppingRuleDeclaration { kind: cell.stopping, spec, ended_by_rule: false }
}

/// Eight units, two arms, looks after four and eight units.
fn declaration(cell: ProcedureCell) -> AdaptiveDesignDeclaration {
    let assigned_arm = vec![0, 1, 0, 1, 1, 0, 1, 0];
    let varying = cell.assignment != AssignmentFamily::FixedRandomization;
    let probabilities = assigned_arm
        .iter()
        .enumerate()
        .map(|(unit, _)| if varying && unit >= 4 { vec![0.3, 0.7] } else { vec![0.5, 0.5] })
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
    let repeated = cell.outcome == OutcomeStructure::RepeatedMeasures;
    let outcomes = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
        .iter()
        .map(|&y| if repeated { vec![y, 1.0 - y] } else { vec![y] })
        .collect();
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
        stopping_rule: Some(rule_for(cell)),
        probability_floor: 0.05,
    }
}

fn thompson() -> AdaptiveDesignDeclaration {
    declaration(thompson_cell())
}

fn details(error: &antecedent_contract::adaptive_design::AdaptiveContractError) -> Vec<String> {
    error.refusals.iter().map(|r| r.detail.clone()).collect()
}


// -- completeness ---------------------------------------------------------------------------

/// A trial its rule stopped at the first planned look performed one look; the same single look
/// without the rule having ended the trial is a missing analysis.
#[test]
fn a_trial_stopped_at_its_first_look_has_one_look() {
    let mut stopped = thompson();
    stopped.interim_analyses =
        Some(vec![InterimAnalysis { units_enrolled: 8, information_fraction: 1.0 }]);
    stopped.availability.as_mut().unwrap().available_at_look = vec![Some(0); 8];
    let mut unstopped = stopped.clone();
    stopped.stopping_rule.as_mut().unwrap().ended_by_rule = true;
    assert!(AdaptiveDesignContract::new(stopped).is_ok());
    let error = AdaptiveDesignContract::new(unstopped.clone()).expect_err("one look, not stopped");
    assert_eq!(
        details(&error),
        [antecedent_core::reason_details::adaptive_inference::RULE_MISMATCH]
    );
    unstopped.interim_analyses = None;
    assert!(AdaptiveDesignContract::new(unstopped).is_err());
}
