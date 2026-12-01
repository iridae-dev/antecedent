//! The participant-level adaptive family through the facade: declare it, simulate the whole of
//! it under a budget, retain a run, seal the retained contract together with the procedure
//! section, and consume it by replay.
//!
//! The replay is the point: a fresh consumer rebuilds the declared procedure through its own
//! checks, recomputes every batch's allocation from the completed participants and the declared
//! (frozen) priors, compares it with the retained probabilities, replays the decisions, and
//! recomputes every stored reading. Every edit below is *resealed* (the stored identity is
//! recomputed after the edit), so only the replay can refuse it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::adaptive_participant_procedure::ParticipantProcedure;
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AnytimeSettings, ArmPrior, BetaPrior, BorrowingPlan, DecisionRules,
    FutilityRule, HistoricalPrior, ParticipantDeclaration,
    ParticipantSimulationRequest,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn borrowing(discount: f64) -> BorrowingPlan {
    BorrowingPlan {
        arms: vec![
            ArmPrior {
                initial: BetaPrior::UNIFORM,
                historical: vec![
                    HistoricalPrior {
                        source: "control registry".to_owned(),
                        successes: 40,
                        trials: 100,
                        discount,
                    },
                    HistoricalPrior {
                        source: "earlier pilot".to_owned(),
                        successes: 9,
                        trials: 30,
                        discount: 1.0,
                    },
                ],
            },
            ArmPrior::without_history(BetaPrior::UNIFORM),
            ArmPrior::without_history(BetaPrior::UNIFORM),
        ],
    }
}

fn declaration() -> ParticipantDeclaration {
    ParticipantDeclaration {
        arms: 3,
        responses: Some(6),
        correlation: Some(0.25),
        correlation_prior: None,
        borrowing: Some(borrowing(0.5)),
        enrolment: Some(vec![40; 5]),
        lag_looks: 1,
        min_exploration: Some(0.15),
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: Some(FutilityRule { margin: 0.1, threshold: 0.02 }),
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 30.0 }),
    }
}

fn procedure() -> ParticipantProcedure {
    ParticipantProcedure::declare(declaration()).expect("a complete declaration")
}

// -- declaration ----------------------------------------------------------------------------------

// -- capacity and cancellation through the facade -------------------------------------------------

#[test]
fn a_simulation_returns_a_receipt_and_labelled_measured_properties() {
    let report = procedure()
        .simulate(
            &[0.4, 0.4, 0.4],
            &ParticipantSimulationRequest { replications: 30, seed: 8, true_correlation: None },
            &ctx(),
        )
        .unwrap();
    assert_eq!(report.calibration, "derived_not_measured");
    let receipt = report.simulation.receipt;
    assert_eq!(receipt.replications, 30);
    assert_eq!(receipt.work_planned, 30 * 200 * 6);
    assert!(receipt.work_done <= receipt.work_planned);
    assert_eq!(report.summary.replications, 30);
    // The simultaneous family covers the truth at every look, whatever stopped the run.
    assert!(report.summary.covered_every_look >= 0.9);
}

// -- retention, sealing and replay ----------------------------------------------------------------

