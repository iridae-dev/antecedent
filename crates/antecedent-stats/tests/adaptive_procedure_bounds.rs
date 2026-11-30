//! The declared size bounds of an adaptive procedure: each bound is accepted at its value and
//! refused, with a named detail, one past it. Nothing here claims a statistic; the refusals
//! are the supported-bounds evidence of the procedure contract and of the simulation route.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, SearchStop};
use antecedent_stats::adaptive_inference::{
    AdaptiveInferenceError as Error, AssignmentRule, BetaPrior, CapacityError, ContractGap,
    ExposureModel, FinalSelection, MAX_PROCEDURE_UNITS, OutcomeKernel, OutcomeObservation,
    ProcedureDeclaration, ProcedureSpec, StoppingRule, enumerate_law_in,
};

fn never() -> bool {
    false
}

/// A valid fixed-design declaration over `arms` arms, `looks` looks of one unit each.
fn base(arms: usize, looks: usize) -> ProcedureDeclaration {
    ProcedureDeclaration {
        arms,
        context_probabilities: None,
        assignment: Some(AssignmentRule::Fixed { probabilities: vec![1.0 / arms as f64; arms] }),
        enrolment: Some(vec![1; looks]),
        observation: Some(OutcomeObservation::COMPLETE),
        exposure: Some(ExposureModel::none(arms)),
        stopping: Some(StoppingRule::NoStopping),
        selection: Some(FinalSelection::NoSelection),
    }
}

fn gaps(declaration: ProcedureDeclaration) -> Vec<ContractGap> {
    ProcedureSpec::new(declaration).expect_err("a declaration past a bound is refused").gaps
}

#[test]
fn arms_contexts_and_outcome_delay_are_bounded() {
    // Arms: five are declared, one is refused with its own detail.
    assert!(ProcedureSpec::new(base(5, 3)).is_ok(), "arms: five arms are declared");
    assert_eq!(
        gaps(base(1, 2)),
        vec![ContractGap::Invalid(
            antecedent_core::reason_details::adaptive_inference::ARMS_INVALID
        )],
        "arms: one arm"
    );

    // Contexts: the declared cells are accepted, an empty context list is its own refusal.
    let contextual = |arms: usize, contexts: usize| {
        let mut d = base(arms, 2);
        d.assignment = Some(AssignmentRule::ThompsonBeta { prior: BetaPrior::UNIFORM });
        d.context_probabilities = Some(vec![1.0 / contexts as f64; contexts]);
        d
    };
    assert!(ProcedureSpec::new(contextual(2, 5)).is_ok(), "contexts: two arms, five contexts");
    assert!(ProcedureSpec::new(contextual(4, 3)).is_ok(), "contexts: four arms, three contexts");
    let mut empty = base(2, 2);
    empty.context_probabilities = Some(vec![]);
    assert!(
        gaps(empty).contains(&ContractGap::Invalid(
            antecedent_core::reason_details::adaptive_inference::CONTEXTS_INVALID
        )),
        "contexts: an empty context list"
    );

    // Outcome delay: a delay is accepted, an outcome that can never be retained is refused.
    let lagged = |lag_looks: usize| {
        let mut d = base(2, 8);
        d.observation =
            Some(OutcomeObservation { lag_looks, retain_success: 1.0, retain_failure: 1.0 });
        d
    };
    assert!(ProcedureSpec::new(lagged(5)).is_ok(), "delay: five looks of delay");
    let mut broken = base(2, 2);
    broken.observation =
        Some(OutcomeObservation { lag_looks: 0, retain_success: 0.0, retain_failure: 1.0 });
    assert!(
        gaps(broken).contains(&ContractGap::Invalid(
            antecedent_core::reason_details::adaptive_inference::OUTCOME_AVAILABILITY_INVALID
        )),
        "delay: a success that is never retained"
    );
}

#[test]
fn looks_and_units_are_bounded() {
    assert_eq!(MAX_PROCEDURE_UNITS, 65_535);
    assert!(ProcedureSpec::new(base(2, 25)).is_ok());

    let mut at_units = base(2, 1);
    at_units.enrolment = Some(vec![MAX_PROCEDURE_UNITS]);
    assert!(ProcedureSpec::new(at_units).is_ok());
    // The old 400-unit bound is gone: a planned 2,400-participant procedure is declared.
    let mut planned = base(2, 1);
    planned.enrolment = Some(vec![2_400]);
    assert!(ProcedureSpec::new(planned).is_ok());
    let over = |enrolment: Vec<u32>, requested: u64| {
        let mut declaration = base(2, 1);
        declaration.enrolment = Some(enrolment);
        assert_eq!(
            gaps(declaration),
            vec![ContractGap::Capacity(CapacityError::DeclaredUnits {
                limit: u64::from(MAX_PROCEDURE_UNITS),
                requested,
            })]
        );
    };
    over(vec![MAX_PROCEDURE_UNITS + 1], 65_536);
    // The total is bounded, not each look.
    over(vec![MAX_PROCEDURE_UNITS / 2, MAX_PROCEDURE_UNITS / 2 + 2], 65_536);

    // An empty schedule, an empty first look and a schedule of no units are ordering errors,
    // not capacity errors.
    let ordering = vec![ContractGap::Invalid(
        antecedent_core::reason_details::adaptive_inference::LOOKS_NOT_ORDERED,
    )];
    for schedule in [vec![], vec![0, 5], vec![0]] {
        let mut declaration = base(2, 1);
        declaration.enrolment = Some(schedule);
        assert_eq!(gaps(declaration), ordering);
    }
}

#[test]
fn five_arms_run_when_the_quote_fits_and_a_large_enrolment_stops_before_entry() {
    let spec = ProcedureSpec::new(base(5, 3)).unwrap();
    let law = enumerate_law_in(
        &spec,
        &OutcomeKernel::Fixed { success_probabilities: vec![0.5; 5] },
        &never,
        &ExecutionContext::for_tests(0),
    );
    assert!(law.is_ok(), "{law:?}");

    let mut wide = base(4, 1);
    wide.enrolment = Some(vec![10_000]);
    let spec = ProcedureSpec::new(wide).unwrap();
    let tight = ExecutionContext::for_tests(0).with_memory_limit(Some(1 << 20));
    match enumerate_law_in(
        &spec,
        &OutcomeKernel::Fixed { success_probabilities: vec![0.5; 4] },
        &never,
        &tight,
    ) {
        Err(Error::Budget { receipt, .. }) => {
            assert_eq!(receipt.stop, SearchStop::Memory);
            assert_eq!(receipt.memory_limit_bytes, Some(1 << 20));
            assert!(receipt.operations_consumed.is_none(), "the enumeration was not entered");
            assert!(receipt.explored.is_empty());
            assert_eq!(receipt.unevaluated.len(), 1, "the one enumeration left unevaluated");
        }
        other => panic!("expected a search receipt, got {other:?}"),
    }
}
