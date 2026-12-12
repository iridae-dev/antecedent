//! Engineering tests of the surface `integrated_schedule_decision.rs` covers. `integrated_schedule_decision.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the oracle floors exact nonnegative subject counts"
)]

mod common;

use antecedent::analysis::composition::BundleStage;
use antecedent::design::{
    PreparedIntegratedScheduleDecision, ScheduleBundleError, ScheduleDecisionDeclaration,
    ScheduleDecisionError, ScheduleSourceFit, ScheduleSourceSubject, ScheduleStructure,
    ScheduleTargetCohort, compile_integrated_schedule_decision, compile_schedule_decision_bundle,
};
use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionPool;

const OUTCOME: [[f64; 4]; 2] = [[0.125, 0.25, 0.5, 0.875], [0.25, 0.375, 0.625, 1.0]];
const EARLY: [f64; 2] = [0.5, 0.75];
const LATE: [[f64; 2]; 2] = [[0.25, 0.75], [0.5, 0.25]];
const RETAIN: [[f64; 4]; 2] = [[0.875, 0.75, 0.75, 0.875], [0.75, 0.875, 0.875, 0.75]];

fn declaration(tie: bool) -> ScheduleDecisionDeclaration {
    let extra =
        if tie { [0.0, 0.1875, 0.460_937_5, 0.460_937_5] } else { [0.0, 0.125, 0.0625, 0.25] };
    ScheduleDecisionDeclaration {
        schedules: vec![0, 1, 2, 3],
        structures: vec![ScheduleStructure::BothActionsCausal, ScheduleStructure::FirstActionOnly],
        preference_costs: vec![[0.0, 0.0625, 0.125, 0.1875], extra],
        calibration_design: None,
    }
}

fn source_subject(baseline: usize, code: usize, endpoint: Option<f64>) -> ScheduleSourceSubject {
    ScheduleSourceSubject { baseline: baseline == 1, actions: [code >= 2, code % 2 == 1], endpoint }
}

fn exact_source() -> Vec<ScheduleSourceSubject> {
    let mut source = Vec::new();
    for x in 0..2 {
        for code in 0..4 {
            let first = if code >= 2 { EARLY[x] } else { 1.0 - EARLY[x] };
            let late = if code % 2 == 1 { LATE[x][code / 2] } else { 1.0 - LATE[x][code / 2] };
            let assigned = (8192.0 * first * late) as usize;
            let uncensored = (assigned as f64 * RETAIN[x][code]) as usize;
            source
                .extend((0..assigned).map(|i| {
                    source_subject(x, code, (i < uncensored).then_some(OUTCOME[x][code]))
                }));
        }
    }
    source
}

#[test]
fn missing_structure_is_actionable() {
    let mut problem = declaration(false);
    problem.structures.pop();
    let err = PreparedIntegratedScheduleDecision::compile(
        ScheduleSourceFit::fit(&exact_source()).unwrap(),
        ScheduleTargetCohort::fit(&[true; 20]).unwrap(),
        problem,
    )
    .unwrap_err();
    assert_eq!(err, ScheduleDecisionError::MissingJointEvidence);
}

#[test]
fn insufficient_scope_and_budget_are_refused() {
    let source = exact_source();
    let declaration = declaration(false);
    let target = vec![true; 32];
    let limited = ExecutionContext::for_tests(3).with_admission(AdmissionPool::fixed(1, 1));
    assert!(matches!(
        compile_schedule_decision_bundle(source.clone(), target, declaration.clone(), &limited),
        Err(ScheduleBundleError::Procedure(ScheduleDecisionError::ResourceLimit))
    ));
    assert!(matches!(
        compile_schedule_decision_bundle(
            source,
            vec![true; 19],
            declaration,
            &ExecutionContext::for_tests(3)
        ),
        Err(ScheduleBundleError::Procedure(ScheduleDecisionError::InadequateOverlap))
    ));
}

#[test]
fn schedule_evidence_and_terminal_readers_enforce_the_inner_artifact_limit() {
    use antecedent::analysis::composition::{NodeKind, describe_artifact};

    let bytes = vec![0; (32 << 20) + 1];
    for (kind, stage) in [
        (NodeKind::IntegratedScheduleEvidence, BundleStage::SwappedEvidence),
        (NodeKind::IntegratedScheduleDecision, BundleStage::TamperedQuantity),
    ] {
        let malformed = describe_artifact(kind, &bytes[..256]).unwrap_err();
        let at_limit = describe_artifact(kind, &bytes[..bytes.len() - 1]).unwrap_err();
        let oversized = describe_artifact(kind, &bytes).unwrap_err();
        assert_eq!(at_limit.stage, stage);
        assert_eq!(oversized.stage, stage);
        assert_eq!(at_limit.reason, malformed.reason);
        assert_ne!(at_limit.reason, oversized.reason);
        assert_eq!(oversized.reason, antecedent_io::IoError::TooLarge.to_string());
    }
}

#[test]
fn an_integrated_decision_measures_the_integrated_schedule_decision_unit() {
    let ctx = ExecutionContext::for_tests(0);
    let target: Vec<bool> = (0..1024).map(|i| i % 4 != 0).collect();
    let built =
        compile_integrated_schedule_decision(exact_source(), target, declaration(true), &ctx)
            .unwrap()
            .execute(&ctx)
            .unwrap();
    assert_eq!(
        built.decision.measurement().unit(),
        Some("capability:propagation_chain.integrated_schedule_decision")
    );
}
