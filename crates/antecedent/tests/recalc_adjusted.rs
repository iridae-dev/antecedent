//! Selective adjusted-regression recalculation against independent finite algebra.
//!
//! These tests assess values, covariance and actual work, not statistical coverage.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::recalc_adjusted::{
    AdjustedContrast, AdjustedModel, AdjustedRequest, AdjustedSession,
    execute_adjusted_with_receipt,
};
use antecedent::analysis::recalc_receipt::{RecalcOutcome, UtilitySpec};
use antecedent_core::ExecutionContext;
use antecedent_core::recalc::Stage;
use antecedent_estimate::adjustment_resume::count_adjusted_model_fits;
use antecedent_estimate::vector_treatment::VectorCovariance;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(83)
}
fn utility() -> UtilitySpec {
    UtilitySpec { benefit_per_unit: 2.0, cost: 0.5 }
}
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-8, "actual={actual}, expected={expected}");
}
fn numeric(active: &[f64], control: &[f64]) -> AdjustedContrast {
    AdjustedContrast::Numeric { active: active.to_vec(), control: control.to_vec() }
}
fn status(outcome: &RecalcOutcome, stage: Stage, expected: &str) {
    assert_eq!(outcome.plan.status(stage).unwrap().tag(), expected, "{stage:?}");
    assert_eq!(outcome.receipt.entry(stage).unwrap().status.tag(), expected, "receipt {stage:?}");
}
fn run(session: &mut AdjustedSession, request: &AdjustedRequest) -> RecalcOutcome {
    let (result, fits) =
        count_adjusted_model_fits(|| execute_adjusted_with_receipt(session, request, &ctx()));
    let outcome = result.unwrap();
    assert_eq!(
        fits,
        outcome.receipt.totals().model_fits,
        "external kernel observer agrees with receipt"
    );
    outcome
}
fn full(request: &AdjustedRequest) -> RecalcOutcome {
    run(&mut AdjustedSession::new(), request)
}
fn same_law(selective: &RecalcOutcome, independent: &RecalcOutcome) {
    close(selective.law.ate, independent.law.ate);
    close(selective.law.std_error, independent.law.std_error);
    close(selective.decision.net_benefit, independent.decision.net_benefit);
}

/// Balanced structural model y=1+2t+.3z+.4e; every (t,z,e) combination occurs.
/// The disturbance is exactly orthogonal to all design columns.
fn linear() -> AdjustedRequest {
    let mut t = Vec::new();
    let mut z = Vec::new();
    let mut y = Vec::new();
    for treatment in [0.0, 1.0] {
        for confounder in [-1.0, 1.0] {
            for error in [-1.0, 1.0] {
                t.push(treatment);
                z.push(confounder);
                y.push(1.0 + 2.0 * treatment + 0.3 * confounder + 0.4 * error);
            }
        }
    }
    AdjustedRequest {
        columns: vec![("t".into(), t), ("y".into(), y), ("z".into(), z)].into(),
        edges: vec![(2, 0), (2, 1), (0, 1)],
        treatments: vec![0],
        outcome: 1,
        adjustment: vec![2],
        model: AdjustedModel::Linear { covariance: VectorCovariance::ModelBased },
        contrast: numeric(&[1.0], &[0.0]),
        target: None,
        utility: utility(),
    }
}

#[test]
fn adjusted_linear_first_rerun_utility_and_contrast_match_independent_algebra() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_adjusted");
    let mut request = linear();
    let mut session = AdjustedSession::new();
    let first = run(&mut session, &request);
    close(first.law.ate, 2.0);
    close(first.law.std_error.powi(2), 0.128);
    status(&first, Stage::Identification, "recomputed");
    status(&first, Stage::ScoreArtifact, "recomputed");
    assert_eq!(first.receipt.totals().model_fits, 1);
    assert_eq!(first.receipt.totals().identifications, 1);
    let (predictions, fits) = count_adjusted_model_fits(|| {
        session.predict(&[vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0]])
    });
    let predictions = predictions.unwrap();
    close(predictions[0], 1.0);
    close(predictions[1], 3.0);
    close(predictions[2], 1.3);
    assert_eq!(fits, 0, "compatible prediction does not refit");
    close(session.covariance().unwrap()[8], 0.128);
    let unchanged = run(&mut session, &request);
    same_law(&unchanged, &first);
    assert_eq!(unchanged.receipt.totals().total(), 0);
    request.utility.cost = 10.0;
    let utility_changed = run(&mut session, &request);
    same_law(&utility_changed, &full(&request));
    status(&utility_changed, Stage::ScoreArtifact, "reused");
    status(&utility_changed, Stage::Law, "reused");
    assert_eq!(utility_changed.receipt.totals().decisions, 1);
    assert!(!utility_changed.decision.treat);
    request.contrast = numeric(&[0.0], &[1.0]);
    let reverse = run(&mut session, &request);
    close(reverse.law.ate, -2.0);
    same_law(&reverse, &full(&request));
    status(&reverse, Stage::Identification, "reused");
    status(&reverse, Stage::ScoreArtifact, "reused");
    status(&reverse, Stage::Law, "recomputed");
}
