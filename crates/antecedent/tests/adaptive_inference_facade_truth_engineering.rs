//! Engineering tests of the surface `adaptive_inference_facade_truth.rs` covers. `adaptive_inference_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "oracles index per-arm arrays by arm and count small enumerated histories"
)]

use antecedent::analysis::adaptive_procedure_declaration::AdaptiveProcedure;
use antecedent::analysis::adaptive_procedure_report::{
    ProcedureReportBody, ProcedureReportRequest,
};
use antecedent_core::ExecutionContext;
use antecedent_stats::adaptive_inference::{
    AssignmentRule, BetaPrior, ExposureModel, FinalSelection, OutcomeObservation,
    ProcedureDeclaration, StoppingRule,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(3)
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

// -- retained adaptive declarations ------------------------------------------------------------

// -- adaptive_inference.bayesian_posterior ------------------------------------------------------

// -- adaptive_inference.decision_theoretic_stopping ---------------------------------------------

// -- adaptive_inference.adaptive_weighting ------------------------------------------------------

// -- adaptive_inference.repeated_measures_weighting ---------------------------------------------

// -- adaptive_inference.anytime_valid_sequence --------------------------------------------------

/// The mixture-Hoeffding radius of the `[0, 1]` mean, `0.5 sqrt((m + n0) ln((m + n0) /
/// (n0 alpha^2))) / m`.
fn radius(count: f64, alpha: f64, tuning: f64) -> f64 {
    0.5 * ((count + tuning) * ((count + tuning) / (tuning * alpha * alpha)).ln()).sqrt() / count
}

// -- adaptive_inference.group_sequential --------------------------------------------------------

// -- adaptive procedures ------------------------------------------------------------------------

fn procedure(
    assignment: AssignmentRule,
    enrolment: Vec<u32>,
    observation: OutcomeObservation,
    stopping: StoppingRule,
    selection: FinalSelection,
) -> AdaptiveProcedure {
    AdaptiveProcedure::declare(ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        observation: Some(observation),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(stopping),
        selection: Some(selection),
    })
    .expect("a valid declaration")
}

fn thompson_rule() -> AssignmentRule {
    AssignmentRule::ThompsonBeta { prior: BetaPrior::UNIFORM }
}

// -- adaptive_inference.procedure_law -----------------------------------------------------------

// -- adaptive_inference.procedure_decision_report -----------------------------------------------

// -- adaptive_inference.procedure_bayesian_martingale_gap ---------------------------------------

// -- adaptive_inference.procedure_anytime_exclusion ---------------------------------------------

#[test]
fn the_published_anytime_bound_holds_at_the_stopping_time_and_has_the_closed_form_radius() {
    // Thompson sampling stopped by a posterior-probability rule over ten looks: the
    // time-uniform theorem bounds the exclusion probability at the stopping time by alpha.
    let declared = procedure(
        thompson_rule(),
        vec![1; 10],
        OutcomeObservation::COMPLETE,
        StoppingRule::PosteriorProbabilityBest { threshold: 0.85, prior: BetaPrior::UNIFORM },
        FinalSelection::NoSelection,
    );
    let alpha = 0.2;
    for truth in [[0.5, 0.5], [0.2, 0.8], [0.0, 1.0], [0.9, 0.1], [0.45, 0.55]] {
        let report = declared
            .report(
                &ProcedureReportRequest::AnytimeValid {
                    alpha,
                    tuning_samples: 5.0,
                    observed: Some(vec![3, 1, 0, 0]),
                    truth: Some(truth.to_vec()),
                },
                &ctx(),
            )
            .expect("the anytime report is published");
        antecedent::evidence_unit!("capability", "adaptive_inference.procedure_anytime_exclusion");
        let ProcedureReportBody::AnytimeValid { report: bounds, exclusion_probability } =
            &report.body
        else {
            panic!("an anytime body")
        };
        let value = exclusion_probability.expect("a truth was given");
        assert!(value <= alpha + 1e-12, "exclusion {value} at {truth:?} exceeds {alpha}");
        let bounds = bounds.as_ref().expect("bounds at the observed counts");
        close(bounds.alpha_per_cell, 0.1, 1e-12, "alpha per cell");
        assert_eq!((bounds.bounds[1].lower, bounds.bounds[1].upper), (0.0, 1.0));
        close(bounds.bounds[0].upper, (0.75 + radius(4.0, 0.1, 5.0)).min(1.0), 1e-15, "upper");
    }
}

// -- adaptive_inference.procedure_ordered_p_value -----------------------------------------------

// -- adaptive_inference.procedure_weighting_simulation ------------------------------------------

// -- adaptive_inference.procedure_repeated_measures ---------------------------------------------

// -- adaptive_inference.participant_family ------------------------------------------------------
