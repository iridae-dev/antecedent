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

// -- propagation_chain.adaptive_live_bayesian_posterior ------------------------------------------------------

// -- propagation_chain.adaptive_live_stopping ---------------------------------------------

// -- propagation_chain.adaptive_live_weighting ------------------------------------------------------

// -- propagation_chain.adaptive_live_repeated_measures_weighting ---------------------------------------------

// -- propagation_chain.adaptive_live_confidence_sequence --------------------------------------------------

/// The mixture-Hoeffding radius of the `[0, 1]` mean, `0.5 sqrt((m + n0) ln((m + n0) /
/// (n0 alpha^2))) / m`.
fn radius(count: f64, alpha: f64, tuning: f64) -> f64 {
    0.5 * ((count + tuning) * ((count + tuning) / (tuning * alpha * alpha)).ln()).sqrt() / count
}

// -- propagation_chain.adaptive_live_group_sequential --------------------------------------------------------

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

// -- propagation_chain.adaptive_procedure_law -----------------------------------------------------------

// -- propagation_chain.adaptive_decision_report -----------------------------------------------

// -- propagation_chain.adaptive_bayesian_martingale_gap ---------------------------------------

// -- propagation_chain.adaptive_anytime_exclusion ---------------------------------------------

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
        antecedent::evidence_unit!("capability", "propagation_chain.adaptive_anytime_exclusion");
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

// -- propagation_chain.adaptive_ordered_p_value -----------------------------------------------

// -- propagation_chain.adaptive_weighting_simulation ------------------------------------------

// -- propagation_chain.adaptive_repeated_measures ---------------------------------------------

// -- propagation_chain.adaptive_participant_procedure ------------------------------------------------------

#[test]
fn anytime_report_keeps_optional_truth_and_observation_separate() {
    let declared = procedure(
        thompson_rule(),
        vec![1; 10],
        OutcomeObservation::COMPLETE,
        StoppingRule::PosteriorProbabilityBest { threshold: 0.85, prior: BetaPrior::UNIFORM },
        FinalSelection::NoSelection,
    );
    for truth in [None, Some(vec![0.2, 0.8]), Some(vec![0.8, 0.2])] {
        for observed in [None, Some(vec![3, 1, 0, 0])] {
            let has_truth = truth.is_some();
            let has_observed = observed.is_some();
            let request = ProcedureReportRequest::AnytimeValid {
                alpha: 0.2,
                tuning_samples: 5.0,
                observed,
                truth: truth.clone(),
            };
            let result = declared.report(&request, &ctx()).unwrap();
            let ProcedureReportBody::AnytimeValid { report, exclusion_probability } = result.body
            else {
                panic!("anytime report")
            };
            assert_eq!(report.is_some(), has_observed, "adaptive_observed_option");
            assert_eq!(exclusion_probability.is_some(), has_truth, "adaptive_truth_option");
        }
    }
    let bad = ProcedureReportRequest::AnytimeValid {
        alpha: 0.2,
        tuning_samples: 5.0,
        observed: None,
        truth: Some(vec![0.2]),
    };
    assert!(declared.report(&bad, &ctx()).is_err(), "adaptive_truth_shape_refusal");
}
