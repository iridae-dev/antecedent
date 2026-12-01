//! Engineering tests of the surface `posterior_boundaries_facade.rs` covers. `posterior_boundaries_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::cast_precision_loss, reason = "fixture counts are far below 2^52")]

use antecedent::analysis::posterior_boundaries::{
    SerialErrorModel, TemporalCurvePosteriorMeaning, TrajectoryRows,
    require_ordinary_temporal_curve_posterior, temporal_curve_posterior_meaning,
    trajectory_hazard_credible_interval, trajectory_survival_bootstrap,
};
use antecedent::prelude::ExecutionContext;

#[test]
fn unmodeled_serial_dependence_refuses_the_ordinary_curve_posterior_with_the_next_attempt() {
    let refused =
        require_ordinary_temporal_curve_posterior(SerialErrorModel::Unmodeled).unwrap_err();
    assert_eq!(refused.reason_code(), Some("distribution_meaning_mismatch"));
    let text = refused.to_string();
    assert!(text.contains("temporal_curve.ordinary_posterior_not_supported"), "{text}");
    assert!(text.contains("next attempt") && text.contains("autoregressive innovation law"));
    assert_eq!(
        temporal_curve_posterior_meaning(SerialErrorModel::Unmodeled),
        TemporalCurvePosteriorMeaning::TemperedGeneralized
    );
    assert!(
        require_ordinary_temporal_curve_posterior(SerialErrorModel::IndependentInnovations).is_ok()
    );
}

struct OnePeriod {
    treatment: Vec<bool>,
    event: Vec<bool>,
    at_risk: Vec<bool>,
    probability: Vec<f64>,
    censoring: Vec<f64>,
}

impl OnePeriod {
    fn new(subjects: usize) -> Self {
        // A deterministic low-discrepancy event draw, independent of the implementation.
        let draw = |i: usize| ((i as f64 + 1.0) * 0.618_033_988_749_895).fract();
        let treatment: Vec<bool> = (0..subjects).map(|i| i % 2 == 0).collect();
        let event =
            (0..subjects).map(|i| draw(i) < if treatment[i] { 0.25 } else { 0.40 }).collect();
        Self {
            treatment,
            event,
            at_risk: vec![true; subjects],
            probability: vec![0.5; subjects],
            censoring: vec![1.0; subjects],
        }
    }

    fn rows(&self) -> TrajectoryRows<'_> {
        TrajectoryRows {
            subjects: self.treatment.len(),
            periods: 1,
            treatment: &self.treatment,
            event: &self.event,
            at_risk: &self.at_risk,
            treatment_probability: &self.probability,
            censoring_weight: &self.censoring,
            minimum_probability: 0.2,
        }
    }

}

#[test]
fn trajectory_credible_interval_always_refuses_naming_the_missing_likelihood() {
    let data = OnePeriod::new(200);
    let refused = trajectory_hazard_credible_interval(&data.rows(), &[true], &[false]).unwrap_err();
    assert_eq!(refused.reason_code(), Some("route_not_supported"));
    let text = refused.to_string();
    assert!(text.contains("trajectory_survival.credible_interval_not_supported"), "{text}");
    assert!(text.contains("joint likelihood") && text.contains("g-formula"), "{text}");
    assert!(text.contains("next attempt"), "{text}");
    // Invalid trajectories are a data error, never the boundary.
    let invalid =
        trajectory_hazard_credible_interval(&data.rows(), &[false], &[false]).unwrap_err();
    assert_ne!(invalid.reason_code(), Some("not_supported"));
    // The replicate floor is a data error of the bootstrap.
    let few = trajectory_survival_bootstrap(
        &data.rows(),
        &[true],
        &[false],
        10,
        1,
        &ExecutionContext::for_tests(0),
    )
    .unwrap_err();
    assert!(few.to_string().contains("at least 199"), "{few}");
}
