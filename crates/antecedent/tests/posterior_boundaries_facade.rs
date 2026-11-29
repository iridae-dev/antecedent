//! The typed boundaries of two posteriors without a same-target counterpart, through the
//! facade.
//!
//! * The temporal response-curve posterior is tempered and generalized; an ordinary posterior
//!   of a joint law of the series is refused unless independent innovations are attested.
//! * A trajectory survival contrast under a prescribed regime has a subject-bootstrap interval
//!   conditional on the supplied weights, whose width is checked against the independent
//!   two-sample binomial standard error, and no credible interval: that needs a joint
//!   likelihood the weights do not supply.
//!
//! Every refusal carries a registered reason code (`route_not_supported` or `distribution_meaning_mismatch`), the missing premise and the
//! next attempt.
#![allow(clippy::cast_precision_loss, reason = "fixture counts are far below 2^52")]

use antecedent::analysis::posterior_boundaries::{
    SerialErrorModel, TemporalCurvePosteriorMeaning, TrajectoryRows,
    require_ordinary_temporal_curve_posterior, temporal_curve_posterior_meaning,
    trajectory_hazard_credible_interval, trajectory_survival_bootstrap,
    trajectory_survival_contrast,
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

    fn share(&self, arm: bool) -> (f64, f64) {
        let members = self.treatment.iter().filter(|value| **value == arm).count() as f64;
        let events = self
            .treatment
            .iter()
            .zip(&self.event)
            .filter(|(value, hit)| **value == arm && **hit)
            .count() as f64;
        (members, events / members)
    }
}

#[test]
fn trajectory_bootstrap_interval_matches_the_binomial_standard_error() {
    let data = OnePeriod::new(600);
    let intervals = trajectory_survival_bootstrap(
        &data.rows(),
        &[true],
        &[false],
        999,
        17,
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    let (n1, p1) = data.share(true);
    let (n0, p0) = data.share(false);
    let standard_error = (p1 * (1.0 - p1) / n1 + p0 * (1.0 - p0) / n0).sqrt();
    let point = trajectory_survival_contrast(&data.rows(), &[true], &[false]).unwrap();
    assert!((point.survival_difference - ((1.0 - p1) - (1.0 - p0))).abs() < 1e-12);
    let [lower, upper] = intervals.survival_difference;
    assert!(lower < point.survival_difference && point.survival_difference < upper);
    let reference = 2.0 * 1.959_964 * standard_error;
    assert!(((upper - lower) / reference - 1.0).abs() < 0.15, "{lower} {upper} {reference}");
    assert_eq!(intervals.replicates_requested, 999);
    assert!(intervals.replicates_ok >= 899);
    assert_eq!(intervals.restricted_mean_difference.map(f64::to_bits), [0.0_f64.to_bits(); 2]);
}

#[test]
fn trajectory_bootstrap_contains_the_hand_weighted_two_period_contrasts() {
    // Four histories per regime, repeated to give a stable risk set in each resample.
    // In the active arm the first hazard is 1/4 and the second is 2/4 after weighting.
    // In the control arm the first hazard is 2/4 and the second is zero.
    let active = [true, false];
    let control = [false, true];
    let pattern = [
        (active, [true, false], [true, false], [1.0, 1.0]),
        (active, [false, true], [true, true], [1.0, 2.0]),
        (active, [false, false], [true, true], [1.0, 1.0]),
        (active, [false, false], [true, true], [1.0, 1.0]),
        (control, [true, false], [true, false], [1.0, 1.0]),
        (control, [true, false], [true, false], [1.0, 1.0]),
        (control, [false, false], [true, true], [1.0, 1.0]),
        (control, [false, false], [true, true], [1.0, 1.0]),
    ];
    let mut data = OnePeriod {
        treatment: Vec::new(),
        event: Vec::new(),
        at_risk: Vec::new(),
        probability: vec![0.5; 1600],
        censoring: Vec::new(),
    };
    for (treatment, event, at_risk, censoring) in pattern.into_iter().cycle().take(800) {
        data.treatment.extend(treatment);
        data.event.extend(event);
        data.at_risk.extend(at_risk);
        data.censoring.extend(censoring);
    }
    let rows = TrajectoryRows { subjects: 800, periods: 2, ..data.rows() };
    let point = trajectory_survival_contrast(&rows, &active, &control).unwrap();
    let expected = [-0.125, 0.25];
    assert!((point.survival_difference - expected[0]).abs() < 1e-12);
    assert!((point.restricted_mean_difference - expected[1]).abs() < 1e-12);
    let intervals = trajectory_survival_bootstrap(
        &rows,
        &active,
        &control,
        999,
        17,
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    for (truth, [lower, upper]) in expected
        .into_iter()
        .zip([intervals.survival_difference, intervals.restricted_mean_difference])
    {
        assert!(lower < truth && truth < upper, "{lower} < {truth} < {upper}");
    }
    assert_eq!(intervals.replicates_ok, 999);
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
