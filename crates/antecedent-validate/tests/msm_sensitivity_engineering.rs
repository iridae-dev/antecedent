//! Engineering tests of the surface `msm_sensitivity.rs` covers. `msm_sensitivity.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#![allow(clippy::float_cmp, reason = "exact grid endpoints and identical computations")]

use antecedent_estimate::posterior_mean::{
    DirichletNamespace, PosteriorRequest, dirichlet_supported_mean,
};
use antecedent_validate::msm_sensitivity::{
    MSM_SAMPLING_STATEMENT, MsmOutcomeLaw, MsmStratum, MsmTippingDirection, msm_ate_bounds_at,
    msm_ate_sensitivity, msm_dirichlet_posterior,
};
use antecedent_validate::{MsmSensitivityError, MsmSensitivitySpec, TippingStatus};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} vs {expected}");
}

fn binary(rate: f64) -> MsmOutcomeLaw {
    MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] }
}

fn stratum(mass: f64, propensity: f64, r1: f64, r0: f64) -> MsmStratum {
    MsmStratum { mass, propensity, treated: binary(r1), control: binary(r0) }
}

fn two_strata() -> Vec<MsmStratum> {
    vec![stratum(0.5, 0.5, 0.8, 0.4), stratum(0.5, 0.25, 0.5, 0.3)]
}

fn refusal(error: &MsmSensitivityError) -> (&'static str, &'static str) {
    (error.reason_code(), error.detail())
}

#[test]
fn msm_lambda_one_is_the_stratified_identified_value() {
    let result = msm_ate_sensitivity(&two_strata(), &MsmSensitivitySpec::new(3.0)).unwrap();
    close(result.identified, 0.3, 1e-12);
    let first = result.grid[0];
    assert_eq!(first.lambda, 1.0);
    assert_eq!(first.lower, first.upper);
    assert_eq!(first.lower, result.identified);
    close(first.lower, 0.5 * 0.4 + 0.5 * 0.2, 1e-12);
    let last = result.grid.last().unwrap();
    assert_eq!(last.lambda, 3.0);
    assert_eq!(result.grid.len(), 17);
}

#[test]
fn msm_three_atom_fractional_split_matches_the_hand_derivation() {
    let law =
        || MsmOutcomeLaw { values: vec![2.0, 0.0, 1.0], probabilities: vec![0.25, 0.25, 0.5] };
    let strata = vec![MsmStratum { mass: 1.0, propensity: 0.5, treated: law(), control: law() }];
    let two = msm_ate_bounds_at(&strata, 2.0).unwrap();
    close(two.lower, -0.375, 1e-12);
    close(two.upper, 0.375, 1e-12);
    let three = msm_ate_bounds_at(&strata, 3.0).unwrap();
    close(three.lower, -2.0 / 3.0, 1e-12);
    close(three.upper, 2.0 / 3.0, 1e-12);
    let one = msm_ate_bounds_at(&strata, 1.0).unwrap();
    close(one.lower, 0.0, 1e-12);
    close(one.upper, 0.0, 1e-12);
}

#[test]
fn msm_tipping_lambda_for_a_zero_threshold_matches_the_closed_form() {
    let mut spec = MsmSensitivitySpec::new(4.0).with_threshold(0.0);
    spec.tolerance = 1e-12;
    let result = msm_ate_sensitivity(&two_strata(), &spec).unwrap();
    let tipping = result.tipping.unwrap();
    assert_eq!(tipping.direction, MsmTippingDirection::LowerBoundFalls);
    assert_eq!(tipping.status, TippingStatus::Bracketed);
    assert!(tipping.bracketed);
    assert_eq!(tipping.tolerance, 1e-12);
    let bracket = tipping.bracket.unwrap();
    let star = (2.0 + 193.0_f64.sqrt()) / 7.0;
    assert!(bracket.upper - bracket.lower <= 1e-12);
    assert!(bracket.lower - 1e-9 <= star && star <= bracket.upper + 1e-9);
    // The bracket is certified: not reached at its lower end, reached at its upper end.
    assert!(msm_ate_bounds_at(&two_strata(), bracket.lower).unwrap().lower > 0.0);
    assert!(msm_ate_bounds_at(&two_strata(), bracket.upper).unwrap().lower <= 0.0);
}

#[test]
fn msm_upper_tipping_origin_and_unreached_statuses() {
    // Identified 0.3 below 0.5: the upper bound rises to it.
    let spec = MsmSensitivitySpec::new(4.0).with_threshold(0.5);
    let tipping = msm_ate_sensitivity(&two_strata(), &spec).unwrap().tipping.unwrap();
    assert_eq!(tipping.direction, MsmTippingDirection::UpperBoundRises);
    assert!(tipping.bracketed);
    let bracket = tipping.bracket.unwrap();
    assert!(msm_ate_bounds_at(&two_strata(), bracket.lower).unwrap().upper < 0.5);
    assert!(msm_ate_bounds_at(&two_strata(), bracket.upper).unwrap().upper >= 0.5);
    // Threshold equal to the identified value is reached at the origin.
    let identified = msm_ate_bounds_at(&two_strata(), 1.0).unwrap().lower;
    close(identified, 0.3, 1e-12);
    let origin = MsmSensitivitySpec::new(2.0).with_threshold(identified);
    let tipping = msm_ate_sensitivity(&two_strata(), &origin).unwrap().tipping.unwrap();
    assert_eq!(tipping.status, TippingStatus::ReachedAtOrigin);
    assert!(!tipping.bracketed);
    // At Lambda 2 the lower bound is 0.04375, so -10 is never reached.
    let far = MsmSensitivitySpec::new(2.0).with_threshold(-10.0);
    let tipping = msm_ate_sensitivity(&two_strata(), &far).unwrap().tipping.unwrap();
    assert_eq!(tipping.status, TippingStatus::NotReachedInBox);
    assert!(!tipping.bracketed);
    assert!(tipping.bracket.is_none());
    // No threshold, no tipping point.
    assert!(
        msm_ate_sensitivity(&two_strata(), &MsmSensitivitySpec::new(2.0))
            .unwrap()
            .tipping
            .is_none()
    );
}

#[test]
fn msm_bounds_widen_with_lambda() {
    let mut spec = MsmSensitivitySpec::new(8.0);
    spec.grid_points = 33;
    let result = msm_ate_sensitivity(&two_strata(), &spec).unwrap();
    for pair in result.grid.windows(2) {
        assert!(pair[1].lambda > pair[0].lambda);
        assert!(pair[1].lower <= pair[0].lower + 1e-12, "lower must not rise");
        assert!(pair[1].upper >= pair[0].upper - 1e-12, "upper must not fall");
    }
    for point in &result.grid {
        assert!(
            point.lower <= result.identified + 1e-12 && result.identified <= point.upper + 1e-12
        );
    }
}

#[test]
fn msm_refuses_lambda_below_one() {
    let error = msm_ate_bounds_at(&two_strata(), 0.5).unwrap_err();
    assert_eq!(
        refusal(&error),
        ("invalid_argument", antecedent_core::reason_details::msm_sensitivity::LAMBDA_BELOW_ONE)
    );
    let error = msm_ate_sensitivity(&two_strata(), &MsmSensitivitySpec::new(0.9)).unwrap_err();
    assert_eq!(
        refusal(&error),
        ("invalid_argument", antecedent_core::reason_details::msm_sensitivity::LAMBDA_BELOW_ONE)
    );
    let error = msm_ate_sensitivity(&two_strata(), &MsmSensitivitySpec::new(1.0)).unwrap_err();
    assert_eq!(
        refusal(&error),
        ("invalid_argument", antecedent_core::reason_details::msm_sensitivity::LAMBDA_RANGE_EMPTY)
    );
    let error = msm_ate_bounds_at(&two_strata(), f64::NAN).unwrap_err();
    assert_eq!(error.detail(), antecedent_core::reason_details::msm_sensitivity::LAMBDA_BELOW_ONE);
}

#[test]
fn msm_refuses_propensities_on_the_boundary() {
    for propensity in [0.0, 1.0, -0.1, 1.2, f64::NAN] {
        let strata = vec![stratum(0.5, 0.5, 0.8, 0.4), stratum(0.5, propensity, 0.5, 0.3)];
        let error = msm_ate_bounds_at(&strata, 2.0).unwrap_err();
        assert_eq!(
            refusal(&error),
            ("route_not_supported", antecedent_core::reason_details::msm_sensitivity::POSITIVITY)
        );
    }
}

#[test]
fn msm_refuses_malformed_inputs_and_sampling_composition() {
    let mut strata = two_strata();
    strata[0].mass = 0.6;
    let error = msm_ate_bounds_at(&strata, 2.0).unwrap_err();
    assert_eq!(
        refusal(&error),
        ("invalid_argument", antecedent_core::reason_details::msm_sensitivity::STRATUM_MASS)
    );
    let mut strata = two_strata();
    strata[1].treated.probabilities = vec![0.5, 0.6];
    let error = msm_ate_bounds_at(&strata, 2.0).unwrap_err();
    assert_eq!(
        refusal(&error),
        ("invalid_argument", antecedent_core::reason_details::msm_sensitivity::OUTCOME_LAW)
    );
    let mut strata = two_strata();
    strata[1].control.values = vec![f64::INFINITY, 1.0];
    assert_eq!(
        msm_ate_bounds_at(&strata, 2.0).unwrap_err().detail(),
        antecedent_core::reason_details::msm_sensitivity::OUTCOME_LAW
    );
    let error = msm_ate_bounds_at(&[], 2.0).unwrap_err();
    assert_eq!(
        refusal(&error),
        ("route_not_supported", antecedent_core::reason_details::msm_sensitivity::BOUNDS_EXCEEDED)
    );

    let mut spec = MsmSensitivitySpec::new(2.0);
    spec.sampling_composition = Some("percentile_bootstrap_of_bounds".into());
    let error = msm_ate_sensitivity(&two_strata(), &spec).unwrap_err();
    assert_eq!(
        refusal(&error),
        (
            "route_not_supported",
            antecedent_core::reason_details::msm_sensitivity::COMPOSITION_NOT_SUPPORTED
        )
    );
    let mut spec = MsmSensitivitySpec::new(2.0);
    spec.grid_points = 1;
    assert_eq!(
        msm_ate_sensitivity(&two_strata(), &spec).unwrap_err().detail(),
        antecedent_core::reason_details::msm_sensitivity::BOUNDS_EXCEEDED
    );
    let mut spec = MsmSensitivitySpec::new(2.0);
    spec.tolerance = 0.5;
    assert_eq!(
        msm_ate_sensitivity(&two_strata(), &spec).unwrap_err().detail(),
        antecedent_core::reason_details::msm_sensitivity::INVALID_TOLERANCE
    );
    let spec = MsmSensitivitySpec::new(2.0).with_threshold(f64::NAN);
    assert_eq!(
        msm_ate_sensitivity(&two_strata(), &spec).unwrap_err().detail(),
        antecedent_core::reason_details::msm_sensitivity::INVALID_THRESHOLD
    );
}

#[test]
fn msm_is_invariant_to_stratum_order() {
    let forward = two_strata();
    let mut reversed = two_strata();
    reversed.reverse();
    let spec = MsmSensitivitySpec::new(4.0).with_threshold(0.0);
    let a = msm_ate_sensitivity(&forward, &spec).unwrap();
    let b = msm_ate_sensitivity(&reversed, &spec).unwrap();
    close(a.identified, b.identified, 1e-12);
    for (x, y) in a.grid.iter().zip(&b.grid) {
        close(x.lower, y.lower, 1e-12);
        close(x.upper, y.upper, 1e-12);
    }
    let (ta, tb) = (a.tipping.unwrap().bracket.unwrap(), b.tipping.unwrap().bracket.unwrap());
    close(ta.lower, tb.lower, 1e-8);
}

#[test]
fn msm_keeps_the_assumption_range_distinct_from_sampling() {
    let result = msm_ate_sensitivity(&two_strata(), &MsmSensitivitySpec::new(2.0)).unwrap();
    assert_eq!(result.inference_claim, "assumption_range");
    assert_eq!(result.uncertainty.sampling_interval, "sampling interval: not reported");
    assert_eq!(result.uncertainty.sampling_interval, MSM_SAMPLING_STATEMENT);
    assert_eq!(result.uncertainty.reason_code, "uncertainty_representation_insufficient");
    assert_eq!(
        result.uncertainty.detail,
        antecedent_core::reason_details::msm_sensitivity::NO_INTERVAL_METHOD
    );
    assert!(result.normalization.contains("not Hajek"));
}

#[test]
fn msm_posterior_mean_stays_at_the_identified_ate() {
    let strata = two_strata();
    let echoed = msm_ate_sensitivity(&strata, &MsmSensitivitySpec::new(2.0)).unwrap();
    assert_eq!(echoed.laws, strata);
    let mean =
        msm_dirichlet_posterior(&strata, PosteriorRequest::IndependentNormal { scale: 1.0e-8 })
            .unwrap();
    close(mean, 0.3, 1e-5);
    let degenerate = vec![MsmStratum {
        mass: 1.0,
        propensity: 0.5,
        treated: MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![0.0, 1.0] },
        control: MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0, 0.0] },
    }];
    let pinned =
        msm_dirichlet_posterior(&degenerate, PosteriorRequest::IndependentNormal { scale: 1.0 })
            .unwrap();
    close(pinned, 1.0, 1e-12);
}

#[test]
fn msm_posterior_refuses_a_mapped_prior() {
    let err =
        msm_dirichlet_posterior(&two_strata(), PosteriorRequest::MappedCoefficient).unwrap_err();
    let antecedent_estimate::EstimationError::Refused { message, .. } = err else {
        panic!("expected a refusal");
    };
    assert!(
        message.contains(antecedent_core::reason_details::msm_posterior::MAPPED_PRIOR),
        "{message}"
    );
}

#[test]
fn msm_posterior_consumer_replays_the_dirichlet_laws() {
    let request = PosteriorRequest::IndependentNormal { scale: 1.0 };
    let produced = msm_dirichlet_posterior(&two_strata(), request).unwrap();
    let masses = dirichlet_supported_mean(&[0.5, 0.5], request, DirichletNamespace::Msm).unwrap();
    let mut updated = two_strata();
    for (stratum, mass) in updated.iter_mut().zip(masses) {
        stratum.mass = mass;
        stratum.treated.probabilities = dirichlet_supported_mean(
            &stratum.treated.probabilities,
            request,
            DirichletNamespace::Msm,
        )
        .unwrap();
        stratum.control.probabilities = dirichlet_supported_mean(
            &stratum.control.probabilities,
            request,
            DirichletNamespace::Msm,
        )
        .unwrap();
    }
    let point = msm_ate_bounds_at(&updated, 1.0).unwrap();
    close(produced, point.lower, 1e-12);
    close(point.lower, point.upper, 1e-12);
    let kept = dirichlet_supported_mean(&[0.0, 1.0], request, DirichletNamespace::Msm).unwrap();
    assert_eq!(kept, vec![0.0, 1.0]);
}
