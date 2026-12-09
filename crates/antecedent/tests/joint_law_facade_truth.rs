//! Joint-law propagation capabilities through `antecedent::analysis::joint_law_propagation`,
//! against the closed forms their kernel checks use, on the same numbers.
//!
//! * `propagation_chain.joint_law_mixture`: components N(0, 1) and N(4, 4) with weights 1/4 and 3/4:
//!   mean 3, within 1/4 + 3 = 3.25, between 1/4 * 9 + 3/4 * 1 = 3, and by the second-moment
//!   route E[X^2] - E[X]^2 = 15.25 - 9 = 6.25; weights that do not sum to one are refused.
//! * `propagation_chain.joint_law_dependence_envelope`: X with mean 1 and sd 2, Y with mean 3 and sd 1/2, rho in
//!   [-1/2, 1/2]: E[XY] = 3 + rho in [2.5, 3.5], Var(X - Y) = 4.25 - 2 rho in [3.25, 5.25].
//! * `propagation_chain.joint_law_exceedance`: 90 of 100 aligned rows above the threshold 0: probability
//!   0.9, adjusted-proportion standard error (90 + z^2/2) / (100 + z^2) -> 0.031284, band
//!   z * se, verdicts act / unresolved / withhold at cutoffs 0.5 / 0.9 / 0.99.
//! * `propagation_chain.joint_law_composed_interval`: the contrast of effects with means 5 and 2 and covariance
//!   [[4, 3], [3, 9]]: mean 3 and variance 4 + 9 - 6 = 7, and the normal-approximation 95%
//!   interval 3 -+ 1.959964 sqrt(7).
//! * `propagation_chain.joint_distribution_moments`: the two-point law (X, Y) = (0, 0) or (1, 2) with probability
//!   1/2 each, consumed through `consume_joint_distribution`: means 1/2 and 1, covariance 1/2,
//!   E[XY] = 1, and independent marginals refuse the dependence.
//!
//! These routes return plain claims without a unit id, so each test declares the unit it
//! executes and asserts about.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::joint_law_propagation::consume_joint_distribution_in;
use antecedent::analysis::joint_law_propagation::{
    CorrelationRangeSummary, ExceedanceQuery, LinearDependence, MixtureComponent, MomentInput,
    PropagationDraws, ValueFunctional, propagate_composed_exceedance, propagate_correlation_range,
    propagate_linear_moments_spread, propagate_mixture,
};
use antecedent_contract::{InputRole, PropagationOperation, QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

const Z975: f64 = 1.959_963_984_540_054;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn component(id: &str, weight: f64, mean: f64, variance: f64) -> MixtureComponent {
    MixtureComponent {
        id: id.into(),
        evidence_id: format!("snapshot-{id}"),
        weight,
        mean,
        variance,
    }
}

#[test]
fn known_weight_mixture_facade_matches_the_law_of_total_variance() {
    let claim = propagate_mixture(
        &[component("a", 0.25, 0.0, 1.0), component("b", 0.75, 4.0, 4.0)],
        &ctx(),
    )
    .expect("mixture");
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_mixture");
    assert!((claim.value("mean").expect("mean") - 3.0).abs() < 1e-15);
    assert!((claim.value("within").expect("within") - (0.25 + 3.0)).abs() < 1e-15);
    assert!((claim.value("between").expect("between") - (0.25 * 9.0 + 0.75 * 1.0)).abs() < 1e-14);
    // Second moment route: E[X^2] = 0.25 (1) + 0.75 (4 + 16) = 15.25.
    assert!((claim.value("variance").expect("variance") - (15.25 - 9.0)).abs() < 1e-13);
    // Weights that are not a probability vector are refused.
    assert!(
        propagate_mixture(&[component("a", 0.5, 0.0, 1.0), component("b", 0.4, 1.0, 1.0)], &ctx())
            .is_err()
    );
}

#[test]
fn correlation_range_facade_endpoints_are_the_closed_form() {
    let summary =
        CorrelationRangeSummary { x_mean: 1.0, x_sd: 2.0, y_mean: 3.0, y_sd: 0.5, a: 1.0, b: -1.0 };
    let claim = propagate_correlation_range(
        PropagationOperation::Contrast,
        ("x", "snapshot-x"),
        ("y", "snapshot-y"),
        summary,
        -0.5,
        0.5,
        &ctx(),
    )
    .expect("range");
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_dependence_envelope");
    assert_eq!(claim.label(), "assumption_range");
    // E[XY] = rho * 2 * 0.5 + 1 * 3.
    assert!((claim.value("product_moment_lower").expect("lower") - (3.0 - 0.5)).abs() < 1e-15);
    assert!((claim.value("product_moment_upper").expect("upper") - (3.0 + 0.5)).abs() < 1e-15);
    // Var(X - Y) = 4 + 0.25 - 2 rho 1.
    assert!((claim.value("linear_variance_lower").expect("lower") - (4.25 - 1.0)).abs() < 1e-15);
    assert!((claim.value("linear_variance_upper").expect("upper") - (4.25 + 1.0)).abs() < 1e-15);
    // A degenerate range is refused.
    let degenerate =
        CorrelationRangeSummary { x_mean: 1.0, x_sd: 2.0, y_mean: 3.0, y_sd: 0.5, a: 1.0, b: 1.0 };
    assert!(
        propagate_correlation_range(
            PropagationOperation::Sum,
            ("x", "snapshot-x"),
            ("y", "snapshot-y"),
            degenerate,
            0.2,
            0.2,
            &ctx(),
        )
        .is_err()
    );
}

/// 90 of 100 aligned rows of `x * y` above 0: `x` is 1 on 90 rows and -1 on 10, `y` is 1.
fn exceedance_pair() -> (PropagationDraws, PropagationDraws) {
    let mut x = vec![1.0; 90];
    x.extend(vec![-1.0; 10]);
    (
        PropagationDraws::aligned("x", "snapshot-joint", "joint-rows", x),
        PropagationDraws::aligned("y", "snapshot-joint", "joint-rows", vec![1.0; 100]),
    )
}

#[test]
fn composed_exceedance_facade_reports_the_monte_carlo_band_and_verdicts() {
    let (x, y) = exceedance_pair();
    let decide = |cutoff: f64| {
        propagate_composed_exceedance(
            PropagationOperation::Product,
            &x,
            &y,
            ValueFunctional::Product,
            ExceedanceQuery { threshold: 0.0, cutoff, band_level: 0.95 },
            &ctx(),
        )
        .expect("exceedance")
    };
    let claim = decide(0.5);
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_exceedance");
    let probability = claim.value("probability").expect("probability");
    let se = claim.value("standard_error").expect("standard error");
    assert!((probability - 0.9).abs() < 1e-15);
    // Adjusted proportion (90 + 1.9207) / (100 + 3.8415) -> se 0.031284.
    assert!((se - 0.031_284).abs() < 1e-5, "{se}");
    assert!((claim.value("band").expect("band") - 1.959_964 * se).abs() < 1e-8);
    assert_eq!(claim.verdict(), Some("act"));
    for (cutoff, expected) in [(0.5, "act"), (0.9, "unresolved"), (0.99, "withhold")] {
        assert_eq!(decide(cutoff).verdict(), Some(expected), "cutoff {cutoff}");
    }
}

#[test]
fn composed_interval_facade_normal_bounds_follow_the_closed_form_contrast_variance() {
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_composed_interval_check");
    let inputs = [
        MomentInput {
            id: "effect_a".into(),
            evidence_id: "snapshot_1".into(),
            role: InputRole::Estimate,
            mean: 5.0,
        },
        MomentInput {
            id: "effect_b".into(),
            evidence_id: "snapshot_1".into(),
            role: InputRole::Estimate,
            mean: 2.0,
        },
    ];
    let claim = propagate_linear_moments_spread(
        PropagationOperation::Contrast,
        &inputs,
        &[1.0, -1.0],
        &[4.0, 3.0, 3.0, 9.0],
        &LinearDependence::Covariance { id: "cov_ab".into() },
        &ctx(),
    )
    .expect("spread");
    // Var(A - B) = 4 + 9 - 2 * 3 = 7 at mean 5 - 2 = 3.
    assert!((claim.value("mean").expect("mean") - 3.0).abs() < 1e-15);
    assert!((claim.value("variance").expect("variance") - 7.0).abs() < 1e-12);
    let interval = claim
        .check_composed_interval_in(
            "normal_approximation",
            200,
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("interval");
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_composed_interval");
    assert!((interval.nominal_level() - 0.95).abs() < 1e-12);
    let half = Z975 * 7.0_f64.sqrt();
    let (lower, upper) = interval.bounds().expect("normal-approximation bounds");
    assert!((lower - (3.0 - half)).abs() < 1e-6, "lower {lower}");
    assert!((upper - (3.0 + half)).abs() < 1e-6, "upper {upper}");
}

fn two_point_identity(alignment: DrawAlignment) -> DistributionIdentity {
    let quantities = ["x", "y"].map(|name| ScientificQuantity {
        variable_id: format!("schema:{name}"),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    });
    DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        alignment,
        DistributionProvenance {
            source_id: "study".into(),
            provider_id: "provider".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("identity")
}

fn two_point_bytes(identity: DistributionIdentity) -> Vec<u8> {
    // Rows (draw axis) of (X, Y): (0, 0) and (1, 2), each with probability one half.
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.0, 0.0, 1.0, 2.0],
    )
    .expect("artifact")
    .to_bytes("joint-fixture")
    .expect("bytes")
}

#[test]
fn joint_consumption_facade_matches_the_enumerated_two_point_law() {
    let expected = two_point_identity(DrawAlignment::Joint);
    let loaded = consume_joint_distribution_in(
        &two_point_bytes(expected.clone()),
        &expected,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("consume");
    antecedent::evidence_unit!("capability", "propagation_chain.joint_distribution_moments");
    // Hand values from the law: E[X] = 1/2, E[Y] = 1, E[XY] = 1/2 (0) + 1/2 (2) = 1,
    // Cov = 1 - 1/2 = 1/2.
    assert!((loaded.mean(0).expect("mean x") - 0.5).abs() < 1e-12);
    assert!((loaded.mean(1).expect("mean y") - 1.0).abs() < 1e-12);
    assert!((loaded.covariance(0, 1).expect("cov") - 0.5).abs() < 1e-12);
    assert!((loaded.joint_expectation(0, 1, |x, y| x * y).expect("exy") - 1.0).abs() < 1e-12);

    // A consumer whose own identity differs (here: marginals instead of one joint draw
    // realization) refuses the bytes.
    let marginals = two_point_identity(DrawAlignment::IndependentMarginals);
    assert!(
        consume_joint_distribution_in(
            &two_point_bytes(expected),
            &marginals,
            &antecedent_core::ExecutionContext::for_tests(0)
        )
        .is_err()
    );

    // Independent marginals supply the means but never the dependence.
    let bytes = two_point_bytes(marginals.clone());
    let artifact = consume_joint_distribution_in(
        &bytes,
        &marginals,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("marginals");
    assert!((artifact.mean(0).expect("mean") - 0.5).abs() < 1e-12);
    assert!(artifact.covariance(0, 1).is_err());
    assert!(artifact.joint_expectation(0, 1, |x, y| x * y).is_err());
}
