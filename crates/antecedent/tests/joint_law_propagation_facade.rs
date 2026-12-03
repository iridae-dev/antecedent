//! Composition-aware uncertainty through the facade.
//!
//! Oracles: for a bivariate normal pair `E[XY] = rho s_x s_y + mu_x mu_y`
//! (checked inside a band set from the closed-form `Var(XY)` before the
//! draws are made); for an enumerated joint law the contrast variance is
//! `s_x^2 + s_y^2 - 2 cov`; for two uniform marginals on `m` atoms the
//! Makarov bounds of `P(X + Y <= 1)` are `0` and `1` up to `1/m`, and
//! `E[XY]` lies between the countermonotone `1/6` and comonotone `1/3`.

use antecedent::analysis::joint_law_propagation::{
    LinearDependence, MomentInput, PropagationDraws, ValueFunctional, alignment_identity,
    propagate_aligned_functional, propagate_aligned_linear, propagate_linear_moments,
};
use antecedent_contract::{InputRole, PropagationOperation, QuantityRole, ScientificQuantity};
use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn artifact(
    snapshot: &str,
    alignment: DrawAlignment,
    x: &[f64],
    y: &[f64],
) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &[quantity("x"), quantity("y")],
        alignment,
        DistributionProvenance {
            source_id: format!("study-{snapshot}"),
            provider_id: "engine".into(),
            rng_id: format!("splitmix-{snapshot}"),
            snapshot_id: snapshot.into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("identity");
    let mut draws = Vec::with_capacity(2 * x.len());
    for (a, b) in x.iter().zip(y) {
        draws.extend([*a, *b]);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [x.len(), 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .expect("artifact")
}

/// Draws of a correlated normal pair and the predeclared five-sigma band of
/// the mean of their product, from the closed-form variance of `XY`.
fn correlated_normals(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, f64) {
    let (mu_x, mu_y, s_x, s_y, rho) = (1.0, 2.0, 1.5, 0.5, 0.6);
    let mut rng = CausalRng::from_seed(seed);
    let (mut x, mut y) = (Vec::with_capacity(n), Vec::with_capacity(n));
    while x.len() < n {
        let u1 = 1.0 - rng.next_f64();
        let u2 = rng.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let (z1, z2) = (r * theta.cos(), r * theta.sin());
        x.push(mu_x + s_x * z1);
        y.push(mu_y + s_y * (rho * z1 + (1.0_f64 - rho * rho).sqrt() * z2));
    }
    let variance = mu_x * mu_x * s_y * s_y
        + mu_y * mu_y * s_x * s_x
        + 2.0 * mu_x * mu_y * rho * s_x * s_y
        + s_x * s_x * s_y * s_y * (1.0 + rho * rho);
    let band = 5.0 * (variance / n as f64).sqrt();
    (x, y, band)
}

#[test]
fn an_aligned_nonlinear_functional_matches_the_joint_moment_truth() {
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_aligned_functional");
    let n = 100_000;
    let (x, y, band) = correlated_normals(n, 20_240_917);
    let truth = 0.6 * 1.5 * 0.5 + 1.0 * 2.0;
    let joint = artifact("snap-joint", DrawAlignment::Joint, &x, &y);
    let dx = PropagationDraws::from_artifact_column("x", &joint, 0).expect("x");
    let dy = PropagationDraws::from_artifact_column("y", &joint, 1).expect("y");
    let claim = propagate_aligned_functional(
        PropagationOperation::Product,
        &dx,
        &dy,
        ValueFunctional::Product,
        &ctx(),
    )
    .expect("aligned product");
    let mean = claim.value("mean").expect("mean");
    assert!((mean - truth).abs() < band, "mean {mean} truth {truth} band {band}");
    assert_eq!(claim.route(), "aligned_joint_law");
    assert_eq!(claim.label(), "point_only");
    assert_eq!(claim.n_rows(), Some(n as u64));
    assert_eq!(claim.alignment_id(), Some(alignment_identity(&joint).expect("id").as_str()));
}

#[test]
fn a_covariance_aware_contrast_agrees_between_moments_and_aligned_draws() {
    antecedent::evidence_unit!("capability", "propagation_chain.joint_law_linear_moments");
    // Enumerated joint law, ten rows: (0,0) x1, (0,2) x4, (1,0) x3, (1,2) x2.
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (xv, yv, count) in [(0.0, 0.0, 1), (0.0, 2.0, 4), (1.0, 0.0, 3), (1.0, 2.0, 2)] {
        for _ in 0..count {
            x.push(xv);
            y.push(yv);
        }
    }
    // E[X] = 0.5, E[Y] = 1.2, Var X = 0.25, Var Y = 0.96, E[XY] = 0.4,
    // Cov = 0.4 - 0.6 = -0.2, Var(X - Y) = 0.25 + 0.96 + 0.4 = 1.61.
    let joint = artifact("snap-enum", DrawAlignment::Joint, &x, &y);
    let dx = PropagationDraws::from_artifact_column("x", &joint, 0).expect("x");
    let dy = PropagationDraws::from_artifact_column("y", &joint, 1).expect("y");
    let from_draws =
        propagate_aligned_linear(PropagationOperation::Contrast, (1.0, -1.0), &dx, &dy, &ctx())
            .expect("aligned contrast");
    assert!((from_draws.value("mean").expect("mean") - (0.5 - 1.2)).abs() < 1e-12);
    assert!((from_draws.value("variance").expect("var") - 1.61).abs() < 1e-12);
    assert!((from_draws.value("covariance").expect("cov") + 0.2).abs() < 1e-12);

    let inputs = [
        MomentInput {
            id: "x".into(),
            evidence_id: "snap-enum".into(),
            role: InputRole::Estimate,
            mean: 0.5,
        },
        MomentInput {
            id: "y".into(),
            evidence_id: "snap-enum".into(),
            role: InputRole::Estimate,
            mean: 1.2,
        },
    ];
    let from_moments = propagate_linear_moments(
        PropagationOperation::Contrast,
        &inputs,
        &[1.0, -1.0],
        &[0.25, -0.2, -0.2, 0.96],
        &LinearDependence::Covariance { id: "joint-enumeration".into() },
        &ctx(),
    )
    .expect("moments");
    assert!((from_moments.value("variance").expect("var") - 1.61).abs() < 1e-12);
    // The same inputs declared independent (shared evidence) are refused, and
    // an undeclared covariance with cross terms is not silently dropped.
    let error = propagate_linear_moments(
        PropagationOperation::Contrast,
        &inputs,
        &[1.0, -1.0],
        &[0.25, 0.0, 0.0, 0.96],
        &LinearDependence::DeclaredIndependent,
        &ctx(),
    )
    .expect_err("shared evidence");
    assert_eq!(error.code(), "evidence_double_counted");
    assert_eq!(
        error.details(),
        vec![
            antecedent_core::reason_details::joint_law_propagation::SHARED_EVIDENCE_DECLARED_INDEPENDENT
        ]
    );
}

/// An unweighted artifact of one coordinate `theta` whose draws are `draws`, under `meaning`.
fn single_coordinate(meaning: DistributionMeaningWire, draws: &[f64]) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        meaning,
        &[quantity("theta")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-posterior".into(),
            provider_id: "engine".into(),
            rng_id: "splitmix-posterior".into(),
            snapshot_id: "posterior".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("identity");
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [draws.len(), 1],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::NativeSupported,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws.to_vec(),
    )
    .expect("artifact")
}

/// The enumerated joint law `(X, Y) = (0, 0)` and `(1, 2)` with probability one half each:
/// `E[X] = 1/2`, `E[Y] = 1`, `Cov(X, Y) = 1/2`, `E[XY] = 1` and `P(Y > 1) = 1/2`.
#[test]
fn published_aligned_draw_moments_equal_the_enumerated_law() {
    antecedent::evidence_unit!("capability", "propagation_chain.aligned_draw_moments");
    let law = artifact("enumerated", DrawAlignment::Joint, &[0.0, 1.0], &[0.0, 2.0]);
    let moments = antecedent::analysis::joint_law_propagation::published_aligned_draw_moments(
        &law,
        (1, 1.0),
        &ctx(),
    )
    .unwrap();
    for (got, want) in moments.iter().zip([0.5, 1.0, 0.5, 1.0, 0.5]) {
        assert!((got - want).abs() < 1e-12, "{moments:?}");
    }
}

/// The type-7 equal-tailed interval of the posterior draws `{3, 1, 4, 0, 2}` at mass 1/2 has the
/// tails 1/4 and 3/4 of the sorted draws `0..4`, which sit at positions 1 and 3: `[1, 3]`.
#[test]
fn published_causal_functional_posterior_interval_is_the_hand_type_7_quantiles() {
    antecedent::evidence_unit!("capability", "propagation_chain.posterior_interval_aligned_draws");
    antecedent::evidence_unit!("capability", "propagation_chain.aligned_draw_moments");
    let posterior = single_coordinate(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &[3.0, 1.0, 4.0, 0.0, 2.0],
    );
    let (lower, upper) = antecedent::analysis::joint_law_propagation::published_posterior_interval(
        &posterior,
        0,
        0.5,
        &ctx(),
    )
    .unwrap();
    assert!((lower - 1.0).abs() < 1e-12 && (upper - 3.0).abs() < 1e-12, "[{lower}, {upper}]");
}

/// An interventional predictive law answers its own outcome threshold: with outcomes `X` in
/// `{0, 1}` and `Y` in `{0, 2}` of equal mass, `P(Y > 1) = P(X > 1/2) = 1/2`, `P(X > 1) = 0` and
/// `P(X > -1) = 1`; a parameter posterior's interval is the same hand quantile construction.
#[test]
fn published_meanings_answer_their_hand_thresholds_and_intervals() {
    antecedent::evidence_unit!("capability", "propagation_chain.posterior_interval_meaning");
    use antecedent::analysis::joint_law_propagation::{
        published_interventional_probability_above, published_posterior_interval,
    };
    antecedent::evidence_unit!("capability", "propagation_chain.interventional_probability_above");
    let law = artifact("enumerated", DrawAlignment::Joint, &[0.0, 1.0], &[0.0, 2.0]);
    for (column, threshold, want) in [(1, 1.0, 0.5), (0, 0.5, 0.5), (0, 1.0, 0.0), (0, -1.0, 1.0)] {
        let got =
            published_interventional_probability_above(&law, column, threshold, &ctx()).unwrap();
        assert!((got - want).abs() < 1e-12, "P(col {column} > {threshold}) = {got}");
    }
    let parameters =
        single_coordinate(DistributionMeaningWire::ParameterPosterior, &[3.0, 1.0, 4.0, 0.0, 2.0]);
    let (lower, upper) = published_posterior_interval(&parameters, 0, 0.5, &ctx()).unwrap();
    assert!((lower - 1.0).abs() < 1e-12 && (upper - 3.0).abs() < 1e-12, "[{lower}, {upper}]");
}
