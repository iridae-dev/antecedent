//! Exact heterogeneous-design Gaussian transfer and independent replay.

use antecedent::inference::{MappedTransferSpec, mapped_posterior_transfer_with};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_prob::{
    BayesDesignRef, BayesFitOptions, GaussianCoefficientPrior, LaplaceWorkspace, PriorSet,
    PriorSpec, fit_conjugate_gaussian,
};

fn quantity(id: &str, functional: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: id.into(),
        variable_name: id.into(),
        role: QuantityRole::Covariate,
        units: "dimensionless".into(),
        population_id: "population-1".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn identity() -> DistributionIdentity {
    DistributionIdentity::new(
        DistributionMeaningWire::ParameterPosterior,
        &[
            quantity("source:x", "coefficient"),
            quantity("source:y", "coefficient"),
            quantity("source:sigma2", "residual_variance"),
        ],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "batch-a".into(),
            provider_id: "conjugate-gaussian".into(),
            rng_id: "deterministic-exact-quadrature".into(),
            snapshot_id: "batch-a-snapshot".into(),
            causal_contract_id: "fixed-gaussian-contract".into(),
        },
    )
    .unwrap()
}

fn targets() -> Vec<ScientificQuantityWire> {
    [quantity("target:y", "coefficient"), quantity("target:x", "coefficient")]
        .iter()
        .map(ScientificQuantityWire::from)
        .collect()
}

fn baseline(sigma2: f64) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(2, 1.0)));
    prior.push(PriorSpec::KnownResidualVariance(sigma2));
    prior
}

fn exact_source() -> DistributionArtifact {
    // Batch A: x=(1,1), y=1, prior N(0,I), sigma²=1. Exact posterior:
    // mean=(1/3,1/3), covariance=[[2,-1],[-1,2]]/3.
    // Four symmetric quadrature draws have precisely those population moments.
    let mx = 1.0 / 3.0;
    let my = 1.0 / 3.0;
    let a = (4.0_f64 / 3.0).sqrt();
    let b = -(1.0_f64 / 3.0).sqrt();
    let c = 1.0_f64;
    let draws = vec![mx + a, my + b, 1.0, mx - a, my - b, 1.0, mx, my + c, 1.0, mx, my - c, 1.0];
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity: identity(),
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 3],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::PointOnly,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

fn transfer(
    bytes: &[u8],
    expected_source: &DistributionIdentity,
    source_to_target: &[(String, String)],
    target_quantities: &[ScientificQuantityWire],
    target_snapshot_id: &str,
    target_contract_id: &str,
    baseline: &PriorSet,
) -> Result<PriorSet, antecedent::error::CausalError> {
    mapped_posterior_transfer_with(
        bytes,
        &MappedTransferSpec {
            expected_source,
            source_to_target,
            target_quantities,
            target_snapshot_id,
            target_contract_id,
            baseline,
        },
        &antecedent::prelude::ExecutionContext::production_default(0),
    )
}

fn mapped(
    bytes: &[u8],
    expected: &DistributionIdentity,
    prior: &PriorSet,
) -> Result<PriorSet, antecedent::error::CausalError> {
    transfer(
        bytes,
        expected,
        &[("source:x".into(), "target:x".into()), ("source:y".into(), "target:y".into())],
        &targets(),
        "batch-b-snapshot",
        "fixed-gaussian-contract",
        prior,
    )
}

/// Pure finite algebra at varied scales and named/permuted heterogeneous designs.
/// This verifies exact conditional means/covariance, not draw approximation or coverage.
#[test]
fn named_gaussian_transfer_matches_independent_dense_precision_grid() {
    antecedent::evidence_unit!("capability", "propagation_chain.mapped_posterior_transfer");
    for source_scale in [0.25_f64, 1., 4.] {
        for residual_variance in [0.5_f64, 1., 2.] {
            for n in [8_usize, 32, 128] {
                let covariance = [2. * source_scale, -0.5 * source_scale, source_scale];
                let mean = [0.3, -0.4];
                let a = (2. * covariance[0]).sqrt();
                let b = 2. * covariance[1] / a;
                let c = (2. * covariance[2] - b * b).sqrt();
                let draws = vec![
                    mean[0] + a,
                    mean[1] + b,
                    residual_variance,
                    mean[0] - a,
                    mean[1] - b,
                    residual_variance,
                    mean[0],
                    mean[1] + c,
                    residual_variance,
                    mean[0],
                    mean[1] - c,
                    residual_variance,
                ];
                let source =
                    DistributionArtifact::new(exact_source().metadata().clone(), draws).unwrap();
                let prior = mapped(
                    &source.to_bytes("finite-exact-source").unwrap(),
                    &identity(),
                    &baseline(residual_variance),
                )
                .unwrap();
                // Target columns are named y,x; source covariance and mean must permute.
                let det = covariance[0] * covariance[2] - covariance[1] * covariance[1];
                let mut precision =
                    [covariance[0] / det, -covariance[1] / det, covariance[2] / det];
                let mut rhs = [
                    precision[0] * mean[1] + precision[1] * mean[0],
                    precision[1] * mean[1] + precision[2] * mean[0],
                ];
                let mut x0 = Vec::new();
                let mut x1 = Vec::new();
                let mut y = Vec::new();
                for i in 0..n {
                    let u = if i % 2 == 0 { -1. } else { 1. };
                    let v = if (i / 2) % 2 == 0 { -0.5 } else { 1.5 };
                    let outcome = 0.7 * u - 0.2 * v;
                    x0.push(u);
                    x1.push(v);
                    y.push(outcome);
                    precision[0] += u * u / residual_variance;
                    precision[1] += u * v / residual_variance;
                    precision[2] += v * v / residual_variance;
                    rhs[0] += u * outcome / residual_variance;
                    rhs[1] += v * outcome / residual_variance;
                }
                let d = precision[0] * precision[2] - precision[1] * precision[1];
                let cov =
                    [precision[2] / d, -precision[1] / d, -precision[1] / d, precision[0] / d];
                let expected =
                    [cov[0] * rhs[0] + cov[1] * rhs[1], cov[2] * rhs[0] + cov[3] * rhs[1]];
                x0.extend(x1);
                let fit = fit_conjugate_gaussian(
                    BayesDesignRef {
                        x_colmajor: &x0,
                        nrows: n,
                        ncols: 2,
                        y: &y,
                        weights: None,
                        offsets: None,
                    },
                    &prior,
                    &BayesFitOptions { n_draws: 32, ..BayesFitOptions::default() },
                    &mut LaplaceWorkspace::default(),
                )
                .unwrap();
                for (actual, truth) in fit.map.iter().zip(expected) {
                    assert!((actual - truth).abs() < 1e-11);
                }
                for (actual, truth) in fit.cov.as_ref().unwrap().iter().zip(cov) {
                    assert!((actual - truth).abs() < 1e-11);
                }
            }
        }
    }
}

#[test]
fn a_cancelled_context_refuses_the_transfer_with_the_cancellation_code() {
    let ctx = antecedent::prelude::ExecutionContext::production_default(0);
    ctx.cancellation.cancel();
    let bytes = exact_source().to_bytes("cancelled-source").unwrap();
    let error = mapped_posterior_transfer_with(
        &bytes,
        &MappedTransferSpec {
            expected_source: &identity(),
            source_to_target: &[
                ("source:x".into(), "target:x".into()),
                ("source:y".into(), "target:y".into()),
            ],
            target_quantities: &targets(),
            target_snapshot_id: "batch-b-snapshot",
            target_contract_id: "fixed-gaussian-contract",
            baseline: &baseline(1.0),
        },
        &ctx,
    )
    .unwrap_err();
    assert_eq!(
        error.detail(),
        Some(antecedent_core::reason_details::mapped_posterior_transfer::CANCELLED),
        "{error}"
    );
    assert_eq!(error.reason_code(), Some("execution_cancelled"));
}
