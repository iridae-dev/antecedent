//! Frozen known-Gaussian whole-model design for the joint posterior.
//! Source rows are independent and disjoint; target covariates are supplied/fixed.
//! Correct invariant treatment effects, declared varying blocks, and known residual
//! variance are required. Weak declared Gaussian priors have variance 1000. This is
//! a finite fixed-parameter frequentist coverage grid, not universal prior calibration.
//! Actual joint target-effect draws supply type-7 intervals; fitting/drawing runs anew
//! for every replicate. Ordinary tests do not run these measurement experiments.
//!
//! Every replicate compiles the `JointBayesianTransport` route and scores the target-effect scalar
//! it publishes with its calibration basis (owned by `structural.joint_bayesian_transport`). The designs,
//! seeds and record keys are those of the kernel suite in `antecedent-estimate`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded independent simulation sizes")]
#[path = "../../antecedent-estimate/tests/common/candidate_calibration.rs"]
mod candidate;
#[path = "common/measured_scalar.rs"]
mod measured_scalar;
#[path = "common/measurement.rs"]
mod measurement;
use antecedent::Study;
use antecedent_core::ExecutionContext;
use antecedent_estimate::joint_bayesian_transport::{
    GaussianPrior, JointPriors, JointTransportModel, JointTransportOptions, PriorProvenance,
    SourceDependence, SourceSharing, TransportGraphClass, VaryingBlock,
};
use measurement::{CoverageTally, RecordKey, grid_n, grid_seed, map_replicates, n_sim};

const UNIT: &str = "structural.joint_bayesian_transport";
const PRODUCT: &str = "joint_bayesian_transport.1.measured_scalar";

#[path = "../../antecedent-estimate/tests/common/joint_transport_design.rs"]
mod transport_design;
use transport_design::{DRAWS, FEATURE, proof, source, target};
fn model(varying: VaryingBlock, sharing: SourceSharing) -> JointTransportModel {
    let (q, r) = if varying == VaryingBlock::Intercept { (3, 1) } else { (2, 2) };
    JointTransportModel {
        graph: TransportGraphClass::FixedDag,
        features: vec![FEATURE],
        varying,
        sharing,
        dependence: SourceDependence::IndependentSamples,
        priors: JointPriors {
            invariant: GaussianPrior::isotropic(q, 0., 1000., PriorProvenance::Declared),
            varying: GaussianPrior::isotropic(r, 0., 1000., PriorProvenance::Declared),
        },
        max_unsupported_mass: 0.,
        conflict_z_threshold: 3.,
    }
}
fn measure(
    test: &'static str,
    expected_id: &str,
    count: usize,
    varying: VaryingBlock,
    sharing: SourceSharing,
) {
    let n = grid_n(300);
    let model = model(varying, sharing);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "known_gaussian_invariant_effect_fixed_target",
            interval: "posterior_quantile",
        },
        0.95,
    )
    .measures("capability", UNIT)
    .for_product(PRODUCT);
    let results = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x44cb_7000 + rep);
        let sources: Vec<_> = (0..count)
            .map(|s| source(n, s, seed + 10_000 * s as u64, varying, sharing, false))
            .collect();
        let options = JointTransportOptions { draws: DRAWS, seed: seed + 100_000 };
        let ctx = ExecutionContext::for_tests(seed);
        let (_, _, measured) = Study::compile_joint_bayesian_transport(
            proof(),
            model.clone(),
            sources,
            target(),
            options,
            &ctx,
        )
        .map_err(|error| error.to_string())?
        .measure(0.95, &ctx)
        .map_err(|error| error.to_string())?;
        let scalar = measured.report().scalars.first().ok_or("no published scalar")?;
        let basis = scalar.calibration.basis.clone().ok_or("no published calibration basis")?;
        Ok::<_, String>((basis, Some((scalar.lower, scalar.upper))))
    });
    // Target x mean=.2. True invariant effect is 2+.4x; changing source intercepts/slopes
    // never changes the target effect. This oracle never uses fitted coefficients.
    for result in results {
        match result {
            Ok((basis, interval)) => {
                measured_scalar::bind(&mut tally, basis, UNIT);
                tally.record(interval, 2.08);
            }
            Err(_) => tally.skip(),
        }
    }
    assert_eq!(
        tally.record_id().as_deref(),
        Some(format!("{expected_id}.v2_validation_not_applicable").as_str())
    );
    tally.assert();
}
#[doc = "antecedent-measurement-group 21 grid"]
#[doc = "antecedent-measurement-assay capability:structural.joint_bayesian_transport joint_bayesian_transport.1.measured_scalar cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_one_source_intercept_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn joint_gaussian_one_source_intercept_l95() {
    measure(
        "joint_gaussian_one_source_intercept_l95",
        "cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_one_source_intercept_l95",
        1,
        VaryingBlock::Intercept,
        SourceSharing::IndependentVaryingBlocks,
    );
}
#[doc = "antecedent-measurement-group 22 grid"]
#[doc = "antecedent-measurement-assay capability:structural.joint_bayesian_transport joint_bayesian_transport.1.measured_scalar cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_two_independent_intercepts_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn joint_gaussian_two_independent_intercepts_l95() {
    measure(
        "joint_gaussian_two_independent_intercepts_l95",
        "cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_two_independent_intercepts_l95",
        2,
        VaryingBlock::Intercept,
        SourceSharing::IndependentVaryingBlocks,
    );
}
#[doc = "antecedent-measurement-group 23 grid"]
#[doc = "antecedent-measurement-assay capability:structural.joint_bayesian_transport joint_bayesian_transport.1.measured_scalar cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_two_shared_intercepts_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn joint_gaussian_two_shared_intercepts_l95() {
    measure(
        "joint_gaussian_two_shared_intercepts_l95",
        "cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_two_shared_intercepts_l95",
        2,
        VaryingBlock::Intercept,
        SourceSharing::SharedVaryingBlock,
    );
}
#[doc = "antecedent-measurement-group 24 grid"]
#[doc = "antecedent-measurement-assay capability:structural.joint_bayesian_transport joint_bayesian_transport.1.measured_scalar cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_two_varying_covariates_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn joint_gaussian_two_varying_covariates_l95() {
    measure(
        "joint_gaussian_two_varying_covariates_l95",
        "cov.classical_transport.dag.bayesian.posterior_quantile.l95.joint_gaussian_two_varying_covariates_l95",
        2,
        VaryingBlock::InterceptAndCovariates,
        SourceSharing::IndependentVaryingBlocks,
    );
}
