//! Engineering tests of the surface `prior_support_oracle.rs` covers. `prior_support_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;

use antecedent_core::VariableId;
use antecedent_prob::{
    ContrastCoding, GaussianCoefficientPrior, GaussianVarianceModel, InvGammaPrior, PriorSet,
    PriorSpec,
};
use serde_json::Value as JsonValue;

fn fixture() -> JsonValue {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/bayesian/prior_support/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("prior-support fixture"))
        .expect("parse prior-support fixture")
}

#[test]
fn prior_set_residual_and_contrast_rules_match_frozen_contract() {
    let fixture = fixture();
    assert_eq!(fixture["prior_set_rules"]["maximum_coefficient_priors"], 1);
    assert_eq!(fixture["prior_set_rules"]["maximum_residual_variance_specs"], 1);

    let mut duplicate = PriorSet::new();
    duplicate.push(PriorSpec::KnownResidualVariance(1.0));
    duplicate.push(PriorSpec::ResidualInvGamma(InvGammaPrior { shape: 2.0, scale: 3.0 }));
    for refused in [
        format!("{:?}", duplicate.validate().unwrap_err()),
        format!("{:?}", GaussianVarianceModel::from_prior_set(&duplicate).unwrap_err()),
    ] {
        assert!(refused.contains("at most one residual variance specification"), "{refused}");
    }

    let mut duplicate_coef = PriorSet::new();
    duplicate_coef
        .push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(1, 1.0)));
    duplicate_coef
        .push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(1, 2.0)));
    let refused = format!("{:?}", duplicate_coef.validate().unwrap_err());
    assert!(refused.contains("at most one coefficient prior"), "{refused}");

    let empty = PriorSet::new();
    assert_eq!(
        GaussianVarianceModel::from_prior_set(&empty).unwrap(),
        GaussianVarianceModel::InvGamma { shape: 1e-3, scale: 1e-3 }
    );

    let mut categorical = PriorSet::weakly_informative(2);
    categorical.categorical.push(VariableId::from_raw(0));
    let refused = format!("{:?}", categorical.validate().unwrap_err());
    assert!(
        refused.contains("categorical predictors require explicit contrast coding"),
        "{refused}"
    );
    categorical.contrast = Some(ContrastCoding::Treatment);
    assert!(categorical.validate().is_ok());
    categorical.contrast = Some(ContrastCoding::Sum);
    assert!(categorical.validate().is_ok());
}

#[test]
fn prior_fixture_records_retained_scipy_harness_and_historical_metadata() {
    let fixture = fixture();
    assert_eq!(fixture["oracle"]["packages"]["scipy"]["version"], "1.14.1");
    assert_eq!(fixture["oracle"]["packages"]["numpy"]["version"], "2.1.3");
    assert_eq!(
        fixture["historical_oracle"]["generation_location"],
        "temporary external harness; not retained"
    );
    assert_eq!(fixture["oracle"]["generator_retained"], true);
    for path in ["reference.py", "reference.py.lock"] {
        assert!(
            PathBuf::from(
                std::env::var("CARGO_MANIFEST_DIR")
                    .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
                    .leak() as &'static str
            )
            .join("../../assurance/verification/conformance/bayesian/prior_support")
            .join(path)
            .is_file()
        );
    }
    for package in ["scipy", "numpy"] {
        assert_eq!(
            fixture["oracle"]["packages"][package]["metadata_sha256"].as_str().unwrap().len(),
            64
        );
    }
}
