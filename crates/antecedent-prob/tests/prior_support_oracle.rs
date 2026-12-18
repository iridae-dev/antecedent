//! Prior-domain validation against frozen `SciPy` support/normalization evidence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use antecedent_prob::{EffectPrior, GaussianCoefficientPrior, InvGammaPrior, PriorSpec};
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

fn number(value: &JsonValue) -> f64 {
    value.as_f64().unwrap_or_else(|| match value.as_str().unwrap() {
        "nan" => f64::NAN,
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        other => panic!("unknown encoded number {other}"),
    })
}

#[test]
fn coefficient_effect_variance_and_inverse_gamma_support_matches_oracle() {
    let fixture = fixture();
    for case in fixture["coefficient_priors"].as_array().unwrap() {
        let mean: Vec<f64> = case["mean"].as_array().unwrap().iter().map(number).collect();
        let variance: Vec<f64> = case["variance"].as_array().unwrap().iter().map(number).collect();
        let prior =
            GaussianCoefficientPrior { mean: Arc::from(mean), variance: Arc::from(variance) };
        assert_eq!(prior.validate().is_ok(), case["valid"].as_bool().unwrap(), "{}", case["name"]);
        if case["valid"].as_bool().unwrap() {
            let expected: Vec<f64> =
                case["precision"].as_array().unwrap().iter().map(number).collect();
            assert_eq!(prior.precision(), expected);
        }
    }

    for case in fixture["effect_priors"].as_array().unwrap() {
        let result = EffectPrior::new(number(&case["mean"]), number(&case["sd"]));
        assert_eq!(result.is_ok(), case["valid"].as_bool().unwrap());
    }
    for case in fixture["inverse_gamma_priors"].as_array().unwrap() {
        let prior = InvGammaPrior {
            shape: case["shape"].as_f64().unwrap(),
            scale: case["scale"].as_f64().unwrap(),
        };
        assert_eq!(prior.validate().is_ok(), case["valid"].as_bool().unwrap());
    }
    for case in fixture["known_variances"].as_array().unwrap() {
        let prior = PriorSpec::KnownResidualVariance(number(&case["value"]));
        assert_eq!(prior.validate().is_ok(), case["valid"].as_bool().unwrap());
    }
}
