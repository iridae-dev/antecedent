//! Frozen statsmodels parity for adjustment primitives and discovery-family routing.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::fs;
use std::path::PathBuf;

use antecedent_stats::{MultipleTestingMethod, adjust_pvalues};
use serde_json::Value as JsonValue;

fn fixture() -> JsonValue {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assurance/verification/conformance/discovery/multiplicity/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("multiplicity fixture"))
        .expect("parse multiplicity fixture")
}

fn method(name: &str) -> MultipleTestingMethod {
    match name {
        "benjamini_hochberg" => MultipleTestingMethod::BenjaminiHochberg,
        "benjamini_yekutieli" => MultipleTestingMethod::BenjaminiYekutieli,
        "bonferroni" => MultipleTestingMethod::Bonferroni,
        "holm" => MultipleTestingMethod::Holm,
        _ => panic!("unknown method {name}"),
    }
}

fn close(actual: f64, expected: f64, atol: f64, rtol: f64) -> bool {
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

#[test]
fn all_adjustment_methods_match_statsmodels() {
    let fixture = fixture();
    let atol = fixture["tolerance"]["atol"].as_f64().unwrap();
    let rtol = fixture["tolerance"]["rtol"].as_f64().unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let p_values: Vec<f64> =
            case["p_values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        for (name, output) in case["outputs"].as_object().unwrap() {
            let actual = adjust_pvalues(&p_values, method(name));
            let expected: Vec<f64> = output["adjusted"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert_eq!(actual.len(), expected.len());
            for (index, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    close(a, e, atol, rtol),
                    "{} {name}[{index}] {a} != statsmodels {e}",
                    case["name"]
                );
            }
        }
    }
}

