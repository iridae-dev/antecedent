//! Engineering tests of the surface `multiplicity_oracle.rs` covers. `multiplicity_oracle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::fs;
use std::path::PathBuf;

use antecedent_core::{Lag, VariableId};
use antecedent_discovery::{LaggedLink, ScoredLink, threshold_scored_links};
use antecedent_stats::{FdrAdjustment, MultipleTestingMethod};
use serde_json::Value as JsonValue;

fn fixture() -> JsonValue {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assurance/verification/conformance/discovery/multiplicity/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("multiplicity fixture"))
        .expect("parse multiplicity fixture")
}

fn close(actual: f64, expected: f64, atol: f64, rtol: f64) -> bool {
    (actual - expected).abs() <= atol + rtol * expected.abs()
}

fn routing_links(routing: &JsonValue) -> Vec<ScoredLink> {
    routing["p_values"]
        .as_array()
        .unwrap()
        .iter()
        .zip(routing["source_lags"].as_array().unwrap())
        .enumerate()
        .map(|(index, (p, lag))| ScoredLink {
            link: LaggedLink {
                source: VariableId::from_raw(index as u32),
                source_lag: Lag::from_raw(lag.as_u64().unwrap() as u32),
                target: VariableId::from_raw(index as u32 + 20),
                target_lag: Lag::CONTEMPORANEOUS,
            },
            statistic: f64::from(u32::try_from(index).expect("index fits u32")),
            p_value: p.as_f64().unwrap(),
            adjusted_p_value: None,
        })
        .collect()
}

#[test]
fn discovery_family_routing_matches_statsmodels_with_and_without_lag_zero() {
    let fixture = fixture();
    let routing = &fixture["discovery_routing"];
    let alpha = routing["alpha"].as_f64().unwrap();
    for exclude in [true, false] {
        let expected = &routing["exclude_contemporaneous"][exclude.to_string()];
        let config = FdrAdjustment {
            method: MultipleTestingMethod::BenjaminiHochberg,
            exclude_contemporaneous: exclude,
        };
        let adjusted = threshold_scored_links(routing_links(routing), Some(config), 1.0);
        let expected_adjusted = expected["adjusted_by_link"].as_array().unwrap();
        for link in &adjusted {
            let index = link.link.source.raw() as usize;
            match expected_adjusted[index].as_f64() {
                Some(value) => assert!(
                    close(link.adjusted_p_value.unwrap(), value, 1e-15, 1e-13),
                    "exclude={exclude}, index={index}"
                ),
                None => assert_eq!(link.adjusted_p_value, None),
            }
        }

        let retained = threshold_scored_links(routing_links(routing), Some(config), alpha);
        let retained_indices: Vec<u64> =
            retained.iter().map(|link| u64::from(link.link.source.raw())).collect();
        let expected_indices: Vec<u64> = expected["retained_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(retained_indices, expected_indices, "exclude_contemporaneous={exclude}");
    }
}

#[test]
fn multiplicity_fixture_records_retained_generator_and_historical_pins() {
    let fixture = fixture();
    let oracle = &fixture["oracle"];
    assert_eq!(oracle["version"], "0.14.4");
    assert_eq!(oracle["generator_retained"], true);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for field in ["generator", "environment_lock"] {
        assert!(root.join(oracle[field].as_str().unwrap()).is_file(), "{field}");
    }
    let oracle = &fixture["historical_oracle"];
    assert_eq!(oracle["packages"]["statsmodels"]["version"], "0.14.4");
    assert_eq!(oracle["packages"]["numpy"]["version"], "2.1.3");
    assert_eq!(oracle["generation_location"], "temporary external harness; not retained");
    for package in ["statsmodels", "numpy", "scipy"] {
        assert_eq!(oracle["packages"][package]["metadata_sha256"].as_str().unwrap().len(), 64);
    }
}
