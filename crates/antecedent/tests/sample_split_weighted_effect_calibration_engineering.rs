//! Engineering tests of the surface `sample_split_weighted_effect_calibration.rs` covers. `sample_split_weighted_effect_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "bounded simulation sizes and small indices"
)]

mod common;

use common::calibration::{
    Construction, REPORTED_LEVEL,
};

const INTERVAL: &str = "student_t_sandwich_effective_n";

const ALLOCATION_PROTOCOL: &str = "discovery_fraction_0_75.conflict_resolution_treatment_invariant";
const CURRENT_PROTOCOL: &str =
    "discovery_fraction_0_75.conflict_resolution_treatment_invariant.variance_hc3";

fn discovery_fraction(version: u32) -> f64 {
    if version == 1 { 0.5 } else { 0.75 }
}

fn construction_for_protocol(version: u32) -> Construction {
    Construction {
        query: "SampleSplitWeightedEffect".into(),
        graph_class: "Cpdag".into(),
        structure: "discovered_sample_split.treatment_parent_set".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "linear.adjustment.ate.sampling_weighted".into(),
        interval_method: INTERVAL.into(),
        se_kind: if version == 3 { "hc3_sampling_weighted" } else { "hc1_sampling_weighted" }
            .into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: if version == 1 {
            "weighted_population_total_effect".into()
        } else if version == 2 {
            format!("weighted_population_total_effect.{ALLOCATION_PROTOCOL}")
        } else {
            format!("weighted_population_total_effect.{CURRENT_PROTOCOL}")
        },
        identification: "discovered_treatment_parent_set".into(),
        reported_level: REPORTED_LEVEL,
        // The split effect publishes under its sandwich's unit and returns no unit id.
        unit: Some(format!("capability\t{}", protocol_unit(version))),
    }
}

/// The capability the protocol's sandwich publishes under: HC3 now, HC1 for legacy replay.
fn protocol_unit(version: u32) -> &'static str {
    if version == 3 {
        "discovery.sample_split_analysis_effect_hc3"
    } else {
        "discovery.sample_split_analysis_effect_hc1"
    }
}

#[test]
fn weighted_split_protocol_preserves_legacy_identity_and_declares_independent_allocation() {
    let legacy = construction_for_protocol(1);
    let intermediate = construction_for_protocol(2);
    let current = construction_for_protocol(3);
    assert_eq!(discovery_fraction(1).to_bits(), 0.5_f64.to_bits());
    assert_eq!(discovery_fraction(2).to_bits(), 0.75_f64.to_bits());
    assert_eq!(discovery_fraction(3).to_bits(), 0.75_f64.to_bits());
    assert_eq!(legacy.functional, "weighted_population_total_effect");
    assert_eq!(current.functional, format!("{}.{}", legacy.functional, CURRENT_PROTOCOL));
    assert_eq!(current.interval_method, legacy.interval_method);
    assert_eq!(intermediate.functional, format!("{}.{}", legacy.functional, ALLOCATION_PROTOCOL));
    assert_eq!(intermediate.se_kind, legacy.se_kind);
    assert_eq!(current.se_kind, "hc3_sampling_weighted");
    assert_eq!(current.estimator, legacy.estimator);
    assert_eq!(current.reported_level.to_bits(), legacy.reported_level.to_bits());
}
