//! The aligned two-point law has means 1/2 and 1, covariance 1/2 and `E[XY] = 1`.
//!
//! The draws are `(0, 0)` and `(1, 2)`, each with weight one half.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::joint_law_propagation::published_joint_moments;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn two_point_law() -> DistributionArtifact {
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
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study".into(),
            provider_id: "provider".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("identity");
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
    .expect("two-point artifact")
}

#[doc = "antecedent-measurement-group 2155 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_distribution_moments joint_distribution_semantics.1 cov.joint_alignment_moments.not_applicable.frequentist.none.l95.moments_match_the_two_point_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn moments_match_the_two_point_law() {
    let got = published_joint_moments(&two_point_law(), &ExecutionContext::for_tests(21_550))
        .expect("the aligned law publishes its moments")
        .to_vec();
    let want = [0.5, 1.0, 0.5, 1.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "moments_match_the_two_point_law", dgp: "hand_value", interval: "none" },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "propagation_chain.joint_distribution_moments")
    .for_product("joint_distribution_semantics.1");
    tally.bind_validation(
        &Construction {
            query: "JointAlignmentMoments".into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some("capability\tpropagation_chain.joint_distribution_moments".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
