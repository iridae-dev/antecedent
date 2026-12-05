//! The published equal-tailed interval of posterior draws, against hand type-7 quantiles.
//!
//! For the five draws `{3, 1, 4, 0, 2}` the sorted draws are `0..4`, and the type-7 quantile at
//! probability `p` sits at position `4 p`, so the equal-tailed intervals at mass `m` are
//! `[1, 3]` at `1/2`, `[0.4, 3.6]` at `0.8` and `[1.6, 2.4]` at `0.2`. The hand values are
//! computed here from the sorted draws, not read from the library.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::joint_law_propagation::published_posterior_interval;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
            query: query.into(),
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
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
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
    .unwrap();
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
    .unwrap()
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// The type-7 quantile of `sorted` at probability `p`: linear between the order statistics at
/// position `(n - 1) p`.
fn type_7(sorted: &[f64], p: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * p;
    let below = position.floor();
    let fraction = position - below;
    let index = below as usize;
    if index + 1 < sorted.len() {
        sorted[index] + fraction * (sorted[index + 1] - sorted[index])
    } else {
        sorted[index]
    }
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
fn score_intervals(
    unit: &str,
    test: &'static str,
    product: &'static str,
    query: &str,
    meaning: DistributionMeaningWire,
) {
    let draws = [3.0, 1.0, 4.0, 0.0, 2.0];
    let mut sorted = draws;
    sorted.sort_by(f64::total_cmp);
    let posterior = single_coordinate(meaning, &draws);
    let ctx = ExecutionContext::for_tests(5);
    let mut values = Vec::new();
    for (mass, want) in [(0.5, (1.0, 3.0)), (0.8, (0.4, 3.6)), (0.2, (1.6, 2.4))] {
        let hand = (type_7(&sorted, (1.0 - mass) / 2.0), type_7(&sorted, (1.0 + mass) / 2.0));
        assert!(
            (hand.0 - want.0).abs() < 1e-12 && (hand.1 - want.1).abs() < 1e-12,
            "the hand quantiles at mass {mass}: {hand:?}"
        );
        let (lower, upper) = published_posterior_interval(&posterior, 0, mass, &ctx).unwrap();
        assert!(
            (lower - hand.0).abs() < 1e-12 && (upper - hand.1).abs() < 1e-12,
            "mass {mass}: [{lower}, {upper}] against {hand:?}"
        );
        values.extend([lower, upper]);
    }
    score(unit, test, product, query, &values);
}

#[doc = "antecedent-measurement-group 2546 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.posterior_interval_aligned_draws chain_measurement.posterior_interval_aligned_draws.1 cov.posterior_interval_aligned_draws.not_applicable.frequentist.none.l95.posterior_interval_aligned_draws_are_the_hand_type_7_quantiles.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_interval_aligned_draws_are_the_hand_type_7_quantiles() {
    antecedent::evidence_unit!("capability", "propagation_chain.posterior_interval_aligned_draws");
    score_intervals(
        "propagation_chain.posterior_interval_aligned_draws",
        "posterior_interval_aligned_draws_are_the_hand_type_7_quantiles",
        "chain_measurement.posterior_interval_aligned_draws.1",
        "PosteriorIntervalAlignedDraws",
        DistributionMeaningWire::CausalFunctionalPosterior,
    );
}

#[doc = "antecedent-measurement-group 2547 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.posterior_interval_meaning chain_measurement.posterior_interval_meaning.1 cov.posterior_interval_meaning.not_applicable.frequentist.none.l95.posterior_interval_meaning_is_the_hand_type_7_quantiles.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_interval_meaning_is_the_hand_type_7_quantiles() {
    antecedent::evidence_unit!("capability", "propagation_chain.posterior_interval_meaning");
    score_intervals(
        "propagation_chain.posterior_interval_meaning",
        "posterior_interval_meaning_is_the_hand_type_7_quantiles",
        "chain_measurement.posterior_interval_meaning.1",
        "PosteriorIntervalMeaning",
        DistributionMeaningWire::ParameterPosterior,
    );
}
