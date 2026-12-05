//! Closed-form joint-law readings.
//!
//! Each publisher returns one reading: the correlation-range endpoints, the
//! linear spread, the mixture exceedance, the transported row-sum spread, or
//! the transported moments. Each record scores only that publisher's numbers.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::joint_law_propagation::{
    CorrelationRangeSummary, LinearDependence, MixtureDraws, MomentInput, PropagationDraws,
    ValueFunctional, propagate, propagate_correlation_range, propagate_linear_moments_spread,
    propagate_mixture_exceedance, propagate_spread, propagate_transported_spread_aligned,
};
use antecedent_contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, QuantityRole, RequestedReading, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::joint_law_propagation_artifact::{PropagationRequestWire, float_bits};
use antecedent_io::quantity_wire::DistributionMeaningWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-12
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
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

fn joint_columns(snapshot: &str, columns: &[&[f64]]) -> DistributionArtifact {
    let names = ["a", "b", "c"];
    let quantities: Vec<ScientificQuantity> =
        (0..columns.len()).map(|i| quantity(names[i])).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: format!("study-{snapshot}"),
            provider_id: "engine".into(),
            rng_id: format!("splitmix-{snapshot}"),
            snapshot_id: snapshot.into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .expect("identity");
    let rows = columns[0].len();
    let mut draws = Vec::with_capacity(rows * columns.len());
    for row in 0..rows {
        for column in columns {
            draws.push(column[row]);
        }
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, columns.len()],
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

#[doc = "antecedent-measurement-group 2069 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_dependence_envelope joint_law.dependence_envelope.values.1 cov.assumption_range.not_applicable.frequentist.none.l95.correlation_range_matches_the_closed_form.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn correlation_range_matches_the_closed_form() {
    score(
        "propagation_chain.joint_law_dependence_envelope",
        "joint_law.dependence_envelope.values.1",
        "correlation_range_matches_the_closed_form",
        "AssumptionRange",
        2,
        || {
            let claim = propagate_correlation_range(
                PropagationOperation::WeightedSum,
                ("x", "s1"),
                ("y", "s2"),
                CorrelationRangeSummary {
                    x_mean: 0.0,
                    x_sd: 1.0,
                    y_mean: 2.0,
                    y_sd: 3.0,
                    a: 1.0,
                    b: 2.0,
                },
                -0.2,
                0.6,
                &ctx(),
            );
            let Ok(claim) = claim else { return (Vec::new(), false) };
            let values = [
                claim.value("product_moment_lower"),
                claim.value("product_moment_upper"),
                claim.value("linear_variance_lower"),
                claim.value("linear_variance_upper"),
            ];
            let Some(values) = values.into_iter().collect::<Option<Vec<_>>>() else {
                return (Vec::new(), false);
            };
            // E[XY] = 3 rho on [-0.2, 0.6]; Var(X + 2Y) = 37 + 12 rho.
            let passed = claim.label() == "assumption_range"
                && close(values[0], -0.6)
                && close(values[1], 1.8)
                && close(values[2], 34.6)
                && close(values[3], 44.2);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2070 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_linear_spread joint_law.composed_spread_linear.values.1 cov.uncalibrated_spread.not_applicable.frequentist.none.l95.linear_spread_matches_the_delta_method.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn linear_spread_matches_the_delta_method() {
    score(
        "propagation_chain.joint_law_linear_spread",
        "joint_law.composed_spread_linear.values.1",
        "linear_spread_matches_the_delta_method",
        "UncalibratedSpread",
        2,
        || {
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
            let claim = propagate_linear_moments_spread(
                PropagationOperation::Contrast,
                &inputs,
                &[1.0, -1.0],
                &[0.25, -0.2, -0.2, 0.96],
                &LinearDependence::Covariance { id: "enumeration".into() },
                &ctx(),
            );
            let Ok(claim) = claim else { return (Vec::new(), false) };
            let Some(variance) = claim.value("variance") else {
                return (Vec::new(), false);
            };
            // Var(X - Y) = 0.25 + 0.96 - 2(-0.2) = 1.61.
            let passed = claim.label() == "uncalibrated_spread" && close(variance, 1.61);
            (vec![variance], passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2071 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_exceedance joint_law.composed_exceedance.values.1 cov.uncalibrated_spread.not_applicable.frequentist.none.l95.mixture_exceedance_matches_the_weighted_fraction.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mixture_exceedance_matches_the_weighted_fraction() {
    score(
        "propagation_chain.joint_law_exceedance",
        "joint_law.composed_exceedance.values.1",
        "mixture_exceedance_matches_the_weighted_fraction",
        "UncalibratedSpread",
        4,
        || {
            let components = [
                MixtureDraws {
                    id: "a".into(),
                    evidence_id: "s1".into(),
                    weight: 0.4,
                    draws: vec![0.0, 1.0, 2.0, 3.0],
                },
                MixtureDraws {
                    id: "b".into(),
                    evidence_id: "s2".into(),
                    weight: 0.6,
                    draws: vec![0.0, 0.0, 0.0, 2.0],
                },
            ];
            let claim = propagate_mixture_exceedance(&components, 1.5, &ctx());
            let Ok(claim) = claim else { return (Vec::new(), false) };
            let values = [claim.value("probability"), claim.value("standard_error")];
            let Some(values) = values.into_iter().collect::<Option<Vec<_>>>() else {
                return (Vec::new(), false);
            };
            // 0.4 * 0.5 + 0.6 * 0.25 = 0.35.
            let expected_se = (0.16_f64 * 0.25 / 4.0 + 0.36 * 0.1875 / 4.0).sqrt();
            let passed = claim.label() == "uncalibrated_spread"
                && close(values[0], 0.35)
                && close(values[1], expected_se);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2072 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_transported_spread joint_law.composed_spread_transported.values.1 cov.uncalibrated_spread.not_applicable.frequentist.none.l95.transported_spread_matches_the_row_sums.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transported_spread_matches_the_row_sums() {
    score(
        "propagation_chain.joint_law_transported_spread",
        "joint_law.composed_spread_transported.values.1",
        "transported_spread_matches_the_row_sums",
        "UncalibratedSpread",
        4,
        || {
            let source = [1.0, 2.0, 3.0, 4.0];
            let target = [2.0, 1.0, 4.0, 3.0];
            let functional = [0.0, 0.0, 1.0, 2.0];
            let joint = joint_columns("snap-pieces", &[&source, &target, &functional]);
            let source = PropagationDraws::from_artifact_column("source", &joint, 0);
            let target = PropagationDraws::from_artifact_column("target", &joint, 1);
            let functional = PropagationDraws::from_artifact_column("functional", &joint, 2);
            let (Ok(source), Ok(target), Ok(functional)) = (source, target, functional) else {
                return (Vec::new(), false);
            };
            let claim = propagate_transported_spread_aligned(
                &source,
                &target,
                &functional,
                [1.0, 1.0, 1.0],
                &ctx(),
            );
            let Ok(claim) = claim else { return (Vec::new(), false) };
            let values = [claim.value("mean"), claim.value("variance")];
            let Some(values) = values.into_iter().collect::<Option<Vec<_>>>() else {
                return (Vec::new(), false);
            };
            // Row sums [3, 3, 8, 9]: mean 23/4, population variance 30.75/4.
            let passed = claim.label() == "uncalibrated_spread"
                && close(values[0], 5.75)
                && close(values[1], 7.6875);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2073 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_transported joint_law.transported_composition.values.1 cov.transported_moment.not_applicable.frequentist.none.l95.transported_moments_match_the_supplied_covariance.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn transported_moments_match_the_supplied_covariance() {
    score(
        "propagation_chain.joint_law_transported",
        "joint_law.transported_composition.values.1",
        "transported_moments_match_the_supplied_covariance",
        "TransportedMoment",
        3,
        || {
            let coefficients = [1.0, 2.0, -0.5];
            let means = [1.5, -0.25, 3.0];
            let covariance = [0.4375, 0.0, -0.125, 0.0, 0.6875, -0.25, -0.125, -0.25, 0.6875];
            let declared = PropagationRequest {
                operation: PropagationOperation::TransportedComposition,
                inputs: [
                    InputRole::SourceSampling,
                    InputRole::TargetSampling,
                    InputRole::TransportFunctional,
                ]
                .into_iter()
                .enumerate()
                .map(|(i, role)| PropagationInput {
                    id: format!("piece{i}"),
                    evidence_id: "shared-source-evidence".into(),
                    role,
                    alignment: InputAlignment::MomentsOnly,
                })
                .collect(),
                dependence: PropagationDependence::Covariance {
                    id: "shared-source-evidence".into(),
                },
                reading: RequestedReading::Point,
            };
            let claim = propagate(
                &declared,
                PropagationRequestWire::LinearCombination {
                    coefficients: float_bits(&coefficients),
                    means: float_bits(&means),
                    covariance: float_bits(&covariance),
                },
                &ctx(),
            );
            let Ok(claim) = claim else { return (Vec::new(), false) };
            let values = [claim.value("mean"), claim.value("variance")];
            let Some(values) = values.into_iter().collect::<Option<Vec<_>>>() else {
                return (Vec::new(), false);
            };
            // c · m = -1/2 and c' Σ c = 3.984375.
            let passed = close(values[0], -0.5) && close(values[1], 3.984_375);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2074 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_functional_spread joint_law.composed_spread_aligned_functional.values.1 cov.uncalibrated_spread.not_applicable.frequentist.none.l95.product_spread_matches_the_enumerated_rows.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn product_spread_matches_the_enumerated_rows() {
    score(
        "propagation_chain.joint_law_functional_spread",
        "joint_law.composed_spread_aligned_functional.values.1",
        "product_spread_matches_the_enumerated_rows",
        "UncalibratedSpread",
        10,
        || {
            let (mut xs, mut ys) = (Vec::new(), Vec::new());
            for (x, y, count) in [(0.0, 0.0, 1), (0.0, 2.0, 4), (1.0, 0.0, 3), (1.0, 2.0, 2)] {
                for _ in 0..count {
                    xs.push(x);
                    ys.push(y);
                }
            }
            let joint = joint_columns("snap-enum", &[&xs, &ys]);
            let x = PropagationDraws::from_artifact_column("x", &joint, 0);
            let y = PropagationDraws::from_artifact_column("y", &joint, 1);
            let (Ok(x), Ok(y)) = (x, y) else { return (Vec::new(), false) };
            let claim = propagate_spread(
                PropagationOperation::Product,
                &x,
                &y,
                ValueFunctional::Product,
                &ctx(),
            );
            let Ok(claim) = claim else { return (Vec::new(), false) };
            let values =
                [claim.value("mean"), claim.value("variance"), claim.value("mean_standard_error")];
            let Some(values) = values.into_iter().collect::<Option<Vec<_>>>() else {
                return (Vec::new(), false);
            };
            // Two 2s and eight 0s: mean 0.4, sample variance 6.4/9, se 4/15.
            let passed = claim.label() == "uncalibrated_spread"
                && close(values[0], 0.4)
                && close(values[1], 6.4 / 9.0)
                && close(values[2], 4.0 / 15.0);
            (values, passed)
        },
    );
}
