//! The scientific bridge facade over a supplied claim and over a supplied source of draws,
//! against closed-form values.
//!
//! * A recorded prevalence `p` corrected for sensitivity 0.9 and specificity 0.8 is the
//!   Rogan-Gladen inversion `(p + spec - 1) / (sens + spec - 1) = (p - 0.2) / 0.7`, so `0.31`
//!   is `11/70`, `0.2` is `0` and `0.9` is `1`.
//! * A bridge of draws of the normal source grid (mean 1, sd 0.3) through `0.5 + 2 x` has the
//!   mean `0.5 + 2 mu`, variance `4 V` and pointwise mapped column; an uncertain map with
//!   independent evidence has mean 2.5 and variance `0.04 + 4.04 V`, and a declared slope-source
//!   covariance `c = 0.02` adds `c` to the mean and `2 mu b c + c^2` to the variance. Monte Carlo
//!   tolerances are six standard errors on the mean and ten percent on the variance.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(clippy::cast_precision_loss, reason = "row counts are small integers")]
#![allow(clippy::float_cmp, reason = "the pointwise mapped draws are compared to a tight band")]

mod common;

use std::sync::Arc;

use antecedent::PreparedScientificBridge;
use antecedent::analysis::scientific_bridge::PreparedScientificBridgeDistribution;
use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, MappingUncertainty, QuantityClass, SourceMappingDependence,
    ValueKind,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{ContractIdentities, SemanticDigest};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_stats::normal_ppf;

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

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn close(left: f64, right: f64, tolerance: f64) -> bool {
    (left - right).abs() <= tolerance
}

fn quantity(
    variable: &str,
    units: &str,
    functional: &str,
    population: &str,
    regime: &str,
) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn claim(byte: u8, value: f64, units: &str) -> ClaimEnvelope {
    ClaimEnvelope::new(
        digest(byte),
        ContractIdentities::new(
            digest(10),
            digest(11),
            Some(digest(12)),
            Some(digest(13)),
            digest(14),
            digest(15),
            digest(16),
        ),
        ClaimKind::Point,
        Some(value),
        Some(Arc::from(units)),
        ReasoningView::new(
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
            SlotAvailability::unavailable("fixture"),
        ),
        ClaimDomains::new(
            DomainStatus::Identified,
            DomainStatus::Supported,
            DomainStatus::Evaluated,
        ),
        None,
        [Arc::<str>::from("prior:p0")],
    )
}

fn clinic_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "screening-flag".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "schema:flag".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "construct:disease".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: "clinic-a".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::Declared { declarer: "lab".into() },
    }
}

fn correction_contract() -> BridgeContract {
    let model = clinic_model();
    BridgeContract {
        kind: BridgeKind::LatentMeasuredOutcome,
        source: BridgeEndpoint {
            quantity: quantity(
                "schema:flag",
                "probability",
                "prevalence",
                "clinic-a",
                "observational",
            ),
            class: QuantityClass::MeasuredOutcome,
        },
        target: BridgeEndpoint {
            quantity: quantity(
                "construct:disease",
                "probability",
                "prevalence",
                "clinic-a",
                "observational",
            ),
            class: QuantityClass::LatentConstruct,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: "clinic-a".into(),
            regime_id: "observational".into(),
        },
        assumptions: vec![BridgeAssumption::for_measurement_model("flag-model", &model)],
        mapping: BridgeMapping::MeasurementCorrection(Box::new(model)),
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn source<'a>(claim: &'a ClaimEnvelope, contract: &'a BridgeContract) -> BridgeSource<'a> {
    BridgeSource { claim, quantity: &contract.source.quantity }
}

const STRIDE: usize = 24_989;

fn bridge_quantity(variable: &str, units: &str) -> ScientificQuantity {
    quantity(variable, units, "average_effect", "adults", "do(t=1)")
}

fn normal_grid(rows: usize, mean: f64, sd: f64) -> Vec<f64> {
    (0..rows).map(|i| mean + sd * normal_ppf((i as f64 + 0.5) / rows as f64)).collect()
}

fn posterior_table(source: &[f64]) -> DistributionArtifact {
    let rows = source.len();
    let grid = normal_grid(rows, 0.2, 0.3);
    let partner: Vec<f64> = (0..rows).map(|i| grid[(i * STRIDE) % rows]).collect();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::CausalFunctionalPosterior,
        &[bridge_quantity("trial:biomarker", "mmol_per_l"), bridge_quantity("trial:cost", "usd")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study-1".into(),
            provider_id: "posterior.provider".into(),
            rng_id: "seed:11".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .expect("identity");
    let mut draws = Vec::with_capacity(rows * 2);
    for (a, b) in source.iter().zip(&partner) {
        draws.push(*a);
        draws.push(*b);
    }
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [rows, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .expect("table")
}

fn uncertain_affine(covariance: f64) -> BridgeContract {
    BridgeContract {
        kind: BridgeKind::SurrogateTerminalOutcome,
        source: BridgeEndpoint {
            quantity: bridge_quantity("trial:biomarker", "mmol_per_l"),
            class: QuantityClass::SurrogateEndpoint,
        },
        target: BridgeEndpoint {
            quantity: bridge_quantity("trial:survival", "log_hazard"),
            class: QuantityClass::TerminalOutcome,
        },
        source_value: ValueKind::Posterior,
        target_value: ValueKind::Posterior,
        evidence_scope: BridgeScope { population_id: "adults".into(), regime_id: "do(t=1)".into() },
        mapping: BridgeMapping::Affine { intercept: 0.5, slope: 2.0 },
        assumptions: vec![BridgeAssumption {
            id: "validation".into(),
            kind: AssumptionKind::SurrogateValidation,
            statement: "the surrogate is validated at the trial level".into(),
            evidence: Some("meta-analysis:ckd-2024".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "calibration-fit".into(),
            intercept_variance: 0.01,
            slope_variance: 0.04,
            intercept_slope_covariance: -0.005,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance,
            evidence: "shared-sample".into(),
        }),
        estimand_bridge: None,
    }
}

fn near(got: f64, want: f64, tolerance: f64) {
    assert!((got - want).abs() <= tolerance, "{got} vs {want} (tolerance {tolerance})");
}

fn population_variance(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n
}

fn mean_of(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

#[doc = "antecedent-measurement-group 2555 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.scientific_bridge_claim chain_measurement.scientific_bridge_claim.1 cov.scientific_bridge_claim.not_applicable.frequentist.none.l95.scientific_bridge_claim_is_the_rogan_gladen_inversion.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn scientific_bridge_claim_is_the_rogan_gladen_inversion() {
    antecedent::evidence_unit!("capability", "propagation_chain.scientific_bridge_claim");
    let contract = correction_contract();
    let prepared = PreparedScientificBridge::prepare(contract.clone()).unwrap();
    let mut values = Vec::new();
    for (byte, observed, want) in
        [(2, 0.31, 11.0 / 70.0), (3, 0.2, 0.0), (4, 0.9, 1.0), (5, 0.55, 0.5)]
    {
        let source_claim = claim(byte, observed, "probability");
        let result = prepared
            .derive_in(
                &source(&source_claim, &contract),
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap();
        let hand = (observed - 0.2) / 0.7;
        assert!(close(hand, want, 1e-12), "the hand inversion of {observed}");
        assert!(close(result.value(), hand, 1e-12), "{observed}: {}", result.value());
        values.push(result.value());
    }
    score(
        "propagation_chain.scientific_bridge_claim",
        "scientific_bridge_claim_is_the_rogan_gladen_inversion",
        "chain_measurement.scientific_bridge_claim.1",
        "ScientificBridgeClaim",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2554 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.sampling_distribution_bridge chain_measurement.sampling_distribution_bridge.1 cov.sampling_distribution_bridge.not_applicable.frequentist.none.l95.sampling_distribution_bridge_matches_the_closed_form_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sampling_distribution_bridge_matches_the_closed_form_law() {
    antecedent::evidence_unit!("capability", "propagation_chain.sampling_distribution_bridge");
    let source = normal_grid(4_001, 1.0, 0.3);
    let rows = source.len() as f64;
    let source_mean = mean_of(&source);
    let source_variance = population_variance(&source);
    let derive = |contract: BridgeContract| {
        PreparedScientificBridgeDistribution::prepare(contract)
            .unwrap()
            .derive_in(
                &posterior_table(&source),
                None,
                21,
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap()
    };
    let mut values = Vec::new();

    let mut exact_contract = uncertain_affine(0.02);
    exact_contract.mapping_uncertainty = None;
    exact_contract.source_dependence = None;
    let exact = derive(exact_contract);
    near(exact.mean(), 0.5 + 2.0 * source_mean, 1e-9);
    near(exact.variance(), 4.0 * source_variance, 1e-9);
    let mapped = exact.bridged().mapped_column();
    assert_eq!(mapped.len(), source.len());
    for (y, x) in mapped.iter().zip(&source) {
        near(*y, 0.5 + 2.0 * x, 1e-12);
    }
    let mut sorted = mapped.clone();
    sorted.sort_by(f64::total_cmp);
    near(sorted[2_000], 2.5, 1e-9);
    near(sorted[3_900], 0.5 + 2.0 * (1.0 + 0.3 * 1.959_964), 0.02);
    values.extend([exact.mean(), exact.variance(), sorted[2_000], sorted[3_900]]);

    let mut independent_contract = uncertain_affine(0.02);
    independent_contract.source_dependence =
        Some(SourceMappingDependence::Independent { evidence: "disjoint-samples".into() });
    let independent = derive(independent_contract);
    let independent_variance = 0.04 + 4.04 * source_variance;
    near(independent.mean(), 2.5, 6.0 * (independent_variance / rows).sqrt());
    near(independent.variance(), independent_variance, 0.1 * independent_variance);
    values.extend([independent.mean(), independent.variance()]);

    let dependent = derive(uncertain_affine(0.02));
    let dependent_variance = independent_variance + 0.08 + 0.0004;
    near(dependent.mean(), 2.5 + 0.02, 6.0 * (dependent_variance / rows).sqrt());
    near(dependent.variance(), dependent_variance, 0.1 * dependent_variance);
    values.extend([dependent.mean(), dependent.variance()]);
    score(
        "propagation_chain.sampling_distribution_bridge",
        "sampling_distribution_bridge_matches_the_closed_form_law",
        "chain_measurement.sampling_distribution_bridge.1",
        "SamplingDistributionBridge",
        &values,
    );
}
