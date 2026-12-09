//! Facade integration of typed scientific bridges: checked preparation,
//! derivation, inspection, export and independent consumption, against
//! hand-computed and enumerated truth.
//!
//! Oracles that are not the code under test:
//!
//! * four validation trials `(0, 0.1), (0.5, 0.5), (1, 0.9), (1.5, 1.5)` have,
//!   by hand, `Sxx = 1.25`, `Sxy = 1.15`, slope `0.92`, intercept `0.06`, so a
//!   surrogate effect `0.8` is a terminal effect `0.796` and `1.0` is `0.98`;
//! * the Rogan-Gladen correction of a recorded prevalence `0.31` under
//!   sensitivity 0.9 and specificity 0.8 is `11/70`, which the
//!   `antecedent-stats` corrected-prevalence routine reproduces from counts
//!   (310 of 1000) without sharing the bridge's code;
//! * an enumerated confounded structural model whose association `0.54`
//!   differs from its interventional effect `0.30`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    reason = "enumerated closed-form oracles index small fixed tables by arm and level"
)]
#![allow(
    clippy::cast_lossless,
    reason = "the oracle loops are over the small integers 0 and 1 used as binary levels"
)]

use std::sync::Arc;

use antecedent::{PreparedScientificBridge, consume_scientific_bridge_artifact};
use antecedent_contract::bridge::{
    BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping, BridgeScope,
    BridgeSource, MappingKind, QuantityClass, ValueKind,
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
use antecedent_stats::measurement_error::{BinaryErrorRates, corrected_prevalence};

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

// -- prepare, derive, export, consume ---------------------------------------------------------

#[test]
fn the_correction_agrees_with_the_independent_corrected_prevalence_routine() {
    antecedent::evidence_unit!("capability", "propagation_chain.scientific_bridge_claim");
    let contract = correction_contract();
    let prepared = PreparedScientificBridge::prepare(contract.clone()).expect("supported");
    let source_claim = claim(2, 0.31, "probability");
    let result = prepared
        .derive_in(
            &source(&source_claim, &contract),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("derived");
    assert!(close(result.value(), 11.0 / 70.0, 1e-12), "{}", result.value());

    // 310 of 1000 recorded positives, through the stats-level routine that
    // shares no code with the bridge's mapping.
    let rates = BinaryErrorRates::new(0.9, 0.8, 0.0, 0.0).expect("rates");
    let corrected = corrected_prevalence(310, 1000, &rates, 0.1).expect("corrected");
    assert!(close(corrected.observed, 0.31, 1e-15));
    assert!(close(result.value(), corrected.corrected, 1e-12));

    // The artifact carries the measurement model and replays it.
    let export = result.export("flag-bridge").expect("export");
    let consumed = consume_scientific_bridge_artifact(&export.bytes, Some(&export.identity))
        .expect("consumed");
    assert!(close(consumed.bridged.value, corrected.corrected, 1e-12));
    assert_eq!(consumed.bridged.mapping, MappingKind::MeasurementCorrection);
    assert!(consumed.bridged.fit.is_none());
}

// -- lifecycle ----------------------------------------------------------------------------------
