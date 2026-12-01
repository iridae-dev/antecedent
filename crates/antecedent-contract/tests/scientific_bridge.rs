//! Typed bridges between scientific quantities: supported bridges against hand
//! computed truth, the named substitution refusals, population and regime
//! binding, transportability, value-kind separation, identity and the derived
//! claim's relation to its source.
//!
//! Independent oracles used here:
//!
//! * trial-level surrogate regression: four validation trials with effects
//!   `(0, 0.1), (0.5, 0.5), (1, 0.9), (1.5, 1.5)` give by hand
//!   `Sxx = 1.25`, `Sxy = 1.15`, `Syy = 1.07`, slope `0.92`, intercept
//!   `0.06`, `R^2 = 1.15^2 / (1.25 * 1.07) = 529/535`;
//! * binary misclassification with sensitivity 0.9 and specificity 0.8:
//!   a recorded prevalence 0.31 is a latent prevalence
//!   `(0.31 + 0.8 - 1) / (0.9 + 0.8 - 1) = 11/70`, and the forward map of
//!   `11/70` is `0.9 * 11/70 + 0.2 * 59/70 = 0.31`;
//! * an enumerated confounded structural model (`Z ~ Bernoulli(0.5)`,
//!   `P(X=1|Z) = 0.2 + 0.6 Z`, `P(Y=1|X,Z) = 0.1 + 0.3 X + 0.4 Z`) whose
//!   association is `0.54` and whose interventional effect is `0.30`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeRefusal, BridgeScope, BridgeSource, MappingKind, QuantityClass,
    SOURCE_ASSUMPTIONS_UNAVAILABLE, TrialEffectPair, TrialLevelValidation,
    ValueKind, derive_bridged_claim,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus,
    QuantityRole, ReasoningView, ScientificQuantity, SlotAvailability,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding,
    MeasurementKind, MeasurementModel, MeasurementParameters, MeasurementRoute,
    MeasurementVariable, ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{ContractIdentities, SemanticDigest};

// -- fixtures -------------------------------------------------------------------------------

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn close(left: f64, right: f64, tolerance: f64) -> bool {
    (left - right).abs() <= tolerance
}

fn quantity(
    variable: &str,
    role: QuantityRole,
    units: &str,
    functional: &str,
    population: &str,
    regime: &str,
) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role,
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
        [Arc::<str>::from("prior:p0"), Arc::<str>::from("joint_draws:draw-set-1")],
    )
}

fn assumption(id: &str, kind: AssumptionKind, evidence: Option<&str>) -> BridgeAssumption {
    BridgeAssumption {
        id: id.into(),
        kind,
        statement: format!("{id} holds"),
        evidence: evidence.map(str::to_owned),
    }
}

fn scope(population: &str, regime: &str) -> BridgeScope {
    BridgeScope { population_id: population.into(), regime_id: regime.into() }
}

fn contract(
    kind: BridgeKind,
    source: (QuantityClass, ScientificQuantity),
    target: (QuantityClass, ScientificQuantity),
    mapping: BridgeMapping,
    assumptions: Vec<BridgeAssumption>,
    evidence_scope: BridgeScope,
) -> BridgeContract {
    BridgeContract {
        kind,
        source: BridgeEndpoint { quantity: source.1, class: source.0 },
        target: BridgeEndpoint { quantity: target.1, class: target.0 },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope,
        mapping,
        assumptions,
        transport: None,

        mapping_uncertainty: None,
        source_dependence: None,
        estimand_bridge: None,
    }
}

fn assert_refused<T: std::fmt::Debug>(
    result: Result<T, BridgeRefusal>,
    code: &str,
    detail: &str,
) -> BridgeRefusal {
    let refusal = result.expect_err("the bridge must be refused");
    assert_eq!(refusal.code, code, "{refusal:?}");
    assert_eq!(refusal.detail, detail, "{refusal:?}");
    assert_eq!(refusal.validate(), Ok(()), "{refusal:?}");
    assert!(refusal.remedy.is_some(), "a refusal states what would support it: {refusal:?}");
    refusal
}

// -- surrogate to terminal outcome ---------------------------------------------------------------

fn validation_trials() -> Vec<TrialEffectPair> {
    [(0.0, 0.1), (0.5, 0.5), (1.0, 0.9), (1.5, 1.5)]
        .into_iter()
        .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
            surrogate_effect,
            terminal_effect,
        })
        .collect()
}

fn surrogate_quantity(population: &str) -> ScientificQuantity {
    quantity(
        "trial:biomarker",
        QuantityRole::Outcome,
        "mmol_per_l",
        "average_effect",
        population,
        "do(treatment=1)",
    )
}

fn terminal_quantity(population: &str) -> ScientificQuantity {
    quantity(
        "trial:survival",
        QuantityRole::Outcome,
        "log_hazard",
        "average_effect",
        population,
        "do(treatment=1)",
    )
}

fn surrogate_contract(min_trials: u32, min_r_squared: f64) -> BridgeContract {
    contract(
        BridgeKind::SurrogateTerminalOutcome,
        (QuantityClass::SurrogateEndpoint, surrogate_quantity("adults")),
        (QuantityClass::TerminalOutcome, terminal_quantity("adults")),
        BridgeMapping::TrialLevelLinear(TrialLevelValidation {
            trials: validation_trials(),
            min_trials,
            min_r_squared,
        }),
        vec![assumption(
            "validation",
            AssumptionKind::SurrogateValidation,
            Some("meta-analysis:ckd-2024"),
        )],
        scope("adults", "do(treatment=1)"),
    )
}

#[test]
fn surrogate_bridge_matches_the_hand_computed_trial_level_regression() {
    let source_claim = claim(1, 0.8, "mmol_per_l");
    let source_quantity = surrogate_quantity("adults");
    let source = BridgeSource { claim: &source_claim, quantity: &source_quantity };
    let before = source_claim.clone();

    let bridged = derive_bridged_claim(&surrogate_contract(4, 0.9), &source).unwrap();

    // Independent truth: 0.06 + 0.92 * 0.8 = 0.796.
    assert!(close(bridged.value, 0.796, 1e-12), "{}", bridged.value);
    assert_eq!(bridged.claim.value, Some(bridged.value));
    let fit = bridged.fit.unwrap();
    assert!(close(fit.slope, 0.92, 1e-12));
    assert!(close(fit.intercept, 0.06, 1e-12));
    assert!(close(fit.r_squared, 529.0 / 535.0, 1e-12));
    assert_eq!(fit.trials, 4);
    assert!(close(fit.surrogate_min, 0.0, 0.0) && close(fit.surrogate_max, 1.5, 0.0));
    assert_eq!(bridged.mapping, MappingKind::TrialLevelLinear);
    assert!(!bridged.transported);

    // The bridge is its own claim; the source stays what it was.
    assert_eq!(source_claim, before, "the source claim is not modified");
    assert_ne!(bridged.claim.claim_id, source_claim.claim_id);
    assert_eq!(bridged.source_claim_id, source_claim.claim_id);
    assert_eq!(bridged.claim.kind, ClaimKind::Point);
    assert_eq!(bridged.claim.outcome_units.as_deref(), Some("log_hazard"));
    assert_eq!(bridged.value_kind, ValueKind::Mean);

    // Provenance: the source, then this derivation under it.
    assert_eq!(bridged.provenance.nodes.len(), 2);
    let derived_node = &bridged.provenance.nodes[1];
    assert_eq!(&*derived_node.artifact_id, bridged.claim.claim_id.to_hex());
    assert_eq!(&*derived_node.parents[0], source_claim.claim_id.to_hex());
    assert_eq!(&*derived_node.operation, "scientific_bridge:surrogate_terminal_outcome");
    assert_eq!(bridged.provenance.validate().unwrap().len(), 0);
    assert!(!bridged.receipt.equivalent_claim());
    assert_eq!(bridged.receipt.input, source_claim.claim_id);
    assert_eq!(bridged.receipt.output, Some(bridged.claim.claim_id));
    assert!(bridged.receipt.unresolved.iter().any(|item| &**item == "assumption:validation"));
    assert!(bridged.receipt.unavailable_operations.iter().any(|op| &**op == "interval"));

    // Nothing is established for the target quantity beyond the declared
    // assumptions: identification, support and uncertainty are unavailable.
    assert!(!bridged.claim.reasoning.identification.is_available());
    assert!(!bridged.claim.reasoning.support.is_available());
    assert!(!bridged.claim.reasoning.uncertainty.is_available());
    // The declared assumption, and one obligation standing for the source's assumptions,
    // which this fixture source leaves unavailable.
    let obligations = &bridged.claim.reasoning.assumptions.as_ref().unwrap().obligations;
    assert_eq!(obligations.len(), 2);
    assert!(obligations.iter().all(antecedent_contract::ObligationRecord::is_unresolved));
    assert!(obligations.iter().any(|record| &*record.id == SOURCE_ASSUMPTIONS_UNAVAILABLE));
    assert!(
        bridged
            .receipt
            .unresolved
            .iter()
            .any(|item| **item == *format!("source_assumption:{SOURCE_ASSUMPTIONS_UNAVAILABLE}"))
    );
    assert_eq!(bridged.claim.domains.identification, DomainStatus::Unknown);
    assert_eq!(bridged.claim.domains.support, DomainStatus::Unknown);
    // The source was evaluated on its own quantity; the target quantity was not.
    assert_eq!(source_claim.domains.evaluated, DomainStatus::Evaluated);
    assert_eq!(bridged.claim.domains.evaluated, DomainStatus::Unknown);

    // The derived claim's evidence keeps the source's, drops its draw
    // alignment (a mapped point is not an aligned draw), and names the bridge.
    let evidence: Vec<&str> = bridged.claim.evidence.iter().map(|e| &**e).collect();
    assert!(evidence.contains(&"prior:p0"));
    assert!(!evidence.iter().any(|e| e.starts_with("joint_draws")));
    assert!(evidence.contains(&format!("bridge:{}", bridged.contract_identity.to_hex()).as_str()));
    assert!(
        evidence.contains(&format!("bridge_source:{}", source_claim.claim_id.to_hex()).as_str())
    );
}

// -- latent construct and measured outcome ---------------------------------------------------

fn clinic_model(sensitivity: f64, specificity: f64, min_youden: f64) -> MeasurementModel {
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
                sensitivity,
                specificity,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::Declared { declarer: "lab".into() },
    }
}

fn prevalence(variable: &str, role: QuantityRole) -> ScientificQuantity {
    quantity(variable, role, "probability", "prevalence", "clinic-a", "observational")
}

fn correction_contract(
    model: MeasurementModel,
    source: (QuantityClass, ScientificQuantity),
    target: (QuantityClass, ScientificQuantity),
) -> BridgeContract {
    let measured_assumption = BridgeAssumption::for_measurement_model("flag-model", &model);
    contract(
        BridgeKind::LatentMeasuredOutcome,
        source,
        target,
        BridgeMapping::MeasurementCorrection(Box::new(model)),
        vec![measured_assumption],
        scope("clinic-a", "observational"),
    )
}

fn measured_to_latent(model: MeasurementModel) -> BridgeContract {
    correction_contract(
        model,
        (QuantityClass::MeasuredOutcome, prevalence("schema:flag", QuantityRole::Outcome)),
        (QuantityClass::LatentConstruct, prevalence("construct:disease", QuantityRole::Outcome)),
    )
}

#[test]
fn a_measured_prevalence_is_the_latent_prevalence_only_through_the_model() {
    let measured = prevalence("schema:flag", QuantityRole::Outcome);
    let source_claim = claim(2, 0.31, "probability");
    let source = BridgeSource { claim: &source_claim, quantity: &measured };

    let bridged =
        derive_bridged_claim(&measured_to_latent(clinic_model(0.9, 0.8, 0.1)), &source).unwrap();
    // Independent truth: (0.31 + 0.8 - 1) / (0.9 + 0.8 - 1) = 0.11 / 0.7 = 11/70.
    assert!(close(bridged.value, 11.0 / 70.0, 1e-12), "{}", bridged.value);
    assert!(!close(bridged.value, 0.31, 0.1), "the measured value is not the construct");
    assert_eq!(bridged.mapping, MappingKind::MeasurementCorrection);
    assert_eq!(bridged.contract.assumptions[0].kind, AssumptionKind::MeasurementModel);

    // The forward direction recovers the recorded prevalence: 0.9 * 11/70 +
    // 0.2 * 59/70 = 0.31, chained from the derived claim.
    let latent = prevalence("construct:disease", QuantityRole::Outcome);
    let forward = correction_contract(
        clinic_model(0.9, 0.8, 0.1),
        (QuantityClass::LatentConstruct, latent.clone()),
        (QuantityClass::MeasuredOutcome, measured),
    );
    let chained_source = BridgeSource { claim: &bridged.claim, quantity: &latent };
    let round_trip = derive_bridged_claim(&forward, &chained_source).unwrap();
    assert!(close(round_trip.value, 0.31, 1e-12), "{}", round_trip.value);
    // The chain keeps both derivations separately identified.
    assert_eq!(round_trip.source_claim_id, bridged.claim.claim_id);
    assert_ne!(round_trip.claim.claim_id, bridged.claim.claim_id);
    assert_ne!(round_trip.claim.claim_id, source_claim.claim_id);

    // A direct forward value too: latent 0.5 -> 0.9 * 0.5 + 0.2 * 0.5 = 0.55.
    let half = claim(3, 0.5, "probability");
    let direct = BridgeSource { claim: &half, quantity: &latent };
    let value = derive_bridged_claim(&forward, &direct).unwrap().value;
    assert!(close(value, 0.55, 1e-12), "{value}");
}

// -- predictive quantity and causal quantity ---------------------------------------------------

/// The enumerated confounded model: returns `(association, causal_effect)`.
fn confounded_model_truth() -> (f64, f64) {
    let pz = [0.5, 0.5];
    let px1 = |z: usize| 0.2 + 0.6 * z as f64;
    let py1 = |x: usize, z: usize| 0.1 + 0.3 * x as f64 + 0.4 * z as f64;
    let mut joint_x = [0.0_f64; 2];
    let mut joint_xy = [0.0_f64; 2];
    let mut interventional = [0.0_f64; 2];
    for (z, &p_z) in pz.iter().enumerate() {
        for x in 0..2 {
            let p_x = if x == 1 { px1(z) } else { 1.0 - px1(z) };
            joint_x[x] += p_z * p_x;
            joint_xy[x] += p_z * p_x * py1(x, z);
            interventional[x] += p_z * py1(x, z);
        }
    }
    let association = joint_xy[1] / joint_x[1] - joint_xy[0] / joint_x[0];
    (association, interventional[1] - interventional[0])
}

fn predictive_contract(assumptions: Vec<BridgeAssumption>) -> BridgeContract {
    contract(
        BridgeKind::PredictiveCausalQuantity,
        (
            QuantityClass::PredictiveQuantity,
            quantity(
                "cohort:y",
                QuantityRole::Outcome,
                "probability",
                "contrast",
                "registry",
                "observational",
            ),
        ),
        (
            QuantityClass::CausalQuantity,
            quantity(
                "cohort:y",
                QuantityRole::Outcome,
                "probability",
                "contrast",
                "registry",
                "do(x=1)",
            ),
        ),
        BridgeMapping::Identity,
        assumptions,
        scope("registry", "observational"),
    )
}

#[test]
fn an_association_is_a_causal_quantity_only_under_a_named_identification() {
    // Enumerated truth: the confounded association is 0.54, the effect 0.30.
    let (association, effect) = confounded_model_truth();
    assert!(close(association, 0.54, 1e-12), "{association}");
    assert!(close(effect, 0.30, 1e-12), "{effect}");

    let predictive = quantity(
        "cohort:y",
        QuantityRole::Outcome,
        "probability",
        "contrast",
        "registry",
        "observational",
    );

    // The unadjusted association offered as the intervention: refused, and the
    // number it would have published is wrong by 0.24.
    let unadjusted = claim(4, association, "probability");
    let source = BridgeSource { claim: &unadjusted, quantity: &predictive };
    let refusal = assert_refused(
        derive_bridged_claim(&predictive_contract(Vec::new()), &source),
        "bridge_substitution_refused",
        antecedent_core::reason_details::scientific_bridge::ASSOCIATION_AS_INTERVENTION,
    );
    assert_eq!(refusal.supplied.as_deref(), Some("predictive_quantity"));
    assert_eq!(refusal.expected.as_deref(), Some("causal_quantity"));
    assert!(close(association - effect, 0.24, 1e-12));

    // The back-door standardized contrast, with its identification named, is
    // supported and carries its value unchanged to the interventional regime.
    let identified = vec![assumption(
        "backdoor",
        AssumptionKind::Identification,
        Some("identification:backdoor-z"),
    )];
    let adjusted = claim(5, effect, "probability");
    let source = BridgeSource { claim: &adjusted, quantity: &predictive };
    let bridged = derive_bridged_claim(&predictive_contract(identified.clone()), &source).unwrap();
    assert!(close(bridged.value, 0.30, 1e-12));
    assert_eq!(bridged.mapping, MappingKind::Identity);
    assert_eq!(bridged.contract.target.quantity.regime_id, "do(x=1)");

    // An identification assumption that names nothing is not an identification.
    let mut anonymous = identified.clone();
    anonymous[0].evidence = None;
    assert_refused(
        derive_bridged_claim(&predictive_contract(anonymous), &source),
        "bridge_assumption_missing",
        antecedent_core::reason_details::scientific_bridge::ASSUMPTION_EVIDENCE_MISSING,
    );
    // An affine rescaling is not the identification of the same quantity.
    let mut rescaled = predictive_contract(identified);
    rescaled.mapping = BridgeMapping::Affine { intercept: 0.0, slope: 1.0 };
    assert_refused(
        derive_bridged_claim(&rescaled, &source),
        "scientific_bridge_invalid",
        antecedent_core::reason_details::scientific_bridge::MAPPING_NOT_ALLOWED,
    );
}

// -- preference and behavior, parameter and response, endpoint and utility ---------------------

#[test]
fn a_model_parameter_is_an_intervention_response_only_through_its_declared_contrast() {
    let parameter = quantity(
        "fit:dose_coefficient",
        QuantityRole::Outcome,
        "per_unit_dose",
        "coefficient",
        "trial",
        "observational",
    );
    let response = quantity(
        "fit:dose_coefficient",
        QuantityRole::Outcome,
        "outcome_units",
        "average_effect",
        "trial",
        "do(dose=+0.4)",
    );
    let make = |assumptions: Vec<BridgeAssumption>| {
        contract(
            BridgeKind::ParameterInterventionResponse,
            (QuantityClass::ModelParameter, parameter.clone()),
            (QuantityClass::InterventionResponse, response.clone()),
            BridgeMapping::Affine { intercept: 0.0, slope: 0.4 },
            assumptions,
            scope("trial", "observational"),
        )
    };
    let source_claim = claim(9, 2.5, "per_unit_dose");
    let source = BridgeSource { claim: &source_claim, quantity: &parameter };
    assert_refused(
        derive_bridged_claim(&make(Vec::new()), &source),
        "bridge_assumption_missing",
        antecedent_core::reason_details::scientific_bridge::ASSUMPTION_MISSING,
    );
    let interpreted = vec![assumption(
        "linear-structural-equation",
        AssumptionKind::ParameterInterpretation,
        None,
    )];
    let bridged = derive_bridged_claim(&make(interpreted), &source).unwrap();
    // Hand value: a +0.4 dose change moves the outcome by 2.5 * 0.4 = 1.0.
    assert!(close(bridged.value, 1.0, 1e-12), "{}", bridged.value);
    assert_eq!(bridged.claim.outcome_units.as_deref(), Some("outcome_units"));
}

// -- value kinds, binding, transport, identity, derived claim -----------------------------------

