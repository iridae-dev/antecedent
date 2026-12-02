//! Engineering tests of the surface `scientific_bridge.rs` covers. `scientific_bridge.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeRefusal, BridgeScope, BridgeSource, QuantityClass, SOURCE_ASSUMPTIONS_UNAVAILABLE,
    TrialEffectPair, TrialLevelValidation, ValueKind, derive_bridged_claim,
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
use std::sync::Arc;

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
fn a_bridged_claim_keeps_every_unresolved_obligation_of_its_source() {
    use antecedent_contract::{AssumptionSlot, ObligationKind, ObligationRecord, ObligationScope};
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    let record = |id: &str, kind, status| {
        ObligationRecord::new(
            id,
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            kind,
            status,
            "a source premise",
        )
    };
    let mut source_claim = claim(1, 0.8, "mmol_per_l");
    source_claim.reasoning.assumptions = SlotAvailability::Available(AssumptionSlot::new([
        record("unconfoundedness", ObligationKind::UserAssertion, AssumptionStatus::Declared),
        record("overlap", ObligationKind::EmpiricalDiagnostic, AssumptionStatus::Supported),
    ]));
    let source_quantity = surrogate_quantity("adults");
    let source = BridgeSource { claim: &source_claim, quantity: &source_quantity };
    let bridged = derive_bridged_claim(&surrogate_contract(4, 0.9), &source).unwrap();
    let obligations = &bridged.claim.reasoning.assumptions.as_ref().unwrap().obligations;
    let ids: Vec<&str> = obligations.iter().map(|record| &*record.id).collect();
    assert!(ids.contains(&"unconfoundedness"), "{ids:?}");
    assert!(!ids.contains(&"overlap"), "a resolved source obligation is not restated: {ids:?}");
    assert!(!ids.contains(&SOURCE_ASSUMPTIONS_UNAVAILABLE));
    let unresolved: Vec<&str> = bridged.receipt.unresolved.iter().map(|item| &**item).collect();
    assert!(unresolved.contains(&"source_assumption:unconfoundedness"), "{unresolved:?}");
    // The claim identity binds the contract and the source, not the carried obligations.
    let plain = claim(1, 0.8, "mmol_per_l");
    let plain_bridged = derive_bridged_claim(
        &surrogate_contract(4, 0.9),
        &BridgeSource { claim: &plain, quantity: &source_quantity },
    )
    .unwrap();
    assert_eq!(bridged.claim.claim_id, plain_bridged.claim.claim_id);
}

#[test]
fn repeated_assumption_ids_do_not_make_identity_order_dependent() {
    let base = surrogate_contract(4, 0.9);
    let first = assumption("dup", AssumptionKind::Additional, Some("one"));
    let second = assumption("dup", AssumptionKind::Additional, Some("two"));
    let mut forward = base.clone();
    forward.assumptions.extend([first.clone(), second.clone()]);
    let mut reversed = base.clone();
    reversed.assumptions.extend([second, first]);
    assert_eq!(forward.identity(), reversed.identity());
}

#[test]
fn distinct_assumption_ids_keep_the_order_by_id_identity() {
    let base = surrogate_contract(4, 0.9);
    let a = assumption("a-first", AssumptionKind::Additional, None);
    let b = assumption("b-second", AssumptionKind::Additional, None);
    let mut sorted = base.clone();
    sorted.assumptions.extend([a.clone(), b.clone()]);
    let mut unsorted = base;
    unsorted.assumptions.extend([b, a]);
    assert_eq!(sorted.identity(), unsorted.identity());
}
