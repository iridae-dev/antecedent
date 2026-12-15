//! Engineering tests of the surface `scientific_bridge.rs` covers. `scientific_bridge.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, QuantityClass, SOURCE_ASSUMPTIONS_UNAVAILABLE, TrialEffectPair,
    TrialLevelValidation, ValueKind, bridged_domains, derive_bridged_claim,
    derive_bridged_claim_propagating, source_obligations, with_source_assumptions,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::{ContractIdentities, SemanticDigest};
use std::sync::Arc;

// -- fixtures -------------------------------------------------------------------------------

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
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

// -- predictive quantity and causal quantity ---------------------------------------------------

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
    let contract = surrogate_contract(4, 0.9);
    let carried = source_obligations(&source_claim);
    assert!(
        carried.iter().any(|record| &*record.id == "unconfoundedness" && record.is_unresolved())
    );
    assert!(!carried.iter().any(|record| &*record.id == "overlap"));
    let unavailable = claim(3, 0.8, "mmol_per_l");
    let stood_for = source_obligations(&unavailable);
    assert_eq!(stood_for.len(), 1);
    assert_eq!(&*stood_for[0].id, SOURCE_ASSUMPTIONS_UNAVAILABLE);
    assert!(stood_for[0].is_unresolved());
    let prefix = [Arc::from("assumption:validation")];
    let listed = with_source_assumptions(&prefix, &source_claim);
    assert!(listed.iter().any(|item| &**item == "assumption:validation"));
    assert!(listed.iter().any(|item| &**item == "source_assumption:unconfoundedness"));
    assert!(!listed.iter().any(|item| &**item == "source_assumption:overlap"));
    let again = with_source_assumptions(&listed, &source_claim);
    assert_eq!(again.len(), listed.len());
    let bridged = derive_bridged_claim_propagating(&contract, &source, None, None).unwrap();
    assert_eq!(bridged.claim.domains, bridged_domains());
    assert_eq!(bridged.claim.calibration, antecedent_contract::CalibrationView::default());
    assert!(bridged.propagation.is_none());
    let receipt = &bridged.receipt;
    assert!(receipt.retained.iter().any(|field| &**field == "claim.envelope"));
    assert!(receipt.omitted.iter().any(|field| &**field == "identification"));
    assert!(receipt.omitted.iter().any(|field| &**field == "support"));
    assert!(receipt.omitted.iter().any(|field| &**field == "uncertainty"));
    assert!(!receipt.retained.iter().any(|field| &**field == "propagated_variance"));
    assert!(receipt.unavailable_operations.iter().any(|op| &**op == "accept_as_identified"));
    assert!(!receipt.equivalent_claim());
    assert!(receipt.unresolved.iter().any(|item| &**item == "assumption:validation"));
    let mut independent = contract.clone();
    independent.source_dependence =
        Some(antecedent_contract::bridge::SourceMappingDependence::Independent {
            evidence: "separate validation trials".into(),
        });
    let with_spread =
        derive_bridged_claim_propagating(&independent, &source, Some(0.05), None).unwrap();
    assert!(with_spread.propagation.as_ref().unwrap().variance > 0.0);
    let propagated = &with_spread.receipt;
    assert!(propagated.retained.iter().any(|field| &**field == "propagated_variance"));
    assert!(propagated.omitted.iter().any(|field| &**field == "calibrated_uncertainty"));
    assert!(!propagated.omitted.iter().any(|field| &**field == "uncertainty"));
    assert!(propagated.unavailable_operations.iter().any(|op| &**op == "accept_as_identified"));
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
fn a_bridged_claim_binds_its_obligations_to_the_target_coordinate_and_the_claim_they_came_from() {
    use antecedent_contract::{
        AssumptionSlot, ObligationKind, ObligationRecord, ObligationScope,
        obligation::ObligationCoordinate,
    };
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    let source_quantity = surrogate_quantity("adults");
    let contract = surrogate_contract(4, 0.9);
    let bridged_from = |byte: u8| {
        let mut source_claim = claim(byte, 0.8, "mmol_per_l");
        source_claim.reasoning.assumptions =
            SlotAvailability::Available(AssumptionSlot::new([ObligationRecord::new(
                "unconfoundedness",
                ObligationScope::Program,
                AssumptionSource::UserDeclared,
                ObligationKind::UserAssertion,
                AssumptionStatus::Declared,
                "a source premise",
            )]));
        let source = BridgeSource { claim: &source_claim, quantity: &source_quantity };
        let bridged = derive_bridged_claim(&contract, &source).unwrap();
        bridged.claim.reasoning.assumptions.as_ref().unwrap().obligations.to_vec()
    };
    let first = bridged_from(1);
    let second = bridged_from(2);
    let scope_of = |records: &[ObligationRecord], id: &str| {
        records.iter().find(|record| &*record.id == id).unwrap().scope
    };
    let passed_on = scope_of(&first, "unconfoundedness");
    assert!(matches!(passed_on, ObligationScope::Bound { .. }));
    assert_eq!(passed_on, scope_of(&bridged_from(1), "unconfoundedness"));
    assert_ne!(passed_on, scope_of(&second, "unconfoundedness"));
    for record in &first {
        assert!(matches!(record.scope, ObligationScope::Bound { .. }), "{}", record.id);
    }
    // A premise the bridge itself states is bound to the target coordinate and its own step.
    for record in first.iter().filter(|record| record.id.starts_with("bridge:")) {
        assert_eq!(
            record.scope,
            ObligationScope::Bound {
                coordinate: ObligationCoordinate::of(
                    &contract.target.quantity,
                    "bridge_assumption"
                )
            }
        );
    }
}

/// The premises identity of a claim whose assumptions slot is `obligations` and whose other
/// slots are unavailable, and the same stream written by hand from the documented layout:
/// the tag, the outcome units, an availability word and a count, then per obligation its id,
/// scope name (with the horizon step or the coordinate bytes), kind, status, description,
/// source word, optional check and evidence, and optional assumption; then the unavailable
/// identification word, the three domain labels and the absent execution word.
fn premises_identity_and_layout(
    obligations: Vec<antecedent_contract::ObligationRecord>,
    write: impl Fn(&mut antecedent_core::CanonicalWriter),
) -> (SemanticDigest, SemanticDigest) {
    use antecedent_contract::{AssumptionSlot, composition_claim_premises_identity};
    let mut subject = claim(1, 0.8, "mmol_per_l");
    let count = obligations.len() as u64;
    subject.reasoning.assumptions = SlotAvailability::Available(AssumptionSlot::new(obligations));
    let mut expected =
        antecedent_core::CanonicalWriter::new("antecedent.composition.claim_premises.v1");
    expected.text("mmol_per_l").word(1).word(count);
    write(&mut expected);
    expected
        .word(0)
        .text(subject.domains.identification.as_str())
        .text(subject.domains.support.as_str())
        .text(subject.domains.evaluated.as_str())
        .word(0);
    (composition_claim_premises_identity(&subject), SemanticDigest::from_bytes(expected.finish()))
}

fn layout_record(
    id: &str,
    scope: antecedent_contract::ObligationScope,
) -> antecedent_contract::ObligationRecord {
    use antecedent_contract::{ObligationKind, ObligationRecord};
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    ObligationRecord::new(
        id,
        scope,
        AssumptionSource::UserDeclared,
        ObligationKind::CheckNotRun,
        AssumptionStatus::Declared,
        "pending",
    )
}

#[test]
fn premises_identity_for_the_existing_scopes_keeps_its_byte_layout() {
    use antecedent_contract::{ObligationKind, ObligationScope};
    use antecedent_core::assumption::AssumptionStatus;
    let program = layout_record("first", ObligationScope::Program);
    let mut horizon = layout_record("second", ObligationScope::Horizon { horizon: 3 })
        .with_required_check("check:overlap");
    horizon.kind = ObligationKind::EmpiricalDiagnostic;
    horizon.status = AssumptionStatus::Supported;
    horizon.evidence = Some(Arc::from("artifact:1"));
    let (actual, expected) = premises_identity_and_layout(vec![program, horizon], |w| {
        w.text("first")
            .text("program")
            .text("check_not_run")
            .text("declared")
            .text("pending")
            .word(1)
            .word(0)
            .word(0)
            .word(0);
        w.text("second")
            .text("horizon")
            .word(3)
            .text("empirical_diagnostic")
            .text("supported")
            .text("pending")
            .word(1)
            .word(1)
            .text("check:overlap")
            .word(1)
            .text("artifact:1")
            .word(0);
    });
    assert_eq!(actual, expected);
}

#[test]
fn premises_identity_binds_a_bound_scope_by_its_tag_and_coordinate_bytes() {
    use antecedent_contract::ObligationScope;
    let coordinate = digest(7);
    let bound = layout_record("third", ObligationScope::Bound { coordinate: coordinate.into() });
    let (actual, expected) = premises_identity_and_layout(vec![bound], |w| {
        w.text("third")
            .text("bound")
            .bytes(&[7; 32])
            .text("check_not_run")
            .text("declared")
            .text("pending")
            .word(1)
            .word(0)
            .word(0)
            .word(0);
    });
    assert_eq!(actual, expected);
    // A different coordinate is a different premise.
    let other = layout_record("third", ObligationScope::Bound { coordinate: digest(8).into() });
    let (other_actual, _) = premises_identity_and_layout(vec![other], |_| {});
    assert_ne!(other_actual, actual);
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
