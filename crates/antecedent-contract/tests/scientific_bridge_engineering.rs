//! Engineering tests of the surface `scientific_bridge.rs` covers. `scientific_bridge.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::bridge::{
    AssumptionKind, BridgeAssumption, BridgeContract, BridgeEndpoint, BridgeKind, BridgeMapping,
    BridgeScope, BridgeSource, QuantityClass, SOURCE_ASSUMPTIONS_UNAVAILABLE, TrialEffectPair,
    TrialLevelValidation, ValueKind, derive_bridged_claim,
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
