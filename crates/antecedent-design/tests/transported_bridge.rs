//! Transported surrogate bridge against the hand-computed trial-level
//! regression, with the selection-diagram premise check and its refusals.
//!
//! Oracle: validation trials with effects `(0, 0.1), (0.5, 0.5), (1, 0.9),
//! (1.5, 1.5)` give `Sxx = 1.25`, `Sxy = 1.15`, slope `0.92`, intercept
//! `0.06`. A surrogate effect of `0.8` maps to `0.06 + 0.92 * 0.8 = 0.796`.

use std::sync::Arc;

use antecedent_contract::bridge::{
    BridgeScope, TrialEffectPair, TrialLevelValidation,
};
use antecedent_contract::{
    ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus, QuantityRole, ReasoningView,
    ScientificQuantity, SlotAvailability,
};
use antecedent_core::{ContractIdentities, SemanticDigest};
use antecedent_design::transported_bridge::{
    BridgeSelectionDiagram, TransportedSurrogateBridge,
};

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn quantity(variable: &str, units: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: population.into(),
        regime_id: "do(treatment=1)".into(),
        horizon: 0,
        functional_id: "average_effect".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn claim(value: f64) -> ClaimEnvelope {
    ClaimEnvelope::new(
        digest(1),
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
        Some(Arc::from("mmol_per_l")),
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

fn validation() -> TrialLevelValidation {
    TrialLevelValidation {
        trials: [(0.0, 0.1), (0.5, 0.5), (1.0, 0.9), (1.5, 1.5)]
            .into_iter()
            .map(|(surrogate_effect, terminal_effect)| TrialEffectPair {
                surrogate_effect,
                terminal_effect,
            })
            .collect(),
        min_trials: 4,
        min_r_squared: 0.9,
    }
}

fn bridge(claim_population: &str, selection_targets: &[&str]) -> TransportedSurrogateBridge {
    TransportedSurrogateBridge {
        surrogate: quantity("trial:biomarker", "mmol_per_l", claim_population),
        terminal: quantity("trial:survival", "log_hazard", claim_population),
        validation: validation(),
        validated_in: BridgeScope {
            population_id: "adults".into(),
            regime_id: "do(treatment=1)".into(),
        },
        validation_evidence: "meta-analysis:ckd-2024".into(),
        diagram: BridgeSelectionDiagram {
            source_population: "adults".into(),
            target_population: claim_population.into(),
            selection_targets: selection_targets.iter().map(|s| (*s).to_owned()).collect(),
        },
        terminal_variable: "survival".into(),
        relation_modifiers: vec!["age".into()],
    }
}

#[test]
fn a_claim_in_the_validated_population_needs_no_premise_and_ignores_the_diagram() {
    // Nothing is transported: the contract states no premise, and a diagram
    // that would contradict one is not consulted.
    let bridged = bridge("adults", &["survival"]).derive(&claim(0.8)).unwrap();
    assert!(!bridged.transported);
    assert!((bridged.value - 0.796).abs() < 1e-12);
    assert!(bridge("adults", &["survival"]).contract().unwrap().transport.is_none());
}

