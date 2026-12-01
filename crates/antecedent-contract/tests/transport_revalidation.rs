//! Revalidation of transported claims after a change of target, source evidence,
//! selection diagram or support, on hand-computable scenes.
//!
//! The base scene:
//!
//! ```text
//! source:trial ──evidence──► claim:effect ──data──► claim:decision
//! source:registry ─evidence─►     │  │ ▲
//!                diagram ─structural┘ │ └─ calibration inherited by claim:decision
//!                target ──support─────┘
//! ```
//!
//! `effect` holds a calibration record established at the base target, and `decision`
//! inherits it. `note` is a point-only claim on the registry alone.

use std::collections::BTreeMap;

use antecedent_contract::composition_verification::{
    CalibrationState, ObservedEffect, PriorAuthority, Revalidation,
    SupportStanding,
};
use antecedent_contract::transport_revalidation::{
    SceneCalibration, SceneClaim, SceneClaimKind, SceneSource, SceneTarget, TransportReason,
    TransportScene, revalidate_transport,
};
use antecedent_core::SemanticDigest;

fn d(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

const TARGET: u8 = 10;
const DIAGRAM: u8 = 20;
const RECORD: u8 = 90;
const QUANTITY: u8 = 50;

fn base() -> TransportScene {
    let mut effect = SceneClaim::new("effect", SceneClaimKind::Transported, d(31), d(QUANTITY));
    effect.structure = Some(d(40));
    effect.sources = vec!["trial".into(), "registry".into()];
    effect.calibration =
        SceneCalibration::Held { record: d(RECORD), established_at_target: d(TARGET) };
    let mut decision = SceneClaim::new("decision", SceneClaimKind::Decision, d(32), d(QUANTITY));
    decision.rests_on = vec!["effect".into()];
    decision.calibration = SceneCalibration::Inherited {
        from: "effect".into(),
        record: d(RECORD),
        established_at_target: d(TARGET),
    };
    let mut note = SceneClaim::new("note", SceneClaimKind::Transported, d(33), d(51));
    note.structure = Some(d(41));
    note.sources = vec!["registry".into()];
    TransportScene {
        target: SceneTarget { identity: d(TARGET), support: SupportStanding::Supported },
        selection_diagram: d(DIAGRAM),
        sources: vec![
            SceneSource { key: "trial".into(), identity: d(1) },
            SceneSource { key: "registry".into(), identity: d(2) },
        ],
        claims: vec![effect, decision, note],
    }
}

fn none() -> BTreeMap<String, ObservedEffect> {
    BTreeMap::new()
}

#[test]
fn changed_target_recomputes_a_point_claim_and_withdraws_a_claim_calibrated_elsewhere() {
    let mut current = base();
    current.target.identity = d(111);
    let result = revalidate_transport(&base(), &current, &none()).unwrap();

    // point-only claim: the numbers are stale, no support is lost
    let note = result.claim("note").unwrap();
    assert_eq!(note.class, Revalidation::Recompute);
    assert!(note.reasons.contains(&TransportReason::TargetPopulationChanged));
    assert!(note.reasons.iter().all(|r| !r.is_withdrawal()));

    // the record was established at the old target: never inherited by the new one
    let effect = result.claim("effect").unwrap();
    assert_eq!(effect.class, Revalidation::Withdrawn);
    assert!(effect.reasons.contains(&TransportReason::TargetPopulationChanged));
    assert!(effect.reasons.contains(&TransportReason::CalibrationFromAnotherTarget));
    assert!(effect.calibration_withdrawn());
    assert_eq!(effect.calibration, CalibrationState::Lost);
    assert_eq!(effect.authority, PriorAuthority::NotRetained);

    // the decision's inherited record names the old target as well
    let decision = result.claim("decision").unwrap();
    assert_eq!(decision.class, Revalidation::Withdrawn);
    assert!(decision.reasons.contains(&TransportReason::CalibrationFromAnotherTarget));
    assert_eq!(decision.calibration, CalibrationState::Lost);
    assert_eq!(result.keys_of(Revalidation::Withdrawn), vec!["decision", "effect"]);
}

