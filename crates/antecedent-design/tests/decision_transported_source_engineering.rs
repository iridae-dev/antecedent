//! Engineering tests of the surface `decision_transported_source.rs` covers. `decision_transported_source.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#![allow(clippy::too_many_lines, reason = "one scenario per test")]

#[path = "../src/identity_laws.rs"]
#[allow(dead_code, reason = "each fixture uses a subset of the shared laws")]
mod identity_laws;

use antecedent_contract::ScientificQuantity;
use antecedent_core::SupportStatus;
use antecedent_design::decision_transported_source::{
    TransportDeclaration, TransportedResponse, TransportedRoute,
};

mod common;

fn effect(population: &str) -> ScientificQuantity {
    ScientificQuantity {
        population_id: population.into(),
        functional_id: "mean".into(),
        regime_id: "contrast:do(t=1)-do(t=0)".into(),
        ..common::quantity("effect")
    }
}

fn declaration() -> TransportDeclaration {
    TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    }
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

/// `finalize` and `TransportReceipt::canonical_identity`: source populations, transport
/// identities and assumptions are sets. Reordering or repeating an entry keeps the receipt
/// identity; dropping one changes it.
#[test]
fn identity_site_receipt_lists_are_sets() {
    let identity = |declaration: &TransportDeclaration| {
        TransportedResponse::declared_point(vec![effect("clinic_b")], vec![2.0], declaration)
            .unwrap()
            .receipt()
            .canonical_identity()
    };
    let mut listed = declaration();
    listed.source_populations = vec!["trial".into(), "registry".into()];
    listed.assumptions = vec!["selection acts on age only".into(), "no interference".into()];
    // Exercise the writer independently of normalization by declared_point.
    let response =
        TransportedResponse::declared_point(vec![effect("clinic_b")], vec![2.0], &listed).unwrap();
    let receipt = response.receipt();
    let diagrams = ["diagram-1".to_owned(), "diagram-2".to_owned(), "diagram-3".to_owned()];
    identity_laws::set_laws(&diagrams, |items| {
        let mut varied = receipt.clone();
        varied.transport_identities = items.to_vec();
        Some(varied.canonical_identity())
    });
    let mut swapped = receipt.clone();
    std::mem::swap(&mut swapped.transport_identities, &mut swapped.assumptions);
    assert_ne!(receipt.canonical_identity(), swapped.canonical_identity());
    let base = identity(&listed);
    let mut reordered = listed.clone();
    reordered.source_populations.reverse();
    reordered.assumptions.reverse();
    assert_eq!(base, identity(&reordered));
    let mut repeated = listed.clone();
    repeated.transport_identities.push("diagram-1".into());
    repeated.assumptions.push("no interference".into());
    assert_eq!(base, identity(&repeated));
    let mut dropped = listed;
    dropped.assumptions.pop();
    assert_ne!(base, identity(&dropped));
    let populations = ["registry".to_owned(), "trial".to_owned(), "clinic".to_owned()];
    identity_laws::set_laws(&populations, |items| {
        let mut declaration = declaration();
        declaration.source_populations = items.to_vec();
        declaration.assumptions =
            vec!["selection acts on age only".into(), "no interference".into()];
        TransportedResponse::declared_point(vec![effect("clinic_b")], vec![2.0], &declaration)
            .ok()
            .map(|response| response.receipt().canonical_identity())
    });
}

/// `TransportedResponse::merge_points` (identity v2): the merged source identity does not
/// depend on the order the members are passed, and binds each member's values, so the same
/// members carrying different means do not share it.
#[test]
fn identity_site_merged_points_bind_member_values() {
    let member = |regime: &str, value: f64| {
        TransportedResponse::declared_point(
            vec![ScientificQuantity { regime_id: regime.into(), ..effect("clinic_b") }],
            vec![value],
            &declaration(),
        )
        .unwrap()
    };
    let merged = |members: &[TransportedResponse]| {
        TransportedResponse::merge_points(members).unwrap().receipt().source_identity.clone()
    };
    let members = [member("r1", 2.0), member("r2", 1.0), member("r3", 0.5)];
    identity_laws::multiset_laws(&members, |items| {
        TransportedResponse::merge_points(items)
            .ok()
            .map(|response| response.receipt().source_identity.clone())
    });
    let (first, second) = (member("r1", 2.0), member("r2", 1.0));
    let base = merged(&[first.clone(), second.clone()]);
    assert_ne!(base, merged(&[first, member("r2", 1.5)]));
    assert_ne!(base, merged(&[member("r1", -0.0), second]));
}
