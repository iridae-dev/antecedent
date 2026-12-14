//! Engineering tests of the surface `ledger_transport_exact.rs` covers. `ledger_transport_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ops::Range;

use antecedent_contract::evidence_ledger::{
    CombinationRequest, EvidenceLedger, LedgerError, ObservationId, SourceDeclaration, SourceId,
    SourceKind, SynthesisOperation, TransportIdentity,
};
use antecedent_core::SemanticDigest;

fn obs(range: Range<u32>) -> Vec<ObservationId> {
    range.map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

fn identity(target: &str) -> TransportIdentity {
    TransportIdentity {
        source_populations: vec!["trial_a".to_owned(), "trial_b".to_owned()],
        target_population: target.to_owned(),
        selection_diagram: SemanticDigest::from_bytes([7; 32]),
        assumptions: vec!["s-admissible adjustment set".to_owned()],
    }
}

fn native(ledger: &mut EvidenceLedger, label: &str, rows: Range<u32>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(obs(rows)),
        )
        .expect("native source")
}

fn transported(
    ledger: &mut EvidenceLedger,
    label: &str,
    rows: Range<u32>,
    target: &str,
) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ExternalClaim)
                .with_observations(obs(rows))
                .with_transport(identity(target)),
        )
        .expect("transported source")
}

fn transport_request(label: &str, transported: SourceId, native: SourceId) -> CombinationRequest {
    CombinationRequest {
        label: label.to_owned(),
        operation: SynthesisOperation::CausalTransport {
            transported: vec![transported],
            native: vec![native],
        },
        replaces: None,
    }
}

fn expect_refusal(error: &LedgerError, code: &str, detail: &str) {
    assert_eq!(error.code, code, "{error}");
    assert_eq!(error.detail, detail, "{error}");
}

#[test]
fn transport_repetition_preserves_the_registered_source_identity() {
    let ordinary = identity("target");
    let mut repeated = ordinary.clone();
    repeated.source_populations.push(ordinary.source_populations[0].clone());
    repeated.assumptions.push(ordinary.assumptions[0].clone());

    assert_ne!(ordinary.digest(), repeated.digest());
    let register = |transport| {
        EvidenceLedger::new()
            .add_source(
                SourceDeclaration::new("trial", SourceKind::ExternalClaim)
                    .with_observations(obs(0..5))
                    .with_transport(transport),
            )
            .unwrap()
    };
    assert_eq!(register(ordinary), register(repeated));
}

/// Disjoint native and transported rows combine (30 + 60 = 90 slots, 90 distinct observations,
/// one transport identity: the digest of the declared identity); a transported claim that
/// shares ten native rows is the same evidence counted twice and is refused.
#[test]
fn transported_rows_combine_with_native_rows_only_when_disjoint() {
    {
        // disjoint transport counts hand rows and reports the declared identity
        let mut ledger = EvidenceLedger::new();
        let cohort = native(&mut ledger, "target_cohort", 0..30);
        let claim = transported(&mut ledger, "effect_from_trials", 100..160, "target");
        let result =
            ledger.combine(transport_request("transport", claim, cohort)).expect("disjoint");
        let record = ledger.result(result).expect("record");
        assert_eq!(record.mass.sources, 2);
        assert_eq!(record.mass.declared_slots, 90);
        assert_eq!(record.mass.distinct_observations, 90);
        assert_eq!(record.mass.repeated_slots, 0);
        assert_eq!(record.transport_identities, vec![identity("target").digest()]);
    }
    {
        // a transported claim that reuses ten native rows is refused
        let mut ledger = EvidenceLedger::new();
        let cohort = native(&mut ledger, "target_cohort", 0..30);
        let claim = transported(&mut ledger, "claim_from_target_rows", 20..50, "target");
        let error = ledger
            .combine(transport_request("transport", claim, cohort))
            .expect_err("ten rows are shared");
        expect_refusal(
            &error,
            "evidence_double_counted",
            antecedent_core::reason_details::evidence_ledger::NATIVE_AND_TRANSPORTED,
        );

        // Moving the transported rows to 30..60 removes the overlap and the same request is accepted.
        let mut ledger = EvidenceLedger::new();
        let cohort = native(&mut ledger, "target_cohort", 0..30);
        let claim = transported(&mut ledger, "claim_from_other_rows", 30..60, "target");
        let result =
            ledger.combine(transport_request("transport", claim, cohort)).expect("disjoint");
        let record = ledger.result(result).expect("record");
        assert_eq!(record.mass.distinct_observations, 60);
        assert_eq!(record.mass.repeated_slots, 0);
    }
}

/// The reported identity is a function of the declared content: another target population is
/// another identity, and the same declaration made twice is the same identity.
#[test]
fn the_reported_identity_follows_the_declared_content() {
    assert_eq!(identity("target").digest(), identity("target").digest());
    assert_ne!(identity("target").digest(), identity("elsewhere").digest());
    let mut fewer = identity("target");
    fewer.assumptions.clear();
    assert_ne!(
        identity("target").digest(),
        fewer.digest(),
        "the declared assumptions are part of it"
    );
}

/// A source without a transport identity cannot fill the transported slot, and a transported
/// source cannot fill the native slot.
#[test]
fn the_transported_and_native_slots_are_not_interchangeable() {
    let mut ledger = EvidenceLedger::new();
    let cohort = native(&mut ledger, "target_cohort", 0..30);
    let bare = native(&mut ledger, "bare_claim_data", 300..310);
    let claim = transported(&mut ledger, "effect_from_trials", 100..160, "target");
    let other = transported(&mut ledger, "other_claim", 400..410, "target");

    let error = ledger
        .combine(transport_request("bare", bare, cohort))
        .expect_err("no identity, not transported");
    expect_refusal(
        &error,
        "invalid_argument",
        antecedent_core::reason_details::evidence_ledger::TRANSPORT_IDENTITY_MISSING,
    );

    let error = ledger
        .combine(transport_request("swapped", claim, other))
        .expect_err("a transported claim is not native");
    expect_refusal(
        &error,
        "invalid_argument",
        antecedent_core::reason_details::evidence_ledger::TRANSPORTED_AS_NATIVE,
    );
}
