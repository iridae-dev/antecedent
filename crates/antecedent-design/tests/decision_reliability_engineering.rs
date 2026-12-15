//! Engineering tests of the surface `decision_reliability.rs` covers. `decision_reliability.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../src/identity_laws.rs"]
#[allow(dead_code, reason = "each fixture uses a subset of the shared laws")]
mod identity_laws;

use antecedent_design::decision_reliability::{
    CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment, SourceParadigm,
    StreamId, StreamPurpose, WithinStreamDependence,
};

fn stream(purpose: StreamPurpose, replicate: u64) -> StreamId {
    StreamId::new(20_240, purpose, replicate, "test_stream")
}

/// A shared-simulation carrier of exactly enumerated per-draw utilities.
fn carrier(columns: &[(&str, Vec<f64>)]) -> DecisionDraws {
    let n = columns[0].1.len();
    let shared = DrawSegment::whole(stream(StreamPurpose::Selection, 0), n);
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "test".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: columns
            .iter()
            .map(|(id, utilities)| CandidateDraws {
                id: (*id).to_owned(),
                utilities: utilities.clone(),
                segment: shared.clone(),
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

/// `DecisionDraws::canonical_order` and `digest_hex`: candidates are a set keyed by id, so
/// listing them in another order keeps both digests, and a changed utility (by bits, so
/// `-0.0` is not `0.0`) or a dropped candidate changes them. Draws are ordered: reversing a
/// candidate's utilities changes the digest. Even an unvalidated carrier that repeats an id
/// has one digest whatever the listing order.
#[test]
fn identity_site_decision_draws_are_keyed_by_candidate_id() {
    let columns = [
        ("a", vec![1.0, 2.0, 3.0, 4.0]),
        ("b", vec![0.0, 1.0, 0.0, 1.0]),
        ("c", vec![4.0, 3.0, 2.0, 1.0]),
    ];
    let base = carrier(&columns);
    let mut reversed_columns = columns.clone();
    reversed_columns.reverse();
    let reversed = carrier(&reversed_columns);
    assert_eq!(base.digest_hex(), reversed.digest_hex());
    assert_eq!(base.candidate_set_digest(), reversed.candidate_set_digest());
    assert_ne!(base.digest_hex(), carrier(&columns[1..]).digest_hex());
    let mut signed_zero = columns.clone();
    signed_zero[1].1[0] = -0.0;
    assert_ne!(base.digest_hex(), carrier(&signed_zero).digest_hex());
    let mut reordered_draws = columns.clone();
    reordered_draws[0].1.reverse();
    assert_ne!(base.digest_hex(), carrier(&reordered_draws).digest_hex());

    let repeated = [columns[0].clone(), ("a", vec![9.0, 9.0, 9.0, 9.0]), columns[1].clone()];
    let mut repeated_reversed = repeated.clone();
    repeated_reversed.reverse();
    assert!(carrier(&repeated).validate().is_err());
    assert_eq!(carrier(&repeated).digest_hex(), carrier(&repeated_reversed).digest_hex());
    let listed = columns.clone();
    identity_laws::set_laws(&listed, |items| {
        if items
            .iter()
            .enumerate()
            .any(|(i, item)| items[..i].iter().any(|earlier| earlier.0 == item.0))
        {
            return None;
        }
        let draws = carrier(items);
        let ids: Vec<String> = draws
            .canonical_order()
            .iter()
            .map(|&index| draws.candidates[index].id.clone())
            .collect();
        Some((ids, draws.digest_hex()))
    });
}
