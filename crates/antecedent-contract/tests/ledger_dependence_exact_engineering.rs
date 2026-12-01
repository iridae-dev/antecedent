//! Engineering tests of the surface `ledger_dependence_exact.rs` covers. `ledger_dependence_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, RequestedReading,
    check_propagation_with_ledger,
};

fn source(ledger: &mut EvidenceLedger, label: &str, rows: &[u8]) -> SourceId {
    ledger
        .add_source(SourceDeclaration::new(label, SourceKind::ObservationSet).with_observations(
            rows.iter().copied().map(|r| ObservationId::from_key("trial", &[r])),
        ))
        .expect("source")
}

struct World {
    ledger: EvidenceLedger,
    a: SourceId,
    b: SourceId,
    c: SourceId,
    d: SourceId,
}

fn world() -> World {
    let mut ledger = EvidenceLedger::new();
    let a = source(&mut ledger, "a", &[1, 2, 3]);
    let b = source(&mut ledger, "b", &[3, 4]);
    let c = source(&mut ledger, "c", &[7, 8]);
    let d = source(&mut ledger, "d", &[4, 9]);
    World { ledger, a, b, c, d }
}

fn input(id: &str, evidence: SourceId) -> PropagationInput {
    PropagationInput {
        id: id.into(),
        evidence_id: evidence.to_hex(),
        role: InputRole::Estimate,
        alignment: InputAlignment::MomentsOnly,
    }
}

fn request(inputs: Vec<PropagationInput>, dependence: PropagationDependence) -> PropagationRequest {
    PropagationRequest {
        operation: PropagationOperation::Sum,
        inputs,
        dependence,
        reading: RequestedReading::Point,
    }
}

/// Declared independence is decided pair by pair from the rows: (a, c) is accepted with nothing
/// shared, and adding b (which shares row 3 with a) or pairing b with d (row 4) refuses.
#[test]
fn declared_independence_is_accepted_only_for_the_row_disjoint_inputs() {
    let w = world();
    let ok = check_propagation_with_ledger(
        &request(
            vec![input("x", w.a), input("z", w.c)],
            PropagationDependence::DeclaredIndependent,
        ),
        &w.ledger,
    )
    .expect("a and c share no row");
    assert!(ok.shared_evidence.is_empty());
    for (first, second) in [(w.a, w.b), (w.b, w.d)] {
        let error = check_propagation_with_ledger(
            &request(
                vec![input("x", first), input("y", second)],
                PropagationDependence::DeclaredIndependent,
            ),
            &w.ledger,
        )
        .expect_err("a row is shared");
        assert_eq!(
            error.detail,
            antecedent_core::reason_details::joint_law_propagation::SHARED_EVIDENCE_DECLARED_INDEPENDENT
        );
    }
    // Three-way: a, c and d are pairwise row-disjoint, so independence holds for the triple.
    let triple = check_propagation_with_ledger(
        &request(
            vec![input("x", w.a), input("z", w.c), input("w", w.d)],
            PropagationDependence::DeclaredIndependent,
        ),
        &w.ledger,
    )
    .expect("a, c, d are pairwise disjoint");
    assert!(triple.shared_evidence.is_empty());
}

