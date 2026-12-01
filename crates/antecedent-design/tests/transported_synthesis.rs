//! Transport-then-synthesize against hand-computed pools, with the ledger's
//! double-counting refusals and the transport uncertainty counted once.
//!
//! Oracles (all summaries estimate one target quantity):
//!
//! * native `y=1, v=1`; transported `y=2, v=1` with transport variance
//!   `0.5`: covariance `diag(1, 1.5)`, precisions `1` and `2/3`, pooled
//!   `(1 + 4/3) / (5/3) = 1.4`, variance `3/5`; without the transport error
//!   the pool is `1.5` with variance `0.5`, so the transport adds `0.1`.
//! * the same native summary and two claims through one shared transport
//!   (`y=2` and `y=3`, `v=1`, transport variance `0.5`): covariance
//!   `[[1,0,0],[0,1.5,.5],[0,.5,1.5]]`, weights `(.5,.25,.25)`, pooled `1.75`
//!   with variance `0.5` (not `1/3` ignoring the transport, not `3/7`
//!   counting the shared error twice).
//! * two distinct transports: diagonal `(1, 1.5, 1.5)`, pooled `13/7`,
//!   variance `3/7`.
//! * a transported prior `N(2, 1 + 0.5)` against native `y=1, v=1`:
//!   precision `5/3`, variance `0.6`, mean `1.4`.

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, SourceDeclaration, SourceId, SourceKind,
    TransportIdentity,
};
use antecedent_core::SemanticDigest;
use antecedent_design::transported_synthesis::{
    TransportedContribution, TransportedSynthesisMethod,
    synthesize_transported,
};

fn rows(start: u32, end: u32) -> Vec<ObservationId> {
    (start..end).map(|i| ObservationId::from_key("registry", &i.to_le_bytes())).collect()
}

fn transport(selection: u8) -> TransportIdentity {
    TransportIdentity {
        source_populations: vec!["trial_a".to_owned()],
        target_population: "registry".to_owned(),
        selection_diagram: SemanticDigest::from_bytes([selection; 32]),
        assumptions: vec!["outcome mechanism invariant".to_owned()],
    }
}

fn native(ledger: &mut EvidenceLedger, label: &str, start: u32, end: u32) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows(start, end)),
        )
        .unwrap()
}

fn claim(
    ledger: &mut EvidenceLedger,
    label: &str,
    kind: SourceKind,
    start: u32,
    end: u32,
    selection: u8,
) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, kind)
                .with_observations(rows(start, end))
                .with_lineage(Lineage::Original)
                .with_transport(transport(selection)),
        )
        .unwrap()
}

fn pool() -> TransportedSynthesisMethod {
    TransportedSynthesisMethod::Pool { sampling_covariance: None }
}

fn contribution(
    source: SourceId,
    estimate: f64,
    variance: f64,
    transport_variance: Option<f64>,
) -> TransportedContribution {
    TransportedContribution { source, estimate, sampling_variance: variance, transport_variance }
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

#[test]
fn one_transport_serving_two_claims_shares_its_error() {
    let mut ledger = EvidenceLedger::new();
    let cohort = native(&mut ledger, "registry cohort", 0, 100);
    // Two claims through the same transport identity, learned on disjoint rows.
    let first = claim(&mut ledger, "claim one", SourceKind::ExternalClaim, 1_000, 1_100, 1);
    let second = claim(&mut ledger, "claim two", SourceKind::ExternalClaim, 2_000, 2_100, 1);

    let out = synthesize_transported(
        &mut ledger,
        "shared transport",
        &[
            contribution(cohort, 1.0, 1.0, None),
            contribution(first, 2.0, 1.0, Some(0.5)),
            contribution(second, 3.0, 1.0, Some(0.5)),
        ],
        &pool(),
    )
    .unwrap();
    near(out.estimate, 1.75);
    near(out.variance, 0.5);
    near(out.transport_variance_added.unwrap(), 0.5 - 1.0 / 3.0);
    assert_eq!(out.transport_identities.len(), 1);

    // Contribution order is not part of the result.
    let mut again = EvidenceLedger::new();
    let c = native(&mut again, "registry cohort", 0, 100);
    let f = claim(&mut again, "claim one", SourceKind::ExternalClaim, 1_000, 1_100, 1);
    let s = claim(&mut again, "claim two", SourceKind::ExternalClaim, 2_000, 2_100, 1);
    let reordered = synthesize_transported(
        &mut again,
        "shared transport",
        &[
            contribution(s, 3.0, 1.0, Some(0.5)),
            contribution(c, 1.0, 1.0, None),
            contribution(f, 2.0, 1.0, Some(0.5)),
        ],
        &pool(),
    )
    .unwrap();
    near(reordered.estimate, out.estimate);
    near(reordered.variance, out.variance);
}

#[test]
fn distinct_transports_add_independent_errors() {
    let mut ledger = EvidenceLedger::new();
    let cohort = native(&mut ledger, "registry cohort", 0, 100);
    let first = claim(&mut ledger, "claim one", SourceKind::ExternalClaim, 1_000, 1_100, 1);
    let second = claim(&mut ledger, "claim two", SourceKind::ExternalClaim, 2_000, 2_100, 2);
    let out = synthesize_transported(
        &mut ledger,
        "two transports",
        &[
            contribution(cohort, 1.0, 1.0, None),
            contribution(first, 2.0, 1.0, Some(0.5)),
            contribution(second, 3.0, 1.0, Some(0.5)),
        ],
        &pool(),
    )
    .unwrap();
    near(out.estimate, 13.0 / 7.0);
    near(out.variance, 3.0 / 7.0);
    assert_eq!(out.transport_identities.len(), 2);
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

