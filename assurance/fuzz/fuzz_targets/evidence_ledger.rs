//! Fuzz the evidence ledger export artifact decode (bounds, source graph, identity re-derivation).
#![no_main]

use antecedent_io_core::evidence_ledger_artifact::EvidenceLedgerArtifact;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    assert_eq!(
        EvidenceLedgerArtifact::from_bytes(data, None).is_ok(),
        EvidenceLedgerArtifact::from_bytes(data, None).is_ok()
    );
});
