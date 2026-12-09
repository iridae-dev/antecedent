//! Fuzz the transport handoff artifact: verified decode and metadata-only inspect.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_io_core::transport_handoff_artifact::TransportHandoffArtifact;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = TransportHandoffArtifact::inspect(data);
    assert_eq!(
        TransportHandoffArtifact::from_bytes(data, None).is_ok(),
        TransportHandoffArtifact::from_bytes(data, None).is_ok()
    );
});
