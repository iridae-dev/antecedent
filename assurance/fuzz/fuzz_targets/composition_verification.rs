//! Fuzz the composition verification artifact: bounded decode with stored-identity re-derivation.
#![no_main]

use antecedent_io_core::composition_verification_artifact::CompositionVerificationArtifact;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    assert_eq!(
        CompositionVerificationArtifact::from_bytes(data, None).is_ok(),
        CompositionVerificationArtifact::from_bytes(data, None).is_ok()
    );
});
