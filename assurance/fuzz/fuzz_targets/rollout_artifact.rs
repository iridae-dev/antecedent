//! Fuzz the rollout artifact. The first byte is the length of a CBOR expectation the consumer
//! retained (an undecodable one is skipped); the remainder is the artifact.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_design::rollout_artifact::{RolloutArtifact, RolloutExpectation, consume};
use antecedent_io_core::from_cbor;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    assert_eq!(
        RolloutArtifact::from_bytes(data).is_ok(),
        RolloutArtifact::from_bytes(data).is_ok()
    );
    let Some((&len, rest)) = data.split_first() else {
        return;
    };
    let (expectation, body) = rest.split_at(rest.len().min(usize::from(len)));
    if let Ok(expected) = from_cbor::<RolloutExpectation>(expectation) {
        let _ = consume(body, &expected);
    }
});
