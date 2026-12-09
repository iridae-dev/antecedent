//! Fuzz the inverse query artifact: container parts, then full decode with no expected identity.
#![no_main]

use antecedent_design::inverse_query_artifact::{InverseQueryArtifact, decode_parts};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    assert_eq!(decode_parts(data).is_ok(), decode_parts(data).is_ok());
    assert_eq!(
        InverseQueryArtifact::from_bytes(data, None).is_ok(),
        InverseQueryArtifact::from_bytes(data, None).is_ok()
    );
});
