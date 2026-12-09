//! Fuzz the sequential evaluation artifact: bounded decode, then replay without an expectation.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_core::ExecutionContext;
use antecedent_design::sequential_evaluation_artifact::{SequentialEvaluationArtifact, consume};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let ctx = ExecutionContext::production_default(0);
    assert_eq!(
        SequentialEvaluationArtifact::from_bytes(data).is_ok(),
        SequentialEvaluationArtifact::from_bytes(data).is_ok()
    );
    let _ = consume(data, None, &ctx);
});
