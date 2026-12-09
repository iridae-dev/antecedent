//! Fuzz the artifact decoders of the formats defined in the facade crate. The first byte
//! selects one format; the remainder is the artifact, replayed under default limits and
//! re-encoded when it decodes.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent::PreparedStudy;
use antecedent::analysis::TransportGridState;
use antecedent::analysis::longitudinal_joint_sensitivity::consume_longitudinal_joint_sensitivity;
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_expr::ExactEvaluationLimits;
use libfuzzer_sys::fuzz_target;

/// Manifest kind of the transport grid container, whose module is private to the facade.
const TRANSPORT_GRID_KIND: &str = "transport_grid";

fn digest(bytes: &[u8]) -> SemanticDigest {
    let mut raw = [0_u8; 32];
    let n = bytes.len().min(32);
    raw[..n].copy_from_slice(&bytes[..n]);
    SemanticDigest::from_bytes(raw)
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    match selector % 2 {
        0 => {
            std::hint::black_box(TRANSPORT_GRID_KIND);
            if let Ok((_, result)) = PreparedStudy::<TransportGridState>::consume(
                body,
                ExactEvaluationLimits::default(),
                &ctx,
            ) {
                let _ = result.export();
            }
        }
        _ => {
            if let Ok(artifact) = consume_longitudinal_joint_sensitivity(
                body,
                digest(body),
                digest(body.get(32..).unwrap_or(&[])),
                &ctx,
            ) {
                let _ = artifact.to_bytes();
            }
        }
    }
});
