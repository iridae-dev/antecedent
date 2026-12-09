//! Fuzz the artifact decoders of the antecedent-design formats. The first byte selects one
//! format; the remainder is fed to its byte decoders and, where the decoded value re-encodes
//! or replays, to that step.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_design::RepairConsumeLimits;
use antecedent_design::composition_bundle::{
    BundleConsumer, BundleLimits, CompositionBundle, SuppliedSources,
};
use antecedent_design::composition_verifiers::{describe_artifact, detect_node_kind};
use antecedent_design::evidence_plan_artifact::{EvidencePlanArtifact, EvidencePlanReadLimits};
use antecedent_design::intervention_schedule_decision::{
    consume_program_schedule_bundle, inspect_program_schedule_bundle,
};
use antecedent_io_core::RetainedArtifactIdentity;
use libfuzzer_sys::fuzz_target;

/// Manifest kinds of the integrated schedule artifacts, decoded through the bundle entry points.
const SCHEDULE_DECISION_KIND: &str = "integrated_schedule_decision_v1";
const SCHEDULE_EVIDENCE_KIND: &str = "integrated_schedule_evidence_v1";
/// Manifest kind of the scientific bridge node that the composition verifiers describe.
const SCIENTIFIC_BRIDGE_KIND: &str = "scientific_bridge_v1";

fn retained(bytes: &[u8]) -> RetainedArtifactIdentity {
    let mut digest = [0_u8; 32];
    let n = bytes.len().min(32);
    digest[..n].copy_from_slice(&bytes[..n]);
    RetainedArtifactIdentity::new(SemanticDigest::from_bytes(digest))
}

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let ctx = ExecutionContext::production_default(0);
    match selector % 4 {
        0 => {
            let limits = BundleLimits::default();
            if let Ok(bundle) = CompositionBundle::from_bytes(body, "", &limits) {
                let _ = bundle.to_bytes("fuzz", &limits);
            }
            let _ = CompositionBundle::from_bytes_expecting(body, "", &limits, &retained(body));
            let _ = BundleConsumer::new().consume(body, &limits, "", &SuppliedSources::default());
        }
        1 => {
            if let Ok(plan) = EvidencePlanArtifact::from_bytes(body) {
                let _ = plan.consume(RepairConsumeLimits::default(), &ctx);
            }
            let _ = EvidencePlanArtifact::from_bytes_with_limits(
                body,
                EvidencePlanReadLimits::default(),
            );
            let _ = EvidencePlanArtifact::from_bytes_expecting(body, &retained(body));
        }
        2 => {
            let _ = inspect_program_schedule_bundle(body, "");
            let _ = consume_program_schedule_bundle(body, "", [0_u8; 32], &ctx);
            std::hint::black_box([SCHEDULE_DECISION_KIND, SCHEDULE_EVIDENCE_KIND]);
        }
        _ => {
            if let Some(kind) = detect_node_kind(body) {
                let _ = describe_artifact(kind, body);
            }
            std::hint::black_box(SCIENTIFIC_BRIDGE_KIND);
        }
    }
});
