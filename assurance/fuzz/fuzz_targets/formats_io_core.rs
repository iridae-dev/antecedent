//! Fuzz the artifact decoders of the antecedent-io-core formats. The first byte selects one
//! format; the remainder is fed to its byte decoders and, where the decoded value re-encodes,
//! to its encoder.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_identify::SidLimits;
use antecedent_io_core::RetainedArtifactIdentity;
use antecedent_io_core::bridge_artifact::{
    ScientificBridgeAny, ScientificBridgeArtifact, ScientificBridgeDrawsArtifact,
};
use antecedent_io_core::compact_export::{CompactExport, ExportLimits};
use antecedent_io_core::compiled_study::{self, StudyInvariant};
use antecedent_io_core::frozen_scores_artifact::{FrozenScoreTable, FrozenScoresIntakeLimits};
use antecedent_io_core::patient_surrogate::StoredPatientSurrogate;
use antecedent_io_core::recalc_receipt_artifact::RecalcReceiptArtifact;
use antecedent_io_core::staleness_artifact::StalenessBaselineWire;
use antecedent_io_core::temporal_counterfactual_artifact::TemporalCounterfactualArtifact;
use antecedent_io_core::temporal_counterfactual_general_artifact::GeneralTemporalCounterfactualArtifact;
use antecedent_io_core::transport_certificate::{
    StructuralTransportCertificateWire, read_bounded_transport_artifact,
};
use libfuzzer_sys::fuzz_target;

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
    match selector % 10 {
        0 => {
            let limits = ExportLimits::default();
            if let Ok(export) = CompactExport::consume(body, &limits, "") {
                let _ = export.to_bytes("fuzz");
            }
            let _ = CompactExport::consume_expecting(body, &limits, "", &retained(body));
        }
        1 => {
            assert_eq!(StudyInvariant::decode(body).is_ok(), StudyInvariant::decode(body).is_ok());
            let _ = StudyInvariant::decode_expecting(body, &retained(body));
            let _ = compiled_study::open(body, "", &|_| None, false);
            let _ = compiled_study::source_content_digest(body, &[]);
        }
        2 => {
            let limits = FrozenScoresIntakeLimits::default();
            if let Ok(table) = FrozenScoreTable::from_bytes(body, None) {
                let _ = table.to_bytes("fuzz");
            }
            assert_eq!(
                FrozenScoreTable::from_bytes_within(body, None, &limits).is_ok(),
                FrozenScoreTable::from_bytes_within(body, None, &limits).is_ok()
            );
            let _ = FrozenScoreTable::from_bytes_expecting(body, None, &retained(body));
        }
        3 => {
            assert_eq!(
                StoredPatientSurrogate::decode(body).is_ok(),
                StoredPatientSurrogate::decode(body).is_ok()
            );
            let _ = StoredPatientSurrogate::decode_expecting(body, &retained(body));
            let zero = SemanticDigest::from_bytes([0_u8; 32]);
            let _ = StoredPatientSurrogate::open(body, zero, zero);
        }
        4 => {
            assert_eq!(
                ScientificBridgeAny::from_bytes(body, None).is_ok(),
                ScientificBridgeAny::from_bytes(body, None).is_ok()
            );
            let _ = ScientificBridgeAny::shape(body);
            assert_eq!(
                ScientificBridgeArtifact::from_bytes(body, None).is_ok(),
                ScientificBridgeArtifact::from_bytes(body, None).is_ok()
            );
            let _ = ScientificBridgeArtifact::from_bytes_expecting(body, None, &retained(body));
            assert_eq!(
                ScientificBridgeDrawsArtifact::from_bytes(body, None).is_ok(),
                ScientificBridgeDrawsArtifact::from_bytes(body, None).is_ok()
            );
        }
        5 => {
            let _ = StalenessBaselineWire::consume(body);
            let _ = StalenessBaselineWire::consume_admitted(body, &ctx);
            let _ = StalenessBaselineWire::consume_expecting(body, &retained(body));
        }
        6 => {
            if let Ok(artifact) =
                GeneralTemporalCounterfactualArtifact::from_bytes(body, None, &ctx)
            {
                let _ = artifact.to_bytes("fuzz");
            }
        }
        7 => {
            if let Ok(artifact) = TemporalCounterfactualArtifact::from_bytes(body, None, &ctx) {
                let _ = artifact.to_bytes("fuzz");
            }
            let _ = TemporalCounterfactualArtifact::from_bytes_within(body, None, &ctx, 1 << 16);
        }
        8 => {
            let _ = StructuralTransportCertificateWire::consume(body, SidLimits::default(), &ctx);
            let _ = read_bounded_transport_artifact(body, &ctx);
        }
        _ => {
            if let Ok(receipt) = RecalcReceiptArtifact::from_bytes_within(body, None, 1 << 20) {
                let bytes = receipt.to_bytes("fuzz").expect("a validated receipt is encodable");
                let replay = RecalcReceiptArtifact::from_bytes(&bytes, Some(receipt.receipt_identity()))
                    .expect("the encoded receipt retains its identity");
                assert_eq!(receipt.plan_identity(), replay.plan_identity());
            }
            let _ = RecalcReceiptArtifact::from_bytes_expecting_in(body, None, &retained(body), &ctx);
        }
    }
});
