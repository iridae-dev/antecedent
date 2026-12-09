//! Fuzz the artifact decoders of the antecedent-io formats. The first byte selects one format;
//! the remainder is fed to its byte decoders and, where the decoded value re-encodes, to its
//! encoder.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::categorical_treatment_artifact::CategoricalTreatmentArtifact;
use antecedent_io::cyclic_system_artifact::{
    consume_cyclic_artifact, consume_cyclic_artifact_with_request, cyclic_decode_admission,
};
use antecedent_io::effect_constancy_artifact::EffectConstancyArtifact;
use antecedent_io::external_cyclic_artifact::{
    consume_external_cyclic_artifact, inspect_external_cyclic_artifact,
};
use antecedent_io::latent_class_artifact::LatentClassArtifact;
use antecedent_io::learned_trial_wire::LearnedTrialWire;
use antecedent_io::measured_inference::MeasuredExpectation;
use antecedent_io::mechanism_discrepancy_artifact::MechanismDiscrepancyArtifact;
use antecedent_io::nonlinear_mediation_artifact::NonlinearMediationArtifact;
use antecedent_io::period_refresh_artifact::{PeriodRefreshArtifactWire, PeriodRefreshSummaryWire};
use antecedent_io::predictive_assessment_artifact::PredictiveAssessmentArtifact;
use antecedent_io::temporal_initial_state_artifact::{
    TemporalInitialStateArtifactWire, TemporalInitialStateConsumeLimits,
};
use antecedent_io::temporal_interval_artifact::{
    TemporalIntervalArtifactWire, TemporalIntervalConsumeLimits,
};
use antecedent_io::vector_treatment_artifact::VectorTreatmentArtifact;
use antecedent_io_core::{RetainedArtifactIdentity, from_cbor};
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
    match selector % 14 {
        0 => {
            if let Ok(artifact) = CategoricalTreatmentArtifact::from_bytes(body, None) {
                let _ = artifact.to_bytes("fuzz");
            }
            let _ = CategoricalTreatmentArtifact::from_bytes_expecting(body, None, &retained(body));
        }
        1 => {
            let _ = consume_cyclic_artifact(body, "", &ctx);
            let _ = consume_cyclic_artifact_with_request(body, "", &ctx);
            let _ = cyclic_decode_admission(body, &ctx);
        }
        2 => {
            if let Ok(artifact) = EffectConstancyArtifact::from_bytes(body, None) {
                let _ = artifact.to_bytes("fuzz");
            }
        }
        3 => {
            let _ = consume_external_cyclic_artifact(body, "", None, &ctx);
            let _ = inspect_external_cyclic_artifact(body);
        }
        4 => {
            if let Ok(artifact) = LatentClassArtifact::from_bytes(body, None) {
                let _ = artifact.to_bytes("fuzz");
            }
        }
        5 => {
            if let Ok(wire) = LearnedTrialWire::consume(body) {
                let _ = wire.verify();
                let _ = wire.identity();
                let _ = wire.export();
            }
            let _ = LearnedTrialWire::consume_expecting(body, &retained(body));
        }
        6 => {
            let _ = antecedent_io::artifact_codec::container_kind(body);
        }
        7 => {
            if let Ok(artifact) = MechanismDiscrepancyArtifact::from_bytes(body, None) {
                let _ = artifact.to_bytes("fuzz");
            }
        }
        8 => {
            if let Ok(artifact) = NonlinearMediationArtifact::from_bytes(body, None) {
                let _ = artifact.to_bytes("fuzz");
            }
        }
        9 => {
            assert_eq!(
                PeriodRefreshArtifactWire::decode(body).is_ok(),
                PeriodRefreshArtifactWire::decode(body).is_ok()
            );
            let _ = PeriodRefreshArtifactWire::consume(body);
            assert_eq!(
                PeriodRefreshSummaryWire::decode(body).is_ok(),
                PeriodRefreshSummaryWire::decode(body).is_ok()
            );
            let _ = PeriodRefreshSummaryWire::consume(body);
        }
        10 => {
            if let Ok(artifact) = PredictiveAssessmentArtifact::from_bytes(body, None, &ctx) {
                let _ = artifact.to_bytes("fuzz");
            }
        }
        11 => {
            let limits = TemporalIntervalConsumeLimits::default();
            assert_eq!(
                TemporalIntervalArtifactWire::decode(body).is_ok(),
                TemporalIntervalArtifactWire::decode(body).is_ok()
            );
            invariants::checked(
                TemporalIntervalArtifactWire::consume(body, &limits, &ctx).map(|t| t.1),
            );
            invariants::checked(TemporalIntervalArtifactWire::measure(body, "", &limits, &ctx));
            if let Some((&len, rest)) = body.split_first() {
                let (expectation, artifact) = rest.split_at(rest.len().min(usize::from(len)));
                if let Ok(expected) = from_cbor::<MeasuredExpectation>(expectation) {
                    invariants::checked(TemporalIntervalArtifactWire::consume_measured(
                        artifact, &expected, &limits, &ctx,
                    ));
                }
            }
        }
        12 => {
            let limits = TemporalInitialStateConsumeLimits::default();
            assert_eq!(
                TemporalInitialStateArtifactWire::decode(body).is_ok(),
                TemporalInitialStateArtifactWire::decode(body).is_ok()
            );
            let _ = TemporalInitialStateArtifactWire::consume(body, &limits);
        }
        _ => {
            if let Ok(artifact) = VectorTreatmentArtifact::from_bytes(body, None) {
                let _ = artifact.to_bytes("fuzz");
            }
        }
    }
});
