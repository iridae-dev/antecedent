//! Fuzz the adaptive inference result and monitoring contract artifacts (metadata and checked decode).
#![no_main]

use antecedent_core::ExecutionContext;
use antecedent_io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact;
use antecedent_io_core::adaptive_monitoring_contract_artifact::AdaptiveMonitoringContractArtifact;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let ctx = ExecutionContext::production_default(0);
    assert_eq!(
        AdaptiveInferenceResultArtifact::decode_unchecked(data).is_ok(),
        AdaptiveInferenceResultArtifact::decode_unchecked(data).is_ok()
    );
    assert_eq!(
        AdaptiveInferenceResultArtifact::from_bytes(data, None, &ctx).is_ok(),
        AdaptiveInferenceResultArtifact::from_bytes(data, None, &ctx).is_ok()
    );
    assert_eq!(
        AdaptiveMonitoringContractArtifact::decode_unchecked(data).is_ok(),
        AdaptiveMonitoringContractArtifact::decode_unchecked(data).is_ok()
    );
    assert_eq!(
        AdaptiveMonitoringContractArtifact::from_bytes(data, None).is_ok(),
        AdaptiveMonitoringContractArtifact::from_bytes(data, None).is_ok()
    );
});
