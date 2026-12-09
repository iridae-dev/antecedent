//! Fuzz the counterfactual transport artifacts: wire decode, transported-counterfactual consume, sampled transport decode.
#![no_main]

use antecedent_io::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportArtifactWire;
use antecedent_io_core::counterfactual_transport_wire::CounterfactualTransportArtifactWire;
use antecedent_io_core::transported_counterfactual_artifact::TransportedCounterfactualArtifact;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    assert_eq!(
        CounterfactualTransportArtifactWire::decode(data).is_ok(),
        CounterfactualTransportArtifactWire::decode(data).is_ok()
    );
    assert_eq!(
        TransportedCounterfactualArtifact::from_bytes(data, None).is_ok(),
        TransportedCounterfactualArtifact::from_bytes(data, None).is_ok()
    );
    assert_eq!(
        SampledCounterfactualTransportArtifactWire::decode(data).is_ok(),
        SampledCounterfactualTransportArtifactWire::decode(data).is_ok()
    );
});
