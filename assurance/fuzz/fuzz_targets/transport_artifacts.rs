//! Fuzz the estimator-bound transport artifacts: joint Bayesian, ADMG conditional (and its
//! obstruction), mz and z transport. Each decodes, then replays under the default limits.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

use antecedent_core::ExecutionContext;
use antecedent_io::admg_conditional_transport_artifact::{
    AdmgConditionalArtifactWire, AdmgConditionalConsumeLimits, AdmgConditionalObstructionWire,
};
use antecedent_io::joint_bayesian_transport_artifact::{
    JointBayesianArtifactWire, JointBayesianConsumeLimits,
};
use antecedent_io::mz_transport_artifact::{MzTransportArtifactWire, MzTransportConsumeLimits};
use antecedent_io::z_transport_artifact::ZTransportArtifactWire;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let ctx = ExecutionContext::production_default(0);
    assert_eq!(
        JointBayesianArtifactWire::decode(data).is_ok(),
        JointBayesianArtifactWire::decode(data).is_ok()
    );
    let _ = JointBayesianArtifactWire::consume_with_limits(
        data,
        JointBayesianConsumeLimits::default(),
        &ctx,
    );
    assert_eq!(
        AdmgConditionalArtifactWire::decode(data).is_ok(),
        AdmgConditionalArtifactWire::decode(data).is_ok()
    );
    let _ = AdmgConditionalArtifactWire::consume_with_limits(
        data,
        AdmgConditionalConsumeLimits::default(),
        &ctx,
    );
    assert_eq!(
        AdmgConditionalObstructionWire::decode(data).is_ok(),
        AdmgConditionalObstructionWire::decode(data).is_ok()
    );
    let _ = AdmgConditionalObstructionWire::consume(data, &ctx);
    assert_eq!(
        MzTransportArtifactWire::decode(data).is_ok(),
        MzTransportArtifactWire::decode(data).is_ok()
    );
    let _ = MzTransportArtifactWire::consume_with_limits(
        data,
        MzTransportConsumeLimits::default(),
        &ctx,
    );
    assert_eq!(
        ZTransportArtifactWire::decode(data).is_ok(),
        ZTransportArtifactWire::decode(data).is_ok()
    );
    let _ = ZTransportArtifactWire::consume(data, &ctx);
});
