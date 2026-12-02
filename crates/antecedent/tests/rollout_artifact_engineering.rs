//! Engineering tests of the surface `rollout_artifact.rs` covers. `rollout_artifact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::decision_artifact::source_digest;
use antecedent_design::rollout_artifact::{
    RolloutArtifact, RolloutExpectation, RolloutSource, StateInterpretation, consume,
    consume_expecting,
};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL;
use serde_json::json;

fn pin(key: &str) -> serde_json::Value {
    let value: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/composition/rollout/expected.json"
    ))
    .unwrap();
    value[key].clone()
}
fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "do(t=1)".into(),
        horizon: 0,
        functional_id: "state".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}
fn source(posterior: bool) -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        if posterior {
            DistributionMeaningWire::CausalFunctionalPosterior
        } else {
            DistributionMeaningWire::InterventionalPredictive
        },
        &[quantity("theta"), quantity("other")],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "finite-known-law".into(),
            provider_id: "declared-model".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "law-1".into(),
            causal_contract_id: "checked-source".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [2, 2],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: if posterior {
                DistributionTrust::NativeSupported
            } else {
                DistributionTrust::ExternalAttested
            },
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.25, 1., 0.75, 2.],
    )
    .unwrap()
}
fn fixture(posterior: bool) -> RolloutArtifact {
    let source = source(posterior);
    let digest = source_digest(&source);
    let q = source.quantities()[0].clone();
    let request: DesignRankingRequestWire = serde_json::from_value(json!({
        "decision": {"contract_identity":"bet-terminal", "utility_unit":"utility", "action_ids":["wait","bet"],
            "intercepts":[0.,-0.5],"slopes":[0.,1.],"prior":{"kind":"draws","states":pin("state_draws")}},
        "candidates":[{"semantic_id":"sample", "sample_size":2,"cost":{"amount":0.,"unit":"utility"},
            "signal":{"prior_id":"law-1","state_quantity":q,"observation_quantity":q,"rng_seed":3,
                "evidence_lineage":["law-1"],"conditional_independence":"iid_given_state"}, "provider":{"kind":"binomial"}}],
        "rng_seed":3,"source_digests":[digest]
    })).unwrap();
    let ranked =
        evaluate(request, &antecedent::prelude::ExecutionContext::production_default(0)).unwrap();
    let wire = ranked.artifact();
    let expected = RolloutExpectation {
        source: RolloutSource {
            identity: source.metadata().identity.clone(),
            trust: source.metadata().trust,
            calibration: source.metadata().calibration,
        },
        state: q,
        interpretation: if posterior {
            StateInterpretation::PosteriorState
        } else {
            StateInterpretation::InterventionalState
        },
        source_digest: digest,
        decision: wire.decision.clone(),
        ranking_identity: wire.digest.clone(),
    };
    RolloutArtifact::new(source.to_bytes("law").unwrap(), ranked.export("rank").unwrap(), expected)
        .unwrap()
}
#[test]
fn rollout_consume_expecting_binds_the_retained_bytes() {
    let artifact = fixture(false);
    let bytes = artifact.to_bytes("rollout").unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let plain = consume(&bytes, &artifact.binding).unwrap();
    let bound = consume_expecting(&bytes, &artifact.binding, &retained).unwrap();
    assert_eq!(bound.digest, plain.digest);
    let other = RetainedArtifactIdentity::of_bytes(b"another rollout");
    let refused = consume_expecting(&bytes, &artifact.binding, &other).unwrap_err();
    assert!(refused.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    // Altered bytes are not the retained artifact, whatever the rollout's own checks say.
    let mut altered = bytes.clone();
    let middle = altered.len() / 2;
    altered[middle] ^= 0x01;
    let refused = consume_expecting(&altered, &artifact.binding, &retained).unwrap_err();
    assert!(refused.to_string().contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
}
