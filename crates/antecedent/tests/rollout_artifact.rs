//! Independent finite source-state, terminal decision and ranking acceptance.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::design_ranking::{DesignRankingRequestWire, evaluate};
use antecedent::design::rollout_artifact::consume;
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_design::decision_artifact::source_digest;
use antecedent_design::rollout_artifact::{
    RolloutArtifact, RolloutExpectation, RolloutSource, StateInterpretation,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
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
fn rollout_finite_source_and_ranking_replay_match_independent_bet_truth() {
    antecedent::evidence_unit!("capability", "composition.rollout_state");
    for posterior in [false, true] {
        let artifact = fixture(posterior);
        let bytes = artifact.to_bytes("rollout").unwrap();
        let decoded = consume(&bytes, &artifact.binding).unwrap();
        assert_eq!(decoded.digest, artifact.digest);
        let ranking = antecedent_design::design_ranking_artifact::consume(
            &decoded.ranking_artifact,
            &antecedent_design::design_ranking_artifact::ConsumeExpectation::default(),
        )
        .unwrap();
        assert!(
            (antecedent_design::design_ranking_artifact::DesignRankingArtifactWire::from_bytes(
                &decoded.ranking_artifact
            )
            .unwrap()
            .prior_expected_utility
                - pin("prior_expected_utility").as_f64().unwrap())
            .abs()
                < 1e-12
        );
        assert!((ranking.ranking.entries[0].evsi - pin("evsi").as_f64().unwrap()).abs() < 1e-12);
        assert!((ranking.ranking.entries[0].evpi - pin("evpi").as_f64().unwrap()).abs() < 1e-12);
        assert_eq!(decoded.binding.source.trust, artifact.binding.source.trust);
        assert_eq!(decoded.binding.source.calibration, DistributionCalibration::NotMeasured);
    }
}
