//! Engineering tests of the surface `transport_handoff_provider_trust.rs` covers. `transport_handoff_provider_trust.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_contract::ProviderTrust;
use antecedent_contract::evidence_ledger::{SourceId, TransportIdentity};
use antecedent_contract::interface_contract::{
    ConsumedPort, ContractOperation, InterfaceContract, SupportDomain,
};
use antecedent_contract::provider_transport::{TransportedClaimOffer, TransportedInputPolicy};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::SemanticDigest;
use antecedent_io_core::transport_handoff_artifact::{
    TransportHandoffArtifact, TransportHandoffArtifactError,
};

fn quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:recovery".into(),
        variable_name: "recovery".into(),
        role: QuantityRole::Outcome,
        units: "days".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

fn offer() -> TransportedClaimOffer {
    TransportedClaimOffer {
        component: "transport_result".into(),
        port: "effect".into(),
        quantity: quantity(),
        semantic_identity: "estimand:recovery_under_treatment".into(),
        support: SupportDomain::Real,
        operations: [ContractOperation::Mean].into_iter().collect(),
        uncertainty: None,
        transport: TransportIdentity {
            source_populations: vec!["trial_a".into()],
            target_population: "target".into(),
            selection_diagram: digest(7),
            assumptions: vec!["recovery mechanism invariant across populations".into()],
        },
        evidence: [SourceId::from_digest(digest(5))].into_iter().collect(),
    }
}

fn consumer() -> InterfaceContract {
    InterfaceContract {
        component: "downstream".into(),
        produces: Vec::new(),
        consumes: vec![ConsumedPort::new(
            "effect",
            quantity(),
            "estimand:recovery_under_treatment",
            SupportDomain::Real,
            [ContractOperation::Mean],
        )],
    }
}

fn seal(
    trust: ProviderTrust,
) -> Result<
    (
        TransportHandoffArtifact,
        antecedent_io_core::transport_handoff_artifact::TransportHandoffMeta,
    ),
    TransportHandoffArtifactError,
> {
    TransportHandoffArtifact::seal_with_provider_trust(
        &offer(),
        &consumer(),
        "effect",
        TransportedInputPolicy::AcceptsTransported,
        trust,
    )
}

#[test]
fn the_trust_level_is_recoverable_from_the_artifact_and_part_of_its_identity() {
    let (attested, attested_meta) = seal(ProviderTrust::ExternallyAttested).expect("attested");
    let (verified, verified_meta) = seal(ProviderTrust::ExactRequestVerified).expect("verified");
    let (plain, plain_meta) = TransportHandoffArtifact::seal(
        &offer(),
        &consumer(),
        "effect",
        TransportedInputPolicy::AcceptsTransported,
    )
    .expect("unlabelled");

    assert_eq!(attested_meta.provider_trust.as_deref(), Some("externally_attested"));
    assert_eq!(verified_meta.provider_trust.as_deref(), Some("verified_extension"));
    assert_eq!(plain_meta.provider_trust, None);
    assert_eq!(attested.provider_trust(), Some(ProviderTrust::ExternallyAttested));
    assert_eq!(verified.provider_trust(), Some(ProviderTrust::ExactRequestVerified));
    assert_eq!(plain.provider_trust(), None);

    // The same claim at a different trust level is a different artifact.
    assert_ne!(attested.identity(), verified.identity());
    assert_ne!(attested.identity(), plain.identity());
    // Neither is native target data.
    assert!(!verified.is_native_target_data());

    // Round trip through bytes keeps the label.
    let bytes = TransportHandoffArtifact::to_bytes_with_provider_trust(
        &offer(),
        &consumer(),
        "effect",
        TransportedInputPolicy::AcceptsTransported,
        ProviderTrust::ExactRequestVerified,
        "handoff",
    )
    .expect("bytes");
    let consumed =
        TransportHandoffArtifact::from_bytes(&bytes, Some(verified.identity())).expect("consumes");
    assert_eq!(consumed.provider_trust(), Some(ProviderTrust::ExactRequestVerified));
}

#[test]
fn retained_handoff_refuses_relabelled_trust_or_new_required_features() {
    let (_, plain) = TransportHandoffArtifact::seal(
        &offer(),
        &consumer(),
        "effect",
        TransportedInputPolicy::AcceptsTransported,
    )
    .unwrap();
    let cases = [
        (None, plain),
        (
            Some(ProviderTrust::ExternallyAttested),
            seal(ProviderTrust::ExternallyAttested).unwrap().1,
        ),
        (
            Some(ProviderTrust::ExactRequestVerified),
            seal(ProviderTrust::ExactRequestVerified).unwrap().1,
        ),
    ];
    for (expected, meta) in &cases {
        let bytes = TransportHandoffArtifact::meta_to_bytes(meta, "handoff").unwrap();
        let restored = TransportHandoffArtifact::from_bytes(&bytes, Some(&meta.identity)).unwrap();
        assert_eq!(restored.provider_trust(), *expected);
        assert!(!restored.is_native_target_data());
        for (replacement, other) in &cases {
            if replacement == expected {
                continue;
            }
            let mut changed = meta.clone();
            changed.provider_trust.clone_from(&other.provider_trust);
            TransportHandoffArtifact::reseal_identity(&mut changed);
            let bytes = TransportHandoffArtifact::meta_to_bytes(&changed, "handoff").unwrap();
            assert_eq!(
                TransportHandoffArtifact::from_bytes(&bytes, Some(&meta.identity)).unwrap_err(),
                TransportHandoffArtifactError::IdentityMismatch { field: "retained_identity" },
                "handoff_relabelled_trust"
            );
        }
        for names in [vec!["a"], vec!["a", "b"], vec!["b", "a"], vec!["a", "a"]] {
            let mut changed = meta.clone();
            changed.required_features = names.into_iter().map(str::to_owned).collect();
            TransportHandoffArtifact::reseal_identity(&mut changed);
            let bytes = TransportHandoffArtifact::meta_to_bytes(&changed, "handoff").unwrap();
            assert_eq!(
                TransportHandoffArtifact::from_bytes(&bytes, None).unwrap_err(),
                TransportHandoffArtifactError::UnsupportedSemantics("required feature"),
                "handoff_required_features"
            );
        }
    }
    for invalid in [ProviderTrust::NativeSupported, ProviderTrust::Unverified] {
        assert_eq!(
            seal(invalid).unwrap_err(),
            TransportHandoffArtifactError::UnsupportedSemantics("provider trust label")
        );
    }
}
