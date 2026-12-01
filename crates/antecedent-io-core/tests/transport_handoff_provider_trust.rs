//! A transport handoff records which external trust level stood behind the
//! claim, so a reader of the artifact alone can tell attested from exact-request
//! verified. The label is part of the identity and is never native.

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
fn a_native_or_unverified_label_is_refused_and_an_edited_label_changes_identity() {
    for trust in [ProviderTrust::NativeSupported, ProviderTrust::Unverified] {
        assert_eq!(
            seal(trust).expect_err("not an external level"),
            TransportHandoffArtifactError::UnsupportedSemantics("provider trust label")
        );
    }
    let (artifact, meta) = seal(ProviderTrust::ExternallyAttested).expect("attested");

    // Relabelling attested as verified without resealing is an identity mismatch.
    let mut upgraded = meta.clone();
    upgraded.provider_trust = Some("verified_extension".into());
    assert_eq!(
        TransportHandoffArtifact::from_meta(&upgraded, None).expect_err("identity changed"),
        TransportHandoffArtifactError::IdentityMismatch { field: "identity" }
    );
    // A resealed upgrade is a different artifact the consumer's retained identity refuses.
    TransportHandoffArtifact::reseal_identity(&mut upgraded);
    assert_eq!(
        TransportHandoffArtifact::from_meta(&upgraded, Some(artifact.identity()))
            .expect_err("retained identity differs"),
        TransportHandoffArtifactError::IdentityMismatch { field: "retained_identity" }
    );
    // Native is not a representable label.
    let mut native = meta;
    native.provider_trust = Some("native_supported".into());
    TransportHandoffArtifact::reseal_identity(&mut native);
    assert_eq!(
        TransportHandoffArtifact::from_meta(&native, None).expect_err("native label"),
        TransportHandoffArtifactError::UnsupportedSemantics("provider trust label")
    );
}
