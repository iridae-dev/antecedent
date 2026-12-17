//! A transport identity must state its assumptions and carry its claim to a
//! population that is not one of its sources, and a provider's source must
//! belong to the transport it stands behind: the ledger, the connection and the
//! handoff all refuse the same defects with the same detail.

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, SourceDeclaration, SourceKind, TransportIdentity,
};
use antecedent_contract::interface_contract::{
    ConsumedPort, ContractOperation, EvidenceBasis, InterfaceContract, SupportDomain,
};
use antecedent_contract::provider_transport::{
    ProviderTransportSource, SourceTrustRequirement, TRANSPORT_SOURCE_PORT, TransportedClaimOffer,
    TransportedInputPolicy, connect_bound_provider_source, hand_to_consumer,
    hand_to_consumer_from_sources, transport_source_consumer,
};
use antecedent_contract::{
    DistributionMeaning, ExternalCapability, ExternalScientificObject, ExternalTrustState,
    LawProviderContract, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::SemanticDigest;

fn quantity(population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:recovery".into(),
        variable_name: "recovery".into(),
        role: QuantityRole::Outcome,
        units: "days".into(),
        population_id: population.into(),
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

fn transport(sources: &[&str], target: &str, assumptions: &[&str]) -> TransportIdentity {
    TransportIdentity {
        source_populations: sources.iter().map(|s| (*s).to_owned()).collect(),
        target_population: target.to_owned(),
        selection_diagram: digest(7),
        assumptions: assumptions.iter().map(|s| (*s).to_owned()).collect(),
    }
}

const INVARIANT: &str = "recovery mechanism invariant across populations";

fn provider(population: &str, assumption: &str) -> ProviderTransportSource {
    let mut ledger = EvidenceLedger::new();
    let evidence = ledger
        .add_source(SourceDeclaration::new(
            format!("provider:{population}"),
            SourceKind::ExternalClaim,
        ))
        .expect("declared provider evidence");
    ProviderTransportSource {
        component: "provider".into(),
        object: ExternalScientificObject::Law(LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "lab".into(),
                object_id: "law".into(),
                version_id: "1.0".into(),
                snapshot_id: "snap".into(),
                request_id: "req".into(),
            },
            quantities: vec![quantity(population)],
            meaning: DistributionMeaning::InterventionalPredictive,
            capabilities: vec![ExternalCapability::Mean],
        }),
        trust: ExternalTrustState::ExternallyAttested { attestor: "lab".into() },
        quantity: quantity(population),
        semantic_identity: "estimand:recovery_under_treatment".into(),
        support: SupportDomain::Real,
        assumptions: vec![assumption.into()],
        evidence: EvidenceBasis::Declared([evidence].into_iter().collect()),
        requirement: SourceTrustRequirement::AttestationAccepted,
    }
}

fn claim_declaration(identity: TransportIdentity) -> SourceDeclaration {
    SourceDeclaration::new("claim", SourceKind::ExternalClaim).with_transport(identity)
}

#[test]
fn the_ledger_refuses_a_transport_without_assumptions() {
    let mut ledger = EvidenceLedger::new();
    let error = ledger
        .add_source(claim_declaration(transport(&["trial_a"], "target", &[])))
        .expect_err("no assumption supports nothing");
    assert_eq!(error.code, "invalid_argument");
    assert_eq!(error.detail, antecedent_core::reason_details::evidence_ledger::INVALID_DECLARATION);
    // The same identity with one assumption registers.
    ledger
        .add_source(claim_declaration(transport(&["trial_a"], "target", &[INVARIANT])))
        .expect("a stated assumption is accepted");
}

#[test]
fn the_ledger_refuses_a_target_that_is_one_of_its_sources() {
    let mut ledger = EvidenceLedger::new();
    let error = ledger
        .add_source(claim_declaration(transport(&["trial_a", "target"], "target", &[INVARIANT])))
        .expect_err("a population is not transported to itself");
    assert_eq!(error.code, "invalid_argument");
    assert_eq!(error.detail, antecedent_core::reason_details::evidence_ledger::INVALID_DECLARATION);
    assert!(error.message.contains("source populations"), "{}", error.message);
}

#[test]
fn a_provider_of_another_population_is_not_connected_to_the_transport() {
    let consumer = transport_source_consumer(
        "route",
        quantity("trial_c"),
        "estimand:recovery_under_treatment",
        SupportDomain::Real,
        [ContractOperation::Mean],
    );
    let identity = transport(&["trial_a", "trial_b"], "target", &[INVARIANT]);

    // trial_c is not a source population of the transport: refused before connecting.
    let admitted = provider("trial_c", INVARIANT).admit().expect("admits on its own");
    let refusals =
        connect_bound_provider_source(&admitted, &identity, &consumer, TRANSPORT_SOURCE_PORT)
            .expect_err("population not a source");
    assert_eq!(
        refusals[0].detail,
        antecedent_core::reason_details::provider_transport::POPULATION_NOT_A_SOURCE
    );
    assert_eq!(refusals[0].expected.as_deref(), Some("trial_a,trial_b"));
    assert_eq!(refusals[0].supplied.as_deref(), Some("trial_c"));

    // The right population relying on an assumption the transport does not carry.
    let consumer_a = transport_source_consumer(
        "route",
        quantity("trial_a"),
        "estimand:recovery_under_treatment",
        SupportDomain::Real,
        [ContractOperation::Mean],
    );
    let uncarried = provider("trial_a", "treatment effect homogeneous").admit().expect("admits");
    let refusals =
        connect_bound_provider_source(&uncarried, &identity, &consumer_a, TRANSPORT_SOURCE_PORT)
            .expect_err("assumption not carried");
    assert_eq!(
        refusals[0].detail,
        antecedent_core::reason_details::provider_transport::ASSUMPTIONS_NOT_CARRIED
    );
    assert_eq!(refusals[0].offending.as_deref(), Some("treatment effect homogeneous"));

    // Correct population and assumptions cannot replace missing evidence.
    let mut empty = provider("trial_a", INVARIANT);
    empty.evidence = EvidenceBasis::Declared(std::collections::BTreeSet::new());
    let empty = empty.admit().expect("trust admission is separate from evidence");
    let refused =
        connect_bound_provider_source(&empty, &identity, &consumer_a, TRANSPORT_SOURCE_PORT)
            .expect_err("empty evidence cannot satisfy the transport input");
    assert_eq!(
        refused[0].detail,
        antecedent_core::reason_details::interface_contract::DEPENDENCE_UNKNOWN
    );

    // A matching provider with declared evidence connects.
    let bound = provider("trial_a", INVARIANT).admit().expect("admits");
    connect_bound_provider_source(&bound, &identity, &consumer_a, TRANSPORT_SOURCE_PORT)
        .expect("a source population carrying its assumptions connects");
}

#[test]
fn a_handoff_names_only_providers_of_its_transport() {
    let identity = transport(&["trial_a", "trial_b"], "target", &[INVARIANT]);
    let offer = TransportedClaimOffer {
        component: "transport_result".into(),
        port: "effect".into(),
        quantity: quantity("target"),
        semantic_identity: "estimand:recovery_under_treatment".into(),
        support: SupportDomain::Real,
        operations: [ContractOperation::Mean].into_iter().collect(),
        uncertainty: None,
        transport: identity,
        evidence: [antecedent_contract::evidence_ledger::SourceId::from_digest(digest(5))]
            .into_iter()
            .collect(),
    };
    let consumer = transport_source_consumer(
        "downstream",
        quantity("target"),
        "estimand:recovery_under_treatment",
        SupportDomain::Real,
        [ContractOperation::Mean],
    );
    // A transported claim is a claim about the target; the downstream consumer's
    // port is a different shape, so only the provider binding is asserted here.
    let stranger = provider("trial_c", INVARIANT).admit().expect("admits");
    let refusals = hand_to_consumer_from_sources(
        &offer,
        &[&stranger],
        &consumer,
        TRANSPORT_SOURCE_PORT,
        TransportedInputPolicy::AcceptsTransported,
    )
    .expect_err("a provider of another population stands behind no claim of this transport");
    assert_eq!(
        refusals[0].detail,
        antecedent_core::reason_details::provider_transport::POPULATION_NOT_A_SOURCE
    );
}

#[test]
fn transport_sets_keep_offer_ledger_and_handoff_associations() {
    let mut cases = Vec::new();
    // Four independent list transformations crossed with four semantic changes.
    for flags in 0_u16..256 {
        let reverse_sources = flags & 1 != 0;
        let repeat_sources = flags & 2 != 0;
        let reverse_assumptions = flags & 4 != 0;
        let repeat_assumptions = flags & 8 != 0;
        let alternative = flags & 16 != 0;
        let target = if flags & 32 == 0 { "target" } else { "other" };
        let diagram = if flags & 64 == 0 { 7 } else { 8 };
        let second = if flags & 128 == 0 { "trial_b" } else { "trial_c" };
        let mut sources = vec!["trial_a", second];
        let mut assumptions =
            vec!["invariance", if alternative { "other assumption" } else { "selection" }];
        if reverse_sources {
            sources.reverse();
        }
        if reverse_assumptions {
            assumptions.reverse();
        }
        if repeat_sources {
            sources.push(sources[0]);
        }
        if repeat_assumptions {
            assumptions.push(assumptions[0]);
        }
        let mut identity = transport(&sources, target, &assumptions);
        identity.selection_diagram = digest(diagram);
        let mut ledger = EvidenceLedger::new();
        let source = ledger.add_source(claim_declaration(identity.clone())).unwrap();
        let offer = TransportedClaimOffer {
            component: "transport_result".into(),
            port: "effect".into(),
            quantity: quantity(target),
            semantic_identity: "estimand:recovery_under_treatment".into(),
            support: SupportDomain::Real,
            operations: [ContractOperation::Mean].into_iter().collect(),
            uncertainty: None,
            transport: identity,
            evidence: [antecedent_contract::evidence_ledger::SourceId::from_digest(digest(5))]
                .into_iter()
                .collect(),
        };
        let consumer = InterfaceContract {
            component: "downstream".into(),
            produces: vec![],
            consumes: vec![ConsumedPort::new(
                "effect",
                quantity(target),
                "estimand:recovery_under_treatment",
                SupportDomain::Real,
                [ContractOperation::Mean],
            )],
        };
        let handoff = hand_to_consumer(
            &offer,
            &consumer,
            "effect",
            TransportedInputPolicy::AcceptsTransported,
        )
        .unwrap();
        cases.push((
            (second, target, diagram, alternative),
            (source, offer.canonical_identity(), handoff.identity()),
        ));
    }
    for (left_key, left) in &cases {
        for (right_key, right) in &cases {
            assert_eq!(
                left.0 == right.0,
                left_key == right_key,
                "transport ledger identity matrix:"
            );
            assert_eq!(
                left.1 == right.1,
                left_key == right_key,
                "transport offer identity matrix:"
            );
            assert_eq!(
                left.2 == right.2,
                left_key == right_key,
                "transport handoff identity matrix:"
            );
        }
    }
    for invalid in
        [transport(&["trial_a"], "target", &[]), transport(&["target"], "target", &[INVARIANT])]
    {
        let error = EvidenceLedger::new().add_source(claim_declaration(invalid)).unwrap_err();
        assert_eq!(
            error.detail,
            antecedent_core::reason_details::evidence_ledger::INVALID_DECLARATION
        );
    }
}
