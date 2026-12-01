//! Engineering tests of the surface `external_negotiation_exact.rs` covers. `external_negotiation_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, ExternalCapabilityRequest,
    ExternalContractError as E, ExternalScientificObject as Object, LawProviderContract,
    ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};

const ALL: [C; 12] = [
    C::Sample,
    C::Cdf,
    C::Quantile,
    C::LogProbability,
    C::Mean,
    C::Covariance,
    C::Conditional,
    C::Intervention,
    C::PosteriorPredictive,
    C::Update,
    C::Factor,
    C::EvaluateUtility,
];

fn identity() -> ProviderObjectIdentity {
    ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "obj".into(),
        version_id: "v1".into(),
        snapshot_id: "snap".into(),
        request_id: "req".into(),
    }
}

fn quantity(role: QuantityRole) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:y".into(),
        variable_name: "Y".into(),
        role,
        units: "count".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn law(capabilities: Vec<C>) -> Object {
    Object::Law(LawProviderContract {
        identity: identity(),
        quantities: vec![quantity(QuantityRole::Outcome)],
        meaning: DistributionMeaning::InterventionalPredictive,
        capabilities,
    })
}

fn ask(operation: C) -> ExternalCapabilityRequest {
    ExternalCapabilityRequest { expected_identity: identity(), operation }
}

/// A law that lists {Sample, Mean}: of the twelve operations exactly those two are accepted,
/// and each of the other ten refuses by naming itself, whatever else is on offer.
#[test]
fn a_two_operation_offer_accepts_exactly_those_two_of_twelve() {
    let offered = [C::Sample, C::Mean];
    let law = law(offered.to_vec());
    let mut accepted = Vec::new();
    let mut refused = Vec::new();
    for operation in ALL {
        match law.negotiate(&ask(operation)) {
            Ok(done) => {
                assert_eq!(done.operation(), operation);
                assert_eq!(done.identity(), &identity());
                accepted.push(operation);
            }
            Err(error) => {
                assert_eq!(error, E::MissingCapability(operation));
                refused.push(operation);
            }
        }
    }
    assert_eq!(accepted, vec![C::Sample, C::Mean]);
    assert_eq!(refused.len(), 10);
    // Declaring the CDF-adjacent operations does not give a CDF: Quantile and LogProbability
    // together still refuse Cdf, and Cdf together refuses Quantile.
    for (offer, absent) in [
        (vec![C::Quantile, C::LogProbability, C::Mean], C::Cdf),
        (vec![C::Cdf, C::Sample], C::Quantile),
        (vec![C::Covariance, C::Conditional, C::Intervention], C::Mean),
    ] {
        assert_eq!(law_with(offer).negotiate(&ask(absent)), Err(E::MissingCapability(absent)));
    }
}

fn law_with(capabilities: Vec<C>) -> Object {
    law(capabilities)
}

/// The negotiation order is declaration, then identity, then operation: an invalid declaration
/// beats a wrong identity, and a wrong identity beats a missing operation. A request for an
/// operation that is declared still refuses when any one identity field differs.
#[test]
fn declaration_then_identity_then_operation_decide_in_that_order() {
    let mut other = identity();
    other.request_id = "other".into();
    let wrong_identity_missing_op =
        ExternalCapabilityRequest { expected_identity: other.clone(), operation: C::Cdf };
    let valid = law(vec![C::Sample, C::Mean]);
    assert_eq!(valid.negotiate(&wrong_identity_missing_op), Err(E::RequestMismatch));
    let invalid = law(vec![C::Update, C::Mean]);
    assert_eq!(invalid.negotiate(&wrong_identity_missing_op), Err(E::InvalidDeclaration));
    let mut duplicate = law(vec![C::Mean, C::Mean]);
    assert_eq!(duplicate.negotiate(&ask(C::Mean)), Err(E::DuplicateDeclaration));
    if let Object::Law(value) = &mut duplicate {
        value.capabilities = vec![];
    }
    assert_eq!(duplicate.negotiate(&ask(C::Mean)), Err(E::InvalidIdentity));

    for change in [
        |i: &mut ProviderObjectIdentity| i.provider_id = "x".into(),
        |i: &mut ProviderObjectIdentity| i.object_id = "x".into(),
        |i: &mut ProviderObjectIdentity| i.version_id = "x".into(),
        |i: &mut ProviderObjectIdentity| i.snapshot_id = "x".into(),
        |i: &mut ProviderObjectIdentity| i.request_id = "x".into(),
    ] {
        let mut asked = ask(C::Mean);
        change(&mut asked.expected_identity);
        assert_eq!(valid.negotiate(&asked), Err(E::RequestMismatch));
    }
}
