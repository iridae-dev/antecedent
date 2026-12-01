//! Capability negotiation over every declared capability set, with the accepted subset derived by
//! hand from the negotiation rules.
//!
//! Rules (the record's theorem): an operation is accepted exactly when the declaration is valid,
//! the request names the declaration's own provider object, and the operation is among the
//! capabilities the declaration lists. Nothing is inferred from another operation or label. A
//! provider kind can declare only the operations its responsibility has: a law any law
//! operation, a posterior no CDF/quantile/log-probability, a signal its observation law plus an
//! update, an evidence factor only a factor, a deterministic utility only a utility evaluation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    DistributionMeaning, EvidenceProviderContract, ExternalCapability as C,
    ExternalCapabilityRequest, ExternalContractError as E, ExternalEvidenceKind,
    ExternalPosteriorKind, ExternalScientificObject as Object, LawProviderContract,
    PosteriorProviderContract, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
    SignalProviderContract, UtilityMonotonicity, UtilityProviderContract,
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

fn posterior(capabilities: Vec<C>) -> Object {
    Object::Posterior(PosteriorProviderContract {
        identity: identity(),
        kind: ExternalPosteriorKind::Functional,
        quantities: vec![quantity(QuantityRole::Outcome)],
        capabilities,
    })
}

fn signal(capabilities: Vec<C>) -> Object {
    Object::Signal(SignalProviderContract {
        identity: identity(),
        candidate_id: "study-1".into(),
        prior_id: "prior-1".into(),
        observation: quantity(QuantityRole::Outcome),
        capabilities,
    })
}

fn evidence(capabilities: Vec<C>) -> Object {
    Object::Evidence(EvidenceProviderContract {
        identity: identity(),
        factor_id: "proof:z".into(),
        kind: ExternalEvidenceKind::Exact,
        quantities: vec![quantity(QuantityRole::Covariate)],
        capabilities,
    })
}

fn utility(stochastic: bool, capabilities: Vec<C>) -> Object {
    Object::Utility(UtilityProviderContract {
        identity: identity(),
        inputs: vec![quantity(QuantityRole::Outcome)],
        output: quantity(QuantityRole::Utility),
        action_ids: vec!["a".into()],
        stochastic,
        bounds: Some((0.0, 1.0)),
        monotonicity: vec![UtilityMonotonicity::Nondecreasing],
        capabilities,
    })
}

fn ask(operation: C) -> ExternalCapabilityRequest {
    ExternalCapabilityRequest { expected_identity: identity(), operation }
}

struct Kind {
    name: &'static str,
    make: fn(Vec<C>) -> Object,
    minimum: Vec<C>,
    allowed: Vec<C>,
}

/// Every provider kind with its minimum declaration and the operations it may add.
fn provider_kinds() -> Vec<Kind> {
    Vec::from([
        Kind {
            name: "law",
            make: law,
            minimum: vec![C::Mean],
            allowed: vec![
                C::Sample,
                C::Cdf,
                C::Quantile,
                C::LogProbability,
                C::Mean,
                C::Covariance,
                C::Conditional,
                C::Intervention,
                C::PosteriorPredictive,
            ],
        },
        Kind {
            name: "posterior",
            make: posterior,
            minimum: vec![C::Mean],
            allowed: vec![
                C::Sample,
                C::Mean,
                C::Covariance,
                C::Conditional,
                C::PosteriorPredictive,
            ],
        },
        Kind {
            name: "signal",
            make: signal,
            minimum: vec![C::Factor, C::Update],
            allowed: vec![C::Sample, C::Cdf, C::Quantile, C::LogProbability, C::Factor, C::Update],
        },
        Kind {
            name: "evidence",
            make: evidence,
            minimum: vec![C::Factor],
            allowed: vec![C::Factor],
        },
        Kind {
            name: "deterministic utility",
            make: |capabilities| utility(false, capabilities),
            minimum: vec![C::EvaluateUtility],
            allowed: vec![C::EvaluateUtility],
        },
        Kind {
            name: "stochastic utility",
            make: |capabilities| utility(true, capabilities),
            minimum: vec![C::EvaluateUtility],
            allowed: vec![C::EvaluateUtility, C::Sample],
        },
    ])
}

/// Why each kind has the operations it has, from its documented responsibility rather than from
/// the checker:
///
/// * a law answers questions about an outcome distribution: sampling, CDF, quantile, log
///   probability, mean, covariance, conditioning, interventions and posterior-predictive; it
///   cannot update a posterior, supply a proof factor or evaluate a utility;
/// * a posterior object supplies draws and moments of parameters or functionals (sample, mean,
///   covariance, conditioning, predictive integration) and, per the record theorem, never a
///   CDF, quantile, log probability or intervention, which would let it pose as an outcome law;
/// * a signal is an observation law plus a coherent update, so besides its update and factor it
///   may sample or give CDF, quantile and log probability of the possible observation, but it
///   has no mean, covariance, conditioning, intervention, predictive or utility operation;
/// * an evidence provider supplies exactly one thing, the proof factor;
/// * a utility provider evaluates a utility, and only a stochastic one can also be sampled.
///
/// For every provider kind and every extra operation added to the kind's minimum declaration,
/// the declaration is valid exactly when that kind's responsibility includes the operation; in a
/// valid declaration the accepted set is exactly the declared set.
#[test]
fn each_provider_kind_can_declare_only_its_own_operations() {
    let kinds = provider_kinds();
    for kind in kinds {
        // The minimum declaration negotiates every operation it lists and nothing else.
        let base = (kind.make)(kind.minimum.clone());
        for operation in ALL {
            let expected = if kind.minimum.contains(&operation) {
                Ok(operation)
            } else {
                Err(E::MissingCapability(operation))
            };
            assert_eq!(
                base.negotiate(&ask(operation)).map(|done| done.operation()),
                expected,
                "{} minimum / {operation:?}",
                kind.name
            );
        }
        for extra in ALL.into_iter().filter(|op| !kind.minimum.contains(op)) {
            let mut declared = kind.minimum.clone();
            declared.push(extra);
            let object = (kind.make)(declared.clone());
            if kind.allowed.contains(&extra) {
                for operation in ALL {
                    let expected = if declared.contains(&operation) {
                        Ok(operation)
                    } else {
                        Err(E::MissingCapability(operation))
                    };
                    assert_eq!(
                        object.negotiate(&ask(operation)).map(|done| done.operation()),
                        expected,
                        "{} + {extra:?} / {operation:?}",
                        kind.name
                    );
                }
            } else {
                // Not a responsibility of this kind: the declaration itself is refused, so even the
                // operations it lists negotiate nothing.
                assert_eq!(object.validate(), Err(E::InvalidDeclaration), "{}", kind.name);
                assert_eq!(
                    object.negotiate(&ask(kind.minimum[0])).map(|done| done.operation()),
                    Err(E::InvalidDeclaration),
                    "{} + {extra:?}",
                    kind.name
                );
            }
        }
    }
}

