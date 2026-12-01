//! Whether a callback's declared output feeds a consumer, decided by perturbing one declared
//! field of the consumer at a time and reading the refusals off the connection rule.
//!
//! Rule (the record's theorem): a produced port connects to a consumed port exactly when the
//! variable, units, population, regime, horizon, functional, conditioning, transform and
//! semantic identity agree, the consumer's support contains the produced support, every
//! operation the consumer needs is offered, and the consumer's uncertainty meaning (when it
//! states one) is the one produced. Every defect is reported, in the order quantity fields,
//! semantic identity, support, operations, uncertainty.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_contract::callback_protocol::{
    CALLBACK_OUTPUT_PORT, CallbackDeclaration, CallbackDependency, CallbackKind, CallbackOperation,
    CallbackTrust, DependencyDeclaration, DependencyKind, ReplayContract,
};
use antecedent_contract::interface_contract::{
    ConsumedPort, ContractOperation, EvidenceBasis, InterfaceContract, SupportDomain,
    check_connection,
};
use antecedent_contract::{
    DistributionMeaning, ProviderObjectIdentity, QuantityCondition, QuantityRole,
    ScientificQuantity,
};

fn quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:systolic".into(),
        variable_name: "systolic".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: "adults".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn callback(support: SupportDomain, operations: &[CallbackOperation]) -> CallbackDeclaration {
    CallbackDeclaration {
        component: "law".into(),
        kind: CallbackKind::Law,
        identity: ProviderObjectIdentity {
            provider_id: "lab".into(),
            object_id: "law".into(),
            version_id: "1".into(),
            snapshot_id: "snap".into(),
            request_id: "req".into(),
        },
        quantity: quantity(),
        semantic_identity: "estimand:outcome_law".into(),
        meaning: DistributionMeaning::InterventionalPredictive,
        support,
        operations: operations.iter().copied().collect(),
        update: None,
        inputs: Vec::new(),
        dependencies: DependencyDeclaration::Complete(vec![CallbackDependency::new(
            DependencyKind::Model,
            "parameters",
            "p",
        )]),
        replay: ReplayContract::DeterministicPure,
        trust: CallbackTrust::ExternallyAttested { attestor: "lab".into() },
        evidence: EvidenceBasis::Declared(BTreeSet::new()),
    }
}

/// What the consumer states it needs.
#[derive(Clone)]
struct Need {
    quantity: ScientificQuantity,
    semantic: String,
    support: SupportDomain,
    operations: Vec<ContractOperation>,
    uncertainty: Option<DistributionMeaning>,
}

fn need() -> Need {
    Need {
        quantity: quantity(),
        semantic: "estimand:outcome_law".into(),
        support: SupportDomain::Real,
        operations: vec![ContractOperation::Draws],
        uncertainty: Some(DistributionMeaning::InterventionalPredictive),
    }
}

fn details(producer: &CallbackDeclaration, need: &Need) -> Result<(), Vec<String>> {
    let mut port = ConsumedPort::new(
        "input",
        need.quantity.clone(),
        &need.semantic,
        need.support.clone(),
        need.operations.iter().copied(),
    );
    if let Some(meaning) = need.uncertainty {
        port = port.with_uncertainty(meaning);
    }
    let consumer =
        InterfaceContract { component: "consumer".into(), produces: vec![], consumes: vec![port] };
    check_connection(&producer.interface_contract(), CALLBACK_OUTPUT_PORT, &consumer, "input")
        .map(|_| ())
        .map_err(|refusals| refusals.into_iter().map(|r| r.detail).collect())
}

fn full() -> CallbackDeclaration {
    callback(
        SupportDomain::Real,
        &[
            CallbackOperation::Mean,
            CallbackOperation::Sample,
            CallbackOperation::Cdf,
            CallbackOperation::Quantile,
        ],
    )
}

/// Changing exactly one declared coordinate field of the consumer refuses with exactly the one
/// matching detail, and the unchanged consumer connects.
#[test]
fn each_semantic_field_refuses_alone_and_the_matching_consumer_connects() {
    type Case = (&'static str, fn(&mut Need), &'static str);
    let producer = full();
    assert_eq!(details(&producer, &need()), Ok(()));
    let cases: Vec<Case> = vec![
        ("variable", |n| n.quantity.variable_id = "schema:diastolic".into(), "variable_mismatch"),
        ("units", |n| n.quantity.units = "kPa".into(), "units_mismatch"),
        ("population", |n| n.quantity.population_id = "children".into(), "population_mismatch"),
        ("regime", |n| n.quantity.regime_id = "do(a=0)".into(), "regime_mismatch"),
        ("horizon", |n| n.quantity.horizon = 1, "horizon_mismatch"),
        ("functional", |n| n.quantity.functional_id = "mean".into(), "functional_mismatch"),
        (
            "conditioning",
            |n| {
                n.quantity.conditioning = vec![QuantityCondition {
                    variable_id: "schema:age".into(),
                    value_id: "old".into(),
                }];
            },
            "conditioning_mismatch",
        ),
        ("transform", |n| n.quantity.transform_id = "log".into(), "transform_mismatch"),
        (
            "semantic identity",
            |n| n.semantic = "estimand:other".into(),
            "semantic_identity_mismatch",
        ),
    ];
    for (label, change, expected) in cases {
        let mut asked = need();
        change(&mut asked);
        assert_eq!(
            details(&producer, &asked),
            Err(vec![format!("interface_contract.{expected}")]),
            "{label}"
        );
    }
}

