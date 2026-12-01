//! The callback protocol: what is decided from declarations, identities and
//! stored records alone, before any provider runs.
//!
//! Every expectation is a hand-enumerated outcome of the rule it names. There
//! is no provider in this file: nothing here can invoke a callback.

use std::collections::BTreeSet;

use antecedent_contract::callback_protocol::{
    CallbackDeclaration, CallbackDependency, CallbackKind,
    CallbackOperation, CallbackPlan, CallbackQuery, CallbackRequest, CallbackTrust,
    DependencyDeclaration, DependencyKind, RecomputeReason, ReplayContract, StoredCallback,
    plan_reuse,
};
use antecedent_contract::interface_contract::{
    EvidenceBasis, SupportDomain,
};
use antecedent_contract::{
    DistributionMeaning,
    ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};

fn quantity(population: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:systolic".into(),
        variable_name: "systolic".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn identity(version: &str) -> ProviderObjectIdentity {
    ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "gaussian".into(),
        version_id: version.into(),
        snapshot_id: "snap-1".into(),
        request_id: "req-1".into(),
    }
}

fn gaussian() -> CallbackDeclaration {
    CallbackDeclaration {
        component: "gaussian_law".into(),
        kind: CallbackKind::Law,
        identity: identity("1.0"),
        quantity: quantity("adults", "do(a=1)"),
        semantic_identity: "estimand:outcome_law".into(),
        meaning: DistributionMeaning::InterventionalPredictive,
        support: SupportDomain::Real,
        operations: [
            CallbackOperation::Mean,
            CallbackOperation::Sample,
            CallbackOperation::Cdf,
            CallbackOperation::Quantile,
        ]
        .into_iter()
        .collect(),
        update: None,
        inputs: Vec::new(),
        dependencies: DependencyDeclaration::Complete(vec![
            CallbackDependency::new(DependencyKind::Model, "parameters", "mu=2;sd=1.5"),
            CallbackDependency::new(DependencyKind::Environment, "runtime", "1"),
        ]),
        replay: ReplayContract::DeterministicPure,
        trust: CallbackTrust::ExternallyAttested { attestor: "lab".into() },
        evidence: EvidenceBasis::Declared(BTreeSet::new()),
    }
}

// -- declaration -----------------------------------------------------------------------------------

// -- requests, streams and reuse ---------------------------------------------------------------------

fn stored_of(
    declaration: &CallbackDeclaration,
    request: &CallbackRequest,
    state: Option<&str>,
) -> StoredCallback {
    StoredCallback {
        declaration_identity: declaration.canonical_identity(),
        request_identity: request.identity(declaration),
        dependencies: declaration
            .dependencies
            .complete()
            .map(<[CallbackDependency]>::to_vec)
            .unwrap_or_default(),
        state_identity: state.map(str::to_owned),
    }
}

#[test]
fn reuse_follows_the_replay_contract_and_every_identity() {
    let request = CallbackRequest::new(CallbackQuery::Mean, 1);
    // Deterministic pure.
    let pure = gaussian();
    assert_eq!(
        plan_reuse(&pure, &request, None, None),
        CallbackPlan::Recompute(RecomputeReason::NoPriorResult)
    );
    let stored = stored_of(&pure, &request, None);
    assert_eq!(plan_reuse(&pure, &request, Some(&stored), None), CallbackPlan::Reuse);
    // A changed dependency version names the dependency and invalidates.
    let mut changed = gaussian();
    changed.dependencies = DependencyDeclaration::Complete(vec![
        CallbackDependency::new(DependencyKind::Model, "parameters", "mu=3;sd=1.5"),
        CallbackDependency::new(DependencyKind::Environment, "runtime", "1"),
    ]);
    assert_eq!(
        plan_reuse(&changed, &request, Some(&stored), None),
        CallbackPlan::Recompute(RecomputeReason::DependencyChanged {
            name: "parameters".into(),
            was: "mu=2;sd=1.5".into(),
            now: "mu=3;sd=1.5".into(),
        })
    );
    // A replaced provider is a changed declaration no dependency explains.
    let mut replaced = gaussian();
    replaced.identity = identity("2.0");
    assert_eq!(
        plan_reuse(&replaced, &request, Some(&stored), None),
        CallbackPlan::Recompute(RecomputeReason::DeclarationChanged)
    );
    // A different request recomputes.
    let other = CallbackRequest::new(CallbackQuery::Sample { draws: 3 }, 1);
    assert_eq!(
        plan_reuse(&pure, &other, Some(&stored), None),
        CallbackPlan::Recompute(RecomputeReason::RequestChanged)
    );
}

// -- output validation ------------------------------------------------------------------------

// -- nested callbacks and the evidence ledger -------------------------------------------------------------

// -- the interface contract connects callbacks ---------------------------------------------------------

