//! Pass-through assays for the provider-callback protocol.
//!
//! The protocol publishes what the provider returned and nothing else, so its fidelity is
//! that the published values equal the provider's own returned values exactly. Each test runs
//! a deterministic callback whose returned value is known (a fixed mean, or seeded draws the
//! provider records as it returns them) through one route of the facade executor and records
//! the comparison of the published values with the provider's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use antecedent::analysis::provider_callbacks::{
    CallbackContext, CallbackDeclaration, CallbackDependency, CallbackExecutionPolicy,
    CallbackFailure, CallbackKind, CallbackOperation, CallbackOutput, CallbackQuery,
    CallbackRequest, CallbackResume, CallbackSession, CallbackTrust, DependencyDeclaration,
    DependencyKind, FnCallback, ReplayContract, ValidatedOutput, consume_callback_result,
    export_callback_result,
};
use antecedent_contract::interface_contract::{
    ConsumedPort, ContractOperation, EvidenceBasis, InterfaceContract, SupportDomain,
};
use antecedent_contract::{
    DistributionMeaning, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const MU: f64 = 2.0;

fn score(unit: &str, test: &'static str, product: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

/// Score `[published..., provider...]` after requiring the two halves to be equal.
fn score_pass_through(
    unit: &str,
    test: &'static str,
    product: &'static str,
    query: &str,
    published: &[f64],
    provider: &[f64],
) {
    assert!(!published.is_empty(), "the call published nothing");
    assert_eq!(published, provider, "the published values are the provider's");
    let mut values = published.to_vec();
    values.extend_from_slice(provider);
    score(unit, test, product, query, &values);
}

fn quantity(population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:systolic".into(),
        variable_name: "systolic".into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: population.into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn identity() -> ProviderObjectIdentity {
    ProviderObjectIdentity {
        provider_id: "lab".into(),
        object_id: "gaussian".into(),
        version_id: "1.0".into(),
        snapshot_id: "snap-1".into(),
        request_id: "req-1".into(),
    }
}

fn declaration(replay: ReplayContract, operations: &[CallbackOperation]) -> CallbackDeclaration {
    CallbackDeclaration {
        component: "gaussian_law".into(),
        kind: CallbackKind::Law,
        identity: identity(),
        quantity: quantity("trial"),
        semantic_identity: "estimand:outcome_law".into(),
        meaning: DistributionMeaning::InterventionalPredictive,
        support: SupportDomain::Real,
        operations: operations.iter().copied().collect(),
        update: None,
        inputs: Vec::new(),
        dependencies: DependencyDeclaration::Complete(vec![
            CallbackDependency::new(DependencyKind::Model, "parameters", "mu=2;sd=1.5"),
            CallbackDependency::new(DependencyKind::Environment, "runtime", "1"),
        ]),
        replay,
        trust: CallbackTrust::ExternallyAttested { attestor: "lab".into() },
        evidence: EvidenceBasis::Declared(BTreeSet::new()),
    }
}

fn pure_mean() -> CallbackDeclaration {
    declaration(ReplayContract::DeterministicPure, &[CallbackOperation::Mean])
}

fn seeded_draws() -> CallbackDeclaration {
    declaration(
        ReplayContract::SeededStochastic { stream_id: "outcome_draws".into() },
        &[CallbackOperation::Mean, CallbackOperation::Sample],
    )
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(42)
}

fn no_inputs() -> BTreeMap<String, ValidatedOutput> {
    BTreeMap::new()
}

type Calls = Rc<Cell<u64>>;
type Returned = Rc<RefCell<Vec<f64>>>;

/// A provider answering the mean `MU` and, from its seeded stream, normal draws around it. Every
/// value it returns is appended to `returned`, so the comparison is with the provider's own
/// output rather than with a recomputation.
fn provider(
    calls: &Calls,
    returned: &Returned,
) -> FnCallback<
    impl FnMut(&CallbackQuery, &mut CallbackContext<'_>) -> Result<CallbackOutput, CallbackFailure>,
> {
    let (calls, returned) = (Rc::clone(calls), Rc::clone(returned));
    FnCallback::new(identity(), move |query, ctx| {
        calls.set(calls.get() + 1);
        match query {
            CallbackQuery::Mean => {
                returned.borrow_mut().push(MU);
                Ok(CallbackOutput::Mean { value: MU })
            }
            CallbackQuery::Sample { draws } => {
                let rng = ctx.rng.as_mut().expect("a seeded callback receives a stream");
                let mut out = Vec::new();
                for _ in 0..*draws {
                    let (u1, u2) = (1.0 - rng.next_f64(), rng.next_f64());
                    out.push(
                        MU + 1.5
                            * (-2.0 * u1.ln()).sqrt()
                            * (2.0 * std::f64::consts::PI * u2).cos(),
                    );
                }
                returned.borrow_mut().extend_from_slice(&out);
                Ok(CallbackOutput::Sample { draws: out })
            }
            _ => Err(CallbackFailure::new("only the mean and the draws are implemented")),
        }
    })
}

fn values_of(execution: &antecedent::analysis::CallbackExecution) -> Vec<f64> {
    execution.output.output().values()
}

fn consumer() -> InterfaceContract {
    InterfaceContract {
        component: "transport_source".into(),
        produces: vec![],
        consumes: vec![
            ConsumedPort::new(
                "source_law",
                quantity("trial"),
                "estimand:outcome_law",
                SupportDomain::Real,
                [ContractOperation::Draws],
            )
            .with_uncertainty(DistributionMeaning::InterventionalPredictive),
        ],
    }
}

#[doc = "antecedent-measurement-group 2452 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.provider_callback_law_posterior_protocol provider_callback.law_posterior_protocol.values.1 cov.provider_callback_law_posterior_protocol.not_applicable.frequentist.none.l95.law_protocol_publishes_the_providers_values.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn law_protocol_publishes_the_providers_values() {
    let (calls, returned) = (Rc::new(Cell::new(0)), Rc::new(RefCell::new(Vec::new())));
    let mut callback = provider(&calls, &returned);
    let mut session = CallbackSession::new();
    let execution = session
        .execute(
            &mut callback,
            &seeded_draws(),
            &CallbackRequest::new(CallbackQuery::Sample { draws: 16 }, 3),
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect("the law is answered");
    assert_eq!(execution.invocations, 1);
    let provider_values = returned.borrow().clone();
    score_pass_through(
        "propagation_chain.provider_callback_law_posterior_protocol",
        "law_protocol_publishes_the_providers_values",
        "provider_callback.law_posterior_protocol.values.1",
        "provider_callback_law_posterior_protocol",
        &values_of(&execution),
        &provider_values,
    );
}

#[doc = "antecedent-measurement-group 2453 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.provider_callback_replay_policy provider_callback.replay_policy.values.1 cov.provider_callback_replay_policy.not_applicable.frequentist.none.l95.replay_reuse_publishes_the_providers_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn replay_reuse_publishes_the_providers_value() {
    let (calls, returned) = (Rc::new(Cell::new(0)), Rc::new(RefCell::new(Vec::new())));
    let mut callback = provider(&calls, &returned);
    let declaration = pure_mean();
    let request = CallbackRequest::new(CallbackQuery::Mean, 0);
    let mut session = CallbackSession::new();
    let mut run = || {
        session
            .execute(
                &mut callback,
                &declaration,
                &request,
                &no_inputs(),
                &CallbackExecutionPolicy::default(),
                &ctx(),
            )
            .expect("the mean is answered")
    };
    let first = run();
    let second = run();
    assert!(!first.reused && second.reused, "the second identical request is reused");
    assert_eq!(second.invocations, 0);
    assert_eq!(calls.get(), 1, "a reuse does not invoke the provider");
    let provider_values = returned.borrow().clone();
    assert_eq!(values_of(&first), provider_values);
    score_pass_through(
        "propagation_chain.provider_callback_replay_policy",
        "replay_reuse_publishes_the_providers_value",
        "provider_callback.replay_policy.values.1",
        "provider_callback_replay_policy",
        &values_of(&second),
        &provider_values,
    );
}

#[doc = "antecedent-measurement-group 2454 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.provider_callback_consumers provider_callback.consumers.values.1 cov.provider_callback_consumers.not_applicable.frequentist.none.l95.consumer_connection_publishes_the_providers_draws.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn consumer_connection_publishes_the_providers_draws() {
    let (calls, returned) = (Rc::new(Cell::new(0)), Rc::new(RefCell::new(Vec::new())));
    let mut callback = provider(&calls, &returned);
    let mut session = CallbackSession::new();
    let (connection, execution) = session
        .execute_for_consumer(
            &mut callback,
            &seeded_draws(),
            &consumer(),
            "source_law",
            &CallbackRequest::new(CallbackQuery::Sample { draws: 8 }, 1),
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect("connected and executed");
    assert_eq!(connection.consumed_port, "source_law");
    let provider_values = returned.borrow().clone();
    score_pass_through(
        "propagation_chain.provider_callback_consumers",
        "consumer_connection_publishes_the_providers_draws",
        "provider_callback.consumers.values.1",
        "provider_callback_consumers",
        &values_of(&execution),
        &provider_values,
    );
}

#[doc = "antecedent-measurement-group 2455 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.provider_callback_portable_result provider_callback.portable_result.values.1 cov.provider_callback_portable_result.not_applicable.frequentist.none.l95.portable_result_resumes_the_providers_value.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn portable_result_resumes_the_providers_value() {
    let (calls, returned) = (Rc::new(Cell::new(0)), Rc::new(RefCell::new(Vec::new())));
    let mut callback = provider(&calls, &returned);
    let declaration = pure_mean();
    let request = CallbackRequest::new(CallbackQuery::Mean, 0);
    let mut producer = CallbackSession::new();
    let produced = producer
        .execute(
            &mut callback,
            &declaration,
            &request,
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect("produced");
    let provider_values = returned.borrow().clone();
    assert_eq!(values_of(&produced), provider_values);
    let bytes = export_callback_result(&producer.history()[0], "result-1").expect("export");
    let identity_hex =
        consume_callback_result(&bytes, None).expect("consumes").identity().to_owned();

    let (counter, unused) = (Rc::new(Cell::new(0)), Rc::new(RefCell::new(Vec::new())));
    let mut compatible = provider(&counter, &unused);
    let mut fresh = CallbackSession::new();
    let CallbackResume::Answered(answer) = fresh
        .resume(
            &bytes,
            Some(&identity_hex),
            Some(&mut compatible),
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect("resume")
    else {
        panic!("a compatible provider answers");
    };
    assert!(answer.reused);
    assert_eq!(counter.get(), 0, "the portable payload answers; the provider does not run");
    score_pass_through(
        "propagation_chain.provider_callback_portable_result",
        "portable_result_resumes_the_providers_value",
        "provider_callback.portable_result.values.1",
        "provider_callback_portable_result",
        &values_of(&answer),
        &provider_values,
    );
}
