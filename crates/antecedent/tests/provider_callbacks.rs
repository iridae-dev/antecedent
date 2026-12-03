//! Arbitrary law, posterior and nested callbacks through the facade executor.
//!
//! The reference callback is a Gaussian law whose mean, distribution function,
//! quantile function and draws are compared with values that do not come from
//! the provider's own code: tabulated standard-normal values and the
//! conjugate-normal posterior mean. Every refusal asserts the registered code
//! and the invocation counts that show what actually ran.

use std::collections::{BTreeMap, BTreeSet};

use antecedent::analysis::provider_callbacks::{
    CallbackConnectionError, CallbackContext, CallbackResume, consume_callback_result,
    export_callback_result,
};
use antecedent::analysis::provider_callbacks::{
    CallbackDeclaration, CallbackDependency, CallbackExecutionPolicy, CallbackFailure,
    CallbackKind, CallbackOperation, CallbackOutput, CallbackQuery, CallbackRequest,
    CallbackSession, CallbackTrust, DependencyDeclaration, DependencyKind, FnCallback,
    ProviderCallback, ReplayContract, ValidatedOutput,
};
use antecedent_contract::interface_contract::{
    ConsumedPort, ContractOperation, EvidenceBasis, InterfaceContract, SupportDomain,
};
use antecedent_contract::{
    DistributionMeaning, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;

// -- fixtures ---------------------------------------------------------------------------------------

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

fn declaration(replay: ReplayContract) -> CallbackDeclaration {
    CallbackDeclaration {
        component: "gaussian_law".into(),
        kind: CallbackKind::Law,
        identity: identity("1.0"),
        quantity: quantity("trial", "do(a=1)"),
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
        replay,
        trust: CallbackTrust::ExternallyAttested { attestor: "lab".into() },
        evidence: EvidenceBasis::Declared(BTreeSet::new()),
    }
}

fn seeded() -> CallbackDeclaration {
    declaration(ReplayContract::SeededStochastic { stream_id: "outcome_draws".into() })
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(42)
}

fn no_inputs() -> BTreeMap<String, ValidatedOutput> {
    BTreeMap::new()
}

// -- the reference callback -------------------------------------------------------------------------

fn near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

fn values_of(execution: &antecedent::analysis::CallbackExecution) -> Vec<f64> {
    execution.output.output().values()
}

#[allow(clippy::result_large_err, reason = "a test helper forwards the executor error unchanged")]
fn run(
    session: &mut CallbackSession,
    provider: &mut dyn ProviderCallback,
    declaration: &CallbackDeclaration,
    request: &CallbackRequest,
) -> Result<antecedent::analysis::CallbackExecution, antecedent::analysis::CallbackExecutionError> {
    session.execute(
        provider,
        declaration,
        request,
        &no_inputs(),
        &CallbackExecutionPolicy::default(),
        &ctx(),
    )
}

// -- reference values -------------------------------------------------------------------------------

#[test]
fn a_posterior_update_matches_the_conjugate_normal_posterior() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.provider_callback_law_posterior_protocol"
    );
    // Prior N(0, 4), noise variance 1, observation y = 2:
    // precision = 1/4 + 1 = 1.25, posterior mean = 2 / 1.25 = 1.6, variance = 0.8.
    let mut declaration = seeded();
    declaration.component = "posterior".into();
    declaration.kind = CallbackKind::Posterior;
    declaration.meaning = DistributionMeaning::CausalFunctionalPosterior;
    declaration.operations =
        [CallbackOperation::Mean, CallbackOperation::Sample, CallbackOperation::PosteriorUpdate]
            .into_iter()
            .collect();
    declaration.update = Some(antecedent::analysis::provider_callbacks::UpdateDeclaration {
        candidate_id: "study-a".into(),
        prior_id: "prior-0".into(),
        observation: quantity("trial", "observational"),
    });
    let mut provider = FnCallback::new(identity("1.0"), |query, ctx| match query {
        CallbackQuery::PosteriorUpdate { observation, draws } => {
            let (prior_mean, prior_var, noise_var) = (0.0_f64, 4.0_f64, 1.0_f64);
            let precision = 1.0 / prior_var + 1.0 / noise_var;
            let mean = (prior_mean / prior_var + observation / noise_var) / precision;
            let sd = (1.0 / precision).sqrt();
            let rng = ctx.rng.as_mut().expect("seeded");
            let mut out = Vec::new();
            for _ in 0..*draws {
                let (u1, u2) = (1.0 - rng.next_f64(), rng.next_f64());
                out.push(
                    mean + sd * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos(),
                );
            }
            Ok(CallbackOutput::PosteriorUpdate { mean, draws: out })
        }
        _ => Err(CallbackFailure::new("only the update is implemented")),
    });
    let mut session = CallbackSession::new();
    let n = 20_000_u32;
    let execution = run(
        &mut session,
        &mut provider,
        &declaration,
        &CallbackRequest::new(CallbackQuery::PosteriorUpdate { observation: 2.0, draws: n }, 3),
    )
    .expect("update");
    let values = values_of(&execution);
    near(values[0], 1.6, 1e-12, "posterior mean");
    let draws = &values[1..];
    let count = f64::from(n);
    let mean_hat = draws.iter().sum::<f64>() / count;
    let var_hat = draws.iter().map(|x| (x - mean_hat).powi(2)).sum::<f64>() / (count - 1.0);
    near(mean_hat, 1.6, 5.0 * 0.8_f64.sqrt() / count.sqrt(), "posterior draws mean");
    near(var_hat, 0.8, 5.0 * 0.8 * (2.0 / (count - 1.0)).sqrt(), "posterior draws variance");
    // The update is negotiated on its own: a mean query of a provider that only
    // implements the update fails and nothing else is inferred.
    let failure = run(
        &mut session,
        &mut provider,
        &declaration,
        &CallbackRequest::new(CallbackQuery::Mean, 3),
    )
    .expect_err("not implemented");
    assert_eq!(
        failure.refusal.code,
        antecedent_core::reason_code!("callback_provider_unavailable")
    );
    assert_eq!(failure.invocations, 1);
    // An operation that was never declared is refused before any invocation.
    let before = session.invocations();
    let quantile = run(
        &mut session,
        &mut provider,
        &declaration,
        &CallbackRequest::new(CallbackQuery::Quantile { levels: vec![0.5] }, 3),
    )
    .expect_err("not declared");
    assert_eq!(quantile.refusal.code, antecedent_core::reason_code!("external_capability_missing"));
    assert_eq!(quantile.invocations, 0);
    assert_eq!(session.invocations(), before);
}

// -- replay, reuse and invalidation -----------------------------------------------------------------

// -- stochastic streams -----------------------------------------------------------------------------

// -- hidden state -----------------------------------------------------------------------------------

// -- provider replacement ---------------------------------------------------------------------------

// -- failures, limits, cancellation -----------------------------------------------------------------

// -- side effects -----------------------------------------------------------------------------------

// -- unsupported routes ----------------------------------------------------------------------------------

// -- transported claims as callback inputs and outputs ----------------------------------------------

// -- registration of evidence -----------------------------------------------------------------------

// -- portable results and fresh-process resume -------------------------------------------------------

// -- the predictive assessment consumes a callback law as a provider law ----------------------------

// -- replay, consumers and portable results -------------------------------------------------------

/// A callback answering the mean `mu` (and, from its seeded stream, normal draws around it).
fn reference_provider(
    version: &str,
    mu: f64,
    calls: std::rc::Rc<std::cell::Cell<u64>>,
) -> FnCallback<
    impl FnMut(&CallbackQuery, &mut CallbackContext<'_>) -> Result<CallbackOutput, CallbackFailure>,
> {
    FnCallback::new(identity(version), move |query, ctx| {
        calls.set(calls.get() + 1);
        match query {
            CallbackQuery::Mean => Ok(CallbackOutput::Mean { value: mu }),
            CallbackQuery::Sample { draws } => {
                let rng = ctx.rng.as_mut().expect("a seeded callback receives a stream");
                let mut out = Vec::new();
                for _ in 0..*draws {
                    let (u1, u2) = (1.0 - rng.next_f64(), rng.next_f64());
                    out.push(
                        mu + 1.5
                            * (-2.0 * u1.ln()).sqrt()
                            * (2.0 * std::f64::consts::PI * u2).cos(),
                    );
                }
                Ok(CallbackOutput::Sample { draws: out })
            }
            _ => Err(CallbackFailure::new("only the mean and the draws are implemented")),
        }
    })
}

fn pure_mean() -> CallbackDeclaration {
    let mut declaration = declaration(ReplayContract::DeterministicPure);
    declaration.operations = [CallbackOperation::Mean].into_iter().collect();
    declaration
}

/// A deterministic pure callback is invoked once: the second identical request is answered from
/// the retained result with no invocation, and both carry the hand value `mu = 2`.
#[test]
fn a_deterministic_pure_callback_is_reused_without_invoking_the_provider() {
    antecedent::evidence_unit!("capability", "propagation_chain.provider_callback_replay_policy");
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut provider = reference_provider("1.0", 2.0, std::rc::Rc::clone(&calls));
    let declaration = pure_mean();
    let mut session = CallbackSession::new();
    let request = CallbackRequest::new(CallbackQuery::Mean, 0);
    let first = run(&mut session, &mut provider, &declaration, &request).expect("first");
    assert!(!first.reused);
    assert_eq!(first.invocations, 1);
    assert_eq!(values_of(&first), vec![2.0]);
    let second = run(&mut session, &mut provider, &declaration, &request).expect("second");
    assert!(second.reused);
    assert_eq!(second.invocations, 0);
    assert_eq!(calls.get(), 1, "a replay does not invoke the provider");
    assert_eq!(values_of(&second), vec![2.0]);
}

fn consumer_of(population: &str) -> InterfaceContract {
    InterfaceContract {
        component: "transport_source".into(),
        produces: vec![],
        consumes: vec![
            ConsumedPort::new(
                "source_law",
                quantity(population, "do(a=1)"),
                "estimand:outcome_law",
                SupportDomain::Real,
                [ContractOperation::Draws],
            )
            .with_uncertainty(DistributionMeaning::InterventionalPredictive),
        ],
    }
}

/// A consumer of the callback's law connects when its population and regime are the declared
/// ones: the provider then runs and delivers the eight requested draws; a consumer that needs
/// another population is refused with the population mismatch before the provider runs.
#[test]
fn a_callback_output_connects_to_a_consumer_only_for_the_declared_population() {
    antecedent::evidence_unit!("capability", "propagation_chain.provider_callback_consumers");
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut provider = reference_provider("1.0", 2.0, std::rc::Rc::clone(&calls));
    let declaration = seeded();
    let mut session = CallbackSession::new();
    let request = CallbackRequest::new(CallbackQuery::Sample { draws: 8 }, 1);
    let (connection, execution) = session
        .execute_for_consumer(
            &mut provider,
            &declaration,
            &consumer_of("trial"),
            "source_law",
            &request,
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect("connected and executed");
    assert_eq!(connection.consumed_port, "source_law");
    assert_eq!(execution.invocations, 1);
    assert_eq!(execution.output.output().value_count(), 8);
    let before = calls.get();
    let error = session
        .execute_for_consumer(
            &mut provider,
            &declaration,
            &consumer_of("target"),
            "source_law",
            &request,
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect_err("the population differs");
    let CallbackConnectionError::Connection(refusals) = error else {
        panic!("the connection is refused before execution");
    };
    assert!(
        refusals.iter().any(|r| r.detail
            == antecedent_core::reason_details::interface_contract::POPULATION_MISMATCH)
    );
    assert!(
        refusals.iter().all(
            |r| r.code == antecedent_core::reason_code!("interface_contract_quantity_mismatch")
        )
    );
    assert_eq!(calls.get(), before, "the provider never ran");
}

/// A result exported from one session and resumed in a fresh one with a compatible provider is
/// answered from the portable payload (the hand value 2, no invocation); a provider that is not
/// the declared object is refused, never substituted.
#[test]
fn an_exported_callback_result_resumes_by_reuse_with_the_compatible_provider_only() {
    antecedent::evidence_unit!("capability", "propagation_chain.provider_callback_portable_result");
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut provider = reference_provider("1.0", 2.0, std::rc::Rc::clone(&calls));
    let declaration = pure_mean();
    let request = CallbackRequest::new(CallbackQuery::Mean, 0);
    let mut producer = CallbackSession::new();
    let produced = run(&mut producer, &mut provider, &declaration, &request).expect("produced");
    assert_eq!(values_of(&produced), vec![2.0]);
    let bytes = export_callback_result(&producer.history()[0], "result-1").expect("export");
    let identity_hex =
        consume_callback_result(&bytes, None).expect("consumes").identity().to_owned();

    let counter = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut compatible = reference_provider("1.0", 2.0, std::rc::Rc::clone(&counter));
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
    assert_eq!(values_of(&answer), vec![2.0]);

    let mut replaced = reference_provider("2.0", 7.0, std::rc::Rc::clone(&counter));
    let mut fresh = CallbackSession::new();
    let error = fresh
        .resume(
            &bytes,
            None,
            Some(&mut replaced),
            &no_inputs(),
            &CallbackExecutionPolicy::default(),
            &ctx(),
        )
        .expect_err("a replaced provider");
    assert_eq!(error.refusal.code, antecedent_core::reason_code!("external_binding_mismatch"));
    assert_eq!(counter.get(), 0);
}
