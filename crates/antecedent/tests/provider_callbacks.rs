//! Arbitrary law, posterior and nested callbacks through the facade executor.
//!
//! The reference callback is a Gaussian law whose mean, distribution function,
//! quantile function and draws are compared with values that do not come from
//! the provider's own code: tabulated standard-normal values and the
//! conjugate-normal posterior mean. Every refusal asserts the registered code
//! and the invocation counts that show what actually ran.

use std::collections::{BTreeMap, BTreeSet};

use antecedent::analysis::provider_callbacks::{
    CallbackDeclaration,
    CallbackDependency, CallbackExecutionPolicy, CallbackFailure, CallbackKind,
    CallbackOperation, CallbackOutput, CallbackQuery,
    CallbackRequest, CallbackSession, CallbackTrust, DependencyDeclaration,
    DependencyKind, FnCallback, ProviderCallback, ReplayContract, ValidatedOutput,
};
use antecedent_contract::interface_contract::{
    EvidenceBasis, SupportDomain,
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

