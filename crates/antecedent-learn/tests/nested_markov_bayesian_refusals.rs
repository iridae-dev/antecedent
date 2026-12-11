//! Ordinary integration reachability of the actual closed Bayesian refusal engine.
use antecedent_core::ExecutionContext;
use antecedent_learn::nested_markov_bayesian::{
    BayesianRefusal, Options, Prior, admission, check_request, fit, quoted_bytes, quoted_work,
};
#[test]
fn nested_bayesian_refuses_malformed_counts_priors_requests_budget_and_cancellation() {
    let ctx = ExecutionContext::for_tests(0);
    let prior = Prior::default();
    let options = Options::default();
    for invalid in [[0; 16], [1 << 50; 16]] {
        assert!(matches!(fit(&invalid, &prior, &options, &ctx), Err(BayesianRefusal::Invalid(_))));
    }
    for shape in [0.5, f64::NAN, f64::INFINITY, 1_000_001.0] {
        let mut bad = prior.clone();
        bad.alpha[8] = shape;
        assert!(matches!(fit(&[1; 16], &bad, &options, &ctx), Err(BayesianRefusal::Invalid(_))));
    }
    for request in [
        Options { credible_mass: 0.9, ..options.clone() },
        Options { chains: 3, ..options.clone() },
        Options { draws: 255, ..options.clone() },
        Options { warmup: 0, ..options.clone() },
    ] {
        assert!(matches!(fit(&[1; 16], &prior, &request, &ctx), Err(BayesianRefusal::Invalid(_))));
    }
    assert!(matches!(
        fit(&[1; 16], &prior, &Options { max_proposals: 1, ..options.clone() }, &ctx),
        Err(BayesianRefusal::Budget(_))
    ));
    let mut small = ExecutionContext::for_tests(0);
    small.set_memory_limit(Some(0));
    assert!(matches!(
        fit(&[1; 16], &prior, &options, &small),
        Err(BayesianRefusal::ResourceLimit(_))
    ));
    assert!(matches!(
        fit(&[1; 16], &prior, &Options { warmup: 128, draws: 256, ..options.clone() }, &ctx),
        Err(BayesianRefusal::Nonconvergence)
    ));
    ctx.cancellation.cancel();
    assert!(matches!(fit(&[1; 16], &prior, &options, &ctx), Err(BayesianRefusal::Budget(_))));
}

/// No count has a ceiling: a request above each former fixed bound passes validation and
/// admission under the default context.
#[test]
fn nested_bayesian_admits_requests_above_the_former_ceilings() {
    let ctx = ExecutionContext::for_tests(0);
    let prior = Prior::default();
    let options = Options::default();
    let counts_and_chains = Options { chains: 9, warmup: 65_537, ..options.clone() };
    check_request(&[1_000_000_001; 16], &prior, &counts_and_chains).unwrap();
    drop(admission(&counts_and_chains, &ctx).unwrap());
    // The draws' autocovariance work and the proposal budget above the former bounds are
    // quoted above the default HMC work limit, and fit once the limit is raised.
    let draws = Options { draws: 8193, ..options.clone() };
    let proposals = Options { max_proposals: 100_000_001, ..options.clone() };
    for request in [&draws, &proposals] {
        check_request(&[1; 16], &prior, request).unwrap();
        assert!(matches!(admission(request, &ctx), Err(BayesianRefusal::ResourceLimit(_))));
        let raised = ExecutionContext::for_tests(0).with_hmc_work_limit(u64::MAX);
        drop(admission(request, &raised).unwrap());
    }
}

/// Work and memory above the limits of the context are refused as resource limits, before any
/// sweep runs.
#[test]
fn nested_bayesian_refuses_work_and_memory_above_the_context_limits() {
    let prior = Prior::default();
    let options = Options::default();
    let work = quoted_work(&options);
    let limit = u64::try_from(work).unwrap();
    let funded = ExecutionContext::for_tests(0).with_hmc_work_limit(limit);
    drop(admission(&options, &funded).unwrap());
    let limited = ExecutionContext::for_tests(0).with_hmc_work_limit(limit - 1);
    assert!(matches!(admission(&options, &limited), Err(BayesianRefusal::ResourceLimit(_))));
    assert!(matches!(
        fit(&[1; 16], &prior, &options, &limited),
        Err(BayesianRefusal::ResourceLimit(_))
    ));
    let bytes = u64::try_from(quoted_bytes(&options)).unwrap();
    let mut small = ExecutionContext::for_tests(0);
    small.set_memory_limit(Some(bytes - 1));
    assert!(matches!(admission(&options, &small), Err(BayesianRefusal::ResourceLimit(_))));
    small.set_memory_limit(Some(bytes));
    drop(admission(&options, &small).unwrap());
}

/// A cancelled context is reported as cancelled before the request is quoted.
#[test]
fn nested_bayesian_reports_cancellation_before_admission() {
    let ctx = ExecutionContext::for_tests(0).with_hmc_work_limit(0);
    ctx.cancellation.cancel();
    assert!(matches!(admission(&Options::default(), &ctx), Err(BayesianRefusal::Budget(_))));
}
