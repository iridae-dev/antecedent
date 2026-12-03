//! Native issued-posterior retention and independent Gaussian algebra.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::BayesianConfig;
use antecedent::analysis::recalc_bayesian::{
    BayesianModel, BayesianRequest, BayesianSession, PosteriorSummarySpec,
    execute_bayesian_with_receipt,
};
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_identify::execution_counts::count_checked_identifications;
use antecedent_io::replay_analysis_result;
use antecedent_prob::fit_counts::count_bayesian_work;
use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};

fn oracle() -> serde_json::Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assurance/verification/conformance/recalculation/bayesian_retention/expected.json"
    )))
    .unwrap()
}

fn request() -> BayesianRequest {
    let mut t = Vec::new();
    let mut y = Vec::new();
    for _ in 0..64 {
        for action in [0.0, 1.0] {
            for noise in [-0.4, 0.4] {
                t.push(action);
                y.push(1.0 + 2.0 * action + noise);
            }
        }
    }
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(2, 10.0)));
    prior.push(PriorSpec::KnownResidualVariance(1.0));
    BayesianRequest {
        columns: vec![("t".into(), t), ("y".into(), y)].into(),
        edges: vec![(0, 1)],
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        model: BayesianModel::Gaussian,
        inference: BayesianConfig::conjugate().n_draws(16_384).prior(prior),
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}
#[test]
fn checked_gaussian_matches_analytic_posterior_and_retains_issued_rows() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_bayesian");
    run_on_large_stack(checked_gaussian_matches_analytic_posterior_and_retains_issued_rows_body);
}
fn checked_gaussian_matches_analytic_posterior_and_retains_issued_rows_body() {
    let context = ExecutionContext::for_tests(41);
    let mut request = request();
    let mut session = BayesianSession::new();
    let ((out, checks), work) = count_bayesian_work(|| {
        count_checked_identifications(|| {
            execute_bayesian_with_receipt(&mut session, &request, &context).unwrap()
        })
    });
    assert_eq!(out.receipt.totals().identifications, checks);
    assert!(checks > 0);
    assert_eq!(work.model_fits, 1);
    assert_eq!(work.posterior_draws, 16_384);
    assert_eq!(out.receipt.totals().model_fits, work.model_fits);
    assert_eq!(out.receipt.totals().posterior_draws, work.posterior_draws);
    // Inverse of [[256+.01,128],[128,128+.01]], times X'y=[512,384].
    let a: f64 = 256.01;
    let b = 128.0;
    let c = 128.01;
    let determinant = a * c - b * b;
    let expected_mean = (a * 384.0 - b * 512.0) / determinant;
    let expected_sd = (a / determinant).sqrt();
    assert!((expected_mean - oracle()["gaussian"]["mean"].as_f64().unwrap()).abs() < 1e-12);
    assert!(
        (expected_sd.powi(2) - oracle()["gaussian"]["variance"].as_f64().unwrap()).abs() < 1e-12
    );
    assert!((out.law.mean - expected_mean).abs() < expected_sd * 0.06);
    assert!((out.law.standard_deviation / expected_sd - 1.0).abs() < 0.03);
    assert!(out.law.lower_quantile < expected_mean && out.law.upper_quantile > expected_mean);
    let rows = session.posterior().unwrap().draws.column(0).unwrap().as_ptr();
    let ((), unchanged) = count_bayesian_work(|| {
        let out = execute_bayesian_with_receipt(&mut session, &request, &context).unwrap();
        assert_eq!(out.receipt.totals().total(), 0);
    });
    assert_eq!(unchanged.model_fits + unchanged.posterior_draws, 0);
    request.summary.threshold = 2.0;
    let ((summary, checks), work) = count_bayesian_work(|| {
        count_checked_identifications(|| {
            execute_bayesian_with_receipt(&mut session, &request, &context).unwrap()
        })
    });
    assert_eq!(checks, 0);
    assert_eq!(work.model_fits + work.posterior_draws, 0);
    assert_eq!(summary.receipt.totals().law_summaries, 1);
    assert_eq!(session.posterior().unwrap().draws.column(0).unwrap().as_ptr(), rows);
    request.utility.cost = 5.0;
    let utility = execute_bayesian_with_receipt(&mut session, &request, &context).unwrap();
    assert_eq!(utility.receipt.totals().decisions, 1);
    assert_eq!(utility.receipt.totals().law_summaries, 0);
    assert!(!utility.decision.treat);
    replay_analysis_result(&session.export_result(&context).unwrap()).unwrap();
}

// Original checked Study preparation also uses this established debug-test stack size.
fn run_on_large_stack(run: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(8 * 1024 * 1024)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
}
