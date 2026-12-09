//! Pinned-oracle verification of the prior and posterior predictive checks a Bayesian
//! g-computation publishes: each check is read from a real study run and compared with the
//! values of `assurance/verification/conformance/bayesian/predictive_checks/expected.json`,
//! which a pinned `PyMC` and `ArviZ` reference computes from the stated replicate laws
//! (`pm.sample_prior_predictive` with a deterministic fitted-mean replicate for the prior check;
//! `pm.sample` and `pm.sample_posterior_predictive` for the posterior check; `ArviZ` summaries and
//! the `plot_bpv` t-statistic Bayesian p-value for the moments and raw tails; `SciPy` closed forms
//! as the cross-check). The `(1 + count) / (n + 1)` convention, the two-sided doubling capped at
//! 1 and the mean-only dispersion rule are asserted here from the published rule.
//!
//! The data are twenty rows with `t_i = i - 9.5` and `y = 2, 4, 3, 5, 4, 6, ..., 11, 13`
//! (`sum y = 150`, `sum (y - ybar)^2 = 185`, so the mean is 7.5 and the sample SD
//! `sqrt(185 / 19)`). Every tolerance in the oracle is six Monte Carlo standard errors of the
//! 200-replicate summary the check publishes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::validate::{PredictiveCheckKind, PredictiveCheckReport, PredictiveNoise};
use antecedent::{BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};
use serde_json::Value;

/// The pinned oracle: the data, the replicate laws' moments and tails, and their tolerances.
const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assurance/verification/conformance/bayesian/predictive_checks/expected.json"
));

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the predictive-check oracle parses")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("the oracle value is a number")
}

fn count(value: &Value) -> u32 {
    u32::try_from(value.as_u64().expect("the oracle value is a count")).expect("a count fits")
}

fn column(oracle: &Value, name: &str) -> Vec<f64> {
    oracle["data"][name].as_array().unwrap().iter().map(number).collect()
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} vs {expected} +- {tolerance}"
    );
}

/// A published value against an oracle entry `{expected, tolerance}`.
fn against(actual: f64, entry: &Value, what: &str) {
    close(actual, number(&entry["expected"]), number(&entry["tolerance"]), what);
}

/// A published tail against an oracle entry `{expected_reported, tolerance}`.
fn against_tail(actual: f64, entry: &Value, what: &str) {
    close(actual, number(&entry["expected_reported"]), number(&entry["tolerance"]), what);
}

fn checks(oracle: &Value, prior: Option<PriorSet>) -> Vec<PredictiveCheckReport> {
    let t = column(oracle, "t");
    let y = column(oracle, "y");
    let data = TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut dag = Dag::with_variables(2);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let mut config = BayesianConfig::conjugate().n_draws(400);
    if let Some(prior) = prior {
        config = config.prior(prior);
    }
    Study::tabular(data)
        .graph(dag)
        .query(query)
        .inference(InferenceMode::Bayesian(config))
        .refute(RefuteSuite::Cheap)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(3))
        .unwrap()
        .predictive_checks
        .clone()
}

fn only(checks: &[PredictiveCheckReport], kind: PredictiveCheckKind) -> &PredictiveCheckReport {
    let mut of_kind = checks.iter().filter(|c| c.kind == kind);
    let found = of_kind.next().expect("the check of this kind was published");
    assert!(of_kind.next().is_none(), "exactly one check of this kind");
    found
}

/// The published two-sided p-value is twice the smaller published tail, capped at 1.
fn two_sided(tails: [f64; 2]) -> f64 {
    (2.0 * tails[0].min(tails[1])).min(1.0)
}

/// The prior predictive check of a tight explicit prior centred at 4 against the pinned
/// Gaussian and half-normal replicate laws and their tails.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_prior_predictive_check_scores_the_observed_outcome_against_the_stated_prior_law() {
    antecedent::evidence_unit!("capability", "design_based.prior_predictive_check");
    let oracle = oracle();
    let pinned = &oracle["prior_check"];
    let prior = PriorSet {
        specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
            mean: [4.0, 0.0].into(),
            variance: [1e-4, 1e-4].into(),
        })],
        contrast: None,
        categorical: Vec::new(),
        restrictions: Vec::new(),
    };
    let all = checks(&oracle, Some(prior));
    let check = only(&all, PredictiveCheckKind::Prior);

    assert_eq!(check.n_sims, count(&oracle["data"]["n_sims"]));
    assert_eq!(check.noise, PredictiveNoise::MeanOnlyImproperScale);
    assert!(check.serial.is_none() && check.residual.is_empty());
    assert_eq!(check.residual_p_value.to_bits(), 1.0_f64.to_bits());

    close(check.observed, number(&oracle["data"]["observed_mean"]), 1e-12, "observed mean");
    close(check.observed_dispersion, number(&oracle["data"]["observed_sd"]), 1e-12, "observed SD");

    against(check.predictive_mean, &pinned["predictive_mean"], "mean of the replicate means");
    against(check.predictive_sd, &pinned["predictive_sd"], "SD of the replicate means");
    against(
        check.predictive_dispersion_mean,
        &pinned["predictive_dispersion_mean"],
        "mean of the replicate cross-row SDs",
    );

    against_tail(
        check.location_tails[0],
        &pinned["location_tails"]["lower"],
        "location lower tail",
    );
    against_tail(
        check.location_tails[1],
        &pinned["location_tails"]["upper"],
        "location upper tail",
    );
    close(check.p_value, number(&pinned["p_value"]["expected"]), 1e-12, "two-sided location p");
    assert_eq!(check.p_value.to_bits(), two_sided(check.location_tails).to_bits());

    // A mean-only check scores dispersion one-sided: the lower tail follows the pinned law, the
    // upper tail is reported as 1 by the stated rule (unbounded noise reaches any larger spread).
    let rule = &pinned["mean_only_dispersion_rule"];
    against_tail(
        check.dispersion_tails[0],
        &pinned["dispersion_tails"]["lower"],
        "dispersion lower tail",
    );
    assert_eq!(check.dispersion_tails[1].to_bits(), number(&rule["upper_tail_reported"]).to_bits());
    close(check.dispersion_p_value, number(&rule["dispersion_p_value"]), 1e-12, "dispersion p");
    assert_eq!(check.dispersion_p_value.to_bits(), two_sided(check.dispersion_tails).to_bits());
}

/// The posterior predictive check of the default prior on the linear data against the pinned
/// posterior-predictive replicate law (closed-form mean moments, simulated spread and tails).
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_posterior_predictive_check_scores_the_observed_outcome_against_the_fitted_replicates() {
    antecedent::evidence_unit!("capability", "design_based.posterior_predictive_check");
    let oracle = oracle();
    let pinned = &oracle["posterior_check"];
    let all = checks(&oracle, None);
    let check = only(&all, PredictiveCheckKind::Posterior);

    assert_eq!(check.n_sims, count(&oracle["data"]["n_sims"]));
    assert_eq!(check.noise, PredictiveNoise::Likelihood);
    assert!(check.serial.is_none(), "exchangeable rows carry no serial axis");
    // The four residual-shape axes are computed for 20 rows (at least 8).
    assert_eq!(check.residual.len(), 4);

    close(check.observed, number(&oracle["data"]["observed_mean"]), 1e-12, "observed mean");
    close(check.observed_dispersion, number(&oracle["data"]["observed_sd"]), 1e-12, "observed SD");

    against(check.predictive_mean, &pinned["predictive_mean"], "mean of the replicate means");
    against(check.predictive_sd, &pinned["predictive_sd"], "SD of the replicate means");
    against(
        check.predictive_dispersion_mean,
        &pinned["predictive_dispersion_mean"],
        "mean of the replicate cross-row SDs",
    );

    against_tail(
        check.location_tails[0],
        &pinned["location_tails"]["lower"],
        "location lower tail",
    );
    against_tail(
        check.location_tails[1],
        &pinned["location_tails"]["upper"],
        "location upper tail",
    );
    against_tail(
        check.dispersion_tails[0],
        &pinned["dispersion_tails"]["lower"],
        "dispersion lower tail",
    );
    against_tail(
        check.dispersion_tails[1],
        &pinned["dispersion_tails"]["upper"],
        "dispersion upper tail",
    );
    against(check.p_value, &pinned["p_value"], "two-sided location p");
    against(check.dispersion_p_value, &pinned["dispersion_p_value"], "two-sided dispersion p");
    close(check.p_value, two_sided(check.location_tails), 1e-15, "location p from its tails");
    close(
        check.dispersion_p_value,
        two_sided(check.dispersion_tails),
        1e-15,
        "dispersion p from its tails",
    );
}
