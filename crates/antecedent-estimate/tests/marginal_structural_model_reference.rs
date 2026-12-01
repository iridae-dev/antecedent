//! Additive marginal structural model against an exact-rational weighted least-squares reference.
//!
//! `oracle_data/marginal_structural_model_reference.py` (frozen in the JSON beside it) builds the
//! stabilised treatment-and-censoring weights from the supplied probabilities, solves the weighted
//! normal equations by exact Gauss-Jordan elimination, forms the one-subject-per-cluster sandwich
//! with the `m / (m - p)` factor and the Kish effective sample size. Cases cover varying
//! propensities, censoring with unobserved subjects, probabilities at the positivity floor, an
//! outcome offset of 1e7, a rare treatment period and the smallest admissible sample.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::longitudinal_regime::SubjectHistories;
use antecedent_estimate::marginal_structural_model::{
    MsmSummary, fit_binary_msm,
};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!((got - want).abs() <= rel * want.abs().max(1e-300), "{what}: got {got} want {want}");
}

fn fit(case: &Value) -> MsmSummary {
    let treatment: Vec<bool> =
        case["treatment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let observed: Vec<bool> =
        case["observed"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let (p, c) = (floats(&case["treatment_probability"]), floats(&case["censoring_probability"]));
    fit_binary_msm(
        &floats(&case["y"]),
        &SubjectHistories {
            treatment: &treatment,
            treatment_probability: &p,
            outcome_observed: &observed,
            censoring_probability: &c,
            periods: usize::try_from(case["periods"].as_u64().unwrap())
                .expect("fixture value fits"),
            minimum_probability: case["minimum_probability"].as_f64().unwrap(),
        },
        &floats(&case["numerator"]),
    )
    .unwrap()
}

#[test]
fn coefficients_variances_and_weights_match_the_exact_reference() {
    let cases = serde_json::from_str::<Value>(include_str!(
        "oracle_data/marginal_structural_model_reference.json"
    ))
    .unwrap();
    for case in cases["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let want = &case["expected"];
        let got = fit(case);
        let beta = floats(&want["beta"]);
        let var = floats(&want["var"]);
        let rel = if name.contains("offset") { 1e-7 } else { 1e-10 };
        close(got.intercept, beta[0], rel, &format!("{name} intercept"));
        close(
            got.intercept_standard_error.powi(2),
            var[0],
            1e-8 * if name.contains("offset") { 1e2 } else { 1.0 },
            &format!("{name} intercept variance"),
        );
        assert_eq!(got.period_effects.len() + 1, beta.len(), "{name} effect count");
        assert_eq!(got.standard_errors.len() + 1, var.len(), "{name} variance count");
        for t in 0..got.period_effects.len() {
            close(got.period_effects[t], beta[t + 1], rel, &format!("{name} effect {t}"));
            close(
                got.standard_errors[t].powi(2),
                var[t + 1],
                1e-8 * if name.contains("offset") { 1e2 } else { 1.0 },
                &format!("{name} variance {t}"),
            );
        }
        close(got.effective_sample_size, want["ess"].as_f64().unwrap(), 1e-12, name);
        close(got.maximum_weight, want["max_weight"].as_f64().unwrap(), 1e-12, name);
        assert_eq!(got.observed_subjects as u64, want["observed"].as_u64().unwrap(), "{name}");
    }
}

