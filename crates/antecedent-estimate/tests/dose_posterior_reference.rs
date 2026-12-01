//! The local-quadratic posterior mean and the fixed group-dose policy posterior against 40-digit
//! references.
//!
//! `oracle_data/dose_posterior_reference.py` (frozen in the JSON beside it) forms the Gaussian
//! weighted normal equations of the local quadratic, the plug-in residual variance
//! `RSS / (W - 3)` and the ridge solve that leaves the intercept unpenalized; and, for three
//! groups of unequal size with a degree-three polynomial curve each, the conjugate coefficient
//! posterior, the Epanechnikov window functional by adaptive quadrature and the exact mean and
//! variance of the policy value, the reference value and their difference, for a known residual
//! variance and for an inverse-gamma prior on it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_estimate::continuous_dose::DoseRules;
use antecedent_estimate::continuous_dose_posterior::{
    DoseCurvePrior, DoseResponseRows, PolicyWindow, fixed_dose_policy_posterior,
};
use antecedent_estimate::dose_basis_regression::ResidualPrior;
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("oracle_data/dose_posterior_reference.json")).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn text(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    let tol = rel * want.abs().max(1e-300);
    assert!((got - want).abs() <= tol, "{what}: got {got} want {want} tol {tol}");
}

struct PolicyCase {
    dose: Vec<f64>,
    outcome: Vec<f64>,
    groups: Vec<String>,
    policy: Vec<(String, f64)>,
    reference: Vec<(String, f64)>,
    scales: Vec<f64>,
    support: (f64, f64),
    bandwidth: f64,
}

fn policy_case(fx: &Value) -> PolicyCase {
    let p = &fx["policy"];
    let mut dose = Vec::new();
    let mut outcome = Vec::new();
    let mut groups = Vec::new();
    for g in p["groups"].as_array().unwrap() {
        let name = g["name"].as_str().unwrap().to_owned();
        for (d, y) in floats(&g["dose"]).into_iter().zip(floats(&g["outcome"])) {
            dose.push(d);
            outcome.push(y);
            groups.push(name.clone());
        }
    }
    let rule = |key: &str| -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = p["rules"][key]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    };
    let support = floats(&p["support"]);
    PolicyCase {
        dose,
        outcome,
        groups,
        policy: rule("policy"),
        reference: rule("reference"),
        scales: floats(&p["scales"]),
        support: (support[0], support[1]),
        bandwidth: p["bandwidth"].as_f64().unwrap(),
    }
}

fn run_policy(
    case: &PolicyCase,
    residual: ResidualPrior,
    draws: usize,
) -> antecedent_estimate::continuous_dose_posterior::DosePolicyPosterior {
    fixed_dose_policy_posterior(
        &DoseResponseRows { outcome: &case.outcome, dose: &case.dose, groups: &case.groups },
        &DoseRules { policy: &case.policy, reference: &case.reference },
        &DoseCurvePrior { support: case.support, coefficient_scales: &case.scales, residual },
        &PolicyWindow { bandwidth: case.bandwidth, min_local_support: 2, draws, seed: 20_261_028 },
    )
    .unwrap()
}

#[test]
fn inverse_gamma_residual_prior_gives_the_student_t_moments() {
    let fx = fixture();
    let case = policy_case(&fx);
    let want = &fx["policy"]["inverse_gamma_moments"];
    let ig = floats(&fx["policy"]["inverse_gamma"]);
    let posterior =
        run_policy(&case, ResidualPrior::InverseGamma { shape: ig[0], scale: ig[1] }, 100_000);
    assert!(posterior.exact_means.is_none() && posterior.exact_variances.is_none());
    let n = posterior.draws as f64;
    let sd = text(&want["variances"][0]).sqrt();
    let mean = posterior.policy_draws.iter().sum::<f64>() / n;
    assert!((mean - text(&want["means"][0])).abs() < 5.0 * sd / n.sqrt(), "mean {mean}");
    let var = posterior.policy_draws.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    // Student-t with at least 13 degrees of freedom: the sample variance has a relative
    // standard error near 0.01, so 5% is five standard errors.
    close(var, text(&want["variances"][0]), 0.05, "student-t variance");
    let ref_var = {
        let m = posterior.reference_draws.iter().sum::<f64>() / n;
        posterior.reference_draws.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)
    };
    close(ref_var, text(&want["variances"][1]), 0.05, "reference variance");
    // The published product is the incremental value: policy minus reference, draw by draw.
    let incremental: Vec<f64> =
        posterior.policy_draws.iter().zip(&posterior.reference_draws).map(|(p, r)| p - r).collect();
    let inc_mean = incremental.iter().sum::<f64>() / n;
    let inc_sd = text(&want["variances"][2]).sqrt();
    assert!(
        (inc_mean - text(&want["means"][2])).abs() < 5.0 * inc_sd / n.sqrt(),
        "incremental mean {inc_mean}"
    );
    let inc_var = incremental.iter().map(|v| (v - inc_mean).powi(2)).sum::<f64>() / (n - 1.0);
    close(inc_var, text(&want["variances"][2]), 0.05, "incremental variance");
}
