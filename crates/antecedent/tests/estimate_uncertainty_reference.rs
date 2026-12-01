//! The published scalar standard error, its method label and its 95% interval against an
//! enumerated rule table and 50-digit quantiles.
//!
//! `oracle_data/estimate_uncertainty_reference.py` (frozen in the JSON beside it) enumerates every
//! combination of an analytic SE, a bootstrap SE and first-stage state (absent, present without
//! an Anderson-Rubin set, valid and invalid sets) and decides the published outcome by the stated
//! rule, and computes the two-sided 0.95 critical value (normal, or Student-t at the declared
//! reference degrees of freedom) and the interval by root finding on the exact distribution
//! functions. The product selector and interval must match.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::PublishedScalarUncertainty;
use antecedent_core::AssumptionSet;
use antecedent_estimate::{EffectEstimate, OverlapPolicy};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!("oracle_data/estimate_uncertainty_reference.json")).unwrap()
}

fn estimate(ate: f64, analytic: f64, bootstrap: Option<f64>) -> EffectEstimate {
    let mut estimate = EffectEstimate::new(
        ate,
        analytic,
        AssumptionSet::default(),
        OverlapPolicy::ExplicitOverride,
    );
    estimate.uncertainty.bootstrap.se = bootstrap;
    estimate
}

#[test]
fn the_critical_value_and_interval_match_the_exact_quantiles() {
    let fixture = fixture();
    for case in fixture["critical"].as_array().unwrap() {
        let (ate, se) = (case["ate"].as_f64().unwrap(), case["se"].as_f64().unwrap());
        let mut est = estimate(ate, se, None);
        est.uncertainty.analytic.reference_df = case["df"].as_f64();
        let published = PublishedScalarUncertainty::select(&est);
        let critical = published.critical_value(&est);
        let want = case["critical"].as_f64().unwrap();
        assert!(
            (critical - want).abs() <= 1e-9 * want,
            "df {:?}: {critical} vs {want}",
            case["df"]
        );
        let (lower, upper) = published.interval(&est).unwrap();
        let (wl, wu) = (case["lower"].as_f64().unwrap(), case["upper"].as_f64().unwrap());
        let tol = 1e-9 * (se * want).abs() + 4.0 * f64::EPSILON * ate.abs();
        assert!((lower - wl).abs() <= tol, "lower {lower} vs {wl}");
        assert!((upper - wu).abs() <= tol, "upper {upper} vs {wu}");
    }
    let z = fixture["z"].as_f64().unwrap();
    assert!((antecedent::result::reported_se_interval_z() - z).abs() < 1e-12);
}

