//! Engineering tests of the surface `evidence_requirement_reference.rs` covers. `evidence_requirement_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_model::observation_query::{
    BetaBernoulli, Direction, observations_required_conjugate, required_bayes_factor,
};
use serde_json::Value;

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/evidence_requirement_reference.json"))
        .expect("frozen reference")
}

fn number(value: &Value) -> f64 {
    match value {
        Value::String(text) => text.parse().expect("number"),
        other => other.as_f64().expect("number"),
    }
}

fn direction(value: &Value) -> Direction {
    if value == "raise" { Direction::Raise } else { Direction::Lower }
}

fn close(got: f64, want: f64, relative: f64, absolute: f64, what: &str) {
    assert!((got - want).abs() <= absolute + relative * want.abs(), "{what}: {got} vs {want}");
}

#[test]
fn required_bayes_factors_are_the_exact_odds_ratio() {
    let reference = reference();
    for case in reference["bayes_factor"].as_array().expect("cases") {
        let got = required_bayes_factor(
            number(&case["prior"]),
            number(&case["level"]),
            direction(&case["direction"]),
        )
        .expect("factor");
        assert_eq!(
            got.already_satisfied,
            case["already_satisfied"].as_bool().expect("flag"),
            "{case}"
        );
        close(got.factor, number(&case["factor"]), 1e-12, 0.0, &format!("{case}"));
    }
}

#[test]
fn conjugate_counts_are_the_exact_rational_ceiling() {
    let reference = reference();
    for case in reference["conjugate"].as_array().expect("cases") {
        let prior = BetaBernoulli::new(number(&case["a"]), number(&case["b"])).expect("prior");
        let got = observations_required_conjugate(
            &prior,
            number(&case["level"]),
            direction(&case["direction"]),
            1 << 24,
        )
        .unwrap_or_else(|e| panic!("{case}: {e}"));
        let what = format!("{case}");
        if case["status"] == "satisfied" {
            assert!(got.already_satisfied && got.observations == 0, "{what}");
            close(got.value_at_requirement, number(&case["mean"]), 1e-14, 0.0, &what);
        } else {
            assert_eq!(got.observations, case["n"].as_u64().expect("n"), "{what}");
            close(got.value_at_requirement, number(&case["value"]), 1e-12, 0.0, &what);
        }
    }
}

#[test]
fn beta_updates_are_exact() {
    let reference = reference();
    for case in reference["beta"].as_array().expect("cases") {
        let prior = BetaBernoulli::new(number(&case["a"]), number(&case["b"])).expect("prior");
        close(prior.mean(), number(&case["mean_prior"]), 1e-14, 0.0, &format!("{case}"));
        let updated = prior
            .update(case["s"].as_u64().expect("s"), case["f"].as_u64().expect("f"))
            .expect("update");
        close(updated.mean(), number(&case["mean_post"]), 1e-14, 0.0, &format!("{case}"));
        close(updated.alpha(), number(&case["alpha"]), 1e-15, 0.0, &format!("{case}"));
        close(updated.beta(), number(&case["beta"]), 1e-15, 0.0, &format!("{case}"));
    }
}
