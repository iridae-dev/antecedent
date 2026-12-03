//! Facade truth for the observation-query evidence-requirement and posterior-update units: the
//! public `antecedent::analysis` routes reproduce the exact-rational and 60-digit evaluation of
//! the definitions frozen in the model crate's `oracle_data/evidence_requirement_reference.json`.
//!
//! The facade posterior takes a stream of observations, so the finite-Bayes cases whose tally is
//! short enough to stream (at most 200 observations) are replayed here; the 6e8-count cases
//! cannot be expressed as an observation list and stay with the kernel check.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::observation_evidence::{
    required_bayes_factor, required_observations_binary_signal, required_observations_conjugate,
};
use antecedent::analysis::observation_posterior::{
    FiniteBayesInput, conjugate_posterior, finite_posterior,
};
use antecedent::analysis::observation_query::{Direction, ObservationResultWire};
use antecedent_contract::InferenceBasis;
use antecedent_core::ExecutionContext;
use serde_json::Value;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../../antecedent-model/tests/oracle_data/evidence_requirement_reference.json"
    ))
    .expect("frozen reference")
}

fn number(value: &Value) -> f64 {
    match value {
        Value::String(text) => text.parse().expect("number"),
        other => other.as_f64().expect("number"),
    }
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(number).collect()
}

fn direction(value: &Value) -> Direction {
    if value == "raise" { Direction::Raise } else { Direction::Lower }
}

fn close(got: f64, want: f64, relative: f64, absolute: f64, what: &str) {
    assert!((got - want).abs() <= absolute + relative * want.abs(), "{what}: {got} vs {want}");
}

fn satisfied_flag(claim: &antecedent::analysis::observation_query::ObservationClaim) -> bool {
    match claim.result() {
        ObservationResultWire::RequiredObservations { already_satisfied, .. }
        | ObservationResultWire::RequiredBayesFactor { already_satisfied, .. } => {
            *already_satisfied
        }
        other => panic!("not an evidence-requirement result: {other:?}"),
    }
}

#[test]
fn facade_required_bayes_factors_equal_the_exact_odds_ratio() {
    antecedent::evidence_unit!("capability", "structural.observation_evidence_requirement");
    let reference = reference();
    for case in reference["bayes_factor"].as_array().expect("cases") {
        let claim = required_bayes_factor(
            number(&case["prior"]),
            number(&case["level"]),
            direction(&case["direction"]),
            &ctx(),
        )
        .expect("factor");
        assert_eq!(claim.operation(), "evidence_requirement");
        assert_eq!(satisfied_flag(&claim), case["already_satisfied"].as_bool().expect("flag"));
        close(
            claim.required_factor().expect("factor"),
            number(&case["factor"]),
            1e-12,
            0.0,
            &format!("{case}"),
        );
    }
}

#[test]
fn facade_binary_signal_counts_match_exact_arithmetic() {
    antecedent::evidence_unit!("capability", "structural.observation_evidence_requirement");
    let reference = reference();
    for case in reference["signal"].as_array().expect("cases") {
        let result = required_observations_binary_signal(
            number(&case["prior"]),
            number(&case["level"]),
            direction(&case["direction"]),
            number(&case["rate_h"]),
            number(&case["rate_c"]),
            case["max"].as_u64().expect("max"),
            InferenceBasis::DeclaredModel,
            &ctx(),
        );
        let what = format!("{case}");
        match case["status"].as_str().expect("status") {
            "satisfied" => {
                let claim = result.expect("satisfied");
                assert!(satisfied_flag(&claim) && claim.required_observations().unwrap().0 == 0);
            }
            "ok" => {
                let claim = result.unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let (n, value) = claim.required_observations().expect("count");
                assert_eq!(n, case["n"].as_u64().expect("n"), "{what}");
                close(value, number(&case["value"]), 1e-9, 1e-12, &what);
                if let (
                    Some(bf),
                    ObservationResultWire::RequiredObservations { bayes_factor_bits, .. },
                ) = (case["bf"].as_str(), claim.result())
                {
                    close(
                        f64::from_bits(bayes_factor_bits.expect("factor")),
                        bf.parse().expect("bf"),
                        1e-12,
                        0.0,
                        &what,
                    );
                }
            }
            // The signal cannot move the probability, or the budget is exhausted.
            _ => {
                let refusal = result.expect_err(&what);
                assert_eq!(refusal.code(), "evidence_cannot_reach_level", "{what}");
            }
        }
    }
}

#[test]
fn facade_conjugate_counts_are_the_exact_rational_ceiling() {
    antecedent::evidence_unit!("capability", "structural.observation_evidence_requirement");
    let reference = reference();
    for case in reference["conjugate"].as_array().expect("cases") {
        let claim = required_observations_conjugate(
            number(&case["a"]),
            number(&case["b"]),
            number(&case["level"]),
            direction(&case["direction"]),
            1 << 24,
            InferenceBasis::DeclaredModel,
            &ctx(),
        )
        .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let (n, value) = claim.required_observations().expect("count");
        let what = format!("{case}");
        if case["status"] == "satisfied" {
            assert!(satisfied_flag(&claim) && n == 0, "{what}");
            close(value, number(&case["mean"]), 1e-14, 0.0, &what);
        } else {
            assert_eq!(n, case["n"].as_u64().expect("n"), "{what}");
            close(value, number(&case["value"]), 1e-12, 0.0, &what);
        }
    }
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the fixture uses bounded dimensions and indices"
)]
fn facade_finite_bayes_posteriors_match_the_exact_reference() {
    antecedent::evidence_unit!("capability", "structural.observation_posterior_update");
    let reference = reference();
    let mut replayed = 0;
    for case in reference["bayes_models"].as_array().expect("models") {
        let counts: Vec<u64> = case["counts"]
            .as_array()
            .expect("counts")
            .iter()
            .map(|c| c.as_u64().expect("count"))
            .collect();
        if counts.iter().sum::<u64>() > 200 {
            continue;
        }
        replayed += 1;
        let prior = numbers(&case["prior"]);
        let levels = case["levels"].as_u64().expect("levels") as usize;
        let model = FiniteBayesInput {
            hypotheses: (0..prior.len()).map(|h| format!("h{h}")).collect(),
            prior,
            observation_levels: (0..levels).map(|o| format!("o{o}")).collect(),
            likelihood: numbers(&case["likelihood"]),
        };
        let mut stream: Vec<String> = counts
            .iter()
            .enumerate()
            .flat_map(|(o, c)| vec![format!("o{o}"); *c as usize])
            .collect();
        // Order does not matter: read the stream reversed.
        stream.reverse();
        let claim =
            finite_posterior(&model, &stream, InferenceBasis::DeclaredModel, &ctx()).expect("post");
        let what = format!("{case}");
        assert_eq!(claim.operation(), "posterior_update");
        assert_eq!(claim.inference_basis(), "exact_given_declared_model");
        let posterior = claim.posterior().expect("posterior");
        for ((_, p), w) in posterior.iter().zip(numbers(&case["posterior"])) {
            close(*p, w, 1e-9, 1e-12, &format!("posterior {what}"));
        }
        let ObservationResultWire::FinitePosterior { log_evidence_bits, predictive, .. } =
            claim.result()
        else {
            panic!("not a finite posterior");
        };
        close(
            f64::from_bits(*log_evidence_bits),
            number(&case["log_evidence"]),
            1e-11,
            1e-11,
            &format!("log evidence {what}"),
        );
        for ((_, p), w) in predictive.iter().zip(numbers(&case["predictive"])) {
            close(f64::from_bits(*p), w, 1e-9, 1e-12, &format!("predictive {what}"));
        }
    }
    assert!(replayed >= 4, "the streamable reference cases ran");
}

#[test]
fn facade_conjugate_updates_are_exact() {
    antecedent::evidence_unit!("capability", "structural.observation_posterior_update");
    let reference = reference();
    for case in reference["beta"].as_array().expect("cases") {
        let (a, b) = (number(&case["a"]), number(&case["b"]));
        let (s, f) = (case["s"].as_u64().expect("s"), case["f"].as_u64().expect("f"));
        let claim = conjugate_posterior(a, b, s, f, InferenceBasis::DeclaredModel, &ctx())
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let (alpha, beta, predictive) = claim.conjugate_posterior().expect("conjugate");
        close(alpha, number(&case["alpha"]), 1e-15, 0.0, &format!("{case}"));
        close(beta, number(&case["beta"]), 1e-15, 0.0, &format!("{case}"));
        close(predictive, number(&case["mean_post"]), 1e-14, 0.0, &format!("{case}"));
    }
}
