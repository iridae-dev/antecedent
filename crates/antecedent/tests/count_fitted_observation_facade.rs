//! Count-fitted observation probability: the point value follows the posterior-mean
//! tables, the interval is a measured scalar or a typed refusal, and a changed source or
//! a `not_measured` construction is refused.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the deprecated direct count-fitted interval is under test")]

use antecedent::analysis::count_fitted_observation::{CountFittedNodeWire, CountFittedObservation};

fn levels() -> Vec<String> {
    vec!["0".into(), "1".into()]
}

/// `Z -> Y`, 100 rows: Z = 1 in 40 rows, and Y = 1 in 30 of those; Y = 1 in 12 of the
/// 60 rows with Z = 0.
fn fitted() -> CountFittedObservation {
    let nodes = vec![
        CountFittedNodeWire {
            name: "Z".into(),
            levels: levels(),
            parents: vec![],
            counts: Some(vec![60, 40]),
            declared_bits: None,
        },
        CountFittedNodeWire {
            name: "Y".into(),
            levels: levels(),
            parents: vec![0],
            counts: Some(vec![48, 12, 10, 30]),
            declared_bits: None,
        },
    ];
    CountFittedObservation::new(nodes, 100, "Y", "1", &[("Z".into(), "1".into())], Some(7)).unwrap()
}

#[test]
fn the_point_value_is_the_posterior_mean_of_the_fitted_conditional() {
    antecedent::evidence_unit!("capability", "structural.count_fitted_interval");
    // (30 + 1) / (40 + 2) under the uniform Dirichlet prior.
    let run = antecedent::Study::compile_count_fitted_interval(fitted(), 0.95)
        .unwrap()
        .execute(&antecedent_core::ExecutionContext::for_tests(0))
        .expect("reported");
    let point = run.measured.report().scalars[0].point;
    assert!((point - 31.0 / 42.0).abs() < 1e-12, "{point}");
}
