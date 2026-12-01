//! Engineering tests of the surface `hierarchical_choice_reference.rs` covers. `hierarchical_choice_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::adaptive_inference::{
    HierarchicalChoicePosterior, HierarchicalChoicePrior,
};
use serde_json::Value;

fn never() -> bool {
    false
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(number).collect()
}

fn counts(value: &Value) -> Vec<Vec<u32>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|x| u32::try_from(x.as_u64().expect("count")).expect("count fits"))
                .collect()
        })
        .collect()
}

fn reference() -> Value {
    serde_json::from_str(include_str!("oracle_data/hierarchical_choice_reference.json"))
        .expect("frozen reference")
}

fn prior(case: &Value) -> HierarchicalChoicePrior {
    HierarchicalChoicePrior {
        shapes: numbers(&case["a"]),
        log_concentration_mean: number(&case["mu"]),
        log_concentration_sd: number(&case["sigma"]),
    }
}

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    assert!((got - want).abs() <= tolerance, "{what}: {got} vs {want}");
}

#[test]
fn intervals_match_the_references() {
    for case in reference()["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let posterior = HierarchicalChoicePosterior::new(&prior(case), &counts(&case["counts"]))
            .expect("posterior");
        let want = numbers(&case["interval_option0_90"]);
        let (lo, hi) = posterior.share_interval(0, 0.9, &never).expect("interval");
        close(lo, want[0], 1e-7, &format!("{name} lower"));
        close(hi, want[1], 1e-7, &format!("{name} upper"));
    }
}

#[test]
fn heterogeneity_widens_the_population_interval_over_the_pooled_one() {
    let rows: Vec<Vec<u32>> =
        vec![vec![4, 0], vec![0, 4], vec![4, 0], vec![0, 4], vec![3, 1], vec![1, 3]];
    let mixed = HierarchicalChoicePrior {
        shapes: vec![1.0; 2],
        log_concentration_mean: 0.0,
        log_concentration_sd: 1.0,
    };
    let (lo, hi) = HierarchicalChoicePosterior::new(&mixed, &rows)
        .expect("posterior")
        .share_interval(0, 0.9, &never)
        .expect("interval");
    // Pooled Beta(13, 13) 90% interval half-width is about 0.16; respondent heterogeneity
    // makes the population share genuinely less certain.
    assert!(hi - lo > 0.32, "{lo} {hi}");
}

#[test]
fn the_domain_and_bounds_are_refused() {
    let good = HierarchicalChoicePrior {
        shapes: vec![1.0; 3],
        log_concentration_mean: 1.0,
        log_concentration_sd: 1.0,
    };
    let rows: Vec<Vec<u32>> = vec![vec![2, 1, 0], vec![1, 1, 1]];
    assert!(HierarchicalChoicePosterior::new(&good, &rows).is_ok());
    let mut four = good.clone();
    four.shapes = vec![1.0; 4];
    let wider = HierarchicalChoicePosterior::new(&four, &[vec![2, 1, 0, 0], vec![0, 1, 1, 1]])
        .expect("four options");
    let summary = wider.summary(&never).expect("stick quadrature");
    assert_eq!(summary.mean.len(), 4);
    assert!(summary.mean.iter().all(|m| m.is_finite()));
    let mut sparse = good.clone();
    sparse.shapes = vec![0.5, 1.0, 1.0];
    assert!(HierarchicalChoicePosterior::new(&sparse, &rows).is_err());
    let mut flat = good.clone();
    flat.log_concentration_sd = 0.0;
    assert!(HierarchicalChoicePosterior::new(&flat, &rows).is_err());
    let singles: Vec<Vec<u32>> = vec![vec![1, 0, 0], vec![0, 1, 0]];
    assert!(HierarchicalChoicePosterior::new(&good, &singles).is_err());
    assert!(HierarchicalChoicePosterior::new(&good, &[vec![2, 1]]).is_err());
    let posterior = HierarchicalChoicePosterior::new(&good, &rows).expect("posterior");
    assert!(posterior.share_interval(3, 0.9, &never).is_err());
    assert!(posterior.share_interval(0, 1.0, &never).is_err());
    assert!(posterior.summary(&|| true).is_err());
}
