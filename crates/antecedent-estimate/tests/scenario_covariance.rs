//! Shared-data covariance of scenario estimates over one row sample.
//!
//! The units are six complete rows `(z, x, y)` of a tiny discrete SCM sample. Every
//! scenario estimator is a plug-in functional of the resampled rows' cell proportions.
//! The oracles never use the library's enumerator: the linear pair has the closed-form
//! covariance of the empirical proportions under multinomial resampling,
//! `Cov(a, b) = (E[ab] - E[a]E[b]) / n`, and the nonlinear adjustment pair is enumerated by
//! walking all `n^n` equally likely row-index tuples.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "tiny fixtures with exact small integers"
)]

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_estimate::scenario_covariance::{
    CovarianceMethod, ExactEnumerationOptions, ScenarioRowEstimator, exact_enumeration_covariance,
};

type Row = (u8, u8, u8);

/// `(z, x, y)` of the six units.
const ROWS: [Row; 6] = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1), (1, 1, 0)];
const N: usize = 6;
const SNAPSHOT: &str = "snapshot:rows-v1";

fn units(prefix: &str) -> Vec<Arc<str>> {
    (0..N)
        .map(|i| {
            let id: Arc<str> = Arc::from(format!("{prefix}{i}"));
            id
        })
        .collect()
}

fn score_a(r: Row) -> f64 {
    match (r.1, r.2) {
        (1, 1) => 1.0,
        (0, 1) => -1.0,
        _ => 0.0,
    }
}

fn score_b(r: Row) -> f64 {
    match (r.1, r.2) {
        (1, 1) => 1.0,
        (1, 0) => -1.0,
        _ => 0.0,
    }
}

fn score_c(r: Row) -> f64 {
    if (r.0, r.2) == (1, 1) { 1.0 } else { 0.0 }
}

fn plug_in(counts: &[u32], score: fn(Row) -> f64) -> f64 {
    ROWS.iter().zip(counts).map(|(r, &c)| f64::from(c) * score(*r)).sum::<f64>() / N as f64
}

fn linear(
    id: &str,
    snapshot: &str,
    unit_ids: Vec<Arc<str>>,
    score: fn(Row) -> f64,
) -> ScenarioRowEstimator {
    ScenarioRowEstimator::new(id, snapshot, unit_ids, move |c| Ok(plug_in(c, score)))
}

fn linear_by_name(name: &str) -> ScenarioRowEstimator {
    let score: fn(Row) -> f64 = match name {
        "a" => score_a,
        "b" => score_b,
        _ => score_c,
    };
    linear(name, SNAPSHOT, units("u"), score)
}

/// Closed form `Cov(a, b)` of the empirical-proportion functionals under multinomial
/// whole-row resampling.
fn closed_form(sa: fn(Row) -> f64, sb: fn(Row) -> f64) -> f64 {
    let n = N as f64;
    let a: Vec<f64> = ROWS.iter().copied().map(sa).collect();
    let b: Vec<f64> = ROWS.iter().copied().map(sb).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let ab: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
    (mean(&ab) - mean(&a) * mean(&b)) / n
}

fn exact_options() -> ExactEnumerationOptions {
    ExactEnumerationOptions { max_compositions: 10_000, max_failure_mass: 0.0 }
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

// ---- test-side independent oracles ----------------------------------------------------

// ---- positive: shared rows -------------------------------------------------------------

#[test]
fn shared_rows_covariance_exact_matches_closed_form() {
    let family = vec![linear_by_name("a"), linear_by_name("b")];
    let out = exact_enumeration_covariance(&family, &exact_options(), &ctx()).unwrap();
    assert_eq!(out.method, CovarianceMethod::ExactEnumeration);
    assert_eq!(out.method.label(), "exact_enumeration");
    assert_eq!(out.replicates_total, 462, "C(11, 6) count vectors of six rows");
    assert_eq!(out.replicates_used, 462);
    assert_eq!(out.failed_replicates, 0);
    let ids: Vec<&str> = out.scenario_ids.iter().map(|s| &**s).collect();
    assert_eq!(ids, ["a", "b"]);

    let scores: [fn(Row) -> f64; 2] = [score_a, score_b];
    for (i, si) in scores.iter().enumerate() {
        for (j, sj) in scores.iter().enumerate() {
            let want = closed_form(*si, *sj);
            assert!(
                (out.entry(i, j) - want).abs() < 1e-12,
                "({i},{j}): {} vs {want}",
                out.entry(i, j)
            );
        }
    }
    assert!((out.entry(0, 0) - 17.0 / 216.0).abs() < 1e-12);
    assert!((out.entry(1, 1) - 17.0 / 216.0).abs() < 1e-12);
    assert!((out.entry(0, 1) - 11.0 / 216.0).abs() < 1e-12);
    assert_eq!(out.entry(0, 1).to_bits(), out.entry(1, 0).to_bits());
    assert!((out.means[0] - 1.0 / 6.0).abs() < 1e-12);
    assert!((out.means[1] - 1.0 / 6.0).abs() < 1e-12);
    assert!(out.entry(0, 1).abs() > 0.05, "shared rows give a nonzero off-diagonal");
}

// ---- negative: incompatible / unknown dependence and bounds --------------------------

// ---- permutation -----------------------------------------------------------------------

// ---- replay ----------------------------------------------------------------------------

