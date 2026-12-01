//! Multiple imputation: Rubin's rules against a hand computation, recovery of a known linear
//! truth with valid coverage on missing-at-random data where complete-case analysis is biased,
//! the stacked posterior, refusals, determinism and admission.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "imputed binary cells and bitwise replays compare exactly")]

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_data::ImputationSpec;
use antecedent_estimate::multiple_imputation::{
    self, ImputationColumn, ImputationFit, ImputationUnits, Imputer, PooledEstimate,
};
use antecedent_kernels::standard_normal;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

/// `y = 1 + 2 x + 1.5 z + e` with `corr(x, z) = 0.6`: the slope of `y` on `x` alone is
/// `2 + 1.5 · 0.6 = 2.9`. `y` is missing with probability rising in `z` (missing at random
/// given `z`, which is not in the analysis model), and `x` is missing for a few rows at
/// random. Complete cases select on `z` and bias the slope; imputation with `z` in the model
/// recovers it.
const TRUE_SLOPE: f64 = 2.9;

fn simulate(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = CausalRng::from_seed(seed);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    for _ in 0..n {
        let zi = standard_normal(&mut rng);
        let xi = 0.6 * zi + 0.8 * standard_normal(&mut rng);
        let yi = 1.0 + 2.0 * xi + 1.5 * zi + standard_normal(&mut rng);
        let p_missing_y = 1.0 / (1.0 + (-(2.0 * zi - 0.5)).exp());
        let y_obs = if rng.next_f64() < p_missing_y { f64::NAN } else { yi };
        let x_obs = if rng.next_f64() < 0.1 { f64::NAN } else { xi };
        x.push(x_obs);
        y.push(y_obs);
        z.push(zi);
    }
    (x, y, z)
}

/// Least-squares slope of `y` on `x` with an intercept, its variance and `n − 2`.
fn ols_slope(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let rows: Vec<(f64, f64)> = x
        .iter()
        .zip(y)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| (*a, *b))
        .collect();
    let n = rows.len() as f64;
    let mx = rows.iter().map(|r| r.0).sum::<f64>() / n;
    let my = rows.iter().map(|r| r.1).sum::<f64>() / n;
    let sxx = rows.iter().map(|r| (r.0 - mx).powi(2)).sum::<f64>();
    let sxy = rows.iter().map(|r| (r.0 - mx) * (r.1 - my)).sum::<f64>();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let rss = rows.iter().map(|r| (r.1 - intercept - slope * r.0).powi(2)).sum::<f64>();
    let s2 = rss / (n - 2.0);
    (slope, s2 / sxx, n - 2.0)
}

fn imputer(x: &[f64], y: &[f64], z: &[f64], spec: ImputationSpec) -> Imputer {
    Imputer::new(
        vec![
            ImputationColumn::new("x", x.to_vec()),
            ImputationColumn::new("y", y.to_vec()),
            ImputationColumn::new("z", z.to_vec()),
        ],
        spec,
        ImputationUnits::Rows,
    )
    .unwrap()
}

fn pooled_slope(imputer: &Imputer, ctx: &ExecutionContext) -> multiple_imputation::RubinPooled {
    let run = multiple_imputation::run(imputer, ctx, |table, _| {
        let (slope, var, df) = ols_slope(&table.columns()[0], &table.columns()[1]);
        Ok::<_, ()>(ImputationFit::frequentist(slope, var, Some(df)))
    })
    .unwrap();
    match run.pooled {
        PooledEstimate::Rubin(pooled) => pooled,
        other => panic!("expected Rubin pooling, got {other:?}"),
    }
}

#[test]
fn imputation_recovers_a_linear_truth_with_valid_coverage_where_complete_cases_are_biased() {
    let ctx = ExecutionContext::for_tests(1);
    let replications = 200_u64;
    let mut covered = 0_u32;
    let mut mi_sum = 0.0;
    let mut cc_sum = 0.0;
    for seed in 0..replications {
        let (x, y, z) = simulate(400, 1_000 + seed);
        let (cc, _, _) = ols_slope(&x, &y);
        cc_sum += cc;
        let spec = ImputationSpec::new().with_imputations(10).with_iterations(5).with_seed(seed);
        let pooled = pooled_slope(&imputer(&x, &y, &z, spec), &ctx);
        mi_sum += pooled.point;
        let (lo, hi) = pooled.interval(0.95);
        if lo <= TRUE_SLOPE && TRUE_SLOPE <= hi {
            covered += 1;
        }
    }
    let n = replications as f64;
    let mi_mean = mi_sum / n;
    let cc_mean = cc_sum / n;
    let coverage = f64::from(covered) / n;
    assert!(close(mi_mean, TRUE_SLOPE, 0.05), "imputation mean slope {mi_mean}");
    assert!((cc_mean - TRUE_SLOPE).abs() > 0.1, "complete-case mean slope {cc_mean} is not biased");
    // 200 replications: the binomial standard error at 0.95 is about 0.015.
    assert!((0.90..=0.99).contains(&coverage), "coverage {coverage}");
}

