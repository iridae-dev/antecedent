//! Coverage of the analytic interval of covariate-distance matching with three nearest donors.
//!
//! Population: eight standard-normal covariates, treatment `T ~ Bernoulli(σ(−0.8 + 0.3 Σ zₖ))`
//! and outcome `Y = 0.5 T + 0.4 Σ zₖ + N(0, 1)`, so the effect on the treated is `0.5` and the
//! covariates confound. The interval is `ATT ± z₀.₉₇₅ · se` from
//! [`KnnDistanceMatching`] with three neighbours, scored at 10,000, 25,000 and 100,000 rows
//! (the grid points the gate runs on its own seeds). Averaging three donors is a separate
//! construction from one-nearest-neighbour matching, so a coverage measured for the latter
//! says nothing about it; this design measures it. Besides coverage at the nominal level, the
//! design asserts the precision target (median interval width at most 1.5 times the effect) and
//! that at least 90 percent of replicates report an interval.
//! The declared population-variance construction propagates the shared OLS bias correction's
//! full outcome coefficients, including covariance with reused donor outcomes, and estimates
//! homoskedastic noise from arm-regression residuals with their residual degrees of freedom.
//!
//! The ignored design runs through `assurance/measurement.sh`; it emits no coverage record
//! (the estimator is not reachable through the facade) and gates pass or fail.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded measurement dimensions")]

#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalRng, ExecutionContext, TargetPopulation, VariableId,
};
use antecedent_data::{ImputationModel, ImputationSpec, TabularData};
use antecedent_estimate::multiple_imputation::{
    self, ImputationColumn, ImputationFit, ImputationUnits, Imputer, PooledEstimate,
};
use antecedent_estimate::{KnnDistanceMatching, PropensityEstimationWorkspace};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::{sigmoid, standard_normal};
use measurement::{
    CoverageTally, REPORTED_LEVEL, SampleGrid, Z95, grid_seed, map_replicates, n_sim,
};
use std::sync::Arc;

const EFFECT: f64 = 0.5;
const COVARIATES: usize = 8;
const NEIGHBORS: usize = 3;
/// Seeds of the two stated sizes' populations; replicate `r` draws from `SEED + r`.
const SEED: u64 = 3_151_358;
/// 10,000, 25,000 and 100,000 rows.
const ROWS: SampleGrid =
    SampleGrid { name: "knn_matching_rows", factors: [(1, 10), (1, 4), (1, 1)] };
const MAX_ROWS: usize = 100_000;
/// Median interval width, as a multiple of the effect, the precision target allows.
const MAX_MEDIAN_WIDTH_OVER_EFFECT: f64 = 1.5;
const MIN_REPORTING_RATE: f64 = 0.9;

fn draw(rows: usize, seed: u64) -> (TabularData, IdentifiedEstimand) {
    let mut rng = CausalRng::from_seed(grid_seed(seed));
    let mut columns: Vec<Vec<f64>> = (0..COVARIATES).map(|_| Vec::with_capacity(rows)).collect();
    let (mut treatment, mut outcome) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for _ in 0..rows {
        let mut sum = 0.0;
        for column in &mut columns {
            let z = standard_normal(&mut rng);
            column.push(z);
            sum += z;
        }
        let treated = f64::from(rng.next_f64() < sigmoid(-0.8 + 0.3 * sum));
        treatment.push(treated);
        outcome.push(EFFECT * treated + 0.4 * sum + standard_normal(&mut rng));
    }
    let names: Vec<String> = (0..COVARIATES).map(|k| format!("z{k}")).collect();
    let mut table: Vec<(&str, &[f64])> =
        vec![("t", treatment.as_slice()), ("y", outcome.as_slice())];
    table.extend(
        names.iter().zip(&columns).map(|(name, column)| (name.as_str(), column.as_slice())),
    );
    let data = TabularData::from_f64_columns(table).expect("equal-length columns");
    let adjustment: Vec<VariableId> =
        (2..2 + u32::try_from(COVARIATES).unwrap()).map(VariableId::from_raw).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    (data, estimand)
}

/// ATT and its analytic standard error from the three-neighbour estimator, `None` on a refusal.
fn replicate(rows: usize, seed: u64) -> Option<(f64, f64)> {
    let (data, estimand) = draw(rows, seed);
    let mut knn = KnnDistanceMatching::new(NEIGHBORS).ok()?;
    knn.matching = knn.matching.with_population_variance(true);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
        .with_target_population(TargetPopulation::Treated);
    let prepared = knn.prepare(&data, &estimand, &query).ok()?;
    let effect = knn
        .fit(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ExecutionContext::for_tests(1),
            AssumptionSet::new(),
        )
        .ok()?;
    Some((effect.ate, effect.se_analytic()))
}

fn interval((ate, se): (f64, f64)) -> Option<(f64, f64)> {
    (ate.is_finite() && se.is_finite() && se > 0.0).then_some((ate - Z95 * se, ate + Z95 * se))
}

#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn knn_matching_interval_ci_coverage() {
    eprintln!("CALIBRATION_GATE_PROTOCOL population_linear");
    let rows = ROWS.n(MAX_ROWS);
    let mut tally = CoverageTally::new("knn_matching_interval", REPORTED_LEVEL);
    let mut widths = Vec::new();
    let mut reported = 0u32;
    let fits = map_replicates(n_sim(), |rep| replicate(rows, SEED + rep));
    let attempts = fits.len();
    let usable: Vec<(f64, f64)> = fits.iter().flatten().copied().collect();
    if usable.len() > 1 {
        let count = usable.len() as f64;
        let mean = usable.iter().map(|(point, _)| point).sum::<f64>() / count;
        let sd = (usable.iter().map(|(point, _)| (point - mean).powi(2)).sum::<f64>()
            / (count - 1.0))
            .sqrt();
        let se = (usable.iter().map(|(_, se)| se * se).sum::<f64>() / count).sqrt();
        eprintln!(
            "info knn interval diagnostics: bias={:.6} empirical_sd={sd:.6} rms_se={se:.6}",
            mean - EFFECT
        );
    }
    for fit in fits {
        match fit.and_then(interval) {
            Some((lo, hi)) => {
                reported += 1;
                widths.push(hi - lo);
                tally.record(Some((lo, hi)), EFFECT);
            }
            None => tally.skip(),
        }
    }
    widths.sort_by(f64::total_cmp);
    let median_width = widths.get(widths.len() / 2).copied().unwrap_or(f64::INFINITY);
    eprintln!(
        "knn matching interval: rows {rows}, reported {reported} of {attempts}, median width \
         {median_width:.4}"
    );
    assert!(
        f64::from(reported) >= MIN_REPORTING_RATE * attempts as f64,
        "only {reported} of {attempts} replicates reported an interval"
    );
    assert!(
        median_width <= MAX_MEDIAN_WIDTH_OVER_EFFECT * EFFECT,
        "median width {median_width} exceeds {MAX_MEDIAN_WIDTH_OVER_EFFECT} times the effect"
    );
    tally.assert();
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

/// Coverage of the Rubin interval of the joint normal imputation model at the true slope.
///
/// Design: the [`simulate`] law at `grid_n(400)` rows, 10 imputations of 10 iterations each, the
/// pooled slope's 95% interval scored against `TRUE_SLOPE = 2.9` (the slope of `y` on `x` alone,
/// `2 + 1.5 * 0.6`). Missingness in `y` is missing at random given `z`, which the joint normal
/// model conditions on, so the pooled interval is expected to cover at its nominal level `0.95`
/// (asserted through the harness band).
#[doc = "antecedent-measurement-group 2575 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn joint_normal_imputation_interval_covers_the_true_slope() {
    let n = measurement::grid_n(400);
    let ctx = ExecutionContext::for_tests(1);
    let mut tally = measurement::CoverageTally::new(
        "joint_normal_imputation_interval_covers_the_true_slope",
        0.95,
    );
    let intervals = measurement::map_replicates(measurement::n_sim(), |rep| {
        let seed = measurement::grid_seed(0x1A00_0000 + rep);
        let (x, y, z) = simulate(n, seed);
        let spec = ImputationSpec::new()
            .with_model(ImputationModel::JointNormal)
            .with_imputations(10)
            .with_iterations(10)
            .with_seed(seed);
        Some(pooled_slope(&imputer(&x, &y, &z, spec), &ctx).interval(0.95))
    });
    for interval in intervals {
        tally.record(interval, TRUE_SLOPE);
    }
    tally.assert();
}
