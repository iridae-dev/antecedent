//! Penalized-propensity cross-fitted AIPW: the ridge and lasso routes fit and replay,
//! tune their penalty (and a lasso's support) on training rows only, keep the score table, row
//! identity, overlap report and retargeting, publish the cross-fitted influence-function SE and
//! the refit-bootstrap SE (which repeats penalty selection in every replicate), and the
//! declared GLM-to-penalized fallback runs and records the failed fit it replaced. A scope
//! outside the support, a machine-learning fallback and a design the outcome stage cannot fit
//! are refused with their reason codes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "test fixtures index small literals and build dense designs element by element"
)]

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SmallRoleSet, StreamDomain, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::{
    AipwAte, AipwWorkspace, EffectEstimate, EstimationError, PropensityNuisance, RidgeTuning,
    ScoreTable, retarget,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::standard_normal;
use antecedent_test_support::dot;

/// Raw columns of one synthetic data set.
#[derive(Clone)]
struct Raw {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<Vec<f64>>,
}

#[allow(
    dead_code,
    reason = "a shape shared with penalized_aipw_engineering.rs, whose tests use the rest"
)]
#[derive(Clone, Copy)]
enum Regime {
    /// Moderate overlap: `P(T = 1 | z) = expit(0.8 z0 - 0.5 z1)`.
    Moderate,
    /// `T = 1{z0 > 0}`: complete separation, so the unpenalized logistic has no MLE.
    Separated,
    /// Moderate overlap, with the last covariate an exact copy of the second.
    Duplicated,
}

/// `Y = 2 T + z0 + 0.5 z1 + noise`: the true average effect is 2.
fn draw(n: usize, p: usize, seed: u64, regime: Regime) -> Raw {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xE2);
    let mut z = vec![vec![0.0; n]; p];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        for column in &mut z {
            column[i] = standard_normal(&mut rng);
        }
        t[i] = match regime {
            Regime::Separated => f64::from(u8::from(z[0][i] > 0.0)),
            Regime::Moderate | Regime::Duplicated => {
                let eta = 0.8 * z[0][i] - 0.5 * z[1][i];
                f64::from(u8::from(rng.next_f64() < 1.0 / (1.0 + (-eta).exp())))
            }
        };
        y[i] = 2.0 * t[i] + z[0][i] + 0.5 * z[1][i] + 0.5 * standard_normal(&mut rng);
    }
    if matches!(regime, Regime::Duplicated) {
        let duplicate = z[1].clone();
        z[p - 1].clone_from(&duplicate);
    }
    Raw { t, y, z }
}

fn build(raw: &Raw) -> (TabularData, IdentifiedEstimand, AverageEffectQuery) {
    let n = raw.t.len();
    let p = raw.z.len();
    let mut builder = CausalSchemaBuilder::new();
    for index in 0..p + 2 {
        let (name, hint) = match index {
            0 => ("t".to_string(), RoleHint::TreatmentCandidate),
            1 => ("y".to_string(), RoleHint::OutcomeCandidate),
            j => (format!("z{}", j - 2), RoleHint::Context),
        };
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
    }
    let schema = builder.build().unwrap();
    let mut values = vec![raw.t.clone(), raw.y.clone()];
    values.extend(raw.z.iter().cloned());
    let columns = values
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(u32::try_from(i).unwrap()),
                    Arc::from(v),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    let adjustment: Vec<VariableId> =
        (0..p).map(|j| VariableId::from_raw(u32::try_from(j + 2).unwrap())).collect();
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from(adjustment),
        ExprId::from_raw(0),
    );
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (TabularData::new(storage), estimand, query)
}

fn ridge(grid: &[f64], inner_folds: usize) -> AipwAte {
    AipwAte {
        propensity: PropensityNuisance::ridge_logistic(
            RidgeTuning::new(grid, inner_folds).unwrap(),
        ),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0)
}

fn lasso(grid: &[f64], inner_folds: usize) -> AipwAte {
    AipwAte {
        propensity: PropensityNuisance::lasso_with(RidgeTuning::new(grid, inner_folds).unwrap()),
        ..AipwAte::new()
    }
    .with_bootstrap_replicates(0)
}

fn with_bootstrap(est: AipwAte, replicates: u32) -> AipwAte {
    est.with_bootstrap_replicates(replicates)
}

fn run(est: &AipwAte, raw: &Raw, seed: u64) -> Result<EffectEstimate, EstimationError> {
    let (data, estimand, query) = build(raw);
    let problem = est.prepare(&data, &estimand, &query)?;
    est.fit(
        &problem,
        &mut AipwWorkspace::default(),
        &ExecutionContext::for_tests(seed),
        AssumptionSet::new(),
    )
}

fn selected_lambdas(estimate: &EffectEstimate) -> Vec<f64> {
    estimate
        .crossfit
        .learner_provenance
        .iter()
        .map(|p| {
            let (_, bits) = p.spec.split_once(':').expect("a penalized fold's spec");
            f64::from_bits(bits.parse::<u64>().unwrap())
        })
        .collect()
}

// ---- independent score calculation (written here, not taken from the crate) ----------------

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Solve `A x = b` by Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let pivot = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, pivot);
        b.swap(c, pivot);
        let pivot_row = a[c].clone();
        for r in c + 1..n {
            let f = a[r][c] / pivot_row[c];
            for k in c..n {
                a[r][k] -= f * pivot_row[k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for k in r + 1..n {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
    }
    x
}

/// Newton's method on `-loglik + (lambda / 2) * sum_{j >= 1} beta_j^2`; rows are `[1, z...]`.
fn ridge_logistic(x: &[Vec<f64>], y: &[f64], lambda: f64) -> Vec<f64> {
    let p = x[0].len();
    let mut beta = vec![0.0; p];
    for _ in 0..200 {
        let mut g = vec![0.0; p];
        let mut h = vec![vec![0.0; p]; p];
        for (row, &yi) in x.iter().zip(y) {
            let eta: f64 = row.iter().zip(&beta).map(|(a, b)| a * b).sum();
            let mu = expit(eta);
            let w = mu * (1.0 - mu);
            for i in 0..p {
                g[i] += row[i] * (yi - mu);
                for j in 0..p {
                    h[i][j] += w * row[i] * row[j];
                }
            }
        }
        for j in 1..p {
            g[j] -= lambda * beta[j];
            h[j][j] += lambda;
        }
        let step = solve(h, g);
        let mut largest = 0.0_f64;
        for j in 0..p {
            beta[j] += step[j];
            largest = largest.max(step[j].abs());
        }
        if largest < 1e-13 {
            break;
        }
    }
    beta
}

fn ols(x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let p = x[0].len();
    let mut xtx = vec![vec![0.0; p]; p];
    let mut xty = vec![0.0; p];
    for (row, &yi) in x.iter().zip(y) {
        for i in 0..p {
            xty[i] += row[i] * yi;
            for j in 0..p {
                xtx[i][j] += row[i] * row[j];
            }
        }
    }
    solve(xtx, xty)
}

/// Out-of-fold AIPW scores recomputed from the raw data, the table's fold ids and the
/// penalties it selected: standardize on the training rows, fit the ridge logistic and the
/// two arm OLS fits on the training rows, score the held-out rows.
fn independent_scores(
    raw: &Raw,
    fold_ids: &[u32],
    n_folds: usize,
    lambdas: &[f64],
    clip: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = raw.t.len();
    let p = raw.z.len();
    let row = |i: usize| -> Vec<f64> {
        let mut r = vec![1.0];
        r.extend(raw.z.iter().map(|c| c[i]));
        r
    };
    let mut s0 = vec![0.0; n];
    let mut s1 = vec![0.0; n];
    for k in 0..n_folds {
        let train: Vec<usize> = (0..n).filter(|&i| fold_ids[i] as usize != k).collect();
        let valid: Vec<usize> = (0..n).filter(|&i| fold_ids[i] as usize == k).collect();
        let mut mean = vec![0.0; p + 1];
        let mut sd = vec![1.0; p + 1];
        for j in 1..=p {
            let col: Vec<f64> = train.iter().map(|&i| raw.z[j - 1][i]).collect();
            let m = col.iter().sum::<f64>() / col.len() as f64;
            let v = col.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / col.len() as f64;
            mean[j] = m;
            sd[j] = v.sqrt();
        }
        let standardized = |i: usize| -> Vec<f64> {
            let mut r = row(i);
            for j in 1..=p {
                r[j] = (r[j] - mean[j]) / sd[j];
            }
            r
        };
        let xs: Vec<Vec<f64>> = train.iter().map(|&i| standardized(i)).collect();
        let ts: Vec<f64> = train.iter().map(|&i| raw.t[i]).collect();
        let gamma = ridge_logistic(&xs, &ts, lambdas[k]);
        let arm_fit = |treated: bool| -> Vec<f64> {
            let rows: Vec<usize> =
                train.iter().copied().filter(|&i| (raw.t[i] > 0.5) == treated).collect();
            let x: Vec<Vec<f64>> = rows.iter().map(|&i| row(i)).collect();
            let y: Vec<f64> = rows.iter().map(|&i| raw.y[i]).collect();
            ols(&x, &y)
        };
        let (b0, b1) = (arm_fit(false), arm_fit(true));
        for &i in &valid {
            let e = expit(dot(&standardized(i), &gamma)).clamp(1e-9, 1.0 - 1e-9);
            let e = e.clamp(clip, 1.0 - clip);
            let r = row(i);
            let (m0, m1) = (dot(&r, &b0), dot(&r, &b1));
            let (t, y) = (raw.t[i], raw.y[i]);
            s0[i] = m0 + (1.0 - t) / (1.0 - e) * (y - m0);
            s1[i] = m1 + t / e * (y - m1);
        }
    }
    (s0, s1)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Independent weighted means and covariance of the two arm score columns: the point is
/// `sum w phi / sum w`, the covariance `n / (n - 1) * sum (w_i / sum w)^2 (phi - m)(phi' - m')`.
fn weighted_summary(s0: &[f64], s1: &[f64], w: &[f64]) -> ([f64; 2], [[f64; 2]; 2]) {
    let n = s0.len() as f64;
    let total: f64 = w.iter().sum();
    let m = [
        s0.iter().zip(w).map(|(s, wi)| s * wi).sum::<f64>() / total,
        s1.iter().zip(w).map(|(s, wi)| s * wi).sum::<f64>() / total,
    ];
    let cols = [s0, s1];
    let mut cov = [[0.0; 2]; 2];
    for a in 0..2 {
        for b in 0..2 {
            let acc: f64 = (0..s0.len())
                .map(|i| (w[i] / total).powi(2) * (cols[a][i] - m[a]) * (cols[b][i] - m[b]))
                .sum();
            cov[a][b] = n / (n - 1.0) * acc;
        }
    }
    (m, cov)
}

fn table(estimate: &EffectEstimate) -> &ScoreTable {
    estimate.scores.table.as_ref().expect("the penalized route keeps its score table")
}

// ---- tests ---------------------------------------------------------------------------------

/// The point is the mean of the stored scores, and the scores, the retargeted point and the
/// retargeted covariance equal a calculation written here from the raw data, the table's fold
/// ids and the penalties it selected.
#[test]
fn scores_match_an_independent_calculation_and_retarget_exactly() {
    let raw = draw(400, 5, 17, Regime::Moderate);
    let est = ridge(&[0.5, 5.0, 50.0], 4);
    let estimate = run(&est, &raw, 29).unwrap();
    let t = table(&estimate);
    let (c0, c1) = (t.column(0).unwrap(), t.column(1).unwrap());

    // Score-mean identity.
    let contrast: Vec<f64> = c0.iter().zip(c1).map(|(a, b)| b - a).collect();
    assert!((estimate.ate - mean(&contrast)).abs() < 1e-12);

    // Independent out-of-fold scores.
    let lambdas = selected_lambdas(&estimate);
    let (s0, s1) = independent_scores(&raw, &t.fold_ids, 5, &lambdas, 0.01);
    for i in 0..raw.t.len() {
        assert!((c0[i] - s0[i]).abs() < 1e-5, "arm 0 row {i}: {} vs {}", c0[i], s0[i]);
        assert!((c1[i] - s1[i]).abs() < 1e-5, "arm 1 row {i}: {} vs {}", c1[i], s1[i]);
    }
    let independent_ate = mean(&s1) - mean(&s0);
    assert!((estimate.ate - independent_ate).abs() < 1e-5);

    // Retargeted point and covariance, from the table and from the independent scores.
    let weights: Vec<f64> = raw.z[0].iter().map(|z| (0.3 * z).exp()).collect();
    let summary = t.summarize(Some(&weights)).unwrap();
    let (m, cov) = weighted_summary(c0, c1, &weights);
    let (m_ind, cov_ind) = weighted_summary(&s0, &s1, &weights);
    for a in 0..2 {
        assert!((summary.means[a] - m[a]).abs() < 1e-12);
        assert!((m[a] - m_ind[a]).abs() < 1e-5);
        for b in 0..2 {
            let got = summary.covariance.get(a, b);
            assert!((got - cov[a][b]).abs() <= 1e-12 * (1.0 + got.abs()), "cov {a}{b}");
            assert!((cov[a][b] - cov_ind[a][b]).abs() < 1e-5, "independent cov {a}{b}");
        }
    }

    // The table retargets through the shared retarget routine: constant relative weights
    // leave the target unchanged and reproduce the point and the unweighted covariance.
    let ones = vec![1.0; raw.t.len()];
    let (result, overlap_failed) = retarget(t, &ones, &[], None, None, None).unwrap();
    assert!(!overlap_failed);
    let (m_one, cov_one) = weighted_summary(c0, c1, &ones);
    let value = result.contrast.as_ref().expect("a mean contrast").value;
    assert!((value - estimate.ate).abs() < 1e-12);
    assert!(
        (result.summary.means[1] - result.summary.means[0] - (m_one[1] - m_one[0])).abs() < 1e-12
    );
    assert!((result.covariance.get(0, 1) - cov_one[0][1]).abs() < 1e-12);
}

/// The refit-bootstrap SE is close to an independent bootstrap written here: it resamples the
/// rows with its own generator, builds a data set from each resample and calls the public fit
/// (which re-tunes the penalty on the resample). The two differ only by Monte Carlo error and by
/// the library keeping a copied row's unit identity inside one fold (copies in different folds
/// leak). The tolerance is a ratio in [0.6, 1.6]: with 60 replicates each the SE of an SE is
/// about `1 / sqrt(2 * 60)` = 9%, so the ratio of two independent estimates has sd near 13% and
/// the band is about 3.5 sd either side of 1, with room for the leakage.
#[test]
fn the_refit_bootstrap_is_close_to_an_independent_bootstrap_through_the_public_fit() {
    let raw = draw(250, 3, 47, Regime::Moderate);
    let n = raw.t.len();
    let grid = [0.5, 5.0, 50.0];
    let library = run(&with_bootstrap(ridge(&grid, 3), 60), &raw, 9).unwrap();
    let library_se = library.se_bootstrap().expect("a refit bootstrap SE");

    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut draw_index = |bound: usize| -> usize {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((state >> 33) % bound as u64).unwrap()
    };
    let est = ridge(&grid, 3);
    let mut estimates = Vec::new();
    for replicate in 0..60 {
        let idx: Vec<usize> = (0..n).map(|_| draw_index(n)).collect();
        let resampled = Raw {
            t: idx.iter().map(|&i| raw.t[i]).collect(),
            y: idx.iter().map(|&i| raw.y[i]).collect(),
            z: raw.z.iter().map(|c| idx.iter().map(|&i| c[i]).collect()).collect(),
        };
        if let Ok(estimate) = run(&est, &resampled, 100 + replicate) {
            estimates.push(estimate.ate);
        }
    }
    assert!(estimates.len() >= 50, "{} of 60 independent replicates fit", estimates.len());
    let m = mean(&estimates);
    let independent_se = (estimates.iter().map(|a| (a - m) * (a - m)).sum::<f64>()
        / (estimates.len() as f64 - 1.0))
        .sqrt();
    let ratio = library_se / independent_se;
    assert!((0.6..1.6).contains(&ratio), "library {library_se} vs independent {independent_se}");
    // Both estimate the same sampling variability as the influence-function SE does.
    let influence = library.se_analytic();
    assert!((0.6..1.7).contains(&(library_se / influence)), "{library_se} vs IF {influence}");
}

/// Repeated sampling on known truth (a test with fixed seeds, not a coverage record): over 100
/// simulated data sets with both nuisances correctly specified, the 95% interval from the
/// cross-fitted influence-function SE of the ridge and of the lasso route covers the effect 2.
/// The bound is the nominal 0.95 minus about three Monte Carlo standard errors (0.022) and a
/// finite-sample allowance; the measured coverage lives in the calibration suite.
#[test]
fn the_influence_interval_covers_the_known_effect_in_repeated_sampling() {
    for (name, est) in [("ridge", ridge(&[0.5, 50.0], 3)), ("lasso", lasso(&[2.0, 20.0], 3))] {
        let mut covered = 0u32;
        let reps = 100u32;
        for r in 0..reps {
            let raw = draw(200, 3, 900 + u64::from(r), Regime::Moderate);
            let estimate = run(&est, &raw, u64::from(r)).unwrap();
            if (estimate.ate - 2.0).abs() <= 1.96 * estimate.se_analytic() {
                covered += 1;
            }
        }
        let coverage = f64::from(covered) / f64::from(reps);
        assert!((0.87..=0.995).contains(&coverage), "{name}: coverage {coverage}");
    }
}
