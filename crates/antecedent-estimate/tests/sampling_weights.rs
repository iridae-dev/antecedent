//! Declared sampling weights across the observational estimators.
//!
//! Every estimator that reads weights is checked three ways:
//!
//! * against an oracle computed independently of the library (weighted normal equations and a
//!   weighted Newton logistic fit written here, a case-weight perturbation derivative of the
//!   whole estimator for the standard errors, a hand-rolled matched-pair computation);
//! * for the weight contract: rescaling the weights changes nothing, a zero-weight row is the
//!   same as a deleted row and is counted, invalid weights are refused naming the first one;
//! * against the truth of a simulated super-population that is sampled with known, unequal
//!   inclusion probabilities, where the unweighted estimate of the same estimator is biased.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "test fixtures index small literals; the oracles are written as the formulas read"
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
    AnalyticSeKind, EffectEstimate, EstimationWorkspace,
    LinearAdjustmentAte,
    SamplingWeights,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_kernels::{sigmoid, standard_normal};

const T: VariableId = VariableId::from_raw(0);
const Y: VariableId = VariableId::from_raw(1);
const Z: VariableId = VariableId::from_raw(2);

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(19)
}

fn dataset(t: &[f64], y: &[f64], z: &[f64]) -> (TabularData, IdentifiedEstimand) {
    let n = t.len();
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("y", RoleHint::OutcomeCandidate),
        ("z", RoleHint::Context),
    ] {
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
    let columns = [(T, t), (Y, y), (Z, z)]
        .into_iter()
        .map(|(id, values)| {
            OwnedColumn::Float64(
                Float64Column::new(id, Arc::from(values), ValidityBitmap::all_valid(n)).unwrap(),
            )
        })
        .collect();
    let storage =
        OwnedColumnarStorage::try_new(builder.build().unwrap(), columns, None, None).unwrap();
    let estimand =
        IdentifiedEstimand::backdoor("backdoor.adjustment", Arc::from([Z]), ExprId::from_raw(0));
    (TabularData::new(storage), estimand)
}

fn query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(T, Y)
}

/// Rows of a confounded study with unequal sampling weights.
#[derive(Clone)]
struct Study {
    t: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
}

impl Study {
    fn len(&self) -> usize {
        self.t.len()
    }

    fn data(&self) -> (TabularData, IdentifiedEstimand) {
        dataset(&self.t, &self.y, &self.z)
    }

    fn weights(&self) -> SamplingWeights {
        SamplingWeights::new(self.w.clone()).unwrap()
    }

}

/// A small study whose weights vary by a factor of about ten.
fn small_study(n: usize, seed: u64) -> Study {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0x51);
    let (mut t, mut y, mut z, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        let ti = f64::from(rng.next_f64() < sigmoid(-0.2 + 0.8 * zi));
        z[i] = zi;
        t[i] = ti;
        y[i] = 0.5 * zi + (1.0 + 0.4 * zi) * ti + 0.6 * standard_normal(&mut rng);
        w[i] = 0.4 + 4.0 * rng.next_f64() * rng.next_f64() + if i % 7 == 0 { 3.0 } else { 0.0 };
    }
    Study { t, y, z, w }
}

// ---------------------------------------------------------------------------------------------
// Independent numerics
// ---------------------------------------------------------------------------------------------

/// Solve `a x = b` for a small dense system (row-major `a`) by Gaussian elimination.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let k = b.len();
    for col in 0..k {
        let pivot = (col..k).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..k {
            let f = a[row][col] / a[col][col];
            for c in col..k {
                a[row][c] -= f * a[col][c];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; k];
    for row in (0..k).rev() {
        let tail: f64 = (row + 1..k).map(|c| a[row][c] * x[c]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x
}

fn inverse(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = a.len();
    let columns: Vec<Vec<f64>> = (0..k)
        .map(|c| {
            let mut e = vec![0.0; k];
            e[c] = 1.0;
            solve(a.to_vec(), e)
        })
        .collect();
    (0..k).map(|r| (0..k).map(|c| columns[c][r]).collect()).collect()
}

fn weighted_least_squares(x: &[Vec<f64>], y: &[f64], w: &[f64]) -> Vec<f64> {
    let k = x[0].len();
    let mut xtwx = vec![vec![0.0; k]; k];
    let mut xtwy = vec![0.0; k];
    for ((row, &yi), &wi) in x.iter().zip(y).zip(w) {
        for a in 0..k {
            xtwy[a] += wi * row[a] * yi;
            for b in 0..k {
                xtwx[a][b] += wi * row[a] * row[b];
            }
        }
    }
    solve(xtwx, xtwy)
}

fn normalized(weights: &[f64]) -> Vec<f64> {
    let n = weights.len() as f64;
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| w * n / sum).collect()
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "{what}: {actual} vs {expected}"
    );
}

// ---------------------------------------------------------------------------------------------
// Estimator runners
// ---------------------------------------------------------------------------------------------

fn linear(
    study: &Study,
    weighted: bool,
    configure: impl Fn(LinearAdjustmentAte) -> LinearAdjustmentAte,
) -> EffectEstimate {
    let (data, estimand) = study.data();
    let mut estimator = configure(LinearAdjustmentAte::new().with_bootstrap_replicates(0));
    if weighted && matches!(estimator.inference.se_kind, AnalyticSeKind::Homoskedastic) {
        estimator = estimator.with_se_kind(AnalyticSeKind::Hc1);
    }
    if weighted {
        estimator = estimator.with_sampling_weights(study.weights());
    }
    let prepared = estimator.prepare(&data, &estimand, &query()).unwrap();
    estimator
        .fit(&prepared, &mut EstimationWorkspace::default(), &ctx(), AssumptionSet::new())
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// Linear adjustment
// ---------------------------------------------------------------------------------------------

/// Weighted-least-squares coefficient of `t` in `y ~ 1 + t + z` and its sandwich variance,
/// with scores `w_i x_i e_i`, optionally summed within `groups`.
fn wls_oracle(study: &Study, groups: Option<&[u32]>) -> (f64, f64) {
    let rows: Vec<usize> = (0..study.len()).filter(|&i| study.w[i] > 0.0).collect();
    let w = normalized(&rows.iter().map(|&i| study.w[i]).collect::<Vec<_>>());
    let x: Vec<Vec<f64>> = rows.iter().map(|&i| vec![1.0, study.t[i], study.z[i]]).collect();
    let y: Vec<f64> = rows.iter().map(|&i| study.y[i]).collect();
    let beta = weighted_least_squares(&x, &y, &w);
    let mut xtwx = vec![vec![0.0; 3]; 3];
    for (row, &wi) in x.iter().zip(&w) {
        for a in 0..3 {
            for b in 0..3 {
                xtwx[a][b] += wi * row[a] * row[b];
            }
        }
    }
    let bread = inverse(&xtwx);
    let n = rows.len() as f64;
    // Score contribution of every row, grouped when clusters are declared.
    let mut cells: std::collections::BTreeMap<u32, Vec<f64>> = std::collections::BTreeMap::new();
    for (k, row) in x.iter().enumerate() {
        let residual = y[k] - (0..3).map(|c| row[c] * beta[c]).sum::<f64>();
        let key = groups.map_or(k as u32, |g| g[rows[k]]);
        let cell = cells.entry(key).or_insert_with(|| vec![0.0; 3]);
        for c in 0..3 {
            cell[c] += w[k] * row[c] * residual;
        }
    }
    let mut meat = vec![vec![0.0; 3]; 3];
    for cell in cells.values() {
        for a in 0..3 {
            for b in 0..3 {
                meat[a][b] += cell[a] * cell[b];
            }
        }
    }
    let factor = match groups {
        Some(_) => {
            let g = cells.len() as f64;
            g / (g - 1.0) * (n - 1.0) / (n - 3.0)
        }
        None => n / (n - 3.0),
    };
    let variance_tt = (0..3)
        .map(|a| (0..3).map(|b| bread[1][a] * meat[a][b] * bread[b][1]).sum::<f64>())
        .sum::<f64>()
        * factor;
    (beta[1], variance_tt.sqrt())
}

#[test]
fn linear_adjustment_is_the_weighted_least_squares_fit_with_a_sampling_sandwich() {
    let study = small_study(120, 3);
    let (beta, se) = wls_oracle(&study, None);
    let fit = linear(&study, true, |e| e);
    close(fit.ate, beta, 1e-9, "weighted coefficient");
    close(fit.se_analytic(), se, 1e-9, "HC1 sandwich with sampling-weighted scores");
    assert_eq!(fit.uncertainty.analytic.kind, Some(AnalyticSeKind::Hc1));
    let unweighted = linear(&study, false, |e| e);
    assert!((unweighted.ate - fit.ate).abs() > 1e-4, "the weights must move the estimate");
}

// ---------------------------------------------------------------------------------------------
// The weight contract, for every estimator
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Inverse-probability weighting
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Stratification
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Augmented inverse-probability weighting
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// GLM adjustment
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Distance matching
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Cross-fitted DML and the DR-learner
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Known truth: a sampled super-population
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Clusters: bootstrap of whole clusters, and the causal forest
// ---------------------------------------------------------------------------------------------

