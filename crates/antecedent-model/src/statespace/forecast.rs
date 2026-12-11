//! The predictive law of linear functionals of the state path: forecasts and nowcasts.
//!
//! A [`Functional`] is `sum w * alpha_t[k] + constant` over declared `(period, coordinate)`
//! terms, for instance one row of an aggregate operator evaluated on the latent series. Each
//! functional is carried through the filter as one extra accumulator state, so the joint mean
//! and covariance of any set of functionals given the data is the filtered law of the final
//! period read through the functionals' read vectors: exact, with the cross-period
//! dependence of the state path included. A window that extends beyond the last observation
//! (the current incomplete period) is simply a functional whose later periods are unobserved;
//! the clock must cover the window.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext, mix64};
use antecedent_kernels::standard_normal;

use super::budget::{admit, f64_bytes, forward_work, tape_bytes};
use super::dense::{numerical, psd_factor, shape};
use super::design::{LatentLoading, ObservationDesign, Observations};
use super::filter::{FilterOptions, Forward, run_forward};
use super::model::StateSpaceModel;
use super::system::System;
use crate::aggregate::AggregateOperator;
use crate::error::ModelError;

/// A linear functional of the state path: `sum w * alpha_period[coordinate] + constant`.
#[derive(Clone, Debug, PartialEq)]
pub struct Functional {
    terms: Vec<(usize, usize, f64)>,
    constant: f64,
}

impl Functional {
    /// A functional from `(period, coordinate, weight)` terms and a constant.
    ///
    /// # Errors
    /// [`ModelError::Numerical`] for a non-finite weight or constant.
    pub fn new(terms: Vec<(usize, usize, f64)>, constant: f64) -> Result<Self, ModelError> {
        if !constant.is_finite() || terms.iter().any(|t| !t.2.is_finite()) {
            return Err(numerical("functional: a weight or the constant is not finite".into()));
        }
        Ok(Self { terms, constant })
    }

    /// Row `row` of `aggregate` evaluated on the latent series `loading` over a clock of
    /// `horizon` periods (column `series * horizon + period`).
    ///
    /// # Errors
    /// [`ModelError::Shape`] for an operator whose input count is not `n_series * horizon`, a
    /// row out of range, or an incomplete row (a window that runs past the clock is not a
    /// quantity; extend the clock so the window is complete).
    pub fn from_aggregate_row(
        loading: &LatentLoading,
        aggregate: &AggregateOperator,
        row: usize,
        horizon: usize,
    ) -> Result<Self, ModelError> {
        if horizon == 0 || loading.n_series().checked_mul(horizon) != Some(aggregate.n_inputs()) {
            return Err(shape(format!(
                "functional: the operator has {} inputs, not {} latent series over {horizon} periods",
                aggregate.n_inputs(),
                loading.n_series()
            )));
        }
        if row >= aggregate.n_rows() {
            return Err(shape(format!("functional: row {row} of {}", aggregate.n_rows())));
        }
        if !aggregate.is_complete(row) {
            return Err(shape(format!(
                "functional: row {} is incomplete (its window runs past the clock)",
                aggregate.names()[row]
            )));
        }
        let mut terms = Vec::new();
        for (column, weight) in aggregate.row(row) {
            let (series, period) = (column / horizon, column % horizon);
            for (k, &l) in loading.row(series).iter().enumerate() {
                if l.abs() > 0.0 {
                    terms.push((period, k, weight * l));
                }
            }
        }
        Self::new(terms, 0.0)
    }
}

/// The joint Gaussian predictive law of a set of functionals given the data.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveLaw {
    mean: Vec<f64>,
    cov: Vec<f64>,
}

impl PredictiveLaw {
    /// Number of functionals.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// The predictive means.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The predictive covariance, `dim x dim` row-major.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        &self.cov
    }

    /// `n_draws` joint draws of the functionals; draw `i` depends only on `(seed, i)`.
    ///
    /// # Errors
    /// [`ModelError::Numerical`] when the covariance cannot be factored.
    pub fn draws(&self, n_draws: usize, seed: u64) -> Result<Vec<Vec<f64>>, ModelError> {
        let m = self.dim();
        let l = psd_factor(&self.cov, m)
            .ok_or_else(|| numerical("predictive covariance cannot be factored".into()))?;
        let mut out = Vec::with_capacity(n_draws);
        let mut z = vec![0.0; m];
        for draw in 0..n_draws {
            let mut rng = CausalRng::from_seed(mix64(mix64(seed) ^ (draw as u64).wrapping_add(1)));
            for slot in &mut z {
                *slot = standard_normal(&mut rng);
            }
            let mut value = self.mean.clone();
            for i in 0..m {
                for j in 0..=i {
                    value[i] += l[i * m + j] * z[j];
                }
            }
            out.push(value);
        }
        Ok(out)
    }
}

/// The joint predictive law of `functionals` given the data.
///
/// # Errors
/// [`ModelError::Shape`] for a functional term outside the horizon or the states, or no
/// functionals; the resource, cancellation and numerical errors of
/// [`super::filter::filter`].
pub fn predictive_law(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    functionals: &[Functional],
    options: &FilterOptions,
    ctx: &ExecutionContext,
) -> Result<PredictiveLaw, ModelError> {
    let tol = options.checked_tolerance()?;
    obs.check_against(design)?;
    if functionals.is_empty() {
        return Err(shape("predictive law: no functionals declared".into()));
    }
    let horizon = design.horizon();
    let nb = design.base_dim();
    let mut extra = Vec::with_capacity(functionals.len());
    let mut last_drive: Vec<Vec<(usize, f64)>> = Vec::with_capacity(functionals.len());
    for (index, functional) in functionals.iter().enumerate() {
        let mut drive: Vec<Vec<(usize, f64)>> = vec![Vec::new(); horizon];
        for &(period, coordinate, weight) in &functional.terms {
            if period >= horizon || coordinate >= nb {
                return Err(shape(format!(
                    "functional {index}: term (period {period}, state {coordinate}) is outside \
                     {horizon} periods and {nb} states"
                )));
            }
            match drive[period].iter_mut().find(|entry| entry.0 == coordinate) {
                Some(entry) => entry.1 += weight,
                None => drive[period].push((coordinate, weight)),
            }
        }
        last_drive.push(drive[horizon - 1].clone());
        extra.push((vec![1.0; horizon], drive));
    }
    let (extended, states) = design.with_accumulators(extra);
    let sys = System::new(model, &extended)?;
    let n = sys.n;
    let work = forward_work(n, sys.r, horizon, extended.n_rows(), extended.loading_nnz());
    let bytes =
        tape_bytes(n, extended.n_rows()).saturating_add(f64_bytes(8 * (n as u128) * (n as u128)));
    let _lease = admit(ctx, work, bytes)?;

    let mut forward = Forward::new(0, 0, false);
    let mut a = sys.a0.clone();
    let mut p = sys.p0.clone();
    run_forward(&sys, obs, tol, ctx, 0..horizon, &mut a, &mut p, &mut forward)?;

    let m = functionals.len();
    let reads: Vec<Vec<(usize, f64)>> = (0..m)
        .map(|i| {
            let mut read = vec![(states[i], 1.0)];
            read.extend_from_slice(&last_drive[i]);
            read
        })
        .collect();
    let mean: Vec<f64> = (0..m)
        .map(|i| functionals[i].constant + reads[i].iter().map(|&(k, w)| w * a[k]).sum::<f64>())
        .collect();
    let mut cov = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut sum = 0.0;
            for &(k, wk) in &reads[i] {
                for &(l, wl) in &reads[j] {
                    sum += wk * p[k * n + l] * wl;
                }
            }
            cov[i * m + j] = sum;
        }
    }
    for i in 0..m {
        for j in 0..i {
            let mean_value = 0.5 * (cov[i * m + j] + cov[j * m + i]);
            cov[i * m + j] = mean_value;
            cov[j * m + i] = mean_value;
        }
    }
    Ok(PredictiveLaw { mean, cov })
}
