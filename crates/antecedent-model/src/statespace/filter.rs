//! The sequential (univariate) Kalman filter.
//!
//! The observed scalars of each period are processed one at a time, so no matrix of the
//! observed dimension is ever inverted. A scalar whose prediction variance is at or below a
//! relative tolerance is one the model already determines from the earlier data: it adds no
//! information and is skipped. It is then checked against that determined value. If the
//! observed value agrees to within a tolerance tied to the data scale it is counted as
//! zero-information; if not, the data contradict the model at that scalar and it is listed
//! with its residual as a [`ScalarConflict`]. Nothing is skipped silently. Missing scalars
//! are skipped and counted separately.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

use super::budget::{admit, check_cancelled, f64_bytes, forward_work, tape_bytes};
use super::dense::shape;
use super::design::{ObservationDesign, Observations};
use super::model::StateSpaceModel;
use super::system::{ScalarScratch, Scratch, System, scalar_update};
use crate::error::ModelError;

/// The default relative tolerance below which a scalar's prediction variance is treated as
/// zero information.
pub const ZERO_INFORMATION_TOLERANCE: f64 = 1e-12;

/// Options for [`filter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterOptions {
    tolerance: f64,
    store_moments: bool,
}

impl Default for FilterOptions {
    fn default() -> Self {
        Self { tolerance: ZERO_INFORMATION_TOLERANCE, store_moments: true }
    }
}

impl FilterOptions {
    /// Replace the zero-information tolerance (finite and not negative; checked on use).
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Whether predicted and filtered means and covariances are kept per period (default
    /// `true`). With `false` only the innovations and the log-likelihood are returned and the
    /// memory is `O(n^2)`.
    #[must_use]
    pub fn with_moments(mut self, store_moments: bool) -> Self {
        self.store_moments = store_moments;
        self
    }

    /// The zero-information tolerance.
    #[must_use]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Whether per-period moments are kept.
    pub(super) fn stores_moments(&self) -> bool {
        self.store_moments
    }

    pub(super) fn checked_tolerance(&self) -> Result<f64, ModelError> {
        if self.tolerance.is_finite() && self.tolerance >= 0.0 {
            Ok(self.tolerance)
        } else {
            Err(shape("zero-information tolerance must be finite and not negative".into()))
        }
    }
}

/// One scalar of the filter's tape.
pub(super) struct TapeScalar {
    pub(super) row: usize,
    pub(super) used: bool,
    pub(super) consistent: bool,
    pub(super) f: f64,
    pub(super) v: f64,
    /// Offset of the gain in [`Tape::gains`]; meaningful only when `used`.
    pub(super) gain: usize,
}

/// The observed scalars of a run of periods, in processing order. The covariance recursion
/// depends only on which scalars are observed, so the gains hold for any data with the same
/// pattern.
pub(super) struct Tape {
    /// The period the first entry of `period_start` refers to.
    pub(super) first: usize,
    /// `period_start[k]..period_start[k + 1]` indexes `scalars` for period `first + k`.
    pub(super) period_start: Vec<usize>,
    pub(super) scalars: Vec<TapeScalar>,
    pub(super) gains: Vec<f64>,
}

impl Tape {
    fn new(first: usize) -> Self {
        Self { first, period_start: vec![0], scalars: Vec::new(), gains: Vec::new() }
    }

    /// The scalar index range of period `t`.
    pub(super) fn range(&self, t: usize) -> std::ops::Range<usize> {
        let k = t - self.first;
        self.period_start[k]..self.period_start[k + 1]
    }
}

/// Base-block moments retained per period.
pub(super) struct Moments {
    pub(super) pred_mean: Vec<f64>,
    pub(super) pred_cov: Vec<f64>,
    pub(super) filt_mean: Vec<f64>,
    pub(super) filt_cov: Vec<f64>,
}

/// Everything a forward pass keeps.
pub(super) struct Forward {
    pub(super) tape: Tape,
    /// Retain `(a_t, P_t)` at periods `ckpt_first + k * interval`; `0` retains none.
    pub(super) interval: usize,
    pub(super) ckpt_first: usize,
    pub(super) ckpt_a: Vec<f64>,
    pub(super) ckpt_p: Vec<f64>,
    pub(super) loglik: f64,
    pub(super) n_used: usize,
    /// Skipped scalars whose observed value matches the model's determined value.
    pub(super) n_skipped: usize,
    /// Skipped scalars that contradict the model, in processing order.
    pub(super) conflicts: Vec<ScalarConflict>,
    pub(super) n_missing: usize,
    pub(super) moments: Option<Moments>,
}

impl Forward {
    pub(super) fn new(first: usize, interval: usize, store_moments: bool) -> Self {
        let moments = store_moments.then(|| Moments {
            pred_mean: Vec::new(),
            pred_cov: Vec::new(),
            filt_mean: Vec::new(),
            filt_cov: Vec::new(),
        });
        Self {
            tape: Tape::new(first),
            interval,
            ckpt_first: first,
            ckpt_a: Vec::new(),
            ckpt_p: Vec::new(),
            loglik: 0.0,
            n_used: 0,
            n_skipped: 0,
            conflicts: Vec::new(),
            n_missing: 0,
            moments,
        }
    }
}

fn push_base(
    sink_mean: &mut Vec<f64>,
    sink_cov: &mut Vec<f64>,
    a: &[f64],
    p: &[f64],
    n: usize,
    nb: usize,
) {
    sink_mean.extend_from_slice(&a[..nb]);
    for i in 0..nb {
        sink_cov.extend_from_slice(&p[i * n..i * n + nb]);
    }
}

/// Run the filter over periods `first..end` from the predicted moments `(a, p)` of `first`.
///
/// On return `(a, p)` are the filtered moments of the last period when `end` is the horizon
/// (no time update follows the final period), and otherwise the predicted moments of `end`.
/// Cancellation is polled once per period.
pub(super) fn run_forward(
    sys: &System<'_>,
    obs: &Observations,
    tol: f64,
    ctx: &ExecutionContext,
    range: std::ops::Range<usize>,
    a: &mut [f64],
    p: &mut [f64],
    out: &mut Forward,
) -> Result<(), ModelError> {
    let n = sys.n;
    let nb = sys.nb;
    let mut time_scratch = Scratch::new(n);
    let mut scalar_scratch = ScalarScratch::new(n);
    for t in range {
        check_cancelled(ctx)?;
        if out.interval > 0 && (t - out.ckpt_first).is_multiple_of(out.interval) {
            out.ckpt_a.extend_from_slice(a);
            out.ckpt_p.extend_from_slice(p);
        }
        if let Some(m) = out.moments.as_mut() {
            push_base(&mut m.pred_mean, &mut m.pred_cov, a, p, n, nb);
        }
        for &j in sys.design.rows_at(t) {
            let Some(y) = obs.value(j) else {
                out.n_missing += 1;
                continue;
            };
            let row = sys.design.row(j);
            let outcome = scalar_update(
                a,
                p,
                n,
                &row.z,
                row.variance,
                y - row.offset,
                tol,
                &mut scalar_scratch,
            )?;
            let gain = out.tape.gains.len();
            out.tape.scalars.push(TapeScalar {
                row: j,
                used: outcome.used,
                consistent: outcome.consistent,
                f: outcome.f,
                v: outcome.v,
                gain,
            });
            if outcome.used {
                out.tape.gains.extend_from_slice(&scalar_scratch.k);
                out.loglik -= 0.5
                    * (std::f64::consts::TAU.ln()
                        + outcome.f.ln()
                        + outcome.v * outcome.v / outcome.f);
                out.n_used += 1;
            } else if outcome.consistent {
                out.n_skipped += 1;
            } else {
                out.conflicts.push(ScalarConflict { row: j, period: t, residual: outcome.v });
            }
        }
        out.tape.period_start.push(out.tape.scalars.len());
        if let Some(m) = out.moments.as_mut() {
            push_base(&mut m.filt_mean, &mut m.filt_cov, a, p, n, nb);
        }
        if t + 1 < sys.horizon {
            sys.time_update(t, a, p, &mut time_scratch);
        }
    }
    Ok(())
}

/// One innovation of the filter: the scalar of design row `row` observed at `period`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Innovation {
    /// Design row.
    pub row: usize,
    /// Clock period of the row.
    pub period: usize,
    /// The innovation `v = y - d - z'a`.
    pub value: f64,
    /// The prediction variance `f = z'Pz + h`.
    pub variance: f64,
    /// `false` when the scalar was skipped as carrying no information.
    pub used: bool,
    /// `true` for a used scalar and for a skipped scalar whose observed value matches the
    /// value the model determines; `false` for a skipped scalar that contradicts it.
    pub consistent: bool,
}

/// An observed scalar the model already determines exactly (prediction variance at or below
/// the tolerance) whose observed value differs from the determined one by more than the
/// residual tolerance `sqrt(tol) (sqrt(scale) + max(|y - d|, |z'a|))`, where
/// `scale = h + |z|^2 max diag P`. The data contradict the model at this scalar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarConflict {
    /// Design row.
    pub row: usize,
    /// Clock period of the row.
    pub period: usize,
    /// The residual `y - d - z'a` against the determined value.
    pub residual: f64,
}

/// The result of [`filter`].
#[derive(Clone, Debug, PartialEq)]
pub struct FilterOutput {
    horizon: usize,
    state_dim: usize,
    pred_mean: Vec<f64>,
    pred_cov: Vec<f64>,
    filt_mean: Vec<f64>,
    filt_cov: Vec<f64>,
    innovations: Vec<Innovation>,
    loglik: f64,
    n_used: usize,
    n_skipped: usize,
    conflicts: Vec<ScalarConflict>,
    n_missing: usize,
}

impl FilterOutput {
    /// Number of periods.
    #[must_use]
    pub fn horizon(&self) -> usize {
        self.horizon
    }

    /// Number of base states per moment.
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Predicted means `E[alpha_t | y_{<t}]`, `horizon x state_dim` row-major (empty when
    /// moments were not kept).
    #[must_use]
    pub fn predicted_means(&self) -> &[f64] {
        &self.pred_mean
    }

    /// Predicted covariances, `horizon x state_dim x state_dim`.
    #[must_use]
    pub fn predicted_covs(&self) -> &[f64] {
        &self.pred_cov
    }

    /// Filtered means `E[alpha_t | y_{<=t}]`, `horizon x state_dim`.
    #[must_use]
    pub fn filtered_means(&self) -> &[f64] {
        &self.filt_mean
    }

    /// Filtered covariances, `horizon x state_dim x state_dim`.
    #[must_use]
    pub fn filtered_covs(&self) -> &[f64] {
        &self.filt_cov
    }

    /// Every observed scalar's innovation, in processing order.
    #[must_use]
    pub fn innovations(&self) -> &[Innovation] {
        &self.innovations
    }

    /// The log-likelihood by prediction-error decomposition over the scalars used.
    #[must_use]
    pub fn log_likelihood(&self) -> f64 {
        self.loglik
    }

    /// Scalars that entered the likelihood.
    #[must_use]
    pub fn n_used(&self) -> usize {
        self.n_used
    }

    /// Observed scalars skipped because the model already determines them and the observed
    /// value agrees (within the residual tolerance of [`ScalarConflict`]). They are not in
    /// the likelihood; a replay reproduces them to within that tolerance.
    #[must_use]
    pub fn n_zero_information(&self) -> usize {
        self.n_skipped
    }

    /// Observed scalars skipped because the model determines them and the observed value
    /// contradicts it. A nonempty list means the data have no density under the model; the
    /// likelihood covers the used scalars only.
    #[must_use]
    pub fn n_inconsistent(&self) -> usize {
        self.conflicts.len()
    }

    /// The contradicted scalars with their residuals, in processing order.
    #[must_use]
    pub fn inconsistent_scalars(&self) -> &[ScalarConflict] {
        &self.conflicts
    }

    /// Design rows not observed (missing, ragged edge or wholly missing period).
    #[must_use]
    pub fn n_missing(&self) -> usize {
        self.n_missing
    }
}

/// Run the sequential filter.
///
/// # Errors
/// [`ModelError::Shape`] for a design or data table that does not match the model or a bad
/// tolerance; [`ModelError::WorkLimit`] or [`ModelError::ResourceLimit`] before allocating
/// when the quoted work or storage exceeds the context's limits; [`ModelError::Cancelled`]
/// when cancelled (polled each period); [`ModelError::Numerical`] for a non-finite
/// innovation.
pub fn filter(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    options: &FilterOptions,
    ctx: &ExecutionContext,
) -> Result<FilterOutput, ModelError> {
    let tol = options.checked_tolerance()?;
    obs.check_against(design)?;
    let sys = System::new(model, design, ctx)?;
    let n = sys.n;
    let nb = sys.nb;
    let horizon = sys.horizon;
    let work = forward_work(n, sys.r, horizon, design.n_rows(), design.loading_nnz());
    let moment_cells = if options.store_moments {
        (horizon as u128).saturating_mul(2 * (nb as u128) * (nb as u128 + 1))
    } else {
        0
    };
    let bytes = f64_bytes(moment_cells)
        .saturating_add(f64_bytes(8 * (n as u128) * (n as u128)))
        .saturating_add(tape_bytes(n, design.n_rows()));
    let _lease = admit(ctx, work, bytes)?;

    let mut forward = Forward::new(0, 0, options.store_moments);
    let mut a = sys.a0.clone();
    let mut p = sys.p0.clone();
    run_forward(&sys, obs, tol, ctx, 0..horizon, &mut a, &mut p, &mut forward)?;

    let innovations = forward
        .tape
        .scalars
        .iter()
        .map(|s| Innovation {
            row: s.row,
            period: design.row_period(s.row),
            value: s.v,
            variance: s.f,
            used: s.used,
            consistent: s.consistent,
        })
        .collect();
    let moments = forward.moments.take();
    let (pred_mean, pred_cov, filt_mean, filt_cov) = match moments {
        Some(m) => (m.pred_mean, m.pred_cov, m.filt_mean, m.filt_cov),
        None => (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
    };
    Ok(FilterOutput {
        horizon,
        state_dim: nb,
        pred_mean,
        pred_cov,
        filt_mean,
        filt_cov,
        innovations,
        loglik: forward.loglik,
        n_used: forward.n_used,
        n_skipped: forward.n_skipped,
        conflicts: std::mem::take(&mut forward.conflicts),
        n_missing: forward.n_missing,
    })
}
