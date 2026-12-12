//! The augmented system the kernels run on, and its time and scalar updates.
//!
//! The base transition plus the lag rows form one constant matrix. The accumulator rows are
//! the only time-varying part of the transition: they are patched into a scratch copy at the
//! period they are used, so no per-period transition matrix is ever stored.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

use super::budget::{f64_bytes, quote};
use super::dense::{matmul, matmul_nt, shape, symmetrize};
use super::design::ObservationDesign;
use super::model::StateSpaceModel;
use crate::error::ModelError;

/// The model and design joined: dimensions `n` (augmented), `nb` (base), `r`, the constant
/// part of the transition, `R Q R'` and the augmented initial moments.
pub(super) struct System<'a> {
    pub(super) design: &'a ObservationDesign,
    pub(super) model: &'a StateSpaceModel,
    pub(super) n: usize,
    pub(super) nb: usize,
    pub(super) r: usize,
    pub(super) horizon: usize,
    pub(super) t_const: Vec<f64>,
    /// Augmented `R`, `n x r` (zero below the base block).
    pub(super) rmat: Vec<f64>,
    pub(super) rqr: Vec<f64>,
    pub(super) a0: Vec<f64>,
    pub(super) p0: Vec<f64>,
}

/// Scratch for the time update.
pub(super) struct Scratch {
    pub(super) t: Vec<f64>,
    tp: Vec<f64>,
    pn: Vec<f64>,
    an: Vec<f64>,
    c: Vec<f64>,
}

impl Scratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            t: vec![0.0; n * n],
            tp: vec![0.0; n * n],
            pn: vec![0.0; n * n],
            an: vec![0.0; n],
            c: vec![0.0; n],
        }
    }
}

/// Scratch for scalar updates. After a used update `k` holds the gain.
pub(super) struct ScalarScratch {
    pub(super) m: Vec<f64>,
    pub(super) k: Vec<f64>,
    b: Vec<f64>,
    bz: Vec<f64>,
}

impl ScalarScratch {
    pub(super) fn new(n: usize) -> Self {
        Self { m: vec![0.0; n], k: vec![0.0; n], b: vec![0.0; n * n], bz: vec![0.0; n] }
    }
}

/// The result of one scalar update: innovation `v`, prediction variance `f`, and whether the
/// scalar carried information (`false`: skipped as zero-information, state unchanged).
///
/// `consistent` is `true` for every used scalar and, for a skipped one, when the observed
/// value matches the value the model already determines (`|v|` within the residual
/// tolerance of [`scalar_update`]).
pub(super) struct ScalarOutcome {
    pub(super) v: f64,
    pub(super) f: f64,
    pub(super) used: bool,
    pub(super) consistent: bool,
}

impl<'a> System<'a> {
    /// Join `model` and `design`.
    ///
    /// The storage of the joined system (the constant transition, `R Q R'`, the augmented
    /// initial covariance and the disturbance products) and the work of forming it are quoted
    /// against `ctx` before any of it is allocated.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when the design was built for another state dimension;
    /// [`ModelError::WorkLimit`] or [`ModelError::ResourceLimit`] when the quote exceeds the
    /// context; [`ModelError::Cancelled`] when cancelled.
    pub(super) fn new(
        model: &'a StateSpaceModel,
        design: &'a ObservationDesign,
        ctx: &ExecutionContext,
    ) -> Result<Self, ModelError> {
        let nb = model.state_dim();
        if design.base_dim() != nb {
            return Err(shape(format!(
                "observation design was built for {} states but the model has {nb}",
                design.base_dim()
            )));
        }
        let n = design.augmented_dim();
        let r = model.shock_dim();
        let (n128, r128) = (n as u128, r as u128);
        let square = n128.saturating_mul(n128);
        // `R Q` (`n r r`) and `(R Q) R'` (`n n r`) products, two multiplications.
        let work = n128
            .saturating_mul(r128)
            .saturating_mul(r128)
            .saturating_add(square.saturating_mul(r128))
            .saturating_add(square);
        // `T`, `R Q R'` and `P0` (`3 n^2`), `R` and `R Q` (`2 n r`) and `a0` (`n`) doubles.
        let doubles = square
            .saturating_mul(3)
            .saturating_add(n128.saturating_mul(r128).saturating_mul(2))
            .saturating_add(n128);
        quote(ctx, work, f64_bytes(doubles))?;
        let mut t_const = vec![0.0; n * n];
        for i in 0..nb {
            for j in 0..nb {
                t_const[i * n + j] = model.transition()[i * nb + j];
            }
        }
        for &(row, col, value) in design.transition_extra() {
            t_const[row * n + col] += value;
        }
        let mut rmat = vec![0.0; n * r];
        rmat[..nb * r].copy_from_slice(model.disturbance_loading());
        let mut rq = vec![0.0; n * r];
        matmul(&rmat, n, r, model.state_cov(), r, &mut rq);
        let mut rqr = vec![0.0; n * n];
        matmul_nt(&rq, n, r, &rmat, n, &mut rqr);
        symmetrize(&mut rqr, n);
        let mut a0 = vec![0.0; n];
        a0[..nb].copy_from_slice(model.initial_mean());
        let mut p0 = vec![0.0; n * n];
        for i in 0..nb {
            for j in 0..nb {
                p0[i * n + j] = model.initial_cov()[i * nb + j];
            }
        }
        Ok(Self { design, model, n, nb, r, horizon: design.horizon(), t_const, rmat, rqr, a0, p0 })
    }

    /// The transition of period `t` to `t + 1` into `buffer` (`n x n`): the constant part with
    /// the accumulator rows patched in.
    pub(super) fn fill_transition(&self, t: usize, buffer: &mut [f64]) {
        let n = self.n;
        buffer.copy_from_slice(&self.t_const);
        for acc in self.design.accumulators() {
            let row = acc.state * n;
            buffer[row..row + n].fill(0.0);
            buffer[row + acc.state] = acc.keep[t];
            for &(k, w) in &acc.drive[t] {
                buffer[row + k] += w;
            }
        }
    }

    /// The deterministic input `c_t` on the augmented state into `out`.
    pub(super) fn fill_input(&self, t: usize, out: &mut [f64]) {
        out.fill(0.0);
        if let Some(c) = self.model.state_input_at(t) {
            out[..self.nb].copy_from_slice(c);
        }
    }

    /// `a <- T_t a + c_t` and `P <- T_t P T_t' + R Q R'`.
    pub(super) fn time_update(&self, t: usize, a: &mut [f64], p: &mut [f64], s: &mut Scratch) {
        let n = self.n;
        self.fill_transition(t, &mut s.t);
        matmul(&s.t, n, n, p, n, &mut s.tp);
        matmul_nt(&s.tp, n, n, &s.t, n, &mut s.pn);
        for i in 0..n * n {
            s.pn[i] += self.rqr[i];
        }
        symmetrize(&mut s.pn, n);
        p.copy_from_slice(&s.pn);
        self.fill_input(t, &mut s.c);
        for i in 0..n {
            let mut value = s.c[i];
            for j in 0..n {
                value += s.t[i * n + j] * a[j];
            }
            s.an[i] = value;
        }
        a.copy_from_slice(&s.an);
    }
}

/// Process one observed scalar `y_adj = y - d` with loading `z` and variance `h`.
///
/// With `M = P z`, `f = z'M + h`, `v = y_adj - z'a`: when `f` exceeds `tol` times its scale
/// (`h + |z|^2 max diag P`) the update is `K = M / f`, `a <- a + K v` and the Joseph form
/// `P <- (I - K z') P (I - K z')' + h K K'`, symmetrised. Otherwise the scalar carries no
/// information and nothing changes: the model already determines `z'a + d` (given the
/// earlier data) to within `sqrt(tol * scale)`. Such a scalar is consistent when
/// `|v| <= sqrt(tol) (sqrt(scale) + max(|y_adj|, |z'a|))`, a bound of the model's own
/// standard deviation plus a relative allowance in the data scale; a larger residual means
/// the data contradict the model at that scalar.
pub(super) fn scalar_update(
    a: &mut [f64],
    p: &mut [f64],
    n: usize,
    z: &[(usize, f64)],
    h: f64,
    y_adj: f64,
    tol: f64,
    w: &mut ScalarScratch,
) -> Result<ScalarOutcome, ModelError> {
    for i in 0..n {
        let mut sum = 0.0;
        for &(c, zc) in z {
            sum += p[i * n + c] * zc;
        }
        w.m[i] = sum;
    }
    let mut zm = 0.0;
    let mut za = 0.0;
    let mut znorm2 = 0.0;
    for &(c, zc) in z {
        zm += zc * w.m[c];
        za += zc * a[c];
        znorm2 += zc * zc;
    }
    let v = y_adj - za;
    let f = zm + h;
    if !f.is_finite() || !v.is_finite() {
        return Err(ModelError::Numerical {
            message: "state-space filter: a non-finite innovation".into(),
        });
    }
    let mut pmax = 0.0_f64;
    for i in 0..n {
        pmax = pmax.max(p[i * n + i]);
    }
    let scale = h + znorm2 * pmax;
    if f <= tol * scale {
        let residual_tolerance = tol.sqrt() * (scale.sqrt() + y_adj.abs().max(za.abs()));
        return Ok(ScalarOutcome { v, f, used: false, consistent: v.abs() <= residual_tolerance });
    }
    for i in 0..n {
        w.k[i] = w.m[i] / f;
        a[i] += w.k[i] * v;
    }
    // B = P - K M'.
    for i in 0..n {
        for j in 0..n {
            w.b[i * n + j] = p[i * n + j] - w.k[i] * w.m[j];
        }
    }
    for i in 0..n {
        let mut sum = 0.0;
        for &(c, zc) in z {
            sum += w.b[i * n + c] * zc;
        }
        w.bz[i] = sum;
    }
    // P = B - (B z) K' + h K K'.
    for i in 0..n {
        for j in 0..n {
            p[i * n + j] = w.b[i * n + j] - w.bz[i] * w.k[j] + h * w.k[i] * w.k[j];
        }
    }
    symmetrize(p, n);
    Ok(ScalarOutcome { v, f, used: true, consistent: true })
}
