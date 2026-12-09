//! Serial-dependence correction for Bayesian fits on time-ordered rows.
//!
//! The conjugate Normal–Inverse-Gamma likelihood (and the Laplace / HMC Gaussian
//! likelihoods) treat design rows as independent. On a lag-aligned temporal
//! design the outcome residual can be autocorrelated; when the regressor of
//! interest is persistent too, the iid posterior of the targeted linear
//! combination `c'β` is too narrow. [`SerialDependence::LongRunTempering`]
//! replaces the likelihood `L(θ)` by the power likelihood `L(θ)^{1/κ̂}` (every row
//! weighted `1/κ̂`, i.e. an effective sample of `n/κ̂` rows). The result is a
//! generalized (power) posterior, not the posterior of a correctly specified
//! dependent-data model: the prior keeps its full weight, the posterior scale of
//! every coefficient is widened by `√κ̂` (calibrated for the targeted
//! combination), and heteroskedasticity or a misspecified mean are **not**
//! corrected.
//!
//! With [`DependenceScope::Levels`] one fit targets several combinations (every
//! grid cell of a temporal response at one horizon), and with
//! [`DependenceScope::MediationPaths`] the path coefficients a linear mediation
//! mechanism contributes to; `κ̂` is then the largest of their factors.
//!
//! # Derivation
//!
//! Let the residual follow a stationary Gaussian AR(q) with correlation matrix
//! `R` and let `w = X (X'X)⁻¹ c` be the row weights of `c'β̂`. Two quantities
//! separate the iid posterior of `c'β` from its sampling law:
//!
//! 1. **Variance ratio.** `Var(c'β̂) = σ² w'Rw`, against the iid `σ² w'w`:
//!    the ratio `κ_R = w'Rw / w'w` is exact conditional on the realized design
//!    (no long-run approximation, no kernel bandwidth).
//! 2. **Residual scale.** The tempered posterior estimates `σ²` from the OLS
//!    residual sum of squares as if `n/κ̂` rows were independent, but
//!    `E[RSS] = σ² (n − tr(HR))` with `H = X(X'X)⁻¹X'`: a persistent residual
//!    loses `d = tr(HR)` rows of scale to the projection (`d = p` when iid;
//!    on a 59-row AR(2)(0.3, 0.5) design with intercept and one persistent
//!    regressor `d ≈ 17`). The factor `n / (n − d)` restores the scale.
//!
//! The tempering factor is therefore
//!
//! ```text
//! κ̂ = [w'R̂w / w'w] · n / (n − tr(H R̂)) · exp(τ̂² / 2)
//! ```
//!
//! where `R̂` is the correlation matrix of an AR(q) fitted to the residual by
//! **restricted maximum likelihood** (REML; `q` by BIC on the REML
//! likelihood, `−2ℓ_R + q ln(n − p)`, over orders up to the Schwert rule of the sample). REML maximizes the likelihood of the
//! residual contrasts, so the projection that decorrelates the OLS residuals is
//! accounted for exactly (Cheang & Reinsel 2000); a Yule–Walker or Burg fit to
//! the OLS residuals is biased toward independence by the same `tr(HR)`
//! mechanism, and no small-sample bias correction of that fit recovers what the
//! projection removed. `τ̂` is the delta-method standard deviation of `log κ̂`
//! from the observed REML information (the AR parameters are the only estimated
//! inputs of `κ̂`; `w` and `H` are fixed by the design): integrating the
//! coefficient posterior over a lognormal `κ` with that spread has variance
//! `κ̂ exp(τ̂²/2) · Var_iid`, so the posterior mean of `κ` is applied rather
//! than its plug-in. The AR(q) is parameterized by its partial autocorrelations
//! (bounded at `±0.97`), so every fitted model is stationary.
//!
//! The factor is floored at `1` (the correction never narrows the iid
//! posterior), the scale denominator `n − d` is floored at `p + 2`, and `κ̂` is
//! capped so at least `p + 2` effective rows remain. Two guards keep the
//! parametric model honest:
//!
//! - **Regressor-generated residual structure.** The AR model assumes the
//!   residual autocorrelation is independent of the regressor path. Residual
//!   structure that is a function of the regressors (an omitted seasonal lag of
//!   a seasonal treatment) never reaches the score `w ⊙ ê`, so `κ̂` may exceed
//!   three times the autoregressive-prewhitened Newey–West long-run-variance
//!   ratio of that score (AR(1) with the Kendall bias correction, or a
//!   BIC-selected AR(q) prewhitening; bandwidth `⌊4 (n/100)^{2/9}⌋`; scaled by
//!   the squared Kiefer–Vogelsang fixed-b factor of bandwidth `M + 1`,
//!   [`crate::temporal_block::fixed_b_scale`]) by at most that bound. On the
//!   calibration designs the bound never binds.
//! - **Exact fits.** A residual sum of squares at most `1e-20` of the outcome's
//!   centred sum of squares keeps `κ̂ = 1`: the residuals are rounding error,
//!   whose apparent autocorrelation would otherwise drive `κ̂` to the cap.
//!
//! The model is calibrated for short-memory dependence an AR(4) captures: in
//! calibration (nominal 90%, 400 replicates, `n = 60–400`) AR(1),
//! ARMA(1,1), MA(2) and AR(2)(0.3, 0.5) treatment-and-residual designs cover
//! 0.87–0.92 for Pulse, Sustained and temporal mediation; the previous
//! kernel-and-AR(1) rule left AR(2) at 0.81 (`n = 60`) and 0.87 (`n = 160`).
//! Long memory, or autocorrelation beyond what an AR(4) captures, is
//! under-corrected.
//!
//! # Cost
//!
//! Everything that depends only on the design — the OLS residual, the REML
//! fit at every candidate order, `X'R̂X` and `tr(HR̂)` on the delta-method
//! stencil, the observed information — is computed once per design
//! ([`long_run_tempering_factor`] keeps a small content-keyed cache when the caller
//! permits unbounded reuse), and each
//! REML likelihood evaluation is O(q²p²) from lagged cross-products of the
//! augmented design accumulated once, so the fit costs about the same at any
//! `n`. Each combination then adds O(p²) quadratic forms and, only while it can
//! still drive `κ̂`, the O(n) score HAC bound.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use std::sync::Arc;

use antecedent_stats::{CompiledDesign, DenseLinearAlgebra, FaerBackend, LeastSquaresWorkspace};

use crate::ar_kernel::{
    MAX_AR_ORDER, MAX_AR_RHO, bic_autoregression, dot, kendall_rho, schwert_order,
};
use crate::error::EstimationError;
use crate::util::gram;

/// Stable prefix of the inference-diagnostics note recording the tempering factor.
pub(crate) const DEPENDENCE_NOTE_PREFIX: &str = "serial_dependence.long_run_tempering";

/// Assumption id recorded on posteriors fitted under [`SerialDependence::LongRunTempering`].
pub const DEPENDENCE_ASSUMPTION_ID: &str = "bayes.temporal.long_run_tempering";

/// Largest absolute partial autocorrelation of the fitted AR(q), and largest
/// absolute AR(1) prewhitening coefficient (keeps the recolouring finite).
const MAX_PARTIAL_AUTOCORRELATION: f64 = MAX_AR_RHO;

/// Fewest rows on which a tempering factor is estimated; shorter designs keep `κ = 1`.
const MIN_ROWS: usize = 8;

/// Residual sum of squares, relative to the outcome's centred sum of squares, at or
/// below which the fit is exact and `κ̂` stays at `1`.
const EXACT_FIT_RELATIVE_SS: f64 = 1e-20;

/// Largest factor by which the autoregressive factor may exceed the
/// fixed-b-scaled score HAC ratio. On the calibration designs the bound
/// never binds; on a deterministic period-4 treatment with an omitted lag it
/// stops a residual quadratic form of ≈145 against a score ratio of ≈0.2.
const AR_QUADRATIC_HAC_BOUND: f64 = 3.0;

/// Largest delta-method standard deviation of `log κ̂` that is propagated
/// (`exp(1/2)` is the largest inflation an ill-conditioned information can add).
const MAX_KAPPA_LOG_SD: f64 = 1.0;

/// Finite-difference step (partial-autocorrelation coordinates) of the
/// delta-method gradient and the observed-information Hessian.
const DELTA_STEP: f64 = 1e-3;

/// Largest coordinate move of one optimizer or polish step in the unbounded
/// partial-autocorrelation coordinates `z = artanh(r / 0.97)`.
const MAX_STEP: f64 = 0.2;

/// Quasi-Newton (BFGS) search for each order's REML optimum: at most this many
/// iterations per coordinate, a central-difference gradient of step
/// `GRADIENT_STEP`, and convergence once no gradient coordinate exceeds
/// `GRADIENT_TOL` (the Newton polish then pins the optimum to rounding).
/// Each iteration costs `2q` likelihood evaluations plus its line search, so an
/// order costs `O(q)` evaluations per iteration.
const BFGS_ITERATIONS_PER_DIM: usize = 50;
const GRADIENT_STEP: f64 = 1e-5;
const GRADIENT_TOL: f64 = 1e-4;
/// Armijo backtracking: sufficient-decrease constant and at most this many halvings.
const ARMIJO: f64 = 1e-4;
const LINE_SEARCH_HALVINGS: usize = 40;

/// Newton polish of each order's quasi-Newton optimum: at most this many
/// fixed-Hessian steps, stopping once a step moves no coordinate by more than
/// `NEWTON_POLISH_TOL`; a step is accepted only if it does not lower the
/// likelihood by more than `NEWTON_POLISH_SLACK` of its magnitude (rounding).
const NEWTON_POLISH_STEPS: usize = 4;
const NEWTON_POLISH_TOL: f64 = 1e-11;
const NEWTON_POLISH_SLACK: f64 = 1e-10;

/// Row-dependence model for a Bayesian likelihood.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum SerialDependence {
    /// Rows are exchangeable; the iid likelihood is the stated model.
    #[default]
    Iid,
    /// Rows are time-ordered; temper the likelihood by the variance ratio of the
    /// targeted linear combination under an autoregressive residual.
    LongRunTempering(DependenceScope),
    /// Rows are the intact lag windows of a series with gaps, in time order. `segments[i]` is
    /// the id of the run of consecutive windows row `i` belongs to; the long-run variance is
    /// summed over autocovariances within a segment only, so no pair of rows that straddles a
    /// gap contributes. The factor is the segment-wise Bartlett ratio, a different
    /// construction from the REML autoregression of [`Self::LongRunTempering`].
    SegmentedTempering {
        /// The combination(s) whose long-run variance sets the factor.
        scope: DependenceScope,
        /// Segment id of every design row.
        segments: Arc<[u32]>,
    },
}

/// Which linear combination `c'β` of the design coefficients sets the tempering factor.
#[derive(Clone, Debug, PartialEq)]
pub enum DependenceScope {
    /// `c = e_T`: the treatment coefficient (single-equation g-computation, effect `β_T Δ`).
    Treatment,
    /// `c` = the gradient of a composed contrast with respect to this mechanism's
    /// coefficients (sequential g-computation), in design-column order.
    Direction(Arc<[f64]>),
    /// Several combinations sharing one fit, e.g. the g-computed level `w(a)'β` of every
    /// grid cell of a temporal response at one horizon (`w(a)` = the design-column
    /// averages with the treatment column at `a`). `κ̂` is the largest of their
    /// factors, so every cell's interval carries at least its own correction.
    Levels(Arc<[Arc<[f64]>]>),
    /// The path combinations one linear mediation mechanism contributes to: the
    /// treatment→mediator slope `a`, or the direct `c'`, mediated `b` and total
    /// `c' + â b` gradients of the outcome mechanism (`â` the plug-in path
    /// coefficient). `κ̂` is the largest of their factors, so every published
    /// decomposition quantity carries at least its own correction.
    MediationPaths(Arc<[Arc<[f64]>]>),
}

impl DependenceScope {
    const fn label(&self) -> &'static str {
        match self {
            Self::Treatment => "treatment",
            Self::Direction(_) => "contrast_gradient",
            Self::Levels(_) => "response_levels",
            Self::MediationPaths(_) => "mediation_paths",
        }
    }
}

/// Estimated tempering factor for one design.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TemperingFactor {
    /// Applied factor `κ̂` (rows weighted `1/κ̂`), after the floor and cap.
    pub kappa: f64,
    /// Combined factor before the floor / cap:
    /// `min(ar_ratio · n/(n − df_loss) · exp(kappa_log_sd²/2), 3 · hac_ratio · fixed_b²)`.
    pub raw_ratio: f64,
    /// Variance ratio `w'R̂w / w'w` of the driving combination under the REML AR(q)
    /// residual, conditional on the realized design.
    pub ar_ratio: f64,
    /// Rows of residual scale lost to the projection, `tr(H R̂)` (`p` when iid).
    pub df_loss: f64,
    /// Delta-method standard deviation of `log κ̂` from the observed REML information.
    pub kappa_log_sd: f64,
    /// Autoregressive-prewhitened Bartlett long-run-variance ratio of the driving
    /// score (the larger of the AR(1) and the BIC-selected AR(q) prewhitening); with
    /// `fixed_b` it bounds the autoregressive factor.
    pub hac_ratio: f64,
    /// Kiefer–Vogelsang fixed-b SE factor of the Bartlett bandwidth
    /// ([`crate::temporal_block::fixed_b_scale`]); `hac_ratio` is scaled by its square.
    pub fixed_b: f64,
    /// BIC-selected autoregressive order of the driving score (`0..=4`) in the
    /// bounding HAC ratio.
    pub score_ar_order: usize,
    /// BIC-selected REML order of the residual AR(q) (`0..=4`).
    pub residual_ar_order: usize,
    /// Bartlett bandwidth on the prewhitened score.
    pub bandwidth: usize,
    /// Design rows.
    pub nrows: usize,
    /// Whether the score HAC bound held the autoregressive factor down.
    pub bounded: bool,
    /// Whether the cap bound `κ̂` (the correction is then incomplete).
    pub capped: bool,
    /// Whether the factor could not be estimated (`n` below `max(8, p+2)`);
    /// `κ = 1` then leaves the iid posterior in force.
    pub inestimable: bool,
    /// Label of the scope that chose the combination.
    pub scope: &'static str,
}

impl TemperingFactor {
    /// Effective number of rows `n / κ̂`.
    #[must_use]
    pub fn effective_rows(&self) -> f64 {
        self.nrows as f64 / self.kappa
    }

    /// Machine-readable inference-diagnostics note (see [`DEPENDENCE_NOTE_PREFIX`]).
    #[must_use]
    pub fn note(&self) -> Arc<str> {
        Arc::from(format!(
            "{DEPENDENCE_NOTE_PREFIX} kappa={:.6} raw_ratio={:.6} ar_ratio={:.6} df_loss={:.6} \
             kappa_log_sd={:.6} hac_ratio={:.6} fixed_b={:.6} score_ar_order={} \
             residual_ar_order={} n={} n_eff={:.3} bandwidth={} scope={} bounded={} capped={} \
             inestimable={}",
            self.kappa,
            self.raw_ratio,
            self.ar_ratio,
            self.df_loss,
            self.kappa_log_sd,
            self.hac_ratio,
            self.fixed_b,
            self.score_ar_order,
            self.residual_ar_order,
            self.nrows,
            self.effective_rows(),
            self.bandwidth,
            self.scope,
            self.bounded,
            self.capped,
            self.inestimable
        ))
    }

    /// Human-readable assumption description.
    #[must_use]
    pub fn description(&self) -> Arc<str> {
        Arc::from(format!(
            "generalized (power) posterior with a serial-dependence correction: the Gaussian \
             likelihood on {} time-ordered rows is tempered by 1/kappa with kappa = {:.4}, the \
             variance ratio of the {} combination given the design under a REML-fitted \
             autoregressive residual (BIC order {}; ratio {:.4}), times the residual-scale \
             factor n/(n - tr(HR)) for the {:.2} rows the projection removes, times \
             exp(tau^2/2) for the delta-method spread tau = {:.4} of log kappa; bounded by \
             three times the prewhitened Newey-West long-run-variance ratio of the score \
             (bandwidth {}, BIC score order {}, fixed-b factor {:.4}){}; floored at 1{}; \
             effective rows {:.1}; the prior keeps full weight; calibrated for autoregressive \
             dependence up to order 4, not for long memory; heteroskedasticity and mean \
             misspecification are not corrected",
            self.nrows,
            self.kappa,
            self.scope,
            self.residual_ar_order,
            self.ar_ratio,
            self.df_loss,
            self.kappa_log_sd,
            self.bandwidth,
            self.score_ar_order,
            self.fixed_b,
            if self.bounded { ", which bound it" } else { "" },
            if self.inestimable {
                "; factor inestimable on this short design — iid posterior retained and is \
                 likely too narrow"
            } else if self.capped {
                ", capped; the correction is then incomplete and the posterior is still too narrow"
            } else {
                ""
            },
            self.effective_rows()
        ))
    }
}

fn note_flag(notes: &[Arc<str>], key: &str) -> bool {
    notes.iter().any(|note| {
        note.strip_prefix(DEPENDENCE_NOTE_PREFIX)
            .and_then(|rest| rest.split_whitespace().find_map(|kv| kv.strip_prefix(key)))
            == Some("true")
    })
}

/// Parse the tempering factor recorded on posterior inference notes.
#[must_use]
pub fn tempering_kappa_from_notes(notes: &[Arc<str>]) -> Option<f64> {
    notes.iter().find_map(|note| {
        let rest = note.strip_prefix(DEPENDENCE_NOTE_PREFIX)?;
        let value = rest.split_whitespace().find_map(|kv| kv.strip_prefix("kappa="))?;
        value.parse::<f64>().ok()
    })
}

/// Whether any tempering note recorded that the `n/(p+2)` cap bound `κ̂`.
#[must_use]
pub fn tempering_capped_from_notes(notes: &[Arc<str>]) -> bool {
    note_flag(notes, "capped=")
}

/// Whether any tempering note recorded that the factor could not be estimated.
#[must_use]
pub fn tempering_inestimable_from_notes(notes: &[Arc<str>]) -> bool {
    note_flag(notes, "inestimable=")
}

/// Estimate the tempering factor for `design` over `scope`.
///
/// Rows must be in time order. The residual REML fit (the AR order, its
/// correlation operator, the projected trace `tr(HR̂)` and the observed
/// information) depends only on the design, so it is computed once per design
/// and shared by every combination of `scope`; repeated calls on the same rows
/// (every horizon of a temporal response is its own design, but the class atoms
/// of one adjustment set, a Study's estimate and its checks, or a re-run on the
/// same series are not) reuse it through a small content-keyed cache
/// (`residual_fit`) when `reuse` permits process retention. Disabled or bounded
/// caller caches compute the same fit without consulting or populating the memo.
/// The fit is a pure function of the design, so a cache hit
/// and a recomputation are indistinguishable.
///
/// # Errors
///
/// Rank-deficient design (the OLS residuals are undefined), a missing treatment
/// column for [`DependenceScope::Treatment`], or a direction of the wrong length.
#[allow(
    clippy::too_many_lines,
    reason = "build the candidate directions, factor each under the fitted residual model, then pick the driving combination; the stages share the fit and design"
)]
pub(crate) fn long_run_tempering_factor(
    design: &CompiledDesign,
    scope: &DependenceScope,
    reuse: ResidualFitReuse,
) -> Result<TemperingFactor, EstimationError> {
    let n = design.nrows;
    let p = design.ncols;
    let bandwidth = newey_west_bandwidth(n);
    let floor = TemperingFactor {
        kappa: 1.0,
        raw_ratio: 1.0,
        ar_ratio: 1.0,
        df_loss: p as f64,
        kappa_log_sd: 0.0,
        hac_ratio: 1.0,
        fixed_b: 1.0,
        score_ar_order: 0,
        residual_ar_order: 0,
        bandwidth,
        nrows: n,
        bounded: false,
        capped: false,
        inestimable: false,
        scope: scope.label(),
    };
    let directions = scope_directions(design, scope)?;
    // A zero or non-finite combination carries no score; it neither tempers nor refuses.
    let directions: Vec<Vec<f64>> = directions
        .into_iter()
        .filter(|c| c.iter().all(|v| v.is_finite()) && c.iter().any(|v| *v != 0.0))
        .collect();
    if n < MIN_ROWS.max(p + 2) {
        return Ok(TemperingFactor { inestimable: true, ..floor });
    }
    if directions.is_empty() {
        return Ok(floor);
    }
    let fit = residual_fit(design, reuse)?;
    // An exact fit leaves only rounding error, whose autocorrelation is an artefact of the
    // arithmetic: there is no residual dependence to correct.
    if fit.exact {
        return Ok(floor);
    }
    let x = &design.matrix[..n * p];
    let q = fit.model.phi.len();
    // Every combination's autoregressive factor: v = (X'X)⁻¹ c gives the row weights
    // w = X v, and w'Rw / w'w = v'(X'RX)v / v'(X'X)v from the design-level quadratic forms.
    let mut factors: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(directions.len());
    let mut weights: Vec<Vec<f64>> = Vec::with_capacity(directions.len());
    for (i, c) in directions.iter().enumerate() {
        let v = crate::util::solve_spd(&fit.xtx, c, p)
            .ok_or_else(|| EstimationError::stats_msg("long-run tempering: singular X'X"))?;
        let norm = quadratic_form(&fit.xtx, &v, p);
        let ratios: Vec<f64> = fit
            .quadratic
            .iter()
            .map(|m| match m {
                Some(m) if norm > 0.0 => quadratic_form(m, &v, p) / norm,
                _ => 1.0,
            })
            .collect();
        let log_kappa = |k: usize| (ratios[k] * fit.scale_factor(k)).ln();
        let tau = match &fit.info_chol {
            Some(l) if q > 0 => {
                let g: Vec<f64> = (0..q)
                    .map(|i| (log_kappa(1 + 2 * i) - log_kappa(2 + 2 * i)) / (2.0 * DELTA_STEP))
                    .collect();
                let u = cholesky_solve(l, &g, q);
                let var: f64 = g.iter().zip(&u).map(|(a, b)| a * b).sum();
                if var.is_finite() && var > 0.0 { var.sqrt().min(MAX_KAPPA_LOG_SD) } else { 0.0 }
            }
            _ => 0.0,
        };
        let ar = ratios[0];
        let unbounded = fit.scale_factor(0) * ar * (0.5 * tau * tau).exp();
        factors.push((i, unbounded, ar, tau));
        weights.push(v);
    }
    // The combination with the largest factor drives κ̂; its components are reported.
    // The score HAC bound is only needed for a combination whose unbounded factor can
    // still beat the best combined factor, so it is taken in descending order and a
    // combination that cannot win skips the bound (ties keep the first in scope order).
    factors.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut best: Option<(usize, TemperingFactor)> = None;
    for &(i, unbounded, ar, tau) in &factors {
        if !unbounded.is_finite() {
            continue;
        }
        if let Some((best_i, b)) = &best {
            match unbounded.total_cmp(&b.raw_ratio) {
                std::cmp::Ordering::Less => break,
                std::cmp::Ordering::Equal if i > *best_i => break,
                _ => {}
            }
        }
        let v = &weights[i];
        let w: Vec<f64> =
            (0..n).map(|t| (0..p).map(|k| x[k * n + t] * v[k]).sum::<f64>()).collect();
        let influence: Vec<f64> = w.iter().zip(&fit.residuals).map(|(w, e)| w * e).collect();
        let score_ar = bic_autoregression(&influence);
        let mut hac = long_run_variance_ratio(&influence, bandwidth);
        if score_ar.phi.len() >= 2 {
            hac = hac.max(ar_prewhitened_variance_ratio(&influence, &score_ar.phi, bandwidth));
        }
        let bound = AR_QUADRATIC_HAC_BOUND * hac * fit.fixed_b * fit.fixed_b;
        if !bound.is_finite() {
            continue;
        }
        let combined = unbounded.min(bound);
        let wins = match &best {
            None => true,
            Some((best_i, b)) => match combined.total_cmp(&b.raw_ratio) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => i < *best_i,
                std::cmp::Ordering::Less => false,
            },
        };
        if wins {
            best = Some((
                i,
                TemperingFactor {
                    raw_ratio: combined,
                    ar_ratio: ar,
                    df_loss: fit.df_loss[0],
                    kappa_log_sd: tau,
                    hac_ratio: hac,
                    fixed_b: fit.fixed_b,
                    score_ar_order: score_ar.phi.len(),
                    residual_ar_order: q,
                    bounded: bound < unbounded,
                    ..floor
                },
            ));
        }
    }
    let best = best.map(|(_, factor)| factor);
    let Some(factor) = best else {
        return Ok(floor);
    };
    let cap = (n as f64 / (p + 2) as f64).max(1.0);
    Ok(TemperingFactor {
        kappa: factor.raw_ratio.clamp(1.0, cap),
        capped: factor.raw_ratio > cap,
        ..factor
    })
}

mod segmented;

#[cfg(test)]
use segmented::segmented_long_run_variance;
pub(crate) use segmented::segmented_tempering_factor;
pub use segmented::window_segments;

/// The linear combinations `c` of the coefficients a scope targets.
fn scope_directions(
    design: &CompiledDesign,
    scope: &DependenceScope,
) -> Result<Vec<Vec<f64>>, EstimationError> {
    let p = design.ncols;
    let check_width = |direction: &[f64]| {
        if direction.len() == p {
            Ok(direction.to_vec())
        } else {
            Err(EstimationError::stats_msg(format!(
                "long-run tempering direction has {} entries for {p} design columns",
                direction.len()
            )))
        }
    };
    Ok(match scope {
        DependenceScope::Treatment => {
            let t = design.treatment_column().ok_or_else(|| {
                EstimationError::stats_msg("long-run tempering needs a treatment column")
            })?;
            let mut c = vec![0.0; p];
            c[t] = 1.0;
            vec![c]
        }
        DependenceScope::Direction(direction) => vec![check_width(direction)?],
        DependenceScope::Levels(directions) | DependenceScope::MediationPaths(directions) => {
            directions.iter().map(|direction| check_width(direction)).collect::<Result<_, _>>()?
        }
    })
}

/// `v'Mv` for a row-major `p × p` matrix `M`.
fn quadratic_form(m: &[f64], v: &[f64], p: usize) -> f64 {
    (0..p).map(|a| v[a] * (0..p).map(|b| m[a * p + b] * v[b]).sum::<f64>()).sum()
}

/// Design-level part of the tempering factor: the OLS residual, the Gram
/// matrix, the REML AR(q) residual model and everything of `κ̂` that does not
/// depend on the targeted combination.
#[derive(Debug)]
struct ResidualFit {
    n: usize,
    p: usize,
    /// OLS residuals `y − Xβ̂`.
    residuals: Vec<f64>,
    /// `X'X`, row-major.
    xtx: Vec<f64>,
    /// Residual sum of squares at most `EXACT_FIT_RELATIVE_SS` of the centred outcome.
    exact: bool,
    /// REML AR(q) residual model at the BIC order.
    model: ArErrorModel,
    /// `X'RX` (row-major `p × p`) under the correlation `R` of the fitted model
    /// (index `0`) and of the models at `z ± DELTA_STEP e_i` (indices `1 + 2i`
    /// and `2 + 2i`, the delta-method stencil; absent for `q = 0`). `None` when
    /// the model is not positive definite or the projected trace is not
    /// solvable: the identity is used, so every ratio is `1`.
    quadratic: Vec<Option<Vec<f64>>>,
    /// `tr(H R)` at each stencil point (`p` for the identity).
    df_loss: Vec<f64>,
    /// Cholesky factor of the observed REML information in the `z` coordinates;
    /// `None` for `q = 0` or when the finite-difference Hessian is not positive
    /// definite (the spread is then zero).
    info_chol: Option<Vec<f64>>,
    /// Kiefer–Vogelsang fixed-b factor of the bounding score HAC.
    fixed_b: f64,
}

impl ResidualFit {
    /// Residual-scale factor `n / (n − tr(HR))` at operator `k`, denominator floored at `p + 2`.
    fn scale_factor(&self, k: usize) -> f64 {
        self.n as f64 / (self.n as f64 - self.df_loss[k]).max((self.p + 2) as f64)
    }

    /// Fit the design (at least `max(8, p + 2)` rows).
    fn new(design: &CompiledDesign) -> Result<Self, EstimationError> {
        let n = design.nrows;
        let p = design.ncols;
        let x = &design.matrix[..n * p];
        let y = &design.outcome[..n];
        let residuals =
            FaerBackend.least_squares(x, n, p, y, &mut LeastSquaresWorkspace::default())?.residuals;
        let outcome_mean = y.iter().sum::<f64>() / n as f64;
        let centred_ss: f64 = y.iter().map(|v| (v - outcome_mean).powi(2)).sum();
        let residual_ss: f64 = residuals.iter().map(|e| e * e).sum();
        let xtx = gram(x, n, p);
        let bandwidth = newey_west_bandwidth(n);
        let fixed_b = crate::temporal_block::fixed_b_scale(bandwidth + 1, n);
        let mut fit = Self {
            n,
            p,
            residuals,
            xtx,
            exact: residual_ss <= EXACT_FIT_RELATIVE_SS * centred_ss,
            model: ArErrorModel::default(),
            quadratic: Vec::new(),
            df_loss: Vec::new(),
            info_chol: None,
            fixed_b,
        };
        if fit.exact {
            return Ok(fit);
        }
        let kernel = RemlKernel::new(x, &fit.residuals, n, p)?;
        fit.model = reml_autoregression(&kernel);
        let q = fit.model.z.len();
        // Quadratic forms at z and on the delta-method stencil, each with its projected trace.
        let mut stencil: Vec<Vec<f64>> = vec![fit.model.z.clone()];
        for i in 0..q {
            for s in [DELTA_STEP, -DELTA_STEP] {
                let mut z = fit.model.z.clone();
                z[i] += s;
                stencil.push(z);
            }
        }
        for z in &stencil {
            let (m, loss) = fit.projected_trace(x, &z_to_phi(z));
            fit.quadratic.push(m);
            fit.df_loss.push(loss);
        }
        fit.info_chol = (q > 0).then(|| observed_information(&fit.model.z, &kernel)).flatten();
        Ok(fit)
    }

    /// `X'RX` under the correlation `R` of the AR model `phi`, and
    /// `tr(HR) = Σ_j [(X'X)⁻¹ X'R x_j]_j`; `(None, p)` when the model is not
    /// positive definite or the trace is not solvable.
    fn projected_trace(&self, x: &[f64], phi: &[f64]) -> (Option<Vec<f64>>, f64) {
        let (n, p) = (self.n, self.p);
        let Some(op) = Whitener::new(phi) else {
            return (None, p as f64);
        };
        let mut xrx = vec![0.0; p * p];
        let mut df_loss = 0.0;
        for j in 0..p {
            let rx = op.correlate(&x[j * n..(j + 1) * n]);
            let col: Vec<f64> = (0..p)
                .map(|a| x[a * n..(a + 1) * n].iter().zip(&rx).map(|(u, v)| u * v).sum())
                .collect();
            match crate::util::solve_spd(&self.xtx, &col, p) {
                Some(v) => df_loss += v[j],
                None => return (None, p as f64),
            }
            for a in 0..p {
                xrx[a * p + j] = col[a];
            }
        }
        (Some(xrx), df_loss)
    }
}

/// Whether an execution may share a residual fit beyond its own lifetime.
/// The process memo cannot honor a caller-owned byte lease or a bounded cache policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResidualFitReuse {
    /// Compute only for this execution; retain no source or fit in the process memo.
    Uncached,
    /// Reuse the bounded process memo under an unbounded caller policy.
    ProcessMemo,
}

impl ResidualFitReuse {
    pub(crate) fn for_context(ctx: &antecedent_core::ExecutionContext) -> Self {
        if ctx.cache_policy.enabled
            && ctx.cache_policy.max_bytes.is_none()
            && ctx.admission.byte_budget() == u64::MAX
        {
            Self::ProcessMemo
        } else {
            Self::Uncached
        }
    }
}

// Per-thread observations avoid resetting shared state or racing other numerical tests.
#[cfg(test)]
thread_local! {
    static FIT_CACHE_ACCESSES: std::cell::Cell<(usize, usize)> = const {
        std::cell::Cell::new((0, 0))
    };
}

/// Cached design-level fits, most recently used first. The cache is process-wide and only
/// reuses work; refusing to retain a fit never changes a result, so these are retention
/// policy, not admission limits.
///
/// At most this many designs are kept: a hit is found by a linear scan that compares hashes
/// before rows, so the count bounds that scan, and 16 covers the handful of designs one batch
/// refits.
const FIT_CACHE_CAPACITY: usize = 16;

/// Retained `f64` values across the cached designs when the active execution context sets no
/// memory limit (16 MiB). The cache keeps each design's rows alive to verify a hit by content,
/// so large designs evict older entries; an oversized fit is used without retention. With a
/// context memory limit the ceiling is that many bytes of `f64` values.
const DEFAULT_FIT_CACHE_ELEMENTS: usize = 1 << 21;

/// Retained-element ceiling of the fit cache: the active context's memory limit expressed in
/// `f64` values, else the default.
fn fit_cache_max_elements() -> usize {
    antecedent_core::numerical_admission::memory_limit_bytes()
        .map_or(DEFAULT_FIT_CACHE_ELEMENTS, |bytes| {
            usize::try_from(bytes / 8).unwrap_or(usize::MAX)
        })
}

struct CachedFit {
    n: usize,
    p: usize,
    hash: u64,
    matrix: Arc<[f64]>,
    outcome: Arc<[f64]>,
    fit: Arc<ResidualFit>,
}

impl CachedFit {
    fn retained_elements(&self) -> usize {
        let fit = &self.fit;
        [
            self.matrix.len(),
            self.outcome.len(),
            fit.residuals.capacity(),
            fit.xtx.capacity(),
            fit.model.phi.capacity(),
            fit.model.z.capacity(),
            fit.df_loss.capacity(),
            fit.info_chol.as_ref().map_or(0, Vec::capacity),
        ]
        .into_iter()
        .chain(fit.quadratic.iter().flatten().map(Vec::capacity))
        .fold(0, usize::saturating_add)
    }
}

static FIT_CACHE: std::sync::Mutex<Vec<CachedFit>> = std::sync::Mutex::new(Vec::new());

/// In-memory content key of the fitted rows (verified by full comparison on a hit).
fn design_hash(x: &[f64], y: &[f64]) -> u64 {
    let mut hash = antecedent_core::Fnv1a64::new();
    for v in x.iter().chain(y) {
        hash.fold(v.to_bits());
    }
    hash.finish()
}

/// The design-level fit of `design`, from the cache when the same rows were fitted
/// before (a process-wide cache of [`FIT_CACHE_CAPACITY`] designs, keyed on the
/// row contents so the result is a pure function of the design).
fn residual_fit(
    design: &CompiledDesign,
    reuse: ResidualFitReuse,
) -> Result<Arc<ResidualFit>, EstimationError> {
    if reuse == ResidualFitReuse::Uncached {
        return ResidualFit::new(design).map(Arc::new);
    }
    #[cfg(test)]
    FIT_CACHE_ACCESSES.with(|counts| {
        let (lookups, insertions) = counts.get();
        counts.set((lookups + 1, insertions));
    });
    let n = design.nrows;
    let p = design.ncols;
    let x = &design.matrix[..n * p];
    let y = &design.outcome[..n];
    let hash = design_hash(x, y);
    let mut cache = FIT_CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(i) = cache.iter().position(|c| {
        c.n == n && c.p == p && c.hash == hash && &c.matrix[..n * p] == x && &c.outcome[..n] == y
    }) {
        let hit = cache.remove(i);
        let fit = Arc::clone(&hit.fit);
        cache.insert(0, hit);
        return Ok(fit);
    }
    drop(cache);
    let fit = Arc::new(ResidualFit::new(design)?);
    let entry = CachedFit {
        n,
        p,
        hash,
        matrix: Arc::clone(&design.matrix),
        outcome: Arc::clone(&design.outcome),
        fit: Arc::clone(&fit),
    };
    let max_elements = fit_cache_max_elements();
    if entry.retained_elements() > max_elements {
        return Ok(fit);
    }
    let mut cache = FIT_CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.insert(0, entry);
    #[cfg(test)]
    FIT_CACHE_ACCESSES.with(|counts| {
        let (lookups, insertions) = counts.get();
        counts.set((lookups, insertions + 1));
    });
    cache.truncate(FIT_CACHE_CAPACITY);
    let mut total = cache.iter().map(CachedFit::retained_elements).fold(0, usize::saturating_add);
    while total > max_elements {
        let Some(evicted) = cache.pop() else { break };
        total = total.saturating_sub(evicted.retained_elements());
    }
    Ok(fit)
}

/// REML AR(q) fit of the residual process.
#[derive(Clone, Debug, Default)]
struct ArErrorModel {
    /// Coefficients `φ₁ … φ_q` (empty for `q = 0`).
    phi: Vec<f64>,
    /// Unbounded partial-autocorrelation coordinates `z` (`r = 0.97 tanh z`).
    z: Vec<f64>,
}

/// Partial autocorrelations `r` (`|r_k| < 1`) to AR coefficients (Levinson step-up).
fn pacf_to_phi(r: &[f64]) -> Vec<f64> {
    let mut phi = vec![0.0; r.len()];
    pacf_to_phi_into(r, &mut phi);
    phi
}

/// Levinson step-up into `phi`, which holds at least `r.len()` entries.
fn pacf_to_phi_into(r: &[f64], phi: &mut [f64]) {
    debug_assert!(phi.len() >= r.len());
    let mut next = vec![0.0; r.len()];
    for (m, &k) in r.iter().enumerate() {
        for j in 0..m {
            next[j] = phi[j] - k * phi[m - 1 - j];
        }
        next[m] = k;
        phi[..=m].copy_from_slice(&next[..=m]);
    }
}

/// AR coefficients to partial autocorrelations (Levinson step-down); `None`
/// unless every `|r_k| < 1`, the coefficients of a stationary process.
fn phi_to_pacf(phi: &[f64]) -> Option<Vec<f64>> {
    let q = phi.len();
    let mut r = vec![0.0; q];
    let mut cur = phi.to_vec();
    for k in (0..q).rev() {
        let rk = cur[k];
        if !(rk.is_finite() && rk.abs() < 1.0) {
            return None;
        }
        r[k] = rk;
        let denom = 1.0 - rk * rk;
        let prev: Vec<f64> = (0..k).map(|j| (cur[j] + rk * cur[k - 1 - j]) / denom).collect();
        cur[..k].copy_from_slice(&prev);
    }
    Some(r)
}

fn z_to_phi(z: &[f64]) -> Vec<f64> {
    let r: Vec<f64> = z.iter().map(|v| MAX_PARTIAL_AUTOCORRELATION * v.tanh()).collect();
    pacf_to_phi(&r)
}

/// Whitening transform `L` of a stationary AR(q) with unit innovations
/// (`Γ⁻¹ = L'L`): rows `t < q` are the inverse Cholesky factor of the
/// stationary `q × q` autocovariance, rows `t ≥ q` the AR filter.
///
/// The leading rows come from the Durbin–Levinson recursion on the partial
/// autocorrelations: row `t < q` is the order-`t` one-step prediction error
/// `(y_t − Σ_{j=1}^{t} φ^{(t)}_j y_{t−j}) / √P_t`, with prediction variance
/// `P_t = γ₀ Π_{j≤t} (1 − r_j²)`. That is the Cholesky factorization
/// `Γ_q = C C'` written as `C⁻¹ = D^{−1/2} M` (`M` unit lower triangular), so
/// building a model costs `O(q²)`, not the `O(q³)` of solving the Yule–Walker
/// system and factoring `Γ_q`.
#[derive(Debug)]
struct Whitener {
    q: usize,
    /// AR coefficients `φ₁ … φ_q`.
    phi: Vec<f64>,
    /// Prediction coefficients of the leading rows, packed: row `t < q` holds
    /// `φ^{(t)}_1 … φ^{(t)}_t` starting at `t (t − 1) / 2`.
    predict: Vec<f64>,
    /// `√P_t` for the leading rows `t < q`.
    scale: Vec<f64>,
    /// `log|Γ_q| = Σ_{t<q} log P_t`.
    log_det: f64,
    /// Marginal variance `γ₀` of the process with unit innovations.
    gamma0: f64,
}

impl Whitener {
    /// `None` when the coefficients are not those of a stationary process.
    fn new(phi: &[f64]) -> Option<Self> {
        Self::from_pacf(&phi_to_pacf(phi)?)
    }

    /// The whitener of the model at partial-autocorrelation coordinates `z`.
    fn from_z(z: &[f64]) -> Option<Self> {
        let r: Vec<f64> = z.iter().map(|v| MAX_PARTIAL_AUTOCORRELATION * v.tanh()).collect();
        Self::from_pacf(&r)
    }

    /// Durbin–Levinson from partial autocorrelations `r` (`|r_k| < 1`), `O(q²)`.
    fn from_pacf(r: &[f64]) -> Option<Self> {
        let q = r.len();
        let gamma0 = 1.0 / r.iter().map(|v| 1.0 - v * v).product::<f64>();
        if !gamma0.is_finite() || gamma0 <= 0.0 {
            return None;
        }
        let mut predict = Vec::with_capacity(q * q.saturating_sub(1) / 2);
        let mut scale = Vec::with_capacity(q);
        let mut log_det = 0.0;
        let mut phi = vec![0.0; q];
        let mut next = vec![0.0; q];
        let mut variance = gamma0;
        for (m, &k) in r.iter().enumerate() {
            // Row m predicts from the order-m coefficients, before the step up.
            predict.extend_from_slice(&phi[..m]);
            if !(variance.is_finite() && variance > 0.0) {
                return None;
            }
            scale.push(variance.sqrt());
            log_det += variance.ln();
            for j in 0..m {
                next[j] = phi[j] - k * phi[m - 1 - j];
            }
            next[m] = k;
            phi[..=m].copy_from_slice(&next[..=m]);
            variance *= 1.0 - k * k;
        }
        Some(Self { q, phi, predict, scale, log_det, gamma0 })
    }

    /// Prediction coefficients `φ^{(t)}_1 … φ^{(t)}_t` of leading row `t < q`.
    fn predictor(&self, t: usize) -> &[f64] {
        let start = t * t.saturating_sub(1) / 2;
        &self.predict[start..start + t]
    }

    fn order(&self) -> usize {
        self.q
    }

    fn coefficients(&self) -> &[f64] {
        &self.phi
    }

    /// `u = L v`.
    #[cfg(test)]
    fn apply(&self, v: &[f64]) -> Vec<f64> {
        let q = self.order();
        let n = v.len();
        let mut u = vec![0.0; n];
        // Leading rows: the order-t prediction errors over √P_t.
        for t in 0..q.min(n) {
            let s: f64 = self.predictor(t).iter().enumerate().map(|(j, f)| f * v[t - 1 - j]).sum();
            u[t] = (v[t] - s) / self.scale[t];
        }
        for t in q..n {
            u[t] = v[t]
                - self
                    .coefficients()
                    .iter()
                    .enumerate()
                    .map(|(j, f)| f * v[t - 1 - j])
                    .sum::<f64>();
        }
        u
    }

    /// `v = L⁻¹ u`.
    #[cfg(test)]
    fn solve(&self, u: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; u.len()];
        self.solve_into(u, &mut v);
        v
    }

    /// `v = L⁻¹ u`, written into `v`.
    fn solve_into(&self, u: &[f64], v: &mut [f64]) {
        let q = self.order();
        let n = u.len();
        // Leading rows: v_t = √P_t u_t + Σ_j φ^{(t)}_j v_{t−1−j}.
        for t in 0..q.min(n) {
            let s: f64 = self.predictor(t).iter().enumerate().map(|(j, f)| f * v[t - 1 - j]).sum();
            v[t] = self.scale[t] * u[t] + s;
        }
        // v_t = u_t + Σ_j φ_j v_{t−1−j} for t ≥ q.
        match q {
            0 => v[..n].copy_from_slice(u),
            1 => recolour::<1>(&self.phi, u, v),
            2 => recolour::<2>(&self.phi, u, v),
            3 => recolour::<3>(&self.phi, u, v),
            4 => recolour::<4>(&self.phi, u, v),
            _ => recolour_any(&self.phi, u, v),
        }
    }

    /// `z = L'⁻¹ x`, written into `z`.
    fn solve_transpose_into(&self, x: &[f64], z: &mut [f64]) {
        let q = self.order();
        let n = x.len();
        // z_t = x_t + Σ_j φ_j z_{t+1+j} over the filter rows t + 1 + j ∈ [q, n).
        match q {
            0 => z[..n].copy_from_slice(x),
            1 => recolour_transpose::<1>(&self.phi, x, z),
            2 => recolour_transpose::<2>(&self.phi, x, z),
            3 => recolour_transpose::<3>(&self.phi, x, z),
            4 => recolour_transpose::<4>(&self.phi, x, z),
            _ => recolour_transpose_any(&self.phi, x, z),
        }
        let top = q.min(n);
        let mut rhs = vec![0.0; top];
        for (t, r) in rhs.iter_mut().enumerate() {
            let mut s = x[t];
            for (j, f) in self.coefficients().iter().enumerate() {
                let row = t + 1 + j;
                if row >= q && row < n {
                    s += f * z[row];
                }
            }
            *r = s;
        }
        // z_top = C' rhs: back substitution M' w = rhs, then z = D^{1/2} w.
        for i in (0..top).rev() {
            let mut w = rhs[i];
            for t in i + 1..top {
                w += self.predictor(t)[t - 1 - i] * rhs[t];
            }
            rhs[i] = w;
        }
        for (i, zi) in z.iter_mut().enumerate().take(top) {
            *zi = self.scale[i] * rhs[i];
        }
    }

    /// `R v = Γ v / γ₀` with `R` the correlation matrix of the process.
    fn correlate(&self, v: &[f64]) -> Vec<f64> {
        let mut tmp = vec![0.0; v.len()];
        self.solve_transpose_into(v, &mut tmp);
        let mut out = vec![0.0; v.len()];
        self.solve_into(&tmp, &mut out);
        for o in &mut out {
            *o /= self.gamma0;
        }
        out
    }
}

/// Forward AR(Q) recolouring `v_t = u_t + Σ_{j<Q} φ_j v_{t−1−j}` for `t ≥ Q`
/// (rows `t < Q` of `v` are inputs).
fn recolour<const Q: usize>(phi: &[f64], u: &[f64], v: &mut [f64]) {
    let n = u.len();
    for t in Q..n {
        let mut s = u[t];
        for j in 0..Q {
            s += phi[j] * v[t - 1 - j];
        }
        v[t] = s;
    }
}

/// Backward AR(Q) recolouring `z_t = x_t + Σ_{j<Q, t+1+j<n} φ_j z_{t+1+j}` for
/// `t ≥ Q`, in descending `t`.
fn recolour_transpose<const Q: usize>(phi: &[f64], x: &[f64], z: &mut [f64]) {
    let n = x.len();
    // Tail rows with fewer than Q leads available.
    for t in (Q.max(n.saturating_sub(Q))..n).rev() {
        let mut s = x[t];
        for j in 0..Q.min(n - t - 1) {
            s += phi[j] * z[t + 1 + j];
        }
        z[t] = s;
    }
    for t in (Q..n.saturating_sub(Q)).rev() {
        let mut s = x[t];
        for j in 0..Q {
            s += phi[j] * z[t + 1 + j];
        }
        z[t] = s;
    }
}

/// [`recolour`] for an order known only at run time (orders above the unrolled ones).
fn recolour_any(phi: &[f64], u: &[f64], v: &mut [f64]) {
    let q = phi.len();
    for t in q..u.len() {
        let mut s = u[t];
        for (j, f) in phi.iter().enumerate() {
            s += f * v[t - 1 - j];
        }
        v[t] = s;
    }
}

/// [`recolour_transpose`] for an order known only at run time.
fn recolour_transpose_any(phi: &[f64], x: &[f64], z: &mut [f64]) {
    let (q, n) = (phi.len(), x.len());
    for t in (q..n).rev() {
        let mut s = x[t];
        for (j, f) in phi.iter().enumerate().take(n - t - 1) {
            s += f * z[t + 1 + j];
        }
        z[t] = s;
    }
}

/// Lower Cholesky factor (row-major) of a symmetric positive-definite `m × m` matrix.
fn cholesky(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; m * m];
    cholesky_into(a, &mut l, m).then_some(l)
}

/// [`cholesky`] into a caller-provided factor (`false` when not positive definite,
/// including a pivot lost to cancellation); the shared kernel factorization.
fn cholesky_into(a: &[f64], l: &mut [f64], m: usize) -> bool {
    antecedent_kernels::cholesky_spd_into(a, m, l).is_ok()
}

/// Solve `L L' x = b` from a Cholesky factor (the shared kernel substitutions).
fn cholesky_solve(l: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut y = vec![0.0; m];
    let mut x = vec![0.0; m];
    antecedent_kernels::chol_solve_into(l, m, b, &mut y, &mut x);
    x
}

/// Lagged cross-products of the augmented design `A = [X | e]` (`e` the OLS
/// residual), from which the whitened Gram `Ã'Ã = A'L'LA` of any AR(q ≤ Q)
/// whitener follows without touching the rows again.
///
/// For rows `t ≥ q` the whitener is the filter `ã_t = Σ_{j=0}^{q} ψ_j a_{t−j}`
/// with `ψ = (1, −φ₁, …, −φ_q)`, so their Gram is `Σ_{j,k} ψ_j ψ_k S_jk` with
/// `S_jk = Σ_{t ≥ Q} a_{t−j} a_{t−k}'`. Each `S_jk` is the full-range lag
/// `k − j` product `T_d = Σ_{s ≥ d} a_s a_{s−d}'` minus at most `Q` boundary
/// rows at either end, so only `Q + 1` blocks are accumulated over the rows;
/// the rows `q ≤ t < Q` and the `q` Cholesky-whitened leading rows are added
/// per evaluation from the stored leading rows. The residual `e` stands in for
/// `y`: the GLS residual sum of squares of `e` on `X̃` equals that of `y`
/// (`Xβ̂` lies in the column space), and `ẽ'ẽ − β̃'X̃'ẽ` does not cancel the
/// way `ỹ'ỹ − β̃'X̃'ỹ` does on a well-fitting design.
struct RemlKernel {
    n: usize,
    p: usize,
    /// Augmented width `p + 1`.
    m: usize,
    /// Largest order served (`min(` [`schwert_order`] `(n), n − p − 2)`).
    max_order: usize,
    /// Rows `t < max_order` of `A`, row-major `max_order × m`.
    top: Vec<f64>,
    /// `S_jk` for `0 ≤ j ≤ k ≤ max_order`, each an `m × m` row-major block at
    /// `block(j, k)`.
    lagged: Vec<f64>,
    /// Prefix lag products of the leading rows, `R_d(S)[a][b] = Σ_{s<S} a_s[a] a_{s+d}[b]`
    /// for `0 ≤ d, S ≤ max_order` (each an `m × m` block at `(d (max_order + 1) + S) m²`):
    /// the filter rows `q ≤ t < max_order` of any order `q` are differences of two of them,
    /// so an evaluation does not grow with `max_order`.
    prefix: Vec<f64>,
    /// Per-evaluation scratch: the whitened Gram (`m × m`), its `p × p`
    /// leading block, the factor, `X̃'ẽ`, `β̃` and the
    /// forward-substitution scratch.
    scratch: std::cell::RefCell<Vec<f64>>,
    _admission: Option<antecedent_core::execution::AdmissionLease>,
}

fn reml_kernel_bytes(n: usize, p: usize) -> Option<usize> {
    use std::mem::size_of;
    let m = p.checked_add(1)?;
    let q = schwert_order(n).min(n.checked_sub(p)?.saturating_sub(2));
    let m2 = m.checked_mul(m)?;
    let blocks = q.checked_add(1)?.checked_mul(q.checked_add(2)?)?.checked_div(2)?;
    let cells = q
        .checked_mul(m)?
        .checked_add(q.checked_add(1)?.checked_mul(m2)?)?
        .checked_add(blocks.checked_mul(m2)?)?
        .checked_add(q.checked_add(1)?.checked_mul(q.checked_add(1)?)?.checked_mul(m2)?)?
        .checked_add(m2)?
        .checked_add(p.checked_mul(p)?.checked_mul(2)?)?
        .checked_add(p.checked_mul(3)?)?;
    cells
        .checked_mul(size_of::<f64>())?
        .checked_add(q.checked_mul(2)?.checked_mul(size_of::<usize>())?)
}

fn reml_poll() -> Result<(), EstimationError> {
    if antecedent_core::numerical_admission::is_cancelled() {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("cancelled_no_claim"),
            "REML kernel construction was cancelled",
        ));
    }
    Ok(())
}

impl RemlKernel {
    fn new(x: &[f64], residuals: &[f64], n: usize, p: usize) -> Result<Self, EstimationError> {
        let bytes = reml_kernel_bytes(n, p).ok_or(EstimationError::Admission(
            antecedent_core::execution::AdmissionError::Overflow,
        ))?;
        reml_poll()?;
        let admission = crate::util::admit_bound_array::<u8>(bytes, 1)?;
        let m = p + 1;
        let big_q = schwert_order(n).min((n - p).saturating_sub(2));
        let column = |c: usize| if c < p { &x[c * n..(c + 1) * n] } else { residuals };
        let mut top = vec![0.0; big_q * m];
        for t in 0..big_q {
            for c in 0..m {
                top[t * m + c] = column(c)[t];
            }
        }
        // Full-range lag products T_d[a][b] = Σ_{s ≥ d} a_s[a] a_{s−d}[b].
        let mut lag_products = vec![0.0; (big_q + 1) * m * m];
        for d in 0..=big_q {
            reml_poll()?;
            for a in 0..m {
                let ca = &column(a)[d..n];
                for b in 0..m {
                    let cb = &column(b)[..n - d];
                    lag_products[(d * m + a) * m + b] =
                        ca.iter().zip(cb).map(|(u, v)| u * v).sum::<f64>();
                }
            }
        }
        // S_jk = Σ_{t ≥ Q} a_{t−j} a_{t−k}' = T_{k−j} − Σ_{s < Q − j} − Σ_{s ≥ n − j}
        // (both boundary sums over s with s − d ≥ 0, i.e. s ≥ d).
        let blocks = (big_q + 1) * (big_q + 2) / 2;
        let mut lagged = vec![0.0; blocks * m * m];
        for j in 0..=big_q {
            for k in j..=big_q {
                reml_poll()?;
                let d = k - j;
                let base = Self::block(j, k, big_q) * m * m;
                lagged[base..base + m * m]
                    .copy_from_slice(&lag_products[d * m * m..(d + 1) * m * m]);
                let boundary: Vec<usize> = (d..big_q - j).chain(n - j..n).collect();
                for s in boundary {
                    for a in 0..m {
                        let u = column(a)[s];
                        for b in 0..m {
                            lagged[base + a * m + b] -= u * column(b)[s - d];
                        }
                    }
                }
            }
        }
        let stride = big_q + 1;
        let mut prefix = vec![0.0; stride * stride * m * m];
        for d in 0..=big_q {
            reml_poll()?;
            for s in 0..big_q {
                let (from, to) = ((d * stride + s) * m * m, (d * stride + s + 1) * m * m);
                prefix.copy_within(from..to, to);
                if s + d < big_q {
                    for a in 0..m {
                        let u = top[s * m + a];
                        for b in 0..m {
                            prefix[to + a * m + b] += u * top[(s + d) * m + b];
                        }
                    }
                }
            }
        }
        let scratch = std::cell::RefCell::new(vec![0.0; m * m + 2 * p * p + 3 * p]);
        Ok(Self { n, p, m, max_order: big_q, top, lagged, prefix, scratch, _admission: admission })
    }

    /// Index of block `(j, k)`, `j ≤ k ≤ q`, in the packed upper triangle.
    const fn block(j: usize, k: usize, q: usize) -> usize {
        j * (q + 1) - j * (j + 1) / 2 + k
    }

    /// Whitened Gram `Ã'Ã` (row-major `m × m`) of the AR model `w`, into `g`.
    fn whitened_gram(&self, w: &Whitener, g: &mut [f64]) {
        let (m, q, big_q) = (self.m, w.order(), self.max_order);
        let mut psi = vec![0.0; q + 1];
        psi[0] = 1.0;
        for (j, f) in w.coefficients().iter().enumerate() {
            psi[j + 1] = -f;
        }
        g.fill(0.0);
        for j in 0..=q {
            for k in j..=q {
                let c = psi[j] * psi[k];
                let base = Self::block(j, k, big_q) * m * m;
                let block = &self.lagged[base..base + m * m];
                for a in 0..m {
                    for b in 0..m {
                        g[a * m + b] += c * block[a * m + b];
                        if j != k {
                            g[a * m + b] += c * block[b * m + a];
                        }
                    }
                }
            }
        }
        // Filter rows q ≤ t < Q: Σ_t (Σ_j ψ_j a_{t−j})(Σ_k ψ_k a_{t−k})', each lag pair a
        // difference of two prefix lag products (O(q² m²), whatever Q is).
        let stride = big_q + 1;
        for j in 0..=q {
            for k in 0..=q {
                let c = psi[j] * psi[k];
                // With s = t − max(j, k) and d = |k − j|, the pair sums s over [q − max, Q − max).
                let (d, hi, transpose) = if k >= j { (k - j, k, true) } else { (j - k, j, false) };
                let upper = (d * stride + big_q - hi) * m * m;
                let lower = (d * stride + q - hi) * m * m;
                for a in 0..m {
                    for b in 0..m {
                        let at = if transpose { b * m + a } else { a * m + b };
                        g[a * m + b] += c * (self.prefix[upper + at] - self.prefix[lower + at]);
                    }
                }
            }
        }
        // Leading rows t < q: U = C⁻¹ A_top (order-t prediction errors over √P_t), G += U'U.
        if q > 0 {
            let mut top = vec![0.0; q * m];
            for i in 0..q {
                let predictor = w.predictor(i);
                for c in 0..m {
                    let s: f64 = predictor
                        .iter()
                        .enumerate()
                        .map(|(j, f)| f * self.top[(i - 1 - j) * m + c])
                        .sum();
                    top[i * m + c] = (self.top[i * m + c] - s) / w.scale[i];
                }
            }
            for i in 0..q {
                for a in 0..m {
                    for b in 0..m {
                        g[a * m + b] += top[i * m + a] * top[i * m + b];
                    }
                }
            }
        }
    }
}

/// Profile REML log-likelihood of the AR(q) error model at coordinates `z`:
/// `−½ log|Γ| − ½ log|X̃'X̃| − ½ (n − p) log(RSS̃ / (n − p))` with `X̃ = LX`,
/// `ỹ = Ly` (`−∞` when the model is not positive definite).
fn reml_log_likelihood(z: &[f64], kernel: &RemlKernel) -> f64 {
    let Some(w) = Whitener::from_z(z) else {
        return f64::NEG_INFINITY;
    };
    let (n, p, m) = (kernel.n, kernel.p, kernel.m);
    let mut scratch = kernel.scratch.borrow_mut();
    let (g, rest) = scratch.split_at_mut(m * m);
    let (gxx, rest) = rest.split_at_mut(p * p);
    let (l, rest) = rest.split_at_mut(p * p);
    let (xy, rest) = rest.split_at_mut(p);
    let (beta, y) = rest.split_at_mut(p);
    kernel.whitened_gram(&w, g);
    for a in 0..p {
        gxx[a * p..(a + 1) * p].copy_from_slice(&g[a * m..a * m + p]);
        xy[a] = g[a * m + p];
    }
    if !cholesky_into(gxx, l, p) {
        return f64::NEG_INFINITY;
    }
    antecedent_kernels::chol_solve_into(l, p, xy, &mut y[..p], beta);
    let rss = g[p * m + p] - beta.iter().zip(&*xy).map(|(b, v)| b * v).sum::<f64>();
    if rss <= 0.0 || rss.is_nan() {
        return f64::NEG_INFINITY;
    }
    let log_det_g = 2.0 * (0..p).map(|i| l[i * p + i].ln()).sum::<f64>();
    let dof = (n - p) as f64;
    -0.5 * w.log_det - 0.5 * log_det_g - 0.5 * dof * (rss / dof).ln()
}

/// Central-difference gradient of `f` at `x` (step `GRADIENT_STEP`).
fn gradient(f: &impl Fn(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
    let mut shifted = x.to_vec();
    (0..x.len())
        .map(|i| {
            shifted[i] = x[i] + GRADIENT_STEP;
            let plus = f(&shifted);
            shifted[i] = x[i] - GRADIENT_STEP;
            let minus = f(&shifted);
            shifted[i] = x[i];
            (plus - minus) / (2.0 * GRADIENT_STEP)
        })
        .collect()
}

/// BFGS minimization of `f` from `x0` with an Armijo backtracking line search and steps
/// capped at `MAX_STEP` per coordinate. A non-finite objective rejects a trial point; a
/// non-descent direction restarts from steepest descent.
fn quasi_newton(f: impl Fn(&[f64]) -> f64, x0: &[f64]) -> (Vec<f64>, f64) {
    let dim = x0.len();
    let mut x = x0.to_vec();
    let mut fx = f(&x);
    if dim == 0 || !fx.is_finite() {
        return (x, fx);
    }
    let identity = |scale: f64| -> Vec<f64> {
        let mut h = vec![0.0; dim * dim];
        for i in 0..dim {
            h[i * dim + i] = scale;
        }
        h
    };
    let mut h = identity(1.0);
    // Whether `h` has taken its first curvature scaling since the last (re)start.
    let mut scaled = false;
    let mut g = gradient(&f, &x);
    let mut trial = vec![0.0; dim];
    for _ in 0..BFGS_ITERATIONS_PER_DIM * dim {
        if g.iter().any(|v| !v.is_finite()) || g.iter().all(|v| v.abs() <= GRADIENT_TOL) {
            break;
        }
        let mut direction: Vec<f64> =
            (0..dim).map(|i| -(0..dim).map(|j| h[i * dim + j] * g[j]).sum::<f64>()).collect();
        let mut slope: f64 = direction.iter().zip(&g).map(|(d, v)| d * v).sum();
        if slope.is_nan() || slope >= 0.0 {
            scaled = false;
            h = identity(1.0);
            direction = g.iter().map(|v| -v).collect();
            slope = -g.iter().map(|v| v * v).sum::<f64>();
        }
        let largest = direction.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        let mut alpha = if largest > MAX_STEP { MAX_STEP / largest } else { 1.0 };
        let mut accepted = None;
        for _ in 0..LINE_SEARCH_HALVINGS {
            for ((t, xi), d) in trial.iter_mut().zip(&x).zip(&direction) {
                *t = xi + alpha * d;
            }
            let ft = f(&trial);
            if ft.is_finite() && ft <= fx + ARMIJO * alpha * slope {
                accepted = Some(ft);
                break;
            }
            alpha *= 0.5;
        }
        let Some(ft) = accepted else { break };
        let s: Vec<f64> = trial.iter().zip(&x).map(|(a, b)| a - b).collect();
        let g_new = gradient(&f, &trial);
        let y: Vec<f64> = g_new.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        let improved = fx - ft;
        x.clone_from(&trial);
        fx = ft;
        g = g_new;
        if sy > f64::EPSILON * s.iter().map(|v| v * v).sum::<f64>().sqrt() {
            if !scaled {
                scaled = true;
                let yy: f64 = y.iter().map(|v| v * v).sum();
                h = identity(sy / yy);
            }
            // H ← (I − ρ s y') H (I − ρ y s') + ρ s s', ρ = 1 / (y's).
            let rho = 1.0 / sy;
            let hy: Vec<f64> =
                (0..dim).map(|i| (0..dim).map(|j| h[i * dim + j] * y[j]).sum()).collect();
            let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
            for i in 0..dim {
                for j in 0..dim {
                    h[i * dim + j] += -rho * (hy[i] * s[j] + s[i] * hy[j])
                        + (rho * rho * yhy + rho) * s[i] * s[j];
                }
            }
        }
        if improved <= f64::EPSILON * fx.abs().max(1.0) {
            break;
        }
    }
    (x, fx)
}

/// REML AR(q) fit of the residual process at the BIC-selected order
/// (`−2ℓ_R + q ln(n − p)`), each order warm-started from the previous and polished by
/// [`newton_polish`]. The search always covers orders up to [`MAX_AR_ORDER`] and goes on past it
/// only while the BIC-selected order is within two of the order being tried, up to the Schwert
/// order of the sample (`kernel.max_order`).
fn reml_autoregression(kernel: &RemlKernel) -> ArErrorModel {
    let dof = (kernel.n - kernel.p) as f64;
    let mut best = ArErrorModel::default();
    let mut best_bic = -2.0 * reml_log_likelihood(&[], kernel);
    let mut prev: Vec<f64> = Vec::new();
    for q in 1..=kernel.max_order {
        if q > MAX_AR_ORDER && q > best.phi.len() + 2 {
            break;
        }
        let mut start = prev.clone();
        start.push(0.0);
        let (mut z, mut neg_ll) = quasi_newton(|z| -reml_log_likelihood(z, kernel), &start);
        if !neg_ll.is_finite() {
            break;
        }
        newton_polish(&mut z, &mut neg_ll, kernel);
        prev.clone_from(&z);
        let bic = 2.0 * neg_ll + q as f64 * dof.ln();
        if bic < best_bic {
            best_bic = bic;
            best = ArErrorModel { phi: z_to_phi(&z), z };
        }
    }
    best
}

/// Newton polish of a REML optimum found by the quasi-Newton search.
///
/// The search stops on a gradient tolerance, which on a likelihood of curvature
/// `~n` leaves `z` uncertain to `~GRADIENT_TOL / n` and `κ̂` to the same relative
/// order: any change in the rounding of the likelihood then lands the search
/// elsewhere in that basin. Fixed-Hessian Newton steps (the observed information
/// at the search point, and a Richardson-extrapolated central-difference gradient
/// whose truncation error is `O(h⁴)`) contract the remaining error by the relative
/// error of the finite-difference Hessian (`~10⁻⁶`) per step, so two steps pin
/// `z`, and with it `κ̂`, to rounding. A step is taken only while it improves the
/// likelihood beyond its own rounding; on a boundary or a non-definite Hessian the
/// search point stands.
fn newton_polish(z: &mut Vec<f64>, neg_ll: &mut f64, kernel: &RemlKernel) {
    let q = z.len();
    if q == 0 {
        return;
    }
    let Some(l) = cholesky(&information_matrix(z, kernel), q) else {
        return;
    };
    let ll = |z: &[f64]| reml_log_likelihood(z, kernel);
    let mut shifted = z.clone();
    for _ in 0..NEWTON_POLISH_STEPS {
        let mut gradient = vec![0.0; q];
        for (i, g) in gradient.iter_mut().enumerate() {
            let mut central = |h: f64| {
                shifted.clone_from(z);
                shifted[i] += h;
                let plus = ll(&shifted);
                shifted[i] -= 2.0 * h;
                (plus - ll(&shifted)) / (2.0 * h)
            };
            let coarse = central(DELTA_STEP);
            let fine = central(0.5 * DELTA_STEP);
            *g = (4.0 * fine - coarse) / 3.0;
        }
        if gradient.iter().any(|g| !g.is_finite()) {
            return;
        }
        let step = cholesky_solve(&l, &gradient, q);
        let size = step.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
        if !size.is_finite() || size > MAX_STEP {
            return;
        }
        for (s, d) in shifted.iter_mut().zip(z.iter().zip(&step)) {
            *s = d.0 + d.1;
        }
        let candidate = -ll(&shifted);
        if !candidate.is_finite()
            || candidate > *neg_ll + NEWTON_POLISH_SLACK * neg_ll.abs().max(1.0)
        {
            return;
        }
        z.clone_from(&shifted);
        *neg_ll = candidate;
        if size <= NEWTON_POLISH_TOL {
            return;
        }
    }
}

/// Cholesky factor of the observed REML information at `z` (central second
/// differences, step `DELTA_STEP`, symmetrized); `None` when not positive definite.
fn observed_information(z: &[f64], kernel: &RemlKernel) -> Option<Vec<f64>> {
    cholesky(&information_matrix(z, kernel), z.len())
}

/// Observed REML information `−∇²ℓ_R` at `z` (central second differences,
/// step `DELTA_STEP`, symmetrized), row-major `q × q`.
fn information_matrix(z: &[f64], kernel: &RemlKernel) -> Vec<f64> {
    let q = z.len();
    let h = DELTA_STEP;
    let ll = |z: &[f64]| reml_log_likelihood(z, kernel);
    let mut info = vec![0.0; q * q];
    for i in 0..q {
        for j in 0..q {
            let mut shifted = z.to_vec();
            let mut eval = |si: f64, sj: f64| {
                shifted.copy_from_slice(z);
                shifted[i] += si;
                shifted[j] += sj;
                ll(&shifted)
            };
            let second = (eval(h, h) - eval(h, -h) - eval(-h, h) + eval(-h, -h)) / (4.0 * h * h);
            info[i * q + j] = -second;
        }
    }
    // Symmetrize the finite-difference Hessian before factoring.
    for i in 0..q {
        for j in 0..i {
            let s = 0.5 * (info[i * q + j] + info[j * q + i]);
            info[i * q + j] = s;
            info[j * q + i] = s;
        }
    }
    info
}

/// AR(q)-prewhitened Bartlett long-run variance of `s` divided by its variance:
/// `u_t = s_t − Σ φ_j s_{t−j}`, recoloured by `1/(1 − Σφ)²` (floored like the
/// AR(1) filter's `1 − ρ̂`).
fn ar_prewhitened_variance_ratio(s: &[f64], phi: &[f64], bandwidth: usize) -> f64 {
    let n = s.len();
    let q = phi.len();
    let gamma0 = dot(s, s) / n as f64;
    if gamma0 <= 0.0 || !gamma0.is_finite() || n <= q + 1 {
        return 1.0;
    }
    let u: Vec<f64> = (q..n)
        .map(|t| s[t] - phi.iter().enumerate().map(|(j, f)| f * s[t - 1 - j]).sum::<f64>())
        .collect();
    let recolour = (1.0 - phi.iter().sum::<f64>()).max(1.0 - MAX_PARTIAL_AUTOCORRELATION);
    bartlett_long_run_variance(&u, bandwidth) / recolour.powi(2) / gamma0
}

/// Standard error of the sample mean of a serially dependent series: `√(γ₀ · r / n)` with
/// `γ₀` the variance and `r` the Bartlett long-run-variance ratio, the larger of the
/// AR(1)-prewhitened and (when BIC selects order 2 or more) the AR(q)-prewhitened
/// readings, floored at 1 so a persistence-blind mean is never narrower than the iid one
/// (the same floor as the tempering factor). `0` for fewer than three finite values or a
/// constant series.
#[must_use]
pub(crate) fn mean_standard_error(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 3 || series.iter().any(|v| !v.is_finite()) {
        return 0.0;
    }
    let mean = series.iter().sum::<f64>() / n as f64;
    let s: Vec<f64> = series.iter().map(|v| v - mean).collect();
    let gamma0 = dot(&s, &s) / n as f64;
    if !gamma0.is_finite() || gamma0 <= 0.0 {
        return 0.0;
    }
    let bandwidth = newey_west_bandwidth(n);
    let mut ratio = long_run_variance_ratio(&s, bandwidth);
    let model = bic_autoregression(&s);
    if model.phi.len() >= 2 {
        ratio = ratio.max(ar_prewhitened_variance_ratio(&s, &model.phi, bandwidth));
    }
    (gamma0 * ratio.max(1.0) / n as f64).sqrt()
}

/// Newey–West rule-of-thumb bandwidth `⌊4 (n/100)^{2/9}⌋`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the bandwidth 4 (n/100)^(2/9) is far below usize::MAX for any in-memory series"
)]
#[allow(clippy::cast_sign_loss, reason = "the value is clamped to be non-negative before the cast")]
fn newey_west_bandwidth(n: usize) -> usize {
    (4.0 * (n as f64 / 100.0).powf(2.0 / 9.0)).floor().max(0.0) as usize
}

/// Bartlett (Newey–West) long-run variance of `u` (uncentred, divided by its length).
fn bartlett_long_run_variance(u: &[f64], bandwidth: usize) -> f64 {
    let m = u.len();
    let lags = bandwidth.min(m.saturating_sub(1));
    let autocov = |lag: usize| dot(&u[lag..], &u[..m - lag]);
    let mut lrv = autocov(0);
    for lag in 1..=lags {
        let weight = 1.0 - lag as f64 / (lags + 1) as f64;
        lrv += 2.0 * weight * autocov(lag);
    }
    (lrv / m as f64).max(0.0)
}

/// AR(1)-prewhitened Bartlett long-run variance of `s` divided by its variance.
fn long_run_variance_ratio(s: &[f64], bandwidth: usize) -> f64 {
    let n = s.len();
    let gamma0 = dot(s, s) / n as f64;
    if gamma0 <= 0.0 || !gamma0.is_finite() {
        return 1.0;
    }
    let rho = kendall_rho(s);
    let u: Vec<f64> = s.windows(2).map(|w| w[1] - rho * w[0]).collect();
    let lrv = bartlett_long_run_variance(&u, bandwidth) / (1.0 - rho).powi(2);
    lrv / gamma0
}

#[cfg(test)]
mod tests {
    #[test]
    fn segments_start_where_a_gap_separates_intact_windows() {
        let complete = [true, true, false, true, true, true, false, false, true];
        assert_eq!(window_segments(&complete).as_ref(), [0, 0, 1, 1, 1, 2]);
        assert_eq!(window_segments(&[true; 4]).as_ref(), [0, 0, 0, 0]);
    }

    #[test]
    fn the_segmented_long_run_variance_sums_autocovariances_within_segments_only() {
        // Two runs of three: [1, 1, 1] and [-1, -1, -1]. Within a run the Bartlett sum at
        // bandwidth 2 is 3 + 2 (2/3) 2 + 2 (1/3) 1 = 19/3; the cross products between the runs
        // (which a consecutive estimator would add, and which are negative) are excluded.
        let u = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0];
        let segmented = segmented_long_run_variance(&u, &[0, 0, 0, 1, 1, 1], 2);
        assert!((segmented - 2.0 * (19.0 / 3.0) / 6.0).abs() < 1e-12, "{segmented}");
        let consecutive = segmented_long_run_variance(&u, &[0; 6], 2);
        assert!(consecutive < segmented);
    }

    #[test]
    fn the_segmented_factor_widens_a_persistent_design_and_leaves_an_independent_one() {
        let n = 400;
        let design_of = |rho: f64, seed: u64| {
            let ctx = antecedent_core::ExecutionContext::for_tests(seed);
            let mut rng = ctx.rng.stream_for(antecedent_core::StreamDomain::Test, 9);
            let mut e = 0.0;
            let mut t = 0.0;
            let (mut ts, mut ys) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for _ in 0..n {
                t = rho * t + (1.0 - rho * rho).sqrt() * standard_normal(&mut rng);
                e = rho * e + (1.0 - rho * rho).sqrt() * standard_normal(&mut rng);
                ts.push(t);
                ys.push(0.5 * t + e);
            }
            CompiledDesign::linear_adjustment(&ts, &[], &ys, &[]).unwrap()
        };
        // Four equal runs, as a series with three gaps would leave.
        let segments: Vec<u32> = (0..n).map(|i| (i * 4 / n) as u32).collect();
        let persistent =
            segmented_tempering_factor(&design_of(0.9, 3), &DependenceScope::Treatment, &segments)
                .unwrap();
        let independent =
            segmented_tempering_factor(&design_of(0.0, 4), &DependenceScope::Treatment, &segments)
                .unwrap();
        assert!(persistent.kappa > 3.0, "persistent design kappa {}", persistent.kappa);
        assert!(independent.kappa < 1.6, "independent design kappa {}", independent.kappa);
    }

    #[test]
    fn design_hash_is_the_word_at_a_time_fnv_over_the_row_bits() {
        // Independent reference: h = (h ^ bits) * 0x100000001b3 from the FNV offset basis over
        // the bit patterns of 1.0, 2.0 and -0.5 (Python).
        assert_eq!(design_hash(&[1.0, 2.0], &[-0.5]), 0x2d1d_1218_6c0f_2fb7);
        assert_eq!(design_hash(&[], &[]), 0xcbf2_9ce4_8422_2325);
    }

    use super::*;
    use antecedent_core::{CausalRng, VariableId};
    use antecedent_kernels::standard_normal;

    fn ar1(n: usize, rho: f64, rng: &mut CausalRng) -> Vec<f64> {
        let mut prev = standard_normal(rng);
        (0..n)
            .map(|_| {
                prev = rho * prev + (1.0 - rho * rho).sqrt() * standard_normal(rng);
                prev
            })
            .collect()
    }

    fn design(n: usize, rho: f64, seed: u64) -> CompiledDesign {
        let mut rng = CausalRng::from_seed(seed);
        let x = ar1(n, rho, &mut rng);
        let e = ar1(n, rho, &mut rng);
        let z: Vec<f64> = (0..n).map(|_| standard_normal(&mut rng)).collect();
        let y: Vec<f64> =
            x.iter().zip(&e).zip(&z).map(|((x, e), z)| 0.8 * x + 0.3 * z + e).collect();
        CompiledDesign::linear_adjustment(&x, &[(VariableId::from_raw(2), z.as_slice())], &y, &[])
            .unwrap()
    }

    /// Dense Toeplitz correlation of an AR model, for checking the banded operator.
    fn dense_correlation(phi: &[f64], n: usize) -> Vec<f64> {
        let w = Whitener::new(phi).unwrap();
        let mut r = vec![0.0; n * n];
        for j in 0..n {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            let col = w.correlate(&e);
            for i in 0..n {
                r[i * n + j] = col[i];
            }
        }
        r
    }

    /// The standard error of a mean is `√(γ₀ (1 + ρ)/(1 − ρ) / n)` for an AR(1); the
    /// iid reading is a floor, so a white series reads `√(γ₀/n)` up to the estimated ratio.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "a constant or two-point series has an exactly zero standard error by construction"
    )]
    fn mean_standard_error_reads_the_long_run_variance_of_the_mean() {
        let (n, rho) = (6000usize, 0.8_f64);
        let mut rng = CausalRng::from_seed(101);
        let persistent = ar1(n, rho, &mut rng);
        let mean = persistent.iter().sum::<f64>() / n as f64;
        let gamma0 = persistent.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
        let truth = (gamma0 * (1.0 + rho) / (1.0 - rho) / n as f64).sqrt();
        let se = mean_standard_error(&persistent);
        assert!((se / truth - 1.0).abs() < 0.25, "se {se} vs closed form {truth}");
        let white = ar1(n, 0.0, &mut rng);
        let white_mean = white.iter().sum::<f64>() / n as f64;
        let white_gamma0 = white.iter().map(|v| (v - white_mean).powi(2)).sum::<f64>() / n as f64;
        let iid = (white_gamma0 / n as f64).sqrt();
        let white_se = mean_standard_error(&white);
        assert!(white_se >= iid - 1e-15, "never narrower than the iid reading");
        assert!(white_se < 1.25 * iid, "white se {white_se} vs iid {iid}");
        assert_eq!(mean_standard_error(&[1.0, 2.0]), 0.0);
        assert_eq!(mean_standard_error(&[3.0; 40]), 0.0);
        assert_eq!(mean_standard_error(&[1.0, f64::NAN, 2.0, 4.0]), 0.0);
    }

    #[test]
    fn whitener_reproduces_the_autoregressive_correlation() {
        // AR(2)(0.3, 0.5): ρ₁ = 0.6, ρ₂ = 0.68, ρ_k = 0.3 ρ_{k−1} + 0.5 ρ_{k−2}.
        let n = 30;
        let r = dense_correlation(&[0.3, 0.5], n);
        let mut rho = vec![1.0, 0.6, 0.68];
        for k in 3..n {
            rho.push(0.3 * rho[k - 1] + 0.5 * rho[k - 2]);
        }
        for i in 0..n {
            for j in 0..n {
                assert!((r[i * n + j] - rho[i.abs_diff(j)]).abs() < 1e-10, "({i}, {j})");
            }
        }
        // L'L = Γ⁻¹: whitening a correlated draw and colouring it back is the identity.
        let w = Whitener::new(&[0.3, 0.5]).unwrap();
        let v: Vec<f64> = (0..n).map(|t| (0.37 * t as f64).sin()).collect();
        let back = w.solve(&w.apply(&v));
        assert!(v.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-10));
        let identity = Whitener::new(&[]).unwrap();
        assert!(identity.correlate(&v).iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    /// Explicit row-wise REML likelihood (whitened rows, dense Gram, explicit residuals).
    fn explicit_reml_log_likelihood(z: &[f64], d: &CompiledDesign) -> f64 {
        let (n, p) = (d.nrows, d.ncols);
        let x = &d.matrix[..n * p];
        let w = Whitener::new(&z_to_phi(z)).unwrap();
        let xw: Vec<Vec<f64>> = (0..p).map(|k| w.apply(&x[k * n..(k + 1) * n])).collect();
        let yw = w.apply(&d.outcome[..n]);
        let mut g = vec![0.0; p * p];
        let mut xy = vec![0.0; p];
        for a in 0..p {
            xy[a] = xw[a].iter().zip(&yw).map(|(u, v)| u * v).sum();
            for b in 0..p {
                g[a * p + b] = xw[a].iter().zip(&xw[b]).map(|(u, v)| u * v).sum();
            }
        }
        let l = cholesky(&g, p).unwrap();
        let beta = cholesky_solve(&l, &xy, p);
        let rss: f64 =
            (0..n).map(|t| (yw[t] - (0..p).map(|k| xw[k][t] * beta[k]).sum::<f64>()).powi(2)).sum();
        let log_det_g = 2.0 * (0..p).map(|i| l[i * p + i].ln()).sum::<f64>();
        let dof = (n - p) as f64;
        -0.5 * w.log_det - 0.5 * log_det_g - 0.5 * dof * (rss / dof).ln()
    }

    #[test]
    fn reml_kernel_checks_shape_cancellation_and_holds_scratch_lease() {
        use antecedent_core::{ExecutionContext, execution::AdmissionPool};
        assert!(reml_kernel_bytes(usize::MAX, usize::MAX).is_none());
        let n = 100;
        let p = 2;
        let x = vec![1.0; n * p];
        let residuals = vec![0.1; n];
        let low = ExecutionContext::for_tests(1).with_admission(AdmissionPool::fixed(1, 1));
        assert!(
            antecedent_core::numerical_admission::with_context(&low, || RemlKernel::new(
                &x, &residuals, n, p
            ))
            .is_err()
        );
        let cancelled = ExecutionContext::for_tests(1);
        cancelled.cancellation.cancel();
        let error = antecedent_core::numerical_admission::with_context(&cancelled, || {
            RemlKernel::new(&x, &residuals, n, p)
        })
        .err()
        .unwrap();
        assert_eq!(error.reason_code(), Some("cancelled_no_claim"));
        let pool = AdmissionPool::fixed(1, 16_000_000);
        let ctx = ExecutionContext::for_tests(1).with_admission(pool.clone());
        let before = pool.available().bytes();
        let kernel = antecedent_core::numerical_admission::with_context(&ctx, || {
            RemlKernel::new(&x, &residuals, n, p)
        })
        .unwrap();
        assert!(pool.available().bytes() < before);
        drop(kernel);
        assert_eq!(pool.available().bytes(), before);
    }

    #[test]
    fn lagged_kernel_reproduces_the_row_wise_likelihood() {
        for (n, rho, seed) in [(60, 0.7, 1), (233, 0.2, 2), (800, 0.9, 3)] {
            let d = design(n, rho, seed);
            let fit = ResidualFit::new(&d).unwrap();
            let kernel =
                RemlKernel::new(&d.matrix[..n * d.ncols], &fit.residuals, n, d.ncols).unwrap();
            for z in [
                vec![],
                vec![0.3],
                vec![-0.8, 0.4],
                vec![0.5, 0.2, -0.1],
                vec![0.9, -0.3, 0.2, 0.4],
                vec![2.0, 1.5, -1.0, 0.7],
            ] {
                let fast = reml_log_likelihood(&z, &kernel);
                let slow = explicit_reml_log_likelihood(&z, &d);
                assert!(
                    (fast - slow).abs() <= 1e-9 * slow.abs().max(1.0),
                    "n={n} z={z:?}: {fast} vs {slow}"
                );
            }
        }
    }

    fn fit_tempered_design(
        d: &CompiledDesign,
        ctx: &antecedent_core::ExecutionContext,
    ) -> crate::bayesian::CausalPosterior {
        use crate::bayesian::{
            BayesianGCompWorkspace, BayesianGComputationAte, PreparedBayesianProblem,
        };
        let problem = PreparedBayesianProblem {
            target_moments: None,
            design: d.clone(),
            method: Arc::from("residual-cache-policy-regression"),
            adjustment_set: Arc::from([VariableId::from_raw(2)]),
            active: 1.0,
            control: 0.0,
            overlap: crate::overlap::OverlapPolicy::ExplicitOverride,
            coef_names: None,
            unit_ids: None,
            serial_dependence: SerialDependence::LongRunTempering(DependenceScope::Treatment),
            preparation: None,
        };
        BayesianGComputationAte::conjugate()
            .with_n_draws(100)
            .fit(
                &problem,
                antecedent_core::IdentificationStatus::NonparametricallyIdentified,
                &mut BayesianGCompWorkspace::default(),
                ctx,
            )
            .unwrap()
    }

    #[test]
    fn production_tempering_cache_policy_decides_whether_the_process_memo_is_consulted() {
        use antecedent_core::{CachePolicy, ExecutionContext};
        let disabled = ExecutionContext::for_tests(33);
        let mut bounded = disabled.clone();
        bounded.cache_policy = CachePolicy::enabled(Some(1 << 20));
        let mut finite_pool = disabled.clone().with_memory_limit(Some(1 << 26));
        finite_pool.cache_policy = CachePolicy::enabled(None);
        let mut unbounded = disabled.clone();
        unbounded.cache_policy = CachePolicy::enabled(None);
        // (case, context, seed, whether the fit consults the process memo)
        let cases = [
            ("disabled", disabled, 90_100, false),
            ("bounded", bounded, 90_101, false),
            ("admitted by a finite pool", finite_pool, 90_102, false),
            ("explicit unbounded", unbounded, 90_103, true),
        ];
        for (case, ctx, seed, uses_memo) in cases {
            let d = design(100, 0.7, seed);
            if uses_memo {
                FIT_CACHE_ACCESSES.with(|counts| counts.set((0, 0)));
                let first = fit_tempered_design(&d, &ctx);
                let (lookups, insertions) = FIT_CACHE_ACCESSES.with(std::cell::Cell::get);
                assert_eq!((lookups, insertions), (1, 1), "{case}");
                let second = fit_tempered_design(&d, &ctx);
                // Both executions consult the memo. Whether an unrelated concurrent fit
                // evicts the first entry is immaterial to either result or this policy.
                assert_eq!(FIT_CACHE_ACCESSES.with(std::cell::Cell::get).0, 2, "{case}");
                assert_eq!(first.draws.values.as_ref(), second.draws.values.as_ref(), "{case}");
                continue;
            }
            let source_refs = Arc::strong_count(&d.matrix);
            let outcome_refs = Arc::strong_count(&d.outcome);
            FIT_CACHE_ACCESSES.with(|counts| counts.set((0, 0)));
            let fresh = fit_tempered_design(&d, &ctx);
            assert_eq!(FIT_CACHE_ACCESSES.with(std::cell::Cell::get), (0, 0), "{case}");
            assert_eq!(Arc::strong_count(&d.matrix), source_refs, "{case}");
            assert_eq!(Arc::strong_count(&d.outcome), outcome_refs, "{case}");
            assert!(
                FIT_CACHE
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|entry| { !Arc::ptr_eq(&entry.matrix, &d.matrix) }),
                "{case}"
            );
            // A pre-existing identical cached fit must not override this caller's
            // disabled/bounded policy. Count accesses on this test thread only,
            // so concurrent eviction or unrelated fits cannot change the assertion.
            let _warm = residual_fit(&d, ResidualFitReuse::ProcessMemo).unwrap();
            FIT_CACHE_ACCESSES.with(|counts| counts.set((0, 0)));
            let warm = fit_tempered_design(&d, &ctx);
            assert_eq!(FIT_CACHE_ACCESSES.with(std::cell::Cell::get), (0, 0), "{case}");
            assert_eq!(fresh.draws.values.as_ref(), warm.draws.values.as_ref(), "{case}");
        }
    }

    #[test]
    fn oversized_design_is_fitted_without_process_cache_retention() {
        let mut d = design(100, 0.4, 912);
        // Retaining this Arc would retain its unused tail too. The fit itself
        // reads only the declared n*p design, so this exercises retention without
        // a large numerical fit.
        let mut padded = d.matrix.to_vec();
        padded.resize(DEFAULT_FIT_CACHE_ELEMENTS + 1, 0.0);
        d.matrix = padded.into();
        let first = residual_fit(&d, ResidualFitReuse::ProcessMemo).unwrap();
        let second = residual_fit(&d, ResidualFitReuse::ProcessMemo).unwrap();
        assert!(!Arc::ptr_eq(&first, &second), "oversized source must not be retained");
        assert_eq!(first.residuals, second.residuals);
        assert_eq!(first.model.z, second.model.z);
        assert_eq!(first.df_loss, second.df_loss);
        let held = FIT_CACHE.lock().unwrap();
        assert!(held.iter().all(|entry| !Arc::ptr_eq(&entry.matrix, &d.matrix)));
        assert!(
            held.iter().map(CachedFit::retained_elements).sum::<usize>()
                <= DEFAULT_FIT_CACHE_ELEMENTS
        );
    }

    #[test]
    fn the_design_fit_is_cached_by_content() {
        let d = design(300, 0.7, 21);
        let copy = CompiledDesign::linear_adjustment(
            &d.matrix[300..600],
            &[(VariableId::from_raw(2), &d.matrix[600..900])],
            &d.outcome,
            &[],
        )
        .unwrap();
        let first = residual_fit(&d, ResidualFitReuse::ProcessMemo).unwrap();
        let second = residual_fit(&copy, ResidualFitReuse::ProcessMemo).unwrap();
        assert!(Arc::ptr_eq(&first, &second), "identical rows share one fit");
        let other = residual_fit(&design(300, 0.7, 22), ResidualFitReuse::ProcessMemo).unwrap();
        assert!(!Arc::ptr_eq(&first, &other));
        let direct = ResidualFit::new(&d).unwrap();
        assert_eq!(direct.model.z, first.model.z);
        assert_eq!(direct.df_loss, first.df_loss);
    }

    /// The quasi-Newton search stops on a gradient tolerance; the Newton polish makes
    /// the optimum a function of the design, not of the path the search took to it.
    #[test]
    fn the_polished_reml_optimum_does_not_depend_on_the_search_path() {
        for (n, rho, seed) in [(200, 0.7, 11), (400, 0.9, 12), (2000, 0.5, 13)] {
            let d = design(n, rho, seed);
            let fit = ResidualFit::new(&d).unwrap();
            let kernel =
                RemlKernel::new(&d.matrix[..n * d.ncols], &fit.residuals, n, d.ncols).unwrap();
            assert!(!fit.model.z.is_empty(), "n={n}: {:?}", fit.model);
            for shift in [0.15, -0.3] {
                let start: Vec<f64> = fit.model.z.iter().map(|z| z + shift).collect();
                let (mut z, mut neg_ll) =
                    quasi_newton(|z| -reml_log_likelihood(z, &kernel), &start);
                let unpolished = z.clone();
                newton_polish(&mut z, &mut neg_ll, &kernel);
                for ((a, b), raw) in z.iter().zip(&fit.model.z).zip(&unpolished) {
                    assert!(
                        (a - b).abs() < 1e-10,
                        "n={n} shift={shift}: polished {z:?} vs fitted {:?} (search {raw})",
                        fit.model.z
                    );
                }
            }
        }
    }

    #[test]
    fn iid_rows_centre_on_one() {
        let mut ratios = Vec::new();
        for seed in 0..40 {
            let f = long_run_tempering_factor(
                &design(400, 0.0, seed),
                &DependenceScope::Treatment,
                ResidualFitReuse::ProcessMemo,
            )
            .unwrap();
            assert!(f.kappa >= 1.0);
            assert!(f.fixed_b > 1.0 && f.fixed_b < 1.05, "fixed-b at n = 400: {}", f.fixed_b);
            ratios.push(f.ar_ratio);
            // With no residual dependence the scale loss is the column count.
            assert!(f.residual_ar_order > 0 || (f.df_loss - 3.0).abs() < 1e-9, "{f:?}");
        }
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        assert!((mean - 1.0).abs() < 0.05, "iid variance ratio should centre on 1, got {mean}");
    }

    #[test]
    fn ar1_score_ratio_tracks_the_analytic_long_run_factor() {
        // Product of two independent AR(1)(rho) series is AR(1)-correlated with rho²:
        // LRV / Var = (1 + rho²) / (1 − rho²).
        let rho: f64 = 0.7;
        let truth = (1.0 + rho * rho) / (1.0 - rho * rho);
        let mut ratios = Vec::new();
        for seed in 0..40 {
            let f = long_run_tempering_factor(
                &design(2_000, rho, 100 + seed),
                &DependenceScope::Treatment,
                ResidualFitReuse::ProcessMemo,
            )
            .unwrap();
            ratios.push(f.kappa);
            assert!(
                tempering_kappa_from_notes(&[f.note()]).is_some_and(|k| (k - f.kappa).abs() < 1e-5)
            );
        }
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        assert!((mean / truth - 1.0).abs() < 0.15, "ratio {mean} vs analytic {truth}");
        // The treatment direction written explicitly is the same combination.
        let d = design(500, rho, 7);
        let a = long_run_tempering_factor(
            &d,
            &DependenceScope::Treatment,
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        let b = long_run_tempering_factor(
            &d,
            &DependenceScope::Direction(Arc::from([0.0, 1.0, 0.0])),
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert!((a.raw_ratio - b.raw_ratio).abs() < 1e-9);
    }

    #[test]
    fn levels_scope_takes_the_largest_ratio_of_its_combinations() {
        let d = design(800, 0.7, 11);
        let slope = long_run_tempering_factor(
            &d,
            &DependenceScope::Treatment,
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        let intercept = long_run_tempering_factor(
            &d,
            &DependenceScope::Direction(Arc::from([1.0, 0.0, 0.0])),
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        let levels = long_run_tempering_factor(
            &d,
            &DependenceScope::Levels(Arc::from([
                Arc::from([0.0, 1.0, 0.0]),
                Arc::from([1.0, 0.0, 0.0]),
                Arc::from([0.0, 0.0, 0.0]),
            ])),
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert_eq!(levels.scope, "response_levels");
        assert!((levels.raw_ratio - slope.raw_ratio.max(intercept.raw_ratio)).abs() < 1e-9);
        let wrong_width = long_run_tempering_factor(
            &d,
            &DependenceScope::Levels(Arc::from([Arc::from([1.0, 0.0])])),
            ResidualFitReuse::ProcessMemo,
        );
        assert!(wrong_width.is_err());
    }

    #[test]
    fn short_or_irrelevant_designs_do_not_temper() {
        let f = long_run_tempering_factor(
            &design(6, 0.9, 1),
            &DependenceScope::Treatment,
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert!((f.kappa - 1.0).abs() < f64::EPSILON);
        assert!(f.inestimable);
        let zero = long_run_tempering_factor(
            &design(200, 0.9, 1),
            &DependenceScope::Direction(Arc::from([0.0, 0.0, 0.0])),
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert!((zero.kappa - 1.0).abs() < f64::EPSILON);
        assert!(tempering_kappa_from_notes(&[Arc::from("unrelated")]).is_none());
    }

    #[test]
    fn a_whitener_above_the_unrolled_orders_inverts_its_own_transform() {
        let phi = [0.3, -0.1, 0.05, 0.1, -0.05, 0.02];
        let w = Whitener::new(&phi).expect("a stationary order-6 model");
        assert_eq!(w.order(), 6);
        let u: Vec<f64> = (0..30).map(|i| f64::from(i * 7 % 11) - 5.0).collect();
        let v = w.solve(&u);
        let back = w.apply(&v);
        for (a, b) in u.iter().zip(&back) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
        // z = L'⁻¹ x gives <L p, z> = <p, L' z> = <p, x> for every probe p.
        let x: Vec<f64> = (0..30).map(|i| f64::from(i * 5 % 13) - 6.0).collect();
        let mut z = vec![0.0; x.len()];
        w.solve_transpose_into(&x, &mut z);
        let probe: Vec<f64> = (0..30).map(|i| f64::from(i * 3 % 7) - 3.0).collect();
        let lhs: f64 = w.apply(&probe).iter().zip(&z).map(|(a, b)| a * b).sum();
        let rhs: f64 = probe.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-8 * rhs.abs().max(1.0), "{lhs} vs {rhs}");
    }

    /// Stationary AR(2) with unit innovations after a burn-in.
    fn ar2(n: usize, phi: [f64; 2], rng: &mut CausalRng) -> Vec<f64> {
        let (mut a, mut b) = (0.0, 0.0);
        let mut out = Vec::with_capacity(n);
        for t in 0..n + 500 {
            let next = phi[0] * a + phi[1] * b + standard_normal(rng);
            b = a;
            a = next;
            if t >= 500 {
                out.push(next);
            }
        }
        out
    }

    fn ar2_design(n: usize, phi: [f64; 2], seed: u64) -> CompiledDesign {
        let mut rng = CausalRng::from_seed(seed);
        let x = ar2(n, phi, &mut rng);
        let e = ar2(n, phi, &mut rng);
        let y: Vec<f64> = x.iter().zip(&e).map(|(x, e)| 0.8 * x + e).collect();
        CompiledDesign::linear_adjustment(&x, &[], &y, &[]).unwrap()
    }

    #[test]
    fn reml_recovers_the_order_and_coefficients() {
        let d = ar2_design(4_000, [0.3, 0.5], 5);
        let model = ResidualFit::new(&d).unwrap().model;
        assert_eq!(model.phi.len(), 2, "{model:?}");
        assert!(
            (model.phi[0] - 0.3).abs() < 0.05 && (model.phi[1] - 0.5).abs() < 0.05,
            "{model:?}"
        );
        // AR(1) and white noise do not trigger higher orders.
        let mut picked_high = 0;
        for seed in 0..40 {
            let d = design(400, 0.7, 100 + seed);
            let f = long_run_tempering_factor(
                &d,
                &DependenceScope::Treatment,
                ResidualFitReuse::ProcessMemo,
            )
            .unwrap();
            picked_high += usize::from(f.residual_ar_order >= 2);
        }
        assert!(picked_high <= 4, "REML picked q >= 2 on {picked_high}/40 AR(1) designs");
    }

    #[test]
    fn yule_walker_solution_matches_the_closed_form_autocorrelations() {
        // AR(1): gamma0 = 1 / (1 - phi^2). AR(2): rho_1 = phi1 / (1 - phi2) and
        // gamma0 = (1 - phi2) / ((1 + phi2)((1 - phi2)^2 - phi1^2)).
        let ar1 = Whitener::new(&[0.6]).unwrap();
        assert!((ar1.gamma0 - 1.0 / (1.0 - 0.36)).abs() < 1e-12, "{}", ar1.gamma0);
        let (phi1, phi2) = (0.3, 0.5);
        let ar2 = Whitener::new(&[phi1, phi2]).unwrap();
        let expected = (1.0 - phi2) / ((1.0 + phi2) * ((1.0 - phi2).powi(2) - phi1 * phi1));
        assert!((ar2.gamma0 - expected).abs() < 1e-12, "{} vs {expected}", ar2.gamma0);
        // The 2x2 covariance block's off-diagonal is gamma0 * rho_1 with the closed form:
        // the order-one predictor is rho_1 and the order-zero prediction variance gamma0.
        let rho1 = phi1 / (1.0 - phi2);
        let off = ar2.predictor(1)[0] * ar2.scale[0] * ar2.scale[0];
        assert!((off - expected * rho1).abs() < 1e-12, "{off}");
    }

    #[test]
    fn a_unit_root_is_refused_rather_than_solved() {
        // phi = 1 is a unit root: its partial autocorrelation is 1, so the step-down
        // refuses it instead of building a covariance that is not positive definite.
        assert!(Whitener::new(&[1.0]).is_none());
        assert!(Whitener::new(&[1.0 - 1e-6]).is_some());
    }

    #[test]
    fn ar2_factor_tracks_the_design_conditional_truth() {
        // x and e independent AR(2)(0.3, 0.5): the variance ratio of the slope given the
        // design is w'Rw / w'w with R the AR(2) correlation, and the residual scale loses
        // tr(HR) rows. The estimated factor should centre on that oracle, and the
        // previous AR(1)-only components fall short of it.
        let phi = [0.3, 0.5];
        let (mut kappas, mut oracles) = (Vec::new(), Vec::new());
        for seed in 0..30 {
            let d = ar2_design(200, phi, 300 + seed);
            let f = long_run_tempering_factor(
                &d,
                &DependenceScope::Treatment,
                ResidualFitReuse::ProcessMemo,
            )
            .unwrap();
            assert!(f.residual_ar_order >= 2, "{f:?}");
            assert!(!f.bounded, "the score bound must not bind on AR(2): {f:?}");
            kappas.push(f.kappa);
            let (n, p) = (d.nrows, d.ncols);
            let xtx = gram(&d.matrix, n, p);
            let v = crate::util::solve_spd(&xtx, &[0.0, 1.0], p).unwrap();
            let w: Vec<f64> =
                (0..n).map(|t| (0..p).map(|k| d.matrix[k * n + t] * v[k]).sum::<f64>()).collect();
            let oracle = Whitener::new(&phi).unwrap();
            let rw = oracle.correlate(&w);
            let ratio = w.iter().zip(&rw).map(|(a, b)| a * b).sum::<f64>()
                / w.iter().map(|a| a * a).sum::<f64>();
            let mut loss = 0.0;
            for j in 0..p {
                let rx = oracle.correlate(&d.matrix[j * n..(j + 1) * n]);
                let col: Vec<f64> = (0..p)
                    .map(|a| d.matrix[a * n..(a + 1) * n].iter().zip(&rx).map(|(u, v)| u * v).sum())
                    .collect();
                loss += crate::util::solve_spd(&xtx, &col, p).unwrap()[j];
            }
            oracles.push(ratio * n as f64 / (n as f64 - loss));
        }
        let geo = |v: &[f64]| (v.iter().map(|k| k.ln()).sum::<f64>() / v.len() as f64).exp();
        assert!(
            (geo(&kappas) / geo(&oracles) - 1.0).abs() < 0.12,
            "kappa {} vs design-conditional oracle {}",
            geo(&kappas),
            geo(&oracles)
        );
    }

    #[test]
    fn kappa_uncertainty_shrinks_with_the_series_length() {
        let short = long_run_tempering_factor(
            &ar2_design(80, [0.3, 0.5], 9),
            &DependenceScope::Treatment,
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        let long = long_run_tempering_factor(
            &ar2_design(2_000, [0.3, 0.5], 9),
            &DependenceScope::Treatment,
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert!(short.kappa_log_sd > 0.1, "{short:?}");
        assert!(long.kappa_log_sd < 0.1 && long.kappa_log_sd > 0.0, "{long:?}");
        assert!(short.df_loss > 2.0 && short.df_loss < short.nrows as f64, "{short:?}");
    }

    #[test]
    fn regressor_generated_residual_structure_does_not_inflate_kappa() {
        // Period-4 treatment with its second lag omitted: the residual is 3·t_{t-2}, a
        // perfectly periodic series the AR model fits, but its product with the lag-1
        // regressor is identically zero, so the score carries no dependence.
        let n = 401;
        let t: Vec<f64> = (0..=n)
            .map(|i| match i % 4 {
                1 => 1.0,
                3 => -1.0,
                _ => 0.0,
            })
            .collect();
        let x: Vec<f64> = t[1..].to_vec();
        let y: Vec<f64> =
            (0..n).map(|i| 2.0 * t[i + 1] + 3.0 * t[i] + 0.03 * (0.73 * i as f64).sin()).collect();
        let d = CompiledDesign::linear_adjustment(&x, &[], &y, &[]).unwrap();
        let f = long_run_tempering_factor(
            &d,
            &DependenceScope::Treatment,
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert!(f.residual_ar_order >= 2, "{f:?}");
        assert!(f.kappa < 2.0, "the bounded autoregressive factor must not blow kappa up: {f:?}");
        assert!(f.bounded, "{f:?}");
    }

    #[test]
    fn an_exact_fit_keeps_kappa_at_one() {
        // Noise-free outcome on a slowly drifting treatment: the residuals are rounding
        // error, whose structure must not be read as serial dependence.
        let n = 800;
        let t: Vec<f64> =
            (0..=n).map(|i| 0.3 + 0.4 * (i % 2) as f64 + 0.05 * (0.017 * i as f64).sin()).collect();
        let x: Vec<f64> = t[1..].to_vec();
        let lag: Vec<f64> = t[..n].to_vec();
        let y: Vec<f64> = x.iter().zip(&lag).map(|(a, b)| 1.0 + 2.0 * a + 3.0 * b).collect();
        let d = CompiledDesign::linear_adjustment(
            &x,
            &[(VariableId::from_raw(2), lag.as_slice())],
            &y,
            &[],
        )
        .unwrap();
        let f = long_run_tempering_factor(
            &d,
            &DependenceScope::Direction(Arc::from([0.0, 1.0, 1.0])),
            ResidualFitReuse::ProcessMemo,
        )
        .unwrap();
        assert!((f.kappa - 1.0).abs() < f64::EPSILON, "{f:?}");
    }
}
