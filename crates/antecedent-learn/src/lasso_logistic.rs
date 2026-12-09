//! L1-penalized (lasso) logistic regression: the probability-task form of a lasso learner.
//!
//! The objective is `-loglik(beta) + lambda * sum_{j >= 1} |beta_j|` on a *sum* (not mean)
//! log likelihood, the same scale as [`crate::RidgeLogisticLearner`]. A constant first design
//! column is the intercept and is left unpenalized; without one every coefficient is
//! penalized and the fit has no intercept. The learner does not standardize: a caller that
//! wants scale-free selection standardizes the columns first.
//!
//! Solver: proximal Newton. Each outer step builds the weighted least-squares quadratic model
//! of the logistic loss at the current iterate and minimizes it plus the L1 term exactly by
//! cyclic coordinate descent (soft-thresholding), then backtracks on the true objective: a
//! step is accepted when it achieves a sufficient decrease of the objective relative to the
//! decrease the quadratic model predicts, or, once the predicted decrease is below the
//! floating-point resolution of the objective itself, when it does not raise it beyond that
//! resolution. The solution is accepted only when the Karush-Kuhn-Tucker
//! conditions of the *exact* objective hold: `|g_j| <= lambda` where the coefficient is zero,
//! `g_j = lambda * sign(beta_j)` where it is not, and `g_0 = 0` for the intercept, with
//! `g = X' (y - p)`. A fit that does not meet them is refused rather than used as a nuisance.
//!
//! Unlike the unpenalized logistic MLE, the penalized objective has a finite minimizer under
//! (quasi-)complete separation, so the learner fits where the plain GLM refuses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_kernels::{sigmoid, softplus};
use antecedent_stats::{first_col_is_exact_ones, soft_threshold};

use crate::dense::{gather_physical, materialize_dense_colmajor, require_binary_labels};
use crate::design::{DesignView, TargetView};
use crate::error::LearnError;
use crate::learner::{FittedPredictor, LearnerCapabilities, LearnerFactory, PredictionTask};

/// Proximal-Newton outer iterations. A convergence guard, not a work limit: the iteration
/// converges in tens of steps on a well-posed problem, and a fit that has not met its optimality
/// conditions after this many is refused with a typed error naming the count (separable or
/// ill-conditioned data), never returned as an estimate.
const MAX_NEWTON: usize = 200;

/// Coordinate-descent sweeps per outer iteration: a convergence guard on the inner solve, not a
/// work limit. An inner solve that exhausts it hands its iterate back to the outer iteration,
/// whose optimality check then decides; a fit that never meets it is refused (see
/// [`MAX_NEWTON`]).
const MAX_SWEEPS: usize = 2_000;

/// Step halvings of the backtracking line search: after 40 halvings the trial step is `2^-40`
/// (about `9e-13`) of the proximal-Newton step, so a further halving changes the iterate by less
/// than the solver tolerance and cannot produce a sufficient decrease.
const MAX_HALVINGS: usize = 40;

/// Share of the model-predicted decrease a step must realize (Armijo constant).
const SUFFICIENT_DECREASE: f64 = 1e-4;

/// Sweeps between exact recomputations of the coordinate-descent residual `r - X delta`, so
/// incremental updates cannot accumulate rounding drift over the sweep budget.
const RESIDUAL_REFRESH_SWEEPS: usize = 16;

/// Largest KKT violation accepted, relative to `1 + lambda` (sum-scale score units).
const KKT_TOLERANCE: f64 = 1e-7;

/// A sweep ends when no coordinate's score moved by more than this share of the KKT tolerance,
/// so the coordinate-descent residual cannot keep the outer iteration from certifying its
/// optimality conditions.
const SWEEP_SHARE: f64 = 0.1;

/// Floor of the working weight `p (1 - p)`, so a saturated row cannot zero a curvature.
const MIN_WEIGHT: f64 = 1e-9;

/// Lasso-penalized logistic regression via proximal Newton with coordinate descent.
#[derive(Clone, Copy, Debug)]
pub struct LassoLogisticLearner {
    lambda: f64,
}

impl LassoLogisticLearner {
    /// Penalized logistic factory. `lambda` must be finite and positive.
    ///
    /// # Errors
    ///
    /// [`LearnError::Shape`] for a non-finite or non-positive penalty.
    pub fn new(lambda: f64) -> Result<Self, LearnError> {
        if lambda.is_finite() && lambda > 0.0 {
            Ok(Self { lambda })
        } else {
            Err(LearnError::Shape { message: "logistic lasso penalty must be finite and > 0" })
        }
    }
}

/// `-loglik + lambda * sum |beta_j|` over the penalized coordinates.
fn objective(
    eta: &[f64],
    y: &[f64],
    prior: &[f64],
    beta: &[f64],
    lambda: f64,
    pen_start: usize,
) -> f64 {
    let loss: f64 =
        eta.iter().zip(y).zip(prior).map(|((&e, &t), &m)| m * (softplus(e) - t * e)).sum();
    loss + lambda * beta[pen_start..].iter().map(|b| b.abs()).sum::<f64>()
}

/// `g = X' (y - p)`: the negative gradient of the negative log likelihood.
fn score(x: &[f64], n: usize, p: usize, y: &[f64], prob: &[f64], prior: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(p);
    score_into(x, n, p, y, prob, prior, &mut out);
    out
}

/// [`score`] into a caller-owned vector, which is emptied first.
fn score_into(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    prob: &[f64],
    prior: &[f64],
    out: &mut Vec<f64>,
) {
    out.clear();
    out.extend((0..p).map(|j| {
        x[j * n..(j + 1) * n]
            .iter()
            .zip(y)
            .zip(prob)
            .zip(prior)
            .map(|(((v, t), q), m)| m * v * (t - q))
            .sum::<f64>()
    }));
}

/// Largest violation of the exact objective's optimality conditions.
fn kkt_violation(score: &[f64], beta: &[f64], lambda: f64, pen_start: usize) -> f64 {
    let mut worst = 0.0_f64;
    for (j, (&g, &b)) in score.iter().zip(beta).enumerate() {
        // f64::max ignores NaN: never treat an undefined score or coefficient as
        // satisfying an optimality condition.
        if !g.is_finite() || !b.is_finite() {
            return f64::INFINITY;
        }
        let violation = if j < pen_start {
            g.abs()
        } else if b == 0.0 {
            (g.abs() - lambda).max(0.0)
        } else {
            (g - lambda * b.signum()).abs()
        };
        worst = worst.max(violation);
    }
    worst
}

/// The weighted quadratic subproblem one lasso descent minimizes: design, working weights,
/// per-column curvature, current coefficients and penalty.
#[derive(Clone, Copy)]
struct DescentProblem<'a> {
    x: &'a [f64],
    n: usize,
    /// Working response `r`: the residual when `delta` is zero.
    response: &'a [f64],
    weights: &'a [f64],
    curvature: &'a [f64],
    beta: &'a [f64],
    lambda: f64,
    pen_start: usize,
}

/// Exact one-coordinate minimizer of the quadratic subproblem: the step `updated - beta_j -
/// delta_j` coordinate `j` would take from the current `delta` and residual `resid`.
fn coordinate_target(problem: &DescentProblem<'_>, resid: &[f64], delta: &[f64], j: usize) -> f64 {
    let DescentProblem { x, n, weights, curvature, beta, lambda, pen_start, .. } = *problem;
    let a = curvature[j];
    let col = &x[j * n..(j + 1) * n];
    let mut u = a * delta[j];
    for i in 0..n {
        u += weights[i] * col[i] * resid[i];
    }
    let target = a * beta[j] + u;
    let updated = if j >= pen_start { soft_threshold(target, lambda) / a } else { target / a };
    updated - beta[j]
}

/// Minimize `0.5 sum w_i (r_i - x_i . delta)^2 + lambda sum |beta_j + delta_j|` over `delta`
/// by cyclic coordinate descent from `delta = 0`; `resid` is scratch that holds the running
/// residual `r - X delta`, recomputed exactly every [`RESIDUAL_REFRESH_SWEEPS`] sweeps and
/// before a sweep is allowed to declare convergence.
///
/// Sweeps run over the active set (unpenalized coordinates and coordinates whose coefficient is
/// nonzero), so a sweep reads `k` columns. Once the active sweeps settle, one full sweep reads
/// the cold columns: a cold coordinate whose step moves joins the active set, and the descent
/// stops only when a full sweep and the exact-residual confirmation both find every step within
/// tolerance. The fixed point is the full cyclic descent's; the iterate path is not.
fn coordinate_descent(
    problem: &DescentProblem<'_>,
    resid: &mut [f64],
    delta: &mut [f64],
    sweep_tolerance: f64,
) {
    let DescentProblem { x, n, response, curvature, beta, pen_start, .. } = *problem;
    delta.fill(0.0);
    resid.copy_from_slice(response);
    let refresh = |resid: &mut [f64], delta: &[f64]| {
        resid.copy_from_slice(response);
        for (j, &d) in delta.iter().enumerate() {
            if d.abs() > 0.0 {
                for (slot, v) in resid.iter_mut().zip(&x[j * n..(j + 1) * n]) {
                    *slot -= v * d;
                }
            }
        }
    };
    let step = |resid: &mut [f64], delta: &mut [f64], j: usize| -> f64 {
        let a = curvature[j];
        let new_delta = coordinate_target(problem, resid, delta, j);
        let diff = new_delta - delta[j];
        let col = &x[j * n..(j + 1) * n];
        for i in 0..n {
            resid[i] -= col[i] * diff;
        }
        delta[j] = new_delta;
        a * diff.abs()
    };
    let mut active: Vec<usize> = Vec::with_capacity(beta.len());
    let mut sweeps = 0usize;
    while sweeps < MAX_SWEEPS {
        active.clear();
        active
            .extend((0..beta.len()).filter(|&j| {
                curvature[j] > 1e-300 && (j < pen_start || beta[j] + delta[j] != 0.0)
            }));
        while sweeps < MAX_SWEEPS {
            sweeps += 1;
            let mut largest = 0.0_f64;
            for &j in &active {
                largest = largest.max(step(resid, delta, j));
            }
            if largest <= sweep_tolerance {
                break;
            }
            if sweeps.is_multiple_of(RESIDUAL_REFRESH_SWEEPS) {
                refresh(resid, delta);
            }
        }
        if sweeps >= MAX_SWEEPS {
            break;
        }
        // The full sweep over every coordinate: the periodic optimality pass over the cold
        // columns.
        sweeps += 1;
        let mut largest = 0.0_f64;
        for j in 0..beta.len() {
            if curvature[j] > 1e-300 {
                largest = largest.max(step(resid, delta, j));
            }
        }
        if largest <= sweep_tolerance {
            // Confirm against an exactly recomputed residual before stopping.
            refresh(resid, delta);
            let confirmed = (0..beta.len()).all(|j| {
                let a = curvature[j];
                a <= 1e-300
                    || a * (coordinate_target(problem, resid, delta, j) - delta[j]).abs()
                        <= sweep_tolerance
            });
            if confirmed {
                break;
            }
        } else if sweeps.is_multiple_of(RESIDUAL_REFRESH_SWEEPS) {
            refresh(resid, delta);
        }
    }
}

#[allow(clippy::cast_precision_loss, reason = "the row count scales a rounding tolerance")]
#[allow(
    clippy::too_many_lines,
    reason = "the solve keeps iteration and its KKT validation together"
)]
/// Solve the penalized problem; the coefficients are returned only if they satisfy the KKT
/// conditions of the exact objective.
fn solve(
    x: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    prior: &[f64],
    lambda: f64,
    intercept: bool,
) -> Result<Vec<f64>, LearnError> {
    let pen_start = usize::from(intercept);
    let mut beta = vec![0.0; p];
    let mut eta = vec![0.0; n];
    if intercept {
        let ybar = y.iter().zip(prior).map(|(t, m)| m * t).sum::<f64>() / prior.iter().sum::<f64>();
        if !(ybar > 0.0 && ybar < 1.0) {
            return Err(LearnError::Shape {
                message: "logistic lasso needs both classes in the training target",
            });
        }
        beta[0] = (ybar / (1.0 - ybar)).ln();
        eta.fill(beta[0]);
    }
    let tolerance = KKT_TOLERANCE * (1.0 + lambda);
    let mut weights = vec![0.0; n];
    let mut response = vec![0.0; n];
    let mut resid = vec![0.0; n];
    let mut curvature = vec![0.0; p];
    let mut delta = vec![0.0; p];
    let mut x_delta = vec![0.0; n];
    // Per-iteration vectors, refilled in full each Newton step and each line-search trial.
    let mut prob: Vec<f64> = Vec::with_capacity(n);
    let mut gradient_score: Vec<f64> = Vec::with_capacity(p);
    let mut candidate_beta = vec![0.0; p];
    let mut candidate_eta = vec![0.0; n];
    let mut converged = false;
    for _ in 0..MAX_NEWTON {
        prob.clear();
        prob.extend(eta.iter().map(|&e| sigmoid(e)));
        score_into(x, n, p, y, &prob, prior, &mut gradient_score);
        if gradient_score.iter().any(|g| !g.is_finite()) {
            return Err(LearnError::Backend("logistic lasso score is non-finite".into()));
        }
        if kkt_violation(&gradient_score, &beta, lambda, pen_start) <= tolerance {
            converged = true;
            break;
        }
        for i in 0..n {
            let curvature_i = (prob[i] * (1.0 - prob[i])).max(MIN_WEIGHT);
            weights[i] = prior[i] * curvature_i;
            response[i] = (y[i] - prob[i]) / curvature_i;
        }
        for j in 0..p {
            curvature[j] = x[j * n..(j + 1) * n].iter().zip(&weights).map(|(v, w)| w * v * v).sum();
        }
        delta.fill(0.0);
        coordinate_descent(
            &DescentProblem {
                x,
                n,
                response: &response,
                weights: &weights,
                curvature: &curvature,
                beta: &beta,
                lambda,
                pen_start,
            },
            &mut resid,
            &mut delta,
            SWEEP_SHARE * tolerance,
        );
        x_delta.fill(0.0);
        for j in 0..p {
            for (slot, v) in x_delta.iter_mut().zip(&x[j * n..(j + 1) * n]) {
                *slot += v * delta[j];
            }
        }
        let current = objective(&eta, y, prior, &beta, lambda, pen_start);
        // Decrease the quadratic model predicts for the full step (`<= 0` for a descent
        // direction): `grad . delta + lambda (|beta + delta|_1 - |beta|_1)`, `grad = -score`.
        let penalty_change: f64 =
            beta.iter().zip(&delta).skip(pen_start).map(|(b, d)| (b + d).abs() - b.abs()).sum();
        let predicted: f64 = -gradient_score.iter().zip(&delta).map(|(g, d)| g * d).sum::<f64>()
            + lambda * penalty_change;
        // Rounding resolution of the objective: below it a decrease cannot be verified.
        let resolution = 4.0 * f64::EPSILON * current.abs().max(1.0) * (n as f64).sqrt();
        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..MAX_HALVINGS {
            for ((slot, b), d) in candidate_beta.iter_mut().zip(&beta).zip(&delta) {
                *slot = b + step * d;
            }
            for ((slot, e), d) in candidate_eta.iter_mut().zip(&eta).zip(&x_delta) {
                *slot = e + step * d;
            }
            let value = objective(&candidate_eta, y, prior, &candidate_beta, lambda, pen_start);
            let sufficient = value <= current + SUFFICIENT_DECREASE * step * predicted.min(0.0);
            let unresolvable = -predicted <= resolution && value <= current + resolution;
            if (sufficient && value.is_finite()) || unresolvable {
                std::mem::swap(&mut beta, &mut candidate_beta);
                std::mem::swap(&mut eta, &mut candidate_eta);
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    if !converged {
        let prob: Vec<f64> = eta.iter().map(|&e| sigmoid(e)).collect();
        converged =
            kkt_violation(&score(x, n, p, y, &prob, prior), &beta, lambda, pen_start) <= tolerance;
    }
    if !converged {
        return Err(LearnError::Backend(format!(
            "logistic lasso did not reach its optimality conditions in {MAX_NEWTON} proximal \
             Newton iterations"
        )));
    }
    Ok(beta)
}

impl LearnerFactory for LassoLogisticLearner {
    fn task(&self) -> PredictionTask {
        PredictionTask::BinaryProbability
    }

    fn capabilities(&self) -> LearnerCapabilities {
        LearnerCapabilities {
            binary_probability: true,
            sample_weights: true,
            deterministic_seed: true,
            ..LearnerCapabilities::none()
        }
    }

    fn fit(
        &self,
        x: DesignView<'_>,
        y: TargetView<'_>,
        weights: Option<&[f64]>,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn FittedPredictor>, LearnError> {
        let (design, nrows, ncols) = materialize_dense_colmajor(x)?;
        if y.len() != x.physical_nrows() {
            return Err(LearnError::Shape { message: "target length != physical rows" });
        }
        let gathered_y = gather_physical(y.values(), x, nrows)?;
        require_binary_labels(&gathered_y)?;
        if nrows == 0 || ncols == 0 {
            return Err(LearnError::Shape { message: "logistic lasso needs a non-empty design" });
        }
        let intercept = first_col_is_exact_ones(&design, nrows);
        // Nonnegative prior (case) weights: the objective is `-Σ m_i loglik_i + λ Σ|β_j|`.
        let prior = match weights {
            Some(w) => {
                if w.len() != x.physical_nrows() {
                    return Err(LearnError::Shape { message: "weights length != physical rows" });
                }
                let gathered = gather_physical(w, x, nrows)?;
                if gathered.iter().any(|v| !v.is_finite() || *v < 0.0)
                    || !gathered.iter().any(|v| *v > 0.0)
                {
                    return Err(LearnError::Shape {
                        message: "prior weights must be finite, non-negative and not all zero",
                    });
                }
                gathered
            }
            None => vec![1.0; nrows],
        };
        let coefficients =
            solve(&design, nrows, ncols, &gathered_y, &prior, self.lambda, intercept)?;
        Ok(Box::new(crate::coefficient::CoefficientPredictor::new(
            coefficients,
            true,
            "lasso_logistic",
            "proximal_newton_coordinate_descent",
            crate::learner::COORDINATE_DESCENT_VERSION,
        )))
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the tests build small synthetic designs and compare exact zeros of a thresholded fit"
)]
mod tests {
    use super::*;
    use crate::PredictionMap;

    fn coefficients(
        x: &[f64],
        n: usize,
        p: usize,
        y: &[f64],
        lambda: f64,
    ) -> Result<Vec<f64>, LearnError> {
        let view = DesignView::from_column_major(x, n, p)?;
        let fitted = LassoLogisticLearner::new(lambda)?.fit(
            view,
            TargetView::new(y),
            None,
            &ExecutionContext::for_tests(1),
        )?;
        match fitted.portable()?.model {
            PredictionMap::Linear { coefficients, logistic: true } => Ok(coefficients),
            other => panic!("unexpected portable map {other:?}"),
        }
    }

    fn uniform(rng: &mut antecedent_core::CausalRng) -> f64 {
        rng.next_f64()
    }

    /// `[1 | z_1 .. z_q]` with independent uniform-centered columns and a logistic response
    /// that depends on the first `active.len()` columns with the given coefficients.
    fn design(n: usize, q: usize, active: &[f64], seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut state = antecedent_core::CausalRng::from_seed(seed);
        let mut x = vec![1.0; n * (q + 1)];
        for j in 1..=q {
            for i in 0..n {
                x[j * n + i] = 2.0 * uniform(&mut state) - 1.0;
            }
        }
        let y = (0..n)
            .map(|i| {
                let eta: f64 = active.iter().enumerate().map(|(j, b)| b * x[(j + 1) * n + i]).sum();
                f64::from(u8::from(uniform(&mut state) < sigmoid(eta)))
            })
            .collect();
        (x, y)
    }

    /// Exact closed form of the two-group design `[1 | 1{group 1}]`: the intercept is
    /// unpenalized, so its score equation fixes `p0 = (k0 + lambda s) / n0` and the slope's
    /// stationarity fixes `p1 = (k1 - lambda s) / n1` (`s` the slope's sign) until
    /// `lambda` reaches `|k1 - n1 (k0 + k1) / n|`, where the slope is exactly zero.
    #[test]
    fn nonfinite_kkt_score_cannot_converge() {
        assert!(kkt_violation(&[f64::NAN], &[0.0], 1.0, 0).is_infinite());
        assert!(kkt_violation(&[0.0], &[f64::NAN], 1.0, 0).is_infinite());
        // Finite inputs can overflow the score to +inf + -inf, producing NaN.
        assert!(solve(&[1e308, 1e308], 2, 1, &[0.0, 1.0], &[1e308, 1e308], 1.0, false).is_err());
    }

    #[test]
    fn the_two_group_fit_matches_its_closed_form_and_threshold() {
        let (n0, n1, k0, k1) = (20usize, 20usize, 4.0, 14.0);
        let n = n0 + n1;
        let mut x = vec![1.0; 2 * n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            x[n + i] = f64::from(u8::from(i >= n0));
            y[i] = if i < 4 || (n0..n0 + 14).contains(&i) { 1.0 } else { 0.0 };
        }
        let logit = |q: f64| (q / (1.0 - q)).ln();
        let threshold = (k1 - n1 as f64 * (k0 + k1) / n as f64).abs();
        assert!((threshold - 5.0).abs() < 1e-12);
        for lambda in [0.5, 2.0, 4.9] {
            let beta = coefficients(&x, n, 2, &y, lambda).unwrap();
            let p0 = (k0 + lambda) / n0 as f64;
            let p1 = (k1 - lambda) / n1 as f64;
            assert!((beta[0] - logit(p0)).abs() < 1e-6, "{lambda}: {beta:?}");
            assert!((beta[1] - (logit(p1) - logit(p0))).abs() < 1e-6, "{lambda}: {beta:?}");
        }
        for lambda in [5.1, 7.0, 50.0] {
            let beta = coefficients(&x, n, 2, &y, lambda).unwrap();
            assert_eq!(beta[1], 0.0, "{lambda}: {beta:?}");
            assert!((beta[0] - logit((k0 + k1) / n as f64)).abs() < 1e-6, "{lambda}: {beta:?}");
        }
    }

    /// At the null model `p = ybar` every slope's score is `sum_i z_ij (y_i - ybar)`: the
    /// slopes are all zero iff `lambda` is at least the largest absolute score, and the
    /// first coordinate to enter below that is the argmax.
    #[test]
    fn the_null_threshold_is_the_largest_absolute_score_and_the_argmax_enters_first() {
        let (n, q) = (150usize, 6usize);
        let (x, y) = design(n, q, &[1.5, -0.5], 11);
        let ybar = y.iter().sum::<f64>() / n as f64;
        let scores: Vec<f64> =
            (1..=q).map(|j| (0..n).map(|i| x[j * n + i] * (y[i] - ybar)).sum::<f64>()).collect();
        let (argmax, lambda_max) = scores
            .iter()
            .map(|s| s.abs())
            .enumerate()
            .fold((0, 0.0), |best, (j, s)| if s > best.1 { (j + 1, s) } else { best });
        let above = coefficients(&x, n, q + 1, &y, lambda_max * 1.001).unwrap();
        assert!(above[1..].iter().all(|b| *b == 0.0), "{above:?}");
        let below = coefficients(&x, n, q + 1, &y, lambda_max * 0.999).unwrap();
        let entered: Vec<usize> = (1..=q).filter(|&j| below[j] != 0.0).collect();
        assert!(entered.contains(&argmax), "{below:?}");
        assert!(entered.iter().all(|&j| scores[j - 1].abs() > 0.9 * lambda_max), "{below:?}");
    }

    /// Independent optimality check: the score `X'(y - p)` at the returned coefficients,
    /// computed here from the raw design, satisfies the KKT conditions.
    #[test]
    fn the_solution_satisfies_the_kkt_conditions_of_the_exact_objective() {
        let (n, q) = (200usize, 12usize);
        let (x, y) = design(n, q, &[1.2, -1.0, 0.6], 5);
        for lambda in [0.5, 3.0, 10.0, 25.0] {
            let beta = coefficients(&x, n, q + 1, &y, lambda).unwrap();
            let mut max_violation = 0.0_f64;
            for j in 0..=q {
                let g: f64 = (0..n)
                    .map(|i| {
                        let eta: f64 = (0..=q).map(|c| x[c * n + i] * beta[c]).sum();
                        x[j * n + i] * (y[i] - sigmoid(eta))
                    })
                    .sum();
                let violation = if j == 0 {
                    g.abs()
                } else if beta[j] == 0.0 {
                    (g.abs() - lambda).max(0.0)
                } else {
                    (g - lambda * beta[j].signum()).abs()
                };
                max_violation = max_violation.max(violation);
            }
            assert!(max_violation < 1e-4 * (1.0 + lambda), "lambda {lambda}: {max_violation}");
        }
    }

    #[test]
    fn a_sparse_truth_is_recovered_as_the_support() {
        let (n, q) = (600usize, 10usize);
        let (x, y) = design(n, q, &[3.0, -3.0], 21);
        let beta = coefficients(&x, n, q + 1, &y, 12.0).unwrap();
        assert!(beta[1] > 0.5 && beta[2] < -0.5, "{beta:?}");
        let noise_selected = (3..=q).filter(|&j| beta[j] != 0.0).count();
        assert!(noise_selected <= 2, "{beta:?}");
    }

    #[test]
    fn a_separated_design_has_a_finite_penalized_solution() {
        let (n, q) = (80usize, 3usize);
        let (mut x, _) = design(n, q, &[], 9);
        let y: Vec<f64> = (0..n).map(|i| f64::from(u8::from(x[n + i] > 0.0))).collect();
        // The plain logistic has no finite maximizer here; the penalized one does.
        let beta = coefficients(&x, n, q + 1, &y, 1.0).unwrap();
        assert!(beta.iter().all(|b| b.is_finite()), "{beta:?}");
        assert!(beta[1] > 1.0, "{beta:?}");
        x[0] = 2.0;
        // A first column that is not exactly one is not an intercept: every coefficient is
        // penalized and the fit still converges.
        assert!(coefficients(&x, n, q + 1, &y, 1.0).unwrap().iter().all(|b| b.is_finite()));
    }

    #[test]
    fn invalid_penalties_are_refused_as_shape_errors() {
        for lambda in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let refused = LassoLogisticLearner::new(lambda).err();
            assert!(matches!(refused, Some(LearnError::Shape { .. })), "lambda {lambda}");
        }
    }

    #[test]
    fn invalid_targets_and_weights_are_refused_and_valid_weights_fit() {
        let x = [1.0, 1.0, 1.0, 0.0, 1.0, 2.0];
        let view = DesignView::from_column_major(&x, 3, 2).unwrap();
        let learner = LassoLogisticLearner::new(1.0).unwrap();
        let ctx = ExecutionContext::for_tests(1);
        let shape_error =
            |result: Result<_, LearnError>| matches!(result, Err(LearnError::Shape { .. }));
        assert!(
            shape_error(learner.fit(view, TargetView::new(&[0.0, 0.5, 1.0]), None, &ctx)),
            "non-binary target"
        );
        assert!(
            shape_error(learner.fit(view, TargetView::new(&[1.0, 1.0, 1.0]), None, &ctx)),
            "single-class target"
        );
        let target = TargetView::new(&[0.0, 1.0, 1.0]);
        assert!(learner.fit(view, target, Some(&[1.0; 3]), &ctx).is_ok());
        assert!(
            shape_error(learner.fit(view, target, Some(&[1.0, -1.0, 1.0]), &ctx)),
            "negative weight"
        );
        assert!(
            shape_error(learner.fit(view, target, Some(&[1.0, f64::NAN, 1.0]), &ctx)),
            "non-finite weight"
        );
        assert!(shape_error(learner.fit(view, target, Some(&[1.0; 2]), &ctx)), "short weights");
    }

    #[test]
    fn the_learner_declares_the_binary_probability_task() {
        let learner = LassoLogisticLearner::new(1.0).unwrap();
        assert_eq!(learner.task(), PredictionTask::BinaryProbability);
        assert!(learner.capabilities().binary_probability);
    }

    /// The full cyclic descent the active-set descent replaces, kept as the oracle.
    fn cyclic_descent(
        problem: &DescentProblem<'_>,
        resid: &mut [f64],
        delta: &mut [f64],
        tol: f64,
    ) {
        delta.fill(0.0);
        resid.copy_from_slice(problem.response);
        for _ in 0..MAX_SWEEPS {
            let mut largest = 0.0_f64;
            for j in 0..problem.beta.len() {
                let a = problem.curvature[j];
                if a <= 1e-300 {
                    continue;
                }
                let new_delta = coordinate_target(problem, resid, delta, j);
                let diff = new_delta - delta[j];
                for i in 0..problem.n {
                    resid[i] -= problem.x[j * problem.n + i] * diff;
                }
                delta[j] = new_delta;
                largest = largest.max(a * diff.abs());
            }
            if largest <= tol {
                break;
            }
        }
    }

    #[test]
    fn the_active_set_descent_reaches_the_cyclic_descents_fixed_point() {
        let (n, q) = (300usize, 120usize);
        let (x, y) = design(n, q, &[1.5, -1.2, 0.8], 9);
        let p = q + 1;
        let weights: Vec<f64> = (0..n).map(|i| 0.15 + 0.1 * ((i % 5) as f64) / 5.0).collect();
        let response: Vec<f64> = y.iter().zip(&weights).map(|(t, w)| (t - 0.5) / w).collect();
        let curvature: Vec<f64> = (0..p)
            .map(|j| x[j * n..(j + 1) * n].iter().zip(&weights).map(|(v, w)| w * v * v).sum())
            .collect();
        let beta = vec![0.0; p];
        for lambda in [0.5, 2.0, 6.0] {
            let problem = DescentProblem {
                x: &x,
                n,
                response: &response,
                weights: &weights,
                curvature: &curvature,
                beta: &beta,
                lambda,
                pen_start: 1,
            };
            let (mut r1, mut d1) = (vec![0.0; n], vec![0.0; p]);
            let (mut r2, mut d2) = (vec![0.0; n], vec![0.0; p]);
            coordinate_descent(&problem, &mut r1, &mut d1, 1e-11);
            cyclic_descent(&problem, &mut r2, &mut d2, 1e-11);
            for j in 0..p {
                assert!((d1[j] - d2[j]).abs() < 1e-7, "lambda {lambda} coordinate {j}");
                assert_eq!(d1[j] == 0.0, d2[j] == 0.0, "support differs at {j}");
            }
        }
    }

    #[test]
    fn predictions_are_probabilities_and_the_fit_replays_bit_for_bit() {
        let (n, q) = (120usize, 4usize);
        let (x, y) = design(n, q, &[1.0, -1.0], 3);
        let a = coefficients(&x, n, q + 1, &y, 4.0).unwrap();
        let b = coefficients(&x, n, q + 1, &y, 4.0).unwrap();
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let view = DesignView::from_column_major(&x, n, q + 1).unwrap();
        let ctx = ExecutionContext::for_tests(1);
        let fitted = LassoLogisticLearner::new(4.0)
            .unwrap()
            .fit(view, TargetView::new(&y), None, &ctx)
            .unwrap();
        let mut out = vec![0.0; n];
        fitted.predict(view, &mut out, &ctx).unwrap();
        assert!(out.iter().all(|p| *p > 0.0 && *p < 1.0));
        assert_eq!(fitted.provenance().spec, "lasso_logistic");
    }
}
