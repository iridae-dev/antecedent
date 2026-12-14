//! Native Laplace approximation for Bayesian GLMs.
//!
//! MAP via damped Newton → Cholesky of −Hessian → MVN draws.
//! Refuses to publish a posterior without convergence and curvature diagnostics.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_core::diagnostic::{RouteCheck, RouteKind, RouteMass, RouteNativeDiagnostic};
use antecedent_kernels::standard_normal;

use crate::backend::{
    BayesDesignRef, BayesFitOptions, BayesFitResult, BayesLikelihood, InferenceBackend,
    LaplaceWorkspace,
};
use crate::diagnostics::InferenceDiagnostics;
use crate::error::ProbError;
use crate::gaussian_target::{PosteriorTarget, gaussian_target_from_model_with_precision};
use crate::likelihood_terms::{
    LikelihoodScratch, accumulate_likelihood, log_posterior_value, validate_design,
};
use crate::linalg::{cholesky_spd, condition_from_chol, solve_spd_into};
use crate::posterior::{PosteriorDraws, PosteriorSchema};
use crate::prior::{
    CoefficientPrecision, GaussianCoefficientPrior, GaussianVarianceModel, PriorSet,
};

/// Native Laplace Bayesian GLM backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaplaceGlmBackend;

impl InferenceBackend for LaplaceGlmBackend {
    fn fit(
        &self,
        likelihood: BayesLikelihood,
        design: BayesDesignRef<'_>,
        prior: &PriorSet,
        options: &BayesFitOptions,
        workspace: &mut LaplaceWorkspace,
        _ctx: &ExecutionContext,
    ) -> Result<BayesFitResult, ProbError> {
        prior.validate()?;
        fit_laplace_glm(likelihood, design, prior, options, workspace)
    }
}

/// Fit a Laplace Bayesian GLM and draw from the MVN approximation.
///
/// # Errors
///
/// Shape, prior, non-convergence, or singular curvature.
#[allow(
    clippy::too_many_lines,
    reason = "Newton iteration with line search and diagnostics; the loop state is read by every step"
)]
pub fn fit_laplace_glm(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    prior: &PriorSet,
    options: &BayesFitOptions,
    workspace: &mut LaplaceWorkspace,
) -> Result<BayesFitResult, ProbError> {
    prior.reject_count_priors()?;
    antecedent_core::execution_attempt::run_operation(
        antecedent_core::execution_attempt::Operation::PosteriorFit,
        || fit_laplace_glm_inner(likelihood, design, prior, options, workspace),
    )
}

/// Check curvature in the reported coefficient coordinates. For symmetric H and
/// H⁻¹, the product of their infinity norms bounds the spectral condition from
/// above. Only cases close to or above the ceiling need the faer eigensolver.
fn laplace_curvature_outside_ceiling(hessian: &[f64], covariance: &[f64], n: usize) -> Option<f64> {
    let infinity_norm = |matrix: &[f64]| {
        matrix
            .chunks_exact(n)
            .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
            .fold(0.0, f64::max)
    };
    if covariance.iter().any(|value| !value.is_finite()) {
        return Some(f64::INFINITY);
    }
    let ceiling = crate::diagnostics::MAX_HESSIAN_CONDITION;
    let bound = infinity_norm(hessian) * infinity_norm(covariance);
    if bound > 0.0 && bound < 0.99 * ceiling {
        return None;
    }
    let magnitude = hessian.iter().map(|value| value.abs()).fold(0.0, f64::max);
    let scaled: Vec<_> = hessian.iter().map(|value| value / magnitude).collect();
    let Ok((eigenvalues, _)) = antecedent_stats::covariance::symmetric_eigen(&scaled, n) else {
        return Some(f64::INFINITY);
    };
    let smallest = eigenvalues[0];
    let largest = eigenvalues[n - 1];
    if !(smallest > 0.0 && largest.is_finite()) {
        return Some(f64::INFINITY);
    }
    let condition = largest / smallest;
    (condition > ceiling).then_some(condition)
}

/// Fit with an ephemeral workspace whose admission follows its owned buffers.
/// Public caller-provided workspaces retain their existing caller-owned semantics.
///
/// # Errors
/// As [`fit_laplace_glm`], or admission refusal before workspace allocation.
#[doc(hidden)]
pub fn fit_laplace_glm_owned(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    prior: &PriorSet,
    options: &BayesFitOptions,
) -> Result<BayesFitResult, ProbError> {
    let mut owned =
        crate::backend::AdmittedLaplaceWorkspace::new(design.nrows, design.ncols, options.n_draws)?;
    fit_laplace_glm(likelihood, design, prior, options, &mut owned.workspace)
}

fn laplace_derivatives(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    coef_prior: &GaussianCoefficientPrior,
    prec: &CoefficientPrecision,
    workspace: &mut LaplaceWorkspace,
) -> Result<(bool, f64), ProbError> {
    let nrows = design.nrows;
    let ncols = design.ncols;
    let (_, separation) = accumulate_likelihood(
        likelihood,
        design,
        &workspace.beta[..ncols],
        LikelihoodScratch {
            grad: &mut workspace.grad[..ncols],
            neg_hess: &mut workspace.neg_hessian[..ncols * ncols],
            eta: &mut workspace.eta[..nrows],
            work_w: &mut workspace.work_w[..nrows],
        },
        1.0,
        true,
    )?;
    prec.sub_prior_gradient(
        &workspace.beta[..ncols],
        &coef_prior.mean,
        &mut workspace.grad[..ncols],
    );
    prec.add_divided_to(&mut workspace.neg_hessian[..ncols * ncols], ncols, 1.0);
    let mut grad_inf: f64 = 0.0;
    for i in 0..ncols {
        grad_inf = grad_inf.max(workspace.grad[i].abs());
    }
    Ok((separation, grad_inf))
}

fn laplace_line_search(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    coef_prior: &GaussianCoefficientPrior,
    prec: &CoefficientPrecision,
    workspace: &mut LaplaceWorkspace,
    known_objective: &mut Option<f64>,
) -> Result<(bool, bool), ProbError> {
    let nrows = design.nrows;
    let ncols = design.ncols;
    // Damped line search
    let mut step_scale = 1.0;
    workspace.q[..ncols].copy_from_slice(&workspace.beta[..ncols]);
    let mut accepted = false;
    let old_obj = match *known_objective {
        Some(value) => value,
        None => log_posterior_value(
            likelihood,
            design,
            &workspace.q[..ncols],
            coef_prior,
            prec,
            &mut workspace.eta[..nrows],
            1.0,
        )?,
    };
    for _ in 0..8 {
        for i in 0..ncols {
            workspace.beta[i] = workspace.q[i] + step_scale * workspace.step[i];
        }
        match log_posterior_value(
            likelihood,
            design,
            &workspace.beta[..ncols],
            coef_prior,
            prec,
            &mut workspace.eta[..nrows],
            1.0,
        ) {
            Ok(new_obj) if new_obj >= old_obj - 1e-12 => {
                accepted = true;
                *known_objective = Some(new_obj);
                break;
            }
            Ok(_) | Err(ProbError::Numerical { .. }) => {
                step_scale *= 0.5;
            }
            Err(e) => return Err(e),
        }
    }
    if !accepted {
        for i in 0..ncols {
            workspace.beta[i] = workspace.q[i];
        }
        // A Newton step whose predicted gain (half the Newton decrement
        // `grad · step`) is below the rounding error of the summed
        // log-posterior cannot be verified by the line search: at large n
        // the objective's roundoff exceeds the absolute gradient tolerance.
        // The iterate is then the mode to working precision.
        let decrement: f64 = (0..ncols).map(|i| workspace.grad[i] * workspace.step[i]).sum();
        let roundoff = 64.0 * f64::EPSILON * (1.0 + old_obj.abs());
        let within_roundoff =
            decrement.is_finite() && decrement >= 0.0 && 0.5 * decrement <= roundoff;
        return Ok((false, within_roundoff));
    }
    Ok((true, false))
}

#[allow(
    clippy::too_many_lines,
    reason = "unchanged numerical Laplace fit with its iteration state"
)]
fn fit_laplace_glm_inner(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    prior: &PriorSet,
    options: &BayesFitOptions,
    workspace: &mut LaplaceWorkspace,
) -> Result<BayesFitResult, ProbError> {
    let nrows = design.nrows;
    let ncols = design.ncols;
    if likelihood != BayesLikelihood::GaussianIdentity
        || workspace.immutable_gaussian_key(design).is_none()
    {
        validate_design(likelihood, design)?;
    }
    workspace.prepare(nrows, ncols, options.n_draws);

    if likelihood == BayesLikelihood::GaussianIdentity {
        return fit_gaussian_laplace(design, prior, options, workspace);
    }

    let coef_prior = match prior.gaussian_coefficients() {
        Some(p) => p.clone(),
        None => GaussianCoefficientPrior::isotropic(ncols, 10.0),
    };
    if coef_prior.len() != ncols {
        return Err(ProbError::InvalidPrior { message: "coefficient prior length != ncols" });
    }
    coef_prior.validate()?;
    // GLM has no residual σ²; absolute prior precision is V0^{-1} at σ² ≡ 1
    // (dense when the prior set carries a coefficient correlation).
    let prec = prior.coefficient_precision(&coef_prior)?;

    // Initialize at prior mean (often 0).
    for i in 0..ncols {
        workspace.beta[i] = coef_prior.mean[i];
    }

    let mut converged = false;
    let mut iterations = 0u32;
    let mut grad_inf: f64;
    // The log-posterior at the current iterate, known once a line search has accepted it.
    let mut known_objective: Option<f64> = None;

    for iter in 0..options.max_iter {
        if antecedent_core::numerical_admission::is_cancelled() {
            return Err(ProbError::Numerical { message: "Laplace fit cancelled".into() });
        }
        iterations = iter + 1;
        (_, grad_inf) = laplace_derivatives(likelihood, design, &coef_prior, &prec, workspace)?;

        if grad_inf < options.grad_tol {
            converged = true;
            break;
        }

        // Solve (−H) step = grad for Newton step maximizing log-posterior.
        // We store neg_hessian = −∇²ℓ; Newton: β ← β + (−H)^{-1} ∇ℓ
        workspace.step[..ncols].fill(0.0);
        if solve_spd_into(
            &workspace.neg_hessian[..ncols * ncols],
            ncols,
            &workspace.grad[..ncols],
            &mut workspace.step[..ncols],
            &mut workspace.factor[..ncols * ncols],
            &mut workspace.p[..ncols],
        )
        .is_err()
        {
            // Damped fallback: take gradient step with small step size.
            let scale = 1e-2 / grad_inf.max(1.0);
            for i in 0..ncols {
                workspace.step[i] = scale * workspace.grad[i];
            }
        }

        let (accepted, within_roundoff) = laplace_line_search(
            likelihood,
            design,
            &coef_prior,
            &prec,
            workspace,
            &mut known_objective,
        )?;
        if !accepted {
            converged = within_roundoff;
            break;
        }
    }

    // Final gradient / Hessian at MAP. Intermediate Newton steps can visit
    // extreme η; publication cares about fitted probabilities at the mode.
    let (sep_map, final_grad_inf) =
        laplace_derivatives(likelihood, design, &coef_prior, &prec, workspace)?;
    grad_inf = final_grad_inf;
    if grad_inf < options.grad_tol {
        converged = true;
    }

    let hess = workspace.neg_hessian[..ncols * ncols].to_vec();
    // Separation is a model restriction. It is reported before a singular Hessian
    // so that restriction is not relabeled as a computational failure.
    if sep_map {
        let mass = RouteMass::unreported();
        let mut route = vec![RouteNativeDiagnostic::model_restriction(mass)];
        if !converged {
            route.push(RouteNativeDiagnostic::check(
                RouteKind::Convergence,
                RouteCheck::new(true, mass),
            ));
        }
        return Err(ProbError::Route {
            summary: "Laplace posterior refused: at least one observation is fitted within \
                      1e-8 of certainty at the mode (possible separation), so the Gaussian \
                      approximation is not a publication-grade posterior"
                .into(),
            diagnostics: route,
        });
    }
    // A Hessian that is not positive definite at the reported mode is not a
    // Laplace posterior: an indefinite "covariance" has no Gaussian to draw from.
    let chol = cholesky_spd(&hess, ncols).map_err(|_| ProbError::Route {
        summary: "negative Hessian not positive definite at mode".into(),
        diagnostics: vec![RouteNativeDiagnostic::computational_failure(RouteMass::unreported())],
    })?;
    let condition = condition_from_chol(&chol, ncols);
    workspace.factor[..ncols * ncols].copy_from_slice(&chol);
    // Reuse the factor just computed instead of refactorizing inside
    // invert_spd (two O(p³/3) Choleskys of the same matrix).
    let cov = crate::linalg::invert_spd_from_chol(&chol, ncols);
    let mut notes = Vec::new();
    if sep_map {
        notes.push(Arc::from("possible separation in Bernoulli model"));
    }

    let mut diagnostics = InferenceDiagnostics::laplace(
        "laplace", converged, iterations, grad_inf, condition, sep_map, notes,
    );
    if diagnostics.curvature_refusal().is_none()
        && let Some(spectral_condition) = laplace_curvature_outside_ceiling(&hess, &cov, ncols)
    {
        diagnostics.hessian_condition = spectral_condition;
        let message = if spectral_condition.is_finite() {
            format!(
                "Laplace posterior refused: negative Hessian spectral condition {:.3e} exceeds {:.0e}",
                spectral_condition,
                crate::diagnostics::MAX_HESSIAN_CONDITION,
            )
        } else {
            "Laplace posterior refused: negative Hessian or covariance is numerically singular"
                .into()
        };
        if let Some(error) = diagnostics.publication_error(message) {
            return Err(error);
        }
    }

    if let Some(message) = diagnostics.curvature_refusal()
        && let Some(error) = diagnostics.publication_error(message)
    {
        return Err(error);
    }

    let map = workspace.beta[..ncols].to_vec();
    let draws_vals = sample_gaussian_mvn(&map, &cov, options.n_draws, options.seed, workspace)?;
    let draws = PosteriorDraws::from_column_major(
        PosteriorSchema::coefficients(ncols),
        options.n_draws,
        draws_vals,
    )?;

    Ok(BayesFitResult { draws, map, diagnostics, cov: Some(cov) })
}

/// `GaussianIdentity` Laplace: exact known-σ² posterior, or the conjugate NIG path when
/// residual variance is unknown (Laplace's mode Hessian is block-diagonal and is not
/// the NIG posterior).
fn fit_gaussian_laplace(
    design: BayesDesignRef<'_>,
    prior: &PriorSet,
    options: &BayesFitOptions,
    workspace: &mut LaplaceWorkspace,
) -> Result<BayesFitResult, ProbError> {
    let ncols = design.ncols;
    let coef_prior = match prior.gaussian_coefficients() {
        Some(p) => p.clone(),
        None => GaussianCoefficientPrior::isotropic(ncols, 10.0),
    };
    if coef_prior.len() != ncols {
        return Err(ProbError::InvalidPrior { message: "coefficient prior length != ncols" });
    }
    coef_prior.validate()?;
    let model = GaussianVarianceModel::from_prior_set(prior)?;
    match model {
        GaussianVarianceModel::Known { sigma2 } => {
            crate::conjugate::fit_with_absolute_scale_resolved(design, prior, |prior| {
                let coef_prior = prior.gaussian_coefficients().unwrap_or(&coef_prior);
                let prec = prior.coefficient_precision(coef_prior)?;
                fit_gaussian_laplace_known(design, coef_prior, &prec, sigma2, options, workspace)
            })
        }
        GaussianVarianceModel::InvGamma { .. } => {
            // Laplace's Hessian at the NIG mode is block-diagonal and drops β–σ²
            // coupling. The conjugate NIG posterior is the actual unknown-variance
            // Gaussian linear model.
            crate::conjugate::fit_conjugate_gaussian(design, prior, options, workspace)
        }
    }
}

/// Form `A_β = X'WX + P` and `b_β = X'W(y − offset) + P m₀`.
///
/// The Gram matrix is the blocked [`antecedent_stats::form_xtx`] (of `√w`-scaled columns when
/// there are prior weights), and the weight and offset lookups are hoisted out of the
/// per-column loops.
#[allow(
    clippy::unnecessary_wraps,
    reason = "returns Result to match the fallible sibling paths it is dispatched alongside"
)]
fn gaussian_normal_equations(
    design: BayesDesignRef<'_>,
    coef_prior: &GaussianCoefficientPrior,
    prec: &CoefficientPrecision,
) -> Result<(Vec<f64>, Vec<f64>), ProbError> {
    let nrows = design.nrows;
    let ncols = design.ncols;
    let mut prec_mean = vec![0.0; ncols];
    prec.mul_into(&coef_prior.mean, &mut prec_mean);
    let mut a_beta = vec![0.0; ncols * ncols];
    match design.weights {
        None => antecedent_stats::form_xtx(design.x_colmajor, nrows, ncols, &mut a_beta),
        Some(weights) => {
            let mut scaled = design.x_colmajor[..nrows * ncols].to_vec();
            for column in scaled.chunks_exact_mut(nrows.max(1)) {
                for (x, w) in column.iter_mut().zip(weights) {
                    *x *= w.sqrt();
                }
            }
            antecedent_stats::form_xtx(&scaled, nrows, ncols, &mut a_beta);
        }
    }
    let weighted_response: Vec<f64> = (0..nrows)
        .map(|r| {
            let w = design.weights.map_or(1.0, |ww| ww[r]);
            let offset = design.offsets.map_or(0.0, |oo| oo[r]);
            w * (design.y[r] - offset)
        })
        .collect();
    let mut b_beta = vec![0.0; ncols];
    for c1 in 0..ncols {
        let column = &design.x_colmajor[c1 * nrows..(c1 + 1) * nrows];
        let acc: f64 = column.iter().zip(&weighted_response).map(|(x, v)| x * v).sum();
        b_beta[c1] = acc + prec_mean[c1];
    }
    prec.add_divided_to(&mut a_beta, ncols, 1.0);
    Ok((a_beta, b_beta))
}

/// Posterior mode `A⁻¹ b` through one equilibrated Cholesky factorization (no explicit
/// inverse).
#[cfg(test)]
fn solve_map_from_normal_eq(
    a_beta: &[f64],
    b_beta: &[f64],
    ncols: usize,
) -> Result<Vec<f64>, ProbError> {
    Ok(crate::conjugate::solve_posterior_mean(a_beta, ncols, b_beta)?.mean)
}

fn fit_gaussian_laplace_known(
    design: BayesDesignRef<'_>,
    coef_prior: &GaussianCoefficientPrior,
    prec: &CoefficientPrecision,
    sigma2: f64,
    options: &BayesFitOptions,
    workspace: &mut LaplaceWorkspace,
) -> Result<BayesFitResult, ProbError> {
    let ncols = design.ncols;
    workspace.prepare(design.nrows, ncols, options.n_draws);
    let (a_beta, b_beta) = gaussian_normal_equations(design, coef_prior, prec)?;
    // One equilibrated factorization yields the mode, the covariance and the condition.
    let solved = crate::conjugate::solve_posterior_mean(&a_beta, ncols, &b_beta)?;
    let condition = solved.condition;
    let mut cov = solved.inverse();
    for value in &mut cov {
        *value *= sigma2;
    }
    let map = solved.mean;

    let mut target = gaussian_target_from_model_with_precision(
        design,
        coef_prior.clone(),
        prec.clone(),
        GaussianVarianceModel::Known { sigma2 },
    )?;
    let mut grad = vec![0.0; ncols];
    let _lp = target.logp_and_grad(&map, &mut grad)?;
    // Score is scaled by 1/σ²; normalize so tiny σ² does not inflate float residuals.
    let inv_s2 = 1.0 / sigma2;
    let mut grad_inf = 0.0_f64;
    for &g in &grad {
        grad_inf = grad_inf.max(g.abs() / inv_s2.max(1e-300));
    }
    let diagnostics = InferenceDiagnostics::laplace(
        "laplace",
        grad_inf < options.grad_tol.max(1e-8),
        1,
        grad_inf,
        condition,
        false,
        vec![Arc::from("gaussian_laplace_known_sigma2")],
    );
    if let Some(message) = diagnostics.curvature_refusal()
        && let Some(error) = diagnostics.publication_error(message)
    {
        return Err(error);
    }
    let draws_vals = sample_gaussian_mvn(&map, &cov, options.n_draws, options.seed, workspace)?;
    let draws = PosteriorDraws::from_column_major(
        PosteriorSchema::coefficients(ncols),
        options.n_draws,
        draws_vals,
    )?;
    Ok(BayesFitResult { draws, map, diagnostics, cov: Some(cov) })
}

/// Draw `n_draws` samples from `N(mean, cov)` (Cholesky).
///
/// Column-major layout: `values[i * n_draws + d]` is coefficient `i` at draw `d`.
///
/// # Errors
///
/// Non-SPD covariance or workspace too small.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub fn sample_gaussian_mvn(
    mean: &[f64],
    cov: &[f64],
    n_draws: usize,
    seed: u64,
    workspace: &mut LaplaceWorkspace,
) -> Result<Arc<[f64]>, ProbError> {
    let ncols = mean.len();
    // Ensure z-scratch capacity without changing design-sized buffers.
    if workspace.draw_scratch.len() < ncols {
        workspace.draw_scratch.resize(ncols, 0.0);
    }
    let chol = cholesky_spd(cov, ncols)?;
    let mut rng = crate::streams::direct_draw_rng(seed);
    let cells = n_draws
        .checked_mul(ncols)
        .ok_or(ProbError::Shape { message: "draw buffer size overflow" })?;
    let _admitted = crate::admission::admit_cells(None, cells)?;
    let mut values = vec![0.0; cells];
    let z = &mut workspace.draw_scratch[..ncols];
    for d in 0..n_draws {
        if antecedent_core::numerical_admission::is_cancelled() {
            return Err(ProbError::Numerical { message: "Laplace sampling cancelled".into() });
        }
        let draw = antecedent_core::execution_attempt::OperationGuard::begin(
            antecedent_core::execution_attempt::Operation::PosteriorDraw,
        );
        for j in 0..ncols {
            z[j] = standard_normal(&mut rng);
        }
        for i in 0..ncols {
            let mut acc = mean[i];
            for j in 0..=i {
                acc += chol[i * ncols + j] * z[j];
            }
            values[i * n_draws + d] = acc;
        }
        draw.complete();
    }
    Ok(Arc::from(values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_target::{gaussian_target_from_model, prior_quadratic, rss_and_xtwr};
    use crate::linalg::invert_spd;
    use crate::prior::PriorSpec;

    #[test]
    fn rejected_line_search_restores_iterate_and_cached_objective() {
        let design = BayesDesignRef {
            x_colmajor: &[1.0, 1.0],
            nrows: 2,
            ncols: 1,
            y: &[0.0, 1.0],
            weights: None,
            offsets: None,
        };
        let prior = PriorSet::weakly_informative(1);
        let coef_prior = prior.gaussian_coefficients().unwrap();
        let prec = prior.coefficient_precision(coef_prior).unwrap();
        let mut workspace = LaplaceWorkspace::default();
        workspace.prepare(2, 1, 0);
        workspace.beta[0] = 0.0;
        workspace.step[0] = 1000.0;
        workspace.grad[0] = 1.0;
        let mut known_objective = None;
        let (accepted, within_roundoff) = laplace_line_search(
            BayesLikelihood::BernoulliLogit,
            design,
            coef_prior,
            &prec,
            &mut workspace,
            &mut known_objective,
        )
        .unwrap();
        assert!(!accepted && !within_roundoff);
        assert_eq!(workspace.beta[0].to_bits(), 0.0_f64.to_bits());
        assert!(known_objective.is_none());
    }

    #[test]
    fn caller_admission_precedes_workspace_allocation_and_preserves_logistic_fit_bits() {
        use antecedent_core::execution_attempt::{Operation, observe_with_context};
        let x = [1.0; 8];
        let y = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: 8,
            ncols: 1,
            y: &y,
            weights: None,
            offsets: None,
        };
        let prior = PriorSet {
            specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                1, 2.0,
            ))],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let options = BayesFitOptions { n_draws: 32, seed: 13, ..BayesFitOptions::default() };
        let denied = ExecutionContext::for_tests(13).with_memory_limit(Some(0));
        let (result, admission) =
            antecedent_core::numerical_admission::with_context_and_failure(&denied, || {
                fit_laplace_glm_owned(BayesLikelihood::BernoulliLogit, design, &prior, &options)
            });
        assert!(result.is_err() && admission.is_some());
        let expected = fit_laplace_glm(
            BayesLikelihood::BernoulliLogit,
            design,
            &prior,
            &options,
            &mut LaplaceWorkspace::default(),
        )
        .unwrap();
        let ctx = ExecutionContext::for_tests(13).with_memory_limit(Some(100_000));
        let observed = observe_with_context(&ctx, || {
            fit_laplace_glm_owned(BayesLikelihood::BernoulliLogit, design, &prior, &options)
        });
        assert_eq!(observed.report.counts(Operation::PosteriorFit).completed, 1);
        assert_eq!(observed.report.counts(Operation::PosteriorDraw).completed, 32);
        let actual = observed.result.unwrap();
        assert_eq!(actual.map, expected.map);
        assert_eq!(actual.cov, expected.cov);
        for draw in 0..32 {
            assert_eq!(
                actual.draws.get(draw, 0).unwrap().to_bits(),
                expected.draws.get(draw, 0).unwrap().to_bits()
            );
        }
    }

    #[test]
    fn active_cancellation_stops_original_gaussian_draw_loop() {
        use antecedent_core::execution_attempt::{Operation, observe_with_context};
        let mut ctx = ExecutionContext::for_tests(3);
        ctx.cancellation = antecedent_core::CancellationToken::cancel_after_checks(20);
        let attempt = observe_with_context(&ctx, || {
            sample_gaussian_mvn(&[0.0], &[1.0], 1000, 3, &mut LaplaceWorkspace::default())
        });
        assert!(attempt.result.is_err());
        let completed = attempt.report.counts(Operation::PosteriorDraw).completed;
        assert!(completed > 0 && completed < 1000);
        assert!(ctx.cancellation.is_cancelled());
    }

    fn deterministic_unit(i: usize) -> f64 {
        // Cheap deterministic U(0,1) so Bernoulli labels overlap in x.
        let x = i.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        ((x >> 16) & 0x7fff) as f64 / 32_768.0
    }

    /// At several thousand rows the summed log-posterior's rounding error is
    /// larger than the gain of the last Newton step that still leaves the
    /// gradient above the absolute tolerance, so the line search rejects it.
    /// That iterate is the mode to working precision and publishes.
    #[test]
    fn laplace_ceiling_detects_conditioning_hidden_by_equal_cholesky_pivots() {
        let hessian = [0.5, 5e3, 5e3, 50_000_000.5];
        let covariance = [200_000_002.0, -20_000.0, -20_000.0, 2.0];
        let condition = laplace_curvature_outside_ceiling(&hessian, &covariance, 2).unwrap();
        assert!(condition > crate::diagnostics::MAX_HESSIAN_CONDITION);
        assert!(laplace_curvature_outside_ceiling(&[1.0], &[1.0], 1).is_none());
    }

    #[test]
    fn laplace_logit_at_large_n_converges_when_the_line_search_stalls() {
        let n = 5_000;
        let mut x = vec![0.0; n * 3];
        let mut y = vec![0.0; n];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let mut stalled = 0;
        for seed in 0..6 {
            for r in 0..n {
                let z = 4.0 * unit() - 2.0;
                let t = f64::from(unit() < antecedent_kernels::sigmoid(z));
                x[r] = 1.0;
                x[n + r] = t;
                x[2 * n + r] = z;
                let eta = -0.5 + 1.2 * t + 0.8 * z + 0.01 * f64::from(seed);
                y[r] = f64::from(unit() < antecedent_kernels::sigmoid(eta));
            }
            let prior = PriorSet::weakly_informative(3);
            let design = BayesDesignRef {
                x_colmajor: &x,
                nrows: n,
                ncols: 3,
                y: &y,
                weights: None,
                offsets: None,
            };
            let opts = BayesFitOptions { n_draws: 50, seed: 3, max_iter: 50, grad_tol: 1e-8 };
            let mut ws = LaplaceWorkspace::default();
            let fit =
                fit_laplace_glm(BayesLikelihood::BernoulliLogit, design, &prior, &opts, &mut ws)
                    .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
            assert!(fit.diagnostics.allows_posterior());
            assert!((fit.map[1] - 1.2).abs() < 0.2, "seed {seed}: {:?}", fit.map);
            if fit.diagnostics.grad_inf_norm >= 1e-8 {
                stalled += 1;
            }
        }
        assert!(stalled > 0, "the design must exercise a stalled line search");
    }

    #[test]
    fn laplace_gaussian_matches_ols() {
        let n = 40;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = r as f64 * 0.1;
            x[r] = 1.0;
            x[n + r] = xi;
            y[r] = 0.5 + 1.5 * xi;
        }
        let prior = PriorSet {
            specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                2, 100.0,
            ))],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let mut ws = LaplaceWorkspace::default();
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let opts = BayesFitOptions { n_draws: 200, seed: 3, max_iter: 50, grad_tol: 1e-8 };
        let fit =
            fit_laplace_glm(BayesLikelihood::GaussianIdentity, design, &prior, &opts, &mut ws)
                .unwrap();
        assert!(fit.diagnostics.converged);
        assert!(fit.diagnostics.allows_posterior());
        assert!((fit.map[0] - 0.5).abs() < 1e-3);
        assert!((fit.map[1] - 1.5).abs() < 1e-3);
        let g0 = ws.grow_count;
        fit_laplace_glm(BayesLikelihood::GaussianIdentity, design, &prior, &opts, &mut ws).unwrap();
        assert_eq!(ws.grow_count, g0, "workspace must be reused");
    }

    #[test]
    fn laplace_gaussian_posterior_scales_with_residual_variance() {
        let n = 80;
        let mut x = vec![0.0; n * 2];
        let mut y_unit = vec![0.0; n];
        let mut y_scaled = vec![0.0; n];
        for r in 0..n {
            let xi = r as f64 * 0.05;
            x[r] = 1.0;
            x[n + r] = xi;
            let noise = ((r % 7) as f64 - 3.0) * 0.2;
            y_unit[r] = 0.5 + 1.5 * xi + noise;
            y_scaled[r] = 0.5 + 1.5 * xi + noise * 4.0;
        }
        let prior = PriorSet {
            specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                2, 1e6,
            ))],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let mut ws = LaplaceWorkspace::default();
        let opts = BayesFitOptions { n_draws: 400, seed: 9, max_iter: 50, grad_tol: 1e-8 };
        let fit_unit = fit_laplace_glm(
            BayesLikelihood::GaussianIdentity,
            BayesDesignRef {
                x_colmajor: &x,
                nrows: n,
                ncols: 2,
                y: &y_unit,
                weights: None,
                offsets: None,
            },
            &prior,
            &opts,
            &mut ws,
        )
        .unwrap();
        let fit_scaled = fit_laplace_glm(
            BayesLikelihood::GaussianIdentity,
            BayesDesignRef {
                x_colmajor: &x,
                nrows: n,
                ncols: 2,
                y: &y_scaled,
                weights: None,
                offsets: None,
            },
            &prior,
            &opts,
            &mut ws,
        )
        .unwrap();
        // Diagonal posterior SD for slope should grow ~4× when residual noise ×4.
        let slope_sd = |fit: &BayesFitResult| -> f64 {
            let col = fit.draws.column(1).unwrap();
            let m = col.iter().sum::<f64>() / col.len() as f64;
            let var = col.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (col.len() - 1) as f64;
            var.sqrt()
        };
        let sd_u = slope_sd(&fit_unit);
        let sd_s = slope_sd(&fit_scaled);
        assert!(sd_s > 2.5 * sd_u, "sd_unit={sd_u} sd_scaled={sd_s}");
    }

    #[test]
    fn laplace_logistic_converges() {
        let n = 60;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = (r as f64 - 30.0) * 0.2;
            x[r] = 1.0;
            x[n + r] = xi;
            let p = antecedent_kernels::sigmoid(1.2 * xi);
            // Overlapping labels — hard p>0.5 assignment is complete separation
            // and Laplace must refuse that posterior.
            y[r] = if deterministic_unit(r) < p { 1.0 } else { 0.0 };
        }
        let prior = PriorSet::weakly_informative(2);
        let mut ws = LaplaceWorkspace::default();
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let opts = BayesFitOptions { n_draws: 100, seed: 11, ..BayesFitOptions::default() };
        let fit = fit_laplace_glm(BayesLikelihood::BernoulliLogit, design, &prior, &opts, &mut ws)
            .unwrap();
        assert!(fit.diagnostics.converged);
        assert!(fit.map[1] > 0.0);
    }

    #[test]
    fn laplace_refuses_complete_separation() {
        let n = 40;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = (r as f64 - 20.0) * 0.4;
            x[r] = 1.0;
            x[n + r] = xi;
            y[r] = if xi > 0.0 { 1.0 } else { 0.0 };
        }
        let prior = PriorSet::weakly_informative(2);
        let mut ws = LaplaceWorkspace::default();
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let opts = BayesFitOptions { n_draws: 50, seed: 2, ..BayesFitOptions::default() };
        let err = fit_laplace_glm(BayesLikelihood::BernoulliLogit, design, &prior, &opts, &mut ws)
            .unwrap_err();
        let records = err.route_diagnostics();
        assert!(
            records.iter().any(|record| record.is_model_restriction()),
            "separated logistic Laplace is a model restriction: {err:?}"
        );
        assert!(
            records.iter().all(|record| !record.is_computational_failure()),
            "separation is not a computational failure: {err:?}"
        );
        assert!(
            records.iter().all(|record| !record.is_unsupported_inference()),
            "separation is not unsupported inference: {err:?}"
        );
    }

    #[test]
    fn laplace_known_sigma2_matches_analytic_posterior() {
        let n = 40;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = (r as f64 - 20.0) * 0.1;
            x[r] = 1.0;
            x[n + r] = xi;
            y[r] = 1.0 + 2.0 * xi + ((r % 5) as f64 - 2.0) * 0.1;
        }
        let sigma2 = 0.25;
        let prior = PriorSet {
            specs: vec![
                PriorSpec::GaussianCoefficients(
                    GaussianCoefficientPrior::shared(2, 0.0, 4.0).unwrap(),
                ),
                PriorSpec::KnownResidualVariance(sigma2),
            ],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let mut ws = LaplaceWorkspace::default();
        let opts = BayesFitOptions { n_draws: 500, seed: 7, max_iter: 50, grad_tol: 1e-10 };
        let fit =
            fit_laplace_glm(BayesLikelihood::GaussianIdentity, design, &prior, &opts, &mut ws)
                .unwrap();
        let conj =
            crate::conjugate::fit_conjugate_gaussian(design, &prior, &opts, &mut ws).unwrap();
        assert!((fit.map[0] - conj.map[0]).abs() < 1e-9);
        assert!((fit.map[1] - conj.map[1]).abs() < 1e-9);
        let cov = fit.cov.as_ref().expect("cov");
        // Analytic Cov = σ² A^{-1}; rebuild A and compare.
        let (a_beta, b_beta) = gaussian_normal_equations(
            design,
            prior.gaussian_coefficients().unwrap(),
            &prior.gaussian_coefficients().unwrap().precision().into(),
        )
        .unwrap();
        let map_ref = solve_map_from_normal_eq(&a_beta, &b_beta, 2).unwrap();
        let a_inv = invert_spd(&a_beta, 2).unwrap();
        for i in 0..2 {
            assert!((fit.map[i] - map_ref[i]).abs() < 1e-10);
            for j in 0..2 {
                assert!((cov[i * 2 + j] - sigma2 * a_inv[i * 2 + j]).abs() < 1e-10);
            }
        }
        assert!(fit.diagnostics.grad_inf_norm < 1e-8);
        assert_eq!(fit.draws.schema.n_quantities(), 2);
    }

    #[test]
    fn laplace_gaussian_noiseless_bench_design_publishes() {
        // Mirrors benches/laplace_glm.rs: default weak InvGamma + noiseless cubic design.
        let n = 500usize;
        let mut x = vec![0.0; n * 3];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let z = (r as f64) * 0.01;
            x[r] = 1.0;
            x[n + r] = z;
            x[2 * n + r] = z * z;
            y[r] = 0.2 + 0.5 * z - 0.1 * z * z;
        }
        let prior = PriorSet {
            specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                3, 10.0,
            ))],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 3,
            y: &y,
            weights: None,
            offsets: None,
        };
        let opts = BayesFitOptions { n_draws: 256, seed: 1, max_iter: 40, grad_tol: 1e-8 };
        let mut ws = LaplaceWorkspace::default();
        let fit =
            fit_laplace_glm(BayesLikelihood::GaussianIdentity, design, &prior, &opts, &mut ws)
                .expect("noiseless InvGamma Laplace must publish");
        assert_eq!(fit.diagnostics.backend_id.as_ref(), "conjugate_gaussian");
        assert!(fit.diagnostics.allows_posterior());
    }

    #[test]
    fn laplace_inv_gamma_mode_matches_closed_form() {
        let n = 30;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = r as f64 * 0.2;
            x[r] = 1.0;
            x[n + r] = xi;
            y[r] = 0.5 + 1.2 * xi + ((r % 3) as f64 - 1.0) * 0.3;
        }
        let shape = 3.0;
        let scale = 1.5;
        let prior = PriorSet {
            specs: vec![
                PriorSpec::GaussianCoefficients(
                    GaussianCoefficientPrior::shared(2, 0.0, 1.0).unwrap(),
                ),
                PriorSpec::ResidualInvGamma(crate::prior::InvGammaPrior { shape, scale }),
            ],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let mut ws = LaplaceWorkspace::default();
        let opts = BayesFitOptions { n_draws: 200, seed: 11, max_iter: 50, grad_tol: 1e-10 };
        let fit =
            fit_laplace_glm(BayesLikelihood::GaussianIdentity, design, &prior, &opts, &mut ws)
                .unwrap();

        let (a_beta, b_beta) = gaussian_normal_equations(
            design,
            prior.gaussian_coefficients().unwrap(),
            &prior.gaussian_coefficients().unwrap().precision().into(),
        )
        .unwrap();
        let beta_ref = solve_map_from_normal_eq(&a_beta, &b_beta, 2).unwrap();
        let mut xtwr = vec![0.0; 2];
        let mut p_diff = vec![0.0; 2];
        let rss = rss_and_xtwr(design, &beta_ref, &mut xtwr).unwrap();
        let prec = prior.gaussian_coefficients().unwrap().precision();
        let quad = prior_quadratic(
            prior.gaussian_coefficients().unwrap(),
            &prec.clone().into(),
            &beta_ref,
            &mut p_diff,
        )
        .unwrap();
        let a_const = shape + 0.5 * (n as f64 + 2.0);
        let b_at = scale + 0.5 * (rss + quad);
        let lambda_ref = (b_at / a_const).ln();

        assert!((fit.map[0] - beta_ref[0]).abs() < 1e-10);
        assert!((fit.map[1] - beta_ref[1]).abs() < 1e-10);
        assert!(fit.diagnostics.grad_inf_norm < 1e-8);

        let mut target = gaussian_target_from_model(
            design,
            prior.gaussian_coefficients().unwrap().clone(),
            GaussianVarianceModel::InvGamma { shape, scale },
        )
        .unwrap();
        let mut q = beta_ref.clone();
        q.push(lambda_ref);
        let mut grad = vec![0.0; 3];
        let _ = target.logp_and_grad(&q, &mut grad).unwrap();
        for g in &grad {
            assert!(g.abs() < 1e-8, "grad={grad:?}");
        }

        // Finite-difference Hessian H_λλ ≈ A.
        let eps = 1e-5;
        let mut qp = q.clone();
        let mut qm = q.clone();
        qp[2] += eps;
        qm[2] -= eps;
        let mut g_unused = vec![0.0; 3];
        let lp_p = target.logp_and_grad(&qp, &mut g_unused).unwrap();
        let lp_m = target.logp_and_grad(&qm, &mut g_unused).unwrap();
        let lp_0 = target.logp_and_grad(&q, &mut g_unused).unwrap();
        let neg_h_ll = -(lp_p - 2.0 * lp_0 + lp_m) / (eps * eps);
        assert!((neg_h_ll - a_const).abs() / a_const < 1e-3, "H_ll={neg_h_ll} A={a_const}");

        assert_eq!(fit.draws.schema.n_quantities(), 3);
        assert_eq!(fit.diagnostics.backend_id.as_ref(), "conjugate_gaussian");
        assert!(fit.cov.is_none(), "NIG conjugate does not publish a Gaussian β-block covariance");
    }

    #[test]
    #[allow(
        clippy::needless_range_loop,
        reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
    )]
    fn laplace_known_sigma2_strong_prior_far_from_one() {
        // Strong prior mean away from OLS + known σ² ≠ 1; repaired path matches analytic.
        let n = 20;
        let x = vec![1.0; n];
        let mut y = vec![0.0; n];
        for r in 0..n {
            y[r] = 5.0 + ((r % 3) as f64) * 0.01;
        }
        let sigma2 = 4.0;
        let prior = PriorSet {
            specs: vec![
                PriorSpec::GaussianCoefficients(
                    GaussianCoefficientPrior::shared(1, 0.0, 0.01).unwrap(),
                ),
                PriorSpec::KnownResidualVariance(sigma2),
            ],
            contrast: None,
            categorical: Vec::new(),
            restrictions: Vec::new(),
        };
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 1,
            y: &y,
            weights: None,
            offsets: None,
        };
        let mut ws = LaplaceWorkspace::default();
        let opts = BayesFitOptions { n_draws: 100, seed: 1, max_iter: 50, grad_tol: 1e-10 };
        let fit =
            fit_laplace_glm(BayesLikelihood::GaussianIdentity, design, &prior, &opts, &mut ws)
                .unwrap();
        let (a_beta, b_beta) = gaussian_normal_equations(
            design,
            prior.gaussian_coefficients().unwrap(),
            &prior.gaussian_coefficients().unwrap().precision().into(),
        )
        .unwrap();
        let map_ref = solve_map_from_normal_eq(&a_beta, &b_beta, 1).unwrap();
        // Strong pull toward 0: MAP far below OLS (~5).
        assert!(fit.map[0] < 1.0, "map={}", fit.map[0]);
        assert!((fit.map[0] - map_ref[0]).abs() < 1e-10);
        let cov = fit.cov.as_ref().unwrap();
        let a_inv = invert_spd(&a_beta, 1).unwrap();
        assert!((cov[0] - sigma2 * a_inv[0]).abs() < 1e-10);
        // Old plug-in path would use σ²≈RSS/df ~25 and wrong objective at σ²=1 during opt.
        assert!((cov[0] - 4.0 * a_inv[0]).abs() < 1e-10);
    }

    #[test]
    fn poisson_laplace_and_hmc_agree_on_value_and_score() {
        let n = 20;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = (r as f64) * 0.1;
            x[r] = 1.0;
            x[n + r] = xi;
            y[r] = if r % 3 == 0 { 2.0 } else { 1.0 };
        }
        let prior = PriorSet::weakly_informative(2);
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let beta = [0.2_f64, 0.1];
        let coef = prior.gaussian_coefficients().unwrap();
        let prec = coef.precision();
        let ws = LaplaceWorkspace::default();
        let mut grad = vec![0.0; 2];
        let mut hess = vec![0.0; 4];
        let mut eta = vec![0.0; n];
        let mut work_w = vec![0.0; n];
        accumulate_likelihood(
            BayesLikelihood::PoissonLog,
            design,
            &beta,
            LikelihoodScratch {
                grad: &mut grad,
                neg_hess: &mut hess,
                eta: &mut eta,
                work_w: &mut work_w,
            },
            1.0,
            true,
        )
        .unwrap();
        for i in 0..2 {
            let diff = beta[i] - coef.mean[i];
            grad[i] -= prec[i] * diff;
        }
        let lp = log_posterior_value(
            BayesLikelihood::PoissonLog,
            design,
            &beta,
            coef,
            &prec.clone().into(),
            &mut eta,
            1.0,
        )
        .unwrap();
        // Rebuild independently from poisson_terms.
        let mut lp2 = 0.0;
        let mut g2 = [0.0; 2];
        for r in 0..n {
            let e = beta[0] + beta[1] * x[n + r];
            let t = crate::likelihood_terms::poisson_terms(y[r], e, 1.0).unwrap();
            lp2 += t.log_value;
            g2[0] += t.score_eta;
            g2[1] += t.score_eta * x[n + r];
        }
        for i in 0..2 {
            let diff = beta[i] - coef.mean[i];
            lp2 -= 0.5 * prec[i] * diff * diff;
            g2[i] -= prec[i] * diff;
        }
        assert!((lp - lp2).abs() < 1e-10);
        assert!((grad[0] - g2[0]).abs() < 1e-10);
        assert!((grad[1] - g2[1]).abs() < 1e-10);
        let _ = ws;
    }

    #[test]
    fn poisson_newton_backtracks_on_overflow_trial() {
        // Huge step from a sane point should overflow and be rejected, not abort.
        let n = 8;
        let x = vec![1.0; n];
        let y = vec![1.0; n];
        let prior = PriorSet::weakly_informative(1);
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 1,
            y: &y,
            weights: None,
            offsets: None,
        };
        let mut ws = LaplaceWorkspace::default();
        let opts = BayesFitOptions { n_draws: 20, seed: 3, max_iter: 30, grad_tol: 1e-8 };
        let fit =
            fit_laplace_glm(BayesLikelihood::PoissonLog, design, &prior, &opts, &mut ws).unwrap();
        // y = 1 everywhere, so the MLE of the log mean is 0; the weak prior barely moves it.
        assert!(
            fit.diagnostics.converged,
            "Newton must converge after rejecting the overflow trial"
        );
        assert!(fit.map[0].abs() < 0.1, "MAP must sit near log(1) = 0, got {}", fit.map[0]);
    }

    #[test]
    fn probit_laplace_cov_matches_observed_hessian_at_map() {
        let n = 40;
        let mut x = vec![0.0; n * 2];
        let mut y = vec![0.0; n];
        for r in 0..n {
            let xi = (r as f64 - 20.0) * 0.15;
            x[r] = 1.0;
            x[n + r] = xi;
            let p = antecedent_kernels::norm_cdf(0.2 + 0.8 * xi);
            y[r] = if deterministic_unit(r) < p { 1.0 } else { 0.0 };
        }
        let prior = PriorSet::weakly_informative(2);
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 2,
            y: &y,
            weights: None,
            offsets: None,
        };
        let mut ws = LaplaceWorkspace::default();
        let opts = BayesFitOptions { n_draws: 50, seed: 5, max_iter: 80, grad_tol: 1e-10 };
        let fit = fit_laplace_glm(BayesLikelihood::BernoulliProbit, design, &prior, &opts, &mut ws)
            .unwrap();
        assert!(fit.diagnostics.converged);
        let coef = prior.gaussian_coefficients().unwrap();
        let prec = coef.precision();
        let mut grad = vec![0.0; 2];
        let mut hess = vec![0.0; 4];
        let mut eta = vec![0.0; n];
        let mut work_w = vec![0.0; n];
        accumulate_likelihood(
            BayesLikelihood::BernoulliProbit,
            design,
            &fit.map,
            LikelihoodScratch {
                grad: &mut grad,
                neg_hess: &mut hess,
                eta: &mut eta,
                work_w: &mut work_w,
            },
            1.0,
            true,
        )
        .unwrap();
        for i in 0..2 {
            hess[i * 2 + i] += prec[i];
        }
        let cov_ref = invert_spd(&hess, 2).unwrap();
        let cov = fit.cov.as_ref().unwrap();
        for i in 0..4 {
            assert!((cov[i] - cov_ref[i]).abs() < 1e-8, "cov[{i}]={} ref={}", cov[i], cov_ref[i]);
        }
        // Observed curvature for a single probit trial is not Fisher information.
        let e = 0.8;
        let t = crate::likelihood_terms::probit_terms(1.0, e, 1.0).unwrap();
        let mu = antecedent_kernels::norm_cdf(e).clamp(1e-12, 1.0 - 1e-12);
        let dens = antecedent_kernels::norm_pdf(e);
        let fisher = (dens * dens) / (mu * (1.0 - mu));
        assert!(
            (t.neg_hessian_eta - fisher).abs() > 1e-3,
            "obs={} fisher={fisher}",
            t.neg_hessian_eta
        );
    }

    #[test]
    fn validate_design_accepts_and_refuses_by_values_weights_and_likelihood() {
        struct Case {
            name: &'static str,
            likelihood: BayesLikelihood,
            x: Vec<f64>,
            y: Vec<f64>,
            weights: Option<Vec<f64>>,
            ok: bool,
        }
        let cases = [
            Case {
                name: "non-finite design entry",
                likelihood: BayesLikelihood::BernoulliLogit,
                x: vec![1.0, f64::NAN],
                y: vec![0.0, 1.0],
                weights: None,
                ok: false,
            },
            Case {
                name: "Bernoulli outcome of 2",
                likelihood: BayesLikelihood::BernoulliLogit,
                x: vec![1.0, 1.0],
                y: vec![0.0, 2.0],
                weights: None,
                ok: false,
            },
            Case {
                name: "Poisson accepts a count of 2",
                likelihood: BayesLikelihood::PoissonLog,
                x: vec![1.0, 1.0],
                y: vec![0.0, 2.0],
                weights: None,
                ok: true,
            },
            Case {
                name: "Poisson negative outcome",
                likelihood: BayesLikelihood::PoissonLog,
                x: vec![1.0, 1.0],
                y: vec![1.0, -1.0],
                weights: None,
                ok: false,
            },
            Case {
                name: "zero weight beside positive mass",
                likelihood: BayesLikelihood::BernoulliLogit,
                x: vec![1.0; 3],
                y: vec![0.0, 1.0, 0.0],
                weights: Some(vec![1.0, 0.0, 1.0]),
                ok: true,
            },
            Case {
                name: "negative weight",
                likelihood: BayesLikelihood::BernoulliLogit,
                x: vec![1.0; 3],
                y: vec![0.0, 1.0, 0.0],
                weights: Some(vec![1.0, -0.1, 1.0]),
                ok: false,
            },
            Case {
                name: "all weights zero",
                likelihood: BayesLikelihood::BernoulliLogit,
                x: vec![1.0; 3],
                y: vec![0.0, 1.0, 0.0],
                weights: Some(vec![0.0; 3]),
                ok: false,
            },
        ];
        for case in cases {
            let design = BayesDesignRef {
                x_colmajor: &case.x,
                nrows: case.y.len(),
                ncols: 1,
                y: &case.y,
                weights: case.weights.as_deref(),
                offsets: None,
            };
            assert_eq!(validate_design(case.likelihood, design).is_ok(), case.ok, "{}", case.name);
        }
    }
}
