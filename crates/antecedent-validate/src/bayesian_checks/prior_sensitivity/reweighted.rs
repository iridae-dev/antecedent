//! Draw reuse for a local Gaussian coefficient-prior sensitivity grid.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_estimate::{
    BayesianBackendKind, BayesianGCompWorkspace, BayesianGComputationAte, CausalPosterior,
    PreparedBayesianProblem,
};
use antecedent_identify::IdentificationStatus;
use antecedent_prob::PosteriorQuantityKind;

use super::{PriorSensitivity, scale_coefficient_variances};
use crate::error::ValidationError;

const MIN_DRAWS: usize = 100;
const MIN_ESS_FRACTION: f64 = 0.5;
const MAX_NORMALIZED_WEIGHT: f64 = 0.05;

/// How one point of an opt-in prior sensitivity grid was evaluated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PriorDrawReuse {
    /// The unperturbed fit, evaluated on exactly the original refit path.
    Base,
    /// The posterior was approximated by self-normalized importance sampling.
    Reweighted {
        /// Kish effective sample size of the importance weights.
        effective_draws: f64,
        /// Largest normalized importance weight.
        max_weight: f64,
    },
    /// A complete refit was used because the perturbation or its weights fell outside
    /// the draw-reuse policy.
    Refit,
}

/// An effect summary at one coefficient-prior variance multiplier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PriorDrawReusePoint {
    /// Multiplier applied to the coefficient variances.
    pub multiplier: f64,
    /// Posterior effect mean.
    pub mean: f64,
    /// Lower equal-tail endpoint at probability 0.025.
    pub lower: f64,
    /// Upper equal-tail endpoint at probability 0.975.
    pub upper: f64,
    /// Evaluation method and, for an approximation, its weight diagnostics.
    pub method: PriorDrawReuse,
}

impl PriorSensitivity {
    /// Evaluate a resolved variance grid with opt-in reuse of independent conjugate draws.
    ///
    /// The likelihood and residual-variance prior are held fixed. This pilot admits
    /// the native conjugate Gaussian backend with an explicit diagonal Gaussian coefficient
    /// prior. It uses exact conditional prior density ratios and self-normalized importance
    /// weights for nearby multipliers. Points outside the local range and points with
    /// concentrated weights use the original refit. The unperturbed point is exact.
    ///
    /// Returned values are summaries of a sensitivity analysis. There is no reweighted
    /// posterior artifact or inference admission based on the weights.
    ///
    /// # Errors
    ///
    /// An incompatible backend or prior, invalid grid, cancelled run, insufficient
    /// execution memory, or failure of a required fit.
    #[allow(
        clippy::too_many_lines,
        reason = "keeps the base fit, reweighting admission and exact-refit fallback together"
    )]
    pub fn evaluate_with_draw_reuse(
        &self,
        estimator: &BayesianGComputationAte,
        problem: &PreparedBayesianProblem,
        identification: IdentificationStatus,
        workspace: &mut BayesianGCompWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<Vec<PriorDrawReusePoint>, ValidationError> {
        let prior = estimator.prior.as_ref().ok_or(ValidationError::NotApplicable {
            message: "draw reuse requires the explicit prior in force",
        })?;
        let coefficients = prior.gaussian_coefficients().ok_or(ValidationError::NotApplicable {
            message: "draw reuse requires a Gaussian coefficient prior",
        })?;
        if estimator.backend != BayesianBackendKind::ConjugateGaussian
            || coefficients.mean.len() != problem.design.ncols
            || coefficients.variance.len() != problem.design.ncols
            || prior.coefficient_correlation().is_some()
            || prior.absolute_coefficient_scale().is_some()
            || !self.scales.is_empty()
            || !self.alphas.is_empty()
        {
            return Err(ValidationError::NotApplicable {
                message: "draw reuse requires conjugate Gaussian regression, a diagonal conjugate prior and a resolved variance grid",
            });
        }
        let grid = &self.variance_multipliers;
        if grid.is_empty() || grid.iter().any(|m| !m.is_finite() || *m <= 0.0) {
            return Err(ValidationError::NotApplicable {
                message: "draw reuse requires a nonempty grid of finite positive variance multipliers",
            });
        }
        let refit =
            BayesianGComputationAte { n_draws: estimator.n_draws.min(200), ..estimator.clone() };
        let scratch_bytes = grid
            .len()
            .checked_mul(size_of::<PriorDrawReusePoint>())
            .and_then(|points| {
                // The refit draw count has already been capped at 200.
                let draws = refit.n_draws * (2 * size_of::<f64>() + size_of::<usize>());
                points.checked_add(draws)
            })
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| ValidationError::Resource {
                message: "prior sensitivity draw-reuse workspace size overflow".into(),
            })?;
        if ctx.cancellation.is_cancelled() {
            return Err(ValidationError::Cancelled);
        }
        // Preflight these locally sized buffers against the execution ceiling. Each fit
        // acquires its own admission, so holding a parent-independent lease here could
        // leave a nested fit waiting for bytes retained by this call.
        if ctx.memory_limit_bytes().is_some_and(|limit| scratch_bytes > limit) {
            return Err(ValidationError::Resource {
                message: format!(
                    "prior sensitivity draw-reuse workspace needs {scratch_bytes} bytes"
                ),
            });
        }
        let base = if grid.contains(&1.0) {
            Some(refit.fit(problem, identification, workspace, ctx)?)
        } else if refit.n_draws >= MIN_DRAWS && grid.iter().copied().any(local_multiplier) {
            // Here the base fit is only an optimization. If it fails, execute the requested
            // perturbations on the original refit path.
            let base = refit.fit(problem, identification, workspace, ctx).ok();
            if ctx.cancellation.is_cancelled() {
                return Err(ValidationError::Cancelled);
            }
            base
        } else {
            None
        };
        let sample = base.as_ref().and_then(|post| {
            let effect = post.draws.column(post.effect_column()?).ok()?;
            if effect.len() < MIN_DRAWS || effect.iter().any(|value| !value.is_finite()) {
                return None;
            }
            let variance = post
                .draws
                .schema
                .quantities
                .iter()
                .position(|q| matches!(q, PosteriorQuantityKind::ResidualVariance))?;
            let residual = post.draws.column(variance).ok()?;
            let mut distance = vec![0.0; effect.len()];
            for (index, (&mean, &var)) in
                coefficients.mean.iter().zip(coefficients.variance.iter()).enumerate()
            {
                let col = post.draws.schema.quantities.iter().position(|q| {
                    matches!(q, PosteriorQuantityKind::Coefficient {index: i, ..} if *i == index)
                })?;
                let draws = post.draws.column(col).ok()?;
                let standard_deviation = var.sqrt();
                for (value, coefficient) in distance.iter_mut().zip(draws) {
                    *value += ((coefficient - mean) / standard_deviation).powi(2);
                }
            }
            for (value, sigma2) in distance.iter_mut().zip(residual) {
                if !sigma2.is_finite() || *sigma2 <= 0.0 {
                    return None;
                }
                *value /= sigma2;
            }
            distance.iter().all(|value| value.is_finite()).then_some((effect, distance))
        });
        let mut points = Vec::with_capacity(grid.len());
        let mut weights = Vec::new();
        let mut order: Vec<_> =
            (0..sample.as_ref().map_or(0, |(effect, _)| effect.len())).collect();
        if let Some((effect, _)) = &sample {
            order.sort_unstable_by(|&left, &right| {
                effect[left].total_cmp(&effect[right]).then_with(|| left.cmp(&right))
            });
        }
        for &multiplier in grid.iter() {
            if ctx.cancellation.is_cancelled() {
                return Err(ValidationError::Cancelled);
            }
            if multiplier.to_bits() == 1.0_f64.to_bits()
                && let Some(base) = &base
            {
                points.push(exact_point(base, multiplier, PriorDrawReuse::Base)?);
                continue;
            }
            if local_multiplier(multiplier)
                && let Some((effect, distance)) = &sample
                && coefficients.variance.iter().all(|variance| {
                    let scaled = variance * multiplier;
                    scaled > 0.0 && scaled.is_finite() && scaled.recip().is_finite()
                })
                && let Some(point) =
                    weighted_point(multiplier, effect, distance, &order, &mut weights)
            {
                points.push(point);
                continue;
            }
            let perturbed = BayesianGComputationAte {
                prior: Some(scale_coefficient_variances(prior, multiplier)?),
                ..refit.clone()
            };
            let post = perturbed.fit(problem, identification, workspace, ctx)?;
            points.push(exact_point(&post, multiplier, PriorDrawReuse::Refit)?);
        }
        Ok(points)
    }
}

fn local_multiplier(multiplier: f64) -> bool {
    // Staying strictly below two also keeps the squared Gaussian density ratio times
    // the base prior proportional to a proper Gaussian conditional prior.
    (0.5..=1.5).contains(&multiplier)
}

fn exact_point(
    post: &CausalPosterior,
    multiplier: f64,
    method: PriorDrawReuse,
) -> Result<PriorDrawReusePoint, ValidationError> {
    let col = post.effect_column().ok_or(ValidationError::NotApplicable {
        message: "prior draw reuse requires a scalar effect column",
    })?;
    Ok(PriorDrawReusePoint {
        multiplier,
        mean: post.summaries.mean[col],
        lower: post.summaries.q025[col],
        upper: post.summaries.q975[col],
        method,
    })
}

fn weighted_point(
    multiplier: f64,
    effect: &[f64],
    distance: &[f64],
    order: &[usize],
    weights: &mut Vec<f64>,
) -> Option<PriorDrawReusePoint> {
    // Log ratio up to the determinant factor, constant across all draws at this multiplier.
    let slope = 0.5 * (1.0 - multiplier.recip());
    let max = distance.iter().map(|distance| slope * distance).fold(f64::NEG_INFINITY, f64::max);
    weights.clear();
    weights.extend(distance.iter().map(|distance| (slope * distance - max).exp()));
    let sum = weights.iter().sum::<f64>();
    let effective_draws = sum * sum / weights.iter().map(|weight| weight * weight).sum::<f64>();
    let max_weight = sum.recip();
    if !(effective_draws >= MIN_ESS_FRACTION * effect.len() as f64
        && max_weight <= MAX_NORMALIZED_WEIGHT)
    {
        return None;
    }
    let mean: f64 =
        effect.iter().zip(weights.iter()).map(|(value, weight)| value * (weight / sum)).sum();
    let mut lower = None;
    let mut cumulative = 0.0;
    for &index in order {
        cumulative += weights[index];
        if cumulative >= 0.025 * sum && lower.is_none() {
            lower = Some(effect[index]);
        }
        if cumulative >= 0.975 * sum && mean.is_finite() {
            return Some(PriorDrawReusePoint {
                multiplier,
                mean,
                lower: lower?,
                upper: effect[index],
                method: PriorDrawReuse::Reweighted { effective_draws, max_weight },
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Instant};

    use antecedent_estimate::{OverlapPolicy, SerialDependence};
    use antecedent_prob::{GaussianCoefficientPrior, PriorSet, PriorSpec};
    use antecedent_stats::CompiledDesign;

    use super::*;

    const IDENTIFIED: IdentificationStatus = IdentificationStatus::NonparametricallyIdentified;

    fn fixture(n: usize) -> (BayesianGComputationAte, PreparedBayesianProblem) {
        let treatment: Vec<_> = (0..n).map(|row| if row % 2 == 0 { -1.0 } else { 1.0 }).collect();
        let outcome: Vec<_> = treatment.iter().map(|t| 2.0 * t).collect();
        let design = CompiledDesign::linear_adjustment(&treatment, &[], &outcome, &[]).unwrap();
        let problem = PreparedBayesianProblem {
            target_moments: None,
            design,
            method: Arc::from("backdoor.adjustment"),
            adjustment_set: Arc::from([]),
            active: 1.0,
            control: -1.0,
            overlap: OverlapPolicy::ExplicitOverride,
            coef_names: None,
            unit_ids: None,
            serial_dependence: SerialDependence::Iid,
            preparation: None,
        };
        let mut prior = PriorSet::new();
        prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
            mean: Arc::from([0.0, 2.0]),
            variance: Arc::from([0.5, 0.1]),
        }));
        prior.push(PriorSpec::KnownResidualVariance(1.0));
        let estimator =
            BayesianGComputationAte::conjugate().with_n_draws(200).with_seed(91).with_prior(prior);
        (estimator, problem)
    }

    fn grid(points: impl Into<Arc<[f64]>>) -> PriorSensitivity {
        PriorSensitivity {
            variance_multipliers: points.into(),
            ..PriorSensitivity::standard_resolved_grid()
        }
    }

    #[test]
    fn exact_points_keep_refit_bits_and_local_points_meet_analytic_reference() {
        let (estimator, problem) = fixture(100);
        let grid = grid([0.1, 0.8, 1.0, 1.2, 4.0]);
        let context = ExecutionContext::for_tests(91);
        let actual = grid
            .evaluate_with_draw_reuse(
                &estimator,
                &problem,
                IDENTIFIED,
                &mut BayesianGCompWorkspace::default(),
                &context,
            )
            .unwrap();
        let (_, references) = grid
            .evaluate_resolved_prior(
                &estimator,
                &problem,
                IDENTIFIED,
                &mut BayesianGCompWorkspace::default(),
                &context,
            )
            .unwrap();

        for (point, reference) in actual.iter().zip(references) {
            match point.method {
                PriorDrawReuse::Base | PriorDrawReuse::Refit => {
                    let refit = exact_point(&reference, point.multiplier, point.method).unwrap();
                    assert_eq!(
                        [point.mean, point.lower, point.upper].map(f64::to_bits),
                        [refit.mean, refit.lower, refit.upper].map(f64::to_bits)
                    );
                    assert_eq!(
                        point.method,
                        if point.multiplier.to_bits() == 1.0_f64.to_bits() {
                            PriorDrawReuse::Base
                        } else {
                            PriorDrawReuse::Refit
                        }
                    );
                }
                PriorDrawReuse::Reweighted { effective_draws, max_weight } => {
                    assert!([0.8, 1.2].contains(&point.multiplier));
                    assert!(effective_draws >= 100.0 && max_weight <= 0.05);
                    let half_width =
                        1.959_963_984_540_054 * 2.0 / (100.0 + 10.0 / point.multiplier).sqrt();
                    assert!((point.mean - 4.0).abs() < 0.05);
                    assert!((point.lower - (4.0 - half_width)).abs() < 0.10);
                    assert!((point.upper - (4.0 + half_width)).abs() < 0.10);
                }
            }
        }
        assert_eq!(
            actual
                .iter()
                .filter(|point| matches!(point.method, PriorDrawReuse::Reweighted { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn a_variance_rescaling_that_overflows_uses_the_original_refit_refusal() {
        let (mut estimator, problem) = fixture(100);
        let prior = estimator.prior.as_mut().unwrap();
        let PriorSpec::GaussianCoefficients(coefficients) = &mut prior.specs[0] else {
            panic!("expected a Gaussian coefficient prior");
        };
        coefficients.variance = Arc::from([f64::MAX * 0.9, 0.1]);
        let ctx = ExecutionContext::for_tests(91);
        estimator.fit(&problem, IDENTIFIED, &mut BayesianGCompWorkspace::default(), &ctx).unwrap();
        let error = grid([1.5])
            .evaluate_with_draw_reuse(
                &estimator,
                &problem,
                IDENTIFIED,
                &mut BayesianGCompWorkspace::default(),
                &ctx,
            )
            .unwrap_err();
        assert!(error.to_string().contains("variance must be finite"), "{error}");
    }

    #[test]
    fn a_failed_optional_base_fit_preserves_requested_refits() {
        let (mut estimator, mut problem) = fixture(100);
        let prior = estimator.prior.as_mut().unwrap();
        let PriorSpec::GaussianCoefficients(coefficients) = &mut prior.specs[0] else {
            panic!("expected a Gaussian coefficient prior");
        };
        coefficients.variance = Arc::from([2.0e12, 2.0e12]);
        // Collinear columns need prior precision. The base is beyond the numerical
        // solve limit, while halving the prior variance makes the requested fit feasible.
        let matrix = Arc::make_mut(&mut problem.design.matrix);
        let (intercept, treatment) = matrix.split_at_mut(100);
        intercept.copy_from_slice(treatment);
        let ctx = ExecutionContext::for_tests(91);
        let mut workspace = BayesianGCompWorkspace::default();
        let actual = grid([0.5])
            .evaluate_with_draw_reuse(&estimator, &problem, IDENTIFIED, &mut workspace, &ctx)
            .unwrap();
        assert_eq!(actual[0].method, PriorDrawReuse::Refit);
        assert!(
            grid([0.5, 1.0])
                .evaluate_with_draw_reuse(&estimator, &problem, IDENTIFIED, &mut workspace, &ctx)
                .is_err()
        );
    }

    #[test]
    fn concentrated_weights_fail_the_reuse_gate() {
        let effect = vec![1.0; 200];
        let mut distance = vec![0.0; 200];
        distance[0] = 100.0;
        let order: Vec<_> = (0..effect.len()).collect();
        assert!(weighted_point(1.2, &effect, &distance, &order, &mut Vec::new()).is_none());
    }

    #[test]
    #[ignore = "timing harness for the release prior grid comparison"]
    fn measure_local_grid() {
        let (estimator, problem) = fixture(20_000);
        let grid = grid((0..21).map(|i| 0.8 + f64::from(i) * 0.02).collect::<Vec<_>>());
        let context = ExecutionContext::for_tests(91);
        let mut exact = Vec::new();
        let mut reuse = Vec::new();
        let mut exact_workspace = BayesianGCompWorkspace::default();
        let mut reuse_workspace = BayesianGCompWorkspace::default();
        for pass in 0..8 {
            let mut measure = |fast| {
                let start = Instant::now();
                if fast {
                    let points = grid
                        .evaluate_with_draw_reuse(
                            &estimator,
                            &problem,
                            IDENTIFIED,
                            &mut reuse_workspace,
                            &context,
                        )
                        .unwrap();
                    assert!(points.iter().all(|point| point.method != PriorDrawReuse::Refit));
                    std::hint::black_box(points);
                } else {
                    std::hint::black_box(
                        grid.evaluate_resolved_prior(
                            &estimator,
                            &problem,
                            IDENTIFIED,
                            &mut exact_workspace,
                            &context,
                        )
                        .unwrap(),
                    );
                }
                if pass != 0 {
                    let times = if fast { &mut reuse } else { &mut exact };
                    times.push(start.elapsed());
                }
            };
            measure(pass % 2 == 0);
            measure(pass % 2 != 0);
        }
        reuse.sort_unstable();
        exact.sort_unstable();
        eprintln!(
            "21 grid points, 20,000 rows, 200 draws: refits {:?}, reuse {:?}",
            exact[3], reuse[3]
        );
    }
}
