// SPDX-License-Identifier: MIT OR Apache-2.0
//! Likelihood fitting of deterministic nonlinear ODE feedback using analytic
//! forward sensitivities. Independent trajectories have explicit fixed initial
//! conditions and known independent Gaussian measurement variances. This is
//! not an SDE/process-noise estimator, nor nonparametric identification.

use crate::cyclic_likelihood::invalid_equilibrium_input as invalid;
use antecedent_core::ExecutionContext;
use antecedent_model::{
    continuous_cyclic::{OdeParameter, OdePolicy, OdeSystem, TimedClamp},
    nonlinear_equilibrium::EquilibriumError,
};
use serde::{Deserialize, Serialize};

/// One independently observed trajectory with a fixed initial state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdeObservation {
    /// State at the first observation time, not estimated from later data.
    pub initial: Vec<f64>,
    /// Strictly increasing times; at least one time after the initial time.
    pub times: Vec<f64>,
    /// Measurements at every time/state coordinate.
    pub values: Vec<Vec<f64>>,
    /// Known positive measurement variance per state coordinate.
    pub variances: Vec<f64>,
    /// Prespecified time-indexed mechanism replacements.
    pub schedule: Vec<TimedClamp>,
}

/// Local gradient-ascent policy; integration policy is specified separately.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdeFitPolicy {
    /// Initial backtracking learning rate per iteration.
    pub learning_rate: f64,
    /// Largest absolute score component accepted at convergence.
    pub score_tolerance: f64,
    /// Maximum likelihood/gradient iterations.
    pub max_iterations: usize,
}
impl Default for OdeFitPolicy {
    fn default() -> Self {
        Self { learning_rate: 0.1, score_tolerance: 1e-6, max_iterations: 1000 }
    }
}

/// A retained local fit attempt with numerical score diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OdeFit {
    /// Estimated drift mechanisms.
    pub model: OdeSystem,
    /// Complete Gaussian measurement log likelihood.
    pub log_likelihood: f64,
    /// Actual gradient iterations.
    pub iterations: usize,
    /// Final maximum absolute score component.
    pub score_norm: f64,
    /// Score tolerance was reached; no global optimality/calibration is implied.
    pub converged: bool,
}

pub(crate) fn bind(template: &OdeSystem, parameters: &[OdeParameter], values: &[f64]) -> OdeSystem {
    let mut model = template.clone();
    for (&parameter, &value) in parameters.iter().zip(values) {
        match parameter {
            OdeParameter::ExpressionParameter { equation, parameter } => {
                model.equations[equation].parameters[parameter] = value;
            }
            OdeParameter::Intercept { equation } => model.equations[equation].intercept = value,
            OdeParameter::Weight { equation, parent } => {
                model.equations[equation].weights[parent] = value;
            }
            OdeParameter::Decay { equation } => model.decay[equation] = value,
        }
    }
    model
}
fn check_observation(observed: &OdeObservation, n: usize) -> Result<(), EquilibriumError> {
    if observed.times.len() < 2
        || observed.values.len() != observed.times.len()
        || observed.variances.len() != n
        || observed.values.iter().any(|row| row.len() != n || row.iter().any(|v| !v.is_finite()))
        || observed.variances.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid("ODE observation model shape/variance"));
    }
    Ok(())
}
/// The log likelihood of `likelihood_score` from the state trajectory alone, without the
/// forward sensitivities: the line search needs only the value of a trial point.
fn likelihood_value(
    model: &OdeSystem,
    data: &[OdeObservation],
    integration: OdePolicy,
    ctx: &ExecutionContext,
) -> Result<f64, EquilibriumError> {
    let n = model.equations.len();
    let mut likelihood = 0.0;
    for observed in data {
        check_observation(observed, n)?;
        let path = model.trajectory(
            &observed.initial,
            &observed.times,
            &observed.schedule,
            integration,
            ctx,
        )?;
        for t in 1..observed.times.len() {
            for i in 0..n {
                let residual = observed.values[t][i] - path.states[t][i];
                let variance = observed.variances[i];
                likelihood -= 0.5
                    * (residual * residual / variance
                        + (2.0 * std::f64::consts::PI * variance).ln());
            }
        }
    }
    if !likelihood.is_finite() {
        return Err(invalid("nonfinite ODE likelihood/score"));
    }
    Ok(likelihood)
}
pub(crate) fn likelihood_score(
    model: &OdeSystem,
    parameters: &[OdeParameter],
    data: &[OdeObservation],
    integration: OdePolicy,
    ctx: &ExecutionContext,
) -> Result<(f64, Vec<f64>), EquilibriumError> {
    let n = model.equations.len();
    let p = parameters.len();
    let mut likelihood = 0.0;
    let mut score = vec![0.0; p];
    for observed in data {
        check_observation(observed, n)?;
        let path = model.sensitivities(
            &observed.initial,
            &observed.times,
            &observed.schedule,
            parameters,
            integration,
            ctx,
        )?;
        // The first state is supplied exactly by design, so it is not reused as
        // a noisy observation in the measurement likelihood.
        for t in 1..observed.times.len() {
            for i in 0..n {
                let residual = observed.values[t][i] - path.trajectory.states[t][i];
                let variance = observed.variances[i];
                likelihood -= 0.5
                    * (residual * residual / variance
                        + (2.0 * std::f64::consts::PI * variance).ln());
                for (j, component) in score.iter_mut().enumerate() {
                    *component += residual * path.sensitivities[t][i * p + j] / variance;
                }
            }
        }
    }
    if !likelihood.is_finite() || score.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite ODE likelihood/score"));
    }
    Ok((likelihood, score))
}

/// Lease the coordinate-search state of `parameters` coordinates (values, steps and the
/// gradient/curvature scratch grow with the square of the count), so the parameter count is
/// bounded by the context's memory budget instead of a constant.
pub(crate) fn admit_parameters(
    ctx: &ExecutionContext,
    parameters: usize,
) -> Result<antecedent_core::execution::AdmissionLease, EquilibriumError> {
    let cells = parameters.saturating_mul(parameters.saturating_add(8));
    let bytes = u64::try_from(cells.saturating_mul(16)).unwrap_or(u64::MAX);
    ctx.acquire_admission(0, bytes).map_err(|e| EquilibriumError::Resource(e.to_string()))
}

/// Fit specified ODE drift parameters jointly across independent trajectories
/// using forward sensitivities and Armijo backtracking. The drift structure,
/// initial conditions, action schedule and observation variances remain fixed.
#[allow(
    clippy::too_many_lines,
    reason = "bounded sensitivity optimizer retains validation, line search and convergence facts in one pass"
)]
pub fn fit_ode_likelihood(
    template: &OdeSystem,
    parameters: &[OdeParameter],
    data: &[OdeObservation],
    integration: OdePolicy,
    policy: OdeFitPolicy,
    ctx: &ExecutionContext,
) -> Result<OdeFit, EquilibriumError> {
    template.validate()?;
    if data.is_empty()
        || parameters.is_empty()
        || !policy.learning_rate.is_finite()
        || policy.learning_rate <= 0.0
        || !policy.score_tolerance.is_finite()
        || policy.score_tolerance <= 0.0
        || policy.max_iterations == 0
    {
        return Err(invalid("ODE fit policy/data"));
    }
    let _lease = admit_parameters(ctx, parameters.len())?;
    // One iteration integrates the states and their sensitivities along every trajectory, for
    // the accepted point and for each backtracking trial.
    let states = template.equations.len().max(1) as u128;
    let observations: u128 = data.iter().map(|d| d.times.len().max(1) as u128).sum();
    let iteration_work = observations
        .saturating_mul(states)
        .saturating_mul(states.saturating_add(parameters.len() as u128));
    let mut meter = crate::cyclic_likelihood::FitMeter::new(ctx, "the ODE fit");
    // Validate coordinates before indexing into template arrays.
    let n = template.equations.len();
    for (j, &parameter) in parameters.iter().enumerate() {
        if parameters[..j].contains(&parameter) {
            return Err(invalid("duplicate ODE parameter"));
        }
        match parameter {
            OdeParameter::ExpressionParameter { equation, parameter }
                if template
                    .equations
                    .get(equation)
                    .and_then(|e| e.parameters.get(parameter))
                    .is_none() =>
            {
                return Err(invalid("ODE expression parameter"));
            }
            OdeParameter::Weight { equation, .. }
                if template.equations.get(equation).is_some_and(|e| e.expression.is_some()) =>
            {
                return Err(invalid("compositional mechanisms use expression parameters"));
            }
            OdeParameter::Intercept { equation } | OdeParameter::Decay { equation }
                if equation >= n =>
            {
                return Err(invalid("ODE parameter equation"));
            }
            OdeParameter::Weight { equation, parent } if equation >= n || parent >= n => {
                return Err(invalid("ODE parameter coefficient"));
            }
            _ => {}
        }
    }
    let mut values: Vec<_> = parameters
        .iter()
        .map(|parameter| match *parameter {
            OdeParameter::ExpressionParameter { equation, parameter } => {
                template.equations[equation].parameters[parameter]
            }
            OdeParameter::Intercept { equation } => template.equations[equation].intercept,
            OdeParameter::Weight { equation, parent } => {
                template.equations[equation].weights[parent]
            }
            OdeParameter::Decay { equation } => template.decay[equation],
        })
        .collect();
    let mut model = template.clone();
    let (mut likelihood, mut score) = likelihood_score(&model, parameters, data, integration, ctx)?;
    let mut iterations = 0;
    while iterations < policy.max_iterations {
        meter.charge(0)?;
        let norm = score.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if norm <= policy.score_tolerance {
            break;
        }
        meter.charge(iteration_work)?;
        iterations += 1;
        let mut rate = policy.learning_rate;
        let squared = score.iter().map(|v| v * v).sum::<f64>();
        let mut accepted = None;
        for _ in 0..40 {
            let next: Vec<_> = values.iter().zip(&score).map(|(v, g)| v + rate * g).collect();
            let candidate = bind(template, parameters, &next);
            // A trial point is judged on its value alone; the sensitivities are integrated
            // once, for the point that is accepted.
            let threshold = likelihood + 1e-4 * rate * squared;
            match likelihood_value(&candidate, data, integration, ctx) {
                Ok(ll) if ll >= threshold => {
                    match likelihood_score(&candidate, parameters, data, integration, ctx) {
                        Ok((ll, gradient)) if ll >= threshold => {
                            accepted = Some((next, candidate, ll, gradient));
                            break;
                        }
                        Err(EquilibriumError::Resource(message)) => {
                            return Err(EquilibriumError::Resource(message));
                        }
                        _ => {}
                    }
                }
                Err(EquilibriumError::Resource(message)) => {
                    return Err(EquilibriumError::Resource(message));
                }
                _ => {}
            }
            rate *= 0.5;
        }
        let Some((next, candidate, ll, gradient)) = accepted else {
            break;
        };
        values = next;
        model = candidate;
        likelihood = ll;
        score = gradient;
    }
    let score_norm = score.iter().map(|v| v.abs()).fold(0.0, f64::max);
    Ok(OdeFit {
        model,
        log_likelihood: likelihood,
        iterations,
        score_norm,
        converged: score_norm <= policy.score_tolerance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_model::nonlinear_equilibrium::{Activation, Equation};
    fn decay_fixture() -> (OdeSystem, Vec<OdeObservation>) {
        let template = OdeSystem {
            equations: vec![Equation {
                id: "drift".into(),
                intercept: 0.0,
                weights: vec![0.0],
                activation: Activation::Identity,
                expression: None,
                parameters: vec![],
            }],
            decay: vec![1.0],
        };
        let data: Vec<_> = (0..8)
            .map(|i| {
                let initial = 1.0 + f64::from(i) / 4.0;
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                OdeObservation {
                    initial: vec![initial],
                    times: vec![0.0, 0.5, 1.0],
                    values: vec![
                        vec![initial],
                        vec![initial * (-1.0_f64).exp() + 0.005 * sign],
                        vec![initial * (-2.0_f64).exp() - 0.005 * sign],
                    ],
                    variances: vec![0.01],
                    schedule: vec![],
                }
            })
            .collect();
        (template, data)
    }

    #[test]
    fn ode_sensitivity_fit_recovers_decay_from_noisy_independent_trajectories() {
        let (template, data) = decay_fixture();
        let parameters = [OdeParameter::Decay { equation: 0 }];
        let ctx = ExecutionContext::for_tests(0);
        let fit = fit_ode_likelihood(
            &template,
            &parameters,
            &data,
            // The score fit compares two numerical integrations in its line search.
            OdePolicy {
                absolute_tolerance: 1e-12,
                relative_tolerance: 1e-10,
                ..OdePolicy::default()
            },
            OdeFitPolicy { score_tolerance: 1e-5, ..Default::default() },
            &ctx,
        )
        .unwrap();
        assert!(fit.converged, "{fit:?}");
        assert!((fit.model.decay[0] - 2.0).abs() < 0.02);
    }

    #[test]
    fn an_iteration_bounded_ode_fit_reports_non_convergence() {
        let (template, data) = decay_fixture();
        let parameters = [OdeParameter::Decay { equation: 0 }];
        let ctx = ExecutionContext::for_tests(0);
        let bounded = fit_ode_likelihood(
            &template,
            &parameters,
            &data,
            OdePolicy::default(),
            OdeFitPolicy { score_tolerance: 1e-9, max_iterations: 1, ..Default::default() },
            &ctx,
        )
        .unwrap();
        assert!(
            !bounded.converged,
            "an iteration-bounded fit reports non-convergence: {bounded:?}"
        );
        assert_eq!(bounded.iterations, 1);
    }

    #[test]
    fn ode_value_only_likelihood_matches_the_likelihood_of_the_sensitivity_integration() {
        let (template, data) = decay_fixture();
        let parameters = [OdeParameter::Decay { equation: 0 }];
        let ctx = ExecutionContext::for_tests(0);
        for decay in [0.6, 1.0, 2.0, 3.5] {
            let model = bind(&template, &parameters, &[decay]);
            let (full, _) =
                likelihood_score(&model, &parameters, &data, OdePolicy::default(), &ctx).unwrap();
            let value = likelihood_value(&model, &data, OdePolicy::default(), &ctx).unwrap();
            assert!((full - value).abs() <= 1e-6 * full.abs(), "{decay}: {full} vs {value}");
        }
    }

    #[test]
    fn ode_likelihood_score_matches_a_finite_difference_of_the_likelihood() {
        let (template, data) = decay_fixture();
        let parameters = [OdeParameter::Decay { equation: 0 }];
        let ctx = ExecutionContext::for_tests(0);
        let (_, score) =
            likelihood_score(&template, &parameters, &data, OdePolicy::default(), &ctx).unwrap();
        let h = 1e-5;
        let high = bind(&template, &parameters, &[1.0 + h]);
        let low = bind(&template, &parameters, &[1.0 - h]);
        let finite_difference =
            (likelihood_score(&high, &parameters, &data, OdePolicy::default(), &ctx).unwrap().0
                - likelihood_score(&low, &parameters, &data, OdePolicy::default(), &ctx)
                    .unwrap()
                    .0)
                / (2.0 * h);
        assert!((score[0] - finite_difference).abs() < 1e-3);
    }
}

/// A stationary OU parameter coordinate; diffusion remains specified.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OuParameter {
    /// Continuous-time drift matrix entry.
    Drift {
        /// Row coordinate.
        row: usize,
        /// Column coordinate.
        column: usize,
    },
    /// Unintervened equilibrium center.
    Center {
        /// State coordinate.
        variable: usize,
    },
}

/// Conditional stationary OU likelihood fit; no structure-identification claim.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OuFit {
    /// Estimated continuous-time parameters with fixed diffusion.
    pub model: antecedent_model::continuous_cyclic::OrnsteinUhlenbeck,
    /// Joint likelihood under known sustained intervention regimes.
    pub log_likelihood: f64,
    /// Full coordinate sweeps used.
    pub sweeps: usize,
    /// Final coordinate displacement reached the declared tolerance.
    pub converged: bool,
}

/// Fit specified OU drift/center coordinates from independent stationary
/// replicates with known intervention regimes. Observational stationary data
/// need not identify every drift coordinate; numerical fit is not identification.
pub fn fit_ou_likelihood(
    template: &antecedent_model::continuous_cyclic::OrnsteinUhlenbeck,
    parameters: &[OuParameter],
    rows: &[antecedent_model::nonlinear_equilibrium::RegimeRow],
    options: crate::cyclic_likelihood::CyclicFitOptions,
    ctx: &ExecutionContext,
) -> Result<OuFit, EquilibriumError> {
    use crate::cyclic_likelihood::optimize_coordinates;
    template.stationary_log_likelihood(rows, ctx)?;
    let n = template.center.len();
    if rows.is_empty()
        || parameters.is_empty()
        || !options.initial_step.is_finite()
        || options.initial_step <= 0.0
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.0
        || options.tolerance >= options.initial_step
        || options.max_sweeps == 0
        || options.l1_penalty != 0.0
    {
        return Err(invalid("OU fit policy/data"));
    }
    let _lease = admit_parameters(ctx, parameters.len())?;
    let mut initial = Vec::new();
    for (j, &parameter) in parameters.iter().enumerate() {
        if parameters[..j].contains(&parameter) {
            return Err(invalid("duplicate OU parameter"));
        }
        initial.push(match parameter {
            OuParameter::Drift { row, column } if row < n && column < n => {
                template.drift[row * n + column]
            }
            OuParameter::Center { variable } if variable < n => template.center[variable],
            _ => return Err(invalid("OU parameter coordinate")),
        });
    }
    let bind = |values: &[f64]| {
        let mut model = template.clone();
        for (&p, &v) in parameters.iter().zip(values) {
            match p {
                OuParameter::Drift { row, column } => model.drift[row * n + column] = v,
                OuParameter::Center { variable } => model.center[variable] = v,
            }
        }
        model
    };
    let target = |values: &[f64]| match bind(values).stationary_log_likelihood(rows, ctx) {
        Ok(ll) => Ok(ll),
        Err(e @ EquilibriumError::Resource(_)) => Err(e),
        Err(_) => Ok(f64::NEG_INFINITY),
    };
    let evaluation_work = crate::cyclic_likelihood::evaluation_work(n, rows.len());
    let (values, _, sweeps, _, converged) =
        optimize_coordinates(initial, options, ctx, evaluation_work, target)?;
    let model = bind(&values);
    let log_likelihood = model.stationary_log_likelihood(rows, ctx)?;
    Ok(OuFit { model, log_likelihood, sweeps, converged })
}

#[cfg(test)]
mod ou_fit_tests {
    use super::*;
    use antecedent_model::{
        continuous_cyclic::OrnsteinUhlenbeck, nonlinear_equilibrium::RegimeRow,
    };
    fn stationary_scalar_fixture() -> (OrnsteinUhlenbeck, Vec<RegimeRow>, ExecutionContext) {
        let template =
            OrnsteinUhlenbeck { drift: vec![-1.0], center: vec![0.0], diffusion: vec![4.0] };
        let ctx = ExecutionContext::for_tests(77);
        let mut rng = ctx.rng.stream(783);
        let rows: Vec<_> = (0..800)
            .map(|_| RegimeRow {
                values: vec![0.5 + antecedent_kernels::standard_normal(&mut rng)],
                clamps: vec![],
            })
            .collect();
        (template, rows, ctx)
    }

    #[test]
    fn specified_diffusion_scalar_stationary_fit_recovers_drift_and_center() {
        let (template, rows, ctx) = stationary_scalar_fixture();
        let fit = fit_ou_likelihood(
            &template,
            &[OuParameter::Drift { row: 0, column: 0 }, OuParameter::Center { variable: 0 }],
            &rows,
            crate::cyclic_likelihood::CyclicFitOptions::default(),
            &ctx,
        )
        .unwrap();
        assert!(fit.converged);
        assert!((fit.model.drift[0] + 2.0).abs() < 0.3);
        assert!((fit.model.center[0] - 0.5).abs() < 0.12);
    }

    #[test]
    fn a_sweep_bounded_stationary_fit_reports_non_convergence() {
        let (template, rows, ctx) = stationary_scalar_fixture();
        let bounded = fit_ou_likelihood(
            &template,
            &[OuParameter::Drift { row: 0, column: 0 }, OuParameter::Center { variable: 0 }],
            &rows,
            crate::cyclic_likelihood::CyclicFitOptions {
                tolerance: 1e-12,
                max_sweeps: 1,
                ..Default::default()
            },
            &ctx,
        )
        .unwrap();
        assert!(!bounded.converged, "a sweep-bounded fit reports non-convergence: {bounded:?}");
    }
}
