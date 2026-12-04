// SPDX-License-Identifier: MIT OR Apache-2.0
//! The block of cyclic parameters whose conditional posterior is an exact normal.
//!
//! The free residual of a row is `z = a - M theta_B` when the coordinates `theta_B` enter the
//! mechanisms affinely, and the Jacobian determinant and contraction certificate of the row do
//! not read them. With the disturbance covariance `S` fixed and an independent normal prior of
//! standard deviation `prior_sd`, the conditional law of `theta_B` given every other sampled
//! coordinate is normal with precision `sum M' S^-1 M + I / prior_sd^2` and mean
//! `precision^-1 sum M' S^-1 a`. Which coordinates qualify is read from the mechanism structure
//! of the template (activation, expression, the rows' clamps), not from a list of names.

use crate::cyclic_likelihood::{CyclicParameter, apply_parameters};
use antecedent_kernels::cholesky_spd_into;
use antecedent_model::nonlinear_equilibrium::{Activation, EquilibriumModel, RegimeRow};

/// What one row contributes to the conditional: its free equations, the design `M` (free x
/// block, row-major) and `M' S^-1` (block x free, row-major) over those equations.
struct RowTerms {
    row: usize,
    free: Vec<usize>,
    design: Vec<f64>,
    weighted: Vec<f64>,
}

/// The conditionally conjugate block of a sampled parameter vector and its fixed precision.
pub(crate) struct ConjugateTerms {
    /// Ascending positions in the sampled parameter vector.
    pub(crate) indices: Vec<usize>,
    members: Vec<CyclicParameter>,
    rows: Vec<RowTerms>,
    /// Lower Cholesky factor of the conditional precision.
    precision_lower: Vec<f64>,
}

/// Solve `L x = b` in place.
fn forward(lower: &[f64], k: usize, b: &mut [f64]) {
    for i in 0..k {
        for j in 0..i {
            b[i] -= lower[i * k + j] * b[j];
        }
        b[i] /= lower[i * k + i];
    }
}

/// Solve `L' x = b` in place.
fn backward(lower: &[f64], k: usize, b: &mut [f64]) {
    for i in (0..k).rev() {
        for j in i + 1..k {
            b[i] -= lower[j * k + i] * b[j];
        }
        b[i] /= lower[i * k + i];
    }
}

/// Whether the coordinate enters every row's residual affinely, with a design that depends on
/// no other sampled coordinate, and never the row's Jacobian or contraction certificate.
fn conjugate(template: &EquilibriumModel, parameter: CyclicParameter, rows: &[RegimeRow]) -> bool {
    let clamped =
        |row: &RegimeRow, variable: usize| row.clamps.iter().any(|c| c.variable == variable);
    match parameter {
        // The intercept sits outside the activation and the expression: the residual is
        // affine in it and no derivative reads it.
        CyclicParameter::Intercept { equation } => equation < template.equations.len(),
        // An identity-activation coefficient is affine in the residual; it appears in a free
        // Jacobian only where its equation and its parent are both free.
        CyclicParameter::Weight { equation, parent } => {
            template.equations.get(equation).is_some_and(|e| {
                e.expression.is_none()
                    && e.activation == Activation::Identity
                    && rows.iter().all(|r| clamped(r, equation) || clamped(r, parent))
            })
        }
        CyclicParameter::ExpressionParameter { .. } => false,
    }
}

/// The conjugate block of `parameters` over `rows`, or `None` when no coordinate qualifies or the
/// precision is not positive definite.
pub(crate) fn detect(
    template: &EquilibriumModel,
    parameters: &[CyclicParameter],
    rows: &[RegimeRow],
    prior_sd: f64,
) -> Option<ConjugateTerms> {
    let indices: Vec<usize> = parameters
        .iter()
        .enumerate()
        .filter_map(|(at, &p)| conjugate(template, p, rows).then_some(at))
        .collect();
    if indices.is_empty() {
        return None;
    }
    let members: Vec<CyclicParameter> = indices.iter().map(|&at| parameters[at]).collect();
    let n = template.order();
    let b = members.len();
    let mut precision = vec![0.0; b * b];
    let mut terms = Vec::with_capacity(rows.len());
    for (at, row) in rows.iter().enumerate() {
        let free: Vec<usize> =
            (0..n).filter(|&i| !row.clamps.iter().any(|c| c.variable == i)).collect();
        let k = free.len();
        if k == 0 {
            continue;
        }
        let position = |variable: usize| free.iter().position(|&i| i == variable);
        let cov: Vec<f64> = free
            .iter()
            .flat_map(|&i| free.iter().map(move |&j| template.noise_covariance[i * n + j]))
            .collect();
        let mut lower = vec![0.0; k * k];
        cholesky_spd_into(&cov, k, &mut lower).ok()?;
        let mut design = vec![0.0; k * b];
        let mut weighted = vec![0.0; b * k];
        let mut solved = vec![vec![0.0; k]; b];
        for (c, member) in members.iter().enumerate() {
            let (variable, value) = match *member {
                CyclicParameter::Intercept { equation } => (equation, 1.0),
                CyclicParameter::Weight { equation, parent } => (equation, row.values[parent]),
                CyclicParameter::ExpressionParameter { .. } => return None,
            };
            if let Some(a) = position(variable) {
                design[a * b + c] = value;
            }
            let mut column: Vec<f64> = (0..k).map(|a| design[a * b + c]).collect();
            forward(&lower, k, &mut column);
            backward(&lower, k, &mut column);
            weighted[c * k..(c + 1) * k].copy_from_slice(&column);
            solved[c] = column;
        }
        for c in 0..b {
            for d in 0..b {
                precision[c * b + d] +=
                    (0..k).map(|a| design[a * b + c] * solved[d][a]).sum::<f64>();
            }
        }
        terms.push(RowTerms { row: at, free, design, weighted });
    }
    for c in 0..b {
        precision[c * b + c] += 1.0 / (prior_sd * prior_sd);
    }
    let mut precision_lower = vec![0.0; b * b];
    cholesky_spd_into(&precision, b, &mut precision_lower).ok()?;
    Some(ConjugateTerms { indices, members, rows: terms, precision_lower })
}

impl ConjugateTerms {
    /// One exact draw of the block given the other coordinates of `current` and one standard
    /// normal per block coordinate. `None` when the template cannot be evaluated.
    pub(crate) fn draw(
        &self,
        template: &EquilibriumModel,
        parameters: &[CyclicParameter],
        rows: &[RegimeRow],
        current: &[f64],
        z: &[f64],
    ) -> Option<Vec<f64>> {
        let b = self.indices.len();
        let model = apply_parameters(template, parameters, current).ok()?;
        let theta: Vec<f64> = self.indices.iter().map(|&at| current[at]).collect();
        let mut eta = vec![0.0; b];
        for terms in &self.rows {
            let row = &rows[terms.row];
            let k = terms.free.len();
            let mut a = vec![0.0; k];
            for (slot, &i) in terms.free.iter().enumerate() {
                let residual =
                    row.values[i] - model.equations[i].structural_value(&row.values).ok()?;
                let shift: f64 = (0..b).map(|c| terms.design[slot * b + c] * theta[c]).sum();
                a[slot] = residual + shift;
            }
            for c in 0..b {
                eta[c] += (0..k).map(|slot| terms.weighted[c * k + slot] * a[slot]).sum::<f64>();
            }
        }
        forward(&self.precision_lower, b, &mut eta);
        backward(&self.precision_lower, b, &mut eta);
        let mut noise = z.to_vec();
        backward(&self.precision_lower, b, &mut noise);
        let draw: Vec<f64> = eta.iter().zip(&noise).map(|(m, u)| m + u).collect();
        debug_assert_eq!(draw.len(), self.members.len());
        Some(draw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cyclic_likelihood::sample_cyclic_posterior;
    use antecedent_core::ExecutionContext;
    use antecedent_model::nonlinear_equilibrium::{Clamp, Equation};
    use antecedent_prob::metropolis::{MetropolisOptions, sample_metropolis_tuned};

    const NOISE_SD: f64 = 0.2;
    const PRIOR_SD: f64 = 1.0;

    fn equation(id: &str, weights: Vec<f64>) -> Equation {
        Equation {
            id: id.into(),
            intercept: 0.0,
            weights,
            activation: Activation::Identity,
            expression: None,
            parameters: vec![],
        }
    }

    /// `y = c + b t + e` with `t` clamped in every row: both the coefficient and the intercept
    /// are conditionally linear and never in a Jacobian.
    fn linear_fixture() -> (EquilibriumModel, Vec<RegimeRow>, Vec<(f64, f64)>) {
        let model = EquilibriumModel {
            equations: vec![equation("t", vec![0.0, 0.0]), equation("y", vec![0.0, 0.0])],
            noise_covariance: vec![1.0, 0.0, 0.0, NOISE_SD * NOISE_SD],
        };
        let mut rng = antecedent_core::RngFactory::from_seed(5).stream(9);
        let mut rows = Vec::new();
        let mut data = Vec::new();
        for i in 0..120 {
            let t = f64::from(i % 6) * 0.5 - 1.0;
            let y = 0.4 + 0.7 * t + NOISE_SD * antecedent_kernels::standard_normal(&mut rng);
            data.push((t, y));
            rows.push(RegimeRow {
                values: vec![t, y],
                clamps: vec![Clamp { variable: 0, value: t }],
            });
        }
        (model, rows, data)
    }

    fn parameters() -> Vec<CyclicParameter> {
        vec![
            CyclicParameter::Weight { equation: 1, parent: 0 },
            CyclicParameter::Intercept { equation: 1 },
        ]
    }

    /// The Gaussian linear model's posterior in closed form, from the data alone.
    fn closed_form(data: &[(f64, f64)]) -> ([f64; 2], [[f64; 2]; 2]) {
        let s2 = NOISE_SD * NOISE_SD;
        let (mut tt, mut t1, mut n, mut ty, mut y1) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(t, y) in data {
            tt += t * t;
            t1 += t;
            n += 1.0;
            ty += t * y;
            y1 += y;
        }
        let (a, b, d) =
            (tt / s2 + 1.0 / (PRIOR_SD * PRIOR_SD), t1 / s2, n / s2 + 1.0 / (PRIOR_SD * PRIOR_SD));
        let det = a * d - b * b;
        let cov = [[d / det, -b / det], [-b / det, a / det]];
        let (e0, e1) = (ty / s2, y1 / s2);
        ([cov[0][0] * e0 + cov[0][1] * e1, cov[1][0] * e0 + cov[1][1] * e1], cov)
    }

    #[test]
    fn the_detector_names_the_coordinates_that_never_enter_a_jacobian() {
        let (model, rows, _) = linear_fixture();
        let all = detect(&model, &parameters(), &rows, PRIOR_SD).expect("conjugate");
        assert_eq!(all.indices, vec![0, 1]);
        // A coefficient between two free variables is in the Jacobian: not conjugate.
        let feedback = EquilibriumModel {
            equations: vec![equation("a", vec![0.0, 0.3]), equation("b", vec![0.2, 0.0])],
            noise_covariance: vec![0.04, 0.0, 0.0, 0.04],
        };
        let observed = vec![RegimeRow { values: vec![0.1, 0.2], clamps: vec![] }];
        let mixed = [
            CyclicParameter::Weight { equation: 0, parent: 1 },
            CyclicParameter::Intercept { equation: 0 },
        ];
        let block = detect(&feedback, &mixed, &observed, PRIOR_SD).expect("intercept only");
        assert_eq!(block.indices, vec![1]);
        assert!(detect(&feedback, &mixed[..1], &observed, PRIOR_SD).is_none());
    }

    /// The conditional-conjugate sampler's draws have the closed-form posterior's mean and
    /// covariance, to the Monte Carlo error of independent draws.
    #[test]
    fn the_conjugate_draws_match_the_closed_form_posterior() {
        let (model, rows, data) = linear_fixture();
        let (mean, cov) = closed_form(&data);
        let ctx = ExecutionContext::for_tests(1);
        let options =
            MetropolisOptions { chains: 4, warmup: 200, draws: 3000, proposal_scale: 0.1 };
        let posterior =
            sample_cyclic_posterior(&model, &parameters(), &rows, PRIOR_SD, options, &ctx)
                .expect("samples");
        assert!(posterior.diagnostics_pass);
        let n = posterior.samples.len() as f64;
        for c in 0..2 {
            let m = posterior.samples.iter().map(|d| d[c]).sum::<f64>() / n;
            let v = posterior.samples.iter().map(|d| (d[c] - m).powi(2)).sum::<f64>() / (n - 1.0);
            let sd = cov[c][c].sqrt();
            assert!((m - mean[c]).abs() < 6.0 * sd / n.sqrt(), "mean {c}: {m} vs {}", mean[c]);
            assert!((v / cov[c][c] - 1.0).abs() < 0.08, "variance {c}: {v} vs {}", cov[c][c]);
        }
        let covariance =
            posterior.samples.iter().map(|d| (d[0] - mean[0]) * (d[1] - mean[1])).sum::<f64>() / n;
        let scale = (cov[0][0] * cov[1][1]).sqrt();
        assert!((covariance - cov[0][1]).abs() < 0.08 * scale, "covariance {covariance}");
    }

    /// A model with no conjugate coordinate takes the unchanged Metropolis path: its draws are
    /// bit-identical to the reference sampler run on the unplanned density.
    #[test]
    fn a_posterior_without_a_conjugate_coordinate_equals_the_reference_sampler_bit_for_bit() {
        use crate::cyclic_likelihood::with_parameters;
        use antecedent_model::nonlinear_equilibrium::EquilibriumError;
        let template = EquilibriumModel {
            equations: vec![equation("a", vec![0.0, 0.0]), equation("b", vec![0.2, 0.0])],
            noise_covariance: vec![0.04, 0.0, 0.0, 0.04],
        };
        let mut rng = antecedent_core::RngFactory::from_seed(21).stream(3);
        let rows: Vec<RegimeRow> = (0..150)
            .map(|_| {
                let ua = 0.2 * antecedent_kernels::standard_normal(&mut rng);
                let ub = 0.2 * antecedent_kernels::standard_normal(&mut rng);
                let a = (0.3 * ub + ua) / (1.0 - 0.3 * 0.2);
                RegimeRow { values: vec![a, 0.2 * a + ub], clamps: vec![] }
            })
            .collect();
        let parameters = [CyclicParameter::Weight { equation: 0, parent: 1 }];
        assert!(detect(&template, &parameters, &rows, PRIOR_SD).is_none());
        let ctx = ExecutionContext::for_tests(1);
        let options = MetropolisOptions { chains: 4, warmup: 300, draws: 400, proposal_scale: 0.1 };
        let planned =
            sample_cyclic_posterior(&template, &parameters, &rows, PRIOR_SD, options, &ctx)
                .expect("samples");
        let initial = [0.0];
        let reference =
            sample_metropolis_tuned(&initial, options.proposal_scale, options, &ctx, |values| {
                let Ok(m) = with_parameters(&template, &parameters, values) else {
                    return f64::NAN;
                };
                match m.log_likelihood(&rows, &ctx) {
                    Ok(ll) => ll - 0.5 * values.iter().map(|v| (v / PRIOR_SD).powi(2)).sum::<f64>(),
                    Err(EquilibriumError::Uncertified { .. } | EquilibriumError::Singular) => {
                        f64::NEG_INFINITY
                    }
                    Err(_) => f64::NAN,
                }
            })
            .expect("reference");
        let planned_bits: Vec<u64> =
            planned.samples.iter().flat_map(|d| d.iter().map(|v| v.to_bits())).collect();
        let reference_bits: Vec<u64> = reference.samples.iter().map(|v| v.to_bits()).collect();
        assert_eq!(planned_bits, reference_bits);
        assert_eq!(planned.accepted, reference.accepted);
    }
}
