//! The simulation smoother: joint posterior draws of states and disturbances.
//!
//! By the mean-correction method: simulate an unconditional zero-mean path
//! `(alpha+, y+)` from the model with the same observation pattern, smooth `y+`, and return
//! `alpha+ - E[alpha+ | y+] + E[alpha | y]`; the same for the disturbances. The covariance
//! recursion depends only on which scalars are observed, so the gains of the one forward pass
//! on the data serve every draw and a draw costs `O(T n^2)`.
//!
//! Draw `i` is seeded from `(seed, i)` alone, so it is the same whatever number of draws is
//! requested. Each draw satisfies `z' alpha + d + eta = y` exactly (up to rounding) at every
//! observed scalar that carried information, because both the data and the simulated data
//! satisfy the observation equation at their conditional means. At an observed scalar skipped
//! as determined by the model and consistent with it, the draw reproduces `y` to within the
//! residual tolerance of [`super::filter::ScalarConflict`]; a scalar the data contradict is
//! not reproduced and is reported by [`super::filter::filter`] and [`super::smoother::smooth`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext, mix64};
use antecedent_kernels::standard_normal;

use super::budget::{
    admit, backward_work, check_cancelled, draw_work, f64_bytes, forward_work, tape_bytes,
};
use super::dense::{matvec_t, numerical, psd_factor};
use super::design::{ObservationDesign, Observations};
use super::filter::{FilterOptions, Forward, Tape, run_forward};
use super::model::StateSpaceModel;
use super::replay::DisturbanceSet;
use super::system::System;
use crate::error::ModelError;

/// The disturbance means given the innovations `v` (one per tape scalar): the backward `r`
/// recursion only. `prior_mean` is the initial mean added to `P0 r_0` (the model's `a0` for
/// the data, `None` for a zero-mean simulated path).
pub(super) fn smooth_means(
    sys: &System<'_>,
    tape: &Tape,
    v: &[f64],
    prior_mean: Option<&[f64]>,
    ctx: &ExecutionContext,
) -> Result<DisturbanceSet, ModelError> {
    let (n, nb, r, horizon) = (sys.n, sys.nb, sys.r, sys.horizon);
    let q = sys.model.state_cov();
    let mut rv = vec![0.0; n];
    let mut scratch = vec![0.0; n];
    let mut transition = vec![0.0; n * n];
    let mut rtr = vec![0.0; r];
    let mut shocks = vec![0.0; horizon * r];
    let mut eta = vec![0.0; sys.design.n_rows()];
    for t in (0..horizon).rev() {
        check_cancelled(ctx)?;
        for k in 0..r {
            let mut sum = 0.0;
            for i in 0..n {
                sum += sys.rmat[i * r + k] * rv[i];
            }
            rtr[k] = sum;
        }
        for k in 0..r {
            let mut sum = 0.0;
            for l in 0..r {
                sum += q[k * r + l] * rtr[l];
            }
            shocks[t * r + k] = sum;
        }
        if t + 1 < horizon {
            sys.fill_transition(t, &mut transition);
            matvec_t(&transition, n, n, &rv, &mut scratch);
            rv.copy_from_slice(&scratch);
        }
        for si in tape.range(t).rev() {
            let scalar = &tape.scalars[si];
            if !scalar.used {
                continue;
            }
            let row = sys.design.row(scalar.row);
            let gain = &tape.gains[scalar.gain..scalar.gain + n];
            let mut kr = 0.0;
            for i in 0..n {
                kr += gain[i] * rv[i];
            }
            let u = v[si] / scalar.f - kr;
            eta[scalar.row] = row.variance * u;
            for &(c, zc) in &row.z {
                rv[c] += zc * u;
            }
        }
    }
    let initial: Vec<f64> = (0..nb)
        .map(|i| {
            let mut value = prior_mean.map_or(0.0, |a| a[i]);
            for j in 0..n {
                value += sys.p0[i * n + j] * rv[j];
            }
            value
        })
        .collect();
    Ok(DisturbanceSet::from_parts(initial, shocks, eta))
}

/// Draw `n_draws` joint posterior disturbance sets given the data.
///
/// Each set replays through [`super::replay::replay`] to a state path and an observation path.
///
/// # Errors
/// As [`super::filter::filter`]; [`ModelError::Numerical`] when `Q` or `P0` cannot be
/// factored.
#[allow(
    clippy::too_many_lines,
    reason = "planning, the shared forward pass and the per-draw loop are one procedure"
)]
pub fn simulation_smoother(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    obs: &Observations,
    options: &FilterOptions,
    n_draws: usize,
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<Vec<DisturbanceSet>, ModelError> {
    let tol = options.checked_tolerance()?;
    obs.check_against(design)?;
    let sys = System::new(model, design, ctx)?;
    let (n, nb, r, horizon) = (sys.n, sys.nb, sys.r, sys.horizon);
    let rows = design.n_rows();
    let nnz = design.loading_nnz();
    let draw_cells = nb as u128 + (horizon as u128) * (r as u128) + rows as u128;
    let work = forward_work(n, r, horizon, rows, nnz)
        .saturating_add(backward_work(n, nb, 1, rows))
        .saturating_add(draw_work(n, r, horizon, rows, nnz, n_draws.saturating_add(1)));
    let bytes = tape_bytes(n, rows)
        .saturating_add(f64_bytes(8 * (n as u128) * (n as u128)))
        .saturating_add(f64_bytes(draw_cells.saturating_mul(n_draws as u128 + 4)));
    let _lease = admit(ctx, work, bytes)?;

    let l0 = psd_factor(model.initial_cov(), nb)
        .ok_or_else(|| numerical("initial covariance P0 cannot be factored".into()))?;
    let lq = psd_factor(model.state_cov(), r)
        .ok_or_else(|| numerical("state covariance Q cannot be factored".into()))?;

    let mut forward = Forward::new(0, 0, false);
    let mut a = sys.a0.clone();
    let mut p = sys.p0.clone();
    run_forward(&sys, obs, tol, ctx, 0..horizon, &mut a, &mut p, &mut forward)?;
    let tape = &forward.tape;
    let actual_v: Vec<f64> = tape.scalars.iter().map(|s| s.v).collect();
    let actual = smooth_means(&sys, tape, &actual_v, Some(&sys.a0[..nb]), ctx)?;

    let mut transition = vec![0.0; n * n];
    let mut x = vec![0.0; n];
    let mut next = vec![0.0; n];
    let mut eps = vec![0.0; horizon * r];
    let mut eta = vec![0.0; rows];
    let mut z_initial = vec![0.0; nb];
    let mut z_shock = vec![0.0; r];
    let mut alpha0 = vec![0.0; nb];
    let mut y_plus: Vec<f64> = Vec::with_capacity(tape.scalars.len());
    let mut v_plus: Vec<f64> = Vec::with_capacity(tape.scalars.len());
    let mut draws = Vec::with_capacity(n_draws);
    for draw in 0..n_draws {
        check_cancelled(ctx)?;
        let mut rng = CausalRng::from_seed(mix64(mix64(seed) ^ (draw as u64).wrapping_add(1)));
        for slot in &mut z_initial {
            *slot = standard_normal(&mut rng);
        }
        for i in 0..nb {
            let mut value = 0.0;
            for j in 0..=i {
                value += l0[i * nb + j] * z_initial[j];
            }
            alpha0[i] = value;
        }
        for t in 0..horizon {
            for slot in &mut z_shock {
                *slot = standard_normal(&mut rng);
            }
            for k in 0..r {
                let mut value = 0.0;
                for l in 0..=k {
                    value += lq[k * r + l] * z_shock[l];
                }
                eps[t * r + k] = value;
            }
        }
        for (j, slot) in eta.iter_mut().enumerate() {
            *slot = design.row_variance(j).sqrt() * standard_normal(&mut rng);
        }

        // The unconditional zero-mean path and its observed data.
        x.fill(0.0);
        x[..nb].copy_from_slice(&alpha0);
        y_plus.clear();
        for t in 0..horizon {
            for si in tape.range(t) {
                let row = sys.design.row(tape.scalars[si].row);
                let mut value = eta[tape.scalars[si].row];
                for &(c, zc) in &row.z {
                    value += zc * x[c];
                }
                y_plus.push(value);
            }
            if t + 1 < horizon {
                sys.fill_transition(t, &mut transition);
                for i in 0..n {
                    let mut value = 0.0;
                    for j in 0..n {
                        value += transition[i * n + j] * x[j];
                    }
                    for k in 0..r {
                        value += sys.rmat[i * r + k] * eps[t * r + k];
                    }
                    next[i] = value;
                }
                x.copy_from_slice(&next);
            }
        }

        // Its innovations, by the stored gains.
        x.fill(0.0);
        v_plus.clear();
        for t in 0..horizon {
            for si in tape.range(t) {
                let scalar = &tape.scalars[si];
                let row = sys.design.row(scalar.row);
                let mut predicted = 0.0;
                for &(c, zc) in &row.z {
                    predicted += zc * x[c];
                }
                let v = y_plus[si] - predicted;
                v_plus.push(v);
                if scalar.used {
                    let gain = &tape.gains[scalar.gain..scalar.gain + n];
                    for i in 0..n {
                        x[i] += gain[i] * v;
                    }
                }
            }
            if t + 1 < horizon {
                sys.fill_transition(t, &mut transition);
                for i in 0..n {
                    let mut value = 0.0;
                    for j in 0..n {
                        value += transition[i * n + j] * x[j];
                    }
                    next[i] = value;
                }
                x.copy_from_slice(&next);
            }
        }
        let plus = smooth_means(&sys, tape, &v_plus, None, ctx)?;

        let initial: Vec<f64> = (0..nb)
            .map(|i| alpha0[i] - plus.initial_state()[i] + actual.initial_state()[i])
            .collect();
        let shocks: Vec<f64> = (0..horizon * r)
            .map(|i| eps[i] - plus.state_shocks()[i] + actual.state_shocks()[i])
            .collect();
        let noise: Vec<f64> = (0..rows)
            .map(|j| eta[j] - plus.observation_noise()[j] + actual.observation_noise()[j])
            .collect();
        draws.push(DisturbanceSet::from_parts(initial, shocks, noise));
    }
    Ok(draws)
}
