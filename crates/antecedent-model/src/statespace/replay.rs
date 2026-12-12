//! Replay of one set of disturbances under an intervention overlay.
//!
//! A [`DisturbanceSet`] is the initial state, the state disturbances `eps_0 .. eps_{T-1}` and
//! the observation disturbances of every design row: the smoothed means or one posterior
//! draw. [`replay`] runs the state recursion forward from it, with the overlay applied, and
//! returns the state path and the observation path of every design row.
//!
//! # Overlay semantics
//!
//! Disturbances are held fixed across worlds; the overlay is the only difference.
//!
//! * **Fix** `do(alpha_t[k] = value)` at the declared periods `t`: after the transition into
//!   period `t` has produced the state, coordinate `k` is overwritten by `value`. The
//!   structural equation of `k` is replaced at those periods, so its previous value, the
//!   disturbance `eps_{t-1}` as it enters `k`, and its input are discarded for that period
//!   only. Other coordinates of the same period keep their own equations (including any
//!   disturbance shared with `k`). Every coordinate that depends on `k` through `T`, and
//!   every lag or accumulator state that reads it, sees the fixed value from the next
//!   transition on. After the last fixed period `k` follows its equation again from the
//!   intervened path.
//! * **Shift** of a state coordinate adds `delta` to the value the transition produced, then
//!   fixes (if any) overwrite it.
//! * **Input shift** adds `delta` to coordinate `k` of the deterministic input `c_t` of the
//!   transition from `t` to `t + 1`.
//! * **Offset replacement** sets the offset `d` of one design row.
//!
//! With an empty overlay the replay of a posterior draw returns the observed value at every
//! observed row, and the replay of the smoothed-mean set returns the smoothed state means.
//!
//! # Reproduction of the observed coordinates
//!
//! For an observed scalar that carried information the replay reproduces the observed value
//! exactly, up to rounding. An observed scalar the model already determines from the earlier
//! data was skipped by the filter; if its observed value agrees with the determined one to
//! within the residual tolerance of [`super::filter::ScalarConflict`] it is consistent and the
//! replay reproduces it to within that tolerance. A scalar the data contradict is not
//! reproduced: the replay returns the model's determined value, and the scalar is listed with
//! its residual by [`super::filter::FilterOutput::inconsistent_scalars`] and
//! [`super::smoother::SmootherOutput::inconsistent_scalars`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

use super::budget::{admit, check_cancelled, f64_bytes};
use super::dense::{numerical, shape};
use super::design::ObservationDesign;
use super::model::StateSpaceModel;
use super::system::System;
use crate::error::ModelError;

/// One set of disturbances: the initial base state, the state disturbances (`horizon x r`,
/// row-major) and the observation disturbance of every design row.
#[derive(Clone, Debug, PartialEq)]
pub struct DisturbanceSet {
    initial_state: Vec<f64>,
    state_shocks: Vec<f64>,
    observation_noise: Vec<f64>,
}

impl DisturbanceSet {
    /// A validated disturbance set.
    ///
    /// # Errors
    /// [`ModelError::Shape`] for a length that does not match the model and design;
    /// [`ModelError::Numerical`] for a non-finite entry.
    pub fn new(
        model: &StateSpaceModel,
        design: &ObservationDesign,
        initial_state: Vec<f64>,
        state_shocks: Vec<f64>,
        observation_noise: Vec<f64>,
    ) -> Result<Self, ModelError> {
        let nb = model.state_dim();
        if initial_state.len() != nb {
            return Err(shape(format!(
                "disturbance set: initial state has {} entries for {nb} states",
                initial_state.len()
            )));
        }
        if design.base_dim() != nb {
            return Err(shape("disturbance set: the design does not match the model".into()));
        }
        if state_shocks.len() != design.horizon() * model.shock_dim() {
            return Err(shape(format!(
                "disturbance set: {} state disturbances for {} periods of {} shocks",
                state_shocks.len(),
                design.horizon(),
                model.shock_dim()
            )));
        }
        if observation_noise.len() != design.n_rows() {
            return Err(shape(format!(
                "disturbance set: {} observation disturbances for {} design rows",
                observation_noise.len(),
                design.n_rows()
            )));
        }
        let all = initial_state.iter().chain(&state_shocks).chain(&observation_noise);
        if all.into_iter().any(|v| !v.is_finite()) {
            return Err(numerical("disturbance set: an entry is not finite".into()));
        }
        Ok(Self { initial_state, state_shocks, observation_noise })
    }

    pub(super) fn from_parts(
        initial_state: Vec<f64>,
        state_shocks: Vec<f64>,
        observation_noise: Vec<f64>,
    ) -> Self {
        Self { initial_state, state_shocks, observation_noise }
    }

    /// The initial base state.
    #[must_use]
    pub fn initial_state(&self) -> &[f64] {
        &self.initial_state
    }

    /// State disturbances, `horizon x shock_dim` row-major.
    #[must_use]
    pub fn state_shocks(&self) -> &[f64] {
        &self.state_shocks
    }

    /// Observation disturbance per design row.
    #[must_use]
    pub fn observation_noise(&self) -> &[f64] {
        &self.observation_noise
    }
}

/// A change applied at declared periods: `(coordinate, periods, value)`.
type Change = (usize, Vec<usize>, f64);

/// An intervention overlay for [`replay`]. See the module documentation for the semantics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overlay {
    fixes: Vec<Change>,
    shifts: Vec<Change>,
    input_shifts: Vec<Change>,
    offsets: Vec<(usize, f64)>,
}

impl Overlay {
    /// The empty overlay.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fix base state `coordinate` to `value` at `periods`.
    #[must_use]
    pub fn with_fixed_state(mut self, coordinate: usize, periods: Vec<usize>, value: f64) -> Self {
        self.fixes.push((coordinate, periods, value));
        self
    }

    /// Add `delta` to base state `coordinate` at `periods`.
    #[must_use]
    pub fn with_state_shift(mut self, coordinate: usize, periods: Vec<usize>, delta: f64) -> Self {
        self.shifts.push((coordinate, periods, delta));
        self
    }

    /// Add `delta` to coordinate `coordinate` of the state input at `periods`.
    #[must_use]
    pub fn with_input_shift(mut self, coordinate: usize, periods: Vec<usize>, delta: f64) -> Self {
        self.input_shifts.push((coordinate, periods, delta));
        self
    }

    /// Replace the offset of design row `row`.
    #[must_use]
    pub fn with_offset(mut self, row: usize, offset: f64) -> Self {
        self.offsets.push((row, offset));
        self
    }

    /// Whether the overlay changes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fixes.is_empty()
            && self.shifts.is_empty()
            && self.input_shifts.is_empty()
            && self.offsets.is_empty()
    }

    fn validate(&self, nb: usize, horizon: usize, rows: usize) -> Result<(), ModelError> {
        let groups = [
            ("fixed state", &self.fixes),
            ("state shift", &self.shifts),
            ("input shift", &self.input_shifts),
        ];
        for (what, changes) in groups {
            for (coordinate, periods, value) in changes {
                if *coordinate >= nb {
                    return Err(shape(format!(
                        "overlay {what}: coordinate {coordinate} of {nb} states"
                    )));
                }
                if let Some(period) = periods.iter().find(|&&t| t >= horizon) {
                    return Err(shape(format!(
                        "overlay {what}: period {period} outside the {horizon}-period horizon"
                    )));
                }
                if !value.is_finite() {
                    return Err(numerical(format!("overlay {what}: value is not finite")));
                }
            }
        }
        for &(row, value) in &self.offsets {
            if row >= rows {
                return Err(shape(format!("overlay offset: row {row} of {rows} design rows")));
            }
            if !value.is_finite() {
                return Err(numerical("overlay offset: value is not finite".into()));
            }
        }
        Ok(())
    }

    fn apply_to_state(&self, t: usize, x: &mut [f64]) {
        for (coordinate, periods, delta) in &self.shifts {
            if periods.contains(&t) {
                x[*coordinate] += delta;
            }
        }
        for (coordinate, periods, value) in &self.fixes {
            if periods.contains(&t) {
                x[*coordinate] = *value;
            }
        }
    }
}

/// The result of [`replay`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayOutput {
    state_dim: usize,
    states: Vec<f64>,
    observations: Vec<f64>,
}

impl ReplayOutput {
    /// The base state path, `horizon x state_dim` row-major.
    #[must_use]
    pub fn states(&self) -> &[f64] {
        &self.states
    }

    /// Number of base states per period.
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// `z' x + d + eta` of every design row, observed or not.
    #[must_use]
    pub fn observations(&self) -> &[f64] {
        &self.observations
    }
}

/// Run the state recursion forward from `disturbances` with `overlay` applied.
///
/// # Errors
/// [`ModelError::Shape`] for a disturbance set or overlay that does not fit the model and
/// design (naming the overlay entry); [`ModelError::ResourceLimit`] when the quoted storage
/// exceeds the limits; [`ModelError::Cancelled`] when cancelled (polled each period).
pub fn replay(
    model: &StateSpaceModel,
    design: &ObservationDesign,
    disturbances: &DisturbanceSet,
    overlay: &Overlay,
    ctx: &ExecutionContext,
) -> Result<ReplayOutput, ModelError> {
    let sys = System::new(model, design, ctx)?;
    let (n, nb, r, horizon) = (sys.n, sys.nb, sys.r, sys.horizon);
    let rows = design.n_rows();
    if disturbances.initial_state.len() != nb
        || disturbances.state_shocks.len() != horizon * r
        || disturbances.observation_noise.len() != rows
    {
        return Err(shape(
            "replay: the disturbance set does not match the model and design".into(),
        ));
    }
    overlay.validate(nb, horizon, rows)?;
    let work = (horizon as u128).saturating_mul(2 * (n as u128) * (n as u128 + r as u128));
    let bytes = f64_bytes(
        (horizon as u128) * (nb as u128) + rows as u128 * 2 + (n as u128) * (n as u128 + 4),
    );
    let _lease = admit(ctx, work, bytes)?;

    let mut offsets: Vec<f64> = (0..rows).map(|j| design.row_offset(j)).collect();
    for &(row, value) in &overlay.offsets {
        offsets[row] = value;
    }
    let mut x = vec![0.0; n];
    x[..nb].copy_from_slice(&disturbances.initial_state);
    overlay.apply_to_state(0, &mut x);
    let mut states = Vec::with_capacity(horizon * nb);
    let mut observations = vec![0.0; rows];
    let mut transition = vec![0.0; n * n];
    let mut input = vec![0.0; n];
    let mut next = vec![0.0; n];
    for t in 0..horizon {
        check_cancelled(ctx)?;
        states.extend_from_slice(&x[..nb]);
        for &j in design.rows_at(t) {
            let row = design.row(j);
            let mut value = offsets[j] + disturbances.observation_noise[j];
            for &(c, zc) in &row.z {
                value += zc * x[c];
            }
            observations[j] = value;
        }
        if t + 1 < horizon {
            sys.fill_transition(t, &mut transition);
            sys.fill_input(t, &mut input);
            for (coordinate, periods, delta) in &overlay.input_shifts {
                if periods.contains(&t) {
                    input[*coordinate] += delta;
                }
            }
            for i in 0..n {
                let mut value = input[i];
                for j in 0..n {
                    value += transition[i * n + j] * x[j];
                }
                for k in 0..r {
                    value += sys.rmat[i * r + k] * disturbances.state_shocks[t * r + k];
                }
                next[i] = value;
            }
            x.copy_from_slice(&next);
            overlay.apply_to_state(t + 1, &mut x);
        }
    }
    Ok(ReplayOutput { state_dim: nb, states, observations })
}
