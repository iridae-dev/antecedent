//! Particle-filter state cache — bootstrap/SIR for 1-D LGSSM.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CausalRng;
use antecedent_kernels::standard_normal;

use crate::error::StateError;
use crate::retention::RetentionPolicy;

/// Bytes a filter holds per particle: the particle and log-weight buffers plus the three
/// per-step scratch buffers (normalized weights, candidate log-weights, resampling target).
pub const PARTICLE_BYTES: u64 = 5 * core::mem::size_of::<f64>() as u64;

/// Memory budget [`ParticleFilterState::init`] applies when the caller supplies none (1 GiB).
pub const DEFAULT_PARTICLE_BYTE_BUDGET: u64 = 1 << 30;

/// Linear-Gaussian state-space model: `x_t = a x_{t-1} + σ_proc ε`, `y_t = x_t + σ_obs η`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LgssmParams {
    /// Autoregressive coefficient.
    pub a: f64,
    /// Process noise std.
    pub process_std: f64,
    /// Observation noise std.
    pub obs_std: f64,
}

impl Default for LgssmParams {
    fn default() -> Self {
        Self { a: 0.9, process_std: 0.3, obs_std: 0.5 }
    }
}

/// Reusable per-step scratch: normalized weights and the resampling target
/// buffer. A cache only — never part of the filter's semantic state.
#[derive(Clone, Debug, Default)]
struct StepScratch {
    /// Normalized weights, refreshed once per [`ParticleFilterState::step`].
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    /// Resampling target; swapped with `particles` instead of reallocating.
    particles: Vec<f64>,
}

/// Serializable particle-filter state (no borrowed buffers / callbacks).
#[derive(Clone, Debug)]
pub struct ParticleFilterState {
    /// Particle count; always equal to `particles.len()` and `log_weights.len()`.
    n_particles: usize,
    /// Latent particle values.
    particles: Vec<f64>,
    /// Unnormalized log-weights.
    log_weights: Vec<f64>,
    /// Observations incorporated so far.
    pub n_obs: u64,
    /// Data catalog version stamp.
    data_version: u64,
    /// Model parameters.
    params: LgssmParams,
    /// Opaque [`CausalRng`] continuation state.
    rng_state: u64,
    /// Retention.
    retention: RetentionPolicy,
    /// Per-step scratch buffers (excluded from equality; see [`StepScratch`]).
    scratch: StepScratch,
}

// Manual impl so the scratch cache never participates in state equality.
impl PartialEq for ParticleFilterState {
    fn eq(&self, other: &Self) -> bool {
        self.n_particles == other.n_particles
            && self.particles == other.particles
            && self.log_weights == other.log_weights
            && self.n_obs == other.n_obs
            && self.data_version == other.data_version
            && self.params == other.params
            && self.rng_state == other.rng_state
            && self.retention == other.retention
    }
}

impl ParticleFilterState {
    /// Initialize `n_particles` from `N(0, process_std²)` using `seed`, within
    /// [`DEFAULT_PARTICLE_BYTE_BUDGET`].
    ///
    /// # Errors
    ///
    /// Zero particles, a particle count over the default budget, or non-positive noise scales.
    pub fn init(
        n_particles: usize,
        params: LgssmParams,
        data_version: u64,
        seed: u64,
    ) -> Result<Self, StateError> {
        Self::init_within_budget(
            n_particles,
            params,
            data_version,
            seed,
            DEFAULT_PARTICLE_BYTE_BUDGET,
        )
    }

    /// Initialize `n_particles` from `N(0, process_std²)` using `seed`, refusing a filter
    /// whose buffers ([`PARTICLE_BYTES`] per particle) would exceed `max_bytes`.
    ///
    /// The filter state is a long-lived handle with no execution context to lease from, so
    /// the caller states the memory it is willing to commit.
    ///
    /// # Errors
    ///
    /// Zero particles, a particle count over the budget, or non-positive noise scales.
    pub fn init_within_budget(
        n_particles: usize,
        params: LgssmParams,
        data_version: u64,
        seed: u64,
        max_bytes: u64,
    ) -> Result<Self, StateError> {
        if n_particles == 0 {
            return Err(StateError::Shape("n_particles must be > 0".into()));
        }
        let needed = (n_particles as u64).saturating_mul(PARTICLE_BYTES);
        if needed > max_bytes {
            return Err(StateError::Shape(format!(
                "{n_particles} particles need {needed} bytes, over the {max_bytes}-byte budget"
            )));
        }
        if !params.a.is_finite()
            || !params.process_std.is_finite()
            || !params.obs_std.is_finite()
            || params.process_std <= 0.0
            || params.obs_std <= 0.0
        {
            return Err(StateError::Numerical(
                "parameters must be finite and noise std must be positive".into(),
            ));
        }
        let mut rng = CausalRng::from_seed(seed);
        let mut particles = Vec::with_capacity(n_particles);
        for _ in 0..n_particles {
            particles.push(params.process_std * standard_normal(&mut rng));
        }
        Ok(Self {
            n_particles,
            particles,
            log_weights: vec![0.0; n_particles],
            n_obs: 0,
            data_version,
            params,
            rng_state: rng.state(),
            retention: RetentionPolicy::BoundedWindow { max_rows: n_particles as u64 },
            scratch: StepScratch::default(),
        })
    }

    /// Particle count.
    #[must_use]
    pub const fn n_particles(&self) -> usize {
        self.n_particles
    }

    /// Latent particle values.
    #[must_use]
    pub fn particles(&self) -> &[f64] {
        &self.particles
    }

    /// Unnormalized log-weights.
    #[must_use]
    pub fn log_weights(&self) -> &[f64] {
        &self.log_weights
    }

    /// Kish effective sample size `1 / Σ w²` of the normalized weights
    /// ([`antecedent_kernels::kish_ess`]).
    ///
    /// # Errors
    ///
    /// The weights are impossible (no finite positive mass).
    pub fn try_ess(&self) -> Result<f64, StateError> {
        let mut weights = Vec::new();
        normalized_weights_into(&self.log_weights, &mut weights)?;
        Ok(antecedent_kernels::kish_ess(&weights))
    }

    /// Weighted mean of the latent particles.
    ///
    /// # Errors
    ///
    /// The weights are impossible (no finite positive mass).
    pub fn try_weighted_mean(&self) -> Result<f64, StateError> {
        let mut weights = Vec::new();
        normalized_weights_into(&self.log_weights, &mut weights)?;
        Ok(antecedent_kernels::dot(&weights, &self.particles))
    }

    /// [`Self::try_ess`], with `NaN` standing for impossible weights (never a uniform-looking
    /// value). Prefer [`Self::try_ess`], which reports why.
    #[must_use]
    pub fn ess(&self) -> f64 {
        self.try_ess().unwrap_or(f64::NAN)
    }

    /// [`Self::try_weighted_mean`], with `NaN` standing for impossible weights. Prefer
    /// [`Self::try_weighted_mean`], which reports why.
    #[must_use]
    pub fn weighted_mean(&self) -> f64 {
        self.try_weighted_mean().unwrap_or(f64::NAN)
    }

    /// One bootstrap-filter step: predict → update with `y` → resample if ESS low.
    ///
    /// # Errors
    ///
    /// Numerical failures.
    pub fn step(&mut self, y: f64) -> Result<(), StateError> {
        if !y.is_finite()
            || !self.params.a.is_finite()
            || !self.params.process_std.is_finite()
            || self.params.process_std <= 0.0
            || !self.params.obs_std.is_finite()
            || self.params.obs_std <= 0.0
        {
            return Err(StateError::Numerical(
                "invalid particle-filter observation or parameters".into(),
            ));
        }
        if self.n_particles == 0
            || self.particles.len() != self.n_particles
            || self.log_weights.len() != self.n_particles
        {
            return Err(StateError::Shape(
                "particle and weight lengths must match n_particles".into(),
            ));
        }
        if self.particles.iter().any(|x| !x.is_finite())
            || self.log_weights.iter().any(|w| w.is_nan() || *w == f64::INFINITY)
        {
            return Err(StateError::Numerical("invalid particle-filter state".into()));
        }
        // Build the candidate update in reusable scratch. A numerical failure
        // leaves particles, weights, observation count, and RNG continuation intact.
        let mut rng = CausalRng::from_state(self.rng_state);
        self.scratch.particles.clear();
        self.scratch.log_weights.clear();
        let mut needs_relative_weights = false;
        for i in 0..self.n_particles {
            let predicted = self.params.a * self.particles[i]
                + self.params.process_std * standard_normal(&mut rng);
            if !predicted.is_finite() {
                return Err(StateError::Numerical("particle prediction overflow".into()));
            }
            let standardized = (y - predicted) / self.params.obs_std;
            self.scratch.particles.push(predicted);
            // Large absolute penalties can round away both prior and likelihood differences.
            needs_relative_weights |= standardized.abs() >= 67_108_864.0;
            self.scratch.log_weights.push(self.log_weights[i] - 0.5 * standardized.powi(2));
        }
        if needs_relative_weights {
            let reference = self
                .scratch
                .particles
                .iter()
                .copied()
                .zip(&self.log_weights)
                .filter(|&(_, weight)| weight.is_finite())
                .map(|(particle, _)| particle)
                .reduce(|first, second| {
                    let midpoint = f64::midpoint(first, second);
                    if y < midpoint {
                        first.min(second)
                    } else if y > midpoint {
                        first.max(second)
                    } else if (y - first).abs() <= (y - second).abs() {
                        first
                    } else {
                        second
                    }
                });
            if let Some(reference) = reference {
                for ((updated, &particle), &prior) in self
                    .scratch
                    .log_weights
                    .iter_mut()
                    .zip(&self.scratch.particles)
                    .zip(&self.log_weights)
                {
                    *updated = prior
                        - relative_gaussian_penalty(y, particle, reference, self.params.obs_std);
                }
            }
        }
        normalized_weights_into(&self.scratch.log_weights, &mut self.scratch.weights)?;
        let max_log = self.scratch.log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for value in &mut self.scratch.log_weights {
            *value -= max_log;
        }
        std::mem::swap(&mut self.particles, &mut self.scratch.particles);
        std::mem::swap(&mut self.log_weights, &mut self.scratch.log_weights);
        self.n_obs = self.n_obs.saturating_add(1);
        let ess = antecedent_kernels::kish_ess(&self.scratch.weights);
        if ess < 0.5 * self.n_particles as f64 {
            systematic_resample(self, &mut rng);
        }
        self.rng_state = rng.state();
        Ok(())
    }

    /// Run the filter over a full observation sequence from a fresh init (batch oracle).
    ///
    /// # Errors
    ///
    /// Init / step failures.
    pub fn run_batch(
        observations: &[f64],
        n_particles: usize,
        params: LgssmParams,
        data_version: u64,
        seed: u64,
    ) -> Result<Self, StateError> {
        let mut state = Self::init(n_particles, params, data_version, seed)?;
        for &y in observations {
            state.step(y)?;
        }
        Ok(state)
    }
}

/// Half the difference of the squared standardized distances from the observation.
#[allow(clippy::float_cmp, reason = "exact equality identifies identical particle predictions")]
fn relative_gaussian_penalty(y: f64, particle: f64, reference: f64, sd: f64) -> f64 {
    if particle == reference {
        return 0.0;
    }
    let midpoint = f64::midpoint(particle, reference);
    let offset = y - midpoint;
    let (offset, half) = if offset == 0.0 {
        // A rounded midpoint can equal an endpoint for adjacent floats.
        // Recover twice the offset before dividing by the observation scale.
        ((y - particle) + (y - reference), 0.5_f64)
    } else {
        (offset, 1.0_f64)
    };
    if offset == 0.0 {
        return 0.0;
    }
    let distance = ((particle - reference) / sd).abs();
    let standardized_offset = (offset / sd).abs();
    let penalty = (half * distance) * standardized_offset;
    if penalty.is_normal() {
        return penalty;
    }
    let log_gap = |left: f64, right: f64| {
        let direct = (left - right).abs();
        if direct.is_finite() {
            direct.ln()
        } else {
            (0.5 * left - 0.5 * right).abs().ln() + std::f64::consts::LN_2
        }
    };
    let log_offset = if offset.is_finite() { offset.abs().ln() } else { log_gap(y, midpoint) };
    (log_gap(particle, reference) + log_offset + half.ln() - 2.0 * sd.ln()).exp()
}

/// Normalize log-weights into a caller-owned buffer.
fn normalized_weights_into(log_w: &[f64], out: &mut Vec<f64>) -> Result<(), StateError> {
    antecedent_kernels::normalize_log_weights_into(log_w, out)
        .map_err(|why| StateError::Numerical(format!("particle weights unusable: {why}")))
}

/// Resample using the normalized weights already in `state.scratch.weights`
/// (refreshed by the caller this step); swaps the particle buffers and zeroes
/// `log_weights` in place instead of reallocating either.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
fn systematic_resample(state: &mut ParticleFilterState, rng: &mut CausalRng) {
    let n = state.n_particles;
    let u0 = rng.next_f64() / n as f64;
    {
        let StepScratch { weights: w, particles: new_particles, .. } = &mut state.scratch;
        new_particles.clear();
        new_particles.resize(n, 0.0);
        let mut cum = w[0];
        let mut i = 0usize;
        for j in 0..n {
            let target = u0 + j as f64 / n as f64;
            while target > cum && i + 1 < n {
                i += 1;
                cum += w[i];
            }
            new_particles[j] = state.particles[i];
        }
    }
    std::mem::swap(&mut state.particles, &mut state.scratch.particles);
    state.log_weights.fill(0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_and_degenerate_updates_are_atomic() {
        let mut state = ParticleFilterState::init(32, LgssmParams::default(), 1, 99).unwrap();
        for y in [f64::NAN, f64::INFINITY] {
            let before = state.clone();
            assert!(state.step(y).is_err());
            assert_eq!(state, before);
        }
        let mut overflow = state.clone();
        overflow.params.a = f64::MAX;
        overflow.particles[0] = 2.0;
        let before = overflow.clone();
        assert!(overflow.step(0.0).is_err());
        assert_eq!(overflow, before);

        state.log_weights.fill(f64::NEG_INFINITY);
        let before = state.clone();
        assert!(state.step(0.0).is_err());
        assert_eq!(state, before);
        assert!(state.ess().is_nan(), "impossible weights must not look uniform");
        assert!(state.try_ess().is_err());
        assert!(state.try_weighted_mean().is_err());
    }

    #[test]
    fn particle_budget_is_caller_controlled() {
        let params = LgssmParams::default();
        assert!(
            ParticleFilterState::init_within_budget(10, params, 0, 1, PARTICLE_BYTES * 9).is_err()
        );
        let state =
            ParticleFilterState::init_within_budget(10, params, 0, 1, PARTICLE_BYTES * 10).unwrap();
        assert_eq!(state.n_particles(), 10);
        assert_eq!(state.particles().len(), state.log_weights().len());
    }

    #[test]
    fn large_absolute_log_likelihoods_keep_relative_particle_mass() {
        let params = LgssmParams { a: 0.0, process_std: 1.0, obs_std: 1.0 };
        let mut single = ParticleFilterState::init(1, params, 0, 7).unwrap();
        single.step(1.5e154).unwrap();
        assert_eq!(single.log_weights(), [0.0]);

        let mut multiple = ParticleFilterState::init(2, params, 0, 7).unwrap();
        multiple.step(1.5e154).unwrap();
        let best = usize::from(multiple.particles()[1] > multiple.particles()[0]);
        assert_eq!(multiple.log_weights()[best].abs().to_bits(), 0.0_f64.to_bits());
        assert!(multiple.log_weights()[1 - best] < -1e150);
    }

    #[test]
    fn extreme_finite_observation_selects_the_closest_prediction() {
        let params = LgssmParams::default();
        let mut state = ParticleFilterState::init(32, params, 1, 99).unwrap();
        let mut rng = CausalRng::from_state(state.rng_state);
        let largest_prediction = state
            .particles()
            .iter()
            .map(|&x| params.a * x + params.process_std * standard_normal(&mut rng))
            .max_by(f64::total_cmp)
            .unwrap();
        // All predictions are far below the observation. Relative Gaussian
        // mass rounds to one for the largest prediction and zero for the rest.
        state.step(f64::MAX).unwrap();
        assert!(
            state.particles().iter().all(|value| value.to_bits() == largest_prediction.to_bits())
        );
    }

    #[test]
    fn relative_penalty_distinguishes_adjacent_particles_at_the_rounded_midpoint() {
        let at_observation = 1.0_f64;
        let other = at_observation.next_up();
        let sigma = other - at_observation;
        let penalty = relative_gaussian_penalty(at_observation, other, at_observation, sigma);
        assert_eq!(penalty.to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn filtering_respects_small_observation_units() {
        let params = LgssmParams::default();
        let scale = 1e-150;
        let small = LgssmParams {
            a: params.a,
            process_std: params.process_std * scale,
            obs_std: params.obs_std * scale,
        };
        let base = ParticleFilterState::run_batch(&[0.2, -0.1, 0.4], 256, params, 0, 8).unwrap();
        let scaled = ParticleFilterState::run_batch(
            &[0.2 * scale, -0.1 * scale, 0.4 * scale],
            256,
            small,
            0,
            8,
        )
        .unwrap();
        assert!((base.weighted_mean() - scaled.weighted_mean() / scale).abs() < 1e-12);
        assert!((base.ess() - scaled.ess()).abs() < 1e-10);
    }
}
