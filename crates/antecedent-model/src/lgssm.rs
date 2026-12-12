//! Scalar linear-Gaussian state-space helpers (Kalman 1960 filter / Rauch–Tung–Striebel
//! 1965 smoother / residual-path sampling).
//!
//! Model: `x_t = a x_{t-1} + σ_proc ε_t`, `y_t = x_t + σ_obs η_t` with `ε, η ~ N(0,1)`.
//!
//! [`kalman_filter`] is that model as one state of [`crate::statespace::filter`]: `T = a`,
//! `R = 1`, `Q` the process variance, `a0` and `P0` the initial moments, `Z = 1` and `H` the
//! observation variance. Period 0 is the prior, with no transition before the first
//! observation. [`rts_smooth`] is that same model as one state of
//! [`crate::statespace::smooth`], including the lag-one covariance.
//!
//! The structural noise of an LGSSM mechanism is the *residual path*
//! `r_t = x_t + σ_obs η_t` itself, one lossless `f64` per row. Parents enter only
//! through an additive mean, so `y_t = mean(pa_t) + r_t` and the residual is
//! identified exactly from an observed row (`r_t = y_t − mean(pa_t)`): abduction is
//! exact inversion, and replaying it with unchanged parents reproduces the data to
//! machine precision. The latent split of `r_t` into `(ε, η)` is not identified by
//! one series and does not affect any counterfactual of the outcome, so it is not
//! carried.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

use antecedent_core::{CausalRng, ExecutionContext, KernelPolicy};
use antecedent_kernels::standard_normal;

use crate::error::ModelError;
use crate::statespace::{
    FilterOptions, ObservationDesign, ObservationRowSpec, Observations, SmootherOptions,
    StateSpaceModel, filter, smooth,
};

/// Sample a residual path `r_t = x_t + σ_obs η_t` from the LGSSM prior into
/// `output` (`x_0 = initial_mean + σ_proc ε_0`, `x_t = a x_{t-1} + σ_proc ε_t`).
///
/// # Errors
///
/// `output` shorter than `n_rows`.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub(crate) fn sample_lgssm_noise(
    n_rows: usize,
    a: f64,
    process_std: f64,
    obs_std: f64,
    initial_mean: f64,
    rng: &mut CausalRng,
    output: &mut [f64],
) -> Result<(), ModelError> {
    if output.len() < n_rows {
        return Err(ModelError::Shape { message: "lgssm noise output too short".into() });
    }
    let mut x = initial_mean;
    for t in 0..n_rows {
        let eps = standard_normal(rng);
        x = if t == 0 { initial_mean + process_std * eps } else { a * x + process_std * eps };
        output[t] = x + obs_std * standard_normal(rng);
    }
    Ok(())
}

/// Forward Kalman (1960) filter for a scalar LGSSM.
///
/// Returns filtered means/variances and one-step predictive means/variances.
/// An empty series returns empty moments. A series the one-state kernel refuses (a
/// non-finite value, or a negative process, initial or observation variance) is a violated
/// invariant of this model, not a new error of the signature.
#[must_use]
pub fn kalman_filter(
    y: &[f64],
    a: f64,
    process_var: f64,
    obs_var: f64,
    x0: f64,
    p0: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    if y.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let (model, design, obs) = one_state(y, a, process_var, obs_var, x0, p0);
    let out = filter(&model, &design, &obs, &FilterOptions::default(), &scalar_kernel_context())
        .unwrap_or_else(|err| refused(&err));
    (
        out.filtered_means().to_vec(),
        out.filtered_covs().to_vec(),
        out.predicted_means().to_vec(),
        out.predicted_covs().to_vec(),
    )
}

/// Context for the one-state call. The scalar filter never budget-refuses, and the kernel's
/// work and memory checks must not start doing so. Scalar arithmetic keeps the one-state
/// update off an optimized matrix kernel.
fn scalar_kernel_context() -> ExecutionContext {
    let mut ctx = ExecutionContext::production_default(0).serial_inner();
    ctx.kernel_policy = KernelPolicy::scalar_only();
    ctx.with_composition_work_limit(u64::MAX)
}

fn refused(err: &ModelError) -> ! {
    panic!("one-state kernel refused a series the scalar model is defined on: {err}")
}

fn one_state(
    y: &[f64],
    a: f64,
    process_var: f64,
    obs_var: f64,
    x0: f64,
    p0: f64,
) -> (StateSpaceModel, ObservationDesign, Observations) {
    let model =
        StateSpaceModel::new(1, 1, vec![a], vec![1.0], vec![process_var], vec![x0], vec![p0])
            .unwrap_or_else(|err| refused(&err));
    let specs: Vec<_> = (0..y.len())
        .map(|t| ObservationRowSpec::new(format!("y{t}"), t, vec![1.0], 0.0, obs_var))
        .collect();
    let design =
        ObservationDesign::from_rows(&model, y.len(), specs).unwrap_or_else(|err| refused(&err));
    let values: Vec<Option<f64>> = y.iter().copied().map(Some).collect();
    let obs = Observations::new(&design, values).unwrap_or_else(|err| refused(&err));
    (model, design, obs)
}

/// Rauch–Tung–Striebel (1965) smoother for a scalar LGSSM.
///
/// One state of [`crate::statespace::smooth`], on the same model as [`kalman_filter`].
/// Returns smoothed means, variances, and lag-1 covariances
/// `p_lag[t] = Cov(x_t, x_{t-1} | y)`, with `p_lag[0] = 0`. An empty series returns empty
/// moments. A series the one-state kernel refuses is a violated invariant of this model.
#[must_use]
pub fn rts_smooth(
    y: &[f64],
    a: f64,
    process_var: f64,
    obs_var: f64,
    x0: f64,
    p0: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if y.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let (model, design, obs) = one_state(y, a, process_var, obs_var, x0, p0);
    let out = smooth(
        &model,
        &design,
        &obs,
        &SmootherOptions::default().with_lag_one(true),
        &scalar_kernel_context(),
    )
    .unwrap_or_else(|err| refused(&err));
    let mut lag = vec![0.0; y.len()];
    if y.len() > 1 {
        lag[1..].copy_from_slice(out.lag_one_covs());
    }
    (out.state_means().to_vec(), out.state_covs().to_vec(), lag)
}

/// Scale the state and observations before squaring noise scales, preserving
/// units without imposing a positive variance floor on the statistical model.
pub(crate) struct ScaledLgssm {
    pub scale: f64,
    pub values: Vec<f64>,
    pub process_var: f64,
    pub obs_var: f64,
    pub initial_mean: f64,
}

pub(crate) fn scaled_lgssm(
    y: &[f64],
    a: f64,
    process_std: f64,
    obs_std: f64,
    initial_mean: f64,
) -> Result<ScaledLgssm, ModelError> {
    if !a.is_finite()
        || !initial_mean.is_finite()
        || !process_std.is_finite()
        || process_std <= 0.0
        || !obs_std.is_finite()
        || obs_std <= 0.0
        || y.iter().any(|value| !value.is_finite())
    {
        return Err(ModelError::Numerical {
            message: "LGSSM requires finite observations/parameters and positive noise scales"
                .into(),
        });
    }
    let scale = process_std.max(obs_std);
    Ok(ScaledLgssm {
        scale,
        values: y.iter().map(|value| value / scale).collect(),
        process_var: (process_std / scale).powi(2),
        obs_var: (obs_std / scale).powi(2),
        initial_mean: initial_mean / scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{MechanismWorkspace, ParentBatch};
    use crate::compile::MechanismSlot;
    use crate::mechanism::{
        NoiseInferenceMode, evaluate_column, infer_noise_column_rng, log_prob_column,
    };
    use crate::statespace::{
        FilterOptions, ObservationDesign, ObservationRowSpec, Observations, SmootherOptions,
        StateSpaceModel, filter, smooth,
    };
    use antecedent_core::CausalRng;

    /// The residual-path prior has `Var(r_0) = q² + r²` and
    /// `Cov(r_0, r_1) = a·q²` (`x_0 = μ + qε`, `x_1 = a x_0 + qε'`, independent obs noise).
    /// Draws are seeded; the tolerance is ~6 Monte-Carlo standard errors.
    #[test]
    fn sampled_residual_paths_have_the_prior_variance_and_lag_covariance() {
        let (a, q, r) = (0.7, 0.3, 0.2);
        let mut rng = CausalRng::from_seed(287);
        let draws = 20_000;
        let mut var0 = 0.0;
        let mut cov01 = 0.0;
        for _ in 0..draws {
            let mut path = [0.0; 2];
            sample_lgssm_noise(2, a, q, r, 0.0, &mut rng, &mut path).unwrap();
            var0 += path[0] * path[0];
            cov01 += path[0] * path[1];
        }
        let n = f64::from(draws);
        assert!((var0 / n - (q * q + r * r)).abs() < 0.006, "var0={}", var0 / n);
        assert!((cov01 / n - a * q * q).abs() < 0.006, "cov01={}", cov01 / n);
    }

    /// Abduction is exact inversion in full `f64` precision: replaying the
    /// abduced residual with unchanged parents reproduces the observations to
    /// rounding error, and shifting a parent moves the outcome by exactly its
    /// coefficient times the shift.
    #[test]
    fn abduction_is_lossless_and_reports_invertible_noise() {
        let slot = MechanismSlot::ConditionalLinearGaussianStateSpace {
            intercept: 4.0,
            coeffs: std::sync::Arc::from([2.0]),
            a: 0.999,
            process_std: 0.3,
            obs_std: 0.2,
            initial_mean: 0.1,
        };
        let n = 400;
        let parents: Vec<f64> = (0..n).map(|t| f64::from(t as u32).sin()).collect();
        let batch = ParentBatch { n_rows: n, n_parents: 1, values: &parents };
        let mut rng = CausalRng::from_seed(7);
        let mut noise = vec![0.0; n];
        crate::mechanism::sample_noise_column(&slot, n, &mut rng, &mut noise).unwrap();
        let mut ws = MechanismWorkspace::default();
        let mut y = vec![0.0; n];
        evaluate_column(&slot, batch, &noise, &mut y, &mut ws).unwrap();

        let mut inferred = vec![0.0; n];
        let mode =
            infer_noise_column_rng(&slot, &y, batch, &mut inferred, &mut CausalRng::from_seed(1))
                .unwrap();
        assert_eq!(mode, NoiseInferenceMode::Invertible);
        let mut replay = vec![0.0; n];
        evaluate_column(&slot, batch, &inferred, &mut replay, &mut ws).unwrap();
        for t in 0..n {
            assert!((replay[t] - y[t]).abs() < 1e-12, "t={t}: {} vs {}", replay[t], y[t]);
        }
        let shifted: Vec<f64> = parents.iter().map(|p| p + 1.0).collect();
        let mut cf = vec![0.0; n];
        evaluate_column(
            &slot,
            ParentBatch { n_rows: n, n_parents: 1, values: &shifted },
            &inferred,
            &mut cf,
            &mut ws,
        )
        .unwrap();
        for t in 0..n {
            assert!((cf[t] - y[t] - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn likelihood_respects_changes_of_units() {
        let parents = ParentBatch { values: &[], n_rows: 2, n_parents: 0 };
        let mut base_logp = [0.0; 2];
        log_prob_column(
            &MechanismSlot::LinearGaussianStateSpace {
                a: 0.5,
                process_std: 2.0,
                obs_std: 1.0,
                initial_mean: 0.0,
            },
            &[1.0, 1.0],
            parents,
            &mut base_logp,
        )
        .unwrap();
        for scale in [1e-150, 1e-12, 1e12, 1e150] {
            let mut logp = [0.0; 2];
            log_prob_column(
                &MechanismSlot::LinearGaussianStateSpace {
                    a: 0.5,
                    process_std: 2.0 * scale,
                    obs_std: scale,
                    initial_mean: 0.0,
                },
                &[scale, scale],
                parents,
                &mut logp,
            )
            .unwrap();
            for t in 0..2 {
                assert!((logp[t] + scale.ln() - base_logp[t]).abs() < 1e-12);
            }
        }
    }

    /// One state, one shock, one fully observed row per period:
    /// `T = a`, `R = 1`, `Q = process_var`, `a0 = x0`, `P0 = p0`, `Z = 1`, `H = obs_var`.
    ///
    /// The literals are the scalar recursion from before these functions called the kernel
    /// (`t = 0` is the prior, with no transition before the first observation; `p_lag[0] = 0`
    /// and `p_lag[t + 1]` is `Cov(x_{t+1}, x_t | y)`). The public functions and the direct
    /// kernel calls must match them. A miss means the one-state call drifted from that recursion.
    #[test]
    fn one_state_kernel_matches_the_scalar_filter_and_smoother() {
        let y = [1.0, 0.5, -0.2, 1.2, 0.4];
        let (a, process_var, obs_var, x0, p0) = (0.8, 0.25, 0.09, 0.1, 0.25);
        let (x_f, p_f, x_pred, p_pred) = kalman_filter(&y, a, process_var, obs_var, x0, p0);
        let (x_s, p_s, p_lag) = rts_smooth(&y, a, process_var, obs_var, x0, p0);
        let pin = scalar_recursion_pin();
        all_close(&x_f, &pin.filtered_mean, 1e-13, "filtered mean");
        all_close(&p_f, &pin.filtered_var, 1e-13, "filtered variance");
        all_close(&x_pred, &pin.predicted_mean, 1e-13, "predicted mean");
        all_close(&p_pred, &pin.predicted_var, 1e-13, "predicted variance");
        all_close(&x_s, &pin.smoothed_mean, 1e-12, "smoothed mean");
        all_close(&p_s, &pin.smoothed_var, 1e-12, "smoothed variance");
        all_close(&p_lag, &pin.lag, 1e-12, "lag covariance");
        all_close(&[x_pred[0]], &[x0], 1e-13, "period 0 predicted mean");
        all_close(&[p_pred[0]], &[p0], 1e-13, "period 0 predicted variance");
        all_close(&[p_lag[0]], &[0.0], 0.0, "lag at the first period");

        let model =
            StateSpaceModel::new(1, 1, vec![a], vec![1.0], vec![process_var], vec![x0], vec![p0])
                .unwrap();
        let specs: Vec<_> = (0..y.len())
            .map(|t| ObservationRowSpec::new(format!("y{t}"), t, vec![1.0], 0.0, obs_var))
            .collect();
        let design = ObservationDesign::from_rows(&model, y.len(), specs).unwrap();
        let obs = Observations::new(&design, y.iter().copied().map(Some).collect()).unwrap();
        let ctx = super::scalar_kernel_context();
        let filtered = filter(&model, &design, &obs, &FilterOptions::default(), &ctx).unwrap();
        let smoothed =
            smooth(&model, &design, &obs, &SmootherOptions::default().with_lag_one(true), &ctx)
                .unwrap();

        assert_eq!(filtered.horizon(), y.len());
        assert_eq!(filtered.state_dim(), 1);
        assert_eq!(
            (
                filtered.n_used(),
                filtered.n_zero_information(),
                filtered.n_missing(),
                filtered.n_inconsistent()
            ),
            (y.len(), 0, 0, 0)
        );
        assert_eq!(
            (
                smoothed.n_used(),
                smoothed.n_zero_information(),
                smoothed.n_missing(),
                smoothed.n_inconsistent()
            ),
            (y.len(), 0, 0, 0)
        );
        all_close(&x_f, filtered.filtered_means(), 0.0, "filter delegates to the kernel");
        all_close(&p_f, filtered.filtered_covs(), 0.0, "filter variance delegates");
        all_close(&x_pred, filtered.predicted_means(), 0.0, "prediction delegates");
        all_close(&p_pred, filtered.predicted_covs(), 0.0, "prediction variance delegates");
        all_close(&x_s, smoothed.state_means(), 0.0, "smoother delegates to the kernel");
        all_close(&p_s, smoothed.state_covs(), 0.0, "smoother variance delegates");
        let mut kernel_lag = vec![0.0; y.len()];
        kernel_lag[1..].copy_from_slice(smoothed.lag_one_covs());
        all_close(&p_lag, &kernel_lag, 0.0, "lag delegates");
        all_close(filtered.filtered_means(), &pin.filtered_mean, 1e-13, "kernel filtered mean");
        all_close(filtered.filtered_covs(), &pin.filtered_var, 1e-13, "kernel filtered variance");
        all_close(filtered.predicted_means(), &pin.predicted_mean, 1e-13, "kernel predicted mean");
        all_close(
            filtered.predicted_covs(),
            &pin.predicted_var,
            1e-13,
            "kernel predicted variance",
        );
        all_close(smoothed.state_means(), &pin.smoothed_mean, 1e-12, "kernel smoothed mean");
        all_close(smoothed.state_covs(), &pin.smoothed_var, 1e-12, "kernel smoothed variance");
        assert_eq!(smoothed.lag_one_covs().len(), y.len() - 1);
        all_close(smoothed.lag_one_covs(), &pin.lag[1..], 1e-12, "kernel lag covariance");
    }

    struct ScalarRecursionPin {
        filtered_mean: [f64; 5],
        filtered_var: [f64; 5],
        predicted_mean: [f64; 5],
        predicted_var: [f64; 5],
        smoothed_mean: [f64; 5],
        smoothed_var: [f64; 5],
        lag: [f64; 5],
    }

    /// The scalar recursion on this series, at the shortest decimal that is the same `f64`.
    fn scalar_recursion_pin() -> ScalarRecursionPin {
        ScalarRecursionPin {
            filtered_mean: [
                7.617_647_058_823_53e-1,
                5.257_538_461_538_461e-1,
                -5.456_200_285_866_280_6e-2,
                9.085_966_270_415_439e-1,
                4.765_912_106_022_174e-1,
            ],
            filtered_var: [
                6.617_647_058_823_53e-2,
                6.881_538_461_538_463e-2,
                6.890_854_842_741_495e-2,
                6.891_182_249_563_393e-2,
                6.891_193_753_815_944e-2,
            ],
            predicted_mean: [
                1e-1,
                6.094_117_647_058_824e-1,
                4.206_030_769_230_769e-1,
                -4.364_960_228_693_024_6e-2,
                7.268_773_016_332_352e-1,
            ],
            predicted_var: [
                2.5e-1,
                2.923_529_411_764_706e-1,
                2.940_418_461_538_461_5e-1,
                2.941_014_709_935_455_6e-1,
                2.941_035_663_972_057e-1,
            ],
            smoothed_mean: [
                7.362_587_414_185_963e-1,
                4.685_621_609_449_146_5e-1,
                1.151_345_251_327_660_1e-1,
                8.616_807_167_326_93e-1,
                4.765_912_106_022_174e-1,
            ],
            smoothed_var: [
                5.857_795_128_289_046_4e-2,
                6.063_656_400_438_16e-2,
                6.071_865_514_552_167e-2,
                6.099_922_442_346_264_5e-2,
                6.891_193_753_815_944e-2,
            ],
            lag: [
                0.0,
                1.098_046_430_662_846_1e-2,
                1.136_811_691_756_771_4e-2,
                1.143_378_983_047_977_3e-2,
                1.291_748_281_908_621e-2,
            ],
        }
    }

    fn all_close(got: &[f64], want: &[f64], rel: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (t, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= rel * w.abs().max(1.0), "{what}[{t}]: {g:.17e} vs {w:.17e}");
        }
    }
}
