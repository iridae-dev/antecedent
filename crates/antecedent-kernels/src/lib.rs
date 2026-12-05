//! Low-level borrowed views and numerical kernels for Antecedent.
//!
//! Scalar kernels are the correctness reference. Portable-optimized and
//! architecture-specific paths must pass the same differential tests
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![deny(missing_docs)]
// Unsafe is confined to validated unchecked view indexing in hot loops.
#![allow(unsafe_code, reason = "unsafe boundary documented at each block")]

pub mod cholesky;
mod count_draws;
pub mod dispatch;
pub mod gram;
pub mod native_probe;
pub mod numeric;
pub mod parcorr;
pub mod portable;
pub mod posterior_reduce;
pub mod rng;
pub mod scalar;
pub mod special;
pub mod view;
pub mod welford;

pub use cholesky::{
    CholeskyError, back_solve_into, chol_inverse, chol_solve_into, cholesky_condition_lower_bound,
    cholesky_spd_into, design_gram_cholesky, forward_solve_into,
};
pub use count_draws::{sample_binomial, sample_hypergeometric, sample_multinomial};
pub use dispatch::{
    KernelImpl, accumulate_contingency, gather, select_impl, standardize_inplace, weighted_mean,
};
pub use gram::{
    EQUILIBRATED_PIVOT_FLOOR, equilibrate_into, gauss_jordan_solve, invert_square, solve_square,
    symmetric_scales,
};
pub use numeric::{
    LogWeightError, dot, mean, median_sorted, midranks_into, normalize_log_weights,
    normalize_log_weights_into, sample_std, sigmoid, softmax_in_place, softplus,
};
pub use parcorr::{ParCorrMode, ParCorrQuery, ParCorrWorkspace, partial_correlation_batch};
pub use posterior_reduce::{PosteriorReduceOp, quantile_type7_sorted, reduce_posterior_draws};
pub use rng::{
    CategoricalSampler, bayesian_bootstrap_weights, categorical_from_u,
    fill_bayesian_bootstrap_weights, fill_standard_normal, sample_categorical, sample_gamma,
    sample_inv_gamma, shuffle, shuffled_fold_assignment, standard_normal, unbiased_index,
};
pub use scalar::{kish_ess, sanitize_weight};
pub use special::{
    GaussianDensityError, NORMAL_Q975, erf, erfc, gaussian_log_density,
    gaussian_log_density_common_mean, log_norm_cdf, log_norm_pdf, log_norm_sf, mills_left_tail,
    norm_cdf, norm_inv, norm_pdf, norm_sf,
};
pub use view::{BitMaskView, F64MatrixView, F64VectorView, ViewError};
pub use welford::{ScatterError, Welford, WelfordError, try_update_scatter, update_scatter};

#[cfg(test)]
mod tests {
    use antecedent_core::{KernelPolicy, ToleranceClass};

    use super::*;

    fn sample_data() -> Vec<f64> {
        (0..128).map(|i| f64::from(i) * 0.5 - 10.0).collect()
    }

    #[test]
    fn pairwise_l1_preserves_invalid_diagonals_in_both_kernels() {
        let x = [1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        for fill in [scalar::pairwise_l1_fill, portable::pairwise_l1_fill] {
            let mut out = [0.0; 16];
            fill(&x, &mut out).unwrap();
            assert_eq!(out[0].to_bits(), 0.0_f64.to_bits());
            assert!(out[5].is_nan());
            assert!(out[10].is_nan());
            assert!(out[15].is_nan());
        }
    }

    #[test]
    fn sanitize_weight_drops_nonfinite_and_negative() {
        assert!(ToleranceClass::Exact.close(sanitize_weight(1.5), 1.5));
        assert!(ToleranceClass::Exact.close(sanitize_weight(0.0), 0.0));
        assert!(ToleranceClass::Exact.close(sanitize_weight(-2.0), 0.0));
        assert!(ToleranceClass::Exact.close(sanitize_weight(f64::NAN), 0.0));
        assert!(ToleranceClass::Exact.close(sanitize_weight(f64::INFINITY), 0.0));
        assert!(ToleranceClass::Exact.close(sanitize_weight(f64::NEG_INFINITY), 0.0));
        let x = [1.0, 2.0, 3.0];
        let w = [1.0, f64::NAN, -1.0];
        assert!(
            ToleranceClass::StableFloat.close(scalar::weighted_mean(&x, &w).unwrap().unwrap(), 1.0)
        );
        assert!(
            ToleranceClass::StableFloat
                .close(portable::weighted_mean(&x, &w).unwrap().unwrap(), 1.0)
        );
    }

    #[test]
    fn scalar_and_portable_agree_on_each_kernel() {
        let data = sample_data();

        // standardize
        let mut a = data.clone();
        let mut b = a.clone();
        let (ms, ss) = scalar::standardize_inplace(&mut a, 1e-12);
        let (mp, sp) = portable::standardize_inplace(&mut b, 1e-12);
        assert!(ToleranceClass::StableFloat.close(ms, mp), "standardize mean");
        assert!(ToleranceClass::StableFloat.close(ss, sp), "standardize scale");
        for (i, (sa, sb)) in a.iter().zip(b.iter()).enumerate() {
            assert!(ToleranceClass::StableFloat.close(*sa, *sb), "standardize entry {i}");
        }

        // pairwise L1
        let n = data.len();
        let mut out_s = vec![0.0; n * n];
        let mut out_p = vec![0.0; n * n];
        scalar::pairwise_l1_fill(&data, &mut out_s).unwrap();
        portable::pairwise_l1_fill(&data, &mut out_p).unwrap();
        assert_eq!(out_s, out_p, "pairwise l1");

        // contingency
        let x_codes: Vec<u32> = (0u32..64).map(|i| i % 4).collect();
        let y_codes: Vec<u32> = (0u32..64).map(|i| i % 3).collect();
        let mut table_s = vec![0.0; 4 * 3];
        let mut table_p = vec![0.0; 4 * 3];
        scalar::accumulate_contingency(&x_codes, &y_codes, &mut table_s, 3).unwrap();
        portable::accumulate_contingency(&x_codes, &y_codes, &mut table_p, 3).unwrap();
        assert_eq!(table_s, table_p, "contingency");

        // weighted sum and mean
        let w: Vec<f64> = (0..data.len())
            .map(|i| if i % 5 == 0 { 0.0 } else { 1.0 + (i as f64) * 0.01 })
            .collect();
        let s_sum = scalar::weighted_sum(&data, &w).unwrap();
        let p_sum = portable::weighted_sum(&data, &w).unwrap();
        assert!(ToleranceClass::StableFloat.close(s_sum, p_sum), "weighted sum");
        let s_mean = scalar::weighted_mean(&data, &w).unwrap().unwrap();
        let p_mean = portable::weighted_mean(&data, &w).unwrap().unwrap();
        assert!(ToleranceClass::StableFloat.close(s_mean, p_mean), "weighted mean");

        // gather, contiguous and strided
        let contiguous = F64VectorView::contiguous(&data);
        let strided = F64VectorView::strided(&data, 32, 2).unwrap();
        let indices: Vec<usize> = (0..32).collect();
        let mut gather_s = vec![0.0; 32];
        let mut gather_p = vec![0.0; 32];
        scalar::gather(contiguous, &indices, &mut gather_s).unwrap();
        portable::gather(contiguous, &indices, &mut gather_p).unwrap();
        assert_eq!(gather_s, gather_p, "gather contiguous");

        let idx: Vec<usize> = (0..16).collect();
        let mut strided_s = vec![0.0; 16];
        let mut strided_p = vec![0.0; 16];
        scalar::gather(strided, &idx, &mut strided_s).unwrap();
        portable::gather(strided, &idx, &mut strided_p).unwrap();
        assert_eq!(strided_s, strided_p, "gather strided");
    }

    #[test]
    fn kernel_policy_selects_the_implementation() {
        let mut no_simd = KernelPolicy::default_policy();
        no_simd.allow_arch_simd = false;
        let mut scalar_fallback = no_simd;
        scalar_fallback.allow_portable_optimized = false;
        // No arch-specific kernel is compiled in, so the default selects portable even
        // when allow_arch_simd is true.
        let cases = [
            ("scalar_only", KernelPolicy::scalar_only(), KernelImpl::Scalar),
            ("default", KernelPolicy::default_policy(), KernelImpl::PortableOptimized),
            ("allow_arch_simd false", no_simd, KernelImpl::PortableOptimized),
            ("portable disabled", scalar_fallback, KernelImpl::Scalar),
        ];
        for (name, policy, expected) in cases {
            assert_eq!(select_impl(&policy), expected, "{name}");
        }
    }

    #[test]
    fn dispatch_entries_match_scalar_under_force() {
        let data = sample_data();
        let x = F64VectorView::contiguous(&data);
        let policy = KernelPolicy::scalar_only();
        let mut out = vec![0.0; 8];
        let idx = [0usize, 1, 2, 3, 4, 5, 6, 7];
        gather(&policy, x, &idx, &mut out).unwrap();
        let mut expected = vec![0.0; 8];
        scalar::gather(x, &idx, &mut expected).unwrap();
        assert_eq!(out, expected);

        let mut std_d = data.clone();
        let mut std_s = data.clone();
        let (mean_d, sd_d) = standardize_inplace(&policy, &mut std_d, 1e-12);
        let (mean_s, sd_s) = scalar::standardize_inplace(&mut std_s, 1e-12);
        assert_eq!((mean_d, sd_d), (mean_s, sd_s));
        assert_eq!(std_d, std_s);
    }

    /// : scalar ≡ portable under random lengths, strides/tails, masks, NaNs.
    #[test]
    fn property_scalar_portable_random_strides_masks_nans() {
        let mut rng = antecedent_core::CausalRng::from_seed(28_02);
        for trial in 0..80 {
            let len = 1 + usize::try_from(rng.next_u64() % 48).unwrap_or(0); // 1..=48
            let stride = 1 + usize::try_from(rng.next_u64() % 4).unwrap_or(0); // 1..=4
            let tail = usize::try_from(rng.next_u64() % 5).unwrap_or(0); // unused padding
            let need = (len - 1) * stride + 1 + tail;
            let mut x_buf = vec![0.0f64; need];
            let mut y_buf = vec![0.0f64; need];
            for i in 0..need {
                // Mix finite values with occasional NaNs (inject into logical slots).
                let u = rng.next_u64();
                let base = ((u % 1000) as f64) * 0.01 - 5.0;
                x_buf[i] = if u.is_multiple_of(17) { f64::NAN } else { base };
                y_buf[i] = if (u / 17).is_multiple_of(19) { f64::NAN } else { base * 0.3 + 1.0 };
            }
            let x = F64VectorView::strided(&x_buf, len, stride).unwrap();
            let y = F64VectorView::strided(&y_buf, len, stride).unwrap();

            let mut bits = vec![0u8; len.div_ceil(8)];
            let use_mask = !rng.next_u64().is_multiple_of(3);
            if use_mask {
                for i in 0..len {
                    if rng.next_u64() & 1 == 1 {
                        bits[i / 8] |= 1 << (i % 8);
                    }
                }
            }
            // Ensure at least one valid bit when masked so mean/var/cov have a chance.
            if use_mask && bits.iter().all(|&b| b == 0) {
                bits[0] |= 1;
            }
            let mask = if use_mask { Some(BitMaskView::new(&bits, len).unwrap()) } else { None };

            let s_sum = scalar::masked_sum(x, mask).unwrap();
            let p_sum = portable::masked_sum(x, mask).unwrap();
            assert!(
                floats_agree(s_sum, p_sum),
                "trial={trial} sum scalar={s_sum} portable={p_sum} len={len} stride={stride}"
            );

            let s_mean = scalar::masked_mean(x, mask).unwrap();
            let p_mean = portable::masked_mean(x, mask).unwrap();
            assert!(
                options_agree(s_mean, p_mean),
                "trial={trial} mean scalar={s_mean:?} portable={p_mean:?}"
            );

            let s_var = scalar::masked_variance(x, mask).unwrap();
            let p_var = portable::masked_variance(x, mask).unwrap();
            assert!(
                options_agree(s_var, p_var),
                "trial={trial} var scalar={s_var:?} portable={p_var:?}"
            );

            let s_cov = scalar::masked_covariance(x, y, mask).unwrap();
            let p_cov = portable::masked_covariance(x, y, mask).unwrap();
            assert!(
                options_agree(s_cov, p_cov),
                "trial={trial} cov scalar={s_cov:?} portable={p_cov:?}"
            );
        }
    }

    fn floats_agree(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || ToleranceClass::StableFloat.close(a, b)
    }

    fn options_agree(a: Option<f64>, b: Option<f64>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => floats_agree(x, y),
            _ => false,
        }
    }
}
