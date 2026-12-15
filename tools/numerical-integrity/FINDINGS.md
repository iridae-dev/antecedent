# Prioritized numerical findings

The fix queue records 30 independently confirmed binary64 failures.
Standalone oracles reproduced 22 of these findings. Focused kernel and
engineering replays confirmed eight more against the source used for the
emulated Linux NSan run (`48d0032687c00fb799beee9df5e031d6d62b3b75`).

The [Linux amd64 review](reviews/2026-12-15-linux-amd64/README.md)
records the grouped warnings and remaining coverage gaps.

## Fix queue

| Order | Implementation | Confirmed failure |
| --- | --- | --- |
| 1 | CUSUM in [divergence.rs](../../crates/antecedent-stats/src/divergence.rs) | Shifted four-value case returns `0` for `0.75`. A shifted integer sweep disagrees with 293 of 320 exact results. The unshifted sweep passes. |
| 2 | Masked variance and covariance in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | Adjacent observations at a common offset return `0.5` for variance and covariance that both equal `0.25`. Covariance with constant finite `2^1023` returns `NaN` for zero. |
| 3 | Masked mean in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | `[2^53, 1, -2^53, 1]` returns `0.25` for `0.5`. |
| 4 | Streaming Welford in [welford.rs](../../crates/antecedent-kernels/src/welford.rs) | Finite weighted ingestion produces `NaN` scatter and masks a variance of `2^942` as zero. Opposite observations at magnitude `2^1023` produce an infinite mean instead of zero. Reliability weights `[1, 1e-17]` on `[0, 1]` give no estimate for variance `0.5`. |
| 5 | Compensated accumulation in [numeric.rs](../../crates/antecedent-kernels/src/numeric.rs) | A cancelling sum with exact result `2` returns `NaN` when positive `2^1023` terms come first. Interleaving the same terms returns `2`. |
| 6 | Standard deviation in [numeric.rs](../../crates/antecedent-kernels/src/numeric.rs) and [mnar_fixed_shift.rs](../../crates/antecedent-core/src/mnar_fixed_shift.rs) | A common shift of `2^52` changes the sample standard deviation from `sqrt(1/2)` to `1` and sends MNAR data to the wrong calibration band. The MNAR source also refuses representable scales at `±2^600` and `±2^-600`. |
| 7 | Tanh mechanism derivatives in [nonlinear_equilibrium.rs](../../crates/antecedent-model/src/nonlinear_equilibrium.rs) | The endogenous derivative at input `-20` returns zero for approximately `1.69934e-17` when the activation rounds to saturation. |
| 8 | Gaussian sufficient statistics in [observation_uncertainty.rs](../../crates/antecedent-model/src/observation_uncertainty.rs) | The intercept cross term for outcomes `[2^53, 1, -2^53, 1]` returns `1` for `2`. |
| 9 | Posterior draw summaries in [observation_uncertainty.rs](../../crates/antecedent-model/src/observation_uncertainty.rs) | The mean of two draws at `2^1023` overflows. Sample standard deviation for `[-2^600, 0, 2^600]` returns infinity for `2^600`. |
| 10 | Monte Carlo standard errors in [mc_error.rs](../../crates/antecedent-design/src/decision_reliability/mc_error.rs) | For 64 alternating draws at `±2^600`, an IID standard error of `2^600 / sqrt(63)` is refused as non-finite. At scale `2^-600`, the reported error is zero. |
| 11 | Beta quantile in [special.rs](../../crates/antecedent-stats/src/special.rs) | The median of Beta(1, `2^256`) is returned as `3.1115e-61` for `5.9861e-78`. The current search terminates before reaching the quantile's scale. |
| 12 | Upper regularized gamma in [special.rs](../../crates/antecedent-stats/src/special.rs) | At shape `2^-64` and argument `1/2`, returns zero for approximately `3.03454e-20`. |
| 13 | Student-t survival probability in [special.rs](../../crates/antecedent-stats/src/special.rs) | At one degree of freedom and `t = 1e163`, the beta argument underflows. The survival function returns zero for the representable Cauchy tail `3.18310e-164`. |
| 14 | Mediation sensitivity in [mediation_sensitivity.rs](../../crates/antecedent-validate/src/mediation_sensitivity.rs) | Intermediate products return infinity for the finite effect `2^599` and zero for the finite effect `2^-601`. The cross-world sensitivity curve also returns negative infinity for a finite effect near `-0.57735`. |
| 15 | Beta moment evaluation in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Balanced shapes `2^600` and `2^-600` give `NaN` for variances `2^-603` and `1/4`. Balanced shapes `2^1023` give mean zero for `1/2`. |
| 16 | Weighted mean in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | A single `0.5` observation with weight `2^-1074` returns zero for `0.5`. The lower tail expectation also returns zero for a constant boundary atom `0.5` at tail mass `2^-1074`. |
| 17 | Gamma prior variance in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Shape and rate `2^-600` yield infinity for `2^600`. The rate square rounds to zero before division. |
| 18 | Gamma moment matching in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | A mean and variance of `2^600` are rejected although the shape `2^600` and rate `1` are representable. |
| 19 | Beta moment matching in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | A mean `1/2` and variance `2^-1026` are rejected although both shapes round to `2^1023`. |
| 20 | Log beta normalization in [special.rs](../../crates/antecedent-stats/src/special.rs) | `ln_beta(2^1023, 2^1023)` returns `NaN` for approximately `-1.246065927941784e308`. |
| 21 | Poisson log mass in [special.rs](../../crates/antecedent-stats/src/special.rs) | At count `2^1023` and rate `2^1020`, the intermediate count times log ratio overflows. The log mass and the resulting [Poisson log score](../../crates/antecedent/src/analysis/association.rs) lose the finite magnitude `1.0826081454104125e308`. |
| 22 | Gaussian log density in [special.rs](../../crates/antecedent-kernels/src/special.rs) | Scale `2^-1074` produces `-∞` one standard deviation from the mean and `NaN` at the mean. Opposite observations and means at `±2^1023` also give `-∞` for a finite density at two standard deviations. The same residual overflow affects the Gaussian validation log score and PIT. |
| 23 | Population moments in [divergence.rs](../../crates/antecedent-stats/src/divergence.rs) | Identical observations at `2^1023` produce infinite mean and variance. Two adjacent observations starting at `2^52` produce variance `0.5` for `0.25`, affecting the moments used by attribution and distribution change. |
| 24 | Pearson correlation in [parcorr.rs](../../crates/antecedent-kernels/src/parcorr.rs) | Adding the exactly representable offset `2^52` changes a valid correlation from `0.9733285267845752` to `0.9486832980505138`. Both kernel modes agree on the wrong shifted result. |
| 25 | Distance correlation in [dcor.rs](../../crates/antecedent-stats/src/dcor.rs) | Scaling before subtracting the offset changes an exact reference correlation `0.9789355686` to `0.9921562572`. |
| 26 | GPDC narrow kernel in [gpdc.rs](../../crates/antecedent-stats/src/ci/advanced/gpdc.rs) and [nystrom.rs](../../crates/antecedent-stats/src/ci/advanced/nystrom.rs) | Bandwidth `1e-200` should preserve the block kernel observed at `0.01`. Both GPDC modes refuse factorization. |
| 27 | GPDC response scales in [gpdc.rs](../../crates/antecedent-stats/src/ci/advanced/gpdc.rs) | Both GPDC modes deny valid nonconstant targets at scales `1e±200`, although identical columns give statistic `1` and `p=.01` at scale one. |
| 28 | Partial-correlation scale in [residualize.rs](../../crates/antecedent-stats/src/ci/residualize.rs) | Weighted analytic and unweighted shuffled tests reject identical nonconstant targets at scales `1e±200`. The unweighted analytic route gives the exact correlation `1`. |
| 29 | Gaussian sample-mean likelihood in [preposterior.rs](../../crates/antecedent-design/src/preposterior.rs) | Subnormal observation variance causes refusal for a finite log likelihood `371.647671`. Squaring a residual of `2^512` returns `-∞` for a representable log likelihood `-2^1023`. |
| 30 | Binomial mode mass in [count_draws.rs](../../crates/antecedent-kernels/src/count_draws.rs) | For `n = 2^45` and `p = 2^-45`, rounded log-factorial subtraction inflates `P(X = 1)` from about `0.36787944117144755` to `0.389994311759242`. The seed-267 draw returns `1`, although its uniform input lies in the mass allocated to `2` by the sampler’s mode-first order. |

The order favors widely reused kernels and loss of valid probabilities.
Repeated shadow warnings require an independent expected result before they
count as defects. The precision observations from the earlier native run
remain below for reference.

## Replays

Use `python3 tools/numerical-integrity/run.py -p <package> --case '<glob>'` for a
standalone oracle. Check out the recorded source snapshot to reproduce the
original failures.

| Order | Package | Case glob |
| --- | --- | --- |
| 1 | `antecedent-stats` | `*cusum*` |
| 2 | `antecedent-kernels` | `*masked_second_moments*`, `*masked_covariance*` |
| 3 | `antecedent-kernels` | `*masked_mean*` |
| 4 | `antecedent-kernels` | `*welford*` |
| 7 | `antecedent-model` | `*tanh_mechanism*` |
| 8 | `antecedent-model` | `*gaussian_sufficient*` |
| 9 | `antecedent-model` | `*posterior_draw_summaries*` |
| 10 | `antecedent-design` | `*iid_monte_carlo_error*` |
| 11 | `antecedent-stats` | `*beta_quantile*` |
| 12 | `antecedent-stats` | `*upper_gamma*` |
| 13 | `antecedent-stats` | `*student_t*` |
| 15 | `antecedent-prob` | `*balanced_beta*` |
| 16 | `antecedent-kernels` | `*weighted_mean*` |
| 17 | `antecedent-prob` | `*gamma_prior_variance*` |
| 18 | `antecedent-prob` | `*gamma_from_moments*` |
| 19 | `antecedent-prob` | `*beta_from_moments*` |
| 20 | `antecedent-stats` | `*ln_beta*` |
| 21 | `antecedent-stats` | `*poisson_log_mass*` |
| 22 | `antecedent-kernels` | `*gaussian_log_density*` |
| 23 | `antecedent-stats` | `*population_moments*` |
| 24 | `antecedent-kernels` | `*pearson_correlation*` |
| 30 | `antecedent-kernels` | `*binomial_mode_mass*` |

The focused engineering regressions below exercise corrections in the current
checkout. Use `cargo test -p <package> --features development --lib <test>`.

| Order | Package | Regression test |
| --- | --- | --- |
| 5 | `antecedent-kernels` | `compensated_sum_survives_overflowing_partial_total` |
| 6 | `antecedent-kernels` | `sample_std_is_stable_under_large_exact_shift` |
| 6 | `antecedent-core` | `pooled_scale_recovers_shifted_and_extreme_outcomes` |
| 14 | `antecedent-validate` | `sensitivity_preserves_ordinary_bits_and_handles_extreme_scales` |
| 16 | `antecedent-design` | `fractional_tail_retains_subnormal_boundary_mass` |
| 25 | `antecedent-stats` | `extreme_nearby_values_preserve_distance_ratios` |
| 26 | `antecedent-stats` | `narrow_rbf_keeps_ties_and_resolves_scale` |
| 27 | `antecedent-stats` | `extreme_gpdc_targets_are_scaled_without_changing_ordinary_inputs` |
| 28 | `antecedent-stats` | `weighted_and_shuffled_partial_correlations_survive_extreme_response_scales` |
| 29 | `antecedent-design` | `gaussian_likelihood_preserves_ordinary_bits_and_handles_extremes` |

The kernel tests for GPDC cover the numerical operations shared by Exact and
Nyström. Independent route replays found that a bandwidth of `1e-200` produced
the same block kernel as `0.01` after the correction. Identical nonconstant
targets at scales `1e-200` and `1e200` produced statistic `1` and `p = .01` in
both routes.

The exact arithmetic checks are portable. The Linux shadow run measures the
current build and reports unvisited workspace sites and instrumentation gaps.
Untested features, branches, and input regimes remain open coverage.

## Earlier native unit-test review queue

The bounded native run produced 124 warning groups from 51,748 reports and reached 2,806 of 13,296 inventoried sites in the selected build. The kernel and probability test binaries finished. The statistics binary reached its 160-second limit. The wider workspace runs reached their runner limit before publishing warning or coverage reports.

The existing Cargo library tests produced the ranked precision observations below.
Each row names the exact test that emitted its representative warning. Replay
one or more tests in a package with `--shadow-unit-tests -p <package> --unit-test <test>`
and `--shadow-clang <clang>`. Apply an independent numerical check before treating
an observation as a fix item.

| Package | Source | Exact unit test | Shadow observation |
| --- | --- | --- | --- |
| `antecedent-prob` | [numeric.rs at line 446](../../crates/antecedent-kernels/src/numeric.rs#L446) | `mcmc_stats::tests::parallel_summary_is_bit_identical_to_the_serial_summary` | representable nonzero rounded to zero |
| `antecedent-kernels` | [parcorr.rs at line 1108](../../crates/antecedent-kernels/src/parcorr.rs#L1108) | `parcorr::tests::shared_elimination_and_batch_cache_are_bit_identical_to_two_solves` | representable nonzero rounded to zero |
| `antecedent-kernels` | [posterior_reduce.rs at line 55](../../crates/antecedent-kernels/src/posterior_reduce.rs#L55) | `posterior_reduce::tests::std_of_one_draw_is_undefined_not_zero` | representable nonzero rounded to zero |
| `antecedent-kernels` | [special.rs at line 117](../../crates/antecedent-kernels/src/special.rs#L117) | `special::tests::erfc_reflection_and_saturation` | representable nonzero rounded to zero |
| `antecedent-prob` | [conjugate_counts.rs at line 633](../../crates/antecedent-prob/src/conjugate_counts.rs#L633) | `conjugate_counts::tests::predictive_gamma_pmf_survives_overflowing_rate_denominators` | representable nonzero rounded to zero |
| `antecedent-prob` | [external_prior.rs at line 1061](../../crates/antecedent-prob/src/external_prior.rs#L1061) | `external_prior::tests::composition_refuses_malformed_weights_sources_and_mixtures` | representable nonzero rounded to zero |
| `antecedent-prob` | [external_prior.rs at line 1216](../../crates/antecedent-prob/src/external_prior.rs#L1216) | `external_prior::tests::power_compose_keeps_dense_source_correlation` | representable nonzero rounded to zero |
| `antecedent-prob` | [external_prior.rs at line 596](../../crates/antecedent-prob/src/external_prior.rs#L596) | `external_prior::tests::composition_preserves_small_positive_variances_and_refuses_underflowed_zero` | representable nonzero rounded to zero |
| `antecedent-prob` | [external_prior.rs at line 59](../../crates/antecedent-prob/src/external_prior.rs#L59) | `external_prior::tests::applied_alpha_override` | representable nonzero rounded to zero |
| `antecedent-prob` | [gaussian_target.rs at line 227](../../crates/antecedent-prob/src/gaussian_target.rs#L227) | `gaussian_target::tests::shared_offset_matches_row_reference_at_rounding_scale` | representable nonzero rounded to zero |
| `antecedent-prob` | [likelihood_terms.rs at line 366](../../crates/antecedent-prob/src/likelihood_terms.rs#L366) | `likelihood_terms::tests::review_zero_weight_rows_equal_deleted_rows` | representable nonzero rounded to zero |
| `antecedent-prob` | [likelihood_terms.rs at line 648](../../crates/antecedent-prob/src/likelihood_terms.rs#L648) | `likelihood_terms::tests::binary_logit_terminal_value_matches_general_terms_by_bits` | representable nonzero rounded to zero |
| `antecedent-prob` | [likelihood_terms.rs at line 768](../../crates/antecedent-prob/src/likelihood_terms.rs#L768) | `likelihood_terms::tests::review_probit_retains_upper_tail_log_probability` | representable nonzero rounded to zero |
| `antecedent-prob` | [mcmc_stats.rs at line 480](../../crates/antecedent-prob/src/mcmc_stats.rs#L480) | `hmc::tests::adapted_metric_samples_a_badly_scaled_design` | representable nonzero rounded to zero |
| `antecedent-prob` | [mcmc_stats.rs at line 666](../../crates/antecedent-prob/src/mcmc_stats.rs#L666) | `mcmc_stats::tests::paired_lags_are_bit_identical_to_single_lags` | representable nonzero rounded to zero |
| `antecedent-kernels` | [cholesky.rs at line 248](../../crates/antecedent-kernels/src/cholesky.rs#L248) | `cholesky::tests::design_gram_factor_classifies_the_first_diagonal_overflow_midpoint` | precision-dependent branch |
| `antecedent-kernels` | [cholesky.rs at line 266](../../crates/antecedent-kernels/src/cholesky.rs#L266) | `cholesky::tests::design_gram_factor_handles_underflowing_norms_with_positive_diagonal` | precision-dependent branch |
| `antecedent-prob` | [gram.rs at line 79](../../crates/antecedent-kernels/src/gram.rs#L79) | `conjugate::scale_tests::covariance_remains_positive_when_the_pair_of_scales_overflows` | precision-dependent branch |
| `antecedent-kernels` | [numeric.rs at line 134](../../crates/antecedent-kernels/src/numeric.rs#L134) | `numeric::tests::cancelling_series_agrees_across_addition_order` | precision-dependent branch |
| `antecedent-kernels` | [numeric.rs at line 176](../../crates/antecedent-kernels/src/numeric.rs#L176) | `numeric::tests::sums_and_squares_overflow_or_underflow_before_their_moments` | precision-dependent branch |
| `antecedent-kernels` | [numeric.rs at line 85](../../crates/antecedent-kernels/src/numeric.rs#L85) | `tests::property_scalar_portable_random_strides_masks_nans` | precision-dependent branch |
| `antecedent-kernels` | [parcorr.rs at line 252](../../crates/antecedent-kernels/src/parcorr.rs#L252) | `parcorr::tests::extreme_scales_keep_pearson_and_partial_correlation_defined` | precision-dependent branch |
| `antecedent-kernels` | [portable.rs at line 81](../../crates/antecedent-kernels/src/portable.rs#L81) | `posterior_reduce::tests::reductions_recover_finite_moments_in_both_policies` | precision-dependent branch |
| `antecedent-kernels` | [scalar.rs at line 216](../../crates/antecedent-kernels/src/scalar.rs#L216) | `scalar::tests::standardizing_recovers_finite_scale_before_dividing` | precision-dependent branch |
| `antecedent-prob` | [scalar.rs at line 388](../../crates/antecedent-kernels/src/scalar.rs#L388) | `transport::tests::transport_moments_keep_scientific_units_under_extreme_weight_scales` | precision-dependent branch |
