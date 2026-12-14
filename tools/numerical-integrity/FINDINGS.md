# Prioritized numerical findings

This queue covers every independently confirmed failure from the current on-demand discovery runs. It contains 22 fix items from 30 failing checks. The remaining 34 checks passed, as did 22 faer boundary checks. No production arithmetic was changed in this pass.

## Fix queue

| Order | Implementation | Confirmed failure |
| --- | --- | --- |
| 1 | CUSUM in [divergence.rs](../../crates/antecedent-stats/src/divergence.rs) | Shifted four-value case returns `0` for `0.75`. A shifted integer sweep disagrees with 293 of 320 exact results. The unshifted sweep passes. |
| 2 | Masked variance and covariance in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | Adjacent observations at a common offset return `0.5` for variance and covariance that both equal `0.25`. Covariance with constant finite `2^1023` returns `NaN` for zero. |
| 3 | Masked mean in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | `[2^53, 1, -2^53, 1]` returns `0.25` for `0.5`. |
| 4 | Streaming Welford in [welford.rs](../../crates/antecedent-kernels/src/welford.rs) | Finite weighted ingestion produces `NaN` scatter and masks a variance of `2^942` as zero. Opposite observations at magnitude `2^1023` produce an infinite mean instead of zero. |
| 5 | Tanh mechanism derivatives in [nonlinear_equilibrium.rs](../../crates/antecedent-model/src/nonlinear_equilibrium.rs) | The endogenous derivative at input `-20` returns zero for approximately `1.69934e-17` when the activation rounds to saturation. |
| 6 | Gaussian sufficient statistics in [observation_uncertainty.rs](../../crates/antecedent-model/src/observation_uncertainty.rs) | The intercept cross term for outcomes `[2^53, 1, -2^53, 1]` returns `1` for `2`. |
| 7 | Posterior draw summaries in [observation_uncertainty.rs](../../crates/antecedent-model/src/observation_uncertainty.rs) | The mean of two draws at `2^1023` overflows. Sample standard deviation for `[-2^600, 0, 2^600]` returns infinity for `2^600`. |
| 8 | Monte Carlo standard errors in [mc_error.rs](../../crates/antecedent-design/src/decision_reliability/mc_error.rs) | For 64 alternating draws at `±2^600`, an IID standard error of `2^600 / sqrt(63)` is refused as non-finite. At scale `2^-600`, the reported error is zero. |
| 9 | Beta quantile in [special.rs](../../crates/antecedent-stats/src/special.rs) | The median of Beta(1, `2^256`) is returned as `3.1115e-61` for `5.9861e-78`. The current search terminates before reaching the quantile's scale. |
| 10 | Upper regularized gamma in [special.rs](../../crates/antecedent-stats/src/special.rs) | At shape `2^-64` and argument `1/2`, returns zero for approximately `3.03454e-20`. |
| 11 | Student-t survival probability in [special.rs](../../crates/antecedent-stats/src/special.rs) | At one degree of freedom and `t = 1e163`, the beta argument underflows. The survival function returns zero for the representable Cauchy tail `3.18310e-164`. |
| 12 | Beta moment evaluation in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Balanced shapes `2^600` and `2^-600` give `NaN` for variances `2^-603` and `1/4`. Balanced shapes `2^1023` give mean zero for `1/2`. |
| 13 | Weighted mean in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | A single `0.5` observation with weight `2^-1074` returns zero for `0.5`. |
| 14 | Gamma prior variance in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Shape and rate `2^-600` yield infinity for `2^600`. The rate square rounds to zero before division. |
| 15 | Gamma moment matching in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | A mean and variance of `2^600` are rejected although the shape `2^600` and rate `1` are representable. |
| 16 | Beta moment matching in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | A mean `1/2` and variance `2^-1026` are rejected although both shapes round to `2^1023`. |
| 17 | Log beta normalization in [special.rs](../../crates/antecedent-stats/src/special.rs) | `ln_beta(2^1023, 2^1023)` returns `NaN` for approximately `-1.246065927941784e308`. |
| 18 | Poisson log mass in [special.rs](../../crates/antecedent-stats/src/special.rs) | At count `2^1023` and rate `2^1020`, the intermediate count times log ratio overflows. The log mass and the resulting [Poisson log score](../../crates/antecedent/src/analysis/association.rs) lose the finite magnitude `1.0826081454104125e308`. |
| 19 | Gaussian log density in [special.rs](../../crates/antecedent-kernels/src/special.rs) | Scale `2^-1074` produces `-∞` one standard deviation from the mean and `NaN` at the mean. Opposite observations and means at `±2^1023` also give `-∞` for a finite density at two standard deviations. |
| 20 | Population moments in [divergence.rs](../../crates/antecedent-stats/src/divergence.rs) | Identical observations at `2^1023` produce infinite mean and variance. Two adjacent observations starting at `2^52` produce variance `0.5` for `0.25`, affecting the moments used by attribution and distribution change. |
| 21 | Pearson correlation in [parcorr.rs](../../crates/antecedent-kernels/src/parcorr.rs) | Adding the exactly representable offset `2^52` changes a valid correlation from `0.9733285267845752` to `0.9486832980505138`. Both kernel modes agree on the wrong shifted result. |
| 22 | Binomial mode mass in [count_draws.rs](../../crates/antecedent-kernels/src/count_draws.rs) | For `n = 2^45` and `p = 2^-45`, rounded log-factorial subtraction inflates `P(X = 1)` from about `0.36787944117144755` to `0.389994311759242`. The seed-267 draw returns `1`, although its uniform input lies in the mass allocated to `2` by the sampler’s mode-first order. |

The order favors widely reused kernels and loss of valid probabilities. The Gamma posterior recovery guard, sample standard deviation recovery guards, adjacent-value Welford case, and faer outputs retained passing independent checks for their original diagnostic cases. Repeated shadow warnings are leads for additional probes. They do not determine the queue by themselves.

## Replays

Use `python3 tools/numerical-integrity/run.py -p <package> --case '<glob>'` for one item.

| Order | Package | Case glob |
| --- | --- | --- |
| 1 | `antecedent-stats` | `*cusum*` |
| 2 | `antecedent-kernels` | `*masked_second_moments*`, `*masked_covariance*` |
| 3 | `antecedent-kernels` | `*masked_mean*` |
| 4 | `antecedent-kernels` | `*welford*` |
| 5 | `antecedent-model` | `*tanh_mechanism*` |
| 6 | `antecedent-model` | `*gaussian_sufficient*` |
| 7 | `antecedent-model` | `*posterior_draw_summaries*` |
| 8 | `antecedent-design` | `*iid_monte_carlo_error*` |
| 9 | `antecedent-stats` | `*beta_quantile*` |
| 10 | `antecedent-stats` | `*upper_gamma*` |
| 11 | `antecedent-stats` | `*student_t*` |
| 12 | `antecedent-prob` | `*balanced_beta*` |
| 13 | `antecedent-kernels` | `*weighted_mean*` |
| 14 | `antecedent-prob` | `*gamma_prior_variance*` |
| 15 | `antecedent-prob` | `*gamma_from_moments*` |
| 16 | `antecedent-prob` | `*beta_from_moments*` |
| 17 | `antecedent-stats` | `*ln_beta*` |
| 18 | `antecedent-stats` | `*poisson_log_mass*` |
| 19 | `antecedent-kernels` | `*gaussian_log_density*` |
| 20 | `antecedent-stats` | `*population_moments*` |
| 21 | `antecedent-kernels` | `*pearson_correlation*` |
| 22 | `antecedent-kernels` | `*binomial_mode_mass*` |

The exact arithmetic checks are portable. The Linux shadow run measures the current oracle build and reports unvisited workspace sites and instrumentation gaps separately. Untested features, branches, and input regimes remain open coverage.
