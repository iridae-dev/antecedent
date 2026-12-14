# Prioritized numerical findings

This queue covers every independently confirmed failure from the current on-demand discovery run. It contains 13 fix items from 18 failing checks. The remaining 34 checks passed, as did 22 faer boundary checks. No production arithmetic was changed in this pass.

## Fix queue

| Order | Implementation | Confirmed failure |
| --- | --- | --- |
| 1 | CUSUM in [divergence.rs](../../crates/antecedent-stats/src/divergence.rs) | Shifted four-value case returns `0` for `0.75`. A shifted integer sweep disagrees with 293 of 320 exact results. The unshifted sweep passes. |
| 2 | Masked variance and covariance in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | Adjacent observations at a common offset return `0.5` for variance and covariance that both equal `0.25`. Covariance with constant finite `2^1023` returns `NaN` for zero. |
| 3 | Masked mean in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | `[2^53, 1, -2^53, 1]` returns `0.25` for `0.5`. |
| 4 | Streaming Welford in [welford.rs](../../crates/antecedent-kernels/src/welford.rs) | Finite weighted ingestion produces `NaN` scatter and masks a variance of `2^942` as zero. Opposite observations at magnitude `2^1023` produce an infinite mean instead of zero. |
| 5 | Beta quantile in [special.rs](../../crates/antecedent-stats/src/special.rs) | The median of Beta(1, `2^256`) is returned as `3.1115e-61` for `5.9861e-78`. The current search terminates before reaching the quantile's scale. |
| 6 | Upper regularized gamma in [special.rs](../../crates/antecedent-stats/src/special.rs) | At shape `2^-64` and argument `1/2`, returns zero for approximately `3.03454e-20`. |
| 7 | Student-t survival probability in [special.rs](../../crates/antecedent-stats/src/special.rs) | At one degree of freedom and `t = 1e163`, the beta argument underflows. The survival function returns zero for the representable Cauchy tail `3.18310e-164`. |
| 8 | Beta moment evaluation in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Balanced shapes `2^600` and `2^-600` give `NaN` for variances `2^-603` and `1/4`. Balanced shapes `2^1023` give mean zero for `1/2`. |
| 9 | Weighted mean in [scalar.rs](../../crates/antecedent-kernels/src/scalar.rs) | A single `0.5` observation with weight `2^-1074` returns zero for `0.5`. |
| 10 | Gamma prior variance in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | Shape and rate `2^-600` yield infinity for `2^600`. The rate square rounds to zero before division. |
| 11 | Gamma moment matching in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | A mean and variance of `2^600` are rejected although the shape `2^600` and rate `1` are representable. |
| 12 | Beta moment matching in [conjugate_moment_match.rs](../../crates/antecedent-prob/src/conjugate_moment_match.rs) | A mean `1/2` and variance `2^-1026` are rejected although both shapes round to `2^1023`. |
| 13 | Log beta normalization in [special.rs](../../crates/antecedent-stats/src/special.rs) | `ln_beta(2^1023, 2^1023)` returns `NaN` for approximately `-1.246065927941784e308`. |

The order favors widely reused kernels and loss of valid probabilities. The Gamma posterior recovery guard, sample standard deviation recovery guards, adjacent-value Welford case, and faer outputs retained passing independent checks for their original diagnostic cases. Repeated shadow warnings are leads for additional probes. They do not determine the queue by themselves.

## Replays

Use `python3 tools/numerical-integrity/run.py -p <package> --case '<glob>'` for one item.

| Order | Package | Case glob |
| --- | --- | --- |
| 1 | `antecedent-stats` | `*cusum*` |
| 2 | `antecedent-kernels` | `*masked_second_moments*`, `*masked_covariance*` |
| 3 | `antecedent-kernels` | `*masked_mean*` |
| 4 | `antecedent-kernels` | `*welford*` |
| 5 | `antecedent-stats` | `*beta_quantile*` |
| 6 | `antecedent-stats` | `*upper_gamma*` |
| 7 | `antecedent-stats` | `*student_t*` |
| 8 | `antecedent-prob` | `*balanced_beta*` |
| 9 | `antecedent-kernels` | `*weighted_mean*` |
| 10 | `antecedent-prob` | `*gamma_prior_variance*` |
| 11 | `antecedent-prob` | `*gamma_from_moments*` |
| 12 | `antecedent-prob` | `*beta_from_moments*` |
| 13 | `antecedent-stats` | `*ln_beta*` |

The exact arithmetic checks are portable. The Linux shadow run measures the current oracle build and reports unvisited workspace sites and instrumentation gaps separately. Untested features, branches, and input regimes remain open coverage.
