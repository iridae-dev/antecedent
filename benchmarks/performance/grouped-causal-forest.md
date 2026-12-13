# Grouped causal forest benchmark

The native grouped mean forest follows the existing tree draws, split scores,
honest arm means, fallback rules, and group reduction order. It skips
provisional placement-leaf outcomes and unused leaf dispersion. When a branch
has fewer than two arms in its honest estimation rows, every descendant would
use the same ancestor effect, so it stops routing that branch. The reference
runs the full original tree fitting operations with the same bag and tree RNG
streams. The benchmark compares the IEEE-754 bits of every point estimate and
variance component, plus complete-group counts and missing values.

The benchmark-only cross-fitted local-linear comparison fits five out-of-fold nuisance folds
with ordinary least squares for the marginal outcome and logistic regression for
treatment. Splits maximize residualized effect heterogeneity. At each fixed
profile, the forest pools local moments from honest estimation leaves with equal
total weight per contributing tree. It fits an unpenalized intercept and
ridge-regularized slopes using centered, range-scaled covariates. It withholds
profiles outside the observed coordinate ranges or with an unstable local
intercept. See [Local Linear Forests](https://doi.org/10.1080/10618600.2020.1831930)
and [Generalized Random Forests](https://doi.org/10.1214/18-AOS1709).

The coverage probe applies a normal interval to the first-order grouped
variance estimate. This variance treats the fitted nuisances as fixed. The
placement and estimation rows are disjoint within each tree, but their
cross-fitted predictions can share nuisance training data. The measurement
counts withheld intervals as misses and reports interval availability separately.
Composition does not receive intervals from either grouped method.

## Reproduce

Build the Rust library test harness with release optimization, 16 codegen units
and LTO disabled.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo test --release --offline -p antecedent-estimate --lib --no-run

path/to/antecedent_estimate grouped_local_linear_coverage_benchmark --ignored --nocapture --test-threads=1
path/to/antecedent_estimate grouped_local_linear_runtime_benchmark --ignored --nocapture --test-threads=1
```

The seeded serial fixtures use 200 trees in 50 half-sample groups, maximum depth six and a minimum leaf size
of eight. Coverage uses
fixed profiles at −1.5, 0, and 1.5, in independent synthetic data with one
standard normal adjustment. All scenarios use logistic assignment and additive
Gaussian outcome noise. The first three use constant, linear, and sinusoidal
treatment effects. The strong-confounding scenario uses a linear effect, a
steeper propensity slope, and quadratic outcome prognosis. Each comparison fits
the grouped mean reference, optimized grouped mean, and local-linear comparison
on the same simulated sample. It checks every grouped mean estimate and variance
component bit for bit before collecting error metrics. Timing excludes fixture preparation
and includes all work after the prepared problem, including the local-linear
nuisance fits and candidate variance. It uses three fixed profiles, one warmup
per method, and nine repetitions in rotating order. The eight-column timing
fixture adds seven independent standard normal adjustments.

## Results

Measured on macOS arm64 with Rust 1.97.1. Times are median milliseconds with
the observed min–max in parentheses. The reference and optimized grouped
mean outputs matched bit for bit in every timed repetition.

| Rows | Adjustments | Grouped mean reference | Grouped mean optimized | Change | Local-linear |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 800 | 1 | 18.74 (13.11–23.45) | 19.20 (13.34–24.63) | +2.5% | 14.44 (10.42–17.97) |
| 4000 | 1 | 89.78 (72.14–115.34) | 63.58 (53.01–118.47) | -29.2% | 65.49 (59.31–78.99) |
| 20000 | 8 | 1084.77 (864.94–1721.98) | 1079.51 (847.63–1291.36) | -0.5% | 1279.53 (831.60–1424.16) |

Bias is estimated CATE minus its known value. Coverage entries are
covered / available / total replications. Bias and RMSE use returned
points. All point estimates were available.

| Scenario | Rows | Profile | Mean bias | Local bias | Mean RMSE | Local RMSE | Mean coverage | Local coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 800 | -1.50 | +0.02257 | +0.00380 | 0.10901 | 0.09263 | 173 / 189 / 192 | 177 / 191 / 192 |
| constant | 800 | +0.00 | +0.01210 | +0.00896 | 0.08886 | 0.08854 | 167 / 188 / 192 | 164 / 187 / 192 |
| constant | 800 | +1.50 | +0.02231 | +0.00695 | 0.10127 | 0.09166 | 170 / 189 / 192 | 176 / 189 / 192 |
| linear | 800 | -1.50 | -0.02736 | +0.00761 | 0.13387 | 0.10877 | 164 / 179 / 192 | 181 / 191 / 192 |
| linear | 800 | +0.00 | +0.01301 | +0.00785 | 0.10664 | 0.10368 | 172 / 190 / 192 | 170 / 191 / 192 |
| linear | 800 | +1.50 | +0.09709 | -0.00170 | 0.15766 | 0.10288 | 159 / 185 / 192 | 174 / 191 / 192 |
| curved | 800 | -1.50 | +0.08625 | +0.06385 | 0.15093 | 0.12229 | 161 / 185 / 192 | 161 / 189 / 192 |
| curved | 800 | +0.00 | +0.01513 | +0.00988 | 0.11037 | 0.10352 | 168 / 192 / 192 | 170 / 191 / 192 |
| curved | 800 | +1.50 | -0.03624 | -0.02916 | 0.11503 | 0.11012 | 171 / 187 / 192 | 171 / 189 / 192 |
| strong | 800 | -1.50 | -0.12563 | -0.06219 | 0.20180 | 0.57626 | 160 / 183 / 192 | 160 / 190 / 192 |
| strong | 800 | +0.00 | +0.01479 | -0.00544 | 0.10721 | 0.18381 | 171 / 189 / 192 | 172 / 192 / 192 |
| strong | 800 | +1.50 | +0.28655 | -0.06944 | 0.36592 | 0.41009 | 152 / 186 / 192 | 165 / 192 / 192 |
| strong | 2000 | -1.50 | -0.06955 | +0.02834 | 0.14210 | 0.29963 | 112 / 123 / 128 | 120 / 127 / 128 |
| strong | 2000 | +0.00 | +0.01535 | -0.00220 | 0.08530 | 0.16651 | 116 / 127 / 128 | 113 / 126 / 128 |
| strong | 2000 | +1.50 | +0.02985 | -0.08790 | 0.12161 | 0.25054 | 106 / 122 / 128 | 117 / 128 / 128 |

The 4,000-row comparison shows a clear grouped-mean runtime reduction. The
800-row and eight-adjustment runs show differences small relative to their
run-to-run ranges. The [individual timings](grouped-causal-forest-timing.csv)
include all nine repetitions in each cell.

Local-linear reduced absolute bias in 14 of 15 cells and RMSE in all nine
constant, linear, and curved cells. Under strong confounding it increased
RMSE at both sample sizes with the default outcome learner. In the 800-row
upper-tail cell, bias fell from +0.28655 to −0.06944 while RMSE rose from
0.36592 to 0.41009. Coverage improved from 152/192 to 165/192 in that cell.
Across the 15 cells, local-linear coverage ranged from 83.3% to 94.3% when
withheld intervals counted as misses. The grouped mean stays the single grouped estimator. The local-linear comparison
runs only in the benchmark harness, and grouped intervals stay outside composition.

The older grouped mean simulation was rerun on its original seeds and profiles
(−0.75, 0, and 0.75). It covered 677 of 768 cells including misses for
withheld intervals. The ordinary forest's exported artifact was byte-identical
to the branch-base artifact in the matched Python 3.11 development build.

## Current 3.2.0 artifact comparison

The published forest artifact matched the current `3.2.0` source tree,
`4ead9460eb10cdd6d1236fdb70ac7d597366179a`, in matched Python 3.11
development builds. The source tree is shared by merge commits
`c70b672747` and `0fd3fe9503`. The connected imputation, Sun–Abraham,
full Bayesian refutation, and linear omitted-variable-bias payloads also
matched byte for byte.
