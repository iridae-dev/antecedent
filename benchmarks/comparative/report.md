# External baseline vs fresh and prepared Antecedent execution

[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)

[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.615 ms (1.00×) | 0.842 ms (3.10×) | 0.537 ms (4.81×) | 0.850 ms (3.07×) | **0.419 ms (6.24×)** ✅ |
| counterfactual (dowhy) | 1.821 ms (1.00×) | 0.553 ms (3.33×) | 0.228 ms (7.96×) | 0.548 ms (3.32×) | **0.119 ms (15.38×)** ✅ |
| pcmci (tigramite) | 19.798 ms (1.00×) | 1.886 ms (10.49×) | 1.513 ms (13.18×) | 1.347 ms (14.71×) | **1.202 ms (16.32×)** ✅ |
| ges (causal-learn) | 3.045 ms (1.00×) | 1.242 ms (2.48×) | 0.897 ms (3.40×) | 0.744 ms (4.16×) | **0.631 ms (4.84×)** ✅ |
| fci (causal-learn) | 0.916 ms (1.00×) | 0.800 ms (1.14×) | 0.502 ms (1.81×) | 0.352 ms (2.59×) | **0.266 ms (3.46×)** ✅ |
| mediation (numpy) | 0.512 ms (1.00×) | 4.382 ms (0.12×) | 2.028 ms (0.25×) | 1.367 ms (0.37×) | **0.071 ms (7.26×)** ✅ |
| pc (causal-learn) | 0.831 ms (1.00×) | 0.795 ms (1.05×) | 0.497 ms (1.67×) | 0.343 ms (2.41×) | **0.261 ms (3.18×)** ✅ |
| adjustment (statsmodels) | 0.488 ms (1.00×) | 3.661 ms (0.13×) | 1.159 ms (0.42×) | 1.630 ms (0.30×) | **0.072 ms (6.79×)** ✅ |
| aipw (doubleml) | 22.668 ms (1.00×) | 11.110 ms (2.05×) | 12.118 ms (1.87×) | 7.888 ms (2.89×) | **6.125 ms (3.69×)** ✅ |
| survival (lifelines) | 6.159 ms (1.00×) | 2.514 ms (2.42×) | 0.919 ms (6.57×) | 1.201 ms (4.98×) | **0.313 ms (19.78×)** ✅ |
| conformal (mapie) | 0.273 ms (1.00×) | 0.186 ms (1.45×) | **0.160 ms (1.69×)** ✅ | — | — |
| posterior (scipy) | 0.130 ms (1.00×) | 0.088 ms (1.49×) | **0.088 ms (1.49×)** ✅ | — | — |
| lingam (lingam) | 12.094 ms (1.00×) | 9.065 ms (1.33×) | 8.649 ms (1.39×) | 8.522 ms (1.41×) | **8.331 ms (1.44×)** ✅ |
| forecast (hierarchicalforecast) | 0.371 ms (1.00×) | 0.383 ms (0.98×) | 0.281 ms (1.32×) | 0.306 ms (1.22×) | **0.214 ms (1.73×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.234 ms (1.00×) | 0.311 ms (3.91×) | 0.185 ms (6.55×) | 0.307 ms (3.84×) | **0.085 ms (13.93×)** ✅ |
| counterfactual (dowhy) | 1.183 ms (1.00×) | 0.325 ms (3.69×) | 0.169 ms (7.11×) | 0.309 ms (3.80×) | **0.057 ms (20.15×)** ✅ |
| pcmci (tigramite) | 5.385 ms (1.00×) | 0.551 ms (9.77×) | 0.375 ms (14.33×) | 0.323 ms (16.84×) | **0.214 ms (24.85×)** ✅ |
| ges (causal-learn) | 2.875 ms (1.00×) | 0.483 ms (5.89×) | 0.326 ms (8.80×) | 0.275 ms (10.35×) | **0.184 ms (15.90×)** ✅ |
| fci (causal-learn) | 0.719 ms (1.00×) | 0.371 ms (1.92×) | 0.242 ms (3.00×) | 0.207 ms (3.46×) | **0.120 ms (5.96×)** ✅ |
| mediation (numpy) | 0.117 ms (1.00×) | 2.388 ms (0.05×) | 0.423 ms (0.27×) | 1.298 ms (0.09×) | **0.063 ms (1.84×)** ✅ |
| pc (causal-learn) | 0.615 ms (1.00×) | 0.347 ms (1.78×) | 0.223 ms (2.77×) | 0.191 ms (3.25×) | **0.109 ms (5.62×)** ✅ |
| adjustment (statsmodels) | 0.145 ms (1.00×) | 2.411 ms (0.06×) | 0.428 ms (0.34×) | 1.288 ms (0.11×) | **0.063 ms (2.31×)** ✅ |
| aipw (doubleml) | 9.567 ms (1.00×) | 3.364 ms (2.88×) | 1.540 ms (6.13×) | 2.038 ms (4.57×) | **0.700 ms (13.35×)** ✅ |
| survival (lifelines) | 6.018 ms (1.00×) | 1.776 ms (3.35×) | 0.356 ms (16.95×) | 0.990 ms (6.19×) | **0.097 ms (62.22×)** ✅ |
| conformal (mapie) | 0.183 ms (1.00×) | 0.055 ms (3.29×) | **0.044 ms (4.08×)** ✅ | — | — |
| posterior (scipy) | 0.134 ms (1.00×) | 0.059 ms (2.28×) | **0.055 ms (2.43×)** ✅ | — | — |
| lingam (lingam) | 4.551 ms (1.00×) | 1.144 ms (3.95×) | 0.969 ms (4.66×) | 0.926 ms (4.87×) | **0.794 ms (5.64×)** ✅ |
| forecast (hierarchicalforecast) | 0.099 ms (1.00×) | 0.173 ms (0.57×) | 0.095 ms (1.04×) | 0.113 ms (0.88×) | **0.040 ms (2.44×)** ✅ |

## Bayesian sampling

Higher effective samples per second (ESS/s) is better. Each cell gives the median of four independent runs using the lower ESS of the two logistic regression coefficients. Timings include 500 warmup and 1,000 retained steps per chain across four sequential chains. NumPyro uses a precompiled JAX loop. Antecedent uses the Rust sampler directly.

| Sampler | Antecedent bulk ESS/s | NumPyro bulk ESS/s | Antecedent tail ESS/s | NumPyro tail ESS/s | Maximum split R̂ across both |
|---|---:|---:|---:|---:|---:|
| NUTS | 619,213 | 51,818 | 475,763 | 37,446 | 1.0019 |
| HMC | 236,975 | 287,241 | 351,798 | 106,255 | 1.0050 |

The two samplers target the same binomial logistic posterior. NUTS reports divergences and tree depth. Antecedent’s fixed-step HMC API does not expose divergence counts. [Diagnostic gates](specialist.md) · [Raw chain diagnostics](sampling.json)

## Specialist comparisons

Medians in milliseconds over 12 calls after a warmup. Speed factors here are ratios of medians. These comparisons cover the stated outputs on individual fixtures. They do not enter the headline counts. Rust rows time numerical kernels. Python rows include library-specific result construction. Sharp RD matches the conventional jump and HC0 standard error. Antecedent also performs 199 bootstrap refits while rdrobust computes bias-corrected quantities. The sequential DR reference implements the same score with fewer checks. [Methods and limitations](specialist.md) · [Raw timings](specialist.json)

| Workload | Path | Reference | Antecedent (ms) | Reference (ms) | Antecedent speed |
|---|---|---|---:|---:|---|
| ODE · 2 states · 1:1 | Python | SciPy RK45 | 0.1140 | 0.3910 | 3.43× faster |
| ODE · 2 states · 100:1 | Python | SciPy RK45 | 0.2437 | 2.5619 | 10.51× faster |
| ODE · 2 states · 1000:1 | Python | SciPy RK45 | 0.5405 | 8.4085 | 15.56× faster |
| ODE · 8 states · 1:1 | Python | SciPy RK45 | 0.1504 | 0.3866 | 2.57× faster |
| ODE · 8 states · 100:1 | Python | SciPy RK45 | 0.7114 | 3.2724 | 4.60× faster |
| ODE · 8 states · 1000:1 | Python | SciPy RK45 | 1.5035 | 8.4521 | 5.62× faster |
| ODE · 32 states · 1:1 | Python | SciPy RK45 | 0.5476 | 0.4149 | 1.32× slower |
| ODE · 32 states · 100:1 | Python | SciPy RK45 | 4.2286 | 3.2101 | 1.32× slower |
| ODE · 32 states · 1000:1 | Python | SciPy RK45 | 9.6558 | 8.7056 | 1.11× slower |
| Weighted refit · 1000 × 8 · full rank | Rust | SciPy GELSY | 0.0911 | 0.2654 | 2.91× faster |
| Weighted refit · 1000 × 8 · rank deficient | Rust | SciPy GELSY | 0.1228 | 0.2525 | 2.06× faster |
| Sharp RD · 1000 rows | Python | rdrobust | 4.6688 | 0.8788 | 5.31× slower |
| Two-period fixed effects · 1000 subjects | Python | PyFixest | 6.5080 | 7.4392 | 1.14× faster |
| Matching · 1000 rows | Python | SciPy cKDTree + OLS | 2.4341 | 0.5751 | 4.23× slower |
| Weighted refit · 10000 × 8 · full rank | Rust | SciPy GELSY | 0.4429 | 0.8259 | 1.86× faster |
| Weighted refit · 10000 × 8 · rank deficient | Rust | SciPy GELSY | 0.5691 | 0.8004 | 1.41× faster |
| Sharp RD · 10000 rows | Python | rdrobust | 25.4961 | 2.9083 | 8.77× slower |
| Two-period fixed effects · 10000 subjects | Python | PyFixest | 48.0708 | 12.6868 | 3.79× slower |
| Matching · 10000 rows | Python | SciPy cKDTree + OLS | 7.6823 | 5.4509 | 1.41× slower |
| Matching · 100000 rows | Python | SciPy cKDTree + OLS | 60.3576 | 64.3394 | 1.07× faster |
| Synthetic control · 4 donors | Python | SciPy SLSQP | 2.0112 | 1.1676 | 1.72× slower |
| Synthetic control · 8 donors | Python | SciPy SLSQP | 3.9788 | 3.9029 | 1.02× slower |
| Cross-fitted sequential DR · 2 decisions | Python | SciPy OLS + NumPy scores | 7.6850 | 0.2976 | 25.83× slower |
| Cross-fitted sequential DR · 8 decisions | Python | SciPy OLS + NumPy scores | 15.0367 | 0.5795 | 25.95× slower |
| Cross-fitted sequential DR · 16 decisions | Python | SciPy OLS + NumPy scores | 25.4673 | 1.0686 | 23.83× slower |
| Front-door ID · 1 mediator | Python | y0 | 0.4080 | 0.3911 | 1.04× slower |
| Front-door ID · 3 mediators | Python | y0 | 0.3872 | 0.6931 | 1.79× faster |
| Front-door ID · 6 mediators | Python | y0 | 0.4029 | 1.3865 | 3.44× faster |
| Exact Shapley · 6 players | Rust | SHAP Exact | 0.0011 | 0.1733 | 156.95× faster |
| Exact Shapley · 10 players | Rust | SHAP Exact | 0.0434 | 0.5356 | 12.35× faster |
| Exact Shapley · 12 players | Rust | SHAP Exact | 0.1975 | 1.6701 | 8.46× faster |
| Preference bounds · box | Python | SciPy HiGHS | 0.3459 | 1.9977 | 5.77× faster |
| Preference bounds · coupled | Python | SciPy HiGHS | 0.3347 | 2.2173 | 6.63× faster |

## Discovery scaling and Kalman results

These exploratory Python runs use one seeded dataset per configuration. They are separate from the 14 headline workloads. Times are medians in milliseconds. Speed factors use paired timings. [Methods](scaling.md) · [Raw timings](scaling.json)

### Fresh graph searches

Four paired rounds on 1,000 observations. PC and FCI use causal-learn. PCMCI uses Tigramite. All three latent FCI fixtures were excluded because endpoints differed.

| Search | Variables | Conditioning cap | Edges | Antecedent (ms) | External (ms) | Antecedent speed |
|---|---:|---:|---:|---:|---:|---|
| PC · sparse | 10 | 8 | 9 | 0.966 | 14.894 | 15.47× faster |
| PC · sparse | 25 | 23 | 24 | 2.876 | 157.610 | 54.81× faster |
| PC · sparse | 50 | 48 | 49 | 8.489 | 721.534 | 85.09× faster |
| PC · sparse | 100 | 98 | 99 | 134.621 | 5,007.549 | 37.02× faster |
| PCMCI · max lag 1 | 10 | 2 | 9 | 1.935 | 61.483 | 31.54× faster |
| PCMCI · max lag 3 | 10 | 2 | 9 | 4.187 | 188.977 | 44.27× faster |
| PCMCI · max lag 6 | 10 | 2 | 12 | 7.379 | 386.149 | 52.58× faster |
| PCMCI · max lag 12 | 10 | 2 | 14 | 13.932 | 766.040 | 54.71× faster |

### Kalman filtering and smoothing

Twelve paired rounds against statsmodels. Both models are bound before timing. Missing series omit every fifth observation.

| Operation | Periods | Missing | Antecedent (ms) | statsmodels (ms) | Antecedent speed |
|---|---:|---:|---:|---:|---|
| Filter | 1,000 | 0% | 0.954 | 0.549 | 1.74× slower |
| Smoother | 1,000 | 0% | 1.479 | 1.156 | 1.27× slower |
| Filter | 1,000 | 20% | 0.941 | 1.768 | 1.88× faster |
| Smoother | 1,000 | 20% | 1.479 | 2.393 | 1.62× faster |
| Filter | 10,000 | 0% | 8.574 | 4.816 | 1.78× slower |
| Smoother | 10,000 | 0% | 13.801 | 10.660 | 1.30× slower |
| Filter | 10,000 | 20% | 8.391 | 16.767 | 2.00× faster |
| Smoother | 10,000 | 20% | 13.790 | 23.300 | 1.69× faster |

## Timing boundaries

Python includes fresh declaration and execution for four studies. Prepared Python reruns their materialized studies. Discovery reruns searches on fresh or retained inputs. Both GCM queries use prefit models. Prepared Python binds the policy once.

Direct Rust prepares and executes an existing declaration. Prepared Rust reuses the materialized study. For forecast, direct Rust loads the artifact each time and prepared Rust reuses the loaded nowcast. Python likewise loads the artifact or reuses its prepared forecast. Posterior and conformal are standalone operations.

Adjustment and mediation use narrower regression references. See the [protocol](README.md) for details.

Optimized development builds on macOS-26.5.2-arm64-arm-64bit with Python 3.11.15 and rustc 1.97.1 (8bab26f4f 2026-07-14).
Runner revision `028b940291`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.91× faster (120/120) | 6.55× faster (120/120) | 3.84× faster (120/120) | 13.93× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.10× faster (120/120) | 4.81× faster (120/120) | 3.07× faster (120/120) | 6.24× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.69× faster (120/120) | 7.11× faster (120/120) | 3.80× faster (120/120) | 20.15× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.33× faster (120/120) | 7.96× faster (120/120) | 3.32× faster (120/120) | 15.38× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 9.77× faster (120/120) | 14.33× faster (120/120) | 16.84× faster (120/120) | 24.85× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.49× faster (120/120) | 13.18× faster (120/120) | 14.71× faster (120/120) | 16.32× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 5.89× faster (120/120) | 8.80× faster (120/120) | 10.35× faster (120/120) | 15.90× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.48× faster (120/120) | 3.40× faster (120/120) | 4.16× faster (120/120) | 4.84× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.92× faster (120/120) | 3.00× faster (120/120) | 3.46× faster (120/120) | 5.96× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.14× faster (115/120) | 1.81× faster (120/120) | 2.59× faster (120/120) | 3.46× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 20.41× slower (0/120) | 3.67× slower (0/120) | 11.23× slower (0/120) | 1.84× faster (120/120) |
| mediation | 10000 | numpy 2.4.6 | 8.53× slower (0/120) | 3.96× slower (0/120) | 2.68× slower (0/120) | 7.26× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.78× faster (120/120) | 2.77× faster (120/120) | 3.25× faster (120/120) | 5.62× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.05× faster (102/120) | 1.67× faster (120/120) | 2.41× faster (120/120) | 3.18× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 16.50× slower (0/120) | 2.93× slower (0/120) | 8.86× slower (0/120) | 2.31× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 7.59× slower (0/120) | 2.38× slower (0/120) | 3.38× slower (0/120) | 6.79× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.88× faster (120/120) | 6.13× faster (120/120) | 4.57× faster (119/120) | 13.35× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.05× faster (120/120) | 1.87× faster (120/120) | 2.89× faster (120/120) | 3.69× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.35× faster (120/120) | 16.95× faster (120/120) | 6.19× faster (120/120) | 62.22× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.42× faster (120/120) | 6.57× faster (120/120) | 4.98× faster (120/120) | 19.78× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.29× faster (120/120) | 4.08× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.45× faster (118/120) | 1.69× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.28× faster (120/120) | 2.43× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.49× faster (120/120) | 1.49× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 3.95× faster (120/120) | 4.66× faster (120/120) | 4.87× faster (120/120) | 5.64× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.33× faster (120/120) | 1.39× faster (120/120) | 1.41× faster (120/120) | 1.44× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.74× slower (0/120) | 1.04× faster (88/120) | 1.14× slower (11/120) | 2.44× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.02× slower (43/120) | 1.32× faster (120/120) | 1.22× faster (118/120) | 1.73× faster (120/120) |
