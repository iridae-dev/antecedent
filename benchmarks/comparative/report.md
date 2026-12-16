# External baseline vs fresh and prepared Antecedent execution

[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)

[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.481 ms (1.00×) | 0.817 ms (3.06×) | 0.523 ms (4.69×) | 0.807 ms (3.10×) | **0.406 ms (6.11×)** ✅ |
| counterfactual (dowhy) | 1.743 ms (1.00×) | 0.508 ms (3.45×) | 0.226 ms (7.69×) | 0.501 ms (3.47×) | **0.110 ms (15.96×)** ✅ |
| pcmci (tigramite) | 19.435 ms (1.00×) | 1.881 ms (10.31×) | 1.516 ms (12.80×) | 1.302 ms (14.89×) | **1.196 ms (16.28×)** ✅ |
| ges (causal-learn) | 2.908 ms (1.00×) | 1.142 ms (2.54×) | 0.841 ms (3.45×) | 0.677 ms (4.26×) | **0.588 ms (4.93×)** ✅ |
| fci (causal-learn) | 0.893 ms (1.00×) | 0.801 ms (1.11×) | 0.506 ms (1.77×) | 0.350 ms (2.56×) | **0.264 ms (3.37×)** ✅ |
| mediation (numpy) | 0.510 ms (1.00×) | 4.369 ms (0.12×) | 2.033 ms (0.25×) | 1.393 ms (0.37×) | **0.071 ms (7.04×)** ✅ |
| pc (causal-learn) | 0.846 ms (1.00×) | 0.810 ms (1.05×) | 0.519 ms (1.66×) | 0.350 ms (2.40×) | **0.265 ms (3.21×)** ✅ |
| adjustment (statsmodels) | 0.496 ms (1.00×) | 3.750 ms (0.13×) | 1.198 ms (0.41×) | 1.668 ms (0.29×) | **0.076 ms (6.40×)** ✅ |
| aipw (doubleml) | 22.673 ms (1.00×) | 10.946 ms (2.07×) | 12.112 ms (1.87×) | 7.817 ms (2.91×) | **6.111 ms (3.71×)** ✅ |
| survival (lifelines) | 6.232 ms (1.00×) | 2.606 ms (2.38×) | 0.963 ms (6.46×) | 1.230 ms (4.93×) | **0.322 ms (19.75×)** ✅ |
| conformal (mapie) | 0.264 ms (1.00×) | 0.184 ms (1.43×) | **0.157 ms (1.67×)** ✅ | — | — |
| posterior (scipy) | 0.132 ms (1.00×) | 0.089 ms (1.49×) | **0.085 ms (1.56×)** ✅ | — | — |
| lingam (lingam) | 12.156 ms (1.00×) | 9.112 ms (1.33×) | 8.703 ms (1.40×) | 8.533 ms (1.42×) | **8.372 ms (1.45×)** ✅ |
| forecast (hierarchicalforecast) | 0.365 ms (1.00×) | 0.366 ms (1.01×) | 0.272 ms (1.34×) | 0.294 ms (1.24×) | **0.209 ms (1.72×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.211 ms (1.00×) | 0.307 ms (3.91×) | 0.193 ms (6.29×) | 0.318 ms (3.81×) | **0.082 ms (14.33×)** ✅ |
| counterfactual (dowhy) | 1.009 ms (1.00×) | 0.268 ms (3.82×) | 0.135 ms (7.60×) | 0.259 ms (3.88×) | **0.045 ms (22.48×)** ✅ |
| pcmci (tigramite) | 5.475 ms (1.00×) | 0.594 ms (9.20×) | 0.423 ms (13.05×) | 0.347 ms (15.75×) | **0.223 ms (24.32×)** ✅ |
| ges (causal-learn) | 2.821 ms (1.00×) | 0.466 ms (6.15×) | 0.317 ms (8.88×) | 0.259 ms (10.81×) | **0.170 ms (16.47×)** ✅ |
| fci (causal-learn) | 0.690 ms (1.00×) | 0.363 ms (1.89×) | 0.240 ms (2.85×) | 0.200 ms (3.45×) | **0.116 ms (5.93×)** ✅ |
| mediation (numpy) | 0.119 ms (1.00×) | 2.499 ms (0.05×) | 0.463 ms (0.26×) | 1.330 ms (0.09×) | **0.064 ms (1.82×)** ✅ |
| pc (causal-learn) | 0.606 ms (1.00×) | 0.354 ms (1.73×) | 0.235 ms (2.59×) | 0.188 ms (3.23×) | **0.110 ms (5.57×)** ✅ |
| adjustment (statsmodels) | 0.135 ms (1.00×) | 2.250 ms (0.06×) | 0.417 ms (0.32×) | 1.234 ms (0.11×) | **0.059 ms (2.27×)** ✅ |
| aipw (doubleml) | 9.562 ms (1.00×) | 3.379 ms (2.86×) | 1.554 ms (6.16×) | 2.062 ms (4.63×) | **0.708 ms (13.51×)** ✅ |
| survival (lifelines) | 6.009 ms (1.00×) | 1.847 ms (3.25×) | 0.370 ms (16.27×) | 1.008 ms (5.98×) | **0.099 ms (60.22×)** ✅ |
| conformal (mapie) | 0.176 ms (1.00×) | 0.053 ms (3.32×) | **0.043 ms (4.04×)** ✅ | — | — |
| posterior (scipy) | 0.131 ms (1.00×) | 0.058 ms (2.27×) | **0.055 ms (2.39×)** ✅ | — | — |
| lingam (lingam) | 4.559 ms (1.00×) | 1.177 ms (3.95×) | 0.976 ms (4.67×) | 0.930 ms (4.91×) | **0.811 ms (5.64×)** ✅ |
| forecast (hierarchicalforecast) | 0.097 ms (1.00×) | 0.168 ms (0.58×) | 0.093 ms (1.05×) | 0.112 ms (0.88×) | **0.039 ms (2.47×)** ✅ |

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
| ODE · 2 states · 1:1 | Python | SciPy RK45 | 0.1270 | 0.4091 | 3.22× faster |
| ODE · 2 states · 100:1 | Python | SciPy RK45 | 0.2242 | 2.5483 | 11.37× faster |
| ODE · 2 states · 1000:1 | Python | SciPy RK45 | 0.5623 | 8.5628 | 15.23× faster |
| ODE · 8 states · 1:1 | Python | SciPy RK45 | 0.1488 | 0.3891 | 2.61× faster |
| ODE · 8 states · 100:1 | Python | SciPy RK45 | 0.7247 | 3.4067 | 4.70× faster |
| ODE · 8 states · 1000:1 | Python | SciPy RK45 | 1.5173 | 8.6512 | 5.70× faster |
| ODE · 32 states · 1:1 | Python | SciPy RK45 | 0.5316 | 0.3970 | 1.34× slower |
| ODE · 32 states · 100:1 | Python | SciPy RK45 | 4.1531 | 3.2072 | 1.29× slower |
| ODE · 32 states · 1000:1 | Python | SciPy RK45 | 9.6146 | 8.7234 | 1.10× slower |
| Weighted refit · 1000 × 8 · full rank | Rust | SciPy GELSY | 0.0986 | 0.2720 | 2.76× faster |
| Weighted refit · 1000 × 8 · rank deficient | Rust | SciPy GELSY | 0.1361 | 0.2599 | 1.91× faster |
| Sharp RD · 1000 rows | Python | rdrobust | 4.5404 | 0.8468 | 5.36× slower |
| Two-period fixed effects · 1000 subjects | Python | PyFixest | 7.5691 | 6.7558 | 1.12× slower |
| Matching · 1000 rows | Python | SciPy cKDTree + OLS | 2.7990 | 0.6312 | 4.43× slower |
| Weighted refit · 10000 × 8 · full rank | Rust | SciPy GELSY | 0.5045 | 0.9384 | 1.86× faster |
| Weighted refit · 10000 × 8 · rank deficient | Rust | SciPy GELSY | 0.6359 | 0.9093 | 1.43× faster |
| Sharp RD · 10000 rows | Python | rdrobust | 25.7244 | 3.0863 | 8.33× slower |
| Two-period fixed effects · 10000 subjects | Python | PyFixest | 61.9901 | 13.0052 | 4.77× slower |
| Matching · 10000 rows | Python | SciPy cKDTree + OLS | 7.3754 | 5.3233 | 1.39× slower |
| Matching · 100000 rows | Python | SciPy cKDTree + OLS | 61.7515 | 66.5150 | 1.08× faster |
| Synthetic control · 4 donors | Python | SciPy SLSQP | 2.3055 | 1.1941 | 1.93× slower |
| Synthetic control · 8 donors | Python | SciPy SLSQP | 4.3960 | 4.0366 | 1.09× slower |
| Cross-fitted sequential DR · 2 decisions | Python | SciPy OLS + NumPy scores | 8.5793 | 0.3218 | 26.66× slower |
| Cross-fitted sequential DR · 8 decisions | Python | SciPy OLS + NumPy scores | 17.9676 | 0.6251 | 28.74× slower |
| Cross-fitted sequential DR · 16 decisions | Python | SciPy OLS + NumPy scores | 30.9146 | 1.1282 | 27.40× slower |
| Front-door ID · 1 mediator | Python | y0 | 0.3866 | 0.3666 | 1.05× slower |
| Front-door ID · 3 mediators | Python | y0 | 0.4057 | 0.6862 | 1.69× faster |
| Front-door ID · 6 mediators | Python | y0 | 0.4180 | 1.3611 | 3.26× faster |
| Exact Shapley · 6 players | Rust | SHAP Exact | 0.0010 | 0.1789 | 171.81× faster |
| Exact Shapley · 10 players | Rust | SHAP Exact | 0.0434 | 0.5272 | 12.15× faster |
| Exact Shapley · 12 players | Rust | SHAP Exact | 0.1953 | 1.6547 | 8.47× faster |
| Preference bounds · box | Python | SciPy HiGHS | 0.3290 | 1.9272 | 5.86× faster |
| Preference bounds · coupled | Python | SciPy HiGHS | 0.3269 | 2.2362 | 6.84× faster |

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
Runner revision `cf672574ab`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.91× faster (119/120) | 6.29× faster (120/120) | 3.81× faster (119/120) | 14.33× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.06× faster (120/120) | 4.69× faster (120/120) | 3.10× faster (120/120) | 6.11× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.82× faster (120/120) | 7.60× faster (120/120) | 3.88× faster (120/120) | 22.48× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.45× faster (120/120) | 7.69× faster (120/120) | 3.47× faster (120/120) | 15.96× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 9.20× faster (120/120) | 13.05× faster (120/120) | 15.75× faster (120/120) | 24.32× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.31× faster (120/120) | 12.80× faster (120/120) | 14.89× faster (120/120) | 16.28× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 6.15× faster (120/120) | 8.88× faster (120/120) | 10.81× faster (120/120) | 16.47× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.54× faster (120/120) | 3.45× faster (120/120) | 4.26× faster (120/120) | 4.93× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.89× faster (120/120) | 2.85× faster (120/120) | 3.45× faster (120/120) | 5.93× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.11× faster (119/120) | 1.77× faster (120/120) | 2.56× faster (120/120) | 3.37× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 20.61× slower (0/120) | 3.77× slower (0/120) | 11.19× slower (0/120) | 1.82× faster (119/120) |
| mediation | 10000 | numpy 2.4.6 | 8.55× slower (0/120) | 3.97× slower (0/120) | 2.71× slower (0/120) | 7.04× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.73× faster (120/120) | 2.59× faster (120/120) | 3.23× faster (120/120) | 5.57× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.05× faster (102/120) | 1.66× faster (120/120) | 2.40× faster (120/120) | 3.21× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 16.69× slower (0/120) | 3.09× slower (0/120) | 9.10× slower (0/120) | 2.27× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 7.64× slower (0/120) | 2.42× slower (0/120) | 3.40× slower (0/120) | 6.40× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.86× faster (120/120) | 6.16× faster (120/120) | 4.63× faster (119/120) | 13.51× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.07× faster (120/120) | 1.87× faster (120/120) | 2.91× faster (120/120) | 3.71× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.25× faster (120/120) | 16.27× faster (120/120) | 5.98× faster (120/120) | 60.22× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.38× faster (120/120) | 6.46× faster (120/120) | 4.93× faster (120/120) | 19.75× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.32× faster (120/120) | 4.04× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.43× faster (120/120) | 1.67× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.27× faster (120/120) | 2.39× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.49× faster (120/120) | 1.56× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 3.95× faster (120/120) | 4.67× faster (120/120) | 4.91× faster (120/120) | 5.64× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.33× faster (120/120) | 1.40× faster (120/120) | 1.42× faster (120/120) | 1.45× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.72× slower (0/120) | 1.05× faster (93/120) | 1.13× slower (9/120) | 2.47× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.01× faster (62/120) | 1.34× faster (120/120) | 1.24× faster (120/120) | 1.72× faster (120/120) |
