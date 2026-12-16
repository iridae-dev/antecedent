# External baseline vs fresh and prepared Antecedent execution

[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)

[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.677 ms (1.00×) | 0.851 ms (3.12×) | 0.554 ms (4.81×) | 0.863 ms (3.10×) | **0.430 ms (6.26×)** ✅ |
| counterfactual (dowhy) | 1.977 ms (1.00×) | 0.591 ms (3.34×) | 0.251 ms (7.84×) | 0.581 ms (3.39×) | **0.135 ms (14.65×)** ✅ |
| pcmci (tigramite) | 19.659 ms (1.00×) | 1.848 ms (10.65×) | 1.484 ms (13.17×) | 1.300 ms (15.08×) | **1.190 ms (16.41×)** ✅ |
| ges (causal-learn) | 3.183 ms (1.00×) | 1.293 ms (2.46×) | 0.929 ms (3.43×) | 0.770 ms (4.15×) | **0.652 ms (4.91×)** ✅ |
| fci (causal-learn) | 1.207 ms (1.00×) | 1.140 ms (1.08×) | 0.682 ms (1.79×) | 0.527 ms (2.36×) | **0.365 ms (3.39×)** ✅ |
| mediation (numpy) | 0.524 ms (1.00×) | 4.545 ms (0.12×) | 2.093 ms (0.25×) | 1.439 ms (0.37×) | **0.079 ms (6.81×)** ✅ |
| pc (causal-learn) | 0.895 ms (1.00×) | 0.831 ms (1.05×) | 0.528 ms (1.67×) | 0.358 ms (2.43×) | **0.271 ms (3.21×)** ✅ |
| adjustment (statsmodels) | 0.489 ms (1.00×) | 3.615 ms (0.14×) | 1.164 ms (0.42×) | 1.566 ms (0.31×) | **0.070 ms (6.93×)** ✅ |
| aipw (doubleml) | 23.138 ms (1.00×) | 11.049 ms (2.09×) | 12.293 ms (1.88×) | 7.867 ms (2.94×) | **6.220 ms (3.71×)** ✅ |
| survival (lifelines) | 6.392 ms (1.00×) | 2.525 ms (2.50×) | 0.959 ms (6.64×) | 1.222 ms (5.26×) | **0.326 ms (19.56×)** ✅ |
| conformal (mapie) | 0.286 ms (1.00×) | 0.189 ms (1.48×) | **0.161 ms (1.75×)** ✅ | — | — |
| posterior (scipy) | 0.134 ms (1.00×) | 0.088 ms (1.53×) | **0.085 ms (1.58×)** ✅ | — | — |
| lingam (lingam) | 12.222 ms (1.00×) | 9.124 ms (1.34×) | 8.718 ms (1.40×) | 8.582 ms (1.42×) | **8.409 ms (1.45×)** ✅ |
| forecast (hierarchicalforecast) | 0.398 ms (1.00×) | 0.431 ms (0.95×) | 0.311 ms (1.31×) | 0.344 ms (1.17×) | **0.223 ms (1.75×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.194 ms (1.00×) | 0.303 ms (3.94×) | 0.176 ms (6.73×) | 0.300 ms (4.00×) | **0.080 ms (14.82×)** ✅ |
| counterfactual (dowhy) | 1.100 ms (1.00×) | 0.280 ms (3.88×) | 0.142 ms (7.93×) | 0.271 ms (4.05×) | **0.050 ms (22.00×)** ✅ |
| pcmci (tigramite) | 5.639 ms (1.00×) | 0.652 ms (8.90×) | 0.417 ms (13.73×) | 0.374 ms (15.42×) | **0.244 ms (23.37×)** ✅ |
| ges (causal-learn) | 2.933 ms (1.00×) | 0.500 ms (5.89×) | 0.345 ms (8.60×) | 0.279 ms (10.70×) | **0.179 ms (16.28×)** ✅ |
| fci (causal-learn) | 1.081 ms (1.00×) | 0.873 ms (1.74×) | 0.433 ms (2.92×) | 0.626 ms (3.24×) | **0.247 ms (5.54×)** ✅ |
| mediation (numpy) | 0.136 ms (1.00×) | 2.705 ms (0.05×) | 0.501 ms (0.27×) | 1.442 ms (0.09×) | **0.081 ms (1.69×)** ✅ |
| pc (causal-learn) | 0.672 ms (1.00×) | 0.376 ms (1.79×) | 0.246 ms (2.74×) | 0.202 ms (3.38×) | **0.119 ms (5.65×)** ✅ |
| adjustment (statsmodels) | 0.148 ms (1.00×) | 2.411 ms (0.06×) | 0.431 ms (0.34×) | 1.217 ms (0.13×) | **0.062 ms (2.31×)** ✅ |
| aipw (doubleml) | 9.813 ms (1.00×) | 3.284 ms (2.98×) | 1.579 ms (6.24×) | 2.004 ms (4.95×) | **0.718 ms (13.51×)** ✅ |
| survival (lifelines) | 6.043 ms (1.00×) | 1.721 ms (3.52×) | 0.345 ms (17.35×) | 0.915 ms (6.56×) | **0.095 ms (63.14×)** ✅ |
| conformal (mapie) | 0.183 ms (1.00×) | 0.056 ms (3.28×) | **0.044 ms (4.12×)** ✅ | — | — |
| posterior (scipy) | 0.134 ms (1.00×) | 0.058 ms (2.30×) | **0.055 ms (2.42×)** ✅ | — | — |
| lingam (lingam) | 4.456 ms (1.00×) | 1.089 ms (4.07×) | 0.927 ms (4.79×) | 0.888 ms (5.00×) | **0.782 ms (5.67×)** ✅ |
| forecast (hierarchicalforecast) | 0.115 ms (1.00×) | 0.204 ms (0.56×) | 0.111 ms (1.04×) | 0.138 ms (0.86×) | **0.044 ms (2.52×)** ✅ |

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
| ODE · 2 states · 1:1 | Python | SciPy RK45 | 0.1163 | 0.3938 | 3.39× faster |
| ODE · 2 states · 100:1 | Python | SciPy RK45 | 0.2140 | 2.4932 | 11.65× faster |
| ODE · 2 states · 1000:1 | Python | SciPy RK45 | 0.5260 | 8.5198 | 16.20× faster |
| ODE · 8 states · 1:1 | Python | SciPy RK45 | 0.1571 | 0.3942 | 2.51× faster |
| ODE · 8 states · 100:1 | Python | SciPy RK45 | 0.6890 | 3.2364 | 4.70× faster |
| ODE · 8 states · 1000:1 | Python | SciPy RK45 | 1.4766 | 8.4560 | 5.73× faster |
| ODE · 32 states · 1:1 | Python | SciPy RK45 | 0.5349 | 0.3899 | 1.37× slower |
| ODE · 32 states · 100:1 | Python | SciPy RK45 | 4.0934 | 3.1617 | 1.29× slower |
| ODE · 32 states · 1000:1 | Python | SciPy RK45 | 9.5080 | 8.6071 | 1.10× slower |
| Weighted refit · 1000 × 8 · full rank | Rust | SciPy GELSY | 0.0892 | 0.2439 | 2.73× faster |
| Weighted refit · 1000 × 8 · rank deficient | Rust | SciPy GELSY | 0.1257 | 0.2521 | 2.01× faster |
| Sharp RD · 1000 rows | Python | rdrobust | 4.6479 | 0.8599 | 5.41× slower |
| Two-period fixed effects · 1000 subjects | Python | PyFixest | 6.2230 | 7.4304 | 1.19× faster |
| Matching · 1000 rows | Python | SciPy cKDTree + OLS | 2.4122 | 0.5686 | 4.24× slower |
| Weighted refit · 10000 × 8 · full rank | Rust | SciPy GELSY | 0.4666 | 0.8769 | 1.88× faster |
| Weighted refit · 10000 × 8 · rank deficient | Rust | SciPy GELSY | 0.5818 | 0.8439 | 1.45× faster |
| Sharp RD · 10000 rows | Python | rdrobust | 25.2361 | 2.9471 | 8.56× slower |
| Two-period fixed effects · 10000 subjects | Python | PyFixest | 45.2012 | 13.0201 | 3.47× slower |
| Matching · 10000 rows | Python | SciPy cKDTree + OLS | 7.3262 | 5.3350 | 1.37× slower |
| Matching · 100000 rows | Python | SciPy cKDTree + OLS | 61.2276 | 65.0386 | 1.06× faster |
| Synthetic control · 4 donors | Python | SciPy SLSQP | 1.9817 | 1.1753 | 1.69× slower |
| Synthetic control · 8 donors | Python | SciPy SLSQP | 3.7800 | 3.9787 | 1.05× faster |
| Cross-fitted sequential DR · 2 decisions | Python | SciPy OLS + NumPy scores | 6.4750 | 0.3262 | 19.85× slower |
| Cross-fitted sequential DR · 8 decisions | Python | SciPy OLS + NumPy scores | 11.8393 | 0.5564 | 21.28× slower |
| Cross-fitted sequential DR · 16 decisions | Python | SciPy OLS + NumPy scores | 19.5886 | 1.0887 | 17.99× slower |
| Front-door ID · 1 mediator | Python | y0 | 0.3486 | 0.3759 | 1.08× faster |
| Front-door ID · 3 mediators | Python | y0 | 0.3586 | 0.7125 | 1.99× faster |
| Front-door ID · 6 mediators | Python | y0 | 0.3699 | 1.3751 | 3.72× faster |
| Exact Shapley · 6 players | Rust | SHAP Exact | 0.0011 | 0.1693 | 159.26× faster |
| Exact Shapley · 10 players | Rust | SHAP Exact | 0.0405 | 0.5262 | 13.01× faster |
| Exact Shapley · 12 players | Rust | SHAP Exact | 0.2047 | 1.6800 | 8.21× faster |
| Preference bounds · box | Python | SciPy HiGHS | 0.3131 | 1.9527 | 6.24× faster |
| Preference bounds · coupled | Python | SciPy HiGHS | 0.3106 | 2.1912 | 7.05× faster |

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
Runner revision `e869f16d33`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.94× faster (120/120) | 6.73× faster (120/120) | 4.00× faster (120/120) | 14.82× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.12× faster (120/120) | 4.81× faster (120/120) | 3.10× faster (120/120) | 6.26× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.88× faster (120/120) | 7.93× faster (120/120) | 4.05× faster (120/120) | 22.00× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.34× faster (120/120) | 7.84× faster (120/120) | 3.39× faster (120/120) | 14.65× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 8.90× faster (120/120) | 13.73× faster (120/120) | 15.42× faster (120/120) | 23.37× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.65× faster (120/120) | 13.17× faster (120/120) | 15.08× faster (120/120) | 16.41× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 5.89× faster (120/120) | 8.60× faster (120/120) | 10.70× faster (120/120) | 16.28× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.46× faster (117/120) | 3.43× faster (119/120) | 4.15× faster (118/120) | 4.91× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.74× faster (98/120) | 2.92× faster (120/120) | 3.24× faster (111/120) | 5.54× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.08× faster (93/120) | 1.79× faster (116/120) | 2.36× faster (118/120) | 3.39× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 19.56× slower (0/120) | 3.64× slower (0/120) | 10.66× slower (0/120) | 1.69× faster (119/120) |
| mediation | 10000 | numpy 2.4.6 | 8.59× slower (0/120) | 4.02× slower (0/120) | 2.73× slower (0/120) | 6.81× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.79× faster (120/120) | 2.74× faster (120/120) | 3.38× faster (120/120) | 5.65× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.05× faster (91/120) | 1.67× faster (120/120) | 2.43× faster (120/120) | 3.21× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 15.61× slower (0/120) | 2.94× slower (0/120) | 8.00× slower (0/120) | 2.31× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 7.34× slower (0/120) | 2.38× slower (0/120) | 3.20× slower (0/120) | 6.93× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.98× faster (120/120) | 6.24× faster (120/120) | 4.95× faster (119/120) | 13.51× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.09× faster (120/120) | 1.88× faster (120/120) | 2.94× faster (120/120) | 3.71× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.52× faster (120/120) | 17.35× faster (120/120) | 6.56× faster (120/120) | 63.14× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.50× faster (120/120) | 6.64× faster (120/120) | 5.26× faster (120/120) | 19.56× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.28× faster (120/120) | 4.12× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.48× faster (120/120) | 1.75× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.30× faster (120/120) | 2.42× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.53× faster (120/120) | 1.58× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 4.07× faster (120/120) | 4.79× faster (120/120) | 5.00× faster (120/120) | 5.67× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.34× faster (119/120) | 1.40× faster (120/120) | 1.42× faster (120/120) | 1.45× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.79× slower (0/120) | 1.04× faster (78/120) | 1.17× slower (19/120) | 2.52× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.06× slower (43/120) | 1.31× faster (119/120) | 1.17× faster (110/120) | 1.75× faster (120/120) |
