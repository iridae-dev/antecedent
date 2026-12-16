# External baseline vs fresh and prepared Antecedent execution

[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)

[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.544 ms (1.00×) | 0.838 ms (3.07×) | 0.541 ms (4.71×) | 0.835 ms (3.01×) | **0.417 ms (6.15×)** ✅ |
| counterfactual (dowhy) | 1.909 ms (1.00×) | 0.587 ms (3.23×) | 0.262 ms (7.31×) | 0.571 ms (3.33×) | **0.124 ms (15.00×)** ✅ |
| pcmci (tigramite) | 19.246 ms (1.00×) | 1.852 ms (10.44×) | 1.476 ms (13.04×) | 1.297 ms (14.87×) | **1.185 ms (16.43×)** ✅ |
| ges (causal-learn) | 2.961 ms (1.00×) | 1.196 ms (2.47×) | 0.868 ms (3.39×) | 0.696 ms (4.22×) | **0.601 ms (4.92×)** ✅ |
| fci (causal-learn) | 0.908 ms (1.00×) | 0.817 ms (1.11×) | 0.522 ms (1.75×) | 0.358 ms (2.54×) | **0.270 ms (3.39×)** ✅ |
| mediation (numpy) | 0.504 ms (1.00×) | 4.229 ms (0.12×) | 2.001 ms (0.25×) | 1.364 ms (0.37×) | **0.072 ms (7.16×)** ✅ |
| pc (causal-learn) | 0.854 ms (1.00×) | 0.821 ms (1.04×) | 0.516 ms (1.65×) | 0.350 ms (2.42×) | **0.264 ms (3.22×)** ✅ |
| adjustment (statsmodels) | 0.487 ms (1.00×) | 3.647 ms (0.13×) | 1.157 ms (0.42×) | 1.617 ms (0.30×) | **0.070 ms (6.94×)** ✅ |
| aipw (doubleml) | 22.611 ms (1.00×) | 11.043 ms (2.06×) | 12.155 ms (1.86×) | 7.862 ms (2.88×) | **6.099 ms (3.71×)** ✅ |
| survival (lifelines) | 6.403 ms (1.00×) | 2.778 ms (2.34×) | 0.977 ms (6.54×) | 1.356 ms (4.71×) | **0.318 ms (20.16×)** ✅ |
| conformal (mapie) | 0.276 ms (1.00×) | 0.188 ms (1.46×) | **0.162 ms (1.71×)** ✅ | — | — |
| posterior (scipy) | 0.136 ms (1.00×) | 0.088 ms (1.54×) | **0.085 ms (1.60×)** ✅ | — | — |
| lingam (lingam) | 12.425 ms (1.00×) | 9.336 ms (1.34×) | 8.876 ms (1.40×) | 8.749 ms (1.42×) | **8.558 ms (1.45×)** ✅ |
| forecast (hierarchicalforecast) | 0.386 ms (1.00×) | 0.407 ms (0.94×) | 0.301 ms (1.29×) | 0.328 ms (1.19×) | **0.221 ms (1.75×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.184 ms (1.00×) | 0.309 ms (3.82×) | 0.185 ms (6.39×) | 0.319 ms (3.88×) | **0.081 ms (14.31×)** ✅ |
| counterfactual (dowhy) | 1.116 ms (1.00×) | 0.298 ms (3.72×) | 0.152 ms (7.29×) | 0.288 ms (3.94×) | **0.054 ms (20.89×)** ✅ |
| pcmci (tigramite) | 5.314 ms (1.00×) | 0.556 ms (9.71×) | 0.384 ms (13.94×) | 0.320 ms (16.64×) | **0.213 ms (24.77×)** ✅ |
| ges (causal-learn) | 2.739 ms (1.00×) | 0.433 ms (6.30×) | 0.298 ms (9.15×) | 0.251 ms (10.94×) | **0.165 ms (16.60×)** ✅ |
| fci (causal-learn) | 0.704 ms (1.00×) | 0.375 ms (1.87×) | 0.248 ms (2.84×) | 0.205 ms (3.45×) | **0.121 ms (5.84×)** ✅ |
| mediation (numpy) | 0.116 ms (1.00×) | 2.390 ms (0.05×) | 0.444 ms (0.26×) | 1.296 ms (0.09×) | **0.062 ms (1.87×)** ✅ |
| pc (causal-learn) | 0.616 ms (1.00×) | 0.363 ms (1.70×) | 0.240 ms (2.58×) | 0.191 ms (3.22×) | **0.112 ms (5.53×)** ✅ |
| adjustment (statsmodels) | 0.140 ms (1.00×) | 2.392 ms (0.06×) | 0.436 ms (0.32×) | 1.282 ms (0.11×) | **0.064 ms (2.20×)** ✅ |
| aipw (doubleml) | 9.564 ms (1.00×) | 3.440 ms (2.80×) | 1.592 ms (6.02×) | 2.099 ms (4.53×) | **0.707 ms (13.51×)** ✅ |
| survival (lifelines) | 5.930 ms (1.00×) | 1.826 ms (3.19×) | 0.361 ms (16.45×) | 0.972 ms (6.14×) | **0.096 ms (61.10×)** ✅ |
| conformal (mapie) | 0.184 ms (1.00×) | 0.055 ms (3.33×) | **0.045 ms (4.10×)** ✅ | — | — |
| posterior (scipy) | 0.135 ms (1.00×) | 0.058 ms (2.31×) | **0.055 ms (2.44×)** ✅ | — | — |
| lingam (lingam) | 4.525 ms (1.00×) | 1.141 ms (3.98×) | 0.974 ms (4.65×) | 0.917 ms (4.95×) | **0.803 ms (5.69×)** ✅ |
| forecast (hierarchicalforecast) | 0.104 ms (1.00×) | 0.181 ms (0.57×) | 0.102 ms (1.02×) | 0.118 ms (0.88×) | **0.042 ms (2.42×)** ✅ |

## Bayesian sampling

Higher effective samples per second (ESS/s) is better. Each cell gives the median of four independent runs using the lower ESS of the two logistic regression coefficients. Timings include 500 warmup and 1,000 retained steps per chain across four sequential chains. NumPyro uses a precompiled JAX loop. Antecedent uses the Rust sampler directly.

| Sampler | Antecedent bulk ESS/s | NumPyro bulk ESS/s | Antecedent tail ESS/s | NumPyro tail ESS/s | Maximum split R̂ across both |
|---|---:|---:|---:|---:|---:|
| NUTS | 619,213 | 51,818 | 475,763 | 37,446 | 1.0019 |
| HMC | 236,975 | 287,241 | 351,798 | 106,255 | 1.0050 |

The two samplers target the same binomial logistic posterior. NUTS reports divergences and tree depth. Antecedent’s fixed-step HMC API does not expose divergence counts. [Diagnostic gates](specialist.md) · [Raw chain diagnostics](sampling.json)

## Specialist comparisons

Medians in milliseconds over 12 calls after a warmup. Speed factors here are ratios of medians. These comparisons cover the stated outputs on individual fixtures. They do not enter the headline counts. Rust rows time numerical kernels. Python rows include library-specific result construction. The sequential DR reference implements the same score with fewer checks. [Methods and limitations](specialist.md) · [Raw timings](specialist.json)

| Workload | Path | Reference | Antecedent (ms) | Reference (ms) | Antecedent speed |
|---|---|---|---:|---:|---|
| ODE · 2 states · 1:1 | Python | SciPy RK45 | 0.1235 | 0.4118 | 3.33× faster |
| ODE · 2 states · 100:1 | Python | SciPy RK45 | 0.2335 | 2.5205 | 10.80× faster |
| ODE · 2 states · 1000:1 | Python | SciPy RK45 | 0.5286 | 8.6910 | 16.44× faster |
| ODE · 8 states · 1:1 | Python | SciPy RK45 | 0.1569 | 0.4045 | 2.58× faster |
| ODE · 8 states · 100:1 | Python | SciPy RK45 | 0.6943 | 3.2629 | 4.70× faster |
| ODE · 8 states · 1000:1 | Python | SciPy RK45 | 1.5569 | 8.9104 | 5.72× faster |
| ODE · 32 states · 1:1 | Python | SciPy RK45 | 0.5758 | 0.4157 | 1.38× slower |
| ODE · 32 states · 100:1 | Python | SciPy RK45 | 4.2242 | 3.2386 | 1.30× slower |
| ODE · 32 states · 1000:1 | Python | SciPy RK45 | 9.5961 | 8.7566 | 1.10× slower |
| Weighted refit · 1000 × 8 · full rank | Rust | SciPy GELSY | 0.0899 | 0.2455 | 2.73× faster |
| Weighted refit · 1000 × 8 · rank deficient | Rust | SciPy GELSY | 0.1324 | 0.2522 | 1.91× faster |
| Sharp RD · 1000 rows | Python | rdrobust | 5.6120 | 0.8801 | 6.38× slower |
| Two-period fixed effects · 1000 subjects | Python | PyFixest | 8.5274 | 7.6034 | 1.12× slower |
| Matching · 1000 rows | Python | SciPy cKDTree + OLS | 2.7550 | 0.6100 | 4.52× slower |
| Weighted refit · 10000 × 8 · full rank | Rust | SciPy GELSY | 0.4760 | 0.9165 | 1.93× faster |
| Weighted refit · 10000 × 8 · rank deficient | Rust | SciPy GELSY | 0.6195 | 0.8993 | 1.45× faster |
| Sharp RD · 10000 rows | Python | rdrobust | 32.6551 | 2.9763 | 10.97× slower |
| Two-period fixed effects · 10000 subjects | Python | PyFixest | 67.0450 | 12.8373 | 5.22× slower |
| Matching · 10000 rows | Python | SciPy cKDTree + OLS | 7.3518 | 5.3274 | 1.38× slower |
| Matching · 100000 rows | Python | SciPy cKDTree + OLS | 61.5392 | 67.1051 | 1.09× faster |
| Synthetic control · 4 donors | Python | SciPy SLSQP | 2.2817 | 1.2428 | 1.84× slower |
| Synthetic control · 8 donors | Python | SciPy SLSQP | 4.2684 | 3.9890 | 1.07× slower |
| Cross-fitted sequential DR · 2 decisions | Python | SciPy OLS + NumPy scores | 24.2429 | 0.3331 | 72.79× slower |
| Cross-fitted sequential DR · 8 decisions | Python | SciPy OLS + NumPy scores | 49.2936 | 0.5901 | 83.54× slower |
| Cross-fitted sequential DR · 16 decisions | Python | SciPy OLS + NumPy scores | 83.9772 | 1.1077 | 75.81× slower |
| Front-door ID · 1 mediator | Python | y0 | 0.3822 | 0.3514 | 1.09× slower |
| Front-door ID · 3 mediators | Python | y0 | 0.3776 | 0.6660 | 1.76× faster |
| Front-door ID · 6 mediators | Python | y0 | 0.4483 | 1.4990 | 3.34× faster |
| Exact Shapley · 6 players | Rust | SHAP Exact | 0.0011 | 0.1685 | 152.61× faster |
| Exact Shapley · 10 players | Rust | SHAP Exact | 0.0410 | 0.5187 | 12.66× faster |
| Exact Shapley · 12 players | Rust | SHAP Exact | 0.1972 | 1.7427 | 8.84× faster |
| Preference bounds · box | Python | SciPy HiGHS | 0.3732 | 2.2166 | 5.94× faster |
| Preference bounds · coupled | Python | SciPy HiGHS | 0.3239 | 2.2535 | 6.96× faster |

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
Runner revision `1c7f4bbef0`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.82× faster (120/120) | 6.39× faster (120/120) | 3.88× faster (120/120) | 14.31× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.07× faster (120/120) | 4.71× faster (120/120) | 3.01× faster (120/120) | 6.15× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.72× faster (120/120) | 7.29× faster (120/120) | 3.94× faster (120/120) | 20.89× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.23× faster (120/120) | 7.31× faster (120/120) | 3.33× faster (120/120) | 15.00× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 9.71× faster (120/120) | 13.94× faster (120/120) | 16.64× faster (120/120) | 24.77× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.44× faster (120/120) | 13.04× faster (120/120) | 14.87× faster (120/120) | 16.43× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 6.30× faster (120/120) | 9.15× faster (120/120) | 10.94× faster (120/120) | 16.60× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.47× faster (120/120) | 3.39× faster (120/120) | 4.22× faster (120/120) | 4.92× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.87× faster (120/120) | 2.84× faster (120/120) | 3.45× faster (120/120) | 5.84× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.11× faster (109/120) | 1.75× faster (120/120) | 2.54× faster (120/120) | 3.39× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 20.51× slower (0/120) | 3.81× slower (0/120) | 11.19× slower (0/120) | 1.87× faster (120/120) |
| mediation | 10000 | numpy 2.4.6 | 8.39× slower (0/120) | 3.99× slower (0/120) | 2.72× slower (0/120) | 7.16× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.70× faster (120/120) | 2.58× faster (120/120) | 3.22× faster (120/120) | 5.53× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.04× faster (93/120) | 1.65× faster (120/120) | 2.42× faster (120/120) | 3.22× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 16.88× slower (0/120) | 3.08× slower (0/120) | 9.10× slower (0/120) | 2.20× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 7.55× slower (0/120) | 2.39× slower (0/120) | 3.36× slower (0/120) | 6.94× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.80× faster (120/120) | 6.02× faster (120/120) | 4.53× faster (119/120) | 13.51× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.06× faster (119/120) | 1.86× faster (120/120) | 2.88× faster (120/120) | 3.71× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.19× faster (120/120) | 16.45× faster (120/120) | 6.14× faster (120/120) | 61.10× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.34× faster (120/120) | 6.54× faster (120/120) | 4.71× faster (120/120) | 20.16× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.33× faster (119/120) | 4.10× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.46× faster (119/120) | 1.71× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.31× faster (120/120) | 2.44× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.54× faster (120/120) | 1.60× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 3.98× faster (120/120) | 4.65× faster (120/120) | 4.95× faster (119/120) | 5.69× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.34× faster (120/120) | 1.40× faster (120/120) | 1.42× faster (120/120) | 1.45× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.77× slower (1/120) | 1.02× faster (72/120) | 1.14× slower (17/120) | 2.42× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.06× slower (33/120) | 1.29× faster (120/120) | 1.19× faster (115/120) | 1.75× faster (120/120) |
