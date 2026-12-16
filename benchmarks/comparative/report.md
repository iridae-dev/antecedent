# External baseline vs fresh and prepared Antecedent execution

[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)

[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.667 ms (1.00×) | 0.898 ms (3.05×) | 0.570 ms (4.68×) | 0.887 ms (3.11×) | **0.433 ms (6.32×)** ✅ |
| counterfactual (dowhy) | 2.095 ms (1.00×) | 0.666 ms (3.25×) | 0.300 ms (7.18×) | 0.644 ms (3.30×) | **0.155 ms (14.00×)** ✅ |
| pcmci (tigramite) | 19.746 ms (1.00×) | 1.852 ms (10.71×) | 1.483 ms (13.29×) | 1.330 ms (14.80×) | **1.195 ms (16.57×)** ✅ |
| ges (causal-learn) | 3.092 ms (1.00×) | 1.268 ms (2.46×) | 0.918 ms (3.38×) | 0.740 ms (4.19×) | **0.635 ms (4.86×)** ✅ |
| fci (causal-learn) | 1.028 ms (1.00×) | 0.926 ms (1.10×) | 0.580 ms (1.77×) | 0.407 ms (2.51×) | **0.302 ms (3.39×)** ✅ |
| mediation (numpy) | 0.547 ms (1.00×) | 4.859 ms (0.11×) | 2.174 ms (0.25×) | 1.608 ms (0.34×) | **0.082 ms (6.57×)** ✅ |
| pc (causal-learn) | 0.809 ms (1.00×) | 0.780 ms (1.04×) | 0.494 ms (1.63×) | 0.335 ms (2.43×) | **0.254 ms (3.18×)** ✅ |
| adjustment (statsmodels) | 0.475 ms (1.00×) | 3.602 ms (0.14×) | 1.142 ms (0.42×) | 1.576 ms (0.30×) | **0.069 ms (6.91×)** ✅ |
| aipw (doubleml) | 22.864 ms (1.00×) | 11.095 ms (2.08×) | 12.191 ms (1.87×) | 7.802 ms (2.94×) | **6.115 ms (3.70×)** ✅ |
| survival (lifelines) | 6.682 ms (1.00×) | 2.782 ms (2.36×) | 0.990 ms (6.69×) | 1.338 ms (4.93×) | **0.337 ms (19.95×)** ✅ |
| conformal (mapie) | 0.285 ms (1.00×) | 0.193 ms (1.45×) | **0.166 ms (1.68×)** ✅ | — | — |
| posterior (scipy) | 0.139 ms (1.00×) | 0.090 ms (1.52×) | **0.088 ms (1.58×)** ✅ | — | — |
| lingam (lingam) | 12.258 ms (1.00×) | 9.122 ms (1.33×) | 8.727 ms (1.40×) | 8.567 ms (1.42×) | **8.391 ms (1.45×)** ✅ |
| forecast (hierarchicalforecast) | 0.382 ms (1.00×) | 0.440 ms (0.93×) | 0.299 ms (1.29×) | 0.332 ms (1.20×) | **0.219 ms (1.72×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.372 ms (1.00×) | 0.384 ms (3.60×) | 0.240 ms (5.78×) | 0.371 ms (3.61×) | **0.103 ms (13.43×)** ✅ |
| counterfactual (dowhy) | 1.223 ms (1.00×) | 0.358 ms (3.54×) | 0.186 ms (6.65×) | 0.346 ms (3.59×) | **0.066 ms (18.61×)** ✅ |
| pcmci (tigramite) | 5.599 ms (1.00×) | 0.609 ms (9.45×) | 0.412 ms (13.67×) | 0.365 ms (15.89×) | **0.235 ms (24.00×)** ✅ |
| ges (causal-learn) | 2.887 ms (1.00×) | 0.507 ms (5.67×) | 0.343 ms (8.36×) | 0.285 ms (10.12×) | **0.188 ms (15.37×)** ✅ |
| fci (causal-learn) | 0.773 ms (1.00×) | 0.426 ms (1.84×) | 0.280 ms (2.81×) | 0.223 ms (3.43×) | **0.134 ms (5.81×)** ✅ |
| mediation (numpy) | 0.114 ms (1.00×) | 2.245 ms (0.05×) | 0.428 ms (0.27×) | 1.248 ms (0.09×) | **0.059 ms (1.91×)** ✅ |
| pc (causal-learn) | 0.621 ms (1.00×) | 0.361 ms (1.71×) | 0.239 ms (2.61×) | 0.192 ms (3.23×) | **0.113 ms (5.57×)** ✅ |
| adjustment (statsmodels) | 0.136 ms (1.00×) | 2.197 ms (0.06×) | 0.412 ms (0.33×) | 1.214 ms (0.11×) | **0.059 ms (2.29×)** ✅ |
| aipw (doubleml) | 9.230 ms (1.00×) | 3.148 ms (2.94×) | 1.509 ms (6.12×) | 1.955 ms (4.66×) | **0.694 ms (13.35×)** ✅ |
| survival (lifelines) | 6.616 ms (1.00×) | 2.112 ms (3.15×) | 0.399 ms (16.28×) | 1.154 ms (5.81×) | **0.116 ms (57.10×)** ✅ |
| conformal (mapie) | 0.189 ms (1.00×) | 0.056 ms (3.34×) | **0.047 ms (4.00×)** ✅ | — | — |
| posterior (scipy) | 0.140 ms (1.00×) | 0.060 ms (2.35×) | **0.057 ms (2.46×)** ✅ | — | — |
| lingam (lingam) | 4.858 ms (1.00×) | 1.267 ms (3.83×) | 1.069 ms (4.60×) | 1.011 ms (4.81×) | **0.848 ms (5.67×)** ✅ |
| forecast (hierarchicalforecast) | 0.100 ms (1.00×) | 0.174 ms (0.58×) | 0.095 ms (1.06×) | 0.111 ms (0.89×) | **0.041 ms (2.45×)** ✅ |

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
| ODE · 2 states · 1:1 | Python | SciPy RK45 | 0.1177 | 0.3972 | 3.37× faster |
| ODE · 2 states · 100:1 | Python | SciPy RK45 | 0.2335 | 2.5951 | 11.11× faster |
| ODE · 2 states · 1000:1 | Python | SciPy RK45 | 0.5129 | 8.6618 | 16.89× faster |
| ODE · 8 states · 1:1 | Python | SciPy RK45 | 0.1585 | 0.3910 | 2.47× faster |
| ODE · 8 states · 100:1 | Python | SciPy RK45 | 0.7058 | 3.3568 | 4.76× faster |
| ODE · 8 states · 1000:1 | Python | SciPy RK45 | 1.5463 | 8.6659 | 5.60× faster |
| ODE · 32 states · 1:1 | Python | SciPy RK45 | 0.5624 | 0.4137 | 1.36× slower |
| ODE · 32 states · 100:1 | Python | SciPy RK45 | 4.2438 | 3.3502 | 1.27× slower |
| ODE · 32 states · 1000:1 | Python | SciPy RK45 | 9.7985 | 8.9645 | 1.09× slower |
| Weighted refit · 1000 × 8 · full rank | Rust | SciPy GELSY | 0.1125 | 0.3221 | 2.86× faster |
| Weighted refit · 1000 × 8 · rank deficient | Rust | SciPy GELSY | 0.1343 | 0.2808 | 2.09× faster |
| Sharp RD · 1000 rows | Python | rdrobust | 5.1688 | 1.0318 | 5.01× slower |
| Two-period fixed effects · 1000 subjects | Python | PyFixest | 6.7981 | 6.7854 | 1.00× slower |
| Matching · 1000 rows | Python | SciPy cKDTree + OLS | 2.4459 | 0.5610 | 4.36× slower |
| Weighted refit · 10000 × 8 · full rank | Rust | SciPy GELSY | 0.4632 | 0.8971 | 1.94× faster |
| Weighted refit · 10000 × 8 · rank deficient | Rust | SciPy GELSY | 0.6114 | 0.9012 | 1.47× faster |
| Sharp RD · 10000 rows | Python | rdrobust | 26.0776 | 3.0309 | 8.60× slower |
| Two-period fixed effects · 10000 subjects | Python | PyFixest | 54.0243 | 13.2216 | 4.09× slower |
| Matching · 10000 rows | Python | SciPy cKDTree + OLS | 7.4758 | 5.3716 | 1.39× slower |
| Matching · 100000 rows | Python | SciPy cKDTree + OLS | 60.3554 | 67.0821 | 1.11× faster |
| Synthetic control · 4 donors | Python | SciPy SLSQP | 2.1462 | 1.1862 | 1.81× slower |
| Synthetic control · 8 donors | Python | SciPy SLSQP | 4.3305 | 3.9839 | 1.09× slower |
| Cross-fitted sequential DR · 2 decisions | Python | SciPy OLS + NumPy scores | 9.1240 | 0.3624 | 25.18× slower |
| Cross-fitted sequential DR · 8 decisions | Python | SciPy OLS + NumPy scores | 18.1423 | 0.5801 | 31.27× slower |
| Cross-fitted sequential DR · 16 decisions | Python | SciPy OLS + NumPy scores | 31.2457 | 1.1378 | 27.46× slower |
| Front-door ID · 1 mediator | Python | y0 | 0.4074 | 0.3916 | 1.04× slower |
| Front-door ID · 3 mediators | Python | y0 | 0.4097 | 0.7638 | 1.86× faster |
| Front-door ID · 6 mediators | Python | y0 | 0.3896 | 1.3899 | 3.57× faster |
| Exact Shapley · 6 players | Rust | SHAP Exact | 0.0012 | 0.1842 | 152.51× faster |
| Exact Shapley · 10 players | Rust | SHAP Exact | 0.0445 | 0.5538 | 12.45× faster |
| Exact Shapley · 12 players | Rust | SHAP Exact | 0.2040 | 1.6970 | 8.32× faster |
| Preference bounds · box | Python | SciPy HiGHS | 0.3345 | 2.0874 | 6.24× faster |
| Preference bounds · coupled | Python | SciPy HiGHS | 0.3161 | 2.2480 | 7.11× faster |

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
Runner revision `2a55b6ff81`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.60× faster (120/120) | 5.78× faster (120/120) | 3.61× faster (120/120) | 13.43× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.05× faster (120/120) | 4.68× faster (120/120) | 3.11× faster (120/120) | 6.32× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.54× faster (120/120) | 6.65× faster (120/120) | 3.59× faster (120/120) | 18.61× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.25× faster (118/120) | 7.18× faster (120/120) | 3.30× faster (118/120) | 14.00× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 9.45× faster (119/120) | 13.67× faster (120/120) | 15.89× faster (120/120) | 24.00× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.71× faster (120/120) | 13.29× faster (120/120) | 14.80× faster (120/120) | 16.57× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 5.67× faster (120/120) | 8.36× faster (120/120) | 10.12× faster (120/120) | 15.37× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.46× faster (120/120) | 3.38× faster (120/120) | 4.19× faster (120/120) | 4.86× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.84× faster (120/120) | 2.81× faster (120/120) | 3.43× faster (120/120) | 5.81× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.10× faster (112/120) | 1.77× faster (120/120) | 2.51× faster (120/120) | 3.39× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 19.91× slower (0/120) | 3.75× slower (0/120) | 10.92× slower (0/120) | 1.91× faster (119/120) |
| mediation | 10000 | numpy 2.4.6 | 8.71× slower (0/120) | 4.01× slower (0/120) | 2.91× slower (0/120) | 6.57× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.71× faster (120/120) | 2.61× faster (120/120) | 3.23× faster (120/120) | 5.57× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.04× faster (109/120) | 1.63× faster (120/120) | 2.43× faster (120/120) | 3.18× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 16.27× slower (0/120) | 3.04× slower (0/120) | 9.01× slower (0/120) | 2.29× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 7.41× slower (0/120) | 2.41× slower (0/120) | 3.31× slower (0/120) | 6.91× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.94× faster (120/120) | 6.12× faster (120/120) | 4.66× faster (119/120) | 13.35× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.08× faster (120/120) | 1.87× faster (120/120) | 2.94× faster (120/120) | 3.70× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.15× faster (120/120) | 16.28× faster (120/120) | 5.81× faster (120/120) | 57.10× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.36× faster (120/120) | 6.69× faster (120/120) | 4.93× faster (120/120) | 19.95× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.34× faster (120/120) | 4.00× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.45× faster (119/120) | 1.68× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.35× faster (120/120) | 2.46× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.52× faster (120/120) | 1.58× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 3.83× faster (120/120) | 4.60× faster (120/120) | 4.81× faster (119/120) | 5.67× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.33× faster (120/120) | 1.40× faster (120/120) | 1.42× faster (120/120) | 1.45× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.72× slower (2/120) | 1.06× faster (93/120) | 1.12× slower (16/120) | 2.45× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.08× slower (36/120) | 1.29× faster (116/120) | 1.20× faster (106/120) | 1.72× faster (120/120) |
