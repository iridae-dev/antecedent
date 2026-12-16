# External baseline vs fresh and prepared Antecedent execution

[Bayesian ESS/s](#bayesian-sampling) · [Specialist comparisons](#specialist-comparisons)

[Fresh graph searches](#fresh-graph-searches) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

The two headline tables show median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.957 ms (1.00×) | 0.942 ms (3.09×) | 0.610 ms (4.78×) | 0.920 ms (3.17×) | **0.464 ms (6.39×)** ✅ |
| counterfactual (dowhy) | 2.171 ms (1.00×) | 0.639 ms (3.45×) | 0.270 ms (8.09×) | 0.608 ms (3.60×) | **0.141 ms (15.50×)** ✅ |
| pcmci (tigramite) | 21.474 ms (1.00×) | 2.073 ms (10.39×) | 1.657 ms (13.08×) | 1.453 ms (14.86×) | **1.320 ms (16.42×)** ✅ |
| ges (causal-learn) | 3.439 ms (1.00×) | 1.349 ms (2.53×) | 0.966 ms (3.57×) | 0.784 ms (4.45×) | **0.668 ms (5.08×)** ✅ |
| fci (causal-learn) | 1.133 ms (1.00×) | 0.945 ms (1.21×) | 0.592 ms (1.92×) | 0.422 ms (2.70×) | **0.319 ms (3.59×)** ✅ |
| mediation (numpy) | 0.550 ms (1.00×) | 4.151 ms (0.13×) | 1.609 ms (0.35×) | 1.532 ms (0.36×) | **0.087 ms (6.44×)** ✅ |
| pc (causal-learn) | 1.077 ms (1.00×) | 0.953 ms (1.12×) | 0.603 ms (1.76×) | 0.416 ms (2.56×) | **0.312 ms (3.41×)** ✅ |
| adjustment (statsmodels) | 0.534 ms (1.00×) | 3.583 ms (0.15×) | 0.816 ms (0.65×) | 1.820 ms (0.29×) | **0.086 ms (6.32×)** ✅ |
| aipw (doubleml) | 23.946 ms (1.00×) | 11.366 ms (2.11×) | 12.343 ms (1.94×) | 8.068 ms (2.97×) | **6.219 ms (3.83×)** ✅ |
| survival (lifelines) | 6.496 ms (1.00×) | 2.649 ms (2.47×) | 0.974 ms (6.69×) | 1.284 ms (5.23×) | **0.328 ms (19.93×)** ✅ |
| conformal (mapie) | 0.288 ms (1.00×) | 0.195 ms (1.48×) | **0.165 ms (1.74×)** ✅ | — | — |
| posterior (scipy) | 0.137 ms (1.00×) | 0.089 ms (1.53×) | **0.085 ms (1.60×)** ✅ | — | — |
| lingam (lingam) | 12.344 ms (1.00×) | 9.042 ms (1.37×) | 8.652 ms (1.43×) | 8.512 ms (1.45×) | **8.323 ms (1.49×)** ✅ |
| forecast (hierarchicalforecast) | 0.395 ms (1.00×) | 0.421 ms (0.94×) | 0.302 ms (1.30×) | 0.335 ms (1.20×) | **0.221 ms (1.76×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.588 ms (1.00×) | 0.418 ms (3.83×) | 0.236 ms (6.71×) | 0.399 ms (4.12×) | **0.115 ms (14.15×)** ✅ |
| counterfactual (dowhy) | 1.388 ms (1.00×) | 0.356 ms (3.86×) | 0.183 ms (7.50×) | 0.337 ms (3.99×) | **0.065 ms (20.58×)** ✅ |
| pcmci (tigramite) | 6.096 ms (1.00×) | 0.595 ms (10.03×) | 0.414 ms (14.65×) | 0.346 ms (17.23×) | **0.244 ms (24.93×)** ✅ |
| ges (causal-learn) | 3.200 ms (1.00×) | 0.545 ms (5.87×) | 0.369 ms (8.72×) | 0.312 ms (10.47×) | **0.201 ms (15.92×)** ✅ |
| fci (causal-learn) | 0.882 ms (1.00×) | 0.444 ms (1.94×) | 0.288 ms (3.04×) | 0.244 ms (3.66×) | **0.145 ms (5.95×)** ✅ |
| mediation (numpy) | 0.142 ms (1.00×) | 2.805 ms (0.05×) | 0.483 ms (0.29×) | 1.562 ms (0.09×) | **0.082 ms (1.70×)** ✅ |
| pc (causal-learn) | 0.811 ms (1.00×) | 0.429 ms (1.84×) | 0.277 ms (2.83×) | 0.232 ms (3.45×) | **0.139 ms (5.69×)** ✅ |
| adjustment (statsmodels) | 0.172 ms (1.00×) | 2.726 ms (0.06×) | 0.453 ms (0.38×) | 1.454 ms (0.12×) | **0.080 ms (2.22×)** ✅ |
| aipw (doubleml) | 10.730 ms (1.00×) | 3.884 ms (2.83×) | 1.740 ms (6.30×) | 2.317 ms (4.69×) | **0.784 ms (13.73×)** ✅ |
| survival (lifelines) | 6.115 ms (1.00×) | 1.801 ms (3.39×) | 0.354 ms (17.19×) | 0.954 ms (6.45×) | **0.096 ms (63.46×)** ✅ |
| conformal (mapie) | 0.192 ms (1.00×) | 0.058 ms (3.31×) | **0.046 ms (4.22×)** ✅ | — | — |
| posterior (scipy) | 0.138 ms (1.00×) | 0.059 ms (2.34×) | **0.055 ms (2.48×)** ✅ | — | — |
| lingam (lingam) | 4.499 ms (1.00×) | 1.095 ms (4.11×) | 0.929 ms (4.87×) | 0.897 ms (5.02×) | **0.785 ms (5.72×)** ✅ |
| forecast (hierarchicalforecast) | 0.100 ms (1.00×) | 0.173 ms (0.58×) | 0.096 ms (1.04×) | 0.113 ms (0.89×) | **0.040 ms (2.43×)** ✅ |

## Bayesian sampling

Higher effective samples per second (ESS/s) is better. Each cell gives the median of four independent runs using the lower ESS of the two logistic regression coefficients. Timings include 500 warmup and 1,000 retained steps per chain across four sequential chains. NumPyro uses a precompiled JAX loop. Antecedent uses the Rust sampler directly.

| Sampler | Antecedent bulk ESS/s | NumPyro bulk ESS/s | Antecedent tail ESS/s | NumPyro tail ESS/s | Maximum split R̂ across both |
|---|---:|---:|---:|---:|---:|
| NUTS | 610,844 | 52,393 | 471,793 | 37,391 | 1.0019 |
| HMC | 376,466 | 288,523 | 566,644 | 104,899 | 1.0050 |

The two samplers target the same binomial logistic posterior. NUTS reports divergences and tree depth. Antecedent’s fixed-step HMC API does not expose divergence counts. [Diagnostic gates](specialist.md) · [Raw chain diagnostics](sampling.json)

## Specialist comparisons

Medians in milliseconds over 12 calls after a warmup. Speed factors here are ratios of medians. These comparisons cover the stated outputs on individual fixtures. They do not enter the headline counts. Rust rows time numerical kernels. Python rows include library-specific result construction. Sharp RD matches the conventional jump and HC0 standard error. Antecedent also performs 199 bootstrap refits while rdrobust computes bias-corrected quantities. The sequential DR reference implements the same score with fewer checks. [Methods and limitations](specialist.md) · [Raw timings](specialist.json)

| Workload | Path | Reference | Antecedent (ms) | Reference (ms) | Antecedent speed |
|---|---|---|---:|---:|---|
| ODE · 2 states · 1:1 | Python | SciPy RK45 | 0.1193 | 0.3967 | 3.32× faster |
| ODE · 2 states · 100:1 | Python | SciPy RK45 | 0.2685 | 2.6643 | 9.92× faster |
| ODE · 2 states · 1000:1 | Python | SciPy RK45 | 0.5269 | 9.0400 | 17.16× faster |
| ODE · 8 states · 1:1 | Python | SciPy RK45 | 0.1607 | 0.4064 | 2.53× faster |
| ODE · 8 states · 100:1 | Python | SciPy RK45 | 0.7843 | 3.4140 | 4.35× faster |
| ODE · 8 states · 1000:1 | Python | SciPy RK45 | 1.5631 | 8.9686 | 5.74× faster |
| ODE · 32 states · 1:1 | Python | SciPy RK45 | 0.5334 | 0.3976 | 1.34× slower |
| ODE · 32 states · 100:1 | Python | SciPy RK45 | 4.4374 | 3.6809 | 1.21× slower |
| ODE · 32 states · 1000:1 | Python | SciPy RK45 | 9.8903 | 9.5408 | 1.04× slower |
| Weighted refit · 1000 × 8 · full rank | Rust | SciPy GELSY | 0.1287 | 0.3064 | 2.38× faster |
| Weighted refit · 1000 × 8 · rank deficient | Rust | SciPy GELSY | 0.1546 | 0.3042 | 1.97× faster |
| Sharp RD · 1000 rows | Python | rdrobust | 4.9751 | 1.0270 | 4.84× slower |
| Two-period fixed effects · 1000 subjects | Python | PyFixest | 6.0850 | 7.8934 | 1.30× faster |
| Matching · 1000 rows | Python | SciPy cKDTree + OLS | 2.9322 | 0.6327 | 4.63× slower |
| Weighted refit · 10000 × 8 · full rank | Rust | SciPy GELSY | 0.5686 | 1.0327 | 1.82× faster |
| Weighted refit · 10000 × 8 · rank deficient | Rust | SciPy GELSY | 0.6562 | 1.0211 | 1.56× faster |
| Sharp RD · 10000 rows | Python | rdrobust | 27.0998 | 3.1380 | 8.64× slower |
| Two-period fixed effects · 10000 subjects | Python | PyFixest | 40.5081 | 14.4881 | 2.80× slower |
| Matching · 10000 rows | Python | SciPy cKDTree + OLS | 7.9385 | 5.5863 | 1.42× slower |
| Matching · 100000 rows | Python | SciPy cKDTree + OLS | 61.7630 | 68.8023 | 1.11× faster |
| Synthetic control · 4 donors | Python | SciPy SLSQP | 2.4314 | 1.2662 | 1.92× slower |
| Synthetic control · 8 donors | Python | SciPy SLSQP | 4.3535 | 4.0153 | 1.08× slower |
| Cross-fitted sequential DR · 2 decisions | Python | SciPy OLS + NumPy scores | 4.9272 | 0.3147 | 15.66× slower |
| Cross-fitted sequential DR · 8 decisions | Python | SciPy OLS + NumPy scores | 7.1211 | 0.6198 | 11.49× slower |
| Cross-fitted sequential DR · 16 decisions | Python | SciPy OLS + NumPy scores | 9.9897 | 1.0566 | 9.45× slower |
| Front-door ID · 1 mediator | Python | y0 | 0.3981 | 0.3995 | 1.00× faster |
| Front-door ID · 3 mediators | Python | y0 | 0.4288 | 0.7857 | 1.83× faster |
| Front-door ID · 6 mediators | Python | y0 | 0.4825 | 1.6461 | 3.41× faster |
| Exact Shapley · 6 players | Rust | SHAP Exact | 0.0014 | 0.1868 | 133.87× faster |
| Exact Shapley · 10 players | Rust | SHAP Exact | 0.0479 | 0.6237 | 13.03× faster |
| Exact Shapley · 12 players | Rust | SHAP Exact | 0.1951 | 1.8452 | 9.46× faster |
| Preference bounds · box | Python | SciPy HiGHS | 0.3756 | 2.0036 | 5.33× faster |
| Preference bounds · coupled | Python | SciPy HiGHS | 0.3764 | 2.3887 | 6.35× faster |

## Discovery scaling and Kalman results

These exploratory Python runs use one seeded dataset per configuration. They are separate from the 14 headline workloads. Times are medians in milliseconds. Speed factors use paired timings. [Methods](scaling.md) · [Raw timings](scaling.json)

### Fresh graph searches

Four paired rounds on 1,000 observations. PC and FCI use causal-learn. PCMCI uses Tigramite. All three latent FCI fixtures were excluded because endpoints differed.

| Search | Variables | Conditioning cap | Edges | Antecedent (ms) | External (ms) | Antecedent speed |
|---|---:|---:|---:|---:|---:|---|
| PC · sparse | 10 | 8 | 9 | 1.011 | 14.706 | 14.48× faster |
| PC · sparse | 25 | 23 | 24 | 2.802 | 153.956 | 55.83× faster |
| PC · sparse | 50 | 48 | 49 | 8.649 | 778.333 | 89.45× faster |
| PC · sparse | 100 | 98 | 99 | 140.432 | 5,606.889 | 39.69× faster |
| PCMCI · max lag 1 | 10 | 2 | 9 | 1.970 | 66.924 | 34.11× faster |
| PCMCI · max lag 3 | 10 | 2 | 9 | 4.362 | 204.813 | 46.95× faster |
| PCMCI · max lag 6 | 10 | 2 | 12 | 7.510 | 416.046 | 55.41× faster |
| PCMCI · max lag 12 | 10 | 2 | 14 | 14.328 | 828.029 | 57.71× faster |

### Kalman filtering and smoothing

Twelve paired rounds against statsmodels. Both models are bound before timing. Missing series omit every fifth observation.

| Operation | Periods | Missing | Antecedent (ms) | statsmodels (ms) | Antecedent speed |
|---|---:|---:|---:|---:|---|
| Filter | 1,000 | 0% | 0.969 | 0.542 | 1.78× slower |
| Smoother | 1,000 | 0% | 1.499 | 1.164 | 1.27× slower |
| Filter | 1,000 | 20% | 0.953 | 1.764 | 1.84× faster |
| Smoother | 1,000 | 20% | 1.473 | 2.397 | 1.62× faster |
| Filter | 10,000 | 0% | 8.742 | 4.756 | 1.83× slower |
| Smoother | 10,000 | 0% | 13.904 | 10.648 | 1.31× slower |
| Filter | 10,000 | 20% | 8.506 | 16.911 | 1.99× faster |
| Smoother | 10,000 | 20% | 13.811 | 23.101 | 1.68× faster |

## Timing boundaries

Python includes fresh declaration and execution for four studies. Prepared Python reruns their materialized studies. Discovery reruns searches on fresh or retained inputs. Both GCM queries use prefit models. Prepared Python binds the policy once.

Direct Rust prepares and executes an existing declaration. Prepared Rust reuses the materialized study. For forecast, direct Rust loads the artifact each time and prepared Rust reuses the loaded nowcast. Python likewise loads the artifact or reuses its prepared forecast. Posterior and conformal are standalone operations.

Adjustment and mediation use narrower regression references. See the [protocol](README.md) for details.

Optimized development builds on macOS-26.5.2-arm64-arm-64bit with Python 3.11.15 and rustc 1.97.1 (8bab26f4f 2026-07-14).
Runner revision `947f9515c4`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.83× faster (120/120) | 6.71× faster (120/120) | 4.12× faster (120/120) | 14.15× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.09× faster (120/120) | 4.78× faster (120/120) | 3.17× faster (120/120) | 6.39× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.86× faster (120/120) | 7.50× faster (120/120) | 3.99× faster (120/120) | 20.58× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.45× faster (120/120) | 8.09× faster (120/120) | 3.60× faster (120/120) | 15.50× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 10.03× faster (120/120) | 14.65× faster (120/120) | 17.23× faster (120/120) | 24.93× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.39× faster (120/120) | 13.08× faster (120/120) | 14.86× faster (120/120) | 16.42× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 5.87× faster (120/120) | 8.72× faster (120/120) | 10.47× faster (120/120) | 15.92× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.53× faster (120/120) | 3.57× faster (120/120) | 4.45× faster (120/120) | 5.08× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.94× faster (120/120) | 3.04× faster (120/120) | 3.66× faster (120/120) | 5.95× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.21× faster (117/120) | 1.92× faster (120/120) | 2.70× faster (120/120) | 3.59× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 19.98× slower (0/120) | 3.41× slower (0/120) | 11.00× slower (0/120) | 1.70× faster (113/120) |
| mediation | 10000 | numpy 2.4.6 | 7.55× slower (0/120) | 2.90× slower (0/120) | 2.76× slower (0/120) | 6.44× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.84× faster (120/120) | 2.83× faster (120/120) | 3.45× faster (120/120) | 5.69× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.12× faster (103/120) | 1.76× faster (120/120) | 2.56× faster (120/120) | 3.41× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 15.92× slower (0/120) | 2.66× slower (0/120) | 8.52× slower (0/120) | 2.22× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 6.76× slower (0/120) | 1.53× slower (0/120) | 3.42× slower (0/120) | 6.32× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.83× faster (120/120) | 6.30× faster (120/120) | 4.69× faster (119/120) | 13.73× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.11× faster (120/120) | 1.94× faster (120/120) | 2.97× faster (120/120) | 3.83× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.39× faster (120/120) | 17.19× faster (120/120) | 6.45× faster (120/120) | 63.46× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.47× faster (120/120) | 6.69× faster (120/120) | 5.23× faster (120/120) | 19.93× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.31× faster (120/120) | 4.22× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.48× faster (120/120) | 1.74× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.34× faster (120/120) | 2.48× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.53× faster (120/120) | 1.60× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 4.11× faster (120/120) | 4.87× faster (120/120) | 5.02× faster (120/120) | 5.72× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.37× faster (120/120) | 1.43× faster (120/120) | 1.45× faster (120/120) | 1.49× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.73× slower (0/120) | 1.04× faster (96/120) | 1.12× slower (17/120) | 2.43× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.06× slower (32/120) | 1.30× faster (120/120) | 1.20× faster (115/120) | 1.76× faster (120/120) |
