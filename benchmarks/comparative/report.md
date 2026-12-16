# External baseline vs fresh and prepared Antecedent execution

[Fresh graph searches](#fresh-graph-searches) · [Prepared discovery](#prepared-discovery) · [Kalman filtering and smoothing](#kalman-filtering-and-smoothing)

Each cell shows median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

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

## Discovery scaling and Kalman results

These exploratory Python runs use one seeded dataset per configuration. They are separate from the 14 headline workloads. Times are medians in milliseconds. Speed factors use paired timings. [Methods](scaling.md) · [Raw timings](scaling.json)

### Fresh graph searches

Four paired rounds on 1,000 observations. PC and FCI use causal-learn. PCMCI uses Tigramite. Disagreement on endpoints or lagged links excludes a comparison.

| Search | Variables | Conditioning cap | Edges | Antecedent (ms) | External (ms) | Antecedent speed |
|---|---:|---:|---:|---:|---:|---|
| PC · sparse | 10 | 8 | 9 | 0.966 | 14.894 | 15.47× faster |
| PC · sparse | 25 | 23 | 24 | 2.876 | 157.610 | 54.81× faster |
| PC · sparse | 50 | 48 | 49 | 8.489 | 721.534 | 85.09× faster |
| PC · sparse | 100 | 98 | 99 | 134.621 | 5,007.549 | 37.02× faster |
| FCI · hidden causes = 1 | 10 | 2 | 12 | — | — | Excluded (different endpoints) |
| FCI · hidden causes = 3 | 10 | 2 | 11 | — | — | Excluded (different endpoints) |
| FCI · hidden causes = 6 | 10 | 2 | 16 | — | — | Excluded (different endpoints) |
| PCMCI · max lag 1 | 10 | 2 | 9 | 1.935 | 61.483 | 31.54× faster |
| PCMCI · max lag 3 | 10 | 2 | 9 | 4.187 | 188.977 | 44.27× faster |
| PCMCI · max lag 6 | 10 | 2 | 12 | 7.379 | 386.149 | 52.58× faster |
| PCMCI · max lag 12 | 10 | 2 | 14 | 13.932 | 766.040 | 54.71× faster |

### Prepared discovery

Six searches on 1,000 observations, checked against fresh execution. The conditioning cap limits the maximum number of variables in a conditioning set. These are Antecedent-only measurements.

| Search | Variables | Conditioning cap | Edges | Antecedent (ms) |
|---|---:|---:|---:|---:|
| PC · sparse | 10 | 2 | 9 | 0.410 |
| PC · dense | 10 | 2 | 13 | 0.556 |
| PC · sparse | 25 | 2 | 24 | 1.685 |
| PC · dense | 25 | 2 | 62 | 5.167 |
| PC · sparse | 50 | 2 | 49 | 6.786 |
| PC · dense | 50 | 2 | 192 | 39.445 |
| PC · sparse | 100 | 2 | 99 | 124.378 |
| PC · dense | 100 | 2 | 541 | 3,666.441 |
| PC · dense | 25 | 0 | 219 | 1.377 |
| PC · dense | 25 | 1 | 101 | 3.055 |
| PC · dense | 25 | 3 | 57 | 6.102 |
| PC · dense | 25 | 4 | 56 | 7.385 |
| FCI · hidden causes = 1 | 10 | 2 | 12 | 0.761 |
| FCI · hidden causes = 3 | 10 | 2 | 11 | 0.824 |
| FCI · hidden causes = 6 | 10 | 2 | 16 | 1.237 |
| PCMCI · max lag 1 | 10 | 2 | 9 | 1.221 |
| PCMCI · max lag 3 | 10 | 2 | 9 | 3.319 |
| PCMCI · max lag 6 | 10 | 2 | 12 | 6.524 |
| PCMCI · max lag 12 | 10 | 2 | 14 | 12.621 |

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

## Untimed setup observations

These single measurements in milliseconds describe setup on this run. They are less stable than the repeated execution medians. Rust times Study::prepare after declaration or forecast artifact consumption. Python times binding and, for deferred studies, the first estimate separately. A dash means that stage was not measured.

| Workload | n | Rust setup | Python prepare | Python first execution |
|---|---:|---:|---:|---:|
| intervention | 1000 | 0.3958 | 0.1717 | — |
| intervention | 10000 | 0.5362 | 0.0544 | — |
| counterfactual | 1000 | 0.3991 | 0.0465 | — |
| counterfactual | 10000 | 0.5624 | 0.0597 | — |
| pcmci | 1000 | 0.4655 | 0.6042 | — |
| pcmci | 10000 | 0.7745 | 0.7116 | — |
| ges | 1000 | 0.4560 | 0.3967 | — |
| ges | 10000 | 0.7610 | 0.5967 | — |
| fci | 1000 | 0.4659 | 0.4790 | — |
| fci | 10000 | 0.7450 | 0.6257 | — |
| mediation | 1000 | 0.6109 | 6.3414 | 44.2675 |
| mediation | 10000 | 0.8536 | 1.0857 | 3.1614 |
| pc | 1000 | 0.4629 | 0.4290 | — |
| pc | 10000 | 0.7092 | 0.6197 | — |
| adjustment | 1000 | 0.7139 | 2.1695 | 2.2981 |
| adjustment | 10000 | 1.2011 | 1.5728 | 2.2454 |
| aipw | 1000 | 1.3422 | 1.5289 | 3.0337 |
| aipw | 10000 | 6.9365 | 1.3977 | 10.0650 |
| survival | 1000 | 0.5660 | 1.2310 | 1.3407 |
| survival | 10000 | 1.1154 | 1.5885 | 1.4877 |
| lingam | 1000 | 0.4573 | 0.6025 | — |
| lingam | 10000 | 0.7854 | 0.7761 | — |
| forecast | 1000 | 0.3001 | 0.1982 | — |
| forecast | 10000 | 0.3242 | 0.1549 | — |
