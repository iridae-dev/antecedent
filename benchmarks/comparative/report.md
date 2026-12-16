# External baseline vs fresh and prepared Antecedent execution

Each cell shows median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.541 ms (1.00×) | 0.839 ms (3.05×) | 0.535 ms (4.74×) | 0.815 ms (3.17×) | **0.412 ms (6.15×)** ✅ |
| counterfactual (dowhy) | 1.940 ms (1.00×) | 0.591 ms (3.34×) | 0.265 ms (7.41×) | 0.574 ms (3.43×) | **0.129 ms (15.05×)** ✅ |
| pcmci (tigramite) | 19.059 ms (1.00×) | 1.796 ms (10.61×) | 1.449 ms (13.19×) | 1.267 ms (15.10×) | **1.172 ms (16.27×)** ✅ |
| ges (causal-learn) | 3.181 ms (1.00×) | 1.341 ms (2.42×) | 0.981 ms (3.31×) | 0.782 ms (4.13×) | **0.651 ms (4.89×)** ✅ |
| fci (causal-learn) | 1.071 ms (1.00×) | 0.943 ms (1.14×) | 0.584 ms (1.81×) | 0.418 ms (2.56×) | **0.303 ms (3.45×)** ✅ |
| mediation (numpy) | 0.502 ms (1.00×) | 4.521 ms (0.11×) | 2.042 ms (0.25×) | 1.467 ms (0.34×) | **0.071 ms (6.93×)** ✅ |
| pc (causal-learn) | 0.921 ms (1.00×) | 0.886 ms (1.07×) | 0.553 ms (1.67×) | 0.375 ms (2.51×) | **0.282 ms (3.24×)** ✅ |
| adjustment (statsmodels) | 0.465 ms (1.00×) | 3.989 ms (0.12×) | 1.400 ms (0.34×) | 1.699 ms (0.27×) | **0.071 ms (6.62×)** ✅ |
| aipw (doubleml) | 23.264 ms (1.00×) | 11.255 ms (2.07×) | 12.347 ms (1.90×) | 7.993 ms (2.93×) | **6.191 ms (3.77×)** ✅ |
| survival (lifelines) | 6.215 ms (1.00×) | 2.801 ms (2.22×) | 0.946 ms (6.53×) | 1.436 ms (4.45×) | **0.319 ms (19.90×)** ✅ |
| conformal (mapie) | 0.289 ms (1.00×) | 0.196 ms (1.48×) | **0.165 ms (1.75×)** ✅ | — | — |
| posterior (scipy) | 0.133 ms (1.00×) | 0.089 ms (1.49×) | **0.084 ms (1.57×)** ✅ | — | — |
| lingam (lingam) | 12.017 ms (1.00×) | 9.022 ms (1.33×) | 8.686 ms (1.39×) | 8.533 ms (1.41×) | **8.395 ms (1.43×)** ✅ |
| forecast (hierarchicalforecast) | 0.366 ms (1.00×) | 1.215 ms (0.30×) | 0.284 ms (1.30×) | 1.144 ms (0.32×) | **0.216 ms (1.70×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.236 ms (1.00×) | 0.317 ms (3.85×) | 0.190 ms (6.72×) | 0.301 ms (4.02×) | **0.081 ms (14.45×)** ✅ |
| counterfactual (dowhy) | 1.053 ms (1.00×) | 0.282 ms (3.74×) | 0.139 ms (7.62×) | 0.266 ms (3.96×) | **0.048 ms (21.90×)** ✅ |
| pcmci (tigramite) | 5.538 ms (1.00×) | 0.630 ms (8.99×) | 0.431 ms (12.92×) | 0.368 ms (15.30×) | **0.241 ms (23.43×)** ✅ |
| ges (causal-learn) | 2.768 ms (1.00×) | 0.418 ms (6.62×) | 0.294 ms (9.34×) | 0.238 ms (11.63×) | **0.166 ms (16.75×)** ✅ |
| fci (causal-learn) | 0.819 ms (1.00×) | 0.448 ms (1.81×) | 0.309 ms (2.74×) | 0.238 ms (3.38×) | **0.143 ms (5.59×)** ✅ |
| mediation (numpy) | 0.117 ms (1.00×) | 2.642 ms (0.04×) | 0.449 ms (0.25×) | 1.459 ms (0.08×) | **0.063 ms (1.83×)** ✅ |
| pc (causal-learn) | 0.744 ms (1.00×) | 0.454 ms (1.66×) | 0.298 ms (2.56×) | 0.221 ms (3.35×) | **0.138 ms (5.43×)** ✅ |
| adjustment (statsmodels) | 0.138 ms (1.00×) | 2.541 ms (0.05×) | 0.458 ms (0.30×) | 1.380 ms (0.10×) | **0.064 ms (2.12×)** ✅ |
| aipw (doubleml) | 9.801 ms (1.00×) | 3.760 ms (2.67×) | 1.606 ms (6.12×) | 2.240 ms (4.38×) | **0.737 ms (13.18×)** ✅ |
| survival (lifelines) | 5.857 ms (1.00×) | 1.909 ms (3.05×) | 0.344 ms (17.04×) | 1.053 ms (5.51×) | **0.093 ms (62.45×)** ✅ |
| conformal (mapie) | 0.198 ms (1.00×) | 0.059 ms (3.32×) | **0.049 ms (3.94×)** ✅ | — | — |
| posterior (scipy) | 0.136 ms (1.00×) | 0.060 ms (2.27×) | **0.057 ms (2.40×)** ✅ | — | — |
| lingam (lingam) | 4.443 ms (1.00×) | 1.123 ms (4.01×) | 0.961 ms (4.64×) | 0.894 ms (4.93×) | **0.798 ms (5.54×)** ✅ |
| forecast (hierarchicalforecast) | 0.095 ms (1.00×) | 0.266 ms (0.36×) | 0.093 ms (1.02×) | 0.205 ms (0.46×) | **0.039 ms (2.45×)** ✅ |

## Timing boundaries

Python includes fresh declaration and execution for four studies. Prepared Python reruns their materialized studies. Discovery reruns searches on fresh or retained inputs. Both GCM queries use prefit models. Prepared Python binds the policy once.

Direct Rust prepares and executes an existing declaration. Prepared Rust reuses the materialized study. For forecast, direct Rust loads the artifact each time and prepared Rust reuses the loaded nowcast. Python likewise loads the artifact or reuses its prepared forecast. Posterior and conformal are standalone operations.

Adjustment and mediation use narrower regression references. See the [protocol](README.md) for details.

Optimized development builds on macOS-26.5.2-arm64-arm-64bit with Python 3.11.15 and rustc 1.97.1 (8bab26f4f 2026-07-14).
Runner revision `a75fbeee38`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.85× faster (120/120) | 6.72× faster (120/120) | 4.02× faster (120/120) | 14.45× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.05× faster (120/120) | 4.74× faster (120/120) | 3.17× faster (120/120) | 6.15× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.74× faster (120/120) | 7.62× faster (120/120) | 3.96× faster (120/120) | 21.90× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.34× faster (119/120) | 7.41× faster (120/120) | 3.43× faster (120/120) | 15.05× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 8.99× faster (120/120) | 12.92× faster (120/120) | 15.30× faster (120/120) | 23.43× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.61× faster (120/120) | 13.19× faster (120/120) | 15.10× faster (120/120) | 16.27× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 6.62× faster (120/120) | 9.34× faster (120/120) | 11.63× faster (120/120) | 16.75× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.42× faster (120/120) | 3.31× faster (120/120) | 4.13× faster (120/120) | 4.89× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.81× faster (120/120) | 2.74× faster (120/120) | 3.38× faster (120/120) | 5.59× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.14× faster (114/120) | 1.81× faster (120/120) | 2.56× faster (120/120) | 3.45× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 22.52× slower (0/120) | 3.93× slower (0/120) | 12.40× slower (0/120) | 1.83× faster (119/120) |
| mediation | 10000 | numpy 2.4.6 | 8.98× slower (0/120) | 4.06× slower (0/120) | 2.92× slower (0/120) | 6.93× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.66× faster (120/120) | 2.56× faster (120/120) | 3.35× faster (120/120) | 5.43× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.07× faster (95/120) | 1.67× faster (120/120) | 2.51× faster (120/120) | 3.24× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 18.23× slower (0/120) | 3.33× slower (0/120) | 9.98× slower (0/120) | 2.12× faster (120/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 8.54× slower (0/120) | 2.98× slower (0/120) | 3.65× slower (0/120) | 6.62× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.67× faster (120/120) | 6.12× faster (120/120) | 4.38× faster (119/120) | 13.18× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.07× faster (119/120) | 1.90× faster (120/120) | 2.93× faster (120/120) | 3.77× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.05× faster (120/120) | 17.04× faster (120/120) | 5.51× faster (120/120) | 62.45× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.22× faster (120/120) | 6.53× faster (120/120) | 4.45× faster (120/120) | 19.90× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.32× faster (120/120) | 3.94× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.48× faster (120/120) | 1.75× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.27× faster (120/120) | 2.40× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.49× faster (120/120) | 1.57× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 4.01× faster (120/120) | 4.64× faster (120/120) | 4.93× faster (120/120) | 5.54× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.33× faster (120/120) | 1.39× faster (120/120) | 1.41× faster (120/120) | 1.43× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 2.76× slower (0/120) | 1.02× faster (78/120) | 2.16× slower (0/120) | 2.45× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 3.32× slower (0/120) | 1.30× faster (120/120) | 3.13× slower (0/120) | 1.70× faster (120/120) |

## Untimed setup observations

These single measurements in milliseconds describe setup on this run. They are less stable than the repeated execution medians. Rust times Study::prepare after declaration or forecast artifact consumption. Python times binding and, for deferred studies, the first estimate separately. A dash means that stage was not measured.

| Workload | n | Rust setup | Python prepare | Python first execution |
|---|---:|---:|---:|---:|
| intervention | 1000 | 4.7060 | 0.8584 | — |
| intervention | 10000 | 0.5203 | 0.0425 | — |
| counterfactual | 1000 | 0.3839 | 0.0517 | — |
| counterfactual | 10000 | 0.4991 | 0.0327 | — |
| pcmci | 1000 | 0.6489 | 1.3284 | — |
| pcmci | 10000 | 0.9001 | 0.7052 | — |
| ges | 1000 | 0.4577 | 0.4959 | — |
| ges | 10000 | 0.7258 | 0.6801 | — |
| fci | 1000 | 0.5064 | 0.4969 | — |
| fci | 10000 | 0.8758 | 0.7836 | — |
| mediation | 1000 | 1.2646 | 12.7575 | 73.4763 |
| mediation | 10000 | 0.8615 | 1.2914 | 3.3523 |
| pc | 1000 | 0.4710 | 0.4171 | — |
| pc | 10000 | 0.8139 | 0.7715 | — |
| adjustment | 1000 | 1.2007 | 3.1181 | 3.4234 |
| adjustment | 10000 | 1.2488 | 1.5596 | 2.5278 |
| aipw | 1000 | 1.7269 | 1.7368 | 3.7839 |
| aipw | 10000 | 7.1051 | 1.3818 | 10.0440 |
| survival | 1000 | 0.6751 | 1.5623 | 1.3589 |
| survival | 10000 | 1.1139 | 1.5713 | 1.4076 |
| lingam | 1000 | 0.4608 | 0.5518 | — |
| lingam | 10000 | 0.7099 | 0.6118 | — |
| forecast | 1000 | 0.5511 | 0.3743 | — |
| forecast | 10000 | 0.2511 | 0.1130 | — |
