# External baseline vs fresh and prepared Antecedent execution

Each cell shows median milliseconds (speed relative to baseline). Lower times and higher multiples are faster. Each factor is the median of the paired baseline time divided by the implementation time. ✅ marks the lowest median time in each row. A dash means no separate prepared path was measured.

## 10,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 2.614 ms (1.00×) | 0.852 ms (3.06×) | 0.552 ms (4.74×) | 0.848 ms (3.07×) | **0.422 ms (6.11×)** ✅ |
| counterfactual (dowhy) | 1.981 ms (1.00×) | 0.617 ms (3.21×) | 0.267 ms (7.35×) | 0.577 ms (3.46×) | **0.137 ms (14.49×)** ✅ |
| pcmci (tigramite) | 19.722 ms (1.00×) | 1.903 ms (10.44×) | 1.507 ms (13.13×) | 1.329 ms (15.04×) | **1.201 ms (16.48×)** ✅ |
| ges (causal-learn) | 3.002 ms (1.00×) | 1.195 ms (2.54×) | 0.876 ms (3.44×) | 0.702 ms (4.27×) | **0.601 ms (4.97×)** ✅ |
| fci (causal-learn) | 0.949 ms (1.00×) | 0.833 ms (1.14×) | 0.529 ms (1.80×) | 0.365 ms (2.61×) | **0.279 ms (3.38×)** ✅ |
| mediation (numpy) | 0.519 ms (1.00×) | 4.631 ms (0.11×) | 2.108 ms (0.25×) | 1.569 ms (0.33×) | **0.081 ms (6.45×)** ✅ |
| pc (causal-learn) | 0.851 ms (1.00×) | 0.822 ms (1.04×) | 0.518 ms (1.65×) | 0.353 ms (2.42×) | **0.268 ms (3.17×)** ✅ |
| adjustment (statsmodels) | 0.499 ms (1.00×) | 3.918 ms (0.13×) | 1.218 ms (0.41×) | 1.787 ms (0.28×) | **0.079 ms (6.27×)** ✅ |
| aipw (doubleml) | 22.834 ms (1.00×) | 11.176 ms (2.05×) | 12.216 ms (1.87×) | 7.985 ms (2.87×) | **6.119 ms (3.72×)** ✅ |
| survival (lifelines) | 6.305 ms (1.00×) | 2.667 ms (2.36×) | 0.944 ms (6.67×) | 1.373 ms (4.58×) | **0.312 ms (20.47×)** ✅ |
| conformal (mapie) | 0.270 ms (1.00×) | 0.184 ms (1.45×) | **0.161 ms (1.67×)** ✅ | — | — |
| posterior (scipy) | 0.135 ms (1.00×) | 0.088 ms (1.52×) | **0.085 ms (1.57×)** ✅ | — | — |
| lingam (lingam) | 12.170 ms (1.00×) | 9.154 ms (1.33×) | 8.732 ms (1.39×) | 8.588 ms (1.42×) | **8.409 ms (1.45×)** ✅ |
| forecast (hierarchicalforecast) | 0.370 ms (1.00×) | 0.386 ms (0.97×) | 0.284 ms (1.31×) | 0.309 ms (1.20×) | **0.216 ms (1.72×)** ✅ |

## 1,000 rows

| Workload | External baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---:|---:|---:|---:|
| intervention (dowhy) | 1.306 ms (1.00×) | 0.341 ms (3.81×) | 0.213 ms (6.10×) | 0.352 ms (3.74×) | **0.093 ms (13.55×)** ✅ |
| counterfactual (dowhy) | 1.153 ms (1.00×) | 0.301 ms (3.73×) | 0.165 ms (7.05×) | 0.291 ms (3.89×) | **0.056 ms (20.36×)** ✅ |
| pcmci (tigramite) | 5.548 ms (1.00×) | 0.627 ms (8.93×) | 0.428 ms (13.03×) | 0.355 ms (15.39×) | **0.240 ms (23.29×)** ✅ |
| ges (causal-learn) | 2.871 ms (1.00×) | 0.458 ms (6.22×) | 0.317 ms (9.07×) | 0.263 ms (10.88×) | **0.173 ms (16.62×)** ✅ |
| fci (causal-learn) | 0.710 ms (1.00×) | 0.368 ms (1.94×) | 0.243 ms (2.94×) | 0.202 ms (3.52×) | **0.118 ms (6.04×)** ✅ |
| mediation (numpy) | 0.120 ms (1.00×) | 2.637 ms (0.05×) | 0.473 ms (0.26×) | 1.446 ms (0.08×) | **0.064 ms (1.85×)** ✅ |
| pc (causal-learn) | 0.639 ms (1.00×) | 0.369 ms (1.73×) | 0.242 ms (2.62×) | 0.197 ms (3.23×) | **0.115 ms (5.56×)** ✅ |
| adjustment (statsmodels) | 0.142 ms (1.00×) | 2.494 ms (0.06×) | 0.434 ms (0.33×) | 1.366 ms (0.10×) | **0.061 ms (2.29×)** ✅ |
| aipw (doubleml) | 9.810 ms (1.00×) | 3.616 ms (2.73×) | 1.588 ms (6.19×) | 2.280 ms (4.30×) | **0.731 ms (13.33×)** ✅ |
| survival (lifelines) | 6.119 ms (1.00×) | 2.018 ms (3.05×) | 0.378 ms (16.35×) | 1.092 ms (5.42×) | **0.101 ms (59.29×)** ✅ |
| conformal (mapie) | 0.183 ms (1.00×) | 0.055 ms (3.34×) | **0.044 ms (4.11×)** ✅ | — | — |
| posterior (scipy) | 0.140 ms (1.00×) | 0.059 ms (2.35×) | **0.057 ms (2.45×)** ✅ | — | — |
| lingam (lingam) | 4.770 ms (1.00×) | 1.164 ms (4.03×) | 1.005 ms (4.73×) | 0.946 ms (5.03×) | **0.841 ms (5.67×)** ✅ |
| forecast (hierarchicalforecast) | 0.100 ms (1.00×) | 0.175 ms (0.58×) | 0.097 ms (1.04×) | 0.113 ms (0.89×) | **0.040 ms (2.44×)** ✅ |

## Timing boundaries

Python includes fresh declaration and execution for four studies. Prepared Python reruns their materialized studies. Discovery reruns searches on fresh or retained inputs. Both GCM queries use prefit models. Prepared Python binds the policy once.

Direct Rust prepares and executes an existing declaration. Prepared Rust reuses the materialized study. For forecast, direct Rust loads the artifact each time and prepared Rust reuses the loaded nowcast. Python likewise loads the artifact or reuses its prepared forecast. Posterior and conformal are standalone operations.

Adjustment and mediation use narrower regression references. See the [protocol](README.md) for details.

Optimized development builds on macOS-26.5.2-arm64-arm-64bit with Python 3.11.15 and rustc 1.97.1 (8bab26f4f 2026-07-14).
Runner revision `90d1f40999`. Each case had 2 warmups and 120 timed rounds.

## Relative to the external baseline

Factors use the median within-round ratio. Parentheses count rounds won by Antecedent.

| Workload | n | Baseline | Python | Direct Rust | Prepared Python | Prepared Rust |
|---|---:|---|---|---|---|---|
| intervention | 1000 | dowhy 0.14 | 3.81× faster (120/120) | 6.10× faster (120/120) | 3.74× faster (120/120) | 13.55× faster (120/120) |
| intervention | 10000 | dowhy 0.14 | 3.06× faster (120/120) | 4.74× faster (120/120) | 3.07× faster (120/120) | 6.11× faster (120/120) |
| counterfactual | 1000 | dowhy 0.14 | 3.73× faster (120/120) | 7.05× faster (120/120) | 3.89× faster (120/120) | 20.36× faster (120/120) |
| counterfactual | 10000 | dowhy 0.14 | 3.21× faster (120/120) | 7.35× faster (120/120) | 3.46× faster (120/120) | 14.49× faster (120/120) |
| pcmci | 1000 | tigramite 5.2.9.7 | 8.93× faster (120/120) | 13.03× faster (120/120) | 15.39× faster (120/120) | 23.29× faster (120/120) |
| pcmci | 10000 | tigramite 5.2.9.7 | 10.44× faster (120/120) | 13.13× faster (120/120) | 15.04× faster (120/120) | 16.48× faster (120/120) |
| ges | 1000 | causal-learn 0.1.4.3 | 6.22× faster (120/120) | 9.07× faster (120/120) | 10.88× faster (120/120) | 16.62× faster (120/120) |
| ges | 10000 | causal-learn 0.1.4.3 | 2.54× faster (120/120) | 3.44× faster (120/120) | 4.27× faster (120/120) | 4.97× faster (120/120) |
| fci | 1000 | causal-learn 0.1.4.3 | 1.94× faster (120/120) | 2.94× faster (120/120) | 3.52× faster (120/120) | 6.04× faster (120/120) |
| fci | 10000 | causal-learn 0.1.4.3 | 1.14× faster (120/120) | 1.80× faster (120/120) | 2.61× faster (120/120) | 3.38× faster (120/120) |
| mediation | 1000 | numpy 2.4.6 | 21.84× slower (0/120) | 3.90× slower (0/120) | 12.01× slower (0/120) | 1.85× faster (119/120) |
| mediation | 10000 | numpy 2.4.6 | 8.84× slower (0/120) | 4.03× slower (0/120) | 3.03× slower (0/120) | 6.45× faster (120/120) |
| pc | 1000 | causal-learn 0.1.4.3 | 1.73× faster (120/120) | 2.62× faster (120/120) | 3.23× faster (120/120) | 5.56× faster (120/120) |
| pc | 10000 | causal-learn 0.1.4.3 | 1.04× faster (94/120) | 1.65× faster (120/120) | 2.42× faster (120/120) | 3.17× faster (120/120) |
| adjustment | 1000 | statsmodels 0.15.0 | 17.44× slower (0/120) | 3.05× slower (0/120) | 9.64× slower (0/120) | 2.29× faster (119/120) |
| adjustment | 10000 | statsmodels 0.15.0 | 7.86× slower (0/120) | 2.45× slower (0/120) | 3.62× slower (0/120) | 6.27× faster (120/120) |
| aipw | 1000 | doubleml 0.11.5 | 2.73× faster (120/120) | 6.19× faster (120/120) | 4.30× faster (120/120) | 13.33× faster (120/120) |
| aipw | 10000 | doubleml 0.11.5 | 2.05× faster (120/120) | 1.87× faster (120/120) | 2.87× faster (120/120) | 3.72× faster (120/120) |
| survival | 1000 | lifelines 0.30.3 | 3.05× faster (120/120) | 16.35× faster (120/120) | 5.42× faster (120/120) | 59.29× faster (120/120) |
| survival | 10000 | lifelines 0.30.3 | 2.36× faster (120/120) | 6.67× faster (120/120) | 4.58× faster (120/120) | 20.47× faster (120/120) |
| conformal | 1000 | mapie 1.6.0 | 3.34× faster (120/120) | 4.11× faster (120/120) | — | — |
| conformal | 10000 | mapie 1.6.0 | 1.45× faster (119/120) | 1.67× faster (120/120) | — | — |
| posterior | 1000 | scipy 1.15.3 | 2.35× faster (120/120) | 2.45× faster (120/120) | — | — |
| posterior | 10000 | scipy 1.15.3 | 1.52× faster (120/120) | 1.57× faster (120/120) | — | — |
| lingam | 1000 | lingam 1.12.2 | 4.03× faster (120/120) | 4.73× faster (120/120) | 5.03× faster (120/120) | 5.67× faster (120/120) |
| lingam | 10000 | lingam 1.12.2 | 1.33× faster (120/120) | 1.39× faster (120/120) | 1.42× faster (120/120) | 1.45× faster (120/120) |
| forecast | 1000 | hierarchicalforecast 1.5.3 | 1.73× slower (0/120) | 1.04× faster (93/120) | 1.12× slower (11/120) | 2.44× faster (120/120) |
| forecast | 10000 | hierarchicalforecast 1.5.3 | 1.03× slower (35/120) | 1.31× faster (120/120) | 1.20× faster (119/120) | 1.72× faster (120/120) |

## Untimed setup observations

These single measurements in milliseconds describe setup on this run. They are less stable than the repeated execution medians. Rust times Study::prepare after declaration or forecast artifact consumption. Python times binding and, for deferred studies, the first estimate separately. A dash means that stage was not measured.

| Workload | n | Rust setup | Python prepare | Python first execution |
|---|---:|---:|---:|---:|
| intervention | 1000 | 0.6225 | 0.3266 | — |
| intervention | 10000 | 0.5513 | 0.0489 | — |
| counterfactual | 1000 | 0.3902 | 0.0712 | — |
| counterfactual | 10000 | 0.5473 | 0.0580 | — |
| pcmci | 1000 | 0.5992 | 0.5678 | — |
| pcmci | 10000 | 0.8065 | 0.5901 | — |
| ges | 1000 | 0.4906 | 0.4786 | — |
| ges | 10000 | 0.6870 | 0.6171 | — |
| fci | 1000 | 0.4562 | 0.3971 | — |
| fci | 10000 | 0.7163 | 0.6114 | — |
| mediation | 1000 | 0.8271 | 6.5703 | 44.0517 |
| mediation | 10000 | 0.8860 | 1.2189 | 3.3889 |
| pc | 1000 | 0.4465 | 0.3319 | — |
| pc | 10000 | 0.7870 | 0.6340 | — |
| adjustment | 1000 | 0.7394 | 2.0341 | 2.3969 |
| adjustment | 10000 | 1.2607 | 1.6725 | 2.4707 |
| aipw | 1000 | 1.7962 | 1.6261 | 3.7502 |
| aipw | 10000 | 7.3182 | 1.4345 | 12.1403 |
| survival | 1000 | 0.6701 | 1.2348 | 1.3733 |
| survival | 10000 | 1.1103 | 1.3036 | 1.3526 |
| lingam | 1000 | 0.4802 | 0.5880 | — |
| lingam | 10000 | 0.8075 | 0.7183 | — |
| forecast | 1000 | 0.2969 | 0.2137 | — |
| forecast | 10000 | 0.2980 | 0.1455 | — |
