# Discovery scaling and state-space comparisons

Optimized Python on macOS arm64 with the same environment and native binary as
the [main comparison](report.md). These are separate exploratory runs on a
single seeded data set per configuration. They do not enter the main win counts.
Times are medians in milliseconds after one untimed check, with alternating order
for pairs. [Raw nanoseconds](scaling.json) · [Runner](scaling.py)

## Fresh graph searches

Both sides receive generated data. Antecedent binds and executes each search,
causal-learn runs stable PC or FCI, and Tigramite creates a PCMCI engine on an
existing frame each time. Four timed pairs per admitted case. Every graph must
match fresh and prepared Antecedent, then agree with the reference on all
endpoints or all directed lagged links. A mismatch suppresses the timing.
Agreement concerns the returned graph, not the recovery of the true generating
structure or equality of every intermediate test.

PC permits all conditioning sizes up to p−2. FCI uses depth two. PCMCI uses
lags from one through the stated maximum, conditioning depth two and no FDR.
All use 1,000 observations and alpha 0.001. The latent cases add overlapping
hidden Gaussian causes to triples of observed variables. All three FCI cases
disagreed on endpoints. Their relative speed remains unknown.

| Case | Edges | Antecedent | External |
|---|---:|---:|---:|
| sparse p=10 depth=8 lag=0 | 9 | 0.966 | 14.894 |
| sparse p=25 depth=23 lag=0 | 24 | 2.876 | 157.610 |
| sparse p=50 depth=48 lag=0 | 49 | 8.489 | 721.534 |
| sparse p=100 depth=98 lag=0 | 99 | 134.621 | 5007.549 |
| latent1 p=10 depth=2 lag=0 | 12 | excluded | different endpoints |
| latent3 p=10 depth=2 lag=0 | 11 | excluded | different endpoints |
| latent6 p=10 depth=2 lag=0 | 16 | excluded | different endpoints |
| temporal p=10 depth=2 lag=1 | 9 | 1.935 | 61.483 |
| temporal p=10 depth=2 lag=3 | 9 | 4.187 | 188.977 |
| temporal p=10 depth=2 lag=6 | 12 | 7.379 | 386.149 |
| temporal p=10 depth=2 lag=12 | 14 | 13.932 | 766.040 |

## Prepared discovery scaling

Six searches per row, each checked against a fresh run. Sparse PC uses one
parent per non-root variable. Dense PC uses up to floor(p/4) parents per node
in topological order, with coefficients normalized by the square root of the
parent count. The conditioning sweep holds the dense 25-variable data fixed.
The capped PC searches have no causal-learn timing because its public PC
entry point does not match that cap. At p=100 the dense case takes seconds.
This jump warrants profiling before extrapolating from small graphs.

| Case | Edges | Antecedent | External |
|---|---:|---:|---:|
| sparse p=10 depth=2 lag=0 | 9 | 0.410 | — |
| dense p=10 depth=2 lag=0 | 13 | 0.556 | — |
| sparse p=25 depth=2 lag=0 | 24 | 1.685 | — |
| dense p=25 depth=2 lag=0 | 62 | 5.167 | — |
| sparse p=50 depth=2 lag=0 | 49 | 6.786 | — |
| dense p=50 depth=2 lag=0 | 192 | 39.445 | — |
| sparse p=100 depth=2 lag=0 | 99 | 124.378 | — |
| dense p=100 depth=2 lag=0 | 541 | 3666.441 | — |
| dense p=25 depth=0 lag=0 | 219 | 1.377 | — |
| dense p=25 depth=1 lag=0 | 101 | 3.055 | — |
| dense p=25 depth=3 lag=0 | 57 | 6.102 | — |
| dense p=25 depth=4 lag=0 | 56 | 7.385 | — |
| latent1 p=10 depth=2 lag=0 | 12 | 0.761 | — |
| latent3 p=10 depth=2 lag=0 | 11 | 0.824 | — |
| latent6 p=10 depth=2 lag=0 | 16 | 1.237 | — |
| temporal p=10 depth=2 lag=1 | 9 | 1.221 | — |
| temporal p=10 depth=2 lag=3 | 9 | 3.319 | — |
| temporal p=10 depth=2 lag=6 | 12 | 6.524 | — |
| temporal p=10 depth=2 lag=12 | 14 | 12.621 | — |

## Kalman filter and smoother against statsmodels

Twelve pairs per row. Both bind a scalar Gaussian AR(1) model before timing,
with transition 0.8, initial distribution N(0,1), process variance 0.25 and
measurement variance 0.5. Missing cases mask every fifth measurement starting
at the first. Each run checks all filtered means, all requested smoothed means,
final mean and variance, log likelihood and missing count. Numerical tolerances
are 1e-8 relative and 1e-9 absolute. Antecedent also returns its nowcast law
and evidence. Statsmodels returns its own state-space result. These are API
timings. Statsmodels wins all complete series and Antecedent wins all masked
series on this fixture.

| Case | Edges | Antecedent | External |
|---|---:|---:|---:|
| kalman n=1000 missing=False smooth=False | — | 0.954 | 0.549 |
| kalman n=1000 missing=False smooth=True | — | 1.479 | 1.156 |
| kalman n=1000 missing=True smooth=False | — | 0.941 | 1.768 |
| kalman n=1000 missing=True smooth=True | — | 1.479 | 2.393 |
| kalman n=10000 missing=False smooth=False | — | 8.574 | 4.816 |
| kalman n=10000 missing=False smooth=True | — | 13.801 | 10.660 |
| kalman n=10000 missing=True smooth=False | — | 8.391 | 16.767 |
| kalman n=10000 missing=True smooth=True | — | 13.790 | 23.300 |

## Scope of inference comparisons

The SciPy Beta-Binomial case measures conjugacy only. No matched general
HMC or NUTS comparison was established in this environment. A comparison
requires the same likelihood, priors, transforms, parameterization and target
quantities, plus chain-indexed draws. Report bulk and tail effective samples
per second per common estimand, including the minimum across estimands,
alongside split R-hat, divergences and depth saturation. Separate compilation,
warmup, sampling and total time. Withhold speed rankings for failed convergence
or incompatible posterior summaries. Panel retry telemetry alone cannot supply
these measurements. Other specialist candidates remain unmeasured.

## Reproduction

Use the [comparative setup](README.md) with one thread for BLAS, OpenMP and
Rayon. From the repository root run both commands. Each emits one JSON object
per case. The combined raw file adds the path label prepared or fresh.

```sh
python benchmarks/comparative/scaling.py
python benchmarks/comparative/scaling.py --compare-graphs
```
