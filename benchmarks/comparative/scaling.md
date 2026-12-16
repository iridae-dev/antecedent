# Discovery scaling and state-space comparisons

Optimized Python on macOS arm64 with the environment and native binary used for
the [main comparison](report.md) at `947f9515c4`. These are separate exploratory runs on a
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
| sparse p=10 depth=8 lag=0 | 9 | 1.011 | 14.706 |
| sparse p=25 depth=23 lag=0 | 24 | 2.802 | 153.956 |
| sparse p=50 depth=48 lag=0 | 49 | 8.649 | 778.333 |
| sparse p=100 depth=98 lag=0 | 99 | 140.432 | 5606.889 |
| latent1 p=10 depth=2 lag=0 | 12 | excluded | different endpoints |
| latent3 p=10 depth=2 lag=0 | 11 | excluded | different endpoints |
| latent6 p=10 depth=2 lag=0 | 16 | excluded | different endpoints |
| temporal p=10 depth=2 lag=1 | 9 | 1.970 | 66.924 |
| temporal p=10 depth=2 lag=3 | 9 | 4.362 | 204.813 |
| temporal p=10 depth=2 lag=6 | 12 | 7.510 | 416.046 |
| temporal p=10 depth=2 lag=12 | 14 | 14.328 | 828.029 |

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
| sparse p=10 depth=2 lag=0 | 9 | 0.468 | — |
| dense p=10 depth=2 lag=0 | 13 | 0.626 | — |
| sparse p=25 depth=2 lag=0 | 24 | 1.811 | — |
| dense p=25 depth=2 lag=0 | 62 | 5.556 | — |
| sparse p=50 depth=2 lag=0 | 49 | 6.906 | — |
| dense p=50 depth=2 lag=0 | 192 | 40.864 | — |
| sparse p=100 depth=2 lag=0 | 99 | 131.630 | — |
| dense p=100 depth=2 lag=0 | 541 | 3878.829 | — |
| dense p=25 depth=0 lag=0 | 219 | 1.430 | — |
| dense p=25 depth=1 lag=0 | 101 | 3.029 | — |
| dense p=25 depth=3 lag=0 | 57 | 6.173 | — |
| dense p=25 depth=4 lag=0 | 56 | 7.180 | — |
| latent1 p=10 depth=2 lag=0 | 12 | 0.718 | — |
| latent3 p=10 depth=2 lag=0 | 11 | 0.766 | — |
| latent6 p=10 depth=2 lag=0 | 16 | 1.192 | — |
| temporal p=10 depth=2 lag=1 | 9 | 1.300 | — |
| temporal p=10 depth=2 lag=3 | 9 | 3.380 | — |
| temporal p=10 depth=2 lag=6 | 12 | 6.668 | — |
| temporal p=10 depth=2 lag=12 | 14 | 13.059 | — |

## Kalman filter and smoother against statsmodels

Twelve pairs per row. Both bind a scalar Gaussian AR(1) model before timing,
with transition 0.8, initial distribution N(0,1), process variance 0.25 and
measurement variance 0.5. Missing cases mask every fifth measurement starting
at the first. Each run checks all filtered means, all requested smoothed means,
final mean and variance, log likelihood and missing count. Numerical tolerances
are 1e-8 relative and 1e-9 absolute. Antecedent also returns its nowcast law
and evidence. Statsmodels returns its own state-space result. These are API
timings. Antecedent was faster in 0 of 4 complete-series cases and 4 of 4 masked-series cases.

| Case | Edges | Antecedent | External |
|---|---:|---:|---:|
| kalman n=1000 missing=False smooth=False | — | 0.969 | 0.542 |
| kalman n=1000 missing=False smooth=True | — | 1.499 | 1.164 |
| kalman n=1000 missing=True smooth=False | — | 0.953 | 1.764 |
| kalman n=1000 missing=True smooth=True | — | 1.473 | 2.397 |
| kalman n=10000 missing=False smooth=False | — | 8.742 | 4.756 |
| kalman n=10000 missing=False smooth=True | — | 13.904 | 10.648 |
| kalman n=10000 missing=True smooth=False | — | 8.506 | 16.911 |
| kalman n=10000 missing=True smooth=True | — | 13.811 | 23.101 |

## Reproduction

Use the [comparative setup](README.md) with one thread for BLAS, OpenMP and
Rayon. From the repository root run both commands. Each emits one JSON object
per case. The combined raw file adds the path label prepared or fresh.

```sh
python benchmarks/comparative/scaling.py
python benchmarks/comparative/scaling.py --compare-graphs
```
