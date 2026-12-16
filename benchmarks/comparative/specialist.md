# Specialist benchmark protocol

[Comparative results](report.md#bayesian-sampling) · [Timings](specialist.json) · [Sampler diagnostics](sampling.json)

Specialist comparisons were measured at `e869f16d33` on macOS arm64 with optimized development builds. The separate HMC and NUTS results remain from `b4f627743a`.
The headline and specialist runs used the staged extension and workers built before the concurrent Rust edits listed in report.json. Those edits are excluded from these timings.

These are separate from the 14 headline workloads. The results describe one
fixture per configuration. An agreement check applies to the quantities
listed below. It does not imply identical diagnostics, scientific support or
interchangeable artifacts. The primary Python compiler, diagnostics and
result construction remain enabled.

## Bayesian logistic regression

Two independent standard normal coefficients a and b give logits a+b and a−b
for 7 and 4 successes out of 10 trials respectively. Both samplers use float64,
identity mass, initial step 0.2 and target acceptance 0.8. The fixed-length
HMC trajectory takes five steps. NUTS has maximum depth eight. Implementations
differ in adaptation, step jitter, trajectory construction and random streams.
Antecedent supplies an analytic gradient and NumPyro uses JAX differentiation.
This is one low-dimensional model, not a general sampler ranking.

Each of four seeds starting at 9766501 runs four sequential chains with 500
warmup and 1,000 retained steps each. The order alternates. A separate first
call with seed 9766500 includes JAX compilation and is recorded separately.
The timed NumPyro path reuses compiled code, reinitializes adaptation and
synchronizes the returned chains. Rust timing includes initialization and ends
before writing draws. NumPyro generates initial positions before timing.
Process launch, binary transfer and ArviZ summaries are outside the clock.
The denominator includes warmup. No sampling-only rate is inferred.

The orthogonal logits have independent N(0,2) priors. One-dimensional
quadrature gives independent posterior means and standard deviations for
checking the two coefficient marginals. Each must agree within 0.04 absolute.
Each run must have finite chain output, rank-normalized split R-hat below 1.01,
bulk and tail ESS of at least 400 per coefficient, and no reported retained
divergences or NUTS depth hits. NumPyro depth hits use the full 255-step
budget as a proxy. Antecedent fixed-length HMC does not expose divergence
counts, recorded as null. This check is incomplete for that method.
For each metric, divide the smaller coefficient ESS by elapsed seconds,
then report the median across seeds. The raw file retains both coefficients.

A preliminary NumPyro high-level MCMC loop repeatedly incurred compilation
overhead and one HMC run fell below the tail ESS gate. The published protocol
uses a single compiled sequential chain loop with explicit key splitting.
All four seeds were rerun for both methods. Those preliminary and published
chains are different, so the HMC result warrants replication.

## Matched outputs and timing boundaries

One untimed check precedes 12 timed calls per implementation. The Python
pairs alternate order. The two Rust reference probes use internal clocks,
excluding process launch and buffers. Weighted fits run before the corresponding
SciPy call. Shapley runs in two blocks. Speed factors use ratios of medians.
Validation runs outside timing on every call. Unless specified, the relative
and absolute tolerances are 1e-7 and 1e-9.

| Workload | Comparison and admission check |
|---|---|
| Dynamics | Prepared ODE execution and SciPy RK45 integrate independent exponential decay on [0,1] at 21 output times. Rates span 1 to 1, 100 or 1,000. Initial step 0.001, relative tolerance 1e-8 and absolute tolerance 1e-10. Both trajectories must agree with the exact solution to 2e-7 relative and 2e-9 absolute. The rate sweep tests time-scale separation with explicit solvers only. |
| Weighted refits | Both use the same preweighted matrix and response, with weights 0.1 to 2. Compare Rust full-rank least squares or minimum norm for a duplicated column against SciPy GELSY and a NumPy pseudoinverse. Every coefficient must agree. Reference rank thresholds use machine epsilon times the larger dimension. GELSY's default classified a duplicated column differently in the pilot. Weighting and rank-case selection are outside timing. |
| Sharp RD | Check the conventional local-linear jump and HC0 SE against rdrobust with uniform kernel, zero cutoff and fixed bandwidth 1.5. Antecedent also performs 199 bootstrap refits. rdrobust computes bias-corrected quantities. These additional outputs are outside the agreement check. |
| Fixed effects | Balanced two-period panel DiD against PyFixest with subject and period effects. Check the treatment × post coefficient and subject-clustered SE with G/(G−1) correction only. |
| Matching | One continuous covariate, nearest opposite-arm donor with replacement. SciPy cKDTree, arm-specific linear bias correction and donor reuse weights reproduce the ATE and homoskedastic analytic SE. |
| Synthetic control | Compare the 10-period post gap, pre-period RMSE, donor weights and every leave-one-donor-out placebo gap to SciPy SLSQP using the same 30 pre-periods and simplex constraints. Absolute tolerance 1e-5. |
| Sequential doubly robust regime | Both sides fit a terminal linear regression on opposite folds of 1,000 subjects, then predict under continued treatment using the observed history. Randomized treatment probability 0.8 and complete follow-up. Check the value against a forward expansion of the score in NumPy. Both include nuisance fitting. This numerical reference omits compiler, declaration and evidence work. It is not a comparison with ltmle or gfoRmula. |
| Identification | Latent projection of a common cause of treatment and outcome, with a fully mediated directed path. Antecedent must use general ID and y0 must return an estimand. The common output is front-door identifiability. No symbolic formula equality or path-specific identification claim. |
| Attribution | For coalition S use the square of the sum of its one-based player indices. Rust exact Shapley and SHAP Exact with zero background and all-ones input must each return weight times sum of weights for every player. Rust evaluates coalitions directly, SHAP constructs masked inputs. |
| Decision | Two actions with uncertain cost and harm weights on [0,1], with or without the constraint four times cost weight ≤ harm weight. Check choice, cost-weight bounds and treatment value range using four SciPy HiGHS optimizations. This does not measure learned policy optimization. |

The sequential score, matching, synthetic control and decision references are
independent numerical implementations. Interpret them separately from matched
library workflows. No matched path-specific query or learned policy optimizer
was established, so neither has a timing row.

## Reproduction

Follow the [main setup](README.md) through staging the native
extension. Keep its PYTHONPATH. From the repository root run the following
with Python 3.11 in the separate environment. Build the examples separately
to preserve the measured feature sets.

```sh
uv venv --python 3.11 "$D/specialists"
SP="$D/specialists/bin/python"
uv pip install --python "$SP" -r benchmarks/comparative/specialist-requirements.txt
cargo build --locked --release -p antecedent-prob --example specialist --features development
cargo build --locked --release -p antecedent-attribution --example comparative_shapley --features development
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=True
"$SP" benchmarks/comparative/sampling.py target/release/examples/specialist > "$D/sampling.json"
"$SP" benchmarks/comparative/specialist.py target/release/examples > "$D/specialist.json"
```

To refresh the published report, replace the two corresponding JSON files in
`benchmarks/comparative` after validating the runs. Render the checked-in
inputs together with the following command.

```sh
"$SP" benchmarks/comparative/report.py benchmarks/comparative/report.json > benchmarks/comparative/report.md
```

## Panel and longitudinal column transfer

[Six paired runs](column-transfer.json) isolate the Python extension change
in aa444faa11 against e2ae244b08. Both optimized development extensions use
the same e2ae244b08 Rust engine, excluding concurrent adjustment work.
These measurements supplement the main run. They do not measure the whole
aa444faa11 checkout.

Each process ran the unchanged panel and regime fixtures above, including
their respective PyFixest and SciPy/NumPy checks. The process order was
baseline, candidate, candidate, baseline, baseline, candidate. Each cell
is the median of three process medians in ms, with 12 paired calls per process.

| Workload | Before | Reference before | After | Reference after |
| --- | ---: | ---: | ---: | ---: |
| Panel, 1k subjects | 6.4778 | 7.7546 | 6.3528 | 7.6632 |
| Panel, 10k subjects | 47.1157 | 13.4035 | 45.8279 | 13.5334 |
| Sequential DR, 2 decisions | 6.9557 | 0.3254 | 6.9174 | 0.3294 |
| Sequential DR, 8 decisions | 12.5577 | 0.6120 | 12.3818 | 0.6341 |
| Sequential DR, 16 decisions | 20.4165 | 1.0990 | 19.7341 | 1.1196 |

The largest cases improved by about 3%. The smaller differences may reflect
run-to-run variation. The 10k panel and all sequential DR cases still trail
their references.

## Native declaration reuse

Python development extension at `e0b84e8ef3`. Nine fresh processes each ran
`specialist.panel(1000/10000)` and `specialist.regime(2/8/16)` with 12 alternating
timed pairs per fixture after checking agreement. All 45 checks matched.
Times in ms show the median of process medians and their full range.
The ratio divides external by Antecedent time. [Raw pairs](declaration-reuse.json)

| Case | Reference | Antecedent | Reference time | Ratio | Antecedent wins by process |
|---|---|---:|---:|---:|---:|
| Two-period fixed effects · 1000 subjects | PyFixest | 6.131 (5.559–13.169) | 7.988 (6.997–15.852) | 1.303× | 9/9 |
| Two-period fixed effects · 10000 subjects | PyFixest | 43.433 (41.391–54.931) | 13.541 (13.252–27.057) | 0.312× | 0/9 |
| Cross-fitted sequential DR · 2 decisions | SciPy OLS + NumPy scores | 6.768 (6.319–12.365) | 0.342 (0.313–0.470) | 0.051× | 0/9 |
| Cross-fitted sequential DR · 8 decisions | SciPy OLS + NumPy scores | 11.672 (11.468–20.054) | 0.620 (0.599–0.726) | 0.053× | 0/9 |
| Cross-fitted sequential DR · 16 decisions | SciPy OLS + NumPy scores | 18.334 (17.712–30.253) | 1.117 (1.024–1.267) | 0.061× | 0/9 |

The ranges show substantial timing variation. These comparisons measure current workflows. Use the [controlled native runs](../performance/workflow_hotspots.md#compiled-declaration-reuse) to isolate the change.
