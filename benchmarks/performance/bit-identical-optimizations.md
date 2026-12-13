# Bit-identical performance comparisons

Measured December 13, 2026 against baseline `7c15147497`. Measurements use an Apple M1 Max (ARM64, Metal) and Rust 1.97.1. The release probes alternate original and candidate order inside one process unless the benchmark needs two executables. They retain every elapsed sample and compare numeric outcomes outside the timed interval. Public elapsed time and allocation diagnostics describe execution and can change. Seeds, scientific results, estimator decisions and replay identities are checked at the level reported below.

| Route and fixture | Original | Candidate | Outcome comparison |
|---|---:|---:|---|
| NOTEARS optimizer, 384 rows × 4 variables | 37.67 ms | 18.74 ms | Every soft weight and threshold decision |
| NOTEARS optimizer, 384 rows × 16 variables | 404.81 ms | 359.01 ms | Every soft weight and threshold decision |
| NOTEARS optimizer, 384 rows × 64 variables, ordered constraints | 476.62 ms | 424.26 ms | Every soft weight and threshold decision |
| Partial correlation, 10,003 rows, one query, three conditioners | 327 µs | 249 µs | All query results and their presence |
| Partial correlation, 10,003 rows, 64 queries, three conditioners | 10.59 ms | 4.02 ms | All query results and their presence |
| Partial correlation, 10,003 rows, 64 queries, six conditioners | 11.99 ms | 4.83 ms | All query results and their presence |
| Binary edge diagnostics, 4 chains × 512 draws × 16 parameters | 5.26 ms | 1.75 ms | All five diagnostics for every parameter |
| Binary edge diagnostics, 4 chains × 4,096 draws × 32 parameters | 121.18 ms | 55.13 ms | All five diagnostics for every parameter |
| Continuous AR(1) diagnostics, 4 chains × 256 draws × 2 parameters | 0.261 ms | 0.245 ms | All five diagnostics for every parameter |
| Burn host prediction, 1,333 rows × 8 inputs, hidden width 16, binary | 196.4 µs | 51.7 µs | Every held-out prediction |
| Burn host prediction, 20,000 rows × 32 inputs, hidden width 128, regression | 37.68 ms | 25.90 ms | Every held-out prediction |
| Burn WGPU fit, 2,000 rows × 8 inputs, hidden width 16, regression | 185.68 ms | 86.42 ms | Layer parameters, standardization values and all epoch losses |
| Burn WGPU fit, 8,000 rows × 32 inputs, hidden width 64, binary | 214.58 ms | 133.29 ms | Layer parameters, standardization values and all epoch losses |
| OLS information inverse, 10,000 rows × 32 columns | 7.28 ms | 4.85 ms | Every inverse entry |
| Joint IV and Anderson–Rubin, 4,096 rows, eight features and eight controls | 9.08 ms | 3.52 ms | All coefficients, residuals, fit diagnostics and confidence-set results |
| Packed mask gather, 30,003 rows, five columns, 1% random missingness | 116.65 µs | 43.83 µs | Valid-row count and every copied value |
| Packed mask gather, 30,003 rows, five columns, 10% clustered missingness | 93.54 µs | 31.32 µs | Valid-row count and every copied value |
| Block permutation only, 1,003 rows, width 8, 200 replicates | 235 µs | 136 µs | Every permuted value and the final RNG position |
| Gaussian mean contrast, 64 variables and eight intervention arms | 462.9 µs | 4.44 µs | Effect bits |
| Gaussian conditioning, 128 variables and two observations | 1.30 ms | 0.61 ms | Means, covariance, evidence log density and coordinate order |
| Terminal rollout, 8 states and 128 transitions | 0.513 ms | 0.187 ms | Terminal moments, declaration and law identity |
| Terminal rollout, 16 states and 512 transitions | 8.90 ms | 2.76 ms | Terminal moments, declaration and law identity |

The terminal-only rollout avoids storing a moment history. The 32-state fixture removes 4,342,272 bytes from the history budget, with timing omitted because that run overlapped compiler activity. The NOTEARS and OLS changes keep each floating-point reduction in its original order. IV reuses the checked faer factorization across right-hand sides. The faer GEMM probes changed NOTEARS gradient and Burn prediction bits. The Burn host prediction change vectorizes over independent rows. The optional WGPU fusion and autotune features each changed fitted-model and loss digests in all three Metal fixtures and were excluded. An explicit CPU request in a WGPU-enabled build also avoids initializing the device pool. Eight fresh processes per build produced the same model and provenance digest. Their medians were 125.59 ms with eager initialization and 62.39 ms with deferred initialization, with wide overlap during background compilation.

The NOTEARS optimizer figures use paired runs on standardized chain data and exclude table setup and graph publication. The retained `CI_SEARCH_NOTEARS` benchmark includes discovery intake, graph construction, and the complete soft-weight vector. Baseline and candidate `NOTEARS_BITS` lines matched on four unconstrained and two tier-constrained fixtures. The `CI_BITS` benchmark also matched every statistic, p-value, degree of freedom and optional interval on four block-shuffle cases. Their first timing runs overlapped with build activity and are excluded from the table.

## Existing benchmarks and Bayesian workflows

The binary trace improvement applies when the graph posterior calculates rank-normalized R-hat and effective sample size. Continuous-valued diagnostics share the median and quantile sort. Sampling transitions, warmup, and draw budgets use the same code. The nonlinear logistic HMC control at 3,000 rows retained 16,000 draws on both builds. A bit digest of every draw, MAP coefficient and reported diagnostic matched. The five timed repeats per build had medians of 21.87 s and 23.56 s, with overlapping observed ranges during background builds. They do not establish an end-to-end HMC timing change. The historical 30-row Gaussian HMC and 500-row Gaussian Laplace controls were also repeated in baseline, candidate, candidate, baseline order. Their timing intervals overlapped on both pairs.

The existing MCMC benchmark was rerun on both builds with 20 Criterion samples per pass. The point estimate for the continuous 4-chain fixture moved from 845–949 µs across the baseline passes to 774–804 µs across the candidate passes, with overlapping intervals. The binary 16-parameter point estimates moved from 14.83–18.66 ms to 6.79–6.83 ms. The 32-parameter point estimates moved from 361–416 ms to 166–187 ms. All 48 binary parameter records matched in every pass. The paired in-process timings above provide an independent comparison with finer control over background load.

The existing wide structure-posterior acceptance suite ran on baseline, candidate, candidate and baseline builds. Both the structure and order samplers passed on the 10-variable ring, the 12-variable ring and the 12-variable collider fixture. All six per-fit digests matched, including graph atom order, weights, edge marginals and diagnostics. The sum of the six fit times was 102.8 s and 68.5 s on the baseline, and 71.4 s and 65.8 s on the candidate. The faster baseline pass fell inside the candidate range, so those timings do not establish an end-to-end sampling gain.

The previously published cyclic and panel fixtures also ran against both revisions. All 30 serialized products matched byte for byte, including ordered draw slots and diagnostics. They also reproduced all five fingerprints in the original [prepared Bayesian sampler benchmark](sampler-compilation.md). The panel cases were repeated in baseline, candidate, candidate and baseline order. Their pooled medians were 71.54 ms to 73.35 ms for independent groups and 576.90 ms to 576.16 ms for spatial groups. The observed ranges overlap on both cases.

The Rust and Python public workflow comparisons use the same `development` feature on both builds. Their reports retain `would_refuse` entries so support decisions remain visible when a development build executes a route whose assurance records are stale. The timing comparisons do not re-establish release assurance or the historical numeric gates. All six Rust user-path scientific fingerprints, effort records and assurance records matched across four 10,000-row, single-thread passes. The DAG ATE completed all 199 bootstrap replicates on the frequentist route and retained all 400 draws on the Laplace route. The historical Rust ATE timing ranges overlapped. All six user-path controls reported stale assurance entries in both builds. The graph-posterior mixture was also timed on its own. Its two baseline point estimates moved from 110 to 144 ms while the candidate passes measured 120 and 149 ms. Timing drift across the comparison limits the interpretation of the apparent slowdown in the first battery.

The existing CPU neural cross-fit example matched every held-out prediction, the effect, the standard error and the confidence interval across four passes. Its two baseline totals were 770 and 802 ms and the candidate totals were 659 and 1,303 ms during the wheel builds. The smaller host-prediction timings above isolate the improvement from training and host load. The example's realized confidence interval excludes its planted effect of 1.5 on both revisions.

The partial-correlation and block-shuffle benchmarks also completed all four passes with matching outcome records. Repeated conditioned partial correlation showed the same direction of improvement as the paired probes. The block-shuffle timing intervals overlapped, so the four complete shuffle workloads do not establish a timing shift.

## Follow-up on 3.2.0

The results above use baseline `7c15147497`. The performance changes were merged alongside the native specialist work at `4434e40695`. Paired Python development builds and a quiet-machine rerun of the graph-posterior mixture on the combined tree are pending. The graph benchmark now prints `USER_PATH_STRUCTURE_BITS` for the retained per-graph values and masses in addition to the earlier scalar digest.

## Reproduce

Use the same Cargo release settings and hardware for both paths. To compare two executables, apply the benchmark-only changes to a checkout of the baseline, build both versions and save the executables separately. Run them in baseline, candidate, candidate, baseline order. Compare all `*_BITS` lines byte for byte and use the same sample and warmup settings in each build.

| Benchmark target | Selection and comparison |
|---|---|
| `antecedent-discovery --bench ci_search` | `CI_SEARCH_NOTEARS=1`; compare `NOTEARS_BITS` |
| `antecedent-kernels --bench partial_correlation` | `parcorr_conditioned_n10k`; compare `PARCORR_BITS` |
| `antecedent-prob --bench mcmc_stats` | Existing continuous fixture and `mcmc_binary_edges`; compare `MCMC_BITS` |
| `antecedent-prob --bench hmc_logistic` | All five timed repeats; compare `HMC_BITS` |
| `antecedent-discovery --test wide_structure_posterior_acceptance` | `ANTECEDENT_BENCH_WIDE_POSTERIOR=1`; compare `GRAPH_POSTERIOR_BITS` |
| `antecedent-learn --features ml-neural --example neural_crossfit_benchmark` | Existing CPU cross-fit benchmark; compare `NEURAL_BITS` |
| `antecedent --features development --bench user_path` | `USER_PATH_N=10000 USER_PATH_THREADS=1`; compare `USER_PATH_BITS`, effort counts, and `USER_PATH_ASSURANCE` |
| `antecedent-stats --bench ci_framework` | `ci_block_shuffle`; compare `CI_BITS` |

For paired probes in one executable, use `cargo test --release -p <crate> <target options> <filter> -- --ignored --nocapture --test-threads=1`. The two arrays printed by each probe hold the original and candidate samples in nanoseconds. Benchmark builds above use `CARGO_PROFILE_BENCH_LTO=false CARGO_PROFILE_BENCH_CODEGEN_UNITS=8`. Cargo release probes use `CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. Both revisions keep the same package-level overrides from Cargo.toml.

| Crate | Target options | Filter |
|---|---|---|
| `antecedent-estimate` | `--lib` | `measure_paired_information_qr` |
| `antecedent-data` | `--lib` | `measure_packed_validity_copy` |
| `antecedent-learn-burn` | `--lib` | `measure_blocked_prediction` |
| `antecedent-learn-burn` | `--lib --features wgpu` | `measure_wgpu_uninstrumented_fit` |
| `antecedent-stats` | `--lib` | `measure_shared_iv_factors` |
| `antecedent-model` | `--test mechanism_composition` | `measure_gaussian_mean_contrast` |
| `antecedent-model` | `--test mechanism_composition` | `measure_retained_gaussian_conditioning` |
| `antecedent-model` | `--lib` | `measure_terminal_rollout_without_moment_history` |

The WGPU probe needs direct access to a hardware adapter. It checks fitted-model and loss digests each run. Running the same probe with `--features wgpu,burn/fusion` or `--features wgpu,burn/autotune` allows those digests to be compared with the pinned WGPU build. Route identity and the automatic device threshold follow the current scientific execution policy.
