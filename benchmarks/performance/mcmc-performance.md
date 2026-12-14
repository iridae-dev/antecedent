# MCMC performance and replay on 3.2.0

The timing comparisons use the bootstrap baseline at `a95e7e0d61` before the subsequent shared QR changes. The remaining sampler fixtures use the same reference tree with the committed benchmark instrumentation and the earlier logistic HMC and rank-cache changes. The benchmarks ran on the same macOS arm64 host with Rust 1.97.1 and the same build settings on each side.

| Workload | Before | After | Evidence |
| --- | ---: | ---: | --- |
| Logistic HMC, terminal likelihood over 3,000 rows | 125.89 µs | 55.08 µs | Same ordered likelihood bits in all 12 pairs |
| Logistic HMC, complete 16,000-draw fit | 19.79 s | 18.26 s | Same draw, MAP and diagnostics fingerprint in every pass. Whole-fit timing ranges overlapped substantially |
| Continuous diagnostics, four chains × 256 draws × two parameters | 0.914 ms | 0.474 ms | Both candidate estimates were below both reference estimates. All 50 continuous and binary diagnostic records matched |
| Cyclic posterior, 96-row legacy likelihood | 148.75 ms | 98.84 ms | The complete posterior JSON matched in every pass |
| Cyclic posterior, 96-row expression | 343.97 ms | 252.83 ms | The complete posterior JSON matched in every pass |
| Cyclic posterior, 600-row expression | 2.145 s | 1.554 s | All 72 cyclic posterior JSON files matched their corresponding seeded reference |
| Plain NUTS, eight coefficients | 695.5 ms | 645.5 ms | Pass medians overlapped. Draws, acceptances and diagnostics matched |
| Tempered NUTS, eight coefficients | 523.6 ms | 522.0 ms | Draws and acceptances matched. The pathological plain sampler replayed its divergences and live alerts |
| Wide graph suite, sum of three Structure MCMC fit times | 11.44 s | 11.44 s | All six Structure and Order fits matched their scientific fingerprints and passed their convergence checks |
| Wide graph suite, sum of three Order MCMC fit times | 38.36 s | 34.29 s | Whole-fit timings include diagnostics |
| Wide graph suite, peak process RSS for the three concurrent fixtures | 1,154 MiB | 82.8 MiB | Across both Structure and Order MCMC |
| Exact order counting, 40 cache misses with two eight-node components | 2.088 ms | 0.0252 ms | All 24 digests matched, including empty and connected graphs |
| Observed-data Gibbs, nine-row right-censored fixture | 39.49 ms | 32.58 ms | Full responses and posteriors matched. Left-censored and selected cases also improved |
| Observed-data Gibbs, 256-row right-censored fixture | 260.86 ms | 263.73 ms | Similar pass timings with exact replay |
| PAG MCMC, five variables | 390.01 ms | 294.95 ms | All posterior fingerprints matched |
| Interventional MCMC, 4,096 draws with a binary pilot | 129.52 ms | 39.79 ms | Draws, acceptance, bandwidth and the subsequent RNG word matched |
| Interventional MCMC, 4,096 draws with a continuous pilot | 122.34 ms | 114.14 ms | Same output and RNG replay as the reference |

Terminal logistic HMC uses the final predictor and evaluates only the relevant softplus for a finite predictor and validated binary outcome. The general formula supplies the same exceptional-value behavior. Continuous diagnostics share a bounded table of integral normal rank scores across raw and folded draws. Half-integer ties use the original calculation and binary indicators follow their existing specialized path.

Cyclic likelihood fitting reuses sparse numeric elimination buffers across rows. The column order, pivot selection, fill checks, cancellation, and affine determinant reuse follow the existing factorization. NUTS builds on the compact leaf representation and sidecar from the earlier work. It merges momentum in place and moves one initial phase into the trajectory. The exact replay includes the deliberately divergent trajectory with ordered alerts. NUTS wall-clock variation was substantial, especially for the tempered runs.

Graph diagnostics read indicators from the retained masks with one floating-point column of scratch. On an order-count cache miss, the sampler counts each weakly connected component and multiplies by the exact number of ways their orders interleave. A separate unit test compares every five-node forward DAG with the full subset DP.

Observed-data Gibbs reuses the non-outcome column means and the ordered list of child terms for each latent conditional. PAG MCMC shares its bitset reachability across checks, reuses separation-search path buffers, and carries the current state's signature with the existing work charges. The do-sampler evaluates each distinct center once for a small-support KDE pilot and adds the kernel terms in the original pilot order. It retains the Metropolis draws and acceptance reporting.

## Timing and reproduction

Runs used reference, candidate, candidate, reference order. The logistic whole-fit row pools ten fit times per implementation. The terminal sweep alternates the order of its two kernels in one process, with 400 sweeps per timed block. The continuous diagnostic row shows the median of two Criterion point estimates per implementation. Other rows show the median of the two per-pass medians, omitting repetition zero from the timed test fixtures. Fingerprint comparisons include every output, including repetition zero. The wide graph rows sum the three fits for each sampler, with three fixtures running concurrently, and measure process peak RSS via Darwin's `wait4`.

Build the same checked-in fixtures against the reference and candidate trees and retain each binary before timing. Use the same release profile for both sides.

```sh
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo bench --offline -p antecedent-prob --no-run --bench hmc_logistic --bench mcmc_stats
cargo test --release --offline --no-run -p antecedent-prob --lib
cargo test --release --offline --no-run \
  -p antecedent-discovery -p antecedent-model -p antecedent-estimate \
  --lib --test wide_structure_posterior_acceptance --test suite_engineering_02
```

- Run the two benchmark executables with their defaults. For `mcmc_stats` the recorded passes used `--bench --warm-up-time 0.5 --measurement-time 1 --sample-size 20 --noplot`.
- Run the ignored fixtures `binary_logit_terminal_benchmark`, `nuts_tree_benchmark`, `order_count_benchmark`, `pag_sampler_benchmark`, `interventional_mcmc_benchmark`, and `observed_gibbs_benchmark` with `--ignored --nocapture --test-threads=1`.
- Set `ANTECEDENT_SAMPLER_BENCH_OUTPUT` to a fresh directory per pass for the ignored `sampler_compilation_cyclic_benchmark`. Compare the complete JSON files between passes.
- Set `ANTECEDENT_BENCH_WIDE_POSTERIOR=1` for the wide suite and run it with `--nocapture --test-threads=3`. Compare the sorted `GRAPH_POSTERIOR_BITS` lines.

The repository assurance status report was byte-identical to the shared-solver base report. Both reported flagged verification records under the Nix audit and unreachable stored evidence. The engineering replay records below are separate from release assurance.

See [timing samples](mcmc-performance-samples.csv) and [replay fingerprints](mcmc-performance-fingerprints.txt).
