# Compiler efficiency

Comparison base is `ae3d619cb0`. Use the same input, target, toolchain, profile,
feature set, and low-contention machine for each pair. The timings below exclude
Cargo and executable startup. Keep the samples and structural work counts as
well as the timing summaries.

## Expression construction and lowering

The probe builds products of distinct single-variable observational factors. It
runs one warmup, then records seven rounds. Fixture construction, the per-round
fixture clones, factor-count checking, and destruction of the returned program
and evaluator are outside the timed regions. No provider is bound or evaluated.
The probe records the lowering counts for each round.

| Factors | Base construction median (µs) | Base evaluator compile median (µs) | Base lowering calls (construction / evaluator compile) |
| ---: | ---: | ---: | ---: |
| 512 | 773 | 188 | 1 / 1 |
| 2,048 | 4,230 | 426 | 1 / 1 |
| 8,192 | 41,585 | 1,270 | 1 / 1 |

Run on macOS 26.5.2 with Rust 1.97.1 and the optimized build of an isolated
harness with local dependencies on the comparison checkout. The seven sorted
samples for each operation are in [the recorded output](compiler-expression-before.txt).
The smallest cell includes visible machine noise. Compare it with matched
reruns before interpreting small changes.

To reproduce, copy [the probe](compiler_expression_probe.rs) to
`src/main.rs` in a temporary Cargo project with the following manifest.
Substitute the comparison checkout and save the generated `Cargo.lock`.
Use the same lockfile when switching to the other checkout.

```toml
[package]
name = "antecedent-compiler-expression-probe"
version = "0.0.0"
edition = "2024"

[dependencies]
antecedent-core = { path = "/path/to/antecedent/crates/antecedent-core" }
antecedent-expr = { path = "/path/to/antecedent/crates/antecedent-expr" }
```

Build with `cargo build --offline --release` and run the executable directly.

### Paired expression rerun

The before and after executables ran back-to-back with the same harness
lockfile. The machine was also running an independent build. The separately
recorded before samples put the 8,192-factor construction median at 41.6 ms
and the paired before samples put it at 42.7 ms.

| Factors | Before construction (µs) | After construction (µs) | Before evaluator compile (µs) | After evaluator compile (µs) | After lowering calls (construction / evaluator compile) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 309 | 75 | 82 | 42 | 0 / 1 |
| 2,048 | 3,067 | 284 | 328 | 132 | 0 / 1 |
| 8,192 | 42,701 | 1,287 | 1,277 | 552 | 0 / 1 |

Raw samples are in [paired before](compiler-expression-paired-before.txt)
and [after](compiler-expression-after.txt).

## Structural compiler and artifact workloads

[The structural probe](compiler_route_probe.rs) runs one warmup and nine
observations per workload, with one execution thread. It times the operation
with its result still live. The global allocator reports allocation calls,
total requested payload bytes, and the maximum live bytes above the
fixture's baseline. These figures exclude allocator overhead and are not
process RSS. Fixture construction, public result checks, and destruction of
the result are outside the timed interval. The portable operations include
artifact handling and replay, while the other cases time compilation,
validation, table preparation, or digesting without fitting.

On the current checkout, build with Cargo and run the probe directly:

```sh
cargo build -p antecedent --profile bench --features development --example compiler_route_probe
target/release/examples/compiler_route_probe
```

For revisions that predate the Cargo target, link the probe against their
libraries using the same Rust toolchain and ThinLTO. Build the matching `user_path`
bench with `--message-format=json` and take `antecedent_rlib` and
`io_rlib` from the `.rlib` files in its `compiler-artifact` messages
for `antecedent` and `antecedent_io`. Both files must come from the same
invocation. Link with the same Rust toolchain and ThinLTO as the bench.

```sh
rustc --edition 2024 -C opt-level=3 -C lto=thin -C codegen-units=1 \
  -L "dependency=$(dirname "$antecedent_rlib")" \
  --extern "antecedent=$antecedent_rlib" --extern "antecedent_io=$io_rlib" \
  benchmarks/performance/compiler_route_probe.rs -o /tmp/compiler-route-probe
/tmp/compiler-route-probe
```

The paired runs used the same fixture source and release settings. Raw samples
are in [before](compiler-routes-before.txt) and [after](compiler-routes-after.txt).

| Workload | Median time before → after (ms) | Allocated before → after (MiB) | Peak extra live before → after (MiB) |
| --- | ---: | ---: | ---: |
| `resident_linear_100000x32` | 4.805 → 3.948 | 54.073 → 26.888 | 50.701 → 26.813 |
| `aipw_batch_deferred_16` | 7.662 → 5.617 | 9.057 → 6.764 | 0.816 → 0.868 |
| `cpdag_posterior_1_samples_one_structure` | 0.034 → 0.031 | 0.048 → 0.048 | 0.016 → 0.016 |
| `cpdag_posterior_64_samples_one_structure` | 1.131 → 0.040 | 2.318 → 0.050 | 0.554 → 0.016 |
| `static_pag_256_nodes` | 93.078 → 93.322 | 54.728 → 54.673 | 0.109 → 0.109 |
| `dag_wire_reverse_chain_4096_nodes` | 47.007 → 0.469 | 0.782 → 1.071 | 0.466 → 0.755 |
| `longitudinal_history_20000x8` | 10.205 → 7.397 | 18.480 → 0.008 | 14.481 → 0.008 |
| `portable_study_save_512x8` | 1.605 → 1.620 | 1.963 → 1.746 | 0.393 → 0.361 |
| `portable_study_open_512x8` | 1.287 → 1.339 | 2.127 → 1.866 | 0.350 → 0.318 |
| `mixed_latent_free_response_128_nodes` | 0.107 → 0.073 | 0.151 → 0.120 | 0.052 → 0.052 |

The temporal history digest and portable study identity matched byte for byte.
The DAG and AIPW cases used more peak temporary memory. Portable save and
open each allocated less memory, with slightly higher median elapsed times
in this pair. Static PAG compilation was essentially flat.

## Study compilation

The existing `user_path` compile-only cases time an already-built study.
Use the development feature on both sides. The base release build can compile
the benchmark binary, but its fixture setup refuses route coordinates that
lack current verification records in the checkout.

```sh
cargo bench --offline --locked -p antecedent --features development --bench user_path --no-run
USER_PATH_N=256 USER_PATH_THREADS=1 target/release/deps/user_path-<hash> \
  --bench 'route_family/.*/compile$|compiler_overhead/compiled_compile' \
  --sample-size 20 --warm-up-time 0.3 --measurement-time 1 --noplot
```

The baseline and candidate were recorded in separate runs while other builds
were active. The point estimates below describe those runs. Use the structural
probe and its exact allocation counts for memory comparisons. All seven
scientific result and structure fingerprints emitted by the benchmark matched.

| Criterion case | Before estimate (µs) | After estimate (µs) |
| --- | ---: | ---: |
| `route_family/static_adjustment/compile` | 68.694 | 44.267 |
| `route_family/temporal/compile` | 48.081 | 27.911 |
| `route_family/mediation/compile` | 60.390 | 32.562 |
| `route_family/gcm_attribution/compile` | 28.912 | 16.029 |
| `route_family/graph_posterior/compile` | 60.413 | 27.423 |
| `route_family/graphless/compile` | 14.847 | 7.876 |
| `route_family/construction/compile` | 39.307 | 16.238 |
| `compiler_overhead/compiled_compile/n_256` | 112.950 | 52.351 |

Full Criterion output, including confidence intervals, is in
[before](compiler-user-path-before.txt) and [after](compiler-user-path-after.txt).
