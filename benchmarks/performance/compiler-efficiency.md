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

The before and after executables were built with the same harness lockfile.
They ran back-to-back while independent builds were active on the machine,
so treat elapsed differences as diagnostic. The lowering counts are exact.

| Factors | Before construction (µs) | After construction (µs) | Before evaluator compile (µs) | After evaluator compile (µs) | After lowering calls (construction / evaluator compile) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 379 | 97 | 100 | 50 | 0 / 1 |
| 2,048 | 4,173 | 391 | 442 | 198 | 0 / 1 |
| 8,192 | 136,128 | 1,674 | 2,256 | 755 | 0 / 1 |

The largest base cell varied substantially from the earlier run. Record a quiet
pair before using these figures as a speedup estimate. Raw samples are in
[paired before](compiler-expression-paired-before.txt) and
[after](compiler-expression-after.txt).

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

Link the same source against both revisions. Build the matching `user_path`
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
