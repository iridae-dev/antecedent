# Native artifact serialization

Baseline `9dfe60d41f` with the benchmark tests added, macOS arm64, rustc
1.97.1. Both runs enabled the **development** feature. For isolation, two
temporary binaries called just the two benchmark functions from main,
using the same cached development dependencies, Rust 2024, opt-level 2,
16 codegen units and debug assertions. The updated development test binary
also produced the same hashes.

Run the included benchmarks or the focused tests from the repository root.

```sh
cargo test --offline -p antecedent-io-core --features development --lib serialization_benchmark -- --ignored --nocapture --test-threads=1
cargo test --offline -p antecedent-io-core --features development --lib -- artifact_codec:: compiled_study:: container:: reader:: distribution_artifact:: posterior:: prior_bank::
```

All 94 focused tests passed. Both ignored benchmark tests passed separately.
These measurements include development stamps. They make no claim about
release assurance or compatibility across build modes.

The table uses the median of 20 runs of each executable, alternating
which executable ran first. Each run takes the median of 21 calls after
a warm-up. Input generation, hashing for comparison and round-trip checks
are outside the timer. Dropping each result is included. Times measure
in-memory operations, including the usual validation in each path. The
results combine changes and do not measure disk or filesystem cache effects.

| Operation | Output bytes | Before ns | After ns | Time saved |
|---|---:|---:|---:|---:|
| save-f64 | 1,048,576 | 106,187.5 | 27,271.0 | 74.3% |
| load-f64 | 1,048,576 | 129,313.0 | 27,000.0 | 79.1% |
| save-u32 | 524,288 | 13,625.0 | 13,520.5 | 0.8% |
| save-u64 | 1,048,576 | 56,250.0 | 26,708.0 | 52.5% |
| study-raw | 1,049,575 | 2,468,875.5 | 2,450,854.0 | 0.7% |
| study-zstd | 1,051 | 1,164,833.5 | 921,583.5 | 20.9% |
| save-tiny | 589 | 3,083.0 | 2,666.0 | 13.5% |
| load-tiny | 128 | 5,333.0 | 4,687.5 | 12.1% |
| save-raw | 1,049,041 | 1,747,875.0 | 1,011,270.5 | 42.1% |
| load-raw | 1,048,576 | 732,354.5 | 705,813.0 | 3.6% |
| save-zstd | 517 | 476,292.0 | 215,833.0 | 54.7% |
| load-zstd | 1,048,576 | 229,833.5 | 149,645.5 | 34.9% |
| save-wide | 62,586 | 223,541.5 | 162,354.0 | 27.4% |
| load-wide | 32,768 | 378,333.5 | 327,353.5 | 13.5% |
| kind-wide | 5 | 289,312.5 | 275,479.0 | 4.8% |
| save-mixed | 264,335 | 631,875.0 | 354,604.0 | 43.9% |
| load-mixed | 524,288 | 358,375.0 | 329,604.5 | 8.0% |
| posterior | 1,045 | 2,568,688.0 | 1,893,083.5 | 26.3% |

The sub-1% differences for u32 encoding and uncompressed study writes
are too small to distinguish from timing noise.

## Inputs and changes

- Numeric tests use 131,072 deterministic xorshift words. The f64 test
  reinterprets all bits, including nonfinite patterns. The u32 test uses
  the low halves. Encoders collect fixed-width little-endian arrays and
  flatten in place. The f64 decoder maps complete eight-byte chunks,
  preserving the prior handling of an incomplete last word. Posterior and
  distribution writers use the same f64 encoder.
- Tiny uses 128 bytes, raw uses 1 MiB of xorshift data, zstd uses 1 MiB
  of repeated bytes, wide uses 128 sections of 256 bytes, and mixed
  alternates eight 64 KiB raw and repeated sections. The shared writer
  borrows raw input, retains the compression result and hashes each wire
  section once. It checks the final size before reserving body space.
- Ordered reads validate section framing without building a name map,
  duplicating names or allocating a cache. Checksums run on borrowed input.
  Raw sections copy directly into result buffers. Compressed sections
  decompress straight into returned vectors. Kind inspection skips index
  storage while retaining framing checks.
- Study writes use the raw or repeated 1 MiB invariant, a claim and no
  bodies. Packing directly into shared storage removes a temporary vector
  and lets the writer reuse compressed bytes. Section lists reserve the
  known count. Posterior writes include summary validation and 131,072
  constant draws.

## Comparison

Every run produced the same output lengths and BLAKE3 hashes below.
Save hashes cover the complete encoded bytes. Load hashes cover concatenated
logical payloads in order, or little-endian float words. The harness also
compares individual decoded sections with the originals. Kind lookup hashes
the returned label.

```text
save-f64 adda685a5de6ca5192a96ed55dfa0cb117910ffeea2ba1ba62834bbea52a9306
load-f64 adda685a5de6ca5192a96ed55dfa0cb117910ffeea2ba1ba62834bbea52a9306
save-u32 307827875115110d71fad74089e9f0363ad67a4cdd6989a0df77b84143abc4e4
save-u64 adda685a5de6ca5192a96ed55dfa0cb117910ffeea2ba1ba62834bbea52a9306
study-raw 4b0bdf472593a665530096fbb89884675cf247d7fde518587e6143842a3720d2
study-zstd ed7effb7e7dc6354cc716f747b60eba9f08ea6e00795414b58d6506426f03241
save-tiny 3f2d6354ced7bdebe0d66dd62a20651692fccc772b041b31866a38fb545c8c0a
load-tiny 8b00353cdc777538b19691f8930fbeaf2ed727a44b199e2db7ca918340cd6f87
save-raw 2e0e9a26c4355fe1251ab2f266b551fac81bc2b3513c970cfa98a75d4bbf4575
load-raw adda685a5de6ca5192a96ed55dfa0cb117910ffeea2ba1ba62834bbea52a9306
save-zstd 99ad5b6cf32feb949fa08bec38f46a054ec70707403b0869eaee0ceb867bdeab
load-zstd aa23dc6f3a47e5b2f7c89c1c8006a19978a393454f1e9ecaec39f43fe402f476
save-wide d2aaf03f8857d7e76c223431f69515ff10e334211f7c5a81da8224d9874ea9db
load-wide 95f993e4e095604687bf832453dc8196efde735f671acf67f04d6504d96e819c
kind-wide 374bf98b3b8f7f41a9e291154fc582a65bb3e14180cb9a07fef08e55f3006c50
save-mixed 37034dd68d20439b5b3c6692f54cca6e3de2d5f37faff34e02e428ab07c1d288
load-mixed d8fb137adadcfcb7b7812e0450260134fa472d33f5b12b2f834b8a7d094a328b
posterior c20c9c50864267e59c03423b01eced23971fd80d625a1c733b540bc739b3171c
```
