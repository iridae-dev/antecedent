# Prepared Bayesian sampler benchmark

Compared the prototype with `abad5f4e7f` plus the same benchmark harness on
macOS 26.5.2 arm64 with Rust 1.97.1. Both builds used release optimization, 16
codegen units, and LTO disabled. Timing covers the public fit call, including
preparation, warmup, sampling, and diagnostics. It excludes compilation, fixture
generation, and serialization. The synthetic fixtures cover small block sizes
on one host.

Each fixture ran six times per pass in baseline, candidate, candidate, baseline
order. The last baseline pass was repeated after the 600-row fixture ranged
from 3.32 to 5.66 seconds, versus 2.53 to 2.71 seconds in the first baseline
pass. The repeated pass supplies the cyclic timings. It still showed substantial
drift in the panel fixtures, so the two panel cases ran as a separate
baseline, candidate, candidate, baseline comparison. Every pass is included
in the byte comparison. The first run of each fixture and pass was discarded
for timing. The table reports the median of ten runs per build. Every run used the same seeded
serial, strict, scalar execution context. The panel fixtures each had six groups
and twelve periods. Cyclic fixtures used four chains with 200 warmup steps and
256 retained draws per chain. Panel fixtures used two chains with 40 warmup steps
and 64 retained draws per chain, with deliberately loose diagnostic thresholds
for the timing probes.

| Fixture | Baseline | Candidate | Wall-time reduction |
| --- | ---: | ---: | ---: |
| Cyclic legacy, 96 rows | 152.37 ms | 140.59 ms | +7.7% |
| Cyclic expression, 96 rows | 416.21 ms | 335.28 ms | +19.4% |
| Cyclic expression, 600 rows | 2596.38 ms | 2066.54 ms | +20.4% |
| Panel, independent groups | 60.08 ms | 55.55 ms | +7.5% |
| Panel, spatial groups | 306.17 ms | 304.33 ms | +0.6% |

All serialized results were byte-identical across the builds, including
runs excluded from the timing summary. Cyclic output is the complete
`CyclicPosterior`. Panel output contains the point estimate, the ordered draw
slots, diagnostics, source identity, and inference policy.

| Fixture | R-hat | Bulk ESS | Tail ESS | Diagnostics passed | SHA-256 |
| --- | ---: | ---: | ---: | :---: | --- |
| Cyclic legacy, 96 rows | 1.0382 | 145.8 | 224.4 | No | `ce6c173218974be40fe2df3e0e43985f6cedbbabfea2409db9c032d89e35482a` |
| Cyclic expression, 96 rows | 1.0135 | 235.1 | 191.6 | No | `d3f9cfff058c1834fed9911a47056f78788383d02667d8fda1177d9265a792d0` |
| Cyclic expression, 600 rows | 1.0030 | 290.4 | 226.3 | Yes | `e0ee16786cbbfa146067e2d55c54a5673139313550594362b52c4574ede19125` |
| Panel, independent groups | 1.0891 | 89.8 | 49.1 | Yes | `7f4dfe89f5d0932e2e14e19011ca010ef31ac7c007d99cf8ae72a823fd604315` |
| Panel, spatial groups | 1.0864 | 26.4 | 20.4 | Yes | `5924530bbc0c4cbe55dfab4d6dc22dd37fed437450c0918f1b383ab00269b282` |

The first implementation reused expression tapes and removed duplicate panel
decoding. It reduced median runtime for the expression fits by 12–13%, but the
legacy cyclic fixture took 1.9% longer. The final implementation also avoids
allocating a column lookup table for every row and block by searching the
existing sorted block members. The spatial-panel timing difference was within
run-to-run variation.

The two 96-row cyclic runs missed the production R-hat cutoff. Their timings
measure the cost of the same fixed run. The 600-row case passed the cutoff and
reached the same effective sample sizes on both builds.

The complete library unit suites passed with 521 model tests and 1,594
estimator tests. The estimator suite had 55 ignored tests. The benchmark
probes ran separately, and the planned Jacobian has a direct bit comparison
against the ordinary likelihood for compositional mechanisms.

The December 13 follow-up reran all five fixtures against the performance branch and its base revision. It reproduced every posterior fingerprint in the table. The timing samples and their build conditions are described in the [bit-identical performance comparisons](bit-identical-optimizations.md).

## Reproduce

Apply the two benchmark-only diffs in `cyclic_likelihood.rs` and
`joint_panel/family_tests.rs` to a baseline checkout at `abad5f4e7f`. Build
each checkout with the same flags and save each binary before timing. Use a
fresh output directory for each pass.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo test --release --offline -p antecedent-estimate --lib --no-run

export ANTECEDENT_SAMPLER_BENCH_OUTPUT="$(mktemp -d)"
path/to/saved/antecedent_estimate sampler_compilation_ --ignored --nocapture --test-threads=1
```

Use the filter `sampler_compilation_panel_benchmark` for the panel-only passes.
Compare corresponding JSON files with `cmp`. Each probe prints its fixture
name, repetition number, and elapsed nanoseconds on its `SAMPLER` line.

## Native specialist branch replay

The same five fixtures ran on the native specialist worktree and its base
at `87c25f6f00`. Builds used release optimization, 16 codegen units, and no
LTO on macOS arm64 with Rust 1.97.1. The passes ran in reference, candidate,
candidate, reference order and excluded the first of six repetitions per
fixture and pass from timing. Each build contributes ten timings per
fixture. Medians and observed min–max are in milliseconds.

| Fixture | Base | Native specialist worktree |
| --- | ---: | ---: |
| cyclic-legacy | 257.35 (175.38–332.28) | 161.97 (149.38–373.09) |
| cyclic-expression-small | 593.87 (489.66–698.29) | 372.67 (335.15–390.69) |
| cyclic-expression-large | 3622.16 (2617.50–4689.13) | 2461.22 (2137.11–3673.58) |
| panel-independent | 63.26 (61.51–113.06) | 60.64 (57.01–94.61) |
| panel-spatial | 447.88 (327.82–606.94) | 401.97 (305.93–587.08) |

Every complete serialized result matched across builds and repetitions.
All five SHA-256 digests also match the historical results above. The comparison
covered 120 serialized results.

The forest code is outside these sampler paths. The branch’s plain joint-panel
NUTS retry can report divergences and depth saturation during a fit with a
progress sink, and report per-chain energy and acceptance summaries through
the native diagnostics sidecar. A forced-retry regression separately checks
serialized draws and diagnostics with the sidecar enabled.

Timing drift was substantial. For example, the median of the larger cyclic
expression fixture rose from 2.16 s to 3.52 s across the two candidate passes.
The timing table records the observed runs without attributing differences to
sampler improvements.

The Gaussian HMC and MCMC summary controls ran in the same four-pass order.
The table reports the median of two Criterion estimates per build. All
differences are small relative to the measured dispersion in these controls.

| Control | Base | Native specialist worktree |
| --- | ---: | ---: |
| Gaussian HMC, 30 rows, one coefficient | 67.97 µs | 68.85 µs |
| MCMC summary, four chains of 256 draws, two parameters | 407.06 µs | 417.26 µs |
