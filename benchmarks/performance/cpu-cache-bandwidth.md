# CPU cache and memory bandwidth

The comparison starts at `1d70898e03b1afe6cf7b3ce4643c9494a271e01c`. Both versions
use the same benchmark source, Rust toolchain, build profile, features, input data,
seeds, and thread limits. Compile before timing. Use the saved baseline and candidate
executables in alternating order and keep the original measurements.

## Exact-output checks

- `counterfactual_batch` accepts `ANTECEDENT_CF_EXACT_OUTPUT`. It writes metadata
  and every output value as a little-endian `f64::to_bits` word, including NaNs
  from the filtered world. The file covers full retention and outcome-only
  prediction with a mix of observational, filtered value-program, and unfiltered
  value-program worlds. Compare the files with `cmp`.
- `partial_correlation` emits `PARCORR_BITS` for the wide unconditioned case
  and the existing conditioned controls. Compare all these lines.

The two counterfactual outputs matched byte for byte across 96,000,186 bytes
(SHA-256 `955bb939bcf0e1b263b43ee90d7476dd8255a17df355e19fda3eac0e640bdf7e`).
The CI output matched for all five recorded cases (SHA-256
`079e95b5c695d38eb514417ef9e1b0bdf93c3ba81b6d3cc979f8ce78857aa7b5`).

## Recorded comparisons

Darwin arm64, rustc 1.97.1, Cargo benchmark profile with `development`
enabled. Runs alternated baseline 1, candidate 1, candidate 2, baseline 2.
Other builds were active on the host. The values in brackets are the
Criterion lower estimate, point estimate, and upper estimate for each run.

| Case | Baseline 1 | Candidate 1 | Baseline 2 | Candidate 2 |
| --- | ---: | ---: | ---: | ---: |
| Counterfactual, full retention, 2 worlds × 1M units (ms) | [8.7107, 8.7410, 8.7716] | [5.7374, 5.9947, 6.5774] | [8.8127, 8.8445, 8.8927] | [5.7471, 5.7593, 5.7724] |
| Unconditioned partial correlation, 127 rows × 256 columns, 16 queries (µs) | [43.809, 43.877, 43.952] | [8.9762, 8.9915, 9.0078] | [43.395, 43.463, 43.546] | [9.1093, 9.6333, 10.290] |

The counterfactual runs use 15 samples. The CI runs use 30.
All use a 0.6-second warm-up and a 2-second measurement target. The CI result here
covers deferring the batch cache allocation. Reuse across PCMCI batches
requires a separate workflow comparison.
