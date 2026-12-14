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

The two counterfactual outputs matched byte for byte across 96,000,186 bytes
(SHA-256 `955bb939bcf0e1b263b43ee90d7476dd8255a17df355e19fda3eac0e640bdf7e`).

## Recorded comparisons

Darwin arm64, rustc 1.97.1, Cargo benchmark profile with `development`
enabled. Runs alternated baseline 1, candidate 1, candidate 2, baseline 2.
Other builds were active on the host. The values in brackets are the
Criterion lower estimate, point estimate, and upper estimate for each run.

| Case | Baseline 1 | Candidate 1 | Baseline 2 | Candidate 2 |
| --- | ---: | ---: | ---: | ---: |
| Counterfactual, full retention, 2 worlds × 1M units (ms) | [8.7107, 8.7410, 8.7716] | [5.7374, 5.9947, 6.5774] | [8.8127, 8.8445, 8.8927] | [5.7471, 5.7593, 5.7724] |

The runs use 15 samples, a 0.6-second warm-up, and a 2-second measurement target.
