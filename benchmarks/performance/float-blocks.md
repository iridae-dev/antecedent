# Float block conversion in artifact and identity paths

Compared with `2e163bd93f` on macOS arm64, rustc 1.97.1, with the
`development` feature enabled. Fourteen retained changes reduced median
conversion time. The predictive assessment writer already used a collecting
iterator. Switching it to the shared slice encoder was slower here, so the
original implementation remains.

| Conversion | Output bytes | Before ns | After ns | Time saved | SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| Model bundle draws | 1,048,576 | 108,000.5 | 24,833.0 | 77.0% | 1ebd82be6de57ad2 |
| Predictive assessment (reverted) | 1,048,576 | 25,416.5 | 27,125.0 | -6.7% | 1ebd82be6de57ad2 |
| External claim values | 1,048,576 | 106,000.0 | 25,874.5 | 75.6% | 1ebd82be6de57ad2 |
| Selective discovery digest input | 1,048,576 | 108,083.0 | 27,020.5 | 75.0% | 1ebd82be6de57ad2 |
| Joint response coordinates | 1,048,576 | 149,645.5 | 25,770.5 | 82.8% | 1ebd82be6de57ad2 |
| Inverse query values (read) | 1,048,576 | 198,896.0 | 26,729.5 | 86.6% | 1ebd82be6de57ad2 |
| Columns (read) | 1,048,576 | 55,437.5 | 28,104.0 | 49.3% | 1ebd82be6de57ad2 |
| Latent class data | 1,048,576 | 120,562.0 | 25,625.0 | 78.7% | 1ebd82be6de57ad2 |
| Nonlinear mediation data | 1,048,576 | 115,000.0 | 27,271.0 | 76.3% | 1ebd82be6de57ad2 |
| Effect constancy | 528,384 | 82,375.0 | 13,687.5 | 83.4% | 523fed90897394e6 |
| Mechanism discrepancy | 66,576 | 12,813.0 | 1,395.5 | 89.1% | 59ba0b5b256a4a5f |
| Sensitivity surface | 917,504 | 110,479.0 | 24,208.5 | 78.1% | 32c1721dd25cc73a |
| Temporal counterfactual | 1,048,544 | 103,083.5 | 30,291.5 | 70.6% | f4eee86620c1faf2 |
| Weighted rows (write) | 1,048,596 | 214,000.0 | 73,458.0 | 65.7% | a826aca75b7a8cb4 |
| Weighted rows (read) | 1,048,576 | 75,875.0 | 34,145.5 | 55.0% | 1ebd82be6de57ad2 |

## Measurement scope

Two standalone Rust probes used the conversion functions or loop bodies
from each revision, compiled with Rust 2024, opt-level 3, debug assertions
and `--cfg 'feature="development"'`. Minimal fixtures held the numeric fields
each loop consumes. Timings cover only those conversions, including output
allocation and drop where applicable. They exclude validation of the outer
artifact, hashing, compression, disk I/O and estimator work. In particular,
the discovery measurement stops before hashing, and the inverse query
measurement starts after the byte range check. Weighted reads reuse allocated
design, response and weight slices.

Each executable ran 20 times, alternating which ran first. Each run measured
31 calls through `std::hint::black_box` with `Instant` after a warm-up.
The table reports the median of those run medians. A byte comparison of
all warm-up outputs after every pair matched exactly. The last column
identifies the common bytes. Decoded values were compared as little-endian
words, preserving signs of zero and NaN payloads. The weighted reader also
reconstructed the original design, response and weight words exactly.

## Fixtures

Generate 131,072 u64 words from seed 42. For each word update x by XOR
with x shifted left 13, then right 7, then left 17, retaining 64 bits
after each step. Interpret each resulting word with `f64::from_bits`.
Replace the first eight with negative zero, positive zero, the smallest
positive subnormal, the largest finite positive value, positive and negative
infinity, and bit patterns `7ff8000000000034` and `fff0000000000001`.
These exercise the binary representation directly. Scientific input
validation can reject nonfinite values.

- Bundle, predictive, external, discovery and inverse use the full block.
  Joint response splits it into two equal coordinates.
- Column reads decode eight columns of 16,384 rows directly into their
  destination vectors. This removes a 1 MiB temporary float matrix.
  Latent class uses two leading columns and six covariates, mediation
  three leading columns and five covariates.
- Effect constancy uses 256 effects, 256 standard errors and a 256 by 256
  covariance matrix. Mechanism discrepancy uses two populations, each
  with a 64 by 64 matrix, 64 cross-products and one response square.
- Sensitivity uses seven columns of 16,384 values for the grid, two
  quantities' bounds and sampling bounds. Temporal counterfactual uses
  consecutive complete seven-word records, five factual and two outcome.
- Weighted rows interleave six design cells, response and weight per row
  for 16,384 rows. The write comparison includes the 20-byte file header.

All conversions retain little-endian order and perform no floating-point
arithmetic. The column tests also exercise uneven blocks, zero dimensions,
overflow and short input.

A separate development probe checked 975 shapes, crossing every width
from 1 through 65 with row counts 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32,
33, 127, 128 and 129. Weighted record bodies matched scalar interleaving,
one-byte truncations were refused and both row and column round trips
reproduced the input bits.
