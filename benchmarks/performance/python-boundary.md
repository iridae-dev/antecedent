# Python and Rust boundary costs

Measured on Apple Silicon with CPython 3.11 and NumPy 2.4.6. Both copies of
the PyO3 extension reported development flavor. Only the extension was
recompiled with rustc (debug assertions, opt-level 0, 128 codegen units),
using the same cached target/debug dependencies and development features
for both sides. The baseline uses the Python sources from 3ab511703a.
These timings describe development builds on a shared machine.

## Isolated conversion

The probe returns each extracted vector to NumPy with the same ownership
transfer in both cases. Medians in microseconds over nine samples of three
calls each. The Rust-only reference times 500 copies per sample inside Rust.

| Input | PyO3 sequence | New snapshot |
| --- | ---: | ---: |
| 65,536 contiguous doubles | 6914.61 | 10.75 |
| 65,536 reversed | 6756.43 | 1587.42 |
| 32,768 every other element | 3373.57 | 793.28 |
| 65,536 Python floats in a list | 4464.75 | 4472.47 |

A Rust slice copied into a Vec took 8.51 µs for 65,536 doubles. The remaining
2.24 µs includes dispatch, borrowing and returning an array to Python.
Lists keep the generic conversion. No numerical kernel or reduction changed.

## API measurements

Each cell is the median of three process medians, in microseconds per call.
Each process took nine samples after a warmup, with 200 calls per sample
for split properties and one elsewhere. Measurements include input handling
and construction. Output checks run outside the timer.

| Operation | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Posterior, contiguous | 9100.54 | 628.17 | 14.49× |
| Posterior, reversed | 9081.13 | 2192.33 | 4.14× |
| Posterior, step 2 | 4517.17 | 1086.08 | 4.16× |
| Posterior, broadcast | 9076.04 | 2202.04 | 4.12× |
| Posterior, list control | 5016.88 | 4997.58 | 1.00× |
| Graph cache, three columns | 37536.67 | 12121.46 | 3.10× |
| Rolling batch, 512 rows | 5827.13 | 5684.17 | 1.03× |
| Dose support, one point | 5551.42 | 470.33 | 11.80× |
| Analysis weights | 91.62 | 0.73 | 125.51× |
| Analysis row IDs | 96.23 | 8.65 | 11.12× |
| Discovery row IDs | 95.85 | 8.75 | 10.95× |
| Vector treatment | 6389.21 | 2906.21 | 2.20× |
| Categorical treatment | 13072.46 | 10741.92 | 1.22× |

Inputs have 65,536 values per column except the stepped posterior (32,768),
treatment models (8,192 rows), rolling window (32 rows retained) and
split properties (1,350 values). The list control and rolling results
are close enough to treat as unchanged.

All 13 SHA-256 comparisons matched across all six processes. They cover
serialized posterior and treatment artifacts, graph score and rolling
coefficient bytes, the dose table representation and split array bytes.
The isolated probe also compared exact bytes against PyO3 extraction for
random binary64 patterns, signed zeros, infinities, NaNs, subnormals,
strided, broadcast, empty and unaligned buffers, swapped byte order,
other dtypes, subclasses and sequences, including nested and optional inputs.
The focused Python suite passed 182 tests.

The private sample-split handle now supplies independent NumPy arrays
directly. The public properties still return writable int64 or float64
arrays. Input buffers are copied into owned Rust storage before computation.
Dose and categorical candidate wrappers retain early snapshots so subsequent
argument conversions can safely reuse their input storage.

## Reproduction

Run python_boundary.py from this directory with the desired development
package first on PYTHONPATH and the repository's python/tests second.
Compare the last field of each measurement between runs.

For the isolated probe, run from the repository root on macOS, with PYO3
and NUMPY set to the matching development rlib paths from target/debug/deps.

```sh
rustc --edition 2024 --cfg 'feature="development"' --crate-type cdylib \
  -Clink-arg=-undefined -Clink-arg=dynamic_lookup -Ldependency=target/debug/deps \
  --extern pyo3="$PYO3" --extern numpy="$NUMPY" \
  benchmarks/performance/python_buffers.rs -o /tmp/python_buffers.so
PYTHONPATH=/tmp python/.venv/bin/python benchmarks/performance/check_python_buffers.py
```
