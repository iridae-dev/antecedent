# Python column and matrix transfers

The baseline is the development binding from 340abc7b3d. Both versions ran
on Apple Silicon with CPython 3.11 and NumPy 2.4.6. Only the extension was
recompiled, with rustc at opt-level 0, debug assertions, 128 codegen units
and the same cached development dependencies. The benchmark checks the
loaded extension's development flavor.

## Where the time went

* Validation used Python float comprehensions for each input column. Plain
  float64 arrays now take an early bulk snapshot. This preserves the values
  even if a later input reuses the same scratch buffer. Other sequences retain
  Python float coercion.
* Target checks used one Python list and one Rust vector per draw, followed
  by flattening. A two-dimensional float64 array now travels in row order
  with its shape, preserving the original width check and empty-input rules.
* Policy ranking and switchback estimation can borrow contiguous inputs for
  synchronous reads. Uplift now passes the existing bin list straight back
  to Rust, skipping a conversion to NumPy and scalar extraction from it.
* Calls that release the GIL still own their data. Contiguous inputs now
  use bulk copies for experiments, policy evaluation, transport, interference,
  external learners, distributions, graphical causal models, group-time
  effects and empirical strata. Other layouts keep logical iteration order.
  No statistical arithmetic or reduction order changed.

## Isolated API timings

Median microseconds per call across three processes per version. Each process
used seven timed calls after one output check. The order was baseline first,
then candidate first, then baseline first. The machine was shared. Changes
near 1× are inconclusive. These are development timings.

| Call | Before (µs) | After (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Policy argmax | 1598.83 | 722.83 | 2.21× |
| Policy argmax, Fortran layout | 2799.50 | 2826.08 | 0.99× |
| Score bins | 842.50 | 769.75 | 1.09× |
| Top-k actions | 892.63 | 808.96 | 1.10× |
| CUPED | 1126.50 | 923.46 | 1.22× |
| Stratified experiment | 5207.96 | 5149.71 | 1.01× |
| Binary policy | 1486.17 | 1374.46 | 1.08× |
| Multi-action policy | 2431.58 | 2081.13 | 1.17× |
| Uplift by score | 4301.54 | 2996.92 | 1.44× |
| MSM sensitivity | 10127.00 | 6585.33 | 1.54× |
| MSM sensitivity, direct | 9049.21 | 5644.58 | 1.60× |
| E-value posterior | 796.87 | 681.71 | 1.17× |
| Omitted-variable bias posterior | 4527.25 | 4322.75 | 1.05× |
| Mediation posterior | 55802.50 | 55154.08 | 1.01× |
| Prior sensitivity | 26304.04 | 4892.67 | 5.38× |
| Posterior predictive | 27069.75 | 12774.83 | 2.12× |
| Prior sensitivity, direct | 24750.38 | 3498.25 | 7.08× |
| Posterior predictive, direct | 25930.79 | 11747.04 | 2.21× |
| ANCOVA | 3250.42 | 2959.12 | 1.10× |
| Switchback | 2708.54 | 2684.00 | 1.01× |

Inputs have 8,192 rows, with 12 scores per row for argmax, four actions for
multi-action policy, and two coordinates for target checks. E-value, omitted
variable bias and mediation use 1,024 draws each. The prior check includes
both Fortran-contiguous and reversed alternatives. The supplied checks use
compiled programs unless marked direct.

Run `benchmarks/performance/python_columns.py` with each development package
first on PYTHONPATH. The first line identifies the extension. Compare the
last field of each measurement across runs. All 20 SHA-256 digests matched
across six processes, including floating-point bytes, target program
identities and returned diagnostics. Runtime measurement metadata is excluded.

The focused suite passed 344 tests. The new cases cover logical indexing,
ties, width errors, byte order, read-only views and scratch-buffer reuse.
The isolated `check_python_buffers.py` comparison against PyO3 also passed
for arbitrary binary64 patterns, signed zeros, subnormals, non-finite values,
unaligned views and fallback sequences. See [the boundary probe](python-boundary.md)
for its development build command.
