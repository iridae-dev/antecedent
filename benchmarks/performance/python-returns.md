# Rust to Python return costs

The baseline is the development binding from aab5408289. Both extensions
used the same cached development dependencies on Apple Silicon with CPython
3.11 and NumPy 2.4.6. Only the binding was recompiled with rustc at opt-level
0, debug assertions and 128 codegen units. The benchmark checks the loaded
extension's development flavor.

## What crossed the boundary

* Selecting a posterior quantity used to construct all the names in Python.
  Each scalar read then constructed another entire list. Selection now
  searches in Rust and scalar reads return only the chosen value. Explicit
  dictionary export uses the native list snapshots directly.
* Live and resumed score columns now copy once into independent NumPy
  buffers. Contrast calculation reads both retained arms in place and
  transfers the new vector. Resumed row IDs stay uint64.
* Doubly robust (DR) IDs and scores, Bayesian effect draws and retained
  bootstrap estimates build their public tuples directly. These APIs still
  require Python scalar objects. The intermediate vectors and lists are gone.
* Exceedance indicators move into NumPy arrays before the grid is stacked.
  The outcome and threshold inputs are the same in both runs.
* Transport decisions separate draw columns from JSON metadata. Already
  owned columns transfer to NumPy and borrowed columns get a snapshot. The
  scientific result still freezes its public arrays. The native JSON
  representation remains available for compatibility.
* Nowcast and reconciliation copy from the retained law directly into NumPy
  after the detached computation finishes. Reconciled arrays remain read-only.

Some private native methods now return arrays or tuples where they used to
return lists. The public Python types are unchanged. Arrays backed by a
transferred Rust vector, such as live contrast scores, are writable but
cannot be resized in place. They do not alias retained scores.

## Timings

Median microseconds per call across three processes per version, with seven
samples per process. The order was baseline first, candidate first, then
baseline first. Repeated reads reuse the same fitted object. Timing excludes
fixture creation, model fitting and hashing. Nowcast calls include the work
of generating, reconciling or recovering draws. Small differences on this
shared machine are inconclusive.

| Return path | Before (µs) | After (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Select posterior quantity | 87.385 | 14.967 | 5.84× |
| Name | 65.958 | 0.510 | 129.33× |
| Mean | 63.237 | 0.479 | 132.02× |
| Standard deviation | 63.667 | 0.484 | 131.54× |
| Lower quantile | 64.317 | 0.488 | 131.80× |
| Upper quantile | 62.856 | 0.487 | 129.07× |
| Posterior dictionary | 350.446 | 336.063 | 1.04× |
| Contrast scores | 49.254 | 8.900 | 5.53× |
| Live cell scores | 337.292 | 3.642 | 92.61× |
| Resumed cell scores | 343.412 | 3.675 | 93.45× |
| Resumed row IDs | 90.492 | 9.142 | 9.90× |
| DR row IDs | 49.200 | 39.404 | 1.25× |
| DR contrast scores | 56.146 | 50.963 | 1.10× |
| Bayesian draws | 112.537 | 89.504 | 1.26× |
| Bootstrap estimates | 931.713 | 744.358 | 1.25× |
| Exceedance grid | 3077.958 | 625.458 | 4.92× |
| Trial effect | 1158.056 | 173.347 | 6.68× |
| Trial predictive | 1465.181 | 237.000 | 6.18× |
| Joint effect | 675.736 | 182.361 | 3.71× |
| Joint predictive | 1167.014 | 229.167 | 5.09× |
| Nowcast draws | 487.875 | 411.250 | 1.19× |
| Reconcile | 1363.125 | 1243.584 | 1.10× |
| Reconcile law | 1264.875 | 1222.542 | 1.03× |
| Reconciled replay | 1125.292 | 995.083 | 1.13× |

The selected coordinate is last among 1,024 quantities. Score fixtures have
600 rows for contrasts, 1,200 rows and four arms for cells, and 840 rows for
DR. The remaining fixtures use 2,048 Bayesian draws, 16,384 bootstrap
estimates, four thresholds on 8,192 outcomes, 2,048 trial or 1,024 joint
transport draws and 512 three-coordinate nowcast draws.

## Peak traced allocations

Median peak bytes over seven individual calls after warmup. Python's
tracemalloc sees Python allocations and registered NumPy allocations.
Rust-owned buffers are outside this measurement, so these numbers describe
pressure on the Python allocator, not total process memory.

| Return path | Before (bytes) | After (bytes) |
| --- | ---: | ---: |
| Select posterior quantity | 70650 | 916 |
| Name | 62378 | 54 |
| Mean | 30368 | 0 |
| Standard deviation | 30368 | 0 |
| Lower quantile | 30368 | 0 |
| Upper quantile | 30368 | 0 |
| Posterior dictionary | 199562 | 192354 |
| Contrast scores | 21696 | 144 |
| Live cell scores | 190376 | 39088 |
| Resumed cell scores | 190376 | 39088 |
| Resumed row IDs | 45700 | 144 |
| DR row IDs | 29804 | 23084 |
| DR contrast scores | 31240 | 24520 |
| Bayesian draws | 79560 | 63176 |
| Bootstrap estimates | 653000 | 521928 |
| Exceedance grid | 1308968 | 263392 |
| Trial effect | 118505 | 48511 |
| Trial predictive | 212210 | 82246 |
| Joint effect | 63302 | 24743 |
| Joint predictive | 115581 | 33991 |
| Nowcast draws | 59352 | 13184 |
| Reconcile | 64244 | 17396 |
| Reconcile law | 64244 | 17396 |
| Reconciled replay | 59136 | 12384 |

Zero traced bytes for a scalar can reflect CPython reusing an existing
float allocation.

## Reproduction and checks

Run the following from the repository root with each development package
directory in BINDINGS. The benchmark prints the loaded extension path and
one SHA-256 digest per case. Compare the last field for each matching label.

```sh
PYTHONPATH="$BINDINGS:python/tests" python/.venv/bin/python benchmarks/performance/python_returns.py
PYTHONPATH="$BINDINGS:python/tests" python/.venv/bin/python benchmarks/performance/python_returns.py --memory
```

All 24 digests matched across the six timing and two memory processes.
The comparisons cover the selected index, scalar values, the mean list
from dictionary export, score arrays, tuples, indicators and draw bytes.
The six new regression tests check scalar parity, signed zeros, subnormals,
snapshot independence, read-only results and agreement with JSON draws.
No statistical kernels or numerical tolerances changed.

The baseline suite had 209 passes and one failure. The candidate had 215
passes and the same failure. The Bayesian graph-posterior case in
`test_econml_handoff.py` raises `CausalCompileError` during study preparation
because a graph-posterior weight is outside the exact mass model. This
happens before the handoff code runs. The validation check was left intact.
