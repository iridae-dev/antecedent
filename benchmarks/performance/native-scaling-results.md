# Native kernel and algorithm scaling

**3.2.0 tip · December 14, 2026 · Apple M1 Max.** The sweep records **1,907 distinct configurations**, **13,349 timing batches** and **1,907 allocator observations** across thirteen operations. Input axes come from recurring work in the tutorials: scanning resident columns, fitting linear models, testing conditional relationships, and traversing graphs. [Raw CSV](native-scaling-ddc24cabb2.csv) · [Reproduce](reproduce.md#tutorial-workflows-and-native-scaling) · [Tutorial results](tutorial-results.md)

| Operation | Configurations | Input axes |
| --- | ---: | --- |
| Gather | 243 | Logical source size, stride, output density, ordered/shuffled/hot indices; scalar versus optimized on contiguous inputs. |
| Covariance | 120 | Pair count, strided input, no mask, all-valid bitmap, periodic gaps, and blocked gaps. |
| Standardize and reset | 11 | Vector length with copies into a reused output buffer inside each call. |
| Weighted sum | 33 | Vector length, constant or varying weight, and a largely zero weight vector. |
| Pairwise L1 | 14 | Distance-matrix width and resulting quadratic output size. |
| Contingency and reset | 210 | Row count, rectangular and square table sizes, diffuse or concentrated cell occupancy. |
| Partial correlation | 640 | Rows, conditioning width, batch size, native/portable implementation, fresh/reused workspace. |
| Gram product XᵀX | 56 | Tall and wide column-major designs via row count and width. |
| Least squares via QR | 112 | Rows, design width, fresh/reused least-squares workspace. |
| DAG reachability | 432 | Graph size, forward out-degree bound, connected and disconnected targets, fresh/reused workspace. |
| Survival and competing-risk risk sets | 24 | Endpoint, subjects per arm, delayed entry, and supplied censoring probabilities. |
| Survival pointwise subject bootstrap | 6 | Arm size and endpoint, with 299 stratified subject replicates. |
| Survival simultaneous subject-bootstrap band | 6 | Arm size and endpoint, with 399 stratified subject replicates. |

The number of configurations measures the resolution of these sweeps. It counts sizes, layouts, and implementation choices for the operations above. Coverage of complete scientific workflows is tracked separately in the main report.

## Where the curves change

The rows below compare focused slices of the full sweep. Each latency is the median per call over seven timing batches. The range goes from the smallest to the largest batch mean. The allocation columns are recorded from a separate call with counting enabled. Counters track heap traffic, incremental live bytes, and calls through the Rust allocator. A reused workspace may already own memory at entry. Buffer construction and verification are outside timing. Resetting preallocated outputs is included where the operation label says so.

| Operation and input | Median µs (min–max) | Allocation calls | Allocated bytes | Peak additional live bytes |
| --- | ---: | ---: | ---: | ---: |
| **Gather** · 32 KiB source, shuffled 1/8 density | 0.179 (0.179–0.188) | 0 | 0 | 0 |
| **Gather** · 64 MiB source, shuffled 1/8 density | 4,873.125 (4,575.417–24,707.833) | 0 | 0 | 0 |
| **Gather** · 64 MiB source, hot subset at 1/8 density | 361.667 (360.500–399.834) | 0 | 0 | 0 |
| **Covariance** · 65,536 pairs, contiguous, no mask | 182.708 (182.542–202.750) | 0 | 0 | 0 |
| **Covariance** · 65,536 pairs, contiguous, every eighth missing | 142.167 (142.083–142.292) | 0 | 0 | 0 |
| **Standardize and reset** · 65,536 values | 201.500 (199.917–206.417) | 0 | 0 | 0 |
| **Weighted sum** · 65,536 values, varying weights | 64.764 (64.708–64.806) | 0 | 0 | 0 |
| **Pairwise L1** · 256 inputs | 8.289 (8.220–9.012) | 0 | 0 | 0 |
| **Pairwise L1** · 1,024 inputs | 90.229 (90.104–90.542) | 0 | 0 | 0 |
| **Contingency and reset** · 65,536 rows, 64 × 64 balanced table | 58.719 (58.667–62.791) | 0 | 0 | 0 |
| **Contingency and reset** · 65,536 rows, 64 × 64, one predominant cell | 256.125 (251.750–273.125) | 0 | 0 | 0 |
| **Partial correlation** · 4,096 rows, 64 queries, 3 conditioners, portable fresh workspace | 1,870.375 (1,852.792–1,975.583) | 17 | 1,091,680 | 600,160 |
| **Partial correlation** · Same batch, reused workspace | 1,924.292 (1,851.708–2,004.041) | 10 | 1,025,872 | 534,352 |
| **Gram product XᵀX** · 4,096 × 16 design | 67.222 (67.153–67.333) | 2 | 65,552 | 65,552 |
| **Gram product XᵀX** · 4,096 × 32 design | 246.791 (242.500–270.542) | 2 | 262,160 | 262,160 |
| **Least squares via QR** · 4,096 × 32 design, fresh workspace | 1,195.000 (1,181.042–1,248.167) | 31 | 1,355,076 | 1,124,656 |
| **Least squares via QR** · Same design, reused workspace | 1,223.959 (1,186.375–1,247.833) | 29 | 1,322,052 | 1,124,656 |
| **DAG reachability** · 4,096 nodes, fanout 4, disconnected target, fresh workspace | 23.746 (23.708–26.725) | 12 | 33,264 | 16,896 |
| **DAG reachability** · Same miss, reused workspace | 24.217 (22.896–25.000) | 0 | 0 | 0 |
| **Survival and competing-risk risk sets** · 1,024 total subjects, ordinary RMST | 11.038 (10.998–11.157) | 60 | 47,752 | 9,792 |
| **Survival and competing-risk risk sets** · 1,024 total subjects, delayed entry and known censoring | 27.370 (27.329–27.486) | 61 | 41,888 | 11,328 |
| **Survival and competing-risk risk sets** · 1,024 total subjects, ordinary cumulative incidence | 12.729 (12.627–13.225) | 69 | 56,016 | 9,792 |
| **Survival pointwise subject bootstrap** · 1,024 subjects, RMST pointwise interval | 4,939.250 (4,857.166–5,327.958) | 18,099 | 14,881,400 | 40,440 |
| **Survival simultaneous subject-bootstrap band** · 1,024 subjects, cumulative incidence band | 8,154.916 (8,036.125–8,248.167) | 27,802 | 23,175,312 | 39,000 |

At a 64 MiB logical source and 1,048,576 gathered values, shuffled access takes **4.87 ms**, versus **0.36 ms** when rereading a 256-value subset. A useful gather benchmark specifies the index pattern along with input bytes.

Reusing the partial-correlation workspace on 4,096 rows and 64 three-conditioner queries changes allocated bytes from **1,091,680** to **1,025,872**. The QR caller on a 4,096 × 32 design sees **1,355,076** and **1,322,052** bytes. Both comparisons use fixed scientific inputs and an explicit workspace policy.

## Measurement contract

These are standalone repeat-call measurements on resident inputs. Each configuration runs a checked fixture, warms and calibrates the operation, and records the iteration count and raw nanoseconds for each of its seven batches. Repetitions within each batch amortize timer overhead. The minimum target for a calibrated batch is approximate, and longer calls use one iteration. Very small differences need dedicated reruns. This suite is a scaling scan with seeded input and fixture checks, separate from the confidence intervals in the Criterion baseline.

The native build uses Rust 1.97.1, release optimization, development features, and LTO disabled. Heap traffic from the Rust allocator excludes fixture allocation and storage already held in the input or workspace. Configuration rows test deterministically generated numeric answers or structural reachability properties. The observable implementation axis represents differing dispatch or algorithm behavior, such as a scalar gather control or native versus portable partial correlation.

The main report links to measured compiler, data I/O, refutation, Bayesian samplers, posterior operations, transport, event processes, and decision routes. Those capabilities have different fixtures and measurement boundaries. [Main performance results](README.md)
