# Performance investigations

[Performance overview](README.md)

The [current baseline report](README.md) records the verified 3.2.0 tip.
The [earlier December 14 machine run](reference-run-2026-12-14.json) remains available
with its original source revision and build settings.

| Study | Recorded evidence |
| --- | --- |
| [Compiler efficiency](compiler-efficiency.md) | Expression lowering, compiler allocation counts, and end-to-end route timings with raw samples. |
| [CPU cache and memory bandwidth](cpu-cache-bandwidth.md) | Matched timing and allocation measurements for table preparation, discovery, inference, and counterfactual execution. |
| [3.2.0 numerical robustness](3.2.0-numerical-robustness.md) | Extreme-range assurance, paired scientific replay, and scope of the final 3.2.0 numerical changes. |
| [MCMC performance](mcmc-performance.md) | Paired timings, raw samples, and exact replay checks. |
| [Sampler compilation](sampler-compilation.md) | Prepared panel and cyclic Bayesian fits, with serialized replay. |
| [Grouped causal forest](grouped-causal-forest.md) | Bias, experimental coverage, runtime, and bit equality. |
| [Bit-identical optimizations](bit-identical-optimizations.md) | Before/after runs and affected hot-path controls. |
| [3.2.0 review](3.2.0-review.md) and [follow-up](3.2.0-follow-up.md) | Combined release reruns, grouped forest accuracy, shared bootstrap and QR, and tiered NOTEARS. |
| [Shared primitives](3.2.0-shared-primitives.md), [numerical overflow](3.2.0-numerical-overflow.md), and [wider numerical range](3.2.0-wider-numerical-range.md) | Correctness investigations with independent replays and paired timings. |

The [baseline registry](../../benches/baselines/baselines.toml) records the
accepted hot-path controls. Investigation reports identify the builds used in
their comparisons.
