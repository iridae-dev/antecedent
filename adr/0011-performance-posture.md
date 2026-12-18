# ADR 0011: Performance and execution resources

## Posture

Correctness and performance are co-equal from the start. There is no late project-wide
optimization phase. Hot paths require, from the first implementation:

- prepared and batch APIs;
- reusable workspaces;
- memory plans;
- scalar reference implementations;
- optimized differential tests;
- benchmark gates and baselines.

A feature that touches a designated hot path is incomplete without representative
benchmarks and allocation assertions. An optimization never silently changes statistical
semantics.

## User-path latency

User-path latency is the latency of `Study::run` at library defaults, and that includes
refutation. A `user_path` bench that sets `RefuteSuite::None` measures the estimator, not
what a user waits for. Every route a user can reach with a default refutation suite has a
`user_path_refutation` bench with the Full and the Cheap suite, at the row count of the
route's measurement test. The benches are recorded in the `user_path_refutation` baseline
(`scripts/record_user_path_refutation.py`) and compared by `scripts/bench_regression.py`.
A new route lands with its entry there.

## Execution resources

`ExecutionContext` owns every execution resource. Parallelism, caching and budgets are
explicit and bounded through it.

### Threads

- `ExecutionContext` is the only thread-budget owner. Core algorithms do not create a
  global pool, an implicit global RNG or a process-wide parallelism setting.
- Parallel maps run on `std::thread::scope` through `map_indexed`. Nested work takes
  `serial_inner`, so an outer map that already fills the budget does not start another
  pool. Results return in index order. A failure returns the lowest-index error and skips
  later work.
- The default user thread count is `available_parallelism` clamped to
  `DEFAULT_USER_THREAD_CAP`. An explicit thread count may exceed the cap. `threads = 1` is
  a serial pin.
- An Antecedent-owned Rayon pool is not part of the design.

### Retention

Retention is an execution fact. It rides the execution identity (ADR 0022) and adds no
identity domain.

- Semantic caches obey `CachePolicy` and `CacheBudget` on `ExecutionContext`. A cache hit
  preserves the scientific identity of the retained product and grants no new support.
- Score tables, folds, posterior draws and credible-draw vectors stay on the layer that
  produced them. They are not identification products.
- Published endpoints are the values already computed. Dropping an in-process draw vector
  does not rewrite them.
- An optimization that retains fewer indexes or copies preserves replicate rules, seeds,
  cancellation and stopping.

## Build cost

Build time is a measured cost, like user-path latency. What a contributor waits for after
an edit matters more than a full distribution build, and neither changes without numbers.

- `benchmarks/performance/build_bench.py` measures the release builds, the focused, full
  and native engineering lanes and their edits, with the noise of each number known. The
  baseline lives in `benchmarks/performance/build/`. A build change compares itself with it
  under the threshold rule there, and a difference inside the noise is no gain.
- Every local lane builds one recipe: the same profile, per-package opt-levels, features and
  incremental setting, so switching lanes reuses artifacts. A focused selection resolves the
  units the full lane resolves.
- The orchestration crates compile unoptimized and incrementally in local lanes. The
  numerical crates keep their optimization and whole-crate codegen everywhere. Verification
  and CI build their own pinned recipes.
- Generated standing data lives as late in the crate graph as its readers allow. Data a lower
  crate reads to publish or decode a result stays there; data only the release gate reads
  lives at the facade. Generators rewrite an output only when its content changes.
- Test binaries are one per suite where no record cites a binary by name, so the lane links
  as few as it can without moving evidence.
- A change that does not beat the noise is recorded and the simpler build kept.
