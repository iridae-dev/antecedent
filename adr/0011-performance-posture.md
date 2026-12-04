# ADR 0011: Performance posture

- Status: Accepted
- Date: 2026-07-21

## Decision

Correctness and performance are co-equal from the start. There is no late
project-wide optimization phase. Hot paths require, from initial
implementation:

- prepared / batch APIs;
- reusable workspaces;
- memory plans;
- scalar reference implementations;
- optimized differential tests;
- benchmark gates and baselines.

## Consequences

- Feature PRs are incomplete without representative benchmarks and allocation
 assertions for designated hot paths.
- Optimizations must not silently change statistical semantics.
- Parallelism is explicit and bounded via `ExecutionContext`.
- User-path latency is the latency of `Study::run` at library defaults, and that includes
  refutation. A `user_path` bench that sets `RefuteSuite::None` measures the estimator, not what
  a user waits for. Every route a user can reach with a default refutation suite has a
  `user_path_refutation` bench with the Full and the Cheap suite, at the row count of the
  route's measurement test, recorded in the `user_path_refutation` baseline
  (`scripts/record_user_path_refutation.py`) and compared by `scripts/bench_regression.py`.
  A new route lands with its entry there.
