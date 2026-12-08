# ADR 0016: Design ranking, planning and incremental state

## Crates

`antecedent-design` and `antecedent-state` have no mutual dependency. Shared registry ids,
`CacheBudget` and Monte Carlo reports live in `antecedent-core`. The facade and Python
bind the same Rust entry points.

## Design ranking

Design ranking scores experiment and measurement candidates by expected information gain,
identification probability, effect width and decision utility.

- Ranking is batched Monte Carlo with common-random-number draws and an adaptive stop on
  rank uncertainty.
- Constraint violations are explicit records. A violating candidate is never silently
  dropped.

## Incremental state

`CausalState` is the embeddable state with events, invalidation and incremental
sufficient statistics.

- `CausalState::apply` invalidates and versions only. Callers request `refresh_results`.
- Incremental OLS, streaming covariance, graph-score deltas and particle-filter steps match
  full recomputation on fixtures.

## Adaptive policy search

The search reports each chance constraint on held-out draws. `violation_rate_upper` is a
Wilson score upper bound (z = 1.96) on the violation probability of the selected policy,
and `upper_bound_satisfied` reads it as a safety statement.

- The bound is an interval claim `[0, upper]` on the violation probability of the
  selected policy, stated one-sided at no less than 0.95, conditional on the selected
  policy and valid when the held-out draws are independent of the selection. The route
  statement says the same thing as the claim.
- The record publishes the product `design.adaptive_policy_search.held_out_violation_upper`,
  and a repeated-sampling measurement scores it against the true violation probability
  of the selected policy.
- The search's other outputs are optimisation results with no global-optimality
  certificate.
- A design that reuses the optimisation draws is outside the claim. The search reports
  such a design as unavailable or flags the result.
