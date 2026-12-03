# ADR 0035: Held-out violation bound of the adaptive policy search

- Status: Accepted
- Date: 2026-12-03

## Context

The adaptive policy search reports each chance constraint on the held-out draws. The
report includes `violation_rate_upper`, a Wilson score upper bound (z = 1.96) on the
violation probability of the selected policy. Callers use `upper_bound_satisfied` to read a
policy as safe, but the unit `planning.adaptive_policy_search` declared
`inference_claim = "none"`. As a result, nothing measured the bound, and its statement
did not mention it.

## Decision

- The unit states the bound as an interval claim. The interval is `[0, upper]` on the
  violation probability of the selected policy. It is stated one-sided at no less than
  0.95, conditional on the selected policy, when the held-out draws are independent of
  the selection. The search's other outputs keep their standing: optimisation results
  with no global-optimality certificate.
- The record publishes the product
  `design.adaptive_policy_search.held_out_violation_upper`. The route statement in
  `planner/lowered/planning.rs` says the same thing as the claim.
- The repeated-sampling producer
  `compiled_design_planning_measurement.rs::held_out_wilson_bound_covers_the_violation_probability`
  scores the bound through the compiled route. The source is a one-step schedule with
  exposure `u + e`, `e ~ N(0, 1)`, a bound of 2 and a tolerated share of 0.1. The truth
  is `1 - Phi(2 - u)` at the selected `u`. The producer runs 400 replicates on a grid of
  100, 200 and 400 draws per split.

## Consequences

The unit owes this measurement before its release support can rely on the bound. This
ADR registers the assertion and wires the producer. It does not schedule the earn. A
held-out design that reuses the optimisation draws is outside the claim. The search
already reports such a design as unavailable, or flags the result.
