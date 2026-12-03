# ADR 0036: Exact exposure probabilities and an exact unbiasedness check

- Status: Accepted
- Date: 2026-12-03

## Context

The design-based interference estimators weight each unit that realizes an exposure level
by the reciprocal of its probability of realizing it. Those probabilities were the whole
design's law only for designs of at most twenty units or clusters, which were enumerated.
Every larger design used a Monte Carlo estimate from `probability_draws` (10,000 by
default) seeded assignments. The published Horvitz–Thompson and Hájek contrasts then
divided by an estimate, so they carried Monte Carlo error and were not exactly unbiased.

The `interference.randomization_unbiasedness` refuter had three problems:

- It recomputed the probabilities from its own seed, so it checked probabilities the
  estimator never used.
- Its 199 re-randomizations estimated a mean that, with exact probabilities, is exactly zero.
- On the cluster route it checked the unit-level Horvitz–Thompson contrast, but that route
  publishes the cluster-total Neyman contrast.

## Decision

### Exposure probabilities come from each unit's own neighbourhood

A built-in exposure mapping reads only a unit's own assignment and the assignments of its
incoming sources. Its probability is therefore a sum over that neighbourhood's assignments,
not over the design. Two properties decide the law:

- **The design's block law.** Bernoulli treats each unit independently with its own
  probability. Complete randomization treats exactly `t` of the `n` units uniformly. Cluster
  randomization treats exactly `t` of the `K` clusters uniformly. In the last two the blocks
  (units or clusters) are exchangeable, so a configuration of the touched blocks has
  hypergeometric probability.
- **The mapping's edge contribution.** Each mapping is the unit's own treatment plus a
  summary of a neighbour total. The total adds a per-edge contribution for each treated
  source: one for a count or a fraction, the edge weight for a weighted mean. Edges from the
  unit's own block depend on its own treatment.

The neighbour total's law is a convolution over the other touched blocks:

- Poisson-binomial for independent blocks.
- Multivariate hypergeometric for exchangeable blocks, normalized within each count of
  treated blocks.

Counts and fractions have integral block values, so the law has at most `(degree + 1)`
totals, times the treated-block counts for exchangeable blocks. These mappings always have an
exact law.

With real edge weights the total is a subset sum and can take `2^blocks` distinct values.
That law has no closed form. A neighbourhood above `2^20` states, or a network so dense that
the exact law would cost more than the Monte Carlo draws admitted for it, keeps Monte Carlo,
and the result says so (`ExposureProbabilityMethod::MonteCarlo`). Every network of at most
twenty units stays under the state cap, so no design that was exact before loses exactness.
`probability_draws` now sizes only that fallback.

The work quote prices the computation that runs. Each level is quoted at the exact law's own
cost where the law is exact: the state updates of the neighbourhood convolution times the
logarithm of its state bound, the grouping of the unit's edges, and the unit's own
probability, plus one sort of the cluster ids under cluster randomization. Only a level that
falls back to Monte Carlo is quoted at its draws. A study's procedure quote adds the initial
pair and the refuter's pair, and the refuter's re-draws only where the law is not exact,
because the exact check re-draws nothing.

### The refuter checks the published estimator with the estimator's probabilities

- The route computes the exposure probabilities once
  (`InterferenceExposureProbabilities`, whose fields stay private). The estimate weights by
  them, and the refuter receives the same value. `InterferenceEstimate` gains no field.
- The refuter checks the contrast the route publishes:
  - On the unit-level route, the Horvitz–Thompson contrast with the estimator's
    probabilities.
  - On the cluster route, the cluster-total Neyman contrast. Each arm's mean of scaled cluster
    totals is a Horvitz–Thompson mean whose probability is the arm fraction.
- With the outcomes fixed, the sharp null gives a re-randomization mean of
  `(1/n) Σ y_i (π_i(to)/w_i(to) − π_i(from)/w_i(from))`. Here `π` is the design's exact
  exposure probability and `w` is the probability the estimator divides by. The refuter
  computes this mean exactly. It passes when the mean is zero to rounding: `1e-9` of the sum
  of the magnitudes of its terms. The check is deterministic and reports one replicate.
- When the design's law is not exact, the refuter re-draws assignments, recomputes the
  published contrast with the estimator's probabilities, and tests the mean against zero. The
  number of re-draws is the study's own re-randomization count (199 by default), separate from
  `bootstrap_replicates`.

## Consequences

- The published HT and Hájek values change slightly wherever the probabilities were Monte
  Carlo: they now divide by exact `π` instead of `π̂`. HT becomes exactly design-unbiased.
  The Young variance bound is still conservative, and its terms now use exact `π`. The
  coverage records of the design-based interference routes owe new measurement (a result
  change). Cluster-total Neyman values do not change.
- The refuter's verdict no longer carries Monte Carlo noise on the exact path. Its
  `original_ate` is the exact mean, and its comparison is 1 when it passes and 0 when it
  fails.
- The exact law costs `O(Σ_i degree_i²)` for counts and fractions. Ten thousand Monte Carlo
  assignments cost `O(10⁴ · (n log n + edges))`, so exact is cheaper on every network.
