# ADR 0037: Exact published values and disclosed Monte Carlo

A published point is the exact value whenever the exact value is computable, and the result
says which kind of value it published. A Monte Carlo estimate stands only where no exact law
exists, and the result discloses it.

## Exact exposure probabilities

The design-based interference estimators weight each unit that realizes an exposure level by
the reciprocal of its probability of realizing it. Those probabilities are exact when the
exposure law is computable, so the Horvitz–Thompson and Hájek contrasts are not divided by
an estimate and carry no Monte Carlo error from the probabilities.

### Probabilities come from each unit's own neighbourhood

A built-in exposure mapping reads only a unit's own assignment and the assignments of its
incoming sources, so a unit's probability is a sum over that neighbourhood's assignments,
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

The neighbour total's law is a convolution over the other touched blocks: Poisson-binomial
for independent blocks, and multivariate hypergeometric for exchangeable blocks, normalized
within each count of treated blocks. Counts and fractions have integral block values, so the
law has at most `(degree + 1)` totals, times the treated-block counts for exchangeable
blocks, and these mappings always have an exact law.

With real edge weights the total is a subset sum and can take `2^blocks` distinct values,
which has no closed form. A neighbourhood above `2^20` states, or a network so dense that
the exact law would cost more than the Monte Carlo draws admitted for it, keeps Monte Carlo,
and the result says so (`ExposureProbabilityMethod::MonteCarlo`). `probability_draws` sizes
only that fallback.

The work quote prices the computation that runs: each level is quoted at the exact law's own
cost where the law is exact, and only a level that falls back to Monte Carlo is quoted at its
draws. A study's procedure quote adds the initial pair and the refuter's pair, and the
refuter's re-draws only where the law is not exact.

### The refuter checks the published estimator with the estimator's probabilities

- The route computes the exposure probabilities once
  (`InterferenceExposureProbabilities`, whose fields stay private). The estimate weights by
  them and the refuter receives the same value. `InterferenceEstimate` carries no extra field.
- The `interference.randomization_unbiasedness` refuter checks the contrast the route
  publishes: on the unit-level route, the Horvitz–Thompson contrast with the estimator's
  probabilities; on the cluster route, the cluster-total Neyman contrast, where each arm's
  mean of scaled cluster totals is a Horvitz–Thompson mean whose probability is the arm
  fraction.
- With the outcomes fixed, the sharp null gives a re-randomization mean of
  `(1/n) Σ y_i (π_i(to)/w_i(to) − π_i(from)/w_i(from))`, where `π` is the design's exact
  exposure probability and `w` is the probability the estimator divides by. The refuter
  computes this mean exactly and passes when it is zero to rounding (`1e-9` of the sum of
  the magnitudes of its terms). The check is deterministic and reports one replicate.
- When the design's law is not exact, the refuter re-draws assignments, recomputes the
  published contrast with the estimator's probabilities and tests the mean against zero. The
  number of re-draws is the study's own re-randomization count, separate from
  `bootstrap_replicates`.

With exact probabilities the Horvitz–Thompson contrast is exactly design-unbiased, and the
Young variance bound stays conservative with its terms using exact `π`. The exact law costs
`O(Σ_i degree_i²)` for counts and fractions, which is cheaper than Monte Carlo assignments on
every network.

## Exact posterior mean of neutral counterfactual functionals

A population-level counterfactual on an ADMG, a PAG or the contemporaneous projection of a
temporal ADMG is identified by ID* and evaluated on the finite-discrete cell table. Under
Bayesian inference its posterior is a Bayesian bootstrap of that functional: when the rows
are exchangeable, the cells' masses are `Dirichlet(counts)` and each draw evaluates the
identified functional on one draw of that law.

The Dirichlet distribution is completely neutral. Take any order of the variables, grouped
into consecutive blocks. Then the marginal of the first block, and the conditional of each
later block given each configuration of the earlier ones, are mutually independent Dirichlet
vectors, and the mean of each is its empirical conditional. So if a functional, divided by
the probability of its conditioning event, is a sum of products, and each product reads at
most one entry of any one conditional vector, then its posterior expectation is the product
of the expectations, which is the functional evaluated on the empirical law. The same holds
for the observed mean `E[Y | X = x']`, because each conditional `P(y | x')` is one
aggregated Dirichlet vector.

- **Neutrality is derived from the derivation.** A derivation is neutral when:
  - every conditional `P(A | C)` its district terms read, together with the conditioning
    event, forms a chain of down-sets (the sets `C` and `C ∪ A` are totally ordered by
    inclusion), so one block order makes every conditional a product of block conditionals;
  - each numerator, expanded into products of block entries, holds the conditioning event's
    block entries in every product;
  - once those entries cancel, no two remaining entries of a product can come from the same
    conditional vector. Two entries count as distinct only when their configurations differ
    at a literal level, which holds for every value of the summation symbols.

  A term outside this algebra (a ratio, a consistency complement, a kernel or an integral) is
  not neutral. Nothing lists functionals by name.
- **A neutral functional publishes the exact mean.** When the draws are `Dirichlet(counts)`
  on exchangeable rows, the published posterior mean is the functional on the empirical law,
  which is the posterior-mean law. The draws are still taken, and the interval and posterior
  standard deviation come from them.
- **A point-only refit evaluates one law.** A refit whose consumer reads only the point
  evaluates the neutral functional on the empirical law and takes no draws, giving the value
  the full run publishes.
- **Everything else keeps the draw mean:** functionals that are not neutral, blocked row
  weights (a dependent series, whose cells are not exchangeable) and frequentist replicates.
- The result states which mean it published, in the `estimate.counterfactual.bayesian_bootstrap`
  diagnostic (`posterior_mean = exact` or `draws`).
- A tested identity pins the property: a neutral functional's exact mean agrees with a
  large-draw Monte Carlo mean within its Monte Carlo error, and a functional that is not
  neutral, such as a squared conditional, is shown to differ.
