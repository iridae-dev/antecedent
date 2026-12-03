# ADR 0037: Exact posterior mean of neutral counterfactual functionals

- Status: Accepted
- Date: 2026-12-03
- Extends: [0006](0006-bayesian-glm.md), [0010](0010-tolerance-policy.md)

## Context

A population-level counterfactual on an ADMG, a PAG or the contemporaneous projection of a
temporal ADMG is identified by ID* and evaluated on the finite-discrete cell table. Under
Bayesian inference its posterior is a Bayesian bootstrap of that functional. When the rows
are exchangeable, the cells' masses are `Dirichlet(counts)`. Each draw evaluates the
identified functional on one draw of that law.

The route publishes the mean of the draws as the point. That mean carries Monte Carlo
noise, about `sd / sqrt(draws)`. A refuter's refit reads only the point, yet it still pays
for every draw.

Many identified functionals are multilinear in the chain-rule conditionals of the joint. The
front-door effect on the treated, for example, is
`sum_m P(m | t=1) P(y | m, t=0) - P(y | t=0)`.

The Dirichlet distribution is completely neutral. Take any order of the variables, grouped
into consecutive blocks. Then the marginal of the first block, and the conditional of each
later block given each configuration of the earlier ones, are mutually independent
Dirichlet vectors. The mean of each such vector is its empirical conditional.

So suppose a functional, divided by the probability of its conditioning event, is a sum of
products. Suppose also that each product reads at most one entry of any one conditional
vector. Then its posterior expectation is the product of the expectations, and that is the
functional evaluated on the empirical law. The same holds for the observed mean
`E[Y | X = x']`, because each conditional `P(y | x')` is one aggregated Dirichlet vector.

## Decision

- **The property is derived from the derivation.** A derivation is *neutral* when all of the
  following hold:
  - Every conditional `P(A | C)` its district terms read, together with the conditioning
    event, forms a chain of down-sets. The sets `C` and `C ∪ A` are totally ordered by
    inclusion, so one block order makes every conditional a product of block conditionals.
  - Each numerator, expanded into products of block entries, holds the conditioning event's
    block entries in every product.
  - Once those entries are cancelled, no two remaining entries of a product can come from
    the same conditional vector. Two entries count as distinct only when their configurations
    differ at a literal level, which holds for every value of the summation symbols.
  - Any term outside this algebra is not neutral: a ratio, a consistency complement, a
    kernel or an integral.

  Nothing lists functionals by name.
- **Neutral functionals publish the exact mean.** When the draws are `Dirichlet(counts)` on
  the cells (exchangeable rows), the published posterior mean of a neutral functional is the
  functional on the empirical law. That law is the posterior-mean law. This mean is exact,
  not a Monte Carlo estimate. The draws are still taken, and the interval and posterior
  standard deviation come from them.
- **A point-only refit evaluates one law.** A refit whose consumer reads only the point
  evaluates the neutral functional on the empirical law and takes no draws. That is the same
  value the full run publishes.
- **Everything else keeps the draw mean.** This covers functionals that are not neutral,
  blocked row weights (a dependent series, whose cells are not exchangeable), and frequentist
  replicates.
- The result says which mean it published, in the
  `estimate.counterfactual.bayesian_bootstrap` diagnostic (`posterior_mean = exact` or
  `draws`).

## Consequences

- The published point of a neutral functional changes: the Monte Carlo noise of the draw
  mean is removed. Its coverage records owe a re-measurement. The interval is unchanged in
  construction.
- A refit of a neutral functional costs one evaluation instead of one per draw.
- A tested identity pins the property: a neutral functional's exact mean agrees with a
  large-draw Monte Carlo mean within its Monte Carlo error. A functional that is not
  neutral, such as a squared conditional, is shown to differ.
