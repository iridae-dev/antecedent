# ADR 0042: Hand-value assertions for route units without a verification test

- Status: Accepted
- Date: 2026-12-04

## Context

ADR 0032 supports a unit on a current pass of a verification test that declares it with
`evidence_unit!` or that the evidence trace records returning its result. A measurement assay
is never such a test (`verification_tests.py`). When the shared capability units were split one
per route, some split units were left with no verification test of their own: their only
declaration sat in a measurement assay (which, until the ignore reason was classified with the
rules of `check_ignored_tests`, was wrongly derived as a verification test), or no test declared
them at all. One further unit, `associational.power_prior_linear_selection`, was declared only by
tests comparing two forms of the same prior.

## Decision

Each such unit gets a verification test that runs its compiled route and compares every value
the route publishes in the fixture with a value written in the test: arithmetic from a stated
formula, or a quantity fixed by the construction of the data. The test declares the unit with
its literal id and is ignored as `verification: earn through
assurance/verification/verification_records.py`, so it runs in the verification lane. Where a
measurement assay of the same unit already holds the fixture, the verification test repeats the
fixture rather than sharing a helper with the assay, so the assay's source, and so its record,
does not change.

### The assertions

- `association_count_conjugate::the_compiled_linear_power_prior_selection_follows_the_hand_marginal_likelihood`
  (`associational.power_prior_linear_selection`): one coefficient, unit residual variance; the
  power prior at `alpha` has precision `1/100 + alpha/v`, the log marginal of
  `y ~ N(x m, I + x x' / precision)` follows from the determinant lemma and Sherman-Morrison, and
  the posterior is `N((precision m + x'y) / (precision + x'x), 1 / (precision + x'x))`. The
  selected index, estimate, and each grid point's score difference, mean and 95% interval are
  checked for a matching and a discrepant source.
- `transport_facade_truth::the_declared_scenario_covariance_is_the_multinomial_closed_form`
  (`structural.declared_scenario_covariance`): two linear scores over six shared rows, exactly
  enumerated over the 462 count vectors; entries `17/216` and `11/216`, means `1/6`.
- `structure_stability_measurement::published_frequencies_are_the_hand_counts`
  (`discovery.structure_stability_frequencies`): five successful resamples out of six with known
  structures; reference frequency `3/5`, adjacency and mark frequencies counted by hand.
- `nested_markov_pilot_measurement::the_pilot_fit_of_an_exact_law_is_the_latent_sum`
  (`discovery.binary_nested_markov_pilot`): the exact observational law of a binary SCM with a
  latent confounder is returned cell for cell, and both contrasts equal the latent sum.
- `composed_forward_measurement::the_composed_source_inverse_answers_with_the_enumerated_laws`
  (`propagation_chain.composed_source_inverse`): `0.18` and `0.72` on the binary chain,
  `0.5 + 6.5 a` on the linear Gaussian chain, and the first arm reaching each target.

## Consequences

Every derived unit has a verification test of its own. The new tests are scientific assertions
and earn verification records; no measurement record changes.
