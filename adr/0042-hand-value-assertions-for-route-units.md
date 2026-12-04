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

Where an existing test already runs the unit's route and compares its output with an oracle
that does not go through the route (a finite structural model enumerated by hand, a rational or
closed-form value, or a truth planted in the data), that test declares the unit instead of a new
one being written. It keeps its lane. The graph-imputation unit, whose existing tests check only
finiteness and structure, gets a new planted-truth test beside them in the source module.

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
- `bridge_premise_measurement::the_premise_band_is_the_hand_least_squares_difference_and_wald_error`
  (`structural.bridge_transport_premise_assessment`): at each surrogate grid point the difference
  of the target and source least-squares lines and the root of the sum of their Wald variances
  `rss / (n - 2) * (1 / n + (x - xbar)^2 / Sxx)`; the difference equals the planted shift.
- `likelihood_correction_measurement::the_event_likelihood_is_the_hand_poisson_and_hawkes_log_likelihood`
  (`structural.event_process`): the published log likelihoods equal the homogeneous Poisson and
  exponential-kernel Hawkes log likelihoods written out from the arrivals.
- `decision_capability_measurement::the_bridged_mass_is_twice_the_hand_direct_mass_of_the_fitted_kernel`
  (`structural.hawkes_parameter_bridge`): the bridged mean is `2 alpha (1 - exp(-beta h))` from
  the fitted kernel's `1 <- 0` entries under the declared affine map with slope 2.
- `graph_imputation::compiled_tests::graph_imputation_mixture_recovers_the_planted_effect`
  (`graph_imputation.graph_imputation`): the mixture over the root-treatment graphs on rows with
  a planted effect of `0.5` publishes a mean within `0.2` of it (standard error near `0.05`).

Existing oracle tests that now declare their unit:

- `latent_soft_intervention::equal_downstream_means_preserve_distinct_pathways_and_replay`
  (`structural.latent_soft_intervention`): planted pathway truths.
- `counterfactual_transport_lifecycle::time_ordered_direct_path_transport_matches_independent_oracle`
  (`temporal.temporal_path_transport`): a finite structural model enumerated independently.
- `integrated_schedule_decision::point_oracle_replays_and_changed_parent_invalidates_terminal`
  (`propagation_chain.integrated_schedule_decision`): a rational point oracle.
- `longitudinal_joint_sensitivity::two_complete_mechanisms_agree_observationally_and_exact_corners_change_the_decision`
  (`propagation_chain.longitudinal_joint_sensitivity`): exact corners from complete worlds.

## Consequences

Every derived unit has a verification test of its own. The new tests are scientific assertions
and earn verification records; no measurement record changes.
