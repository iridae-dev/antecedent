# Temporal class Bayesian envelope

**Suite path:** `assurance/verification/conformance/bayesian/temporal_class_envelope`

Two-completion `TemporalCpdag` pulse under the class-envelope law.

Without a caller-supplied class prior the result is an identified set plus
atom posteriors. Enumeration weights are not mixed. With
`ClassPrior.from_ordered([0.3, 0.7])` the blended posterior uses
`aggregate_effect_envelope` and retains unidentified mass when present.

The multi-step section pins a two-lag window against last-step collapse.

## Expected summary

Top-level keys: `assertions, case, class_prior_ordered, columns, cpdag, law, multi_step, n, n_draws, oracle, query, schema_version, seed, temporal_pag_mixed_identification` (14 fields).
