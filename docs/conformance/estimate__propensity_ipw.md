# propensity-weighting (IPW) conformance fixture

**Suite path:** `assurance/verification/conformance/estimate/propensity_ipw`

Generated inline by `crates/antecedent/tests/estimate_conformance.rs` — no
CSV, no pinned baseline install. Clean-room synthetic SCM, deterministic from a fixed
`ExecutionContext` seed.

Comparison: `|estimate.ate - true_effect| < tolerance` (finite-sample Monte
Carlo check; not a `StableFloat` bitwise/analytic comparison).

## Expected summary

Top-level keys: `estimator, generation, identifier, notes, oracle, reference, tolerance, true_effect` (8 fields).
