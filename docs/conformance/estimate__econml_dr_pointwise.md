# Estimate oracle: econml_dr_pointwise

**Suite path:** `assurance/verification/conformance/estimate/econml_dr_pointwise`

Outputs recorded once from EconML 0.17.1 `LinearDRLearner` (HC0 inference) on four small tables,
with the folds passed as the cross-fitting splits, an unpenalised logistic propensity and a
per-arm least-squares regression (the retained `ArmOLS` wrapper). It records the fitted CATE,
its standard error and the pointwise interval at levels 0.9, 0.95 and 0.99. `reference.py`
(locked by `reference.py.lock`) re-runs the library and compares; the product test compares
only with `expected.json` and never runs the library.

`crates/antecedent/tests/external_cross_fit_verification.rs` compares the DR-learner route with it.

## Expected summary

Top-level keys: `cases, levels, oracle, reference, rtol, tolerance_class` (6 fields).
