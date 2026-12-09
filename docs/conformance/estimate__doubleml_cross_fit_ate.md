# Estimate oracle: doubleml_cross_fit_ate

**Suite path:** `assurance/verification/conformance/estimate/doubleml_cross_fit_ate`

Outputs recorded once from DoubleML 0.11.5 `DoubleMLIRM(score="ATE")` and
`DoubleMLPLR(score="partialling out")` on four small tables, with the fold of every row
passed through `set_sample_splitting` and ordinary least squares and an unpenalised logistic
regression as the nuisances. `reference.py` (locked by `reference.py.lock`) re-runs the library
and compares; the product tests compare only with `expected.json` and never run the library.

`crates/antecedent/tests/external_cross_fit_verification.rs` compares the cross-fitted AIPW and
DML routes with it. DoubleML divides the variance by n and the product by n - 1; the test
applies sqrt(n / (n - 1)) to the reference standard error and interval half-width.

## Expected summary

Top-level keys: `cases, levels, oracle, reference, rtol, tolerance_class` (6 fields).
