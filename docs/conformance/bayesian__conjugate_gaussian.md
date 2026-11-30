# conjugate_gaussian conformance fixture

**Suite path:** `assurance/verification/conformance/bayesian/conjugate_gaussian`

Clean-room noiseless linear design `y = 1 + 2x` with known tiny residual
variance. Expected posterior MAP / mean recovers OLS coefficients.
Exercised by `antecedent-prob` unit/integration tests and gate.

## Expected summary

Top-level keys: `backend, notes, oracle, prior, tolerance, tolerance_class, true_coefficients` (7 fields).
