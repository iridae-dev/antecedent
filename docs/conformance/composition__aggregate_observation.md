# Aggregate observation oracle: linear maps and Gaussian conditioning

**Suite path:** `assurance/verification/conformance/composition/aggregate_observation`

Pinned NumPy 2.1.3 and SciPy 1.14.1 closed forms for the conditional law that an observation of
linear aggregates publishes, on one correlated three-variable linear-Gaussian chain
(`a`, `b = 0.5 + 0.8 a + e`, `c = -1 + 0.5 a - 0.4 b + e`).

For evidence `y = A x + noise`, `noise ~ N(0, R)`: the evidence has law `N(A mu, A Sigma A' + R)`, the
conditional mean is `mu + Sigma A' (A Sigma A' + R)^-1 (y - A mu)`, the conditional covariance is
`Sigma - Sigma A' (A Sigma A' + R)^-1 A Sigma`, and the log density of the evidence is that of its own
law. The joint moments and the single-aggregate case are derived by hand in the docstring of
`reference.py` and asserted against numpy before the document is written.

`reference.py` reads no Antecedent code. Interval evidence applied to draws is empirical and is not
covered. `crates/antecedent/tests/aggregate_observation_verification.rs` reads `expected.json`.

    uv run --frozen --script assurance/verification/conformance/composition/aggregate_observation/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/aggregate_observation/reference.py --check --self-test

## Expected summary

Top-level keys: `aggregates, cases, model, oracle, scope, tolerance` (6 fields).
