# Provider composition oracle: truncated factorisation of supplied laws

**Suite path:** `assurance/verification/conformance/composition/provider_composition`

Pinned NumPy 2.1.3 and SciPy 1.14.1 closed forms and exact rational enumeration for the composition
of supplied conditional laws along a declared structure, taking each supplied law as the law of its
quantity (the unit's premise).

- A linear-Gaussian chain `X -> Y -> Z`: means compose linearly and variances add through squared
  coefficients; the joint moments are given observationally and under `do(X = 2)` and `do(Y = 1)`,
  derived by hand in the docstring of `reference.py` and asserted against numpy.
- A binary structure with a confounder `C -> X`, `C -> Y`, `X -> Y`: the interventional and
  observational probabilities of the truncated factorisation by exact enumeration.

Tolerances are six standard errors of a 20000-row Monte Carlo statistic. `reference.py` reads no
Antecedent code; the pinned DoWhy fits its mechanisms from data and takes no supplied laws, so it is not
used. `crates/antecedent/tests/provider_composition_verification.rs` reads `expected.json`.

    uv run --frozen --script assurance/verification/conformance/composition/provider_composition/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/provider_composition/reference.py --check --self-test

## Expected summary

Top-level keys: `chain, discrete, false_alarm_probability_per_statistic, oracle, premise, rows, scope, z_band` (8 fields).
