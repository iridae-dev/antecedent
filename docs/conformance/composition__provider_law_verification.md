# Provider law verification oracle: values the probes report for wrong laws

**Suite path:** `assurance/verification/conformance/composition/provider_law_verification`

Pinned NumPy 2.1.3 and SciPy 1.14.1 closed forms for the probes that test a supplied conditional law
against its declaration and a stated closed form: the quantile function must invert the distribution
function, a declared mean must agree with the seeded draws within five standard errors, a declared log
density must have total mass one, and an executor must agree with a declared closed form.

The probes are coherence checks, not a goodness-of-fit test against a true law; no
Kolmogorov-Smirnov, Anderson-Darling or chi-square statistic is computed. The reference stores the
distribution function at a shifted quantile, the total mass of a bounded density and of a finite mass
function, the Bernoulli distribution function of a tiny table, and the error probabilities of the mean
probe. `reference.py` reads no Antecedent code.
`crates/antecedent/tests/provider_law_probe_verification.rs` reads `expected.json`.

    uv run --frozen --script assurance/verification/conformance/composition/provider_law_verification/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/provider_law_verification/reference.py --check --self-test

## Expected summary

Top-level keys: `bounded_density, closed_form, finite_support, normal, oracle, quantile_shift, scope, tolerance` (8 fields).
