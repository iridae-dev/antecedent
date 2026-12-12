# Provider composition interval oracle: central interval and order-statistic brackets

**Suite path:** `assurance/verification/conformance/composition/provider_composition_interval`

Pinned NumPy 2.1.3 and SciPy 1.14.1 closed forms for the model-based central interval of the law
`Normal(2.5, 0.5^2)` of a contrast, and for the order-statistic brackets that state the simulation
error of its quantiles.

- Exact bounds from declared quantiles: `2.5 -/+ z 0.5` with `z = norm.ppf((1 + level) / 2)`.
- Bounds from draws: sample quantiles within six standard errors `sqrt(p (1 - p) / n) / f(q)`.
- Brackets: the ranks `(l, u)` are the widest with each `scipy.stats.binom` tail at most 0.025; the
  hand case `n = 10`, `p = 0.5` gives `(2, 9)` with coverage `1 - 22 / 1024`.

The interval represents the law's own spread and no estimation uncertainty of the supplied law's
parameters. `reference.py` reads no Antecedent code.
`crates/antecedent/tests/provider_composition_interval_verification.rs` reads `expected.json`.

    uv run --frozen --script assurance/verification/conformance/composition/provider_composition_interval/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/composition/provider_composition_interval/reference.py --check --self-test

## Expected summary

Top-level keys: `empirical, exact, false_alarm_probability_per_statistic, hand_tiny, law, oracle, premise, ranks, scope, z_band` (10 fields).
