# Conformal-interval oracle: split, rolling, weighted, adaptive and conformalized quantile

**Suite path:** `assurance/verification/conformance/validate/conformal_intervals`

Pinned MAPIE 1.6.0 and puncc 0.9.3 (with scikit-learn 1.10.0, numpy 1.26.4, SciPy 1.17.1) reference for
the five conformal interval units, on small tables whose values are exact in binary arithmetic.

`reference.py` reads no Antecedent code. Every case fixes the predictions a law supplies, and the
predictor handed to the libraries is a lookup returning exactly those predictions (feature = row
index), so the comparison concerns the conformal step, never a regression fit.

- Split: `SplitConformalRegressor` (prefit, absolute score). MAPIE 1.6.0 refuses a calibration set
  whose corrected level exceeds one (the whole-line case) instead of returning an infinite
  interval, even with `allow_infinite_bounds`; the fixture records that refusal and the exact
  rational rank decides the whole-line case.
- Rolling: `SplitConformalRegressor` on the last `window` rows (weights one inside the window and
  zero outside make the weighted rule the split rule on the window), and puncc `SplitCP` with 0/1
  weights as a second reference.
- Weighted: puncc `SplitCP(weight_func=...)`, the nonexchangeable split rule with test weight one,
  and an exact rational derivation of the weighted quantile asserted equal. MAPIE has no weighted
  calibration. puncc compares float cumulative masses with `1 - alpha` without a tolerance, so where
  a cumulative mass equals `1 - alpha` exactly it may take the next score; those cases are marked
  `puncc_at_exact_tie` and the exact derivation decides them.
- Conformalized quantile: `ConformalizedQuantileRegressor` (prefit, three lookup predictors,
  `symmetric_correction=True`), whose score is `max(q_lo - y, y - q_hi)`.
- Adaptive: MAPIE's adaptive recursion runs over a fixed calibration set with its level clipped to
  [0, 1] and strict coverage, which is not this construction. The reference is an explicit loop of
  `alpha_{t+1} = alpha_t + gamma (alpha - err_t)` over a sliding window of residuals; each step's
  window quantile comes from MAPIE where it accepts the window size and from the exact rational rank
  otherwise (recorded per step), and the two are asserted equal where both exist.

What the reference does not cover: any coverage frequency (the fixture fixes the interval a set of
scores gives, not how often it covers), the estimated-weights covariate-shift rule (the test point's
own weight enters its mass at infinity there; here it is one), and the facade's admission and
standing rules.

`crates/antecedent/tests/conformal_interval_verification.rs` reads `expected.json` and compares each
published interval with it.

    uv run --frozen --script assurance/verification/conformance/validate/conformal_intervals/reference.py          # rewrite expected.json
    uv run --frozen --script assurance/verification/conformance/validate/conformal_intervals/reference.py --check

## Expected summary

Top-level keys: `adaptive, conformalized_quantile, evidence_kind, evidence_proposition, evidence_roles, evidence_source, limitations, oracle, reference, rolling, split, weighted` (12 fields).
