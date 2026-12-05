# Compare raw and adjusted estimates and re-express a pair of means

Use this page when you already hold an adjusted estimate and want to report how far
adjustment moved it from the unadjusted difference of arm means, or a pair of arm means on
another reporting scale (risk difference, log risk ratio, log odds ratio). Call
`antecedent.descriptive`. In Rust, call `antecedent_estimate::compare_raw_adjusted` or
`antecedent_estimate::transform_mean_pair`. Both are `point_only` and **descriptive**. They
report a gap and re-express a pair of means. Neither identifies or decomposes a causal effect.

You need the outcome and a 0/1 treatment column as numeric sequences, plus the adjusted
estimate. For transformed standard errors, you also need the joint covariance of the two arm
means as the source estimate published it.

```python
from antecedent.descriptive import raw_vs_adjusted, transform_mean_pair

comparison = raw_vs_adjusted(
    outcome=y, treatment=t,            # treatment coded exactly 0/1
    adjusted_estimate=ate, adjusted_standard_error=se,
)
comparison.raw_difference, comparison.adjusted_estimate, comparison.gap
comparison.raw_standard_error          # Welch; None when an arm has fewer than two rows

transform = transform_mean_pair(
    mean_active, mean_control,
    scales=["log_risk_ratio", "log_odds_ratio"],
    covariance=[[var_a, cov], [cov, var_c]],   # as the source estimate published it
)
transform.values, transform.covariance   # one value per scale; k x k delta-method covariance
transform.standard_error("log_risk_ratio")
```

To describe an outcome against predictors with no causal claim (the `Association` query, used
for example after a refusal), see [when the effect is not identified](fallback.md).

## Raw versus adjusted

The raw contrast is `mean(Y | T=1) - mean(Y | T=0)` over the complete rows, with the Welch
standard error `sqrt(s1^2/n1 + s0^2/n0)`. It is set beside an adjusted estimate that was
computed under **the same estimand coding**: a difference of means, active level 1 versus
control level 0, on the all-observed population. Anything else is refused rather than
compared. Another scale or level coding is `route_not_supported`
(`descriptive_comparison.estimand_coding_mismatch`). A subpopulation, treated-only or
reweighted target is `population_not_estimable`
(`descriptive_comparison.population_not_all_observed`). A treatment arm with no rows is
refused with `arm_not_populated` (`descriptive_comparison.arm_not_populated`). The codes are
listed in the [refusal code reference](../reference/refusal-codes.md#other-registered-refusal-codes).

`gap = raw - adjusted`. Read it as "how far adjustment moved this number". Do not read it as
bias, as confounding, or as a causal decomposition. It also contains the adjustment model's
functional form, any difference between the estimators, and sampling noise. Two things are
deliberately absent:

* **No interval or standard error for the gap.** The covariance between the raw and the
  adjusted estimate is not carried by either (they use the same rows) and is not assumed
  zero. The field `gap_interval_unavailable` carries the typed reason
  (`route_not_supported`, `descriptive_comparison.gap_interval_unavailable`).
* **No attribution to adjustment columns.** The adjusted estimate is not an additive
  function of the columns: a leave-one-out difference depends on the order, on the columns
  that remain and on the functional form. `attribute_gap_to_columns(...)` is a closed
  route and refuses with `effect_not_identified`
  (`descriptive_comparison.column_attribution_not_identified`).

`comparison.export()` writes `descriptive_comparison_v1` JSON. That is arm counts, means and
sums of squares, the adjusted estimate, the stored results and a SHA-256 digest. Call
`replay_descriptive_comparison`. It recomputes the raw difference, Welch standard error and
gap from the sufficient statistics in pure Python and compares them with the stored values.

## Reporting-scale transform

From a mean-outcome pair `(mu1, mu0)`, a supported result's arm means, call
`transform_mean_pair`. It reports one or more declared scales:

| scale | value | gradient `(d/dmu1, d/dmu0)` | domain |
| --- | --- | --- | --- |
| `mean_difference` | `mu1 - mu0` | `(1, -1)` | any finite pair |
| `risk_difference` | `mu1 - mu0` | `(1, -1)` | both in `[0, 1]` |
| `log_risk_ratio` | `ln(mu1 / mu0)` | `(1/mu1, -1/mu0)` | both `> 0` |
| `log_odds_ratio` | `logit(mu1) - logit(mu0)` | `(1/(mu1(1-mu1)), -1/(mu0(1-mu0)))` | both in `(0, 1)` |

Outside a scale's domain the call is refused (`invalid_argument`,
`descriptive_comparison.transform_domain`).

**Covariance, by the delta method.** For `theta = g(mu)` with `Sigma` the `2 x 2`
covariance of the pair and `J` the `k x 2` Jacobian of the requested family, the first-order
covariance of the family is `J Sigma J'`. That is a `k x k` matrix. Its diagonal square roots
are the standard errors, `transform.standard_error(scale)`. It exists **only when the source
carries `Sigma`**. If you pass no covariance the transformed points are returned and
`covariance` is `None` with `covariance_unavailable` set to
`("required_option_missing", "descriptive_comparison.joint_covariance_unavailable")`.
`None` is never read as independence. It is never filled with zero. Two arm means that share
data are generally correlated. A `Sigma` that is not finite, has a negative variance or is not
positive semidefinite is refused (`descriptive_comparison.invalid_covariance`).

The one covariance this module forms itself is the raw one. The two arms of a sample are
disjoint groups. `raw_reporting_transform` uses `diag(s1^2/n1, s0^2/n0)`. An arm with
fewer than two rows has no sample variance. The covariance is then unavailable
(`descriptive_comparison.arm_too_small`).

**Interval.** With `level=...` and a covariance, each scale gets the equal-tailed
delta-method Wald interval on its declared scale, reported with a calibration status. It rests
on asymptotic normality of the pair and on the linearization being adequate near the boundary
of the scale (a risk ratio of a rare event, an odds ratio near 0 or 1). The status annotates
that. It never withholds the interval. Without a covariance there is no interval.

## Limits

* A transform supports {{bound:design_based.descriptive_comparison.reporting_scale_kinds}} distinct reporting scale kinds. A request may repeat a kind. There is no fixed request-count cap.
* The gap between the raw and adjusted estimates has no interval.
* The comparison is for the difference-of-means coding on the all-observed population. A ratio-scale or subpopulation comparison needs its own adjusted estimate and is refused here.
* The delta-method covariance is first order and describes the source `Sigma`'s own uncertainty. It adds nothing the source did not support. When the source carries no covariance, there is no interval here.
* `raw_vs_adjusted` reads the data you pass it. It does not check that `adjusted_estimate` came from the same rows.
* The pass over the rows observes cancellation at the first row, every 4096 rows and once after the pass. In Rust, `raw_contrast` and `compare_raw_adjusted` take an `ExecutionContext`. In Python, `raw_vs_adjusted` and `raw_reporting_transform` read it from `execution=`. A cancelled pass is `cancelled_no_claim` (`descriptive_comparison.cancelled`) with no contrast. It is never a verdict on the data.

Implementation limits are listed in [supported input bounds](../supported-bounds.md).
