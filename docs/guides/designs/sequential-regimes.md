# Evaluate a treatment regime over several periods

What outcome would you expect if everyone followed the same treatment rule over time? The rule might be a fixed schedule, such as treating only in period 2, or a rule that adapts to each subject's history. You supply conditional predictions and assignment and censoring probabilities from your models; Antecedent combines them into a regime value and reports positivity diagnostics.

The target is the value of regime `g`: the mean outcome had every subject followed it. For the g-formula, this is expected total reward `E[sum_t Y_t(g)]`, where `Y_t(g)` is period-`t` reward under the regime. For the doubly robust estimator, it is the expected terminal outcome `E[Y(g)]`.

Identification requires three conditions at every period: the regime's action is unconfounded given observed history (**sequential exchangeability**); it has positive probability given that history (**sequential positivity**); and observed reward equals the potential reward under the actions actually received (**consistency**). These are premises of the answer, not consequences of fitting the models.

`antecedent.regimes.LongitudinalRegime` offers two estimators, selected by `method`. The sequential g-formula sums period-specific conditional reward predictions; the sequential doubly robust estimator adds a backward-recursive correction using assignment and censoring probabilities. Both take subject-level matrices with one row per unique subject and one column per period.

If you want Antecedent to fit the treatment and outcome models, see [Sequentially randomized designs and regime survival](../temporal-designs.md). Its observational regime contrast fits them. It puts the fits inside the interval.

Runnable example: [`examples/python/sequential_regimes.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/sequential_regimes.py).

## Sequential g-formula value

```python
import antecedent as ant
from antecedent.outcomes import require_success
from antecedent.regimes import LongitudinalRegime

query = LongitudinalRegime(
    outcome="reward",                          # the column the study retains
    method="g_formula",
    period_outcome_predictions=q_predictions,  # subjects x periods
    treatment_history=treatment_history,
    actions=[False, True],
    treatment_probabilities=propensity_by_subject_period,
    censoring_probabilities=censoring_survival_by_subject_period,
    subject_ids=subject_ids,
    fold_ids=fold_ids,
)
value = require_success(ant.analyze({"reward": reward_column}, query=query)).longitudinal_regime
```

Each prediction must already be the conditional mean reward under the regime's action for that history. Include the continuation you want counted downstream. The estimate sums each subject's period predictions. It averages those sums.

Treatment probabilities and censoring survival are checked against the positivity floor (`minimum_probability`, default 0.01). The minimum regime-action and censoring probabilities are returned as diagnostics. They are not multiplied into the plug-in value. You are responsible for predictions that handle the censoring or dropout model.

## Sequential doubly robust value

```python
query = LongitudinalRegime(
    outcome="terminal_outcome",               # one per subject
    method="sequential_dr",
    outcome_observed=outcome_observed,        # False where the terminal outcome is missing
    observation_history=observed,             # subjects x periods, monotone after censoring
    treatment_history=treatment_history,
    actions=[False, True],
    q_predictions=q_predictions,              # subjects x periods, cross-fitted
    treatment_probabilities=propensity_by_subject_period,
    censoring_probabilities=g_by_subject_period,
    subject_ids=subject_ids,
    fold_ids=fold_ids,
    prediction_fold_ids=prediction_fold_ids,
    excluded_fold_predictions=True,           # your attestation: each Q prediction came from a model that excluded that subject's fold
)
value = require_success(
    ant.analyze({"terminal_outcome": terminal_outcome}, query=query)
).longitudinal_regime
```

`excluded_fold_predictions=True` is required for this method. It attests that each subject's Q predictions came from a model trained without that subject's fold, and `prediction_fold_ids` names the fold that owns each prediction. Antecedent checks that the prediction folds equal `fold_ids` and that there are at least two folds. It cannot see how the models were trained, so the claim is yours, and a query without it is refused. The augmentation is only valid for held-out predictions, which is why the declaration cannot be left implicit. It is part of the query's identity and selects the excluded-fold interval policy.

You supply terminal outcomes. You supply the observation history. You supply sequential treatment and censoring probabilities. You supply one cross-fitted conditional prediction `Q` per subject and period. For each subject the recursion starts at the terminal outcome and runs backward:

```text
V[t] = Q[t] + I(observed through t and A[t] == regime[t])
                 * (V[t+1] - Q[t]) / (P(A[t] == regime[t]) * G[t])
```

The reported value is the subject mean of `V[0]`. `G[t]` is the conditional probability of remaining observed from the previous period through period `t`. It is not cumulative survival. Once a subject is censored, `observation_history` stays false at later periods. A missing terminal outcome is ignored when the final observation flag is false. The augmentation divides by the assignment and censoring probabilities. Probabilities near zero inflate variance.

## A rule that reads each subject's history

For a rule that depends on the period, the subject's past actions and covariates, build the query with `LongitudinalRegime.from_dynamic_rule(...)`. At period `t` the rule sees `rule(t, past_actions, covariates_through_t)`: actions before `t` and covariates through `t`. Antecedent calls it once per subject and period and freezes the resulting actions into the query. Supply `rule_id`, `rule_version` and `rule_provenance`, because the rule is your code and artifacts cannot replay it. Pass `predecision_covariates` shaped subjects by periods by features, or omit it for a rule that reads only the period and past actions. Every other argument, including `method`, is the same as for an explicit action matrix, and the result also reports `subject_count`.

## What is checked and what you own

| Checked by Antecedent | Declared by you |
| --- | --- |
| Subject IDs are unique and each subject has one fold ID | That predictions were cross-fitted: fold IDs are recorded as provenance, and Antecedent does not check that a model was trained without its held-out subjects |
| Each prediction's fold matches its subject's fold | That `excluded_fold_predictions=True` is true of your Q predictions. Sequential exchangeability, sequential positivity and consistency |
| Treatment and censoring probabilities meet the positivity floor | That the supplied predictions and probabilities are valid for the regime and the censoring model |

Both results are point-only. They carry no standard error or interval. They have no row in the support matrix. They train no nuisance model.

Malformed or inconsistent inputs raise `CausalValueError` naming the input. A probability under the floor does. A prediction fold that does not match its subject's fold does. A non-monotone observation history does. Misaligned shapes do. The runnable example shows two of them.

## Next step

If you need an interval, move to the observational regime contrast in [temporal designs](../temporal-designs.md). Its unit bootstrap refits the nuisance models in every replicate. See [Uncertainty](../../concepts/uncertainty.md) for how to read the calibration status on that interval.

## Related

- [Sequentially randomized designs and regime survival](../temporal-designs.md)
- [Observational policy value](../heterogeneous-effects-and-policies.md#observational-policy-value) for static, single-decision policies.

### Empirical calibration of longitudinal intervals

The nominal interval and its measured status are separate. In Rust, call
`LongitudinalRegimeQuery.calibration_design` with `LongitudinalCalibrationDesign`.
In Python, pass `calibration_design` on `LongitudinalRegime`. Leave it unset for
other data-generating laws. A named design states an assumption about the study's
law. The call checks the execution settings. Those settings include folds, draw
count, and schedule coordinates. It cannot prove a population's outcome
distribution from a finite sample.

- `four_period_sequential_dr` measures four fair-coin decisions and conditional retention 0.95. It measures the fixed excluded-fold Q vector in the calibration fixture. The endpoint is two plus the number of realized treatments plus independent standard Gaussian noise.
- `fitted_q_internal_crossfit` measures the two-decision fair-coin regression with an independent fair-coin baseline. The terminal mean is (2+0.5A_0+0.75A_1+X), with standard Gaussian noise. It refits within its internal folds.
- `fitted_q_external_split` measures the same regression. It uses an independent training fold. It averages predictions over the evaluation fold.
- `fixed_schedule_family` measures the three contrasts to never treat under two fair-coin decisions. The conditional Gaussian endpoint means are ((1,2,3,4)), with standard deviation one.
- `learned_schedule_unique_optimum` measures the held-out procedure under the same fair-coin design. The means are ((1,2,3,5)).
- `learned_schedule_tied_optima` measures that procedure with means ((1,2,5,5)).

Each of those outcome laws has its own selected-value receipt and its own all-optima receipt.

A matching current receipt applies only within its measured sample scope.
Existing query artifacts without a named law remain readable with nominal
intervals. The fitted-Q interval repeats fitting and evaluation on resampled
subjects. The four-period sequential DR interval conditions on the supplied Q
predictions.
