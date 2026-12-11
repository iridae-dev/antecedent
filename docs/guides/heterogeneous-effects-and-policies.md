# Estimate heterogeneous effects and evaluate treatment policies

Who benefits from a treatment, and what would a rule that treats only some people be worth? This guide covers a conditional effect at a covariate profile, a conditional dose response, and the value of a fixed policy under randomized or observational assignment. Each uncertainty statement concerns its named quantity; the routes described here do not claim a coverage measurement.

| You want | Route | Needs |
|---|---|---|
| The value of a policy, observational data | [`observational_policy.policy_value`](#observational-policy-value) | A declared action support and adjustment columns |
| The value of a fixed binary policy, randomized data | [`policy.PolicyValue`](#evaluate-a-fixed-policy-under-randomized-assignment) | Known assignment propensities and outcome predictions |
| Response at chosen doses within baseline groups | [`policy.ConditionalDoseResponse`](#conditional-dose-response-at-chosen-doses) | A dose density you supply |
| The effect at a covariate profile | [`DrLearner::fit_pointwise_profiles`](#pointwise-cate-at-a-covariate-profile) (Rust) | Repeated covariate profiles present in both arms |

None of these analyses reads a graph. You declare the adjustment columns, propensities or densities.
The identifying assumptions listed in each section are yours to defend. For a graph-identified
effect within subgroups, call `ConditionalEffect` through `analyze`
(see [choose a question and an estimator](../supported-analyses.md)).

## Observational policy value

Estimate the mean outcome if every unit received the action a policy picks from its covariates. Write `Z` for the covariates, `pi(Z)` for the action the policy assigns and `Y(a)` for the outcome a unit would have under action `a`. The estimand is the policy value `E[Y(pi(Z))]`. This example is simulated. One confounder `z` drives treatment and outcome. `E[Y(0) | z] = 1 + z` and the effect is `1.5 z`. The policy "treat when z > 0" has the closed-form value `1 + 1.5 phi(0)`. The known truth lets you check the estimate.

```python
import numpy as np
from antecedent import Execution, observational_policy

rng = np.random.default_rng(21)
n = 6000
z = rng.normal(size=n)
a = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
y = 1.0 + z + 1.5 * z * a + 0.5 * rng.normal(size=n)

result = observational_policy.policy_value(
    y,
    a,
    support=[0.0, 1.0],
    objective="maximize",
    evaluation="prespecified",
    policy_actions=(z > 0).astype(float),
    policy_origin="prespecified",
    reference=0.0,
    adjust={"z": z},
    execution=Execution(seed=0),
)
truth = 1.0 + 1.5 / np.sqrt(2.0 * np.pi)
assert abs(result.value - truth) < 4 * result.se
assert result.calibration == "not_measured"
```

### Read the result

| Field | Meaning |
|---|---|
| `value`, `se` | The estimated policy value and its influence-function standard error. No interval is produced. |
| `action_values` | For each declared action: the value of giving it to everyone, its standard error, the share of scored rows the policy assigns to it (`policy_share`) and its smallest out-of-sample propensity (`propensity_min`). |
| `reference` | With `reference=`, the paired gain of the policy over that one action (`incremental_value`, `incremental_se`). |
| `estimand`, `assumptions` | The quantity the chosen `evaluation` estimates and the assumptions it rests on, as text. |
| `propensity_source` | `"estimated"` (multinomial logit) or `"known"` (declared assignment probabilities). |
| `evaluation_rows`, `learning_rows`, `rows_dropped_missing` | Rows scored, rows used to learn a policy, and rows dropped because a cell was `NaN`. |
| `calibration` | Always `"not_measured"`: the standard error carries no coverage measurement. |

In Rust, call `antecedent::analysis::observational_policy::ObservationalPolicyValue`. The test suite (`python/tests/test_observational_policy.py`, `observational_policy_value.rs`) checks this closed form and a three-action process.

### Declarations without defaults

- `support`: the actions the policy may take, two or more distinct levels. Every observed treatment value must be one of them (`treatment_level_undeclared` otherwise) and every action must have positive propensity.
- `objective`: `"maximize"` or `"minimize"`; it directs learned policies.
- `evaluation`: how the policy is obtained and scored.

An absent declaration refuses `required_option_missing` with its own detail (`policy_value.support_missing`, `.objective_missing`, `.evaluation_missing`, `.policy_actions_missing`, `.policy_origin_missing`, `.evaluation_fraction_missing`).

### Choose an evaluation

| `evaluation` | Policy | Scored on | What the value is |
|---|---|---|---|
| `"prespecified"` | the caller's `policy_actions`, one action per row | every row; propensities and outcome models cross-fitted | `E[Y(pi(Z))]` of a policy fixed without these rows |
| `"held_out"` | the greedy policy (best predicted outcome) learned on a seeded learning part | independent held-out rows (`evaluation_fraction`, stratified by treatment level) | the value of the one learned policy; the interval conditions on it |
| `"cross_fitted_learning"` | learned on the other folds for each fold | each fold, with the policy that never saw it | selection-aware value of the learning procedure at `(K - 1) / K` of the data, not of one final policy |

A prespecified policy must be declared `policy_origin="prespecified"`. Declaring `policy_origin="learned_on_evaluation_rows"` refuses `policy_learned_on_evaluation_rows`. A policy chosen to fit the rows that score it has an inflated value. The refusal names `held_out` and `cross_fitted_learning` as the alternatives. The test suite shows the inflation. With no treatment effect and 29 noise covariates on 300 rows, the in-sample greedy plug-in value is biased upward. The cross-fitted value is not.

### Estimator and assumptions

For each split, the training rows fit a multinomial-logit propensity `e_a(Z) = P(T = a | Z)` and a per-action outcome regression `m_a(Z) = E[Y | T = a, Z]`. A unit scored under policy action `pi(Z)` contributes `m_pi(Z) + 1{T = pi(Z)} (Y - m_pi(Z)) / e_pi(Z)`. The policy value is the mean of those scores, with standard error equal to their standard deviation divided by the square root of the number of scored rows.

The same scores give the value of assigning every unit to each declared action. With `reference=`, they also give the paired gain of the policy over the chosen action.

Identification needs conditional exchangeability given the `adjust` columns. You own those columns. No graph is checked. Identification also needs positivity of every declared action, consistency and no interference. The estimate is consistent if either the propensity or the outcome models are. `known_propensity=[0.5, 0.5]` declares the assignment probabilities of a randomized design and replaces the fitted propensity model. Pass one probability per support action, or one column per action. The report states `propensity_source`. The positivity floor `min_propensity` (default 0.01) applies to every declared action at every scored row.

### Refusals

Each refusal is a `CausalUnsupportedError` carrying `reason_code` and `detail`; the codes are described under [other registered refusal codes](../reference/refusal-codes.md#other-registered-refusal-codes).

| Reason code | Detail | When |
|---|---|---|
| `positivity_violated` | `policy_value.action_outside_support` | The policy takes an action outside the declared support; the action is named. |
| `positivity_violated` | `policy_value.action_propensity_below_floor` | A declared action's propensity falls below the floor at a scored row. |
| `policy_learned_on_evaluation_rows` | `policy_value.policy_learned_on_evaluation_rows` | The policy is declared learned on the scoring rows. |
| `treatment_level_undeclared` | `policy_value.undeclared_level` | An observed treatment outside the support. |
| `arm_not_populated` | `policy_value.action_not_populated`, `.training_split_missing_action`, `.sparse_action` | An action has no rows, or a training split has none or too few. |
| `required_option_missing` | `policy_value.support_missing`, `.objective_missing`, `.evaluation_missing`, `.policy_actions_missing`, `.policy_origin_missing`, `.evaluation_fraction_missing` | A declaration without a default is absent. |
| `invalid_argument` | `policy_value.invalid_*`, `.invalid_known_propensity`, `.reference_outside_support`, `.too_few_*` | Malformed support, reference, fraction, folds, floor or columns. |

### What the standard errors support

They are influence-function standard errors labelled `calibration == "not_measured"`. No interval is produced. No coverage claim is made. For `cross_fitted_learning` the standard error pools the scores of all folds and treats the fold policies as fixed. That is reasonable when the learned policy stabilises across folds (the cross-fitting argument of Athey and Wager, 2021; Zhou, Athey and Wager, 2023), as a low-dimensional parametric rule does at moderate sample sizes. When the rule changes materially between folds the standard error is approximate. No correction is applied. The learned policy class is the greedy rule over per-action linear outcome models. It is not an optimal policy search. This analysis creates no support-matrix support.

## Evaluate a fixed policy under randomized assignment

Declare `policy.PolicyValue` and pass it to `analyze(data, query=...)`. Read `value.policy_value`. It evaluates fixed binary recommendations with randomized assignment propensities and supplied outcome predictions. `mu0` is the predicted outcome of each row under control. `mu1` is the predicted outcome under treatment.

```python
import antecedent as ant
from antecedent import policy
from antecedent.outcomes import require_success

query = policy.PolicyValue(
    "y",
    assigned,                               # one bool per row: the randomized action
    0.5,                                    # P(assigned), a scalar or one value per row
    policy.BinaryPolicy(recommended),       # one bool per row
    subject_ids,                            # evaluation subject IDs
    mu0=predicted_control,
    mu1=predicted_treated,
    training_subject_ids=training_ids,      # or fold_ids= with prediction_excluded_fold_ids=
)
result = require_success(ant.analyze({"y": outcome}, query=query)).policy_value
result.policy_value, result.policy_value_standard_error
result.incremental_value, result.incremental_value_standard_error
```

For each row it combines the predicted potential outcome under the recommendation with the inverse-propensity weighted residual for the observed randomized action. It reports policy, reference and incremental values, net costs, and row-score standard errors for all three.

Provide unique evaluation subject IDs. Provide one of two ownership contracts. Training subject IDs must be disjoint from evaluation subjects. Or fold IDs must match the fold excluded when each row's predictions and recommendation were produced. These checks validate only the supplied metadata. They do not inspect model training records. Randomization propensities must be strictly between zero and one. The standard errors assume independent evaluation subjects. They condition on the supplied nuisance predictions and policy. No clustered standard error or calibrated interval is claimed.

The query evaluates a precomputed policy. It does not train it. Identification requires the declared randomized assignment, consistency and no interference. It creates no support-matrix support. When propensities are unknown, or the policy may have been learned from the same rows, use the observational analysis above.

The example [`policy_value_evaluation.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/policy_value_evaluation.py) scores a fixed policy under known propensities with the inverse-propensity form. Declare `policy.PolicyValue` without `mu0` and `mu1`, and pass `estimator="randomized.ipw_policy_net"` to `analyze`. It needs no outcome predictions. It reports a point value only.

## Conditional dose-response at chosen doses

Call `policy.ConditionalDoseResponse` through `analyze(data, query=...)`. Read `value.continuous_dose_response`. It estimates response levels at dose targets you specify within baseline groups you supply. The estimator uses an Epanechnikov kernel, 0.75(1 - u²), centered at each target, and inverse supplied density weights. It reports a Hajek local mean. You provide the continuous-dose density evaluated at each observed dose. Declare whether that density is known or externally estimated.

```python
import antecedent as ant
from antecedent.outcomes import require_success

query = ant.policy.ConditionalDoseResponse(
    outcome="outcome",
    dose="dose",
    baseline_group="group",            # labels measured before treatment
    dose_density="density",            # density of the dose at each row's observed dose
    target_doses=[0.3, 0.5, 0.7],
    bandwidth=0.2,                     # kernel half-width, in dose units
    density_provenance="known",        # or "externally_estimated"
)
result = require_success(ant.analyze(data, query=query, refute="none"))
for point in result.continuous_dose_response.points:
    print(point.baseline_group, point.target_dose, point.response, point.local_rows)
```

All four names are columns of `data`. `min_local_support` (default 3) is the fewest rows a group must have inside the window around a target.

Each group and target result reports local row count, effective sample size, minimum local density, maximum normalized weight and descriptive local outcome spread. The call refuses targets without the configured minimum local rows. It rejects non-positive densities. Bandwidth sets the local window. The call fits no outcome or density model.

Identification requires conditional exchangeability given the supplied baseline groups, consistency, no interference, a correct density, and adequate continuous-dose overlap at each target. The result is point-only. The local outcome spread is not a standard error. It describes a conditional dose-response curve. It does not select or evaluate a learned continuous-dose policy. For the unconditional response over a dose grid, see [Causal responses](../causal-responses.md).

The same query can instead score fixed group-dose rules. Pass `policy_doses` and `reference_doses` together, one dose per baseline group. Read `continuous_dose_response.fixed_policy` for the kernel-smoothed policy, reference and incremental values. Their 95% intervals are `None` unless the conditions in the [capability inventory](../capabilities.md) hold.

## Pointwise CATE at a covariate profile

In Rust, call `DrLearner::fit_pointwise_profiles`. It is a deliberately narrow analysis for an unpenalized linear final stage. Each profile lists every adjustment variable in the order stored by the prepared problem. A profile is accepted only when the complete covariate tuple appears exactly among retained observations in both treatment arms and every matching row passes the configured propensity clip. Profiles outside this empirical joint support are refused. The call does not extrapolate or infer support from coordinate-wise ranges. That makes it useful for categorical or otherwise repeated covariate profiles. Continuous profiles with no exactly repeated tuple are refused.

The estimand is the best linear projection of the CATE onto the adjustment variables (Semenova and Chernozhukov), evaluated at the profile. It equals the true pointwise CATE only under a correctly specified linear or saturated final stage. The estimate is the linear prediction of the cross-fitted doubly robust score. Its standard error is the HC0 sandwich at that profile from the same score fit. The `lower_95` and `upper_95` fields are pointwise normal-approximation bounds. They are uncalibrated. No coverage record is attached. They do not give simultaneous coverage across profiles.

The call is on `antecedent_estimate::DrLearner`. Python has no binding for it. A Python result exposes rowwise `result.estimate.cate` and `cate_se` instead. Those are not profile intervals. The rowwise `EffectEstimate.heterogeneity` outputs and forest leaf dispersion must not be substituted for the profile result.

## Related

- A unit-level counterfactual effect is a different estimand; read its per-unit intervals and support flags in [Read counterfactual unit effects](../python-options.md#read-counterfactual-unit-effects).
- Compare several average effects with simultaneous (max-t) intervals and BH/BY-adjusted p-values in [Estimate a family of average effects](../python-options.md#estimate-a-family-of-average-effects).
- [Learner-backed estimation with DML scores](dml-scores.md)
- [Estimate an effect when treatment has several levels](treatment-levels.md) for contrasts between levels rather than the value of a rule.
- [Split an effect into latent classes](mediation-and-latent-classes.md) when the variation is by unobserved groups.
- [`econml_cate_handoff.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/econml_cate_handoff.py) compares adjusted average effects with EconML CATE predictions (optional dependency).
