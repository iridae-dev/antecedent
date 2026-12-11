# Estimate effects of repeated decisions and whole treatment regimes

A treatment decision can affect an outcome later, and a sequence of decisions can have a different effect from any one decision in isolation. This guide uses data with one row per unit and period to study excursions in micro-randomized or sequentially randomized trials, observational decisions modeled on measured history, static regimes for continuous outcomes, and survival under always-treat versus never-treat.

Call `antecedent.temporal_designs.estimate_temporal_design`. `antecedent.analyze` takes the same designs as typed queries. In Rust, call `CausalQuery::TemporalDesign`. Where the experimenter recorded the assignment law, the recorded law identifies the target by design. Regime survival reads observational data under declared sequential exchangeability. The observational excursion does too. The observational regime contrast does too. No graph is involved. None of these calls has a cell in the graph-indexed [support matrix](../support-matrix.md). Support is stated per row of the graphless matrix (see [When a fit is supported](#when-a-fit-is-supported)).

## Typed queries

`antecedent.analyze(table, query=...)` and `antecedent.prepare(table, query=...)` take the same
designs as typed queries that name columns of the table:

```python
import antecedent
from antecedent.temporal_designs import TwoArmExcursion

result = antecedent.analyze(
    table, query=TwoArmExcursion("y", "unit", "period", assignment="a", probability="p", lag=1)
)
result.value.temporal_design  # TemporalDesignEstimate
```

These queries take `quantile_level=` where the design reads it. They take
`misclassification=OutcomeMisclassification(...)` where the design reads it. The queries are:

- `TwoArmExcursion`
- `MultiArmExcursion` (one probability column per arm)
- `FactorialExcursion`
- `InterferenceExcursion`
- `DoseExcursion`, with target `SmoothedDoseCurve`, `SmoothedDoseContrast`, or `LocalQuadraticDoseGrid`
- `RegimeSurvivalContrast`

The answer is structured. A fit its support row does not admit is
`unsupported_temporal_design_<uncertainty>`. A fit its support row admits is
`supported_temporal_design_<uncertainty>`. `load(result.export())` reads back an equal
`temporal_design`. `TemporalDesignEstimate.bootstrap_standard_error` is the whole-procedure
bootstrap standard deviation. It is set when the call resampled with `bootstrap=`.
`posterior_standard_deviation` is set for a Bayesian result. A rebound table must repeat the
units, the periods, and the recorded assignment law.

No example script in `examples/` covers these designs; the code blocks on this page are the
starting point.

### When a fit is supported

The [graphless support matrix](../graphless-support-matrix.md) has frequentist and Bayesian rows for sequentially randomized designs and regime survival, including two-arm, multi-arm, categorical, factorial and interference designs, three dose targets and the median. A fit meeting a row's thresholds states that row. In Python, read `TemporalDesignEstimate.supported`; in Rust, call `StudyResult::states_section_row()`. The diagnostic is `estimate.temporal_design.graphless_support`.

Each row states the smallest numbers of independent sequences and decisions, and the smallest assignment probability, at which it was measured. A posterior or bootstrap row also specifies the measured number of draws or replicates. Scope matters: the quantile row is for the median, the local-quadratic row is for the level with a declared zero curvature bound, and the survival row covers horizons of at most three periods.

A row's coverage measurement applies to its named coordinate. A published simultaneous band, Holm-adjusted p-values or another coordinate does not inherit that measurement. The guide's other fits, including both observational designs, execute as unsupported structured answers. Read the calibration status carried by each interval and posterior in `TemporalDesignEstimate.calibration`.

## The excursion target

At each decision period `t` a unit's treatment is drawn from a law the experimenter records.
That law is the probability of the realized assignment given the unit's history. For a
continuous dose it is the density. The target pairs the decision with the same unit's outcome
`lag` periods later, `Y_{t+lag}`. It contrasts assigning one arm with another *at `t`*. Every
earlier and later assignment follows the design. This is the causal excursion effect of
micro-randomized trials (Boruvka et al. 2018, doi:10.1080/01621459.2017.1305274). Carryover is
inside the target. That is what separates it from the switchback direct effect. The switchback
call assumes no carryover. Decisions whose outcome period lies past the unit's follow-up are
left unpaired and counted. The target is identified because each assignment is drawn with a
recorded probability given the unit's history. That probability is at least `min_probability`
(default 0.05). Consistency is declared. No interference between units is declared, outside the
interference design's clusters.

| Design (`design=`) | Coordinates | Frequentist | Bayesian |
| --- | --- | --- | --- |
| `two_arm` | excursion effect, arm means | cluster-robust normal interval | Bayesian bootstrap over units |
| `multi_arm` | contrasts against the reference arm, arm means | plus a sup-t band and Holm family over the contrasts | same |
| `multi_arm` with `categorical` (and `ordered`) | reference contrasts as one Holm family, adjacent steps when ordered | same | same |
| `factorial` | both main effects (averaged over the other factor) and the interaction, cell means | plus a band and Holm family | same |
| `interference` | direct, spillover and total effects of own assignment and any treated peer of the interference cluster in the same period | clusters are the interference clusters | same |
| `dose` (`smoothed_contrast`) | kernel-smoothed contrast of two doses; the bandwidth is part of the target | inverse-density kernel scores | same |
| `dose` (`smoothed_curve`) | kernel-smoothed response on a grid | plus a sup-t band | same |
| `dose` (`local_quadratic`) | local-quadratic level or derivative of the dose response | bias-aware interval and band under a declared `curvature_bound` | posterior of the bandwidth projection; the bias bound is reported beside it |
| `two_arm` with `quantile_level` | quantile of the outcome law under the excursion, per arm, and its difference | whole-procedure cluster bootstrap (`bootstrap=` at least 99) | Bayesian bootstrap over units |
| `regime_survival` | survival at `horizon` under always-treat and never-treat, and the difference | parametric g-formula (pooled logistic hazard, Gaussian confounder transition); the subject bootstrap refits both models (`bootstrap=` at least 99) | joint-likelihood parametric g-formula |
| `observational_excursion` | the excursion effect and arm means of an observed decision with no recorded assignment law | pooled logistic assignment model on the `history` columns; the unit bootstrap refits it in every replicate (`bootstrap=` at least 99) | weighted-likelihood bootstrap: Dirichlet unit weights, the assignment model refitted per draw |
| `observational_regime` | mean end-of-follow-up outcome under an active and a reference whole treatment path, and their difference, under time-varying confounding | unit bootstrap refitting every per-period treatment model and outcome regression (`bootstrap=` at least 99) | weighted-likelihood bootstrap: Dirichlet unit weights, every model refitted per draw |

The arm and dose estimators are ratios of Horvitz-Thompson scores summed within independent
units. Serial dependence inside a unit is unrestricted. The Bayesian counterpart reweights
whole units with Dirichlet weights. That is a vanishing-concentration Dirichlet-process
posterior. It re-evaluates the same functional. It holds the recorded assignment law fixed.
The prior supplies no identifying premise.

### The temporal quantile target

`quantile_level=tau` asks for the `tau`-quantile of `Y_{t+lag}(a)` pooled over decisions. That
is the outcome law a randomly chosen decision would see if arm `a` were assigned at it and the
design were followed otherwise. It is estimated by inverting Hajek-weighted distribution
functions. It is not a quantile of unit-level effects. No randomized design identifies that
quantile.

### Dose grids and smoothing bias

A local-quadratic grid estimates `m(d)` with a smoothing bias that is not part of the target.
Declare a bound `M` on `|m'''|` with `curvature_bound`. The exact worst-case bias of the
linear smoother at each dose is `M/6 * sum |l_p| |D_p - d|^3`. That bias enters the interval.
The critical value is the folded-normal critical value of Armstrong and Kolesar,
doi:10.3982/QE1199. The same bias is added to the band half-width. Without a bound the
frequentist grid is refused (`required_option_missing`). The next attempt is the smoothed
curve, whose bandwidth is part of the estimand. The same construction is available for the
static randomized-dose grid. In Rust, call
`antecedent_estimate::dose_grid_functional::estimate_dose_grid_bias_aware`. The saved artifact
stores that result. In Python, call `antecedent.dose_grid.dose_functional(..., curvature_bound=M)`.

### Misclassified binary outcomes

`misclassification=(true_positive, false_negative, true_negative, false_positive)` corrects a
binary outcome recorded with non-differential error. It uses an independent validation sample.
Contrasts divide by the Youden index `se + sp - 1`. Arm means are shifted and divided. The
frequentist covariance adds the validation counts' delta-method contribution. The band is
dropped. The posterior draws `se` and `sp` from Beta posteriors per draw. A Youden index
below 0.1 is refused.

## The observational excursion

`ObservationalExcursion` keeps the excursion target of the sequentially randomized designs. It
changes only what identifies it. No assignment probability is recorded. The decision is modelled
on the measured decision-time `history` columns by a pooled logistic regression. Those columns
include lagged outcomes and earlier treatment. The contrast is the same Horvitz-Thompson ratio
with the fitted probability in place of the recorded one. Identification is sequential
exchangeability given `history`. It is positivity of both arms given `history`. A fitted
probability under `min_probability` is refused as `positivity_violated`. Consistency is
required. No interference between units is required. The history is declared. It is not
checked. A single-decision excursion with a known law does not substitute for it. This call is
the one that corrects confounding of the decision. The nuisance fit is inside every interval.
The interval carries the cost of estimating the assignment law. Read the result's `measurement`
before relying on coverage.

## Whole static regimes on a continuous outcome

`ObservationalRegimeContrast` answers what the mean end-of-follow-up outcome would be had every
subject followed this whole treatment path rather than that one, when past treatment shapes later
confounders. Subjects are observed in the same periods. In each period `k` the `confounders`
`L_k` are measured, then the 0/1 `treatment` `A_k` is taken. `outcome` is read once, at each
subject's last period. `active` and `reference` are paths, one action per period. Any static
regime is expressible: always, never, switch on, switch off, and so on. A pooled regression of
the outcome on the final history does not identify the contrast. Earlier treatment moves the
later confounders. The estimators below do identify the contrast.

Identification requires sequential exchangeability: `Y^a` independent of `A_k` given
`L_0..L_k, A_0..A_{k-1}` in every period. That rules out an unmeasured time-varying confounder
of a later treatment and the outcome. It requires sequential positivity of the path actions.
Every fitted action probability is held to `min_probability`. A violation is refused as
`positivity_violated`. It requires consistency. It requires no interference between subjects.
It requires complete follow-up. These are declared. They are not checked. Loss to follow-up is
not modelled. Use regime survival for censored event times.

`method` selects the estimator. `g_formula` runs iterated conditional expectations. From the
last period back, the pseudo-outcome is regressed on the history, the period's treatment, and
its interaction with the period's confounders. The prediction with the period's action set to
the path becomes the next pseudo-outcome. `inverse_probability_weighting` is the saturated
marginal structural model of each path. Subjects who followed the path are weighted by the
inverse of the product of their fitted action probabilities. There is one logistic model per
period on the history. The mean is the weight-normalized outcome. `doubly_robust` is the
default. It is the recursive augmented estimator. It corrects each period's regression
prediction by the weighted residual of the next. It is consistent when either the outcome
regressions or the treatment models are right. Every nuisance model is inside the interval.
The frequentist interval refits all of them in each unit-bootstrap replicate. The Bayesian
posterior refits them under Dirichlet unit weights in each draw. The treatment models use a
Gaussian coefficient prior. The prior supplies no identifying premise.

## Regime survival

Rows for each subject run `0, 1, 2, ...` while at risk. In each period, confounders are recorded first, then treatment, followed by either censoring (`censored = 1`, event unobserved) or the event. The target is `S_1(K) - S_0(K)`. The analysis declares sequential exchangeability of treatment and censoring given measured history, positivity for both regimes with floor `min_probability`, and consistency. It does not check those premises.

The Frequentist estimate is a plug-in parametric g-formula. Maximum likelihood fits a pooled logistic hazard on uncensored person-periods and a Gaussian linear confounder transition. Each subject's baseline confounders are carried forward under each regime on shared fixed random paths, and fitted hazards are multiplied out. A subject bootstrap refits both models in each replicate and uses a percentile interval; the treatment model is fitted only to enforce the regime-probability floor.

The Bayesian posterior factorizes the trajectory likelihood into a conjugate Gaussian confounder transition and Laplace pooled-logistic laws for treatment, censoring and hazard. It evaluates the parametric g-formula per draw with common random numbers across regimes. Treatment and censoring posteriors report the share of draws below the positivity floor.

## Check whether a mechanism changed, and roll fitted dynamics forward

Two standalone queries read the fitted dynamics of a series with lagged edges, without a typed design. Neither has a row in the support matrix. Read them as model-conditional diagnostics and projections. They live in `antecedent.temporal_model`. They take column names, the columns, and the lagged edges `(cause, lag, effect, 0)`.

`detect_mechanism_change` asks whether the mechanism of a target changed between two row ranges of one series. The simulated series below shifts the intercept of `y` by 5.0 halfway through, so the answer is known.

```python
import numpy as np
from antecedent.temporal_model import detect_mechanism_change, rollout_dynamics

EDGES = [("x", 1, "y", 0)]
n = 300
rng = np.random.default_rng(4)
x = np.zeros(n)
y = np.zeros(n)
for t in range(1, n):
    x[t] = 0.5 * x[t - 1] + rng.normal()
    y[t] = (1.0 if t < n // 2 else 6.0) + 2.0 * x[t - 1] + rng.normal()
names, cols = ["x", "y"], [x, y]

(found,) = detect_mechanism_change(
    names, cols, EDGES, ["y"], (0, 150), (150, 300), test="likelihood_ratio"
)
found.changed, found.p_value, found.method
```

The null law is a circular-block permutation of the residuals. The series' serial dependence stays inside a block. `found.method` names it. `test=` selects one of these:

- `"likelihood_ratio"`
- `"mean_difference"`
- `"kernel_two_sample"`
- `"classifier_two_sample"`
- `"change_point"`

For a probability instead of a p-value, pass `posterior_draws=` together with a `change_prior` you declare. The prior is never assumed. Omitting it is refused. The result then has `posterior_probability`. It has no `p_value`.

`rollout_dynamics` rolls the fitted dynamics forward from the last rows of the series under scheduled interventions and returns the per-step mean of every variable:

```python
hold = [{"variable": "x", "value": 1.0, "from": 0, "until": 3}]
rolled = rollout_dynamics(names, cols, EDGES, n_steps=4, interventions=hold)
rolled.mean(2, "y")   # close to 3.0: y = 1 + 2 * x at the previous step
uncertain = rollout_dynamics(
    names, cols, EDGES, n_steps=4, interventions=hold, posterior_draws=10
)
uncertain.uncertainty.names, uncertain.uncertainty.sd
```

`posterior_draws` adds `rolled.uncertainty`. That option is a block-weight posterior. `bootstrap_replicates` adds the same field. That option is a circular-block bootstrap. The field is the spread over refits of the dynamics for the step means. In the `path.step[..]` quantities it is one simulated path per refit. A path's summaries are the predictive law of a path. They add the fitted innovation noise to the refit uncertainty. They are much wider than the step-mean summaries. The rollout is the fitted model's projection under the interventions you schedule. It is not an identified effect of those interventions.

## Follow only the treatment links you chose

A treatment can change the first step, the second step, and the outcome directly. Give Antecedent the time-ordered graph. Name the treatment links you want to switch on. The other links keep their reference settings. The call fits the declared equations on source rows. It evaluates the selected contrast on target baseline rows.

In the synthetic example, treatment adds one unit to the first step. The second step doubles that unit. Activating only the first link therefore changes the outcome by two. Activating the remaining treatment links changes it by seven. The example checks both answers. It tests that an artifact for one link selection cannot be replayed as the other.

Run `cargo run -p antecedent --example transport_selected_path`.

[Read the complete Rust example](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/rust/transport_selected_path.rs).

## What is refused, and the remedy

Each code is described with its remedies in [refusal codes](../reference/refusal-codes.md).

| Refused request | Reason code | Remedy |
| --- | --- | --- |
| A realized assignment probability below `min_probability` | `positivity_violated` | A design whose arms keep the floor at every decision, or a lower floor |
| An arm, cell or exposure no paired decision realized | `arm_not_populated` | More units or periods, or probabilities away from the boundary |
| `bootstrap=` on a design whose interval is analytic, or under Bayesian inference | `option_not_applicable` | Omit it; only the quantile functional, frequentist regime survival, the frequentist observational excursion and the frequentist observational regime contrast resample |
| The quantile functional, regime survival, the observational excursion or the observational regime contrast without `bootstrap=` of at least 99 | `required_option_missing` | Set `bootstrap=99` or more |
| A regime contrast with identical paths, paths of different length or of a length other than the number of periods, a nonzero lag, a repeated column, or subjects observed in different periods | `invalid_argument` | Name two different paths with one action per period, keep `lag=0`, and give every subject the same periods |
| A regime whose actions the fitted history does not support (a fitted probability under `min_probability`, or no subject following a path) | `positivity_violated` / `arm_not_populated` | A path the data support, fewer or better-scaled confounders, or a lower floor |
| A local-quadratic grid without `curvature_bound` | `required_option_missing` | Declare the bound, or use `smoothed_curve` |
| A dose outside the observed range, or with local effective sample size below 10 | `not_supported` | A wider bandwidth or a dose inside the supported range |
| An interference decision with no other cluster member that period | `invalid_argument` | Record every member of the cluster each period |
| A Youden index below 0.1 | `route_not_supported` | A more accurate measurement or a larger validation sample |
| An observational excursion with no history column, a treatment not coded 0/1, or a history column equal to the outcome or treatment | `invalid_argument` | Name the decision-time covariates, code the treatment 0/1, and keep the columns distinct |
| A static switchback | n/a | Switchback assignment is a sequence of periods; there is no static switchback. Use the graphless switchback route or this design |

## Related

- [Evaluate a treatment regime over several periods](designs/sequential-regimes.md) when you supply your own conditional predictions and probabilities.
- [Estimate a treatment effect on time to an event](designs/survival-outcomes.md) for static randomized survival.
- [Analyze a randomized or factorial experiment](designs/randomized-experiments.md) for single-decision designs.
- [Plan power and sample size](power-and-sample-size.md) for switchback and sequential plans.

## Prepare timestamped observations

`antecedent.temporal_panel.prepare_panel` arranges a bounded set of timestamped
records before any analysis. Declare each unit-period's eligibility, available
integer or string actions of a consistent type, decision instant and outcome window;
attach uniquely identified assignment, delivery, pretreatment covariate, named outcome
and censoring events. All times use the same caller-declared integer scale and the snapshot has an inclusive
cutoff. Assignments occur at the decision instant, covariates strictly before it,
and delivery and outcomes strictly after it within the declared window. Events
after the cutoff, ambiguous duplicates and a delivery tied with an outcome are
refused. An absent assignment, absent delivery and an absent outcome remain
unknown; a recorded failed delivery is `False`, distinct from the assigned action. A delivery event requires a prior assignment; it may describe
any action. For each named outcome, `row.outcome_status(name)` distinguishes observed,
censored, pending and unobserved values. `pending` means only that the declared
window remains open; it does not predict whether an event will arrive. No causal
claim is created.

```python
from antecedent.temporal_panel import Event, Opportunity, prepare_panel
from antecedent.regimes import LongitudinalRegime

opportunities = [Opportunity(u, 0, 10, 20, True, (0, 1)) for u in ("a", "b")]
events = [
    Event("ax", "a", 0, 9, "covariate", 2.0, "baseline"),
    Event("aa", "a", 0, 10, "assignment", 1, probability_one=0.5),
    Event("ad", "a", 0, 11, "delivery", False),
    Event("ay", "a", 0, 20, "outcome", 4.0, "response"),
    Event("bx", "b", 0, 9, "covariate", 1.0, "baseline"),
    Event("ba", "b", 0, 10, "assignment", 0, probability_one=0.5),
    Event("by", "b", 0, 20, "outcome", 2.0, "response"),
]
panel = prepare_panel(opportunities, events, source_snapshot="snapshot-1", time_origin=0, cutoff=20)

# Bound numeric study input: the compiler retains its preparation lineage.
study_table = panel.study_table(0, "response", covariates=("baseline",))

# A conventional bare-column projection is useful elsewhere but is unbound.
columns = panel.study_columns(0, "response", covariates=("baseline",))

# The same records as complete histories for a declared longitudinal query.
inputs = panel.longitudinal_inputs("response")
query = LongitudinalRegime(
    outcome="response", treatment_history=inputs.treatment_history,
    actions=[True], treatment_probabilities=inputs.treatment_probabilities,
    subject_ids=inputs.subject_ids,
)
```

`study_table` can be passed to an ordinary study with its own graph, query and
assumptions. Its native-checked cells and preparation declaration are bound to the
compiled data snapshot and retained in the result. The generic lineage is
caller-attested; this does not authenticate the named source. `columns` and `inputs`
are conventional, unbound projections. The bound table can also be supplied to a
`LongitudinalRegime` query: native compilation checks the subject IDs, binary
assignments and assignment probabilities against the event-derived complete
histories, and checks the named terminal outcome. Complete histories carry
censoring probabilities of one. Survival and sequential-contrast queries bind through
their own prepared tables (below); other temporal query families remain refused until
their supplied histories can be checked. A mismatch refuses. A fitted g-formula baseline must have been observed before each
subject's first decision, even if it is projected with a later period. These checks
do not validate separately supplied policy inputs, dynamic-rule implementation,
Q predictions or reward predictions, and do not establish that declared
probabilities were used in a randomized design. The tabular adapter selects units eligible in the
requested period and refuses missing selected values; the longitudinal adapter
requires complete balanced eligible histories. Neither fills missing values. The
recorded probability is the caller's conditional probability of action 1; it is
required only for the longitudinal adapter, and the adapter does not establish that
it was the actual randomization probability. The longitudinal adapter accepts only
0/1 integer assignments because that is the existing consumer's input; preparation
itself accepts categorical actions. Categorical
assignments remain labels in tabular output, so a downstream numeric treatment query
needs an explicit scientific coding. The resulting assignments describe intended
actions, not delivery. A host should choose the estimand and account for delivery
failure before interpreting a downstream result. `panel.identity` binds the
canonical declaration, raw event identities and values, source snapshot, origin
and cutoff; it authenticates none of them. The retained `panel.rows` and
`panel.events` can be inspected before choosing a downstream query.

### Survival follow-up and two-decision contrasts

`panel.survival_table(period, event)` projects the decision at `period` to the columns
`assignment`, `duration` and `event`. The duration runs from the decision to the named
outcome event, to a recorded censor event, or, with neither, to the earlier of the
window end and the cutoff; `event` is the outcome's positive integer cause code, zero
when censored. A `SurvivalOutcome` or `CompetingRisksOutcome` on that table must name
exactly those columns, use no delayed entry or conditional-censoring column, and keep
`tau` no later than the longest follow-up any unit actually records; otherwise compilation
refuses. Follow-up
never extends past the cutoff, and events after it are refused at preparation.
`panel.sequential_table(outcome, baseline=..., intermediate=...)` projects exactly two
decisions per unit to `first_assignment`, `second_assignment`, the terminal outcome,
baseline covariates observed before the first decision and intermediate covariates
observed between the decisions. A `SequentialContrast` on that table may name only
those covariates in those roles. Both tables retain the source snapshot and
preparation declaration in the data identity, so exported results replay and refuse a
changed preparation.

### Incomplete longitudinal histories

A longitudinal study can keep subjects whose follow-up ended or whose terminal outcome
is missing. Declare the caller's censoring model as a `retention` event at each
decision: the probability in `(0, 1]` that the unit stays observed through that
opportunity's window given its history before the decision (use 1 for a
declaration that censoring is ignorable). `panel.longitudinal_inputs(outcome)` then
returns `outcome_observed`, `observation_history` and `censoring_probabilities`
beside the histories, and `panel.longitudinal_table(outcome)` binds the table, with
a zero placeholder outcome for unobserved subjects that the query ignores. The
existing longitudinal regime route weights each followed, observed history by the
inverse of the product of its action and retention probabilities. Statuses stay
distinct: `outcome_status` separates observed, censored and unobserved outcomes (an
outcome whose window is still open at the cutoff refuses as pending), and
`action_status` separates a declared no action (assignment 0), a delivered
assignment, a failed delivery, an unrecorded delivery and a period after censoring.
Periods after censoring hold placeholders that no weight reads, and events recorded
after censoring refuse. The prepared binding includes digests of the retention
probabilities and observed flags, so a query that changes them refuses.

Refused without a declaration: censored or unobserved outcomes with no retention
events (informative censoring needs a declared model); retention missing at any
at-risk decision; irregular decision times or window ends, in an incomplete or
censored panel, without a `PeriodGrid` declaring nominal times and a tolerance
(complete histories need no grid); and eligibility that changes across a
unit's periods unless every ineligible opportunity declares
`eligibility_determined_at` no later than the unit's first decision. Such a unit
leaves the target population, listed in `excluded_units`, and the restriction is not
reweighted. The retention probabilities are inputs; the preparation does not fit or
test them.
