# Optimise history-dependent policies

A scheduled intervention fixes a value for each step in advance. An adaptive policy
chooses each step's action from what has been observed: the current value of a
variable, or a value several steps back. Antecedent searches a bounded family of
such rules and evaluates every candidate through a compatible causal response
model, so the best rule is compared with the best fixed schedule on the same draws.

Use it when you have a fitted temporal response model (for example a graphical causal model from
`antecedent.gcm.fit_gcm`) and want to know whether reacting to what you observe beats committing
to a schedule. The Python module is `antecedent.adaptive_policy`.

```python
from antecedent import adaptive_policy as ap

families = [
    ap.Schedule("schedule", steps=10, action_bounds=(0.0, 1.0)),
    ap.Threshold(
        "threshold", feature=0, action_bounds=(0.0, 1.0),
        features=[ap.Feature(variable="y", range=(-4.0, 4.0))],
    ),
]
model = ap.ModelSource(action="a", outcome="y", horizon=10, observed=["y"], target=0.0, quadratic=1.0)
result = ap.search_model(fitted, families, model, baseline=0)
result.standing.label            # "fitted_model_optimization"
result.selected_family           # best feasible family on the optimisation draws, or None
result.selection_optimism        # in-sample minus held-out value of the selected policy
result.contrasts                 # paired differences against the schedule baseline
```

The objective is the expected discounted sum of stage utilities over the horizon, by default
with stage utility `-(over * max(y - target, 0) + under * max(target - y, 0) + quadratic * (y -
target)^2 + action_linear * |a| + action_quadratic * a^2)`; `objective="lower_tail_mean"` with
`tail_alpha` scores the mean of the worst `tail_alpha` share of draws instead.

## Declare a family

A family names the features a rule may read, the rule's shape and a closed box for
each parameter. Every action is clipped into the family's action interval.

| Rule | Parameters |
| --- | --- |
| `Schedule` | one action per step (the fixed-schedule baseline) |
| `Threshold` | threshold, action below, action at or above |
| `Piecewise` | `k` ordered cut points and `k + 1` levels on one feature |
| `LinearFeedback` | `u = clip(a + b . features)` |
| `Tree` | thresholds and leaf actions of a complete tree of depth 1 to 3 |

The same parameter vector is available directly (`AdaptivePolicyFamily::action`) and
lowered to a value program (`AdaptivePolicyFamily::to_value_expr`) that a temporal
rollout executes as an assigned intervention. The two agree exactly. A rule may read
only variables the response source declares observed when the policy acts; reading
anything else is refused with `adaptive_policy_unobserved_feature`.

## Evaluate through the response model

`ModelPolicySource` rolls a fitted model out under the lowered policy, with one model
per parameter or posterior draw. Every policy meets the same parameter draws and the
same exogenous noise (common random numbers), so policy values and their paired
contrasts share draws. The optimisation and held-out splits use independent noise.
Any other simulator implements `PolicyRolloutSource`; in Python the response source is
an object with `rollout(family_id, theta, split)` (see
`antecedent.adaptive_policy`).

From Python, `adaptive_policy.search_model(fitted, families, ModelSource(...))` rolls a
fitted graphical causal model out directly. The policy decides every
`decision_interval` steps; at the steps in between the action holds its last realised
value, so the action variable is always assigned explicitly. Parameter uncertainty of the
fit is not propagated: the shared draws are the model's own noise.

## Constraints

Constraints are checked on rollout paths, never as an objective penalty:

- cumulative cost and cumulative exposure, each with a tolerated violation
  probability (zero is a hard constraint);
- per-step actions, checked on the realised actions of every draw.

Each constraint reports its violations, the observed violation rate, a Wilson 95%
upper bound on the violation probability (an approximation, not a guarantee) and the
largest observed value. A hard constraint is satisfied at the observed rate only; a
finite sample never certifies a zero violation probability. If no policy satisfies the
constraints the result carries no selected family and says so.

## Search and its record

The search is derivative-free: a seeded elite-refit evolution strategy over the
parameter box, followed by a coordinate pattern polish. It has a fixed evaluation
budget, retains every proposal (failed source evaluations stay visible), is admitted
against the memory limit and honours cancellation. Exhausting the evaluation budget
before convergence returns an incomplete result, never a silent best-so-far. A
`record_identity` digests the problem and every proposal and value; re-running with the
same seed and source reproduces it exactly.

## What the result means

The result is a **fitted-model optimisation**: the best policy found inside the fitted
response model, conditional on its assumptions. It is labelled an **identified policy
effect** only when you request that label and the response source states an
identification basis for the policy; otherwise the request is refused with
`adaptive_policy_identification_unsupported`. The label does not strengthen because the
fit is good.

The selected policy is chosen on the optimisation draws, so its in-sample value is
optimistic. The held-out value is computed on independent draws or held-out units that
selection never touched, and the difference is reported as `selection_optimism`. When the
study design supplies neither, `held_out="required"` refuses
(`adaptive_policy_heldout_unsupported`) and `held_out="preferred"` flags the result.

The three refusal codes are described under [other registered refusal codes](reference/refusal-codes.md#other-registered-refusal-codes).

## Policies when responses depend on others

A policy over clustered or networked units cannot be valued from each unit's own treatment
when a unit's outcome also depends on how its neighbours are treated.
`antecedent.interference.evaluate_dependent_policies` values and ranks policies under a
declared exposure-response and decides among them through an ordinary decision contract.

Declare, for every evaluation:

* `data`, a table with the outcome, 0/1 treatment and cluster columns (`outcome`, `treatment`
  and `clusters` name them, or give the values row by row).
* `clusters`, one label per unit, and `network`: `"within_cluster"` (every other cluster
  member is a neighbour) or a sequence of `NetworkEdge(source, target)`. An edge may not leave
  its cluster, so resampling clusters never cuts the network.
* `exposure`: `NeighborCount()` or `NeighborFraction()` of treated neighbours, the mappings
  interference queries use. `WeightedNeighborExposure` and weighted edges are refused
  (`dependent_policy.invalid_declaration`): the exposure law is the exact Poisson-binomial law
  of an unweighted neighbour count.
* `dependence`: `"network_dependent"` or `"no_interference"`, and a `response_model`
  consistent with it: `"exposure_cells"` (mean outcome in each observed own-treatment and
  exposure cell), `"linear_exposure"` (a line in exposure within each own-treatment arm), or
  `"no_interference"` (own treatment only). `min_cell_units` is the smallest weighted number
  of units a cell (or, for the line, an own-treatment arm) needs to be supported.
* `policies`: for each name, the probability each unit is treated (zero and one are
  deterministic), and an `ignorability_assumption` stating why observed exposures are
  independent of potential outcomes given the cell.

A policy's exposure law for a unit is exact: the number of treated neighbours is
Poisson-binomial in the neighbours' probabilities, so the value is the mean over units of the
fitted response weighted by that law. Uncertainty resamples whole clusters, refits the
response and re-evaluates every policy on the same resample, which gives an aligned law that
the ordinary contract decision reads (expected utilities are bootstrap means). Each value reports a 95% percentile cluster-bootstrap interval, a resampling summary; the result itself makes no calibration claim. A resample that leaves a policy
unsupported is dropped for every policy, counted in `dropped_resamples` and bound into the law's identity; more
than 5% dropped refuses. The retained
receipt binds the exposure mapping, the cluster and neighbourhood declaration, the response
model, the rows, the policies and the contract; `consume_dependent_policy_evaluation` replays
all of them from independently retained identities and refuses a changed declaration.

The evaluation is refused when:

* the clusters or the neighbourhood are not declared
  (`dependent_policy.undeclared_cluster_structure`, `dependent_policy.undeclared_network_structure`);
* resampling is requested per unit while clusters are declared
  (`dependent_policy.unit_resampling_under_clustering`);
* a no-interference model is used for responses declared network-dependent
  (`dependent_policy.no_interference_model_for_network_response`), since it would rank
  policies by their own-treatment contrast alone and can reverse the ranking;
* a policy gives positive probability to an own treatment and exposure that no observed cell
  supports, or a linear response is asked outside the exposure range observed in its arm
  (`dependent_policy.exposure_outside_support`), including when more than 5% of cluster
  resamples leave a policy unsupported;
* an edge leaves its cluster (`dependent_policy.edge_crosses_clusters`).

The identification premise is the declared ignorability assumption; it is not verified, and the
bootstrap law carries no measured calibration claim.
The [conformance case](../python/tests/test_dependent_policy_evaluation.py) checks values against
brute-force enumeration of every cluster assignment, the standard error against an
independent cluster bootstrap, and shows the no-interference ranking reversing the truth.

## Independent reference

`assurance/verification/conformance/design/adaptive_policy_search/reference.py` derives two closed forms and
checks them against its own Monte Carlo: the treat-above-a-threshold optimum for a
stationary Gaussian state (the best fixed schedule treats never), and the linear-quadratic
Riccati feedback optimum against the best open-loop schedule.
