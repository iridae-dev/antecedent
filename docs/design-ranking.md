# Rank further studies by what they would resolve

Choose which study to run next by comparing candidate studies on what each would add: the chance that a query becomes identified, or the value of the information for a decision you declare, net of cost. `antecedent.design` is one package with one entry point, `rank_designs`, and one
result, `DesignRankingResult`. The result's `basis` says what its order means, and
different objectives answer different questions and are never mixed in one result.

```text
design.rank_designs(
    candidates, *, objective=None, decision=None, prior=None,
    signal=None, cost_map=None, ...
)
```

| `basis` | You supplied | Candidates are | Ranked by |
| --- | --- | --- | --- |
| `"identification"` | `prior=StructurePrior(...)`, no `decision` | plans: `Measurement`, `Experiment`, `Environment`, `Sampling` | the gain in the probability that a query becomes identified |
| `"evsi"` | `decision=DesignDecision(...)`, no cost map | `Candidate` studies | expected value of sample information, costs reported separately |
| `"net_value"` | `decision=` and `cost_map=` | `Candidate` studies | EVSI net of study cost under the cost map |
| `"structural_sufficiency_cost"` | `StructuralCandidate` declarations | structural declarations | caller-declared sufficiency, cost units, budget, id |
| `"graph_entropy"` | `objective=GraphEntropy()`, `prior=` | plans | heuristic graph-channel entropy reduction |
| `"effect_width"` | `objective=EffectWidth(...)` | plans | signed linear-model treatment standard-error reduction |
| `"model_distinction"` | `objective=ModelDistinction(...)` | plans | reliability-scaled pairwise log-likelihood-gap heuristic |
| `"decision_regret"` | `objective=DecisionRegret(...)` | plans | preposterior EVSI using a callable utility |

Claim labels: every value is **point-only**. A Monte Carlo value (when a signal has
no exact integral) is a `monte_carlo_estimate` with no coverage claim. The Monte
Carlo error, `rank_uncertain` and the whole ranking's `calibration == "not_measured"`
are diagnostics, not supported intervals. A ranking recommends an action; it does
not run it.

A candidate's sample size can come from a plan: `design.plan_experiment` (see
[power and sample size](guides/power-and-sample-size.md)) solves the size of a randomized
design for a target power, assurance or posterior precision, and the plan's
`sampling_plan()` or `experiment_plan(targets)` is a plan for `rank_designs` whose sample
budget is that planned size. In Rust, `PlanningResult::sampling_candidate`,
`experiment_candidate` and `future_data` give the `CandidateDesign` for `rank_designs_bound`
and the future data of a value-of-information evaluation.

`rank_structural` is a view of `rank_designs` for structural
declarations (see the end of this page).

A `DesignDecision.from_contract(...)` retains the full selected `ScientificQuantity` as
`state`. Every candidate signal must name that same state (including population, horizon,
regime, units, and functional). The native ranking and evidence-plan paths refuse a mismatch.
The decision coordinate is retained in new ranking artifacts and checked again on consumption.
Explicit older `DesignDecision` declarations may omit `state` and remain unbound. External
providers may use `SignalSpec.fingerprint(candidate_id, sample_size)` before requesting a law,
then declare `attested_request_fingerprint`, `attested_state`, and `attested_observation` on
`ExternalSignal`. Antecedent checks supplied attestations against the signal request and
retains the supplier's trust standing.
Pass `SignalSpec.to_dict()` alongside the candidate identity, sample size and retained
fingerprint when requesting a signal from another process. The recipient can reopen the
declaration with `SignalSpec.from_dict(...)` and check its fingerprint against the one it
received. Ranking derives the same fingerprint from the request it evaluates.

## Ranking plans by identification

With no decision declared, plans are ranked by how much they raise the probability
that a query is identified under a `StructurePrior`, the weights over candidate
causal structures with each flagged identified or not. Snippet from
`examples/python/rank_designs.py`:

```python
from antecedent import design

ranking = design.rank_designs(
    [
        design.Measurement([3], tag=1),
        design.Environment(7, additional_rows=50),
        design.Sampling(10),
        design.Experiment([0]),
    ],
    prior=design.StructurePrior(
        weights=(0.5, 0.3, 0.2), identified=(True, False, False), keys=(10, 20, 30)
    ),
    query_id=0,
    variable_unlocks={0: [3]},         # query id -> variable ids whose measurement identifies it
    environment_unlocks={0: [7]},      # query id -> environment ids whose observation does
    monte_carlo=design.MonteCarlo(
        min_batches=2, max_batches=4, batch_size=4, rank_uncertainty_threshold=1.0
    ),
    rng_seed=3,
)
ranking.basis                     # "identification"
ranking.best                      # the top IdentificationCandidate
print(ranking.explain())
```

`StructurePrior.uniform([True, False])` gives equal weight on each structure.
`max_cost=` and `max_sample_budget=` exclude plans, reported as `ranking.violations`.
The score is relative to the prior's current identified mass (0.75 moves 25 percent
to 100 percent). `candidate.probability` is the absolute identified mass after the
plan, including the prior baseline; `candidate.score` is its gain. The
`min_identification` gate also uses the absolute mass. An identification ranking
has **no artifact**: `export`,
`identity` and `expectation` raise `CausalValueError` naming the basis.

## Ranking studies by value of information

Declare the decision the information is for, a signal request, and the candidate
studies.

```python
from antecedent import design
from antecedent.joint_distribution import ScientificQuantity

def quantity(name):
    return ScientificQuantity(
        variable_id=f"schema:{name}", variable_name=name, role="outcome",
        units="dimensionless", population_id="target", regime_id="observational",
        horizon=0, functional_id="state",
    )

# Bet on a coin whose bias is 1/4 or 3/4 with equal prior weight: the bet pays theta - 1/2.
decision = design.DesignDecision(
    contract="contract-bet",
    actions=(design.ActionUtility("abstain", 0.0, 0.0), design.ActionUtility("bet", -0.5, 1.0)),
    prior=design.StatePrior.draws([0.25, 0.75]),
    utility_units="utility",
)
signal = design.SignalSpec(
    prior_id="prior-1",
    state=quantity("state"),
    observation=quantity("flips"),
    evidence_lineage=("snapshot:example",),
    rng_seed=3,
)
studies = [
    design.Candidate("two-flips", 2, design.BinomialSignal(), cost=0.02),
    design.Candidate("four-flips", 4, design.BinomialSignal(), cost=0.10),
]
cost_map = design.CostMap("utility", "utility", 1.0)

ranking = design.rank_designs(studies, decision=decision, signal=signal, cost_map=cost_map)
ranking.basis                       # "net_value"
ranking.candidate("two-flips").evsi <= ranking.evpi
```

(`examples/python/rank_designs_evsi.py` runs this fixture. Its oracle: with
`n = 2`, `EVSI = 1/16` and `EVPI = 1/8`.)

The quantities, for a state `theta` with the declared prior, actions `a` with
utility `u(a, theta) = intercept_a + slope_a * theta`, and the observation `S` a
candidate study would produce:

- `EVSI = E_S[max_a E[u(a, theta) | S]] - max_a E[u(a, theta)]`, the expected gain
  from deciding after seeing `S` rather than now;
- `EVPI = E_theta[max_a u(a, theta)] - max_a E[u(a, theta)]`, the gain from
  learning `theta` exactly, an upper bound on every EVSI;
- `net_value = EVSI - cost * utility_per_cost`, the EVSI less the study cost in
  utility units under the `CostMap`.

In the coin fixture deciding now is worth 0 (both actions have expected utility
0), and knowing the bias is worth `1/2 * 1/4 = 1/8`.

The declaration types:

- `DesignDecision(contract, actions, prior, utility_units)`: the terminal action
  set is the same before and after the information; an action-set change is a
  different problem and refuses. `actions` are `ActionUtility(id, intercept, slope)`
  with utility `intercept + slope * state`.
- `StatePrior`: `StatePrior.draws([...])` (equally weighted draws, any signal
  family) or `StatePrior.normal(mean, variance)` (conjugate, needs a
  `GaussianMeanSignal`, no constraints). Not to be confused with `StructurePrior`.
- `SignalSpec`: the exact scientific request a signal answers: the state and
  observation `ScientificQuantity` coordinates, the evidence lineage and the
  conditional-independence assumption.
- `Candidate(id, sample_size, provider, cost=, cost_unit=, signal=, reused_observations=, plan=)`.
  `provider` is `BinomialSignal()`, `GaussianMeanSignal(...)` or an `ExternalSignal`.
- `CostMap(cost_unit, utility_unit, utility_per_cost)`: a positive linear map from
  study cost to the decision's utility unit. Currency without a cost-to-utility
  map does not compare with EVSI.

### From a contract, and from a belief

You rarely write `ActionUtility` by hand. `DesignDecision.from_contract` extracts
the affine action utilities from a `decision.Contract`, and
`StatePrior.from_distribution` reads one coordinate of a joint distribution that is
a *belief* about the state:

```python
declared = design.DesignDecision.from_contract(
    contract, prior=design.StatePrior.draws([0.0, 1.0])
)
declared.actions          # (ActionUtility("guess0", 1.0, -1.0), ActionUtility("guess1", 0.0, 1.0))
declared.contract is contract

prior = design.StatePrior.from_distribution(belief, 0)   # a coordinate index or a ScientificQuantity
```

With a scalar prior, `from_contract` refuses by name an action whose utility is not affine in the state
(`'square' utility is not affine`), a second state quantity (pass `state=`), a
criterion other than expected utility, and hard constraints. `from_distribution`
accepts only `parameter_posterior`, `causal_functional_posterior`,
`posterior_predictive` or `interventional_predictive` distributions: an estimator's
sampling distribution, a bootstrap or an empirical outcome is not a belief and
refuses, as do unequal weights and draws marked unsupported.

For utilities that use multiple outcomes, pass an aligned belief artifact directly.
Its rows may carry unequal weights. Choose the coordinate the study's signal measures:

```python
declared = design.DesignDecision.from_contract(
    contract, prior=joint_belief, state=response_probability
)
signal = design.SignalSpec(
    declared.retained_prior_identity, response_probability, observed_probability, ("study",)
)
```

The compiler evaluates the terminal utilities on each complete draw while the
study signal depends on its declared coordinate. Rows can share a signal value
and still carry different utility. The ranking artifact retains the full
decision and ordered prior, and its consumer reconstructs the table before
replaying the ranking. Expected-utility plans can use nonlinear utility. For an aligned prior with hard
constraints, the original constraints are re-evaluated on each posterior and the
terminal action is chosen among the actions feasible for that posterior. A finite
signal is enumerated exactly. A continuous signal, such as `design.GaussianMeanSignal`,
is valued by Monte Carlo over the joint prior: each replicate draws a prior row,
simulates the signal from its state, reweights every prior row by the signal
likelihood (normalized importance weights), and re-optimizes the feasible action under
nonlinear utility. The row reports `monte_carlo` integration with its standard error,
and the artifact consumer re-simulates the value from the retained table, constraints,
signal parameters, seed and replicate count (`monte_carlo_recomputed`,
`natively_replayed`). The ranking refuses a positive-mass posterior or
perfect-information state with no feasible action (`evsi.no_feasible_action`). Since feasibility can change after
information arrives, gross value and the perfect-information comparison can be
negative; the usual unconstrained EVSI bounds do not apply. Externally supplied
decision values do not support this constrained route, because their per-branch
values cannot be rechecked against row-level constraints. An external design
engine's posteriors do (`ExternalLaw.posterior_rows`, below).

### External signals

An `ExternalSignal` carries a foreign provider's observation law and update. Trust
is always `externally_attested`, never native, and its value is never natively
replayed.

```python
law = design.ExternalLaw.posterior(
    states=[0.0, 1.0], statistics=[0.0, 1.0], predictive=[0.5, 0.5],
    posterior=[[0.75, 0.25], [0.25, 0.75]],
)
external = design.ExternalSignal("lab", "signal-object", "v1", "snap", "lab-qa", law)
candidate = design.Candidate("study", 1, external, cost=0.0)
```

`ExternalLaw.likelihood(states, statistics, probabilities)`, `.posterior(...)` and
`.decision_values(branch_probabilities, action_ids, values)` are the three update
modes (`native_update`, `external_posterior`, `external_decision_values`). A
likelihood is updated natively. An external posterior must average back to the
prior. External decision values require a finite scalar prior and affine action
utilities. In every positive-probability branch, all action values must agree
with a single posterior mean within prior support. Across branches, the action
values must average back to their prior values, and the distribution of branch
means must be compatible with the spread of the prior. Antecedent checks this
by comparing expected excess above each cutoff in the combined support. A
failure returns `evsi.decision_values_incoherent`. Artifact consumption repeats
these checks on the retained values. The candidate's `assumptions` include
`update_computed_externally_not_verified_by_antecedent` for the second and third.
Attested candidate, prior or sample-size identities that do not match the request
refuse (`signal_provider.candidate_mismatch`, `.prior_mismatch`,
`.sample_size_mismatch`); an incoherent posterior or law refuses
(`signal_provider.posterior_incoherent`, `.law_incoherent`).

### A design engine's own observation model and update

A specialist experimental-design engine can supply the observation model and the
Bayesian update itself, for any prior masses, nonlinear utility and statewise
constraints. It returns the posterior over the original prior rows for each
observation it enumerated or simulated:

```python
law = design.ExternalLaw.posterior_rows(
    states=joint_states, weights=prior_weights, statistics=simulated_signals,
    posterior=engine_posteriors,           # posterior[r][k]: row k given signal r
)                                          # add branch_masses= for an exhaustive enumeration
external = design.ExternalSignal("engine", "design-object", "v3", "snap", "lab-qa", law)
```

Prefer `posterior_rows` to `ExternalLaw.posterior` when the prior masses are unequal,
the utility is nonlinear, the decision has statewise constraints, rows repeat a signal
state, or the engine simulated its observations; `ExternalLaw.posterior` is the compact form
for an equally weighted prior over distinct states with an enumerated signal.

Antecedent re-optimizes the terminal decision on every supplied posterior, rechecking
each constraint, so the engine never has to know the utility or the constraints.
With `branch_masses` (the predictive mass of each enumerated observation) the sum is
exact and the posteriors must average back to the prior; without it the observations
are equally weighted draws of the predictive law and the value is a Monte Carlo mean
with its standard error and replicate count (at least two draws, since one has no
standard error). Simulated posteriors are not checked for agreement with the prior: the
estimate is as good as the engine's draws. The provider identity, attestor and
`externally_attested` trust are retained on the row and the artifact and are never
upgraded to native. The declaration is refused when a posterior is not normalized,
non-finite, puts mass on a prior row the prior excludes, or does not average back to
the prior; when its states or prior masses differ from the decision's prior rows
(`evsi.prior_states_mismatch`); when the provider did not declare the update
operation; and when any posterior leaves no feasible action
(`evsi.no_feasible_action`). The artifact retains
the rows, masses and posteriors and the consumer re-optimizes the original decision on them
(`attested_law_arithmetic`): the engine is never run again and its claim is not
verified.

### The identification gate

With both `decision=` and a structure `prior=`, each candidate must carry a
`plan`. Its identification probability is reported as `ranking.gate` and candidates
below `min_identification` are not valued:

```python
informative = design.Candidate("cand-1", 1, external, plan=design.Measurement([3]))
ranked = design.rank_designs(
    [informative], decision=declared, signal=signal, cost_map=cost_map,
    prior=design.StructurePrior(weights=(0.5, 0.5), identified=(True, False), keys=(1, 2)),
    variable_unlocks={0: [3]}, min_identification=0.5,
)
ranked.gate.rejected      # ids that failed the gate and were left out of the value ranking
```

A candidate without a plan under `prior=` raises `CausalValueError` ("needs a
plan"). Identifiability is a gate, not a score: it never mixes into the value.

## Binding a ranking to a prepared study, and previewing it

Pass a prepared study as `study=` to bind the ranking to that study's identification contract. A
plan that leaves the study structurally unidentified is reported as an `unsupported_candidate`
violation, is never scored, and keeps the position it was declared at. `decision_target=` must name
the study's own target digest. `design.preview_ranking(study, plans, prior=...)` reads the same
obligations and violations without scoring or fitting anything.

```python
import numpy as np
import antecedent as ant
from antecedent import design

n = 120
z = np.sin(np.arange(n) / 7.0)
t = (z + np.cos(np.arange(n) / 5.0) > 0).astype(float)
study = ant.prepare(
    {"t": t, "y": 1.0 + 2.0 * t + 0.5 * z, "z": z},
    graph=[("z", "t"), ("z", "y"), ("t", "y")],
    query=ant.AverageEffect("t", "y"),
    refute="none",
    inference=ant.Frequentist(bootstrap=0),
    execution=ant.Execution(seed=3),
)
prior = design.StructurePrior((3.0, 1.0), (True, False), (1, 2))
plans = [design.Sampling(1, id="unchanged"), design.Measurement((5,), id="unlock")]

preview = design.preview_ranking(study, plans, prior=prior, variable_unlocks={0: [5]})
print([o.id for o in preview.obligations])
print(preview.unidentified_mass, [(v.id, v.constraint) for v in preview.violations])

ranked = design.rank_designs(plans, prior=prior, variable_unlocks={0: [5]}, study=study)
print(ranked.candidate("unlock").score, [v.id for v in ranked.violations])
```

The preview lists the declared check obligations (`design.update_rule` and the others), the
unidentified mass of the structure prior, and the plans the objective cannot score; `unresolved`
says that a required utility cannot be evaluated and a ranking would be incomplete. Previewing a
study without an identification product, or an identification ranking whose structure prior
renormalizes the identified mass of the study's contract, is refused.

## Reading a value ranking

Each `CandidateValue` has `evsi`, `evpi` (the upper bound), `net_value` (when a
cost map was used), `study_cost_utility`, `rank`, `rank_uncertain`, `integration`
(method `exact`, `monte_carlo` or `externally_computed`, with error and replicates),
`provider_trust`, `update_mode`, `natively_replayed`, `trust_limit` and
`source_overlap`. The worked guess decision (binary state, prior 1/2) is the
oracle: signals of accuracy 3/4 and 5/8 have EVSI 1/4 and 1/8 and `EVPI = 1/2`;
with a utility-unit cost of 1/10 the net values are 3/20 and 1/40. `design.evsi(decision,
candidate, ...)` values one candidate and is `rank_designs([candidate], ...)` for it.

The ranking depends only on the candidate set, never on the order supplied, and its
`identity` is invariant to that order. A search bounded by `max_candidates`
(default 1024) says so in `ranking.search` (`truncated`, `evaluated`,
`unevaluated_ids`). Ties are reported in `ranking.ties`. `ranking.explain()` states
the basis and, with a gate, which candidates "failed, not valued".

## Exporting and consuming

A value ranking exports a durable artifact, which an independent consumer replays
by recomputation:

```python
ranking = design.rank_designs(studies, decision=decision, signal=signal, cost_map=cost_map)
consumed = design.consume(ranking.export(), expected_identity=ranking.expectation())
consumed.identity == ranking.identity
all(entry.natively_replayed for entry in consumed.entries)
```

`consume(data, *, expected_identity=, skip_expectation_check=)`:

- `expected_identity` is a `design.Expectation` of identities retained
  independently of the bytes (`ranking.expectation()` builds one; construct
  `Expectation(cost_map=..., decision_contract_identity=..., ...)` by hand for a
  stricter or partial check). A changed signal, update mode, source digest, cost
  mapping or contract refuses even when the artifact was resealed.
- Without it the bytes are only checked against themselves, so a resealed artifact
  would be accepted. Pass `skip_expectation_check=True` to say that is intended.
  Supplying neither, or both, raises `CausalValueError`.
- What is replayed: a native exact-integration signal is rebuilt and its EVSI,
  EVPI and net value recomputed (`natively_replayed`); an external likelihood or
  posterior has only the arithmetic recomputed from the retained attested table; an
  external decision value is checked for coherence and combined; a Monte Carlo
  value over a constrained joint prior is re-simulated from its retained seed
  (`natively_replayed`); any other Monte Carlo value is bound but not re-simulated. Corruption, truncation and unknown versions
  raise `CausalSerializationError`.

`ranking.lineage`, `consumed.lineage` and `ranking.stages_behind()` name every stage
behind the ranking, including the foreign provider. The ranking is bound to a
joint law only by its source digest (`source_digests=`).

## Refusals

`design.DesignRankingRefusal` and its subtypes carry `reason_code`, `remedy`,
`stage`, `detail`, `offending`, `expected` and `supplied`:

| Type | Code and detail | Cause |
| --- | --- | --- |
| `SignalProviderRefusal` | `design_signal_invalid`, `signal_provider.*` | wrong candidate, prior or sample size; incoherent law or posterior |
| `CostUnitsRefusal` | `design_cost_units_mismatch`, `evsi.cost_units_mismatch`, `evsi.cost_map_required`, `design_ranking.cost_units_mismatch` | currency without a mapping, a mapping to another utility unit, `require_net_value=True` with no map, `consume` under a different cost map |
| `SourceOverlapRefusal` | `evsi.source_overlap` (offending: the shared observation) | a study reuses observations the prior already summarizes (`prior_observations=`, `reused_observations=`) |
| `DesignRankingRefusal` | `evsi.*`, `design_ranking.*` | a changed terminal action set, bound violations, incompatible artifact |

Catch `CausalUnsupportedError` to handle all of them; see
[refusals](reference/refusal-codes.md#structured-refusals-and-their-remedies).

## Structural declarations through the shared ranker

When neither a structure prior nor a decision exists, pass `StructuralCandidate`
values directly to `design.rank_designs`. It returns `DesignRankingResult` with
`basis == "structural_sufficiency_cost"`, ordered by the caller-declared verified
sufficiency flag, then cost units, sample budget and semantic id. The flag is not
an identification proof produced by the ranker. Entries have no numeric `score`
or `probability`; no identification probability or value of information is inferred.
The structural ordering identity is invariant to input order. `rank_structural`
delegates to the same implementation and returns a `StructuralRanking`
view, which composite structural consumers read.

```python
ranking = design.rank_designs([
    design.StructuralCandidate("repair", True, 3, 100),
    design.StructuralCandidate("cheap", True, 1, 100),
])
ranking.basis                 # "structural_sufficiency_cost"
ranking.best.id               # "cheap"
```

## Other native objectives through the shared ranker

Use typed objective declarations instead of calling `_native.rank_designs` with
raw dictionaries. The candidates are the same four design plan types.

```python
ranking = design.rank_designs(
    [design.Sampling(20), design.Sampling(100)],
    objective=design.EffectWidth(
        xtx=(4.0, 0.0, 0.0, 9.0), sigma2=4.0, treatment_col=1, n=20,
    ),
)
ranking.basis                 # "effect_width"
ranking.best.implemented_functional  # "ols_gram_se_reduction"
```

`GraphEntropy()` uses `prior=StructurePrior(...)` and its optional graph features.
It is a soft-observation heuristic, not likelihood-based expected
information gain. `EffectWidth` uses declared linear-model Gram information;
`MeasurementColumn`, `DesignInformation` and `EnvironmentInformation` supply
prospective covariate, intervention and environment information. Sampling and
unspecified environments use the native isotropic sample-size scaling. The score
is `se_before - se_after`, not a calibrated posterior or confidence interval width.

`ModelDistinction(model_ids, log_likelihoods)` takes one aligned draw row per model
and retains the native heuristic reliability-scaled log-score contrast. It is not
a posterior model probability or a Bayes factor.

For a callable utility, use the same ranker with a `DecisionRegret` objective:

```python
import numpy as np

ranking = design.rank_designs(
    [design.Sampling(1), design.Sampling(10)],
    objective=design.DecisionRegret(
        actions=(0.0, 1.0),
        utility=lambda actions, outcomes: np.outer(actions, outcomes**2 - 0.25).ravel(),
        prior=design.StatePrior.draws((0.25, 0.75)),
        signal=design.BinomialSignal(),
    ),
)
```

The utility returns a contiguous flat `float64` action-by-outcome array and must be
deterministic. Native callback refusals retain the original exception as their
cause. Only native-supported plans are scored; unsupported candidates appear in
`violations`. `DecisionRegret` scores EVSI before cost, without subtracting or
converting study costs. For affine utilities and portable signal-provider study
artifacts, use `decision=DesignDecision(...)` and `cost_map=`.

These native objective results expose `ObjectiveCandidate` entries, each retaining
`implemented_functional`, `evaluation`, `stderr` and `rank_uncertain`. Each keeps its
native scoring semantics. None has an identification probability or
portable artifact. Bounds use `max_cost` and `max_sample_budget`; unrelated value
or gate arguments refuse rather than being silently applied. Calibration is
`not_measured` for every objective.

Runnable examples: [`rank_designs.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/rank_designs.py)
(identification basis), [`rank_designs_evsi.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/rank_designs_evsi.py)
(net value) and [`experiment_to_next_study.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/experiment_to_next_study.py)
(experiment to ranked next studies).

## From a failed identification to a ranked evidence plan

Runnable example: [`examples/python/evidence_plan.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/evidence_plan.py).

A not-identified result owes evidence, and several kinds of study can supply it.
`repair.FailureContract` freezes the failure (graph, treatment, outcome, the variables
measured so far and, optionally, a non-robust `repair.SensitivityFinding`) as every
theorem route a study could repair: back-door, front-door, instrument, hedge and the
sensitivity confounder. Three steps follow.

A Python descriptive fallback can hand the frozen failure and templates to another process.
`needs.to_dict()` (also inside `host.fallback_response`) includes `handoff_version: 1`, a
`contract` declaration and `candidate_generation`. Serialize the record as JSON, then use
`repair.FailureContract.from_dict(record["contract"])` and
`repair.CandidateGeneration.from_dict(record["candidate_generation"])`. Contract reconstruction
checks its stored identity. The JSON carries unfinished study declarations for the recipient
to complete and submit to the evidence planner.

When two operational designs have identical scientific and cost declarations, pass a stable,
nonblank `host_design_id=` to `StudyCandidate` or `template.complete(...)` to distinguish them.
It is encoded as a reserved `antecedent.host_design_id.v1:` feasibility note followed by
the UTF-8 bytes in lowercase hexadecimal, and is bound into candidate and replay artifacts.
This namespace is reserved in Python notes. Use the same value consistently
for a given design variant. Omitting it retains legacy candidate identities. A label remains
presentation text and does not distinguish candidates.

A scalar affine `DesignDecision` can also be handed off with `decision.to_dict()` and
`design.DesignDecision.from_dict(...)`. The versioned request carries the current prior,
action utilities, utility unit, contract identity, and scientific state and signal-state
requirement when declared. It is a declaration rather than a contract attestation; the
receiving host supplies each study's `StudyValue`, signal provider and any required provider
attestation, then calls the same `design.evidence_plan(..., value=...)` path. Checked prior
provenance cannot be reduced to this bare request and is refused on export.

For an experiment with independently assigned fixed treatment, declare
`experiment_assignment="independent_fixed"` on the study or completed template. The host
asserts that design property; the reserved assignment declaration travels in the candidate
and does not itself prove a study was conducted.

Retain an expected identity separately when passing artifacts to another worker. A worker can
verify the historical result against that identity and the original inputs. For current use,
`antecedent.evidence_generation` links a producer-attested authority identity and a positive set of
declared row identities to a ledger source and result. `check_evidence_generation` checks the separately
retained binding, expected authority, trusted current ledger head and native result standing.
The producer or host asserts that the row identities belong to the generation. The adapter checks row uniqueness, and the ledger checks
lineage and standing; neither proves that host assertion. Registration performs two ledger
operations and is not atomic; serialize ledger writes. An exact retry checks the existing source's
full original declaration and result before reusing them, including after a partial failure.

For a fixed trial, `antecedent.arrival_ledger.register_arrival_decision` first recomputes the
proposal's decision from retained producer artifacts and checked arrived counts, then registers
its generation. Retain the returned binding identity separately. `current_arrival_decision`
checks the binding and ledger standing, replays the arrived artifacts and reevaluates the decision.
Withdrawal denies current use while historical artifact replay remains available. The host must
compare the trusted current head and publish atomically with respect to ledger writes: the check
alone cannot prevent a concurrent withdrawal after it returns.

**Candidate templates.** `repair.candidate_templates(contract)` restates the verified
obligations as unfinished studies. The kind, population, hard interventions, measured
variables, joint measurement and expected evidence come from the obligations; an
instrument route also proposes an `instrument` study and a `natural_experiment`, the
repeated-measurement alternative a `panel`. Cost, timing, recruitment, unit rules,
feasibility and sample size are facts about a real study that only you know, so a
template refuses `validate()` (`study_candidate.declarations_required`) and becomes a
`StudyCandidate` only through `template.complete(...)`, where each is required and none is
defaulted. An assumption (an instrument's validity, the time invariance a panel relies on)
is never addressed by a study; it is returned in `generation.unmatched` with its reason.

**Verification and order.** `design.evidence_plan(contract, candidates)` asks every route's
own theorem checker which declared studies (or bounded subsets) would identify the effect.
The options are ordered by the identification gate first (`verified_sufficient`, then
`not_certified` with its reason, `insufficient`, `unevaluated`, `invalid`) and only then,
with `value=design.EvidenceValue(...)`, by expected value of sample information net of the
declared `CostMap`: a study never outranks a verified one because it promises more
information. All studies must declare one cost unit (`design_cost_units_mismatch`
otherwise). Each option states what it resolves, what it costs and what remains
unresolved, including the assumptions no study can establish. A subset of studies has no
value of its own (values do not add), so it is listed unvalued. A search a budget stopped is
`budget_exhausted` and never an impossibility claim; the ordering is `point_only` with
calibration `not_measured`.

```python
contract = repair.FailureContract(graph=graph, treatment="t", outcome="y",
                                  population="study", observed=["t", "y"])
cohort = repair.candidate_templates(contract)[0].complete(
    sample_size=200, recruitment="registry", timing="baseline", unit="patient",
    cost=5, cost_unit="usd", sample_budget=200, feasible=True)
plan = design.evidence_plan(contract, [cohort])
plan.best.resolves, plan.best.unresolved, plan.explain()
design.consume_plan(plan.export())           # independent replay of every route and value
```

**Unlocks and structure from the evidence.** `plan.variable_unlocks()` is the list for
`rank_designs(variable_unlocks=...)`, derived from the studies a repair search verified
sufficient on their own; a study that merely names a variable, or only adds rows, is
listed unverified and never credited. In Rust, `design::rank_studies_bound` does the same
for a prepared contract: unverified studies are reported as `unsupported_candidate`
violations, so a `Measure` candidate is supported by the verified obligation instead of a
hand-written list. `design.StructurePrior.from_graphs(...)` derives the `identified` flags
of a graph posterior by running the complete ID algorithm on each structure, and
`identified_under_intervention` on each structure's mutilated graph (every edge into the
intervened variables removed).

**Valuing the confounder a sensitivity analysis names.** The assumption range of a
sensitivity surface says what is possible, not what is probable, so it cannot be valued
by itself. `design.confounder_decision(artifact, design.ConfounderPrior(declared_by, basis,
draws_per_coordinate))` reads the surface's exact per-coordinate utilities (nothing is
interpolated between grid points) and values learning the coordinate only under the prior
you declare, which is recorded in the ranking's sources. A surface with an assumption
range, or an unevaluated grid point, is refused (`confounder_value.range_surface`,
`confounder_value.unevaluated_point`).

## Bind a repair and a ranking into proposals, and read a study when it arrives

A repair search says which studies would resolve a failed identification; a ranking says what each is worth for a decision. `proposals.ProposalBundle.build(repaired.export(), ranked.export(), contract=contract)` binds the two for every candidate the ranking values, by identities and digests and never by copy, and `bundle.verify(...)` recomputes every receipt from the two retained artifacts. A receipt describes a hypothetical study (`evidence_state` is `"hypothetical"`): the delta and the derivation it retains are never available evidence. Once the study delivers, two readings are available.

`bundle.on_arrival(candidate, evidence)` re-runs the repair family's own identification on the arrived evidence alone and answers `Verified`, `StillInsufficient` or `Invalidated` (a population or regime other than the premises the derivation was verified under). It is a structural check of what arrived.

`bundle.estimate_arrival(candidate_id, study)` goes on to evaluate actual finite counts through the original checked transport formula. The study is a `proposal_arrival.ArrivedStudy`: the graph, an evidence catalog that keeps the original catalog and adds one available delivered regime with its snapshot binding, the laws that arrived with their `empirical_counts`, and the `assignment` whose mean you want. Distinct treatment worlds are disjoint study arms whose observed counts must sum to the planned sample size.

```python
from antecedent import Execution
from antecedent.proposal_arrival import ArrivedStudy, consume_arrival

# bundle, identifier, catalog, graph and laws come from the repair, ranking and
# evidence-catalog steps above; the executing test builds them in python/tests/test_proposals.py.
study = ArrivedStudy(graph, catalog, laws, {"x": 1.0})
result = bundle.estimate_arrival(identifier, study)
result.mean, result.to_dict()["inference"], result.to_dict()["calibration"]

replay = consume_arrival(
    bytes(result.export()), expected_proposal=bundle.identity, execution=Execution(seed=77)
)
replay.to_dict() == result.to_dict()
```

For a hedge contract, a direct treatment experiment in the same population can also be evaluated. Declare `experiment_assignment="independent_fixed"` on the proposed candidate and `independent_fixed_assignment=True` on `ArrivedStudy`; provide one available joint treatment regime, an independent unweighted binding, and two count-bearing binary intervention worlds (0 and 1). This declaration describes the study design; the engine checks the supplied counts and structural evidence but cannot independently establish how assignment was performed. Surrogate experiments are not supported by this numerical route.

For a participant-bound adaptive arrival, `register_arrival_decision` replays the
monitoring artifact and checked proposal decision before registration. The ledger row keys must
hash to exactly the participant observation identities returned by native source replay, not just
match a supplied count. The ledger conservatively records the replayed enrolled participant set;
the source proof checks its declared rows against the procedure's available aggregate history,
while the host remains responsible for the truth of the external rows and their snapshot.
Retain the returned binding identity and current ledger head separately. Use
`current_arrival_decision` before current publication. Withdrawal prevents current use,
while the retained checked decision receipt still supports historical replay. The same serialized
ledger writes and atomic current-head check and publication requirements apply.

For a longitudinal arrival, set `observation_namespace` on `LongitudinalArrivalPlan`
before ranking and pass `observations` to the same
registration API. Native replay lowers each retained episode ID to a ledger observation ID
within that namespace; registration requires exactly that set, with no duplicates. The
namespace is a host declaration and must consistently identify the same external episodes.
Retain the binding identity and current ledger head separately, and check current use before
publication. Withdrawing the source blocks current use; the checked receipt remains replayable
as historical evidence. Serialize registration and make the head check and publication atomic
with ledger writes.

In the maintained fixture, arm counts of 200 and 50 against 50 and 200 for a binary outcome give an active mean of 0.8 and a control mean of 0.2 (`assignment={"x": 0.0}` for the control), so the contrast is 0.6. The result is `empirical_point_only` with calibration `not_measured`: counts give a point value, not an interval. `consume_arrival` replays the original repair and ranking artifacts and the complete raw count providers in a fresh process, and refuses an `expected_proposal` identity that does not match. Changed counts, snapshots, populations, assignments, exactness, budgets or schemas are refused, as is an unrepresented sampling design; a bundle loaded from a dictionary needs the original producer artifacts passed explicitly.

To recompute the decision after a fixed randomized hedge trial, build the original
ranking with `DesignDecision.from_contract(terminal, prior=...)`. Its scalar state
must be the static mean contrast in the trial population. Get the quantity from
the original `HedgeContract` before building the terminal decision.

```python
effect = failure.trial_contrast_quantity(outcome_units="rate")

# terminal is the original decision.Contract whose actions read effect.
updated = bundle.recompute_decision(identifier, study, terminal)
updated.contrast, updated.decision.choice
```

`recompute_decision` checks the original decision identity and independently
consumes the retained ranking to check its state. It evaluates both arm means
from one delivery, executes a lowered point contrast, and evaluates the ordinary
affine decision on that contrast through the checked arrival join. The join binds the
independently retained arm artifacts, original proposal and decision, scientific coordinate,
and snapshot before executing the ordinary compiled decision. `updated.active`,
`updated.control`, `updated.contrast_program` and `updated` itself can be exported.
Retain `artifact_identity(bytes(updated.export()))` independently, then call
`proposal_arrival.consume_arrival_decision` with those bytes, the retained identity and the
expected proposal identity. A fresh worker gets a `decision.Decision` with the
replayed contract, mean source, and arm identities. The receipt's
`updated.currentness == "not_checked"` records that current standing requires a
separate check against the evidence ledger.
Declare the outcome units in the delivered catalog's `VariableCoordinate`.
They must match the decision state and describe the count table's original scale.
The decision is point-only and carries no posterior update, risk estimate or
calibrated interval. When reopening a saved bundle, pass the original repair
and ranking artifacts and the original hedge contract as `failure=`. New named repair
artifacts bind the ordered variable schema into the repair premises and proposal identity;
changing an outer name or its position is refused. Older repair artifacts remain readable, but
without that schema they cannot authorize this named decision recomputation. A matching schema
is one premise only: the delivered evidence, original decision quantity, and producer result
must also be checked.

The trial IPW predictive artifact replays unique rows and declared outcome worlds.
To use it through this join, Antecedent needs to bind the source snapshot and the
original proposal, candidate, and ranking at production. The
[adaptive monitoring contract](adaptive-inference.md) producer already binds its
participant source and procedure to the proposal for posterior-mean replay. Its
ledger adapter checks participant membership before current publication.

## Where it fits

Study candidates also come from [identification repair](decisions.md#repair),
which names the evidence a failed contract owes; the ranking values the studies
that would supply it. A failed identification owes evidence per identifier: back-door
adjustment (a joint law over the adjustment set), front-door adjustment (a mediator
set), an instrument (its validity stays an assumption no study satisfies), a hedge
(experiments on the treatment or on a verified surrogate on the hedge) and a
non-robust sensitivity finding (the unmeasured confounder to measure). Each is a
repair contract that refuses `not_a_failure` when the observed law already
identifies the effect, and the obligations it exposes are the unlocks a design
ranking should value; see
[evidence that would resolve a not-identified result](reference/refusal-codes.md#evidence-that-would-resolve-a-not-identified-result). A ranking exported here is a `study_ranking` bundle node (see
[composition](composition.md)); the full path from analysis to ranking is told in
[Experiment to next study](tutorials/experiment-to-next-study.md) and
[Decide under uncertainty](tutorials/decide-under-uncertainty.md). The route-by-route scope table is in
[decision routes at a glance](decisions.md#signals-evsi-and-design-ranking).

## Original posterior sources and future studies

`design.adapt_prior_to_signal` pairs compatible retained posterior rows with an
explicit `GaussianMeanSignal` or `BinomialSignal`. It invokes Rust's checked
`prior_signal::adapt_prior_to_signal`; it does not approximate a posterior by a
normal fitted to its moments. A historical posterior describes the decision state,
while the signal provider describes what the future study will observe.

```python
checked = design.adapt_prior_to_signal(
    catalog,
    query=query,
    sources=[design.PriorSignalSource(
        artifact_id="earlier-study", quantity="ate", source_population="target",
        lineage=("earlier-study",), observation_ids=training_observation_ids,
    )],
    signal=design.GaussianMeanSignal(noise_variance=1.0),
    state=state_quantity, target_population="target", prior_id="effect-prior",
)
problem = design.DesignDecision(
    contract=contract, actions=action_utilities, prior=checked.prior,
)
ranked = design.rank_designs(
    [design.Candidate("future", 100, checked.signal)],
    decision=problem,
    signal=design.SignalSpec(
        prior_id=checked.prior_id, state=state_quantity,
        observation=observation_quantity, evidence_lineage=("future-study",),
    ),
)
```

The source quantity must name one retained scalar/effect column in the original
catalog artifact. Draws are decoded natively. Summary-only and coefficient-only
priors refuse, as do incomplete or nonconverged posteriors. Weights, strength,
conflict shrinkage and affine source-to-target maps are checked by the
adapter. A population change needs an explicit `transport_policy_id`. The mapped
state's scientific quantity and population, prior identity and signal family are
bound and checked again by ranking. Original observation identities are retained;
a candidate that reuses those observations refuses even when it was not named
in the original adaptation request.

`checked.diagnostics` retains the original posterior metadata, effective weights,
allocated draws, transfer policy, observation checks and source digest. The adapter
uses deterministic resampling of the original sampled posterior. Exact finite-law
integration is exact conditional on that discrete prior, not an exact computation
under an unknown continuous posterior. Calibration is `not_measured`.

Population, physical units, affine transfer and historical observation/lineage
identities are explicit scientific declarations: retained posterior artifacts do not
carry enough information to independently authenticate those declarations. Catalog
compatibility does not issue a new causal identification evidence. The ranking's
source digests bind original artifact bytes and transfer declarations, and retained
expectations detect a changed source binding. Export/consume independently replays
the embedded numerical prior and signal law; it does not independently reauthenticate
the posterior's producing analysis or the truth of declared observation identities.

For a connected example combining historical human behavior, agent sessions and a small human pilot, see [the smallest defensible test](tutorials/synthetic-users-launch.md).

For a connected HCI investigation spanning planning, follow-up selection and a final claim audit, see [from day zero to publication](tutorials/research-from-day-zero.md).

An aligned joint decision prior may carry unequal nonnegative draw weights. The ranking preserves each weight with its original joint row when updating the declared signal coordinate; native likelihood signals use these masses for the prior and posterior calculations. Scalar `StatePrior.from_distribution` continues to require equally weighted draws.
