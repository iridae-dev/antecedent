# Analyze an adaptive or sequentially monitored experiment

Use this page to analyse data from an experiment whose assignment adapts to outcomes, that is looked at before it ends, or that stops on a rule. You can read a Bayesian posterior, a decision-theoretic stopping rule, an adaptively weighted estimate, a group-sequential boundary or an anytime-valid confidence sequence, each as its own named paradigm. To plan such a design before it runs, see [power and sample size](guides/power-and-sample-size.md); to enumerate what a declared procedure can produce under supplied truths, see the [`adaptive_procedure.py`](https://github.com/iridae-dev/antecedent/blob/v3.1.0/examples/python/adaptive_procedure.py) example.

The final sample of such an experiment is never analysed as if the design had been fixed: an analysis that presumes a fixed design is refused for adaptive data (`adaptive_design_ignored`). Every route below is point-only, and an unqualified interval request is refused (`quantity_semantics_mismatch`) because an interval belongs to one named result. `measured_interval` reports the interval of one named result for every procedure with a construction, annotated with its calibration status; the procedure cells listed under [Intervals that can be offered](#intervals-that-can-be-offered) are those a whole-procedure coverage record measures.

## Read a posterior from a two-look Thompson trial

You need, per unit: the assigned arm, the outcome, the assignment probability of every arm at the moment of assignment, the arm actually received, and the look at which the outcome became available; plus the policy history, the interim looks and the stopping rule. Here two units are assigned by Thompson sampling under a uniform Beta prior, with a look after each.

```python
from antecedent import adaptive_inference as ai
from antecedent.outcomes import require_success

design = ai.AdaptiveDesign(
    label="pilot",
    assignment="thompson_beta_bernoulli", outcome="single_outcome",
    monitoring="fixed_interim_looks", stopping="efficacy",
    arm_labels=("control", "treatment"),
    assigned_arm=[0, 1],
    outcomes=[[1.0], [0.0]],
    policy_history=[ai.PolicyEpoch(0, ai.policy_identity("thompson/uniform"))],
    # Unit 1: 1/2 each. Unit 2: P(treatment best | control 1 success) = 1/3.
    assignment_probabilities=[[0.5, 0.5], [2 / 3, 1 / 3]],
    exposure=[0, 1],
    availability=ai.Availability([0, 1], "immediate"),
    interim_analyses=[ai.InterimAnalysis(1, 0.5), ai.InterimAnalysis(2, 1.0)],
    stopping_rule=ai.StoppingRule.posterior_probability_best(0.95),
)
session = ai.AdaptiveInferenceSession.prepare(design)
result = require_success(session.analyze(ai.BayesianPosterior(look=1)))
for arm in result.payload.arms:
    print(arm.alpha, arm.beta, arm.mean, arm.probability_best, arm.expected_loss)
print(result.paradigm, result.claim)   # bayesian_posterior point_only
```

`look` is zero-based, so `look=1` reads every outcome available by the second look. Each arm's posterior is `Beta(alpha, beta)` with `alpha = prior_alpha + successes` and `beta = prior_beta + failures`: here `Beta(2, 1)` for control (mean 2/3) and `Beta(1, 2)` for treatment (mean 1/3). `probability_best` is the posterior probability that the arm has the highest success probability and `expected_loss` the posterior expected shortfall from the best arm if you choose this one. These are exact under the declared prior; `claim` is `point_only` because no frequentist coverage is attached. For an interval with its calibration status, call `session.measured_interval(request)` ([below](#intervals-that-can-be-offered)).

## Use the replayed result in a decision

For the two-arm, single-outcome Bernoulli posterior at its last declared look,
`compiled_interval` seals and independently replays the adaptive contract and result.
`AdaptiveDecisionSource` binds the replayed second-arm success probability to a caller-declared
scientific coordinate and retains its interval and calibration standing:

```python
from antecedent import decision
from antecedent.artifacts import artifact_identity
from antecedent.joint_distribution import ScientificQuantity

measured = require_success(session.compiled_interval(ai.BayesianPosterior(look=1)))
quantity = ScientificQuantity(
    "schema:success", "success", "outcome", "probability", "target",
    "do(arm=treatment)", 0, "success_probability",
)
source = ai.AdaptiveDecisionSource.from_measured(measured, quantity=quantity)
contract = decision.Contract(
    (decision.Action("hold", (quantity,), 0.0 * decision.x(0)),
     decision.Action("act", (quantity,), decision.x(0) - 0.25)),
    utility_units="utility", criterion=decision.Criterion.expected_utility(),
    target_population="target", horizon=0,
)
result = require_success(contract.evaluate(source.as_mean_source()))
print(result.selected, source.measured.scalars[0].interval)

# Keep both identities independently when sending the bytes elsewhere.
artifact = bytes(source.export())
restored = ai.AdaptiveDecisionSource.from_artifact(
    artifact, expected=measured.expected_identity, quantity=quantity,
    retained_identity=artifact_identity(artifact),
)
```

The decision reads the replayed mean only, for affine expected utility. The interval stays on
`source.measured`; it is not converted into a posterior draw law. The producer's artifact
retains assigned arms, recorded probabilities and exposure, outcome availability, looks, and
the declared stopping rule. Replay checks that contract and result, but it does not independently
prove that the assignment probabilities or stopping history were generated as declared. The
caller declares the outcome identity, population and horizon; these are not established by the
monitoring contract. No row identities are invented, so this source does not by itself establish
independence from other evidence or authorize an arrival/proposal join. Preserve and check the
relevant evidence identities separately. The retained measured artifact identifies the adaptive interval route but does not independently
attest which caller entry point produced it. The source remains an attested mean binding and does
not upgrade calibration or imply the observed study followed the stated adaptive policy.

## The retained analysis contract

`AdaptiveDesignContract` (`antecedent_contract::adaptive_design`) keeps, beyond
the assigned arms and outcomes:

| Element | What it holds |
| --- | --- |
| assignment-policy history | the policy state that governed each stretch of units |
| realized assignment probabilities | each unit's probability of every arm at assignment |
| exposure history | the arm each unit actually received |
| outcome availability and delay | the look at which each outcome became available and whether the delay depends on the outcome |
| interim analyses | units enrolled and information fraction at each look |
| stopping rule | its kind, parameters and whether it ended the trial |

A missing element is refused with `adaptive_contract_incomplete` and its own
detail (`adaptive_inference.policy_history_missing`, ...). Nothing is
defaulted. Noncompliance (`adaptive_inference.exposure_differs_from_assignment`)
and outcome-dependent delay (`adaptive_inference.delay_not_ignorable`) are
recorded and refused (`adaptive_assumption_violated`), not modelled.

The contract has a canonical identity (typed, length-delimited, floats as bit
patterns). The observations re-used by the interim analyses are held in the
evidence ledger: each look is a subset of the next, the repeated use is one
ledger result, each observation is counted once, and pooling the looks as
independent evidence is refused as double counting.

## Inferential paradigms

Each paradigm is a separate route; the result names its paradigm.

| Paradigm | Route | What it says | What it does not say |
| --- | --- | --- | --- |
| Bayesian posterior | Beta-Bernoulli posterior, probability each arm is best, posterior expected loss | exact posterior under the declared prior; the same under any assignment that depends only on observed history and independent randomization (likelihood principle; the premise is stated) | frequentist coverage of a credible interval under adaptive sampling and stopping |
| decision-theoretic stopping | posterior expected-loss rule | stop or continue as a function of the history | error rates or regret of the rule |
| frequentist fixed-sample | none for adaptive data | refused; authorized only for a design fixed in advance, executed by the randomized route | |
| frequentist adaptive weighting | augmented inverse-probability scores, predictable outcome model and weights (Hadad et al. 2021) | point estimate with a martingale plug-in variance | an interval |
| frequentist group sequential | Lan-DeMets alpha spending by recursive integration (fixed randomization) | boundaries and first crossing | adjusted estimates or intervals after stopping; adaptive assignment |
| anytime-valid frequentist | normal-mixture Hoeffding confidence sequence for bounded outcomes (the participant-level family reads the variance-adaptive predictable plug-in empirical Bernstein sequence instead) | time-uniform sequence under the stack-of-rewards premise | a measured coverage of the adaptive procedure |

## The procedure matrix

Assignment policy x outcome structure x monitoring strategy x stopping rule
gives 600 cells, every one enumerated by `procedure_cells` and
classified by `procedure_status`:

* **supported** (12): an estimator and uncertainty method exist, per paradigm:
  Thompson (Beta-Bernoulli) with fixed looks and an efficacy rule (posterior,
  confidence sequence); Thompson with a decision-theoretic rule (posterior,
  stopping decision); Thompson allocation of participants with repeated binary
  responses, fixed looks and a decision-theoretic rule (posterior, stopping
  decision, confidence sequence; see the participant-level family below);
  epsilon-greedy with fixed looks and an efficacy rule
  (adaptive weighting, confidence sequence); epsilon-greedy with repeated
  measures and a final analysis (adaptive weighting on subject means); fixed
  randomization with group-sequential monitoring (boundaries); fixed
  randomization with one final analysis (fixed-sample, executed elsewhere);
  a categorical choice read at the end or at fixed looks with an efficacy or
  decision-theoretic rule, and a repeated choice read at the end or at fixed
  looks with a decision-theoretic rule (posterior, plus the stopping decision
  under a decision-theoretic rule; see [choice evidence](choice-evidence.md));
* **incoherent** (360; stored as `incoherent`): the combination
  describes no procedure, for example a stopping rule with no interim
  analysis to act on. It refuses `route_not_supported` with
  `adaptive_inference.cell_incoherent`;
* **pairing not delivered** (20; stored as `pairing_not_supported`): every component
  is delivered but their pairing has no method. A guarantee for two components
  never supports their pairing. It refuses `route_not_supported` with
  `adaptive_inference.pairing_not_supported`;
* **not delivered** (208; stored as `not_delivered`), each with an owning
  module, refusing `route_not_supported` with
  `adaptive_inference.cell_not_delivered`: upper-confidence-bound, contextual
  and batched assignment, hierarchical clustered outcomes, continuous
  monitoring, futility and resource stopping.

## Capacity

A declaration is bounded by what it asks of the routes that derive its
uncertainty, and each kind of bound is its own refusal with its own detail and
remedy (`antecedent_stats::adaptive_inference::CapacityError`). The detail
`looks_not_ordered` means only that the schedule is empty, starts with an empty
look or enrols no one.

| Class | Bound | Detail | What to change |
| --- | --- | --- | --- |
| declared units | 65,535 (counts are 16-bit) | `declared_units_exceeded` | split the study into declared stages |
| declared looks | 24 single-outcome looks, 65,535 repeated-measures batches, 64 participant-level looks | `declared_looks_exceeded` | enrol larger batches between looks |
| exact-law states | 1,000,000 live observed states at one look | `exact_law_states_exceeded` | simulate the procedure |
| exact-law work | 60,000,000 unit expansions | `exact_law_work_exceeded` | simulate the procedure |
| simulation replications | 1 to 1,000,000 | `simulation_replications_exceeded` | fewer replications, or several seeded requests |
| simulation work | replications x units x measurements per unit, 4,000,000,000 | `simulation_work_exceeded` | reduce the product |
| simulation memory | estimated peak bytes, the smaller soft or hard limit of the execution context's memory budget (4 GiB when it sets none) | `simulation_memory_exceeded` | fewer replications, or a larger budget |
| retained record | 64 looks of one exported record | `retained_record_exceeded` | retain fewer looks |
| artifact size | the export budget of one exported contract (at most 256 MiB) | `artifact_size_exceeded` | retain less, or raise the export budget |

Exact enumeration is bounded by the distinct histories it holds, not by
participants, so a procedure of a few hundred units is already beyond it. Large
procedures route to the whole-procedure simulation, which checks its work and
memory budget before any replicate runs, checks for cancellation at every look
and replicate, and returns a receipt: replications run, looks performed, work
planned and done (units enrolled times measurements, which is less than planned
when a stopping rule ends runs early), the largest retained state (`states`:
the cells of the observed-state tally one replication holds), the peak units and
the estimated peak bytes. Every counter is added with checked arithmetic and a
product that would wrap is refused as the largest representable work, even under
a budget of `u64::MAX`; it is never compared as a wrapped value. Planned
procedures of 600, 1,200 and 2,400 participants run on the single-outcome,
repeated-measures and participant-level simulation routes.

`ParticipantProcedure::run` runs the procedure once and retains it. Cancellation
is polled before the first batch and after each batch that does not end the run,
so it is honoured within one batch: the result holds the whole batches already
taken, its receipt counts what was done against what was admitted, and
`complete` is `false`. A cancelled run is a partial result, not a refusal, and a
history that stops short of a stopping look does not replay as a finished run.
The artifact is a separate limit again: an exported monitoring contract above its
export budget is refused as `artifact_size_exceeded` (naming the bytes needed and
the budget) by `export_contract_with_procedure_within`, and the run and its
procedure are untouched.

## The participant-level family

One family combines what trials with several responses per participant need:
three or four arms (two are accepted), participant-level randomization, three or
six binary responses per participant (any number from 2 to 32 is accepted),
historical informative priors, adaptive allocation and decision-based stopping.
`antecedent.adaptive_inference.ParticipantProcedure` declares it; the
numerics are `antecedent_stats::adaptive_inference::participant_procedure`.

**Likelihood and posterior.** Participant `i` of arm `k` has a success count
`s_i` among `m` responses that is beta-binomial: given a propensity
`p_i ~ Beta(mu_k kappa, (1 - mu_k) kappa)`, `s_i ~ Binomial(m, p_i)`, with
`kappa = (1 - rho) / rho` for the intra-participant correlation `rho`
(`rho = 0` is `m` independent Bernoulli responses). The arm mean has a Beta
prior (below). The posterior of the arm means given the completed participants
is the exact one: the likelihood of an arm is the product over its participants
of the beta-binomial mass of their counts, a function of the arm mean and `rho`.
There is no conjugate form for `rho > 0`, so it is evaluated by composite
Gauss-Legendre quadrature in the logit of the arm mean, in log space with a
log-sum-exp shift, updated from the histogram of success counts of each arm.
The probability that each arm is best, the expected loss of choosing it, the
exceedance of a margin over the control and the posterior moments all come from
that posterior; the allocation, the decisions, the simulation and the reading
of a retained history share this one implementation. Its quadrature error is
bounded by checks and read from an identity: the window of each arm is widened
and the computation repeated until the density at its edges is below `1e-13` of
its peak, panels are at most 1.5 posterior standard deviations wide, and
`ExactPosterior.probability_error` reports `|sum_k P(k best) - 1|`. In the tests
the posterior agrees with an arbitrary-precision quadrature to `1e-12`, with
dense enumerations to `5e-9`, and at `rho = 0` with the conjugate Beta route to
`1e-8`. The posterior is a function of the completed participants' counts only,
so the likelihood principle applies as it does for the one-outcome posterior.

**The correlation, declared or estimated.** A producer either declares `rho`
(`correlation`) or declares a `Beta(alpha, beta)` prior on it
(`correlation_prior`, shapes at least one), shared by the arms and frozen before
recruitment like the arm priors. Under a prior, `rho` is integrated jointly with
the arm means: given `rho` the arms are independent, so the posterior is a
mixture over `rho`, weighted by the prior of `rho` times the product of the
arms' marginal likelihoods, and every functional above is the corresponding
mixture. The correlation's own posterior mean and standard deviation are read at
every look. The `rho` integral is adaptive: a first pass over `[0, 1]` locates
the mass, the window narrows to nine posterior standard deviations about the
mean, and passes repeat until the panels are at most 3.5 standard deviations
wide and the density at the window edges (other than at 0 and 1) is below
`1e-13` of its peak. A simulation of a procedure that estimates the correlation
takes the true correlation of the simulated participants
(`true_correlation`); a declared procedure may also be simulated under another
true value to read its sensitivity to a wrong declaration. An estimated
correlation costs more per look, and a simulation is charged sixteen responses'
worth of work per response for it.

A proposal can request an aligned posterior law from this same participant model.
For a fixed correlation the arm rates are independent conditional on that value.
For estimated correlation, each pair of arm rates in the delivered law shares
the same posterior correlation node. Marginalizing the node separately for each
arm would erase their dependence and change nonlinear decision values. The
replayable decision uses weighted finite support from the native quadrature.
See [adaptive study arrival](conformance/proposals__arrival.md#adaptive-randomized-trials).

**Historical priors.** An arm's prior is an initial Beta prior updated by the
power prior of each historical source `(successes, trials, discount a0 in [0,
1])`: `alpha = alpha0 + sum a0 successes`, `beta = beta0 + sum a0 (trials -
successes)`. The discount is declared; a source of clustered participants carries
less information per response than its trial count says, and the discount is
where a producer states that. The resolved prior, every source with its
discount, the prior effective sample size `alpha + beta` and the part borrowed
from history (`sum a0 trials`) are recorded. **Borrowing is frozen before
recruitment**: it is part of the declaration identity, `amend_borrowing` accepts
a different plan only while no look has been performed, and refuses it after
the first look with `adaptive_inference.borrowing_fixed_after_first_look`
(`adaptive_assumption_violated`).

**Allocation.** One declared policy: Thompson sampling with a minimum
exploration probability. The probabilities that each arm is best are clamped
from below at the floor and renormalized (a single clamp can push an entry back
under the floor, so the clamp repeats until none is below it); every arm keeps
at least the floor at every participant, and a floor of `1 / arms` is equal
randomization. The same function (`apply_exploration_floor`) governs the
single-outcome procedures (`AssignmentRule::ThompsonBetaFloored`), so the exact
law and the simulation share it.

**Decisions at completed-participant batch boundaries.** After the participants
whose follow-up has completed are revealed (`lag_looks` after enrolment), the
declared decisions are taken in this order, and the first that holds ends the
procedure: the smallest posterior expected loss of choosing an arm below its
threshold (decide that arm); futility, when no treatment arm has posterior
probability of at least `threshold` of exceeding the control by `margin` (decide
the control; `StoppingRule::PosteriorFutility`, `StoppingSpec::PosteriorFutility`);
and the recruitment cap. A procedure that no decision ends runs its schedule and
selects the arm with the highest posterior mean.

**Two claims, never merged.** Every performed look reports a posterior claim
(`bayesian_posterior`: means, standard deviations, probability best, expected
loss, probability of exceeding the control by the margin, and the correlation's
posterior mean and standard deviation) and an anytime-valid claim
(`anytime_valid_frequentist`) in separate, labelled fields. The anytime-valid
claim is a time-uniform confidence sequence for each arm's mean, read from the
participants' success proportions (bounded, independent across participants
whatever the correlation of one participant's responses). The sequence is the
predictable plug-in empirical Bernstein betting sequence of Waudby-Smith and
Ramdas (2024): its tilts follow the running mean and variance of the arm's own
proportions, so it narrows with the data's actual spread (participant
proportions vary far less than the worst case `1/4` a Hoeffding bound assumes)
and is not tuned to a sample size. For each arm it is built from that arm's
completions in the order they arrive; under the stack-of-rewards premise the
filtration of that sequence is generated by the arm's own earlier outcomes, so
the tilts are predictable and the time-uniform bound holds whatever allocation
decided when each participant was drawn and at the data-dependent stopping time.
The miscoverage `alpha` is split evenly over the `K` arms, each sequence at
`alpha / K`; all `K` arm sequences cover their means at once with probability at
least `1 - alpha`, so every contrast between any two arms is covered at once (a
comparison with the control is built from two arm sequences and spends
`2 alpha / K`). The comparison of the data-selected best treatment with the
control is one of those contrasts and holds whatever the data selected: the
simultaneous family over all arms covers the selection, and no further
correction is applied or needed. The sequence construction is part of the
procedure, and a contract records it as `predictable_plug_in_empirical_bernstein`
(`ParticipantSpec::sequence_kind`, `SequenceKind`); `tuning_samples` is
declared and validated, and only the Hoeffding sequence reads it. This is a
finite-time theorem under its
premise, not a measured coverage of the whole procedure: every number is
`derived_not_measured`, and its calibration status is `not_measured` unless a
coverage record covers it. `simulate_participant_procedure` (Python:
`ParticipantProcedure.simulate`) runs the whole procedure end to
end and records, per replicate, how it ended and whether the sequences covered
the truth at every look and at the end; it is the entry point a calibration
design calls.

**Borrowing receipt and prior-data conflict.** `ParticipantSpec::borrowing_receipt`
(and `ParticipantHistoryReport::borrowing`) reports, per arm, every historical
source with its discount, the effective historical sample size the discounts are
worth, the effective sample size of the resolved prior and the participants whose
responses had completed. For an arm that borrowed, it also reports the
prior-data conflict: the exact probability that the arm mean drawn from the
current data alone (the declared initial prior and the participant-aware
likelihood of the completed participants) exceeds the mean drawn from the
borrowed prior, and `agreement = 2 min(p, 1 - p)`, near zero when the current data
sit entirely on one side of what was borrowed. It is a diagnostic of how far the
borrowed information is from the new data, not a test with an error rate.

**Batches are whole.** Decisions are taken only on batches of completed
participants. A retained history in which a batch whose follow-up delay has elapsed
holds participants without complete responses is refused with
`adaptive_inference.batch_incomplete`, in `read_history`, in
`retained_declaration` and when a contract with the procedure section is
consumed; a recruitment cap between two batch boundaries waits for the next one.

**Stable participant evidence.** Optionally pass `source=ParticipantAggregateSource(...)` to
`ParticipantProcedure.prepare_session`. Give a stable namespace, a caller-attested snapshot
label, the declared response count, and one `ParticipantSourceRow` per participant in enrolment
order. The native producer replays the adaptive history and checks each row's index, assigned arm,
completion status and success count. It rejects duplicate participant IDs and mismatched rows.
The session exposes `participant_source_identity` for independent retention and
`participant_observation_ids` for overlap checks; observation IDs use the namespace and stable
participant ID, so the same participant has the same ID across sibling histories and amended
enrolment order. The list identifies enrolled participants, including participants with pending
follow-up. The native interim ledger includes only completed outcomes available at each look.
The source content identity includes the order and snapshot
label, so it changes when that source changes. The artifact retains the supplied participant
IDs and aggregate counts; use identifiers appropriate for every recipient of the artifact.

When consuming a source-bound monitoring contract, supply both its independently retained
`expected_identity` and `expected_source_identity` to
`consume_adaptive_monitoring_contract_artifact`; an unbound or mismatched consumption is refused.
Replay verifies the participant-level aggregate rows the procedure reads. The caller attests
the snapshot label and retains any individual response sequences upstream. Legacy artifacts use
their original identities and contract-local ordinal
observation accounting. Use the export that includes the procedure section for a source-bound
session so the consumer can replay the assignment and stopping rules.

**Retention and replay.** `ParticipantProcedure.prepare_session` builds the
retained analysis contract of a history (the allocation probabilities, outcome
availability and the decision rule), and
`AdaptiveInferenceSession.export_contract_with_procedure` writes it with a
procedure section in `adaptive_monitoring_contract_v1`: the priors with every
source, discount and effective sample size, the correlation and responses, the
floor, the decisions and the reading (prior update, posterior claim, decision and
anytime-valid claim) at every performed look (Python:
`session.export(paradigm=..., procedure=procedure)`). A consumer rebuilds the declared
procedure through its own checks, recomputes each batch's allocation from the
completed participants and the declared priors and compares it with the retained
probabilities (`adaptive_inference.assignment_not_replayed`), replays the
decisions so the procedure neither continued past nor stopped without them
(`adaptive_inference.stopping_not_replayed`), and recomputes every stored
reading. A resealed edit of a stored reading, a borrowed discount or an effective
sample size is refused. Responses are retained as their success count (that many
ones followed by zeros); their order within a participant is not part of the
model. A procedure that stops at its first look has a single analysis and cannot
be retained under interim-look monitoring. The posterior routes of the
one-outcome result artifact refuse a contract whose units have several
measurements (`adaptive_inference.measurements_invalid`).

## Simulate the whole procedure before you run it

`simulate_participant_procedure` (Python: `ParticipantProcedure.simulate`) runs the whole participant-level loop in every replicate: recruitment in batches with follow-up delay, Thompson allocation with an exploration floor from the exact posterior of the completed participants, correlated beta-binomial responses, the posterior update, the expected-loss stopping rule, the choice of an arm, and the anytime-valid reading at every look. Each replicate's retained history is read back under the declared procedure, so the scored numbers are the ones a consumer of the sealed contract recomputes.

Per replicate it records how the run ended, whether the sequences covered the truth at every look and at the end, the false-superiority rate (a treatment comparison whose lower bound exceeds zero at any look), the selection-error and best-arm rates, regret, the stopping look, and the participants enrolled and completed. Use it to see, under a truth you choose, how early the rule stops on average, how wide the sequences are at the stop, and how sensitive the procedure is to a wrong correlation or a misleading historical prior.

These are properties of the simulation under the stated truth. They are not a coverage claim for another design, and the claim is `derived_not_measured` unless a coverage record covers it.

## Artifacts

* `adaptive_monitoring_contract_v1` holds the contract, the paradigm, the
  boundaries of an alpha-spending rule, the observation accounting and, for
  the participant-level family, the procedure section above. A fresh
  consumer sees the procedure, the stopping rule and the paradigm, replays the
  contract and recomputes the derived values, and refuses a resealed edit.
* `adaptive_inference_result_v1` embeds the monitoring contract and the
  request, and a consumer recomputes the values from the retained history.

## Intervals that can be offered

Whole-procedure coverage of an adaptive procedure is measured as a whole, over its data-generating process, nominal level, support range and boundary probes. Coverage of a fixed-sample interval at the final sample size, or of a component estimator, does not substitute. Read `result.inspect().calibration` for the status of what you hold.

`AdaptiveInferenceSession.measured_interval(request)` seals and replays the result, builds the interval from the retained history and resolves it against the current coverage record. The cells below are those a coverage record measures; for them the calibration status is `calibrated` while a record currently attests the cell. Any other procedure, prior, threshold, exploration mass or look schedule still reports its interval, annotated `not_measured` or `outside_measured_scope`, because a record for one cell never covers another. Calibration never gates the interval; only a result that carries no interval of the asked kind (a stopping decision, for example) refuses, with `route_not_supported`.

| Cell | Interval | Planned size | Does not say |
| --- | --- | --- | --- |
| Thompson, uniform Beta prior, two arms, posterior-probability stopping at 0.90, 0.95 or 0.99, two looks | equal-tailed credible interval of the second arm's success probability at its last look | planned horizon 100 to 400; prior-predictive calibration | pointwise coverage at fixed truths near equal arms; the contrast; another prior; outcome delay |
| Epsilon-greedy (exploration 0.3), repeated measures, final analysis only | Wald interval of the weighted contrast (subject means, variance-stabilizing weights, floor 0.01) | 300 to 1,200 subjects | a stopping look; delay; exploration below 0.3 |
| Epsilon-greedy, bounded outcomes | time-uniform confidence sequence of the second arm's mean or of the contrast at any look | planned horizon 200 to 800 | tightness |
| Fixed 1:1 randomization, group sequential (three looks, O'Brien-Fleming-type, two-sided, alpha 0.05) | repeated confidence interval of the effect at the last performed look | 120 to 480 units | stagewise-adjusted estimates and p-values (closed); adaptive assignment |

A fixed-level Wald interval read at a data-dependent stopping look is not offered: a posterior-probability stopping rule selects on the data, so a fixed-level interval at that look has no pointwise guarantee. The confidence sequence is the interval for a stopping look. An exploration mass of a few units also leaves the weighted scores too heavy-tailed for a normal interval, and a Thompson posterior at exactly equal arms is a named boundary where a fixed-truth coverage claim is not made. The Thompson posterior is exact under its prior, which is why the prior-predictive calibration is what supports the credible interval.

## Refusals

| `reason_code` | When |
| --- | --- |
| `adaptive_contract_incomplete` | an element of the retained contract is missing; the detail names it (`adaptive_inference.policy_history_missing`, ...) |
| `adaptive_assumption_violated` | noncompliance, outcome-dependent delay, or a borrowing plan amended after the first look |
| `adaptive_design_ignored` | a fixed-sample analysis of adaptive data (`fixed_sample`) |
| `quantity_semantics_mismatch` | an interval of the whole procedure that names no result (`interval`) |
| `route_not_supported` | an incoherent, unpaired or undelivered procedure cell (`adaptive_inference.cell_incoherent`, `pairing_not_supported`, `cell_not_delivered`), an interval of a result that carries none, or an export above its budget (`adaptive_inference.artifact_size_exceeded`) |
| `invalid_argument` | a malformed declaration, a look or unit index out of range, or another [capacity](#capacity) bound exceeded |

## Python

`antecedent.adaptive_inference` exposes the facade: `AdaptiveDesign` (the retained
contract; any element may be `None` and is then refused by name),
`AdaptiveInferenceSession.prepare`, `analyze` (also `analyse`) with one request class per paradigm
(`BayesianPosterior`, `PosteriorStopping`, `AdaptiveWeighting`, `ConfidenceSequence`,
`GroupSequential`), `fixed_sample` (always refused for adaptive data), `interval`
(always refused, `quantity_semantics_mismatch`; use `measured_interval`), `interim_evidence`, `export`,
`consume_adaptive_monitoring_contract_artifact`,
`consume_adaptive_inference_result_artifact` and `procedure_matrix()`. The
participant-level family is `ParticipantDeclaration` (with `ArmPrior`,
`HistoricalPrior`, `ParticipantDecisions`, `FutilityRule`, `AnytimeSettings`),
`ParticipantProcedure.declare`, `simulate` (with a work receipt, admitted against the
memory limit of the `Execution`), `simulate_history`, `read_history`, `amend_borrowing` and
`prepare_session`, and `AdaptiveInferenceSession.export(paradigm=..., procedure=...)`.

### Named Python readings

Results retain their method and standing, with a method-specific typed `payload` rather
than positional `values`. Bayesian posteriors expose `payload.arms`, each with `alpha`,
`beta`, `mean`, `variance`, `probability_best` and `expected_loss`. Posterior stopping
exposes `best_arm`, `probability_best`, `expected_loss` and `stop`. Adaptive weighting
exposes `estimate`, `variance`, `units`, `effective_units` and `max_weight_share`.
Confidence-sequence payloads name the arm readings and contrast bounds. Group-sequential
payloads name each look's `critical`, `statistic` and `spent`, with `stopped_at=None`
when no stopping event occurs. These numerical readings carry no whole-procedure coverage
claim.

Use `result.inspect()`, `result.to_dict()` and `result.to_rows()` for notebook review
and independent editable exports. `session.export(request)` is the explicit
request-selected bytes export, and `session.export(paradigm=...)` exports the
monitoring contract. Shared `ant.load(...)` invokes the same native artifact consumers
and returns the specialized consumed type.

## Related

- [Refusal codes](reference/refusal-codes.md#structured-refusals-and-their-remedies) for every `reason_code` named on this page.
- [Plan power and sample size](guides/power-and-sample-size.md) for group-sequential plans.
- [Evaluate a policy that changes with what you observe](sequential-evaluation.md).
- [Inference from adaptive procedures](guides/composed-uncertainty.md#uncertainty-of-an-adaptive-procedure) and [transported policy and adaptive source](guides/transported-decisions-and-measurement.md).

The Rust `AdaptiveDesignContract::analysis_units(look)` returns a `Result`: a valid
zero-based look yields the enrolled units whose outcomes are available, while an index
at or beyond `looks()` returns `invalid_argument` with detail
`adaptive_inference.look_out_of_range`; propagate or handle the
refusal. `observation_id(unit)` likewise returns a `Result` and refuses indices at
or beyond `units()` with `adaptive_inference.unit_out_of_range`. Futility declarations require
`StoppingSpec::PosteriorFutility` with a finite
margin in `[0, 1)` and a finite threshold in `(0, 0.5)`.
