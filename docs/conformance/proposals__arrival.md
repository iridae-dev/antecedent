# Arrived-study execution

**Suite path:** `assurance/verification/conformance/proposals/arrival`

The independent binary SCM is X→Y with selection confined to root X.
The source experiment assigns X; Y=I(U<0.2+0.6X), U uniform on [0,1].
The shared Y mechanism identifies the target interventional distribution.
Counts (80,20) at X=0 and (20,80) at X=1 produce means 0.2 and 0.8 and
contrast 0.6. Rust uses 100 observations per arm; Python scales each arm to
250 observations. The observed count total must equal the original planned
sample size, rather than a caller-supplied row-count label.

The executing test consumes this pin, the original repair/ranking consumers,
checked transport/z-transport formula binders, and the original finite compiled
evaluator. Its artifact retains every original artifact and complete base/arrived
provider, counts, actual population/intervention/snapshot binding, full atom law,
proof, expression and measured work. Fresh Python consumption independently
reconstructs these inputs. Sampling uncertainty remains not_measured; these tests
are acceptance examples, not calibration or interval validation.

## Adaptive randomized trials

Before the trial runs, build a `proposal_arrival.AdaptiveArrivalPlan` using the
participant procedure identity, stable participant namespace, enrollment cap,
arm indices, and outcome contrast. Set `StudyCandidate.arrival_requirement` to
`plan.requirement()` before repairing and ranking the candidate. The original
proposal now records the producer protocol, ordered scientific quantities,
required source representation and sample-count rule. `up_to_planned` permits
early completion under the replayed procedure's stopping rule.

When the trial arrives, supply the monitoring artifact and independently
retained byte, monitoring-contract, and participant-source identities in an
`AdaptiveArrivedStudy`. Use the original `ProposalBundle.recompute_decision`
with the ranked candidate and unchanged decision contract. When loading a
bundle later, also supply the original repair and ranking artifacts and the
independently retained proposal identity. Export the join and retain its byte
identity separately for `consume_arrival_decision`.

The native adapter replays allocation, interim looks, stopping, and the final
participant evidence. It requires completed outcome follow-up and data in both
arms. The mean representation supplies a model-conditional contrast for
affine expected utility. `plan.requirement(representation="joint_draws")`
supplies paired arm-rate posteriors and an optional contrast to the original
compiled decision. The retained procedure determines the correlation model.
Declared zero correlation uses the original deterministic Beta quantile grid.
Declared nonzero correlation uses the native beta-binomial quadrature at that
correlation. Estimated correlation uses the native posterior mixture. Its node
weights account for the marginal likelihood of every enrolled arm, and both
reported rates in each row are evaluated at the same correlation node.

For correlated models, the compiler compresses each conditional arm grid into
equal-mass bins represented by their mean rates. It carries the product of the
two bin masses and the correlation node's posterior mass as the weight of the
aligned row. The contrast reads those same rates. Each row represents posterior
parameter uncertainty. Realized-outcome demands receive a typed refusal, and
historical replay records `not_checked` for currentness.
The [adaptive acceptance test](../../python/tests/test_adaptive_proposal_arrival.py)
checks the contrast, nonlinear utility, and dependence between the arm rates
against independent integration. It also checks identity refusal, receipt replay,
and current standing after withdrawal.

## Longitudinal joint arrival

`LongitudinalArrivalPlan` binds a finite-history design, its Dirichlet prior and
the ordered mean coordinate of each declared treatment schedule. The candidate
is an observational study jointly measuring the named treatment, history
variables and outcome; it retains `plan.requirement()`. The original ranking must retain its aligned
joint prior. `LongitudinalArrivedStudy` supplies the native compiled design
artifact and an independently retained byte identity. Recomputing through the
original bundle replays the complete episodes and posterior mechanism draws;
the existing decision compiler evaluates the resulting aligned law. A retained
join can be replayed with `consume_arrival_decision`.

This route requires the exact planned number of complete episodes: its source
does not establish an early-stopping rule. Coordinates use `schedule:<world>`
and the schedule length as horizon. Assignment-code, history-state, outcome-name and unit
mappings are declared in the plan; the numeric episode source does not prove
those labels. The producer's sequential exchangeability, consistency and
sampling assumptions remain explicit, and the static repair classification
does not establish them. The posterior is model-conditional, calibration is not
measured, and source currentness is `not_checked`. The
[longitudinal acceptance test](../../python/tests/test_longitudinal_proposal_arrival.py)
compares a nonlinear decision against the native producer's paired posterior
rows and checks replay and mismatched evidence refusals.
Current-use registration requires a namespace bound in `LongitudinalArrivalPlan`
and exact replayed episode membership. Withdrawal blocks current use and the
historical receipt still replays.

## Adaptive choice experiments

`AdaptiveChoicePlan` declares an adaptive choice experiment before any respondent
is enrolled: the attributes and profiles, the admissible choice sets (the design
space), the tasks each participant answers, the task-selection rule, the looks and
optional stopping margin, the participant namespace, and a finite prior over profile
weights. Its `requirement()` is attached to the candidate before repair and ranking,
so the plan identity is part of the proposal. `AdaptiveChoiceArrivedStudy` delivers
the task and response log (`AdaptiveChoiceLog`) with its independently retained byte
identity, and the original `ProposalBundle.recompute_decision` replays it through the
unchanged decision contract. `consume_arrival_decision` replays the join.

The native adapter authenticates the log against the declaration before it computes
anything. It refuses a log with a missing selection record, a randomized selection
whose recorded probabilities are not positive, normalized and equal to the rule's
own probabilities on the recorded history, a task outside the design space or
repeated within a participant, a response outside the presented task, duplicate,
misordered or unmatched rows, a stop later than the first look at which the declared
margin is met, a stop before the rule or the cap is reached, a plan that differs
from the proposal protocol and a changed retained identity. A deterministic rule has
one admissible selection, so a presented task that the rule would not have chosen
from the recorded history is refused as selection that depends on unrecorded
information; under a randomized rule any task in the recorded support is admissible
and the draw itself is attested by the host.

Because each selection depends only on earlier recorded rows, the selection factors
of the joint probability of the realized path do not involve the profile weights.
They cancel when the hypotheses are normalized, so the choice likelihood of the
realized tasks is valid under the adaptive design. Responses follow a Luce choice
model over profile weights supported on the grid of positive multiples of
`1 / resolution`, so the posterior is an exact enumeration; `joint_draws` delivers
its aligned rows and weights to the decision compiler and `mean` delivers the
profile means. The acceptance test compares both against an enumeration that
includes the recorded selection probabilities in the full path probability. The
posterior is model-conditional, its calibration is not measured, source currentness
is `not_checked`, and participant rows and their snapshot are caller-attested.
Registration for current use requires the response identities
`<participant>#<position>` of the replayed log in the plan's namespace, and
withdrawing the source blocks current use while the historical receipt still replays.
See the [acceptance test](../../python/tests/test_adaptive_choice_arrival.py).

## Expected summary

Top-level keys: `active_mean, active_probabilities, arm0_counts, arm1_counts, calibration, contrast, control_mean, evidence_kind, evidence_proposition, evidence_roles, evidence_source, inference, limitations, oracle, python_sample_size, rust_sample_size, schema_version, scm` (18 fields).
