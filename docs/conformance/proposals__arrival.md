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
arms, then supplies a model-conditional posterior mean contrast to the same
compiled decision path. This producer currently supplies means for affine
expected utility. A successful replay records `not_checked` for currentness.
The [adaptive acceptance test](../../python/tests/test_adaptive_proposal_arrival.py)
checks the contrast against independent quadrature and exercises identity refusal.

## Expected summary

Top-level keys: `active_mean, active_probabilities, arm0_counts, arm1_counts, calibration, contrast, control_mean, evidence_kind, evidence_proposition, evidence_roles, evidence_source, inference, limitations, oracle, python_sample_size, rust_sample_size, schema_version, scm` (18 fields).
