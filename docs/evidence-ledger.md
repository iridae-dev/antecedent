# Bring in external evidence and synthesize studies

Use the evidence ledger when a result combines evidence from more than one place
(studies to pool, a prior to borrow from, a claim transported from another
population) and you need to know that nothing was counted twice and what a later
revision invalidates. The ledger records which observations, experiments, priors,
fitted models and external claims contributed to each result, how they overlap,
and what changed afterwards. Evidence that re-enters an analysis is not new
evidence, and overlap that is not declared stays unknown: independence is never
assumed.

## Minimal call

Declare each source with its row-level observation identities, then combine. The
ledger checks overlap before it computes any number:

```python
from antecedent import evidence_ledger as el

ledger = el.EvidenceLedger()
a = ledger.add_source(el.SourceDeclaration("study_1", "observation_set",
                                           observations=el.rows("cohort", range(0, 40))))
b = ledger.add_source(el.SourceDeclaration("study_2", "observation_set",
                                           observations=el.rows("cohort", range(40, 90))))
pooled = ledger.pool_summaries(
    "pool", [el.StudySummary(a, 1.0, 1.0), el.StudySummary(b, 3.0, 4.0)]
)
synthesis = pooled.value                     # SynthesisOutcome; pooled.refusal is None
synthesis.value.estimate                     # 1.4: inverse-variance weights 1/1 and 1/4
synthesis.mass.distinct_observations         # 90: each observation counted once
synthesis.claim_class                        # "point_only"
ledger.pooled_interval(synthesis.result)     # 95% interval with its calibration slot
```

`StudySummary(source, estimate, variance)` binds a study's estimate and sampling
variance to the source it came from. If the two sources had shared rows, or one
had been declared without `observations`, `pooled.refusal` would carry
`evidence_double_counted` or `evidence_overlap_unknown` instead of a value; the
codes and their remedies are listed under
[evidence ledger refusals](reference/refusal-codes.md#evidence-ledger).

## Boundary

| Item | Supported | Refused |
| --- | --- | --- |
| Sources | observation sets, experiments, priors, fitted models, external claims, with row-level observation identities and a derivation lineage | observations that are not declared are *unknown*, not independent |
| Overlap | independent (known, disjoint), shared (counted once, with repeated slots reported), unknown | pooling shared or unknown sources as independent |
| Re-entry | duplicate, transform, subset, prior plus likelihood, external claim built from used data are detected from lineage and rows | silent double counting: `evidence_double_counted` |
| Combinations | statistical pooling, Bayesian borrowing, causal transport, evidence reuse, repeated observation use (five distinct operations) | an operation does not imply another |
| Transport | a transported claim carries its source populations, selection-diagram digest and assumptions | counting one source as native target data and as transported |
| Revision | add, update, replace, withdraw, supersede, revalidate-downstream, each with an identity and a downstream classification | using a withdrawn or superseded source, citing a stale result |
| Uncertainty | point values; an assumption range for unknown dependence; a 95% pooled-mean interval reported with its calibration status | a posterior, or an interval for a result that has no interval construction (a borrowing posterior, a dependence range) |

## Mass accounting

A result counts each observation once. For sources with `n_i` declared
observations and a union of `u`, the account reports `sum n_i` declared slots,
`u` distinct observations and `sum n_i - u` repeated slots. A duplicate adds
slots but no observations. A source with no declared observations cannot be
accounted and is listed as unknown.

## Combinations

| Operation | Needs | Supported when |
| --- | --- | --- |
| Statistical pooling, independent | two or more sources | every pair is known and disjoint |
| Statistical pooling, declared covariance | summaries and a full covariance | the covariance has cross terms (shared or unknown overlap), or the sources are known and disjoint |
| Statistical pooling, assumption range | a correlation interval inside `(-1/(k-1), 1)` | always; the result is an assumption range |
| Bayesian borrowing | priors (kind `prior`) and likelihood sources | likelihood sources pairwise independent and every prior's data origin disjoint from them |
| Causal transport | transported claims (with identity) and native evidence (without) | native and transported evidence share no observations |
| Evidence reuse | a valid existing result | the result is not stale, withdrawn or replaced |
| Repeated observation use | sources with known observations and a named stage | always; the result is flagged `data_reuse` |

A prior elicited without data is declared with an empty observation set; it
overlaps nothing, including undeclared evidence.

## Rolling errors and evaluation

For shrinkage reconciliation, register a source for the ordered error matrix. Give
one pair of ledger source IDs per error row. Each pair names the training evidence
and test observations for the forecast that produced that row.

```python
errors = ledger.add_source(plan.rolling_error_source("rolling errors", origin_pairs))
reconciled = forecast.reconcile(plan, ledger=ledger, rolling_errors=errors)
```

Reconciliation checks the exact registered sample. At every origin, the training
and test observations must be known and disjoint. A test observation may enter
training at a later origin. Withdrawing or replacing a source used by an origin
makes the error set unusable for a new reconciliation.

In Rust, `ErrorCovarianceDeclaration::rolling_error_source` creates the source
declaration and `reconcile_rolling_nowcast` checks it before projecting the draws.
Update exhaustive Rust matches to handle `Lineage::RollingErrors` and initialize
`rolling_errors` in direct `LineageWire` literals. Ledger artifacts containing this
lineage require a reader that supports `evidence_ledger_rolling_errors_v1`.
Existing ledger artifact identities and bytes are preserved.

Predictive assessment takes one rolling source per predictor through
`assess_rolling` in Rust or the `ledger` and `rolling_sources` arguments in
Python. Conformal calibration takes one through `calibrate_rolling` in Rust or
the `ledger` and `rolling_source` arguments in Python. Each source supplies
one test observation per origin in the same order as the scored cases and
supplies the fit declaration for those cases.

For stacking and mechanism revision, use a rolling source in the validation
membership. The ledger checks each test set against its own training set.
Proposal, selection, and earlier validation checks still compare the scored
test observations with the observations those roles used.

## Revision

Each operation is atomic: a refused request leaves the ledger unchanged. The
operation identity chains the previous operation, so the head identity binds
the whole history.

- `update` only grows a source; `replace` corrects it; `supersede` replaces a
  fitted model or an external claim with a newer one; `withdraw` retracts it.
- A result is classified `still_valid`, `recompute` (an input changed and a
  successor exists) or `withdrawn` (an input it cannot do without is gone).
  Dependence flows through source lineage, so a model built from a withdrawn
  source is lost with it.
- A recomputation names the result it replaces; the original is preserved and
  unusable.

## Summary-data numerics

The synthesis numerics compute the numbers the ledger supports:

- generalized least squares pooling with a full covariance, `1'S^-1 y / 1'S^-1 1`
  with variance `1 / 1'S^-1 1`; a non positive semidefinite covariance is
  refused, a singular one has no weights. On admission, each diagonal entry
  must match the corresponding study's positive sampling variance within
  relative tolerance `1e-9`. Reorder both axes when reordering studies.
  Stored GLS records retain the covariance and estimates only. Replay cannot
  independently recover the originally submitted marginal variances.
- random effects by DerSimonian-Laird moments or restricted maximum
  likelihood, with Cochran's `Q`, `tau^2` and `I^2`;
- normal-normal hierarchical borrowing with a declared finite prior on
  `tau`, evaluated as an exact finite mixture;
- an exact envelope of the pooled estimate and variance over a declared range
  of one common correlation. The extremes may be interior (the variance of two
  studies peaks at `rho = s_min / s_max`); the stationarity quadratic is
  solved exactly. The envelope is labelled `assumption_range`.

## Facade and lifecycle

`StudyBuilder::evidence_ledger` returns a session that holds the ledger and the
numbers computed over it. Each combination (`pool_summaries`,
`random_effects`, `hierarchical_borrowing`, `dependence_range`,
`transport_claim`, `reuse_result`, `repeat_observations`) is registered with
the ledger first, on a staged copy, so shared or unknown overlap and a retired
source are refused before any number; the numbers are then computed and the staged ledger is committed only when
both succeed. `revise_source` applies add, update, replace, supersede and
withdraw and returns the downstream classification. `synthesis` refuses a
result that is no longer valid, so stale numbers are never served, and
`pooled_interval` reports a 95% interval with its calibration status, which is
`calibrated` only when a current record covers its exact construction and scope.
Fixed-effect Wald and HKSJ intervals have separate calibration keys. An HKSJ
interval at a study count other than 20, 25 or 30 is annotated `not_measured`: a
strong-heterogeneity five- or fifteen-study record cannot attest an unknown study family.

For independent Gaussian study estimates sharing one marginal mean, use the
equal-study Gaussian workflow: Rust `pool_gaussian_studies(...)`, followed by
`pooled_interval(result)`. In Python, select
`random_effects(..., method="equal_study_gaussian")`, then
`ledger.pooled_interval(outcome.value.result)`. Study variances may be unequal and unknown;
independent Gaussian random effects satisfy the common marginal mean model.
Unequal fixed means and dependent study sources do not. Equal study weights,
empirical study-level variance and a Student reference form the distinct
`independent_gaussian_study_t` construction. Its coverage design spans
moderate-heterogeneity designs at 5/10/15/20/25/30 studies and
homogeneous and strong-heterogeneity designs at 5/15/30, at per-study sizes 75/100/200.
Its records are separate from the HKSJ records and do not touch the DL/REML numerical recipes.

Calling DL/REML `random_effects` without the Gaussian option selects the DL/REML
construction; there is no automatic fallback between constructions.
A result with no numbers refuses; a borrowing posterior or an assumption range has no
interval construction and refuses `route_not_supported`
(`evidence_ledger.interval_construction_unavailable`). Fewer than 5 or more than 30 studies,
or a construction without a current matching record, still reports the interval, annotated
`not_measured` or `outside_measured_scope`.


`refresh` with added or retired evidence:

| | |
|---|---|
| keeps | every result whose sources are untouched (`still_valid`) with its numbers; the operation history, chained onto the head identity |
| recomputes | nothing automatically: a result whose input changed is classified `recompute` and is refused for use until a combination over the replacing sources is registered with `replaces` set |
| refuses | the whole batch when one change is refused by the ledger (all-or-nothing); a withdrawn result's numbers; any use of a retired source |

The session a refresh is called on is untouched either way. A hierarchical
borrowing over prior sources is accounted in the ledger and computed in the
session, but the stored synthesis format carries one summary per source, so
the export lists such a result in `not_carried` instead of dropping it.

## Artifact

`evidence_ledger_v1` stores every operation with its declaration, identity and
effect, the head, the state digest and optional syntheses bound to ledger
results. A consumer replays the operations through the ledger, recomputes the
syntheses and refuses a stored identity, effect, value, covariance or range
that does not replay, including a consistently resealed edit.

## Python surface

`antecedent.evidence_ledger.EvidenceLedger` is the session: `add_source`
(a `SourceDeclaration` with `rows(domain, keys)` observation identities and a
`Lineage`), `account_observations`, `pool_summaries`, `random_effects`,
`hierarchical_borrowing`, `dependence_range`, `transport_claim`,
`reuse_result`, `repeat_observations`, `revise_source`, `synthesis`,
`refresh` (returns a new session and leaves this one untouched) and `export`.
A refused request leaves the session as it was. The combinations, `revise_source`
and `refresh` return an `Outcome`: a refusal is `outcome.refusal`, with its
registered code and `evidence_ledger.*` detail, and
`antecedent.outcomes.require_success(outcome)` raises it as an
`EvidenceLedgerRefusal` instead. `add_source`, `synthesis` and `pooled_interval`
raise `EvidenceLedgerRefusal` directly. `pooled_interval` returns a mapping with
`lower`, `upper`, `level` and the calibration slot under `calibration` (naming
the coverage record when one attests), and raises for a result with no interval
construction.
`consume_evidence_ledger_artifact` replays the operations, recomputes the
syntheses and refuses another retained identity.

### Python persistence and composition

`ledger.export(...)` returns a typed `ExportedArtifact`: `bytes(artifact)` are the container,
`.expectation` the identity to retain, and carried/not-carried export receipts sit in immutable
`.metadata`; no summary silently becomes a replayable synthesis.
`ant.load(bytes(artifact), expected=artifact.expectation)` replays it through the ledger
consumer. Retain the expectation separately from the container.

A scalar `SynthesisOutcome` can use `outcome.as_mean_source(quantity=...)` for
decision or inverse-query composition. Explicitly declare the pooled quantity's units,
population and regime. Evidence and lineage remain attached; an assumption range without
a point, or a pooled interval without support, cannot become a mean or a law.

The ledger records which evidence a result used, not which methods produced it. Each
analysis result that enters the ledger carries the provenance of its own route
(`outcome.citations()`: the published sources and the documented deviations from
them), and `antecedent.citations.bibliography(*results)` lists the sources of a whole
study once. See [cite the methods behind a study](guides/citing-a-study.md).

## Where next

- [From a new experiment to the next study](tutorials/experiment-to-next-study.md) registers a fitted model, an experiment and a mapping in a ledger and follows a withdrawal downstream.
- [Scientific bridges](scientific-bridges.md) declares how one study's estimand maps onto another's before they are combined.
- [Decision evidence](decision-evidence.md) carries a pooled point value into a decision.
