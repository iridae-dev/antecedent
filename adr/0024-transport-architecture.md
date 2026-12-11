# ADR 0024: Transport

Transport is structural population transport: identifying and estimating an effect in a
target population from source experiments and observations. It is not statistical
prior or evidence transport (`antecedent.priors`). A transported effect is a scientific
result, so transport compiles through `Study` like every other capability (ADR 0032):
through a transport identification layer and multi-source data identity (ADR 0022). It does
not have a workflow of its own.

Classical sID completeness is scoped to the experimental-information family of Bareinboim
and Pearl, "A General Algorithm for Deciding Transportability of Experimental Results"
(arXiv:1312.7485v1). The API can represent finite catalogs that the theorem does not treat
as its input family, and completeness is never claimed for those catalogs or for
limited-experiment contracts.

## Four layers

A type or function belongs to exactly one:

| Layer | Owns | Must not own |
| --- | --- | --- |
| Theoretical evidence availability | What the named theorem family treats as given (observed variables, allowed experiments, distribution family) | A particular supplied table, learner or thread budget |
| Concrete supplied catalog | Environments, regimes, bindings, target sampling the caller has | Completeness claims; an implicit `do(A,B)` from `do(A)` and `do(B)` |
| Statistical provider | How a certified factor is estimated (exact supplied tables, empirical frequency tables, learners) | Identification search; physical execution policy |
| Physical execution | `ExecutionContext` budget, cancellation, kernels | Scientific meaning of a formula or catalog |

`antecedent-learn` (ADR 0023) is a statistical provider when a transport route consumes it,
never a transport identifier.

## Theorem families

`TheoremScope` names the family, its pinned reference and version, graph assumptions,
observed variables, allowed experiments, distribution family, query scope, outcome
guarantees and implemented computation limits.

- **Classical sID.** Completeness applies only to its stated mathematical input family.
  The implemented computation is the sound subset (direct, S-admissible standardize),
  target-only observational truncated factorization and multi-node c-component recursion.
- **Finite-catalog search.** Sound search over a supplied `EvidenceCatalog`. Missing a
  factor in one derivation does not prove that no other catalog-supported formula exists.
  It is not a completeness theorem.
- **Limited-experiment (z) contracts.** A separate family, named so that it cannot inherit
  sID completeness.

## Typed outcomes

`TransportOutcome` is the caller-visible result. Callers match variants and reason codes
and never parse prose. Each outcome carries a stable reason id and an optional factor or
graph location. Reason codes are registered in `contract/reason_codes.toml`.

| Variant | Meaning |
| --- | --- |
| `Identified` | A sound implemented rule produced a formula |
| `ProvenNonTransportable` | A checked impossibility witness for the named theorem family |
| `NotCertified` | No implemented sound rule applies |
| `InvalidInput` | Query, diagram or catalog failed validation |
| `MissingEvidence` | A required available regime or provider input is absent |
| `MissingProvider` | A statistical provider required by a certified factor is absent |
| `UnsupportedEvaluator` | The formula is identified but this evaluator does not run it |
| `SupportFailure` | A stage-specific support coordinate failed |
| `NumericalFailure` | Evaluation failed numerically after a certified formula |
| `BudgetCancel` | Step, memory, recursion or cancellation budget exhausted |

A missing experiment is `MissingEvidence`, never `NotCertified`. Budget exhaustion never
claims impossibility. A proven impossibility is a witness, not a refusal to certify.

## Support coordinates

Transport support is stage-specific:

- **Identify**: graph class × evidence setting × target functional × observation contract.
- **Evaluate**: evaluator × evidence setting × target functional.
- **Uncertainty**: uncertainty method × evaluator × observation contract.

The support model (ADR 0032) holds the status of each cell.

## Intervals

A transported effect, a transported policy or regime value and an inverse query each return
an interval, not a point. A point hides the sampling of the source and of the target, which a
transported value always carries.

| Route | Method |
| --- | --- |
| Transported effect and cohort value | Variance of the transported estimate that sums the source and the target sampling terms, by influence function or by joint resampling of source and target rows |
| Joint Bayesian transport, measurement-model transport | Quantiles of aligned joint draws of the source and target parameters, so coupling through shared parameters is kept |
| Transported policy and regime value (`evaluate_transported_policy`, sequential evaluation) | Aligned-draw propagation of the transported mechanisms through the policy; whole-unit resampling for logged trajectories |
| Composed transport (parts that compose) | Aligned-draw propagation with the declared dependence between the parts |
| Inverse query | The set of actions or targets whose forward value is not rejected by the inverted test of the forward interval: Fieller-type for a ratio, the aligned draws' region where the forward claim supplies a law |

Each interval states its premises: independent source and target samples, positivity, the
transport premise and the declared dependence between composed parts. A premise that is
undeclared refuses; it is not assumed. The interval is measured at its own coordinate, and the
record of a component, of the point route or of another route stands for none of it.

## Joint Bayesian transport scope

The measured scope of joint Bayesian transport covers many sources and many covariates, with
unequal source sizes and noise variances and several target designs. Resource bounds come
from the execution context's budgets and memory limit, never from fixed maxima on draws or
parameters; a request the budget cannot admit refuses as `execution_resource_limit` with
nothing allocated.

## Catalog and identity

- The optional catalog is encoded on `TransportQueryWire`, so environment coordinates,
  separate regime identities, intervention values, measurements, projections, bindings,
  weights and target sampling participate in the query and identification identity. A
  flattened `source_experiments` list is a compatibility view, never a replacement for
  supplied catalog semantics.
- Python identification and prepared transport forward the full catalog. A query without a
  catalog keeps its existing wire representation, and new optional fields default to
  absent.
- `antecedent-core` owns `TheoremScope`, `TransportOutcome`, the stage-specific support
  coordinates and the catalog records (`Environment`, `EvidenceRegime`, `EvidenceCatalog`,
  bindings, target sampling).
- `TransportIdentifier` tries target-only identification before demanding a source
  experiment. A causally sufficient target graph permits its observational truncated
  factorization with an empty source catalog. An invariant graph with latent confounding
  does not manufacture a target experimental distribution. Required evidence that is
  missing is `MissingEvidence`.
- Transport identification lowers `TransportFormula` into the `antecedent-expr` arena.
  Inspection and the identification digest name the lowered Direct, Standardize or
  Recursive formula. Symbolic interventions use an explicit wire marker, never a JSON `NaN`.
  Expression digests include their durable derivation records. A population or regime swap
  is a different `ExprId` and fails certificate bind.
- Trial-IPW estimation requires a Direct or Standardize formula and available evidence.
  Recursive factorization, `NotCertified` and `MissingEvidence` refuse estimation.

## Two-step temporal transport sequence

The two-step sequence (`antecedent_identify::sid::temporal_sequence`) reuses the finite
temporal machinery of ADR 0021 in one place: `unroll_two_slice` builds the explicit
two-slice diagram from a lagged `TemporalDag` template through `TemporalDag::unfold` under
a `TemporalIndexer`, so parents before the first slice are dropped and the initial state is
fixed rather than modelled. It is a fixed-horizon (two), hard-sequence claim on an explicit
diagram, decided by classical sID with a discrete exact provider. It does not use the
response-curve functionals or the `TemporalDag` attachment of a response query, and its
artifact is its own format (`temporal_transport_sequence_v1`). Its value returns an interval
under the rule below.
