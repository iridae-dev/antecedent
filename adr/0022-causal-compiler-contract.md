# ADR 0022: Compiler contract, identity and caller surface

Antecedent is a causal compiler at the public boundary: a typed question and declared
evidence compile into an inspectable, supported scientific contract that can be executed
repeatedly without silently changing its meaning. Compilation may also produce a
structured refusal, or an incomplete contract with explicit obligations. Prepared scores,
retargeting, temporal and Bayesian contracts and uncertainty evidence survive composition.

## Practitioner handle

`PreparedStudy` (Python `PreparedAnalysis`) is the only practitioner handle. The causal
contract is an immutable companion value built from the products the staged engine already
computes. A durable contract is a value; a prepared handle binds that value to runtime
data, caches and execution resources. Neither is a serialized `Study`.

- There is no `CausalProgram` builder, no second engine and no new compiler crate. Stage
  names are stable and pass ordering is never a user-managed protocol. `antecedent-expr`
  is the identified-functional IR.
- Interventions that compute a value are a separate typed value language in
  `antecedent-core` (`ValueExpr`, carried by `Intervention::Transform` and
  `Intervention::Assign`), compiled into `antecedent-model` overlays. Their wire encoding
  enters the target identity only when such an intervention is present. A program is
  supported separately for simulation, counterfactual execution and observational
  identification, and identification accepts only programs that reduce to a hard level.
- "Ready plan" is not a public name.

### Lifecycle

A caller prepares an immutable study, branches it and executes each branch.

```python
study = ant.prepare(data, graph=graph, query=query, inference=ant.Frequentist(), execution=ant.Execution(seed=1))
branched = ant.rebind(study, data=new_data)
outcome = ant.estimate(branched)
```

`ant.analyze(...)` is that prepare followed by estimate, the one-shot form of the same
study. Rust builds the same study with `StudyBuilder` and `Study::prepare`, then
`estimate`. `Study::run` is identify, prepare, estimate and optional refute; a combination
that only works inside it cannot be supported.

- **Frozen at prepare:** schema (names, types, order); the graph or `AcceptedGraph`, or a
  supported graph-posterior object; query identity; identifier; observation, transport and
  interference assumptions; target-population bindings.
- **Estimate:** same-schema data; estimator numeric knobs, latency, seeds, bootstrap;
  `ExecutionContext` budget and cancellation. Estimate never re-identifies and never
  recompiles the logical plan.
- **Refute:** the same frozen identification and estimand, with schema-gated data and suite
  configuration.
- **Re-prepare:** any frozen field that changes, including a schema mismatch. Changing a
  frozen field on refresh is an error, never a silent recompile.
- Every supported prepared envelope identifies once at prepare: generalized-adjustment PAG
  envelopes, bidirected-ADMG general-identification functionals, and static and DBN
  graph-posterior per-atom identification (DBN atoms also retain their finite unfolding
  indexers). Estimate and same-schema refresh reuse those products and emit
  `exec.identify.cached`. Unidentified posterior atoms keep their mass. Progress sinks
  receive `identify.compute` exactly when identification is computed. The only
  identify-per-click exception is sharp regression discontinuity: prepare caches no
  product, each estimate re-identifies with the declared `rd_config` as premises, the
  prepared contract's identification slot is `unavailable:identified_per_execution`, and
  each executed claim carries the identification that call produced.
- Data-dependent prepare products reuse a named product, never a blanket "prepared means
  structural": identification and product identities (not scores, folds or posteriors); a
  score table under the identification certificate (not a new target population); shared
  designs and folds rebound on refresh (not identification); empirical support and overlap
  as an execution report on the current snapshot (not matrix support); temporal regularity
  in the support and snapshot identity (not `I(h)`); Bayesian draws and prior mapping in
  the inference binding (not identification status or mass).
- Graph and query identity are frozen on the handle, so a cache never crosses structural or
  estimand coordinates. Prepared-versus-fresh equality is an execution invariant.
- Graph posterior is a `structure` value, not a `GraphClass`. Priors never upgrade
  identification.

### Settings

Seeds, threads, cancellation and memory belong on `Execution`. Statistical budgets belong
on `Frequentist` or `Bayesian`. A call that passes them as loose arguments fails at the
call. Memory is declared once on the execution (`ResourceLimits.memory_bytes`, or Rust
`with_memory_limit` / `with_admission`); operations and depth are `SearchLimits`. A route
does not grow a second public cap.

Learners are a study setting: `StudyBuilder::learner_factories` in Rust, and the learner
argument on `analyze` and `prepare` in Python. `estimator` is the only selector (`aipw`,
`dml`, `dr_learner`, `causal_forest`). A fold policy the estimator cannot honour is refused
when the learner is declared. The caller does not pass a fold-policy string.

### Decisions and saved studies

- A decision contract is applied to an executed result, or evaluated against aligned
  joint draws: `contract.evaluate(joint_distribution)` in Python, and
  `antecedent::analysis::decision_result::apply_decision` in Rust. A scientific refusal is
  returned on the outcome, and `require_success` raises the corresponding typed error.
- Opening a saved study is two operations. `artifact = outcome.export()` supplies the bytes
  and the expectation to retain, and `ant.load(artifact.data, expected=artifact.expectation)`
  returns the recorded outcome, recomputing only with `replay=True`. Resume of a compiled
  study is a separate call. Both refuse when the supplied expectation does not match the
  artifact. The container-byte digest and the expected program identity are distinct checks.

### Compatibility wrappers

A wrapper that still computes a scientific result is `#[deprecated]` on the facade item, or
a Python function that calls `_deprecation.direct_path_deprecated` before the old body. Its
compiled-path row names `route:<ProgramCell>`. Kernel methods that a compiled route
executes through stay kernel rows with a reason and are not deprecated. Wrappers are
removed at the next breaking release. A competing name is a wrapper toward one of the calls
above, or an edit to this specification.

## Inspection and refusal

`Study::inspect` performs cheap structural inspection only: query, schema, accepted
structure, support classification and declared inference commitments. It never identifies,
fits, bootstraps, enumerates a class or runs a user callback. Identification-product fields
are explicitly unavailable, and so is the program identity, since the program covers
products that do not exist yet (`ContractIdentities::program` is `None`, Python
`preflight().program_id` is `None`). `PreparedStudy::contract` builds the same record from
the cached identification products. A budget cap or unsupported algorithm scope is recorded
as an incomplete search, never as a proof of non-identification.

A refusal is reason-coded from `contract/reason_codes.toml`.

- An estimator that does not implement the requested inference mode is refused at build
  with `estimator_inference_mismatch` in both directions.
- A question with no identified estimand is the typed `CausalError::NotIdentified`
  (Python `EffectNotIdentified`, code `effect_not_identified`), carrying the identification
  status and whether the search completed or stopped at a budget.
- A budget stop is `SearchReceipt` / `SearchStop` in both languages. Its text names the
  bound in force, how much was consumed and what was not entered. It is never reported as
  non-identification and never says "at most N" for a fixed problem size.
- On an outcome-returning operation, `require_success` raises the original typed error,
  including `DecisionRefusal` and `ExternalRefusal`.

## Domain-separated identity

Identities are versioned, domain-separated BLAKE3 digests of wire encodings (`antecedent-io`
CBOR), never `Debug`, randomized hashes, arena offsets or process-local atom keys. Variable
bindings use schema names. Durable atom identity includes lagged and contemporaneous edges.

### Format constants

Two constants named `IDENTITY_FORMAT` version two different things.

- `antecedent_core::IDENTITY_FORMAT` and `IDENTITY_FORMAT_TAG` (`antecedent.identity.v2`)
  version the identity encoding of every domain digest below, and the tag is recorded
  beside every digest. A digest of one format is not comparable with a digest of another. A
  canonical-payload change bumps this format and never reuses a derive-key. A change
  confined to one domain is versioned inside that domain's own payload (the temporal CPDAG
  and PAG graph identities carry `.v2` in their `kind`), so digests of every other domain
  are unchanged.
- `IDENTITY_FORMAT` and `TARGET_BOUND_IDENTITY_FORMAT` in `antecedent-identify`
  (`compiled_product/types.rs`) are payload words written under the compiled-product tag
  `antecedent.identify.compiled_product.v1`: they version the identification-product
  digest of a product retained without a target (`1`) and of a target-bound product (`2`).
  They are unrelated to the core format.

### Layers

Each layer keeps its own BLAKE3 derive-key (`antecedent.identity.<domain>.v1`). The closed
set is the `IdentityDomain` enum: target, identification, identification product, program,
inference binding, observation, data snapshot, execution, claim, score reuse, target
weights, learned trial, transport certificate, cyclic solution and cyclic recovery. A new
layer gets a new derive-key and never overloads an existing one. Owned columnar content
identity is `antecedent.data.storage.v1`.

| Layer | Digest covers | Does not cover |
| --- | --- | --- |
| Target | query, population, interventions, outcome functional, temporal policy and horizons, variable-name bindings | graph, prior, data rows |
| Identification | population-free target question, accepted structural semantics (posterior atom graphs and weights, class prior, transport selection diagram and trial columns), observation and evidence contract, relevant assumptions | target population, identifier configuration, numeric knobs |
| Identification product | status, estimands and expression arena, derivation rule ids, assumptions, hedge witness, capped-search flag | `candidates_examined`, derivation prose, execution-only diagnostics |
| Program | target (with its population), identification, products, supported inferential commitments, completion-search budget | acceptance and review provenance, seeds |
| Inference binding | resolved prior contents and mapping, Bayesian backend and likelihood, numeric configuration (bootstrap replicates, draws, response options including bandwidth, observation-estimator options, discovery/estimation split), validation, dependence and resampling | structural identification |
| Observation | schema and observation contract, including each assumption's variables | row contents, order, masks |
| Data snapshot | observation, modality, ordered storage content digests, masks, weights, unit labels, row counts, per-partition regularity, a fixed interference network with its realized assignment | causal target |
| Execution | seeds, backend and kernel policy, determinism, adaptive Monte Carlo budgets, implementation versions, retention | program identity |

- Identification digests project `IdentificationIdentityWire`, excluding source, accepted
  version, discovery algorithm and position-derived posterior-atom execution keys. Those
  stay in the wire record and facade inspection for audit.
- Graph edge lists, posterior atoms, observation tags, prior parameter pairs and selection
  targets are canonically ordered, so insertion or enumeration order is never identity.
  The facade hashes the resolved schema-name binding after builder validation, so adding an
  explicit matching binding or reaccepting an unchanged graph preserves scientific
  identity. The absence of a portable binding stays visible separately.
- Physical batching or layout changes preserve program identity. A different graph is a
  different program even if it produces the same scalar, and so is a different target
  population: ATE and ATT share identification premises and differ in target and program.
- Configuration reaches a digest as a structured wire of scalar fields, never through
  `Debug` or `Display`. Data-sized vectors enter as one `payload_digest` of their
  little-endian bytes, computed once when the study is built.
- A multi-source data set has its own identity domain, and a program may be composed over
  child programs (ADR 0024).
- A row-weight retarget defines its population by weights over the rows of one snapshot, so
  the population is snapshot-bound. Its `RowWeights` target references a `target_weights`
  identity over the exact weight bits, row count, data snapshot, the `score_reuse` digest
  of the score table it reweights, and the declared `depends_on`. It does not bind the
  program, which is population-free. The weights travel in the contract section, and
  consume re-derives the identity and checks that the target, snapshot and score table all
  name it. Identification still hashes the population-free question.

### Storage content identity

`OwnedColumnarStorage` computes its content digest once at construction, before it becomes
immutable, with the BLAKE3 dependency `antecedent-data` already uses and no dependency on
IO. Clones and contract inspection reuse the retained 32 bytes. New storage from selection
or replacement is hashed anew.

The `antecedent.data.storage.v1` encoding is row and column counts as little-endian `u64`,
then dense columns in order. Each column records its `u32` variable id, length-prefixed
logical validity bits (least-significant bit first), a type byte and typed values. Types
0–5 are float64, int64, boolean, categorical, timestamp and fixed vector. Numeric arrays are
length-prefixed, floats keep exact IEEE bits, integers keep their full width and timestamps
are `i64` nanoseconds. Fixed vectors include dimension. Categoricals include codes, domain
id, ordered length-prefixed UTF-8 labels, the order flag, an optional reference and the
unknown-code policy. Mask and weight presence are explicit, followed by their contents.
Validity padding is ignored, and missing-cell payload bits stay represented. This is
equality under an encoding, not normalization of equivalent datasets.

The IO snapshot binds the observation digest to an ordered partition list. Each partition
carries content digest, row count, optional panel unit id and represented time regularity.
Time coordinates stored as columns are in the content digest, and multi-environment and
panel order are preserved. The snapshot binds the aligned data the executor used; it does
not reconstruct upstream events or preprocessing history absent from that data. A digest
is not collision-proof and is not proof that a supplied payload is valid.

## Transformation effects

Effects are a set of per-layer labels, not a totally ordered enum: `Preserves`, `Weakens`,
`RequiresReidentification`, `RequiresReestimation`, `Invalidates`, `Refused`. An operation
may preserve identification, invalidate support and require estimation at once. Composition
unions effects and keeps obligations as specified under "Obligations under composition", and
cannot erase an earlier unresolved obligation. A preview carries input identities, so it
cannot authorize execution after those identities change.

`PreparedStudy::transform_capability` is the one check of whether a handle can perform a
transformation at all, and both `preview_transform` and the apply (`retarget`, every
`refresh*`, the `apply_*` wrappers) run it. A retarget on a study with no prepared score
table previews as `refused` with the `score_table_unavailable` refusal the retarget raises.
Checks that need the supplied data (refreshed-schema compatibility, retarget weights,
declared dependencies, weighted overlap) run only at apply and stay preview obligations. The
`apply_*` wrappers additionally refuse a preview whose input identities no longer bind the
handle; plain `refresh` and `retarget` do not require a preview.

### Obligations under composition

An obligation is a premise that an output rests on and that no check has yet settled.
Obligations are one vocabulary from the operation that leaves one open to the operation that
later has to check it.

- **Carrier.** The obligation record on a claim's assumption slot is the one carrier.
  Transformation reports and operation reports carry the same record. Mechanism revision's
  identification obligations and unresolved issues (ADR 0047) are expressed as obligation
  records where a revision's output becomes a claim. A composition that builds a claim,
  horizon and transport composition included, emits its premises as obligations on that
  claim. A second vocabulary would leave a later operation unable to check what an earlier
  one left open.
- **Data model.** An obligation is identified by its id together with the coordinate it is
  bound to: the population, regime, quantity and horizon it applies to. The binding is part
  of the record's scope, which carries a fixed-size digest of the coordinate; existing ids
  keep their values. The record names the check that can discharge it and, once discharged,
  the evidence that did. The serialised form carries every field of the record. A form
  written before a field existed is read by a migration and never forces evidence to be
  re-earned. An obligation without a binding could be satisfied by evidence about a
  different quantity.
- **Keep.** Every unresolved obligation of every input is present on the output unless a
  discharge applies. Records with the same id and binding collapse to one. Resolved records
  are carried as provenance. An input whose obligations cannot be read contributes an
  explicit unresolved obligation, and an unreadable slot is never treated as empty.
- **Discharge.** An unresolved obligation becomes resolved only when a checked rule names it
  and supplies valid evidence whose coordinate equals the obligation's binding. The result
  is a new record carrying the evidence identity, and the earlier record stays in the
  lineage. The existence of a proof, a record or a passing check discharges nothing by
  itself, because discharge by an artifact's existence would let standing rise without a
  check. An obligation that data cannot test is never discharged by data.
- **Pass on.** A surviving obligation is re-bound to the output's coordinate through a
  mapping the operation declares (ADR 0029), and keeps the identity of the claim it came
  from. An operation with no declared mapping either preserves coordinates by declaration or
  is refused.
- **Reject.** Composition is refused when two inputs hold an obligation with the same id and
  different bindings, or when their bound coordinates disagree in population, quantity units
  or horizon.

## Reasoning slots and claims

Every completed or refused stage exposes four typed slots (Identification, Support,
Uncertainty, Assumptions) rendered from structured state. Unknown fields are
`Unavailable`, never empty objects that imply success. Priors, validation and successful
estimation never upgrade identification.

A claim is a portable envelope over the contract and one execution or supported derivation.
Receiving bytes, understanding semantics, verifying dependencies and being able to execute
are separate states. Checksums establish integrity, not the validity of assumptions.

- A contract section carries a seal over its advertised identities, the four slots and its
  audit fields (graph class, structure source, identifier, estimator). A claim id binds
  that seal, every claim field and a digest of the executed result body.
- Independent consume rehashes the stored payloads and re-derives the cross-layer
  references (the population-free question, observation, graph class, schema, inference
  family), the claim kind, the claim domains and the empirical support label from the body
  it carries. Nothing a verified consume reports sits outside a digest it checks.
- Empirical support is the outcome of the overlap checks that ran: a failed check
  contradicts support rather than establishing it, and evaluation alone never supports a
  coordinate.
- A result is exported under the contract that produced it. A prepared handle stamps each
  result with the contract it executed, including the executed data snapshot and validation
  suite, and export refuses a result from another program, another snapshot, or no prepared
  handle.

## Uncertainty vocabularies

- The result uncertainty vocabulary is `ResponseUncertainty`: `None`, `Scalar`,
  `PointwiseBand`, `SimultaneousBand`, `IdentifiedEnvelopeBand` and `Posterior`. Pointwise and
  simultaneous bands are distinct types. `IdentifiedEnvelopeBand` is a band around an
  identified envelope, and the envelope itself is a separate value. Every interval carries
  `IntervalInterpretation`: `confidence` or `credible`.
- Decision requirements use `UncertaintyKind`: `Point`, `StructuralEnvelope`, `Credible`. A
  requirement matches only its own kind: a structural envelope is a set, and a credible claim
  is a probability.
- The tolerance classes of fixtures (ADR 0042) are comparison classes, not result uncertainty
  types.

## Additive compatibility

Inventory public structs before adding fields. Prefer accessors, companion records and
inspection methods. Preserve support coordinates, refusal ids and estimator selection.
Composition metadata cannot grant support. `ProvenanceGraph::push` stays append-only, and
validated claim ancestry uses `try_push` and `validate`. Old artifacts without a contract
section remain readable and are not promoted. Namespace snapshots and artifact readers stay
on the `analysis_result` container.

Panel routes use cluster-robust standard errors by unit (`PanelClusterHac` at lag 0, the
Arellano cluster-by-unit estimator) and a unit cluster bootstrap. A multi-environment fit is
clustered by environment.

Composition is evidenced by the executed composition gate (`scripts/gate_composition_exit.sh`),
not by a parallel assurance registry.
