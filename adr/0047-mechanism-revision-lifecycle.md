# ADR 0047: Mechanism revision

A fitted mechanism of a mechanism composition is a versioned object in a lineage, not a
value that is replaced in place. Naming what a revision is answers four questions that
would otherwise have no answer in the rules:

- whether an identification derivation made for the earlier mechanisms still holds. A refit
  under the same coordinate leaves identification alone; a different regime, population,
  horizon or parent set does not, and reusing the earlier derivation silently is a wrong
  causal claim;
- which evidence proposed the structure, which fitted the parameters, which chose among
  candidates and which validated the result, and whether validation evidence was ever seen
  by the others (a validation score on rows the fit used is optimistic and carries no
  warning);
- how structure uncertainty and between-context heterogeneity are carried when there are
  several versions: a single best fit throws the uncertainty away, and pooling contexts
  without a declared exchangeability asserts a population model nobody stated;
- which dependent claims survive a revision.

The building blocks are `TransformEffect` and `TransformIntent`, which classify an operation
by the layers it touches; the evidence ledger, which decides overlap, standing and whether a
combination may be made; and the claim graph of `composition_verification`, which classifies
dependents as `still_valid`, `recompute` or `withdrawn`. Pooling of contexts is ADR 0048.

## Mechanisms are versioned objects in a lineage

A `MechanismVersionId` is a canonical digest (`CanonicalWriter`) of a mechanism declaration's
interface (output and parent coordinates without their display labels, origin, artifact and
evidence identities, conditioning variables, shared latent causes), the identities of the
versions it descends from, and the operation that produced it. Sets (parents, conditioning,
latents, parent versions) are order- and repeat-insensitive.

A `MechanismLineage` is a directed acyclic graph of versions, each with a standing: `Live`,
`Superseded { by }` or `Retired`. The operations are:

| Operation | Effect on the lineage |
|-----------|-----------------------|
| `Introduce` | first version of a variable and context |
| `Refit` | new version of a live version under the same variable and context; the refitted version is superseded. `refresh_mechanisms` keeps its signature and behaviour; `MechanismRevisionSession::refit` reports the classification of the revision and routes the same numbers through the same path |
| `Specialize { context }` | new version for another population or regime, derived from a live version; the parent stays live |
| `AddAlternative` | a second live version of the same variable and context, declared as an alternative |
| `Merge { parents }` | one version replacing two or more live versions of one output coordinate; the parents are superseded |
| `Supersede { by }` | a live version replaced by another live version of the same variable; no version is created |
| `Retire` | a live version retired; no version is created |

The lineage refuses: a version that descends from a version it does not hold or from itself
through a cycle; a version whose stored identity is not the one its content gives; a
variable and context with two live versions where the second is not an alternative; a merge
whose parents do not share the output coordinate, or fewer than two; a supersession or
retirement of a version that is not live; a revision whose parent is retired; a `Refit` that
changes the variable or the context (that is a specialization or another mechanism); a
specialization whose declared context is not its output's. A lineage identity is the digest
of every version identity and standing in identity order, so two construction orders of one
state agree.

## Revision classification

`classify_revision(previous, next)` reads the `ScientificQuantity` coordinates of the output
and of the parents and returns every class that applies:

| Class | When |
|-------|------|
| `StatisticalRealization` | every coordinate agrees; the revision is another fit or other evidence of the same mechanism |
| `Intervention` | the regime or intervention differs |
| `Population` | the population differs |
| `Horizon` | the horizon differs |
| `Context` | another coordinate differs: conditioning events, units, functional, scale |
| `Structure` | the output variable, the parent set, the conditioning set or the shared latent causes differ |

The mapping to `TransformEffect` is fixed: `StatisticalRealization` is `RequiresReestimation`
and preserves identification; every other class is `RequiresReidentification`; a retirement
is `Invalidates`. A revision with several classes carries the union. The intents
`RefitMechanism`, `SpecializeMechanism`, `ReviseMechanismStructure`, `SupersedeMechanism` and
`RetireMechanism` are variants of `TransformIntent` with `intent_effects` rows consistent
with the table.

## Identification derivation reuse

A derivation made for one set of mechanisms is reused if and only if the target identity is
unchanged and the mechanism premises digest is unchanged. The premises are the invariance and
selection admissions of the checked composition plan (`TransportAdmission` /
`AdmissionBasis`), the target population and regime, and every mechanism's context, output
coordinate, parent coordinates and shared latent causes. Neither the fit nor its evidence is
a premise, so a refit leaves them alone. Otherwise the result is
`RequiresReidentification { obligations }`, and each typed `IdentificationObligation` (target
changed, an admission changed, a mechanism's context, parents or shared causes changed, a
mechanism added or removed) maps to a refusal naming it. The facade additionally calls
`CompiledIdentificationProduct::validate_target` before reusing a derivation; this rule is
the necessary condition on mechanisms, not a replacement for that check.

## Evidence memberships

A revision records which ledger sources played which role: `Proposal`, `Fit`, `Selection`,
`Validation`. The ledger's overlap, standing and effective observations decide, never a
string comparison.

- Validation evidence may share no observation with proposal, fit or selection evidence. An
  overlap is refused, a declaration of reuse does not lift it, and an overlap the ledger
  cannot compute is refused too: independence is never assumed.
- Proposal, fit and selection evidence may overlap only when the revision declares the reuse.
  The declared reuse is recorded in the report and surfaced, an undeclared one is refused,
  and an overlap the ledger cannot decide stays an unresolved issue.
- A source that was withdrawn, superseded, replaced or updated is surfaced.

## Structure uncertainty: predictive stacking

When several versions of a mechanism are live as alternatives, structure uncertainty is
carried by predictive stacking (Yao, Vehtari, Simpson and Gelman, 2018, Bayesian Analysis
13(3):917-1007): non-negative weights summing to one that maximize the sum over validation
units of the log of the weighted predictive density of each unit under the versions.

- The predictive densities are evaluated on independently retained validation evidence. The
  route refuses when that evidence is absent or overlaps the fit or selection evidence.
- Weight uncertainty is carried by a Bayesian bootstrap over the validation units (Dirichlet
  weights over units, the stacking optimum recomputed per draw). The stacked composition
  reports the point weights and the draws. It carries no uncertainty of the candidates' fits
  or of which structures were proposed.
- The stack is a weighted predictive mixture. The weights are not posterior model
  probabilities and make no claim about which structure is true.

### Value of information over stacked structures

The stacked structures are a belief over a decision state, and the expected value of sample
information of `antecedent_design::evsi` values evidence about it. There is no second EVSI.

- `StackedMechanismComposition::decision_prior` reads one scalar functional per structure (a
  mean contrast of a Gaussian stack, optionally with draws from each candidate's declared
  first-order parameter law, or the probability of an event of a finite stack) and expresses
  the joint `(structure, state)` belief as `DecisionPrior::WeightedDraws`: each structure
  contributes `m` draws, each with mass `w_k / m`, and the structure of every row is
  retained. The weights are the point stacking weights, the mean of the Bayesian-bootstrap
  replicates, or the weights of one replicate; evaluating at one replicate gives the
  sensitivity of the value to the weights. Draws are keyed by the candidate label and the
  draw ordinal under the context's seed, so they do not depend on the weights, the other
  structures or the order of the candidates.
- The belief is declared to the compiled design-ranking route as weighted draws
  (`StackedDecisionPrior::state_prior`, a `PriorDeclWire::WeightedDraws` that carries the
  belief's identity). Every candidate study must name that identity as its signal prior, so a
  study built for another belief refuses.
- A decision that all structures answer alike has value zero, and a decision on which they
  disagree has a positive value bounded by perfect information. The value is conditional on
  the stack and carries no coverage claim; it is only as good as the signal law of the
  caller's provider.

## Dependent claims

A `MechanismRevisionScene` is a lineage and the claims resting on it. Versions are nodes of
kind `NodeKind::MechanismRevision`, depending on the ledger source of their evidence. A
model-conditional claim depends on its versions by model-version dependencies, and by a
structural-derivation dependency when it carries an identification derivation. A
graph-identified claim depends on none. The classification rules of the claim graph are not
changed. A claim is:

- `still_valid` when nothing it rests on changed, including every claim on the parent of a
  specialization and every graph-identified claim;
- `recompute` when a version it rests on was superseded, a source of its evidence was
  superseded, replaced or updated, or it moved to a refitted version under a derivation the
  revision does not invalidate;
- `withdrawn` when a version it rests on was retired, a source of its evidence was withdrawn,
  or it moved to a version whose classification needs re-identification while it kept the
  derivation it had.

A withdrawn claim keeps its earlier numbers untouched.

## The lineage binds model-conditional routes only

The lineage identity enters the identity of a result identified conditional on fitted
mechanisms (`RevisionRoute::ModelConditional`) and nowhere else. Concretely it enters
`PreparedMechanismComposition::bound_identity_hex`, the identities of transported
compositions, and the `retention_key` of model-conditional layers. It does not enter the plan
identity: a composition without a lineage has a bound identity equal to its plan identity,
byte for byte, and the plan identity moves only when the plan's own content (mechanisms,
artifacts, evidence) moves. A result identified from the graph alone
(`RevisionRoute::GraphIdentified`) has no lineage in any digest, so a revision never moves it.

## Unresolved issues stay visible

A `RevisionOutcome` carries `unresolved: Vec<UnresolvedRevisionIssue>`: open identification,
confounding, an unsupported specialization, an evidence overlap, an incompatible joint law.
None is dropped, defaulted or turned into a point value, and each maps to a typed refusal for
a caller that cannot proceed past it. A revision that cannot be settled reports what is open.

## Replay and refusals

The replay artifact `mechanism_revision_v1` records a lineage and the revision outcome, and
an independent consumer replays it from its stored premises. Reason details of the
`mechanism_revision` family are registered in `contract/reason_details.toml` under existing
reason codes, including `version_unbound` (a revision, a pooling member or a stack candidate
names a variable or version the session's lineage does not hold as a live version) and
`decision_unsatisfied` (a decision contract could not be evaluated over the stacked
structures: an invalid contract, malformed structures, or Bayes weighting without genuine
structure probabilities). Lineage identity, classification, derivation reuse, membership
checks and revalidation are operation assurance; the statistics of stacking live in the
stats and model crates.

## Intervals claimed and the approximations they carry

The stacked composition claims its published intervals at the nominal level and is measured
on them.

- The equal-tailed interval of the stacked contrast (the mixture of normals at each
  candidate's contrast and first-order variance, weighted by the stacking weights) covers
  the true contrast. `mean_contrast_uncertainty` is the published uncertainty behind it: the
  law of total variance over the Bayesian-bootstrap weight replicates (Rubin, 1981) and the
  candidates' first-order parameter variance.
- The equal-tailed interval of the stacked outcome law covers a new unit's outcome under the
  intervention. It takes each candidate's mechanisms as exact, so it is an interval for a new
  unit and omits the candidates' parameter uncertainty.

The claim is conditional on a design, and the design is what the measurement scores. The
approximations stay stated:

- the first-order (delta-method) variance omits second-order terms;
- candidate dependence: `AssumptionFreeBound` is the conservative variance bound that holds
  for any dependence between the candidates' parameter errors; `DeclaredIndependent` is valid
  only for candidates fitted on disjoint evidence, which `DependenceInput::IndependentByDesign`
  and the disjoint ledger sources state;
- weight uncertainty is that of the Bayesian bootstrap over validation units only;
- the stack is a predictive mixture: when no candidate is the generating structure, no
  coverage is claimed.
