# ADR 0047: Mechanism revision lifecycle

- Status: Accepted
- Date: 2026-12-07

## Context

A fitted mechanism of a mechanism composition was a value: `refresh_mechanisms` replaced the
fit under a fixed set of coordinates and everything downstream was recomputed. Nothing named
what a revision *was*. Refitting on new rows, fitting the same variable in another population,
adding a competing structure, merging two fits and retiring a fit all looked alike, and four
questions had no answer in the rules:

- whether an identification derivation made for the earlier mechanisms still holds. A refit
  under the same coordinate leaves identification alone; a different regime, population,
  horizon or parent set does not, and reusing the earlier derivation silently is a wrong
  causal claim;
- which evidence proposed the structure, which fitted the parameters, which chose among
  candidates and which validated the result, and whether validation evidence was ever seen by
  the others. A validation score on rows the fit used is optimistic and carries no warning;
- how structure uncertainty and between-context heterogeneity are carried when there are
  several versions: a single "best" fit throws the uncertainty away, and pooling contexts
  without a declared exchangeability asserts a population model nobody stated;
- which dependent claims survive a revision. A claim that rested on a superseded fit needs
  recomputation; one that rested on a retired fit must be withdrawn; one identified from the
  graph alone never depended on a fit.

The pieces exist: `TransformEffect` and `TransformIntent` classify an operation by the layers
it touches; the evidence ledger decides overlap, standing and whether a combination may be
made; the claim graph of `composition_verification` classifies dependents as `still_valid`,
`recompute` or `withdrawn` and `transport_revalidation` is the template for mapping a domain
onto it. What was missing is the object (a versioned mechanism) and the rules between them.

## Decision

### Mechanisms are versioned objects in a lineage

A `MechanismVersionId` is a canonical digest (`CanonicalWriter`) of a mechanism declaration's
interface (output and parent coordinates without their display labels, origin, artifact and
evidence identities, conditioning variables, shared latent causes), the identities of the
versions it descends from, and the operation that produced it. Sets (parents, conditioning,
latents, parent versions) are order- and repeat-insensitive.

A `MechanismLineage` is a directed acyclic graph of versions with a standing each: `Live`,
`Superseded { by }` or `Retired`. The operations are:

| Operation | Effect on the lineage |
|-----------|-----------------------|
| `Introduce` | first version of a variable and context |
| `Refit` | new version of a live version under the same variable and context; the refitted version is superseded. `refresh_mechanisms` keeps its signature and behaviour; the classification of the revision is reported by `MechanismRevisionSession::refit`, which routes the same numbers through the same path |
| `Specialize { context }` | new version for another population or regime, derived from a live version; the parent stays live |
| `AddAlternative` | a second live version of the same variable and context, declared as an alternative |
| `Merge { parents }` | one version replacing two or more live versions of one output coordinate; the parents are superseded |
| `Supersede { by }` | a live version replaced by another live version of the same variable; no version is created |
| `Retire` | a live version retired; no version is created |

The lineage refuses: a version that descends from a version it does not hold or from itself
through a cycle; a version whose stored identity is not the one its content gives; a variable
and context with two live versions where the second is not an alternative; a merge whose
parents do not share the output coordinate (or fewer than two); a supersession or retirement
of a version that is not live; a revision whose parent is retired; a `Refit` that changes the
variable or the context (that is a specialization or another mechanism); a specialization
whose declared context is not its output's. A lineage identity is the digest of every version
identity and standing in identity order, so two construction orders of one state agree.

### Revision classification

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
and identification is preserved; every other class is `RequiresReidentification`; a
retirement is `Invalidates`. A revision with several classes carries the union. The intents
`RefitMechanism`, `SpecializeMechanism`, `ReviseMechanismStructure`, `SupersedeMechanism` and
`RetireMechanism` are added to `TransformIntent` (a non-exhaustive enum) with `intent_effects`
rows consistent with the table.

### Identification derivation reuse

A derivation made for one set of mechanisms is reused if and only if the target identity is
unchanged and the *mechanism premises digest* is unchanged. The premises are the
invariance and selection admissions of the checked composition plan
(`TransportAdmission` / `AdmissionBasis`), the target population and regime, and every
mechanism's context, output coordinate, parent coordinates and shared latent causes; neither
the fit nor its evidence is a premise, so a refit leaves them alone. Otherwise the result is
`RequiresReidentification { obligations }`, and each typed `IdentificationObligation` (target
changed, an admission changed, a mechanism's context, parents or shared causes changed, a
mechanism added or removed) maps to a refusal naming it. The facade additionally calls
`CompiledIdentificationProduct::validate_target` before reusing a derivation; the rule here
is the necessary condition on mechanisms, not a replacement for that check.

### Evidence memberships

A revision records which ledger sources played which role: `Proposal`, `Fit`, `Selection`,
`Validation`. The ledger's overlap, standing and effective observations decide, never a
string comparison:

- validation evidence may share no observation with proposal, fit or selection evidence. An
  overlap is refused, a declaration of reuse does not lift it, and an overlap the ledger
  cannot compute is refused too: independence is never assumed;
- proposal, fit and selection evidence may overlap only when the revision declares the
  reuse; the declared reuse is recorded in the report and surfaced, an undeclared one is
  refused, and an overlap the ledger cannot decide stays an unresolved issue;
- a source that was withdrawn, superseded, replaced or updated is surfaced.

### Structure uncertainty: predictive stacking on retained validation evidence

When several versions of a mechanism are live as alternatives, structure uncertainty is
carried by *predictive stacking* (Yao, Vehtari, Simpson and Gelman, 2018, Bayesian Analysis
13(3):917-1007, doi 10.1214/17-BA1091): non-negative weights summing to one that maximize
the sum over validation units of the log of the weighted predictive density of each unit
under the versions. The predictive densities are evaluated on *independently retained*
validation evidence; the route refuses when that evidence is absent or overlaps the fit or
selection evidence (the membership rules above). Weight uncertainty is carried by a
Bayesian bootstrap over the validation units (Dirichlet weights over units, the stacking
optimum recomputed per draw); the stacked composition reports the point weights and the
draws. This is a stacked predictive mixture, not a posterior model probability; it makes no
claim about which structure is true.

### Value of information over stacked structures

The stacked structures are a belief over a decision state, and the existing expected value of
sample information of `antecedent_design::evsi` values evidence about it; there is no second
EVSI. `StackedMechanismComposition::decision_prior` reads one scalar functional per
structure (a mean contrast of a Gaussian stack, optionally with draws from each candidate's
declared first-order parameter law, or the probability of an event of a finite stack) and
expresses the joint `(structure, state)` belief as `DecisionPrior::WeightedDraws`: each
structure contributes `m` draws, each with mass `w_k / m`, and the structure of every row is
retained. The weights are the point stacking weights, the mean of the Bayesian-bootstrap
replicates, or the weights of one replicate. Drawing a replicate first and then a structure
from it has the replicate mean as its marginal structure probability; the stratified
construction is that law without the sampling noise of the structure label, and evaluating at
one replicate gives the sensitivity of the value to the weights (the value depends on the
weights' spread only through the mean in the marginal belief). Draws are keyed by the candidate
label and the draw ordinal under the context's seed, so they do not depend on the weights,
the other structures or the order of the candidates.

`StackedMechanismComposition::value_of_information` runs `evaluate_evsi_with_context`
unchanged on that belief and the caller's decision problem and request, so a decision that all
structures answer alike has value zero and a decision on which they disagree has a positive
value bounded by perfect information. A prior built this way is also what a compiled EVSI
program (`CompiledEvsiProgram::execute`) takes. For the design ranker's
`DistinguishModels` objective the belief produces the model log-likelihood table the ranker
already reads (`ModelLoglikDraws`: model `k` is `ModelId::from_raw(k)`, draw `j` is the `j`-th
draw of each structure) and the per-structure predictive log-likelihood of a proposed
observation; no hook was added to the ranker. The value is conditional on the stack, which is
a predictive mixture and not a posterior over structures; the estimator carries no coverage
claim and is only as good as the signal law of the caller's provider.

### Partial pooling between a parent and its specializations

A parent mechanism and its contextual specializations are partially pooled by a hierarchical
normal model: each specialization's coefficient is a draw around the parent's with a
between-context variance, and the data of each context inform its own coefficient and, through
the parent, the others. The pooling is admitted only when (1) the revision declares the
exchangeability of the specializations around the parent under a named assumption, (2) each
specialization is the parent's quantity in another population or regime, and (3) the evidence
ledger admits a combination (`Combine`) of the parent's and the specializations' evidence as
pairwise independent: disjoint known observations and active sources. The ledger is asked on a
copy, so the check never changes it. The replay artifact stores the sources of each member (the
parent and every specialization), not only their union, because who owns which source is a
premise of the admission; a consumer that holds the ledger asks `check_pooling_admission`
about the members as they were admitted, so a source moved from one member to another is
refused and not absorbed into a union. An undeclared exchangeability, a coordinate that differs
in more than the context, overlapping or undecidable evidence and a retired source are each a
typed refusal.

### Dependent claims

A `MechanismRevisionScene` is a lineage and the claims resting on it. Versions are nodes of a
new kind, `NodeKind::MechanismRevision`, depending on the ledger source of their evidence; a
model-conditional claim depends on its versions by model-version dependencies (and by a
structural-derivation dependency when it carries an identification derivation); a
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

### The lineage binds model-conditional routes only

The lineage identity enters the identity of a result identified conditional on fitted
mechanisms (`RevisionRoute::ModelConditional`) and nowhere else. Concretely it enters
`PreparedMechanismComposition::bound_identity_hex`, the identities of transported
compositions, and the `retention_key` of model-conditional layers. It does not enter the plan
identity: a composition without a lineage has a bound identity equal to its plan identity, byte
for byte, and the plan identity moves only when the plan's own content (mechanisms, artifacts,
evidence) moves. A result identified from the graph alone (`RevisionRoute::GraphIdentified`)
has no lineage in any digest, so a revision never moves it, and every digest of a
graph-identified result stays as it was.

### Unresolved issues stay visible

A `RevisionOutcome` carries `unresolved: Vec<UnresolvedRevisionIssue>`: open identification,
confounding, an unsupported specialization, an evidence overlap, an incompatible joint law.
None is dropped, defaulted or turned into a point value; each maps to a typed refusal for a
caller that cannot proceed past it. A revision that cannot be settled reports what is open.

### Units and evidence

Two program-family units are registered by this decision:

- `structural.mechanism_revision_stacked_composition` (stacking over alternative versions,
  with Bayesian-bootstrap weight uncertainty);
- `structural.mechanism_partial_pooling` (the hierarchical normal model with its admission
  gate).

Lineage identity, revision classification, derivation reuse, membership checks and
revalidation are *operation assurance* under those units, not units of their own. A new replay
artifact `mechanism_revision_v1` records a lineage and the revision outcome. The scientific
assertions of the two units are registered by this ADR; earning them is a separate step and is
not part of this decision.

## Consequences

- A refit, a specialization, an alternative, a merge, a supersession and a retirement are
  distinct, inspectable operations. `refresh_mechanisms` is unchanged; the session's refit
  is the refit case with the classification, so a refit that moves a coordinate is no longer
  silently treated as a re-estimation.
- An identification derivation is never reused across a change of regime, context,
  population, horizon, structure, target or admission; the refusal names which.
- Validation evidence that was seen by the fit, the selection or the proposal is refused
  before any stacking weight is formed. Declared proposal and fit reuse is a recorded
  statement, not a silent default.
- Dependent claims learn their standing from the claim graph, with reasons in revision terms;
  a withdrawn claim keeps its earlier numbers untouched.
- `TransformIntent` and `NodeKind` gain variants. Both are non-exhaustive, so consumers
  outside the crate already match with a wildcard; exhaustive matches inside the crate and
  tests that enumerate every variant are extended.
- Reason details of a new family, `mechanism_revision`, are registered in
  `contract/reason_details.toml` under existing reason codes; no new reason code is added.
  Two of them name conditions outside the rules above: `version_unbound` (a revision, a
  pooling member or a stack candidate names a variable or version the session's lineage does
  not hold as a live version) and `decision_unsatisfied` (a decision contract could not be
  evaluated over the stacked structures: an invalid contract, malformed structures, or Bayes
  weighting without genuine structure probabilities).
- The value of information of a proposed study over the stacked structures is the existing
  engine's value on a weighted belief built from the stack; it is conditional on the stack and
  makes no coverage claim.
- The statistics of stacking and pooling live in the stats and model crates; this decision
  fixes the rules and the gates the numerical routes must pass before they run.
