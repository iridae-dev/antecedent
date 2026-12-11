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
units of a proper score of the weighted predictive law of each unit under the versions.

- Predictive laws from different families are stacked when they share a target and an outcome
  space. The score is defined on that shared space: the log score where the candidates have a
  common dominating measure, the continuous ranked probability score (CRPS) otherwise. A
  scoring rule that is not proper on the shared space is never used, because its optimum
  would reward a candidate for something other than predicting the outcome. Candidates on
  different outcome spaces are refused, with the reason: no score compares laws over
  different spaces.
- The predictive laws are scored on independently retained validation evidence. The route
  refuses when that evidence is absent or overlaps the fit or selection evidence.
- Weight uncertainty is carried by a Bayesian bootstrap over the validation units (Dirichlet
  weights over units, the stacking optimum recomputed per draw). The stacked composition
  reports the point weights and the draws. It carries no uncertainty of the candidates' fits
  or of which structures were proposed; the uncertainty of having chosen the weights on
  evidence is the selection-aware interval below.
- The stack is a weighted predictive mixture. The weights are not posterior model
  probabilities and make no claim about which structure is true.

Stacking weights reuse the numerical machinery of structural weights and never its scientific meaning. A weight is the share of a predictive mixture fitted on validation evidence; it is not a posterior and not a probability that a structure is true. The weight has its own basis, `StructuralWeightBasis::PredictiveStacking` (wire spelling `predictive_stacking`), and every result, payload and sealed artifact that carries a stack's weights names that basis: the structural decision of a stack reports `weight_basis: predictive_stacking`. The stack's structures enter the inverse query and the robust adapters without weights, as scenarios, so a stacking weight is never read as a `posterior_probability` and never profiled as a credible probability; under a decision adapter a `predictive_stacking` basis is a claim without a probability, and a Bayes policy over it is refused. All candidates of a stack share the composition's target population and regime; a candidate composed for another context is refused with `IncompatibleCandidate`, because one validation set scored against compositions of different contexts would read as an exchangeability that stacking does not establish. The fit reports the groups of candidates the validation rows cannot tell apart (equal held-out densities on every scored unit), because the optimum is then not unique and the returned split is only the limit of the iteration from the uniform start. A decision or a belief refuses when the members of such a group disagree on the decision-relevant quantity, since their split would act as an undeclared within-class measure. The remedy is a class measure declared under a named assumption, which replaces the split inside each group and keeps the group's total weight, or interventional validation that separates the candidates. When the members agree, the split cannot change the decision and the stack proceeds.

A stack's structures enter a structural decision as atoms identified by the identity of the
declared structure and of the composition compiled for it; a candidate's label is a display
name. Evidence under a structure is bound to its composition by the snapshot identity it carries:
evidence that names another composition is refused, and a decision over arms draws each
structure's evidence from that structure's own composition. The decision is evaluated under the
caller's declared structural policy; only a Bayes policy reads the stacking weights as
probabilities.

### Selection-aware intervals

Choosing the weights on evidence is a selection among structures, and an interval that treats
the weights as fixed is too narrow where the best structure varies with the evidence. A stacked
interval therefore accounts for the weights having been chosen.

- The weights are fixed on one set of validation rows, and the interval is calibrated on rows
  that share no observation with the weight fit. The evidence ledger decides the overlap, and an
  overlap it cannot compute refuses, as for validation evidence generally.
- The interval has its own coverage measurement, over generators in which the best structure
  varies as well as generators with one generating candidate. The record of the interval that
  takes the weights as fixed does not stand for it.
- Value of information over a stack uses this uncertainty.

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

## Discovery proposes revisions

A discovered structure is read against the live mechanisms of a session as a set of
*proposals*. A proposal is a value with an identity and no standing:
`MechanismRevisionSession::propose_from_discovery` reads a discovered structure (marked edges
between named variables) and the live mechanisms and returns a `ProposalReport`. It creates no
version and changes no lineage. A proposal becomes a version only when the caller passes the
fitted numbers to `accept_proposal`, which checks that their coordinates are the proposal's and
then calls `add_alternative` or `specialize` with a `Proposal` membership naming the discovery's
ledger sources. Proposals are session-local; they are exported by being accepted, as versions of
the revision artifact.

Per pair of searched live variables, from the live relation and the discovered relation:

| Discovered, against live | Proposal |
|--------------------------|----------|
| same adjacency and orientation | none (a different coefficient is a refit, which discovery makes no claim about) |
| edge present, not a live parent, directed into the variable | `AddedParent` |
| live parent edge absent | `RemovedParent` |
| live edge reversed | `ReversedOrientation`: both endpoints change |
| undirected in the equivalence class | the current orientation is retained; the reverse (each orientation when the pair is not live) is proposed, and the orientations are marked members of one class |
| bidirected edge | `LatentCause`: both endpoints gain a shared latent cause, any live edge between them is removed, and a `Confounding` issue is reported |
| circle endpoint, conflict, unsettled edge, `search_incomplete`, `orientation_conflict` | none: an `UnresolvedStructure` issue names the edge and the reason |
| lagged parent | refused (`mechanism_revision.proposal_unsupported_lag`) |

Every proposal is classified as `RequiresReidentification` by the one classifier, so an earlier
derivation is never reused for it. A proposal from a per-population difference is a candidate
specialization with an open invariance obligation; no selection target or invariance admission is
derived from an edge difference. A proposal carries only coordinates (output and parent
quantities, conditioning set, shared latent causes), never a number, an artifact or an evidence
identity. Its identity is a canonical digest of its kind, the revised coordinates of every changed
mechanism and its sources, insensitive to variable, edge and source order. A combination of
orientations of undirected edges is a proposal only as a member of the equivalence class: the
pattern with those orientations extends to a directed acyclic graph with the skeleton and no
unshielded collider and passes the Markov-equivalence test of the graph crate; the extension is
constructed, never enumerated. A proposal reports its orientation as `Member`, `Outside` or
`Undecided`. A discovered structure naming a variable without a live mechanism is refused, and a
live variable the search did not cover is reported as not searched. A static composition holds
one mechanism per variable, so a lagged edge has no representation and is refused, never narrowed
to its contemporaneous edges.

### Evidence roles hold across the whole lineage

A session keeps the roles of every step (every proposal call as `Proposal` evidence, every
revision with memberships, every stack with its validation evidence) from the first revision, and
applies one rule to every later step: an observation that served in any role of an earlier step
is refused as validation evidence of a later step, however the revision is declared, and an
overlap the ledger cannot compute refuses. Proposal, fit and selection evidence of a later step
may reuse earlier observations as the revision declares. There is no adaptive holdout: the honest
reuse is a sample split by rows and a fresh batch. A proposal reports `prior_discovery_passes`
(the passes the caller declares plus earlier proposal calls whose sources overlap); a proposal
with a prior pass has downstream interval claims withheld as point-only. A coefficient fitted on
the rows that selected its parent is selection-biased and point-only.

### Interventional stacking

Rows produced under interventions are scored by the interventional likelihood factorization: a
row that fixes the variables `S` contributes the density of the remaining variables under
`do(S = s)` (truncated factorization for finite families); intervened coordinates contribute no
density. `StackValidation` has `GaussianInterventional` and `FiniteInterventional` variants
carrying the rows and one declared regime per row, never inferred from the data. These separate
observationally equivalent structures that observational rows tie; candidates still
indistinguishable form an indistinguishable group, and a decision over a group whose members
disagree refuses. The stack is a predictive mixture with weight basis `predictive_stacking`; the
regimes are evidence about the candidates, not a target context. A stacked belief over a decision
state is a `StackedStructures` prior whose identity is recomputed from labels, weights, draws and
states whenever a design ranking is evaluated, sealed or consumed; the sealed assumptions name
`prior:predictive_stacking_mixture`. Refusals: `interventional_unknown_variable`,
`interventional_degenerate_row`, `interventional_regime_missing`, and every refusal of the
observational scoring.

### What discovery proposals do not claim

A proposal has no standing; standing is only a stacking weight on validation rows independent of
every proposal, fit and selection source of the lineage. A weight is predictive, not a posterior
over structures. Not claimed: that discovery recovers the true graph, a false-discovery rate over
repeated passes, a valid post-selection interval for a coefficient fitted on proposal rows, the
cause of a mechanism degradation, or that a discovered graph replaces the model. Scoped search,
which a session derives its discovery request from, is specified in ADR 0014.

## Dependent claims

A `MechanismRevisionScene` is a lineage and the claims resting on it. Versions are nodes of
kind `NodeKind::MechanismRevision`, depending on every ledger source of their evidence: the
source their declaration names, and every source of the revision that made them, in any role.
A model-conditional claim depends on every version it composes, not only on the versions that
distinguish its candidates, by model-version dependencies, and on the declared structure of
the composition by a structural-derivation dependency; it carries the identification
derivation when it has one. A graph-identified claim depends on no version. The
classification rules of the claim graph are not changed. A claim is:

- `still_valid` when nothing it rests on changed, including every claim on the parent of a
  specialization and every graph-identified claim;
- `recompute` when a version it rests on was superseded by a version of the same structure, a
  source of its evidence was superseded, replaced or updated, or it moved to a refitted version
  under a derivation the revision does not invalidate;
- `withdrawn` when a version it rests on was retired, was superseded by a version whose
  classification needs re-identification (the reason names the classes), a source of its
  evidence was withdrawn, or it moved to a version whose classification needs
  re-identification while it kept the derivation it had.

The standing of a source is the ledger's: a source is lost when it or any source in its
lineage closure (what it was derived from, replaced or merged) is withdrawn, retired or
superseded. Withdrawing a parent of a derived fit source therefore reaches every claim on the
versions fitted from it. A claim's route follows the identification that produced it: a
claim identified by a derivation conditional on fitted mechanisms is model-conditional and
names the versions it composes, and a claim identified from the graph alone names none; a
claim whose route disagrees with its identification is refused.

A withdrawn claim keeps its earlier numbers untouched.

## The lineage binds model-conditional routes only

A result identified conditional on fitted mechanisms (`RevisionRoute::ModelConditional`)
rests on the structure of its live mechanisms, and a result identified from the graph alone
(`RevisionRoute::GraphIdentified`) rests on no lineage, so a revision never moves it.

The declared graph of a composition is derived from the versions' parents: swapping a version
into a composition replaces the declared edges into its variable with the parents of the
version. A study built from a revision session states the structure of its live mechanisms,
and the builder refuses a study whose graph disagrees with the parents of a live mechanism.
The `retention_key` of a model-conditional layer binds the structural identity of the live
mechanisms (output coordinate, parents, conditioning set and latent causes), not the identity
of the lineage: a refit that keeps the structure keeps the key, and a structural change moves
it. The lineage identity enters `PreparedMechanismComposition::bound_identity_hex` and the
identities of transported compositions. It does not enter the plan identity: a composition
without a lineage has a bound identity equal to its plan identity, byte for byte.

A revision classified as requiring re-identification obliges the same identification
obligations wherever it is made, whether declared directly, proposed from a discovery or
composed by a swap; one classifier decides them. The derivation a revision may reuse is
judged against the composition the derivation was made for, with that composition's own
premises, never against the premises of the composition before the revision; an obligation
raised by a version that does not stand for its variable (an alternative, a specialization,
a retired or superseded spare) leaves the composition and its derivation as they were.

A composition whose dependence is a joint law or a cross-covariance over the estimates is
not defined for revised estimates: swapping a version into it, merging or superseding is
refused (`joint_law_required`), and a new joint law is declared with the revision.

A version declared identical to a version live in its slot is refused as an alternative: an
alternative differs from what it is compared with. The Fit role of a revision is linked to
the source its declaration names as evidence; a revision whose Fit memberships omit that
source is refused. Checked against a ledger, the evidence a declaration names is a source of
that ledger, or the revision is refused: an identity the ledger does not hold reaches no claim
and cannot be withdrawn. A retained identification derivation is made from the declared graph of the session's
composition and is judged against the premises of that composition; a derivation made for other
premises than the composition a revision starts from is refused as not current. A discovery's proposal sources are ledger sources: the rows it read,
or a graph source derived from them (`discovered_graph_source`), whose standing is the lineage
closure of the ledger.

The lineage-wide evidence guard is always on, from the first revision: every step's roles
are recorded, are sealed in a stacked artifact with their history, and are replayed on
consume, so an artifact that carries a validation overlap is refused however it was made.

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
- the interval that takes the weights as fixed carries the weight uncertainty of the Bayesian
  bootstrap over validation units only; the interval that accounts for the choice of weights
  is the selection-aware interval;
- the stack is a predictive mixture: when no candidate is the generating structure, the
  coverage claimed is the one measured for the generators in which the best structure varies.
