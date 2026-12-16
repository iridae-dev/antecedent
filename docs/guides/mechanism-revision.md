# Revise mechanisms and carry structure uncertainty

Treat each fitted mechanism of a composed model as a versioned scientific object: introduce it, refit it, specialize it to another population or regime, add competing structures, merge, supersede or retire it. Each revision is classified, an identification derivation is reused only when its premises still hold, and the claims that rested on the earlier mechanisms are classified as still valid, to recompute or withdrawn. Alternative structures are combined by predictive stacking on retained validation evidence, and related mechanisms can be partially pooled under a declared exchangeability.

This page builds on [composing independently fitted mechanisms](../composition.md#compose-independently-fitted-mechanisms). A composition holds one fitted mechanism per variable. A revision session holds the history of those mechanisms and the rules that decide what a change leaves intact. The host keeps observation acquisition, the proposal of candidate structures and deployment; the library checks and combines what the host supplies.

## The lineage

A mechanism version has an identity computed from its declaration (output and parent coordinates, origin, fit and evidence identities, conditioning variables, shared latent causes), the versions it descends from and the operation that produced it. Display labels are not part of it, and sets are order-insensitive. A `MechanismLineage` is the directed acyclic graph of versions. Each version is `Live`, `Superseded` by another version or `Retired`.

| Operation | Effect on the lineage |
|-----------|-----------------------|
| introduce | the first version of a variable in a context |
| refit | a new version of a live version under the same variable and context; the refitted version is superseded. `refresh_mechanisms` is this case |
| specialize | a new version for another population or regime, derived from a live version; the parent stays live |
| add alternative | a second live version of the same variable and context, declared as an alternative |
| merge | one version replacing two or more live versions of one output coordinate; the parents are superseded |
| supersede | a live version replaced by another live version of the same variable |
| retire | a live version retired; its dependants are withdrawn |

The lineage refuses a version that descends from a version it does not hold or from itself, a stored identity that is not the one the content gives, two live versions of one variable and context where the second is not an alternative, a merge of versions that do not share an output coordinate, a revision of a version that is not live, a parent that is retired, a refit that changes the variable or context, and a specialization whose declared context is not its output's. Two construction orders of one state give one lineage identity.

## Classify a revision

`classify_revision` compares the coordinates of the output and of the parents and returns every class that applies.

| Class | When | Identification |
|-------|------|----------------|
| `StatisticalRealization` | every coordinate agrees: another fit, or other evidence, of the same mechanism | preserved; the numbers are re-estimated |
| `Intervention` | the regime or intervention differs | re-identify |
| `Population` | the population differs | re-identify |
| `Horizon` | the horizon differs | re-identify |
| `Context` | another coordinate differs: conditioning events, units, functional, scale | re-identify |
| `Structure` | the output variable, the parent set, the conditioning set or the shared latent causes differ | re-identify |

A change of origin (fitted, external, declared) changes the estimate and not the coordinate, so it is a statistical realization. A retirement invalidates. A revision that changes several things carries the union of the classes.

## Reuse an identification derivation

A derivation made for one set of mechanisms is reused only if the target identity is unchanged and the *mechanism premises* are unchanged. The premises are the invariance and selection admissions of the checked composition, the target population and regime, and for each mechanism its context, output coordinate, parent coordinates and shared latent causes. Neither the fit nor its evidence is a premise, so a refit leaves them alone.

Otherwise the outcome is re-identification with one typed obligation per change: the target changed, an admission changed, a mechanism's context, parents or shared causes changed, or a mechanism was added or removed. When you pass the retained `CompiledIdentificationProduct` and its target, the facade also checks that it validates against that target before anything is reused. By default the open identification is reported in the outcome and the revision is recorded; with `require_derivation_reuse` the revision is refused instead, each obligation is named, and the session is unchanged.

## Evidence memberships

A revision records which ledger sources played which role: `Proposal` (the structure was proposed from them), `Fit`, `Selection` (a choice among candidates was made on them) and `Validation`. The evidence ledger decides, from observation identities and source standing, never from labels.

- **Validation is independent.** Validation evidence may share no observation with proposal, fit or selection evidence. An overlap is refused, a declaration of reuse does not lift it, and an overlap the ledger cannot compute is refused too: independence is never assumed.
- **Other reuse is declared.** Proposal, fit and selection evidence may overlap only when the revision declares the reuse. The declaration is recorded in the report. An undeclared overlap is refused, and one the ledger cannot decide stays an unresolved issue.
- **Standing is surfaced.** A source that was withdrawn, superseded, replaced or updated is reported.

## Propose revisions from a discovered structure

A structure found by causal discovery can say that the live mechanisms are wrong. `propose_from_discovery` compares a discovered structure (a `selective_discovery.Outcome`) with the live mechanisms of the lineage and returns proposals: values with a content identity and no standing. Each proposal names the mechanisms it would change, the live version each departs from, how the revision classifies and what it owes before an identification derivation made for the earlier mechanism could be reused.

| The discovery shows | The proposal |
| --- | --- |
| a definite arrow into a variable from one that is not a live parent | the added parent, on the child |
| a live parent edge the structure lacks, from a complete search | the removed parent |
| the live edge pointing the other way | the reversed orientation, on both endpoints |
| an undirected edge | the live orientation kept, or each orientation as one equivalence class |
| a bidirected edge | a shared latent cause, with the confounding reported |
| a circle endpoint, a conflict, an unsettled adjacency, or an absence from an incomplete search | nothing, and the edge is reported unresolved with its reason |

A proposal becomes a version only when mechanisms you fitted for it are declared with `accept_proposal`: as alternatives to the live versions, or as specializations when the discovery ran in another population. The fitted numbers must have exactly the output and parent coordinates the proposal names. The proposal is accepted whole or not at all, and the revision needs re-identification as its classification says.

The session records the evidence a discovery read as a `proposal` role. After the first proposal, validation evidence must share no observation with the proposal, fit, selection or validation evidence of any earlier step of the lineage, and an overlap the ledger cannot compute refuses too. A discovery that read observations an earlier discovery read carries the count of those passes on every proposal and no interval claim.

A structure with a lagged node is refused (`mechanism_revision.proposal_unsupported_lag`): a composition holds one mechanism per variable and requires a parent to share its producer's horizon, so a lagged parent has no representation. A proposal says what a discovery found; it does not say that a discovered edge is a cause or that the revised mechanism fits.

```python
found = selective_discovery.pc(...)
report = session.propose_from_discovery(found, sources=[rows.id], ledger=ledger)
proposal = report.proposals[0]
session.accept_proposal(proposal, [fitted_mechanism], memberships=[fit_membership], ledger=ledger)
```

## Combine alternative structures by stacking

When several versions of a mechanism are live as alternatives, each is compiled into a candidate composition (`composition_with`). `stack` weights the candidates by predictive stacking (Yao, Vehtari, Simpson and Gelman 2018, *Bayesian Analysis* 13(3), doi 10.1214/17-BA1091): non-negative weights summing to one that maximize the sum, over validation units, of the log of the weighted predictive density of each unit under the candidates.

- A linear-Gaussian candidate is scored by the log density of the joint observational Gaussian law of all composed variables at the validation row, so every candidate is scored on the same random vector. A finite candidate is scored by the log probability of the observed joint cell. A candidate with a singular covariance, or with probability zero on an observed cell, is refused and never scored as minus infinity.
- The route refuses before any weight is formed when validation evidence is absent or overlaps the fit, selection or proposal evidence.
- Weight uncertainty is carried by a Bayesian bootstrap over validation units: Dirichlet weights over units, the stacking optimum recomputed for each replicate from a seeded stream. The result reports the point weights, the fit status and the replicates; it depends on the seed and the replicate index only.
- A stack answers the queries of one composition: the mixture mean contrast, the outcome law as a mixture of normals, draws from the stacked law, or for finite families the exact stacked distribution and event probabilities.

The weights are a stacked predictive mixture. They are not posterior model probabilities and make no claim about which structure is true.

### Decide over the structures

`structural_atoms` turns each candidate into a structure whose probability is its stacking weight, and `decide` evaluates a decision contract over them with `BayesOverStructures` (see [decisions](../decisions.md)). You supply the evidence under each structure, for example the interventional law each candidate gives. The result reports each action's weighted value and the verdict. Because the probabilities are stacking weights, the decision is a predictive-mixture decision, not a decision under posterior model probabilities.

### Stack on rows observed under interventions

Structures that agree on every observational law cannot be told apart by observational rows: they score alike. Rows observed under an intervention can. Declare the regime of each validation row, one mapping per row of the variables fixed in that row and the values they were fixed at (an empty mapping is an observational row):

```python
rows = mr.StackValidation.gaussian(
    {"X": [1.0, 1.0], "Y": [1.0, -0.5]}, regimes=[{"X": 1.0}, {"X": 1.0}]
)
```

A row then contributes the density of its other variables under that intervention, the marginal of the mutilated joint law (Cooper and Yoo 1999; Hauser and Buhlmann 2012), or for a finite stack the truncated-factorization probability of its observed cell. The value recorded for a fixed variable is not scored. A regime is never assumed: a missing regime, a regime that fixes a variable the compositions do not have, and a regime that fixes every variable are refused by name (`mechanism_revision.interventional_*`). The weights remain a predictive mixture on the retained rows; a regime in which the alternatives agree separates nothing. Validation evidence is checked against the ledger as for any stack, and against every role of every earlier step once the lineage has proposed revisions.

## Partially pool related mechanisms

A parent mechanism and its contextual specializations can be pooled by a hierarchical normal model: each specialization's coefficient is a draw around the parent's with a between-context variance, and each context's data inform its own coefficient and, through the parent, the others. Linear-Gaussian coefficients and the intercept are pooled from their reported variances; finite tables are pooled on the additive log-ratio scale from per-row observation counts.

Pooling is admitted only when:

1. the revision declares the exchangeability of the specializations around the parent under a named assumption;
2. each specialization is the parent's quantity in another population or regime and differs in no other coordinate;
3. the evidence ledger admits a combination of the parent's and the specializations' evidence as pairwise independent: disjoint known observations and active sources. The ledger is asked on a copy, so the check never changes it.

`Exchangeability::ParentAndChildren` treats the parent as one more exchangeable unit; `ChildrenAroundParent` treats only the specializations as exchangeable and takes the parent as the prior for the common mean. The between-context variance is estimated by REML (default), by the method of moments, fixed by you, or integrated over a declared finite prior. The result reports each context's own weight (one is no pooling, zero is complete pooling) and the pooled mechanisms, which compose again like any fitted mechanism.

### Pool related mechanisms jointly

Pooling each scalar on its own ignores that the parameters of related mechanisms move together: the intercept and slope of one fit, the coefficients of two mechanisms of one context, and the same parameter across contexts through the common mean. A joint pooling over ordered, stable coordinates keeps all of it. Give the request a joint declaration (`joint=mr.JointPooling(...)` in Python, `JointPoolingSpec` in Rust):

- the **coordinates**, an ordered list of `(variable, term)` pairs, or by default every parameter of every pooled variable (variables in name order, each intercept then its coefficients by parent name); the order used is recorded in the artifact;
- the **between-context covariance**: `JointBetween.fixed(values)` states it (the posterior is then exact given it and the declared coverage claim applies); `reml()` and `dersimonian_laird()` estimate a diagonal covariance per coordinate, a plug-in value that understates its own uncertainty, so no coverage is claimed for it; a prior over the covariance or an unrestricted estimate is not offered;
- one **member** per context, parent first, naming the context's other pooled versions and its **within-context covariance**: `JointWithin.supplied(values)` is the full covariance from a joint fit, `JointWithin.derived(cross, independent_by_design=...)` assembles it from the versions' own reported covariances and the cross blocks you declare between the variables. A zero block is a declared independence and needs its justification; a missing block is refused.

The result keeps the joint posterior over all coordinates of all contexts. `pooled.joint` gives the coordinates, the between-context covariance used, the common mean, and each context's pooled mean, covariance and own-weight matrix; `pooled.cross_covariance(a, b)` gives the covariance between two contexts. The pooled mechanisms of a context, `pooled.member_mechanisms(member)`, carry their marginal posterior as their uncertainty, and `pooled.dependence(member, variables)` gives the cross-covariance blocks a composition of those variables needs, so a contrast through a chain of pooled mechanisms keeps its covariance (a variable the pooling does not cover is refused unless you name it in `independent_of` with its parameter terms). `pooled.joint_law(members, draws=...)` publishes the pooled joint posterior as aligned draws, moment matched to the pooled mean and covariance, which a decision contract and a design ranking read as a belief. Its calibration label stays `not_measured`; the coverage and decision claims belong to the unit's measurement, not to the artifact.

The joint pooling is admitted by the same exchangeability and evidence gate as the scalar one, applied to every member. It additionally refuses, with its own detail, a missing, mis-shaped, non-finite, asymmetric, indefinite or singular covariance (nothing is symmetrized or regularized), coordinates the contexts do not share, a declared dependence between contexts' evidence, and finite-table mechanisms. Independence is never substituted silently. `export()` seals the coordinates, covariances, assumptions, numerical configuration and pooled result; a consumer replays it from those inputs to the same bits, and an altered covariance entry is refused. A claim made through the pooling is recomputed or withdrawn when any member's version or evidence changes. The scalar pooling above is unchanged.

## Revalidate dependent claims

A `MechanismRevisionScene` is a lineage and the claims resting on it. `RevisionVerification` compares two scenes using the claim graph of [composition verification](../composition-verification.md#mechanism-revisions).

| Standing | When |
|----------|------|
| `still_valid` | nothing the claim rests on changed; this includes every claim on the parent of a specialization and every claim identified from the graph alone |
| `recompute` | a version it rests on was superseded, a source of its evidence was superseded, replaced or updated, or it moved to a refitted version under a derivation the revision does not invalidate |
| `withdrawn` | a version it rests on was retired, a source of its evidence was withdrawn, or it moved to a version that needs re-identification without supplying a new derivation. Removing the old derivation still requires re-identification. |

A withdrawn claim keeps its earlier numbers untouched; classification edits nothing. `require_valid` returns `mechanism_revision.claim_not_valid` with the standing and reasons.

## The lineage binds model-conditional routes only

The lineage identity enters the identity of a result identified conditional on fitted mechanisms and nowhere else. A composition with no lineage keeps its plan identity byte for byte (`bound_identity_hex` equals `plan_identity_hex`). A result identified from the graph alone has no lineage in its digest, so a revision never moves it. Declare which a claim is with `model_conditional_claim` and `graph_identified_claim`.

## Save and replay

`StackedMechanismComposition::export` and `PooledMechanismSet::export` seal a `mechanism_revision_v1` artifact: the lineage, the memberships, the candidate compositions with the held-out log densities (or the pooled units, assumption and admission identity), the options and seed, the query and the stored result. `consume_mechanism_revision_artifact` trusts none of it. It recomputes the premises digest, rebuilds the lineage with every version identity recomputed, fits the weights and replicates again (or pools again) and requires bit-identical results. Pass the digest you retained independently to refuse a consistently resealed edit.

The artifact does not carry the ledger. When you supply a ledger, the consumer checks the independence rules against it again. Without one, replay shows the stored numbers follow from the stored premises and says nothing about whether the evidence was independent.

## Worked example in Rust

A shared mechanism `Y = b X + noise` and a competing structure with the opposite slope are stacked on held-out rows, then used in a decision.

```rust
use antecedent::{
    MechanismRevisionSession, RevisionOptions, StackCandidate, StackValidation,
    StackingConfig,
};
use antecedent_contract::mechanism_revision::{EvidenceMembership, EvidenceRole};

// `composition` is a PreparedMechanismComposition of fitted linear-Gaussian mechanisms;
// `alternative` is a MechanismInput for Y with the competing slope; `ledger` holds the
// fit and validation sources.
let mut session = MechanismRevisionSession::introduce(composition)?;
let report = session.add_alternative("Y", alternative, &RevisionOptions::default())?;
let alt = report.versions()[0];

let positive = session.composition()?.clone();
let negative = session.composition_with(&[alt], &ctx)?;
let candidates = vec![
    StackCandidate { label: "positive".into(), composition: positive,
                     version: session.version_of("Y") },
    StackCandidate { label: "negative".into(), composition: negative, version: Some(alt) },
];

// Validation rows retained apart from every fit.
let memberships = vec![
    EvidenceMembership::new(EvidenceRole::Fit, [fit_rows_a, fit_rows_b]),
    EvidenceMembership::new(EvidenceRole::Validation, [held_out_rows]),
];
let stacked = session.stack(
    candidates,
    StackValidation::Gaussian(held_out_table),
    memberships,
    &ledger,
    StackingConfig::new(200, 7),   // bootstrap replicates, seed
    &ctx,
)?;

stacked.weights().weights();                       // point weights on the simplex
stacked.mixture_mean_contrast(&contrast)?;         // sum_k w_k c_k
stacked.mean_contrast_uncertainty(&contrast, CandidateDependence::AssumptionFreeBound)?;
stacked.decide(&decision_contract, evidence_per_structure)?;
let export = stacked.export(query, &ctx)?;         // mechanism_revision_v1
```

If `held_out_rows` shares an observation with either fit source, `stack` returns `mechanism_revision.membership_validation_overlaps_fit` before computing any weight. Running a specialization to another population with `require_derivation_reuse` set returns `mechanism_revision.reuse_mechanism_context_changed`, and the session is unchanged. The complete case, with a pooling and a revalidation after a withdrawal, is `crates/antecedent/tests/mechanism_revision_engineering.rs`.

## Python

`antecedent.mechanism_revision` exposes the same capabilities: a revision session over a prepared mechanism composition, the lineage operations, classification and reuse reports, stacking with memberships and a ledger, a decision over the stacked structures, partial pooling, revalidation of claims, and `export` and consume for the replay artifact. Refusals are typed and list every defect with its detail id.

```python
from antecedent import mechanism_revision as rev

session = rev.introduce(composition)            # a prepared mechanism composition
report = session.add_alternative("Y", alternative, ledger=ledger)   # a second live structure for Y
alt = report.versions[0]

candidates = [
    rev.StackCandidate("positive", session.composition(), version=session.version_of("Y")),
    rev.StackCandidate("negative", session.composition_with([alt]), version=alt),
]
stacked = session.stack(
    candidates,
    rev.StackValidation.gaussian({"X": x_held_out, "Y": y_held_out}),  # or .finite({...})
    memberships=[
        rev.EvidenceMembership("fit", (fit_a, fit_b)),
        rev.EvidenceMembership("validation", (held_out,)),   # must be disjoint from the fit sources
    ],
    ledger=ledger,
    replicates=200,                              # Bayesian-bootstrap replicates of the weights
)
print(stacked.weights.of("positive"))            # a predictive mixture, not model probabilities
stacked.mixture_mean_contrast(contrast)

# Decide and value information over the structures.
state = rev.DecisionState.mean_contrast(contrast)
stacked.decide(contract, evidence_per_structure)
belief = stacked.decision_prior(state)               # the stack as a belief over the state
prior = design.StatePrior.from_stack(belief)        # weighted draws, bound to the belief's identity
design.evsi(...)                                    # value the studies under that prior

# Partial pooling, revalidation and replay.
pooled = session.pool(
    rev.PoolingRequest(parent, (child,), "children_around_parent", rev.TauTreatment.reml(),
                       assumption_id="contexts_exchangeable"),
    ledger=ledger,
)
exported = stacked.export(rev.StackedQuery.mixture_mean_contrast(contrast))
```

`session.scene(claims)` and `session.revalidate(previous, claims, ledger=ledger)` classify claims after a later revision, and `rev.consume_mechanism_revision_artifact` replays an export. The lineage operations `refit`, `specialize`, `merge`, `supersede` and `retire` mirror the Rust session.

## What is refused and why

Every refusal carries a `mechanism_revision.*` detail naming the defect, the offending subject and the remedy. The main ones:

| Detail | Meaning |
|--------|---------|
| `lineage_cycle`, `lineage_unknown_version`, `lineage_version_id_mismatch`, `lineage_duplicate_version` | the lineage is not a well formed graph of the versions it names |
| `lineage_live_slot_conflict` | two live versions fill one variable and context and are not declared alternatives |
| `lineage_merge_arity`, `lineage_merge_coordinate_mismatch` | a merge of fewer than two versions, or of versions that are not of one quantity |
| `lineage_not_live`, `lineage_retired_parent` | a revision of a superseded or retired version, or a retired parent |
| `lineage_refit_slot_changed`, `lineage_specialize_context_mismatch`, `lineage_supersede_target_mismatch` | a refit that moves the variable or context, a specialization whose context is not its output's, a supersession by a version that is not live or not of the variable |
| `reuse_target_changed`, `reuse_premises_changed`, `reuse_invariance_changed`, `reuse_mechanism_context_changed`, `reuse_mechanism_parents_changed`, `reuse_latent_causes_changed`, `reuse_mechanism_set_changed` | a derivation may not be reused; the obligation names what changed |
| `derivation_target_invalid` | a retained derivation does not validate against its target |
| `membership_validation_overlaps_fit`, `membership_validation_overlaps_selection`, `membership_validation_overlaps_proposal` | validation evidence is not out of sample |
| `membership_validation_overlap_unknown` | the overlap cannot be computed, so independence is not assumed |
| `membership_validation_missing` | stacking needs retained validation evidence and none is declared |
| `membership_undeclared_reuse` | proposal, fit or selection evidence overlap without a declaration |
| `membership_source_unknown`, `membership_sources_empty`, `membership_role_repeated` | a malformed membership |
| `stacking_candidates_invalid`, `stacking_validation_invalid` | fewer than two candidates, candidates that do not share variables, units, transforms or levels, or validation rows that do not score |
| `pooling_exchangeability_undeclared` | no named exchangeability assumption |
| `pooling_coordinate_mismatch` | a specialization differs from the parent in more than the population or regime |
| `pooling_evidence_double_counted`, `pooling_source_retired`, `pooling_ledger_refused` | the evidence overlaps, rests on a withdrawn source, or the ledger refuses the combination |
| `pooling_inputs_invalid` | another family, another structure, a missing parameter variance, fewer than two exchangeable units |
| `joint_pooling_covariance_missing`, `joint_pooling_covariance_shape`, `joint_pooling_covariance_not_finite`, `joint_pooling_covariance_not_symmetric`, `joint_pooling_covariance_not_psd`, `joint_pooling_covariance_singular` | a joint pooling covariance that is absent, mis-shaped, non-finite, asymmetric, indefinite or whose within-context plus between-context sum is singular; none is repaired |
| `joint_pooling_coordinates_incompatible`, `joint_pooling_family_unsupported`, `joint_pooling_dependence_unsupported`, `joint_pooling_representation_unsupported`, `joint_pooling_draws_invalid` | coordinates the contexts do not share, a finite-table mechanism, a declared dependence between contexts' evidence, a composition variable neither pooled nor declared independent, or a joint law the draws cannot represent |
| `unresolved_open_identification`, `unresolved_confounding`, `unresolved_unsupported_specialization`, `unresolved_evidence_overlap`, `unresolved_incompatible_joint_law` | an issue the revision left open; reported in the outcome, and a refusal for a caller that cannot proceed past it |
| `decision_unsatisfied` | the decision contract is invalid, the structures are malformed or Bayes weighting has no genuine structure probabilities |
| `claim_not_valid` | a claim is to be recomputed or is withdrawn |
| `artifact_premises_mismatch`, `artifact_weights_mismatch`, `artifact_pooling_mismatch`, `artifact_result_mismatch`, `artifact_unreplayable`, `artifact_kind_mismatch` | the artifact does not replay to the stored bits, or is not a mechanism revision artifact |

Unresolved issues are never dropped, defaulted or turned into a point value: a revision that cannot be settled reports what is open.

## What the uncertainty claims

- **Stacking weights** are a predictive optimum on the validation units supplied. Their bootstrap replicates describe the sensitivity of the weights to which validation units were drawn. They are not probabilities that a structure is true.
- **Stacked contrast variance** is the law of total variance over the replicates: the mean within-candidate first-order parameter variance plus the variance of the weighted contrast across weight replicates. The candidates are fitted to overlapping data, so their errors are not independent; the default `AssumptionFreeBound` reports the largest variance any correlation structure can give, and `DeclaredIndependent` is an assumption you state. The finite family carries only the weight term.
- **Stacked intervals** (`contrast_interval`, `outcome_interval`) are equal-tailed intervals of a mixture of normals. They describe how the candidates' answers are spread. They carry no coverage claim until a measurement establishes one, and they are not calibrated intervals.
- **Pooled variances** are exact given the between-context variance when it is a plug-in, and the plug-in carries no uncertainty of its own (the usual empirical-Bayes understatement). A declared prior on it does. The pooled covariance of a linear-Gaussian mechanism is diagonal under the scalar pooling; the joint pooling keeps the full covariance, exact given the declared between-context and within-context covariances, with the same plug-in understatement for an estimated diagonal between-context covariance. The within-context covariances are estimates taken as known, and the published joint law is a moment-matched set of rows, not a draw from a sampler.
- **Selection.** Weights formed on validation evidence do not carry the uncertainty of choosing which structures to propose. That is the host's step and stays outside the claim.

## Limits

- Stacking and pooling cover the linear-Gaussian and finite-table families of mechanism composition; candidates of mixed families are refused.
- A stack scores the joint observational law of the composed variables, so a conditional-outcome-only validation is not offered.
- The scalar pooling is per parameter; a joint pooling carries the covariance within and between mechanisms and contexts for linear-Gaussian mechanisms. Finite rows are pooled on the log-ratio scale ignoring the sampling covariance of one row's log-ratios. A row with probability exactly zero or one is refused unless a continuity handling is declared.
- Revalidation reads declared dependence: a claim that is not declared to rest on a version is not reached by its revision.
- Replay shows that stored numbers follow from stored premises. It does not show that the producer chose coherent premises or that the evidence was independent without the ledger.
- The number of candidates, validation units, bootstrap replicates and belief draws is limited by the execution's memory budget, not by a constant: the bytes a fit, a bootstrap, a density matrix or a belief needs are admitted from the execution context before they are allocated, and a quote the budget cannot admit is refused as `execution_resource_limit` with nothing allocated. Stored lineages, memberships and poolings carry no count cap; their size is the artifact's own.
- Observation acquisition, the proposal of candidate structures and deployment stay with the host.

## Related

- [Compose independently fitted mechanisms](../composition.md#compose-independently-fitted-mechanisms)
- [Choose and inspect mechanisms](mechanism-selection.md)
- [Check a composition after a change](../composition-verification.md)
- [Evidence ledger](../evidence-ledger.md)
- [Decisions](../decisions.md)
- [Identities of composed results](../architecture/composition-identities.md#mechanism-revision)
