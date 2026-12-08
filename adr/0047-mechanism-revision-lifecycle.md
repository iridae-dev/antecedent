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

Stacking weights reuse the numerical machinery of structural weights and never its scientific meaning. A weight is the share of a predictive mixture fitted on validation evidence; it is not a posterior and not a probability that a structure is true. The weight has its own basis, `StructuralWeightBasis::PredictiveStacking` (wire spelling `predictive_stacking`), and every result, payload and sealed artifact that carries a stack's weights names that basis: the structural decision of a stack reports `weight_basis: predictive_stacking`. The stack's structures enter the inverse query and the robust adapters without weights, as scenarios, so a stacking weight is never read as a `posterior_probability` and never profiled as a credible probability; under a decision adapter a `predictive_stacking` basis is a claim without a probability, and a Bayes policy over it is refused. All candidates of a stack share the composition's target population and regime; a candidate composed for another context is refused with `IncompatibleCandidate`, because one validation set scored against compositions of different contexts would read as an exchangeability that stacking does not establish. The fit reports the groups of candidates the validation rows cannot tell apart (equal held-out densities on every scored unit), because the optimum is then not unique and the returned split is only the limit of the iteration from the uniform start. A decision or a belief refuses when the members of such a group disagree on the decision-relevant quantity, since their split would act as an undeclared within-class measure. The remedy is a class measure declared under a named assumption, which replaces the split inside each group and keeps the group's total weight, or interventional validation that separates the candidates. When the members agree, the split cannot change the decision and the stack proceeds.

A stack's structures enter a structural decision as atoms identified by the identity of the
declared structure and of the composition compiled for it; a candidate's label is a display
name. Evidence under a structure is bound to its composition by the snapshot identity it carries:
evidence that names another composition is refused, and a decision over arms draws each
structure's evidence from that structure's own composition. The decision is evaluated under the
caller's declared structural policy; only a Bayes policy reads the stacking weights as
probabilities.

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

The belief is declared to the compiled design-ranking route as weighted draws
(`StackedDecisionPrior::state_prior`, a `PriorDeclWire::WeightedDraws` that carries the belief's
identity). Every candidate study must name that identity as its signal prior, so a study built
for another belief refuses. The route values the studies exactly as it values any belief of
weighted draws, so a decision that all structures answer alike has value zero and a decision on
which they disagree has a positive value bounded by perfect information. The value is
conditional on the stack, which is a predictive mixture and not a posterior over structures; the
estimator carries no coverage claim and is only as good as the signal law of the caller's
provider.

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
typed refusal. A specialization differs from its parent in the population and regime of the
same mechanism only: another parent set, other shared latent causes, another conditioning set,
or another unit, transform or horizon is refused as not comparable. The evidence of each member
is the evidence recorded for its version (its Fit sources and the source its declaration
names); a member that names other sources is refused, and the sources of every member enter the
pooling artifact and the `Fit` membership of the versions declared from the pooled mechanisms
(`PooledMechanismSet::fit_evidence`), whose artifact identity commits to the admission that
names them. The pooled version's own `evidence_id` stays the single ledger source of the member it
stands for, since an identity names one source; the sources of all members reach the pooled
versions through that membership and the admission, not through that identifier. For a joint
pooling the evidence of a member is the recorded evidence of every version the member pools, and
sources a caller names that differ from it are refused.

### Dependent claims

A `MechanismRevisionScene` is a lineage and the claims resting on it. Versions are nodes of
`NodeKind::MechanismRevision`, depending on every ledger source of their evidence: the source
their declaration names, and every source of the revision that made them, in any role. A
model-conditional claim depends on every version it composes, not only on the versions that
distinguish its candidates, by model-version dependencies, and on the declared structure of
the composition by a structural-derivation dependency; it carries the identification
derivation when it has one. A graph-identified claim depends on no version. A claim is:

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

### The lineage binds model-conditional routes only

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
assertions of the two units, with the intervals they claim, are registered by this ADR below;
earning them is a separate step and is not part of this decision.

## Intervals claimed and the approximations they carry

Both units claim their published intervals at the nominal level and are measured on them
(`inference_claim = "interval"` in their capability records; the support statements say so).
The claims are:

- `structural.mechanism_revision_stacked_composition`: the equal-tailed interval of the stacked
  contrast (the mixture of normals at each candidate's contrast and first-order variance,
  weighted by the stacking weights) covers the true contrast; the equal-tailed interval of the
  stacked outcome law covers a new unit's outcome under the intervention. `mean_contrast_uncertainty`
  is the published uncertainty behind the contrast interval: the law of total variance over the
  Bayesian-bootstrap weight replicates (Rubin, 1981) and the candidates' first-order parameter
  variance.
- `structural.mechanism_partial_pooling`: the interval of a pooled parameter, the pooled value
  plus or minus the normal quantile times its posterior standard error (which includes the
  uncertainty of the common mean), covers that context's parameter, at a declared between-context
  variance.

Both are conditional on a design, and the design is what the measurement scores. The documented
approximations are not hidden by the claim:

- the first-order (delta-method) variance omits second-order terms;
- a plug-in between-context variance (REML or DerSimonian-Laird) understates its own
  uncertainty, so the pooled interval under an estimated variance is reported without a
  coverage claim; the claim is made at a declared fixed value or prior, and the reported
  variances are themselves estimates;
- candidate dependence: `AssumptionFreeBound` is the conservative variance bound that holds for
  any dependence between the candidates' parameter errors; `DeclaredIndependent` is valid only
  for candidates fitted on disjoint evidence, which `DependenceInput::IndependentByDesign` and
  the disjoint ledger sources state;
- selection uncertainty of the weights is carried by the Bayesian bootstrap over the validation
  units only; it does not carry uncertainty of the candidates' fits or of which structures were
  proposed;
- the outcome interval takes each candidate's mechanisms as exact, so it is an interval for a
  new unit and omits the parameter uncertainty of the candidates;
- the stack is a predictive mixture: when no candidate is the generating structure no coverage
  is claimed.

## Assertions registered by this decision

The assertions are new scientific content, registered here and earned separately (ADR 0042 for
the verification side, ADR 0043 for the measurement side). A verification test declares its unit
with `evidence_unit!`, runs the compiled public entry and compares each published value with a
number written in the test from the stated formula; it does not read the expectation from the
library. Each test repeats its fixture rather than sharing a helper with a measurement assay.
Measurement assays score the published product at the unit's claimed design against a truth held
independently of the library, in `crates/antecedent/tests/mechanism_revision_measurement.rs`; no
band is asserted and a miss is a finding about the route.

### Verification: `structural.mechanism_revision_stacked_composition`

In `crates/antecedent/tests/mechanism_revision_verification.rs`:

- `symmetric_validation_rows_stack_to_equal_weights_and_a_zero_contrast`: validation rows
  y = (1, -1) at x = 1 give weights one half each and a zero mixture contrast.
- `asymmetric_validation_rows_stack_to_the_closed_form_weight`: rows y = (1, -1, 1) give the
  weight `(2u - v) / (3 (u - v))`, `u` and `v` the standard normal density at 0 and 2.
- `three_candidates_stack_to_the_weights_that_satisfy_the_optimality_conditions`: the
  stacking optimality conditions `mean_i p_ik / sum_j w_j p_ij = 1` on the support and at most
  1 off it, with the mixture contrast, components, structural atoms and decision values.
- `a_bootstrap_of_rows_that_all_favour_one_candidate_has_no_weight_variance`: every replicate
  is the vertex, the weight variance is zero and the within-candidate variance is 0.04 under
  both candidate dependences.
- `bootstrap_weights_follow_the_dirichlet_reweighting_of_two_rows`: with two rows the
  Bayesian-bootstrap weight is a clipped linear function of a uniform draw; its mean, variance
  and boundary masses have closed forms; replicates are seed-deterministic.
- `the_contrast_uncertainty_is_the_law_of_total_variance_over_the_weight_replicates`:
  `mean_contrast_uncertainty` equals the within term (`sum w^2 V` under `DeclaredIndependent`,
  `(sum w sd)^2` under `AssumptionFreeBound`) plus the variance of the weighted contrast over
  the replicates.
- `without_replicates_the_contrast_variance_is_the_point_weight_combination`: the variance at
  the point weights, and refusal without a parameter law.
- `the_outcome_and_contrast_intervals_are_the_quantiles_of_the_stacked_mixtures`:
  `outcome_interval`, `outcome_mixture` and `contrast_interval` against bisection on the
  hand-written mixture-of-normals distribution function; a level outside (0, 1) refuses.
- `sampling_the_stack_draws_from_the_mixture_and_degenerate_weights_reproduce_a_candidate`:
  degenerate weights reproduce the candidate's own draws; a balanced stack has mean 0 and
  variance 2.
- `a_finite_stack_has_the_exact_mixture_distribution_and_event_probability`: weight 7/9 and
  `P(Y = 1 | do(X = 1)) = 2/3`; queries of the wrong family refuse.
- `the_stack_decides_over_its_structures_with_the_weights_as_probabilities`: `decide` weighted
  values and verdict, and `structural_atoms` ids and probabilities.
- `a_gaussian_stack_seals_into_an_artifact_that_replays_bit_for_bit` and
  `a_finite_stack_seals_into_an_artifact_that_replays_bit_for_bit`: export and
  `consume_mechanism_revision_artifact` replay every query to the same bits.
- `a_tampered_or_mismatched_stacked_artifact_is_refused_by_name`: premises, weights, result,
  kind and ledger mismatches each refuse with their reason.
- `stacking_refuses_validation_that_overlaps_the_fit`,
  `stacking_refuses_unindependent_missing_or_undecidable_validation_evidence` and
  `stacking_refuses_invalid_candidates_and_invalid_validation_rows`: every membership and
  input refusal.
- `decision_belief::the_decision_prior_takes_its_weights_and_draws_from_the_requested_basis`:
  the decision prior's weights and draws under each weight basis. The expected values of sample
  and perfect information over a weighted belief are verified with the design ranking unit
  (`design_ranking_values_a_weighted_draws_belief_by_the_enumerated_evsi`).

### Verification: `structural.mechanism_partial_pooling`

Moved to `crates/antecedent/tests/mechanism_partial_pooling_verification.rs`:

- `a_fixed_tau_pools_intercept_and_coefficient_of_every_context_to_the_normal_normal_posterior`:
  at a fixed between-context variance the pooled intercept and coefficient of the parent and
  each specialization equal the hand-computed normal-normal posterior.
- `the_own_weights_and_shrunk_values_of_two_contexts_are_the_hand_numbers`: the own weights
  `tau^2 / (tau^2 + v)` and the shrunk values of two contexts, with the common mean.
- `the_dersimonian_laird_between_variance_is_the_closed_form`: the method-of-moments
  between-context variance `max(0, (Q - (k - 1)) / (W - sum w^2 / W))`.
- `the_restricted_likelihood_between_variance_with_equal_variances_is_the_sample_variance_less_v`:
  the REML estimate on a case with equal variances, where it has a closed form.
- `log_sigma_is_pooled_on_the_log_scale_from_its_standard_errors`: the residual scale pooled on
  the log scale from the reported standard errors of `log sigma`.
- `contexts_around_the_parent_take_the_parent_as_the_prior_of_the_common_mean`: the
  children-around-parent exchangeability takes the parent's estimate and variance as the normal
  prior of the common mean and returns the parent unchanged.
- `finite_rows_pool_on_the_log_ratio_scale_with_half_count_continuity`: the additive log-ratio
  pooling of finite rows, with the half-count continuity of a boundary probability.
- `a_sealed_pooling_replays_to_the_same_bits_and_a_tampered_artifact_is_refused` and
  `a_sealed_finite_pooling_replays_its_probabilities_bit_for_bit`: export and consume replay,
  and the refusal of an edit.
- `the_admission_gate_refuses_each_unadmissible_pooling_with_its_reason`: a double count, a
  retired source, an overlap the ledger cannot decide and a coordinate mismatch each refuse with
  their reason; `numbers_that_cannot_be_pooled_are_refused_with_the_input_reason`: malformed
  variances refuse with `POOLING_INPUTS_INVALID`.
- `the_conformance_fixture_is_the_closed_form_shrinkage_of_the_pooled_coefficients`: the
  conformance fixture of the closed-form shrinkage is read and compared.

### Measurement

All assays run the facade end to end on rows simulated inside the replicate, at the sample-size
grid around 200 rows per sample, 95% nominal level, and a refusal counts as a miss.

- `stacked_contrast_interval_covers_the_true_contrast`: product
  `mechanism_revision.stacked_composition.contrast_interval.1`. Design: two structures of
  `Y` given `X` (`X ~ N(0, 1)`, `Y = X + N(0, 1)`); the slope candidate is fitted on its own
  sample, the null candidate on a second, the root on a third and the stack validated on a
  fourth, all disjoint and of `n` rows, matching the declared independent-by-design dependence
  and the ledger's disjoint sources. Truth: the contrast 1 of the generating model. Score: the
  equal-tailed 95% interval of the stacked contrast covers it.
- `stacked_contrast_assumption_free_band_covers_the_true_contrast` and
  `stacked_contrast_declared_independent_band_covers_the_true_contrast`: product
  `mechanism_revision.stacked_composition.contrast_uncertainty.1`. Same design and truth. Score:
  the point plus or minus 1.96 times the square root of the published total variance, under
  `AssumptionFreeBound` and `DeclaredIndependent`, covers the true contrast.
- `stacked_outcome_interval_covers_a_new_unit`: product
  `mechanism_revision.stacked_composition.outcome_interval.1`. Same design. Truth: a new unit's
  outcome drawn from the generating model under `do(X = 1)`. Score: the equal-tailed 95%
  interval of the stacked outcome law covers it.
- `pooled_interval_covers_the_context_coefficient_at_fixed_tau`: product
  `mechanism_revision.partial_pooling.interval.1`. Design: three contexts with coefficients
  `theta_j ~ N(0.5, 0.04)`; each context simulates `n` rows `Y = theta_j X + N(0, 1)` and its
  estimate and variance are fitted by least squares from them, so `n` sets the shrinkage and the
  width; the parent and two specializations are pooled at the true between-context variance with
  the parent exchangeable. Truth: the first specialization's realized coefficient. Score: the
  pooled coefficient plus or minus 1.96 times its posterior standard error covers it. An
  estimated between-context variance is not scored; no coverage is claimed for it.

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
  makes no coverage claim. The intervals of the stack and of the pooling are claimed on the
  designs stated above, with their documented approximations.
- The statistics of stacking and pooling live in the stats and model crates; this decision
  fixes the rules and the gates the numerical routes must pass before they run.
