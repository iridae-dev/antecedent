# ADR 0049: Revision-aware causal discovery

- Status: Accepted
- Date: 2026-12-08

## Context

Mechanism revision (ADR 0047, 0048) keeps fitted mechanisms as versions of a lineage, classifies
what a revision changed, gates validation on independent evidence and carries structure
uncertainty by predictive stacking. Causal discovery (selective discovery, per-population
discovery) returns a structure from one dataset. Nothing connects them:

- a later discovery that differs from the live mechanisms cannot be read as a set of candidate
  revisions. Its edges name variables and marks; the lineage holds versions with parent
  coordinates. Without a bridge, a user either ignores the finding or rebuilds the composition by
  hand and loses the record that a dataset proposed the change;
- a degraded mechanism cannot be turned into a *scoped* search. A full search over every
  variable discards what is already established about the unaffected part of the model, and the
  only way to keep it is background knowledge, which is an unprovenanced assertion today: it can
  be a graph discovered from the very rows the search reads;
- structure stacking scores validation rows under the *observational* law of each candidate. Two
  candidates that are observationally equivalent (`X -> Y` and `Y -> X`) receive equal weight on
  any observational rows, so the rows an experiment produces cannot separate them;
- the evidence-role rules of ADR 0047 are checked within one revision call. A row that proposed
  a structure in one step can validate it in the next, which is the circularity the roles exist
  to prevent.

This decision adds the four missing pieces and nothing else. It adds no discovery framework, no
lifecycle, no decision engine and no ledger. Every piece plugs into a route that exists:
proposals are accepted through `add_alternative` and `specialize`; standing comes from the
existing stack; discovery runs through the existing selective routes; the evidence ledger
decides overlap.

## Decision

### A discovery produces proposals, never versions

A *proposal* is a value with an identity and no standing. `MechanismRevisionSession::
propose_from_discovery` reads a discovered structure and the live mechanisms of the session and
returns a `ProposalReport`; it creates no version, changes no lineage and holds no state beyond
a private audit record (below). A proposal becomes a version only when the caller passes the
fitted numbers to `accept_proposal`, which checks that their coordinates are the proposal's and
then calls the existing `add_alternative` or `specialize` with a `Proposal` membership naming the
discovery's ledger sources. Proposals are session-local values; they are not an artifact kind
(they are reproduced from the structure and the lineage, and become exportable by being
accepted, as versions of `mechanism_revision_v1`).

The rules layer is `antecedent_contract::mechanism_revision::proposal` (no statistics, like
`classify`). It reads the live declarations of the lineage and a neutral view of the discovered
structure (marked edges between named variables) and decides, per pair of searched live
variables, from the live relation and the discovered relation:

| Discovered, against live | Proposal | Class |
|--------------------------|----------|-------|
| same adjacency and orientation | none (a different coefficient is a refit, which discovery makes no claim about) | |
| edge present, not a live parent, directed into the variable | `AddedParent` | Structure |
| live parent edge absent | `RemovedParent` | Structure |
| live edge reversed | `ReversedOrientation`: both endpoints change | Structure |
| undirected in the equivalence class | the current orientation is retained; the reverse (or each orientation, when the pair is not live) is proposed and the orientations are marked as members of one class | Structure |
| bidirected edge (latent confounding) | `LatentCause`: both endpoints gain a shared latent cause, any live edge between them is removed, and a `Confounding` issue is reported | Structure (`LatentCausesChanged`) |
| circle endpoint, conflict, edge the search did not settle, `search_incomplete` or `orientation_conflict` | none: an `UnresolvedStructure` issue names the edge and the reason | |
| lagged parent | refused (see below) | |

Every proposal is `RequiresReidentification`: it is classified by `classify_revision` and
assessed by `assess_revision` on the revised declarations, so an earlier derivation is never
reused for it. A proposal from a per-population difference is a candidate specialization with an
open invariance obligation; no selection target or invariance admission is derived from an edge
difference (the refusal of `request_selection_targets_from_differences` stays in force). Only a
same-structure change of coefficients is a refit, and discovery makes no coefficient claim, so a
discovery never proposes one.

A proposal carries only coordinates: the output and parent quantities, the conditioning set and
the shared latent causes of the revised mechanism, never a number, an artifact or an evidence
identity. The parent quantity of an added parent is the live output quantity of that variable
brought to the context of the mechanism that gains it (a fit sees its parents in the context it
was fitted in), which is the coordinate the composition requires of a parent. The identity of a
proposal is a canonical digest of its kind, the revised coordinates of every changed mechanism and
the sources it came from; sets are order- and repeat-insensitive, so the identity does not depend
on variable order, edge order or the listing order of the sources.

The orientations of the undirected edges of a discovered structure are one equivalence class,
and a combination of orientations is a proposal only as a member of that class: a combination is
a member when the pattern with those orientations extends to a directed acyclic graph that keeps
the skeleton and adds no unshielded collider, and that graph passes the Markov-equivalence test of
the graph crate. The extension is constructed, never searched by enumerating completions, so no
size bound applies. A proposal reports whether its orientation is a `Member` of the class,
`Outside` it or `Undecided` (when the pattern has an unsettled, bidirected or circle edge), and
the equivalent orientations it lists are the members only. The composition's own refusals (a cycle, a missing producer) apply as they always do.

A discovered structure that names a variable the lineage holds no live mechanism for is refused,
as is one whose proposals the session cannot compose. A live variable the structure did not
search is reported as not searched; nothing is inferred about its edges.

#### Temporal structures

A lagged parent is a parent whose quantity is at another horizon than its producer. The
composition requires a parent and its producer to be the same coordinate in horizon
(`QUANTITY_HORIZON_MISMATCH`) and holds one mechanism per variable, so a variable at two horizons
is two variables with two mechanisms, and a lagged edge of a temporal discovery has no
representation in a static composition. A structure with a lagged node is therefore refused with
`mechanism_revision.proposal_unsupported_lag`, naming the edge; it is not narrowed to its
contemporaneous edges, because a lagged parent that is dropped is a changed claim.

### Strict lineage-wide evidence roles

ADR 0047 checks roles within one revision. A session that has begun a proposal flow additionally
keeps a private record of the roles of every step (every proposal call as `Proposal` evidence,
every revision with memberships, every stack with its validation evidence) and applies one rule
to every later step:

> an observation that served in any role of an earlier step is refused as validation evidence of
> a later step.

Proposal, fit and selection evidence of a later step may reuse earlier observations as the
revision declares (the within-step rule of ADR 0047 is unchanged). Validation evidence is never
overlapping with any earlier role, however the revision is declared, and an overlap the ledger
cannot compute refuses: independence is never assumed. A row that informed one proposal is burned
for validation of the lineage; a row used once to validate is burned for validating again. There
is no adaptive holdout: the reusable holdout (Dwork et al. 2015) and data fission are not offered,
because both need a mechanism (noise addition, a bounded number of queries) this library does not
hold, and a borrowed name for plain reuse would be a silent claim. The honest reuse offered is
the sample split by rows (`discover_on_split`) and a fresh batch.

The record starts at the first revision of a session, whether or not it ever proposes; the
within-step check applies in every case. A proposal
reports `prior_discovery_passes`: the passes the caller declares plus the earlier proposal calls
of the session whose sources overlap the new ones (an overlap the ledger cannot decide counts as
an overlap). A proposal with a prior pass has any downstream interval claim withheld as point-only,
as for every discovery-dependent node. The ledger does not detect adaptive reuse by itself; the
counts are reports of what the session and the caller declared.

### Interventional stacking

Stacking scores validation rows by the density of each alternative. The existing density is the
joint *observational* law, so observationally equivalent structures tie. Rows produced under
interventions are scored by the *interventional likelihood factorization* (Cooper and Yoo 1999;
Hauser and Buhlmann 2012): a row that fixes the variables `S` to the values in the row
contributes the density of the remaining variables under `do(S = s)`, the marginal of the
mutilated law on the non-intervened coordinates; the intervened coordinates contribute no
density. For a finite family the contribution is the probability of the observed cell under
`do(S = s)`, by truncated factorization.

`StackValidation` gains `GaussianInterventional` and `FiniteInterventional` variants: the rows and
one declared regime per row, the names of the variables the row intervenes on. `stack` is
otherwise unchanged and still applies the membership gate first. The existing functions are not
touched; the new ones are added beside them. Each row's regime is declared by the caller, never
inferred from the data. Refusals: a regime naming a variable the model does not hold
(`interventional_unknown_variable`), a row that intervenes on every variable of the model so
nothing is left to score (`interventional_degenerate_row`), a regime list whose length is not the
row count (`interventional_regime_missing`), and every existing refusal of the observational
scoring (a singular candidate, a zero-probability cell, an intervention value outside the domain a
consumer was fitted on).

A candidate that is not the generating structure is scored honestly: the weights are a
predictive mixture on the rows retained, and when no candidate generated them no coverage is
claimed (ADR 0047). Interventional rows do not give the stack a posterior over structures, and
no Bayesian-network score with an intervention mask is added to the graph posteriors; that is a
separate decision with its own ADR.

Interventional rows separate candidates that observational rows cannot, and only to that extent: candidates that remain indistinguishable on the interventional rows form an indistinguishable group, and a decision or a belief over a group whose members disagree refuses. A stack over interventional validation is a predictive mixture with the weight basis `predictive_stacking`. The regimes of the rows are evidence about the candidates, not a target context; the candidates share one target population and regime. The stacked belief over a decision state keeps its kind through value of information: it is a `StackedStructures` prior (labels, one weight per structure, draws per structure, states), its identity is recomputed from those parts whenever a design ranking is evaluated, sealed or consumed, and altered weights under the stack's own identity are refused. The sealed assumptions name `prior:predictive_stacking_mixture` and never `prior:weighted_draws`. The expected value of sample information is computed on the same weighted draws as for any weighted-draws prior, so the declaration changes what the value is a statement about and not its number.

### Scoped request and localized search

A *scope* is a statement that part of the structure is already established: a set of searched
variables and, for every pair with no endpoint in the affected set, either an adjacency
(`fixed_present`) or a separation (`fixed_absent`, carrying the separating set the earlier search
found), each with a justification that is either a ledger source or a declared assumption.

`ScopeReceipt` (in `antecedent_discovery::selective`) holds the affected variables, the candidate
variables, the fixed statements with their justifications and a canonical identity. A scoped
contract wraps a `StaticDiscoveryContract` and its receipt; no field is added to the public
contract. The receipt lowers to the contract's own constraints: a fixed adjacency is a required
link (kept, never tested), a fixed separation a both-direction forbidden pair (never tested), and
every pair with an endpoint in the affected set is searched normally. The separating sets of the
fixed separations are given to the orientation. Without a separating set a fixed separation
leaves each unshielded triple through it unresolved; it is never treated as a non-collider and
never as a collider.

That last statement is read from the code, not assumed. In `orientation.rs` the collider rule
takes the separating set of the outer pair from the state; when there is none (a forbidden outer
edge, a pair dropped by a correction, a pair never tested) it marks the triple ambiguous and does
not orient, so Meek's first rule does not treat it as a non-collider; and `load_sepsets_into_state`
stores only what the skeleton recorded and refuses a separator outside the graph rather than
shortening the set. A pair removed by both-direction forbidden knowledge therefore never defaults
to a collider or to a non-collider; it leaves its triples undecided. The scoped search needs the
receipt's separating sets precisely so that it returns what the full search returns: they are
recorded for the fixed separations when the skeleton is built.

The claim is: *if the fixed statements are true and the conditional-independence tests are
correct, the scoped search returns the restriction to the scope of what the full search returns.*
It is verified exactly with a d-separation oracle. It is not claimed that the fixed statements
are true (a false one is reported as an orientation conflict or a differing structure, never
silently honoured), that the scope contains the cause of a degraded mechanism, or recovery on
finite data. Static PC and FCI only; the temporal algorithms refuse a scope.

A scoped run saves the tests it skips and nothing else. Retained statistics are exact-coordinate
(a new batch retains nothing), and a scoped run neither resumes from nor exports a portable state:
the retained state's stage inputs do not carry the receipt, so reuse across scopes would be
unsound. The saving is observed work (`ci_tests_attempted`), and the unit documents it as such.

#### The circularity guard

A justification that is a ledger source is admitted only when the ledger shows its observations
independent of the search's data sources. The search's data sources are declared by the caller
(`discovery_data_source`, `discovery_rows_source`); a discovered graph is a source derived from
the rows it was discovered on (`discovered_graph_source`), so the ledger computes, and the caller
does not assert, that a graph discovered from a dataset overlaps that dataset. A shared
observation refuses with `discovery.knowledge_from_same_data`; an overlap the ledger cannot
decide refuses with `discovery.knowledge_overlap_undecidable` (independence is never assumed).
A declared assumption stays what background knowledge is today, an assertion, and is reported as
one in the receipt. `admit_finished_discovery`, which requires the downstream study to read the
same table the discovery read, is the point-only same-data flow; neither the proposals nor the
scoped search use it.

`mechanism_revision.discovery_request` derives a scoped contract from a session: the affected
variables are those the caller names (for example the variables a mechanism-change detection
flagged); the candidates are the affected variables' live parents plus a declared candidate set;
and every pair with no endpoint in the affected set is fixed from the lineage's parent structure,
justified by the ledger sources the caller names or by a declared assumption. Detection names
affected mechanisms. It does not say why a mechanism degraded (a coefficient, a new parent, a
moderator, a latent cause or noise), and nothing here infers the cause from the degradation:
the scoped search proposes, and only stacking on fresh evidence ranks.

### Standing, and what is not claimed

- A proposal has no standing. Standing is only a stacking weight on validation rows that the
  ledger shows independent of every proposal, fit and selection source of the revision and of
  every earlier step of the lineage.
- A stacking weight is predictive. It is the weight of a mixture that maximizes the log score on
  retained rows (Yao et al. 2018), not a posterior probability of a structure and not a claim
  about which structure is true. Interventional rows change what is scored, not what the weights
  mean.
- Every structural delta needs re-identification. Only a same-structure change of coefficients is
  a refit.
- A coefficient fitted on the rows that selected its parent is selection-biased; it is point-only
  and carries no interval claim.
- Not claimed: that discovery recovers the true graph; a false-discovery or type-I rate over
  repeated passes; a valid post-selection interval for a coefficient fitted on proposal rows; a
  posterior over structures; the cause of a mechanism degradation; value of information for a
  study that observes a functional other than the decision state; replacement of the model by a
  discovered graph.

### Refusals

All are registered in `contract/reason_details.toml` under existing reason codes:
`mechanism_revision.proposal_mismatch`, `proposal_source_unknown`, `proposal_unknown_variable`,
`proposal_unsupported_lag`, `proposal_lineage_overlap`, `proposal_not_composable`,
`interventional_unknown_variable`, `interventional_degenerate_row`,
`interventional_regime_missing`; `selective_discovery.scope_unknown_variable`, `scope_empty`,
`scope_fixed_contradiction`, `scope_algorithm_unsupported`, `scope_separation_invalid`;
`selective_discovery.knowledge_from_same_data`, `knowledge_overlap_undecidable`.

## Units

One route, one unit (ADR 0032). Each is a `program_families!` row entered through
`enter_family`, with a support statement, a capability record, a transport route and a
provenance record:

- `structural.mechanism_revision_discovery_proposals`: the proposal report of a discovered
  structure over a session's live mechanisms; the published product is a deterministic proposal
  set.
- `structural.mechanism_revision_interventional_stacking`: stacking on interventional validation
  rows. A new unit rather than an extension of the stacked unit, because the density, and so the
  science, differs; extending would move an earned unit's records.
- `discovery.scoped_static_search`: PC and FCI under a scope receipt. Its claim differs from the
  full search's, so it is its own unit.

The lineage-wide rule, the proposal classification and the receipt's lowering are operation
assurance under those units.

## Assertions registered by this decision

The assertions are new scientific content, registered here and earned separately (ADR 0042 for
verification, ADR 0043 for measurement). A verification test declares its unit with
`evidence_unit!`, runs the public entry and compares each published value with a number written
in the test; it repeats its fixture rather than sharing a helper with an assay. A measurement
assay scores the published product against a truth held independently of the library; no band is
asserted and a miss is a finding.

### Verification: `structural.mechanism_revision_discovery_proposals`

In `crates/antecedent/tests/mechanism_revision_discovery_verification.rs`:

- `a_collider_class_proposes_the_added_parent_with_its_obligation`: CPDAG `X -> M <- Z` against a
  live `M | X`: exactly one proposal, `AddedParent` `Z` for `M`, class `{Structure}`, obligation
  `MechanismParentsChanged(M)`.
- `an_undirected_edge_keeps_the_current_orientation_and_proposes_the_reverse`: `X - Y` against live
  `X -> Y`: the current orientation is retained, `Y -> X` is proposed, obligations on both
  endpoints.
- `a_bidirected_edge_proposes_a_latent_cause_and_reports_the_confounding`: PAG `X <-> Y`: one
  `LatentCause` proposal and one `Confounding` issue, no parent added.
- `an_unresolved_edge_proposes_nothing_and_is_reported`: a circle endpoint yields zero proposals and
  one `UnresolvedStructure` issue naming the edge.
- `an_unchanged_structure_proposes_nothing`: the live structure rediscovered.
- `the_proposal_identity_does_not_depend_on_variable_or_edge_order`.
- `a_lagged_structure_is_refused_by_name`.
- `later_validation_never_reuses_earlier_rows_of_any_role`: rows 0-9 proposal and rows 10-19
  validation in step 1; validation on rows 5-14 in step 2 is refused (rows 5-9 shared with the
  proposal, 10-14 with the validation), on rows 20-29 it is admitted, and sources with unknown
  overlap are refused.
- `an_accepted_proposal_adds_the_alternative_and_needs_reidentification`: acceptance records a
  `Proposal` membership, creates one live alternative and leaves an open identification.

### Verification: `structural.mechanism_revision_interventional_stacking`

In `crates/antecedent/tests/mechanism_revision_interventional_verification.rs`:

- `interventional_rows_separate_observationally_equivalent_structures_by_the_closed_form_weight`:
  `X -> Y` (`Y = a + b X + N(0, s^2)`) and `Y -> X` (`X ~ N(m, v)`, `Y | X`) on rows from `do(X = x)`;
  the log densities are `N(a + b x, s^2)` against the marginal `N(mu_Y, sigma_Y^2)`, and the
  weights are the two-row closed form of ADR 0047's test, in the same style. Observational rows
  alone give the equal-weight tie, which documents what the old path could not separate.
- `finite_interventional_rows_follow_the_truncated_factorization_weights`.
- `degenerate_unknown_and_missing_regimes_are_refused_by_name`.

### Verification: `discovery.scoped_static_search`

In `crates/antecedent/tests/scoped_static_search_verification.rs`, on a d-separation oracle over
five variables with a hand-derived CPDAG:

- `the_scoped_oracle_search_equals_the_full_search_restricted_to_the_scope`.
- `the_scoped_search_runs_the_hand_counted_number_of_depth_zero_tests`: with `a` of `p` variables
  affected the depth-zero tests are `C(p, 2) - C(p - a, 2)`, counted independently of the adapter
  and compared with its `ci_tests_attempted`.
- `a_false_fixed_statement_is_reported_not_honoured`.
- `a_fixed_absent_pair_without_a_separating_set_leaves_its_triples_unresolved`.
- `a_justification_from_the_same_rows_is_refused`.

### Measurement

All assays run the compiled entry on rows simulated inside the replicate; 400 replicates per grid
point; a refusal counts as a miss. Group ids are allocated from 2719.

- `proposals_of_a_planted_structure_change_are_the_hand_set` (proposals, exact fixture): the
  planted change (an added parent, a reversal, a latent cause, an unresolved edge) against the
  written proposal set.
- `interventional_stack_attains_the_planted_optimal_action` (interventional stacking, grid over
  `n`): the stack's `decide` verdict against the planted optimal action, with the true structure a
  candidate, on interventional validation rows; scored as a decision.
- `interventional_stacked_contrast_interval_covers_the_true_contrast`: the design of ADR 0047's
  stacked interval assay repeated with interventional validation rows, 0.95, `n` around 200,
  disjoint fit and validation samples, the generating structure a candidate.
- `scoped_search_recovers_the_planted_class_restricted_to_the_scope` (scoped search, grid over
  `n`): the structural Hamming distance of the scoped result to the planted class restricted to
  the scope is zero per replicate, with the full search scored on the same replicates.
- `scoped_search_runs_the_hand_counted_work` (exact fixture): the saving in tests.

### Fuzz and adversarial evidence (ADR 0033)

Existing targets are extended; no new target. The mechanism-revision target takes malformed
discovered structures (unknown variables, cycles, duplicate edges, unknown marks, a large class),
stale proposals and lineages with overlapping or unknown sources, and interventional rows (NaN, a
regime naming an unknown variable, intervening on every variable). The selective-discovery target
takes scope receipts (contradictory fixed statements, a separating set naming a non-adjacent
variable, an unknown ledger source). Contract: a typed refusal, never a panic, never an
allocation past the context's budget.

## Consequences

- A user turns a later discovery into inspectable, identified, never-accepted candidates with the
  circularity guard, using only the existing acceptance operations.
- Observationally equivalent structures can be separated by the rows an experiment produces,
  inside the stack the user already has.
- A search can be scoped to the affected part of a model and keep what is established about the
  rest, with the justification of every fixed statement recorded and checked against the ledger.
- Existing behaviour is unchanged: the observational stacking functions, the within-step
  membership checks and the unscoped selective routes are not modified, and a session that never
  proposes keeps its behaviour byte for byte. The evidence fingerprint of the crates edited moves,
  which is a bookkeeping carry and not a scientific change.
- The temporal row is a typed refusal until a composition can hold a variable at two horizons.
- Decision-directed prioritization of proposals is not part of this decision; `StatePrior::from_stack`
  with `rank_designs` already values studies over the stacked structures.
