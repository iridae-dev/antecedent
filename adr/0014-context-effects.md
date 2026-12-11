# ADR 0014: Causal discovery

## Latent-confounder discovery

LPCMCI is its own type and returns a `TemporalPag` (ADR 0013). Discriminating paths and
rule scheduling are separate modules.

## Regime and multi-environment discovery

- `JpcmciPlus` and `Rpcmci` are separate types, never PCMCI+ flags.
- Multi-environment sample plans share column geometry and lag maps. Sibling series are
  never cloned.
- Unsupervised regime discovery is not a standalone output of the library. The caller
  supplies a `RegimeAssignment`, which RPCMCI may refine by alternating optimisation.
  Attribution across regimes belongs to ADR 0012.
- The one exception is inside a predictive law. A forecast may carry a posterior over regime
  membership and change location. The forecast is the posterior-weighted mixture over the
  regimes, and the regime uncertainty it carried is reported with it. The regimes are a
  proposal: they gain no standing from being forecast through and are not published as a
  discovered structure.

## Structural proposals from a learned model

A learned model may supply an initial graph or a proposal distribution over structure moves.

- A proposal is checked against the declared constraints and scored by the existing search.
  The search never trusts the model's score.
- A sampler that uses a non-symmetric proposal carries the proposal-probability correction in
  its acceptance ratio. An initialization-only proposal needs none, since it fixes a starting
  state and not a transition.
- A proposal changes which graphs are searched and cannot raise the standing of the graph it
  proposes, because the model's preference is not evidence about the data. A graph the search
  returns has the standing its own scores and tests earn.
- The receipt names the proposing model.
- Prior evidence and a discovered structure remain separate claims. A model's proposal is
  neither: it is search guidance.

## Scoped search

A *scope* states that part of the structure is already established: a set of searched variables
and, for every pair with no endpoint in the affected set, either an adjacency (`fixed_present`)
or a separation (`fixed_absent`, carrying the separating set the earlier search found), each
justified by a ledger source or a declared assumption. `ScopeReceipt` (in
`antecedent_discovery::selective`) holds the affected and candidate variables, the fixed
statements with their justifications and a canonical identity; a scoped contract wraps a
`StaticDiscoveryContract` and its receipt, and no field is added to the public contract. The
receipt lowers to the contract's own constraints: a fixed adjacency is a required link (kept,
never tested), a fixed separation a both-direction forbidden pair (never tested), and every pair
with an endpoint in the affected set is searched normally. The separating sets of fixed
separations are given to orientation; without one, each unshielded triple through the pair is
left unresolved, never a collider and never a non-collider.

The claim: if the fixed statements are true and the conditional-independence tests are correct,
the scoped search returns the restriction to the scope of what the full search returns, verified
exactly with a d-separation oracle. Not claimed: that the fixed statements are true (a false one
is reported as an orientation conflict or differing structure, never silently honoured), that the
scope contains the cause of a degraded mechanism, or recovery on finite data. Static PC and FCI
only; temporal algorithms refuse a scope. A scoped run saves the tests it skips and nothing else:
retained statistics are exact-coordinate, and a scoped run neither resumes from nor exports a
portable state. The saving is observed work (`ci_tests_attempted`).

The circularity guard: a justification that is a ledger source is admitted only when the ledger
shows its observations independent of the search's data sources, declared by the caller
(`discovery_data_source`, `discovery_rows_source`). A discovered graph is a source derived from
its rows (`discovered_graph_source`), so the ledger computes that it overlaps them. A shared
observation refuses with `discovery.knowledge_from_same_data`; an undecidable overlap with
`discovery.knowledge_overlap_undecidable`. A declared assumption is an assertion and is reported
as one.

`mechanism_revision.discovery_request` derives a scoped contract from a mechanism-revision
session: the affected variables are those the caller names, the candidates are their live parents
plus a declared set, and every other pair is fixed from the lineage's parent structure with the
justification the caller names. Detection names affected mechanisms, not the cause of a
degradation. Refusals: `scope_unknown_variable`, `scope_empty`, `scope_fixed_contradiction`,
`scope_algorithm_unsupported`, `scope_separation_invalid`.
