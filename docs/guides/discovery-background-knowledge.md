# Give discovery background knowledge

A discovery search need not start from a blank graph. You may know that a link is required or forbidden, that dose precedes response, or that a variable can have only a limited number of parents. Declare that knowledge once as `BackgroundKnowledge` and pass it as `knowledge=`.

The ordinary discovery classes and [selective-discovery contracts](../selective-discovery.md) read the same declaration through one parser and give it one digest. The supported classes are:

- `PC`
- `FCI`
- `RFCI`
- `GES`
- `PCMCI`
- `PCMCIPlus`

Background knowledge is an assertion, not evidence. The search honours it. The search never
tests it. A result discovered under knowledge is conditional on that knowledge being true.

```python
from antecedent.discovery import PC, BackgroundKnowledge, Link

knowledge = BackgroundKnowledge(
    required=(Link("dose", "response"),),          # dose -> response (a direct cause)
    forbidden=(Link("response", "age"),),          # response does not cause age
    tiers=(("age", "sex"), ("dose",), ("response",)),  # later tiers cannot cause earlier ones
    max_parents=3,                                 # optional parent limit; None means no limit
)
result = PC(knowledge=knowledge).run(data)
result.background_knowledge        # hex digest; None when no knowledge was given
```

`data` is a table whose columns include every variable the statements name. A `Link` is
`source[t - source_lag] -> target[t - target_lag]` by variable name. Both lags are 0 in a
static search. A variable that appears in no tier is unconstrained by the tiers.

## Reading the result

The search returns the same kind of object it returns without knowledge. PC and GES return a
CPDAG. FCI and RFCI return a PAG. The PCMCI family returns a lagged graph. Your statements
are applied as the table below describes. Three things tell you what the knowledge did:

- `result.background_knowledge` is the digest of the statements. Two results with different
  digests were discovered under different assertions. They are different artifacts (see
  [Identity](#identity)).
- An `*.orientation_conflict` diagnostic means the data compelled a direction your statements
  exclude. The result records the edge as a conflict. It does not orient the edge either way.
- A `*.parent_limit_removed_adjacencies` diagnostic means `max_parents` removed an adjacency
  that no test found independent. The output then no longer follows from the
  conditional-independence decisions alone (see the parent-limit paragraph below).

## Refusals

A statement an algorithm cannot honour is **refused**. It is never ignored. The refusal is a
`CausalUnsupportedError`. Its `reason_code` is one of the following. Its message names the
statement by the variable names you wrote:

| `reason_code` | Raised when | What to change |
| --- | --- | --- |
| `invalid_argument` | statements contradict each other: a link both required and forbidden, a required link against the tiers, required links forming a directed cycle, more required parent adjacencies than `max_parents` | remove the conflicting statement |
| `unknown_variable` | a statement names a variable the search does not cover | name only searched variables |
| `option_not_applicable` | the statement has no meaning for the algorithm: a lagged link in a search over a table, a required link outside the lag window | drop the statement or use an algorithm that enforces it |

A selective-discovery contract raises the same three codes. The detail is
`selective_discovery.background_knowledge_*`. See
[Discovered structure and per-population discovery](../reference/refusal-codes.md#discovered-structure-and-per-population-discovery)
in the refusal reference. See
[Structured refusals and their remedies](../reference/refusal-codes.md#structured-refusals-and-their-remedies)
for how to branch on the fields.

## What each algorithm does with each statement

| Statement | PC | FCI and RFCI | GES | PCMCI | PCMCI+ |
| --- | --- | --- | --- | --- | --- |
| required `a -> b` | adjacency kept without a test (also past FDR); edge oriented `a -> b` before colliders; Meek rules propagate it | adjacency kept without a test; edge `a -> b` (tail at `a`, arrow at `b`: a direct cause among the observed variables is an ancestor); Zhang rules propagate it | edge seeded, never deleted or reversed; oriented `a -> b` on the final CPDAG, then Meek rules | `a[t-lag] -> b[t]` is kept through parent selection, exempt from the parent limit, and reported with its own MCI statistic and p-value even when the threshold would drop it | as PCMCI; a contemporaneous link is also oriented `a -> b` before the majority collider rule, and Meek rules propagate it |
| forbidden `a -> b` | with `b -> a` also forbidden, no edge; with only `a -> b` forbidden the pair may be adjacent and an adjacent pair is oriented `b -> a` | both directions forbidden: no edge; only `a -> b` forbidden: an arrowhead at `a`, the source of the forbidden link (no tail there), and nothing at `b` | the Insert or Reverse that makes `a` a parent of `b` is skipped; if the pair still ends up adjacent, it is oriented `b -> a` | the link is not a candidate and is not scored | as PCMCI; a contemporaneous pair with one direction forbidden stays an edge and is oriented in the allowed direction |
| tiers | `tier(a) > tier(b)` forbids `a -> b` at every lag, so any adjacent pair across tiers is oriented from the earlier to the later tier | the same prohibition read as an arrowhead only: an arrowhead at the later-tier end and no tail, because a latent common cause may still connect the pair | as PC | as forbidden links, at every lag | as forbidden links |
| `max_parents` | a search restriction (below): no variable keeps more than `max_parents` adjacencies that could be its parents | the same restriction | enforced: an Insert or Reverse whose scored parent set (directed parents, the undirected neighbours scored with them, and the new parent) exceeds the limit is skipped | bounds the parent set of each target kept by parent selection, strongest first, required links exempt; MCI still scores every allowed candidate, so the reported links may be more than the limit | as PCMCI |
| contradiction (`a -> b` required and forbidden, forbidden by a tier, required links forming a directed cycle, or more required parent adjacencies than `max_parents`) | refused | refused | refused | refused | refused |
| a name the search does not cover | refused | refused | refused | refused | refused |
| a lagged link in a search over a table | refused | refused | refused | n/a | n/a |
| a required link outside the lag window (or not at the target's own time) | n/a | n/a | n/a | refused | refused |

**The parent limit in PC, FCI and RFCI.** An equivalence class leaves the direction of most
edges open. The only bound that holds for every graph in the class is on the adjacencies that
could be parents. Those are the adjacencies not fixed as children by knowledge (`v -> m`
required, or the reverse forbidden). After the adjacency search, while a variable exceeds the
limit, its removable adjacency with the weakest dependence evidence is dropped. That evidence
is the largest retained p-value. Required adjacencies are never dropped. More required parent
adjacencies than the limit is a contradiction. *What this changes in the guarantees:* a dropped
adjacency was not found independent. The output no longer follows from the CI decisions alone.
Where the limit binds, the skeleton can lose true edges. The usual soundness of the
orientations does not extend to the triples around the dropped pairs. They carry no separating
set. The collider rule treats them as undecided. Every removal is reported in a
`*.parent_limit_removed_adjacencies` diagnostic. Where the limit never binds nothing changes.
The bound is a degree bound on possible parents. It can be stricter than a bound on the
parents of the true DAG. The guarantee it gives is that every DAG in the returned class
respects the limit.

Notes on reading the table.

* **Direction knowledge and the data can disagree.** Knowledge orients the edges the
  data leave undirected. When the data compel the opposite direction, PC, GES, and FCI do not
  choose silently. The opposite direction is a collider, or an orientation that would close a
  cycle with the knowledge. The result records the edge as a conflict. The diagnostic is one of these:

  - `pc.orientation_conflict`
  - `ges.orientation_conflict`
  - `fci.orientation_conflict`

* **PCMCI+ orients by knowledge as PC does.** Fixed contemporaneous directions are applied
  before the majority collider rule. A collider that disagrees is reported as an orientation
  conflict. It does not override them. A pair with only one direction forbidden is kept as an
  edge. The usual both-directions-must-survive rule would otherwise discard it.
* **LiNGAM and NOTEARS.** Both take `knowledge=` and return a DAG. Both enforce every statement exactly. A forbidden direction is excluded
  from the candidate edges. A later tier is excluded from the candidate edges. A required link
  is kept. `max_parents` caps each variable's parents. Required links are exempt in LiNGAM.
  They are re-added in NOTEARS. They run the same checks as GES. They record the digest in
  their algorithm configuration.
* **A forbidden link is a statement about the output graph.** In FCI, "no `a -> b`"
  removes only that tail. It does not claim that `a` has no causal path to `b` through
  latent variables. Only a required link, which states a direct cause, puts a tail in the
  PAG.

## Identity

The knowledge digest covers required and forbidden links as sets, tiers, vector groups and the parent limit. Reordering links leaves it unchanged; another change alters it. Read it on `DiscoveryResult.background_knowledge` or `AcceptedGraph.background_knowledge`. A selective contract takes it as `background_knowledge`, including the parent limit under its search limits.

Results record the digest in the algorithm configuration, and `AcceptedGraph.to_json` serializes it. A graph discovered under different knowledge is a different artifact. `AcceptedGraph.rediscover` and `accept()` run the configuration they are handed, knowledge included. A study prepared from such a discovery records it in the contract: `discovery_algorithm` reads `pc+knowledge:<digest>` rather than the bare algorithm ID. Refresh and replayed preparation retain it. Refusals name variables as you declared them, not by position.

## Splitting rows for discovery and analysis

Call `selective_discovery.discover_on_split`. It filters first and splits second. The order is
part of the method:

1. rows outside the analysis mask (`mask=`) are excluded;
2. of the rest, rows with a missing value in a searched variable are excluded;
3. the excluded rows are recorded in the receipt by original index and belong to neither
   part;
4. a seeded permutation of the *eligible* rows assigns `round(fraction * n_eligible)` of
   them to discovery. An explicit rule names original row indices. It is refused if it names
   an excluded row.

Weights (`weights=`) travel with their rows, unchanged and unnormalized. Discovery on a
weighted table needs the weighted partial-correlation test (`ci_test="weighted_parcorr"`).
That test reads the discovery part's weights. Weights under any other test are refused. That
test without weights is refused. The analysis part's weights, its original row ids, and the
Kish effective sample size `(sum w)^2 / sum w^2` are on the `SampleSplit` and in the receipt.
Read `analysis_weights`. Read `analysis_row_ids`. Read `analysis_effective_sample_size`. See [Selective discovery](../selective-discovery.md#splitting-rows-filter-then-split)
for the estimands, normalization, and what the receipt verifies.

## Example

[`examples/python/discovery_methods.py`](https://github.com/iridae-dev/antecedent/blob/v3.2.0/examples/python/discovery_methods.py)
runs GES on five variables whose equivalence class leaves the chain `u - y - z` undirected.
Tiers orient the chain. One forbidden link orients the pair it names. A required link that
contradicts a tier is refused with `invalid_argument`.

## Related

- [Rerun discovery without recomputing it](../selective-discovery.md)
- [Read graph uncertainty and unidentified mass](../graph_uncertainty.md)
- [Discovery, attribution and simulation as compiled routes](compiled-structure-routes.md)

## Prepare a search for repeated execution

Compile the data and the search declaration together. A run returns raw evidence. The review decision still belongs to the analyst.

```python
import antecedent as ant

search = ant.discovery.prepare(data, method=ant.discovery.PC(fdr=False))
first = search.run()
second = search.run(execution=ant.Execution(seed=73, threads=1))
```

Preparation retains the observation snapshot, diagnostics, variable order and background knowledge. Each call runs the search again. Prepare again if the scientific declaration or data changes. For an estimation study, pass the finished result to `ant.prepare(data, query=query, discovery=first)`. The default review gate refuses pending marks. Passing a live search configuration directly to estimation remains invalid.

The same preparation entry accepts GES, LiNGAM, NOTEARS, FCI, RFCI, PCMCI, PCMCI+, LPCMCI, J-PCMCI+ and RPCMCI. J-PCMCI+ accepts a panel or multiple environments. RPCMCI takes regime labels or its learning policy and returns a per-regime summary. This summary does not designate a single accepted graph.

For a single table, use the same entry point with a Bayesian method such as
`ant.discovery.StructureMcmc()`. Each run draws a fresh posterior under the
requested execution seed and applies the method's convergence checks. Exact DAG,
PAG, dynamic Bayesian network, equivalence-class and edge-marginal searches
retain their usual output types. Preparing a search never grants acceptance
of its posterior. For multiple imputations, supply the completed tables together.

```python
pooled = ant.discovery.prepare(
    method=ant.discovery.ExactDagPosterior(), imputations=completed_tables
)
posterior = pooled.run()
```

Preparation checks column order and panel boundaries and retains one plan per
completed table. Each run repeats every search and pools the results in input
order. Exact DAG, order MCMC, structure MCMC, CI-screened and DBN posteriors
support pooling. Exact DAG pooling retains the uncapped Gaussian BIC restriction.
The pooled result has no single search contract. Its existing provenance and
acceptance rules still apply.

Use the same interface to prepare a bootstrap stability analysis. For example,
`ant.discovery.prepare(data, method=ant.discovery.BootstrapStability(ant.discovery.PC(fdr=False), replicates=100))`
binds the base search and resampling declaration. Each run repeats the reference
search and resampling. For J-PCMCI+ pass multiple environments or a panel.
For regime PCMCI supply fixed labels with `regimes=`. Resampled frequencies
remain stability evidence and do not accept a graph for estimation.

Execution limits apply again on every run. A tighter work limit can refuse
a previously prepared conditioning size, sample schedule or replicate count.
The refusal leaves the plan available for another run.

## Prepare a temporal validation check

Use `Study::prepare_discovery_validation(check, ctx)` in Rust. The returned plan
runs with `plan.run(ctx)`. Python takes the same arguments as `validate_discovery`.

```python
from antecedent import discovery_validation

check = discovery_validation.prepare(
    data, "block_bootstrap", replicates=100, block_size=20
)
report = check.run(execution=ant.Execution(seed=73, threads=1))
```

The check binds the search, grid or resampling options and input data. Changing
those inputs requires a new plan. Each execution runs the check under its own
budget and seed. Reports retain the lowered program identity, route and check
name. A validation report remains a diagnostic and does not approve a graph.
