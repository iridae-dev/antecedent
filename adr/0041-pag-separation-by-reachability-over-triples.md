# ADR 0041: PAG separation by reachability over triples

- Status: Accepted
- Date: 2026-12-04
- Extends: [0013](0013-pag-lpcmci.md)

## Context

`Pag::m_separation_status`, `Pag::is_m_separated` and `Pag::m_separation` first try to settle
a query from the marks alone. Two questions decide it:

1. Is there a definite-status path between `x` and `y` that is active given `Z`? If so, the
   nodes are m-connected in every member of the class (Zhang 2008).
2. If not, is there a path that is possibly active given `Z`, meaning m-connecting in some
   member? If not, the nodes are separated in every member. If so, the class members are
   enumerated.

Both questions were answered by enumerating simple paths, bounded by `max_paths` and
`max_len`. That cost is exponential in the graph. When the bounds ran out before the
search found a connection, the query returned `SearchBudgetExhausted`. With the Python
defaults (32 paths of at most 6 nodes), queries on moderate graphs were refused.

## Decision

- **Both questions are reachability questions over triples.** Each asks for a simple path
  whose interior triples `⟨A, V, B⟩` all pass a test that depends only on:
  - the marks at `V` on the two path edges;
  - whether `A` and `B` are adjacent;
  - two node sets fixed per query:
    - `Z` with its definite directed ancestors, which open definite colliders;
    - `Z` with its possible ancestors, which open possible colliders.

  This is the structure Bayes-ball exploits for d-separation: Geiger, Verma and Pearl
  (1990), and Shachter (1998). The search state is a node together with the neighbour it
  was entered from. Breadth-first search over these states finds the shortest walk whose
  triples all pass. The time is linear in the number of edge pairs that share a node.
- **A walk decides what a walk can decide.** Every simple path is a walk:
  - When `y` is unreachable, no qualifying path exists.
  - When the shortest qualifying walk repeats no node, it is a shortest qualifying path.
    It becomes the witness. For question 1 it is checked to be a definite-status active
    path.
- **A walk that repeats a node is not a path.** For d-separation and m-separation, a walk
  whose colliders are ancestors of `Z` shortens to an m-connecting path. No such theorem
  holds for definite-status paths in an arbitrary marked graph. A shortcut can create a
  shielded triple that is not of definite status.

  For example, take `3 → 4 o-o 2 o-o 0` with `0 ↔ 4`. The walk
  `3 → 4 o-o 2 ← 1 → 5 → 2 o-o 0` passes every triple test, but every simple path from 3
  to 0 crosses the shielded triple `⟨4, 2, 0⟩`. In general, a simple path that avoids
  forbidden transitions is NP-complete to find (Szeider 2003). So when the shortest walk
  repeats a node, an exact search runs:
  - iterative deepening over simple prefixes, from the walk's length up to the node count;
  - each prefix is pruned by the shortest qualifying walk that avoids it;
  - the search returns the shortest qualifying path or proves there is none.

  `max_paths` and `max_len` bound only this search. `SearchBudgetExhausted` stays in the
  public API and arises only there.
- **The simple-path enumeration stays as a test oracle.** Tests compare the two on:
  - every marked graph over three nodes, including tail–tail and conflict marks;
  - every graph over four nodes with the eight mark pairs other than tail–tail;
  - random five- and six-node graphs.

  They must reach the same decision: separated, connected or open. Every witness must be a
  simple path that passes the oracle's own path checks and is no longer than the oracle's.

## Consequences

- Decisions are unchanged, wherever the old enumeration completed.
- Queries that exhausted the old budget now return an answer, unless their shortest
  qualifying walk repeats a node and the exact search also runs out. Small budgets no longer
  cut short a search for a long path.
- The connecting path returned by `Pag::m_separation` is now a shortest qualifying path.
  Before, it was the first path in adjacency order. No caller in Rust or Python reads the
  path's order.

## References

- Geiger, D., Verma, T., and Pearl, J. (1990). Identifying independence in Bayesian
  networks. *Networks*, 20(5), 507–534.
- Shachter, R. D. (1998). Bayes-Ball: The rational pastime (for determining irrelevance and
  requisite information in belief networks and influence diagrams). *UAI 1998*, 480–487.
- Szeider, S. (2003). Finding paths in graphs avoiding forbidden transitions. *Discrete
  Applied Mathematics*, 126(2–3), 261–273.
- Zhang, J. (2008). Causal reasoning with ancestral graphs. *Journal of Machine Learning
  Research*, 9, 1437–1474.
