# ADR 0039: Markov equivalence of MAGs by the graphical criterion

- Status: Accepted
- Date: 2026-12-03
- Extends: [0013](0013-pag-lpcmci.md)

## Context

Several graph routes must decide whether two maximal ancestral graphs (MAGs) over the same
nodes are Markov equivalent, that is, whether they share one m-separation model:

- the PAG completion sampler certifies that every completion it yields belongs to one
  Markov class;
- the finite MAG audit certifies that the members a temporal route admits share one class;
- the uniform PAG member sampler rejects marks that admit several classes.

Each decided this by building the m-separation model itself: one query per node pair and
conditioning subset, `C(n, 2) · 2^(n-2)` queries per graph. That cost is exponential in the
node count. Past about twelve nodes it no longer fit the search budget. The completion
sampler then skipped the audit and withdrew every class-wide claim built on it. The uniform
sampler refused outright.

## Decision

- **Markov equivalence of MAGs is decided by the graphical criterion.** Spirtes and
  Richardson (1996) proved it; Zhang (2008, Proposition 2) restates it, and Ali, Richardson
  and Spirtes (2009) give the proof for MAGs. Two MAGs over the same nodes are Markov
  equivalent if and only if:
  1. they have the same adjacencies;
  2. they have the same unshielded colliders;
  3. for every path that is discriminating for a node `V` in both graphs, `V` is a collider
     on it in one graph exactly when it is a collider in the other.
- **Condition 3 is decided per final triple.** A discriminating path `⟨X, W₁, …, W_k, V, Y⟩`
  for `V` has these properties:
  - `X` is not adjacent to `Y`;
  - every `W_i` is a collider on the path and a parent of `Y`;
  - so consecutive `W`s are joined by bidirected edges, `X *→ W₁`, and `V *→ W_k`.

  Whether `V` is a collider depends only on the marks at `V` on `W_k — V` and on `V — Y`.
  A path discriminating in both graphs ends in `⟨W, V, Y⟩` exactly when:
  - `W` is a common parent of `Y` other than `V`;
  - `V *→ W` in both graphs;
  - `W` is reached from some `W₁` with an `X *→ W₁` in both graphs (and `X` not adjacent to
    `Y`), by edges bidirected in both graphs, without leaving the common parents of `Y`.

  A walk inside that set shortens to a simple path with the same ends, so reachability is
  enough. The test is `O(n⁴)` on the two mark tables (`mags_markov_equivalent` in
  `antecedent-graph`).
- **Every Markov-equivalence decision between MAGs uses it.** This covers:
  - the completion sampler's class audit;
  - `audit_finite_mag_equivalence*`;
  - `sample_pag_members`;
  - the class merge of the exact PAG posterior, which buckets its MAGs by adjacencies and
    unshielded colliders and compares each with the first member of each class in its
    bucket;
  - the PAG sampler's class completion, which compares each candidate with the seed. The
    sampler still keys visited classes by their m-separation signature, because that key
    orders the classes it reports.
  - Each comparison charges one search operation.
  - The audit stores one reference graph, not a signature.
  - It is never skipped for cost. `equivalence_audit_skipped` and
    `PagUniformError::AuditUnaffordable` stay in the public API, but these routes no longer
    produce them.
- **The m-separation model stays as a test oracle.** A test compares the criterion with the
  m-separation signature:
  - on every pair of MAGs over every skeleton on three and four nodes;
  - on every MAG over two five-node skeletons that carry discriminating paths with one and
    with two colliders;
  - on every pair of the exact PAG posterior's enumerated MAGs over two to four nodes, and
    on the classes its completion finds from every three-node seed.

  The two must decide identically.

## Consequences

- Every decision the signature audit completed is unchanged.
- Audits that the signature could not afford now complete. Graphs above about twelve nodes
  keep their class-wide claims instead of withdrawing them.
- The completion search charges one operation per class comparison instead of one per
  m-separation query. Its reported operation counts fall, and a budget that used to stop
  the walk part-way may now let it finish. The uniform sampler charges one operation per
  attempt and one per comparison, so the point at which a starved budget stops its draws
  moves.

## References

- P. Spirtes and T. Richardson (1996). A polynomial time algorithm for determining DAG
  equivalence in the presence of latent variables and selection bias. *Proceedings of the
  6th International Workshop on Artificial Intelligence and Statistics.*
- J. Zhang (2008). On the completeness of orientation rules for causal discovery in the
  presence of latent confounders and selection bias. *Artificial Intelligence* 172,
  1873–1896.
- R. A. Ali, T. S. Richardson and P. Spirtes (2009). Markov equivalence for ancestral
  graphs. *The Annals of Statistics* 37(5B), 2808–2837.
