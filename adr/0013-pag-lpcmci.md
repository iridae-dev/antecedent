# ADR 0013: Graph classes, separation, equivalence and graph-class identification

## Typed graph classes

Latent confounding requires ADMGs and PAGs, and silently coercing a PAG into a DAG breaks
identification soundness. `Admg`, `Pag` and `TemporalPag` are distinct types with endpoint
validation. The planner rejects DAG-only identifiers on PAG inputs.

## m-separation

- On an ADMG, m-separation is decided by ancestral moralization.
- On a PAG the answer is about every member MAG. Definite-status paths (Zhang 2008,
  including unshielded circle-circle non-colliders) decide what they can, the enumerated
  completions decide the rest, and a class that cannot be settled is `Undetermined`,
  never separated.
- Completions are streamed under `max_completions`; nothing is retained without bound.

### Reachability over triples

`Pag::m_separation_status`, `Pag::is_m_separated` and `Pag::m_separation` first try to
settle a query from the marks alone. Two questions decide it: is there a definite-status
path between `x` and `y` that is active given `Z` (then the nodes are m-connected in every
member), and if not, is there a path that is possibly active given `Z` (m-connecting in
some member; if there is none, the nodes are separated in every member)?

- Both are reachability questions over triples. Each asks for a simple path whose interior
  triples `⟨A, V, B⟩` all pass a test that depends only on the marks at `V` on the two
  path edges, on whether `A` and `B` are adjacent, and on two node sets fixed per query:
  `Z` with its definite directed ancestors (which open definite colliders) and `Z` with
  its possible ancestors (which open possible colliders). The structure is that of
  Bayes-ball (Geiger, Verma and Pearl 1990; Shachter 1998).
- The search state is a node together with the neighbour it was entered from. Breadth-first
  search over these states finds the shortest walk whose triples all pass, in time linear
  in the number of edge pairs that share a node.
- Every simple path is a walk: when `y` is unreachable no qualifying path exists, and when
  the shortest qualifying walk repeats no node it is a shortest qualifying path and the
  witness. For the definite-status question the witness is checked to be a
  definite-status active path.
- A walk that repeats a node is not a path. For d- and m-separation a walk whose colliders
  are ancestors of `Z` shortens to an m-connecting path, but no such theorem holds for
  definite-status paths in an arbitrary marked graph: a shortcut can create a shielded
  triple that is not of definite status. Finding a simple path that avoids forbidden
  transitions is NP-complete (Szeider 2003). When the shortest walk repeats a node, an
  exact search runs: iterative deepening over simple prefixes, each pruned by the shortest
  qualifying walk that avoids it, returning the shortest qualifying path or proving there
  is none. `max_paths` and `max_len` bound only this search, and
  `SearchBudgetExhausted` arises only there.
- The connecting path `Pag::m_separation` returns is a shortest qualifying path. No caller
  depends on path order.
- Simple-path enumeration stays as a test oracle. It must reach the same decision as the
  reachability search (separated, connected or open) on exhaustive small graphs and
  random larger ones, and every witness must be a simple path no longer than the oracle's.

## Markov equivalence of MAGs

Two MAGs over the same nodes are Markov equivalent exactly when (Spirtes and Richardson
1996; Zhang 2008; Ali, Richardson and Spirtes 2009):

1. they have the same adjacencies;
2. they have the same unshielded colliders;
3. for every path that is discriminating for a node `V` in both graphs, `V` is a collider
   on it in one graph exactly when it is a collider in the other.

Every Markov-equivalence decision between MAGs uses this criterion, never a build of the
m-separation model, which is exponential in the node count.

- Condition 3 is decided per final triple. A discriminating path `⟨X, W₁, …, W_k, V, Y⟩`
  has `X` not adjacent to `Y`, every `W_i` a collider on the path and a parent of `Y`
  (so consecutive `W`s are joined by bidirected edges), `X *→ W₁` and `V *→ W_k`.
  Whether `V` is a collider depends only on the marks at `V` on `W_k — V` and on `V — Y`.
  A path discriminating in both graphs ends in `⟨W, V, Y⟩` exactly when `W` is a common
  parent of `Y` other than `V`, `V *→ W` in both graphs, and `W` is reached from some
  `W₁` with an `X *→ W₁` in both graphs (`X` not adjacent to `Y`) by edges bidirected in
  both graphs without leaving the common parents of `Y`. A walk inside that set shortens
  to a simple path with the same ends, so reachability suffices. The test is `O(n⁴)` on
  the two mark tables (`mags_markov_equivalent` in `antecedent-graph`).
- The criterion serves the completion sampler's class audit,
  `audit_finite_mag_equivalence*`, `sample_pag_members`, the class merge of the exact PAG
  posterior (which buckets MAGs by adjacencies and unshielded colliders and compares each
  with the first member of each class in its bucket) and the PAG sampler's class
  completion (which compares each candidate with the seed).
- Each comparison charges one search operation. The audit stores one reference graph, not
  a signature, and is never skipped for cost. `equivalence_audit_skipped` and
  `PagUniformError::AuditUnaffordable` stay in the public API.
- The m-separation model stays as a test oracle. The criterion and the model's signature
  must decide identically on exhaustive small MAG sets and on the exact PAG posterior's
  enumerated MAGs.

## Identification over PAGs

- Identification over PAGs uses `GeneralizedAdjustmentIdentifier` and
  `IdentificationEnvelope` with explicit unidentified mass.
- Single-treatment responses additionally run Shpitser–Pearl identification on each valid
  MAG completion, reading its invisible directed edges as latent-confounded. This is
  sound, not complete (IDP is not implemented). Every input, circle-free or not, must
  complete to a maximal ancestral graph.

## Curve levels share one identification

A response curve over an ADMG is the identified mean `E[Y | do(T = t)]` over a grid of
levels `t`.

- The identification recursion (Shpitser and Pearl 2006, Theorem 2 and Corollary 1)
  decides identifiability of `P(y | do(x))` from the graph and the two sets `y` and `x`
  alone. The value assigned to `x` enters only as the value baked into the factors that
  carry a `do` label, after every branch has been taken, and no branch compares a level.
  For a single hard-set variable, the result at one level is therefore the result at any
  other level with the variable's value replaced in the arena's intervention-assignment
  sets. Identification at the first level decides every level.
- `rebind_set_level` takes an identified single-level result and returns it at another
  level: the assignment sets of the variable are replaced one to one, the query is
  replaced, and every other field is carried unchanged. It refuses (the caller identifies
  afresh) when two assignment sets would merge, when the result carries per-estimand
  claims, or when the result is not identified. The facade helper additionally refuses
  a pair of queries that differs in anything but the level, and any identifier other than
  general identification.
- The recursion therefore runs once per curve, and the refutation of that run reuses its
  identification because it reads the graph and not the rows. Rebinding must equal a
  fresh identification at the level, on backdoor, confounded, napkin and confounded
  mediator graphs.

## References

- Ali, R. A., Richardson, T. S. and Spirtes, P. (2009). Markov equivalence for ancestral
  graphs. *The Annals of Statistics* 37(5B), 2808–2837.
- Geiger, D., Verma, T. and Pearl, J. (1990). Identifying independence in Bayesian
  networks. *Networks* 20(5), 507–534.
- Shachter, R. D. (1998). Bayes-Ball: The rational pastime. *UAI 1998*, 480–487.
- Shpitser, I. and Pearl, J. (2006). Identification of joint interventional distributions in
  recursive semi-Markovian causal models. *AAAI 2006*.
- Spirtes, P. and Richardson, T. (1996). A polynomial time algorithm for determining DAG
  equivalence in the presence of latent variables and selection bias. *AISTATS 1996*.
- Szeider, S. (2003). Finding paths in graphs avoiding forbidden transitions. *Discrete
  Applied Mathematics* 126(2–3), 261–273.
- Zhang, J. (2008). On the completeness of orientation rules for causal discovery in the
  presence of latent confounders and selection bias. *Artificial Intelligence* 172,
  1873–1896.
