# Architecture Decision Records

Accepted decisions. Changing one requires a superseding ADR and migration or
compatibility analysis where applicable. See [how Antecedent works](../docs/concepts/how-antecedent-works.md) and the [architecture overview](../docs/architecture/overview.md).

| ID | Title |
|----|-------|
| [0001](0001-linear-algebra-backend.md) | Linear algebra backend (`faer`) |
| [0002](0002-artifact-encoding.md) | Artifact encoding (CBOR + Arrow IPC) |
| [0003](0003-categoricals.md) | Categorical representation |
| [0004](0004-data-api.md) | Library-owned data views |
| [0005](0005-temporal-indexing.md) | Temporal indexing |
| [0006](0006-bayesian-glm.md) | Initial Bayesian GLM backend |
| [0007](0007-supported-versions.md) | Supported Rust and Python versions |
| [0008](0008-license-provenance.md) | License and provenance |
| [0009](0009-parity-baselines.md) | Parity baselines |
| [0010](0010-tolerance-policy.md) | Numeric tolerance policy |
| [0011](0011-performance-posture.md) | Performance posture |
| [0012](0012-gcm-model.md) | Native compiled SCM + overlay sampling |
| [0013](0013-pag-lpcmci.md) | PAG / LPCMCI typed graph classes |
| [0014](0014-context-effects.md) | Context / regime effects |
| [0015](0015-attribution.md) | Attribution |
| [0016](0016-design-state.md) | Design and incremental state |
| [0017](0017-release-prep.md) | Parity closure and 1.0 preparation (version/format clauses superseded by 0018) |
| [0018](0018-release-version-history.md) | Release version history and artifact format correction |
| [0019](0019-response-artifact-format.md) | Causal-response wire types and historical format 0.3 (superseded by 0021 format 0.4) |
| [0020](0020-support-matrix-and-prepared-workflow.md) | Support matrix and prepared-workflow contract |
| [0021](0021-temporal-response.md) | Temporal response (dose × horizon; format 0.4) |
| [0022](0022-causal-compiler-contract.md) | Causal compiler contract and domain-separated identity |
| [0023](0023-learner-substrate.md) | Learner substrate (faer + owned interface; Forust/SmartCore later) |
| [0024](0024-transport-architecture.md) | Transport architecture: theorem families, typed outcomes, catalogs |
| [0025](0025-provider-protocol.md) | Provider protocol and adjustment handoff |
| [0026](0026-internal-contract-versions.md) | Internal contract versions (identity, uncertainty, cyclic solutions, retention, threads, data backends, artifact migration) |
| [0027](0027-rust-verification-route.md) | Rust verification route (Aeneas and Charon first, Kani second; Verus and Creusot not adopted) |
| [0028](0028-one-compiled-path.md) | One compiled path (one support model; kernel API vs analysis surface; type-and-method bypass gate) |
| [0029](0029-operation-records.md) | Operation records (one generated-where-possible description per verified operation, keyed by its Rust path) |
| [0030](0030-caller-surface.md) | Caller surface for 3.1 (one lifecycle; learners, decisions and saved studies; where a compatibility wrapper lives) |
| [0031](0031-unified-evidence-records.md) | Unified evidence records (one entry per executable unit; links from execution; no evidence lost between 3.0 and 3.1) |
| [0032](0032-units-derived-from-the-compiler.md) | Units derived from the compiler (a recipe function decides which units exist; one hand-authored claims file) |
| [0033](0033-surface-robustness-records.md) | Surface robustness records (fuzz and adversarial evidence per derived surface element; unit changes flag the surfaces that reach them) |
| [0034](0034-claims-composed-from-operation-statements.md) | Claims composed from operation statements (each operation states what it computes beside its code; scope and refusal prose generated from the recipe) |
| [0035](0035-parent-only-window-functionals.md) | Parent-only conditionals for window functionals (a factor reads its window parents when the window graph m-separates the rest of its history; otherwise the identified history) |
| [0036](0036-exact-exposure-probabilities.md) | Exact exposure probabilities (each unit's neighbourhood law; Monte Carlo only for real-weighted subset sums out of reach) and an exact unbiasedness check of the published interference estimator |
| [0037](0037-exact-posterior-mean-of-neutral-functionals.md) | Exact posterior mean of neutral counterfactual functionals (the Dirichlet posterior mean of a multilinear functional is its plug-in on the empirical law; derived from the derivation) |
| [0038](0038-adaptive-policy-held-out-violation-bound.md) | Held-out violation bound of the adaptive policy search (Wilson upper bound stated and measured) |
| [0039](0039-markov-equivalence-of-mags-by-the-graphical-criterion.md) | Markov equivalence of MAGs by the graphical criterion (adjacencies, unshielded colliders and discriminating paths in polynomial time, in place of the exponential m-separation model) |
| [0040](0040-curve-levels-share-one-identification.md) | The levels of a response curve share one identification (the ID recursion does not read the level; the result at one level carried to another by value) |
| [0041](0041-pag-separation-by-reachability-over-triples.md) | PAG separation by reachability over triples (definite-status and possibly active paths found by breadth-first search over (predecessor, node) states, with an exact search only when the shortest walk repeats a node) |
| [0042](0042-hand-value-assertions-for-route-units.md) | Hand-value assertions for route units without a verification test (each runs the compiled route against arithmetic or a constructed truth; measurement assays are never verification tests) |
| [0043](0043-measurement-producers-for-route-units.md) | Measurement producers for route units that published without one (exact hand values, planted recovery and repeated-sampling producers; what each is scored against) |
| [0044](0044-conditionally-conjugate-block-in-the-cyclic-posterior-sampler.md) | A conditionally conjugate block in the cyclic posterior sampler (parameter-independent likelihood work once per fit; exact conditional normal draws for coordinates that enter the residual affinely and never the Jacobian) |
| [0045](0045-result-evidence-surface.md) | The result evidence surface (`citations()` and `measurement()`; measurement read from the records of the unit a result ran under; per-family calibration and `method_provenance` deprecated until 4.0) |
| [0046](0046-relaxed-nix-sandbox-with-a-chrooted-closure.md) | A relaxed Nix sandbox earns when no derivation of the evidence closure sets `__noChroot` (refused when one does; `sandbox-fallback = false`, the root-owned file and the reviewed paths unchanged) |
| [0047](0047-mechanism-revision-lifecycle.md) | Mechanism revision lifecycle (versioned mechanisms; revision classification and effects; identification reuse only while target and premises hold; evidence-role memberships with independent validation; predictive stacking and hierarchical-normal partial pooling gated by the ledger; claim revalidation; unresolved issues kept as data) |
| [0048](0048-multivariate-mechanism-pooling.md) | Multivariate partial pooling of mechanisms (one `pool` route over an ordered coordinate vector; fixed and estimated-diagonal between-context covariance kept distinct; the joint posterior reaches composition as a cross-covariance law and decisions and design ranking as an aligned joint belief; one payload variant of the revision artifact) |
| [0049](0049-revision-aware-causal-discovery.md) | Revision-aware causal discovery (a discovery proposes revisions and never becomes a version; strict lineage-wide evidence roles; interventional stacking by the interventional likelihood factorization; scoped search with justified fixed statements and a ledger-checked circularity guard) |
