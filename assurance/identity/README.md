# Identity and standing site review

Use these commands from the repository root.

```sh
python3 assurance/identity/site_inventory.py check
python3 assurance/identity/site_inventory.py summary identity
python3 assurance/identity/site_inventory.py summary standing
python3 assurance/identity/site_inventory.py audit standing stats.result_law.UnitTrail.record
python3 scripts/test_site_inventory.py
```

The two TOML review files annotate production locations with the scientific
meaning of their collections and standing transitions. They cannot name tests
or assign status. A new review never creates a unit, route or evidence link.
Compiler dispatch and the evidence trace remain authoritative under ADRs 0031–0032.

Omit the site ID from `audit` for the whole review. Observed means a function
signature was entered in a successful exact run or an Assurance record names
the exact item. Inspect the kind. A proof about a model and a production hit
each leave different questions open. Counts overlap. Absence of either link is
reported as unobserved, even for an item with a detailed review.

## Source discovery

`site_coverage.py` reads Rust items under `crates/*/src` and `python/src` using comment- and
literal-free tokens. The two inventories have distinct discovery rules.

* Identity follows the scientific declaration equivalences in `Identity.lean`,
  the collection frames in `Framing.lean` and the labelled static graph wire
  checked with Kani. The scan looks for loops over a typed canonical writer
  in an encoder or identity implementation, sorting and duplicate policy,
  labelled graph construction and canonical-order checks on decoded identity
  wires. A scalar write, a digest call or a generic decoder is insufficient.
* Standing follows claim constructions, explicit changes to facets, functions
  selecting a status and typed restoration functions. Returning a reference
  to a demand or reading a label in a comparison is insufficient.

Standing is established through the checked derivation (`derived_exceeds_parents`:
a derived claim states no standing stronger than any parent and keeps every open
obligation), through a shared law (an order, a gate or the composition table), or
with logic of its own. Sites of the first two owe that they supply every parent and
state every facet, which the generated `drop_parent` and `default_facet` mutations
check; sites with logic of their own owe independent expectations at their entry.
`python3 scripts/standing_structure.py report [class|--all]` prints, from the code,
which way each site falls.

A match needs an inventory entry or a disposition in `site_candidates.toml`.
These are **potential scientific equivalence choices**, not a count of missing
sites. For example, a count-prefixed loop can implement a declaration's order
or simply serialize an order already determined by its caller. Inspect who
makes the choice before adding a site. Each open section gives the next review
step. Move a candidate into the inventory when registering it, or record the
exact file, item and reason for exclusion. A stale, duplicate or missing
disposition fails the check. Open candidates receive no assurance credit.

This discovery is intentionally partial. It skips test files and test-only
items. It does not expand macros, infer aliases, follow calls or discover
every alternative framing API. Existing registered items remain checked even
when they fall outside the scan. Extend the vocabulary and negative fixtures
when introducing a new representation of these rules.

The Rust syntax visitor in `standing_demand.rs` discovers facade constructors directly.
It checks constraints from the construction form, terminal functional and program
family. Adding another producer does not require a publication row. This structural
check cannot establish equality with executed or restored claims. Independent
semantic checks remain in the inventory.

## Collection primitives and class correspondence

Every collection a registered identity writer writes goes through a collection
primitive: an ordered one (`ordered_items`, `ordered_items_uncounted`,
`ordered_stream`, `words`, `u32s`, `reals`, `digests`, `texts`, or the data-level
`canonical_order::ordered` for a list normalized before another encoding), a set one
or a multiset one. The call site is then the instrumented, mutable unit. The check
(`site_coverage.correspondence_errors`) derives from the code which classes a site
reaches, through its own body and the production functions it calls, and requires:

* each declared collection class is reached by a primitive of that class, ordered
  included;
* a set or multiset primitive reached directly has a declared collection of that class;
* the site does not sort, deduplicate or build a local ordered or hashed collection to
  choose a class itself;
* no loop in the body writes elements through the writer. A loop over an array literal
  or a literal range is a fixed-arity record, a call without arguments is a getter, and
  a writer a loop creates and finishes inside each iteration is a per-element digest or
  key derivation, so none of these counts.

An ordered primitive without a count, `ordered_items_uncounted`, is used only when the
count is framed earlier in the stream, the length is fixed by a framed field or the
type, or the list ends the stream; the call site says which.

A writer that writes only fixed fields declares no collection and is not a site: the
inventory requires a registered site to declare at least one.

A collection realized by an additive or otherwise commutative accumulator, which no
writer primitive can express, names the function that realizes it and the reason it is
commutative:

```toml
combiner = { file = "crates/.../frame.rs", item = "impl:Lanes#0/fn:add#0", reason = "..." }
```

The field is allowed only on a set or multiset collection, and the item must exist.
The checker accepts the class only when every collection of that class names a
combiner and that function is called by the site or by another method of the site's
own type (the recording methods that accumulate what the site reads). A combiner that
is never called, or one reachable only from an unrelated type, is a problem like a
missing primitive. A combiner is a reviewed statement, not a proof of commutativity.

## Reviewing the evidence

The [FA-7 and FA-8 review](fixed_assertion_review.md) records the bounds,
negative controls and limitations of the fixed examples. Use the inventory
for current selectors and bindings.

Read the test and its adapters. Check that the input reaches the specified item,
that the expected result is independent, and that rejected inputs cannot make
the assertion vacuous. The audit reports a name in a test body only as a textual
clue. Shadowing, delegation or an unexecuted branch can invalidate that clue.

To discover links, run the instrumented tests with the Rust toolchain's LLVM
tools installed. For example, from the repository root run

```sh
python3 assurance/identity/site_execution.py /tmp/core.jsonl --discover --crate antecedent-core
```

Discovery takes its test inputs from Rust source or exact `--selector` arguments.
It resolves Cargo targets through the existing evidence tools. It requires the
named test signature to execute and reports production signatures from the
profile, independently of any review. Without `--discover`, the tool instead
replays links in the existing snapshot for diagnosis. Neither mode establishes
what a test asserted. Never use a partial shard to replace a full snapshot.

The shared collection comparator checks all admitted permutations of small
fixtures and of their single deletions and repetitions. Its independent keys
use fixture positions or labels shared by equal values. Ordered keys retain
positions, multiset keys sort them, and set keys also eliminate repetition.
An adapter that uses positions assumes distinct scientific elements.
Inspect constructor refusals separately. A rejected repetition alone says
nothing about how an encoder handles admitted duplicates.
A law call does not establish that it covers each collection in a multi-field
adapter. Fixed assertions and loops without an identified oracle are reported
separately. For an assurance record the audit distinguishes exact `rust_items`
and `model_items` bindings from references without the item. Inspect the
record's stated scope, assumptions and bounds before using its result.

Generate `site_bindings.toml` with `python3 assurance/identity/site_links.py`
and all successful discovery JSONL shards from the same source revision.
The generator projects exact entries onto discovered and reviewed locations,
resolves formal item bindings independently, and pins source, test, property
and shared comparator inputs. Review the diff for lost links and changes to
the oracle. The generator rejects a partial set that silently drops a previously
observed selector still present in source. The check, summary, audit and
limitation report validate the attribution code and every selector's execution
closure before using the snapshot. This freshness check does not issue formal receipts.

`site_execution_closure.json` is generated beside the bindings and never edited.
It records, per selector, the test source digest and every function the test
entered (production and support), the skeleton digest of each file involved
(everything except function bodies and signatures, plus `include!`d content),
and the global inputs (attribution code, Cargo.lock, toolchain, manifests,
build scripts, profile). `python3 assurance/identity/site_links.py --refresh`
reuses a selector's prior observation unless its test, an entered function, a
file skeleton or a global input changed. A missing or unreadable closure reruns
everything. Only test targets with a rerun selector are built, in the retained
`target/site-execution` directory. `--plan` (optionally with `--since REV`)
prints the reuse and rerun counts, the members to build and the first reasons
without profiling.

Use `python3 assurance/identity/site_links.py --preview --since REV` to inspect
new, changed, removed and ignored Rust tests without a build. Choose the
revision of the previous profile capture. The comparison includes working
changes and untracked Rust sources. Run with `--refresh --since REV` to batch
the new and changed tests with the required replays. Newly ignored tests such
as timing benchmarks require explicit discovery shards. Previously observed
selectors still require replay if what they executed changes. A removed test loses
its links. Review dropped links, missed locations and scientific scope changes
before updating the limitation checkpoint. Source discovery alone establishes
no execution or assertion coverage.

A passing inventory check is a consistency check. It conveys no
scientific verdict. No generated binding should be copied by hand.

## Unit evidence

The trail retains unit occurrences, including missing and out-of-design observations.
The Rust test checks each declared group against independent operation semantics at arities zero, one, two, three and usize::MAX across all four measurement states.
The Lean model proves retention for arbitrary lengths. Neither checks the planner's
choice of unit or the truth of a supplied record.

## Reusing identities after the collection review

Keep the original artifact and its recorded identity for historical replay.
For a new compilation, rebuild affected identities from the independently
retained declarations. Rehashing an old digest cannot recover omitted data.

| Input | Change affecting reuse |
|---|---|
| Temporal DAG or ADMG | Unique node keys retain their encoding. Repeated (variable, lag) keys are ambiguous for edge indexing and fail identity construction and canonical verification. Reconstruct from uniquely keyed source data. Do not merge nodes or rehash ambiguous wires. |
| Weighted transport with a kernel | The kernel marker changes to 2. Sort each variable with its own center and scale. The old digest alone cannot recover the association. |
| Selection diagram | `TransportIdentityWire.selection_nodes` records the sorted variable IDs, including isolated nodes. Rust literals need the new field. Old graph-bearing wires lack membership and fail canonical admission. Rebuild from the diagram. |
| Path-specific effect | The shared query now preserves chain order under a new marker. A static filter may therefore cause a conservative cache miss. An old sorted identity cannot certify a temporal chain. |
| PAG problem | Edge orientation and edge order are normalized before hashing. Recompute from the original marked graph when the old wire was noncanonical. |
| Composition coordinate | Recreate the v2 coordinate from the quantity and its conditioning set. It uses the full digest. Old 16-character IDs cannot be expanded. |
| External mechanism spec | Dependencies are ordered by name, version and digest together. A valid spec has unique names and keeps its identity. A spec that lists one name twice no longer depends on the listing order of the two entries; validation refuses it, so recompute from the declarations rather than reusing a digest taken from such a spec. |
| Attribution of a structure change | The comparison edges are written in ascending order. A list already ascending keeps its identity. An unsorted list changes it, so rebuild it from the declared comparison structure. |
| Temporal counterfactual fit | The fit digest counts each mechanism's coefficients and is a new version. Recompute it from the retained mechanisms; the old digest cannot be rebound. |
| Discovery result | Evidence entries, scored links and separating sets that share a link are ordered by their content. A result with distinct links keeps its identity. A result with two entries for one link may change it. |
| Graph-ensemble weight masses | Total, identified and unidentified mass, the subsample leftover, the envelope's per-graph weights and the mixture normalizer add their weights in ascending order. Published masses, envelope draws and the values derived from them can differ from an earlier run in their last bits when the weights were not already listed in ascending order. The earlier values were valid for one listing order only; recompute them rather than comparing bits. |
| Composed model specification with items sharing a key | Parents, latents, coefficients, table rows and mechanisms that share a sort key are ordered by their canonical encoding, and selection nodes and diagrams that share a key by their full order, instead of by their `Debug` text. A specification with distinct keys keeps its order and identity. One whose entries repeat a key, which the coherence check refuses, may order those entries differently; recompute it from its declaration rather than reusing an earlier canonical form. |
| Numeric frame | Recompute both sides of the comparison from rows under the same ledger implementation. The former numeric mixer admitted a concrete collision. The additive fingerprint remains a bounded comparison. |
| Ranking record with a repeated semantic id | Entries and structural entries are ordered by the whole written entry, not by the semantic id alone. A record built directly that lists one id twice had an identity that followed its listing order. Records from an evaluation, whose ids are unique, keep their identity. Rebuild a record that repeats an id from its evaluation report. |
| Design-ranking artifact with a repeated candidate id | The artifact digest orders candidates by semantic id and then by the candidate's encoding. A producer-built wire that listed one id twice hashed in listing order. Sealed artifacts, whose ids are unique, keep their digest. Reseal a wire that repeats an id. |
| Joint-experiment adjustments naming one component twice | The adjustment identity orders entries by their whole content, component first. `new` and compilation refuse two adjustments of one component, so only a directly built evidence could have had an order-dependent identity. Valid evidence keeps its identity. |
| Finite program set listing one candidate id twice | The candidate-set identity orders candidates by id, controls and the digest of their inputs. Validation refuses a repeated id, so only an unvalidated list could have had an order-dependent identity. Validated sets keep their identity. |
| Design-ranking container listing candidates that share a rank and an id | The container writes such candidates in the order of their encodings. Sealed artifacts, whose ids are unique, keep their bytes. |
| Study expected evidence assigning one variable two levels | The v2 digest orders levels by variable and then by the encoded value. `check_against` refuses two levels of one variable, so only an unvalidated law could have had an order-dependent digest. Validated laws keep their digest. |
| Composed transformation report | Obligation records that share an id and scope are ordered by every field, including how the assumption entered and the assumption itself; layer entries are ordered by layer and then by their effects. Two records that differed only in source, or two entries of one layer, used to keep caller order. Recompose a retained chain from its reports; the kept set is unchanged and only its order moves. |
| Off-policy log | Trajectories that share an id are ordered by their content instead of the order listed. Only a log that repeats an id, which the kernel refuses, changes bytes; recompile such a program from its declaration. |
| Planning candidates | Study candidates that share an id are ordered by their content instead of the order listed. Only a list repeating an id changes bytes; recompile such a program from its declaration. |
| Per-population search | Populations that share a label are ordered by their row-set identity instead of the order listed. Only a request repeating a label, which the driver refuses when it runs, changes bytes. |
| Imputation domains | Domains declared for one column name more than once are ordered by the domain instead of the order listed. Only a declaration repeating a name, which the imputer refuses when built, changes bytes. |
| Learned-trial input rows | The covariate columns are written under a count of columns, so the identity of an input changes even when it has no covariate column. Recompute it from the retained input; the old digest cannot be rebound. |
| Staleness baseline plan without a compiled program identity | The plan identity counts the schema's variable names before the roles. A baseline taken from a study with no compiled identity keeps its recorded plan identity but no longer matches a fresh plan; retake it from the study. |
| Selection shift declaration | The children and effect modifiers are written as sets. A declaration made through `new`, whose lists are already sorted and unique, keeps its identity. One built field by field with unsorted or repeated names now names the same question in any listing. |
| Joint Bayesian recalculation question | The declared stages are counted before their (label, digest) entries. Recompute the question from the request; an earlier digest cannot be rebound. |
| Sampled counterfactual transport count tables | Tables that share a key are ordered by their whole wire form instead of by key and content identity. The kernel refuses a repeated key, so only a request repeating one changes bytes. |
| Discretized composition declarations sharing a variable or a population pair | Mechanisms that share a variable and selection diagrams that share a population pair are ordered by the digest of their encoding instead of the listing. Only a declaration repeating a key changes bytes. |
| Composed model specification with a repeated variable or parent | Mechanisms of one variable, parents and latents of one variable, coefficients and probabilities of one name, table rows of one parent configuration, selection nodes of one name and diagrams of one population pair are ordered by their whole content instead of the listing. A specification with unique keys keeps its identity; one repeating a key may change it, so rebuild such an identity from the declaration. |
| Pooled mechanism set | The mechanisms after the parent are counted. A scalar pooling's identity changes, because the children followed the parent with no count; recompute it from the retained pooling request. |
| Policy value calibration coordinate | The adjustment column names, the information indices and the support probabilities are counted. The coordinate of a held-out or cross-fitted policy value interval changes, so its calibration basis key changes; recompute it from the retained request. |
| Mechanism selection program | The per-node constraints are a set ordered by variable and then by their families, so constraints that share a variable keep a fixed order. Only a selection that repeats a variable, which the fit refuses, changes bytes; recompile such a program from its declaration. |
| Sampled temporal path transport tables | Count tables are ordered by their key and then by every other field, so tables that share a key keep a fixed order. Only a request that repeats a key, which the sampled estimator refuses when the program runs, changes bytes; recompile such a program from its declaration. |
| External feedback fit rows | The clamps of a row are a set ordered by variable and then by the value bits. Only a row that clamps one variable twice, which the kernel refuses when the program runs, changes bytes; recompile such a program from its declaration. |
| Transport scenario set samples | An intervention world is a set ordered by variable and then by the value's content, so two assignments to one variable keep a fixed order. Only a world that repeats a variable, which the fit refuses when the program runs, changes bytes; recompile such a program from its declaration. |
| Predictive assessment design digest | The resolved folds, serial times and cluster labels are written with their count, so a design with a different number of cases cannot read as another. Every design digest changes, since every design resolves a fold for each case, and with it the identity of every predictive assessment. Recompute from the declared design and cases. |
| Linear provider composition with a parent named twice | Both coefficients are kept and ordered by their value, where the listing order used to decide. Only a node that names a parent twice changes. Recompute from the declared composition. |
| Local cyclic run clamping a variable twice | Both clamps are kept and ordered by their value, where the listing order used to decide; the solve still refuses the run. Only such a run changes. Recompute from the declared run. |
| Mechanism selection options constraining a variable twice | Both constraints are kept and ordered by their content, where the listing order used to decide; the selection still refuses them. Only such options change. Recompute from the declared options. |
| Sealed-artifact lists keyed by name, node, unit or role | Where two items shared a key, the caller's listing order reached the written order. Such items are now ordered by everything written about them (or the repeat is refused where the format already refuses it), so one set of tied items has one identity. Keys that are unique, which every admitted input has, keep their encoding. The affected lists are interface-contract ports, scene sources and claims, evidence memberships, observation-query aggregates, measured slots and retained mechanisms, compact-export terms, inputs, masks and conditions, sensitivity quantities and actions, and the mechanisms, factual units, parents and support points of the temporal and transported counterfactual requests. An identity recorded for a listing with a tied key cannot be recovered by rehashing: rebuild it from the retained declaration. |
| Bridge image request with assumptions that share an id | A contract's assumptions are ordered by their whole content, identity first, then kind, statement and evidence. Assumptions that shared an id used to keep the order they were listed in. A valid contract has unique ids and keeps its identity; recompile a request whose contract repeats an id from its declaration. |
| Joint-panel experiment update identity | The aligned triples of intercepts, slopes and weights and the origins are now counted, under a new domain version, so the end of the triples can no longer be read as the start of the origins. Every update identity changes. Recompute it from the retained declarations; the old digest cannot be rebound. |
| Conjugate block refresh identity | The label and source-digest pairs now carry a count after the prior digest. Identities taken before this change cannot be matched; recompute them from the retained blocks. |
| Joint-experiment scientific identity | The components, pairs, cluster sizes, subject ids, failures and periods each carry their own count, and an absent design contract id is marked as absent. Two evidence values whose lists could trade items across a boundary no longer share a digest. Recompute the identity from the retained evidence; an earlier digest of such evidence cannot be rederived. |
| Law-demand ignorability and positivity obligations | The regimes bound into each assumption obligation now carry a count ahead of their digests, so the obligation identity (and the law declaration derived from it) changes for every law. Re-declare the law with the same regimes to obtain the new identity; an earlier obligation digest cannot be rederived. |
| Composition-boundary input lineage | The coordinate and support-status pairs carry a count ahead of the pairs, so the lineage digest of every input changes. Rebuild the input from its source to obtain the new digest. |
| Mechanism composition plan built by hand | The plan identity orders mechanisms by output variable and then by every other field. A plan from the checked constructor keeps its identity; a hand-built plan listed out of order now hashes as its canonical form. |
| First repeated value in a plan listing | The refusal names the least repeated value instead of the first repeated in listing order. Only the refusal text changes. |
| Joint-panel source identity | The channel columns are now counted, under a new domain version, so the end of the channel list can no longer be read as the outcome, confounder or season column, or the start of the first unit record. Every source identity changes. Recompute it from the retained declarations; the old digest cannot be rebound. |

Set normalization also affects duplicated or noncanonical inputs in the
inventory. Membership alone does not determine every identity. For example,
the estimator's column order and the order of an intervention chain can carry
meaning. If repeating a declaration changes admission, a digest must preserve
that distinction or validation must reject the input before canonicalization.

Mixture weight normalization now sums weights in a deterministic ascending order before
division. Rebuild a new mixture from the retained weighted components when comparing its
content digest: an earlier permutation could have a different rounded normalizer. Preserve
original artifacts and identities for historical replay; distribution artifacts retain draws
and reconstruct a draw law, rather than a mixture. The change can alter the last bits of
normalized weights and numerical results. At the admission tolerance boundary, changing the
rounded total can also change acceptance. Mixture evaluation and random sampling still follow
component order, so the content equivalence does not promise bit-identical reductions or RNG
streams.
