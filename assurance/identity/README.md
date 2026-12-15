# Identity and standing site review

Use these commands from the repository root.

```sh
python3 assurance/identity/site_inventory.py check
python3 assurance/identity/site_inventory.py summary identity
python3 assurance/identity/site_inventory.py summary standing
python3 assurance/identity/site_inventory.py audit standing stats.result_law.UnitTrail.record
python3 scripts/test_site_inventory.py
```

Omit the site ID from `audit` for the whole inventory. Each entry gives the
production item, property, scope of each reference, limitation and next check.
`checked` means references resolve. Summary counts overlap because a function
can have fixed assertions, generated comparisons and a theorem about a model.

## Source discovery

`site_coverage.py` reads Rust items under `crates/*/src` using comment- and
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

## Reviewing the evidence

The [FA-7 and FA-8 review](fixed_assertion_review.md) records the bounds,
negative controls and limitations of the fixed examples. Use the inventory
for current selectors and bindings.

Read the test and its adapters. Check that the input reaches the specified item,
that the expected result is independent, and that rejected inputs cannot make
the assertion vacuous. The audit reports a name in a test body only as a textual
clue. Shadowing, delegation or an unexecuted branch can invalidate that clue.

Run `python3 assurance/identity/site_execution.py /tmp/sites.jsonl` with
the Rust toolchain's LLVM tools installed. Use `--crate` or `--selector` to
limit a diagnostic run. The tool resolves Cargo targets from the same
manifests as evidence links, then profiles each exact libtest case in
isolation. It requires a hit in the named test function's signature and
reports whether the registered production function's signature executed.
A miss can indicate a bad selector or absent instrumentation. Constants
and non-workspace tests require separate inspection. The binding in each
row identifies the source review it accompanies. Rebuild on a stable tree
before relying on the observation. This diagnostic grants no evidence credit.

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

`site_bindings.toml` pins the site ID, file, item, property, production token
digest, selectors, scope and unit-test token digests, including shared category
law helpers. A change to an individual binding requires a second, visible edit.
Use `audit` on the changed site and inspect its callers, oracle and test result
before copying the new binding. The initial bindings preserve the baseline for
drift detection. They do not certify its relevance or capture every transitive
dependency. The assurance ledger separately records which checks were run.

## Unit evidence

The trail retains unit occurrences, including missing and out-of-design observations.
The Rust test uses every specification group and arities zero through two.
The Lean model proves retention for arbitrary lengths. Neither checks the planner's
choice of unit or the truth of a supplied record.

## Reusing identities after the collection review

Keep the original artifact and its recorded identity for historical replay.
For a new compilation, rebuild affected identities from the independently
retained declarations. Rehashing an old digest cannot recover omitted data.

| Input | Change affecting reuse |
|---|---|
| Weighted transport with a kernel | The kernel marker changes to 2. Sort each variable with its own center and scale. The old digest alone cannot recover the association. |
| Selection diagram | `TransportIdentityWire.selection_nodes` records the sorted variable IDs, including isolated nodes. Rust literals need the new field. Old graph-bearing wires lack membership and fail canonical admission. Rebuild from the diagram. |
| Path-specific effect | The shared query now preserves chain order under a new marker. A static filter may therefore cause a conservative cache miss. An old sorted identity cannot certify a temporal chain. |
| PAG problem | Edge orientation and edge order are normalized before hashing. Recompute from the original marked graph when the old wire was noncanonical. |
| Composition coordinate | Recreate the v2 coordinate from the quantity and its conditioning set. It uses the full digest. Old 16-character IDs cannot be expanded. |
| Numeric frame | Recompute both sides of the comparison from rows under the same ledger implementation. The former numeric mixer admitted a concrete collision. The additive fingerprint remains a bounded comparison. |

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
