# Identity and standing site review

Use these commands from the repository root.

```sh
python3 assurance/identity/site_inventory.py check
python3 assurance/identity/site_inventory.py summary identity
python3 assurance/identity/site_inventory.py summary standing
python3 assurance/identity/site_inventory.py audit standing stats.result_law.StandingTrail.composed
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

The independent `ROUTES` table in `standing_demand.rs` has a stronger rule.
Every demand owner must resolve to a registered standing site with the publication
test. Its Rust syntax visitor compares actual constructions against the table,
including the enclosing type when two methods have the same name. The scan
checks a source declaration. Runtime publication and restoration need their
own evidence.

## Reviewing the evidence

Read the test and its adapters. Check that the input reaches the specified item,
that the expected result is independent, and that rejected inputs cannot make
the assertion vacuous. The audit reports a name in a test body only as a textual
clue. Shadowing, delegation or an unexecuted branch can invalidate that clue.

The shared Rust category laws operate on small fixtures. The core and IO helpers
try permutations, and the contract helper caps permutations at five elements.
The facade uses rotations and reversal. Ordered laws swap unequal elements.
Check the helper for which repeated, dropped or refused variants it exercises.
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

## Statement standing

`StatementStanding.lean` uses each composition group's declared effect. It proves
that every label above unmeasured has a matching source with a preserving suffix
or an independent final record. The production implementation searches backward.
A native test compares its full diagnostics to a forward fold on every trail of
length zero through three over 36 entry combinations and both final-record choices.
The operation table replay checks the group-to-effect mapping. The caller still
has to supply truthful records, effects and input counts.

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
