# ADR 0032: Units derived from the compiler

- Status: Accepted
- Date: 2026-12-01
- Amends: [0020](0020-support-matrix-and-prepared-workflow.md), [0028](0028-one-compiled-path.md), [0031](0031-unified-evidence-records.md)
- Amended by: [0034](0034-claims-composed-from-operation-statements.md) (claims are composed from operation statements; `claims.toml` is deleted)

## Context

ADR 0031 says no list of units is hand-maintained, yet the unit set still originates in
hand lists. `support_cells.toml` names 2,776 matrix units, and together with
`support_n_a.toml` and `support_refusal_reasons.toml` it classifies all 4,320 coordinates
by hand. `support_graphless.toml` lists 134 graphless units, `capability_records.toml`
lists 471 capability units each with a hand-written `status`, `compiled_units.toml`
duplicates `program_families!`, and several TOML files mirror Rust tables.
`supported_routes.toml` is the hand list compiled, not an enumeration of what the compiler
can do. Estimators and test citations are written by hand per unit, so support can drift
from what the compiler actually lowers.

## Decision

### A unit exists because the compiler has a recipe for it

- A data-free Rust function, `support::recipe(coordinate)`, returns either a route cell
  with its admissible estimators or a typed `RecipeRefusal`. The builder calls the same
  function at run time.
- An estimator is admissible only if its target covers the inference axis. An axis the
  route would silently ignore has no recipe.
- The n/a and closed rules become `RecipeRefusal` variants. Their human text lives in
  `contract/reason_details.toml`.

### Units are what the compiler can lower

- A unit is what assurance tracks: an entry of the unit index, which verification and
  measurement records attach to.
- The unit set is what the compiler can lower: the operations its lowering registry
  dispatches, and the routes its planner composes from them. A generator test enumerates
  both; the coordinate product is written to
  `assurance/support/generated/matrix_recipes.toml`.
- A source counts only if execution dispatches through it, so that it cannot disagree
  with the compiler: the lowering registry, `program_families!` and `raw_products!`.
  A table, scan or review list that describes units beside execution is a hand list,
  whether it lives in TOML or in Rust; the compiled-path owner rows are review decisions
  and are not a unit source.
- Graphless designs become routes the compiler lowers. An executor does not choose its
  own support key.
- No unit is listed by hand. A capability cannot run and publish a scientific result
  without being a unit, and so without owing verification.

### Unit identity is derived from the lowered program

- A unit's id is a canonical function of the lowered program: the operations it contains
  and the route that composes them. No author writes a unit id.
- A change to that structure flags the unit's records. They are carried from the old unit
  to the new one after review, or re-earned (ADR 0031).
- An unearned unit runs in a development build, which reports that a release build would
  refuse it, and is refused in a release build.

### What the compiler does not lower

- A capability that publishes a scientific result without a compiler path is a gap in the
  one compiled path (ADR 0028). It is lowered, not listed.
- A record that publishes no result is a unit only if the compiler lowers it. Otherwise
  its checks belong to operation and proof assurance (ADR 0029) and are kept there.

### Support is a recipe plus a current pass

- A unit is supported when it has a recipe and a current verification pass from a
  verification test that returned the unit or declared it with `evidence_unit!`.
- The per-unit citation fields `evidence_test`, `evidence_assertion`,
  `checked_execution`, `known_truth_fixture`, `estimators`, `interval` and `staged`, and
  the capability `status` verdict, are removed.

### One hand-authored file of claims

Superseded by ADR 0034: each operation states what it computes beside its code, and a
unit's claim is composed from the statements of the operations it runs.

- `assurance/support/claims.toml` holds `[[claim]]` entries: unit selectors, estimand,
  scope, limitations, an optional theorem, reference or guarantee, and the units it
  composes.
- Every reachable unit matches exactly one claim. A claim that matches no unit fails.
- Claims never decide support.

### Per-route policy lives in Rust

- Missing-data policy, adaptive procedure status and cross-world capability status live
  in Rust tables. Their TOML mirrors are deleted.
- `compiled_path.toml` dispositions remain: they are ADR 0028 bypass review decisions,
  not units.

### Runtime support data is generated

- Runtime support data is generated from recipes, evidence standing and reason details.
  No claim text is embedded.

## Consequences

- The candidate set may widen. A coordinate that compiles but has no claim or no pass is
  a candidate, not a supported unit.
- The first generation reports every difference from today's set. Every current unit is
  matched to a derived unit, lowered, or moved to operation assurance before a hand list
  is deleted; where an id changes, the old-to-new mapping is reported for carry.
- Capability and graphless units cited only by hand need trace links before their
  citation fields are removed.
- Fingerprints change across facade tests; this is bookkeeping.
- `host.support_cells()` keeps working, read from the generated set. Refusal messages stop
  naming TOML files.
