# ADR 0032: Units derived from the compiler

- Status: Accepted
- Date: 2026-12-01
- Amends: [0020](0020-support-matrix-and-prepared-workflow.md), [0028](0028-one-compiled-path.md), [0031](0031-unified-evidence-records.md)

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

### Units are enumerated, never listed

- A generator test enumerates the coordinate product into
  `assurance/support/generated/matrix_recipes.toml`.
- Capability units are enumerated from `program_families!` (which generates
  `units_generated.rs`), `raw_products!` and the compiled-path owners.
- Graphless units are enumerated from a Rust `graphless_rows!` table that carries their
  keys and run-time thresholds.
- No unit is listed by hand.

### Support is a recipe plus a current pass

- A unit is supported when it has a recipe and a current verification pass from a
  verification test that returned the unit or declared it with `evidence_unit!`.
- The per-unit citation fields `evidence_test`, `evidence_assertion`,
  `checked_execution`, `known_truth_fixture`, `estimators`, `interval` and `staged`, and
  the capability `status` verdict, are removed.

### One hand-authored file of claims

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
- The first generation reports every difference from today's set.
- Capability and graphless units cited only by hand need trace links before their
  citation fields are removed.
- Fingerprints change across facade tests; this is bookkeeping.
- `host.support_cells()` keeps working, read from the generated set. Refusal messages stop
  naming TOML files.
