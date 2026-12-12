# ADR 0032: Support model and units

A unit is what assurance tracks, and a unit exists because the compiler can lower it. No
list of units, and no per-unit verdict, is maintained by hand.

## One compiled path

Every user-facing capability that produces a scientific result (an estimate, interval,
posterior, decision, ranking, forecast, test, discovered structure, transported effect or
attribution) runs through the causal compiler (ADR 0022). It has typed refusals, a contract
and claim, and evidence binding. A capability that computes a result outside the compiler
is not a supported analysis route. A result from such a path would have no refusal
taxonomy, no claim, and no link to the support model or to the measurement that licenses
its interval.

- Transport compiles through `Study` as well (ADR 0024).
- A capability cannot run and publish a scientific result without being a unit, and so
  without owing verification.

## Kernel API and analysis surface

The kernel crates (`antecedent-estimate`, `antecedent-identify`, `antecedent-validate`,
`antecedent-discovery`, `antecedent-model`, `antecedent-stats`, `antecedent-graph` and the
other non-facade crates) are kernel API: building blocks the compiler calls. They are not
deprecated and are not a supported analysis surface. Kernel crates stay free to change
signatures, and callers outside the facade take that risk.

The facade (crate `antecedent`) and the Python package are the analysis surface. A facade
or Python path that reaches a scientific computation without the compiler is a deprecated
wrapper toward its compiled replacement (ADR 0022). The facade re-exports a kernel run
entry only as such a wrapper. A hidden (`#[doc(hidden)]`) engine is a deprecated shim, and
an engine that only the measurement harness needs is compiled behind the
`measurement-internal` feature.

A compiled replacement calls the same kernel function as the path it replaces, so
migration changes no number. A twin-equality test asserts a bit-identical point estimate,
standard error and interval on recorded fixtures, and the measurement attaches to the
replacement through the same key or an alias. Where the direct path differs from the
compiled one (for example the seed derivation of bootstrap draws), the deprecation note
states the difference.

## Bypass gate

The gate classifies by type and method, never by name, so a renamed or re-exported path
cannot slip through. Each of these is classified in `assurance/support/compiled_path.toml`:

- every public facade item whose return type is a scientific result type;
- every re-export of a kernel item;
- every method of a re-exported kernel type.

The classes are `compiled`, `deprecated` (with its replacement), `internal`, `consume` (an
artifact consumer that reads a result and computes none), `not_scientific` (with a reason)
and `pending`. Release closure allows no `pending` row. `gate_compiled_path.py
--audit-rust` classifies each public Rust signature by its body, using the witness recorded
in the file; a signature whose classification is owed, a compiler route no owner serves, or
an unresolved execution fails the gate. Adding a facade item, a re-export or a method of a
re-exported type fails the gate until it is classified. The dispositions are review
decisions, not units.

## A unit exists because the compiler has a recipe

- A data-free Rust function, `support::recipe(coordinate)` (`crates/antecedent/src/support/recipe.rs`),
  returns either a route cell with its admissible estimators or a typed `RecipeRefusal`.
  The builder calls the same function at run time.
- A coordinate is query × graph class × structure source × inference × validation. Graph
  posterior is a `structure` value, not a `GraphClass`.
- An estimator is admissible only if its target covers the inference axis. An axis the
  route would silently ignore has no recipe, and a capability never ignores a claimed axis
  and returns a differently labelled number.
- Refusals are `RecipeRefusal` variants, with human text in `contract/reason_details.toml`.

## Support statuses

A cell has exactly one status:

- `supported`: it has a recipe and this build admits its verification standing.
- `not_applicable`: the recipe refuses it as a typed impossibility.
- `not_supported`: any other cell. It refuses in a release build, with a single shared
  message and a typed reason.

There is no unnamed bucket and no allowlist of cells that run without support. A
development build runs an unearned unit and reports that a release build would refuse it.

The status is part of the result, not only of dispatch. `StudyBuilder::build` records it,
execution copies it onto the study result and the analysis-trace wire, and Python reports
it as `evidence_status` (the name `support_status` already means empirical dose-range
support on response views). A result that does not refuse ran under a supported unit.
Support is the support model's, never an annotation a result earns (ADR 0045).

## Units are what the compiler can lower

- The unit set is what the compiler can lower: the operations its lowering registry
  dispatches, and the routes its planner composes from them. A generator test enumerates
  both, and the coordinate product is written to
  `assurance/support/generated/matrix_recipes.toml`.
- A source counts only if execution dispatches through it, so it cannot disagree with the
  compiler: the lowering registry, `program_families!` and `raw_products!`. A table, scan
  or review list that describes units beside execution is a hand list, whether in TOML or
  Rust.
- Compiled routes that are not matrix cells are bound to their unit in
  `assurance/support/compiled_units.toml`, which generates
  `crates/antecedent/src/support/units_generated.rs`. No hand-written constant binds a
  route to a unit. Every compiled operation resolves to exactly one unit at lowering, and a
  route without a unit cannot lower.
- Graphless designs are routes the compiler lowers. An executor does not choose its own
  support key.
- Support decisions never enter program identity (`ScientificProblem::write`).
- A capability that publishes a scientific result without a compiler path is a gap in the
  one compiled path. It is lowered, not listed. A record that publishes no result is a unit
  only if the compiler lowers it. Otherwise its checks belong to operation assurance (ADR
  0029).

A unit is a compiled route a user can reach. A kernel that routes share, such as an
operator, a filter, a conditioning step or a reconciliation, is not a unit of its own. Its
correctness is evidenced by the verification of each route that calls it. A kernel reached
by no registered route has no standing and none is claimed for it, and a change to a kernel
owes the records of every route that binds it.

An operation of a plan (ADR 0049) is a route. Its units are the operation at each input
shape its specification admits: the form, and whichever of reading, basis, single-or-set and
alignment change what the operation computes. A link is that operation at one such shape.
Admission reads only what an input declares, so an operation behaves the same for every
producer that declares the same thing. That set of shapes is finite and is derived from the
specification. Chains of operations are not units and are not enumerated, because the set of
chains is unbounded. A direct record of a chain never makes the chain a unit. A method the
literature defines as one method is one unit however many steps it runs. Reconciliation is
one operation and one unit whether it is declared inside a nowcast plan or applied
afterwards. A composed interval is a unit at its own composed coordinate. A unit from an
earlier release that named a chain is restated as the operations at the input shapes its
tests exercised, and verification carries to each of those. The declaration bookkeeping of a
composition, how coordinates, reading and obligations change across a link, is deterministic
and is checked for every pair of operations by the acceptance matrix, which is an
engineering check and earns no record.

## Unit identity is derived

A unit's id is a canonical function of the lowered program: the operations it contains and
the route that composes them. No author writes a unit id. A change to that structure flags
the unit's records, which are carried from the old unit to the new one after review or
re-earned (ADR 0031).

## Support is a recipe plus a current record

A unit is supported when it has a recipe and a current verification record from a
verification test that returned the unit or declared it with `evidence_unit!`. The unit
carries no hand-written citation fields and no status verdict. Claims describe a unit and
never decide support (ADR 0034). Per-route policy (missing-data policy, adaptive procedure
status, cross-world capability status) lives in Rust tables with no TOML mirror. Runtime
support data is generated from recipes, evidence standing and reason details, and embeds
no claim text. `host.support_cells()` reads the generated set, and refusal messages do not
name files.
