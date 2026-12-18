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

- Enumerate reachable operations and their finite admitted input shapes from executable
  specifications. The coordinate product in `assurance/support/generated/matrix_recipes.toml`
  describes matrix recipes. It does not enumerate plans or establish their support.
- A source counts only if execution dispatches through it, so it cannot disagree with the
  compiler: the lowering registry, `program_families!` and `raw_products!`. A table, scan
  or review list that describes units beside execution is a hand list, whether in TOML or
  Rust.
- Resolve each lowered operation to its unit. The non-matrix bindings in
  `assurance/support/compiled_units.toml` and `crates/antecedent/src/support/units_generated.rs`
  must be reconciled against this derivation. A legacy binding cannot decide compatibility.
- Graphless designs are routes the compiler lowers. An executor does not choose its own
  support key.
- Support decisions never enter program identity (`ScientificProblem::write`).
- A capability that publishes a scientific result without a compiler path is a gap in the
  one compiled path. It is lowered, not listed. A record that publishes no result is a unit
  only if the compiler lowers it. Otherwise its checks belong to operation assurance (ADR
  0029).

A shared kernel implementing a declared operation, such as reconciliation, is verified
through that operation. An internal helper has no separate support key. A change to it
affects every unit whose evidence binds it. Running an end-to-end example alone cannot
verify each constituent method.

An input shape is a compatible shape of the declared law: among the declared laws an
operation's specification admits, the class whose declarations agree on every attribute that
changes what the operation computes. Those attributes are form, reading, basis, set or single,
and alignment. Coordinates (population, regime, horizon, units), evidence identities and
obligations are checked or carried by admission and never make a shape. Derive the finite
shapes from each operation specification. A producer with the same declaration has the same
shape and needs no additional pairing or verification entry.

Verification belongs to the method: the operation is verified independently once (ADR 0042),
at a verified shape. Every other admitted shape owes handling evidence, and handling evidence
is one of two things:

- an exact, checkable relation that ties the result at the shape to the result at the
  verified shape, shown by a cross-shape agreement test bound to the unit (ADR 0042). The
  exact-form result equals the limit of the draws-form result, compared at a finite draw
  count under the `MonteCarlo` tolerance class; a mixture conditions component by component;
- where no such relation exists, the operation computes something different at that shape.
  It is a different method, and it is verified as its own unit.

Handling evidence is verification evidence only. A measurement record is per operation at
each shape and never transfers across shapes by such a relation: a limit says nothing about
the error at a finite draw count, which is what measurement scores (ADR 0031).

A link identifies an operation at a shape. A chain is never a unit. One scientific method
can run several steps, including reconciliation or an interval method at its own coordinate.
A chain that ends in an interval does not thereby become such a method. Retain credit only
for what legacy checks actually exercised and established. Generated acceptance comparisons
check declaration bookkeeping and earn no unit record.

A legacy check of a chain is converted to a composition of declared laws. It keeps
verification credit only for an operation output it compares independently at that
operation's shape. Otherwise it stays as an executed diagnostic case: evidence that the
admitted shapes it exercises run, compared with the outcome the operation specifications
predict, which confers no support and earns no record.

## Unit identity is derived

Derive the method and applicable shape from the lowered operation and its specification.
Keep complete plan identity for replay separately. Neither an authored route list nor a
migration crosswalk defines reachability. Review affected records when computation or
shape changes and carry or re-earn under ADR 0031.

## Support is a recipe plus a current record

A unit is supported when it has a recipe and a current verification record from a
verification test that returned the unit or declared it with `evidence_unit!`. The unit
carries no hand-written citation fields and no status verdict. Claims describe a unit and
never decide support (ADR 0034). Per-route policy (missing-data policy, adaptive procedure
status, cross-world capability status) lives in Rust tables with no TOML mirror. Runtime
support data is generated from recipes, evidence standing and reason details, and embeds
no claim text. `host.support_cells()` reads the generated set, and refusal messages do not
name files.
