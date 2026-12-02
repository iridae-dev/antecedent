# ADR 0034: Claims composed from operation statements

- Status: Accepted
- Date: 2026-12-03
- Amends: [0032](0032-units-derived-from-the-compiler.md)

## Context

ADR 0032 derives the units from the compiler but keeps what each unit claims in one
hand-authored file, `assurance/support/claims.toml`. That file held 1,771 claims and
about 1.9 million characters of matrix prose alone. Most of it was a table spread across
prose. The same sentence about a route cell was repeated on every coordinate that runs
it. Each claim restated its scope and listed the axes it was not supported on. Each
graphless claim also carried its thresholds and two test names.

The prose drifted from the code. Claims called accepted, graph-posterior and cheap/full
natural direct effects refused, and the recipe runs all of them. The temporal conditional,
response and cross-world cells "refused cheap/full refuters", and those cells run. One
claim described a withheld interval for a frequentist GAM plug-in gradient, which
publishes a band. The study-planning record called its memory cap a limit, but the cap is
the caller's declaration. A copy of the graphless text was also embedded in
`antecedent-io-core`.

## Decision

### Each operation states what it computes, beside its code

- `support::statement!` (`crates/antecedent/src/support/statements.rs`) declares what one
  operation states. The operations are:
  - a route cell of `route_lowerings!` or a graph-posterior cell, in the module that
    lowers it;
  - an estimator a recipe admits (`EstimatorId`);
  - a construction;
  - a graphless route;
  - the capability unit a lowering row names;
  - a raw native product.
- A statement may name the support coordinates it holds on (`when`: query, graph class,
  structure, inference, validation). It may also name the typed refusals it raises
  (`refuses`: `reason_details` constants).
- The macro expands to a constant that names the operation, its qualifiers and the
  refusals. A statement about an operation or a detail that no longer exists does not
  compile. It holds no data at run time.
- An estimator without a statement states its `EstimatorId` variant doc.

### A unit's claim is composed, never written

- `scripts/operation_statements.py` reads the statements. `scripts/check_claims.py`
  composes each unit's claim from the statements of the operations its recipe runs:
  - a matrix unit: its route cell, then its admitted estimators;
  - a construction unit: its construction, then the cell it runs on;
  - a graphless unit: its route;
  - a capability unit: its own statement.
- The scope is generated from the recipe: the coordinate, the route, the estimators, and
  for a capability unit the routes that lower it.
- Refusal prose is generated from the typed refusals:
  - the recipe refusals of the coordinates one structure, inference or validation step
    away;
  - the details a statement names, with the text of `contract/reason_details.toml`.
- A graphless unit's thresholds are generated from its route's `GraphlessThresholds`,
  in the words of the field docs.
- A matrix claim's evidence kind is `frozen_external_oracle` when a statement it composes
  names a `reference`, and `internal_known_truth` otherwise.
- A unit whose recipe runs an operation that states nothing is a producer-closure gap
  (`claim`, `operation_unstated`). A statement that no unit runs, that names nothing, that
  repeats another on the same coordinates, or that cites an unregistered detail also
  fails the check.

### What stays hand-written

- Only these stay hand-written:
  - the operation statements;
  - `closed_question` on a statement;
  - the ADR 0028 dispositions in `compiled_path.toml`.
- `assurance/support/claims.toml` is deleted, and so is
  `crates/antecedent-io-core/src/support_graphless_data.rs`.
- The fields of `GraphlessSupportStatus::Supported` stay for semver. They are empty and
  deprecated: a route's limitations are its composed claim, and its tests are the ones
  that declare its unit.
- The graphless support page lists a route's declared tests as its evidence.

### Claims never decide support

- Support remains a recipe plus a current verification pass (ADR 0032).

## Consequences

- A sentence about an operation is written once, beside the code it describes. A change
  to the operation and to its statement land in the same diff.
- Scope and refusal prose cannot disagree with the recipe, because they are generated
  from it.
- Evidence citations, coverage figures and history no longer appear in claim prose. The
  records hold them.
- Every unit's claim digest changed once, when the claims were first composed.
