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
publishes a band. The Bayesian temporal response claim denied derivative and
graph-posterior readings that its recipe admits. The study-planning record called its
memory cap a limit, but the cap is the caller's declaration. A copy of the graphless text
was also embedded in `antecedent-io-core`.

Moving each claim next to the route cell or unit it described would not remove the
table. It would spread it across the Rust sources. A route cell and a unit are
coordinates, not operations, and a per-coordinate sentence is still a per-row list.

## Decision

### Only operations state something

- `support::statement!` (`crates/antecedent/src/support/statements.rs`) declares what one
  operation states, beside the operation's code. The operations are:
  - an identification step (`IdentifierId`);
  - an estimator (`EstimatorId`);
  - a structure-source step (`SupportStructure`: an accepted review or a graph posterior);
  - a refuter suite (`RefuteSuite`);
  - a construction (`Construction`);
  - a graphless procedure (`GraphlessRoute`);
  - the operation of a compiled capability route (`PlanRoute`);
  - a raw native product (`RawNativeProduct`).
- A route cell, a support coordinate and a unit id are not operations and state nothing.
- A shared operation states once. A capability unit whose routes share one operation
  states on one of them, and its claim reads the statements of all its routes.
- Only an estimator statement is qualified (`when`), and only by inference values. That
  is where an estimator's interval or posterior under one inference, and its
  configuration (a propensity clip, the standard-error kind), are stated.
- A statement may name the typed refusals it raises (`refuses`: `reason_details`
  constants).
- The macro expands to a constant that names the operation, its qualifier and the
  refusals. A statement about an operation or a detail that no longer exists does not
  compile. It holds no data at run time.
- An estimator or identification step without a statement states its variant doc.

### A unit's claim is composed, never written

- `scripts/operation_statements.py` reads the statements. `scripts/check_claims.py`
  composes each unit's claim from the statements of the operations its recipe runs:
  - a matrix unit: the identification step its execution recorded
    (`assurance/support/supported_routes.toml`), its structure-source step, the
    estimators its recipe admits with the statements that hold under its inference, and
    its refuter suite;
  - a construction unit: its construction, then the cell it runs on;
  - a graphless unit: its procedure;
  - a capability unit: the statements of the routes that run under it, or of its raw
    product.
- Everything else is derived:
  - the estimand and scope from the recipe (the coordinate, the route, the identifier
    and estimators, and for a capability unit the routes that lower it);
  - the graph class from the coordinate;
  - the refusal prose from the typed refusals: the recipe refusals of the coordinates
    one structure, inference or validation step away, and the details a statement
    names, with the text of `contract/reason_details.toml`;
  - a graphless unit's thresholds from its route's `GraphlessThresholds`, in the words
    of the field docs;
  - the reference from the provenance records
    (`crates/antecedent-io-core/data/method_provenance.json`);
  - the guarantee from the unit id;
  - the evidence status and test citations from the records and `evidence_unit!`.
- A unit whose recipe runs an operation that states nothing is a producer-closure gap
  (`claim`, `operation_unstated`). A statement that no unit runs, that names nothing,
  that repeats another under the same qualifier, that carries a field other than
  `states`, `closed_question` or `refuses`, or that cites an unregistered detail also
  fails the check.

### What stays hand-written

- Only these stay hand-written:
  - what each operation `states`, including its identification theorem;
  - `closed_question` on a statement;
  - the ADR 0028 dispositions in `compiled_path.toml`.
- A statement never states evidence standing: what is measured, owed or not yet
  measured, or which test checks it. The records hold that.
- `assurance/support/claims.toml` is deleted.
- `crates/antecedent-io-core/src/support_graphless_data.rs` is generated from the
  composed graphless claims and the tests that verify each graphless unit
  (`scripts/generate_graphless_support.py --check`).
  `GraphlessSupportStatus::Supported` publishes them as `limitations` and
  `known_truth_test`. Its `retained_route_test` names the release-migration tests that
  carry the route across releases: the one that carries the previous release's route it
  extends, if any, and the one that carries every current graphless route into the next
  release.
- The provenance links that a capability claim used to name are declared once as
  `[[method_provenance]]` entries in `assurance/support/compiled_units.toml`.

### Claims never decide support

- Support remains a recipe plus a current verification pass (ADR 0032).

## Consequences

- A sentence about an operation is written once, beside the code it describes. A change
  to the operation and to its statement land in the same diff.
- Scope and refusal prose cannot disagree with the recipe, because they are generated
  from it.
- Evidence citations, coverage figures and history no longer appear in claim prose.
- A matrix cell's claim compares its own output with an external oracle nowhere; its
  evidence kind is `internal_known_truth`, and component-level oracles are joined by
  `scripts/external_evidence.py`.
- Every unit's claim digest changed when the claims were first composed, and again when
  they were recomposed from operations only.
