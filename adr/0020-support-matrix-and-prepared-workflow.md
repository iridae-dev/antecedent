# ADR 0020 — support matrix and prepared-workflow contract

- Status: Accepted
- Date: 2026-08-18

> Amended by [ADR 0028](0028-one-compiled-path.md): the support model is the single support-unit model defined there.

## Context

0.5 shipped continuous responses and a staged *spell* (`identify` →
`.estimate`). Inventories (`parity/*.toml`, `docs/capabilities.md`) list
what is implemented. They do not support a cell: query × graph class ×
structure source × inference × validation. `identify_only` is DAG/ADMG
(and bidirected ADMG is AverageEffect-only); graph-posterior analysis
refuses `identify_only`. Response often works only as an `analyze`
sidecar. Missing combinations fail as free-form `Unsupported { message }`
or, worse, return a number.

0.6 is composition and evidence, not new estimands. The claim surface has
to become machine-checkable the way 0.5.1 made parity `evidence_kind`
machine-checkable.

## Decision

### Support matrix

The public support is `assurance/support/generated/support_axes.toml` +
`assurance/support/support_n_a.toml` + `assurance/support/support_cells.toml`, gated by
`scripts/gate_support.py`. Docs are generated from those files.

A cell is exactly one of:

- **`supported`** — listed in `support_cells.toml`; `staged = true`;
  `evidence_kind` from the 0.5.1 vocabulary; a fixture or named harness
  that an executing test loads.
- **`n/a`** — a predicate in `support_n_a.toml` (typed impossibility).
- **`refused`** — the default. No `pending` status. Unspecified is a
  gate failure.

Dispatch consults this matrix. `supported` runs the staged path. `n/a`
and cells listed in `assurance/support/support_refusal_reasons.toml` raise a **stable error
id**. Remaining default-`refused` cells still run until supported or
closed. `analyze` / `Study::run` is sugar over identify → prepare →
estimate → optional refute. A combination that only works inside
`analyze` cannot be supported.

Graph posterior is a `structure` value, not a `GraphClass`. Completing
general sID is out of scope; the implemented subset plus `NotCertified`
is the transport contract.

### Prepared workflow

**Frozen at prepare:** schema (names, types, order); graph /
`AcceptedGraph` or a supported graph-posterior object; query identity;
identifier; observation / transport / interference assumptions; target
population bindings.

**Estimate click:** same-schema data; estimator numeric knobs, latency,
seeds, bootstrap; `ExecutionContext` budget / cancellation. Must not
re-identify or recompile the logical plan.

**Refute click:** same frozen identification and estimand; schema-gated
data and suite config. `PreparedStudy::refute` stays AverageEffect until
a response-validation cell is supported.

**Re-prepare required:** any frozen field changes, including schema
mismatch. Changing a frozen field on refresh is an error, not a silent
recompile.

The user-facing handle is `PreparedStudy` / `PreparedAnalysis`. "Ready
plan" is not a public name.

### Graph-posterior × response

Until a scoped mixture that retains unidentified mass as a first-class
axis can be gated, every response-family query × `structure =
graph_posterior` is `n/a` (`SupportRefusal::NotApplicable`, contrast-only).
ATE × graph posterior stays as today (per-graph identify inside
`execute()`, no `identify_only`). Priors do not upgrade identification.

## Consequences

Capabilities and comparison pages are inventories, not supports. 0.6.0
ships the contract, the gate, and generated docs with an empty supported
set; cells are promoted only once they sit on the staged handle.
`docs/support-matrix.md` is generated and must stay clean in CI.

## Amendment (2026-08-19): the allowlist, and enforcing default-refused

The original decision left a fifth, unnamed bucket: cells that were
`refused` (not supported, not n/a, not in `support_refusal_reasons.toml`) still ran
by default, on the theory that "closed" would catch up to them over time.
It never fully did — auditing that remainder found 167 such cells, and
running each one end-to-end (`Study::build().run()`) split them three ways:
cells that genuinely run today on real data but have no cell-shaped
known-truth fixture to support (e.g. PAG ATE, which re-identifies per
click); cells that die at compile (an identifier/estimator pair the
strategy table rejects) or, worse, that *silently ignore* the claimed axis
value and return a differently-labeled number (`ConditionalEffect` and
`TemporalMediationEffect` under `inference = Bayesian` both hardcode their
Frequentist estimator and never consult inference mode — confirmed
bit-identical output across both labels on the same fixture); and cells
that are structurally unreachable through any public constructor (a `Cpdag`
has no explicit/`IntoGraphInput` path, so `structure = explicit` combined
with `graph_class ∈ {Cpdag, TemporalCpdag, TemporalPag}` can never be built
at all, and several `AverageEffect`/`PulseEffect` collapse or
graph-posterior-stub cells are likewise never actually classified as their
nominal graph class).

A cell is now exactly one of:

- **`supported`** — unchanged from above.
- **`n/a`** — unchanged from above.
- **`closed`** — a predicate in `support_refusal_reasons.toml`; fails closed with
  `SupportRefusal::NotSupported`. Now also covers cells that die at compile and
  cells that silently ignore the axis they claim (dishonest, not merely
  absent — "fail-shut only what cannot return an honest number").
- **`allowed`** — a predicate in the new `parity/support_allowlist.toml`;
  running, unsupported, and named. Each row carries a `reason` (why it runs,
  and why it is not supported instead — no staged handle, re-identifies per
  click, or no cell-shaped known-truth fixture) and a `parent` (the
  supported or keep-running family it rides). An allowed rule must not match
  any supported, n/a, or closed cell; `scripts/gate_support.py`
  enforces that partition.

Any `refused` cell not matched by the allowlist now fails closed with a
single shared, static message
(`crates/antecedent/src/support.rs`, the constant now named `UNSUPPORTED`) — the
unnamed fifth bucket no longer exists. Nothing that ran before this
amendment stopped running: every cell a caller could actually reach and
that returned an honest number is on the allowlist; the closed additions
target cells that either never returned a number or returned a
mislabeled one.

## Amendment (2026-08-20): evidence status survives dispatch

`StudyBuilder::build` used to call `refuse_if_not_applicable` as a guard
and discard the returned `CellStatus`. Supported and allowlisted cells
both produced a successful `Study`, so a downstream caller seeing a
number could not tell which contract produced it.

Build now records `Study.support_status`. Execute copies it onto
`StudyResult` and the analysis-trace wire (`supported` vs
`allowed_unlicensed`, plus allowlist `reason`/`parent`). Python surfaces
the same facts as `evidence_status` (the name `support_status` already
means empirical dose-range support on response views). Allowlisted
executions also emit diagnostic `support.allowed_unlicensed`.

The distinction is part of the result, not only of dispatch.

## Amendment (2026-08-22): the allowlist is empty at 0.9

The 0.9 audit disposed of every `allowed_unlicensed` entry: supported
families were supported, typed impossibilities became n/a, and the rest now
refuse with a reason in the legacy-named `assurance/support/support_refusal_reasons.toml`.
`scripts/gate_support.py` therefore rejects any `[[allowed]]` rule,
so the 2026-08-19 partition clause above is enforced by emptiness rather
than by disjointness.

`CellStatus::Allowlisted` and the `allowed_unlicensed` wire value are
retained so older artifacts and clients still decode, but no 0.9 matrix cell
can produce that status. The Rust-side lookup (`allowed_reason`,
`allowed_parent`, `ALLOWED_RULES`) was removed in 2.4.0. Every
successful analysis reports `evidence_status == "supported"`.

## Amendment (2026-11-03): two support states, no allowlist

A cell is `supported`, `not_applicable` or `not_supported`. The allowlist
file, `CellStatus::Allowlisted`, the `allowed_unlicensed` wire value and the
`executes_unlicensed` rule flag are removed; older artifacts carrying them no
longer decode. A cell that is not supported refuses in a release build.

## Amendment (2026-09-06): prepared envelopes identify once

The original prepared-workflow rule now applies to every supported prepared
envelope. Antecedent 1.1 stores generalized-adjustment PAG envelopes,
bidirected-ADMG general-ID functionals, and static/DBN graph-posterior
per-atom identification at prepare time. DBN atoms also retain their finite
unfolding indexers. Estimate and same-schema refresh clicks reuse those
products and emit `exec.identify.cached`; unidentified posterior atoms keep
their original mass. Sharp RD remains the deliberate identify-per-click
exception. Progress sinks receive `identify.compute` exactly when
identification is computed, so reuse is verified by the suites rather than
asserted by a flag.

Graph and query identity remain frozen on the handle. Changing either creates
a new study and requires a new prepare, so the cache cannot cross structural
or estimand coordinates. Prepared-vs-fresh equality remains an execution
invariant, while known-truth fixtures independently support the graph-mixture
effect values.
