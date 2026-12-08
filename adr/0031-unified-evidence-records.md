# ADR 0031: Evidence records, standing and earning

A supported unit rests on two kinds of evidence, both bound to the code they depend on and
both flagged under the same condition: a dependency changed, and someone must decide
whether to re-earn the record or carry it forward.

- **Verification** shows that the unit computes what it claims: an executed check against
  known truth, an analytic or enumerated value, or an external reference.
- **Measurement** measures how a published output performs on synthetic data. For
  interval outputs this includes empirical coverage.

Records, schemas, tools and suites use those two names.

## One record per executable unit

- A unit is anything the compiler can execute and publish: a support-matrix cell, a
  graphless row, a capability outside the matrix, a construction variant that has its own
  check (declared on `support::Construction`), and a program family's unit (ADR 0032). The
  set is derived from code, and no list of units is hand-maintained.
- The unit index (`assurance/unit_index.json`, generated) holds one entry per unit:
  - `claim`: the statement of what it publishes, composed from operation statements (ADR
    0034);
  - `verification`: the verification records that back it;
  - `measurement`: the synthetic performance records for its published outputs, including
    interval coverage when applicable;
  - `state`: current or flagged, over both halves.
- A record is stored once and referenced by every unit it backs.
- Support is derived from verification alone. Measurement is an annotation: no function
  that decides support reads it.

## Links come from execution

- Every result carries its unit id. A supported result without one is refused.
- A verification test or measurement probe run with the evidence trace records the unit
  ids it executed. Current verification standing uses the exact Nix record's publication
  receipt. The generated `assurance/evidence_links.json` preserves structural,
  measurement and historical observations.
- A test backs the units of the results it is handed. A test that loops over cells backs
  every cell it asserts on.
- A test that executes several units without being handed their results names the ones it
  asserts about with `evidence_unit!`. That declaration is the only hand-written link, and
  it sits next to the assertion.
- A unit that publishes no result has no result to carry its id: the exact current record
  of a check its claim cites, run below the facade, is the execution that backs it. A unit
  that publishes a result is backed only by a test handed that result or declaring it with
  `evidence_unit!`.
- Product workers carry the name of the thread that spawned them, so their work is traced
  to the calling test.
- Every unit that publishes a scientific output owes synthetic performance evidence. A
  point estimate or a decision is scored against known truth, and only interval publishers
  owe interval coverage. Refusing before producing a result creates no performance claim.
- A trace receipt binds its target, build inputs and the tests that completed. Attribution
  smoke runs use a fixed structural routing profile. Only the verification and measurement
  ledgers can establish current standing.
- The pinned Rust earning build admits structural candidates so that an exact numerical
  assertion can run before the unit earns its first record. Admission in that build gives
  no evidence credit, and public builds read earned standing from the snapshot.

## Closure

- Every reachable unit has an entry. Its public support requires a current verification
  record credited to that exact unit. The release gate reports missing or stale evidence.
- Every verification record is credited to a unit or to a tested operation. An
  operation-only record is current and its exact receipt selects the Rust item named by the
  operation record. Unit support still requires a current record that witnesses that unit.
- A coverage record whose test ran under trace, executed no supported unit and declared
  none is listed as unadmitted with the units its test refused.
- A unit that states it measured nothing while a measurement record references it fails.
- A matrix unit's measurement reason is derived from its interval declaration and linked
  coverage records, never declared on the claim.
- The gates check record currency and closure only. The checks a unit's claim must satisfy
  belong to verification and are applied when a record is earned.

## Missing measurement refuses, a measurement never does

A published output that owes a measurement (coverage for an interval, scoring against known
truth for a point estimate or a decision) is refused in a release build when its unit has
no current measurement record, whether missing or flagged. A development build runs it and
reports that a release build would refuse it, and why.

What a current record says never refuses. A use outside the measured range, or a result
measured below nominal, is reported on the result as an annotation. Support is still decided
by verification alone. Measurement standing is generated into the build with the rest of a
unit's standing, so the run-time check reads a constant and never looks a record up.

## What a record binds

A record binds the inputs its executed code depends on, as the current policy
(`compiler-items-v3`) reads them. Every new earn and every manifest written when a record is
carried is bound under it. A manifest of an earlier policy is read by the rules it was written
with until `evidence_rebind.py --write` ports it: the script rewrites only the entries these
rules change (scope rows of files that invoke a const-only macro, guards, `Cargo.toml`) from
the commit its Nix build used, and copies every other entry unchanged. Porting rewrites
manifests only: records, fingerprints and Nix builds are unchanged, and the old digest of an
entry it rewrites must be reproduced from the commit's bytes first. `--dry-run` reports the
records the tree flags before and after without writing.

- **Items.** The selected items of a file are bound by their normalized text. A module's
  scope row lists what decides how the names the record used resolve: matching items and
  imports, glob imports and item macros, with traits where a method is resolved.
- **Inert macros.** An item macro whose `macro_rules!` definitions under the guard
  directories are all const-only (every arm expands to `const _` items holding no item
  keyword and no macro call) defines no name and adds no impl. Its invocations are not part of
  the scope row, and its definition is bound by the macro guard, so a changed, added or
  shadowing definition still flags. The entry lists them in `inert`. A path through another
  crate is never inert.
- **Guard.** The resolution guard reads the Rust files the record's binary compiles. The
  top-level files of a crate's `tests/`, `benches/` and `examples/` are separate binaries and
  are read only for the record's own test target (`own_target`; `None` for library tests),
  plus any file a kept file names (`#[path]`, `include!`, `mod`). A guard keeps no row for an
  item the record binds whole. A guard without `own_target` reads every file and keeps every row.
- **Manifests.** A `Cargo.toml` is a `build_recipe` of form `cargo-manifest`: `raw` is its
  bytes and `digest` is its projection as the build of one executable reads it. The
  projection drops comments, `[lints]`, package metadata, workspace membership, the versions of
  path dependencies, other targets' declarations, and the development dependencies of a
  package whose tests are not built. The package version is kept only when a bound text reads
  `CARGO_PKG_*`. A manifest a bound text reads as data keeps its bytes. A feature of a
  workspace seam crate (`test-util`) is dropped from dependency specs when it only switches
  items on (no `not(...)`, `cfg!`, `cfg_attr` or build-script read of it anywhere in the crate,
  and no bound text names it).
- **Currency.** A record flagged under the current policy was flagged under the one it was
  ported from, except for an edit to the definition of an inert macro, which the guard now
  binds; the other rules only drop inputs that cannot change what the record ran.

## Carrying a record forward

A flagged record is cleared by the cheapest sufficient step:

1. **Output equivalence.** The flagged test or probe re-runs and its output digest equals the
   earned one. The record is rebound with no judgment.
2. **Judgment.** A justification records a written review of the inputs that changed.
3. **Re-earn.**

A carry is one span, for verification and measurement alike. A record holds its earn (commit,
fingerprint or manifest, `passed`, `output_digest`) and at most one `carry`: `from` is the earn
commit and fingerprint, `to` is the commit and fingerprint or manifest the record is claimed
current at, with `kind` (`output_equivalent` or `judgment`), `reason`, `author` and, for a
judgment, `input_scope` and `covers`. There is never a chain of carries:

- A new carry replaces the span's end. It never appends a link.
- A judgment covers the whole of earn to target. The tooling computes the inputs that changed
  over the record's own manifest, with the manifest checker, never only the change since the
  last carry, and records them as `covers` so the span can be reviewed.
- Output equivalence is proven against the earned digest, so a rerun that reproduces it moves
  the span's end and keeps the original earn as its start.
- A chain of earlier carries is converted by dropping its middle: the record keeps its earn and
  one span runs from the earn to the chain's last end, with the last link's kind and every
  link's reason kept, oldest first, in the span's reason. The conversion makes nothing owed.
- A measurement's output equivalence is its probe attestation, which replays the earned digest.
  A measurement judgment is one span in the judgment ledger, anchored to the measurement
  receipt and any bounded probe receipt, and replaced by the next judgment.
- Status reports carried records by span kind and lists those a judgment carries.

- A verification judgment binds the prior receipt, the assertion declaration and the
  receipt's current dependency projection. Rust item and resolution bindings use the same
  digests as receipt currency checks. An opaque input keeps its whole-file or tree
  binding. Derived admission and standing tables are assurance outputs and are excluded
  from both checks.
- The compiler route inventory supplies default estimators. For an exact verification
  receipt, only its observed matrix coordinates and the parent coordinates of observed
  constructions bind rows in that inventory. Receipts without publication observations keep
  the whole-file binding.
- A written structural trace review binds the original passing receipt digest, its source
  key and the exact current source key for the same target. It explains why the input
  changes leave the observed routes and unit ownership intact. The original observation and
  its recorded build inputs stay in the generated trace. Verification and measurement
  standing continue to use their own ledgers and currency checks.
- A widening of a claim is never a carry: it needs new evidence.

## Nix sandbox

Earning requires a Nix daemon with `sandbox = true` or `sandbox = relaxed`. Under `relaxed`,
Nix builds every derivation in the same sandbox as under `true`, except one that sets
`__noChroot`, which it builds outside the sandbox. So under `relaxed`, earning accepts the
host only when no derivation in the evidence build's closure sets `__noChroot`.

- The closure is that of the inputs recipe (`assurance/nix/evidence-inputs.nix`) and the
  platform's build and release recipes, instantiated without building, with every
  derivation they require (`nix-store --query --requisites`). A derivation sets
  `__noChroot` when its environment holds a non-empty `__noChroot`, or its structured
  attributes hold a true one.
- The check runs whenever the daemon reports `relaxed`, on every platform: at `prepare`,
  before every evidence build (`require_sandbox`) and in each build's audit
  (`validate_build`). A clean closure is remembered per platform, recipe set, inputs recipe
  and `Cargo.lock`, as local state that only skips the same evaluation.
- Always required: `sandbox-fallback = false`; a root-owned configuration file with no
  include line; a daemon that reports the mode the file sets; and no exposed host path but
  the platform's reviewed sandbox paths.
- With no `__noChroot` derivation in the closure, hermeticity is that of `sandbox = true`.
  Records do not state the sandbox mode. A build receipt attests no sandbox
  (`sandbox_verified` is false) and names its trusted daemon as an assumption.

## Consequences

- Forgetting to attach evidence is a gate failure, not a silent gap.
- Measurement cannot decide support, because the status function never reads it.
- Results state which unit produced them and that unit's measurement state.
