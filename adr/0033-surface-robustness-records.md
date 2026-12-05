# ADR 0033: Surface robustness records

- Status: Accepted
- Date: 2026-12-02
- Extends: [0027](0027-rust-verification-route.md), [0029](0029-operation-records.md), [0031](0031-unified-evidence-records.md), [0032](0032-units-derived-from-the-compiler.md)

## Context

The adversarial campaign (`assurance/adversarial`) and the fuzz targets (`assurance/fuzz`)
both exercise the ways into the library rather than what a unit computes. The campaign
checks identity, standing and refusal at operation boundaries. The fuzz targets check that
decoders and constructors return a typed error and never panic or allocate past their cap.
Neither is tied to units.

- The campaign earns one receipt for all 255 cases and 176 mutations, and CI runs its cases
  but never its mutations.
- Fuzz has no records, and is too slow to run in CI.

A change to a unit can invalidate both kinds of evidence, and today nothing says so.

## Decision

### Surfaces are derived from the compiler

- A surface element is one way into a unit. There are three kinds:
  - An entry surface: the facade and Python entry points that lower to the same set of routes
    or units. There is one element per distinct set, its id is derived from that set, and it
    lists its entry points.
  - A format surface: one wire or artifact format, by manifest kind, that results are written
    to or read from.
  - A boundary surface: the operation boundaries an adversarial case probes in one production
    crate, listing its modules. It reaches the units whose compiled code lives in that crate or
    a crate it depends on, not every unit, so a change in a crate flags only the boundaries of
    crates that depend on it.
- A surface element's evidence attaches directly: the fuzz targets whose harness enters it
  (calls its entry function or format decoder, or builds a type its own code defines), the
  adversarial cases that probe it the same way, and the mutations planted in its own code. An
  element carries the union over its members. Nothing attaches through callers, callees or the
  case that catches a mutation elsewhere; a surface no evidence enters directly is owed until a
  target or case is written for it, or a reason is stated.
- Surface elements and the units reachable through each are computed from the compiler and
  the artifact formats: the compiled-path classification of entry points, the lowering
  registry, and the result types each format carries. Nothing lists them by hand.
- The relation between surface elements and units is computed, never stored as records.

### Records are kept per surface element

- Each surface element has fuzz and adversarial records. There is no record per unit and no
  record per unit and surface pair, so the number of records follows the number of surface
  elements.
- A record binds the surface element's own input-handling code (its entry points' defining
  files, the format's sealing and decoding files, the boundary's module files), the fuzz
  harnesses or case sources it ran, and the files its mutations are planted in. It does not
  bind the dependency closure or the units reachable through the element. Fuzz and adversarial
  evidence tests how input is accepted or refused, not what a unit computes, and must cost far
  less than verification or measurement: the binding exists only so that a change to the code
  a record tests is a reminder to re-run it. A change to an estimator or other unit code flags
  no fuzz or adversarial record; verification and measurement records cover that code.
- A flagged record is cleared the same way as other records (ADR 0031): re-run with an
  unchanged outcome, a reviewed carry, or a new run.
- Records are earned on development machines. CI checks that they are current and never
  runs fuzzing.

### Closure

- Every surface element that some unit is reachable through has current fuzz and
  adversarial records, or a stated reason it has none.
- A new entry point or artifact format therefore owes surface records, as a new unit owes
  verification.

### Relation to other assurance

- Surface records make no verification or measurement claim and do not decide support.
- A release build refuses a surface element whose fuzz or adversarial records are missing or
  flagged: an entry point does not run and an artifact format is not decoded. A development
  build runs it and reports that a release build would refuse it, and why. This is the same
  rule verification follows, applied on the way in rather than to the unit.
- Surface standing is generated into the build like unit standing: a constant per surface
  element. The run-time check reads that constant; it never looks a record up.
- Adversarial mutations remain the check that a case still detects the defect it was
  written for. A surface's adversarial record covers its cases and their mutations.
- Mutations of Rust function bodies run as mutant schemata: one copy of the commit compiles
  every such mutation behind a runtime switch (the mutated function's body is selected by the
  switch, the original when it is unset), its test binaries are built once, and each mutation
  runs only its catching cases with its switch set. Resolving a switch must give the textual
  mutant token for token, and no switch the original; a mutation that cannot be written so
  (outside a function body, in a `const fn` or a macro, or not compiling in the combined
  build) is applied and rebuilt on its own, as are mutations caught by other runners.
- Unit-level scientific mutation testing (mutating an estimator and showing its verification
  catches it) is separate and not decided here.

## Consequences

- A change to a surface's input-handling code, harness or case tells the author which
  surfaces need fuzz and adversarial runs again. A change to unit code alone needs none.
- The single campaign receipt is replaced by per-surface records, and fuzz gains records.
- Surface elements with no fuzz target or adversarial case appear as owed instead of
  passing silently.
