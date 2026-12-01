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

- A surface element is one way into a unit: a facade or Python entry point that lowers to
  it, a wire or artifact format its results are written to or read from, or an operation
  boundary an adversarial case probes.
- Surface elements and the units reachable through each are computed from the compiler and
  the artifact formats: the compiled-path classification of entry points, the lowering
  registry, and the result types each format carries. Nothing lists them by hand.
- The relation between surface elements and units is computed, never stored as records.

### Records are kept per surface element

- Each surface element has fuzz and adversarial records. There is no record per unit and no
  record per unit and surface pair, so the number of records follows the number of surface
  elements.
- A record binds the code of its surface element and of the units reachable through it.
  Changing a unit flags the records of the surface elements that reach it.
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
- Unit-level scientific mutation testing (mutating an estimator and showing its verification
  catches it) is separate and not decided here.

## Consequences

- A unit change tells the author which surfaces need fuzz and adversarial runs again.
- Surfaces with many units behind them, such as the study builder in front of every matrix
  unit, are flagged often. That is accepted: their inputs feed every one of those units.
- The single campaign receipt is replaced by per-surface records, and fuzz gains records.
- Surface elements with no fuzz target or adversarial case appear as owed instead of
  passing silently.
