# ADR 0031: Unified evidence records

- Status: Accepted
- Date: 2026-11-27
- Extends: [0020](0020-support-matrix-and-prepared-workflow.md), [0028](0028-one-compiled-path.md), [0029](0029-operation-records.md)

## Context

A supported unit rests on two kinds of evidence. A scientific pass shows the unit computes
what it claims: an executed check against known truth, an analytic or enumerated value or
an external reference. A calibration pass measures how a published output performs on synthetic data.
For interval outputs this includes empirical coverage. Both are bound to the code they depend on, and both are flagged under the same
condition: a dependency changed, and someone must decide whether to re-earn the pass or
carry it forward.

The scientific half is attached to its unit in one place: the unit names its check.
The calibration half was attached in six: a cell's `calibration` list, a capability's
`coverage_records`, the harness file a capability's `measurement_suite` alone names, the
tests its `inference_outputs` name, the gate groups of `parity/calibration_routes.toml`,
and the collector's coordinate-and-estimator rule. A record no rule covered attached to
nothing. Before this decision 1,380 coverage records were unattached. The runtime stated
calibration in prose (`not_measured` in over a thousand messages) instead of reading it.

## Decision

### One record per executable unit

- A unit is anything the compiler can execute and publish: a support-matrix cell, a
  graphless row, a capability outside the matrix, a construction variant that has its own
  check (declared on `support::Construction` in `crates/antecedent/src/support/construction.rs`), and
  a program family's unit. The set is derived from code: the compiled-path candidates
  (`scripts/gate_compiled_path.py`), `program_families!`, the lowering registry, the
  graphless keys and `EstimatorId`. No list of units is hand-maintained.
- The unit index (`assurance/unit_index.json`, generated) holds one entry per unit:
  - `claim`: the hand-authored statement in its source (`support_cells.toml`,
    `support_graphless.toml`, `capability_records.toml`): estimand, scope, limitations
    and the units it composes;
  - `scientific`: the scientific passes that back it;
  - `calibration`: the synthetic performance records for its published outputs, including
    interval coverage when applicable;
  - `state`: current or flagged, over both halves.
- A pass is stored once and referenced by every unit it backs.
- Support is derived from the scientific half alone. Calibration is an annotation:
  no function that decides support reads it.

### Links come from execution

- Every result carries its unit id. A supported result without one is refused.
- A scientific test or calibration probe run with the evidence trace records the unit
  ids it executed. Current scientific standing uses the exact Nix pass's publication
  receipt. The generated `assurance/evidence_links.json` preserves structural, calibration,
  and historical observations.
- A test backs the units of the results it is handed: each result names its unit, so a
  test that loops over cells backs every cell it asserts on.
- A test that executes several units without being handed their results names the ones it
  asserts about with `evidence_unit!`. That declaration is the only hand-written link, and
  it sits next to the assertion.
- A unit that publishes no result has no result to carry its id: the exact current pass of a
  check its claim cites, run below the facade, is the execution that backs it. A unit that
  publishes a result is backed only by a test handed that result or declaring it with
  `evidence_unit!`.
- Product workers carry the name of the thread that spawned them, so work they do is
  traced to the calling test.
- Every unit that publishes a scientific output owes synthetic performance evidence. A
  point estimate or a decision can be scored against known truth. Only interval publishers
  owe interval coverage. Refusing before producing a result creates no performance claim.
- A trace receipt binds its target, build inputs and the tests that completed. Attribution
  smoke runs use a fixed structural routing profile. Only the scientific and calibration
  ledgers can establish current standing.
- The pinned Rust earning build admits structural candidates so an exact numerical
  assertion can run before the unit earns its first pass. Admission in that build
  gives no evidence credit. Public builds read the earned standing from the snapshot.

### Closure

- Every reachable unit has an entry. Its public support requires a current scientific
  pass credited to that exact unit. The release gate reports missing or stale evidence.
- Every scientific pass is credited to a unit or to a tested operation. An operation-only
  pass must be current and its exact receipt must select the Rust item named by the operation
  record. Unit support still requires a current pass that witnesses that unit.
- A coverage record whose test ran under trace, executed no supported unit and declared
  none is listed as unadmitted with the units its test refused. Admitting the construction
  requires a unit that claims it.
- A unit that states it measured nothing while a calibration pass references it fails.

### Carrying a pass forward

A flagged pass is cleared by the cheapest sufficient step:

1. Output equivalence: the flagged test or probe re-runs and its output digest equals the
   recorded one. The pass is rebound with no judgment.
2. Judgment: a justification records `from_fingerprint`, `to_fingerprint`, `reason` and
   `author`. Carry chains are reported with their length.
3. Re-earn.

A verification judgment binds the prior receipt, the assertion declaration and the receipt's
current dependency projection. Rust item and resolution bindings use the same digests as
receipt currency checks. An opaque input keeps its whole-file or tree binding. Derived
admission and standing tables are assurance outputs and are excluded from both checks.
The compiler route inventory supplies default estimators. For an exact verification receipt,
only its observed matrix coordinates and parent coordinates of observed constructions bind
rows in that inventory. Receipts without publication observations keep the whole-file binding.

A written structural trace review binds the original passing receipt digest, its source key
and the exact current source key for the same target. The review explains why the input
changes leave the observed routes and unit ownership intact. The original observation and
its recorded build inputs stay in the generated trace. Scientific and calibration standing
continue to use their own ledgers and currency checks.

### Migration: no evidence lost between 3.0 and 3.1

- `assurance/evidence_baseline.json` is extracted once from `v3.0.0` and from the
  pre-migration commit `9de9f6ceab`: every supported item with the scientific passes and
  coverage records that backed it. It is generated, never edited, and kept until 3.1.0
  ships.
- Every baseline item is linked by execution to a unit with evidence at least as strong
  (a scientific check kept; calibration not reduced from records to a reason), or is
  resolved in `assurance/evidence_resolutions.toml`.
- A resolution names the baseline item, the new units, its kind (`same`, `split`,
  `merged`, `narrowed`, `retired`), a reason and an author, and is bound by digest to the
  baseline evidence and to the unit entry. It goes stale when either changes. A widening
  is never a resolution: it needs new evidence.
- Until the old attachment mechanisms are deleted, a differential report compares
  support status and evidence per item under both. It must be empty before deletion.
- The release notes list every `retired` and `narrowed` resolution.

## Consequences

- Forgetting to attach evidence is a gate failure, not a silent gap.
- Calibration cannot decide support, because the status function never reads it.
- Results state which unit produced them and that unit's calibration state.
- The six attachment mechanisms, cell `calibration` lists, `calibration_routes.toml` and
  the per-unit claim files are removed.

## Amendment: what the gates check

The migration baseline, its resolutions and the claim-file differential are removed. A matrix unit's calibration reason is derived from its interval declaration and linked coverage records and is never declared on the claim. The gates check record currency and closure only; the checks a unit's claim must satisfy are verification's, applied when a record is earned.

## Amendment: a missing measurement refuses, a measurement never does

A published output that owes a measurement (coverage for an interval, scoring against known
truth for a point estimate or a decision) is refused in a release build when its unit has no
current measurement record, missing or flagged. A development build runs it and reports that
a release build would refuse it, and why. What a current record says never refuses: a use
outside the measured range, or a result measured below nominal, is reported on the result as
an annotation. Support is still decided by verification alone.
Measurement standing is generated into the build with the rest of a unit's standing, so the
run-time check reads a constant and never looks a record up.

## Amendment: vocabulary

The scientific half is called verification and the calibration half measurement; records, schemas, tools and suites use those names.
