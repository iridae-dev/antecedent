# Measurement handoff

This is an operational handoff, not a release readiness claim. The measurement
earn has not been run. Everything else is current, and the earn is ready to
start from the release branch.

## State of the release branch

The branch is `3.1.0`, at `3cd187aab8` plus the commit that carries this note.
The remote branch is at `3cd187aab8`; the later commits are local. Push the
branch, or fetch it from the development machine, before starting on another
machine.

- Verification: 1718 of 1718 records current.
- Evidence traces: 264 target receipts verify.
- Generated files: current (17 checks).
- Static gates: pass.
- Records gates: `evidence-closure` and `records-current` fail, and every
  failing line is a measurement item. Verification inside `records-current` is
  current.
- Measurement: about 4,400 of 6,110 records are current. Almost all of those
  were carried by the bounded probe, which reproduced their stored digests at
  the present source; 25 were carried by written judgment.

No partial earn is in progress. The earlier paused run and its partial
grid-point archives were at an old source and have been removed: grid points
cannot mix commits, and the records they covered have since been probed or
re-owed at the present source.

## What is owed

`python3 assurance/measurement/measurement_status.py status --owed` lists the
owed items; it takes a few minutes. At the commit above it reports about 3,040:

| Cause | Items |
|---|---|
| No record yet | 1201 |
| Probe digests differ from the stored record | 912 |
| Margin too thin to carry by probe | 793 |
| Gate group inputs changed | 106 |
| Gate group never run | 28 |

Every owed item has a producer: `bash assurance/measurement.sh --owed --dry-run`
exits 0 and selects 1303 groups.

## Running the earn

```
env -u PYTHONDONTWRITEBYTECODE bash assurance/measurement.sh --owed --jobs N
```

- The tree must be clean, and every invocation must build from the same commit.
- Jobs are single-threaded by default, so `--jobs` is the number of cores to use.
- `--only PATTERN` (repeatable, with `--owed`) restricts a run to matching
  groups. `--shards` splits a long group over replicate ranges and merges them
  exactly.
- Each run collects into `assurance/measurement/records.toml` and the
  attestation files. Two runs in one checkout race on those files. To use two
  machines, give each its own checkout and a disjoint set of groups, then merge
  the record commits. Disjoint groups write disjoint records. That merge has not
  been exercised.
- There is no timing pilot at this commit, so the runner prints no duration
  estimate. `bash assurance/measurement.sh --pilot` produces one but is itself
  hours of machine time.
- After collection: `python3 scripts/evidence_links.py link`, regenerate
  (`scripts/generate_claim_inventory.py`, `scripts/generate_support_matrix_docs.py`),
  `python3 scripts/check_generated.py`, then the gates
  (`python3 scripts/gates.py run --section records`).
- Stop a run only after collecting the tasks that passed. Finish a partly
  measured group at the commit it started on.

## Things to know before starting

- Four interval coverage assays are new and have no record: the declared-grid
  quantile median effect, the missing-outcome sampling interval under the
  exponential tilt, the categorical posterior level contrast, and the off-policy
  Wald interval of the target policy value. The first, second and fourth ran in a
  development build at 200 replicates (coverage 0.945, 0.96 and 0.93). The
  categorical one compiles and lints but has not executed: a development build
  refuses its unit while that unit's existing measurement is flagged. Watch its
  first look.
- Three units that were current are flagged until their new assay is measured:
  `design_based.randomized_quantile_grid`,
  `design_based.missing_outcome_departure_sensitivity` and
  `structural.sequential_policy_evaluation`. A flagged unit refuses in use.
- The cause of the 912 digest differences is not established. They are owed a
  fresh measurement; a result that lands outside its band is a finding about the
  method or the design, never a reason to widen the band.
- An interval route listed by several units is owed once, by the unit that
  declares its interval assay or whose code publishes the interval
  (`measurement_status.py intervals` shows such routes as `owned_elsewhere`).

## Draft branches

Three local branches under `archive/antecedent-3.1/` preserve unverified
experiments (`change-bootstrap-reuse`, `joint-panel-assays`) and a historical
verification snapshot (`handoff-verification-snapshot`). None is evidence and
none should be merged wholesale.
