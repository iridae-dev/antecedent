# 3.1.0 measurement handoff

This is an operational handoff, not a release readiness claim. Measurement is
incomplete. The optimized earn has **not** been started, and the complete release
gates, including a fresh full verification gate, have not been demonstrated at
the final release head. Do not publish 3.1.0 on the basis of this note.

## Release branch

The release branch is `3.1.0`. Changes through `e22cc3fff3` include temporal
anomaly and fixed ranking-truth optimizations, long-family sharding, shard tally
validation, checkpoint tools and reviewed verification/measurement carries.
The focused temporal parity tests, ranking output comparison, scheduler and shard
tests passed. The verification carry reviewed 130 affected records; the rest
were current at the immediately preceding source baseline. The measurement
carry individually reviewed 5,260 input-flagged records; their earlier results
and scientific decisions were retained. This is not a new measurement earn.

The last complete pre-carry measurement status reported 848 current and 5,260
input-flagged signed records, 1,274 `no_record` obligations, 28 missing gates
and 76 stale gates. Those are record/gate counts, not unit counts. Run the
current status and unit index before reporting present counts. The last earlier
unit index reported 2,338 fully measured, 128 partially measured, and 1,413
unmeasured producing-supported units; it is not a fresh post-change count.

## Preserved work and continuation

`22af0b19d8-pending-20261207.tar.gz` and
`4a93516793-pending-20261207.tar.gz` preserve 217 and 49 passed grid-point
checkpoints respectively, including the completed temporal p0 replacement.
They are partial evidence, not completed measurement records. Restore each only
to a checkout at its matching full measured commit with:

```
python3 scripts/measurement_checkpoints.py restore --archive <archive> --checkout <matching-source-checkout>
```

The archive's manifest and the restore tool check source identity and checksums.
Collection still requires a complete grid and valid scientific and publication
checks. The collector currently requires matching source/configuration across
points; it cannot safely combine old-source points with new-source points as if
they had the same fingerprint. Either complete a partial grid on its original
source or implement and review explicit cross-source point carry. Do not discard
passing points or relabel them to bypass this check. The packer selects IDs absent
from the signed ledger; it needs review before using it to preserve replacement
runs for IDs that already have a signed record.

The old run supervisor and process groups were paused on this machine, preserving
unfinished in-memory simulations. Their live state cannot be committed or moved
to another machine. The active checkout is
`/private/tmp/antecedent-31-optimized-launch`; build logs are
`/private/tmp/antecedent-31-build-current-optimized-retry.log` and
`/private/tmp/antecedent-31-parallel-optimized-release.log`. The instrumented
six-target build completed; the matching release build was still in progress at
handoff preparation. The Nix store and `/private/tmp` are local, not part of this
commit. Check process state and build results before restarting any run. The
precomputed eligible untouched groups are in
`/private/tmp/antecedent-31-optimized-eligible.json`; regenerate the plan if it
is unavailable or stale. Avoid running old and new copies of the same job.

The broad measurement input flagging remains an efficiency problem: a small
source change flagged 5,260 records for review. Review fingerprint granularity
and the frozen family audit hash before relying on future changes to flag only
relevant records. Never widen acceptance bands merely to make measurements pass;
investigate test assumptions, measurement design and implementation instead.

## Drafts requiring review

`codex/3.1-joint-panel-assays` at `25f5cb4cd1` preserves MAR replay and static
bootstrap experiments. A combined static reuse test failed before its latest
key adjustment; the adjustment and MAR focused tests have not been verified.
This branch also contains an older build-recipe commit reverted on release. Do
not merge the branch wholesale.

`codex/3.1-change-bootstrap-reuse` at `477b72edd0` preserves an alternate
bootstrap/posterior experiment with failing or incomplete tests. It is not
release-ready. Neither draft is evidence of verified support.

`codex/3.1-handoff-verification-snapshot` at `ddba398e01` preserves a large
historical verification snapshot. It is not current evidence and must not be
merged wholesale.

`handoff-drafts/*.patch.gz` preserves uncommitted diffs found in older detached
assurance checkouts. Each filename records its base commit. These are historical
working snapshots, not reviewed current evidence. Inspect before selectively
applying; do not merge them wholesale or overwrite current ledgers.

Before release, regenerate and commit the unit index, resolve all flagged and
owed assurance and gates, complete measurement for every producing unit, inspect
coverage and execution problems rather than accepting them automatically, run
engineering tests and fmt/lint/clippy, and verify that the final evidence carries
at the final release head. A completed build alone does not establish any of
those conditions.
