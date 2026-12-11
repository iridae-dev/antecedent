#!/usr/bin/env python3
"""Keep a coverage record current by re-running its first replicates.

A coverage record stands as long as the numbers it measured are unchanged. Each
measurement stores, per grid point, the chained digests of its first
10 / 32 / 100 / 320 / 1000 replicates (`probe` in `assurance/measurement/records.toml`;
`prefix_digests` in `crates/antecedent/tests/common/measurement.rs`). Replicate `k`
is a deterministic function of `k`, so a run at `ANTECEDENT_MEASUREMENT_NSIM=k` at
another commit reproduces the stored prefix digest exactly when the first `k`
replicates are bit-identical. A match for `k` replicates bounds the per-replicate
rate of any change at `3/k` (rule of three, 95%); that bound is what the record's
margin to its acceptance floor has to cover.

    python3 assurance/measurement/measurement_probe.py quick   [--record ID ...] [--dry-run]
    python3 assurance/measurement/measurement_probe.py bounded [--record ID ...] [--dry-run]

* `quick` probes k = 10 at every grid point: a cheap detector. A mismatch marks
  the record owed; a match proves nothing unless the margin is large.
* `bounded` probes the smallest stored prefix `k >= 3/margin`, where `margin` is
  the observed coverage minus the acceptance floor at the record's worst grid
  point (3 MCSE for a boundary record, whose band is centered on its measurement).
  A record whose margin needs more than the longest stored prefix, or that has no
  stored digests, is reported `owed`: only a re-measurement keeps it.

Without `--record` the probes cover the records that are not current
(`assurance/measurement/measurement_status.py status --owed`) and carry digests. Each group runs through
the shared measurement runner (`assurance/measurement/measurement_runner.py`) exactly as a measurement does (same frozen decision
environment, so the seeds match), in smoke mode so a short run is never gated,
with logs in `target/measurement-probe/`. Results go to
`assurance/measurement/measurement_probe_attestations.toml`, one row per record and measurement:

    record_id, measurement_sha (the measurement compared against), sha (HEAD),
    fingerprint (the record's dependency fingerprint at HEAD,
    `scripts/evidence_fingerprint.py`), k, bound = 3/k, result = "pass" | "mismatch"

The digests are bit-exact and depend on the platform's math library, so a probe
replays a record only on the platform that earned it (`scripts/evidence_platforms.py`).
On any other host the record is reported as earned elsewhere and is not run: a
different digest there would say nothing about the code.

`assurance/measurement/measurement_status.py` counts a record as current when a passing row
covers it (`covers`) and its fingerprint equals the tree's. Commit the attestation
file with the change it attests. A real run needs a
clean tree (the gate refuses a dirty one); `--dry-run` prints the commands only.

Each finished run leaves its result beside its log, so a probe that is stopped loses only
the runs in flight: run it again at the same commit and it keeps what finished (`--fresh`
re-runs everything). `--collect` runs nothing and attests the records whose runs have all
finished, which is how a partial probe is handed to another machine.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401


import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import _repo
from _repo import REPO_ROOT as ROOT
from _repo import load_toml

ATTESTATIONS = (
    ROOT / "assurance" / "measurement" / "measurement_probe_attestations.toml"
)
PROBE_LOG_DIR = ROOT / "target" / "measurement-probe"

# `DIGEST_PREFIXES` in crates/antecedent/tests/common/measurement.rs.
PREFIXES = (10, 32, 100, 320, 1000)
QUICK_K = PREFIXES[0]
GRID_POINTS = (0, 1, 2)
RULE_OF_THREE = 3.0
RESULTS = ("pass", "mismatch")
SHA = re.compile(r"[0-9a-f]{40}")
HEX_DIGEST = re.compile(r"[0-9a-f]{32}")
FINGERPRINT = re.compile(r"[0-9a-f]{64}")

HEADER = """# Probe attestations for coverage records (assurance/measurement/measurement_probe.py).
#
# A row says: the first `k` replicates of `record_id`, re-run at commit `sha`,
# reproduced the digests stored with the measurement made at `measurement_sha`
# (`result = "pass"`), or did not (`"mismatch"`). `bound = 3/k` bounds the
# per-replicate rate of an undetected change. `fingerprint` is the record's test
# fingerprint (scripts/evidence_fingerprint.py) at `sha`; assurance/measurement/measurement_status.py
# counts the record as current while a passing row covers it and that fingerprint
# equals the tree's. Written by the probe; do not edit rows by hand.
"""


# --------------------------------------------------------------------------
# Sizing: how many replicates a record's margin needs.
# --------------------------------------------------------------------------


def acceptance_floor(nominal: float, replicates: int) -> float:
    """Lowest observed coverage the gate accepts at `replicates` (the two-sided
    3-MCSE band's lower edge, raised to the 2-MCSE precision floor from 1000)."""
    mcse = math.sqrt(nominal * (1.0 - nominal) / max(replicates, 1))
    floor = max(nominal - 3.0 * mcse, 0.0)
    if replicates >= 1000:
        floor = max(floor, nominal - 2.0 * mcse)
    return floor


def point_margin(record: dict, entry: dict) -> float:
    """Coverage the measured point could lose before it failed its acceptance.

    A boundary point (a documented under-coverage or a failing cell) is held to its
    own measurement `± 3 MCSE`, so its margin is 3 MCSE."""
    if entry.get("boundary") or entry.get("role") == "named_boundary":
        return 3.0 * float(entry["mcse"])
    return float(entry["observed"]) - acceptance_floor(
        float(record["nominal"]), int(entry["replicates"])
    )


def record_margin(record: dict) -> float | None:
    """Margin at the record's worst grid point; `None` when it has no grid."""
    grid = record.get("grid")
    if not isinstance(grid, list) or not grid:
        return None
    return min(point_margin(record, entry) for entry in grid)


def stored_prefixes(record: dict) -> list[int]:
    """Prefix lengths stored at every grid point, ascending."""
    table = record.get("probe")
    if not isinstance(table, dict):
        return []
    common: set[int] | None = None
    from collect_coverage_records import measurement_points

    for point in measurement_points(record):
        digests = table.get(f"p{point}")
        if not isinstance(digests, dict):
            return []
        keys = {int(k) for k in digests if str(k).isdigit()}
        common = keys if common is None else common & keys
    return sorted(common or [])


def required_k(record: dict) -> int | None:
    """Replicates whose reproduction bounds a change below the margin; `None`
    when the record has no positive margin."""
    margin = record_margin(record)
    if margin is None or margin <= 0.0:
        return None
    return math.ceil(RULE_OF_THREE / margin - 1e-9)


def bounded_k(record: dict) -> int | None:
    """Smallest stored prefix at least `3/margin`; `None` (owed) when the record
    stores no digests or its margin needs more replicates than any stored prefix.

    An exact fixture has no rate margin. Its one stored comparison is the replay.
    """
    if _exact_comparison(record):
        return 1 if stored_prefixes(record) == [1] else None
    need = required_k(record)
    if need is None:
        return None
    return next((k for k in stored_prefixes(record) if k >= need), None)


def _exact_comparison(record: dict) -> bool:
    """An exact fixture is one comparison. Its digest is that comparison, not a trial prefix."""
    return record.get("role") == "exact_fixture"


def quick_k(record: dict) -> int | None:
    prefixes = stored_prefixes(record)
    if _exact_comparison(record):
        return 1 if prefixes == [1] else None
    return QUICK_K if QUICK_K in prefixes else None


# --------------------------------------------------------------------------
# Comparison.
# --------------------------------------------------------------------------


# A run that scored fewer replicates than the prefix it was to reproduce compared nothing at
# that prefix: the record is unprobed, never a mismatch.
SHORT_RUN = "the probe produced fewer than"


def compare(record: dict, observed: dict[int, dict[str, str]], k: int) -> list[str]:
    """What differs between the record's stored digests and a probe at `k`
    replicates (`observed`: grid point -> prefix digests); empty means a match.

    Every stored prefix up to `k` must be reproduced, so a divergence is located
    to the shortest prefix that shows it."""
    problems = []
    table = record.get("probe") or {}
    from collect_coverage_records import measurement_points

    for point in measurement_points(record):
        stored = table.get(f"p{point}")
        if not isinstance(stored, dict) or str(k) not in stored:
            problems.append(
                f"grid point {point}: no stored digest for the first {k} replicates"
            )
            continue
        seen = observed.get(point)
        if seen is None:
            problems.append(
                f"grid point {point}: the probe emitted no line for this record"
            )
            continue
        if str(k) not in seen:
            # A short run still locates a difference in the prefixes it did reach.
            differing = [
                prefix
                for prefix in sorted(
                    int(p) for p in stored if str(p).isdigit() and int(p) < k
                )
                if str(prefix) in seen and seen[str(prefix)] != stored[str(prefix)]
            ]
            problems.append(
                f"grid point {point}: the first {differing[0]} replicates differ"
                if differing
                else f"grid point {point}: {SHORT_RUN} {k} replicates"
            )
            continue
        for prefix in sorted(
            int(p) for p in stored if str(p).isdigit() and int(p) <= k
        ):
            if seen.get(str(prefix)) != stored[str(prefix)]:
                problems.append(
                    f"grid point {point}: the first {prefix} replicates differ"
                )
                break
    return problems


# --------------------------------------------------------------------------
# Attestation rows.
# --------------------------------------------------------------------------


def covers(record: dict, row: dict) -> bool:
    """Whether `row` is a passing probe of exactly this measurement that is long
    enough for the record's margin."""
    if row.get("result") != "pass" or row.get("record_id") != record.get("id"):
        return False
    if row.get("measurement_sha") != record.get("measurement_sha"):
        return False
    if row.get("dependency_manifest"):
        from evidence_earning import measurement_digest

        if row.get("measurement_digest") != measurement_digest(record):
            return False
    k, bound = row.get("k"), row.get("bound")
    if (
        type(k) is not int
        or isinstance(bound, bool)
        or not isinstance(bound, (int, float))
    ):
        return False
    need = bounded_k(record)
    if need is None or k < need or k not in stored_prefixes(record):
        return False
    return math.isclose(float(bound), RULE_OF_THREE / k, rel_tol=1e-9)


def attestation_problems(rows: list[dict], records: list[dict]) -> list[str]:
    """Malformed rows, and rows that no longer describe a record's measurement."""
    by_id = {str(rec.get("id")): rec for rec in records}
    problems = []
    for index, row in enumerate(rows):
        label = f"measurement_probe_attestations.toml row {index + 1} ({row.get('record_id')})"
        missing = [
            key
            for key in (
                "record_id",
                "measurement_sha",
                "sha",
                "fingerprint",
                "k",
                "bound",
                "result",
            )
            if key not in row
        ]
        if missing:
            problems.append(f"{label}: missing {', '.join(missing)}")
            continue
        if row["result"] not in RESULTS:
            problems.append(f"{label}: result must be one of {', '.join(RESULTS)}")
        if not SHA.fullmatch(str(row["sha"])) or not SHA.fullmatch(
            str(row["measurement_sha"])
        ):
            problems.append(f"{label}: sha and measurement_sha must be full commit ids")
        if not FINGERPRINT.fullmatch(str(row["fingerprint"])):
            problems.append(f"{label}: fingerprint must be a sha256 hex digest")
        record = by_id.get(str(row["record_id"]))
        allowed = (1,) if record is not None and _exact_comparison(record) else PREFIXES
        if type(row["k"]) is not int or row["k"] not in allowed:
            problems.append(
                f"{label}: an exact fixture is replayed at its one comparison"
                if record is not None and _exact_comparison(record)
                else f"{label}: k must be one of {', '.join(map(str, PREFIXES))}"
            )
        elif not math.isclose(
            float(row["bound"]), RULE_OF_THREE / row["k"], rel_tol=1e-9
        ):
            problems.append(f"{label}: bound must be 3/k")
        if record is None:
            problems.append(f"{label}: no such coverage record; delete the row")
        elif record.get("measurement_sha") != row["measurement_sha"]:
            problems.append(
                f"{label}: it probed a measurement the record no longer holds; "
                "delete the row or probe again"
            )
    return problems


def prune_attestations(records: list[dict], path: Path = ATTESTATIONS) -> int:
    """Drop rows whose record is gone or was measured again; returns how many."""
    if not path.is_file():
        return 0
    rows = _repo.load_toml(path).get("attestation", [])
    current = {str(r.get("id")): r.get("measurement_sha") for r in records}
    kept = [
        row
        for row in rows
        if current.get(str(row.get("record_id"))) == row.get("measurement_sha")
    ]
    if len(kept) != len(rows):
        path.write_text(render_attestations(kept), encoding="utf-8", newline="\n")
    return len(rows) - len(kept)


def render_attestations(rows: list[dict]) -> str:
    lines = [HEADER]
    for row in sorted(rows, key=lambda r: (str(r["record_id"]), str(r["sha"]))):
        lines += [
            "[[attestation]]",
            f"record_id = {json.dumps(str(row['record_id']))}",
            f"measurement_sha = {json.dumps(str(row['measurement_sha']))}",
            f"sha = {json.dumps(str(row['sha']))}",
            f"fingerprint = {json.dumps(str(row['fingerprint']))}",
            f"k = {int(row['k'])}",
            f"bound = {float(row['bound'])!r}",
            f"result = {json.dumps(str(row['result']))}",
            "",
        ]
        if row.get("dependency_manifest"):
            lines.insert(
                len(lines) - 1,
                f"dependency_manifest = {json.dumps(row['dependency_manifest'])}",
            )
            lines.insert(
                len(lines) - 1,
                f"measurement_digest = {json.dumps(row['measurement_digest'])}",
            )
    return "\n".join(lines)


def merge_results(existing: list[dict], new: list[dict]) -> list[dict]:
    """Fold fresh probe rows into the file.

    A mismatch is the whole story of its measurement: it replaces every earlier
    row of that record and measurement, so no older pass survives it. A pass
    replaces the row at the same commit only when it ran at least as many
    replicates, so a quick probe never downgrades a bounded one."""
    rows = list(existing)
    for row in new:
        record, measurement = str(row["record_id"]), str(row["measurement_sha"])

        def same_measurement(
            other: dict, key: tuple[str, str] = (record, measurement)
        ) -> bool:
            return (
                str(other.get("record_id")),
                str(other.get("measurement_sha")),
            ) == key

        if row["result"] != "pass":
            rows = [r for r in rows if not same_measurement(r)]
            rows.append(row)
            continue
        if any(same_measurement(r) and r.get("result") != "pass" for r in rows):
            rows = [r for r in rows if not same_measurement(r)]
        twins = [r for r in rows if same_measurement(r) and r.get("sha") == row["sha"]]
        if any(int(t["k"]) > int(row["k"]) for t in twins):
            continue
        rows = [r for r in rows if r not in twins]
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Plan: which probes a set of records needs.
# --------------------------------------------------------------------------


@dataclass
class Probe:
    record: dict
    k: int | None
    owed_reason: str | None = None


def plan(records: list[dict], mode: str) -> list[Probe]:
    """One `Probe` per record: its `k`, or why it is owed without a run."""
    out = []
    for rec in records:
        if not stored_prefixes(rec):
            out.append(Probe(rec, None, "no digests are stored with this measurement"))
        elif _exact_comparison(rec):
            k = 1 if stored_prefixes(rec) == [1] else None
            out.append(
                Probe(rec, k, None if k else "an exact fixture stores one comparison")
            )
        elif mode == "quick":
            k = quick_k(rec)
            out.append(
                Probe(rec, k, None if k else "no stored prefix of 10 replicates")
            )
        else:
            k = bounded_k(rec)
            if k is not None:
                out.append(Probe(rec, k))
                continue
            margin = record_margin(rec)
            if margin is None or margin <= 0.0:
                reason = "its margin to the acceptance floor is not positive"
            else:
                reason = (
                    f"its margin {margin:.4f} needs {required_k(rec)} replicates; "
                    f"the longest stored prefix is {stored_prefixes(rec)[-1]}"
                )
            out.append(Probe(rec, None, reason))
    return out


def replayable(
    records: list[dict], host: str | None = None, platform_of=None
) -> tuple[list[dict], dict[str, str]]:
    """The records whose digests this host can replay, and why each other one cannot be.

    A record's earning platform is the one its dependency manifest names; a record
    that names none is replayed as before."""
    import evidence_platforms

    if platform_of is None:

        def platform_of(rec: dict) -> str | None:
            return evidence_platforms.stored_platform(
                ROOT, rec.get("dependency_manifest")
            )

    local, foreign = [], {}
    for rec in records:
        refusal = evidence_platforms.replay_refusal(platform_of(rec), host)
        if refusal is None:
            local.append(rec)
        else:
            foreign[str(rec["id"])] = refusal
    return local, foreign


# --------------------------------------------------------------------------
# Running probes through the gate.
# --------------------------------------------------------------------------


@dataclass
class Task:
    group: object  # measurement_groups.Group
    point: int
    k: int
    records: list[dict] = field(default_factory=list)
    # Replicates to run when a test does not score every replicate (`short_tasks`); else `k`.
    nsim: int | None = None

    @property
    def replicates(self) -> int:
        return self.nsim if self.nsim is not None else self.k

    @property
    def stem(self) -> str:
        return f"{self.group.safe}.p{self.point}"


def tasks_for(probes: list[Probe], groups: list) -> tuple[list[Task], list[str]]:
    """Gate (group, grid point) jobs covering the planned probes, each run at the
    longest `k` any of its records needs, and the ids of records no group measures."""
    import measurement_groups
    from collect_coverage_records import measurement_points

    tasks: dict[tuple[int, int], Task] = {}
    unmatched = []
    for probe in probes:
        if probe.k is None:
            continue
        rec = probe.record
        found = [
            g
            for g in groups
            if (
                measurement_groups.measures_current_protocol(g, rec)
                if g.spec and g.spec.assays
                else measurement_groups.measures(g.head, g.test_filter, rec)
            )
        ]
        fn = str(rec["test"]).rpartition("::")[2]
        exact = [g for g in found if g.label.partition(": ")[2] == fn]
        chosen = exact or found
        if not chosen:
            unmatched.append(str(rec["id"]))
            continue
        for group in chosen:
            for point in measurement_points(rec):
                task = tasks.setdefault(
                    (group.index, point), Task(group, point, probe.k)
                )
                task.k = max(task.k, probe.k)
                task.records.append(rec)
    return list(tasks.values()), unmatched


def dry_run_line(task: Task, total: int, threads: int) -> str:
    ids = ", ".join(sorted({str(r["id"]) for r in task.records}))
    return (
        f"# {task.group.label} [grid point {task.point}] k={task.k}: {ids}\n"
        f"measure group {task.group.index} of {total} at grid point {task.point}: {task.k} smoke "
        f"replicate(s), {threads} thread(s), frozen decision context"
    )


def probe_output(text: str, expected: list[dict]) -> tuple[dict, str | None, dict]:
    """Read the observed prefixes and verify that they still measure the stored construction."""
    from collect_coverage_records import study_record_lines

    records = {record["id"]: record for record in expected}
    seen, problems = {}, {}
    measured = None
    for line in text.splitlines():
        if line.startswith("measurement-measured-at "):
            measured = line.split()[1]
    for payload in study_record_lines(text):
        if (
            not isinstance(payload.get("prefix_digests"), dict)
            or "grid_point" not in payload
        ):
            continue
        key = (str(payload["id"]), int(payload["grid_point"]))
        seen[key] = {str(k): str(v) for k, v in payload["prefix_digests"].items()}
        if key[0] not in records:
            continue
        record = records[key[0]]
        axes = (
            "query",
            "graph_class",
            "structure",
            "modality",
            "inference",
            "estimator",
            "interval_method",
            "se_kind",
            "dependence",
            "posterior",
            "functional",
            "identification",
            "nominal",
            "test",
            "dgp",
        )
        changed = [axis for axis in axes if payload.get(axis) != record.get(axis)]
        # A record measured under another owner unit scores a unit the test no longer
        # returns: reproducing its digests does not carry it to the unit of today.
        if record.get("result_unit") and list(payload.get("result_unit") or ()) != list(
            record["result_unit"]
        ):
            changed.append("result_unit")
        point = next(
            (entry for entry in record["grid"] if entry["point"] == key[1]), {}
        )
        for count_key in ("interval_counts", "overlap_refusals"):
            if (count_key in point) != (count_key in payload):
                changed.append(count_key)
        if changed:
            problems[key] = (
                f"grid point {key[1]}: measurement differs in {', '.join(changed)}"
            )
    return seen, measured, problems


def parse_log(text: str) -> tuple[dict[tuple[str, int], dict[str, str]], str | None]:
    """Read prefix digests and the measured source without an expected construction."""
    seen, measured, _ = probe_output(text, [])
    return seen, measured


def head_sha() -> str:
    return _repo.strict_git_head(ROOT)


def worktree_dirty() -> bool:
    return _repo.strict_git_dirty(ROOT)


RESULT_SUFFIX = ".probe-result.json"
# A test that does not score every replicate reaches its prefix only in a longer run.
SHORT_RUN_FACTOR = 1.5


def short_tasks(tasks: list[Task], results: dict[str, dict]) -> list[Task]:
    """The finished runs that scored fewer replicates than a record's prefix needs, each to be
    run once more at `SHORT_RUN_FACTOR` times the replicates."""
    import math

    short = []
    for task in tasks:
        result = results.get(task.stem)
        if result is None or result["status"] != 0 or task.nsim is not None:
            continue
        seen = [
            result["observed"].get((str(rec["id"]), task.point)) for rec in task.records
        ]
        if any(digests and str(task.k) not in digests for digests in seen):
            short.append(
                Task(
                    task.group,
                    task.point,
                    task.k,
                    task.records,
                    math.ceil(task.k * SHORT_RUN_FACTOR),
                )
            )
    return short


def task_threads(k: int, cores: int) -> int:
    """Worker threads of one probe run. A run also executes a single-threaded coverage slice,
    so short runs take few threads and more of them run at once; only the longest prefix
    takes a wide share. The digests do not depend on the thread count."""
    if k <= 32:
        return 1
    if k <= 320:
        return max(1, min(2, cores))
    return max(1, min(5, cores))


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def kept_results(
    tasks: list[Task], log_dir: Path, sha: str, decision_json: str
) -> dict[str, dict]:
    """The finished runs of an earlier probe of this commit that still answer these tasks:
    `stem -> result`. A run is kept when its result file names this commit, this decision
    context and at least the task's replicates, and its log and coverage are both present
    (the coverage is written last, so a run stopped midway is never kept)."""
    import hashlib
    import json

    from measurement_runner import coverage_path

    context = hashlib.sha256(decision_json.encode("utf-8")).hexdigest()
    kept: dict[str, dict] = {}
    for task in tasks:
        stem = log_dir / task.stem
        log = stem.with_name(stem.name + ".log")
        try:
            saved = json.loads(
                stem.with_name(stem.name + RESULT_SUFFIX).read_text(encoding="utf-8")
            )
            json.loads(coverage_path(stem).read_text(encoding="utf-8"))
            text = log.read_text(encoding="utf-8", errors="ignore")
        except (OSError, ValueError):
            continue
        if (
            not isinstance(saved, dict)
            or saved.get("sha") != sha
            or saved.get("decision_context") != context
            or not isinstance(saved.get("k"), int)
            or saved["k"] < task.replicates
            or not isinstance(saved.get("status"), int)
        ):
            continue
        observed, measured, issues = probe_output(text, task.records)
        if measured != sha:
            continue
        kept[task.stem] = {
            "status": saved["status"],
            "observed": observed,
            "measured_at": measured,
            "construction_problems": issues,
        }
    return kept


def run_tasks(
    tasks: list[Task],
    total: int,
    jobs: int | None,
    decision_json: str,
    specs: list | None = None,
    log_dir: Path | None = None,
    clear: bool = True,
    resume: bool = True,
    run: bool = True,
) -> dict[str, dict]:
    """Run each task as a measurement does (`measurement_runner.execute`) at its `k`
    replicates in smoke mode: the same frozen decision context and seeds, never gated.
    Logs go to `log_dir` (default `PROBE_LOG_DIR`). With `resume`, the finished runs of an
    earlier probe of this commit are kept (`kept_results`) and only the rest run; everything
    else in the directory is removed first unless `clear` is false. Each finished run leaves a
    result file beside its log, so a stopped probe loses only the runs in flight. With `run`
    false nothing is built or run: the result is what was kept. A run starts when its threads
    (`task_threads`) fit the cores the running ones leave; `jobs` caps the runs at once.
    `stem -> {status, observed, measured_at}`."""
    import hashlib
    import json
    import time

    import measurement_groups
    from measurement_runner import BUILDS
    from measurement_runner import Task as RunTask
    from measurement_runner import execute

    log_dir = PROBE_LOG_DIR if log_dir is None else log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    sha = head_sha()
    results: dict[str, dict] = (
        kept_results(tasks, log_dir, sha, decision_json) if resume else {}
    )
    if clear and run:
        keep = tuple(f"{stem}." for stem in results)
        for stale in log_dir.glob("*"):
            if stale.is_file() and not (
                stale.name.startswith(keep) or (results and stale.name == BUILDS)
            ):
                stale.unlink()
    if results:
        print(
            f"  kept {len(results)} finished run(s) of this commit; "
            f"{len(tasks) - len(results)} to run",
            flush=True,
        )
    pending = [task for task in tasks if task.stem not in results]
    if not run or not pending:
        return results
    cores = os.cpu_count() or 1
    context = hashlib.sha256(decision_json.encode("utf-8")).hexdigest()
    by_key = {(task.group.index, task.point): task for task in pending}
    started = time.monotonic()
    finished = [0]

    def done(run_task: RunTask, result: dict) -> None:
        task = by_key[run_task.key]
        log = log_dir / f"{task.stem}.log"
        observed, measured, issues = (
            probe_output(log.read_text(encoding="utf-8", errors="ignore"), task.records)
            if log.is_file()
            else ({}, None, {})
        )
        results[task.stem] = {
            "status": result["status"],
            "observed": observed,
            "measured_at": measured,
            "construction_problems": issues,
        }
        seconds = float(result.get("seconds", 0.0))
        _write_atomic(
            log_dir / f"{task.stem}{RESULT_SUFFIX}",
            json.dumps(
                {
                    "status": int(result["status"]),
                    "k": task.replicates,
                    "sha": sha,
                    "decision_context": context,
                    "seconds": seconds,
                },
                sort_keys=True,
            ),
        )
        finished[0] += 1
        elapsed = time.monotonic() - started
        left = (len(pending) - finished[0]) * elapsed / finished[0]
        print(
            f"  {'ok' if result['status'] == 0 else 'FAILED'}: {task.group.label} [p{task.point}] k={task.k}"
            f" in {seconds:.0f}s [{finished[0]}/{len(pending)}, {elapsed / 60:.0f} min elapsed,"
            f" about {left / 60:.0f} min left at this rate]",
            flush=True,
        )

    execute(
        ROOT,
        [
            RunTask(
                task.group.spec,
                task.point,
                task_threads(task.replicates, cores),
                task.replicates,
            )
            for task in pending
        ],
        env=measurement_groups._measurement_env(strip_prefix=True),
        log_dir=log_dir,
        jobs=max(1, min(jobs or cores, cores)),
        first_nsim=measurement_groups.FIRST_NSIM,
        recheck_nsim=measurement_groups.RECHECK_NSIM,
        smoke=True,
        decision_context=decision_json,
        on_done=done,
        budget=measurement_groups.SimulationBudget(cores),
        groups=specs,
    )
    return results


def bind_passes(
    rows: list[dict],
    probed: dict[str, dict],
    sha: str,
    fp,
    specs: list,
    log_dir: Path,
) -> None:
    """Bind each passing row, like a measurement, to the Nix-built binary it ran and the items
    its runs executed (`publish_executed`): the groups and builds read once, the checkout
    pinned and every build checked once, the passes staged in a pool and written once, with
    the pass index (`measurement_runner.bind_records`). Adds `measurement_digest` and
    `dependency_manifest` to each passing row; `log_dir` holds the runs' logs."""
    from evidence_earning import measurement_digest, probe_binding
    from measurement_runner import RunEvidence, bind_records, record_runs

    passing = [row for row in rows if row["result"] == "pass"]
    if not passing:
        return
    runs = record_runs(log_dir)
    items = []
    for row in passing:
        rec = probed[row["record_id"]]
        row["measurement_digest"] = measurement_digest(rec)
        items.append(
            {
                "id": row["record_id"],
                "kind": "probe",
                "binding": probe_binding(row),
                "test": rec["test"],
                "dgp": rec.get("dgp", ""),
                "stems": frozenset(runs.get(row["record_id"], set())),
            }
        )
    evidence = RunEvidence(ROOT, log_dir, specs)
    published = bind_records(ROOT, sha, items, evidence, fp, label="probe")
    for row in passing:
        row["dependency_manifest"] = published[row["record_id"]][0]


def judge(
    probes: list[Probe],
    tasks: list[Task],
    results: dict[str, dict],
    sha: str,
    fingerprints: dict[str, str | None],
) -> tuple[list[dict], dict[str, str]]:
    """Attestation rows and a per-record verdict line from the finished runs."""
    rows, verdicts = [], {}
    for probe in probes:
        rid = str(probe.record["id"])
        if probe.k is None:
            verdicts[rid] = f"flagged: {probe.owed_reason}"
            continue
        observed: dict[int, dict[str, str]] = {}
        failed = []
        construction_problems = []
        covering = 0
        for task in tasks:
            if not any(r is probe.record or r.get("id") == rid for r in task.records):
                continue
            covering += 1
            result = results.get(task.stem)
            if result is None or result["status"] != 0 or result["measured_at"] != sha:
                failed.append(task.stem)
                continue
            if issue := result.get("construction_problems", {}).get((rid, task.point)):
                construction_problems.append(issue)
            seen = result["observed"].get((rid, task.point))
            if seen is not None:
                observed[task.point] = seen
        if not covering:
            # No run was planned for it, so nothing was compared: never a mismatch.
            verdicts[rid] = "unprobed: no gate group measures this record"
            continue
        if failed:
            verdicts[rid] = f"unprobed: the gate failed for {', '.join(sorted(failed))}"
            continue
        fingerprint = fingerprints.get(rid)
        if not fingerprint:
            verdicts[rid] = "unprobed: the record's test has no computable fingerprint"
            continue
        problems = construction_problems + compare(probe.record, observed, probe.k)
        if problems and all(SHORT_RUN in problem for problem in problems):
            verdicts[rid] = "unprobed: " + "; ".join(problems)
            continue
        rows.append(
            {
                "record_id": rid,
                "measurement_sha": probe.record["measurement_sha"],
                "sha": sha,
                "fingerprint": fingerprint,
                "k": probe.k,
                "bound": RULE_OF_THREE / probe.k,
                "result": "mismatch" if problems else "pass",
            }
        )
        verdicts[rid] = (
            "flagged (mismatch): " + "; ".join(problems)
            if problems
            else f"pass at k={probe.k} (bound {RULE_OF_THREE / probe.k:.4f})"
        )
    return rows, verdicts


# --------------------------------------------------------------------------
# Command line.
# --------------------------------------------------------------------------


def select_records(ids: list[str]) -> list[dict]:
    import measurement_status as status

    records = status.active_records(ROOT)
    if ids:
        by_id = {str(r["id"]): r for r in records}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"no active coverage record(s): {', '.join(missing)}")
        return [by_id[i] for i in ids]
    attestations = status.load_attestations()
    fingerprints = status.tree_fingerprints(records)
    verdicts = status.classify(records, attestations, fingerprints)
    # A record whose probe already differed at this very fingerprint would differ again:
    # only a re-measurement keeps it, so it is not run a second time.
    # An attestation row carries the record's identity fingerprint (`judge`).
    identity = status.identity_fingerprints(records, status.tree_fingerprinter())
    differed = {
        str(row.get("record_id"))
        for row in attestations
        if row.get("result") == "mismatch"
        and row.get("fingerprint")
        and row.get("fingerprint") == identity.get(str(row.get("record_id")))
    }
    owed = [r for r in records if verdicts[str(r["id"])].status != status.CURRENT]
    skipped = [r for r in owed if str(r["id"]) in differed]
    if skipped:
        print(
            f"{len(skipped)} record(s) already differed at their current fingerprint and are "
            "not probed again: they are owed a re-measurement"
        )
    return [r for r in owed if str(r["id"]) not in differed]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("quick", "bounded"))
    parser.add_argument(
        "--record", action="append", default=[], help="probe this record id"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the commands only"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="most runs at a time (default: as many as their threads fit the cores)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="re-run every task, discarding the finished runs of an earlier probe of this commit",
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="run nothing: attest the records whose runs an earlier probe of this commit finished",
    )
    args = parser.parse_args(argv)

    records = select_records(args.record)
    if not records:
        print("nothing to probe: no record owes a run")
        return 0
    # Never run a record earned on another platform: its digests cannot match here.
    records, foreign = replayable(records)
    for rid in sorted(foreign):
        print(f"{rid}: not probed: {foreign[rid]}")
    if not records:
        print(
            f"nothing to probe on this host: {len(foreign)} record(s) were earned on another platform"
        )
        return 0
    probes = plan(records, args.mode)
    import measurement_groups

    groups = measurement_groups.gate_groups()
    tasks, unmatched = tasks_for(probes, groups)
    for rid in unmatched:
        print(f"warning: no gate group measures {rid}", file=sys.stderr)
    cores = os.cpu_count() or 1
    if args.dry_run:
        for task in tasks:
            print(dry_run_line(task, len(groups), task_threads(task.k, cores)))
        for probe in probes:
            if probe.k is None:
                print(
                    f"# {probe.record['id']}: owed without a run: {probe.owed_reason}"
                )
        return 0
    if worktree_dirty():
        print(
            "FAIL: the working tree is dirty; a probe attests a real commit. Commit first."
        )
        return 2
    import measurement_decision as decision
    import measurement_family as family

    decision_json = decision.canonical_json(family.current_config(ROOT))
    sha = head_sha()
    import measurement_status as status
    from evidence_fingerprint import coverage_row

    fp = status.tree_fingerprinter()
    fingerprints = status.identity_fingerprints(records, fp)
    probed = {planned.record["id"]: planned.record for planned in probes}
    print(f"== probing {len(probes)} record(s) at {sha} ({len(tasks)} gate job(s)) ==")
    specs = [group.spec for group in groups if group.spec is not None]
    results = run_tasks(
        tasks,
        len(groups),
        args.jobs,
        decision_json,
        specs,
        resume=not args.fresh,
        run=not args.collect,
    )
    if not args.collect and (again := short_tasks(tasks, results)):
        print(
            f"== {len(again)} run(s) scored fewer replicates than their prefix; "
            "running them longer =="
        )
        results.update(
            run_tasks(
                again, len(groups), args.jobs, decision_json, specs, clear=False
            )
        )
    if args.collect:
        # Only the records every one of whose runs finished are judged; the rest stay flagged.
        unfinished = {
            str(rec["id"])
            for task in tasks
            if task.stem not in results
            for rec in task.records
        }
        probes = [
            planned
            for planned in probes
            if planned.k is not None and str(planned.record["id"]) not in unfinished
        ]
        print(
            f"== collecting {len(probes)} record(s) from {len(results)} finished run(s); "
            f"{len(unfinished)} record(s) have runs still to do =="
        )
        if not probes:
            return 1
    if head_sha() != sha or worktree_dirty():
        print(
            "FAIL: HEAD or the working tree changed during the probe; nothing was written."
        )
        return 2
    import measurement_status as status

    rows, verdicts = judge(probes, tasks, results, sha, fingerprints)
    bind_passes(rows, probed, sha, fp, specs, PROBE_LOG_DIR)
    existing = (
        load_toml(ATTESTATIONS).get("attestation", []) if ATTESTATIONS.is_file() else []
    )
    ATTESTATIONS.write_text(
        render_attestations(merge_results(existing, rows)),
        encoding="utf-8",
        newline="\n",
    )
    for rid in sorted(verdicts):
        print(f"{rid}: {verdicts[rid]}")
    owed = [
        rid
        for rid, text in verdicts.items()
        if text.startswith(("flagged", "unprobed"))
    ]
    print(
        f"{len(verdicts) - len(owed)} record(s) reproduced their digests; {len(owed)} flagged. "
        f"Wrote {ATTESTATIONS.relative_to(ROOT)}; "
        "`python3 assurance/measurement/measurement_status.py status` shows what is still flagged."
    )
    return 1 if owed else 0


if __name__ == "__main__":
    sys.exit(main())
