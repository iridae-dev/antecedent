#!/usr/bin/env python3
"""Decide, group by group, whether a measurement record carries to the current tree by replay.

Replay is an optional safety check, for use after large merges. It is never a precondition of
anything: a developer's written judgment (`measurement_status.py justify`, kept in
`measurement_judgments.toml`) remains the normal way to carry a record and stays instant. No
status, carry or check path reads this module or its output; it only adds probe attestations
(`measurement_probe_attestations.toml`) for records whose replay reproduces their stored digests.

A record was earned at some commit (`measurement_sha`). Its `probe` table stores, per grid
point, the chained digests of the first 10 / 32 / 100 / 320 / 1000 replicates, each a fold of
the replicate's raw interval endpoints, truth and scope facts as exact bits
(`assurance/measurement/measurement_probe.py`). Replicate `k` is a deterministic function of
`k` and the frozen decision context, so the stored digest is the earn commit's own output for
those replicates. Re-running the same replicates here, with the same seeds, and comparing digests
bit for bit is therefore the comparison of the earn commit against this tree, with no build of
the earn commit: the earn run already produced its side, and a rebuild could only reproduce it
(or, were it not deterministic, make the comparison weaker). A replicate that is not
deterministic cannot match a stored digest by chance, so it can only produce a false "differs"
(owed), never a false carry. The optional `--self-check` runs the tree side twice, doubling the
run, only to name that cause.

    python3 assurance/measurement/measurement_replay.py plan    [selection] [--json]
    python3 assurance/measurement/measurement_replay.py run     [selection] [--shard I/N]
    python3 assurance/measurement/measurement_replay.py compare [--out DIR]
    python3 assurance/measurement/measurement_replay.py carry   [--out DIR] --author AUTHOR [--dry-run]

selection: `--record ID` (repeatable), `--all` (every active record; default: the records that
are not current), `--jobs J`, `--out DIR` (default `target/measurement-replay`), `--timings FILE`.
Each record is replayed at its own bounded probe length (`measurement_probe.bounded_k`).
`--replicates N` replays the shortest stored prefix of at least N instead, a diagnostic whose
matches carry nothing.

* `plan` prints the distinct earn commits, groups, tasks, build targets and a wall-clock
  estimate, and writes nothing. Only this tree is built (one Nix derivation covering every
  selected target, shared across shards through `ANTECEDENT_MEASUREMENT_BUILD_GROUPS`).
* `run` executes the selected tasks through the probe's runner (`measurement_probe.run_tasks`: same
  frozen decision context, smoke mode, the checkout's clean HEAD) and writes, per group, the
  replicate digests it observed to `DIR/<sha>/runs/<group>.json`, with the logs in
  `DIR/<sha>/logs/`. `--shard I/N` runs the I-th of N cost-balanced slices of the tasks, so the
  machine runs one slice at a time. Optional `--self-check` runs each task twice.
* `compare` classifies each record with `measurement_probe.compare`: `identical`, `differs`
  (owed: group, owner unit, first differing grid point and prefix), `missing` (no run covers it
  yet) or `refused` (not replayable here: earned on another platform, no stored prefix long
  enough, the run failed or was not at HEAD, or its replicates were not deterministic). It
  writes `comparison.json` and `owed.tsv`.
* `carry` writes, for each identical record replayed at its bounded length, the passing probe
  attestation (`measurement_probe.bind_passes`, `merge_results`, `render_attestations`). There is
  no judgment path: every other record stays owed.

The digests are bit-exact and platform dependent, so a record earned on another platform is
`refused` here and goes to the list for the machine that earned it.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

import measurement_probe as probe
from _repo import REPO_ROOT as ROOT

OUT_DIR = ROOT / "target" / "measurement-replay"
SCHEMA = 1
IDENTICAL, DIFFERS, MISSING, REFUSED = "identical", "differs", "missing", "refused"
VERDICTS = (IDENTICAL, DIFFERS, MISSING, REFUSED)
# Seconds of process start and test-binary load a task pays however few replicates it runs.
STARTUP_SECONDS = 5.0
# Seconds assumed for a task no recorded timing or pilot covers.
DEFAULT_TASK_SECONDS = 60.0


# --------------------------------------------------------------------------
# Selection: which replicates a record is replayed at.
# --------------------------------------------------------------------------


def replay_k(
    record: dict, replicates: int | None = None, bounded: bool = True
) -> tuple[int | None, str | None]:
    """The prefix length a record is replayed at and, when there is none, why not.

    The smallest stored prefix is 10 replicates (1 for an exact fixture, whose one stored
    comparison is the replay), so a request for fewer rounds up to it."""
    prefixes = probe.stored_prefixes(record)
    if not prefixes:
        return None, "no digests are stored with this measurement"
    if probe._exact_comparison(record):
        return (1, None) if prefixes == [1] else (None, "an exact fixture stores one comparison")
    if bounded or replicates is None:
        k = probe.bounded_k(record)
        if k is None:
            return None, "its margin needs more replicates than any stored prefix"
        return k, None
    k = next((p for p in prefixes if p >= max(replicates, 1)), None)
    if k is None:
        return None, f"no stored prefix of at least {replicates} replicates"
    return k, None


def points_of(record: dict) -> list[int]:
    """The grid points a record is measured at (`collect_coverage_records.measurement_points`)."""
    from collect_coverage_records import measurement_points

    return list(measurement_points(record))


def owner_unit(record: dict) -> str:
    """The unit the record's result belongs to, as `kind:id`."""
    unit = record.get("result_unit")
    if isinstance(unit, (list, tuple)) and len(unit) == 2:
        return f"{unit[0]}:{unit[1]}"
    return str(unit or "")


def earn_spans(records: list[dict]) -> dict[str, int]:
    """Earn commit -> number of records earned there. One carry span starts at each."""
    return dict(
        sorted(
            collections.Counter(str(r.get("measurement_sha")) for r in records).items(),
            key=lambda item: (-item[1], item[0]),
        )
    )


# --------------------------------------------------------------------------
# Plan: tasks, shards, estimate.
# --------------------------------------------------------------------------


def task_seconds(label: str, k: int, timings: dict[str, float]) -> tuple[float, bool]:
    """Estimated one-thread seconds of a task at `k` replicates and whether a recorded
    timing backs it. Timings are first-pass seconds at `first_nsim` replicates."""
    import measurement_groups

    full = timings.get(label)
    if full is None:
        return STARTUP_SECONDS + DEFAULT_TASK_SECONDS * k / measurement_groups.FIRST_NSIM, False
    return STARTUP_SECONDS + full * k / measurement_groups.FIRST_NSIM, True


def estimate_wall(
    tasks: list[dict], cores: int, timings: dict[str, float]
) -> dict[str, float | int]:
    """Machine seconds summed over the tasks, spread over `cores`. A task dict carries its
    `label`, grid `point` and replicate count `k`."""
    total, backed = 0.0, 0
    for task in tasks:
        label = f"{task['label']} [grid point {task['point']}]" if task["grid"] else task["label"]
        seconds, known = task_seconds(label, task["k"], timings)
        task["seconds"] = seconds
        total += seconds
        backed += 1 if known else 0
    return {
        "tasks": len(tasks),
        "timed_tasks": backed,
        "machine_seconds": total,
        "wall_seconds": total / max(cores, 1),
    }


def split_shards(tasks: list[dict], shards: int) -> list[list[dict]]:
    """`shards` slices balanced by estimated seconds (longest first onto the lightest slice),
    each in a stable order. The split depends on the task list alone, so every invocation of
    the same plan derives the same slices."""
    shards = max(shards, 1)
    slices: list[list[dict]] = [[] for _ in range(shards)]
    load = [0.0] * shards
    for task in sorted(
        tasks, key=lambda t: (-t.get("seconds", 0.0), t["group_index"], t["point"] or 0)
    ):
        lightest = min(range(shards), key=lambda i: (load[i], i))
        slices[lightest].append(task)
        load[lightest] += task.get("seconds", 0.0)
    for part in slices:
        part.sort(key=lambda t: (t["group_index"], t["point"] if t["point"] is not None else -1))
    return slices


def parse_shard(text: str | None) -> tuple[int, int]:
    """`I/N` (1-based) -> (I, N)."""
    if not text:
        return 1, 1
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise SystemExit(f"--shard wants I/N, got {text!r}") from None
    if not 1 <= index <= count:
        raise SystemExit(f"--shard {text}: want 1 <= I <= N")
    return index, count


def build_plan(
    records: list[dict],
    matches: dict[str, list[dict]],
    refused: dict[str, str],
    *,
    replicates: int | None = None,
    bounded: bool = True,
    points=None,
) -> dict:
    """The replay plan as plain data (it is written beside the runs and read by `compare`).

    `matches` maps a record id to the groups that measure it, each
    `{index, label, safe, grid, build_target}`; `points` (default `points_of`) gives the grid
    points a record is measured at; `refused` maps an id to why this host cannot
    replay it. A record with no replay length, or no group, is refused here."""
    entries: dict[str, dict] = {}
    for record in records:
        rid = str(record["id"])
        entry = {
            "earn": str(record.get("measurement_sha")),
            "owner": owner_unit(record),
            "test": str(record.get("test", "")),
            "k": None,
            "groups": [],
            "refused": None,
        }
        k, why = replay_k(record, replicates, bounded)
        groups = matches.get(rid, [])
        if rid in refused:
            entry["refused"] = refused[rid]
        elif k is None:
            entry["refused"] = why
        elif not groups:
            entry["refused"] = "no measurement group measures this record"
        else:
            entry["k"] = k
            entry["groups"] = [g["label"] for g in groups]
        entries[rid] = entry
    points = points or points_of
    group_info = {g["label"]: g for gs in matches.values() for g in gs}
    by_id = {str(r["id"]): r for r in records}
    tasks: dict[tuple[int, int | None], dict] = {}
    for rid, entry in entries.items():
        if entry["k"] is None:
            continue
        for label in entry["groups"]:
            info = group_info[label]
            for point in points(by_id[rid]):
                task = tasks.setdefault(
                    (info["index"], point),
                    {
                        "group_index": info["index"],
                        "label": label,
                        "safe": info["safe"],
                        "grid": info["grid"],
                        "point": point,
                        "k": entry["k"],
                        "build_target": list(info["build_target"]),
                    },
                )
                task["k"] = max(task["k"], entry["k"])
    return {
        "schema": SCHEMA,
        "replicates": replicates,
        "bounded": bounded,
        "records": entries,
        "tasks": [tasks[key] for key in sorted(tasks, key=lambda k: (k[0], -1 if k[1] is None else k[1]))],
    }


def plan_summary(plan: dict, cores: int, timings: dict[str, float], shards: int = 1) -> dict:
    """Counts and the wall-clock estimate of a plan, for `plan` and the head of `run`."""
    entries = plan["records"].values()
    live = [e for e in entries if e["k"] is not None]
    estimate = estimate_wall(plan["tasks"], cores, timings)
    targets = {tuple(t["build_target"]) for t in plan["tasks"]}
    slices = split_shards(plan["tasks"], shards)
    return {
        "records": len(plan["records"]),
        "replayable_records": len(live),
        "refused_records": len(plan["records"]) - len(live),
        "earn_commits": earn_spans([{"measurement_sha": e["earn"]} for e in entries]),
        "replayable_earn_commits": len({e["earn"] for e in live}),
        "groups": len({t["group_index"] for t in plan["tasks"]}),
        "build_targets": len(targets),
        "builds_at_tip": 1 if targets else 0,
        "builds_at_earn_commits": 0,
        "estimate": estimate,
        "shard_wall_seconds": [
            sum(t["seconds"] for t in part) / max(cores, 1) for part in slices
        ],
    }


def describe_plan(summary: dict) -> str:
    est = summary["estimate"]
    hours = est["wall_seconds"] / 3600.0
    lines = [
        f"records: {summary['records']} ({summary['replayable_records']} replayable here, "
        f"{summary['refused_records']} refused)",
        f"earn commits: {len(summary['earn_commits'])} distinct "
        f"({summary['replayable_earn_commits']} among the replayable records); "
        "each is one carry span ending at HEAD",
        f"groups: {summary['groups']}; tasks (group x grid point): {est['tasks']} "
        f"({est['timed_tasks']} with a recorded timing, the rest at {DEFAULT_TASK_SECONDS:.0f}s per "
        "full first pass)",
        f"builds: {summary['builds_at_tip']} at HEAD (one Nix derivation over "
        f"{summary['build_targets']} test target(s)), {summary['builds_at_earn_commits']} at earn "
        "commits (the earn run is the stored digest)",
        f"estimated replay: {est['machine_seconds'] / 3600.0:.1f} machine-hours, "
        f"~{hours:.1f} h wall on the available cores, excluding compilation",
    ]
    if len(summary["shard_wall_seconds"]) > 1:
        lines.append(
            "per shard: "
            + ", ".join(f"{s / 3600.0:.1f} h" for s in summary["shard_wall_seconds"])
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Run files and comparison.
# --------------------------------------------------------------------------


def run_file_data(
    sha: str,
    group: dict,
    stems: dict[int | None, dict],
    plan: dict,
    repeat: dict[int | None, dict] | None = None,
) -> dict:
    """What one group's run observed, as written to `runs/<group>.json`.

    `stems` maps a grid point to its run result (`status`, `observed`, `measured_at`,
    `construction_problems`, as `measurement_probe.run_tasks` returns them). `repeat` is the
    same for a second run of the same tasks, kept to show the digests are deterministic."""
    out = {
        "schema": SCHEMA,
        "sha": sha,
        "group": group["label"],
        "points": {},
    }
    for point, result in sorted(stems.items(), key=lambda kv: -1 if kv[0] is None else kv[0]):
        observed = {rid: digests for (rid, p), digests in result["observed"].items() if p == point}
        entry = {
            "status": result["status"],
            "measured_at": result["measured_at"],
            "observed": {rid: dict(sorted(d.items())) for rid, d in sorted(observed.items())},
            "construction_problems": {
                rid: text
                for (rid, p), text in result.get("construction_problems", {}).items()
                if p == point
            },
        }
        if repeat is not None:
            again = repeat.get(point)
            entry["repeat_identical"] = (
                again is not None
                and again["status"] == result["status"]
                and {k: v for k, v in again["observed"].items() if k[1] == point}
                == {k: v for k, v in result["observed"].items() if k[1] == point}
            )
        out["points"][str(point)] = entry
    return out


def load_runs(runs_dir: Path) -> dict[str, dict]:
    """Group label -> its run file."""
    runs = {}
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") == SCHEMA:
                runs[data["group"]] = data
    return runs


def classify_record(record: dict, entry: dict, runs: dict[str, dict], sha: str) -> dict:
    """The verdict of one record: `{verdict, k, detail, first_difference}`."""
    base = {"verdict": REFUSED, "k": entry["k"], "detail": "", "first_difference": None}
    if entry["k"] is None:
        return {**base, "detail": entry["refused"] or "not replayable"}
    rid = str(record["id"])
    observed: dict[int, dict[str, str]] = {}
    problems: list[str] = []
    missing: list[str] = []
    for label in entry["groups"]:
        run = runs.get(label)
        if run is None:
            missing.append(f"no run of {label}")
            continue
        for point in points_of(record):
            data = run["points"].get(str(point))
            if data is None:
                missing.append(f"{label}: no run at grid point {point}")
                continue
            if data["status"] != 0:
                return {**base, "detail": f"the run failed: {label} grid point {point}"}
            if data["measured_at"] != sha:
                return {**base, "detail": f"{label} grid point {point} ran at another commit"}
            if data.get("repeat_identical") is False:
                return {
                    **base,
                    "detail": f"not deterministic at a fixed seed: {label} grid point {point}",
                }
            if text := data["construction_problems"].get(rid):
                problems.append(text)
            seen = data["observed"].get(rid)
            if seen is not None:
                observed[point] = seen
    if missing and not observed:
        return {**base, "verdict": MISSING, "detail": "; ".join(missing)}
    # A point no run covers is missing, not different.
    gaps = {f"grid point {p}:" for p in points_of(record) if p not in observed}
    problems += [
        text
        for text in probe.compare(record, observed, entry["k"])
        if not (missing and any(text.startswith(gap) for gap in gaps))
    ]
    if problems:
        return {
            **base,
            "verdict": DIFFERS,
            "detail": "; ".join(problems),
            "first_difference": problems[0],
        }
    if missing:
        return {**base, "verdict": MISSING, "detail": "; ".join(missing)}
    return {**base, "verdict": IDENTICAL}


def compare_plan(plan: dict, records: list[dict], runs: dict[str, dict], sha: str) -> dict:
    """Every record's verdict, plus the group, owner unit and earn commit the owed list needs."""
    by_id = {str(r["id"]): r for r in records}
    rows = []
    for rid, entry in sorted(plan["records"].items()):
        record = by_id.get(rid)
        if record is None:
            result = {"verdict": REFUSED, "k": None, "detail": "record no longer exists", "first_difference": None}
        else:
            result = classify_record(record, entry, runs, sha)
        rows.append(
            {
                "id": rid,
                "groups": entry["groups"],
                "owner": entry["owner"],
                "earn": entry["earn"],
                **result,
            }
        )
    counts = collections.Counter(row["verdict"] for row in rows)
    return {
        "schema": SCHEMA,
        "sha": sha,
        "counts": {v: counts.get(v, 0) for v in VERDICTS},
        "records": rows,
    }


def owed_lines(comparison: dict) -> list[str]:
    """Tab-separated list for whoever runs full measurement: group, owner unit, record,
    verdict, first difference or reason."""
    out = ["group\towner_unit\trecord\tverdict\tfirst_difference_or_reason"]
    for row in comparison["records"]:
        if row["verdict"] == IDENTICAL:
            continue
        group = "; ".join(row["groups"]) or "-"
        detail = row["first_difference"] or row["detail"]
        out.append(f"{group}\t{row['owner']}\t{row['id']}\t{row['verdict']}\t{detail}")
    return out


# --------------------------------------------------------------------------
# Carry.
# --------------------------------------------------------------------------


def carry_plan(comparison: dict, records: list[dict]) -> tuple[list[dict], list[dict]]:
    """(attestations, refused): an identical record carries by a passing probe attestation only
    when the replay covered its own bounded probe length (`probe.bounded_k`). A shorter replay
    carries nothing; it stays owed."""
    by_id = {str(r["id"]): r for r in records}
    attest, short = [], []
    for row in comparison["records"]:
        record = by_id.get(row["id"])
        if row["verdict"] != IDENTICAL or record is None:
            continue
        need = probe.bounded_k(record)
        (attest if need is not None and row["k"] >= need else short).append(row)
    return attest, short


# --------------------------------------------------------------------------
# Command line.
# --------------------------------------------------------------------------


def _selection(args) -> list[dict]:
    import measurement_status as status

    if args.all and not args.record:
        return status.active_records(ROOT)
    return probe.select_records(args.record)


def _group_matches(records: list[dict]) -> tuple[dict[str, list[dict]], list[dict]]:
    """Record id -> the groups measuring it (as `build_plan` wants them), and the group list."""
    import measurement_groups

    groups = measurement_groups.gate_groups()
    probes = [probe.Probe(rec, 1) for rec in records]
    tasks, _ = probe.tasks_for(probes, groups)
    matches: dict[str, list[dict]] = collections.defaultdict(list)
    for task in tasks:
        info = {
            "index": task.group.index,
            "label": task.group.label,
            "safe": task.group.safe,
            "grid": bool(task.group.grid),
            "build_target": list(task.group.spec.build_target),
        }
        for rec in task.records:
            if info not in matches[str(rec["id"])]:
                matches[str(rec["id"])].append(info)
    return dict(matches), groups


def _build_plan_from_args(args) -> tuple[dict, list[dict], list]:
    records = _selection(args)
    local, foreign = probe.replayable(records)
    matches, groups = _group_matches(local)
    plan = build_plan(
        records, matches, foreign, replicates=args.replicates, bounded=args.replicates is None
    )
    return plan, records, groups


def load_timings(named: str | None) -> dict[str, float]:
    """First-pass seconds per task label: `--timings FILE`, else the runner's recorded and pilot
    timings (`measurement_groups.last_durations`), else the same file in the main checkout of
    this repository (read only)."""
    import measurement_groups

    if named:
        out = {}
        for line in Path(named).read_text(encoding="utf-8").splitlines():
            label, _, seconds = line.rpartition("\t")
            if label and not line.startswith("#"):
                out[label] = float(seconds)
        return out
    out = measurement_groups.last_durations()
    if not out:
        import subprocess

        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True, capture_output=True
        ).stdout.strip()
        other = (ROOT / common).resolve().parent / "target" / "measurement-timings.tsv"
        if other.is_file():
            return load_timings(str(other))
    return out


def _estimates(plan: dict, shards: int, timings: dict[str, float]) -> dict:
    return plan_summary(plan, os.cpu_count() or 1, timings, shards)


def _out_dir(args) -> Path:
    return Path(args.out) / probe.head_sha()


def cmd_plan(args) -> int:
    plan, _, _ = _build_plan_from_args(args)
    shards = parse_shard(args.shard)[1]
    summary = _estimates(plan, shards, load_timings(args.timings))
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    print(describe_plan(summary))
    print("earn commits (records each):")
    for earn, count in summary["earn_commits"].items():
        print(f"  {earn} {count}")
    return 0


def cmd_run(args) -> int:
    import measurement_decision as decision
    import measurement_family as family

    if probe.worktree_dirty():
        print("FAIL: the working tree is dirty; a replay compares a real commit. Commit first.")
        return 2
    plan, records, groups = _build_plan_from_args(args)
    index, count = parse_shard(args.shard)
    summary = _estimates(plan, count, load_timings(args.timings))
    print(describe_plan(summary))
    sha = probe.head_sha()
    out = Path(args.out) / sha
    mine = split_shards(plan["tasks"], count)[index - 1]
    done = {p.stem for p in (out / "runs").glob("*.json")}
    mine = [t for t in mine if t["safe"] not in done or args.force]
    if args.dry_run:
        for task in mine:
            print(f"# {task['label']} [grid point {task['point']}] k={task['k']}")
        return 0
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(
        json.dumps(plan, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    if not mine:
        print(f"shard {index}/{count}: nothing to run")
        return 0
    # One build for every shard: the shared group list names every planned target.
    os.environ["ANTECEDENT_MEASUREMENT_BUILD_GROUPS"] = json.dumps(
        sorted({t["label"] for t in plan["tasks"]})
    )
    by_index = {g.index: g for g in groups}
    run_tasks = [
        probe.Task(by_index[t["group_index"]], t["point"], t["k"]) for t in mine
    ]
    decision_json = decision.canonical_json(family.current_config(ROOT))
    specs = [g.spec for g in groups if g.spec is not None]
    log_dir = out / "logs"
    by_id = {str(r["id"]): r for r in records}
    for task in run_tasks:
        task.records = [
            by_id[rid]
            for rid, entry in plan["records"].items()
            if entry["k"] is not None
            and task.group.label in entry["groups"]
            and task.point in points_of(by_id[rid])
        ]
    print(f"== shard {index}/{count}: {len(run_tasks)} task(s) at {sha} ==", flush=True)
    results = probe.run_tasks(
        run_tasks, len(groups), args.jobs, decision_json, specs, log_dir=log_dir, clear=False
    )
    repeat = None
    if args.self_check:
        repeat = probe.run_tasks(
            run_tasks, len(groups), args.jobs, decision_json, specs,
            log_dir=out / "logs-repeat", clear=False,
        )
    if probe.head_sha() != sha or probe.worktree_dirty():
        print("FAIL: HEAD or the working tree changed during the replay; nothing was written.")
        return 2
    by_group: dict[int, dict[int | None, dict]] = collections.defaultdict(dict)
    again: dict[int, dict[int | None, dict]] = collections.defaultdict(dict)
    stems = {t.stem: t for t in run_tasks}
    for stem, result in results.items():
        by_group[stems[stem].group.index][stems[stem].point] = result
        if repeat is not None and stem in repeat:
            again[stems[stem].group.index][stems[stem].point] = repeat[stem]
    for gindex, points in by_group.items():
        group = by_index[gindex]
        data = run_file_data(
            sha,
            {"label": group.label},
            points,
            plan,
            again[gindex] if repeat is not None else None,
        )
        path = out / "runs" / f"{group.safe}.json"
        path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(by_group)} run file(s) under {out / 'runs'}")
    return 0


def cmd_compare(args) -> int:
    out = Path(args.out) / probe.head_sha()
    if not (out / "plan.json").is_file():
        print(f"FAIL: no plan at {out}; run `run` first", file=sys.stderr)
        return 2
    import measurement_status as status

    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    comparison = compare_plan(
        plan, status.active_records(ROOT), load_runs(out / "runs"), out.name
    )
    (out / "comparison.json").write_text(
        json.dumps(comparison, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out / "owed.tsv").write_text("\n".join(owed_lines(comparison)) + "\n", encoding="utf-8", newline="\n")
    print(
        ", ".join(f"{v}: {comparison['counts'][v]}" for v in VERDICTS)
        + f"; wrote {out / 'comparison.json'} and {out / 'owed.tsv'}"
    )
    return 0


def cmd_carry(args) -> int:
    import measurement_status as status

    sha = probe.head_sha()
    out = Path(args.out) / sha
    path = out / "comparison.json"
    if not path.is_file():
        print(f"FAIL: no comparison at {path}; run `compare` first", file=sys.stderr)
        return 2
    if probe.worktree_dirty():
        print("FAIL: the working tree is dirty; a carry attests a real commit. Commit first.")
        return 2
    comparison = json.loads(path.read_text(encoding="utf-8"))
    if comparison["sha"] != sha:
        print("FAIL: the comparison was made at another commit", file=sys.stderr)
        return 2
    records = status.active_records(ROOT)
    attest, short = carry_plan(comparison, records)
    print(
        f"{len(attest)} record(s) carry by probe attestation; {len(short)} identical record(s) "
        "were replayed shorter than their bounded length and stay owed"
    )
    if args.dry_run:
        return 0
    by_id = {str(r["id"]): r for r in records}
    failed = len(short)
    if attest:
        failed += _write_attestations(attest, by_id, sha, out / "logs")
    return 1 if failed else 0


def _write_attestations(rows: list[dict], by_id: dict, sha: str, log_dir: Path) -> int:
    import measurement_groups
    import measurement_status as status

    fp = status.tree_fingerprinter()
    chosen = [by_id[row["id"]] for row in rows]
    fingerprints = status.identity_fingerprints(chosen, fp)
    passes = []
    for row in rows:
        fingerprint = fingerprints.get(row["id"])
        if not fingerprint:
            print(f"  owed: {row['id']}: no computable fingerprint", file=sys.stderr)
            continue
        passes.append(
            {
                "record_id": row["id"],
                "measurement_sha": by_id[row["id"]]["measurement_sha"],
                "sha": sha,
                "fingerprint": fingerprint,
                "k": row["k"],
                "bound": probe.RULE_OF_THREE / row["k"],
                "result": "pass",
            }
        )
    specs = [g.spec for g in measurement_groups.gate_groups() if g.spec is not None]
    probe.bind_passes(passes, by_id, sha, fp, specs, log_dir)
    existing = (
        probe.load_toml(probe.ATTESTATIONS).get("attestation", [])
        if probe.ATTESTATIONS.is_file()
        else []
    )
    probe.ATTESTATIONS.write_text(
        probe.render_attestations(probe.merge_results(existing, passes)),
        encoding="utf-8",
        newline="\n",
    )
    print(f"  attested: {len(passes)} record(s)")
    return len(rows) - len(passes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "compare", "carry"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=str(OUT_DIR))
        p.add_argument("--record", action="append", default=[])
        p.add_argument("--all", action="store_true", help="every active record, not only the owed")
        p.add_argument(
            "--replicates",
            type=int,
            default=None,
            help="replay the shortest stored prefix of at least N instead of each record's bounded length (a diagnostic: such a replay carries nothing)",
        )
        p.add_argument("--timings", help="label<TAB>first-pass-seconds file (default: target/measurement-timings.tsv here or in the main checkout)")
        p.add_argument("--jobs", type=int, default=2)
        p.add_argument("--shard", help="I/N: run or plan the I-th of N balanced slices")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--json", action="store_true")
        p.add_argument("--self-check", action="store_true", help="run the tasks twice and flag a difference")
        p.add_argument("--force", action="store_true", help="re-run groups that already have a run file")
        p.add_argument("--author", default="")
    args = parser.parse_args(argv)
    if args.command == "carry" and not args.author.strip():
        parser.error("carry needs --author")
    handlers = {"plan": cmd_plan, "run": cmd_run, "compare": cmd_compare, "carry": cmd_carry}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
