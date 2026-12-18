#!/usr/bin/env python3
"""Repeatable build benchmarks: what a distribution build costs and what an edit makes a contributor wait for.

Subcommands
  scenarios   list workloads and scenarios from build_scenarios.toml
  run         N equivalent runs of one workload under one scenario and cache state;
              appends one JSON object per run to a results file
              --alternate WORKLOAD (warm only) runs another workload untimed in the same target
              dir before the warm-up and every timed run, measuring the cost of switching
              lanes; results group by it
  summarize   per (workload, scenario, cache, alternate): n, median, min, max, spread and median
              absolute deviation of wall, cpu, peak RSS, rebuilt units and critical path
  compare     BASE against HEAD results: is each difference a meaningful gain or regression
  restore     put back the files a crashed run left edited (reads the backup file)

Cache states
  cold        the target dir is deleted before every run
  deps-warm   after one untimed warm-up build, every run first removes the outputs of
              every workspace member (`cargo clean -p`), so third-party crates stay built
  warm        after one untimed warm-up build, every run follows the scenario's edit
              (variant k on top of the state run k-1 left; every run is a real change)

Per-unit data comes from a RUSTC_WRAPPER (rustc_timing_wrapper.py) that logs each real
compile. Every run of a session, warm-ups included, uses it, so fingerprints agree.
Rebuilt units are the logged compiles. The critical path is the longest chain, by
summed unit duration, through units linked by `--extern`. Rustc pipelines: a dependent
may start once its dependency's metadata exists, before the dependency finishes, so the
chain is an approximation (an upper estimate of the dependency-bound time). Build
script executions are not rustc invocations and add no edge. Durations of different
units are never added together except along that chain; wall time is the elapsed time.

Meaningful difference (compare). Let m_b, m_h be the base and head medians, and spread
the group's (max - min) / median. A difference is meaningful only when both sides have at
least 3 runs and |m_h - m_b| / m_b > max(3%, spread_b, spread_h): it must exceed the
larger of the two groups' own relative ranges and never less than 3%. The verdict is a
gain when the head median is lower, a regression when higher, else within noise. Every
metric is lower-is-better. Groups with different host, toolchain or jobs are not compared.

The driver edits source files for the edit scenarios and restores every one when it
finishes, including on an exception, SIGINT or SIGTERM. Originals are also kept in a
backup file beside the results file. It refuses to start when a file the scenario edits
has uncommitted changes.
"""

from __future__ import annotations

import argparse
import difflib
import glob as globlib
import json
import os
import platform
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_CONFIG = HERE / "build_scenarios.toml"
WRAPPER = HERE / "rustc_timing_wrapper.py"
CACHES = ("cold", "deps-warm", "warm")
MIN_RELATIVE_CHANGE = 0.03
MIN_RUNS = 3
SCHEMA = 1
# Fields that must agree among the runs of one group.
IDENTITY_FIELDS = ("commit", "toolchain", "host", "features", "profile", "jobs", "env")
# Fields that must agree between base and head: the machine and the compiler.
COMPARE_FIELDS = ("host", "toolchain", "jobs")
METRICS = (
    ("wall_s", "wall s"),
    ("cpu_s", "cpu s"),
    ("peak_rss_bytes", "peak RSS bytes"),
    ("rebuilt_count", "rebuilt units"),
    ("critical_path_s", "critical path s"),
)
INHERITED_ENV = (
    "CARGO_INCREMENTAL",
    "CARGO_BUILD_JOBS",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
    "RUSTC_WORKSPACE_WRAPPER",
    "PYO3_PYTHON",
    "MACOSX_DEPLOYMENT_TARGET",
)


class BenchError(Exception):
    """A refusal or a failed precondition; the message says what to do."""


# ---------------------------------------------------------------- configuration


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


# ---------------------------------------------------------------- edits


def find_anchor_line(text: str, anchor: str) -> int:
    """Index of the one line containing the anchor; the anchor must occur exactly once."""
    if text.count(anchor) != 1:
        raise BenchError(f"anchor must occur exactly once, found {text.count(anchor)}: {anchor!r}")
    return text.count("\n", 0, text.index(anchor))


def apply_edit(text: str, edit: dict, n: int) -> str:
    """The text after variant `n` of an edit; `text` is always the original."""
    anchor, line = edit["anchor"], edit["template"].format(n=n)
    if "{n}" not in edit["template"]:
        raise BenchError("an edit template must contain {n}")
    index = find_anchor_line(text, anchor)
    if edit["mode"] == "replace":
        return text.replace(anchor, line, 1)
    if edit["mode"] == "insert_after":
        lines = text.split("\n")
        indent = re.match(r"\s*", lines[index]).group(0) + "    "
        lines.insert(index + 1, indent + line)
        return "\n".join(lines)
    raise BenchError(f"unknown edit mode {edit['mode']!r}")


def unified_patch(path: str, old: str, new: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            f"a/{path}",
            f"b/{path}",
        )
    )


class EditSession:
    """Edits one file in place and restores it however the process ends."""

    def __init__(self, root: Path, edit: dict | None, backup: Path):
        self.root, self.edit, self.backup = root, edit, backup
        self.original: str | None = None
        self.path = root / edit["file"] if edit else None
        self._previous: dict = {}

    def __enter__(self) -> "EditSession":
        if self.edit is None:
            return self
        if self.backup.exists():
            raise BenchError(
                f"{self.backup} exists: a previous run did not restore its edit; "
                f"run `build_bench.py restore {self.backup}` first"
            )
        self.original = self.path.read_text(encoding="utf-8")
        find_anchor_line(self.original, self.edit["anchor"])
        self.backup.write_text(json.dumps({str(self.path): self.original}), encoding="utf-8")
        for number in (signal.SIGINT, signal.SIGTERM):
            self._previous[number] = signal.signal(number, self._on_signal)
        return self

    def _on_signal(self, number, frame):
        self.restore()
        raise SystemExit(128 + number)

    def apply(self, n: int) -> str:
        """Write variant `n`; returns its unified patch."""
        updated = apply_edit(self.original, self.edit, n)
        self.path.write_text(updated, encoding="utf-8")
        return unified_patch(self.edit["file"], self.original, updated)

    def restore(self) -> None:
        if self.original is not None and self.path is not None:
            self.path.write_text(self.original, encoding="utf-8")
            self.original = None
            self.backup.unlink(missing_ok=True)

    def __exit__(self, kind, error, trace) -> None:
        self.restore()
        for number, handler in self._previous.items():
            signal.signal(number, handler)


def restore_from_backup(backup: Path) -> list[str]:
    saved = json.loads(backup.read_text(encoding="utf-8"))
    for name, text in saved.items():
        Path(name).write_text(text, encoding="utf-8")
    backup.unlink()
    return sorted(saved)


# ---------------------------------------------------------------- measurement helpers


def normalize_maxrss(value: int, system: str | None = None) -> int:
    """ru_maxrss in bytes: macOS reports bytes, Linux and the BSDs kibibytes."""
    return int(value) if (system or sys.platform) == "darwin" else int(value) * 1024


UNIT_FILE = re.compile(r"^(?:lib)?(.+)-([0-9a-f]{16})\.(?:rlib|rmeta|so|dylib|dll)$")


def unit_key(invocation: dict) -> str:
    return f"{invocation['crate']}{invocation.get('extra', '')}"


def dependency_keys(invocation: dict) -> list[str]:
    """Unit keys of the crates a compile linked, from the file names of its --extern paths."""
    keys = []
    for item in invocation.get("externs", []):
        match = UNIT_FILE.match(os.path.basename(item.get("path", "")))
        if match:
            keys.append(f"{match.group(1)}-{match.group(2)}")
    return keys


def unit_label(invocation: dict) -> str:
    types = "+".join(invocation.get("types", [])) or "bin"
    return f"{invocation['crate']}:{types}"


def critical_path(invocations: list[dict]) -> tuple[float, list[str]]:
    """The chain that bounds the run's end, and its span in seconds.

    Starting from the unit that finished last, each step goes to the in-run --extern
    dependency that finished latest: the one the unit waited on longest. Cargo pipelines
    a dependent once its dependencies' metadata is ready, before they finish, so summing
    unit durations along a chain would exceed the wall time. The span (end of the last
    unit minus start of the first unit in the chain) never does. Edges exist only to
    units compiled in the same run. Returns (span, labels from the earliest unit to the
    last)."""
    units = {unit_key(i): i for i in invocations}
    if not units:
        return 0.0, []
    key = max(units, key=lambda k: units[k]["end"])
    last_end = units[key]["end"]
    chain: list[str] = []
    seen: set[str] = set()
    while key is not None and key not in seen:  # a malformed log never loops
        seen.add(key)
        invocation = units[key]
        chain.append(unit_label(invocation))
        first_start = invocation["start"]
        deps = [d for d in dependency_keys(invocation) if d in units and d != key and d not in seen]
        key = max(deps, key=lambda d: units[d]["end"]) if deps else None
    return max(0.0, last_end - first_start), list(reversed(chain))


def read_invocations(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_measured(argv: list[str], cwd: str, result: Path) -> None:
    """Run argv in a fresh process and write its wall, cpu and peak RSS (children only)."""
    started = time.monotonic()
    try:
        status = subprocess.run(argv, cwd=cwd).returncode
    except OSError as error:
        print(f"cannot run {argv[0]}: {error}", file=sys.stderr)
        status = 127
    wall = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.write_text(
        json.dumps(
            {
                "exit_status": status,
                "wall_s": wall,
                "user_s": usage.ru_utime,
                "sys_s": usage.ru_stime,
                "cpu_s": usage.ru_utime + usage.ru_stime,
                "peak_rss_bytes": normalize_maxrss(usage.ru_maxrss),
            }
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------- environment facts


def _output(argv: list[str], cwd: Path | None = None) -> str:
    try:
        done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    except OSError:
        return ""
    return done.stdout.strip()


def host_info() -> dict:
    brand, memory = "", 0
    if sys.platform == "darwin":
        brand = _output(["sysctl", "-n", "machdep.cpu.brand_string"])
        memory = int(_output(["sysctl", "-n", "hw.memsize"]) or 0)
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    brand = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    memory = int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": brand,
        "logical_cpus": os.cpu_count(),
        "memory_bytes": memory,
    }


def toolchain_info(root: Path) -> dict:
    return {"rustc": _output(["rustc", "-vV"], root), "cargo": _output(["cargo", "-V"], root)}


def git_state(root: Path, files: list[str]) -> tuple[str, bool, list[str]]:
    """(commit, tree clean, dirty files among `files`)."""
    commit = _output(["git", "rev-parse", "HEAD"], root)
    dirty = _output(["git", "status", "--porcelain", "-uno"], root)
    watched = _output(["git", "status", "--porcelain", "--", *files], root) if files else ""
    return commit, dirty == "", [line for line in watched.splitlines() if line]


def workspace_members(root: Path) -> list[str]:
    meta = json.loads(
        _output(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], root)
    )
    return sorted(package["name"] for package in meta["packages"])


def dir_size_of_globs(target_dir: Path, artifact: dict, since: float) -> int:
    total = 0
    for pattern in artifact["globs"]:
        for name in globlib.glob(str(target_dir / pattern)):
            path = Path(name)
            if not path.is_file():
                continue
            if artifact.get("mode") == "new_executables":
                if path.suffix or not os.access(path, os.X_OK) or path.stat().st_mtime < since:
                    continue
            total += path.stat().st_size
    return total


# ---------------------------------------------------------------- run


def check_target_dir(root: Path, target_dir: Path) -> None:
    resolved = target_dir.resolve()
    forbidden = {Path("/"), Path.home().resolve(), root.resolve()}
    if resolved in forbidden or resolved in root.resolve().parents:
        raise BenchError(f"refusing to use {resolved} as a build target dir")


def substitute(value, target_dir: Path):
    if isinstance(value, str):
        return value.replace("{target_dir}", str(target_dir))
    if isinstance(value, list):
        return [substitute(item, target_dir) for item in value]
    return value


def workload_environment(workload: dict, target_dir: Path, jobs: int | None, log: Path) -> dict:
    env = dict(os.environ)
    for name in workload.get("env_unset", []):
        env.pop(name, None)
    env.pop("CARGO_BUILD_RUSTC_WRAPPER", None)
    for name, value in workload.get("env", {}).items():
        env[name] = substitute(value, target_dir)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["RUSTC_WRAPPER"] = str(WRAPPER)
    env["BUILD_BENCH_LOG"] = str(log)
    if jobs:
        env["CARGO_BUILD_JOBS"] = str(jobs)
    return env


def recorded_environment(workload: dict, jobs: int | None) -> dict:
    declared = {k: v for k, v in workload.get("env", {}).items()}
    inherited = {
        name: os.environ[name]
        for name in INHERITED_ENV
        if name in os.environ and name not in declared
    }
    if jobs:
        inherited.pop("CARGO_BUILD_JOBS", None)
    for name in os.environ:
        if name.startswith("CARGO_PROFILE_") and name not in declared:
            inherited[name] = os.environ[name]
    return {"declared": declared, "inherited": dict(sorted(inherited.items()))}


class Session:
    """One invocation of `run`: fixed facts plus the per-run machinery."""

    def __init__(self, args, config: dict):
        self.root = REPO_ROOT
        self.args = args
        self.workload_name, self.scenario_name = args.workload, args.scenario
        workloads, scenarios = config.get("workloads", {}), config.get("scenarios", {})
        if self.workload_name not in workloads:
            raise BenchError(f"unknown workload {self.workload_name!r}; see `scenarios`")
        if self.scenario_name not in scenarios:
            raise BenchError(f"unknown scenario {self.scenario_name!r}; see `scenarios`")
        self.workload, self.scenario = workloads[self.workload_name], scenarios[self.scenario_name]
        if not self.workload.get("enabled", True) and not args.allow_disabled:
            raise BenchError(f"workload {self.workload_name} is disabled; see its comment in the config")
        if self.workload.get("caches") and args.cache not in self.workload["caches"]:
            raise BenchError(f"workload {self.workload_name} supports caches {self.workload['caches']}")
        self.edit = self.scenario if "file" in self.scenario else None
        if self.edit and args.cache != "warm":
            raise BenchError("edit scenarios run only with --cache warm; use `noop` for cold and deps-warm")
        self.alternate_name = getattr(args, "alternate", None)
        if self.alternate_name:
            if args.cache != "warm":
                raise BenchError("--alternate measures lane switching and needs --cache warm")
            if self.alternate_name not in workloads:
                raise BenchError(f"unknown alternate workload {self.alternate_name!r}; see `scenarios`")
            self.alternate = workloads[self.alternate_name]
            if not self.alternate.get("enabled", True) and not args.allow_disabled:
                raise BenchError(f"alternate workload {self.alternate_name} is disabled")
        self.target_dir = Path(args.target_dir).resolve()
        check_target_dir(self.root, self.target_dir)
        self.out = Path(args.out).resolve()
        # Raw per-invocation logs are scratch: every unit's duration is kept in the record.
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        self.logs = self.out.parent / f"{self.out.stem}.logs" / f"{args.workload}-{args.scenario}-{args.cache}-{stamp}"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.cwd = str(self.root / self.workload.get("cwd", "."))
        watched = [self.edit["file"]] if self.edit else []
        self.commit, self.tree_clean, dirty = git_state(self.root, watched)
        if dirty:
            raise BenchError(f"uncommitted changes to a file the scenario edits: {dirty}")
        self.host, self.toolchain = host_info(), toolchain_info(self.root)

    def run_alternate(self, tag: str) -> bool:
        """The other lane, untimed and unrecorded, in the same target dir."""
        if not self.alternate_name:
            return True
        print(f"alternate workload {self.alternate_name} (untimed)", flush=True)
        return self.execute(f"alternate-{tag}", self.alternate)["exit_status"] == 0

    def execute(self, tag: str, workload: dict | None = None) -> dict:
        """One workload execution under the wrapper; returns measurements and unit log."""
        workload = workload or self.workload
        argv = substitute(workload["argv"], self.target_dir)
        cwd = str(self.root / workload.get("cwd", "."))
        log = self.logs / f"{tag}.jsonl"
        for name in workload.get("pre_clean", []):
            shutil.rmtree(self.target_dir / name, ignore_errors=True)
        env = workload_environment(workload, self.target_dir, self.args.jobs, log)
        self.target_dir.mkdir(parents=True, exist_ok=True)
        result = self.logs / f"{tag}.result.json"
        started = time.time()
        helper = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "_exec", "--result", str(result),
             "--cwd", cwd, "--", *argv],
            env=env,
            start_new_session=True,
        )
        try:
            helper.wait()
        except BaseException:
            os.killpg(helper.pid, signal.SIGTERM)
            helper.wait()
            raise
        measured = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {
            "exit_status": 1, "wall_s": 0.0, "cpu_s": 0.0, "user_s": 0.0, "sys_s": 0.0, "peak_rss_bytes": 0,
        }
        measured["units"] = read_invocations(log)
        measured["started_epoch"] = started
        return measured

    def prepare(self, cache: str) -> None:
        if cache == "cold":
            shutil.rmtree(self.target_dir, ignore_errors=True)
        elif cache == "deps-warm":
            members = workspace_members(self.root)
            argv = ["cargo", "clean"]
            for member in members:
                argv += ["-p", member]
            argv += self.workload.get("clean_args", [])
            env = dict(os.environ, CARGO_TARGET_DIR=str(self.target_dir))
            subprocess.run(argv, cwd=self.root, env=env, check=True)

    def record(self, measured: dict, run: int, warmup: bool, patch: str) -> dict:
        units = measured.pop("units")
        seconds, chain = critical_path(units)
        durations = sorted(
            ((u["end"] - u["start"], unit_label(u)) for u in units), reverse=True
        )
        root = str(self.root)
        external = sorted(
            {unit_label(u) for u in units if not u.get("manifest_dir", "").startswith(root)}
        )
        sizes = {
            artifact["name"]: dir_size_of_globs(self.target_dir, artifact, measured["started_epoch"])
            for artifact in self.workload.get("artifacts", [])
        }
        return {
            "schema": SCHEMA,
            "warmup": warmup,
            "scenario": self.scenario_name,
            "workload": self.workload_name,
            "cache": self.args.cache,
            "alternate": self.alternate_name or "",
            "run": run,
            "patch": patch,
            "commit": self.commit,
            "tree_clean": self.tree_clean,
            "host": self.host,
            "toolchain": self.toolchain,
            "features": self.workload.get("features", ""),
            "profile": self.workload.get("profile", ""),
            "jobs": self.args.jobs,
            "env": recorded_environment(self.workload, self.args.jobs),
            "argv": self.workload["argv"],
            "started_epoch": measured["started_epoch"],
            "exit_status": measured["exit_status"],
            "wall_s": measured.get("wall_s"),
            "cpu_s": measured.get("cpu_s"),
            "user_s": measured.get("user_s"),
            "sys_s": measured.get("sys_s"),
            "peak_rss_bytes": measured.get("peak_rss_bytes"),
            "rebuilt_count": len(units),
            "rebuilt_units": sorted(unit_label(u) for u in units),
            "external_rebuilt": external,
            "critical_path_s": seconds,
            "critical_path": chain,
            "unit_seconds": [[label, round(sec, 3)] for sec, label in durations],
            "top_units": [
                {"unit": label, "seconds": round(duration, 3)} for duration, label in durations[:15]
            ],
            "artifacts": sizes,
        }


def append_record(out: Path, record: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def command_run(args, config: dict) -> int:
    session = Session(args, config)
    backup = session.out.with_name(session.out.name + ".edit-backup.json")
    failed = 0
    try:
        with EditSession(session.root, session.edit, backup) as edits:
            if args.cache != "cold":
                if not session.run_alternate("warmup"):
                    print("alternate workload failed", file=sys.stderr)
                    return 1
                print("warm-up build (untimed)", flush=True)
                warm = session.record(session.execute("warmup"), 0, True, "")
                append_record(session.out, warm)
                if warm["exit_status"] != 0:
                    print("warm-up build failed", file=sys.stderr)
                    return 1
            for run in range(1, args.repeat + 1):
                session.prepare(args.cache)
                if not session.run_alternate(f"run{run}"):
                    print("alternate workload failed", file=sys.stderr)
                    failed = 1
                    break
                patch = edits.apply(run) if session.edit else ""
                record = session.record(session.execute(f"run{run}"), run, False, patch)
                append_record(session.out, record)
                print(
                    f"run {run}/{args.repeat}: wall {record['wall_s']:.1f}s cpu {record['cpu_s']:.1f}s "
                    f"units {record['rebuilt_count']} critical path {record['critical_path_s']:.1f}s "
                    f"exit {record['exit_status']}",
                    flush=True,
                )
                if args.cache == "deps-warm" and record["external_rebuilt"]:
                    print(f"note: third-party units rebuilt: {record['external_rebuilt'][:5]}", file=sys.stderr)
                if record["exit_status"] != 0:
                    failed = record["exit_status"]
                    break
    finally:
        shutil.rmtree(session.logs, ignore_errors=True)
    return 1 if failed else 0


# ---------------------------------------------------------------- statistics


def median(values: list[float]) -> float:
    return statistics.median(values)


def mad(values: list[float]) -> float:
    centre = median(values)
    return median([abs(v - centre) for v in values])


def spread(values: list[float]) -> float:
    centre = median(values)
    return (max(values) - min(values)) / centre if centre else 0.0


def describe(values: list[float]) -> dict:
    return {
        "n": len(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "spread": spread(values),
        "mad": mad(values),
    }


def load_records(paths: list[str]) -> list[dict]:
    records = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def group_key(record: dict) -> tuple[str, str, str, str]:
    """Runs that alternate with another workload are a different measurement."""
    return record["workload"], record["scenario"], record["cache"], record.get("alternate") or ""


def label_of(key: tuple) -> str:
    workload, scenario, cache, alternate = key
    base = f"{workload}/{scenario}/{cache}"
    return f"{base} (after {alternate})" if alternate else base


def counted(records: list[dict]) -> list[dict]:
    """Timed, successful runs; warm-ups and failures are not measurements."""
    return [r for r in records if not r.get("warmup") and r.get("exit_status") == 0]


def check_consistent(key: tuple, records: list[dict], fields=IDENTITY_FIELDS) -> None:
    for field in fields:
        values = {json.dumps(r.get(field), sort_keys=True) for r in records}
        if len(values) > 1:
            raise BenchError(
                f"group {label_of(key)} mixes runs that differ in {field}; "
                "summarize them separately"
            )


def grouped(records: list[dict]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for record in counted(records):
        groups.setdefault(group_key(record), []).append(record)
    for key, members in groups.items():
        check_consistent(key, members)
    return groups


def summarize_group(members: list[dict]) -> dict:
    out = {name: describe([m[name] for m in members]) for name, _ in METRICS}
    totals: dict[str, list[float]] = {}
    for member in members:
        for item in member.get("top_units", []):
            totals.setdefault(item["unit"], []).append(item["seconds"])
    ranked = sorted(((median(v), k) for k, v in totals.items()), reverse=True)
    out["top_units"] = [{"unit": k, "median_s": round(v, 3)} for v, k in ranked[:5]]
    out["artifacts"] = {
        name: median([m["artifacts"][name] for m in members if name in m.get("artifacts", {})])
        for name in members[0].get("artifacts", {})
    }
    return out


def fmt(name: str, value: float) -> str:
    if name == "peak_rss_bytes":
        return f"{value / 2**20:.0f} MiB"
    if name == "rebuilt_count":
        return f"{value:g}"
    return f"{value:.2f}"


def render_summary(groups: dict[tuple, list[dict]], markdown: bool) -> str:
    lines = []
    if markdown:
        lines += [
            "| workload | scenario | cache | alternate | metric | n | median | min | max | spread | MAD |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for key in sorted(groups):
        summary = summarize_group(groups[key])
        for name, label in METRICS:
            d = summary[name]
            cells = [fmt(name, d["median"]), fmt(name, d["min"]), fmt(name, d["max"]),
                     f"{d['spread']:.1%}", fmt(name, d["mad"])]
            if markdown:
                lines.append(f"| {' | '.join(part or '-' for part in key)} | {label} | {d['n']} | " + " | ".join(cells) + " |")
            else:
                lines.append(f"{label_of(key)}  {label}: n={d['n']} median {cells[0]} min {cells[1]} "
                             f"max {cells[2]} spread {cells[3]} MAD {cells[4]}")
        tops = ", ".join(f"{t['unit']} {t['median_s']}s" for t in summary["top_units"])
        if tops:
            lines.append(("" if markdown else "  ") + f"top units for {label_of(key)}: {tops}")
    return "\n".join(lines)


def meaningful(base: list[float], head: list[float]) -> tuple[str, float, float]:
    """(verdict, relative change, threshold) by the documented rule."""
    mb, mh = median(base), median(head)
    threshold = max(MIN_RELATIVE_CHANGE, spread(base), spread(head))
    change = (mh - mb) / mb if mb else 0.0
    if len(base) < MIN_RUNS or len(head) < MIN_RUNS:
        return "insufficient runs", change, threshold
    if abs(change) <= threshold:
        return "within noise", change, threshold
    return ("regression" if change > 0 else "gain"), change, threshold


def compare_groups(base: list[dict], head: list[dict]) -> list[dict]:
    base_groups, head_groups = grouped(base), grouped(head)
    rows = []
    for key in sorted(set(base_groups) & set(head_groups)):
        b, h = base_groups[key], head_groups[key]
        check_consistent(key, b + h, COMPARE_FIELDS)
        notes = [
            f for f in ("features", "profile")
            if b[0].get(f) != h[0].get(f)
        ]
        for name, label in METRICS:
            verdict, change, threshold = meaningful([r[name] for r in b], [r[name] for r in h])
            rows.append({
                "group": key, "metric": name, "label": label, "base": median([r[name] for r in b]),
                "head": median([r[name] for r in h]), "change": change, "threshold": threshold,
                "verdict": verdict, "n_base": len(b), "n_head": len(h),
                "note": ("configuration differs: " + ", ".join(notes)) if notes else "",
            })
    return rows


def render_compare(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        lines.append(
            f"{label_of(r['group'])}  {r['label']}: base {fmt(r['metric'], r['base'])} -> "
            f"head {fmt(r['metric'], r['head'])} ({r['change']:+.1%}, threshold {r['threshold']:.1%}, "
            f"n {r['n_base']}/{r['n_head']}) {r['verdict']}" + (f" [{r['note']}]" if r["note"] else "")
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- command line


# ---------------------------------------------------------------- inventory


def member_dirs(root: Path) -> dict[str, str]:
    """Workspace member name -> its directory relative to the root, from `cargo metadata`."""
    data = json.loads(_output(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], root))
    return {
        package["name"]: str(Path(package["manifest_path"]).parent.relative_to(root))
        for package in data["packages"]
    }


def owner_of(path: str, members: dict[str, str]) -> str:
    """The member whose directory is the longest prefix of `path`."""
    best = ""
    for name, directory in members.items():
        if (path == directory or path.startswith(directory.rstrip("/") + "/")) and len(
            directory
        ) > len(members.get(best, "")):
            best = name
    return best


def rust_input(path: str, directory: str) -> bool:
    """A file Cargo compiles for the member: its sources, data, build script or manifest."""
    rest = path[len(directory.rstrip("/")) + 1:]
    return rest in ("Cargo.toml", "build.rs") or rest.startswith(("src/", "data/"))


def commit_paths(root: Path, since: str) -> list[set[str]]:
    log = _output(["git", "log", f"--since={since}", "--no-merges", "--name-only", "--format=tformat:@@"], root)
    commits: list[set[str]] = []
    for line in log.splitlines():
        if line == "@@":
            commits.append(set())
        elif line.strip() and commits:
            commits[-1].add(line.strip())
    return commits


def edit_frequency(commits: list[set[str]], members: dict[str, str], edit_file: str) -> tuple[str, int]:
    """What the scenario stands for and how many commits made such an edit: a generated data
    file counts the commits that changed it; a source edit counts the commits that changed a
    Rust input of the member owning it."""
    owner = owner_of(edit_file, members)
    if "/data/" in edit_file:
        return edit_file, sum(edit_file in paths for paths in commits)
    directory = members.get(owner, "")
    return owner, sum(any(owner_of(p, members) == owner and rust_input(p, directory) for p in paths)
                      for paths in commits)


def unit_seconds_of(record: dict) -> dict[str, float]:
    pairs = record.get("unit_seconds") or [[u["unit"], u["seconds"]] for u in record.get("top_units", [])]
    seconds: dict[str, float] = {}
    for label, value in pairs:
        seconds[label] = max(seconds.get(label, 0.0), value)
    return seconds


def median_run(members: list[dict]) -> dict:
    ordered = sorted(members, key=lambda r: r["wall_s"])
    return ordered[(len(ordered) - 1) // 2]


def render_inventory(groups: dict[tuple, list[dict]], config: dict, commits: list[set[str]],
                     members: dict[str, str], since: str) -> str:
    """Per measurement: the critical path and the largest rebuilds of its median run; then
    each edit scenario's measured cost weighted by how often its owning member changes."""
    lines = ["## Critical path and largest rebuilds", ""]
    lines += ["Each row is the run with the median wall time. Unit times overlap and do not add up.", ""]
    lines += ["| measurement | wall s | rebuilt | critical path (unit s) | largest rebuilds (s) |",
              "| --- | --- | --- | --- | --- |"]
    for key in sorted(groups):
        run = median_run(groups[key])
        seconds = unit_seconds_of(run)
        chain = " > ".join(
            f"{unit} {seconds[unit]:.0f}" if unit in seconds else unit for unit in run["critical_path"]
        ) or "none"
        largest = ", ".join(f"{u} {s:.0f}" for s, u in sorted(((s, u) for u, s in seconds.items()), reverse=True)[:4])
        lines.append(
            f"| {label_of(key)} | {median([m['wall_s'] for m in groups[key]]):.1f} | "
            f"{run['rebuilt_count']} | {chain} | {largest or 'none'} |"
        )
    lines += ["", f"## Edit cost weighted by edit frequency (commits since {since})", ""]
    lines += ["| scenario | edits counted | commits | measurement | median wall s | wall h over those commits |",
              "| --- | --- | --- | --- | --- | --- |"]
    weighted = []
    for key, members_of in groups.items():
        workload, scenario, cache, alternate = key
        edit = config["scenarios"].get(scenario, {})
        if "file" not in edit or alternate:
            continue
        owner, count = edit_frequency(commits, members, edit["file"])
        wall = median([m["wall_s"] for m in members_of])
        weighted.append((wall * count / 3600, scenario, owner, count, label_of(key), wall))
    for hours, scenario, owner, count, label, wall in sorted(weighted, reverse=True):
        lines.append(f"| {scenario} | {owner} | {count} | {label} | {wall:.1f} | {hours:.0f} |")
    return "\n".join(lines)


def command_inventory(args, config: dict) -> int:
    root = Path(args.root).resolve()
    members = member_dirs(root)
    commits = commit_paths(root, args.since)
    print(render_inventory(grouped(load_records(args.results)), config, commits, members, args.since))
    return 0


def command_scenarios(args, config: dict) -> int:
    print("workloads:")
    for name, w in config.get("workloads", {}).items():
        state = "" if w.get("enabled", True) else " (disabled)"
        print(f"  {name}{state}: {w['description']}")
    print("scenarios:")
    for name, s in config.get("scenarios", {}).items():
        where = f" [{s['file']}]" if "file" in s else ""
        print(f"  {name}{where}: {s['description']}")
    print("caches: " + ", ".join(CACHES))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios")
    run = sub.add_parser("run")
    run.add_argument("--scenario", required=True)
    run.add_argument("--workload", required=True)
    run.add_argument("--cache", required=True, choices=CACHES)
    run.add_argument("--repeat", type=int, default=5)
    run.add_argument("--target-dir", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--jobs", type=int)
    run.add_argument("--allow-disabled", action="store_true")
    run.add_argument(
        "--alternate", metavar="WORKLOAD",
        help="warm cache only: run this workload, untimed, in the same target dir before the "
             "warm-up and before every timed run, to measure the cost of switching lanes",
    )
    summarize = sub.add_parser("summarize")
    summarize.add_argument("results", nargs="+")
    summarize.add_argument("--markdown", action="store_true")
    compare = sub.add_parser("compare")
    compare.add_argument("base")
    compare.add_argument("head")
    inventory = sub.add_parser(
        "inventory", help="critical paths, largest rebuilds and edit cost weighted by edit frequency"
    )
    inventory.add_argument("results", nargs="+")
    inventory.add_argument("--since", required=True, help="git date: count member commits since then")
    inventory.add_argument("--root", default=str(REPO_ROOT))
    restore = sub.add_parser("restore")
    restore.add_argument("backup", type=Path)
    helper = sub.add_parser("_exec")
    helper.add_argument("--result", type=Path, required=True)
    helper.add_argument("--cwd", required=True)
    helper.add_argument("argv", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "_exec":
            command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
            run_measured(command, args.cwd, args.result)
            return 0
        if args.command == "restore":
            print("restored: " + ", ".join(restore_from_backup(args.backup)))
            return 0
        if args.command == "scenarios":
            return command_scenarios(args, load_config(args.config))
        if args.command == "run":
            if args.repeat < 1:
                raise BenchError("--repeat must be at least 1")
            return command_run(args, load_config(args.config))
        if args.command == "summarize":
            print(render_summary(grouped(load_records(args.results)), args.markdown))
            return 0
        if args.command == "inventory":
            return command_inventory(args, load_config(args.config))
        if args.command == "compare":
            print(render_compare(compare_groups(load_records([args.base]), load_records([args.head]))))
            return 0
    except BenchError as error:
        print(f"build_bench: {error}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
