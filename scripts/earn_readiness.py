#!/usr/bin/env python3
"""Earn readiness: prove every owed unit's producer starts, then time a sample of the real earn.

    python3 scripts/earn_readiness.py inventory [--out DIR] [--refresh]
    python3 scripts/earn_readiness.py dry-run [--shard I/N] [--out DIR] [--replicates K]
                                              [--jobs J] [--lock SCRIPT] [--retry-failed]
    python3 scripts/earn_readiness.py report [--out DIR]
    python3 scripts/earn_readiness.py pilot [--fraction F] [--seed S] [--shard I/N] [--out DIR]
                                            [--jobs J] [--lock SCRIPT]
    python3 scripts/earn_readiness.py estimate [--out DIR] [--cores C]

Nothing here earns or writes a record. Every output lands under `--out` (default
`target/earn-dry-run/`, or `target/earn-pilot/` for `pilot` and `estimate`), and each run
refuses to finish quietly when a tracked file changed while it ran.

`inventory` joins the owed work of `scripts/earning_plan.py` (verification and measurement
items, with the exact selector of each runnable one) with the producers
`scripts/producer_closure.py` derives for each unit (declared, traced, matrix harness and
construction checks). Each producer becomes a probe: one exact libtest name in one Cargo test
target, with the features its verification build or measurement group uses. The inventory is
cached in the output directory and bound to HEAD.

`dry-run` builds the test targets of every probe once (the same packages, targets and features
for every shard, a resumed run and the pilot, so they share one build) and runs its shard's
probes in one `cargo nextest run` with the exact filter set (`--ignore-default-filter --run-ignored all`, profile `earn-dry-run` in
`.config/nextest.toml`). Measurement producers run under the harness's smoke mode
(`ANTECEDENT_MEASUREMENT_SMOKE=1`, `ANTECEDENT_MEASUREMENT_NSIM=K`, one worker thread) at every
point the earn runs them at: a one-run group with the grid point unset, as the runner leaves it
(the harness's base point 1), a grid group at points 0, 1 and 2. That is the full estimator path
at a reduced replicate count and smoke inner budgets, measuring nothing. A unit whose declared
assay names a capability absent from the compiler's publisher inventory
(`earning_plan.unpublished_assay_units`) cannot start: the collector would reject its tallies.

The dry run proves each producer starts; it does not check what a run emits. The end-to-end
check is the measurement preflight (`bash assurance/measurement.sh --owed --preflight`): the real
runner's smoke run of each selected group at every point, checked with the runner's
source-assay and publication-trace checks and the collector's own acceptance, for the record ids,
owners, products and grid points the owed closure expects. A formal run refuses any group that
has not passed it at HEAD. Each probe's outcome is appended to `shard-I-of-N/results.jsonl` as it
finishes, so an interrupted shard resumes where it stopped (passed and failed probes are not
rerun unless `--retry-failed`). The cargo command runs through `--lock` (a build-slot script;
`ANTECEDENT_BUILD_LOCK` when unset).

`report` merges every shard into `units.tsv` (one row per owed unit and lane: pass, fails or
cant_start, with a reason), `records.tsv` (one row per owed measurement record) and
`summary.json`.

`pilot` draws a stratified sample (lane x unit kind x package; `--fraction`, at least one per
stratum) of the owed producers and times each the way the earn runs it: verification tests as
they are, measurement groups at every grid point at their first-pass replicate count
(`first_pass_nsim`), one worker thread each, `--jobs` at a time. `estimate` extrapolates the
timed sample to every owed task (stratified expansion estimator with a 95% band), adds the
expected recheck share (`measurement_groups.recheck_rates`), packs the tasks onto `--cores`
slots longest first, and writes `estimates.tsv` in the format
`assurance/measurement.sh --estimates FILE --shards` orders a real run by.

Neither runs the Nix evidence build or coverage instrumentation: the dry run proves the
producers start and finish on this source; the pilot's times are uninstrumented test-profile
times, and the estimate says so.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRY_OUT = Path("target/earn-dry-run")
PILOT_OUT = Path("target/earn-pilot")
INVENTORY = "inventory.json"
DRY_PROFILE = "earn-dry-run"
PILOT_PROFILE = "earn-pilot"
LOCK_ENV = "ANTECEDENT_BUILD_LOCK"
DRY_REPLICATES = 8  # measurement_groups.PILOT_NSIM: the smoke replicate count the pilot uses
# Test-profile settings of `scripts/test.sh` (an explicit environment value wins).
TEST_PROFILE_ENV = {"CARGO_PROFILE_TEST_OPT_LEVEL": "1", "CARGO_PROFILE_TEST_DEBUG": "0",
                    "CARGO_INCREMENTAL": "0"}
PASS, FAIL, CANT_START, PENDING = "pass", "fails", "cant_start", "pending"


# -- probes ----------------------------------------------------------------------------------------


@dataclass
class Probe:
    """One exact test in one Cargo test target: what a producer runs."""

    lane: str  # verification | measurement
    package: str
    target: str  # "lib" or an integration test target
    libtest: str
    features: list[str] = field(default_factory=list)
    ignored: bool = False
    group: str | None = None  # measurement group label
    grid: bool = False

    @property
    def key(self) -> str:
        return f"{self.package}::{self.target}::{self.libtest}"

    @property
    def binary_id(self) -> str:
        """The nextest binary id: the package for its library, `package::target` otherwise."""
        return self.package if self.target == "lib" else f"{self.package}::{self.target}"


def probe_from_selector(lane: str, selector: dict) -> Probe:
    args = selector["target_args"]
    target = "lib" if "--lib" in args else args[args.index("--test") + 1]
    return Probe(lane=lane, package=selector["package"], target=target, libtest=selector["libtest"],
                 features=sorted(selector.get("features", ())), ignored=bool(selector.get("ignored")),
                 group=selector.get("group"), grid=bool(selector.get("grid", False)))


def parse_shard(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise argparse.ArgumentTypeError(f"--shard wants I/N with 1 <= I <= N, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def stable_hash(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def in_shard(key: str, shard: tuple[int, int]) -> bool:
    index, count = shard
    return stable_hash(key) % count == index - 1


# -- inventory -------------------------------------------------------------------------------------


def _producer_probe(root: Path, test: str, cache: dict) -> tuple[Probe | None, str | None]:
    """A producer `<path>::<fn>` as a verification probe, or why it cannot be one."""
    if test in cache:
        return cache[test]
    import producer_closure as pc
    from _repo import scientific_target_feature_args
    from test_evidence import rust_test_features
    from verification_records import rust_execution_info

    rel, _, name = test.rpartition("::")
    result: tuple[Probe | None, str | None]
    if not rel.endswith(".rs"):
        result = None, f"producer {test} is not a Rust test"
    else:
        try:
            info = rust_execution_info(root, {"evidence_test": rel, "evidence_assertion": name})
            crate_dir = root / "crates" / info["crate"]
            extra = scientific_target_feature_args(crate_dir / "Cargo.toml", info["target"])
            features = set(extra[1].split(",")) if extra else set()
            features.update(rust_test_features(root / rel, name))
            target = "lib" if info["target"] == ["--lib"] else info["target"][1]
            result = Probe("verification", pc._package_of(crate_dir), target, info["libtest"],
                           sorted(features), ignored=False), None
        except (ValueError, KeyError, IndexError, OSError) as error:
            result = None, f"producer {test} does not resolve to a test: {error}"
    cache[test] = result
    return result


def build_inventory(root: Path, plan: dict, verification_producers: dict) -> dict:
    """Owed units -> probes. `plan` is `earning_plan.current_plan()`; `verification_producers`
    maps `kind:id` to `[(test, unrunnable reason or None)]` from the producer closure."""
    probes: dict[str, dict] = {}
    units: dict[str, dict] = {}
    records: dict[str, dict] = {}
    cache: dict = {}

    def add_probe(probe: Probe) -> str:
        known = probes.get(probe.key)
        if known is None:
            probes[probe.key] = asdict(probe)
        else:
            known["features"] = sorted(set(known["features"]) | set(probe.features))
            known["ignored"] = known["ignored"] or probe.ignored
            if known["lane"] != probe.lane:
                known["lane"] = "measurement" if "measurement" in (known["lane"], probe.lane) else known["lane"]
            known["group"] = known["group"] or probe.group
            known["grid"] = known["grid"] or probe.grid
        return probe.key

    for item in plan["work"]:
        lane = item["lane"]
        entry = units.setdefault(f"{lane}\t{item['unit']}", {
            "unit": item["unit"], "lane": lane, "probes": [], "unrunnable": [], "records": []})
        if lane == "measurement":
            row = {"unit": item["unit"], "record": item["record"] or item["product"] or item["unit"],
                   "probe": None, "reason": item["reason"]}
            if item.get("publisher_inventory") == "absent":
                # earning_plan flags it; the collector would reject the tally, so it cannot start.
                row["publisher_inventory"] = "absent"
                entry.setdefault("unpublished", []).append(row["record"])
            if item["status"] == "runnable":
                row["probe"] = add_probe(probe_from_selector("measurement", item["selector"]))
                if row["probe"] not in entry["probes"]:
                    entry["probes"].append(row["probe"])
            records[f"{item['unit']}\t{row['record']}"] = row
            entry["records"].append(row["record"])
            continue
        if item["status"] == "runnable":
            key = add_probe(probe_from_selector("verification", item["selector"]))
            if key not in entry["probes"]:
                entry["probes"].append(key)
        elif item["reason"] not in entry["unrunnable"]:
            entry["unrunnable"].append(item["reason"])
        for test, why in verification_producers.get(item["unit"], ()):
            if why:
                entry["unrunnable"].append(f"{test}: {why}")
                continue
            probe, problem = _producer_probe(root, test, cache)
            if probe is None:
                entry["unrunnable"].append(problem)
            elif probe.key not in entry["probes"]:
                entry["probes"].append(add_probe(probe))
    for entry in units.values():
        entry["unrunnable"] = sorted(set(entry["unrunnable"]))
    return {"probes": probes, "units": units, "records": records}


def load_inventory(root: Path, out: Path, refresh: bool = False) -> dict:
    from _repo import strict_git_head

    head = strict_git_head(root)
    path = out / INVENTORY
    if path.is_file() and not refresh:
        inventory = json.loads(path.read_text(encoding="utf-8"))
        if inventory.get("head") == head:
            return inventory
        raise SystemExit(
            f"earn-readiness: {path} was built at {inventory.get('head', '?')[:12]}, HEAD is "
            f"{head[:12]}. Finish or discard that run's shards first, then pass --refresh.")
    import earning_plan
    import producer_closure as pc

    print("earn-readiness: deriving the owed work (earning_plan) and its producers (producer_closure)",
          flush=True)
    plan = earning_plan.current_plan()
    facts = pc.gather(root)
    producers = {f"{kind}:{ident}": [(p.test, p.unrunnable) for p in found]
                 for (kind, ident), found in facts.verification.items()}
    inventory = build_inventory(root, plan, producers)
    inventory["head"] = head
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory, sort_keys=True), encoding="utf-8")
    return inventory


def inventory_summary(inventory: dict) -> dict:
    units = inventory["units"].values()
    probes = inventory["probes"].values()
    return {
        "units": dict(Counter(u["lane"] for u in units)),
        "measurement_records": len(inventory["records"]),
        "measurement_groups": len({p["group"] for p in probes if p["lane"] == "measurement"}),
        "probes": dict(Counter(p["lane"] for p in probes)),
        "units_without_runnable_producer": dict(Counter(u["lane"] for u in units if not u["probes"])),
    }


# -- nextest ---------------------------------------------------------------------------------------


def filterset(probes: list[dict]) -> str:
    """An exact nextest filter set: per test target, an anchored alternation of libtest names."""
    by_target: dict[tuple[str, str], set[str]] = defaultdict(set)
    for probe in probes:
        by_target[probe["package"], probe["target"]].add(probe["libtest"])
    clauses = []
    for (package, target), names in sorted(by_target.items()):
        where = "kind(lib)" if target == "lib" else f"kind(test) and binary(={target})"
        alternation = "|".join(re.escape(name) for name in sorted(names))
        clauses.append(f"(package(={package}) and {where} and test(/^(?:{alternation})$/))")
    return " or ".join(clauses)


def nextest_command(probes: list[dict], *, profile: str, jobs: int, no_run: bool = False,
                    scope: list[dict] | None = None) -> list[str]:
    """The nextest command for `probes`. Packages, targets and features come from `scope` (default
    the probes): one scope for every run keeps one build, whatever subset a run selects."""
    scope = scope or probes
    packages = sorted({p["package"] for p in scope})
    features = sorted({f"{p['package']}/{f}" for p in scope for f in p["features"]})
    targets = sorted({p["target"] for p in scope if p["target"] != "lib"})
    command = ["cargo", "nextest", "run", "--locked", "--profile", profile, "--color", "never"]
    for package in packages:
        command += ["-p", package]
    if any(p["target"] == "lib" for p in scope):
        command.append("--lib")
    for target in targets:
        command += ["--test", target]
    if features:
        command += ["--features", ",".join(features)]
    if no_run:
        return command + ["--no-run"]
    return command + [
        "--no-fail-fast", "--ignore-default-filter", "--run-ignored", "all", "--no-tests", "warn",
        "--test-threads", str(jobs), "--status-level", "pass", "--final-status-level", "none",
        "--failure-output", "immediate", "-E", filterset(probes),
    ]


_STATUS = re.compile(
    r"^\s*(?P<status>[A-Z][A-Z-]*(?: [A-Z-]+)?)\s+\[\s*>?\s*(?P<secs>[0-9.]+)s\]\s+"
    r"(?:\(\s*\d+/\d+\)\s+)?(?P<binary>\S+)\s+(?P<test>\S+)\s*$")
_FINAL = {"PASS": PASS, "LEAK": PASS, "FAIL": FAIL, "TIMEOUT": FAIL, "LEAK-FAIL": FAIL,
          "ABORT": FAIL, "SIGSEGV": FAIL, "SIGABRT": FAIL, "SIGBUS": FAIL, "SIGILL": FAIL,
          "SIGKILL": FAIL, "SIGTERM": FAIL, "SIGFPE": FAIL}
_PANIC = re.compile(r"panicked at|assertion|error|refus", re.I)


def parse_status(line: str) -> tuple[str, float, str, str] | None:
    """(outcome, seconds, binary id, test) from one nextest final status line, else None."""
    m = _STATUS.match(line)
    if not m:
        return None
    outcome = _FINAL.get(m.group("status"))
    if outcome is None:
        return None
    return outcome, float(m.group("secs")), m.group("binary"), m.group("test")


def failure_reason(lines: list[str], limit: int = 300) -> str:
    """The most telling line of a failed test's output: its panic or error, else its last line."""
    text = [line.strip() for line in lines if line.strip() and not line.startswith("---")]
    for line in text:
        if _PANIC.search(line):
            return line[:limit]
    return (text[-1] if text else "failed with no output")[:limit]


def build_error(output: str, limit: int = 600) -> str:
    errors = [line for line in output.splitlines() if line.startswith("error")]
    return (" | ".join(errors[:4]) if errors else output.strip()[-limit:])[:limit] or "build failed"


def git_changes(root: Path) -> set[str]:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                         capture_output=True, text=True, check=True).stdout
    return {line[3:] for line in out.splitlines() if line.strip()}


def lock_prefix(lock: str | None) -> list[str]:
    lock = lock or os.environ.get(LOCK_ENV)
    if not lock:
        return []
    if not Path(lock).is_file():
        raise SystemExit(f"earn-readiness: lock script {lock} does not exist")
    return ["bash", lock]


def read_results(path: Path) -> dict[str, dict]:
    """Probe key -> its latest outcome row; a torn last line from a killed run is skipped."""
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[result_key(row["probe"], row.get("point"))] = row
    return out


def probe_points(probe: dict) -> list[str]:
    """The grid points the earn runs a probe at: `base` (the grid point left unset, as the
    runner leaves it for a one-run group and as verification runs) or each of 0, 1 and 2."""
    return ["0", "1", "2"] if probe.get("lane") == "measurement" and probe.get("grid") else ["base"]


def result_key(probe: str, point: str | None) -> str:
    return probe if point in (None, "base") else f"{probe}@{point}"


def probe_outcome(outcomes: dict[str, dict], key: str, probe: dict | None) -> dict | None:
    """A probe's outcome over every point it runs at: the worst, naming its point; None while
    any point has not run."""
    points = probe_points(probe) if probe is not None else ["base"]
    rows = [(point, outcomes.get(result_key(key, point))) for point in points]
    if any(row is None for _, row in rows):
        return None
    rank = [PASS, CANT_START, FAIL]
    point, worst = max(rows, key=lambda item: rank.index(item[1]["status"]) if item[1]["status"] in rank else 0)
    if len(points) == 1 or worst["status"] == PASS:
        return worst
    return {**worst, "reason": f"grid point {point}: {worst.get('reason', '')}"}


def _append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def run_nextest(root: Path, probes: list[dict], *, results: Path, log: Path, profile: str,
                env: dict[str, str], jobs: int, lock: list[str], tag: dict | None = None,
                scope: list[dict] | None = None) -> int:
    """Build `scope` (default the probes) once, run the probes in one nextest invocation, and
    append each outcome to `results` as it finishes. Returns 0 when every probe ran."""
    tag = tag or {}
    by_test = {(p["package"] if p["target"] == "lib" else f"{p['package']}::{p['target']}",
                p["libtest"]): p for p in probes}
    started = time.monotonic()
    build = subprocess.run(lock + nextest_command(probes, profile=profile, jobs=jobs, no_run=True, scope=scope),
                           cwd=root, env=env, capture_output=True, text=True)
    build_seconds = time.monotonic() - started
    with log.open("a", encoding="utf-8") as handle:
        handle.write(build.stdout + build.stderr)
    _append(results.with_name("builds.jsonl"), {**tag, "seconds": round(build_seconds, 2),
                                                "status": build.returncode, "probes": len(probes)})
    if build.returncode != 0:
        reason = f"build failed: {build_error(build.stdout + build.stderr)}"
        for probe in probes:
            _append(results, {**tag, "probe": _key(probe), "status": CANT_START, "reason": reason})
        print(f"earn-readiness: {reason}", file=sys.stderr)
        return 1
    command = lock + nextest_command(probes, profile=profile, jobs=jobs, scope=scope)
    seen: set[str] = set()
    output: dict[tuple[str, str], list[str]] = {}
    failed_seconds: dict[tuple[str, str], float] = {}
    current: tuple[str, str] | None = None
    proc = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)

    def stop(signum, _frame):
        os.killpg(proc.pid, signal.SIGTERM)
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with log.open("a", encoding="utf-8") as handle:
            assert proc.stdout is not None
            for line in proc.stdout:
                handle.write(line)
                parsed = parse_status(line)
                if parsed is None:
                    # `--failure-output immediate`: a failed test's output follows its FAIL line.
                    if current is not None:
                        output[current].append(line)
                    continue
                outcome, seconds, binary, test = parsed
                current = None
                probe = by_test.get((binary, test))
                if probe is None:
                    continue
                row = {**tag, "probe": _key(probe), "status": outcome, "seconds": seconds}
                if outcome == FAIL:
                    row["reason"] = re.sub(r"\s+", " ", line.strip())
                    current = (binary, test)
                    output[current] = []
                    failed_seconds[current] = seconds
                seen.add(_key(probe))
                _append(results, row)
        returncode = proc.wait()
    except KeyboardInterrupt:
        proc.wait()
        print("earn-readiness: interrupted; rerun the same command to resume", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    for (binary, test), lines in output.items():
        if lines:
            _append(results, {**tag, "probe": _key(by_test[binary, test]), "status": FAIL,
                              "seconds": failed_seconds[binary, test],
                              "reason": failure_reason(lines)})
    if returncode not in (0, 100):
        print(f"earn-readiness: nextest exited {returncode}; unrun probes stay pending", file=sys.stderr)
        return returncode
    for probe in probes:
        if _key(probe) not in seen:
            _append(results, {**tag, "probe": _key(probe), "status": CANT_START,
                              "reason": "no test of this name in the build (filter matched nothing)"})
    return 0


def _key(probe: dict) -> str:
    return f"{probe['package']}::{probe['target']}::{probe['libtest']}"


def test_env(jobs: int, extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for name, value in TEST_PROFILE_ENV.items():
        env.setdefault(name, value)
    env["CARGO_BUILD_JOBS"] = str(jobs)
    env["NEXTEST_TEST_THREADS"] = str(jobs)
    for name in list(env):
        if name.startswith("ANTECEDENT_MEASUREMENT_") or name == "ANTECEDENT_EVIDENCE_TRACE":
            env.pop(name)
    env.update(extra)
    return env


def guarded(root: Path, body) -> int:
    """Run `body()`; fail when a tracked file changed that was not already changed."""
    before = git_changes(root)
    status = body()
    changed = git_changes(root) - before
    if changed:
        print("earn-readiness: FAIL: tracked files changed during the run (nothing here may write "
              f"them): {sorted(changed)}", file=sys.stderr)
        return status or 3
    return status


# -- dry run ---------------------------------------------------------------------------------------


def shard_dir(out: Path, shard: tuple[int, int]) -> Path:
    return out / f"shard-{shard[0]}-of-{shard[1]}"


def cmd_dry_run(root: Path, args: argparse.Namespace) -> int:
    out = root / args.out
    inventory = load_inventory(root, out, args.refresh)
    directory = shard_dir(out, args.shard)
    directory.mkdir(parents=True, exist_ok=True)
    results = directory / "results.jsonl"
    done = read_results(results)
    finished = {PASS} if args.retry_failed else {PASS, FAIL}
    # Each probe runs at every point the earn runs it at: a one-run group with the grid point
    # unset (the runner's base point 1), a grid group at 0, 1 and 2.
    by_point: dict[str, list[dict]] = defaultdict(list)
    total = 0
    for key, probe in sorted(inventory["probes"].items()):
        if not in_shard(key, args.shard):
            continue
        for point in probe_points(probe):
            total += 1
            if done.get(result_key(key, point), {}).get("status") not in finished:
                by_point[point].append(probe)
    todo = sum(len(probes) for probes in by_point.values())
    print(f"earn-readiness: dry run shard {args.shard[0]}/{args.shard[1]}: {todo} of {total} "
          f"probe run(s) to do ({total - todo} already finished)", flush=True)
    if not todo:
        return 0
    lock = lock_prefix(args.lock)

    def body() -> int:
        worst = 0
        for point in sorted(by_point, key=lambda p: (p != "base", p)):
            extra = {"ANTECEDENT_MEASUREMENT_SMOKE": "1", "ANTECEDENT_MEASUREMENT_NSIM": str(args.replicates),
                     "ANTECEDENT_MEASUREMENT_THREADS": "1"}
            if point != "base":
                extra["ANTECEDENT_MEASUREMENT_GRID_POINT"] = point
            code = run_nextest(
                root, by_point[point], results=results, log=directory / "nextest.log", profile=DRY_PROFILE,
                env=test_env(args.jobs, extra), jobs=args.jobs, lock=lock,
                tag={} if point == "base" else {"point": point}, scope=list(inventory["probes"].values()))
            if code == 130:
                return code
            worst = worst or code
        return worst

    return guarded(root, body)


def merged_results(out: Path) -> dict[str, dict]:
    merged: dict[str, dict] = {}
    for path in sorted(out.glob("shard-*-of-*/results.jsonl")):
        merged.update(read_results(path))
    return merged


def unit_verdict(entry: dict, outcomes: dict[str, dict], probes: dict[str, dict] | None = None
                 ) -> tuple[str, str]:
    """A unit's dry-run verdict and reason. Verification: any producer that passes earns it.
    Measurement: every owed record's producer must pass at every point it runs at, and a unit
    whose declared assays name a capability absent from the compiler's publisher inventory
    cannot start (the collector would reject its tallies)."""
    probes = probes or {}
    rows = [(key, probe_outcome(outcomes, key, probes.get(key))) for key in entry["probes"]]
    statuses = [row["status"] if row else PENDING for _, row in rows]
    if entry["lane"] == "verification":
        if PASS in statuses:
            return PASS, ""
        if not rows:
            return CANT_START, "; ".join(entry["unrunnable"]) or "no producer"
        if PENDING in statuses:
            return PENDING, "not run yet"
        if FAIL in statuses:
            key, row = next((k, r) for k, r in rows if r and r["status"] == FAIL)
            return FAIL, f"{key}: {row.get('reason', '')}"
        return CANT_START, next(r.get("reason", "") for _, r in rows if r)
    reasons = []
    worst = PASS
    if entry.get("missing"):
        worst = CANT_START
        reasons.append(f"{entry['missing']} record(s) without a runnable assay selector")
    if entry.get("unpublished"):
        worst = CANT_START
        reasons.append(f"absent from the compiler's publisher inventory: {len(entry['unpublished'])} "
                       f"declared assay(s), e.g. {entry['unpublished'][0]}")
    for (key, row), status in zip(rows, statuses, strict=True):
        rank = [PASS, PENDING, CANT_START, FAIL]
        if rank.index(status) > rank.index(worst):
            worst = status
        if status in (FAIL, CANT_START):
            reasons.append(f"{key}: {row.get('reason', '')}")
    return worst, "; ".join(reasons[:3])


def cmd_report(root: Path, args: argparse.Namespace) -> int:
    out = root / args.out
    path = out / INVENTORY
    if not path.is_file():
        raise SystemExit(f"earn-readiness: no inventory at {path}; run dry-run first")
    inventory = json.loads(path.read_text(encoding="utf-8"))
    outcomes = merged_results(out)
    missing = Counter(row["unit"] for row in inventory["records"].values() if row["probe"] is None)
    verdicts = Counter()
    lines = ["lane\tunit\tverdict\treason"]
    reasons = Counter()
    for _, entry in sorted(inventory["units"].items()):
        entry = {**entry, "missing": missing.get(entry["unit"], 0) if entry["lane"] == "measurement" else 0}
        verdict, reason = unit_verdict(entry, outcomes, inventory["probes"])
        verdicts[entry["lane"], verdict] += 1
        if verdict not in (PASS, PENDING):
            reasons[entry["lane"], verdict, re.sub(r"\d+(\.\d+)?", "N", reason)[:160]] += 1
        lines.append(f"{entry['lane']}\t{entry['unit']}\t{verdict}\t{reason}")
    (out / "units.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    record_lines = ["unit\trecord\tprobe\tverdict\treason"]
    record_verdicts = Counter()
    for row in inventory["records"].values():
        if row["probe"] is None:
            verdict, reason = CANT_START, row["reason"]
        elif row.get("publisher_inventory") == "absent":
            verdict, reason = CANT_START, "unit absent from the compiler's publisher inventory"
        else:
            got = probe_outcome(outcomes, row["probe"], inventory["probes"].get(row["probe"]))
            verdict, reason = (got["status"], got.get("reason", "")) if got else (PENDING, "")
        record_verdicts[verdict] += 1
        record_lines.append(f"{row['unit']}\t{row['record']}\t{row['probe']}\t{verdict}\t{reason}")
    (out / "records.tsv").write_text("\n".join(record_lines) + "\n", encoding="utf-8")
    summary = {
        "head": inventory["head"],
        "inventory": inventory_summary(inventory),
        "units": {f"{lane} {verdict}": n for (lane, verdict), n in sorted(verdicts.items())},
        "measurement_records": dict(record_verdicts),
        "probes": dict(Counter(row["status"] for row in outcomes.values())),
        "top_reasons": [{"lane": lane, "verdict": verdict, "reason": reason, "units": n}
                        for (lane, verdict, reason), n in reasons.most_common(25)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("inventory", "units", "measurement_records", "probes")},
                     indent=1, sort_keys=True))
    print(f"earn-readiness: {out / 'units.tsv'}, {out / 'records.tsv'}, {out / 'summary.json'}")
    return 0


# -- timing pilot ----------------------------------------------------------------------------------


def unit_kinds(inventory: dict) -> dict[str, str]:
    """Probe key -> the unit kind most of the owed units it produces have."""
    kinds: dict[str, Counter] = defaultdict(Counter)
    for entry in inventory["units"].values():
        kind = entry["unit"].split(":", 1)[0]
        for key in entry["probes"]:
            kinds[key][kind] += 1
    return {key: counter.most_common(1)[0][0] for key, counter in kinds.items()}


def stratum_of(probe: dict, kind: str) -> str:
    return f"{probe['lane']}|{kind}|{probe['package']}"


def stratified_sample(strata: dict[str, list[str]], fraction: float, seed: str) -> dict[str, list[str]]:
    """At least one task per stratum, about `fraction` of each, chosen by a seeded stable hash."""
    out = {}
    for stratum, keys in sorted(strata.items()):
        count = max(1, round(fraction * len(keys)))
        out[stratum] = sorted(keys, key=lambda k: stable_hash(f"{seed}\t{k}"))[:count]
    return out


def pilot_runs(probes: list[dict], groups: dict[str, object] | None, acceptance, first: int,
               acceptance_nsim: int) -> dict[tuple[str | None, int | None], list[dict]]:
    """(grid point, replicates) -> the probes timed under that environment. Verification probes
    run once with no measurement environment; a measurement group runs at each of its grid
    points at the first-pass replicate count the gate gives it."""
    from measurement_runner import first_pass_nsim

    runs: dict[tuple[str | None, int | None], list[dict]] = defaultdict(list)
    for probe in probes:
        if probe["lane"] != "measurement":
            runs[None, None].append(probe)
            continue
        group = (groups or {}).get(probe["group"])
        points = (0, 1, 2) if probe["grid"] else (None,)
        for point in points:
            nsim = first if group is None else first_pass_nsim(
                group, point, acceptance, first=first, acceptance_nsim=acceptance_nsim, smoke=False)
            runs[str(point) if point is not None else "base", nsim].append(probe)
    return dict(runs)


def cmd_pilot(root: Path, args: argparse.Namespace) -> int:
    from measurement_groups import FIRST_NSIM
    from measurement_runner import Acceptance, load_groups

    out = root / args.out
    inventory = load_inventory(root, root / args.inventory)
    kinds = unit_kinds(inventory)
    strata: dict[str, list[str]] = defaultdict(list)
    for key, probe in inventory["probes"].items():
        strata[stratum_of(probe, kinds.get(key, "unknown"))].append(key)
    sample = stratified_sample(strata, args.fraction, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.json").write_text(json.dumps(
        {"head": inventory["head"], "fraction": args.fraction, "seed": args.seed,
         "strata": {s: {"size": len(strata[s]), "sample": keys} for s, keys in sample.items()}},
        indent=1, sort_keys=True), encoding="utf-8")
    chosen = [inventory["probes"][k] for keys in sample.values() for k in keys if in_shard(k, args.shard)]
    groups = {g.label: g for g in load_groups(root)}
    runs = pilot_runs(chosen, groups, Acceptance.load(root), FIRST_NSIM, 2000)
    directory = shard_dir(out, args.shard)
    directory.mkdir(parents=True, exist_ok=True)
    results = directory / "timings.jsonl"
    done = {(row.get("point"), row.get("nsim"), row["probe"])
            for row in _rows(results) if row["status"] in (PASS, FAIL)}
    print(f"earn-readiness: pilot shard {args.shard[0]}/{args.shard[1]}: {len(chosen)} sampled task(s) "
          f"of {len(inventory['probes'])}, {sum(len(v) for v in runs.values())} timed run(s)", flush=True)
    lock = lock_prefix(args.lock)

    def body() -> int:
        worst = 0
        for (point, nsim), probes in sorted(runs.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0)):
            todo = [p for p in probes if (point, nsim, _key(p)) not in done]
            if not todo:
                continue
            extra = {} if point is None else {"ANTECEDENT_MEASUREMENT_NSIM": str(nsim),
                                              "ANTECEDENT_MEASUREMENT_THREADS": "1"}
            if point not in (None, "base"):
                extra["ANTECEDENT_MEASUREMENT_GRID_POINT"] = point
            print(f"earn-readiness: timing {len(todo)} probe(s) at grid point {point or '-'}, "
                  f"{nsim or '-'} replicates", flush=True)
            code = run_nextest(root, todo, results=results, log=directory / "nextest.log",
                               profile=PILOT_PROFILE, env=test_env(args.jobs, extra), jobs=args.jobs,
                               lock=lock, tag={"point": point, "nsim": nsim},
                               scope=list(inventory["probes"].values()))
            if code == 130:
                return code
            worst = worst or code
        return worst

    status = guarded(root, body)
    print(f"earn-readiness: timings in {results}; run `estimate` next")
    return status


def _rows(path: Path) -> list[dict]:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def stratified_total(population: dict[str, int], observed: dict[str, list[float]],
                     z: float = 1.96) -> dict:
    """Expansion estimate of the total over strata, with a normal-approximation band.

    A stratum with one observation borrows the pooled coefficient of variation of the strata
    with two or more; a stratum with none borrows the pooled mean per task."""
    timed = [v for values in observed.values() for v in values]
    pooled_mean = sum(timed) / len(timed) if timed else 0.0
    cvs = []
    for values in observed.values():
        if len(values) >= 2:
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
            if mean > 0:
                cvs.append(sd / mean)
    pooled_cv = sum(cvs) / len(cvs) if cvs else 1.0
    total = variance = 0.0
    unobserved = 0
    for stratum, size in population.items():
        values = observed.get(stratum, [])
        n = len(values)
        if n == 0:
            unobserved += size
            mean, sd, n = pooled_mean, pooled_mean * pooled_cv, 1
        else:
            mean = sum(values) / n
            sd = (math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n >= 2
                  else mean * pooled_cv)
        total += size * mean
        finite = max(0.0, 1 - n / size) if size else 0.0
        variance += size * size * finite * sd * sd / n
    half = z * math.sqrt(variance)
    floor = sum(timed)
    return {"total": total, "low": max(floor, total - half), "high": total + half,
            "unobserved_tasks": unobserved}


def lpt(tasks: dict[str, float], cores: int) -> list[dict]:
    """Longest-processing-time-first packing of task seconds onto `cores` slots."""
    bins = [{"seconds": 0.0, "tasks": []} for _ in range(max(1, cores))]
    for label, seconds in sorted(tasks.items(), key=lambda kv: (-kv[1], kv[0])):
        slot = min(bins, key=lambda b: b["seconds"])
        slot["seconds"] += seconds
        slot["tasks"].append(label)
    return bins


def _clock(seconds: float) -> str:
    hours, rest = divmod(int(round(seconds)), 3600)
    return f"{hours}h{rest // 60:02d}m"


def task_costs(inventory: dict, timings: list[dict], rates: dict[str, float],
               recheck_factor: float) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Measured cost per sampled probe (seconds: verification as run, measurement over every grid
    point plus the expected recheck), and the per-point seconds of each measured group."""
    per_point: dict[str, dict[str, float]] = defaultdict(dict)
    for row in timings:
        if row["status"] in (PASS, FAIL) and "seconds" in row:
            per_point[row["probe"]][str(row.get("point"))] = float(row["seconds"])
    costs = {}
    for key, points in per_point.items():
        probe = inventory["probes"].get(key)
        if probe is None:
            continue
        first = sum(points.values())
        if probe["lane"] == "measurement":
            first += first * rates.get(probe["target"], 0.0) * recheck_factor
        costs[key] = first
    return costs, dict(per_point)


def cmd_estimate(root: Path, args: argparse.Namespace) -> int:
    from measurement_groups import FIRST_NSIM, RECHECK_NSIM, recheck_rates

    out = root / args.out
    inventory = json.loads((root / args.inventory / INVENTORY).read_text(encoding="utf-8"))
    timings = [row for path in sorted(out.glob("shard-*-of-*/timings.jsonl")) for row in _rows(path)]
    builds = [row for path in sorted(out.glob("shard-*-of-*/builds.jsonl")) for row in _rows(path)]
    if not timings:
        raise SystemExit(f"earn-readiness: no pilot timings under {out}; run pilot first")
    recheck_factor = (RECHECK_NSIM - FIRST_NSIM) / FIRST_NSIM if FIRST_NSIM < RECHECK_NSIM else 0.0
    costs, per_point = task_costs(inventory, timings, recheck_rates(), recheck_factor)
    kinds = unit_kinds(inventory)
    population: dict[str, int] = Counter()
    members: dict[str, list[str]] = defaultdict(list)
    for key, probe in inventory["probes"].items():
        stratum = stratum_of(probe, kinds.get(key, "unknown"))
        population[stratum] += 1
        members[stratum].append(key)
    observed = {s: [costs[k] for k in keys if k in costs] for s, keys in members.items()}
    report = {"head": inventory["head"], "cores": args.cores, "lanes": {}}
    all_tasks: dict[str, float] = {}
    estimates_tsv = ["# label<TAB>seconds: owed measurement tasks, measured or stratum mean "
                     "(scripts/earn_readiness.py estimate); an ordering hint only"]
    for lane in ("verification", "measurement"):
        lane_pop = {s: n for s, n in population.items() if s.startswith(lane + "|")}
        lane_obs = {s: v for s, v in observed.items() if s in lane_pop and v}
        if not lane_pop:
            continue
        band = stratified_total(lane_pop, lane_obs)
        report["lanes"][lane] = {
            "tasks": sum(lane_pop.values()), "timed": sum(len(v) for v in lane_obs.values()),
            "strata": len(lane_pop), "machine_seconds": band,
        }
        pooled = [v for values in lane_obs.values() for v in values]
        fallback = sum(pooled) / len(pooled) if pooled else 0.0
        for stratum, keys in members.items():
            if stratum not in lane_pop:
                continue
            values = observed.get(stratum) or []
            mean = sum(values) / len(values) if values else fallback
            for key in keys:
                probe = inventory["probes"][key]
                seconds = costs.get(key, mean)
                if lane == "measurement" and probe["group"]:
                    points = per_point.get(key)
                    share = (seconds / 3) if probe["grid"] else seconds
                    for point in ((0, 1, 2) if probe["grid"] else (None,)):
                        label = (probe["group"] if point is None
                                 else f"{probe['group']} [grid point {point}]")
                        value = points.get(str(point)) if points and point is not None else None
                        if points and point is None:
                            value = points.get("base")
                        estimates_tsv.append(f"{label}\t{(value if value is not None else share):.1f}")
                        all_tasks[label] = value if value is not None else share
                else:
                    all_tasks[key] = seconds
    bins = lpt(all_tasks, args.cores)
    makespan = max(b["seconds"] for b in bins)
    longest = max(all_tasks.items(), key=lambda kv: kv[1]) if all_tasks else ("", 0.0)
    build_seconds = max((row["seconds"] for row in builds), default=0.0)
    total = sum(lane["machine_seconds"]["total"] for lane in report["lanes"].values())
    low = sum(lane["machine_seconds"]["low"] for lane in report["lanes"].values())
    high = sum(lane["machine_seconds"]["high"] for lane in report["lanes"].values())
    report["build_seconds_observed"] = build_seconds
    report["wall_seconds"] = {
        "point": max(total / args.cores, longest[1]) + build_seconds,
        "low": max(low / args.cores, longest[1]) + build_seconds,
        "high": max(high / args.cores, longest[1]) + build_seconds,
        "lpt_makespan": makespan + build_seconds,
    }
    report["longest_task"] = {"task": longest[0], "seconds": longest[1]}
    report["caveats"] = [
        "uninstrumented test-profile times; the earn builds with Nix and runs verification under "
        "coverage instrumentation, which is slower",
        "measurement recheck share from the last recorded measurement (recheck_rates)",
        "build time is the cargo build observed by the pilot, not the Nix evidence build",
    ]
    report["shards"] = [{"seconds": round(b["seconds"], 1), "tasks": len(b["tasks"])} for b in bins]
    (out / "estimate.json").write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    (out / "shard_plan.json").write_text(json.dumps(
        {"cores": args.cores, "makespan_seconds": makespan, "slots": bins}, indent=1), encoding="utf-8")
    (out / "estimates.tsv").write_text("\n".join(estimates_tsv) + "\n", encoding="utf-8")
    for lane, data in report["lanes"].items():
        band = data["machine_seconds"]
        print(f"{lane}: {data['tasks']} task(s), {data['timed']} timed in {data['strata']} strata; "
              f"machine time {_clock(band['total'])} (95% band {_clock(band['low'])} to "
              f"{_clock(band['high'])})")
    wall = report["wall_seconds"]
    print(f"wall on {args.cores} cores: about {_clock(wall['point'])} (band {_clock(wall['low'])} to "
          f"{_clock(wall['high'])}; LPT makespan {_clock(wall['lpt_makespan'])}; longest task "
          f"{_clock(longest[1])}: {longest[0]})")
    print(f"earn-readiness: {out / 'estimate.json'}, {out / 'shard_plan.json'}, {out / 'estimates.tsv'}")
    return 0


# -- command line ----------------------------------------------------------------------------------


def cmd_inventory(root: Path, args: argparse.Namespace) -> int:
    inventory = load_inventory(root, root / args.out, args.refresh)
    print(json.dumps(inventory_summary(inventory), indent=1, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cores = os.cpu_count() or 1
    default_jobs = min(8, cores)

    def common(p, out: Path, shard: bool = False, run: bool = False):
        p.add_argument("--out", type=Path, default=out, help=f"output directory (default {out})")
        if shard:
            p.add_argument("--shard", type=parse_shard, default=(1, 1), help="I/N: this shard of N")
        if run:
            p.add_argument("--jobs", type=int, default=default_jobs, help="build jobs and test threads")
            p.add_argument("--lock", help=f"build-slot script the cargo commands run through ({LOCK_ENV})")

    p = sub.add_parser("inventory", help="owed units and their producer probes")
    common(p, DRY_OUT)
    p.add_argument("--refresh", action="store_true", help="rebuild the inventory at HEAD")
    p = sub.add_parser("dry-run", help="start every owed producer once, cheaply")
    common(p, DRY_OUT, shard=True, run=True)
    p.add_argument("--replicates", type=int, default=DRY_REPLICATES,
                   help="ANTECEDENT_MEASUREMENT_NSIM for measurement producers")
    p.add_argument("--retry-failed", action="store_true", help="rerun probes that failed before")
    p.add_argument("--refresh", action="store_true", help="rebuild the inventory at HEAD")
    p = sub.add_parser("report", help="merge dry-run shards into unit and record verdicts")
    common(p, DRY_OUT)
    p = sub.add_parser("pilot", help="time a stratified sample of the real producers")
    common(p, PILOT_OUT, shard=True, run=True)
    p.add_argument("--inventory", type=Path, default=DRY_OUT, help="directory holding inventory.json")
    p.add_argument("--fraction", type=float, default=0.04)
    p.add_argument("--seed", default="earn-pilot")
    p = sub.add_parser("estimate", help="extrapolate the pilot to a total cost and a shard plan")
    common(p, PILOT_OUT)
    p.add_argument("--inventory", type=Path, default=DRY_OUT, help="directory holding inventory.json")
    p.add_argument("--cores", type=int, default=8)
    args = parser.parse_args(argv)
    handlers = {"inventory": cmd_inventory, "dry-run": cmd_dry_run, "report": cmd_report,
                "pilot": cmd_pilot, "estimate": cmd_estimate}
    return handlers[args.command](ROOT, args)


if __name__ == "__main__":
    sys.exit(main())
