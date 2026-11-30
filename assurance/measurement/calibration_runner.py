"""Measuring one calibration group at one grid point: its first pass and, when the
harness asks for it, its recheck.

A unit of work runs the group's Nix-built test binary through the shared runner
(`evidence_capture`) and writes the same files the collector,
the decision audit and the probe read: `<stem>.log`, `<stem>.tallies.jsonl` and,
after a recheck, `<stem>.recheck.log` and `<stem>.recheck.tallies.jsonl`, each log
ending in its `calibration-measured-at` stamp (and decision context). It returns the
code regions its runs executed, so each record it emits is bound to the items its
measurement depended on.

With a release build (`assurance/measurement/calibration-release.nix`) the replicates run on that
uninstrumented, optimized binary, and the instrumented binary of the same source runs a
smoke slice of `SLICE_NSIM` replicates, one thread, for coverage: counters in hot loops
cost several times the work, and threads sharing them far more. Its records bind every
function the executed code calls whole (`evidence_items.Selection.callee_bodies`).

The first pass runs `first_nsim` replicates. When it passes, ran at least one test,
is not a smoke run, ran fewer than `recheck_nsim` replicates and printed
`calibration-recheck`, the recheck extends it to `recheck_nsim`: the harness computes
only the replicates the first pass did not and folds them onto its tallies
(crates/antecedent/tests/common/calibration.rs), so the recheck's lines equal a fresh
run's. A group that names no exact tests rechecks only the tests that asked, and names
them in `calibration-rechecked-test` lines. A `whole` group pools across its replicates and
cannot be extended or sharded; its recheck is one whole run at `recheck_nsim` on the same
seeds. A recheck the first pass's duration projects past
RECHECK_TARGET_SECONDS runs on more worker threads (`recheck_threads`).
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


import collections
import json
import math
import os
import re
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

GROUPS = "assurance/measurement/calibration_groups.toml"
ACCEPTANCE = "release/acceptance_manifest.toml"
_PASSED = re.compile(r"^test result: ok\. (\d+) passed", re.M)
_RAN = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed", re.M)
_RECHECK = re.compile(r"^calibration-recheck ", re.M)
_RECHECK_TEST = re.compile(r"^calibration-recheck-test (\S+)", re.M)
_REPLICATED = {"replicated_interval", "replicated_statistical_test"}
# Replicates the instrumented binary runs, single-threaded, beside a release-binary measurement.
SLICE_NSIM = 16
# A recheck the first pass projects to run longer than this many seconds gets more
# `map_replicates` workers, at most RECHECK_MAX_THREADS: the recheck is several times the
# first pass, runs after most of the queue has drained, and replicate results do not
# depend on the worker count.
RECHECK_TARGET_SECONDS = 900
RECHECK_MAX_THREADS = 8
# Test targets whose outer replicate map has a fixed budget, the acceptance count, at
# every grid point: a first pass of any other size is not the look they report. The
# treatment-inference diagnostics measure at least 2,000 attempts, the registered look
# their error-rate decisions are made at.
FIXED_BUDGET_TARGETS = frozenset(
    {"adaptive_whole_procedure_calibration", "treatment_inference_calibration"}
)


@dataclass(frozen=True)
class GroupSpec:
    index: int  # 1-based position in the gate: the group's identity
    label: str
    package: str
    target: str  # "lib" or an integration test target
    features: tuple[str, ...]
    tests: tuple[str, ...] | None  # exact names; None: every ignored test of the binary
    ignored: bool
    grid: bool
    whole: bool = False  # pools across replicates: never sharded or extended
    source: str | None = None  # exact defining file for a source-declared group
    assays: tuple[tuple[str, str, str], ...] = ()  # (typed owner, functional, coverage id)

    @property
    def build_target(self) -> tuple[str, str, str]:
        return (self.package, "lib", "") if self.target == "lib" else (self.package, "test", self.target)

    @property
    def safe(self) -> str:
        return self.label.translate(str.maketrans(" /:", "___"))


def load_groups(root: Path) -> list[GroupSpec]:
    from calibration_family import group_slots
    from calibration_source_groups import source_groups

    table = tomllib.loads((root / GROUPS).read_text(encoding="utf-8"))
    slots = group_slots(table, source_groups(root))
    return [GroupSpec(index=i, label=r["label"], package=r["package"], target=r["target"],
                      features=tuple(r.get("features", ())),
                      tests=tuple(r["tests"]) if "tests" in r else None,
                      ignored=bool(r["ignored"]), grid=bool(r["grid"]),
                      whole=bool(r.get("whole", False)), source=r.get("source"),
                      assays=tuple(r.get("assays", ())))
            for i, r in slots if r is not None]


def build_features(root: Path, groups: list[GroupSpec]) -> dict[tuple[str, str, str], list[str]]:
    """The exact features of each binary, including the evidence build's defaults."""
    from _repo import scientific_target_feature_args

    required = collections.defaultdict(set)
    for group in groups:
        required[group.build_target].update(group.features)
    for (package, kind, target), features in required.items():
        args = ["--lib"] if kind == "lib" else ["--test", target]
        manifest = root / "crates" / package / "Cargo.toml"
        flags = scientific_target_feature_args(manifest, args)
        if flags:
            features.update(flags[1].split(","))
    return {target: sorted(features) for target, features in required.items()}


@dataclass(frozen=True)
class Acceptance:
    """The replicate minima `release/acceptance_manifest.toml` binds to calibration tests."""
    tests: frozenset[str]  # bound tests: their base point runs the acceptance count
    grid_tests: frozenset[str]  # bound at all three grid sizes (n, 2n, 4n)
    point_tests: frozenset[tuple[str, int]]  # bound at an explicit non-base grid point

    @classmethod
    def load(cls, root: Path) -> Acceptance:
        cases = tomllib.loads((root / ACCEPTANCE).read_text(encoding="utf-8"))["case"]
        bound = [c for c in cases
                 if c["expected"]["kind"] in _REPLICATED and c["evidence"]["status"] == "bound"]
        name = lambda case: case["evidence"]["test"].rsplit("::", 1)[1]  # noqa: E731
        sizes: dict[str, set[int]] = collections.defaultdict(set)
        points = set()
        for case in bound:
            participants = case["configuration"].get("participants")
            if isinstance(participants, int):
                sizes[name(case)].add(participants)
        for case in cases:
            point = case["configuration"].get("calibration_grid_point")
            if point is None:
                continue
            if type(point) is not int or point not in (0, 1, 2):
                raise ValueError("invalid declared calibration_grid_point")
            if case in bound:
                points.add((name(case), point))
        grid = {t for t, v in sizes.items() if len(v) == 3 and sorted(v) == [min(v), 2 * min(v), 4 * min(v)]}
        return cls(frozenset(name(c) for c in bound), frozenset(grid), frozenset(points))


def first_pass_nsim(group: GroupSpec, point: int | None, acceptance: Acceptance, *, first: int,
                    acceptance_nsim: int, smoke: bool, parent_protocol: str = "2") -> int:
    """Replicates of a first pass (the gate's former `first_pass_nsim`)."""
    test = group.label.partition(": ")[2]
    if not smoke and group.target in FIXED_BUDGET_TARGETS:
        return max(first, acceptance_nsim)
    if point in (0, 2):
        # Legacy parent records replay the version-1 400/2000/400 plan.
        if parent_protocol == "1" and group.label.startswith("sample_split_parent_set_effect_calibration:"):
            return first
        if test not in acceptance.grid_tests and (test, point) not in acceptance.point_tests:
            return first
    if not smoke and acceptance_nsim > first and test in acceptance.tests:
        return acceptance_nsim
    return first


def libtest_args(group: GroupSpec, only: list[str] | None = None) -> list[str]:
    """The test binary's arguments: what `cargo test ... -- ` passed it."""
    names = list(only) if only else list(group.tests or ())
    args = [*names, "--exact"] if names else []
    if group.ignored:
        args.append("--ignored")
    return [*args, "--nocapture", "--test-threads", "1"]


def passed_tests(output: str) -> int:
    return sum(int(n) for n in _PASSED.findall(output))


_PROGRESS = re.compile(r"^(test \S+ \.\.\. )(?=calibration-)", re.M)


def log_lines(output: str) -> str:
    """The output with libtest's `test name ... ` progress prefix on a line of its own.

    Under `--nocapture` libtest writes that prefix without a newline, so the first line a
    test prints joins it; a `calibration-` line must start its own line to be read."""
    return _PROGRESS.sub(r"\1\n", output)


def source_assay_problem(group: GroupSpec, output: str, point: int | None) -> str | None:
    """Require the emitted owner and functional to match the predeclared exact test."""
    if not group.assays:
        return None
    from collect_coverage_records import measurement_owner, measurement_product, study_record_lines

    if group.source is None or not group.tests or len(group.tests) != 1:
        return "source calibration assays require an exact Rust definition"
    expected = {rid: (unit.replace(":", "\t", 1), product) for unit, product, rid in group.assays}
    # A one-run group leaves the environment unset. The Rust harness then uses
    # BASE_GRID_POINT (1), distinct from an explicit low-grid run (0).
    expected_point = 1 if point is None else point
    seen = set()
    try:
        for record in study_record_lines(log_lines(output)):
            rid = record["id"]
            if (rid in seen or rid not in expected or record["test"] != f"{group.source}::{group.tests[0]}"
                    or (measurement_owner(record), measurement_product(record)) != expected[rid]
                    or type(record.get("grid_point")) is not int or record["grid_point"] != expected_point
                    or type(record.get("replicates")) is not int or record["replicates"] <= 0
                    or record.get("bound_replicates") != record["replicates"]):
                return f"{rid}: measurement differs from its source-declared test, unit, product or grid"
            seen.add(rid)
    except (KeyError, TypeError, ValueError) as error:
        return f"invalid source-declared measurement receipt: {error}"
    if (missing := expected.keys() - seen) and not _RECHECK.search(output):
        return f"source-declared calibration assays did not return: {sorted(missing)}"
    return None


def source_publication_problem(group: GroupSpec, trace: Path, binary: Path, output: str) -> str | None:
    """The exact scoring process must return the Rust publisher it claims to score."""
    from collect_coverage_records import study_record_lines
    from evidence_trace_receipts import observations

    test, = group.tests
    try:
        facts = observations(trace, binary.stem, {test})["tests"][test]
        returned = set(facts.get("returned", ()))
        emitted = {row["id"] for row in study_record_lines(log_lines(output))}
        scored_owners = facts.get("record_owners", {})
        for owner, _, assay in group.assays:
            key = owner.replace(":", "\t", 1)
            if key not in returned:
                return f"{assay}: the exact scoring test did not return {owner}"
            if assay in emitted and scored_owners.get(assay) != key:
                return f"{assay}: scored tally has no matching publication receipt"
    except (OSError, ValueError, KeyError) as error:
        return str(error)
    return None


def _without_assay_records(output: str) -> str:
    return "".join(line for line in output.splitlines(keepends=True)
                   if not line.startswith(("calibration-record ", "calibration-design-counts ")))


def ran_tests(output: str) -> int:
    """Tests that ran to a verdict, passed or failed: a failure's verdict can follow the
    test's own output on a later line, so the summary line is what counts them."""
    return sum(int(p) + int(f) for p, f in _RAN.findall(output))


def stem_of(log_dir: Path, group: GroupSpec, point: int | None, confirm: bool) -> Path:
    suffix = "" if point is None else f".p{point}"
    return log_dir / f"{group.safe}{suffix}{'.confirm' if confirm else ''}"


def recheck_threads(first_seconds: float, first_nsim: int, recheck_nsim: int, threads: int) -> int:
    """Worker threads for a recheck whose first pass took `first_seconds` on `threads`."""
    projected = first_seconds * (recheck_nsim - first_nsim) / max(first_nsim, 1)
    wanted = math.ceil(threads * projected / RECHECK_TARGET_SECONDS)
    return max(threads, min(wanted, RECHECK_MAX_THREADS, os.cpu_count() or 1))


def measure(spec: dict) -> dict:
    """One (group, grid point): first pass, recheck when asked. Runs in a worker process.

    `spec` holds: group (GroupSpec fields), point, stem, binary, cwd, env, tools,
    first_nsim, recheck_nsim, smoke, sha, decision_context. Returns the verdict, the
    regions every run executed, and whether it rechecked."""
    from evidence_capture import instrumented_run, merge_coverage
    group = GroupSpec(**spec["group"])
    release = spec.get("release_binary")

    def measured_run(args: list[str], env: dict[str, str]):
        """A measurement run: on the release binary when there is one, else instrumented."""
        if release is None:
            return instrumented_run(spec["binary"], args, cwd=Path(spec["cwd"]), env=env,
                                    tools=spec["tools"], merge_output=True)
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory(prefix="antecedent-calibration-trace-") as scratch:
            trace = Path(scratch) / "returned.tsv"
            if group.assays and not spec["smoke"]:
                env = {**env, "ANTECEDENT_EVIDENCE_TRACE": str(trace)}
            done = subprocess.run([release, *args], cwd=spec["cwd"], env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            output = done.stdout or ""
            if done.returncode == 0 and group.assays and not spec["smoke"]:
                if problem := source_publication_problem(group, trace, Path(release), output):
                    return 1, _without_assay_records(log_lines(output)), {}, problem
            return done.returncode, output, {}, None

    stem = Path(spec["stem"])
    publication = stem.with_name(stem.name + ".publication.json")
    publication.unlink(missing_ok=True)
    log, tallies = stem.with_name(stem.name + ".log"), stem.with_name(stem.name + ".tallies.jsonl")
    recheck_log = stem.with_name(stem.name + ".recheck.log")
    recheck_tallies = stem.with_name(stem.name + ".recheck.tallies.jsonl")
    # Shard states stay out of `log_dir/*.log`, which the collector reads.
    shards_dir = stem.parent / "shards" / stem.name
    for stale in (tallies, recheck_tallies, recheck_log):
        stale.unlink(missing_ok=True)
    base_env = {k: v for k, v in spec["env"].items() if k != "ANTECEDENT_CALIBRATION_GRID_POINT"}
    if spec["point"] is not None:
        base_env["ANTECEDENT_CALIBRATION_GRID_POINT"] = str(spec["point"])

    def stamp(path: Path, text: str) -> None:
        lines = [log_lines(text).rstrip("\n") + "\n" if text else "", f"calibration-measured-at {spec['sha']}\n"]
        if spec.get("decision_context"):
            lines.append(f"calibration-decision-context {spec['decision_context']}\n")
        path.write_text("".join(lines), encoding="utf-8", newline="\n")

    first = spec["first_nsim"]
    env = {**base_env, "ANTECEDENT_CALIBRATION_NSIM": str(first), "ANTECEDENT_CALIBRATION_TALLY_OUT": str(tallies)}
    started = time.monotonic()
    shards = int(spec.get("shards", 1))
    sharded = None
    if shards > 1 and not group.whole:
        sharded = sharded_extension(
            measured_run, libtest_args(group), env, start=0, end=first, shards=shards, prior=None,
            tally_out=tallies, work_dir=shards_dir / "first")
    if sharded is not None:
        status, output, regions, problem, first_seconds = sharded
    else:
        status, output, regions, problem = measured_run(libtest_args(group), env)
        first_seconds = time.monotonic() - started
    problems = [problem] if problem is not None else []
    if status == 0 and passed_tests(output) < 1:
        problems.append(f"no test ran for this group (renamed or filtered away): {log}")
        status = 1
    if status == 0 and regions is None:
        problems.append(f"the coverage of {log} could not be read: {problem}")
        status = 1
    # Libtest can print its progress prefix on the first recheck request's line.
    output = log_lines(output)
    if mismatch := source_assay_problem(group, output, spec["point"]):
        problems.append(f"{group.label}: {mismatch}")
        output = _without_assay_records(output)
        status = 1
    stamp(log, output)
    coverage = [regions]
    rechecked = False
    if (status == 0 and not spec["smoke"] and first < spec["recheck_nsim"] and _RECHECK.search(output)):
        rechecked = True
        tests = sorted(set(_RECHECK_TEST.findall(output))) if group.tests is None else []
        threads = int(base_env.get("ANTECEDENT_CALIBRATION_THREADS", "1"))
        # A `whole` group pools across its replicates and cannot be extended: its recheck
        # is one whole run at the recheck count, on the same seeds.
        whole = group.whole
        env = {**base_env, "ANTECEDENT_CALIBRATION_NSIM": str(spec["recheck_nsim"]),
               "ANTECEDENT_CALIBRATION_THREADS": str(recheck_threads(
                   first_seconds, first, spec["recheck_nsim"] + (first if whole else 0), threads)),
               "ANTECEDENT_CALIBRATION_TALLY_OUT": str(recheck_tallies)}
        if not whole:
            env["ANTECEDENT_CALIBRATION_REPLICATE_START"] = str(first)
            env["ANTECEDENT_CALIBRATION_PRIOR_TALLIES"] = str(tallies)
        sharded = None
        if shards > 1 and not whole:
            sharded = sharded_extension(
                measured_run, libtest_args(group, tests), env, start=first, end=spec["recheck_nsim"],
                shards=shards, prior=tallies, tally_out=recheck_tallies, work_dir=shards_dir / "recheck")
        if sharded is not None:
            status, output, regions, problem, _ = sharded
        else:
            status, output, regions, problem = measured_run(libtest_args(group, tests), env)
        if status == 0 and passed_tests(output) < 1:
            problems.append(f"no test ran for this group (renamed or filtered away): {recheck_log}")
            status = 1
        if status == 0 and regions is None:
            problems.append(f"the coverage of {recheck_log} could not be read: {problem}")
            status = 1
        if mismatch := source_assay_problem(group, output, spec["point"]):
            problems.append(f"{group.label}: {mismatch}")
            output = _without_assay_records(log_lines(output))
            status = 1
        output += "".join(f"calibration-rechecked-test {t}\n" for t in tests)
        stamp(recheck_log, output)
        coverage.append(regions)
    if release is not None and status == 0:
        # The measurement ran uninstrumented: a smoke slice of the same test, one thread, on
        # the instrumented binary says which code it runs. Its logs and tallies are discarded,
        # and so is its verdict: a test's assertions are stated for the measured replicate
        # count, so a slice that fails one still executed the code it reports.
        slice_env = {k: v for k, v in base_env.items()
                     if k not in ("ANTECEDENT_CALIBRATION_TALLY_OUT", "ANTECEDENT_CALIBRATION_PRIOR_TALLIES",
                                  "ANTECEDENT_CALIBRATION_REPLICATE_START")}
        slice_env.update({"ANTECEDENT_CALIBRATION_NSIM": str(min(SLICE_NSIM, first)),
                          "ANTECEDENT_CALIBRATION_SMOKE": "1", "ANTECEDENT_CALIBRATION_THREADS": "1"})
        _, slice_output, regions, problem = instrumented_run(
            spec["binary"], libtest_args(group), cwd=Path(spec["cwd"]), env=slice_env,
            tools=spec["tools"], merge_output=True, failed_runs_count=True)
        if regions is None or ran_tests(slice_output) < 1:
            problems.append(f"the coverage slice of {log} ran no test or could not be read: {problem}")
            status = 1
        coverage = [regions or {}]
    if release is not None and status == 0 and group.assays and not spec["smoke"]:
        publication.write_text(json.dumps({
            "sha": spec["sha"], "binary": release, "test": group.tests[0],
            "assays": [list(assay) for assay in group.assays],
        }), encoding="utf-8")
    return {"status": status, "rechecked": rechecked, "problems": problems,
            "coverage": merge_coverage(*coverage)}


def sharded_extension(run, args: list[str], env: dict[str, str], *, start: int, end: int, shards: int,
                      prior: Path | None, tally_out: Path, work_dir: Path):
    """Replicates `start..end` of a job as parallel shards plus an asserting tail extension.

    `run(args, env)` is a measurement run (status, output, regions, problem). `env` carries
    `ANTECEDENT_CALIBRATION_NSIM=end`; `prior` is the tally file of the run that computed
    `0..start` (`None` at 0). The shards run concurrently on empty tallies
    (calibration_shards.py), their states merge onto `prior`, and the tail extension runs
    from the merge, writing `tally_out` and printing the lines of one run over the range.
    Returns `(status, output, regions, problem, equivalent_seconds)`, or `None` when the range is
    too small to split or the shards could not be merged: the caller then runs it whole."""
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    import calibration_shards as shard
    from evidence_capture import merge_coverage as merge_regions

    plan = shard.plan_ranges(start, end, shards)
    if plan is None:
        return None
    ranges, (tail_start, _) = plan
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    base = {k: v for k, v in env.items()
            if k not in (shard.PRIOR_ENV, shard.START_ENV, shard.END_ENV, shard.TALLY_ENV)}
    # A shard is one worker; the tail runs on the cores the shards used.
    shard_env = {**base, "ANTECEDENT_CALIBRATION_THREADS": "1"}
    tail_env = {**base, "ANTECEDENT_CALIBRATION_THREADS": str(max(1, min(shards, os.cpu_count() or 1)))}

    def one(bounds: tuple[int, int]):
        out = work_dir / f"{bounds[0]}-{bounds[1]}.tallies.jsonl"
        begun = time.monotonic()
        status, output, regions, problem = run(args, {**shard_env, shard.START_ENV: str(bounds[0]),
                                                      shard.END_ENV: str(bounds[1]), shard.TALLY_ENV: str(out)})
        return bounds, out, status, output, regions, time.monotonic() - begun

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        done = list(pool.map(one, ranges))
    if any(status != 0 or passed_tests(output) < 1 for _, _, status, output, _, _ in done):
        return None
    try:
        merged = shard.merge(shard.load_states(prior) if prior is not None else None,
                             [(a, b, shard.load_states(out)) for (a, b), out, *_ in done])
    except (shard.ShardError, KeyError, ValueError):
        return None
    merged_path = work_dir / "merged.tallies.jsonl"
    shard.write_states(merged_path, merged)
    begun = time.monotonic()
    status, output, regions, problem = run(args, {**tail_env, shard.START_ENV: str(tail_start),
                                                  shard.PRIOR_ENV: str(merged_path), shard.TALLY_ENV: str(tally_out)})
    tail_seconds = time.monotonic() - begun
    # What one unsharded run of the range would have taken on the shard's threads.
    seconds = sum(item[5] for item in done) + tail_seconds
    covered = [r for _, _, _, _, r, _ in done if r] + ([regions] if regions else [])
    return status, output, merge_regions(*covered) if covered else regions, problem, seconds


# ---------------------------------------------------------------------- running tasks

@dataclass(frozen=True)
class Task:
    group: GroupSpec
    point: int | None  # grid point, or None for a group measured once
    threads: int = 1  # `map_replicates` workers (ANTECEDENT_CALIBRATION_THREADS)
    nsim: int | None = None  # first-pass replicates; None: the gate's rule
    shards: int = 1  # parallel replicate shards of the first pass and the recheck (calibration_shards.py)

    @property
    def key(self) -> tuple[int, int | None]:
        return self.group.index, self.point


BUILDS = "evidence-builds.json"


def coverage_path(stem: Path) -> Path:
    return stem.with_name(stem.name + ".coverage.json")


def build_target_selection(
    groups: list[GroupSpec], tasks: list[Task], shared_groups: str | None,
) -> list[tuple[str, str, str]]:
    """Select canonical binaries. A fixed group list lets probes and full runs share one build."""
    requested = {t.group.build_target for t in tasks}
    by_label = {g.label: g.build_target for g in groups}
    # Formal and probe launchers strip calibration variables from the child
    # environment. This setting belongs to the scheduler, before any test starts.
    if shared_groups is None:
        shared_groups = os.environ.get("ANTECEDENT_CALIBRATION_BUILD_GROUPS")
    if shared_groups is None:
        return sorted(requested)
    labels = json.loads(shared_groups)
    if not isinstance(labels, list) or not all(isinstance(label, str) and label in by_label for label in labels):
        raise ValueError("shared calibration build groups must be a JSON list of registered group labels")
    selected = {by_label[label] for label in labels}
    if missing := requested - selected:
        raise ValueError(f"shared calibration build omits requested targets: {sorted(missing)}")
    return sorted(selected)


def execute(root: Path, tasks: list[Task], *, env: dict[str, str], log_dir: Path, jobs: int,
            first_nsim: int, recheck_nsim: int, acceptance_nsim: int = 2000, smoke: bool = False,
            confirm: bool = False, decision_context: str | None = None, on_done=None,
            release: bool = True) -> dict:
    """Build every task's test binary in one Nix derivation from clean HEAD, then measure
    the tasks in the order given, `jobs` at a time, through the shared runner.

    Each task's logs land under `log_dir` with the code regions its runs executed beside
    them (`<stem>.coverage.json`), and the build records in `log_dir/evidence-builds.json`,
    so the collector binds every record it accepts to the items its measurement ran.
    `on_done(task, result)` is called as each task finishes. Returns `{task.key: result}`.
    With `release` (the default) the replicates run on the uninstrumented release build of
    the same source and the instrumented binary runs a coverage slice (module docstring)."""
    import json
    from concurrent.futures import as_completed
    from dataclasses import asdict

    import evidence_capture
    from evidence_platforms import validate_build
    from nix_evidence_build import build_committed_targets
    from nix_evidence_source import _clean_head

    root = root.resolve()
    if not tasks:
        return {}
    if not smoke:
        # A formal measurement carries the complete frozen decision context, whoever calls.
        import calibration_family
        from calibration_preflight import validate_inherited
        validate_inherited(decision_context, calibration_family.current_config(root))
    sha, _ = _clean_head(root)
    # Plan and build only the selected target set. A caller can request an
    # explicit shared build for several consecutive runs of the same source.
    groups = load_groups(root)
    targets = build_target_selection(groups, tasks, env.get("ANTECEDENT_CALIBRATION_BUILD_GROUPS"))
    features = build_features(root, [*groups, *(t.group for t in tasks)])
    built = build_committed_targets(root, targets, features=features)
    for record in built.values():
        validate_build(root, record)
    if release:
        from nix_evidence_build import attach_release_builds
        attach_release_builds(root, built)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / BUILDS).write_text(json.dumps({"|".join(k): v for k, v in built.items()}, sort_keys=True),
                                  encoding="utf-8")
    acceptance = Acceptance.load(root)
    parent_protocol = env.get("ANTECEDENT_PARENT_PROTOCOL_VERSION", "2")
    # `env` is the caller's whole environment for the tests; the runner sets the profile.
    base = {**env, "ANTECEDENT_CALIBRATION_SHA": sha, "RUST_TEST_THREADS": "1"}
    base.pop("ANTECEDENT_CALIBRATION_BUILD_GROUPS", None)
    if decision_context:
        base["ANTECEDENT_CALIBRATION_DECISION_CONFIG"] = decision_context
    if confirm:
        base["ANTECEDENT_CALIBRATION_CONFIRMATION"] = "1"
    if smoke:
        base["ANTECEDENT_CALIBRATION_SMOKE"] = "1"
    evidence_capture.configure(jobs)
    futures = {}
    for task in tasks:
        record = built[task.group.build_target]
        output = Path(record["artifact"]["output"])
        nsim = task.nsim if task.nsim is not None else first_pass_nsim(
            task.group, task.point, acceptance, first=first_nsim, acceptance_nsim=acceptance_nsim,
            smoke=smoke, parent_protocol=parent_protocol)
        spec = {
            "group": asdict(task.group), "point": task.point,
            "stem": str(stem_of(log_dir, task.group, task.point, confirm)),
            "binary": str(output / record["artifact"]["binary"]),
            "release_binary": (str(Path(record["release"]["output"]) / record["release"]["binary"])
                               if "release" in record else None),
            "cwd": str(root / "crates" / task.group.package),
            "env": {**base, "ANTECEDENT_CALIBRATION_THREADS": str(task.threads)},
            "tools": {name: str(output / "bin" / name) for name in ("llvm-profdata", "llvm-cov")},
            "first_nsim": nsim, "recheck_nsim": recheck_nsim, "smoke": smoke, "sha": sha,
            "decision_context": decision_context, "shards": task.shards,
        }
        futures[evidence_capture.submit(_timed_measure, spec)] = task
    results = {}
    for future in as_completed(futures):
        task = futures[future]
        result = future.result()
        stem = stem_of(log_dir, task.group, task.point, confirm)
        coverage_path(stem).write_text(json.dumps(
            {path: sorted(regions) for path, regions in sorted(result["coverage"].items())}), encoding="utf-8")
        results[task.key] = result
        if on_done is not None:
            on_done(task, result)
    if _clean_head(root)[0] != sha:
        raise SystemExit("measurement source changed during execution; raw logs are retained")
    return results


def _timed_measure(spec: dict) -> dict:
    import time
    begin = time.monotonic()
    result = measure(spec)
    result["seconds"] = time.monotonic() - begin
    return result


# ---------------------------------------------------------------------- binding records

def record_runs(log_dir: Path) -> dict[str, set[str]]:
    """Record id -> the task stems (`<group>[.p<k>][.confirm]`) whose logs emitted it."""
    import json
    runs: dict[str, set[str]] = {}
    for log in log_dir.glob("*.log"):
        stem = log.name.removesuffix(".log").removesuffix(".recheck")
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("calibration-record "):
                runs.setdefault(str(json.loads(line.split(" ", 1)[1])["id"]), set()).add(stem)
    return runs


def run_evidence(root: Path, log_dir: Path, stems: set[str]) -> tuple[dict, dict]:
    """The Nix build record and the executed regions behind a record measured by `stems`:
    every stem must come from one test binary and carry its coverage."""
    import json
    by_safe = {g.safe: g for g in load_groups(root)}
    builds = json.loads((log_dir / BUILDS).read_text(encoding="utf-8"))
    targets, regions = set(), {}
    for stem in stems:
        safe = re.sub(r"(\.p[012])?(\.confirm)?$", "", stem)
        group = by_safe.get(safe)
        path = log_dir / f"{stem}.coverage.json"
        if group is None or not path.is_file():
            raise RuntimeError(f"no measured coverage for {stem}")
        targets.add(group.build_target)
        for source, points in json.loads(path.read_text(encoding="utf-8")).items():
            regions.setdefault(source, set()).update(tuple(p) for p in points)
    if len(targets) != 1:
        raise RuntimeError(f"a record is measured by several test binaries: {sorted(targets)}")
    built = builds["|".join(targets.pop())]
    # The instrumented binary reports the sandbox's source paths; the items a record is
    # bound to are selected in the checkout, whose files must equal that source.
    from nix_evidence_source import map_coverage_sources
    return built, map_coverage_sources(regions, Path(built["source"]["store_path"]), root)
