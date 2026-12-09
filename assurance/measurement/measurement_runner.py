"""Measuring one measurement group at one grid point: its first pass and, when the
harness asks for it, its recheck.

A unit of work runs the group's Nix-built test binary through the shared runner
(`evidence_capture`) and writes the same files the collector,
the decision audit and the probe read: `<stem>.log`, `<stem>.tallies.jsonl` and,
after a recheck, `<stem>.recheck.log` and `<stem>.recheck.tallies.jsonl`, each log
ending in its `measurement-measured-at` stamp (and decision context). It returns the
code regions its runs executed, so each record it emits is bound to the items its
measurement depended on.

With a release build (`assurance/measurement/measurement-release.nix`) the replicates run on that
uninstrumented, optimized binary. The instrumented binary of the same source runs a
single diagnostic replicate when it returns every exact declared product, otherwise
it uses the existing `SLICE_NSIM` slice. Instrumentation runs on one thread because
counters in hot loops cost several times the work. Its records bind the transitive
bodies of reachable callees (`evidence_items.Selection.callee_bodies`).
Release preflight checks the publication trace and emitted records. It does not collect
executed regions because those checks do not read them and preflight earns no receipt.

The first pass runs `first_nsim` replicates. When it passes, ran at least one test,
is not a smoke run, ran fewer than `recheck_nsim` replicates and printed
`measurement-recheck`, the recheck extends it: the harness computes only the replicates
the previous look did not and folds them onto its tallies
(crates/antecedent/tests/common/measurement.rs), so the recheck's lines equal a fresh
run's. When the frozen protocol registers a look between the two (`interim_nsim`), the
recheck first extends the first pass to that look. A job that is no longer asking for a
recheck there is decided at that look: its log and tallies are published as
`<stem>.recheck.log` and `<stem>.recheck.tallies.jsonl`, the verdict the collector takes.
A job that still asks extends the interim look to `recheck_nsim`; the interim look is then
kept as `<stem>.interim.log` and `<stem>.interim.tallies.jsonl`, so its raw decisions stay
auditable beside the final look's. A group with multiple tests rechecks only the tests that
asked, when their names are available, and writes them in `measurement-rechecked-test`
lines; each look reruns only the tests the look before it asked about.
A `whole` group pools across its replicates and
cannot be extended or sharded; its recheck is one whole run at `recheck_nsim` on the same
seeds, with no interim look: the interim run would be another whole run that its recheck
could not reuse. The recheck keeps the worker count the scheduler reserved for the job
(`recheck_threads`): the core budget still holds that reservation until the job
returns, so the recheck does not take cores the budget did not admit. A long job is
widened before it starts, and a sharded job already occupies one core per shard.
An extendable release run checkpoints each validated look before extending it
(`<stem>.first-pass.json`, `<stem>.interim-pass.json`). An interrupted recheck can then
resume without rerunning the replicate ranges of the validated looks.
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


import collections
import hashlib
import json
import os
import re
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from _repo import parse_toml

GROUPS = "assurance/measurement/measurement_groups.toml"
ACCEPTANCE = "release/acceptance_manifest.toml"
_PASSED = re.compile(r"^test result: ok\. (\d+) passed", re.M)
_RAN = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed", re.M)
_RECHECK = re.compile(r"^measurement-recheck ", re.M)
_RECHECK_TEST = re.compile(r"^measurement-recheck-test (\S+)", re.M)
_REPLICATED = {"replicated_interval", "replicated_statistical_test"}
# Replicates the instrumented binary runs, single-threaded, beside a release-binary measurement.
SLICE_NSIM = 16
# Test targets whose outer replicate map has a fixed budget, the acceptance count, at
# every grid point: a first pass of any other size is not the look they report. The
# treatment-inference diagnostics measure at least 2,000 attempts, the registered look
# their error-rate decisions are made at.
FIXED_BUDGET_TARGETS = frozenset(
    {"adaptive_whole_procedure_measurement", "treatment_inference_measurement"}
)


def _final_look_only(group: "GroupSpec") -> bool:
    """A group measuring a functional whose records the collector accepts only from the final
    attempt count (`panel_prediction_problem`), so no earlier look could decide it.

    A group declaring no assays is a precision or diagnostic group: the collector keys that
    rule on the functional a record names, and only source-declared assays name the panel
    functionals, so an undeclared group has no panel record to refuse and keeps the
    interim look."""
    from measurement_decision import PANEL_NOMINAL_FUNCTIONALS

    return any(
        functional in PANEL_NOMINAL_FUNCTIONALS for _, functional, _ in group.assays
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
    assays: tuple[
        tuple[str, str, str], ...
    ] = ()  # (typed owner, functional, coverage id)

    @property
    def build_target(self) -> tuple[str, str, str]:
        return (
            (self.package, "lib", "")
            if self.target == "lib"
            else (self.package, "test", self.target)
        )

    @property
    def safe(self) -> str:
        return self.label.translate(str.maketrans(" /:", "___"))


# Calls of `load_groups`, for tests that bound how often a run reads the group table.
LOAD_GROUPS_CALLS = [0]


def load_groups(root: Path) -> list[GroupSpec]:
    """Every runnable group of the gate table and the source declarations (seconds: it
    reads every measurement test file); a run reads it once and passes it on."""
    from measurement_family import group_slots
    from measurement_source_groups import source_groups

    LOAD_GROUPS_CALLS[0] += 1
    table = parse_toml((root / GROUPS).read_text(encoding="utf-8"))
    slots = group_slots(table, source_groups(root))
    return [
        GroupSpec(
            index=i,
            label=r["label"],
            package=r["package"],
            target=r["target"],
            features=tuple(r.get("features", ())),
            tests=tuple(r["tests"]) if "tests" in r else None,
            ignored=bool(r["ignored"]),
            grid=bool(r["grid"]),
            whole=bool(r.get("whole", False)),
            source=r.get("source"),
            assays=tuple(r.get("assays", ())),
        )
        for i, r in slots
        if r is not None
    ]


def build_features(
    root: Path, groups: list[GroupSpec]
) -> dict[tuple[str, str, str], list[str]]:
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
    """The replicate minima `release/acceptance_manifest.toml` binds to measurement tests."""

    tests: frozenset[str]  # bound tests: their base point runs the acceptance count
    grid_tests: frozenset[str]  # bound at all three grid sizes (n, 2n, 4n)
    point_tests: frozenset[tuple[str, int]]  # bound at an explicit non-base grid point

    @classmethod
    def load(cls, root: Path) -> Acceptance:
        cases = parse_toml((root / ACCEPTANCE).read_text(encoding="utf-8"))["case"]
        bound = [
            c
            for c in cases
            if c["expected"]["kind"] in _REPLICATED
            and c["evidence"]["status"] == "bound"
        ]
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
        grid = {
            t
            for t, v in sizes.items()
            if len(v) == 3 and sorted(v) == [min(v), 2 * min(v), 4 * min(v)]
        }
        return cls(
            frozenset(name(c) for c in bound), frozenset(grid), frozenset(points)
        )


def first_pass_nsim(
    group: GroupSpec,
    point: int | None,
    acceptance: Acceptance,
    *,
    first: int,
    acceptance_nsim: int,
    smoke: bool,
    parent_protocol: str = "2",
) -> int:
    """Replicates of a first pass (the gate's former `first_pass_nsim`)."""
    test = group.label.partition(": ")[2]
    if not smoke and group.target in FIXED_BUDGET_TARGETS:
        return max(first, acceptance_nsim)
    if point in (0, 2):
        # Legacy parent records replay the version-1 400/2000/400 plan.
        if parent_protocol == "1" and group.label.startswith(
            "sample_split_parent_set_effect_measurement:"
        ):
            return first
        if (
            test not in acceptance.grid_tests
            and (test, point) not in acceptance.point_tests
        ):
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


_PROGRESS = re.compile(r"^(test \S+ \.\.\. )(?=measurement-)", re.M)


def log_lines(output: str) -> str:
    """The output with libtest's `test name ... ` progress prefix on a line of its own.

    Under `--nocapture` libtest writes that prefix without a newline, so the first line a
    test prints joins it; a `measurement-` line must start its own line to be read."""
    return _PROGRESS.sub(r"\1\n", output)


def source_assay_problem(
    group: GroupSpec, output: str, point: int | None
) -> str | None:
    """Require the emitted owner and functional to match the predeclared exact test."""
    if not group.assays:
        return None
    from collect_coverage_records import (
        measurement_owner,
        measurement_product,
        owned_attempts_problem,
        study_record_lines,
    )

    if group.source is None or not group.tests or len(group.tests) != 1:
        return "source measurement assays require an exact Rust definition"
    expected = {
        rid: (unit.replace(":", "\t", 1), product)
        for unit, product, rid in group.assays
    }
    # A one-run group leaves the environment unset. The Rust harness then uses
    # BASE_GRID_POINT (1), distinct from an explicit low-grid run (0).
    expected_point = 1 if point is None else point
    seen = set()
    try:
        for record in study_record_lines(log_lines(output)):
            rid = record["id"]
            if (
                rid in seen
                or rid not in expected
                or record["test"] != f"{group.source}::{group.tests[0]}"
                or (measurement_owner(record), measurement_product(record))
                != expected[rid]
                or type(record.get("grid_point")) is not int
                or record["grid_point"] != expected_point
                or owned_attempts_problem(record) is not None
            ):
                return f"{rid}: measurement differs from its source-declared test, unit, product or grid"
            seen.add(rid)
    except (KeyError, TypeError, ValueError) as error:
        return f"invalid source-declared measurement receipt: {error}"
    if (missing := expected.keys() - seen) and not _RECHECK.search(output):
        return f"source-declared measurement assays did not return: {sorted(missing)}"
    return None


def source_publication_problem(
    group: GroupSpec, trace: Path, binary: Path, output: str
) -> str | None:
    """The exact scoring process must return the Rust publisher it claims to score."""
    from collect_coverage_records import study_record_lines
    from evidence_trace_receipts import observations

    (test,) = group.tests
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
    return "".join(
        line
        for line in output.splitlines(keepends=True)
        if not line.startswith(("measurement-record ", "measurement-design-counts "))
    )


def ran_tests(output: str) -> int:
    """Tests that ran to a verdict, passed or failed: a failure's verdict can follow the
    test's own output on a later line, so the summary line is what counts them."""
    return sum(int(p) + int(f) for p, f in _RAN.findall(output))


def stem_of(log_dir: Path, group: GroupSpec, point: int | None, confirm: bool) -> Path:
    suffix = "" if point is None else f".p{point}"
    return log_dir / f"{group.safe}{suffix}{'.confirm' if confirm else ''}"


def recheck_threads(threads: int) -> int:
    """Workers for a recheck: the count the scheduler reserved for this job.

    The recheck runs inside the same job, and the core budget holds that reservation
    until the job returns. A first pass that projects a long recheck used to raise
    this count toward every core while the budget still treated the job as its
    original claim, so a batch of long rechecks oversubscribed the machine.
    """
    return max(1, threads)


def coverage_slice(spec: dict, group: GroupSpec, base_env: dict[str, str]):
    """Capture dependency regions, keeping formal scoring on the release binary."""
    import tempfile

    from evidence_capture import instrumented_run

    env = {
        k: v
        for k, v in base_env.items()
        if k
        not in (
            "ANTECEDENT_MEASUREMENT_TALLY_OUT",
            "ANTECEDENT_MEASUREMENT_PRIOR_TALLIES",
            "ANTECEDENT_MEASUREMENT_REPLICATE_START",
        )
    }
    env.update(
        {
            "ANTECEDENT_MEASUREMENT_NSIM": str(min(SLICE_NSIM, spec["first_nsim"])),
            "ANTECEDENT_MEASUREMENT_SMOKE": "1",
            "ANTECEDENT_MEASUREMENT_THREADS": "1",
        }
    )
    binary = spec["binary"]
    args = libtest_args(group)

    def capture(run_env):
        return instrumented_run(
            binary,
            args,
            cwd=Path(spec["cwd"]),
            env=run_env,
            tools=spec["tools"],
            merge_output=True,
            failed_runs_count=True,
        )

    if group.assays and not spec["smoke"]:
        with tempfile.TemporaryDirectory(
            prefix="antecedent-calibration-slice-"
        ) as scratch:
            trace = Path(scratch) / "returned.tsv"
            status, output, regions, problem = capture(
                {
                    **env,
                    "ANTECEDENT_MEASUREMENT_NSIM": "1",
                    "ANTECEDENT_EVIDENCE_TRACE": str(trace),
                }
            )
            if (
                status == 0
                and regions
                and passed_tests(output)
                and source_assay_problem(group, output, spec["point"]) is None
                and source_publication_problem(group, trace, Path(binary), output)
                is None
            ):
                return output, regions, problem
    _, output, regions, problem = capture(env)
    return output, regions, problem


def capture_regions(spec: dict) -> tuple[dict | None, str | None]:
    """Use or record one instrumented slice for this exact grid execution."""
    stem = Path(spec["stem"])
    cache = stem.with_name(stem.name + ".coverage-slice.json")
    group = GroupSpec(**spec["group"])
    env = {
        key: value
        for key, value in spec["env"].items()
        if key
        not in ("ANTECEDENT_MEASUREMENT_GRID_POINT", "ANTECEDENT_MEASUREMENT_THREADS")
    }
    if spec["point"] is not None:
        env["ANTECEDENT_MEASUREMENT_GRID_POINT"] = str(spec["point"])
    # The Nix store path identifies the exact instrumented binary. The remaining
    # inputs identify the slice's entry point, data grid and decision environment.
    inputs = {
        key: spec[key]
        for key in ("sha", "binary", "cwd", "tools", "group", "first_nsim", "smoke")
    }
    inputs["decision_context"] = spec.get("decision_context")
    inputs["env"] = env
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    identity = hashlib.sha256(encoded).hexdigest()
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["schema"] == 1 and saved["identity"] == identity:
            regions = saved["regions"]
            packed = json.dumps(regions, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
            if hashlib.sha256(packed).hexdigest() == saved["digest"]:
                return {
                    source: {tuple(point) for point in points}
                    for source, points in regions.items()
                }, None
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        pass
    output, regions, problem = coverage_slice(spec, group, env)
    if (
        regions is None
        or ran_tests(output) < 1
        or (spec.get("capture_only") and not regions)
    ):
        return (
            None,
            f"the coverage slice of {stem}.log ran no test or could not be read: {problem}",
        )
    if not spec.get("capture_only"):
        return regions, None
    ordered = {source: sorted(points) for source, points in regions.items()}
    packed = json.dumps(ordered, sort_keys=True, separators=(",", ":")).encode("utf-8")
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema": 1,
                "identity": identity,
                "regions": ordered,
                "digest": hashlib.sha256(packed).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    temporary.replace(cache)
    return regions, None


def _first_pass_checkpoint(identity: str, log: Path, tallies: Path) -> dict:
    def digest(path: Path) -> str:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    return {"identity": identity, "log": digest(log), "tallies": digest(tallies)}


def _published_result(
    spec: dict,
    group: GroupSpec,
    publication: Path,
    log: Path,
    recheck_log: Path,
    interim_log: Path | None = None,
) -> bool | None:
    """Recover a successful scoring process whose coordinator lost its verdict.

    The witness is written only after the release test checked the actual producer.
    Require the original look sizes and the frozen decision context from its logs.
    """
    context = spec.get("decision_context")
    release = spec.get("release_binary")
    if not (
        release
        and context
        and group.assays
        and group.tests
        and not spec["smoke"]
        and not spec.get("preflight", False)
    ):
        return None

    def checked_output(path: Path, planned: int) -> str:
        output = path.read_text(encoding="utf-8")
        lines = output.splitlines()
        if (
            lines[-2:]
            != [
                f"measurement-measured-at {spec['sha']}",
                f"measurement-decision-context {context}",
            ]
            or passed_tests(output) != 1
            or source_assay_problem(group, output, spec["point"])
        ):
            raise ValueError("unmatched measurement log")
        decisions = [
            json.loads(line.removeprefix("measurement-decision "))
            for line in lines
            if line.startswith("measurement-decision ")
        ]
        point = 1 if spec["point"] is None else spec["point"]
        if not decisions or any(
            row["measured_at"] != spec["sha"]
            or row["test"] != group.tests[0]
            or row["grid_point"] != point
            or row["decision_protocol"]["planned_replicates"] != planned
            for row in decisions
        ):
            raise ValueError("unmatched measurement look")
        return output

    interim = _interim_look(spec, group)
    try:
        if json.loads(publication.read_text(encoding="utf-8")) != {
            "sha": spec["sha"],
            "binary": release,
            "test": group.tests[0],
            "assays": [list(assay) for assay in group.assays],
        }:
            return None
        output = checked_output(log, spec["first_nsim"])
        if spec["first_nsim"] < spec["recheck_nsim"] and _RECHECK.search(output):
            if not interim:
                checked_output(recheck_log, spec["recheck_nsim"])
                return True
            try:
                checked_output(recheck_log, spec["recheck_nsim"])
            except ValueError:
                # Decided at the interim look: the published recheck is that look, and asks for nothing.
                return (
                    True
                    if not _RECHECK.search(checked_output(recheck_log, interim))
                    else None
                )
            # Extended to the final look: the interim look it extended is kept and asked again.
            if interim_log is None or not _RECHECK.search(
                checked_output(interim_log, interim)
            ):
                return None
            return True
        return False if not recheck_log.exists() else None
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _interim_look(spec: dict, group: GroupSpec) -> int:
    """The registered look between a job's first pass and its final recheck, or 0 for none.

    A `whole` group pools across its replicates, so each of its looks is a whole run that the
    next cannot extend; it rechecks directly at the final look."""
    interim = int(spec.get("interim_nsim") or 0)
    if (
        group.whole
        or _final_look_only(group)
        or not spec["first_nsim"] < interim < spec["recheck_nsim"]
    ):
        return 0
    return interim


def measure(spec: dict) -> dict:
    """One (group, grid point): first pass, recheck when asked. Runs in a worker process.

    `spec` holds: group (GroupSpec fields), point, stem, binary, cwd, env, tools,
    first_nsim, recheck_nsim, smoke, sha, decision_context. Returns the verdict, the
    regions every run executed, and whether it rechecked."""
    from evidence_capture import instrumented_run, merge_coverage
    from measurement_shards import DuplicateTallyKey, PRIOR_ENV, START_ENV, load_states

    group = GroupSpec(**spec["group"])
    release = spec.get("release_binary")

    def measured_run(args: list[str], env: dict[str, str]):
        """A measurement run: on the release binary when there is one, else instrumented."""
        if release is None:
            return instrumented_run(
                spec["binary"],
                args,
                cwd=Path(spec["cwd"]),
                env=env,
                tools=spec["tools"],
                merge_output=True,
            )
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory(
            prefix="antecedent-calibration-trace-"
        ) as scratch:
            trace = Path(scratch) / "returned.tsv"
            # A formal run, and a preflight's smoke run, check the publication trace.
            traced = bool(group.assays) and (
                not spec["smoke"] or spec.get("preflight", False)
            )
            if traced:
                env = {**env, "ANTECEDENT_EVIDENCE_TRACE": str(trace)}
                if not spec.get("preflight", False):
                    env["ANTECEDENT_MEASUREMENT_PUBLICATIONS_ONLY"] = "1"
            done = subprocess.run(
                [release, *args],
                cwd=spec["cwd"],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            output = done.stdout or ""
            if done.returncode == 0 and traced:
                if problem := source_publication_problem(
                    group, trace, Path(release), output
                ):
                    return 1, _without_assay_records(log_lines(output)), {}, problem
            return done.returncode, output, {}, None

    stem = Path(spec["stem"])
    publication = stem.with_name(stem.name + ".publication.json")
    log, tallies = (
        stem.with_name(stem.name + ".log"),
        stem.with_name(stem.name + ".tallies.jsonl"),
    )
    checkpoint = stem.with_name(stem.name + ".first-pass.json")
    recheck_log = stem.with_name(stem.name + ".recheck.log")
    recheck_tallies = stem.with_name(stem.name + ".recheck.tallies.jsonl")
    # The interim look, kept only while a job extends it to the final look.
    interim = _interim_look(spec, group)
    interim_log = stem.with_name(stem.name + ".interim.log")
    interim_tallies = stem.with_name(stem.name + ".interim.tallies.jsonl")
    interim_checkpoint = stem.with_name(stem.name + ".interim-pass.json")
    if spec.get("resume_publications"):
        rechecked = _published_result(
            spec, group, publication, log, recheck_log, interim_log
        )
        if rechecked is not None:
            regions, problem = capture_regions(spec)
            return {
                "status": int(problem is not None),
                "rechecked": rechecked,
                "problems": [problem] if problem is not None else [],
                "coverage": regions or {},
                "recovered": True,
            }
    publication.unlink(missing_ok=True)
    # Shard states stay out of `log_dir/*.log`, which the collector reads.
    shards_dir = stem.parent / "shards" / stem.name
    for stale in (recheck_tallies, recheck_log):
        stale.unlink(missing_ok=True)
    base_env = {
        k: v for k, v in spec["env"].items() if k != "ANTECEDENT_MEASUREMENT_GRID_POINT"
    }
    if spec["point"] is not None:
        base_env["ANTECEDENT_MEASUREMENT_GRID_POINT"] = str(spec["point"])

    def stamp(path: Path, text: str) -> None:
        lines = [
            log_lines(text).rstrip("\n") + "\n" if text else "",
            f"measurement-measured-at {spec['sha']}\n",
        ]
        if spec.get("decision_context"):
            lines.append(f"measurement-decision-context {spec['decision_context']}\n")
        path.write_text("".join(lines), encoding="utf-8", newline="\n")

    def run_look(args, env, tally_out, directory, prior=None, start=0):
        try:
            if prior is not None:
                load_states(prior)
            if shards > 1 and not group.whole:
                result = sharded_extension(
                    measured_run,
                    args,
                    env,
                    start=start if prior is not None else 0,
                    end=int(env["ANTECEDENT_MEASUREMENT_NSIM"]),
                    shards=shards,
                    prior=prior,
                    tally_out=tally_out,
                    work_dir=directory,
                )
                if result is not None:
                    return result[:4]
        except DuplicateTallyKey:
            # Multiple construction variants can share a tally label. Run this look at its
            # registered replicate count without restoring an ambiguous partial state.
            fresh_env = {
                key: value
                for key, value in env.items()
                if key not in (START_ENV, PRIOR_ENV)
            }
            threads = int(fresh_env.get("ANTECEDENT_MEASUREMENT_THREADS", "1"))
            fresh_env["ANTECEDENT_MEASUREMENT_THREADS"] = str(max(shards, threads))
            return measured_run(args, fresh_env)
        except (KeyError, OSError, ValueError) as error:
            return 1, "", None, f"invalid prior tally: {error}"
        return measured_run(args, env)

    first = spec["first_nsim"]
    env = {
        **base_env,
        "ANTECEDENT_MEASUREMENT_NSIM": str(first),
        "ANTECEDENT_MEASUREMENT_TALLY_OUT": str(tallies),
    }
    args = libtest_args(group)
    shards = int(spec.get("shards", 1))
    resumable = release is not None and not group.whole and not spec["smoke"]
    reuse = False
    identity = ""
    if resumable:
        identity = _shard_identity(
            [
                release,
                spec["cwd"],
                spec["sha"],
                spec.get("decision_context") or "",
                *args,
            ],
            {k: v for k, v in env.items() if k != "ANTECEDENT_MEASUREMENT_THREADS"},
            (0, first),
        )
        try:
            reuse = json.loads(
                checkpoint.read_text(encoding="utf-8")
            ) == _first_pass_checkpoint(identity, log, tallies)
        except (OSError, ValueError):
            pass
    if not reuse:
        # Every later look extends this first pass, so none of them outlives it.
        for stale in (interim_log, interim_tallies, interim_checkpoint):
            stale.unlink(missing_ok=True)
    if reuse:
        status, output, regions, problem = 0, log.read_text(encoding="utf-8"), {}, None
    else:
        checkpoint.unlink(missing_ok=True)
        tallies.unlink(missing_ok=True)
        status, output, regions, problem = run_look(
            args, env, tallies, shards_dir / "first"
        )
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
    if not reuse:
        stamp(log, output)
    coverage = [regions]
    rechecked = False
    decided_nsim = first
    asks = (
        status == 0
        and not spec["smoke"]
        and first < spec["recheck_nsim"]
        and bool(_RECHECK.search(output))
    )
    if not asks:
        for stale in (interim_log, interim_tallies, interim_checkpoint):
            stale.unlink(missing_ok=True)
    if asks:
        rechecked = True
        if resumable and not reuse and tallies.is_file():
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(_first_pass_checkpoint(identity, log, tallies)),
                encoding="utf-8",
            )
            temporary.replace(checkpoint)
        threads = int(base_env.get("ANTECEDENT_MEASUREMENT_THREADS", "1"))
        # A `whole` group pools across its replicates and cannot be extended: its recheck
        # is one whole run at the recheck count, on the same seeds.
        whole = group.whole

        def extend(
            planned: int,
            begin: int,
            prior: Path,
            request: str,
            out_log: Path,
            out_tallies: Path,
            directory: Path,
            may_reuse: bool = False,
        ):
            """Extend the look before this one (`begin` replicates, tallies `prior`, whose
            output `request` asked for it) to `planned`: status, output, regions, tests."""
            requested = set(_RECHECK_TEST.findall(request))
            tests = (
                sorted(requested)
                if (
                    group.tests is None
                    or len(group.tests) > 1
                    and requested.issubset(group.tests)
                )
                else []
            )
            stage_env = {
                **base_env,
                "ANTECEDENT_MEASUREMENT_NSIM": str(planned),
                "ANTECEDENT_MEASUREMENT_THREADS": str(recheck_threads(threads)),
                "ANTECEDENT_MEASUREMENT_TALLY_OUT": str(out_tallies),
            }
            if not whole:
                stage_env["ANTECEDENT_MEASUREMENT_REPLICATE_START"] = str(begin)
                stage_env["ANTECEDENT_MEASUREMENT_PRIOR_TALLIES"] = str(prior)
            stage_args = libtest_args(group, tests)
            if may_reuse and resumable:
                stage_identity = _shard_identity(
                    [
                        release,
                        spec["cwd"],
                        spec["sha"],
                        spec.get("decision_context") or "",
                        *stage_args,
                    ],
                    {
                        k: v
                        for k, v in stage_env.items()
                        if k != "ANTECEDENT_MEASUREMENT_THREADS"
                    },
                    (begin, planned),
                )
                try:
                    kept = json.loads(
                        interim_checkpoint.read_text(encoding="utf-8")
                    ) == _first_pass_checkpoint(stage_identity, out_log, out_tallies)
                except (OSError, ValueError):
                    kept = False
                if kept:
                    return (
                        0,
                        out_log.read_text(encoding="utf-8"),
                        {},
                        tests,
                        stage_identity,
                    )
            else:
                stage_identity = ""
            out_log.unlink(missing_ok=True)
            out_tallies.unlink(missing_ok=True)
            stage_status, stage_output, stage_regions, stage_problem = run_look(
                stage_args,
                stage_env,
                out_tallies,
                directory,
                prior=prior if not whole else None,
                start=begin,
            )
            if stage_status == 0 and passed_tests(stage_output) < 1:
                problems.append(
                    f"no test ran for this group (renamed or filtered away): {out_log}"
                )
                stage_status = 1
            if stage_status == 0 and stage_regions is None:
                problems.append(
                    f"the coverage of {out_log} could not be read: {stage_problem}"
                )
                stage_status = 1
            if mismatch := source_assay_problem(group, stage_output, spec["point"]):
                problems.append(f"{group.label}: {mismatch}")
                stage_output = _without_assay_records(log_lines(stage_output))
                stage_status = 1
            stage_output += "".join(f"measurement-rechecked-test {t}\n" for t in tests)
            stamp(out_log, stage_output)
            return stage_status, stage_output, stage_regions, tests, stage_identity

        begin, prior, request = first, tallies, output
        decided = False
        if interim:
            status, output, regions, _, stage_identity = extend(
                interim,
                begin,
                prior,
                request,
                interim_log,
                interim_tallies,
                shards_dir / "interim",
                may_reuse=True,
            )
            coverage.append(regions)
            decided_nsim = interim
            if status == 0 and _RECHECK.search(output):
                # Still asking: the final look extends this one, which stays beside it.
                if resumable and interim_tallies.is_file() and stage_identity:
                    temporary = interim_checkpoint.with_suffix(".tmp")
                    temporary.write_text(
                        json.dumps(
                            _first_pass_checkpoint(
                                stage_identity, interim_log, interim_tallies
                            )
                        ),
                        encoding="utf-8",
                    )
                    temporary.replace(interim_checkpoint)
                begin, prior, request = interim, interim_tallies, output
            else:
                # Decided here (or failed here): this look is the verdict the collector takes.
                interim_log.replace(recheck_log)
                if interim_tallies.is_file():
                    interim_tallies.replace(recheck_tallies)
                interim_checkpoint.unlink(missing_ok=True)
                decided = True
        if not decided:
            status, output, regions, _, _ = extend(
                spec["recheck_nsim"],
                begin,
                prior,
                request,
                recheck_log,
                recheck_tallies,
                shards_dir / "recheck",
            )
            coverage.append(regions)
            decided_nsim = spec["recheck_nsim"]
    if release is not None and status == 0 and not spec.get("preflight", False):
        # The measurement ran uninstrumented: a smoke slice of the same test, one thread, on
        # the instrumented binary says which code it runs. Its logs and tallies are discarded,
        # and so is its verdict: a test's assertions are stated for the measured replicate
        # count, so a slice that fails one still executed the code it reports.
        regions, problem = capture_regions(spec)
        if problem is not None:
            problems.append(problem)
            status = 1
        coverage = [regions or {}]
    if release is not None and status == 0 and group.assays and not spec["smoke"]:
        publication.write_text(
            json.dumps(
                {
                    "sha": spec["sha"],
                    "binary": release,
                    "test": group.tests[0],
                    "assays": [list(assay) for assay in group.assays],
                }
            ),
            encoding="utf-8",
        )
    return {
        "status": status,
        "rechecked": rechecked,
        "decided_nsim": decided_nsim,
        "problems": problems,
        "coverage": merge_coverage(*coverage),
    }


def _shard_identity(
    args: list[str], env: dict[str, str], bounds: tuple[int, int]
) -> str:
    """What a shard's tallies depend on: its command, environment (source commit, decision
    context, grid point, replicate counts) and range. A kept shard is reused only under it."""
    text = json.dumps(
        {"args": args, "env": sorted(env.items()), "bounds": list(bounds)},
        sort_keys=True,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sharded_extension(
    run,
    args: list[str],
    env: dict[str, str],
    *,
    start: int,
    end: int,
    shards: int,
    prior: Path | None,
    tally_out: Path,
    work_dir: Path,
):
    """Replicates `start..end` of a job as parallel shards plus an asserting tail extension.

    `run(args, env)` is a measurement run (status, output, regions, problem). `env` carries
    `ANTECEDENT_MEASUREMENT_NSIM=end`; `prior` is the tally file of the run that computed
    `0..start` (`None` at 0). The shards run concurrently on empty tallies
    (measurement_shards.py), their states merge onto `prior`, and the tail extension runs
    from the merge, writing `tally_out` and printing the lines of one run over the range.

    A shard that passed keeps its tallies under `work_dir` with a marker of its identity
    (`_shard_identity`), so a failed shard, or a killed job, reruns only the ranges that did
    not finish. A failed shard is rerun once; if it fails again, or the states cannot merge,
    the job fails naming the shard and the error, and the passed shards' tallies stay for the
    next run. Duplicate tally keys are raised separately so the caller can run the entire
    look without restoring any partial tally. Returns `(status, output, regions, problem,
    equivalent_seconds)`, or `None` when the range is too small to split."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    import measurement_shards as shard
    from evidence_capture import merge_coverage as merge_regions

    plan = shard.plan_ranges(start, end, shards)
    if plan is None:
        return None
    ranges, (tail_start, _) = plan
    work_dir.mkdir(parents=True, exist_ok=True)
    base = {
        k: v
        for k, v in env.items()
        if k not in (shard.PRIOR_ENV, shard.START_ENV, shard.END_ENV, shard.TALLY_ENV)
    }
    # A shard is one worker; the tail runs on the cores the shards used.
    shard_env = {**base, "ANTECEDENT_MEASUREMENT_THREADS": "1"}
    tail_env = {
        **base,
        "ANTECEDENT_MEASUREMENT_THREADS": str(max(1, min(shards, os.cpu_count() or 1))),
    }

    def paths(bounds: tuple[int, int]) -> tuple[Path, Path]:
        stem = work_dir / f"{bounds[0]}-{bounds[1]}"
        return stem.with_name(stem.name + ".tallies.jsonl"), stem.with_name(
            stem.name + ".done.json"
        )

    def kept(bounds: tuple[int, int]):
        out, marker = paths(bounds)
        try:
            done = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            done.get("identity") != _shard_identity(args, shard_env, bounds)
            or not out.is_file()
        ):
            return None
        regions = {
            path: {tuple(p) for p in points}
            for path, points in done.get("regions", {}).items()
        }
        return (
            bounds,
            out,
            0,
            done.get("output", ""),
            regions,
            float(done.get("seconds", 0.0)),
        )

    def one(bounds: tuple[int, int]):
        out, marker = paths(bounds)
        marker.unlink(missing_ok=True)
        begun = time.monotonic()
        status, output, regions, problem = run(
            args,
            {
                **shard_env,
                shard.START_ENV: str(bounds[0]),
                shard.END_ENV: str(bounds[1]),
                shard.TALLY_ENV: str(out),
            },
        )
        seconds = time.monotonic() - begun
        if status == 0 and passed_tests(output) >= 1:
            marker.write_text(
                json.dumps(
                    {
                        "identity": _shard_identity(args, shard_env, bounds),
                        "output": output,
                        "seconds": seconds,
                        "regions": {
                            path: sorted(points)
                            for path, points in (regions or {}).items()
                        },
                    }
                ),
                encoding="utf-8",
            )
        return bounds, out, status, output, regions, seconds, problem

    def failed(item) -> bool:
        return item[2] != 0 or passed_tests(item[3]) < 1

    outcomes: dict[tuple[int, int], tuple] = {}
    for bounds in ranges:
        if (reused := kept(bounds)) is not None:
            outcomes[bounds] = (*reused, None)
    for attempt in range(2):
        todo = [
            bounds
            for bounds in ranges
            if bounds not in outcomes or failed(outcomes[bounds])
        ]
        if not todo:
            break
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            for item in pool.map(one, todo):
                outcomes[item[0]] = item
    done = [outcomes[bounds] for bounds in ranges]
    spent = sum(item[5] for item in done)
    if bad := [item for item in done if failed(item)]:
        problem = "; ".join(
            f"replicate shard {a}..{b} failed twice (exit {status}): "
            + (shard_problem or _last_line(output) or "no test passed")
            for (a, b), _, status, output, _, _, shard_problem in bad
        )
        return 1, "".join(item[3] for item in bad), None, problem, spent
    try:
        merged = shard.merge(
            shard.load_states(prior) if prior is not None else None,
            [(a, b, shard.load_states(out)) for (a, b), out, *_ in done],
        )
    except shard.DuplicateTallyKey:
        raise
    except (shard.ShardError, KeyError, ValueError) as error:
        return (
            1,
            "",
            None,
            f"replicate shards {start}..{tail_start} could not merge: {error}",
            spent,
        )
    merged_path = work_dir / "merged.tallies.jsonl"
    shard.write_states(merged_path, merged)
    begun = time.monotonic()
    status, output, regions, problem = run(
        args,
        {
            **tail_env,
            shard.START_ENV: str(tail_start),
            shard.PRIOR_ENV: str(merged_path),
            shard.TALLY_ENV: str(tally_out),
        },
    )
    tail_seconds = time.monotonic() - begun
    # What one unsharded run of the range would have taken on the shard's threads.
    seconds = spent + tail_seconds
    covered = [r for _, _, _, _, r, _, _ in done if r] + ([regions] if regions else [])
    return (
        status,
        output,
        merge_regions(*covered) if covered else regions,
        problem,
        seconds,
    )


def _last_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


# ---------------------------------------------------------------------- running tasks


@dataclass(frozen=True)
class Task:
    group: GroupSpec
    point: int | None  # grid point, or None for a group measured once
    threads: int = 1  # `map_replicates` workers (ANTECEDENT_MEASUREMENT_THREADS)
    nsim: int | None = None  # first-pass replicates; None: the gate's rule
    shards: int = 1  # parallel replicate shards of the first pass and the recheck (measurement_shards.py)

    @property
    def key(self) -> tuple[int, int | None]:
        return self.group.index, self.point


BUILDS = "evidence-builds.json"


def coverage_path(stem: Path) -> Path:
    return stem.with_name(stem.name + ".coverage.json")


def build_target_selection(
    groups: list[GroupSpec],
    tasks: list[Task],
    shared_groups: str | None,
) -> list[tuple[str, str, str]]:
    """Select canonical binaries. A fixed group list lets probes and full runs share one build."""
    requested = {t.group.build_target for t in tasks}
    by_label = {g.label: g.build_target for g in groups}
    # Formal and probe launchers strip measurement variables from the child
    # environment. This setting belongs to the scheduler, before any test starts.
    if shared_groups is None:
        shared_groups = os.environ.get("ANTECEDENT_MEASUREMENT_BUILD_GROUPS")
    if shared_groups is None:
        return sorted(requested)
    labels = json.loads(shared_groups)
    if not isinstance(labels, list) or not all(
        isinstance(label, str) and label in by_label for label in labels
    ):
        raise ValueError(
            "shared measurement build groups must be a JSON list of registered group labels"
        )
    selected = {by_label[label] for label in labels}
    if missing := requested - selected:
        raise ValueError(
            f"shared measurement build omits requested targets: {sorted(missing)}"
        )
    return sorted(selected)


def execute(
    root: Path,
    tasks: list[Task],
    *,
    env: dict[str, str],
    log_dir: Path,
    jobs: int,
    first_nsim: int,
    recheck_nsim: int,
    interim_nsim: int = 0,
    acceptance_nsim: int = 2000,
    smoke: bool = False,
    confirm: bool = False,
    decision_context: str | None = None,
    on_done=None,
    release: bool = True,
    budget=None,
    groups: list[GroupSpec] | None = None,
    preflight: bool = False,
    capture_first: bool = False,
    resume_publications: bool = False,
) -> dict:
    """Build every task's test binary in one Nix derivation from clean HEAD, then measure
    the tasks in the order given, `jobs` at a time, through the shared runner. `groups` is
    every group (`load_groups`), read here when the caller has not.

    Each task's logs land under `log_dir` with the code regions its runs executed beside
    them (`<stem>.coverage.json`), and the build records in `log_dir/evidence-builds.json`,
    so the collector binds every record it accepts to the items its measurement ran.
    `on_done(task, result)` is called as each task finishes. Returns `{task.key: result}`.
    With `release` (the default) the replicates run on the uninstrumented release build of
    the same source and the instrumented binary runs a coverage slice (module docstring).
    With a `budget` (`measurement_groups.SimulationBudget` of the cores), a task is submitted
    only when its worker threads, or its shards, fit what the running tasks leave free.
    `preflight` makes a smoke run check the publication trace a formal run checks. The build
    records already in `log_dir` (a resumed run's) are kept beside this run's.
    With `capture_first`, every instrumented slice is prepared in a separate phase
    after the shared build. The release simulation then reads its exact cached slice."""
    import json
    from dataclasses import asdict, replace

    import evidence_capture
    from evidence_earning import _validated_build
    from nix_evidence_build import (
        Progress,
        build_committed_targets,
        evidence_deps_targets,
    )
    from nix_evidence_source import _clean_head

    root = root.resolve()
    if not tasks:
        return {}
    if capture_first and (smoke or preflight or not release):
        raise ValueError("capture-first requires a formal run with release binaries")
    if not smoke:
        # A formal measurement carries the complete frozen decision context, whoever calls.
        import measurement_family
        from measurement_preflight import validate_inherited

        validate_inherited(decision_context, measurement_family.current_config(root))
    sha, _ = _clean_head(root)
    # Plan and build only the selected target set. A caller can request an
    # explicit shared build for several consecutive runs of the same source.
    groups = load_groups(root) if groups is None else groups
    targets = build_target_selection(
        groups, tasks, env.get("ANTECEDENT_MEASUREMENT_BUILD_GROUPS")
    )
    features = build_features(root, [*groups, *(t.group for t in tasks)])
    # The dependency build of every verification and measurement target, shared with the
    # verification earning; a run whose targets a remembered build of the same source
    # compiled (a partial `--owed` or `--only` re-run) reuses that build.
    deps_targets, deps_features = evidence_deps_targets(root, groups)
    built = build_committed_targets(
        root,
        targets,
        features=features,
        deps_targets=deps_targets,
        deps_features=deps_features,
        reuse_built_targets=True,
    )
    validated = [0]
    with Progress(
        f"validate {len(built)} build polic{'y' if len(built) == 1 else 'ies'}",
        lambda: f"{validated[0]}/{len(built)} validated",
    ):
        for record in built.values():
            # Once per daemon configuration, audit and unit graph (`_validated_build`).
            _validated_build(root, record)
            validated[0] += 1
    if release:
        from nix_evidence_build import attach_release_builds

        attach_release_builds(root, built)
    log_dir.mkdir(parents=True, exist_ok=True)
    # A resumed run keeps the build records of the tasks it reuses (the same source).
    builds_path = log_dir / BUILDS
    kept = (
        json.loads(builds_path.read_text(encoding="utf-8"))
        if builds_path.is_file()
        else {}
    )
    builds_path.write_text(
        json.dumps(
            {**kept, **{"|".join(k): v for k, v in built.items()}}, sort_keys=True
        ),
        encoding="utf-8",
    )
    acceptance = Acceptance.load(root)
    parent_protocol = env.get("ANTECEDENT_PARENT_PROTOCOL_VERSION", "2")
    # `env` is the caller's whole environment for the tests; the runner sets the profile.
    base = {**env, "ANTECEDENT_MEASUREMENT_SHA": sha, "RUST_TEST_THREADS": "1"}
    base.pop("ANTECEDENT_MEASUREMENT_BUILD_GROUPS", None)
    if decision_context:
        base["ANTECEDENT_MEASUREMENT_DECISION_CONFIG"] = decision_context
    if confirm:
        base["ANTECEDENT_MEASUREMENT_CONFIRMATION"] = "1"
    if smoke:
        base["ANTECEDENT_MEASUREMENT_SMOKE"] = "1"
    evidence_capture.configure(jobs)
    specs = []
    for task in tasks:
        record = built[task.group.build_target]
        output = Path(record["artifact"]["output"])
        nsim = (
            task.nsim
            if task.nsim is not None
            else first_pass_nsim(
                task.group,
                task.point,
                acceptance,
                first=first_nsim,
                acceptance_nsim=acceptance_nsim,
                smoke=smoke,
                parent_protocol=parent_protocol,
            )
        )
        spec = {
            "group": asdict(task.group),
            "point": task.point,
            "stem": str(stem_of(log_dir, task.group, task.point, confirm)),
            "binary": str(output / record["artifact"]["binary"]),
            "release_binary": (
                str(Path(record["release"]["output"]) / record["release"]["binary"])
                if "release" in record
                else None
            ),
            "cwd": str(root / "crates" / task.group.package),
            "env": {**base, "ANTECEDENT_MEASUREMENT_THREADS": str(task.threads)},
            "tools": {
                name: str(output / "bin" / name)
                for name in ("llvm-profdata", "llvm-cov")
            },
            "first_nsim": nsim,
            "recheck_nsim": recheck_nsim,
            "interim_nsim": interim_nsim,
            "smoke": smoke,
            "sha": sha,
            "decision_context": decision_context,
            "shards": task.shards,
            "preflight": preflight,
            "resume_publications": resume_publications,
        }
        specs.append((task, spec))
    if capture_first:
        captures = [
            (replace(task, threads=1, shards=1), {**spec, "capture_only": True})
            for task, spec in specs
        ]
        captured = 0
        failures = []
        with Progress(
            f"capture evidence for {len(captures)} grids before simulation",
            lambda: f"{captured}/{len(captures)} captured",
        ):
            for _, result in _dispatch(captures, budget):
                captured += 1
                if result["problem"]:
                    failures.append(result["problem"])
        if failures:
            raise SystemExit(
                "coverage capture failed before simulation:\n  " + "\n  ".join(failures)
            )
        if _clean_head(root)[0] != sha:
            raise SystemExit("measurement source changed during coverage capture")
    results = {}
    for task, result in _dispatch(specs, budget):
        stem = stem_of(log_dir, task.group, task.point, confirm)
        coverage_path(stem).write_text(
            json.dumps(
                {
                    path: sorted(regions)
                    for path, regions in sorted(result["coverage"].items())
                }
            ),
            encoding="utf-8",
        )
        results[task.key] = result
        if on_done is not None:
            on_done(task, result)
    if _clean_head(root)[0] != sha:
        raise SystemExit(
            "measurement source changed during execution; raw logs are retained"
        )
    return results


def task_workers(task: Task) -> int:
    """The cores a task occupies: its `map_replicates` threads, or its shards running at once."""
    return max(1, task.threads, task.shards)


# The most workers the budget held claimed at once, for tests that bound it.
CLAIMED_PEAK = [0]


def _dispatch(specs: list[tuple[Task, dict]], budget):
    """Submit the first task that fits the free workers and yield results as they finish."""
    import queue
    import threading

    import evidence_capture

    finished: queue.Queue = queue.Queue()

    def claim_next(pending):
        if budget is None:
            return pending.pop(0), 0
        with budget.condition:
            while True:
                for index, (task, _) in enumerate(pending):
                    claim = min(task_workers(task), budget.workers)
                    if 0 < claim <= budget.available:
                        budget.available -= claim
                        CLAIMED_PEAK[0] = max(
                            CLAIMED_PEAK[0], budget.workers - budget.available
                        )
                        return pending.pop(index), claim
                budget.condition.wait()

    def submit_all() -> None:
        try:
            pending = list(specs)
            while pending:
                (task, spec), claim = claim_next(pending)
                try:
                    future = evidence_capture.submit(_timed_measure, spec)
                except BaseException:
                    if claim:
                        budget.release(claim)
                    raise

                def done(future, task=task, claim=claim) -> None:
                    if claim:
                        budget.release(claim)
                    finished.put((task, future))

                future.add_done_callback(done)
        except BaseException as error:  # reported to the consumer, which re-raises it
            finished.put((None, error))

    submitter = threading.Thread(target=submit_all, daemon=True)
    submitter.start()
    for _ in range(len(specs)):
        task, outcome = finished.get()
        if task is None:
            raise outcome
        yield task, outcome.result()
    submitter.join()


def _timed_measure(spec: dict) -> dict:
    import time

    begin = time.monotonic()
    if spec.get("capture_only"):
        _, problem = capture_regions(spec)
        return {"problem": problem}
    result = measure(spec)
    result["seconds"] = time.monotonic() - begin
    return result


# ---------------------------------------------------------------------- binding records


def record_runs(log_dir: Path) -> dict[str, set[str]]:
    """Record id -> the task stems (`<group>[.p<k>][.confirm]`) whose logs emitted it."""
    import json

    runs: dict[str, set[str]] = {}
    for log in log_dir.glob("*.log"):
        stem = (
            log.name.removesuffix(".log")
            .removesuffix(".recheck")
            .removesuffix(".interim")
        )
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("measurement-record "):
                runs.setdefault(
                    str(json.loads(line.split(" ", 1)[1])["id"]), set()
                ).add(stem)
    return runs


# Parses of a log directory's `evidence-builds.json`, for tests that bound them.
BUILD_PARSES = [0]


class RunEvidence:
    """What binding the records of one log directory reads once per run: the groups by
    their safe label (`load_groups`) and the Nix build records (`evidence-builds.json`,
    tens of megabytes), one object per build target. Every record of a target is bound to
    that same object, so what is cached per build (`evidence_earning._validated_build`,
    `bind_locked_packages`) is computed once per target. Each stem's mapped coverage is
    read once too."""

    def __init__(
        self, root: Path, log_dir: Path, groups: list[GroupSpec] | None = None
    ):
        import json

        self.root, self.log_dir = root.resolve(), log_dir
        self.by_safe = {
            g.safe: g for g in (groups if groups is not None else load_groups(root))
        }
        BUILD_PARSES[0] += 1
        self.builds = json.loads((log_dir / BUILDS).read_text(encoding="utf-8"))
        self._mapped: dict[str, dict[str, set]] = {}

    def target(self, stems) -> str:
        """The build key of the one test binary that measured `stems`."""
        targets = set()
        for stem in stems:
            group = self.by_safe.get(re.sub(r"(\.p[012])?(\.confirm)?$", "", stem))
            if group is None or not (self.log_dir / f"{stem}.coverage.json").is_file():
                raise RuntimeError(f"no measured coverage for {stem}")
            targets.add(group.build_target)
        if len(targets) != 1:
            raise RuntimeError(
                f"a record is measured by several test binaries: {sorted(targets)}"
            )
        return "|".join(targets.pop())

    def _stem_coverage(self, stem: str, built: dict) -> dict[str, set]:
        import json
        from nix_evidence_source import map_coverage_sources

        if stem not in self._mapped:
            regions = {
                source: {tuple(p) for p in points}
                for source, points in json.loads(
                    (self.log_dir / f"{stem}.coverage.json").read_text(encoding="utf-8")
                ).items()
            }
            # The instrumented binary reports the sandbox's source paths; the items a record
            # is bound to are selected in the checkout, whose files must equal that source.
            self._mapped[stem] = map_coverage_sources(
                regions, Path(built["source"]["store_path"]), self.root
            )
        return self._mapped[stem]

    def __call__(self, stems) -> tuple[dict, dict]:
        built = self.builds[self.target(stems)]
        coverage: dict[str, set] = {}
        for stem in stems:
            for path, points in self._stem_coverage(stem, built).items():
                coverage.setdefault(path, set()).update(points)
        return built, coverage


def run_evidence(
    root: Path, log_dir: Path, stems: set[str], evidence: RunEvidence | None = None
) -> tuple[dict, dict]:
    """The Nix build record and the executed regions behind a record measured by `stems`:
    every stem must come from one test binary and carry its coverage. A caller binding many
    records passes one `RunEvidence` for them all."""
    return (evidence if evidence is not None else RunEvidence(root, log_dir))(stems)


# ---------------------------------------------------------------------- publishing passes

# Worker processes that bind records. Each holds the compiler inventory (hundreds of
# megabytes in memory) and a copy of the warm caches it touches, so the count is bounded,
# not the machine's cores. `ANTECEDENT_BIND_WORKERS` sets it.
BIND_WORKERS = 4
# Seconds between progress lines of a long bind.
PROGRESS_SECONDS = 60.0

_BINDER = None


def _bind_task(task):
    """Pool entry point: the binder `bind_records` set before forking."""
    return _BINDER(task)


def bind_workers(tasks: int) -> int:
    configured = os.environ.get("ANTECEDENT_BIND_WORKERS")
    limit = (
        int(configured)
        if configured and configured.isdigit() and int(configured) > 0
        else BIND_WORKERS
    )
    return max(1, min(tasks, limit, os.cpu_count() or 1))


def bind_records(
    root: Path,
    commit: str,
    items: list[dict],
    evidence: RunEvidence,
    fp,
    *,
    label: str,
    workers: int | None = None,
) -> dict[str, tuple[str, str]]:
    """Publish one Nix receipt per item, bound to the build its runs used and the code they
    executed (`evidence_earning.publish_executed`); `{id: (pass ref, address)}`.

    An item is `{"id", "kind" ("measurement" or "probe"), "binding", "test", "dgp", "stems",
    "fields"}` (`fields`: further manifest fields of that record), with an optional
    `"check"(built)` that refuses it. Items are grouped by build target: the checkout is
    pinned at `commit`, and every target's build policy, artifact and the checkout are
    checked once (`Preparation.targets`) before workers fork and once after they finish.
    Records of one test, DGP and runs share their inputs: one snapshot is staged for them and
    each record's pass differs only in its record fields (`restage`). Nothing is written
    until every record is staged; then one check that the checkout is at `commit` precedes
    one write of the objects and one of the pass index."""
    import json
    import multiprocessing

    import claim_passes
    import evidence_objects
    from evidence_fingerprint import coverage_row, locate
    from evidence_earning import (
        Preparation,
        Snapshot,
        check_nix_assertion_target,
        publish_executed,
        restage,
    )
    from evidence_items import load_inventory
    from evidence_manifests import pinned_checkout
    from nix_evidence_build import Progress
    from nix_evidence_capture import CHECKOUT_LOCK, _checkout_at

    root = root.resolve()
    if not items:
        return {}
    allowed: dict[str, str] = {}
    by_target: dict[str, dict[tuple, list[int]]] = {}
    for index, item in enumerate(items):
        # Records of one test, DGP and runs share their inputs; their passes differ only in
        # their own fields, which every record of the group names.
        shared = (
            frozenset(item["stems"]),
            item["test"],
            item.get("dgp", ""),
            tuple(sorted(item.get("fields") or {})),
        )
        key = evidence.target(item["stems"])
        target_groups = by_target.setdefault(key, {})
        built = evidence.builds[key]
        if shared not in target_groups:
            row = coverage_row(item["test"], item.get("dgp", ""))
            check_nix_assertion_target(locate(root, row), built["artifact"])
        if item.get("check") is not None:
            item["check"](built)
        target_groups.setdefault(shared, []).append(index)
    builds = [evidence.builds[key] for key in sorted(by_target)]
    preparation = Preparation(root, allowed)

    def bind(
        task: tuple[str, list[tuple]],
    ) -> tuple[list[tuple[str, str, str]], dict[str, bytes], int]:
        key, shared_groups = task
        built = evidence.builds[key]
        published, objects = [], {}
        for shared in shared_groups:
            group = [items[i] for i in by_target[key][shared]]
            first = group[0]
            _, coverage = evidence(first["stems"])
            snapshot = Snapshot(
                root,
                coverage_row(first["test"], first.get("dgp", "")),
                first["binding"],
                fp,
                nix_build=built,
                allowed_outputs=allowed,
                prepared=preparation,
            )
            snapshot.verify_commit(commit)
            snapshot.manifest.update(first.get("fields") or {})
            publish_executed(
                snapshot, built, coverage, checkout_checked=True, stage=True
            )
            for item in group:
                address, written, _ = restage(
                    snapshot, {"record": item["binding"], **(item.get("fields") or {})}
                )
                objects.update(written)
                published.append(
                    (
                        item["id"],
                        claim_passes.pass_ref(item["kind"], item["id"]),
                        address,
                    )
                )
        return (
            published,
            objects,
            sum(len(by_target[key][shared]) for shared in shared_groups),
        )

    # One shared input group is indivisible. A large target can use several workers after
    # its build and inventory have been validated together with the other targets.
    group_count = sum(map(len, by_target.values()))
    count = (
        bind_workers(group_count)
        if workers is None
        else max(1, min(workers, group_count))
    )
    chunk_size = (group_count + count - 1) // count
    tasks = []
    for key, groups in by_target.items():
        ordered = sorted(groups, key=lambda g: (sorted(g[0]), g[1:]))
        tasks.extend(
            (key, ordered[start : start + chunk_size])
            for start in range(0, len(ordered), chunk_size)
        )
    tasks.sort(key=lambda task: -len(task[1]))
    results: dict[str, tuple[str, str]] = {}
    objects: dict[str, bytes] = {}
    done = [0]
    with pinned_checkout(root, commit), preparation.targets(builds):
        # Shared before forking: the checker of this checkout state and the compiler
        # inventory, which every worker reads. Frozen out of the collector's reach so the
        # workers' collections do not copy the pages they never write.
        preparation.checker
        for directory in {
            Path(b["artifact"]["output"]) / "compiler-inventory" for b in builds
        }:
            if directory.is_dir():
                load_inventory(directory)
        import gc

        gc.collect()
        gc.freeze()
        with Progress(
            f"{label}: bind {len(items)} record(s) of {len(by_target)} target(s) on {count} worker(s)",
            lambda: f"{done[0]}/{len(items)} bound",
        ):
            if count == 1:
                outcomes = map(bind, tasks)
                pool = None
            else:
                global _BINDER
                _BINDER = bind
                pool = multiprocessing.get_context("fork").Pool(count)
                outcomes = pool.imap_unordered(_bind_task, tasks)
            try:
                for published, written, bound in outcomes:
                    objects.update(written)
                    for rid, ref, address in published:
                        results[rid] = (ref, address)
                    done[0] += bound
            finally:
                if pool is not None:
                    pool.close()
                    pool.join()
        gc.unfreeze()
    with CHECKOUT_LOCK:
        # The only checkout check before the writes, right before them.
        _checkout_at(root, commit, allowed)
        evidence_objects.write(root, objects)
        claim_passes.write_index(
            root,
            lambda index: index.update(
                {ref: address for ref, address in results.values()}
            ),
        )
    print(
        f"{label}: wrote {len(results)} pass(es) and {len(objects)} object(s)",
        flush=True,
    )
    return results
