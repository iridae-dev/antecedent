#!/usr/bin/env python3
"""Adversarial campaign: generated cases against production code and the defects they catch.

`assurance/adversarial/adversarial_campaign.toml` lists the required cases (one generated test each, of
kind preserving, changing, invalid or bound) and the mutations: defects deliberately
introduced into production code, each naming the cases that must catch it.

    python3 scripts/adversarial.py check                # static: cases exist, mutations apply
    python3 scripts/adversarial.py run                  # run every case; all must run and pass
    python3 scripts/adversarial.py run --mutations      # then apply each mutation and rerun
    python3 scripts/adversarial.py run --runners rust   # only the cases of the named runners (CI)

Records are per surface element (ADR 0033): `python3 scripts/surfaces.py earn` runs each case and
each mutation the surfaces it earns need once (`run_campaign`), in disposable worktrees of the
commit with persistent incremental builds, never in the source checkout, and derives each
surface's outcome from those runs (`surface_outcome`). A run here records nothing.

A required case that did not run is a failure, never a pass. A mutation is reported as
detected (a named case failed), undetected (every named case passed) or unexecuted (the
mutation did not apply or a runner could not run); undetected and unexecuted both fail
the campaign. Each mutated file is restored, and the run fails if any is left changed.

The `aeneas` runner retranslates Rust and needs AENEAS_DIR (assurance/proofs/rust/extract.sh); the
`facade` runner runs the in-crate site tests of the facade crate (unit tests named `site_*`, whose
private identity functions no public crate reaches); the
`kani` runner needs cargo kani at the pinned version (assurance/proofs/toolchain.toml) and checks one named
harness per invocation under its timeout; the `python` runner runs in the pinned interpreter the
review digests are bound under, with the extension already built into that environment. The
`facade` runner runs one named test of the antecedent crate (its unit tests and the standing
integration tests) per invocation, for checks on production code the adversarial workspace
cannot reach.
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


import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from _repo import REPO_ROOT, load_toml
import formal_receipts
from formal_receipts import clean_environment, committed_source

CAMPAIGN = Path("assurance/adversarial/adversarial_campaign.toml")
KINDS = {"preserving", "changing", "invalid", "bound"}
# Where each runner's case names are declared, for the static check.
SOURCES = {
    "rust": ("assurance/adversarial/tests", "*.rs", r"fn\s+{name}\b"),
    "python": ("python/tests", "test_adversarial_*.py", r"def\s+{name}\b"),
    "kani": ("assurance/proofs/kani/src", "*.rs", r"#\[kani::proof\][^{{]*?fn\s+{name}\b"),
    "facade": ("crates/antecedent", "**/*.rs", r"#\[test\][^{{]*?fn\s+{name}\b"),
}
LEAN_MODULES = {"lean": "assurance/proofs", "aeneas": "assurance/proofs/rust"}
# Lean output a translated mutant can replace; restored in a disposable checkout after each mutant.
GENERATED_LEAN = "assurance/proofs/rust/AntecedentRust/Extracted"


def load(root: Path) -> dict:
    return load_toml(root / CAMPAIGN)


@cache
def _runner_sources(root: Path, runner: str) -> tuple[tuple[Path, str], ...]:
    """Every source file a runner declares its cases in, read once per process."""
    directory, pattern, _ = SOURCES[runner]
    return tuple((path, path.read_text(encoding="utf-8"))
                 for path in sorted((root / directory).glob(pattern)))


@cache
def _case_files(root: Path, runner: str, name: str) -> tuple[Path, ...]:
    if runner in LEAN_MODULES:
        path = root / LEAN_MODULES[runner] / (name.replace(".", "/") + ".lean")
        return (path,) if path.is_file() else ()
    _, _, regex = SOURCES[runner]
    rx = re.compile(regex.format(name=re.escape(name)), re.S)
    # The declaration spells the name, so a file without it cannot declare the case.
    return tuple(path for path, text in _runner_sources(root, runner)
                 if name in text and rx.search(text))


def validate(root: Path, campaign: dict) -> list[str]:
    errors: list[str] = []
    runners = campaign.get("runners", {})
    cases = campaign.get("cases", [])
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        errors.append("duplicate case ids")
    for case in cases:
        if case.get("kind") not in KINDS:
            errors.append(f"{case['id']}: kind must be one of {sorted(KINDS)}")
        if case.get("runner") not in runners:
            errors.append(f"{case['id']}: unknown runner {case.get('runner')!r}")
        elif not _case_files(root, case["runner"], case["test"]):
            errors.append(f"{case['id']}: test {case['test']} is not declared for runner {case['runner']}")
    for kind in ("preserving", "changing", "invalid"):
        if not any(c.get("kind") == kind for c in cases):
            errors.append(f"no {kind} case: the campaign needs positive and negative cases")
    mutations = campaign.get("mutations", [])
    if not mutations:
        errors.append("no mutations: the campaign must show it catches a deliberate defect")
    for mutation in mutations:
        mid = mutation["id"]
        path = root / mutation["file"]
        if not path.is_file():
            errors.append(f"{mid}: no file {mutation['file']}")
        elif path.read_text(encoding="utf-8").count(mutation["old"]) != 1:
            errors.append(f"{mid}: the text to mutate does not occur exactly once in {mutation['file']}")
        unknown = set(mutation.get("caught_by", [])) - set(ids)
        if unknown or not mutation.get("caught_by"):
            errors.append(f"{mid}: caught_by must name existing cases (unknown {sorted(unknown)})")
    return errors


def check(root: Path = REPO_ROOT) -> int:
    campaign = load(root)
    errors = validate(root, campaign)
    for error in errors:
        print(f"adversarial: {error}", file=sys.stderr)
    if not errors:
        print(f"adversarial: {len(campaign['cases'])} cases and {len(campaign['mutations'])} mutations declared")
    return 1 if errors else 0


def _outcomes(runner: str, output: str, returncode: int, names: list[str]) -> dict[str, str]:
    """passed / failed / not run, per required case name, from one runner's output."""
    result: dict[str, str] = {}
    for name in names:
        if runner in {"rust", "facade"}:
            m = re.search(rf"^test (?:\S+::)?{re.escape(name)} \.\.\. (ok|FAILED|ignored)", output, re.M)
            result[name] = {"ok": "passed", "FAILED": "failed"}.get(m.group(1), "not run") if m else "not run"
        elif runner == "python":
            m = re.search(rf"^(PASSED|FAILED|ERROR|SKIPPED)\S* \S*::{re.escape(name)}\b", output, re.M)
            result[name] = {"PASSED": "passed", "FAILED": "failed"}.get(
                m.group(1), "not run") if m else "not run"
        elif runner == "kani":
            m = re.search(
                rf"Checking harness (?:\S+::)?{re.escape(name)}\.\.\."
                r"(?:(?!Checking harness).)*?VERIFICATION:- (SUCCESSFUL|FAILED)",
                output, re.S,
            )
            result[name] = {"SUCCESSFUL": "passed", "FAILED": "failed"}[m.group(1)] if m else "not run"
        else:  # a Lean build checks every module or fails
            module = re.escape(name.replace(".", "/") + ".lean")
            failure = re.search(
                rf"^.*{module}:\d+:\d+: error: (?:unsolved goals|Type mismatch|type mismatch|"
                r"Tactic .* failed|Plausible|.*counterexample)", output, re.M
            )
            result[name] = "passed" if returncode == 0 else "failed" if failure else "not run"
    return result


def run_cases(root: Path, campaign: dict, only: set[str] | None = None,
              env: dict[str, str] | None = None,
              done: Callable[[list[str]], None] | None = None) -> dict[str, str]:
    """Run the cases (all, or those in `only`) and return passed / failed / not run per case id.
    `env` is added to the clean environment of every command; `done` is told the ids of each group
    of cases as it finishes."""
    runners = campaign["runners"]
    by_runner: dict[str, list[dict]] = {}
    for case in campaign["cases"]:
        if only is None or case["id"] in only:
            by_runner.setdefault(case["runner"], []).append(case)
    outcomes: dict[str, str] = {}
    for runner, cases in by_runner.items():
        spec = runners[runner]
        if not prepare(root, runner, env):
            outcomes.update((case["id"], "not run") for case in cases)
            if done:
                done([case["id"] for case in cases])
            continue
        # A runner with `case_args` runs one invocation per case (a Kani harness each, under the
        # runner's `timeout`); otherwise one invocation runs every case of the runner.
        groups = [[case] for case in cases] if "case_args" in spec else [cases]
        if runner == "rust" and only is not None:
            # Selected cases run only in their own integration binaries, filtered to their tests.
            by_target: dict[str, list[dict]] = {}
            for case in cases:
                for path in _case_files(root, runner, case["test"]):
                    by_target.setdefault(path.stem, []).append(case)
            for target, target_cases in by_target.items():
                names = sorted({case["test"] for case in target_cases})
                target_spec = {**spec, "command": spec["command"] + ["--test", target, "--", *names]}
                outcomes.update(_run_group(root, runner, target_spec, target_cases, env))
                if done:
                    done([case["id"] for case in target_cases])
            continue
        if runner == "python" and only is not None:
            # Selected cases run only their own tests.
            names = " or ".join(sorted({case["test"] for case in cases}))
            spec = {**spec, "command": spec["command"] + ["-k", names]}
        for group in groups:
            outcomes.update(_run_group(root, runner, spec, group, env))
            if done:
                done([case["id"] for case in group])
    return outcomes


def prepare(root: Path, runner: str, env: dict[str, str] | None = None) -> bool:
    commands = []
    directory = root
    if runner == "python":
        directory = root / "python"
        pin = (root / "assurance/proofs/python-version").read_text(encoding="utf-8").strip()
        commands = [
            ["uv", "sync", "--locked", "--python", pin, "--group", "dev", "--no-install-project"],
            ["uv", "run", "--no-sync", "maturin", "develop", "--locked", "--release", "--skip-install"],
            ["uv", "run", "--no-sync", "python", "-c",
             "import antecedent; assert antecedent.build_flavor() == 'release'"],
        ]
    elif runner in LEAN_MODULES:
        # Direct elaboration bypasses Lake's dependency scheduling. Build the imported
        # specifications even when the Aeneas runner precedes the pure Lean runner.
        specifications = ["lake", "build", "Plausible", "Antecedent.Standing",
                          "Antecedent.Identity", "Antecedent.Acceptance", "Antecedent.Framing",
                          "Antecedent.Contract", "Antecedent.Revalidation"]
        if not setup(specifications, root / "assurance/proofs", env):
            return False
        if runner == "aeneas":
            directory = root / LEAN_MODULES[runner]
            if not setup(["bash", "assurance/proofs/rust/extract.sh"], root, env):
                return False
            if not (directory / ".lake/build/bin/cache").exists():
                if not setup(["lake", "exe", "cache", "get"], directory, env):
                    return False
            commands = [["lake", "build", "AntecedentRust.Extracted.Standing.Funs",
                         "AntecedentRust.Extracted.Transform.Funs",
                         "AntecedentRust.Extracted.Revalidation.Funs",
                         "AntecedentRust.Extracted.Support.Funs",
                         "AntecedentRust.Extracted.Framing.Funs"]]
    return all(setup(command, directory, env) for command in commands)


def _environment(env: dict[str, str] | None) -> dict[str, str]:
    return {**clean_environment(), **(env or {})}


def setup(command: list[str], directory: Path, env: dict[str, str] | None = None) -> bool:
    try:
        return subprocess.run(command, cwd=directory, env=_environment(env),
                              timeout=3600).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"adversarial: setup failed: {error}", file=sys.stderr)
        return False


def _run_group(root: Path, runner: str, spec: dict, cases: list[dict],
               env: dict[str, str] | None = None) -> dict[str, str]:
    command = list(spec["command"])
    if "case_args" in spec:
        test = cases[0]["test"]
        command += [arg.format(test=test, module=test.replace(".", "/") + ".lean")
                    for arg in spec["case_args"]]
    try:
        # A session of its own, so a timeout ends the whole process group (cargo kani leaves
        # its CBMC solver running when only cargo is killed).
        proc = subprocess.Popen(
            command, cwd=root / spec["directory"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True, env=_environment(env),
        )
    except OSError as error:
        print(f"adversarial: runner {runner} could not start: {error}", file=sys.stderr)
        return {c["id"]: "not run" for c in cases}
    try:
        stdout, stderr = proc.communicate(timeout=spec.get("timeout"))
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        names = ", ".join(c["test"] for c in cases)
        print(f"adversarial: runner {runner} exceeded {spec['timeout']} s on {names}", file=sys.stderr)
        return {c["id"]: "not run" for c in cases}
    output = stdout + stderr
    names = _outcomes(runner, output, proc.returncode, [c["test"] for c in cases])
    if proc.returncode != 0 and not any(outcome == "failed" for outcome in names.values()):
        names = dict.fromkeys(names, "not run")
        print(f"adversarial: runner {runner} failed before running its cases:\n{output[-3000:]}", file=sys.stderr)
    return {case["id"]: names[case["test"]] for case in cases}


def _restore_generated(checkout: Path, head: str) -> None:
    formal_receipts.git(checkout, "restore", "--source", head, "--worktree", "--", GENERATED_LEAN)


@contextmanager
def disposable_source(root: Path, checkout: Path):
    """A separate clean checkout of the candidate may retain its ignored build caches."""
    checkout = checkout.resolve()
    if checkout == root.resolve():
        raise ValueError("the disposable checkout must be separate from the source checkout")
    head = formal_receipts.git(root, "rev-parse", "HEAD").decode().strip()
    if formal_receipts.git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("a mutation run requires a clean source checkout")
    if formal_receipts.git(checkout, "rev-parse", "HEAD").decode().strip() != head:
        raise ValueError("the disposable checkout must start at the destination commit")
    if formal_receipts.git(checkout, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("the disposable checkout must start clean")
    try:
        yield checkout, head
    finally:
        # A translated mutant can replace the tracked Lean output. Restore only
        # the generated directory in this explicitly disposable checkout.
        _restore_generated(checkout, head)
    if formal_receipts.git(checkout, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("the disposable checkout still contains changed source files")
    if (formal_receipts.git(root, "rev-parse", "HEAD").decode().strip() != head
            or formal_receipts.git(root, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("the source checkout changed during the campaign")


def run(root: Path = REPO_ROOT, mutations: bool = False, runners: set[str] | None = None,
        checkout: Path | None = None) -> int:
    if mutations:
        try:
            source = committed_source(root) if checkout is None else disposable_source(root, checkout)
            with source as (snapshot, _head):
                return _run(snapshot, True, runners)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"adversarial: {error}", file=sys.stderr)
            return 1
    if checkout is not None:
        print("adversarial: --disposable-checkout requires --mutations", file=sys.stderr)
        return 2
    return _run(root, False, runners)


def surface_outcome(cases: set[str], mutations: set[str], outcomes: dict[str, str],
                    results: dict[str, tuple[str, list[str]]], name: str = "") -> dict | None:
    """One surface element's outcome from the campaign's runs: its cases and the cases that
    detected each of its mutations, or `None` (reported) when a case did not pass or a mutation
    was not detected."""
    label = f"{name}: " if name else ""
    bad = sorted(case for case in cases if outcomes.get(case) != "passed")
    if bad:
        print(f"adversarial: {label}case(s) did not pass: {bad}", file=sys.stderr)
        return None
    detections: dict[str, list[str]] = {}
    for mid in sorted(mutations):
        verdict, detected = results.get(mid, ("unexecuted", []))
        if verdict != "detected":
            print(f"adversarial: {label}mutation {mid} {verdict}", file=sys.stderr)
            return None
        detections[mid] = detected
    return {"cases": sorted(cases), "detected_by": detections}


def _mutate(root: Path, campaign: dict, mutation: dict,
            env: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """Apply one mutation, run the cases that must catch it, restore the file."""
    path = root / mutation["file"]
    original = path.read_text(encoding="utf-8")
    if original.count(mutation["old"]) != 1:
        return "unexecuted", []
    try:
        path.write_text(original.replace(mutation["old"], mutation["new"], 1), encoding="utf-8")
        results = run_cases(root, campaign, set(mutation["caught_by"]), env)
    finally:
        path.write_text(original, encoding="utf-8")
    if any(v == "failed" for v in results.values()):
        return "detected", sorted(case for case, verdict in results.items() if verdict == "failed")
    if any(v == "not run" for v in results.values()):
        return "unexecuted", []
    return "undetected", []


class Progress:
    """What the campaign has done, printed at least once per `interval` seconds."""

    def __init__(self, cases: int, mutations: int, slots: int, interval: float = 60.0):
        self.cases_total, self.mutations_total = cases, mutations
        self.cases_done = self.mutations_done = 0
        self.current: list[str | None] = [None] * slots
        self.interval = interval
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def case_group(self, ids: list[str]) -> None:
        with self._lock:
            self.cases_done += len(ids)

    def working(self, slot: int, label: str | None) -> None:
        with self._lock:
            self.current[slot] = label

    def mutation_done(self) -> None:
        with self._lock:
            self.mutations_done += 1

    def line(self) -> str:
        with self._lock:
            elapsed = int(time.monotonic() - self.started)
            slots = "; ".join(f"worktree {i}: {label or 'idle'}" for i, label in enumerate(self.current))
            return (f"adversarial: cases {self.cases_done}/{self.cases_total}, mutations "
                    f"{self.mutations_done}/{self.mutations_total}; {slots}; elapsed "
                    f"{elapsed // 3600}:{elapsed // 60 % 60:02}:{elapsed % 60:02}")

    @contextmanager
    def reporting(self):
        def report():
            while not self._stop.wait(self.interval):
                print(self.line(), flush=True)

        thread = threading.Thread(target=report, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            self._stop.set()
            thread.join()
            print(self.line(), flush=True)


def _git_text(root: Path, *args: str) -> str:
    return formal_receipts.git(root, *args).decode().strip()


def disposable_checkouts(root: Path, head: str, count: int, base: Path) -> list[tuple[Path, bool]]:
    """`count` worktrees of the repository at `head` under `base`, each `(path, created)`. An
    existing one is reused, with its build caches, only when it is a worktree of this repository
    and clean; it is then moved to `head`, which rewrites only the files that differ, so its
    incremental build stays warm."""
    checkouts: list[tuple[Path, bool]] = []
    common = (root / _git_text(root, "rev-parse", "--git-common-dir")).resolve()
    for index in range(count):
        path = (base / f"{root.resolve().name}-mutant-{index}").resolve()
        if path == root.resolve():
            raise ValueError("a disposable checkout cannot be the source checkout")
        if path.exists():
            if (path / _git_text(path, "rev-parse", "--git-common-dir")).resolve() != common:
                raise ValueError(f"{path} exists and is not a worktree of this repository")
            if _git_text(path, "status", "--porcelain", "--untracked-files=all"):
                raise ValueError(f"{path} exists and is not clean")
            formal_receipts.git(path, "checkout", "--quiet", "--detach", head)
            checkouts.append((path, False))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            formal_receipts.git(root, "worktree", "add", "--quiet", "--detach", str(path), head)
            checkouts.append((path, True))
    return checkouts


def build_environment(checkout: Path) -> dict[str, str]:
    """A persistent target directory of the worktree's own, compiled incrementally, so a mutant
    rebuilds only the mutated crate and its dependents and relinks."""
    return {"CARGO_TARGET_DIR": str(checkout / "target"), "CARGO_INCREMENTAL": "1"}


def _binaries(root: Path, case: dict) -> tuple[str, ...]:
    """The test binary a case runs in: its integration test file for the rust runner, else the
    runner (one build serves every case of the other runners)."""
    if case["runner"] == "rust":
        return tuple(sorted(path.stem for path in _case_files(root, "rust", case["test"]))) or ("rust",)
    return (case["runner"],)


def mutated_crate(mutation: dict) -> str:
    parts = Path(mutation["file"]).parts
    return "/".join(parts[:2]) if parts[0] == "crates" else parts[0]


def mutation_groups(root: Path, campaign: dict, mutations: list[dict]) -> list[list[dict]]:
    """Mutations grouped by (mutated crate, test binaries of the cases that must catch them),
    largest group first. A group runs back to back in one worktree: each mutant recompiles the
    mutated crate and its dependents incrementally, and the same binaries relink."""
    cases = {case["id"]: case for case in campaign["cases"]}
    groups: dict[tuple, list[dict]] = {}
    for mutation in sorted(mutations, key=lambda m: m["id"]):
        binaries = tuple(sorted({b for cid in mutation["caught_by"] for b in _binaries(root, cases[cid])}))
        groups.setdefault((mutated_crate(mutation), binaries), []).append(mutation)
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]["id"]))


def case_groups(root: Path, campaign: dict, ids: set[str]) -> list[list[str]]:
    """Case ids grouped by test binary, largest group first."""
    groups: dict[tuple, list[str]] = {}
    for case in campaign["cases"]:
        if case["id"] in ids:
            groups.setdefault((case["runner"], _binaries(root, case)), []).append(case["id"])
    return sorted(groups.values(), key=lambda group: (-len(group), group[0]))


def run_campaign(root: Path, campaign: dict, cases: set[str], mutations: set[str],
                 workers: int = 3, base: Path | None = None, keep: bool = True,
                 interval: float = 60.0) -> tuple[dict[str, str], dict[str, tuple[str, list[str]]]]:
    """Run each case in `cases` and each mutation in `mutations` once.

    Everything runs in `workers` disposable worktrees of the commit (under `base`, by default
    beside the source checkout), each with its own persistent, incremental CARGO_TARGET_DIR; the
    source checkout is never written. First the cases, and the cases that must catch each
    mutation, run unmutated, grouped by test binary. Then each mutation whose catching cases passed runs once, grouped by mutated
    crate and test binaries, a group back to back in one worktree; the mutated file is restored
    after each. Returns the outcomes of the cases that ran and, per mutation, its verdict and the
    cases that detected it. The worktrees are kept for the next run unless `keep` is false and
    this call created them."""
    errors = validate(root, campaign)
    if errors:
        raise ValueError("; ".join(errors))
    by_id = {mutation["id"]: mutation for mutation in campaign["mutations"]}
    unknown = sorted(mutations - set(by_id))
    if unknown:
        raise ValueError(f"unknown mutation(s) {unknown}")
    known_cases = {case["id"] for case in campaign["cases"]}
    needed = {case for mid in mutations for case in by_id[mid]["caught_by"]}
    baseline = (set(cases) | needed) & known_cases
    if not baseline and not mutations:
        return {}, {}
    head = _git_text(root, "rev-parse", "HEAD")
    if _git_text(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("a campaign run requires a clean source checkout")
    first = case_groups(root, campaign, baseline)
    slots = max(1, min(workers, max(len(first), len(mutations), 1)))
    progress = Progress(len(baseline), len(mutations), slots, interval)
    outcomes: dict[str, str] = {}
    results: dict[str, tuple[str, list[str]]] = {}
    checkouts = disposable_checkouts(root, head, slots, base or root.resolve().parent)
    try:
        with progress.reporting():
            def cases_in(slot: int, checkout: Path, group: list[str]) -> None:
                progress.working(slot, f"cases of {campaign_runner(campaign, group[0])} "
                                       f"({len(group)})")
                outcomes.update(run_cases(checkout, campaign, set(group),
                                          build_environment(checkout), done=progress.case_group))

            _in_worktrees(root, head, checkouts, first, cases_in, progress)
            ordered = [by_id[mid] for mid in sorted(mutations)]
            runnable = []
            for mutation in ordered:
                if all(outcomes.get(case) == "passed" for case in mutation["caught_by"]):
                    runnable.append(mutation)
                else:
                    print(f"adversarial: mutation {mutation['id']} not run: a case that must catch "
                          "it did not pass unmutated", file=sys.stderr)
                    results[mutation["id"]] = ("unexecuted", [])
                    progress.mutation_done()

            def mutants_in(slot: int, checkout: Path, group: list[dict]) -> None:
                for mutation in group:
                    progress.working(slot, mutation["id"])
                    try:
                        results[mutation["id"]] = _mutate(checkout, campaign, mutation,
                                                          build_environment(checkout))
                    finally:
                        _restore_generated(checkout, head)
                        progress.mutation_done()
                    if _git_text(checkout, "status", "--porcelain", "--untracked-files=all"):
                        raise ValueError(f"{checkout} changed after mutation {mutation['id']}")

            _in_worktrees(root, head, checkouts, mutation_groups(root, campaign, runnable),
                          mutants_in, progress)
    finally:
        for path, created in checkouts:
            if created and not keep:
                formal_receipts.git(root, "worktree", "remove", "--force", str(path))
    for case in baseline:
        outcomes.setdefault(case, "not run")
    for mid in mutations:
        results.setdefault(mid, ("unexecuted", []))
    return outcomes, results


def campaign_runner(campaign: dict, case_id: str) -> str:
    return next(case["runner"] for case in campaign["cases"] if case["id"] == case_id)


def _in_worktrees(root: Path, head: str, checkouts: list[tuple[Path, bool]], groups: list,
                  run: Callable[[int, Path, list], None], progress: Progress) -> None:
    """Run `groups` (largest first) across the worktrees, each worktree taking the next group when
    it finishes one. A worktree that fails stops; the others take its remaining groups."""
    if not groups:
        return
    pending: queue.Queue = queue.Queue()
    for group in groups:
        pending.put(group)

    def work(slot: int, path: Path) -> None:
        with disposable_source(root, path) as (checkout, _head):
            try:
                while True:
                    try:
                        group = pending.get_nowait()
                    except queue.Empty:
                        break
                    run(slot, checkout, group)
            finally:
                progress.working(slot, None)

    with ThreadPoolExecutor(max_workers=len(checkouts)) as pool:
        futures = [pool.submit(work, slot, path) for slot, (path, _) in enumerate(checkouts)]
        for future in futures:
            try:
                future.result()
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"adversarial: a disposable worktree stopped: {error}", file=sys.stderr)


def _run(root: Path, mutations: bool, runners: set[str] | None) -> int:
    campaign = load(root)
    errors = validate(root, campaign)
    unknown = (runners or set()) - set(campaign["runners"])
    if unknown:
        errors.append(f"unknown runner(s) {sorted(unknown)}")
    if mutations and runners:
        errors.append("--mutations runs every runner a mutation names; it takes no --runners")
    if errors:
        for error in errors:
            print(f"adversarial: {error}", file=sys.stderr)
        return 1
    selected = None if runners is None else {c["id"] for c in campaign["cases"] if c["runner"] in runners}
    if selected is not None:
        campaign = {**campaign, "cases": [c for c in campaign["cases"] if c["id"] in selected]}
    outcomes = run_cases(root, campaign)
    bad = {k: v for k, v in outcomes.items() if v != "passed"}
    for case in campaign["cases"]:
        print(f"  {outcomes[case['id']]:8} {case['kind']:10} {case['id']}")
    if bad:
        print(f"adversarial: {len(bad)} required case(s) did not pass: {sorted(bad)}", file=sys.stderr)
        return 1
    if not mutations:
        print(f"adversarial: {len(outcomes)} cases passed")
        return 0
    report: dict[str, str] = {}
    for mutation in campaign["mutations"]:
        report[mutation["id"]], _ = _mutate(root, campaign, mutation)
    for mid, status in report.items():
        print(f"  {status:10} {mid}")
    failing = {k: v for k, v in report.items() if v != "detected"}
    if failing:
        print(f"adversarial: mutations not detected: {failing}", file=sys.stderr)
        return 1
    print(f"adversarial: {len(outcomes)} cases passed; {len(report)} mutations detected")
    return 0


def errors(root: Path = REPO_ROOT) -> list[str]:
    """The campaign declaration's problems: unknown cases, mutations that do not apply."""
    return validate(root, load(root))


def main(argv: list[str]) -> int:
    if argv == ["check"]:
        return check()
    if argv[:1] == ["run"]:
        rest = argv[1:]
        runners = None
        if "--runners" in rest:
            index = rest.index("--runners")
            runners = set(rest[index + 1].split(",")) if index + 1 < len(rest) else set()
        checkout = None
        if "--disposable-checkout" in rest:
            index = rest.index("--disposable-checkout")
            if index + 1 >= len(rest):
                print("adversarial: --disposable-checkout requires a path", file=sys.stderr)
                return 2
            checkout = Path(rest[index + 1])
        return run(mutations="--mutations" in rest, runners=runners, checkout=checkout)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
