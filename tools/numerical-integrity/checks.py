"""Execute standalone binary64 checks and join their source coverage to the inventory."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict
from fnmatch import fnmatchcase
import json
import os
from pathlib import Path
import subprocess
import sys

from shadow import WARNING, diagnostics, group_diagnostics, runtime_options, streamed_diagnostics


def run(command, root, *, env=None, capture=False, capture_stderr=False, required=True):
    return subprocess.run(command, cwd=root, env=env, check=required, text=True,
                          stdout=subprocess.PIPE if capture else sys.stderr,
                          stderr=subprocess.PIPE if capture_stderr else None)


def llvm_tools(root):
    host = run(["rustc", "-vV"], root, capture=True).stdout.split("host: ", 1)[1].splitlines()[0]
    sysroot = Path(run(["rustc", "--print", "sysroot"], root, capture=True).stdout.strip())
    tools = [sysroot / "lib" / "rustlib" / host / "bin" / name
             for name in ("llvm-profdata", "llvm-cov")]
    if not all(tool.is_file() for tool in tools):
        raise ValueError("coverage tools missing: run rustup component add llvm-tools")
    return host, tools


class SourceCoverage:
    """Source segments from one regime. Coverage is reachability, not an oracle."""

    def __init__(self, report, root):
        self.segments = {}
        self.branches = defaultdict(list)
        for data in report["data"]:
            for entry in data["files"]:
                path = Path(entry["filename"])
                if path.is_absolute():
                    if not path.is_relative_to(root):
                        continue
                    path = path.relative_to(root)
                self.segments[str(path)] = {
                    (line, col): bool(count) if has_count and not is_gap else None
                    for line, col, count, has_count, _, is_gap in entry["segments"]
                }
                self.branches[str(path)].extend(entry.get("branches", ()))
        self.positions = {file: sorted(records) for file, records in self.segments.items()}

    def reached(self, site):
        positions = self.positions.get(site.file, ())
        i = bisect_right(positions, (site.line, site.column)) - 1
        return i >= 0 and self.segments[site.file][positions[i]] is True


def library_artifacts(stdout, root):
    libraries = {}
    search_dirs = set()
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            print(line, file=sys.stderr)
            continue
        if event.get("reason") != "compiler-artifact":
            continue
        source = Path(event["target"]["src_path"])
        if not source.is_relative_to(root):
            continue
        files = [Path(name) for name in event["filenames"] if name.endswith(".rlib")]
        if files:
            library = files[0]
            libraries[event["target"]["name"]] = library
            search_dirs.add(library.parent / "deps")
            search_dirs.add(library.parent)
    return libraries, sorted(search_dirs)


def check_references(directory):
    """Resolve each oracle's workspace calls through private test helpers."""
    references = defaultdict(set)
    helpers = defaultdict(set)
    for path in directory.glob("*.tsv"):
        for row in path.read_text().splitlines():
            kind, *fields = row.split("\t")
            if kind == "reference":
                test, file, line, byte = fields
                references[test.split("::{closure#", 1)[0]].add((file, int(line), int(byte)))
            elif kind == "helper":
                test, helper = fields
                helpers[test.split("::{closure#", 1)[0]].add(helper)
    return {
        name: reachable_calls(name, references, helpers)
        for name in references.keys() | helpers.keys()
    }


def reachable_calls(name, references, helpers):
    pending = [name]
    visited = set()
    calls = set()
    while pending:
        helper = pending.pop()
        if helper in visited:
            continue
        visited.add(helper)
        calls.update(references.get(helper, ()))
        pending.extend(helpers.get(helper, ()))
    return sorted(calls)


def run_checks(tool, root, work, artifacts, target, driver, patterns, check_faer=False, shadow_clang=None):
    host, (profdata, cov) = llvm_tools(root)
    if target and target != host:
        raise ValueError(f"cannot run checks for {target} on {host}; use --inventory-only")
    libraries, search_dirs = library_artifacts(artifacts, root)
    coverage = defaultdict(list)
    failure_coverage = []
    outcomes = {}
    bindings = {}
    failures = {}
    boundaries = {}
    shadow_findings = {}
    for source in sorted((tool / "checks").glob("*.rs")):
        if source.stem not in libraries:
            continue
        binary = work / source.stem
        reference_dir = work / f"{source.stem}-references"
        reference_dir.mkdir()
        rustc = run(["rustup", "which", "rustc"], root, capture=True).stdout.strip()
        command = [driver, rustc, "--edition", "2024", "--test", str(source),
                   "-C", "instrument-coverage", "-o", str(binary)]
        for directory in search_dirs:
            command.extend(["-L", f"dependency={directory}"])
        for crate, library in sorted(libraries.items()):
            command.extend(["--extern", f"{crate}={library}"])
        shadow_env = {"ANTECEDENT_NUMERIC_SHADOW_CLANG": shadow_clang} if shadow_clang else {}
        run(command, root, env={
            **os.environ,
            **shadow_env,
            "ANTECEDENT_NUMERIC_ROOT": str(root),
            "ANTECEDENT_NUMERIC_INVENTORY": str(reference_dir),
            "ANTECEDENT_NUMERIC_REFERENCES": "1",
        })
        references = check_references(reference_dir)
        env = {**os.environ, "LLVM_PROFILE_FILE": str(work / "list-%p.profraw")}
        listed = run([binary, "--list", "--format", "terse"], root, env=env, capture=True)
        for line in listed.stdout.splitlines():
            if not line.endswith(": test"):
                continue
            name = line.removesuffix(": test")
            key = f"{source.stem}::{name}"
            if patterns and not any(fnmatchcase(key, pattern) for pattern in patterns):
                outcomes[key] = "skipped"
                continue
            regime, sep, _ = name.rsplit("::", 1)[-1].partition("__")
            if not sep or regime not in REGIMES:
                raise ValueError(f"{source.name}::{name}: expected a binary64 regime prefix")
            profile = work / f"{source.stem}-{name.replace('::', '-')}.profraw"
            env = {**os.environ, "LLVM_PROFILE_FILE": str(profile)}
            boundary_report = profile.with_suffix(".faer.tsv")
            if check_faer:
                env["ANTECEDENT_FAER_REPORT"] = str(boundary_report)
            if shadow_clang:
                env = runtime_options(env)
            completed = run([binary, name, "--exact", "--format", "terse"],
                            root, env=env, capture=True, capture_stderr=bool(shadow_clang),
                            required=False)
            if completed.stderr:
                captured = diagnostics(completed.stderr)
                if captured:
                    shadow_findings[key] = captured
                print(completed.stderr.partition(WARNING)[0], file=sys.stderr, end="")
            bindings[key] = sorted(references.get(name, ()))
            if boundary_report.is_file():
                boundaries[key] = read_faer_report(boundary_report)
            if completed.returncode or "1 passed; 0 failed" not in completed.stdout:
                outcomes[key] = "failed"
                failures[key] = completed.stdout
                print(completed.stdout, file=sys.stderr, end="")
                if profile.is_file():
                    failure_coverage.append(profile_coverage(profdata, cov, binary, profile, root))
                continue
            outcomes[key] = "passed"
            coverage[regime].append(profile_coverage(profdata, cov, binary, profile, root))
    if patterns and not any(status != "skipped" for status in outcomes.values()):
        raise ValueError(f"no standalone checks matched: {', '.join(patterns)}")
    return outcomes, bindings, failures, coverage, failure_coverage, boundaries, shadow_findings


def read_faer_report(path):
    events = []
    for line in path.read_text().splitlines():
        operation, rows, columns, status, file, line_number, column, detail = line.split("\t", 7)
        if status not in {"passed", "failed", "unchecked"}:
            raise ValueError(f"{path}: invalid faer boundary status {status!r}")
        events.append({"operation": operation, "rows": int(rows), "columns": int(columns),
                       "status": status, "location": [file, int(line_number), int(column)],
                       "detail": detail})
    return events


def profile_coverage(profdata, cov, binary, profile, root):
    indexed = profile.with_suffix(".profdata")
    run([profdata, "merge", "-sparse", profile, "-o", indexed], root)
    exported = run([cov, "export", binary, f"-instr-profile={indexed}"],
                   root, capture=True)
    return SourceCoverage(json.loads(exported.stdout), root)


def unit_coverage(artifacts, root, work, sites, check_faer=False, shadow=False,
                  selected_tests=(), shadow_timeout=None):
    """Measure library unit-test reach without counting it as binary64 verification."""
    _, (profdata, cov) = llvm_tools(root)
    results = {}
    groups = {}
    unavailable_profiles = {}
    boundaries = {}
    covered = []
    for line in artifacts.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            print(line, file=sys.stderr)
            continue
        if event.get("reason") != "compiler-artifact" or not event.get("executable"):
            continue
        if not event["profile"]["test"] or not set(event["target"]["kind"]) & {"lib", "rlib", "cdylib"}:
            continue
        manifest = Path(event["manifest_path"])
        if not manifest.is_relative_to(root):
            continue
        name = event["target"]["name"]
        binary = Path(event["executable"])
        profile = work / f"unit-{name}.profraw"
        env = {**os.environ, "LLVM_PROFILE_FILE": str(profile)}
        report = profile.with_suffix(".faer.tsv")
        if check_faer:
            env["ANTECEDENT_FAER_REPORT"] = str(report)
        command = [binary, "--format", "terse"]
        if shadow:
            command = [binary, "--format", "pretty", "--nocapture", "--test-threads=1"]
            if selected_tests:
                command.extend(["--exact", *selected_tests])
            log = profile.with_suffix(".shadow.log")
            print(f"Running shadow unit tests in {name}", file=sys.stderr, flush=True)
            with log.open("w") as stream:
                try:
                    test = subprocess.run(command, cwd=manifest.parent, env=runtime_options(env),
                                          text=True, stdout=stream, stderr=subprocess.STDOUT, check=False,
                                          timeout=shadow_timeout)
                    status = "passed" if test.returncode == 0 else "failed"
                except subprocess.TimeoutExpired:
                    status = "timed_out"
                    print(f"Shadow unit tests in {name} reached the {shadow_timeout:g}s limit",
                          file=sys.stderr, flush=True)
            with log.open(errors="replace") as stream:
                leads = group_diagnostics(streamed_diagnostics(stream, unit_tests=True), root, keep_example=True)
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4000))
                tail = stream.read().decode(errors="replace")
            log.unlink()
            if status == "passed" and selected_tests and "test result: ok. 0 passed; 0 failed; 0 ignored" in tail:
                continue
            if status == "failed":
                print(tail, file=sys.stderr, end="")
            for lead in leads:
                key = lead["location"], lead["kind"]
                previous = groups.setdefault(key, {**lead, "count": 0, "cases": [], "tests": []})
                previous["count"] += lead["count"]
                previous["cases"].append(name)
                previous["tests"].extend({"library": name, "test": case} for case in lead["cases"])
                if previous.get("replay_library") is None or lead["rank"] < previous["rank"]:
                    previous.update(example=lead["example"], test=lead["test"], rank=lead["rank"],
                                    replay_library=name)
        else:
            test = run(command, manifest.parent, env=env, capture=True, required=False)
            status = "passed" if test.returncode == 0 else "failed"
            if test.returncode:
                print(test.stdout, file=sys.stderr, end="")
        results[name] = status
        if report.is_file():
            boundaries[f"unit::{name}"] = read_faer_report(report)
        if not profile.is_file():
            unavailable_profiles[name] = "test binary emitted no coverage profile"
            continue
        try:
            covered.append(profile_coverage(profdata, cov, binary, profile, root))
        except subprocess.CalledProcessError as error:
            unavailable_profiles[name] = f"{Path(error.cmd[0]).name} exited with {error.returncode}"
    if not results:
        if selected_tests:
            raise ValueError(f"no unit tests matched: {', '.join(selected_tests)}")
        raise ValueError("the baseline build emitted no workspace library unit tests")
    totals = defaultdict(lambda: {"sites": 0, "source_sites_reached": 0})
    unreached = []
    for site in sites:
        totals[site.crate]["sites"] += 1
        if any(coverage.reached(site) for coverage in covered):
            totals[site.crate]["source_sites_reached"] += 1
        elif shadow:
            unreached.append(asdict(site))
    report = {"unit_tests": dict(sorted(results.items())),
              "unavailable_profiles": dict(sorted(unavailable_profiles.items())),
              "source_coverage_by_crate": dict(sorted(totals.items()))}
    if shadow:
        report["shadow_review_leads"] = sorted(
            groups.values(), key=lambda lead: (lead["location"] or "", lead["kind"]),
        )
        report["unreached_sites"] = unreached
        report["branch_gaps"] = branch_gaps(sites, {"ordinary": covered})
    return report, boundaries


# These broad probes identify where a more specific numerical contract is needed.
# A program path reached under a given regime does not establish accuracy on its own.
REGIMES = {"ordinary", "overflow", "underflow", "cancellation", "boundary", "nonfinite"}
CANDIDATE_REGIMES = {
    "add-sub": {"ordinary", "overflow", "cancellation"},
    "mul-div": {"ordinary", "overflow", "underflow"},
    "comparison": {"ordinary", "boundary", "nonfinite"},
    "cast": {"ordinary", "boundary"},
    "negate": {"ordinary", "boundary"},
    "representation": {"ordinary", "boundary", "nonfinite"},
    "reduction": {"ordinary", "overflow", "underflow", "cancellation"},
    "math-call": {"ordinary", "overflow", "underflow", "boundary"},
    "linear-algebra": {"ordinary", "overflow", "underflow", "cancellation", "boundary"},
    "external-call": {"ordinary"},
    "indirect-call": {"ordinary"},
}


def routine_key(site):
    return site.crate, site.owner_file, site.routine.split("::{closure#", 1)[0]


def gaps(sites, coverage):
    """Report source reach and open regime questions independently."""
    unreached = []
    observed = defaultdict(set)
    candidates = defaultdict(set)
    crate_counts = defaultdict(lambda: {"sites": 0, "source_sites_reached": 0})
    for site in sites:
        routine = routine_key(site)
        potential = CANDIDATE_REGIMES[site.kind]
        reached = {regime for regime, runs in coverage.items()
                   if any(run.reached(site) for run in runs)}
        observed[routine].update(reached & potential)
        candidates[routine].update(potential)
        crate_counts[site.crate]["sites"] += 1
        if reached:
            crate_counts[site.crate]["source_sites_reached"] += 1
        else:
            unreached.append(site)
    routine_gaps = [
        {"crate": crate, "file": file, "routine": routine,
         "candidate_regimes_unobserved": sorted(candidates[key] - observed[key])}
        for key in sorted(candidates)
        for crate, file, routine in [key]
        if candidates[key] - observed[key]
    ]
    return unreached, routine_gaps, dict(sorted(crate_counts.items()))


def branch_gaps(sites, coverage):
    """Report uncovered outcomes of instrumented conditions with floating-point comparisons."""
    comparisons = defaultdict(set)
    for site in sites:
        if site.kind == "comparison":
            comparisons[site.file].add((site.line, site.column))
    comparisons = {file: sorted(points) for file, points in comparisons.items()}
    counters = {}
    for runs in coverage.values():
        for run in runs:
            for file, branches in run.branches.items():
                points = comparisons.get(file, ())
                for line, col, end_line, end_col, yes, no, *_ in branches:
                    start = line, col
                    end = end_line, end_col
                    at = bisect_right(points, end)
                    if at == 0 or points[at - 1] < start:
                        continue
                    key = file, line, col, end_line, end_col
                    seen_yes, seen_no = counters.get(key, (False, False))
                    counters[key] = (seen_yes or yes > 0, seen_no or no > 0)
    return [
        {"file": file, "line": line, "column": col, "end_line": end, "end_column": end_col,
         "missing": [outcome for outcome, seen in zip(("true", "false"), outcomes) if not seen]}
        for (file, line, col, end, end_col), outcomes in sorted(counters.items())
        if not all(outcomes)
    ]
