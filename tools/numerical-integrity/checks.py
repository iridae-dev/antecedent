"""Execute standalone binary64 checks and join their source coverage to the inventory."""

from bisect import bisect_right
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys


def run(command, root, *, env=None, capture=False, required=True):
    return subprocess.run(command, cwd=root, env=env, check=required, text=True,
                          stdout=subprocess.PIPE if capture else sys.stderr)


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


def run_checks(tool, root, work, artifacts, target):
    host, (profdata, cov) = llvm_tools(root)
    if target and target != host:
        raise ValueError(f"cannot run checks for {target} on {host}; use --inventory-only")
    libraries, search_dirs = library_artifacts(artifacts, root)
    coverage = defaultdict(list)
    outcomes = {}
    for source in sorted((tool / "checks").glob("*.rs")):
        if source.stem not in libraries:
            continue
        binary = work / source.stem
        command = ["rustc", "--edition", "2024", "--test", str(source),
                   "-C", "instrument-coverage", "-o", str(binary)]
        for directory in search_dirs:
            command.extend(["-L", f"dependency={directory}"])
        for crate, library in sorted(libraries.items()):
            command.extend(["--extern", f"{crate}={library}"])
        run(command, root)
        env = {**os.environ, "LLVM_PROFILE_FILE": str(work / "list-%p.profraw")}
        listed = run([binary, "--list", "--format", "terse"], root, env=env, capture=True)
        for line in listed.stdout.splitlines():
            if not line.endswith(": test"):
                continue
            name = line.removesuffix(": test")
            regime, sep, _ = name.rsplit("::", 1)[-1].partition("__")
            if not sep or regime not in REGIMES:
                raise ValueError(f"{source.name}::{name}: expected a binary64 regime prefix")
            profile = work / f"{source.stem}-{name.replace('::', '-')}.profraw"
            env = {**os.environ, "LLVM_PROFILE_FILE": str(profile)}
            completed = run([binary, name, "--exact", "--format", "terse"],
                            root, env=env, capture=True, required=False)
            key = f"{source.stem}::{name}"
            if completed.returncode or "1 passed; 0 failed" not in completed.stdout:
                outcomes[key] = "failed"
                print(completed.stdout, file=sys.stderr, end="")
                continue
            outcomes[key] = "passed"
            indexed = profile.with_suffix(".profdata")
            run([profdata, "merge", "-sparse", profile, "-o", indexed], root)
            exported = run([cov, "export", binary, f"-instr-profile={indexed}"],
                           root, capture=True)
            coverage[regime].append(SourceCoverage(json.loads(exported.stdout), root))
    return outcomes, coverage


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


def gaps(sites, coverage):
    return [
        (site, sorted(regime for regime in CANDIDATE_REGIMES[site.kind]
                      if not any(run.reached(site) for run in coverage.get(regime, ()))))
        for site in sites
    ]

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
