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

    def unreached_branches(self, sites):
        """Unvisited alternatives of an instrumented binary64 comparison."""
        by_file = defaultdict(list)
        for site in sites:
            if site.kind == "comparison":
                by_file[site.file].append(site)
        for file, branches in sorted(self.branches.items()):
            for line, col, end_line, end_col, yes, no, *_ in branches:
                if yes and no:
                    continue
                if any((line, col) <= (s.line, s.column) <= (end_line, end_col)
                       for s in by_file[file]):
                    yield (file, line, col, bool(yes), bool(no))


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
            completed = run([binary, name, "--exact", "--include-ignored", "--format", "terse"],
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
