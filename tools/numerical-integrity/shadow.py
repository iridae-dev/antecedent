"""Preflight the LLVM NumericalStabilitySanitizer runtime."""

import os
from pathlib import Path
import re
import shutil
import subprocess

from triage import rank_warning


WARNING = "WARNING: NumericalStabilitySanitizer:"
PASS_FLAGS = [
    "-C", "passes=forceattrs,nsan",
    "-C", "llvm-args=-force-attribute=sanitize_numerical_stability",
]


def runtime_options(env):
    return {**env, "NSAN_OPTIONS": "halt_on_error=0,check_cmp=1,check_nan=0"}


def diagnostics(stderr):
    """Keep the original message and stack for each shadow divergence."""
    return [WARNING + block.strip("\n") for block in stderr.split(WARNING)[1:]]


def streamed_diagnostics(lines, unit_tests=False):
    """Read runtime warnings incrementally, attributing serial test output when requested."""
    test_start = re.compile(r"^test ([\w:]+) \.\.\. (.*)")
    event = []
    test = ""
    for line in lines:
        start = test_start.match(line) if unit_tests else None
        if start:
            if event:
                yield test, "".join(event).rstrip("\n")
                event.clear()
            test = start[1]
            line = start[2] + "\n"
        offset = line.find(WARNING)
        if offset != -1:
            if event:
                warning = "".join(event).rstrip("\n")
                yield (test, warning) if unit_tests else warning
            event = [line[offset:]]
        elif event and unit_tests and line.strip() in {"ok", "FAILED", "ignored"}:
            yield test, "".join(event).rstrip("\n")
            event.clear()
        elif event:
            event.append(line)
    if event:
        warning = "".join(event).rstrip("\n")
        yield (test, warning) if unit_tests else warning


def preflight(clang, root, work, rustc_version, target):
    host = next(line.removeprefix("host: ") for line in rustc_version.splitlines()
                if line.startswith("host: "))
    if host != "x86_64-unknown-linux-gnu" or (target and target != host):
        raise ValueError(f"LLVM NSan execution requires an x86_64 Linux GNU host; got {host}")
    located = shutil.which(clang)
    if located is None:
        raise ValueError(f"Clang not found: {clang}")
    executable = str(Path(located).resolve())
    binary = work / "nsan-preflight"
    source = work / "nsan-preflight.rs"
    source.write_text("""
#[inline(never)]
fn cancellation(x: f64, y: f64) -> f64 {
    (x + y) - x
}

fn main() {
    let x = std::hint::black_box(9_007_199_254_740_992.0);
    let y = std::hint::black_box(1.0);
    assert_eq!(cancellation(x, y).to_bits(), 0);
}
""")
    command = [
        "rustc", "--edition", "2024", "-C", "debuginfo=1", *PASS_FLAGS,
        "-C", f"linker={executable}", "-C", "link-arg=-fsanitize=numerical",
        str(source), "-o", str(binary),
    ]
    linked = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if linked.returncode:
        raise ValueError(f"could not link LLVM NSan preflight using {executable}\n{linked.stderr}")
    control = subprocess.run([binary], cwd=root, capture_output=True, text=True,
                             env=runtime_options(os.environ))
    if control.returncode or not diagnostics(control.stderr):
        raise ValueError("LLVM NSan preflight did not report the injected cancellation control"
                         f"\n{control.stdout}{control.stderr}")
    return executable


def summarize_diagnostics(findings, root):
    """Group repeated runtime warnings without treating them as output errors."""
    return group_diagnostics(((case, event) for case, events in sorted(findings.items())
                              for event in events), root)


def group_diagnostics(events, root, keep_example=False):
    location_pattern = re.compile(rf"(?:{re.escape(str(root))}/|(?<![/\w]))(crates/[^:\n]+?\.rs:\d+:\d+)")
    groups = {}
    for case, event in events:
        headline, _, body = event.partition("\n")
        kind = headline.removeprefix(WARNING).strip()
        kind = kind.partition(" to address ")[0]
        location = next((match[1] for match in location_pattern.finditer(body)), None)
        entry = groups.setdefault((location, kind), {
            "location": location, "kind": kind, "count": 0, "cases": set(),
        })
        if keep_example:
            priority, _ = rank_warning(kind, event)
            rank = (priority, not bool(case))
            if rank < entry.get("rank", (float("inf"), True)):
                entry.update(example=event, test=case, rank=rank)
        entry["count"] += 1
        if case:
            entry["cases"].add(case)
    return [{**item, "cases": sorted(item["cases"])}
            for item in sorted(groups.values(), key=lambda item: (item["location"] or "", item["kind"]))]
