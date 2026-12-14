"""Preflight the LLVM NumericalStabilitySanitizer runtime."""

import os
from pathlib import Path
import shutil
import subprocess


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
