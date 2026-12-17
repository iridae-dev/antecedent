#!/usr/bin/env python3
"""RUSTC_WRAPPER that records every real compile invocation, then runs the real rustc.

Cargo calls `wrapper RUSTC ARGS...`. Probes (`-vV`, `--print`, no crate name) are
passed straight through. A real compile is run as a child, timed, and one JSON line
is appended to the file named by BUILD_BENCH_LOG: crate name, crate types, extra
filename (the unit's hash suffix), output directory, the `--extern` crates it linked,
the owning manifest directory, start and end (seconds since the epoch), and the exit
status. The driver reads those lines to count rebuilt units and to compute a
dependency-chain critical path. Output streams and the exit status pass through
unchanged. Rustdoc is not wrapped by Cargo, so doctest compilation is not recorded.
"""

import json
import os
import subprocess
import sys
import time


def _value(args: list[str], long: str, short: str | None = None) -> list[str]:
    """Every value given for a flag, in `--flag value`, `--flag=value` or `-Cvalue` form."""
    found = []
    for i, arg in enumerate(args):
        if arg == long and i + 1 < len(args):
            found.append(args[i + 1])
        elif arg.startswith(long + "="):
            found.append(arg[len(long) + 1 :])
        elif short and arg == short and i + 1 < len(args):
            found.append(args[i + 1])
        elif short and arg.startswith(short) and arg != short and len(short) == 2:
            found.append(arg[2:])
    return found


def parse_invocation(args: list[str]) -> dict | None:
    """The recorded description of a compile, or None for a probe."""
    if any(a in ("-vV", "-V", "--version") or a.startswith("--print") for a in args):
        return None
    names = _value(args, "--crate-name")
    if not names:
        return None
    extra = ""
    for value in _value(args, "-C", "-C"):
        if value.startswith("extra-filename="):
            extra = value.split("=", 1)[1]
    externs = []
    for spec in _value(args, "--extern"):
        name, _, path = spec.partition("=")
        externs.append({"name": name.split(":")[-1], "path": path})
    return {
        "crate": names[0],
        "types": _value(args, "--crate-type"),
        "extra": extra,
        "out_dir": (_value(args, "--out-dir") or [""])[0],
        "externs": externs,
        "manifest_dir": os.environ.get("CARGO_MANIFEST_DIR", ""),
    }


def main(argv: list[str]) -> int:
    rustc, args = argv[1], argv[2:]
    log = os.environ.get("BUILD_BENCH_LOG")
    record = parse_invocation(args) if log else None
    if record is None:
        os.execvp(rustc, [rustc, *args])
    start = time.time()
    # Keep every inherited descriptor: Cargo passes its jobserver to rustc as open file
    # descriptors named in CARGO_MAKEFLAGS. Closing them makes rustc and build scripts
    # run outside the job limit, which would change the very timings being measured.
    status = subprocess.run([rustc, *args], close_fds=False).returncode
    record.update(start=start, end=time.time(), status=status)
    line = (json.dumps(record) + "\n").encode()
    descriptor = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(descriptor, line)  # one write: appends from parallel compiles do not interleave
    finally:
        os.close(descriptor)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv))
