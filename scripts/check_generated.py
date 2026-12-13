#!/usr/bin/env python3
"""Every generated file matches its generator.

One table of generators, each run in its own check mode, once. Every failure is
collected and reported together; the exit status is non-zero when any entry fails.

    python3 scripts/check_generated.py                  # run every entry
    python3 scripts/check_generated.py --only NAME ...  # run the named entries
    python3 scripts/check_generated.py --list           # print the table
    python3 scripts/check_generated.py --jobs N         # run N entries at a time (default 1)

An entry is a command (a list of arguments run from the repository root with this
interpreter) or a callable returning the problems it found. A command fails on a
non-zero exit status; its output is shown only for a failing entry.

Build tools. Set ANTECEDENT_CARGO_WRAPPER to a command prefix (shell-quoted words) and every
cargo or maturin invocation an entry spawns, directly or through the scripts it runs, goes
through that prefix, for example a build-slot lock script. The hook is a shim directory placed
first on the PATH of the child processes; each shim runs the real tool, found before the shim
directory was added, under the prefix. A tool run by a wrapped tool is not wrapped again.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _repo import REPO_ROOT

Check = list[str] | Callable[[], list[str]]


def dictionary_tables() -> list[str]:
    """Marker blocks of the dictionary pages that do not match the TOML render."""
    import generate_dictionary_tables

    return generate_dictionary_tables.staleness()


# name -> what runs. The name is what `--only` selects and what a failure is reported under.
GENERATED: dict[str, Check] = {
    "claim-inventory": ["scripts/generate_claim_inventory.py", "--check"],
    "release-claims": ["scripts/check_release_claims.py"],
    "support-matrix-docs": ["scripts/generate_support_matrix_docs.py", "--check"],
    "short-series-thresholds": ["scripts/short_series_thresholds.py", "check"],
    "conformance-docs": ["scripts/generate_conformance_docs.py", "--check"],
    "conformance-references": ["scripts/check_conformance_references.py"],
    "host-schema": ["scripts/generate_host_schema.py", "--check"],
    "reason-details": ["scripts/generate_reason_details.py", "--check"],
    "claims": ["scripts/check_claims.py"],
    "graphless-support": ["scripts/generate_graphless_support.py", "--check"],
    "dictionary-tables": dictionary_tables,
    "method-provenance": ["scripts/generate_method_provenance.py", "--check"],
    "provenance-citations": ["scripts/verify_provenance_citations.py", "--check"],
    "supported-bounds": ["scripts/generate_supported_bounds.py", "--check"],
    "verification-tests": ["scripts/verification_tests.py", "--check"],
    "engineering-filter": ["scripts/evidence_audit.py", "rust-engineering-filter", "--check"],
    "python-api-pages": ["scripts/generate_python_api_pages.py", "--check"],
    "verification-coverage": ["scripts/producer_closure.py", "verification-coverage"],
    "composition-admission": ["scripts/check_composition_acceptance.py"],
}


WRAPPER_ENV = "ANTECEDENT_CARGO_WRAPPER"
WRAPPED_TOOLS = ("cargo", "maturin")
_ACTIVE_ENV = "ANTECEDENT_CARGO_WRAPPER_ACTIVE"


def wrapper_environment(shim_dir: Path) -> dict[str, str] | None:
    """The child environment that sends build tools through `$ANTECEDENT_CARGO_WRAPPER`.

    `None` when the variable is unset or empty. Shims for the tools found on the PATH are
    written into `shim_dir`; each runs `<prefix> <real tool> args...`.
    """
    prefix = shlex.split(os.environ.get(WRAPPER_ENV, ""))
    if not prefix:
        return None
    env = dict(os.environ)
    for tool in WRAPPED_TOOLS:
        real = shutil.which(tool)
        if real is None:
            continue
        shim = shim_dir / tool
        command = " ".join(shlex.quote(word) for word in [*prefix, real])
        shim.write_text(
            "#!/bin/sh\n"
            f'if [ -n "${{{_ACTIVE_ENV}:-}}" ]; then exec {shlex.quote(real)} "$@"; fi\n'
            f"{_ACTIVE_ENV}=1 exec {command} \"$@\"\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)
    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    return env


def run_entry(name: str, check: Check, root: Path, env: dict[str, str] | None = None) -> list[str]:
    """The problems of one entry; empty when it is current."""
    if callable(check):
        try:
            return check()
        except Exception as exc:  # a generator that cannot run is a failure, not a crash
            return [f"{type(exc).__name__}: {exc}"]
    result = subprocess.run(
        [sys.executable, *check], cwd=root, capture_output=True, text=True, check=False, env=env
    )
    if result.returncode == 0:
        return []
    output = (result.stdout + result.stderr).strip().splitlines()
    return output or [f"exited {result.returncode} with no output"]


def run_all(
    table: dict[str, Check], names: list[str] | None = None, root: Path = REPO_ROOT, jobs: int = 1
) -> dict[str, list[str]]:
    """Problems by entry name, for the entries that failed."""
    selected = {n: c for n, c in table.items() if names is None or n in names}
    with tempfile.TemporaryDirectory(prefix="check-generated-shims-") as shims:
        env = wrapper_environment(Path(shims))
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            futures = {n: pool.submit(run_entry, n, c, root, env) for n, c in selected.items()}
    return {n: f.result() for n, f in futures.items() if f.result()}


def describe(check: Check) -> str:
    if callable(check):
        return f"{check.__module__}.{check.__name__}()"
    return "python3 " + " ".join(check)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="print the table and exit")
    parser.add_argument("--only", action="append", default=[], metavar="NAME")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.list:
        for name, check in GENERATED.items():
            print(f"{name}: {describe(check)}")
        return 0
    unknown = [n for n in args.only if n not in GENERATED]
    if unknown:
        print(f"unknown entries: {', '.join(unknown)} (see --list)", file=sys.stderr)
        return 2
    failed = run_all(GENERATED, args.only or None, jobs=args.jobs)
    for name, problems in failed.items():
        print(f"FAILED {name}: {describe(GENERATED[name])}", file=sys.stderr)
        for line in problems:
            print(f"  {line}", file=sys.stderr)
    if failed:
        print(
            f"== generated files: {len(failed)} of {len(args.only or GENERATED)} check(s) failed ==",
            file=sys.stderr,
        )
        return 1
    print(f"generated files current ({len(args.only or GENERATED)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
