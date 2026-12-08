#!/usr/bin/env python3
"""The pull-request gate's checks, by section (`engineering/gates.toml`).

    python3 scripts/gates.py run --section NAME [--jobs N]   run a section's checks in parallel
    python3 scripts/gates.py list                            list every section and check
    python3 scripts/gates.py check-ci                        the CI workflow runs each section

`run` starts every check of the section, prints each check's output as it finishes, and reports
every failure together, so one run lists them all. `check-ci` fails unless every CI job that runs
a section calls exactly `python3 scripts/gates.py run --section <name>` and every section has a CI
job.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _repo import REPO_ROOT, load_toml  # noqa: E402

TABLE = Path("engineering") / "gates.toml"
WORKFLOW = Path(".github") / "workflows" / "ci.yml"
DEFAULT_JOBS = 3
RUN_COMMAND = "python3 scripts/gates.py run --section"


def load_checks(root: Path = REPO_ROOT) -> list[dict]:
    rows = load_toml(root / TABLE).get("check")
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{TABLE}: no [[check]] rows")
    seen: set[str] = set()
    for row in rows:
        ident = row.get("id")
        command = row.get("command")
        if not isinstance(ident, str) or not ident or not isinstance(row.get("section"), str):
            raise SystemExit(f"{TABLE}: a check needs an `id` and a `section`: {row!r}")
        if ident in seen:
            raise SystemExit(f"{TABLE}: duplicate check id {ident}")
        seen.add(ident)
        if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
            raise SystemExit(f"{TABLE}: {ident}: `command` is a non-empty list of strings")
    return rows


def sections(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(row["section"] for row in rows))


def _run_check(row: dict, root: Path) -> tuple[dict, int, str, float]:
    started = time.monotonic()
    done = subprocess.run(
        row["command"], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    return row, done.returncode, done.stdout, time.monotonic() - started


def run_section(name: str, jobs: int, root: Path = REPO_ROOT) -> int:
    rows = [row for row in load_checks(root) if row["section"] == name]
    if not rows:
        print(f"unknown gate section: {name}; sections: {', '.join(sections(load_checks(root)))}", file=sys.stderr)
        return 2
    print(f"== {name} started {time.strftime('%FT%TZ', time.gmtime())} ({len(rows)} checks, {jobs} at a time) ==", flush=True)
    failed: list[str] = []
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = [pool.submit(_run_check, row, root) for row in rows]
        for future in as_completed(pending):
            row, code, output, seconds = future.result()
            print(f"== {row['id']}: {' '.join(row['command'])} ({seconds:.0f}s) ==", flush=True)
            print(output, end="" if output.endswith("\n") or not output else "\n", flush=True)
            if code:
                failed.append(f"{row['id']}: {' '.join(row['command'])}")
    if failed:
        print(f"== {name}: {len(failed)} check(s) failed ==", file=sys.stderr)
        for line in failed:
            print(f"  FAILED: {line}", file=sys.stderr)
        return 1
    print(f"== {name} finished in {time.monotonic() - began:.0f}s ==")
    return 0


def workflow_problems(root: Path = REPO_ROOT, path: Path | None = None, rows: list[dict] | None = None) -> list[str]:
    """Every section has a CI job, and every CI job that runs a section runs exactly its command."""
    import ci_workflow

    rows = rows if rows is not None else load_checks(root)
    path = path or root / WORKFLOW
    try:
        jobs = ci_workflow.load_jobs(path)
    except (OSError, ci_workflow.WorkflowError) as error:
        return [f"{WORKFLOW}: {error}"]
    wanted = sections(rows)
    exact = re.compile(rf"^{re.escape(RUN_COMMAND)} ([A-Za-z0-9_-]+)$")
    served: dict[str, list[str]] = {}
    problems: list[str] = []
    for job_id, job in jobs.items():
        for step in job.get("steps") or []:
            for line in str(step.get("run") or "").splitlines():
                text = line.strip()
                if "scripts/gates.py" not in text or "check-ci" in text:
                    continue
                match = exact.match(text)
                if not match:
                    problems.append(f"{WORKFLOW}: job {job_id} runs `{text}`; a section runs as `{RUN_COMMAND} <name>`")
                elif match.group(1) not in wanted:
                    problems.append(f"{WORKFLOW}: job {job_id} runs the unknown section {match.group(1)}")
                else:
                    served.setdefault(match.group(1), []).append(job_id)
    for name in wanted:
        if name not in served:
            problems.append(f"{WORKFLOW}: no job runs `{RUN_COMMAND} {name}`")
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one section's checks")
    run.add_argument("--section", required=True)
    run.add_argument("--jobs", type=int, default=int(os.environ.get("ANTECEDENT_GATE_JOBS", DEFAULT_JOBS)))
    sub.add_parser("list", help="list sections and checks")
    sub.add_parser("check-ci", help="the CI workflow runs every section")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.jobs < 1:
            parser.error("--jobs must be at least 1")
        return run_section(args.section, args.jobs)
    rows = load_checks()
    if args.command == "list":
        for name in sections(rows):
            print(name)
            for row in rows:
                if row["section"] == name:
                    print(f"  {row['id']}: {' '.join(row['command'])}")
        return 0
    try:
        import yaml  # noqa: F401
    except ImportError:
        # PyYAML is a locked dev dependency; run through the Python dev environment.
        return subprocess.run(
            ["uv", "run", "--quiet", "--project", "python", "--only-group", "dev", "python", __file__, "check-ci"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
    problems = workflow_problems(rows=rows)
    if problems:
        for problem in problems:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1
    print(f"check-ci: every section ({', '.join(sections(rows))}) has a CI job that runs it")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
