#!/usr/bin/env python3
"""Preserve completed grid points without publishing incomplete measurement records.

Archives contain raw runner evidence at its measured commit. Restore them only into a
checkout of that same commit; formal collection still checks complete grids, scientific
decisions, publication witnesses and source bindings.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tomllib
from pathlib import Path


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stem(label: str) -> str:
    point = re.fullmatch(r"(.*?) \[grid point ([012])\]", label)
    name = point[1] if point else label
    return name.translate(str.maketrans(" /:", "___")) + (
        f".p{point[2]}" if point else ""
    )


def pack(lane: Path, ledger: Path, output: Path) -> int:
    """Snapshot passed points with at least one as-yet unsigned measurement ID."""
    lane = lane.resolve()
    logs = lane / "target/measurement-records"
    run = json.loads((logs / "run.json").read_bytes())
    sha = run["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("invalid measured commit")
    signed = {
        row["id"] for row in tomllib.loads(ledger.read_text(encoding="utf-8"))["record"]
    }
    timing_path = lane / "target/measurement-timings.tsv"
    data = timing_path.read_bytes()
    data = data[: data.rfind(b"\n") + 1]
    timings = {}
    for line in data.decode().splitlines():
        row = line.split("\t")
        if len(row) == 6 and row[3] == sha:
            timings[_stem(row[0])] = (row[2] == "0", line)
    builds = json.loads((logs / "evidence-builds.json").read_bytes())
    files: dict[str, bytes] = {"run.json": (logs / "run.json").read_bytes()}
    selected_builds = {}
    selected_timings = []
    record_ids = set()
    incomplete = []
    for stem, (passed, timing) in sorted(timings.items()):
        if not passed:
            continue
        required = [
            logs / (stem + ext)
            for ext in (".log", ".coverage.json", ".publication.json")
        ]
        if not all(path.is_file() for path in required):
            incomplete.append(
                {"stem": stem, "reason": "missing log, coverage or publication"}
            )
            continue
        text = required[0].read_text(encoding="utf-8")
        if (
            "test result: ok." not in text
            or f"measurement-measured-at {sha}" not in text
        ):
            incomplete.append(
                {"stem": stem, "reason": "missing passing result or source stamp"}
            )
            continue
        rows = [
            json.loads(line[len("measurement-record ") :])
            for line in text.splitlines()
            if line.startswith("measurement-record ")
        ]
        if not rows or all(row["id"] in signed for row in rows):
            continue
        target = stem.split("__", 1)[0]
        matches = [key for key in builds if key.endswith("|test|" + target)]
        if len(matches) != 1 or builds[matches[0]]["source"]["commit"] != sha:
            raise ValueError(f"missing or ambiguous measured build for {stem}")
        selected_builds[matches[0]] = builds[matches[0]]
        selected_timings.append(timing)
        record_ids.update(row["id"] for row in rows if row["id"] not in signed)
        for suffix in (
            ".log",
            ".coverage.json",
            ".publication.json",
            ".tallies.jsonl",
            ".interim.log",
            ".interim.tallies.jsonl",
            ".recheck.log",
            ".recheck.tallies.jsonl",
            ".first-pass.json",
            ".interim-pass.json",
        ):
            path = logs / (stem + suffix)
            if path.is_file():
                files["measurement-records/" + path.name] = path.read_bytes()
    if not selected_timings:
        if incomplete:
            raise ValueError(
                f"{len(incomplete)} passing points lack complete runner evidence"
            )
        return 0
    files["evidence-builds.json"] = (
        json.dumps(selected_builds, sort_keys=True).encode() + b"\n"
    )
    files["measurement-timings.tsv"] = ("\n".join(selected_timings) + "\n").encode()
    manifest = {
        "schema": 1,
        "measurement_sha": sha,
        "grid_points": len(selected_timings),
        "unsigned_record_ids": sorted(record_ids),
        "incomplete_runner_evidence": incomplete,
        "files": {name: _digest(value) for name, value in sorted(files.items())},
    }
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("checkpoint archive already exists")
    temporary = output.with_name(output.name + ".tmp")
    with tarfile.open(temporary, "w:gz", compresslevel=1, encoding="utf-8") as archive:
        for name, content in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mtime = 0
            archive.addfile(info, io.BytesIO(content))
    temporary.replace(output)
    print(
        f"archived {len(selected_timings)} passing grid points and {len(record_ids)} unsigned IDs at {sha}"
    )
    if incomplete:
        print(f"{len(incomplete)} other passing points lack complete runner evidence")
    return len(selected_timings)


def restore(archive_path: Path, checkout: Path) -> int:
    """Restore only absent or byte-identical evidence into its measured checkout."""
    checkout = checkout.resolve()
    with tarfile.open(archive_path, "r:gz", encoding="utf-8") as archive:
        members = archive.getmembers()
        if any(
            not member.isfile()
            or Path(member.name).is_absolute()
            or ".." in Path(member.name).parts
            for member in members
        ):
            raise ValueError("invalid checkpoint member")
        if len({member.name for member in members}) != len(members):
            raise ValueError("duplicate checkpoint member")
        files = {member.name: archive.extractfile(member).read() for member in members}
    manifest = json.loads(files.pop("manifest.json"))
    if manifest.get("schema") != 1 or set(files) != set(manifest["files"]):
        raise ValueError("checkpoint manifest does not describe its files")
    if any(_digest(value) != manifest["files"][name] for name, value in files.items()):
        raise ValueError("checkpoint checksum mismatch")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    if head != manifest["measurement_sha"]:
        raise ValueError("checkpoint belongs to a different measured commit")
    target = checkout / "target"
    logs = target / "measurement-records"
    existing_run = logs / "run.json"
    if existing_run.exists():
        prior = json.loads(existing_run.read_bytes())
        incoming = json.loads(files["run.json"])
        if (
            prior["sha"] != incoming["sha"]
            or prior["decision_context"] != incoming["decision_context"]
        ):
            raise ValueError("checkpoint conflicts with the destination run")
    build_path = logs / "evidence-builds.json"
    builds = json.loads(build_path.read_bytes()) if build_path.exists() else {}
    for key, value in json.loads(files["evidence-builds.json"]).items():
        if key in builds and builds[key] != value:
            raise ValueError(f"checkpoint conflicts with the destination build: {key}")
        builds[key] = value
    for name, value in files.items():
        if not name.startswith("measurement-records/"):
            continue
        path = target / name
        if path.exists() and path.read_bytes() != value:
            raise ValueError(f"checkpoint would overwrite different evidence: {path}")
    logs.mkdir(parents=True, exist_ok=True)
    if not existing_run.exists():
        run = json.loads(files["run.json"])
        run["timings_offset"] = 0
        existing_run.write_text(
            json.dumps(run, sort_keys=True) + "\n", encoding="utf-8"
        )
    for name, value in files.items():
        if name.startswith("measurement-records/"):
            (target / name).write_bytes(value)
    build_path.write_text(json.dumps(builds, sort_keys=True) + "\n", encoding="utf-8")
    timings = target / "measurement-timings.tsv"
    previous = (
        set(timings.read_text(encoding="utf-8").splitlines())
        if timings.exists()
        else set()
    )
    with timings.open("a", encoding="utf-8") as out:
        for line in files["measurement-timings.tsv"].decode().splitlines():
            if line not in previous:
                out.write(line + "\n")
    print(f"restored {manifest['grid_points']} passing grid points at {head}")
    return manifest["grid_points"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--lane", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("restore")
    r.add_argument("--archive", type=Path, required=True)
    r.add_argument("--checkout", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.lane, args.ledger, args.output)
    else:
        restore(args.archive, args.checkout)


if __name__ == "__main__":
    main()
