#!/usr/bin/env python3
"""Render the bounds table of docs/supported-bounds.md from the records.

Each row is one integer `bounds` entry of a record in
assurance/support/capability_records.toml, in the order and with the implementation path
contract/limits.toml lists it. Only the text between the `generated:supported-bounds`
markers is written; prose outside them is not read.

    python3 scripts/generate_supported_bounds.py           # rewrite the table
    python3 scripts/generate_supported_bounds.py --check   # fail when it drifts
"""

from __future__ import annotations

import sys
from pathlib import Path

from _repo import REPO_ROOT, load_toml

RECORDS = "assurance/support/capability_records.toml"
LIMITS = "contract/limits.toml"
PAGE = "docs/supported-bounds.md"
BEGIN = "<!-- generated:supported-bounds:begin -->"
END = "<!-- generated:supported-bounds:end -->"


def render(root: Path = REPO_ROOT) -> str:
    values: dict[tuple[str, str], int] = {}
    for record in load_toml(root / RECORDS)["record"]:
        for key, value in record.get("bounds", {}).items():
            if isinstance(value, int) and not isinstance(value, bool):
                values[(record["id"], key)] = value
    lines = ["| Record | Bound | Value | Implementation |", "| --- | --- | ---: | --- |"]
    for row in load_toml(root / LIMITS)["bound"]:
        identity = (row["record"], row["key"])
        if identity not in values:
            raise ValueError(f"{identity}: numeric bound missing from {RECORDS}")
        lines.append(f"| {row['record']} | {row['key']} | {values[identity]} | `{row['implementation'][0]['path']}` |")
    return "\n".join(lines) + "\n"


def updated(text: str, table: str) -> str:
    begin, end = text.find(BEGIN), text.find(END)
    if begin < 0 or end < begin:
        raise ValueError(f"{PAGE} is missing the generated bounds markers")
    return text[: begin + len(BEGIN)] + "\n" + table + text[end:]


def main() -> int:
    path = REPO_ROOT / PAGE
    text = path.read_text(encoding="utf-8")
    new = updated(text, render())
    if new == text:
        return 0
    if "--check" in sys.argv[1:]:
        print(f"{PAGE} bounds table is stale; run python3 scripts/generate_supported_bounds.py", file=sys.stderr)
        return 1
    path.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
