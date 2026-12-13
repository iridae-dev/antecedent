#!/usr/bin/env python3
"""Render the identity dictionary from contract/identity.toml.

The naming page keeps its prose around the generated markers.
Run `python3 scripts/generate_dictionary_tables.py --check` to check the table.
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import load_toml

IDENTITY = ROOT / "contract" / "identity.toml"
NAMING = ROOT / "docs" / "api_naming.md"

IDENTITY_FIELDS = (
    "domain",
    "rust",
    "contract_key",
    "python",
    "availability",
    "naming_row",
    "covers",
    "doc_rust",
    "doc_python",
)
IDENTITY_BEGIN = "<!-- generated:identity-dictionary:begin -->"
IDENTITY_END = "<!-- generated:identity-dictionary:end -->"
def _cell(text: object, label: str) -> str:
    if not isinstance(text, str) or not text.strip() or "\n" in text or "|" in text:
        raise ValueError(f"{label} is not a single markdown cell")
    return text


def load_identity() -> list[dict]:
    rows = load_toml(IDENTITY).get("identity", [])
    if not rows:
        raise ValueError("contract/identity.toml has no [[identity]] rows")
    seen: set[str] = set()
    for row in rows:
        domain = row.get("domain")
        for field in IDENTITY_FIELDS:
            if field == "availability":
                value = row.get(field)
                if not isinstance(value, str) or not value.strip() or "\n" in value:
                    raise ValueError(f"identity {domain} availability is empty")
                continue
            _cell(row.get(field), f"identity {domain} {field}")
        if row["domain"] in seen:
            raise ValueError(f"duplicate identity domain {row['domain']}")
        seen.add(row["domain"])
        if row["python"] not in row["doc_python"]:
            raise ValueError(f"identity {domain}: doc_python must contain python")
        if "|" in row["availability"]:
            parts = row["availability"].split("|")
            if not parts or any(not part.strip() for part in parts):
                raise ValueError(f"identity {domain}: empty availability")
    return rows


def render_identity(rows: list[dict]) -> str:
    lines = [
        "| Capability | Rust | Python |",
        "| --- | --- | --- |",
    ]
    for row in rows:
        lines.append(f"| {row['naming_row']} | {row['doc_rust']} | {row['doc_python']} |")
    return "\n".join(lines)


def splice(text: str, begin: str, end: str, body: str) -> str:
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError(f"expected one {begin} / {end} pair")
    pre, rest = text.split(begin, 1)
    _mid, post = rest.split(end, 1)
    if not pre.endswith("\n") or not post.startswith("\n"):
        raise ValueError(f"{begin} markers must occupy their own lines")
    return f"{pre}{begin}\n{body.rstrip()}\n{end}{post}"


def rendered_pages() -> list[tuple[Path, str]]:
    identity = render_identity(load_identity())
    naming = splice(NAMING.read_text(encoding="utf-8"), IDENTITY_BEGIN, IDENTITY_END, identity)
    return [(NAMING, naming)]


def staleness() -> list[str]:
    """Marker blocks that do not match the TOML render. Empty when fresh."""
    try:
        pages = rendered_pages()
    except (OSError, tomllib.TOMLDecodeError, ValueError) as exc:
        return [f"dictionary tables: {exc}"]
    problems = []
    for path, expected in pages:
        if path.read_text(encoding="utf-8") != expected:
            problems.append(
                f"{path.relative_to(ROOT)}: generated table is stale; "
                "run python3 scripts/generate_dictionary_tables.py"
            )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        problems = staleness()
        if problems:
            raise SystemExit("\n".join(problems))
        print("dictionary tables: ok")
        return
    for path, expected in rendered_pages():
        path.write_text(expected, encoding="utf-8")
    print("dictionary tables: wrote identity dictionary")


if __name__ == "__main__":
    main()
