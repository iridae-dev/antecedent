#!/usr/bin/env python3
"""The one table of every deprecated item and the release that removes it.

Rust items carry `#[deprecated(since = "X.Y.Z", note = ...)]`; Python entries call one of the
helpers of `python/antecedent/_deprecation.py` when used. Both are listed in
`release/deprecation_removals.toml`, generated from the sources and never edited by hand. An
item deprecated since a release is removed in the next major release, so a reader (and the
release that makes the break) finds every shim in one place.

    python3 scripts/deprecation_removals.py            # check the table is current
    python3 scripts/deprecation_removals.py --write    # regenerate it
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

import _paths  # noqa: F401
import _rust_source

ROOT = Path(__file__).resolve().parents[1]
TABLE = Path("release/deprecation_removals.toml")
RUST_ROOTS = ("crates/", "python/src/")
PYTHON_ROOT = "python/antecedent/"
PYTHON_HELPERS = frozenset(
    {
        "compiled_wrapper_deprecated",
        "direct_path_deprecated",
        "unbound_artifact_deprecated",
        "accessor_deprecated",
        "limit_deprecated",
        "fields_deprecated",
        "keyword_renamed",
    }
)
DEFAULT_PYTHON_SINCE = "3.1.0"
ITEM = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?(?:(?:const|unsafe|async|extern\s+\"[^\"]*\")\s+)*"
    r"(fn|struct|enum|trait|type|static|const|mod|use|union|macro_rules!)?\s*(\w+)"
)
ATTRIBUTE = re.compile(r"\s*#\s*\[[^\]]*\]\s*|\s*///[^\n]*\n\s*")


def tracked(pattern: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", pattern],
        capture_output=True,
        check=True,
    ).stdout
    return sorted(name for name in out.decode().split("\0") if name and (ROOT / name).is_file())


def removal_release(since: str) -> str:
    """The next major release after `since`."""
    major = since.split(".")[0]
    return f"{int(major) + 1}.0" if major.isdigit() else "unscheduled"


def rust_rows() -> list[dict]:
    rows = []
    for name in tracked("*.rs"):
        if not name.startswith(RUST_ROOTS):
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        if "#[deprecated" not in text:
            continue
        kept = _rust_source.lex(text).kept
        seen: dict[str, int] = {}
        for match in re.finditer(r"#\[deprecated\b", kept):
            depth, end = 0, match.start() + 1
            while end < len(kept):
                depth += (kept[end] == "[") - (kept[end] == "]")
                if depth == 0:
                    break
                end += 1
            attribute = kept[match.start() : end + 1]
            since = re.search(r'since\s*=\s*"([^"]*)"', attribute)
            tail = kept[end + 1 :].lstrip()
            skipped = ATTRIBUTE.match(tail)
            while skipped:
                tail = tail[skipped.end() :].lstrip()
                skipped = ATTRIBUTE.match(tail)
            item = ITEM.match(tail)
            kind, label = (item[1] or "member", item[2]) if item else ("member", "?")
            key = f"{name}::{label}"
            seen[key] = seen.get(key, 0) + 1
            version = since[1] if since else ""
            rows.append(
                {
                    "file": name,
                    "kind": kind,
                    "item": label if seen[key] == 1 else f"{label}#{seen[key]}",
                    "since": version,
                    "removed_in": removal_release(version) if version else "unscheduled",
                }
            )
    return rows


def _string(node: ast.expr | None) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return "<computed>"


def _since_keyword(call: ast.Call) -> str:
    """The `since=` string a helper call carries, else the release the helpers began in."""
    for keyword in call.keywords:
        if keyword.arg == "since":
            value = _string(keyword.value)
            if value != "<computed>":
                return value
    return DEFAULT_PYTHON_SINCE


def _visit_python_rows(
    node: ast.AST,
    name: str,
    scopes: list[str],
    seen: dict[str, int],
    rows: list[dict],
) -> None:
    named = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    if named:
        scopes.append(node.name)
    if isinstance(node, ast.Call):
        func = node.func
        helper = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if helper in PYTHON_HELPERS:
            scope = ".".join(scopes) or "<module>"
            first = _string(node.args[0] if node.args else None)
            second = _string(node.args[1] if len(node.args) > 1 else None)
            if helper == "fields_deprecated":
                entries = [(kw.arg or "<computed>", _string(kw.value)) for kw in node.keywords]
            elif helper == "keyword_renamed":
                third = _string(node.args[2] if len(node.args) > 2 else None)
                entries = [(f"{first}.{second}", third)]
            else:
                entries = [(first, second)]
            for item, replacement in entries:
                key = f"{name}::{scope}::{item}"
                seen[key] = seen.get(key, 0) + 1
                rows.append(
                    {
                        "file": name,
                        "kind": "python",
                        "item": item + ("" if seen[key] == 1 else f"#{seen[key]}"),
                        "scope": scope,
                        "replacement": replacement,
                        "since": _since_keyword(node),
                        "removed_in": "4.0",
                    }
                )
    for child in ast.iter_child_nodes(node):
        _visit_python_rows(child, name, scopes, seen, rows)
    if named:
        scopes.pop()


def python_rows() -> list[dict]:
    rows: list[dict] = []
    for name in tracked("*.py"):
        if not name.startswith(PYTHON_ROOT) or name.endswith("_deprecation.py"):
            continue
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        _visit_python_rows(tree, name, [], {}, rows)
    return rows


def _quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render() -> str:
    rows = sorted(
        rust_rows() + python_rows(),
        key=lambda row: (row["file"], row["item"], row.get("scope", "")),
    )
    out = [
        "# Every deprecated item and the release that removes it.",
        "# Generated by scripts/deprecation_removals.py --write; never edit by hand.",
        "",
    ]
    for row in rows:
        out.append("[[deprecation]]")
        for key in ("file", "kind", "item", "scope", "replacement", "since", "removed_in"):
            if key in row:
                out.append(f"{key} = {_quote(row[key])}")
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="regenerate the table")
    args = parser.parse_args(argv)
    text = render()
    path = ROOT / TABLE
    if args.write:
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {TABLE} ({text.count('[[deprecation]]')} deprecations)")
        return 0
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        print(f"FAIL {TABLE} is stale; run scripts/deprecation_removals.py --write", file=sys.stderr)
        return 1
    unscheduled = text.count('removed_in = "unscheduled"')
    if unscheduled:
        print(f"FAIL {unscheduled} deprecation(s) name no `since` release, so no removal release", file=sys.stderr)
        return 1
    print(f"deprecation removals: {text.count('[[deprecation]]')} deprecations, each with its removal release")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
