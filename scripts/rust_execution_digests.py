"""Verify or rewrite the pinned digests of the Rust execution audits.

The `rust_execution_*` audits name each reviewed Rust text with
`pin("<audit>.<name>")`; the digests live in `engineering/rust_execution_digests.json`
(see `_rust_digest.py`). Nobody edits that file by hand.

    rust_execution_digests.py --check
        The table is canonical, every `pin(...)` names a table entry and every
        entry is named by a `pin(...)`.

    rust_execution_digests.py --write [--audit NAME ...]
        Re-reviewed Rust text: run the compiled-path audits with the pins of the
        named audits (all audits when none is named) adopting the live digest,
        then rewrite the table. Review `git diff engineering/` afterwards: every
        changed line is a Rust text whose review you are re-accepting. A pin never
        adopts a digest another pin of its audit already holds: that text is a
        different reviewed text, so the audit that compares it with this pin keeps
        rejecting it. The audits are visited as they are; none is edited.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import _rust_digest

ROOT = Path(__file__).resolve().parents[1]


def pinned_keys(root: Path = ROOT) -> dict[str, list[str]]:
    """Every key named by a `pin("...")` call, with the audit files naming it."""
    found: dict[str, list[str]] = {}
    for path in sorted((root / "scripts").glob("rust_execution_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "pin"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.setdefault(node.args[0].value, []).append(path.name)
    return found


def check_problems(root: Path = ROOT) -> list[str]:
    table_path = root / "engineering" / "rust_execution_digests.json"
    if not table_path.is_file():
        return [f"{table_path.relative_to(root)}: missing; run rust_execution_digests.py --write"]
    text = table_path.read_text(encoding="utf-8")
    table = _rust_digest.load_table(table_path)
    problems = []
    if text != _rust_digest.render_table(table):
        problems.append("engineering/rust_execution_digests.json is not canonical; run --write")
    for key, digest in table.items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            problems.append(f"{key}: not a SHA-256 digest")
    named = pinned_keys(root)
    for key in sorted(set(named) - set(table)):
        problems.append(f"{named[key][0]}: pin {key!r} has no table entry; run --write")
    for key in sorted(set(table) - set(named)):
        problems.append(f"pin {key!r} is named by no audit; run --write to drop it")
    for key, files in named.items():
        if len(files) > 1:
            problems.append(f"pin {key!r} is named {len(files)} times ({', '.join(files)})")
    return problems


def _visit_overlapping_readers(root: Path) -> None:
    """Visit independent reader checks even if another classifier wins dispatch."""
    from gate_compiled_path import Snapshots
    from rust_execution_audit import _method_body
    from rust_execution_shared_readers import _BY_SIGNATURE, classify_shared_reader
    from rust_execution_sources import RustExecutionSources
    from rust_execution_typed_transport import _FACADE, classify_typed_transport

    index = RustExecutionSources.from_checkout(root)
    for fn in Snapshots(root).fns:
        definitions = index.resolve(fn.audit_key)
        if len(definitions) != 1:
            continue
        definition = definitions[0]
        if definition.source != _FACADE and fn.audit_key not in _BY_SIGNATURE:
            continue
        body = _method_body(definition.text(root), fn.name)
        classify_shared_reader(root, fn, definition, body)
        classify_typed_transport(root, fn, definition, body)


def write_table(audits: list[str], root: Path = ROOT, unedited: dict[str, str] | None = None) -> int:
    from gate_compiled_path import compiled_path_problems

    named = pinned_keys(root)
    known = {key.partition(".")[0] for key in named}
    unknown = sorted(set(audits) - known)
    if unknown:
        print(f"unknown audit(s): {', '.join(unknown)}; known: {', '.join(sorted(known))}", file=sys.stderr)
        return 2
    prefixes = tuple(f"{audit}." for audit in audits) or ("",)
    _rust_digest.adopting(prefixes)
    try:
        compiled_path_problems(root)
        if {"shared_readers", "typed_transport"} & known & (set(audits) or known):
            _visit_overlapping_readers(root)
        if unedited:
            _rust_digest.offer_unedited(unedited)
        _rust_digest.commit_offers()
        adopted = _rust_digest.adopted()
        visited = _rust_digest.visited()
    finally:
        _rust_digest.adopting(None)
    table = _rust_digest.load_table(root / "engineering" / "rust_execution_digests.json")
    table.update(adopted)
    for key in list(table):
        if key not in named:
            del table[key]
    for key in sorted(set(named) - set(table)):
        print(f"no digest yet for {key}; its audit was not reached", file=sys.stderr)
    for key in sorted(k for k in named if k.startswith(prefixes) and k not in visited):
        print(f"not compared by the audits (kept as is): {key}", file=sys.stderr)
    (root / "engineering" / "rust_execution_digests.json").write_text(
        _rust_digest.render_table(table), encoding="utf-8"
    )
    print(f"adopted {len(adopted)} digest(s)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    parser.add_argument("--audit", action="append", default=[], help="audit name, e.g. composition_families")
    args = parser.parse_args(argv)
    if args.check:
        problems = check_problems()
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        if not problems:
            print("rust_execution_digests: table is current")
        return 1 if problems else 0
    return write_table(args.audit)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
