#!/usr/bin/env python3
"""Generate contract/artifact_inventory.toml from `KIND_INVENTORY` and the code that uses it.

The single source of truth for what each artifact kind is lives in `KIND_INVENTORY`
(`crates/antecedent-io-core/src/catalog_role.rs`): kind, table, category
(study | input | carriage | bundle | infrastructure), continuation and producer
catalog role, and the bundle node kind that carries it. This script adds what the
code already says: the defining module, the Rust files that write and read the kind,
and the Python consumer (`_CONSUMERS` of `_artifact_protocol.py`).

It fails when code and table disagree: a kind registered in `artifact_kinds.rs`, a
versioned kind constant of an artifact module, an artifact module with no row, or a
bundle node kind (`composition_bundle/vocabulary.rs`) that the table does not list.
A kind therefore cannot be added without choosing its category in the table.

Usage:
  python3 -I scripts/generate_artifact_inventory.py            write the file
  python3 -I scripts/generate_artifact_inventory.py --check    fail when it is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "contract" / "artifact_inventory.toml"

IO_CORE = "crates/antecedent-io-core/src"
IO = "crates/antecedent-io/src"
DESIGN = "crates/antecedent-design/src"
KIND_REGISTRIES = {"io-core": f"{IO_CORE}/artifact_kinds.rs", "io": f"{IO}/artifact_kinds.rs"}
CATALOG_ROLE = f"{IO_CORE}/catalog_role.rs"
VOCABULARY = f"{DESIGN}/composition_bundle/vocabulary.rs"
BUNDLE_MODULE = f"{DESIGN}/composition_bundle.rs"
PYTHON_PROTOCOL = "python/antecedent/_artifact_protocol.py"

SKIP_PARTS = ("tests", "test_support", "_tests", "tests.rs")
WRITE_MARK = re.compile(
    r"\bfn (?:encode|write|export|to_bytes|save)\w*|\bEncodedArtifact\b|\bArtifactManifest\b"
)
READ_MARK = re.compile(
    r"\bfn (?:decode|read|load|consume|open|from_bytes|verify|replay)\w*"
    r"|\bArtifactReader\b|\bread_from\b"
)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def rust_files(base: str) -> list[Path]:
    files = []
    for path in sorted((ROOT / base).rglob("*.rs")):
        name = rel(path)
        if any(part in path.name or f"/{part}/" in name for part in SKIP_PARTS):
            continue
        if path.name in {"reason_details.rs"} or "/generated/" in name or "/data/" in name:
            continue
        files.append(path)
    return files


def module_kinds() -> dict[str, str]:
    """Versioned literal kind constants in artifact modules: kind -> defining file."""
    found: dict[str, str] = {}
    pattern = re.compile(
        r'const \w*(?:KIND|FEATURE|ARTIFACT)\w*: &str =\s*"([a-z][a-z0-9_]*_v\d+)";'
    )
    for base in (IO_CORE, IO, DESIGN):
        for path in rust_files(base):
            if "artifact" not in rel(path) and path.name != "composition_bundle.rs":
                continue
            for kind in pattern.findall(text(path)):
                found.setdefault(kind, rel(path))
    return found


def catalog_rows() -> list[dict]:
    """The rows of KIND_INVENTORY: the source of truth for kind, category and bundle kind."""
    source = text(ROOT / CATALOG_ROLE)
    block = source[source.index("pub const KIND_INVENTORY") :]
    block = block[: block.index("\n];")]
    pattern = re.compile(
        r'row\(\s*"([^"]+)",\s*"([^"]+)",\s*"([^"]+)",\s*(None|Some\((\w+)\)),'
        r'\s*(None|Some\((\w+)\)),\s*(None|Some\("([^"]+)"\))\s*,?\s*\)'
    )
    rows = []
    for kind, table, category, _, continuation, _, producer, _, bundle in pattern.findall(block):
        rows.append(
            {
                "kind": kind,
                "table": table,
                "category": category,
                "continuation": continuation,
                "producer": producer,
                "bundle": bundle,
            }
        )
    return rows


def categories() -> list[str]:
    source = text(ROOT / CATALOG_ROLE)
    match = re.search(r"KIND_CATEGORIES: \[&str; \d+\] = \[(.*?)\];", source, re.S)
    return re.findall(r'"([^"]+)"', match.group(1)) if match else []


def code_kinds() -> dict[str, dict]:
    """Every kind the code registers: kind -> {constants, module}."""
    found: dict[str, dict] = {}
    for _, path in KIND_REGISTRIES.items():
        source = text(ROOT / path)
        for const, kind in re.findall(r'const (\w+): &str = "([^"]+)";', source):
            found.setdefault(kind, {"constants": set(), "module": None})["constants"].add(const)
        listing = re.search(r"vec!\[(.*?)\];", source, re.S)
        for kind in re.findall(r'^\s*"([^"]+)",\s*$', listing.group(1) if listing else "", re.M):
            found.setdefault(kind, {"constants": set(), "module": None})
    for kind, path in module_kinds().items():
        found.setdefault(kind, {"constants": set(), "module": None})["module"] = path
    found.setdefault("study", {"constants": set(), "module": f"{IO_CORE}/compiled_study.rs"})
    found.setdefault("composition_bundle_v1", {"constants": set(), "module": BUNDLE_MODULE})
    return found


def bundle_tags() -> set[str]:
    return set(re.findall(r'^\s+\w+ => "([a-z_]+)", ', text(ROOT / VOCABULARY), re.M))


def python_consumers() -> dict[str, str]:
    source = text(ROOT / PYTHON_PROTOCOL)
    block = re.search(r"_CONSUMERS: dict\[.*?\] = \{(.*?)\n\}", source, re.S)
    consumers: dict[str, str] = {}
    if block:
        pattern = re.compile(r'"([^"]+)":\s*\(\s*"([^"]+)",\s*"([^"]+)"\s*,?\s*\)')
        for kind, module, function in pattern.findall(block.group(1)):
            consumers[kind] = f"python/antecedent/{module.replace('.', '/')}.py::{function}"
    return consumers


def stem_tokens(name: str) -> set[str]:
    stem = Path(name).stem
    return {t for t in re.split(r"_|\.", stem) if t and not re.fullmatch(r"v\d+|artifact|wire", t)}


def define_module(kind: str, files: list[str], hint: str | None) -> str:
    """The module that defines the kind: the hint, else the best name match among its files."""
    if hint:
        return hint
    wanted = stem_tokens(kind)
    ranked = sorted(
        files,
        key=lambda path: (
            "artifact" not in path,
            -len(wanted & stem_tokens(path)),
            "/wire" in path,
            path,
        ),
    )
    return ranked[0] if ranked else ""


def references(
    kind: str, constants: set[str], sources: list[tuple[str, str]], bare: bool
) -> tuple[list[str], list[str], list[str]]:
    """Files naming the kind: (all, writers, readers). A magic is matched unquoted."""
    quoted = kind if bare else f'"{kind}"'
    if not bare and not re.search(r"[_.]", kind):
        quoted = "\0"  # a bare word such as `study` is matched by its constants only
    names = [re.compile(rf"\b{re.escape(const)}\b") for const in sorted(constants)]
    every, writers, readers = [], [], []
    for path, body in sources:
        if quoted not in body and not (
            "artifact_kinds" in body and any(name.search(body) for name in names)
        ):
            continue
        if path.endswith(("/artifact_kinds.rs", "/catalog_role.rs", "/migrate.rs")):
            continue
        every.append(path)
        if WRITE_MARK.search(body):
            writers.append(path)
        if READ_MARK.search(body):
            readers.append(path)
    return every, writers, readers


def quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def array(values: list[str]) -> str:
    if not values:
        return "[]"
    return "[\n" + "".join(f"    {quote(value)},\n" for value in values) + "]"


def build() -> tuple[list[dict], list[str]]:
    table = catalog_rows()
    problems: list[str] = []
    allowed = set(categories())
    in_table = {row["kind"] for row in table}
    if len(in_table) != len(table):
        problems.append("KIND_INVENTORY lists a kind twice")
    for row in table:
        if row["category"] not in allowed:
            problems.append(f"{row['kind']}: category {row['category']!r} is not in KIND_CATEGORIES")
    code = code_kinds()
    tags = bundle_tags()
    for kind in sorted(set(code) - in_table):
        problems.append(f"{kind}: registered in code but has no KIND_INVENTORY row")
    for tag in sorted(tags):
        if not any(row["bundle"] == tag for row in table):
            problems.append(f"{tag}: bundle node kind with no KIND_INVENTORY row")
    claimed_files: set[str] = set()
    sources = []
    for base in (IO_CORE, IO, DESIGN, "crates/antecedent/src"):
        for path in rust_files(base):
            sources.append((rel(path), text(path)))
    consumers = python_consumers()
    rows = []
    for row in table:
        kind = row["kind"]
        info = code.get(kind, {"constants": set(), "module": None})
        bare = row["table"] in {"magic", "section"}
        every, writers, readers = references(kind, info["constants"], sources, bare)
        hint = info["module"] or (CATALOG_ROLE if bare else None)
        if row["category"] == "bundle" and row["bundle"] == kind:
            hint = VOCABULARY
        if row["table"] == "retired" or kind == "study":
            hint = f"{IO_CORE}/compiled_study.rs"
        if row["table"] == "module":
            hint = f"{IO_CORE}/{kind}.rs"
            for base in (IO_CORE, IO, DESIGN):
                if (ROOT / base / f"{kind}.rs").exists():
                    hint = f"{base}/{kind}.rs"
                    writers = [hint] if WRITE_MARK.search(text(ROOT / hint)) else []
                    readers = [hint] if READ_MARK.search(text(ROOT / hint)) else []
        module = define_module(kind, every, hint)
        if not module:
            problems.append(f"{kind}: no defining module found")
        claimed_files.add(module)
        claimed_files.update(writers)
        rows.append(
            {
                **row,
                "module": module,
                "producers": writers,
                "consumers": sorted(set(readers) - set(writers)) + sorted(set(readers) & set(writers)),
                "python_consumer": consumers.get(kind, ""),
            }
        )
    for base in (IO_CORE, IO, DESIGN):
        for path in sorted((ROOT / base).glob("*_artifact*.rs")):
            name = rel(path)
            if name not in claimed_files and "tests" not in path.name and path.stem not in in_table:
                problems.append(f"{name}: artifact module with no KIND_INVENTORY row")
    return rows, problems


def render(rows: list[dict]) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    out = [
        "# Generated by scripts/generate_artifact_inventory.py from KIND_INVENTORY",
        "# (crates/antecedent-io-core/src/catalog_role.rs) and the code. Do not edit.",
        "# Regenerate with `python3 -I scripts/generate_artifact_inventory.py`.",
        "# " + ", ".join(f"{name} {counts[name]}" for name in sorted(counts)) + f", total {len(rows)}",
        "",
    ]
    for row in sorted(rows, key=lambda r: (r["category"], r["kind"])):
        out.append("[[artifact]]")
        for key in ("kind", "table", "module", "category"):
            out.append(f"{key} = {quote(row[key])}")
        out.append(f"continuation_role = {quote(row['continuation'])}")
        out.append(f"producer_role = {quote(row['producer'])}")
        out.append(f"bundle_kind = {quote(row['bundle'])}")
        out.append(f"producers = {array(row['producers'])}")
        out.append(f"consumers = {array(row['consumers'])}")
        out.append(f"python_consumer = {quote(row['python_consumer'])}")
        out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help="fail when the file is stale")
    args = parser.parse_args()
    rows, problems = build()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    rendered = render(rows)
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != rendered:
            print(f"{rel(OUTPUT)} is stale; run scripts/generate_artifact_inventory.py", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(rendered, encoding="utf-8")
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(", ".join(f"{name} {counts[name]}" for name in sorted(counts)), f"total {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
