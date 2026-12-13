#!/usr/bin/env python3
"""Generate refusal-detail constants and classes from the reason registries.

A detail id (`<family>.<name>`) is spelled once, in the registry. This script emits

* `crates/antecedent-core/src/reason_details.rs`: `pub mod <family> { pub const <NAME>: &str }`
  plus `REASON_DETAILS`, the allowed codes per detail, and effective refusal classes;
* `python/antecedent/_reason_details.py`: the same ids, codes, and classes.

Producers and tests name the constant; recoding a detail edits one registry row.

Usage:
    python3 scripts/generate_reason_details.py           # write
    python3 scripts/generate_reason_details.py --check   # exit 1 when the outputs drift
    python3 scripts/generate_reason_details.py --class-counts
"""

from __future__ import annotations

import json
import keyword
import re
import sys
from collections import Counter
from pathlib import Path

from _repo import load_toml

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "contract" / "reason_details.toml"
REASON_CODES = ROOT / "contract" / "reason_codes.toml"
RUST_OUT = ROOT / "crates" / "antecedent-core" / "src" / "reason_details.rs"
PY_OUT = ROOT / "python" / "antecedent" / "_reason_details.py"
# Families whose refusal text a crate reads at run time: family -> (Rust snapshot, owner prefix).
# The snapshot holds `<FAMILY>_REFUSALS` (id, text) and, with an owner prefix,
# `<FAMILY>_OWNERS` (id, `<prefix>/<name>`).
TEXT_TABLES = {
    "adaptive_procedure": (
        ROOT / "crates" / "antecedent-contract" / "data" / "adaptive_procedure_refusals.rs",
        "adaptive_inference",
    ),
}

ID = re.compile(r"^([a-z][a-z0-9_]*)\.([a-z0-9_]+)$")
RUST_KEYWORDS = {
    "as",
    "break",
    "const",
    "continue",
    "crate",
    "else",
    "enum",
    "extern",
    "false",
    "fn",
    "for",
    "if",
    "impl",
    "in",
    "let",
    "loop",
    "match",
    "mod",
    "move",
    "mut",
    "pub",
    "ref",
    "return",
    "self",
    "static",
    "struct",
    "super",
    "trait",
    "true",
    "type",
    "unsafe",
    "use",
    "where",
    "while",
    "async",
    "await",
    "dyn",
    "abstract",
    "become",
    "box",
    "do",
    "final",
    "macro",
    "override",
    "priv",
    "typeof",
    "unsized",
    "virtual",
    "yield",
    "try",
}


REFUSAL_CLASSES = ("scientific", "engineering", "resource", "standing")


def load() -> tuple[list[dict], dict[str, str]]:
    rows = load_toml(REGISTRY).get("detail", [])
    codes: dict[str, str] = {}
    problems: list[str] = []
    for row in load_toml(REASON_CODES).get("code", []):
        code = row["id"]
        kind = row.get("class")
        if code in codes:
            problems.append(f"{code}: duplicate reason code")
        if kind not in REFUSAL_CLASSES:
            problems.append(f"{code}: reason code requires a class from {REFUSAL_CLASSES}")
        codes[code] = kind
    seen: set[str] = set()
    for row in rows:
        i = row.get("id", "")
        m = ID.match(i)
        if not m:
            problems.append(f"{i!r}: not `<family>.<name>` in lower snake case")
            continue
        if i in seen:
            problems.append(f"{i}: duplicate detail id")
        seen.add(i)
        if row.get("family") != m.group(1):
            problems.append(f"{i}: family must be {m.group(1)!r}")
        if m.group(1) in RUST_KEYWORDS or keyword.iskeyword(m.group(1)):
            problems.append(f"{i}: family is a reserved word")
        if not row.get("meaning", "").strip():
            problems.append(f"{i}: empty meaning")
        kind = row.get("class")
        reason = row.get("class_reason")
        if "class" in row:
            if kind not in REFUSAL_CLASSES:
                problems.append(f"{i}: detail class must be one of {REFUSAL_CLASSES}")
            if not isinstance(reason, str) or not reason.strip():
                problems.append(f"{i}: detail class requires a class_reason")
        elif "class_reason" in row:
            problems.append(f"{i}: class_reason requires a detail class")
        elif not row.get("codes"):
            problems.append(f"{i}: detail without codes requires its own class")
        for c in row.get("codes", []):
            if c not in codes:
                problems.append(f"{i}: code {c!r} is not in contract/reason_codes.toml")
    if problems:
        sys.exit("reason registries:\n  " + "\n  ".join(problems))
    return sorted(rows, key=lambda r: r["id"]), dict(sorted(codes.items()))


def const_name(i: str) -> str:
    return i.split(".", 1)[1].upper()


def families(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["family"], []).append(r)
    return out


def render_rust(rows: list[dict], codes: dict[str, str]) -> str:
    out = [
        "//! Generated from the reason registries. Do not edit.",
        "//!",
        "//! Every refusal detail id is a constant here: `reason_details::<family>::<NAME>`.",
        "",
        "#![cfg_attr(rustfmt, rustfmt::skip)]",
        "",
        "use crate::reason_code::RefusalClass;",
        "",
        "/// Every registered detail id, sorted.",
        "pub const REASON_DETAILS: &[&str] = &[",
    ]
    out += [f'    "{r["id"]}",' for r in rows]
    out += [
        "];",
        "",
        "/// Detail id and the reason codes it is refused under, sorted by id.",
        "const DETAIL_CODES: &[(&str, &[&str])] = &[",
    ]
    for r in rows:
        cs = ", ".join(f'"{c}"' for c in r.get("codes", []))
        out.append(f'    ("{r["id"]}", &[{cs}]),')
    out += [
        "];",
        "",
        "/// The reason codes `detail` is refused under, or `None` for an unregistered id.",
        "#[must_use]",
        "pub fn codes_of(detail: &str) -> Option<&'static [&'static str]> {",
        "    DETAIL_CODES",
        "        .binary_search_by(|(id, _)| (*id).cmp(detail))",
        "        .ok()",
        "        .map(|at| DETAIL_CODES[at].1)",
        "}",
    ]
    out += ["", "const CODE_CLASSES: &[(&str, RefusalClass)] = &["]
    out += [f'    ("{code}", RefusalClass::{kind.title()}),' for code, kind in codes.items()]
    out += [
        "];",
        "",
        "pub(crate) fn code_class(code: &str) -> Option<RefusalClass> {",
        "    lookup_class(CODE_CLASSES, code)",
        "}",
        "",
        "const DETAIL_CLASSES: &[(&str, RefusalClass)] = &[",
    ]
    out += [
        f'    ("{row["id"]}", RefusalClass::{row["class"].title()}),'
        for row in rows
        if "class" in row
    ]
    out += [
        "];",
        "",
        "/// The class explicitly registered on a detail, including details without codes.",
        "#[must_use]",
        "pub fn class_override(detail: &str) -> Option<RefusalClass> {",
        "    lookup_class(DETAIL_CLASSES, detail)",
        "}",
        "",
        "/// The effective class of a registered detail and one of its declared codes.",
        "/// Returns `None` if the pairing is unregistered.",
        "#[must_use]",
        "pub fn class_of(detail: &str, code: &str) -> Option<RefusalClass> {",
        "    codes_of(detail)?.contains(&code).then_some(())?;",
        "    class_override(detail).or_else(|| code_class(code))",
        "}",
        "",
        "fn lookup_class(table: &[(&str, RefusalClass)], key: &str) -> Option<RefusalClass> {",
        "    table.binary_search_by(|(id, _)| (*id).cmp(key)).ok().map(|at| table[at].1)",
        "}",
    ]
    for fam, group in families(rows).items():
        out += ["", f"/// Details in the `{fam}` family.", f"pub mod {fam} {{"]
        for r in group:
            out.append(f"    /// Detail `{r['id']}`.")
            out.append(f'    pub const {const_name(r["id"])}: &str = "{r["id"]}";')
        out.append("}")
    return "\n".join(out) + "\n"


def render_python(rows: list[dict], codes: dict[str, str]) -> str:
    out = [
        '"""Generated from the reason registries. Do not edit.',
        "",
        "Every refusal detail id is an attribute here: `<family>.<NAME>`.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Final",
    ]
    for fam, group in families(rows).items():
        out += ["", "", f"class {fam}:  # noqa: N801"]
        for r in group:
            line = f'    {const_name(r["id"])}: Final = "{r["id"]}"'
            if len(line) > 100:
                line = f'    {const_name(r["id"])}: Final = (\n        "{r["id"]}"\n    )'
            out.append(line)
    out += ["", "", "ALL: Final[tuple[str, ...]] = ("]
    out += [f'    "{r["id"]}",' for r in rows]
    out += [")", "", "CODES: Final[dict[str, tuple[str, ...]]] = {"]
    for r in rows:
        cs = [f'"{c}"' for c in r.get("codes", [])]
        body = "()" if not cs else f"({cs[0]},)" if len(cs) == 1 else "(" + ", ".join(cs) + ")"
        line = f'    "{r["id"]}": {body},'
        if len(line) > 100:
            line = f'    "{r["id"]}": (\n' + "".join(f"        {c},\n" for c in cs) + "    ),"
        out.append(line)
    out += ["}", "", "CODE_CLASSES: Final[dict[str, str]] = {"]
    out += [f'    "{code}": "{kind}",' for code, kind in codes.items()]
    out += ["}", "", "DETAIL_CLASSES: Final[dict[str, str]] = {"]
    out += [
        f'    "{row["id"]}": "{row["class"]}",' for row in rows if "class" in row
    ]
    out += [
        "}",
        "",
        "",
        "def class_of(detail: str, code: str) -> str | None:",
        '    """The effective class of a registered detail and one of its declared codes."""',
        "    if code not in CODES.get(detail, ()):",
        "        return None",
        "    return DETAIL_CLASSES.get(detail, CODE_CLASSES[code])",
    ]
    return "\n".join(out) + "\n"


def render_text_table(rows: list[dict], family: str, owner_prefix: str | None) -> str:
    """The text of every detail of `family`, for the crate that reads it at run time."""
    group = [r for r in rows if r["family"] == family]
    name = family.upper()
    out = [
        "// Generated by scripts/generate_reason_details.py from contract/reason_details.toml",
        f"// (family {family}). Do not edit.",
        f"const {name}_REFUSALS: &[(&str, &str)] = &[",
    ]
    out += [
        f"    ({json.dumps(r['id'])}, {json.dumps(r['meaning'], ensure_ascii=False)}),"
        for r in group
    ]
    out.append("];")
    if owner_prefix:
        out.append(f"const {name}_OWNERS: &[(&str, &str)] = &[")
        out += [
            f"    ({json.dumps(r['id'])}, {json.dumps(owner_prefix + '/' + r['id'].split('.', 1)[1])}),"
            for r in group
        ]
        out.append("];")
    return "\n".join(out) + "\n"


def main() -> int:
    rows, codes = load()
    if "--class-counts" in sys.argv[1:]:
        code_counts = Counter(codes.values())
        detail_counts = Counter(
            row.get("class", codes.get(code))
            for row in rows
            for code in row.get("codes", []) or [None]
        )
        for kind in REFUSAL_CLASSES:
            print(f"{kind}: {code_counts[kind]} codes, {detail_counts[kind]} detail registrations")
        for code in ("route_not_supported", "not_supported"):
            counts = Counter(
                row.get("class", codes[code]) for row in rows if code in row.get("codes", [])
            )
            classes = ", ".join(f"{counts[kind]} {kind}" for kind in REFUSAL_CLASSES if counts[kind])
            print(f"{code}: {sum(counts.values())} detail registrations ({classes})")
        return 0
    outputs = {RUST_OUT: render_rust(rows, codes), PY_OUT: render_python(rows, codes)}
    for family, (path, owner_prefix) in TEXT_TABLES.items():
        outputs[path] = render_text_table(rows, family, owner_prefix)
    if "--check" in sys.argv[1:]:
        stale = [
            p
            for p, t in outputs.items()
            if not p.is_file() or p.read_text(encoding="utf-8") != t
        ]
        for p in stale:
            print(
                f"{p.relative_to(ROOT)} is stale against the reason registries; run scripts/generate_reason_details.py"
            )
        return 1 if stale else 0
    for p, t in outputs.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t, encoding="utf-8")
    print(f"{len(rows)} detail ids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
