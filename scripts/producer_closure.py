#!/usr/bin/env python3
"""Producer closure: could every record that assurance owes be earned? (ADR 0031, 0032, 0033, 0029)

    python3 scripts/producer_closure.py check            # exit 1 while any gap remains
    python3 scripts/producer_closure.py report [--json]  # every gap, by record and subject kind

The question is answered from code and generated data alone. No verification, measurement or
surface record, receipt or ledger is read, and none is required: a gap is a record that no
producer in the tree could earn, not a record that has not been earned yet.

Subjects are derived, never listed:

* units: the generated unit files (`scripts/derived_units.py`: matrix recipes, constructions,
  graphless rows, capability units), cross-checked against `assurance/unit_index.json`;
* surface elements: `assurance/support/generated/surfaces.toml` (`scripts/surfaces.py`);
* operations: every operation an assurance record lists (`assurance/proof_records.toml`) or an
  operation record describes (`assurance/operation_records.toml`).

What each record kind needs, and where its producer is found:

  verification  a runnable test that declares the unit with `evidence_unit!` (scanned in the
                Rust sources; a constant argument is resolved in its file) or that the evidence
                trace saw handed the unit's result (`returned`, or `declared`, in the generated
                trace projection `assurance/evidence_links.json`; a unit that publishes no
                result is also backed by an execution or citation below the facade). A trace
                producer counts only while its test still exists in source. A matrix unit is
                produced by the recipe-driven matrix harness alone (`matrix_harness_*` shard
                tests): its coverage is derived statically as the fixture keys of
                `crates/antecedent/tests/matrix_harness/fixtures/mod.rs` times the recipes of the
                query each shard test runs. Trace links of a matrix unit are corroboration only.
  measurement   a measurement group declared on a Rust test (`antecedent-measurement-assay`,
                read by `assurance/measurement/measurement_source_groups.py`) with an assay
                owned by the unit. Owed by a unit that publishes a product
                (`publishes_product` in the unit index); a unit that publishes none owes none.
  claim         the unit's claim is composed, and every operation its recipe runs states
                something (`support::statement!`, `scripts/check_claims.py`).
  fuzz          a fuzz target attached to the surface that exists in `assurance/fuzz`.
  adversarial   an adversarial case attached to the surface whose test exists.
  operation     a proof check (Lean theorem, Aeneas theorem, Kani harness) or a test selector
                that resolves in source, and the operation's item exists.

A producer that exists but cannot run is reported with why, and does not close its record:
an `#[ignore]` no lane runs (a writer or timing probe, or an unclassified ignore that
`engineering/slow_correctness_tests.toml` does not list), a Cargo feature no lane enables, a
file compiled into no target, or a test that asserts the refusal of the unit it declares.

Also reported, from the same derivations: artifact formats the surface derivation marks
`no_unit` (with its reason; not a gap), audited entry points that reach no derived unit,
and operation boundaries whose production code refuses nothing at run time.

There is no exemption table. A gap is closed by adding a producer, or by a reason the
derivation itself emits.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import argparse
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT_INDEX = Path("assurance/unit_index.json")
LINKS = Path("assurance/evidence_links.json")
SURFACES = Path("assurance/support/generated/surfaces.toml")
PROOF_RECORDS = Path("assurance/proof_records.toml")
OPERATION_RECORDS = Path("assurance/operation_records.toml")
SITES = Path("assurance/identity/identity_sites.toml")
SLOW_REGISTRY = Path("engineering/slow_correctness_tests.toml")
UNIT_KINDS = ("matrix", "construction", "graphless", "capability")
# The recipe-driven matrix harness: its driver, fixture registry and shard binaries.
HARNESS_DIR = Path("crates/antecedent/tests/matrix_harness")
HARNESS_REGISTRY = HARNESS_DIR / "fixtures" / "mod.rs"
HARNESS_SHARDS = "crates/antecedent/tests/matrix_harness_*.rs"
RECORD_KINDS = ("verification", "measurement", "claim", "fuzz", "adversarial", "operation")
FACADE = "antecedent"
# Ignore classes (scripts/check_ignored_tests.py) whose tests a lane runs as checks.
RUN_CLASSES = frozenset({"measurement", "verification"})
# Where lanes name the Cargo features they build with.
LANE_SOURCES = (".github/workflows", "scripts", "assurance", "engineering", ".config")

_DECLARE = re.compile(r"\bevidence_unit!\s*\(")
_STR_CONST = re.compile(r'\b(?:const|static)\s+([A-Z_][A-Z0-9_]*)\s*:\s*&(?:\'static\s+)?str\s*=\s*"([^"\\]*)"\s*;')
_FEATURES_ARG = re.compile(r"--features(?:[ =]+)[\"']?([A-Za-z0-9_\-/,]+)")
_REFUSAL_ASSERT = re.compile(r"\.unwrap_err\(\)|\.expect_err\(|\.is_err\(\)|\bErr\s*\(")
_SUCCESS = re.compile(r"\.unwrap(?:_or(?:_else|_default)?)?\s*\(|\.expect\(|\?\s*[;.)]|\bOk\s*\(|\.is_ok\(\)")

# -- findings ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gap:
    record: str  # verification | measurement | claim | fuzz | adversarial | operation
    subject_kind: str  # a unit kind, a surface kind, or "operation"
    subject: str
    category: str
    detail: str = ""

    def row(self) -> dict:
        return {"record": self.record, "subject_kind": self.subject_kind, "subject": self.subject,
                "category": self.category, "detail": self.detail}


@dataclass
class Producer:
    test: str  # <path>::<fn>, or the trace selector when no source resolves
    via: str  # declared | traced:<field>
    unrunnable: str | None = None

    def row(self) -> dict:
        out = {"test": self.test, "via": self.via}
        if self.unrunnable:
            out["unrunnable"] = self.unrunnable
        return out


@dataclass
class Facts:
    """Everything the closure is decided from, gathered from code and generated data."""

    units: set[tuple[str, str]]
    indexed: set[tuple[str, str]] = field(default_factory=set)
    publishes: dict[tuple[str, str], bool] = field(default_factory=dict)
    verification: dict[tuple[str, str], list[Producer]] = field(default_factory=dict)
    unresolved_declarations: list[dict] = field(default_factory=list)
    stale_trace_producers: list[dict] = field(default_factory=list)
    corroboration: dict[tuple[str, str], list[Producer]] = field(default_factory=dict)
    harness_problems: list[str] = field(default_factory=list)
    measurement: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    orphan_assays: list[dict] = field(default_factory=list)
    # Unit -> the operations its recipe runs that state nothing (empty when all state).
    claims: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    claim_problems: list[str] = field(default_factory=list)
    surfaces: list[dict] = field(default_factory=list)
    fuzz_targets: set[str] = field(default_factory=set)
    cases: dict[str, bool] = field(default_factory=dict)  # case id -> its test exists
    boundary_refuses: dict[str, bool] = field(default_factory=dict)
    operations: dict[str, dict] = field(default_factory=dict)
    unhoused_known_truth: list[dict] = field(default_factory=list)


# -- source helpers ------------------------------------------------------------------------------


def _rel(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def rust_sources(root: Path) -> list[Path]:
    out = []
    for crate in sorted((root / "crates").iterdir()) if (root / "crates").is_dir() else []:
        for sub in ("src", "tests"):
            base = crate / sub
            if base.is_dir():
                out.extend(p for p in sorted(base.rglob("*.rs")) if "target" not in p.parts)
    return out


@cache
def _package_of(crate_dir: Path) -> str:
    manifest = crate_dir / "Cargo.toml"
    if not manifest.is_file():
        return crate_dir.name
    return tomllib.loads(manifest.read_text(encoding="utf-8")).get("package", {}).get("name", crate_dir.name)


def _split_args(text: str, start: int) -> tuple[list[str], int]:
    """The top-level comma-separated arguments of the call whose `(` is at `start - 1`."""
    depth, args, current, i = 1, [], [], start
    in_str = False
    while i < len(text) and depth:
        ch = text[i]
        if in_str:
            current.append(ch)
            if ch == "\\":
                current.append(text[i + 1])
                i += 1
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            current.append(ch)
        elif ch in "([{":
            depth += 1
            current.append(ch)
        elif ch in ")]}":
            depth -= 1
            if depth:
                current.append(ch)
        elif ch == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        args.append(tail)
    return args, i


def _literal(arg: str, consts: list[tuple[int, str, str]], at: int) -> str | None:
    """A string argument's value: a literal, or a `&str` constant of the file defined before it
    (the nearest one, so a function-local constant shadows a module one)."""
    arg = arg.strip().lstrip("&").strip()
    if m := re.fullmatch(r'"([^"\\]*)"', arg):
        return m.group(1)
    if re.fullmatch(r"[A-Z_][A-Z0-9_]*", arg):
        found = [value for pos, name, value in consts if name == arg and pos < at]
        if found:
            return found[-1]
        later = [value for pos, name, value in consts if name == arg]
        return later[0] if len(later) == 1 else None
    return None


_UNIT_CONST = re.compile(r'const\s+(\w+)\s*:\s*UnitId\s*=\s*UnitId::new\(\s*"([^"]+)"\s*\)')
_GENERATED_UNITS = Path("crates/antecedent/src/support/units_generated.rs")


@cache
def _unit_constants(root: Path) -> dict[str, str]:
    path = root / _GENERATED_UNITS
    return dict(_UNIT_CONST.findall(path.read_text(encoding="utf-8"))) if path.is_file() else {}


_WILD = "[^/#]+"
_TOKEN = re.compile(r"[\w.|-]+\Z")


@dataclass
class Scope:
    """Where an expression is read: its file's items and code, and the function it sits in."""

    items: tuple
    code: str
    consts: list
    owner: object
    at: int  # offset of the expression in `code`


def _statement(code: str, start: int) -> str:
    """The text from `start` to the `;` that ends its statement at bracket depth zero."""
    depth, i = 0, start
    while i < len(code):
        ch = code[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                break
        elif ch == ";" and depth == 0:
            break
        elif ch == '"':
            i += 1
            while i < len(code) and code[i] != '"':
                i += 2 if code[i] == "\\" else 1
        i += 1
    return code[start:i]


def _params(scope: Scope, fn) -> list[str]:
    signature = scope.code[fn.start:fn.body[0]]
    open_at = signature.find("(")
    if open_at < 0:
        return []
    params, _ = _split_args(signature, open_at + 1)
    return [p.split(":")[0].strip().removeprefix("mut ").strip() for p in params]


def _call_args(scope: Scope, fn, position: int, inner: int | None, depth: int) -> list[str] | None:
    """Alternatives (regex pieces) for parameter `position` of `fn` across its same-file
    calls; `inner` indexes a tuple parameter. None when a call passes something unreadable."""
    out: list[str] = []
    for caller in (it for it in scope.items if it.kind == "fn" and it is not fn):
        body = scope.code[caller.body[0]:caller.body[1]]
        for call in re.finditer(rf"(?<!\w){re.escape(fn.name)}\s*\(", body):
            args, _ = _split_args(body, call.end())
            if position >= len(args):
                return None
            arg = args[position].strip()
            if inner is not None:
                if not (arg.startswith("(") and arg.endswith(")")):
                    return None
                parts, _ = _split_args(arg, 1)
                if inner >= len(parts):
                    return None
                arg = parts[inner]
            if re.fullmatch(r"None", arg):
                continue
            arg = re.sub(r"^Some\((.*)\)$", r"\1", arg.strip(), flags=re.S)
            sub = Scope(scope.items, scope.code, scope.consts, caller, caller.body[0] + call.start())
            found = _value(arg, sub, depth + 1)
            if found is None:
                return None
            out.extend(found)
    return out


def _value(expr: str, scope: Scope, depth: int = 0) -> list[str] | None:
    """Regex alternatives for the string an expression evaluates to, or None when unknown."""
    if depth > 4:
        return None
    expr = re.sub(r"\.(?:as_str|to_owned|to_string|clone)\(\)$", "", expr.strip().lstrip("&").strip())
    if (value := _literal(expr, scope.consts, scope.at)) is not None:
        return [re.escape(value)]
    if m := re.match(r'format!\(\s*"((?:[^"\\]|\\.)*)"', expr):
        return [_template(m.group(1), scope, depth)]
    if not re.fullmatch(r"[a-z_]\w*", expr) or scope.owner is None:
        return None
    name = expr
    body = scope.code[scope.owner.body[0]:scope.at]
    lets = list(re.finditer(rf"\blet\s+(?:mut\s+)?{name}\s*(?::[^=;]+)?=", body))
    if lets:
        rhs = _statement(body, lets[-1].end())
        if m := re.match(r'\s*format!\(\s*"((?:[^"\\]|\\.)*)"', rhs):
            sub = Scope(scope.items, scope.code, scope.consts, scope.owner, scope.owner.body[0] + lets[-1].start())
            return [_template(m.group(1), sub, depth)]
        tokens = [t for t in re.findall(r'"((?:[^"\\]|\\.)*)"', rhs) if _TOKEN.match(t)]
        return [re.escape(t) for t in tokens] or None
    if m := list(re.finditer(rf"\bif\s+let\s+Some\(\s*{name}\s*\)\s*=\s*(\w+)", body)):
        name = m[-1].group(1)
    loops = list(re.finditer(r"\bfor\s+(\([^)]*\)|\w+)\s+in\s+\[", body))
    for loop in reversed(loops):
        pattern = [v.strip() for v in loop.group(1).strip("()").split(",")]
        if name not in pattern:
            continue
        elements, _ = _split_args(body, loop.end())
        index = pattern.index(name)
        found = []
        for element in elements:
            if loop.group(1).startswith("("):
                parts, _ = _split_args(element.strip(), 1) if element.strip().startswith("(") else ([], 0)
                element = parts[index] if index < len(parts) else ""
            literal = re.fullmatch(r'\s*"([^"\\]*)"\s*', element)
            if literal is None:
                return None
            found.append(re.escape(literal.group(1)))
        return found
    params = _params(scope, scope.owner)
    for position, param in enumerate(params):
        names = [v.strip() for v in param.strip("()").split(",")] if param.startswith("(") else [param]
        if name in names:
            inner = names.index(name) if param.startswith("(") else None
            return _call_args(scope, scope.owner, position, inner, depth)
    return None


def _template(template: str, scope: Scope, depth: int) -> str:
    """A regex for the strings a `format!` template produces: a placeholder naming a value
    the scope resolves is its alternatives, any other placeholder one axis value."""
    out, last = [], 0
    for m in re.finditer(r"\{\{|\}\}|\{([^{}:]*)(?::[^{}]*)?\}", template):
        out.append(re.escape(template[last:m.start()]))
        last = m.end()
        if m.group(0) in ("{{", "}}"):
            out.append(re.escape(m.group(0)[0]))
            continue
        name = m.group(1).strip()
        found = _value(name, scope, depth + 1) if re.fullmatch(r"[a-z_]\w*", name) else None
        out.append(f"(?:{'|'.join(found)})" if found else _WILD)
    out.append(re.escape(template[last:]))
    return "".join(out)


def resolve_ids(root: Path, kind: str, arg: str, scope: Scope,
                by_kind: dict[str, list[str]]) -> list[str]:
    """The unit ids a declaration's id argument names, derived from source alone: a literal
    or constant, a generated unit constant, or a `format!` template whose placeholders resolve
    through the enclosing function's bindings, loops and the arguments its callers pass."""
    if (value := _literal(arg, scope.consts, scope.at)) is not None:
        return [value]
    if m := re.search(r"units_generated::(\w+)", arg):
        value = _unit_constants(root).get(m.group(1))
        return [value] if value else []
    found = _value(arg, scope)
    if not found:
        return []
    rx = re.compile("(?:" + "|".join(found) + r")\Z")
    return [ident for ident in by_kind.get(kind, []) if rx.match(ident)]


def _is_test(item) -> bool:
    attrs = [re.sub(r"\s+", "", a) for a in item.attrs]
    return any(a in ("#[test]", "#[tokio::test]") or a.startswith("#[tokio::test(") or a.startswith("#[rstest")
               for a in attrs)


def _enclosing_fn(items, pos: int):
    inside = [it for it in items if it.kind == "fn" and it.body[0] <= pos < it.body[1]]
    return min(inside, key=lambda it: it.body[1] - it.body[0]) if inside else None


def _callers(items, code: str, name: str) -> list:
    """The tests of a file that reach helper `name` through same-file calls."""
    fns = [it for it in items if it.kind == "fn"]
    reached = {name}
    changed = True
    while changed:
        changed = False
        for it in fns:
            if it.name in reached:
                continue
            body = code[it.body[0]:it.body[1]]
            # a call, or the function passed by name (`on_large_stack(body)`)
            if any(re.search(rf"(?<!\w){re.escape(n)}\b(?!\s*:)", body) for n in reached):
                reached.add(it.name)
                changed = True
    return [it for it in fns if it.name in reached and _is_test(it)]


def _refusal_only(code: str, test) -> bool:
    body = code[test.body[0]:test.body[1]]
    return bool(_REFUSAL_ASSERT.search(body) and not _SUCCESS.search(body))


def declarations(root: Path, units: set[tuple[str, str]] | None = None) -> tuple[list[dict], list[dict]]:
    """Every `evidence_unit!` in the Rust sources: (resolved, unresolved). A resolved
    declaration names its unit and the tests that make it (the enclosing test, or the tests of
    the file that call the enclosing helper)."""
    from test_evidence import rust_items

    by_kind: dict[str, list[str]] = defaultdict(list)
    for kind, ident in sorted(units or ()):
        by_kind[kind].append(ident)
    resolved, unresolved = [], []
    for path in rust_sources(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "evidence_unit!" not in text or path.name == "trace.rs" and "macro_rules! evidence_unit" in text:
            continue
        if _is_harness_source(root, path):
            continue  # the harness's coverage is derived by harness_producers
        masked, items = rust_items(path)
        code = masked.code
        consts = [(m.start(), m.group(1), m.group(2)) for m in _STR_CONST.finditer(code)]
        rel = _rel(root, path)
        for m in _DECLARE.finditer(masked.skeleton):
            args, _ = _split_args(code, m.end())
            line = code.count("\n", 0, m.start()) + 1
            kind = _literal(args[0], consts, m.start()) if args else None
            owner = _enclosing_fn(items, m.start())
            if owner is None:
                continue  # a macro definition or documentation, not a declaration
            scope = Scope(items, code, consts, owner, m.start())
            ids = resolve_ids(root, kind, args[1], scope, by_kind) \
                if kind is not None and len(args) > 1 else []
            tests = [owner] if _is_test(owner) else _callers(items, code, owner.name)
            row = {"path": rel, "line": line, "kind": kind, "ids": ids,
                   "tests": [t.name for t in tests], "args": args[:2]}
            if kind is None or not ids:
                unresolved.append(row)
                continue
            row["refusal_only"] = {test.name: _refusal_only(code, test) for test in tests}
            resolved.append(row)
    return resolved, unresolved


# -- runnability ---------------------------------------------------------------------------------


@cache
def lane_features(root: Path) -> frozenset[str]:
    """Every Cargo feature some lane builds with: features named on a lane's command line, a
    crate's defaults and verification-test features, the development and trace features the
    verification build adds, measurement groups' features (the measurement runner enables them),
    and features dependency declarations enable, closed under each crate's feature table.
    Feature names are compared across crates."""
    tables: dict[str, list[str]] = defaultdict(list)
    enabled: set[str] = {"development", "evidence-trace", "default"}
    every: set[str] = set()
    for manifest in sorted(root.glob("**/Cargo.toml")):
        if "target" in manifest.relative_to(root).parts:
            continue
        try:
            cargo = tomllib.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        for name, members in cargo.get("features", {}).items():
            tables[name].extend(members)
            every.add(name)
        for values in cargo.get("package", {}).get("metadata", {}).get("verification-test-features", {}).values():
            enabled.update(values)
        sections = [cargo.get(k, {}) for k in ("dependencies", "dev-dependencies", "build-dependencies")]
        sections += [cargo.get("workspace", {}).get("dependencies", {})]
        for target in cargo.get("target", {}).values():
            sections += [target.get(k, {}) for k in ("dependencies", "dev-dependencies")]
        for section in sections:
            for spec in section.values():
                if isinstance(spec, dict):
                    enabled.update(f.rpartition("/")[2] for f in spec.get("features", []))
    for base in LANE_SOURCES:
        directory = root / base
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix not in {".yml", ".yaml", ".sh", ".py", ".toml"}:
                continue
            if path.name.startswith("test_"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "--all-features" in text:
                enabled.update(every)
            for m in _FEATURES_ARG.finditer(text):
                enabled.update(f.strip().rpartition("/")[2] for f in m.group(1).split(",")
                               if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_\-/]*", f.strip()))
    try:
        for group in _source_groups(root).values():
            enabled.update(group.get("features", []))
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    pending = list(enabled)
    while pending:
        name = pending.pop()
        for member in tables.get(name, []):
            if member.startswith("dep:"):
                continue
            feature = member.rpartition("/")[2].rstrip("?")
            if feature not in enabled:
                enabled.add(feature)
                pending.append(feature)
    return frozenset(enabled)


@cache
def _source_groups(root: Path) -> dict[int, dict]:
    from measurement_source_groups import source_groups

    return source_groups(root)


@cache
def _slow_registry(root: Path) -> frozenset[tuple[str, str]]:
    path = root / SLOW_REGISTRY
    if not path.is_file():
        return frozenset()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return frozenset((row.get("path"), row.get("name")) for table in ("slow", "other") for row in data.get(table, []))


_MOD_DECL = re.compile(r"((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;")
_PATH_ATTR = re.compile(r'#\[\s*path\s*=\s*"([^"]+)"\s*\]')


@cache
def _test_targets(root: Path, crate_dir: Path) -> dict[str, tuple[str, list[str], list[str]]]:
    """File under `tests/` -> (cargo target, its required features, the cfg attributes of the
    `mod` declarations that include it) for every integration target of the crate."""
    from test_evidence import mask_rust

    manifest = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
    entries = list(manifest.get("test", []))
    if manifest.get("package", {}).get("autotests", True):
        explicit = {e.get("path", f"tests/{e['name']}.rs") for e in entries}
        entries += [{"name": p.stem, "path": f"tests/{p.name}"} for p in sorted((crate_dir / "tests").glob("*.rs"))
                    if f"tests/{p.name}" not in explicit]
    out: dict[str, tuple[str, list[str], list[str]]] = {}
    for entry in entries:
        start = (crate_dir / entry.get("path", f"tests/{entry['name']}.rs")).resolve()
        required = list(entry.get("required-features", []))
        pending = [(start, [])]
        while pending:
            path, attrs = pending.pop()
            rel = _rel(root, path)
            if rel in out or not path.is_file():
                continue
            out[rel] = (entry["name"], required, attrs)
            code = mask_rust(path.read_text(encoding="utf-8", errors="ignore")).code
            base = path.parent if path == start or path.name == "mod.rs" else path.with_suffix("")
            for m in _MOD_DECL.finditer(code):
                declared = _PATH_ATTR.search(m.group(1))
                cfgs = [a for a in re.findall(r"#\[[^\]]*\]", m.group(1)) if "cfg" in a]
                candidates = [path.parent / declared.group(1)] if declared else [
                    base / f"{m.group(2)}.rs", base / m.group(2) / "mod.rs"]
                for cand in candidates:
                    if cand.is_file():
                        pending.append((cand.resolve(), attrs + cfgs))
                        break
    return out


def _cfg_problem(attrs: list[str], root: Path) -> str | None:
    """Why a set of `cfg` attributes keeps an item out of every lane, or None."""
    from test_evidence import _FEATURE_ONLY_CFG, _cfg_features

    needed = set()
    for attr in attrs:
        flat = re.sub(r"\s+", "", attr)
        if _FEATURE_ONLY_CFG.fullmatch(flat):
            needed.update(_cfg_features(attr))
    missing = sorted(needed - lane_features(root))
    return f"needs Cargo feature(s) {', '.join(missing)} that no lane enables" if missing else None


@cache
def unrunnable(root: Path, rel: str, name: str) -> str | None:
    """Why test `name` of `rel` would not run in any lane, or None when some lane runs it."""
    import check_ignored_tests as cit
    from test_evidence import rust_file_attrs, rust_items

    path = root / rel
    if not path.is_file():
        return "its file does not exist"
    masked, items = rust_items(path)
    fns = [it for it in items if it.kind == "fn" and it.name == name]
    if not fns:
        return None  # generated by a macro; its arms are judged where they are declared
    item = fns[0]
    if not _is_test(item):
        return "is not a #[test]"
    for attr in item.attrs:
        flat = re.sub(r"\s+", " ", attr).replace("# [", "#[").strip()
        if not re.match(r"#\[\s*ignore\b", flat):
            continue
        reason = cit.REASON.match(flat)
        klass = cit.rule_class(reason.group(1) if reason else None)
        if klass in RUN_CLASSES or (rel, name) in _slow_registry(root):
            break
        return f"is #[ignore]d as {klass or 'unclassified'}; no lane runs it as a check"
    attrs = [*rust_file_attrs(masked), *item.attrs]
    attrs += [a for block in items if block.kind == "mod" and block.body[0] < item.start < block.body[1]
              for a in block.attrs]
    parts = Path(rel).parts
    if len(parts) > 3 and parts[2] == "tests":
        target = _test_targets(root, root / parts[0] / parts[1]).get(rel)
        if target is None:
            return "its file is compiled into no cargo target"
        _, required, included = target
        attrs += included
        attrs += [f'#[cfg(feature = "{f}")]' for f in required]
    return _cfg_problem(attrs, root)


# -- verification --------------------------------------------------------------------------------


@cache
def _fn_index(root: Path) -> dict[tuple[str, str], list[str]]:
    """(package, fn or identifier) -> the source files of the package that define it."""
    out: dict[tuple[str, str], list[str]] = defaultdict(list)
    for path in rust_sources(root):
        package = _package_of(path.parents[len(path.relative_to(root).parts) - 3])
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = _rel(root, path)
        for name in set(re.findall(r"\bfn\s+(\w+)", text)):
            out[(package, name)].append(rel)
    return out


def resolve_selector(root: Path, selector: str) -> tuple[str, str] | None:
    """(file, fn) of a traced test selector `<package>::<binary>::<module path>::<fn>`."""
    parts = selector.split("::")
    if len(parts) < 3:
        return None
    package, binary, name = parts[0], parts[1], parts[-1]
    modules = set(parts[2:-1]) | {binary}
    files = [f for f in _fn_index(root).get((package, name), [])
             if (binary == "lib") == ("/src/" in f)]
    if not files:
        return None
    best = [f for f in files if Path(f).stem in modules or Path(f).parent.name in modules]
    return (sorted(best or files)[0], name)


def trace_producers(root: Path, publishes: dict[tuple[str, str], bool]) -> tuple[
        dict[tuple[str, str], list[Producer]], list[dict]]:
    """Unit -> the tests the evidence trace saw handed its result or declaring it, and the trace
    selectors that no longer name a test in source."""
    import unit_sources as us

    path = root / LINKS
    if not path.is_file():
        return {}, []
    links = json.loads(path.read_text(encoding="utf-8"))
    names = [tuple(u.split("\t", 1)) for u in links.get("units", [])]
    out: dict[tuple[str, str], list[Producer]] = defaultdict(list)
    stale = []
    for selector, entry in sorted(links.get("passes", {}).items()):
        entry = {k: [names[i] for i in v] if isinstance(v, list) else v for k, v in entry.items()}
        below = not selector.startswith(FACADE + "::")
        refused = {tuple(u) for u in entry.get("refused", [])}
        credited = []
        for key in us.reached_units(entry):
            if not us.credits(entry, key):
                continue
            for via in ("returned", "declared", "executed", "cited"):
                if key in {tuple(u) for u in entry.get(via, [])}:
                    break
            if via in ("executed", "cited") and (publishes.get(key, True) or via == "cited" and not below):
                continue
            credited.append((key, via))
        if not credited:
            continue
        located = resolve_selector(root, selector)
        if located is None:
            stale.append({"selector": selector, "units": [f"{k}:{i}" for (k, i), _ in credited]})
            continue
        rel, name = located
        why = unrunnable(root, rel, name)
        for key, via in credited:
            reason = why
            if reason is None and key in refused:
                reason = "the trace saw it refuse the unit it is credited with"
            out[key].append(Producer(f"{rel}::{name}", f"traced:{via}", reason))
    return dict(out), stale


def declared_producers(root: Path, units: set[tuple[str, str]] | None = None) -> tuple[
        dict[tuple[str, str], list[Producer]], list[dict]]:
    resolved, unresolved = declarations(root, units)
    out: dict[tuple[str, str], list[Producer]] = defaultdict(list)
    for row in resolved:
        for ident in row["ids"]:
            for test in row["tests"]:
                why = unrunnable(root, row["path"], test)
                if why is None and row.get("refusal_only", {}).get(test):
                    why = "asserts only the refusal of the unit it declares"
                out[(row["kind"], ident)].append(Producer(f"{row['path']}::{test}", "declared", why))
        if not row["tests"]:
            unresolved.append({**row, "why": "no test reaches the declaring function"})
    return dict(out), unresolved


# -- matrix harness ------------------------------------------------------------------------------


def _is_harness_source(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to((root / HARNESS_DIR).resolve())
    except ValueError:
        return False
    return True


_FIXTURE_BLOCK = re.compile(r"\bFixture\s*\{(.*?)\}", re.S)
_AXIS_LIST = r"{field}\s*:\s*&\[([^\]]*)\]"


def harness_fixtures(root: Path) -> tuple[list[dict], list[str]]:
    """The fixture keys of the harness registry (`FIXTURES` in its `fixtures/mod.rs`): each entry's
    queries, graph classes and inference mode (None for both), with the module whose `prepare`
    builds it. An entry whose module or `prepare` does not exist is a problem, not a fixture."""
    from test_evidence import mask_rust

    path = root / HARNESS_REGISTRY
    if not path.is_file():
        return [], []
    code = mask_rust(path.read_text(encoding="utf-8")).code
    start = code.find("FIXTURES")
    fixtures, problems = [], []
    for m in _FIXTURE_BLOCK.finditer(code, start if start >= 0 else len(code)):
        body = m.group(1)
        axes = {}
        for name, prefix in (("queries", "Q"), ("graph_classes", "G")):
            listed = re.search(_AXIS_LIST.format(field=name), body)
            axes[name] = re.findall(rf"\b{prefix}::(\w+)", listed.group(1)) if listed else []
        inference = re.search(r"inference\s*:\s*(?:None|Some\(\s*(?:\w+::)*(\w+)\s*\))", body)
        prepare = re.search(r"prepare\s*:\s*(\w+)::(\w+)", body)
        line = code.count("\n", 0, m.start()) + 1
        if not (axes["queries"] and axes["graph_classes"] and inference and prepare):
            problems.append(f"{HARNESS_REGISTRY}:{line}: a fixture entry this reader cannot parse")
            continue
        module = path.parent / f"{prepare.group(1)}.rs"
        if not module.is_file() or not re.search(
                rf"\bpub\s+fn\s+{prepare.group(2)}\s*\(", module.read_text(encoding="utf-8")):
            problems.append(f"{HARNESS_REGISTRY}:{line}: {prepare.group(1)}::{prepare.group(2)} does not exist")
            continue
        fixtures.append({"queries": axes["queries"], "graph_classes": axes["graph_classes"],
                         "inference": inference.group(1), "module": _rel(root, module), "line": line})
    return fixtures, problems


def harness_tests(root: Path) -> dict[tuple[str, str], list[str]]:
    """(shard file, test) -> the queries the test runs through `matrix_harness::run`."""
    from test_evidence import rust_items

    out: dict[tuple[str, str], list[str]] = {}
    for path in sorted(root.glob(HARNESS_SHARDS)):
        masked, items = rust_items(path)
        for item in items:
            if item.kind != "fn" or not _is_test(item):
                continue
            body = masked.code[item.body[0]:item.body[1]]
            queries = re.findall(r"\bmatrix_harness::run\s*\(\s*SupportQuery::(\w+)\s*\)", body)
            if queries:
                out[(_rel(root, path), item.name)] = queries
    return out


def harness_producers(root: Path, units: set[tuple[str, str]]) -> tuple[
        dict[tuple[str, str], list[Producer]], list[str]]:
    """Matrix unit -> the harness shard tests whose query and fixture key cover it: a unit
    `Query/Graph/structure/inference/validation` is produced by every shard test running `Query`
    when exactly one registry entry serves its query, graph class and inference mode (the
    harness fails a coordinate that none or several serve)."""
    fixtures, problems = harness_fixtures(root)
    tests = harness_tests(root)
    out: dict[tuple[str, str], list[Producer]] = defaultdict(list)
    for kind, ident in sorted(units):
        if kind != "matrix":
            continue
        parts = ident.split("/")
        if len(parts) != 5:
            continue
        query, graph, _, inference, _ = parts
        serving = [f for f in fixtures if query in f["queries"] and graph in f["graph_classes"]
                   and f["inference"] in (None, inference)]
        if len(serving) != 1:
            if len(serving) > 1:
                problems.append(f"{query}/{graph}/{inference}: served by {len(serving)} fixtures")
            continue
        for (rel, name), queries in sorted(tests.items()):
            if query in queries:
                out[(kind, ident)].append(Producer(f"{rel}::{name}", "harness", unrunnable(root, rel, name)))
    return dict(out), sorted(set(problems))


def construction_check_producers(root: Path, units: set[tuple[str, str]]) -> dict[
        tuple[str, str], list[Producer]]:
    """Construction -> the construction checks whose scope holds it (declared on
    `support::Construction`, generated into construction_units.toml and read by
    `scripts/unit_index.py`). A
    check is a producer when its test loops over that scope and declares the constructions it
    asserts about with `evidence_unit!("construction", ..)` (in its body or a function of its
    file it reaches)."""
    import derived_units as du
    import unit_index as ui
    from test_evidence import rust_items

    matrix = du.matrix(root)
    references: dict[str, list[tuple[str, tuple[str, ...], str]]] = defaultdict(list)
    for key, (test, axes, method) in ui.construction_checks(root).items():
        references[key].append((test, axes, method))
    for key, (_, refs) in ui.temporal_modality_references(root).items():
        # each exact reference checks the part of the construction's scope it names
        references[key] = [(test, ref, "*") for test, ref in refs]

    def declares(rel: str, name: str) -> bool:
        path = root / rel
        if not path.is_file():
            return False
        masked, items = rust_items(path)
        code = masked.code
        test = next((it for it in items if it.kind == "fn" and it.name == name), None)
        if test is None:
            return False
        reached = {test.name}
        pending = [test]
        while pending:
            body = code[pending.pop().body[0]:]
            body = body[:body.find("\n}") + 2] if "\n}" in body else body
            for it in items:
                if it.kind == "fn" and it.name not in reached and re.search(rf"(?<!\w){re.escape(it.name)}\b", body):
                    reached.add(it.name)
                    pending.append(it)
        return any(re.search(r'evidence_unit!\s*\(\s*"construction"', code[it.body[0]:it.body[1]])
                   for it in items if it.kind == "fn" and it.name in reached)

    out: dict[tuple[str, str], list[Producer]] = defaultdict(list)
    for kind, ident in sorted(units):
        if kind != "construction":
            continue
        cell_id, _, key = ident.partition("#")
        cell = matrix.get(cell_id)
        if cell is None:
            continue
        for check, axes, method in references.get(key, []):
            if method != "*" and method not in cell.get("estimators", []):
                continue
            if not ui.construction_axes_match(cell, axes):
                continue
            rel, _, name = check.rpartition("::")
            why = unrunnable(root, rel, name)
            if why is None and not declares(rel, name):
                why = "the construction check declares no construction it asserts about"
            out[(kind, ident)].append(Producer(check, "construction_check", why))
    return dict(out)


# A known-truth assertion: a numeric comparison within a stated tolerance, or a helper named for one.
_TOLERANCE = re.compile(r"\.abs\(\)\s*<=?|\b(?:close|assert_close|assert_near|near|approx_eq|assert_relative_eq|assert_abs_diff_eq)!?\s*\(")
# A test states it checks a known truth: by its name, its file or its doc comment.
_TRUTH_WORDS = re.compile(r"known_truth|known truth|truth|reference|oracle|hand|exact|closed.form|unbiased|textbook", re.I)
_KERNEL_CALL = re.compile(r"\bantecedent_(?!core\b|data\b|graph\b)\w+::(?:\w+::)*[a-z_]\w*\s*\(")
_REFERENCE_CALL = re.compile(r"::\w*(?:_ppf|_cdf|_pdf|_quantile|_sf)\s*\($")
_FACADE_RUN = re.compile(r"\.(?:run|estimate|execute|analyze|run_retained)\s*\(|\bStudy::|\bcompile_\w+\s*\(")
_MEASUREMENT_IGNORE = re.compile(r'#\[\s*ignore\s*=\s*"(?:measurement|coverage:|measurement|performance:|probe:|diagnostic:|writes |timing)')


def unhoused_known_truth(root: Path, producers: dict[tuple[str, str], list[Producer]]) -> list[dict]:
    """Facade tests that assert a kernel's numeric result against a stated known truth and back no
    unit: the test (or a same-file function it reaches) compares within a tolerance, its name,
    file or doc comment says what truth it checks, it computes the checked value by calling a
    kernel crate directly and runs no facade route, and it neither declares a unit nor is
    credited one by the trace. Such a check is verification evidence that reaches no compiled family: either the
    code it checks publishes without being lowered, or it belongs to engineering and should say
    so by not claiming a truth."""
    from test_evidence import rust_items

    credited = {p.test for ps in producers.values() for p in ps}
    out = []
    for path in rust_sources(root):
        rel = _rel(root, path)
        if not rel.startswith(f"crates/{FACADE}/"):
            continue  # units are published by the facade; kernel tests check kernels
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "#[test]" not in text:
            continue
        masked, items = rust_items(path)
        code = masked.code
        fns = [it for it in items if it.kind == "fn"]
        for test in (it for it in fns if _is_test(it)):
            key = f"{rel}::{test.name}"
            if key in credited or any(_MEASUREMENT_IGNORE.match(re.sub(r"\s+", " ", a)) for a in test.attrs):
                continue
            doc = " ".join(a for a in test.attrs if a.lstrip().startswith("#[doc"))
            start = text.rfind("\n\n", 0, test.start)
            comments = " ".join(line.strip() for line in text[max(start, 0):test.start].splitlines()
                                if line.strip().startswith("///"))
            if not _TRUTH_WORDS.search(" ".join((test.name, path.stem, doc, comments))):
                continue
            body = code[test.body[0]:test.body[1]]
            reached = [body]
            for helper in fns:
                if helper is not test and re.search(rf"(?<!\w){re.escape(helper.name)}\s*\(", body):
                    reached.append(code[helper.body[0]:helper.body[1]])
            joined = "\n".join(reached)
            if not _TOLERANCE.search(joined) or "evidence_unit!" in joined:
                continue
            # The checked value is computed by a kernel the test calls directly, not by a facade
            # route. A reference distribution (a quantile, cdf or density) states the truth side of
            # an assertion; a test whose only kernel calls are those checks test-support code.
            computed = [m.group(0) for m in _KERNEL_CALL.finditer(joined)
                        if not _REFERENCE_CALL.search(m.group(0))]
            if not computed or _FACADE_RUN.search(joined):
                continue
            out.append({"test": key, "crate": rel.split("/")[1]})
    return out


# -- gather ----------------------------------------------------------------------------------------


def _unit_index(root: Path) -> tuple[set[tuple[str, str]], dict[tuple[str, str], bool]]:
    path = root / UNIT_INDEX
    if not path.is_file():
        return set(), {}
    data = json.loads(path.read_text(encoding="utf-8"))
    indexed, publishes = set(), {}
    for unit in data.get("units", []):
        key = (unit["kind"], unit["id"])
        if unit.get("claim") is None and key in indexed:
            continue
        indexed.add(key)
        publishes[key] = bool(unit.get("publishes_product", True))
    return indexed, publishes


def _surfaces(root: Path) -> list[dict]:
    path = root / SURFACES
    return tomllib.loads(path.read_text(encoding="utf-8")).get("surface", []) if path.is_file() else []


def _operations(root: Path) -> dict[str, dict]:
    """Operation id -> what could justify it: its item, its proof checks and test selectors, each
    with whether it resolves in source."""
    from formal_index import Index

    index = Index(root)
    assurance = index.records
    described = {op["id"]: op for op in tomllib.loads((root / OPERATION_RECORDS).read_text(encoding="utf-8"))
                 .get("operations", [])} if (root / OPERATION_RECORDS).is_file() else {}
    sites = tomllib.loads((root / SITES).read_text(encoding="utf-8")).get("sites", []) if (root / SITES).is_file() else []
    listed: dict[str, list[dict]] = defaultdict(list)
    for record in assurance.get("records", []):
        for op_id in record.get("operations", []):
            listed[op_id].extend({**check, "record": record["id"]} for check in record.get("checks", []))
    out = {}
    for op_id in sorted(set(listed) | set(described)):
        op = described.get(op_id)
        producers = []
        for check in listed.get(op_id, []):
            producers.append({"source": f"{check['record']}:{check['kind']}", **_check_problem(root, index, check)})
        for selector in (op or {}).get("tests", []):
            problem = index.problem(selector, ("unit", "adversarial", "kani")) if not selector.startswith("python:") \
                else _python_test_problem(root, selector)
            producers.append({"source": selector, "missing": [problem] if problem else []})
        if op is not None:
            for site in sites:
                if site.get("file") == op.get("file") and site.get("item") == op.get("item"):
                    for ref in site.get("checks", []):
                        if ref.startswith("assurance:"):
                            continue
                        problem = index.problem(ref, ("unit", "adversarial", "kani", "aeneas"))
                        producers.append({"source": f"site {site['id']}: {ref}", "missing": [problem] if problem else []})
        item = None
        if op is None:
            item = "no operation record describes it"
        else:
            item = index.item_problem(op["file"], op["item"])
        out[op_id] = {"listed": op_id in listed, "item_problem": item, "producers": producers}
    return out


def _python_test_problem(root: Path, selector: str) -> str | None:
    rel, _, test = selector.removeprefix("python:").rpartition("::")
    path = root / rel
    if not path.is_file():
        return "names no Python file"
    found = re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(test)}\b", path.read_text(encoding="utf-8"), re.M)
    return None if found else "names no test function"


def _check_problem(root: Path, index, check: dict) -> dict:
    """The names of a proof check that do not resolve in source."""
    missing = [f"file {f} does not exist" for f in check.get("files", []) if not (root / f).is_file()]
    kind = check.get("kind")
    if kind == "bounded_model_check":
        harnesses = index.names("kani")
        missing += [f"harness {h['name']}" for h in check.get("harnesses", []) if h.get("name") not in harnesses]
    elif kind == "verified_implementation":
        theorems = index.names("aeneas")
        missing += [f"theorem {t}" for t in check.get("theorems", []) if t not in theorems]
    else:
        text = "\n".join((root / f).read_text(encoding="utf-8", errors="ignore")
                         for f in check.get("files", []) if (root / f).is_file() and f.endswith(".lean"))
        for theorem in check.get("theorems", []):
            short = theorem.rpartition(".")[2]
            if not re.search(rf"\b(?:theorem|lemma|def|instance|abbrev)\s+(?:[\w.]*\.)?{re.escape(short)}\b", text):
                missing.append(f"theorem {theorem}")
        if not check.get("theorems") and not check.get("harnesses"):
            missing.append("names no theorem or harness")
    return {"missing": missing}


def case_tests(root: Path) -> dict[str, bool]:
    """Adversarial case id -> whether its runner declares its test (scripts/adversarial.py)."""
    import _repo
    import adversarial
    import surfaces as sf

    texts: dict[str, str] = {}
    out = {}
    for case in _repo.load_toml(root / sf.CAMPAIGN).get("cases", []):
        runner, name = case.get("runner"), case.get("test", "")
        if runner in adversarial.LEAN_MODULES:
            out[case["id"]] = bool(adversarial._case_files(root, runner, name))
            continue
        if runner not in adversarial.SOURCES:
            out[case["id"]] = False
            continue
        directory, pattern, regex = adversarial.SOURCES[runner]
        if runner not in texts:
            texts[runner] = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                                      for p in sorted((root / directory).glob(pattern)))
        out[case["id"]] = re.search(regex.format(name=re.escape(name)), texts[runner], re.S) is not None
    return out


def gather(root: Path = ROOT) -> Facts:
    import check_claims
    import derived_units as du
    import surfaces as sf

    units = du.units(root)
    indexed, publishes = _unit_index(root)
    facts = Facts(units=units, indexed=indexed, publishes=publishes)

    declared, unresolved = declared_producers(root, units)
    traced, stale = trace_producers(root, publishes)
    harness, facts.harness_problems = harness_producers(root, units)
    checks = construction_check_producers(root, units)
    for source in (declared, harness, checks):
        for key, producers in source.items():
            facts.verification.setdefault(key, []).extend(producers)
    for key, producers in traced.items():
        # A matrix unit's producer is found in source (the harness); its trace links corroborate.
        target = facts.corroboration if key[0] == "matrix" else facts.verification
        target.setdefault(key, []).extend(producers)
    facts.unresolved_declarations = unresolved
    facts.unhoused_known_truth = unhoused_known_truth(root, facts.verification)
    facts.stale_trace_producers = stale

    for group in _source_groups(root).values():
        for owner, product, assay in group.get("assays", ()):
            kind, _, ident = owner.partition(":")
            key = (kind, ident)
            facts.measurement.setdefault(key, []).append(f"{group['label']} [{product}]")
            if key not in units:
                facts.orphan_assays.append({"assay": assay, "owner": owner, "group": group["label"]})

    unstated = check_claims.unstated(root)
    facts.claims = {key: list(unstated.get(key, ())) for key in check_claims.claim_of(root)}
    facts.claim_problems = [p for p in check_claims.problems(root) if ": states nothing, and " not in p]

    facts.surfaces = _surfaces(root)
    facts.fuzz_targets = set(sf.fuzz_targets(root))
    facts.cases = case_tests(root)
    for surface in facts.surfaces:
        if surface["kind"] == "boundary":
            text = "\n".join(sf.production_text(root / f) for f in surface.get("files", []) if (root / f).is_file())
            facts.boundary_refuses[surface["id"]] = sf.refuses(text)
    facts.operations = _operations(root)
    return facts


# -- closure ---------------------------------------------------------------------------------------


def closure(facts: Facts) -> tuple[list[Gap], dict]:
    """Every gap, and what is closed by a reason the derivations emit."""
    gaps: list[Gap] = []
    reasoned: dict[str, list] = {"no_measurement_owed": [], "no_unit_formats": []}
    for key in sorted(facts.units):
        kind, ident = key
        if facts.indexed and key not in facts.indexed:
            gaps.append(Gap("verification", kind, ident, "unit_not_indexed",
                            "the unit index has no entry for this derived unit"))
        producers = facts.verification.get(key, [])
        if not producers:
            gaps.append(Gap("verification", kind, ident, "no_producer",
                            "no test declares it with evidence_unit! or is handed its result"))
        elif all(p.unrunnable for p in producers):
            gaps.append(Gap("verification", kind, ident, "producer_unrunnable",
                            "; ".join(sorted({f"{p.test}: {p.unrunnable}" for p in producers}))))
        if facts.publishes.get(key, True):
            if not facts.measurement.get(key):
                gaps.append(Gap("measurement", kind, ident, "no_producer",
                                "publishes a product and no measurement group declares an assay it owns"))
        else:
            reasoned["no_measurement_owed"].append(f"{kind}:{ident}")
        if key not in facts.claims:
            gaps.append(Gap("claim", kind, ident, "no_claim", "no claim is composed for it"))
        elif facts.claims[key]:
            gaps.append(Gap("claim", kind, ident, "operation_unstated",
                            "runs " + ", ".join(facts.claims[key]) + ", which states nothing"))
    for key in sorted(facts.indexed - facts.units):
        gaps.append(Gap("verification", key[0], key[1], "indexed_not_derived",
                        "the unit index lists a unit the generated unit files do not derive"))
    for row in facts.unresolved_declarations:
        gaps.append(Gap("verification", row.get("kind") or "unknown", f"{row['path']}:{row['line']}",
                        "declaration_unresolved",
                        row.get("why") or f"evidence_unit!({', '.join(row['args'])}) names no literal unit"))
    for row in facts.stale_trace_producers:
        for unit in row["units"]:
            kind, _, ident = unit.partition(":")
            if (kind, ident) in facts.units and not any(
                    not p.unrunnable for p in facts.verification.get((kind, ident), [])):
                continue  # already reported as the unit's own gap
            gaps.append(Gap("verification", kind, ident, "trace_test_missing",
                            f"{row['selector']} no longer names a test in source"))
    for problem in facts.harness_problems:
        gaps.append(Gap("verification", "matrix", problem.partition(": ")[0], "harness_fixture_problem", problem))
    for row in facts.unhoused_known_truth:
        gaps.append(Gap("verification", "test", row["test"], "known_truth_reaches_no_unit",
                        "asserts a stated known truth within a tolerance and backs no unit"))
    for row in facts.orphan_assays:
        kind = row["owner"].partition(":")[0]
        gaps.append(Gap("measurement", kind, row["owner"].partition(":")[2], "assay_owner_not_a_unit",
                        f"{row['group']}: {row['assay']}"))
    for problem in facts.claim_problems:
        gaps.append(Gap("claim", "claim", problem.partition(":")[0], "claim_problem", problem))
    for surface in facts.surfaces:
        sid, skind, reach = surface["id"], surface["kind"], int(surface.get("units", 0))
        if skind == "format" and surface.get("no_unit"):
            reasoned["no_unit_formats"].append({"surface": sid, "reason": surface["no_unit"]})
            continue
        if skind == "boundary" and not facts.boundary_refuses.get(sid, True):
            gaps.append(Gap("adversarial", skind, sid, "boundary_refuses_nothing",
                            "its production code constructs no error or refusal"))
        if not reach:
            category = "entry_reaches_no_unit" if skind == "entry" else "reaches_no_unit"
            gaps.append(Gap("fuzz", skind, sid, category,
                            "the derivation reaches no unit through it and states no reason"))
            continue
        fuzz = surface.get("fuzz", [])
        if not fuzz:
            gaps.append(Gap("fuzz", skind, sid, "no_producer", "no fuzz target is attached"))
        elif not any(t in facts.fuzz_targets for t in fuzz):
            gaps.append(Gap("fuzz", skind, sid, "producer_unrunnable",
                            "attached targets are not fuzz binaries: " + ", ".join(fuzz)))
        cases = surface.get("cases", [])
        if not cases:
            gaps.append(Gap("adversarial", skind, sid, "no_producer", "no adversarial case is attached"))
        elif not any(facts.cases.get(c) for c in cases):
            gaps.append(Gap("adversarial", skind, sid, "producer_unrunnable",
                            "attached cases have no test in source: " + ", ".join(cases[:5])))
    for op_id, op in sorted(facts.operations.items()):
        if op["item_problem"]:
            gaps.append(Gap("operation", "operation", op_id, "item_missing", op["item_problem"]))
        good = [p for p in op["producers"] if not p["missing"]]
        if not op["producers"]:
            gaps.append(Gap("operation", "operation", op_id, "no_producer",
                            "no proof check or test justifies it"))
        elif not good:
            gaps.append(Gap("operation", "operation", op_id, "producer_unresolved",
                            "; ".join(f"{p['source']}: {', '.join(p['missing'])}" for p in op["producers"])))
    return gaps, reasoned


def summary(gaps: list[Gap]) -> dict:
    by_record: dict[str, Counter] = defaultdict(Counter)
    by_category: Counter = Counter()
    for gap in gaps:
        by_record[gap.record][gap.subject_kind] += 1
        by_category[(gap.record, gap.category)] += 1
    return {
        "total": len(gaps),
        "by_record": {record: dict(sorted(by_record[record].items())) for record in RECORD_KINDS
                      if record in by_record},
        "by_category": {f"{r}:{c}": n for (r, c), n in by_category.most_common()},
    }


def report_data(facts: Facts) -> dict:
    gaps, reasoned = closure(facts)
    unrunnable_producers = [
        {"unit": f"{k}:{i}", **p.row()} for (k, i), ps in sorted(facts.verification.items())
        for p in ps if p.unrunnable
    ]
    return {
        "about": "Producer closure (scripts/producer_closure.py): records no producer could earn",
        "subjects": {
            "units": dict(sorted(Counter(k for k, _ in facts.units).items())),
            "surfaces": dict(sorted(Counter(s["kind"] for s in facts.surfaces).items())),
            "operations": len(facts.operations),
        },
        "summary": summary(gaps),
        "gaps": [g.row() for g in gaps],
        "reasoned": {"no_measurement_owed": len(reasoned["no_measurement_owed"]),
                     "no_unit_formats": reasoned["no_unit_formats"]},
        "unrunnable_producers": unrunnable_producers,
        "matrix_trace_corroboration": {
            "units": len(facts.corroboration),
            "without_harness_producer": sum(1 for key in facts.corroboration
                                            if not facts.verification.get(key)),
        },
    }


def _print_summary(data: dict, limit: int) -> None:
    s = data["summary"]
    print(f"producer closure: {s['total']} gap(s) over {data['subjects']}")
    for record, kinds in s["by_record"].items():
        print(f"  {record}: " + ", ".join(f"{k} {n}" for k, n in kinds.items()))
    for category, n in s["by_category"].items():
        print(f"  {category}: {n}")
    if limit:
        for gap in data["gaps"][:limit]:
            print(f"{gap['record']} {gap['subject_kind']}:{gap['subject']}: {gap['category']}: {gap['detail']}")
        if len(data["gaps"]) > limit:
            print(f"... {len(data['gaps']) - limit} more (report --json for all)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="exit 1 while any record has no producer")
    check.add_argument("--limit", type=int, default=50, help="gaps to print (0: summary only)")
    report = sub.add_parser("report", help="every gap")
    report.add_argument("--json", action="store_true")
    report.add_argument("--out", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)
    data = report_data(gather(ROOT))
    if args.command == "check":
        _print_summary(data, args.limit)
        return 1 if data["gaps"] else 0
    text = json.dumps(data, indent=1, sort_keys=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.json and not args.out:
        print(text)
    elif not args.json:
        _print_summary(data, len(data["gaps"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
