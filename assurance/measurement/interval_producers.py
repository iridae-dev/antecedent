#!/usr/bin/env python3
"""The lowered unit that produces each interval route a capability record declares.

Measurement owes only what the compiler lowers. A capability record that is a lowered unit
(`derived_units.lowered()`) owes its own interval routes. A record that is not a lowered unit can
still list a route that hands out an interval, for example a Python method or a reading of a
compiled program. Such a route is resolved to the lowered unit that publishes the interval, using
only what the compiler and the classification gates already derive:

* the Rust entry points of the compiled-path classification (`assurance/support/compiled_path.toml`,
  owner and forwarder rows) and the facade functions that hand a value to
  `publication.finish(..)` (`publications.publishers`), each with the routes or capability units
  it runs under (`surfaces.route_units`). A publishing method whose file names several routes
  is narrowed to the routes the classified rows of its own type name;
* a Python function's native binding (`gate_compiled_path.python_functions`, plus the methods
  a class calls on the native handle it holds) and the facade calls the binding's Rust body
  makes, its method calls narrowed to the types its free calls return.

A route that resolves adds no obligation of its own: the producer's own capability record owes
the measurement. A route that does not resolve is reported by `measurement_status --check`
(`unresolved_interval_routes`); it is neither owed nor dropped silently.

    python3 assurance/measurement/interval_producers.py           # the resolution of every route
    python3 assurance/measurement/interval_producers.py --json
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import argparse
import ast
import json
import re
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import read_text
from _repo import parse_toml

CAPABILITY_RECORDS = "assurance/support/capability_records.toml"
COMPILED_PATH = "assurance/support/compiled_path.toml"
PYTHON_PACKAGE = "antecedent"
_CALL = re.compile(
    r"(\.\s*)?(?:\b([A-Z]\w*)\s*::\s*)?\b([a-z_]\w*)\s*(?:::\s*<[^>]*>\s*)?\("
)
_SIGNATURE = re.compile(
    r"\bfn\s+(\w+)\s*(?:<[^{;]*?>)?\s*\([^{;]*?\)\s*->\s*([^{;]*?)\s*(?:where[^{;]*)?\{",
    re.S,
)
_IMPL = re.compile(r"^\s*impl\b([^{;]*)\{", re.M)
_SELF_HANDLE_CALL = re.compile(r"\bself\.\w+\.(\w+)\s*\(")


@dataclass(frozen=True)
class Entry:
    """A Rust function the compiler's classification ties to routes or capability units."""

    crate: str
    module: str
    owner: str | None
    name: str
    targets: frozenset[str]


@dataclass
class Code:
    """What resolution reads, derived from the checkout (`load_code`) or built by a test."""

    entries: list[Entry]
    route_units: dict[str, set[tuple[str, str]]]
    capabilities: set[str]
    crates: set[str]
    python: dict[str, set[str]] = field(
        default_factory=dict
    )  # python key -> native names
    bindings: dict[str, str] = field(
        default_factory=dict
    )  # native name -> binding body
    returns: dict[str, set[str]] = field(
        default_factory=dict
    )  # Rust fn name -> types returned


@dataclass(frozen=True)
class Resolution:
    record: str
    route: str
    lowered: bool  # the record is itself a lowered unit
    targets: tuple[str, ...]  # routes or capability units the route resolved to
    units: tuple[tuple[str, str], ...]  # the lowered units behind them
    via: str

    @property
    def resolved(self) -> bool:
        return self.lowered or bool(self.units)


def interval_routes(records: list[dict]) -> list[tuple[dict, dict]]:
    """Every (record, route) pair that declares a supported interval."""
    out = []
    for rec in records:
        claim = rec.get("inference_claim")
        for route in rec.get("routes") or []:
            if route.get("reason_code") or (route.get("claim") or claim) != "interval":
                continue
            out.append((rec, route))
    return out


def _owner(subject: str) -> str:
    subject = re.split(r"\s+where\b", subject)[0].split(" for ")[-1].strip()
    subject = re.sub(r"<.*$", "", subject, flags=re.S).strip()
    return subject.rsplit("::", 1)[-1]


def _path_entry(path: str, targets: frozenset[str]) -> Entry:
    segments = path.split("::")
    owner = segments[-2] if len(segments) > 2 and segments[-2][:1].isupper() else None
    module = "::".join(segments[:-2] if owner else segments[:-1])
    return Entry(segments[0], module, owner, segments[-1], targets)


def owner_targets(entries: list[Entry]) -> dict[tuple[str, str], set[str]]:
    """(crate, type) -> the targets the classified rows of that type's methods name."""
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    for entry in entries:
        if entry.owner and len(entry.targets) == 1:
            out[entry.crate, entry.owner] |= entry.targets
    return out


def narrow(entry: Entry, owners: dict[tuple[str, str], set[str]]) -> Entry:
    """A method whose file names several routes runs under the ones its own type's
    classified rows name, when that leaves any."""
    if entry.owner and len(entry.targets) > 1:
        kept = entry.targets & owners.get((entry.crate, entry.owner), set())
        if kept:
            return Entry(
                entry.crate, entry.module, entry.owner, entry.name, frozenset(kept)
            )
    return entry


def units_of(targets: set[str] | frozenset[str], code: Code) -> set[tuple[str, str]]:
    units: set[tuple[str, str]] = set()
    for target in targets:
        units |= code.route_units.get(target, set())
        if target in code.capabilities:
            units.add(("capability", target))
    return units


def rust_matches(name: str, code: Code) -> list[Entry]:
    """The classified Rust entries a dotted route name spells (`crate.module.Type.fn`)."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] not in code.crates or not parts[-1][:1].islower():
        return []
    owner = parts[-2] if len(parts) > 2 and parts[-2][:1].isupper() else None
    module = "::".join(parts[:-2] if owner else parts[:-1])
    found = [
        e
        for e in code.entries
        if e.crate == parts[0] and e.name == parts[-1] and e.owner == owner
    ]
    if owner is None:
        found = [e for e in found if e.module == module] or found
    return found


def python_natives(name: str, code: Code) -> set[str] | None:
    """The native names a public Python function or method of the package reaches, or None
    when the route names no such function."""
    parts = name.split(".")
    if len(parts) < 2 or parts[0] != PYTHON_PACKAGE:
        return None
    for split in range(len(parts) - 1, 0, -1):
        module, qualname = parts[1:split], ".".join(parts[split:])
        stem = "/".join(module)
        for rel in (
            f"python/{PYTHON_PACKAGE}/{stem}.py",
            f"python/{PYTHON_PACKAGE}/{stem}/__init__.py",
        ):
            key = f"{rel}::{qualname}"
            if key in code.python:
                return code.python[key]
    return None


def binding_targets(body: str, code: Code) -> set[str]:
    """The targets of the classified facade calls a binding body makes. A free call resolves
    when one entry of its name exists (or one in each module agrees); a method call resolves
    when its candidates have one owner, after keeping the owners the body's free calls return."""
    free: set[str] = set()
    methods: set[tuple[str | None, str]] = set()
    for dot, owner, name in _CALL.findall(body):
        if owner:
            methods.add((owner, name))
        elif dot:
            methods.add((None, name))
        else:
            free.add(name)
    returned = (
        set().union(*(code.returns.get(name, set()) for name in free))
        if free
        else set()
    )
    owners = owner_targets(code.entries)
    entries = [narrow(e, owners) for e in code.entries]
    targets: set[str] = set()
    for name in free:
        candidates = [e for e in entries if e.owner is None and e.name == name]
        if candidates and len({e.targets for e in candidates}) == 1:
            targets |= candidates[0].targets
    for owner, name in methods:
        candidates = [
            e
            for e in entries
            if e.owner is not None
            and e.name == name
            and (owner is None or e.owner == owner)
        ]
        kept = [e for e in candidates if e.owner in returned] or candidates
        if kept and len({e.owner for e in kept}) == 1:
            targets |= set().union(*(e.targets for e in kept))
    return targets


def resolve(record: str, route: str, lowered: set[str], code: Code) -> Resolution:
    if record in lowered:
        return Resolution(record, route, True, (), (), "the record is a lowered unit")
    owners = owner_targets(code.entries)
    rust = [narrow(e, owners) for e in rust_matches(route, code)]
    if rust:
        targets = set().union(*(e.targets for e in rust))
        units = units_of(targets, code)
        via = "classified Rust entry " + ", ".join(
            sorted(
                {
                    f"{e.crate}::{e.owner + '::' if e.owner else ''}{e.name}"
                    for e in rust
                }
            )
        )
        return Resolution(
            record, route, False, tuple(sorted(targets)), tuple(sorted(units)), via
        )
    natives = python_natives(route, code)
    if natives is not None:
        targets = set()
        for native in sorted(natives):
            if native in code.bindings:
                targets |= binding_targets(code.bindings[native], code)
        units = units_of(targets, code)
        via = (
            ("Python binding " + ", ".join(sorted(natives)))
            if natives
            else "Python function with no native call"
        )
        return Resolution(
            record, route, False, tuple(sorted(targets)), tuple(sorted(units)), via
        )
    return Resolution(
        record,
        route,
        False,
        (),
        (),
        "names no classified Rust entry or Python function",
    )


def resolve_all(
    capability: list[dict], lowered: set[str], code: Code
) -> list[Resolution]:
    return [
        resolve(str(rec["id"]), str(route.get("name", "")), lowered, code)
        for rec, route in interval_routes(capability)
    ]


def unresolved_interval_routes(
    capability: list[dict], lowered: set[str], code: Code
) -> list[str]:
    """`<record>/<route>` of every interval route that neither belongs to a lowered unit nor
    resolves to the lowered unit that produces it."""
    return [
        f"{row.record}/{row.route}"
        for row in resolve_all(capability, lowered, code)
        if not row.resolved
    ]


# ---------------------------------------------------------------- reading the checkout


def _enclosing_impl(text: str, impls: list[tuple[int, str]], at: int) -> str | None:
    """The type of the impl block enclosing offset `at` (the nearest header before it whose
    block has not closed), or None for a free function."""
    before = [(start, owner) for start, owner in impls if start < at]
    if not before:
        return None
    start, owner = before[-1]
    depth = 0
    for index in range(text.find("{", start), len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return owner if index > at else None
    return owner


def _publisher_entries(root: Path) -> list[Entry]:
    from publications import publishers
    from surfaces import module_of
    from test_evidence import rust_items

    by_file: dict[tuple[Path, str], set[str]] = defaultdict(set)
    for publisher in publishers(root):
        by_file[publisher.path, publisher.name] |= publisher.routes
    out = []
    for (path, name), routes in by_file.items():
        text = rust_items(path)[
            0
        ].skeleton  # strings and comments blanked, offsets kept
        module = module_of(root, path)
        impls = [(m.start(), _owner(m.group(1))) for m in _IMPL.finditer(text)]
        owners = set()
        for match in re.finditer(rf"\bfn\s+{re.escape(name)}\b", text):
            owners.add(_enclosing_impl(text, impls, match.start()))
        for owner in owners or {None}:
            out.append(
                Entry(module.split("::", 1)[0], module, owner, name, frozenset(routes))
            )
    return out


def _manifest_entries(
    root: Path, route_units: dict, capabilities: set[str]
) -> list[Entry]:
    from surfaces import _resolve_unit

    manifest = parse_toml(read_text(root / COMPILED_PATH))
    rows = {row["path"]: row for row in manifest.get("row", [])}
    out = []
    for row in manifest.get("row", []):
        if row.get("disposition") not in ("owner", "forwarder"):
            continue
        targets = frozenset(
            _resolve_unit(row.get("unit", ""), rows, route_units, capabilities)
        )
        if targets:
            out.append(_path_entry(row["path"], targets))
    return out


def _python_natives(root: Path, exposed: dict[str, str]) -> dict[str, set[str]]:
    """Python key -> natives: the gate's native reach, plus the methods a class calls on a
    native handle it holds (`self._handle.m(..)` where the class builds `_native.C`)."""
    import gate_compiled_path as gate

    out = {fn.key: set(fn.natives) for fn in gate.python_functions(root)}
    package = root / "python" / PYTHON_PACKAGE
    methods_of: dict[str, set[str]] = defaultdict(set)
    for name in exposed:
        if "." in name:
            cls, method = name.split(".", 1)
            methods_of[cls].add(method)
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        aliases, modules = gate._native_aliases(tree)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            held = set()
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Attribute)
                    and isinstance(child.value, ast.Name)
                    and child.value.id in modules
                    and child.attr in methods_of
                ):
                    held.add(child.attr)
                elif (
                    isinstance(child, ast.Name) and aliases.get(child.id) in methods_of
                ):
                    held.add(aliases[child.id])
            if not held:
                continue
            for member in node.body:
                if not isinstance(
                    member, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) or member.name.startswith("_"):
                    continue
                called = set(_SELF_HANDLE_CALL.findall(ast.unparse(member)))
                natives = {
                    f"{cls}.{m}" for cls in held for m in called if m in methods_of[cls]
                }
                if natives:
                    out.setdefault(f"{rel}::{node.name}.{member.name}", set()).update(
                        natives
                    )
    return out


def _returns(root: Path) -> dict[str, set[str]]:
    from surfaces import _types, production_files, production_text

    out: dict[str, set[str]] = defaultdict(set)
    for path in production_files(root):
        for name, returned in _SIGNATURE.findall(production_text(path)):
            out[name] |= _types(returned)
    return dict(out)


def load_code(root: Path = ROOT) -> Code:
    import gate_compiled_path as gate
    from surfaces import route_units

    routes, capabilities = route_units(root)
    entries = _manifest_entries(root, routes, capabilities) + _publisher_entries(root)
    bodies, exposed, _ = gate._rust_functions(root)
    bindings = {
        python: bodies[rust] for python, rust in exposed.items() if rust in bodies
    }
    crates = {
        path.name.replace("-", "_")
        for path in (root / "crates").iterdir()
        if path.is_dir()
    }
    return Code(
        entries,
        routes,
        capabilities,
        crates,
        _python_natives(root, exposed),
        bindings,
        _returns(root),
    )


def load_capability(root: Path = ROOT) -> list[dict]:
    return parse_toml(read_text(root / CAPABILITY_RECORDS)).get("record", [])


def checkout_resolutions(root: Path = ROOT) -> list[Resolution]:
    import derived_units

    return resolve_all(
        load_capability(root), derived_units.lowered(root), load_code(root)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rows = [row for row in checkout_resolutions() if not row.lowered]
    if args.json:
        json.dump(
            [{**row.__dict__, "resolved": row.resolved} for row in rows],
            sys.stdout,
            indent=2,
        )
        print()
    else:
        for row in rows:
            state = "resolved" if row.resolved else "UNRESOLVED"
            print(f"{state}: {row.record} / {row.route}")
            print(f"    via {row.via}")
            if row.targets:
                print(
                    f"    targets {', '.join(row.targets)}; {len(row.units)} lowered unit(s)"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
