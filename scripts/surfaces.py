#!/usr/bin/env python3
"""Surface elements, their fuzz and adversarial records, and their release standing (ADR 0033).

    python3 scripts/surfaces.py generate [--write]   # derive the surfaces; compare or write
    python3 scripts/surfaces.py check                # generated files current, records closed
    python3 scripts/surfaces.py report [--owed]      # surfaces by kind, units, evidence, standing
    python3 scripts/surfaces.py earn [--evidence fuzz|adversarial] [--seconds N] SURFACE ...
    python3 scripts/surfaces.py earn --all [--evidence fuzz|adversarial] [--jobs N] [--worktrees K]
    python3 scripts/surfaces.py migrate              # records kept per surface -> per unit of work

A surface element is one way into a unit. Each is computed from code, never listed by hand:

* `entry:<path>`: a facade or Python entry point that lowers to a unit. The entry points are the
  owner and forwarder rows of the compiled-path classification (assurance/support/
  compiled_path.toml); the units behind each are those of the route or capability unit the row
  names, read from the compiler's generated unit tables (assurance/support/generated/).
* `format:<kind>`: an artifact format, by the manifest kind production code seals it under. The
  units behind it are those of the routes whose published result types it carries
  (scripts/publications.py reads which route publishes which type from the
  `publication.finish(..)` sites) and of the entry points whose returned result type it
  carries. A format no route publishes into carries no unit's result; the generated listing
  says so (`no_unit`) and names the files that read it.
* `boundary:<module>`: an operation boundary an adversarial case probes: a production module a
  campaign mutation plants a defect in and whose code refuses inputs at run time (a module
  that only encodes or orders an identity is an identity site; its mutations reach the
  surfaces of the cases that catch them, or else the boundaries whose code uses the module). Every unit is compiled
  by the facade crate, whose dependency closure holds every such module, so every unit is
  reachable through a boundary.

The relation between surfaces and units is computed on every run and never stored in records.
assurance/support/generated/surfaces.toml lists the surfaces with what they lower to and the
fuzz targets, adversarial cases and mutations that reach them. A fuzz target or case is
attached to every surface whose input path its source exercises: an entry point it calls or
whose input type it builds or decodes, and a format or boundary whose module it calls or whose
module a production file it enters calls (one hop). A Python entry point carries the evidence of
the Rust entry its native binding forwards to. A mutation reaches the boundary of its file and
every surface a case that must catch it reaches.

Records (assurance/surfaces/records.toml) are kept per unit of work: a fuzz target, an
adversarial case or a mutation. A record binds what its unit runs and reaches (`Fingerprints`):
a fuzz harness and the crates it names with their closure; a case's test sources and what its
runner builds; a mutation's file and the fingerprints of the cases that must catch it. A
surface's fuzz standing is derived from the records of its targets, its adversarial standing
from those of its cases and mutations, on every check; nothing is stored per surface. A changed
crate flags the units that reach it, and so every surface behind them. A flagged record is
cleared by a new run or a reviewed `[[carry]]`. `[[reason]]` states why a surface has no fuzz
target or no adversarial case. `migrate` rewrites a records file kept per surface element.

Closure: every surface element some unit is reachable through has every unit of work behind it
current, or a stated reason; every other one is owed. `check` fails while any is owed or a
generated file is stale; it executes nothing and earns nothing.

Standing is generated into the build (crates/antecedent-io-core/data/surface_standing.rs): a
release build refuses to decode a format whose records are not current and refuses a unit
that an entry point with records not current reaches; a development build runs both and
records what a release build would refuse. The run-time check reads constants only.

`earn` runs on a development machine only (never under CI), on a clean committed tree, for the
units of work behind the named surfaces or (`--all`) every surface in the closure, each once:
fuzz builds every target once (scripts/fuzz.sh build), replays every target's corpus, and fuzzes
for `--seconds` only the targets without a current record, `--jobs` at a time; adversarial runs
the cases and mutations without a current record in `--worktrees` disposable worktrees with
persistent incremental builds (scripts/adversarial.py `run_campaign`). Each unit that passed is
recorded with its fingerprint; the records file is written once, after the tree is checked
clean and unmoved again.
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
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from _repo import REPO_ROOT, load_toml

COMPILED_PATH = Path("assurance/support/compiled_path.toml")
GENERATED_DIR = Path("assurance/support/generated")
GENERATED = GENERATED_DIR / "surfaces.toml"
RECORDS = Path("assurance/surfaces/records.toml")
RECORDS_HEADER = """# Fuzz and adversarial records, one per unit of work (ADR 0033): a fuzz target, an adversarial
# case or a mutation. A surface element's fuzz and adversarial standing is derived from the
# records of the units of work behind it on every check and never stored here; so are the surface
# elements (assurance/support/generated/surfaces.toml, by scripts/surfaces.py).
#
# [[record]]  kind ("fuzz", "case" or "mutation"), id (the target, case or mutation), fingerprint
#             (its definition and sources and the code it reaches; a mutation's also binds the
#             fingerprints of the cases that must catch it), outcome (digest of what ran and its
#             result), ran, commit, recorded_at.
#             Written only by `python3 scripts/surfaces.py earn` on a development machine.
# [[carry]]   kind, id, from_fingerprint, to_fingerprint, reason, author: a reviewed judgment that
#             a flagged record still holds for the changed code.
# [[reason]]  surface, evidence, reason, author: why a surface element has no fuzz target or no
#             adversarial case.
#
# A surface element some unit is reachable through owes both kinds until every unit of work
# behind it is current, or it has a reason. `python3 scripts/surfaces.py check` reports what is
# owed; it never earns.
"""
STANDING_RS = Path("crates/antecedent-io-core/data/surface_standing.rs")
CAMPAIGN = Path("assurance/adversarial/adversarial_campaign.toml")
FUZZ_DIR = Path("assurance/fuzz")
FACADE = "antecedent"
EVIDENCE = ("fuzz", "adversarial")
KINDS = ("entry", "format", "boundary")
# The crate that compiles and runs every unit: the lowering registry and the programs live here.
UNIT_CRATE = FACADE
# Built-in manifest kinds of `antecedent_io_core::wire::ArtifactKind`, by their wire spelling.
BUILTIN_KINDS = {
    "SchemaGraph": "schema_graph",
    "AnalysisTrace": "analysis_trace",
    "CausalPosterior": "causal_posterior",
    "ModelBundle": "model_bundle",
}
# How many entry points a release refusal names before it counts the rest.
NAMED_IN_REFUSAL = 5
REGENERATE = "python3 scripts/surfaces.py generate --write"


@dataclass
class Surface:
    id: str
    kind: str
    crate: str
    files: list[str] = field(default_factory=list)
    lowers_to: list[str] = field(default_factory=list)
    units: frozenset = frozenset()
    fuzz: list[str] = field(default_factory=list)
    cases: list[str] = field(default_factory=list)
    mutations: list[str] = field(default_factory=list)
    names: frozenset = frozenset()  # identifiers a fuzz target or case calls the surface by
    reason: str = ""  # why no unit is reachable through it, when none is
    inputs: frozenset = frozenset()  # types an entry point takes: its input path

    @property
    def in_closure(self) -> bool:
        return bool(self.units)


# -- the compiler's unit tables ----------------------------------------------------------------


@cache
def route_units(root: Path) -> tuple[dict[str, set[tuple[str, str]]], set[str]]:
    """Route (PlanRoute name) -> the units it compiles, and the capability unit ids."""
    generated = root / GENERATED_DIR
    recipes = load_toml(generated / "matrix_recipes.toml").get("recipes", {})
    capabilities = load_toml(generated / "capability_units.toml")
    graphless = load_toml(generated / "graphless_units.toml").get("unit", [])
    constructions = load_toml(generated / "construction_units.toml").get("units", [])
    routes: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for coordinate, recipe in recipes.items():
        routes[recipe["route"]].add(("matrix", coordinate))
    for unit in constructions:
        cell = unit.split("#", 1)[0]
        if cell in recipes:
            routes[recipes[cell]["route"]].add(("construction", unit))
    for unit in graphless:
        key = ":".join(unit[k] for k in ("family", "design", "method", "inference_claim"))
        routes[unit["route"]].add(("graphless", key))
    for route, unit in capabilities.get("routes", {}).items():
        routes[route].add(("capability", unit))
    return routes, set(capabilities.get("units", []))


# -- source scanning ---------------------------------------------------------------------------

_TEST_MODULE = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*mod\s+\w+\s*\{")
_SIGNATURE = re.compile(
    r"\bfn\s+\w+\s*(?:<[^{;]*?>)?\s*\(([^{;]*?)\)\s*(?:->\s*([^{;]*?))?\s*(?:where[^{;]*)?[{;]", re.S)
_IMPL = re.compile(r"^\s*impl\b([^{;]*)\{", re.M)
_FROM_IMPL = re.compile(r"impl\b[^{;]*?\b(?:Try)?From<([^{;]*?)>\s+for\s+([^{;\s]+)")
_TYPE_DEF = re.compile(r"\bpub(?:\([^)]*\))?\s+(?:struct|enum|type|trait)\s+(\w+)")
_PUB_FN = re.compile(r"\bpub(?:\([^)]*\))?\s+(?:const\s+)?(?:async\s+)?fn\s+(\w+)")
_TYPE_WORD = re.compile(r"\b[A-Z]\w*")
_KIND_CONST = re.compile(r"\bconst\s+(\w*KIND\w*)\s*:\s*&(?:'static\s+)?str\s*=\s*\"([a-z][a-z0-9_]*)\"\s*;")
_KIND_LITERAL = re.compile(r"ArtifactKind::Other\(\s*\"([a-z][a-z0-9_]*)\"")
_KINDS_TABLE = re.compile(r"\bconst\s+(\w+)\s*:\s*&str\s*=\s*\"([a-z][a-z0-9_]*)\"\s*;")
_SEALS = re.compile(r"artifact_kind|ArtifactKind|ArtifactContainer|artifact_codec")
# Types every signature names; they carry no result.
_GENERIC_TYPES = frozenset({
    "Result", "Option", "Vec", "Box", "Arc", "Rc", "String", "Self", "Iterator", "IntoIterator",
    "BTreeMap", "HashMap", "BTreeSet", "HashSet", "Cow", "Into", "From", "TryFrom", "AsRef",
    "ExecutionContext", "EncodedArtifact", "NotSupported", "Sized", "Send", "Sync", "Clone",
    "Debug", "Path", "PathBuf", "Fn", "FnOnce", "FnMut", "Ok", "Err", "Some", "None",
    "PhantomData", "Default", "Read", "Write", "Seek", "Formatter", "Display", "Ordering",
})


def _types(text: str) -> set[str]:
    return {w for w in _TYPE_WORD.findall(text) if w not in _GENERIC_TYPES and not w.endswith("Error")}


_STATEMENT = re.compile(r"^(?:\w+::)*statement! \{\n.*?^\}\n", re.M | re.S)


def production_text(path: Path) -> str:
    """A source file without its inline test module and its operation statements, which
    name an operation without running it (ADR 0034)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    match = _TEST_MODULE.search(text)
    text = text if match is None else text[: match.start()]
    return _STATEMENT.sub("", text)


@cache
def production_files(root: Path) -> tuple[Path, ...]:
    return tuple(
        path for path in sorted((root / "crates").glob("*/src/**/*.rs"))
        if not path.name.endswith("tests.rs") and "tests" not in path.relative_to(root).parts[3:-1]
    )


def crate_of(root: Path, path: Path) -> str:
    return path.relative_to(root).parts[1]


def module_of(root: Path, path: Path) -> str:
    parts = path.relative_to(root).parts
    crate = parts[1].replace("-", "_")
    segments = [p.removesuffix(".rs") for p in parts[3:]]
    if segments and segments[-1] in ("mod", "lib"):
        segments = segments[:-1]
    return "::".join([crate, *segments])


def distinctive(index: "SourceIndex", path: Path) -> set[str]:
    """The public functions of `path` no other production file defines, of ten characters or
    more: a source naming one calls this module."""
    return {name for name in index.functions[path] if len(name) >= 10 and index.definers[name] == 1}


@dataclass
class SourceIndex:
    texts: dict[Path, str]
    defined: dict[Path, set[str]]          # types a file defines
    functions: dict[Path, set[str]]        # public functions a file defines
    conversions: dict[str, set[str]]       # type -> types a signature or From impl joins it to
    definers: dict[str, int]               # public function name -> how many files define it


@cache
def source_index(root: Path) -> SourceIndex:
    texts: dict[Path, str] = {}
    defined: dict[Path, set[str]] = {}
    functions: dict[Path, set[str]] = {}
    conversions: dict[str, set[str]] = defaultdict(set)
    for path in production_files(root):
        text = production_text(path)
        texts[path] = text
        defined[path] = set(_TYPE_DEF.findall(text))
        functions[path] = set(_PUB_FN.findall(text))
        impls = [(match.start(), match.group(1)) for match in _IMPL.finditer(text)]
        for match in _SIGNATURE.finditer(text):
            params = match.group(1) or ""
            joined = _types(params + " " + (match.group(2) or ""))
            if re.search(r"\bself\b", params):
                owners = [header for start, header in impls if start < match.start()]
                if owners:
                    joined |= _types(owners[-1].split(" for ")[-1])
            for name in joined:
                conversions[name] |= joined
        for match in _FROM_IMPL.finditer(text):
            joined = _types(match.group(1)) | _types(match.group(2))
            for name in joined:
                conversions[name] |= joined
    definers: dict[str, int] = defaultdict(int)
    for names in functions.values():
        for name in names:
            definers[name] += 1
    return SourceIndex(texts, defined, functions, conversions, definers)


# -- entry points ------------------------------------------------------------------------------


def _resolve_unit(name: str, rows: dict[str, dict], routes: dict, capabilities: set[str]) -> list[str]:
    """The routes or capability units an entry's `unit` reaches, following forwarder rows."""
    seen: set[str] = set()
    while name in rows and name not in seen:
        seen.add(name)
        name = rows[name].get("unit", "")
    return [name] if name in routes or name in capabilities else []


def entries(root: Path) -> list[Surface]:
    from evidence_fingerprint import load_metadata, native_crates, workspace_graph

    manifest = load_toml(root / COMPILED_PATH)
    routes, capabilities = route_units(root)
    rows = {row["path"]: row for row in manifest.get("row", [])}
    found: list[Surface] = []
    python_crate = None
    for section in ("row", "python"):
        for row in manifest.get(section, []):
            if row.get("disposition") not in ("owner", "forwarder"):
                continue
            targets = _resolve_unit(row.get("unit", ""), rows, routes, capabilities)
            units: set[tuple[str, str]] = set()
            for target in targets:
                units |= routes.get(target, set())
                if target in capabilities:
                    units.add(("capability", target))
            path = row["path"]
            if section == "python":
                if python_crate is None:
                    graph = workspace_graph(load_metadata(root), root)
                    roots = [n for n, g in graph.items() if g["dir"] == "python"]
                    python_crate = roots[0] if roots else native_crates(graph)[0]
                module, _, qualified = path.partition("::")
                crate, files = python_crate, [module]
                names = {qualified.split(".")[-1], qualified.split(".")[0]}
            else:
                crate = path.split("::", 1)[0].replace("_", "-")
                files = []
                segments = path.split("::")
                names = {segments[-1]} | ({segments[-2]} if len(segments) > 2 else set())
            found.append(Surface(
                id=f"entry:{path}", kind="entry", crate=crate, files=files,
                lowers_to=sorted(targets), units=frozenset(units), names=frozenset(names),
            ))
    merged: dict[str, Surface] = {}
    for surface in found + audited_entries(root, manifest, routes, capabilities):
        surface.inputs = frozenset(entry_inputs(root, surface.id.removeprefix("entry:"), manifest))
        if surface.id in merged:
            # One path rowed twice (a specialization, or both tables) is one entry point.
            kept = merged[surface.id]
            kept.lowers_to = sorted(set(kept.lowers_to) | set(surface.lowers_to))
            kept.files = sorted(set(kept.files) | set(surface.files))
            kept.units = kept.units | surface.units
            kept.inputs = kept.inputs | surface.inputs
        else:
            merged[surface.id] = surface
    return list(merged.values())


@cache
def _input_index(root: Path) -> tuple[dict, frozenset]:
    """Rust function path -> the snapshot function, and the types no input path is made of."""
    import gate_compiled_path
    from publications import foundation_types

    functions: dict[str, object] = {}
    for fn in gate_compiled_path.Snapshots(root).fns:
        for key in (fn.key, fn.audit_key, fn.registry_key):
            functions.setdefault(key, fn)
    # Identifiers, digests and kernels carry no input of their own; the data containers do. A
    # name no production struct, enum or alias defines (a macro-made index) is not decoded.
    defined = set().union(*source_index(root).defined.values())
    return functions, (foundation_types(root) - gate_compiled_path.DATA_TYPES) | frozenset(
        name for fn in functions.values() for name in _types(fn.params) if name not in defined)


@cache
def _python_natives(root: Path) -> dict[str, set[str]]:
    """Python function key -> the Rust paths its native bindings reach."""
    import gate_compiled_path

    manifest = load_toml(root / COMPILED_PATH)
    reach = gate_compiled_path.python_reach(root, manifest.get("row", []))
    found: dict[str, set[str]] = {}
    for function in gate_compiled_path.python_functions(root):
        reached: set[str] = set()
        for native in function.natives:
            reached |= reach.get(native, set())
        found[function.key] = reached
    return found


def entry_inputs(root: Path, path: str, manifest: dict, seen: frozenset = frozenset()) -> set[str]:
    """The input path of an entry point: the types its parameters and receiver take, without the
    execution context and the foundation identifiers. A Python entry point takes what the Rust
    rows it forwards to take."""
    import gate_compiled_path

    functions, excluded = _input_index(root)
    if path.startswith("python/"):
        found: set[str] = set()
        for name in _python_natives(root).get(path, set()):
            if name not in seen:
                found |= entry_inputs(root, name, manifest, seen | {path})
        return found
    fn = functions.get(path)
    if fn is None or path in seen:
        return set()
    names = _types(fn.params) - {"ExecutionContext"}
    if fn.owner and re.search(r"\bself\b", fn.params):
        receiver = _types(re.sub(r"<.*$", "", fn.owner).rsplit("::", 1)[-1])
        names |= receiver
        # A receiver is made from its constructors' inputs, so those are on the input path too.
        for made in receiver:
            names |= _constructor_inputs(root).get(made, set()) - {made}
    return {name for name in names if name not in excluded}


@cache
def _constructor_inputs(root: Path) -> dict[str, set[str]]:
    """Type -> the types the public functions that return it take."""
    functions, _ = _input_index(root)
    made: dict[str, set[str]] = defaultdict(set)
    for fn in set(functions.values()):
        returned = _types(fn.ret)
        if fn.owner and re.search(r"\bSelf\b", fn.ret):
            returned |= _types(re.sub(r"<.*$", "", fn.owner).rsplit("::", 1)[-1])
        taken = _types(fn.params) - {"ExecutionContext"}
        if fn.owner and re.search(r"\bself\b", fn.params):
            taken |= _types(re.sub(r"<.*$", "", fn.owner).rsplit("::", 1)[-1])
        for name in returned:
            made[name] |= taken
    return made


STUDY_RESULT = "StudyResult"
STUDY = "study"
_FAMILY_REFERENCE = re.compile(r"\b(?:PlanRoute|ProgramCell)::(\w+)")
_UNIT_CONSTANT = re.compile(r"\bunits_generated::(\w+)")
_UNIT_CONSTANT_DEF = re.compile(r"const (\w+): UnitId =\s*UnitId::new\(\"([^\"]+)\"\)")


_ROUTE_NAME_CONST = re.compile(r"\bconst\s+\w+\s*:\s*&(?:'static\s+)?str\s*=\s*\"(\w+)\"\s*;")
_FN_NAME = re.compile(r"\bfn\s+(\w+)")
# How many hops through callers an audited item is followed to the code that names its route.
CALLER_HOPS = 4


def _named_targets(text: str, routes: dict, capabilities: set[str], constants: dict) -> set[str]:
    """The routes and capability units a source text names: a `PlanRoute`/`ProgramCell`
    variant, a generated unit constant, or a `&str` constant spelling a route name."""
    named = {name for name in _FAMILY_REFERENCE.findall(text) if name in routes}
    named |= {constants[name] for name in _UNIT_CONSTANT.findall(text) if constants.get(name) in capabilities}
    named |= {name for name in _ROUTE_NAME_CONST.findall(text) if name in routes}
    return named


_CALL = re.compile(r"(?<!\bfn )\b([a-z_]\w*)\s*(?:::\s*<[^>]*>\s*)?\(")


@cache
def _call_index(root: Path) -> tuple[dict[str, list[tuple[Path, int]]], dict[Path, frozenset],
                                     dict[Path, list[tuple[int, int, str]]]]:
    """Function name -> (file, index of the enclosing function) of every call in production
    code; each file's identifiers; each file's functions as (start, end, name), a function
    ending where the next one starts."""
    import bisect

    calls: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    words: dict[Path, frozenset] = {}
    spans: dict[Path, list[tuple[int, int, str]]] = {}
    for file in production_files(root):
        text = production_text(file)
        words[file] = frozenset(re.findall(r"\w+", text))
        fns = [(m.start(), m.group(1)) for m in _FN_NAME.finditer(text)]
        starts = [start for start, _ in fns]
        spans[file] = [(start, starts[i + 1] if i + 1 < len(starts) else len(text), name)
                       for i, (start, name) in enumerate(fns)]
        for m in _CALL.finditer(text):
            at = bisect.bisect_right(starts, m.start()) - 1
            if at >= 0:
                calls[m.group(1)].append((file, at))
    return dict(calls), words, spans


def _caller_targets(root: Path, path: str, source: Path, routes: dict, capabilities: set[str],
                    constants: dict) -> set[str]:
    """The routes of the code that runs an item whose own file names none. Each call site
    (in a file naming the item's owner or module) is read in its enclosing
    function: the routes and unit constants that function names, the whole study when it
    returns a StudyResult, or else the callers of that function, up to CALLER_HOPS deep."""
    calls, words, spans = _call_index(root)
    defined: dict[str, int] = defaultdict(int)
    for fns in spans.values():
        for _, _, fn_name in fns:
            defined[fn_name] += 1
    segments = path.split("::")
    anchors = {segments[-2]} if len(segments) > 2 else set()
    anchors.add(module_of(root, source).rsplit("::", 1)[-1])
    frontier = {(segments[-1], source, frozenset(anchors))}
    seen: set[tuple[str, Path]] = set()
    found: set[str] = set()
    for hop in range(CALLER_HOPS):
        following = set()
        for name, home, marks in frontier:
            if (name, home) in seen:
                continue
            seen.add((name, home))
            # A name defined once is a call of the item wherever it appears; a shared name only
            # where the item's owner or module is named. A function the item is reached
            # through is followed only when its name is defined once.
            if hop and defined[name] != 1:
                continue
            for file, at in calls.get(name, ()):
                if file == home and spans[file][at][2] == name:
                    continue  # recursion
                if not hop and defined[name] != 1 and not marks & words[file]:
                    continue
                begin, stop, enclosing = spans[file][at]
                body = production_text(file)[begin:stop]
                signature = body[:body.find("{")] if "{" in body else body
                named = _named_targets(body, routes, capabilities, constants)
                if STUDY_RESULT in signature:
                    found.add(STUDY)
                elif named:
                    found |= named
                elif defined[enclosing] != 1:
                    # a method whose name others share cannot be followed by name: the
                    # routes its file names are the ones it can run under
                    found |= _named_targets(production_text(file), routes, capabilities, constants)
                else:
                    following.add((enclosing, file, frozenset({module_of(root, file).rsplit("::", 1)[-1]})))
        frontier = following
        if not frontier:
            break
    return found


def audited_entries(root: Path, manifest: dict, routes: dict, capabilities: set[str]) -> list[Surface]:
    """The computing and forwarding rows of the Rust publication audit (`[[rust_result]]`).

    A row on the study path (it returns a StudyResult, or its type has a method that does)
    reaches every unit the study compiler lowers: the matrix cells, their constructions and the
    graphless rows. Any other row reaches the routes and unit constants its source names; when
    its source names none, the routes of the code that calls it (`_caller_targets`); a forwarded
    row also reaches the units of the audited rows its witness calls. A row whose function
    returns no result type (only a refusal or nothing) is not an entry point."""
    import gate_compiled_path

    snapshots = gate_compiled_path.Snapshots(root)
    study_types = {fn.owner.rsplit("::", 1)[-1] for fn in snapshots.fns
                   if fn.owner and STUDY_RESULT in _types(fn.ret)}
    returns = {fn.key: _types(fn.ret) for fn in snapshots.fns}
    study_units: set[tuple[str, str]] = set()
    for units in routes.values():
        study_units |= {unit for unit in units if unit[0] != "capability"}
    generated = (root / "crates/antecedent/src/support/units_generated.rs").read_text(encoding="utf-8")
    constants = dict(_UNIT_CONSTANT_DEF.findall(generated))
    found = []
    witnesses: dict[str, list[str]] = {}
    for row in manifest.get("rust_result", []):
        if row.get("disposition") not in ("computed", "forwarded"):
            continue
        path = row["path"]
        if path in returns and not returns[path]:
            continue  # returns no result type: a check or a refusal, not a way into a unit
        segments = path.split("::")
        owner = segments[-2] if len(segments) > 2 else ""
        if owner in study_types or STUDY_RESULT in returns.get(path, set()):
            targets, units = ["study"], set(study_units)
        else:
            text = production_text(root / row["source"])
            named = _named_targets(text, routes, capabilities, constants)
            if not named and row.get("disposition") != "forwarded":
                named = _caller_targets(root, path, root / row["source"], routes, capabilities, constants)
            targets = sorted(named)
            units = set(study_units) if STUDY in named else set()
            for target in targets:
                units |= routes.get(target, set())
                if target in capabilities:
                    units.add(("capability", target))
        if row.get("disposition") == "forwarded":
            witnesses[path] = re.findall(r"(\w+)\s*\(", row.get("witness", ""))
        found.append(Surface(
            id=f"entry:{path}", kind="entry", crate=segments[0].replace("_", "-"),
            files=[row["source"]], lowers_to=targets, units=frozenset(units),
            names=frozenset({segments[-1]} | ({owner} if owner else set())),
        ))
    # A forwarded row reaches what the audited row it forwards to reaches: the same function
    # name in its crate, preferring its own module.
    by_name: dict[str, list[Surface]] = defaultdict(list)
    for surface in found:
        by_name[surface.id.rsplit("::", 1)[-1]].append(surface)
    for surface in found:
        called = witnesses.get(surface.id.removeprefix("entry:"), [])
        if surface.units or not called:
            continue
        crate = surface.id.removeprefix("entry:").split("::", 1)[0]
        module = surface.id.removeprefix("entry:").rsplit("::", 1)[0]
        candidates: list[Surface] = []
        for callee in called:  # the first function of the witness that is an audited row
            candidates = [other for other in by_name.get(callee, []) if other is not surface
                          and other.id.removeprefix("entry:").split("::", 1)[0] == crate and other.units]
            if candidates:
                break
        near = [other for other in candidates if other.id.removeprefix("entry:").startswith(module + "::")]
        for other in near or candidates:
            surface.units = surface.units | other.units
            surface.lowers_to = sorted(set(surface.lowers_to) | set(other.lowers_to))
    # A forwarded row whose witness reaches no audited row reaches what its callers run.
    sources = {row["path"]: row["source"] for row in manifest.get("rust_result", [])}
    for surface in found:
        path = surface.id.removeprefix("entry:")
        if surface.units or path not in witnesses:
            continue
        named = _caller_targets(root, path, root / sources[path], routes, capabilities, constants)
        surface.lowers_to = sorted(named)
        surface.units = frozenset(study_units) if STUDY in named else frozenset()
        for target in named:
            surface.units = surface.units | routes.get(target, set())
            if target in capabilities:
                surface.units = surface.units | {("capability", target)}
    return found


# -- artifact formats --------------------------------------------------------------------------


def format_kinds(root: Path) -> dict[str, set[Path]]:
    """Manifest kind -> production files that seal or read it."""
    index = source_index(root)
    tables: dict[str, str] = {}
    for path in index.texts:
        if path.name == "artifact_kinds.rs":
            tables.update(dict(_KINDS_TABLE.findall(index.texts[path])))
    kinds: dict[str, set[Path]] = defaultdict(set)
    for path, text in index.texts.items():
        if path.name == "artifact_kinds.rs":
            continue
        if _SEALS.search(text):
            for _, value in _KIND_CONST.findall(text):
                kinds[value].add(path)
            for value in _KIND_LITERAL.findall(text):
                kinds[value].add(path)
            for variant, value in BUILTIN_KINDS.items():
                if re.search(rf"ArtifactKind::{variant}\b", text):
                    kinds[value].add(path)
        for name in set(re.findall(r"\bartifact_kinds::(\w+)", text)):
            if name in tables:
                kinds[tables[name]].add(path)
    for value in tables.values():
        kinds.setdefault(value, set())
    # A format declared in a module directory is that whole module.
    for value, paths in kinds.items():
        for path in list(paths):
            if path.name == "mod.rs":
                paths |= {other for other in index.texts if other.parent == path.parent}
    return kinds


def study_units(root: Path) -> frozenset:
    """Every unit the study compiler lowers: the matrix cells, their constructions and the
    graphless rows."""
    routes, _ = route_units(root)
    return frozenset(unit for units in routes.values() for unit in units if unit[0] != "capability")


def _route_targets(root: Path, names: set[str]) -> set[tuple[str, str]]:
    routes, capabilities = route_units(root)
    units: set[tuple[str, str]] = set()
    for name in names:
        if name == STUDY:
            units |= study_units(root)
        units |= routes.get(name, set())
        if name in capabilities:
            units.add(("capability", name))
    return units


def formats(root: Path, entry_surfaces: list[Surface]) -> list[Surface]:
    """Each manifest kind, with the routes that publish the result types it carries.

    A route publishes a result through `publication.finish(..)` (scripts/publications.py). A
    format carries a route's result when one of the route's publishing functions returns a type
    the format's module defines or converts to or from (one hop), or when the publishing
    function's file names something only the format's module defines: a type, a public
    function, or the module path. An entry point of the compiled-path classification whose
    returned type the format carries adds its units too: a kernel result a unit's owner row
    returns is published by that unit even where no publication site names the format. A format
    neither reaches carries no unit's result; the generated listing says so and which files
    seal or read it."""
    import gate_compiled_path
    from publications import publishers

    snapshots = gate_compiled_path.Snapshots(root)
    functions = {}
    for fn in snapshots.fns:
        functions.setdefault(fn.key, fn)
    # What an entry returns; an entry returning its own type (`Self`) also returns what that
    # type's consumer methods read out of it (classified `consumer`: they read a result a unit
    # sealed), so a format sealing the state such a method exports carries the entry's result.
    consumers = {row["path"] for row in load_toml(root / COMPILED_PATH).get("row", [])
                 if row.get("disposition") == "consumer"}
    exposed: dict[str, set[str]] = defaultdict(set)
    for fn in snapshots.fns:
        if fn.owner and fn.key in consumers:
            exposed[fn.owner] |= _types(fn.ret)
    returned: dict[str, set[str]] = {}
    for surface in entry_surfaces:
        fn = functions.get(surface.id.removeprefix("entry:"))
        if fn is None:
            continue
        returned[surface.id] = _types(fn.ret)
        if fn.owner and re.search(r"\bSelf\b", fn.ret):
            returned[surface.id] |= exposed[fn.owner]
    entry_units = {surface.id: surface.units for surface in entry_surfaces}

    index = source_index(root)
    definers: dict[str, int] = defaultdict(int)
    for names in index.defined.values():
        for name in names:
            definers[name] += 1
    by_file: dict[Path, list] = defaultdict(list)
    for publisher in publishers(root):
        by_file[publisher.path].append(publisher)
    words: dict[Path, set[str]] = {}

    def words_of(path: Path) -> set[str]:
        if path not in words:
            words[path] = set(_TYPE_WORD.findall(index.texts[path]))
        return words[path]
    found: list[Surface] = []
    for kind, paths in sorted(format_kinds(root).items()):
        defined: set[str] = set()
        names: set[str] = {kind}
        modules: set[str] = set()
        for path in paths:
            defined |= index.defined[path]
            names |= distinctive(index, path)
            module = module_of(root, path) + "::"
            names.add(module)
            modules.add(module.split("::")[-2] + "::")
        carried = set(defined)
        for name in defined:
            carried |= index.conversions.get(name, set())
        own = {name for name in defined if definers[name] == 1 and not name.endswith("Error")}
        functions = {name for name in names if not name.endswith("::") and name != kind}
        routes: set[str] = set()
        spelled = re.compile("|".join([rf"\b{re.escape(module)}" for module in sorted(modules)]
                                      + [rf"\b{re.escape(name)}\b" for name in sorted(functions)]))
        for path, publishing in by_file.items():
            names_format = (path in paths or not own.isdisjoint(words_of(path))
                            or spelled.search(index.texts[path]) is not None)
            for publisher in publishing:
                if names_format or publisher.types & carried:
                    routes |= publisher.routes
        units = set(_route_targets(root, routes))
        through = {entry_id for entry_id, types in returned.items()
                   if entry_units[entry_id] and not types.isdisjoint(carried)}
        for reached in {entry_units[entry_id] for entry_id in through}:
            units |= reached
        routes |= through
        reason = ""
        if not units:
            module_spelled = re.compile("|".join(rf"\b{re.escape(module)}" for module in sorted(modules)))
            readers = sorted(
                other.relative_to(root).as_posix() for other, text in index.texts.items()
                if other not in paths and (not own.isdisjoint(words_of(other))
                                           or module_spelled.search(text)))
            reason = ("no route's publishing function returns a type it carries and no publishing "
                      "file or entry point names its types, functions or module: it carries no "
                      "unit's result" + (f"; read by {', '.join(readers[:6])}"
                                         + (f" and {len(readers) - 6} more" if len(readers) > 6 else "")
                                         if readers else "; no other production file reads it"))
        crates = sorted({crate_of(root, path) for path in paths}) or ["antecedent-io-core"]
        found.append(Surface(
            id=f"format:{kind}", kind="format", crate=crates[0],
            files=sorted(path.relative_to(root).as_posix() for path in paths),
            lowers_to=sorted(routes), units=frozenset(units),
            names=frozenset(names), reason=reason,
        ))
    return found


# -- adversarial cases, mutations and fuzz targets ---------------------------------------------


def _body(text: str, name: str, pattern: str) -> str:
    match = re.search(pattern.format(name=re.escape(name)), text, re.S)
    if match is None:
        return ""
    start = text.find("{", match.end() - 1) if "fn" in pattern else match.start()
    if start < 0:
        return text[match.start():]
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start(): index + 1]
    return text[match.start():]


def case_text(root: Path, case: dict) -> str:
    """The source of a case's test: its function body, or its Lean module."""
    import adversarial

    files = adversarial._case_files(root, case["runner"], case["test"])
    if case["runner"] in adversarial.LEAN_MODULES:
        return "\n".join(path.read_text(encoding="utf-8") for path in files)
    pattern = r"def\s+{name}\b[^\n]*:" if case["runner"] == "python" else r"\bfn\s+{name}\b"
    parts = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if case["runner"] == "python":
            match = re.search(pattern.format(name=re.escape(case["test"])), text)
            if match:
                following = re.search(r"\n(?:def |class |@)", text[match.end():])
                parts.append(text[match.start(): match.end() + (following.start() if following else len(text))])
        else:
            parts.append(_rust_case_text(text, case["test"], pattern))
    return "\n".join(parts)


def _rust_case_text(text: str, test: str, pattern: str) -> str:
    """A Rust test's body with the bodies of the functions and macros of its file it calls,
    followed transitively: a helper that builds the inputs is part of the case."""
    defined = set(re.findall(r"\bfn\s+(\w+)", text))
    macros = set(re.findall(r"\bmacro_rules!\s*(\w+)", text))
    seen = {test}
    pending = [_body(text, test, pattern)]
    parts = []
    while pending:
        body = pending.pop()
        parts.append(body)
        for name in set(re.findall(r"\b(\w+)\s*(?:::\s*<[^>]*>\s*)?\(", body)) & defined - seen:
            seen.add(name)
            pending.append(_body(text, name, pattern))
        for name in set(re.findall(r"\b(\w+)!", body)) & macros - seen:
            seen.add(name)
            pending.append(_body(text, name, r"\bmacro_rules!\s*{name}\b"))
    return "\n".join(parts)


def _named(text: str, name: str) -> bool:
    if name.endswith("::"):
        return re.search(rf"\b{re.escape(name)}", text) is not None
    return re.search(rf"\b{re.escape(name)}\b", text) is not None


_PATTERNS: dict[tuple[str, frozenset], tuple[re.Pattern, ...]] = {}
# The literal text each pattern needs, per pattern key: a source without the literal cannot
# match, and a substring test is far cheaper than a regex scan of a whole production file.
_LITERALS: dict[tuple[str, frozenset], tuple[str, ...]] = {}


def _patterns(surface: Surface) -> tuple[re.Pattern, ...]:
    """The patterns a source must match to call a surface: for an entry point every name (all
    must match), for a format or boundary one alternation (any)."""
    key = (surface.id, surface.names)
    if key not in _PATTERNS:
        if surface.kind == "entry":
            names = sorted(surface.names)
            _PATTERNS[key] = tuple(re.compile(rf"\b{re.escape(name)}\b") for name in names)
            _LITERALS[key] = tuple(names)
        else:
            kind = surface.id.removeprefix("format:")
            spelled = []
            literals = []
            for name in sorted(surface.names):
                if name.endswith("::"):
                    spelled.append(rf"\b{re.escape(name)}")
                    literals.append(name)
                elif surface.kind == "format" and name == kind:
                    spelled.append(re.escape(f'"{name}"'))
                    literals.append(f'"{name}"')
                else:
                    spelled.append(rf"\b{re.escape(name)}\b")
                    literals.append(name)
            _PATTERNS[key] = (re.compile("|".join(spelled)),) if spelled else ()
            _LITERALS[key] = tuple(literals)
    return _PATTERNS[key]


def _calls(text: str, surface: Surface) -> bool:
    """Whether a fuzz target or case source calls the surface: an entry point by its function and
    its owner (or module) together, a format or boundary by its module path, a distinctive public
    function of its module, or (a format) its quoted manifest kind."""
    patterns = _patterns(surface)
    literals = _LITERALS[(surface.id, surface.names)]
    if surface.kind == "entry":
        return (bool(patterns) and all(literal in text for literal in literals)
                and all(pattern.search(text) for pattern in patterns))
    return (bool(patterns) and any(literal in text for literal in literals)
            and patterns[0].search(text) is not None)


# Code that refuses an input at run time: an error or refusal it constructs, a refusal it maps
# to, or a validation that returns no value.
_REFUSES = re.compile(
    r"\bErr\s*\(|\.ok_or(?:_else)?\s*\(|\b(?:bail|ensure|reason_code|support_reason|refuse)\w*!"
    r"|\breason_details::|\bRefus\w*::|\bNotSupported\b|\b\w*Error::\w+|\.map_err\s*\(|\bRefused\b"
    r"|\breturn\s+None\b"
)


def refuses(text: str) -> bool:
    """Whether production code can refuse an input at run time."""
    return _REFUSES.search(text) is not None


def boundaries(root: Path, campaign: dict) -> list[Surface]:
    """The operation boundaries: production modules a campaign mutation plants a defect in and
    whose code refuses inputs at run time. A mutated module that refuses nothing (it encodes,
    frames or orders an identity) is an identity site, not a way into a unit: its mutations
    reach the surfaces of the cases that catch them, or else the boundaries using the module."""
    index = source_index(root)
    files: set[Path] = set()
    for mutation in campaign.get("mutations", []):
        path = root / mutation["file"]
        if path in index.texts and refuses(production_text(path)):
            files.add(path)
    found = []
    for path in sorted(files):
        module = module_of(root, path)
        names = {module + "::"} | distinctive(index, path)
        found.append(Surface(
            id=f"boundary:{module}", kind="boundary", crate=crate_of(root, path),
            files=[path.relative_to(root).as_posix()], names=frozenset(names),
        ))
    return found


def fuzz_targets(root: Path) -> dict[str, str]:
    """Fuzz target name -> its source."""
    manifest = load_toml(root / FUZZ_DIR / "Cargo.toml")
    targets = {}
    for binary in manifest.get("bin", []):
        path = root / FUZZ_DIR / binary["path"]
        if path.is_file():
            targets[binary["name"]] = path.read_text(encoding="utf-8")
    return targets


_CONSTRUCTS = re.compile(
    r"\b([A-Z]\w*)\s*(?:::\s*[a-z_]\w*\s*[(<:]|::\s*[A-Z]\w*|\{)"
    r"|\b(?:from|decode|deserialize)\w*\s*::\s*<\s*(?:[\w:]+::)?([A-Z]\w*)\s*>")
_CALLED = re.compile(r"\b([a-z_]\w*)\s*(?:::\s*<[^>]*>\s*)?\(")


def constructed(text: str) -> set[str]:
    """Types a source builds or decodes: a constructor or method call `T::new(..)`, a variant
    `T::Variant`, a literal `T { .. }`, or a decode `from_slice::<T>(..)`. A bare turbofish such
    as `size_of::<T>()` builds nothing and does not count."""
    return {a or b for a, b in _CONSTRUCTS.findall(text)}


@cache
def _definers(root: Path) -> tuple[dict[str, set[Path]], dict[str, set[Path]]]:
    """Type -> the production files that define it; public function -> the one file defining it
    (functions several files define name no file)."""
    index = source_index(root)
    types: dict[str, set[Path]] = defaultdict(set)
    functions: dict[str, set[Path]] = defaultdict(set)
    for path, names in index.defined.items():
        for name in names:
            types[name].add(path)
    for path, names in index.functions.items():
        for name in names:
            if index.definers[name] == 1 and len(name) >= 10:
                functions[name].add(path)
    return types, functions


def entered(root: Path, text: str) -> set[Path]:
    """The production files a source enters: those defining a type it builds or a distinctive
    public function it calls."""
    types, functions = _definers(root)
    files: set[Path] = set()
    for name in constructed(text):
        files |= types.get(name, set())
    for name in set(_CALLED.findall(text)):
        files |= functions.get(name, set())
    return files


_RELATIVE_PATH = re.compile(r"\b(crate|self|(?:super::)*super)::((?:\w+::)*\w+)")
_CHILD_MODULE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", re.M)


@cache
def module_references(root: Path, path: Path) -> frozenset:
    """The absolute module paths a production file refers to by a path relative to its crate or
    itself: `crate::a::b`, `self::a`, `super::a` (each `super` one module up) and a child module
    it declares (`mod a;`). `crate::analysis::x::lower(..)` in the facade names
    `antecedent::analysis::x`, the module the absolute spelling names."""
    text = source_index(root).texts[path]
    module = module_of(root, path).split("::")
    crate = module[0]
    found = set()
    for anchor, rest in _RELATIVE_PATH.findall(text):
        if anchor == "crate":
            base = [crate]
        elif anchor == "self":
            base = module
        else:
            ups = anchor.count("super")
            if ups >= len(module):
                continue
            base = module[: len(module) - ups]
        found.add("::".join([*base, *rest.split("::")]))
    for child in _CHILD_MODULE.findall(text):
        found.add("::".join([*module, child]))
    return frozenset(found)


def _file_names(root: Path, path: Path, surface: Surface) -> bool:
    """Whether a production file calls a format or boundary (`_calls`), or refers to its module
    by a path relative to its own crate or module."""
    if _calls(source_index(root).texts[path], surface):
        return True
    modules = [name[:-2] for name in surface.names if name.endswith("::")]
    return any(reference == module or reference.startswith(module + "::")
               for reference in module_references(root, path) for module in modules)


def exercises(root: Path, text: str, surface: Surface, files: set[Path], named: dict,
              built: set[str] | None = None) -> bool:
    """Whether a fuzz target or case source exercises a surface's input path.

    An entry point: the source calls it (`_calls`), or builds or decodes one of the types it
    takes (`Surface.inputs`). A format or boundary: the source calls it, or enters a production
    file that is the surface's own or that calls it, by its absolute path or a path relative to
    the file's crate or module (one hop: a public decoder or constructor the source calls runs
    the private module behind it)."""
    if _calls(text, surface):
        return True
    if surface.kind == "entry":
        return not surface.inputs.isdisjoint(constructed(text) if built is None else built)
    own = {root / rel for rel in surface.files}
    if not own.isdisjoint(files):
        return True
    for path in files:
        key = (path, surface.id)
        if key not in named:
            named[key] = _file_names(root, path, surface)
        if named[key]:
            return True
    return False


_RAW_PRODUCT = re.compile(r'"raw_native\.(\w+)",\s*"[\w-]+::((?:\w+::)*\w+)"')
RAW_NATIVE_RS = Path("crates/antecedent/src/support/raw_native.rs")


def _inherit_python_evidence(root: Path, surfaces: list[Surface], by_id: dict,
                             case_surfaces: dict) -> None:
    """A Python entry point's input path is the Rust entry its native binding forwards to, so it
    carries that entry's fuzz targets and cases. A raw native product forwards to the kernel
    function its `raw_products!` row names."""
    table = root / RAW_NATIVE_RS
    raw = dict(_RAW_PRODUCT.findall(table.read_text(encoding="utf-8"))) if table.is_file() else {}
    rust = {surface.id.removeprefix("entry:"): surface for surface in surfaces
            if surface.kind == "entry" and not surface.id.startswith("entry:python/")}
    by_tail: dict[str, list[Surface]] = defaultdict(list)
    for path, surface in rust.items():
        by_tail["::".join(path.split("::")[-2:])].append(surface)
    natives = _python_natives(root)
    for surface in surfaces:
        if not surface.id.startswith("entry:python/"):
            continue
        reached: list[Surface] = []
        for path in natives.get(surface.id.removeprefix("entry:"), set()):
            if path in rust:
                reached.append(rust[path])
            elif path.rsplit("::", 1)[-1] in raw and "raw_native" in path:
                reached += by_tail.get("::".join(raw[path.rsplit("::", 1)[-1]].split("::")[-2:]), [])
        for target in reached:
            surface.fuzz = sorted(set(surface.fuzz) | set(target.fuzz))
            surface.cases = sorted(set(surface.cases) | set(target.cases))
            for case_id in target.cases:
                case_surfaces[case_id].add(surface.id)


def attach(root: Path, surfaces: list[Surface], campaign: dict) -> None:
    """Attach fuzz targets, cases and mutations to the surfaces whose input path they exercise."""
    targets = fuzz_targets(root)
    cases = {case["id"]: case_text(root, case) for case in campaign.get("cases", [])}
    case_surfaces: dict[str, set[str]] = defaultdict(set)
    files = {name: entered(root, text) for name, text in {**targets, **cases}.items() if text}
    built = {name: constructed(text) for name, text in {**targets, **cases}.items() if text}
    named: dict = {}
    for surface in surfaces:
        for target, text in targets.items():
            if exercises(root, text, surface, files[target], named, built[target]):
                surface.fuzz.append(target)
        for case_id, text in cases.items():
            if text and exercises(root, text, surface, files[case_id], named, built[case_id]):
                surface.cases.append(case_id)
                case_surfaces[case_id].add(surface.id)
    by_id = {surface.id: surface for surface in surfaces}
    _inherit_python_evidence(root, surfaces, by_id, case_surfaces)
    index = source_index(root)
    boundaries_by_file = [(root / surface.files[0], surface) for surface in surfaces
                          if surface.kind == "boundary" and surface.files]
    for mutation in campaign.get("mutations", []):
        path = root / mutation["file"]
        reached = {f"boundary:{module_of(root, path)}"}
        for case_id in mutation.get("caught_by", []):
            reached |= case_surfaces.get(case_id, set())
        if not reached & by_id.keys() and path in index.texts:
            # A defect in an identity site (a module that refuses nothing) reaches the
            # boundaries whose code uses that module.
            def site_of(file: Path) -> Surface:
                return Surface(id=f"identity:{module_of(root, file)}", kind="boundary",
                               crate=crate_of(root, file),
                               names=frozenset({module_of(root, file) + "::"} | distinctive(index, file)))

            # The boundaries that use the module, or else those that use a module using it.
            users = {path}
            for _ in range(2):
                sites = [site_of(file) for file in users]
                found = {surface.id for file, surface in boundaries_by_file if file not in users
                         and any(_file_names(root, file, site) for site in sites)}
                if found:
                    reached |= found
                    break
                users = {file for file in index.texts if file not in users
                         and any(_file_names(root, file, site) for site in sites)}
        for surface_id in reached:
            if surface_id in by_id:
                by_id[surface_id].mutations.append(mutation["id"])
                for case_id in mutation.get("caught_by", []):
                    if case_id not in by_id[surface_id].cases:
                        by_id[surface_id].cases.append(case_id)
    for surface in surfaces:
        surface.fuzz.sort()
        surface.cases.sort()
        surface.mutations.sort()


def derive(root: Path = REPO_ROOT) -> list[Surface]:
    """Every surface element, the units reachable through it and the evidence that reaches it."""
    campaign = load_toml(root / CAMPAIGN)
    entry_surfaces = entries(root)
    found = entry_surfaces + formats(root, entry_surfaces) + boundaries(root, campaign)
    every_unit = frozenset(unit for surface in entry_surfaces for unit in surface.units)
    for surface in found:
        if surface.kind == "boundary":
            surface.units = every_unit
    attach(root, found, campaign)
    ids = [surface.id for surface in found]
    duplicates = sorted({sid for sid in ids if ids.count(sid) > 1})
    if duplicates:
        raise ValueError(f"duplicate surface ids: {duplicates[:5]}")
    return sorted(found, key=lambda surface: surface.id)


# -- generated listing -------------------------------------------------------------------------


def _toml_list(values: list[str]) -> str:
    return "[" + ", ".join(json.dumps(value) for value in values) + "]"


def render_generated(surfaces: list[Surface]) -> str:
    out = [
        "# Generated by scripts/surfaces.py from code; never edited. Regenerate:",
        f"#   {REGENERATE}",
        "#",
        "# One [[surface]] per surface element (ADR 0033): an entry point, an artifact format or an",
        "# operation boundary. lowers_to: the routes or units an entry point lowers to, or the entry",
        "# points whose results a format carries. units: how many units are reachable through it",
        "# (the relation itself is computed on every run, never stored). fuzz, cases, mutations: the",
        "# fuzz targets, adversarial cases and mutations attached to it.",
    ]
    for surface in surfaces:
        out += [
            "",
            "[[surface]]",
            f"id = {json.dumps(surface.id)}",
            f"kind = {json.dumps(surface.kind)}",
            f"crate = {json.dumps(surface.crate)}",
        ]
        if surface.files:
            out.append(f"files = {_toml_list(surface.files)}")
        if surface.lowers_to:
            out.append(f"lowers_to = {_toml_list(surface.lowers_to)}")
        out.append(f"units = {len(surface.units)}")
        if surface.reason:
            out.append(f"no_unit = {json.dumps(surface.reason)}")
        for name in ("fuzz", "cases", "mutations"):
            values = getattr(surface, name)
            if values:
                out.append(f"{name} = {_toml_list(values)}")
    return "\n".join(out) + "\n"


# -- records and standing ----------------------------------------------------------------------


# The units of work evidence is recorded for, by kind of evidence.
WORK = {"fuzz": ("fuzz",), "adversarial": ("case", "mutation")}
WORK_KINDS = ("fuzz", "case", "mutation")
_CRATE_PATH = re.compile(r"\b(antecedent(?:_[a-z_]+)?)\s*::")
_INCLUDED = re.compile(r"#\[path\s*=\s*\"([^\"]+)\"\]|include_(?:str|bytes)!\(\s*\"([^\"]+)\"")
LEAN_INPUTS = ("assurance/proofs/Antecedent.lean", "assurance/proofs/lakefile.toml",
               "assurance/proofs/lake-manifest.json", "assurance/proofs/lean-toolchain")
# The crates assurance/proofs/rust/extract.sh translates for the aeneas runner.
EXTRACTED_CRATES = ("antecedent-contract", "antecedent-core")


def load_records(root: Path) -> dict:
    path = root / RECORDS
    data = load_toml(path) if path.is_file() else {}
    return {
        "record": data.get("record", []),
        "reason": data.get("reason", []),
        "carry": data.get("carry", []),
    }


def work_of(surface: Surface, evidence: str) -> list[tuple[str, str]]:
    """The units of work a surface's evidence of one kind is derived from."""
    if evidence == "fuzz":
        return [("fuzz", target) for target in surface.fuzz]
    return [("case", case) for case in surface.cases] + [("mutation", m) for m in surface.mutations]


class Fingerprints:
    """The fingerprint of a unit of work: its own definition and sources and the code it reaches.

    * a fuzz target: its harness (and the files it includes), the fuzz package manifest and lock,
      and the workspace crates the harness names, with their dependency closure;
    * a case: its declaration and runner, its test sources, and what its runner builds: the
      crates its Rust test names (rust, kani), the facade crate with its dev-dependencies
      (facade), the Python package and the native crates (python), the Lean sources (lean) and
      also the translated crates (aeneas);
    * a mutation: its declaration, the file it mutates, and the fingerprints of the cases that
      must catch it.
    """

    def __init__(self, root: Path, campaign: dict | None = None):
        from evidence_fingerprint import Fingerprinter, closure, tree_files

        self.root = root
        self.fp = Fingerprinter(root, features="")
        self.closure = closure
        self.tree_files = tree_files
        campaign = load_toml(root / CAMPAIGN) if campaign is None else campaign
        self.runners = campaign.get("runners", {})
        self.cases = {case["id"]: case for case in campaign.get("cases", [])}
        self.mutations = {m["id"]: m for m in campaign.get("mutations", [])}
        self._memo: dict[tuple[str, str], str] = {}

    def _sources(self, files: list[Path]) -> list[Path]:
        """`files` and the files they include by `#[path]` or `include_str!`/`include_bytes!`."""
        seen: list[Path] = []
        todo = list(files)
        while todo:
            path = todo.pop()
            if path in seen or not path.is_file():
                continue
            seen.append(path)
            if path.suffix == ".rs":
                for match in _INCLUDED.finditer(path.read_text(encoding="utf-8")):
                    included = (path.parent / (match.group(1) or match.group(2))).resolve()
                    if included.is_relative_to(self.root.resolve()):
                        todo.append(included)
        return seen

    def _named_crates(self, files: list[Path]) -> set[str]:
        names = {name.replace("-", "_"): name for name in self.fp.graph}
        found: set[str] = set()
        for path in files:
            if path.suffix == ".rs":
                text = path.read_text(encoding="utf-8")
                found |= {names[m] for m in _CRATE_PATH.findall(text) if m in names}
        return found

    def _crates(self, roots: set[str], with_dev: bool = False) -> dict[str, str]:
        crates = {c for name in roots for c in self.closure(self.fp.graph, name, with_dev=with_dev)}
        return {name: self.fp.crate_digest(name) for name in sorted(crates)}

    def _files(self, paths: list[Path]) -> str:
        return self.fp._tree([path for path in paths if path.is_file()])

    def parts(self, kind: str, ident: str) -> dict:
        root = self.root
        parts: dict = {"work": kind, "id": ident, "shared": self.fp.shared()}
        if kind == "fuzz":
            sources = self._sources([root / FUZZ_DIR / "fuzz_targets" / f"{ident}.rs"])
            parts["crates"] = self._crates(self._named_crates(sources))
            parts["files"] = self._files(sources + [root / FUZZ_DIR / "Cargo.toml",
                                                    root / FUZZ_DIR / "Cargo.lock"])
        elif kind == "case":
            import adversarial

            case = self.cases[ident]
            runner = case["runner"]
            sources = self._sources(list(adversarial._case_files(root, runner, case["test"])))
            parts["case"] = case
            parts["runner"] = self.runners.get(runner)
            crates: set[str] = set()
            with_dev = False
            if runner in ("rust", "kani"):
                package = root / self.runners[runner]["directory"]
                sources = self._sources(sources + self.tree_files(package / "src", {".rs"})
                                        + self.tree_files(package / "tests" / "common", {".rs"}))
                sources += [package / "Cargo.toml", package / "Cargo.lock"]
                crates = self._named_crates(sources)
            elif runner == "facade":
                crates, with_dev = {FACADE}, True
            elif runner == "python":
                crates = {name for name, node in self.fp.graph.items() if node["dir"] == "python"}
                sources += self.tree_files(root / "python" / "antecedent")
                sources += [root / "python" / name for name in ("pyproject.toml", "uv.lock", "Cargo.toml")]
                sources += [root / "python" / "tests" / "conftest.py",
                            root / "assurance" / "proofs" / "python-version"]
            if runner in ("lean", "aeneas"):
                sources += self.tree_files(root / "assurance/proofs/Antecedent", {".lean"})
                sources += [root / path for path in LEAN_INPUTS]
            if runner == "aeneas":
                sources += self.tree_files(root / "assurance/proofs/rust")
                crates = set(EXTRACTED_CRATES)
            parts["crates"] = self._crates(crates, with_dev)
            parts["files"] = self._files(sources)
        elif kind == "mutation":
            mutation = self.mutations[ident]
            parts["mutation"] = mutation
            parts["files"] = self._files([root / mutation["file"]])
            parts["cases"] = {case: self.of("case", case) for case in sorted(mutation["caught_by"])}
        else:
            raise ValueError(f"unknown kind of work {kind!r}")
        return parts

    def of(self, kind: str, ident: str) -> str:
        key = (kind, ident)
        if key not in self._memo:
            payload = json.dumps(self.parts(kind, ident), sort_keys=True, default=str)
            self._memo[key] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self._memo[key]


def work_states(root: Path, work: set[tuple[str, str]], records: dict,
                fingerprints: "Fingerprints | None" = None) -> dict[tuple[str, str], str]:
    """(kind, id) -> current | flagged | owed. A record is current when its fingerprint is the
    unit's fingerprint now, or a reviewed carry leads from it to that fingerprint."""
    stored = {(row.get("kind"), row.get("id")): row for row in records["record"]}
    carries = defaultdict(list)
    for row in records["carry"]:
        carries[(row.get("kind"), row.get("id"))].append(row)
    states: dict[tuple[str, str], str] = {}
    for key in sorted(work):
        if key not in stored:
            states[key] = "owed"
            continue
        fingerprints = fingerprints or Fingerprints(root)
        current = fingerprints.of(*key)
        recorded = stored[key].get("fingerprint")
        carried = any(row.get("from_fingerprint") == recorded and row.get("to_fingerprint") == current
                      for row in carries[key])
        states[key] = "current" if recorded == current or carried else "flagged"
    return states


def standing(root: Path, surfaces: list[Surface], records: dict | None = None,
             fingerprints: "Fingerprints | None" = None) -> dict[str, dict[str, str]]:
    """Surface id -> {evidence: current | flagged | owed | reason}, derived from the records of
    the units of work behind it: current when every one is current, owed when one has no record,
    flagged otherwise. A surface with no unit of work of a kind is owed unless a reason states
    why. Surfaces outside the closure owe nothing and are left out."""
    records = load_records(root) if records is None else records
    reasons = {(row["surface"], row["evidence"]) for row in records["reason"]}
    closed = [surface for surface in surfaces if surface.in_closure]
    work = {key for surface in closed for evidence in EVIDENCE for key in work_of(surface, evidence)}
    units = work_states(root, work, records, fingerprints)
    states: dict[str, dict[str, str]] = {}
    for surface in closed:
        state = {}
        for evidence in EVIDENCE:
            values = {units[key] for key in work_of(surface, evidence)}
            if values == {"current"}:
                state[evidence] = "current"
            elif (surface.id, evidence) in reasons:
                state[evidence] = "reason"
            elif not values or "owed" in values:
                state[evidence] = "owed"
            else:
                state[evidence] = "flagged"
        states[surface.id] = state
    return states


def missing(state: dict[str, str]) -> list[str]:
    return [f"{evidence} {value}" for evidence, value in state.items() if value in ("owed", "flagged")]


def _rust(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_standing(surfaces: list[Surface], states: dict[str, dict[str, str]]) -> str:
    """The release standing of formats and of the units entry points reach, as Rust constants."""
    out = [
        "// Generated by scripts/surfaces.py from the surfaces and their records. Do not edit.",
        f"// Regenerate: {REGENERATE}",
        "",
        "const FORMATS: &[FormatStanding] = &[",
    ]
    for surface in surfaces:
        if surface.kind != "format" or surface.id not in states:
            continue
        lacking = missing(states[surface.id])
        if lacking:
            kind = surface.id.removeprefix("format:")
            items = ", ".join(_rust(f"surface {surface.id}: {item}") for item in lacking)
            out.append(f"    FormatStanding {{ kind: {_rust(kind)}, surface: {_rust(surface.id)}, missing: &[{items}] }},")
    out.append("];")
    # Units reached by an entry point whose records are not current, grouped by that set.
    lacking_by_unit: dict[tuple[str, str], set[str]] = defaultdict(set)
    reach: dict[tuple[str, str], int] = defaultdict(int)
    for surface in surfaces:
        if surface.kind != "entry":
            continue
        not_current = surface.id in states and bool(missing(states[surface.id]))
        for unit in surface.units:
            reach[unit] += 1
            if not_current:
                lacking_by_unit[unit].add(surface.id)
    groups: dict[tuple[str, ...], int] = {}
    messages: list[str] = []
    rows: list[tuple[str, int]] = []
    for unit in sorted(lacking_by_unit):
        key = tuple(sorted(lacking_by_unit[unit]))
        if key not in groups:
            named = ", ".join(key[:NAMED_IN_REFUSAL])
            rest = len(key) - NAMED_IN_REFUSAL
            more = f" and {rest} more" if rest > 0 else ""
            groups[key] = len(messages)
            messages.append(
                f"surface records not current for {len(key)} entry point(s) reaching this unit: "
                f"{named}{more} (python3 scripts/surfaces.py report --owed)")
        rows.append((f"{unit[0]}:{unit[1]}", groups[key]))
    out += ["", "const ENTRY_GROUPS: &[&str] = &["]
    out += [f"    {_rust(message)}," for message in messages]
    out += ["];", "", "const UNIT_ENTRIES: &[UnitEntries] = &["]
    out += [f"    UnitEntries {{ unit: {_rust(unit)}, group: {group} }}," for unit, group in sorted(rows)]
    out.append("];")
    return "\n".join(out) + "\n"


# -- commands ----------------------------------------------------------------------------------


def _compare_or_write(root: Path, path: Path, text: str, write: bool) -> bool:
    target = root / path
    current = target.read_text(encoding="utf-8") if target.is_file() else None
    if current == text:
        return True
    if write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
        return True
    print(f"surfaces: {path} is stale; regenerate with {REGENERATE}", file=sys.stderr)
    return False


def generate(root: Path = REPO_ROOT, write: bool = False) -> int:
    surfaces = derive(root)
    states = standing(root, surfaces)
    fresh = _compare_or_write(root, GENERATED, render_generated(surfaces), write)
    fresh &= _compare_or_write(root, STANDING_RS, render_standing(surfaces, states), write)
    return 0 if fresh else 1


def counts(surfaces: list[Surface], states: dict[str, dict[str, str]]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for kind in KINDS:
        of_kind = [surface for surface in surfaces if surface.kind == kind]
        closed = [surface for surface in of_kind if surface.in_closure]
        row = {"surfaces": len(of_kind), "reaching units": len(closed),
               "no fuzz target": sum(1 for s in closed if not s.fuzz),
               "no adversarial case": sum(1 for s in closed if not s.cases)}
        for evidence in EVIDENCE:
            for value in ("current", "flagged", "owed", "reason"):
                row[f"{evidence} {value}"] = sum(
                    1 for s in closed if states.get(s.id, {}).get(evidence) == value)
        table[kind] = row
    return table


def known_work(root: Path) -> set[tuple[str, str]]:
    campaign = load_toml(root / CAMPAIGN)
    return ({("fuzz", target) for target in fuzz_targets(root)}
            | {("case", case["id"]) for case in campaign.get("cases", [])}
            | {("mutation", m["id"]) for m in campaign.get("mutations", [])})


def record_errors(root: Path, surfaces: list[Surface], records: dict) -> list[str]:
    """Records and carries name a unit of work; reasons name a surface and kind of evidence."""
    work = known_work(root)
    known = {surface.id for surface in surfaces}
    errors = []
    for table in ("record", "carry"):
        for row in records[table]:
            if "surface" in row:
                errors.append(f"{table} for {row['surface']} ({row.get('evidence')}) is kept per "
                              "surface element; records are kept per unit of work (migrate with "
                              "python3 scripts/surfaces.py migrate)")
            elif (row.get("kind"), row.get("id")) not in work:
                errors.append(f"{table} for {row.get('kind')} {row.get('id')} names no fuzz target, "
                              "case or mutation")
    for row in records["reason"]:
        if row.get("surface") not in known or row.get("evidence") not in EVIDENCE:
            errors.append(f"reason for {row.get('surface')} ({row.get('evidence')}) names no surface "
                          "element or kind of evidence")
    return errors


def migrate(root: Path = REPO_ROOT) -> int:
    """Rewrite a records file kept per surface element into one kept per unit of work.

    A per-surface record bound one fingerprint over every unit of work behind the surface, so it
    cannot vouch for any single unit: it is dropped, and the units are earned again. A
    per-surface carry is dropped for the same reason. Reasons stay per surface element."""
    path = root / RECORDS
    records = load_records(root)
    old = [row for table in ("record", "carry") for row in records[table] if "surface" in row]
    for row in old:
        print(f"surfaces: dropped the per-surface {row.get('evidence')} record of {row['surface']}; "
              "earn its units of work again")
    if not old and path.is_file() and path.read_text(encoding="utf-8").startswith(RECORDS_HEADER):
        print("surfaces: the records file is already kept per unit of work")
        return 0
    rows = {table: [row for row in records[table] if "surface" not in row] for table in ("record", "carry")}
    body = []
    for table, entries in (("record", rows["record"]), ("reason", records["reason"]),
                           ("carry", rows["carry"])):
        for entry in entries:
            body.append(f"\n[[{table}]]")
            body += [f"{key} = {json.dumps(value, sort_keys=True)}" for key, value in entry.items()]
    path.write_text(RECORDS_HEADER + ("\n".join(body) + "\n" if body else ""), encoding="utf-8")
    print(f"wrote {RECORDS}")
    return 0


def check(root: Path = REPO_ROOT) -> int:
    """Generated files current; every surface in the closure has current records or a reason."""
    from _source_cache import verified_source_snapshot

    with verified_source_snapshot():
        surfaces = derive(root)
        states = standing(root, surfaces)
        status = 0
        status |= not _compare_or_write(root, GENERATED, render_generated(surfaces), False)
        status |= not _compare_or_write(root, STANDING_RS, render_standing(surfaces, states), False)
        records = load_records(root)
        for error in record_errors(root, surfaces, records):
            print(f"surfaces: {error}", file=sys.stderr)
            status = 1
        for row in records["reason"]:
            if not str(row.get("reason", "")).strip() or not str(row.get("author", "")).strip():
                print(f"surfaces: the reason for {row['surface']} states no reason or author", file=sys.stderr)
                status = 1
        owed = {sid: missing(state) for sid, state in states.items() if missing(state)}
        for kind, row in counts(surfaces, states).items():
            print(f"surfaces: {kind}: " + ", ".join(f"{name} {value}" for name, value in row.items()))
        if owed:
            status = 1
            print(f"surfaces: {len(owed)} surface element(s) owe fuzz or adversarial records; earn on a "
                  "development machine with: python3 scripts/surfaces.py earn SURFACE", file=sys.stderr)
        else:
            print("surfaces: every surface element in the closure has current records or a reason")
    return status


def report(root: Path = REPO_ROOT, owed_only: bool = False) -> int:
    surfaces = derive(root)
    records = load_records(root)
    fingerprints = Fingerprints(root)
    states = standing(root, surfaces, records, fingerprints)
    work = {key for s in surfaces if s.in_closure for e in EVIDENCE for key in work_of(s, e)}
    units = work_states(root, work, records, fingerprints)
    for kind in WORK_KINDS:
        values = [state for (k, _), state in units.items() if k == kind]
        print(f"units of work: {kind}: {len(values)}; " + ", ".join(
            f"{value} {values.count(value)}" for value in ("current", "flagged", "owed")))
    for surface in surfaces:
        state = states.get(surface.id)
        if owed_only and not (state and missing(state)):
            continue
        standing_text = "outside the closure" if state is None else ", ".join(
            f"{evidence} {value}" for evidence, value in state.items())
        print(f"{surface.id}: {len(surface.units)} unit(s); fuzz {len(surface.fuzz)}, cases "
              f"{len(surface.cases)}, mutations {len(surface.mutations)}; {standing_text}")
    return 0


# -- earning (development machines only) -------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def _build_fuzz(root: Path) -> bool:
    """Build every fuzz target in one cargo invocation, so the parallel runs share a fresh build
    and none of them builds (cargo fuzz shares one target directory across targets)."""
    return subprocess.run(["bash", "scripts/fuzz.sh", "build"], cwd=root).returncode == 0


def _run_fuzz_target(root: Path, target: str, seconds: int | None, log: Path) -> bool:
    """Fuzz `target` for `seconds`, or with `None` replay its existing corpus only."""
    command = (["bash", "scripts/fuzz.sh", "replay", target] if seconds is None
               else ["bash", "scripts/fuzz.sh", "run", str(seconds), target])
    with log.open("a", encoding="utf-8") as out:
        return subprocess.run(command, cwd=root, stdout=out, stderr=subprocess.STDOUT).returncode == 0


def default_jobs() -> int:
    return max(1, (os.cpu_count() or 1) - 1)


def _clock(started: float) -> str:
    elapsed = int(time.monotonic() - started)
    return f"{elapsed // 3600}:{elapsed // 60 % 60:02}:{elapsed % 60:02}"


def run_fuzz(root: Path, replay: set[str], fresh: set[str], seconds: int, jobs: int,
             interval: float = 60.0) -> dict[str, bool]:
    """After one build, replay the corpus of every target in `replay | fresh` and fuzz each in
    `fresh` for `seconds` after its replay passed, `jobs` targets at a time; target -> passed.
    Each target's output goes to its own log, which a failure names."""
    targets = sorted(replay | fresh)
    if not targets:
        return {}
    if not _build_fuzz(root):
        print("surfaces: the fuzz targets did not build", file=sys.stderr)
        return dict.fromkeys(targets, False)
    logs = Path(tempfile.mkdtemp(prefix="antecedent-fuzz-"))
    running: dict[str, str] = {}
    results: dict[str, bool] = {}
    lock = threading.Lock()
    stop = threading.Event()
    started = time.monotonic()

    def line() -> str:
        with lock:
            now = ", ".join(f"{target} ({what})" for target, what in sorted(running.items()))
            return (f"surfaces: fuzz targets {len(results)}/{len(targets)} done ({len(fresh)} fuzzed "
                    f"afresh, the rest replayed); running {now or 'none'}; elapsed {_clock(started)}")

    def report() -> None:
        while not stop.wait(interval):
            print(line(), flush=True)

    def one(target: str) -> None:
        log = logs / f"{target}.log"
        passed = True
        try:
            for what, budget in (("replay", None), ("fuzz", seconds)):
                if what == "fuzz" and target not in fresh:
                    break
                with lock:
                    running[target] = what
                passed = _run_fuzz_target(root, target, budget, log)
                if not passed:
                    break
        except OSError as error:
            print(f"surfaces: fuzz target {target} could not run: {error}", file=sys.stderr)
            passed = False
        with lock:
            running.pop(target, None)
            results[target] = passed
        if not passed:
            print(f"surfaces: fuzz target {target} failed; its output is in {log}", file=sys.stderr)

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(jobs, len(targets)))) as pool:
            list(pool.map(one, targets))
    finally:
        stop.set()
        reporter.join()
    print(line(), flush=True)
    print(f"surfaces: fuzz logs are in {logs}")
    return results


def _write_records(root: Path, rows: list[dict]) -> None:
    """Replace the records of `rows`' units of work and write the file once."""
    path = root / RECORDS
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    records = load_records(root)
    replaced = {(row["kind"], row["id"]) for row in rows}
    kept = [r for r in records["record"] if (r.get("kind"), r.get("id")) not in replaced] + rows
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    body = []
    keys = {"record": ("kind", "id"), "carry": ("kind", "id"), "reason": ("surface", "evidence")}
    for table in ("record", "reason", "carry"):
        entries = kept if table == "record" else records[table]
        for entry in sorted(entries, key=lambda r: tuple(str(r.get(k)) for k in keys[table])):
            body.append(f"\n[[{table}]]")
            for key, value in entry.items():
                body.append(f"{key} = {json.dumps(value, sort_keys=True)}")
    path.write_text(header + "\n".join(body) + "\n", encoding="utf-8")


def _clean_head(root: Path) -> str | None:
    """HEAD when the tracked tree is clean, else `None`."""
    if _git(root, "status", "--porcelain", "--untracked-files=no"):
        return None
    return _git(root, "rev-parse", "HEAD")


def earn(root: Path, surface_ids: list[str], evidence: list[str], seconds: int,
         all_owed: bool = False, jobs: int | None = None, worktrees: int = 3,
         checkouts: Path | None = None, keep_checkouts: bool = True) -> int:
    """Bring the units of work behind the selected surfaces current, each run once.

    The selection is the named surfaces, or (`all_owed`) every surface in the closure. Its fuzz
    targets are all replayed over their corpus; those with no current record are also fuzzed for
    `seconds`. Its cases and mutations with no current record run once (scripts/adversarial.py
    `run_campaign`). A unit is recorded when it passed: a target without a crash, a case that
    passed, a mutation a catching case detected. The records file is written once, after the
    tree is checked clean and unmoved again."""
    import adversarial

    if os.environ.get("CI"):
        print("surfaces: records are earned on a development machine, never under CI", file=sys.stderr)
        return 2
    head = _clean_head(root)
    if head is None:
        print("surfaces: earning binds the committed code; commit or stash first", file=sys.stderr)
        return 2
    derived = derive(root)
    surfaces = {surface.id: surface for surface in derived}
    unknown = [sid for sid in surface_ids if sid not in surfaces]
    if unknown:
        print(f"surfaces: unknown surface element(s): {unknown}", file=sys.stderr)
        return 2
    selected = ([s for s in derived if s.in_closure] if all_owed
                else [surfaces[sid] for sid in dict.fromkeys(surface_ids)])
    status = 0
    for surface in selected:
        for kind in evidence:
            if not work_of(surface, kind):
                print(f"surfaces: {surface.id} has no {kind} target or case; write one or state a "
                      "[[reason]]", file=sys.stderr)
                status = 1
    work = {key for s in selected for kind in evidence for key in work_of(s, kind)}
    campaign = load_toml(root / CAMPAIGN)
    fingerprints = Fingerprints(root, campaign)
    records = load_records(root)
    states = work_states(root, work, records, fingerprints)
    stale = {key for key, state in states.items() if state != "current"}
    for kind in WORK_KINDS:
        of_kind = [key for key in work if key[0] == kind]
        print(f"surfaces: {kind}: {len(of_kind)} needed, {sum(1 for k in of_kind if k in stale)} "
              "without a current record")
    passed: dict[tuple[str, str], dict] = {}
    if "fuzz" in evidence:
        targets = {ident for kind, ident in work if kind == "fuzz"}
        fresh = {ident for kind, ident in stale if kind == "fuzz"}
        results = run_fuzz(root, targets, fresh, seconds, jobs or default_jobs())
        for target in sorted(targets):
            if not results.get(target):
                status = 1
            elif target in fresh:
                passed[("fuzz", target)] = {"target": target, "seconds": seconds, "outcome": "no crash"}
    if "adversarial" in evidence:
        cases = {ident for kind, ident in stale if kind == "case"}
        mutations = {ident for kind, ident in stale if kind == "mutation"}
        current_cases = frozenset(ident for (kind, ident), state in states.items()
                                  if kind == "case" and state == "current")
        try:
            outcomes, results = adversarial.run_campaign(
                root, campaign, cases, mutations, workers=worktrees, base=checkouts,
                keep=keep_checkouts, passed=current_cases)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"surfaces: the adversarial campaign did not run: {error}", file=sys.stderr)
            outcomes, results = {}, {}
        for case in sorted(cases):
            if outcomes.get(case) == "passed":
                passed[("case", case)] = {"case": case, "outcome": "passed"}
            else:
                print(f"surfaces: case {case} {outcomes.get(case, 'not run')}", file=sys.stderr)
                status = 1
        for mid in sorted(mutations):
            verdict, detected = results.get(mid, ("unexecuted", []))
            if verdict == "detected":
                passed[("mutation", mid)] = {"mutation": mid, "detected_by": detected}
            else:
                print(f"surfaces: mutation {mid} {verdict}", file=sys.stderr)
                status = 1
    if _clean_head(root) != head:
        print("surfaces: the checkout changed or moved while earning; nothing recorded", file=sys.stderr)
        return 2
    after = Fingerprints(root, load_toml(root / CAMPAIGN))
    recorded_at = datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat()
    rows = []
    for (kind, ident), ran in sorted(passed.items()):
        fingerprint = fingerprints.of(kind, ident)
        if after.of(kind, ident) != fingerprint:
            print(f"surfaces: the code changed while {kind} {ident} ran; nothing recorded for it",
                  file=sys.stderr)
            status = 1
            continue
        rows.append({
            "kind": kind,
            "id": ident,
            "fingerprint": fingerprint,
            "outcome": hashlib.sha256(json.dumps(ran, sort_keys=True).encode("utf-8")).hexdigest(),
            "ran": json.dumps(ran, sort_keys=True),
            "commit": head,
            "recorded_at": recorded_at,
        })
    if rows:
        _write_records(root, rows)
    print(f"surfaces: recorded {len(rows)} unit(s) of work; {len(stale) - len(rows)} without a "
          "current record remain")
    if rows:
        print(f"surfaces: regenerate the standing with {REGENERATE}")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--write", action="store_true")
    sub.add_parser("check")
    sub.add_parser("migrate")
    rep = sub.add_parser("report")
    rep.add_argument("--owed", action="store_true")
    ern = sub.add_parser("earn")
    ern.add_argument("surfaces", nargs="*")
    ern.add_argument("--all", action="store_true",
                     help="every surface in the closure: replay every fuzz corpus and run each "
                          "target, case and mutation without a current record")
    ern.add_argument("--evidence", choices=EVIDENCE, action="append")
    ern.add_argument("--seconds", type=int, default=600)
    ern.add_argument("--jobs", type=int, default=default_jobs(),
                     help="fuzz targets run at once (default: CPUs - 1)")
    ern.add_argument("--worktrees", type=int, default=3,
                     help="disposable worktrees the mutations run in (default: 3)")
    ern.add_argument("--checkouts", type=Path, default=None,
                     help="directory of the disposable worktrees (default: beside the checkout)")
    ern.add_argument("--remove-checkouts", action="store_true",
                     help="remove the disposable worktrees this run creates (default: keep them, "
                          "with their incremental builds, for the next run)")
    args = parser.parse_args(argv)
    if args.command == "generate":
        return generate(write=args.write)
    if args.command == "check":
        return check()
    if args.command == "migrate":
        return migrate()
    if args.command == "report":
        return report(owed_only=args.owed)
    if args.command == "earn" and bool(args.all) == bool(args.surfaces):
        parser.error("earn takes SURFACE ... or --all, not both and not neither")
    return earn(REPO_ROOT, args.surfaces, args.evidence or list(EVIDENCE), args.seconds,
                all_owed=args.all, jobs=args.jobs, worktrees=max(1, args.worktrees),
                checkouts=args.checkouts, keep_checkouts=not args.remove_checkouts)


if __name__ == "__main__":
    sys.exit(main())
