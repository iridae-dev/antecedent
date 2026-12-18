#!/usr/bin/env python3
"""Surface elements, their fuzz and adversarial records, and their release standing.

    python3 scripts/surfaces.py generate [--write]   # derive the surfaces; compare or write
    python3 scripts/surfaces.py check                # generated files current, records closed
    python3 scripts/surfaces.py report [--owed]      # surfaces by kind, units, evidence, standing
    python3 scripts/surfaces.py earn [--evidence fuzz|adversarial] [--seconds N] SURFACE ...
    python3 scripts/surfaces.py earn --all [--evidence fuzz|adversarial] [--jobs N] [--worktrees K]
    python3 scripts/surfaces.py carry --plan         # flagged records and the bound files that changed
    python3 scripts/surfaces.py carry --surface ID --evidence fuzz|adversarial --reason TEXT [--author A]
    python3 scripts/surfaces.py migrate --dry-run|--write   # earlier [[carry]] rows to one span per record

A surface element is one way into a unit. Each is computed from code, never listed by hand:

* `entry:<routes>`: the facade and Python entry points that lower to one set of routes or
  units, one element per distinct set; its id is derived from that set (`entry_id`) and it lists
  its entry points. The entry points are the owner and forwarder rows of the compiled-path
  classification (assurance/support/compiled_path.toml) and the computing rows of the
  publication audit; the units behind each are those of the route or capability unit the row
  names, read from the compiler's generated unit tables (assurance/support/generated/).
* `format:<kind>`: an artifact format, by the manifest kind production code seals it under. The
  units behind it are those of the routes whose published result types it carries
  (scripts/publications.py reads which route publishes which type from the
  `publication.finish(..)` sites) and of the entry points whose returned result type it
  carries. A format no route publishes into carries no unit's result; the generated listing
  says so (`no_unit`) and names the files that read it.
* `boundary:<crate>`: the operation boundaries of one production crate, listing its modules: the
  modules a campaign mutation plants a defect in and whose code refuses inputs at run time (a
  module that only encodes or orders an identity is an identity site, and its mutations belong
  to the boundary of its crate). A boundary reaches the units whose compiled code lives in its
  crate or a crate it depends on (`unit_crates`: the facade, which compiles every program, and
  the crates the facade source naming the unit's route calls into); its records bind only its
  own module files, its cases and the files its mutations are planted in.

The relation between surfaces and units is computed on every run and never stored in records.
assurance/support/generated/surfaces.toml lists the surfaces with what they lower to and the
fuzz targets, adversarial cases and mutations attached to them. Attachment is direct only: a
fuzz target or case attaches to an entry point its source calls, and to a format or boundary
whose module or decoder it calls or whose own file defines a type it builds or a function it
calls; a mutation attaches to the surfaces whose own files it is planted in, or else to the
boundary of its crate. Nothing attaches
through a caller, a callee or the case that catches a mutation. Evidence is attached per entry
point and module; an element carries the union over its members. A surface no evidence enters
directly is owed until a target or case is written for it or a reason is stated.

Records (assurance/surfaces/records.toml) are kept per surface element and kind of evidence,
never per unit. A record binds the surface's own input-handling files (its entry points'
defining files, the format's sealing and decoding files, the boundary's module files), the fuzz
harnesses or case sources it ran and the mutated files (`Fingerprints`). It binds no dependency
closure and no unit reachable through the surface: a change to the code a record tests is a
reminder to re-run it, and a change elsewhere, such as to an estimator, flags nothing. A flagged
record is cleared by re-running with an unchanged outcome, by a reviewed `carry` span, or by a
new run. A record holds at most one span, from its earn to the current fingerprint (the shape
of the other evidence records, `scripts/carry_spans.py`); a new carry replaces it. `[[reason]]` states why a
surface has no record of a kind.

Closure: every surface element some unit is reachable through has current fuzz and adversarial
records or a stated reason; every other one is owed. `check` fails while any is owed or a
generated file is stale; it executes nothing and earns nothing.

Standing is generated into the build in two files, so a refresh recompiles only what reads
what changed: the formats (crates/antecedent-io-core/data/surface_formats.rs, read at the
container decode) and the units entry points reach (crates/antecedent/data/surface_entries.rs,
read at the facade's release gate). A release build refuses to decode a format whose records
are not current and refuses a unit that an entry point with records not current reaches; a
development build runs both and records what a release build would refuse. The run-time check
reads constants only. A file is written only when its content changes.

`earn` runs on a development machine only (never under CI), on a clean committed tree, for the
named surfaces or (`--all`) every surface in the closure whose records of that kind are owed or
flagged. Each unit of work runs once for all of them: fuzz builds the selected targets
(scripts/fuzz.sh build), then runs each for `--seconds`, `--jobs`
at a time; adversarial runs each needed case and then each needed mutation once in
`--worktrees` disposable worktrees of the commit, kept between runs with their incremental builds
(scripts/adversarial.py `run_campaign`). A surface whose records are current is not run again. A
surface is recorded, with its current fingerprint, when every target it names
passed, or when all its cases passed and each of its mutations was detected; the records file is
written once, after the tree is checked clean and unmoved again.
"""

from __future__ import annotations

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
from pathlib import Path, PurePosixPath

import _paths  # noqa: F401
from _repo import REPO_ROOT, load_toml
from carry_spans import collapse, introduced_commits, make_span, render_span, valid_span

COMPILED_PATH = Path("assurance/support/compiled_path.toml")
GENERATED_DIR = Path("assurance/support/generated")
GENERATED = GENERATED_DIR / "surfaces.toml"
RECORDS = Path("assurance/surfaces/records.toml")
FORMATS_RS = Path("crates/antecedent-io-core/data/surface_formats.rs")
ENTRIES_RS = Path("crates/antecedent/data/surface_entries.rs")
CAMPAIGN = Path("assurance/adversarial/adversarial_campaign.toml")
FUZZ_DIR = Path("assurance/fuzz")
# Seconds each fuzz target runs in an earn: about 60 targets, CPUs - 1 at a time, keeps a full
# fuzz earn (one build, then every target) well under an hour on a development machine.
FUZZ_SECONDS = 120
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
    members: list[str] = field(default_factory=list)  # an entry's entry points; a boundary's modules
    crates: list[str] = field(default_factory=list)  # the crates of its members, when several
    standalone: bool = False  # a reviewed native Rust computation with no compiled route

    @property
    def in_closure(self) -> bool:
        return bool(self.units) or self.standalone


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
    name an operation without running it."""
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


def distinctive(index: SourceIndex, path: Path) -> set[str]:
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


def entry_files(root: Path, path: str) -> list[str]:
    """The production files defining a Rust entry point: in its crate, the files defining a public
    function of its name, narrowed to those implementing its owner type when it has one, else to
    those whose module its path names."""
    index = source_index(root)
    segments = path.split("::")
    crate, name = segments[0].replace("_", "-"), segments[-1]
    owner = segments[-2] if len(segments) > 2 and segments[-2][:1].isupper() else ""
    candidates = [file for file, names in index.functions.items()
                  if name in names and crate_of(root, file) == crate]
    if owner:
        implementing = re.compile(rf"\bimpl\b[^{{;]*\b{re.escape(owner)}\b[^{{;]*\{{")
        narrowed = [file for file in candidates if implementing.search(index.texts[file])]
    else:
        module = "::".join(segments[:-1])
        narrowed = [file for file in candidates if module_of(root, file) == module]
    return sorted(file.relative_to(root).as_posix() for file in (narrowed or candidates))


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
                files = entry_files(root, path)
                segments = path.split("::")
                names = {segments[-1]} | ({segments[-2]} if len(segments) > 2 else set())
            found.append(Surface(
                id=f"entry:{path}", kind="entry", crate=crate, files=files,
                lowers_to=sorted(targets), units=frozenset(units), names=frozenset(names),
            ))
    merged: dict[str, Surface] = {}
    for surface in found + audited_entries(root, manifest, routes, capabilities):
        if surface.id in merged:
            # One path rowed twice (a specialization, or both tables) is one entry point.
            kept = merged[surface.id]
            kept.lowers_to = sorted(set(kept.lowers_to) | set(surface.lowers_to))
            kept.files = sorted(set(kept.files) | set(surface.files))
            kept.units = kept.units | surface.units
        else:
            merged[surface.id] = surface
    return list(merged.values())


STUDY_RESULT = "StudyResult"
STUDY = "study"
_FAMILY_REFERENCE = re.compile(r"\b(?:PlanRoute|ProgramCell)::(\w+)")
_UNIT_CONSTANT = re.compile(r"\bunits_generated::(\w+)")
_UNIT_CONSTANT_DEF = re.compile(r"const (\w+): UnitId =\s*UnitId::new\(\"([^\"]+)\"\)")


_ROUTE_NAME_CONST = re.compile(r"\bconst\s+\w+\s*:\s*&(?:'static\s+)?str\s*=\s*\"(\w+)\"\s*;")
_FN_NAME = re.compile(r"\bfn\s+(\w+)")
# How many hops through callers an audited item is followed to the code that names its route.
CALLER_HOPS = 4


# A module constant aliasing a cell (`const STACKED_CELL: ProgramCell = ProgramCell::X;`), named
# by that alias where the code publishes, possibly from a child module that imports it.
_CELL_ALIAS = re.compile(
    r"\bconst\s+([A-Z][A-Z0-9_]*)\s*:\s*[\w:]*\b(?:PlanRoute|ProgramCell)\s*=\s*[\w:]*\b(?:PlanRoute|ProgramCell)::(\w+)\s*;")
_CELL_ALIASES: dict[str, set[str]] = {}


def _load_cell_aliases(root: Path) -> None:
    """Every cell alias of the production code, by alias name (one name may alias several
    cells in different modules; each is a target the alias may name)."""
    if _CELL_ALIASES:
        return
    for file in production_files(root):
        for alias, cell in _CELL_ALIAS.findall(production_text(file)):
            _CELL_ALIASES.setdefault(alias, set()).add(cell)


def _named_targets(text: str, routes: dict, capabilities: set[str], constants: dict) -> set[str]:
    """The routes and capability units a source text names: a `PlanRoute`/`ProgramCell`
    variant, a cell alias constant, a generated unit constant, or a `&str` constant spelling a
    route name."""
    named = {name for name in _FAMILY_REFERENCE.findall(text) if name in routes}
    if _CELL_ALIASES:
        words = set(re.findall(r"\b[A-Z][A-Z0-9_]*\b", text))
        named |= {cell for alias in words & _CELL_ALIASES.keys()
                  for cell in _CELL_ALIASES[alias] if cell in routes}
    named |= {constants[name] for name in _UNIT_CONSTANT.findall(text) if constants.get(name) in capabilities}
    named |= {name for name in _ROUTE_NAME_CONST.findall(text) if name in routes}
    return named


_CRATE_REFERENCE = re.compile(r"\b(antecedent(?:_[a-z_]+)?)\s*::")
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


def _callee_targets(root: Path, path: str, source: Path, routes: dict, capabilities: set[str],
                    constants: dict) -> set[str]:
    """The routes of the code an item runs. The item's function is read in its own file; each
    function it calls whose name is defined once is read in turn, up to CALLER_HOPS deep, and
    the first body that names a route ends the descent. Only when no body names one does a
    called function in another file contribute the routes its file names."""
    _, _, spans = _call_index(root)
    defined: dict[str, list[tuple[Path, int, int]]] = defaultdict(list)
    for file, fns in spans.items():
        for start, stop, fn_name in fns:
            defined[fn_name].append((file, start, stop))
    name = path.split("::")[-1]
    for by_file in (False, True):
        frontier = [(source, start, stop) for file, start, stop in defined.get(name, []) if file == source]
        seen: set[tuple[Path, int]] = set()
        for _ in range(CALLER_HOPS):
            found: set[str] = set()
            following = []
            for file, start, stop in frontier:
                if (file, start) in seen:
                    continue
                seen.add((file, start))
                body = production_text(file)[start:stop]
                for callee in {m.group(1) for m in _CALL.finditer(body)} - {name}:
                    if len(defined.get(callee, ())) != 1:
                        continue
                    where, begin, end = defined[callee][0]
                    text = production_text(where)
                    named = _named_targets(text[begin:end], routes, capabilities, constants)
                    if not named and by_file and where != file:
                        named = _named_targets(text, routes, capabilities, constants)
                    if named:
                        found |= named
                    else:
                        following.append((where, begin, end))
            if found:
                return found
            frontier = following
            if not frontier:
                break
    return set()


def audited_entries(root: Path, manifest: dict, routes: dict, capabilities: set[str]) -> list[Surface]:
    """The computing and forwarding rows of the Rust publication audit (`[[rust_result]]`).

    A row on the study path (it returns a StudyResult, or its type has a method that does)
    reaches every unit the study compiler lowers: the matrix cells, their constructions and the
    graphless rows. Any other row reaches the routes and unit constants its source names; when
    its source names none, the routes of the code that calls it (`_caller_targets`); a forwarded
    row also reaches the units of the audited rows its witness calls. A row whose function
    returns no result type (only a refusal or nothing) is not an entry point."""
    import gate_compiled_path

    _load_cell_aliases(root)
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
        names = {segments[-1]} | ({owner} if owner else set())
        owner_path, _, _ = path.rpartition("::")
        if "<" in owner_path:
            owner_type, _, specialization = owner_path.partition("<")
            names = {segments[-1], owner_type.rsplit("::", 1)[-1],
                     *re.findall(r"\b[A-Z]\w*\b", specialization)}
        found.append(Surface(
            id=f"entry:{path}", kind="entry", crate=segments[0].replace("_", "-"),
            files=[row["source"]], lowers_to=targets, units=frozenset(units),
            names=frozenset(names), standalone=bool(row.get("standalone")),
            reason=row.get("standalone", ""),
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
        if not named:
            named = _callee_targets(root, path, root / sources[path], routes, capabilities, constants)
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
    for paths in kinds.values():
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
    attach only to an entry point or format whose own code it is."""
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


def exercises(root: Path, text: str, surface: Surface, files: set[Path]) -> bool:
    """Whether a fuzz target or case source enters a surface directly: it calls the entry point
    (`_calls`); or, for a format or boundary, it calls the module or its decoder, or enters a
    production file that is the surface's own (a type it builds or a public function it calls is
    defined there)."""
    if _calls(text, surface):
        return True
    if surface.kind == "entry":
        return False
    return not {root / rel for rel in surface.files}.isdisjoint(files)


def attach(root: Path, surfaces: list[Surface], campaign: dict) -> None:
    """Attach evidence directly: a fuzz target or case to the surfaces its source enters, and a
    mutation to the surfaces whose own code it is planted in (`exercises`, `Surface.files`).
    Nothing is attached through a caller, a callee or a case that catches a mutation elsewhere."""
    targets = fuzz_targets(root)
    cases = {case["id"]: case_text(root, case) for case in campaign.get("cases", [])}
    files = {name: entered(root, text) for name, text in {**targets, **cases}.items() if text}
    for surface in surfaces:
        for target, text in targets.items():
            if exercises(root, text, surface, files[target]):
                surface.fuzz.append(target)
        for case_id, text in cases.items():
            if text and exercises(root, text, surface, files[case_id]):
                surface.cases.append(case_id)
    boundaries = {surface.crate: surface for surface in surfaces if surface.kind == "boundary"}
    for mutation in campaign.get("mutations", []):
        owners = [surface for surface in surfaces if mutation["file"] in surface.files]
        if not owners:
            # Planted in an identity site: a module that only encodes or orders an identity,
            # which is no surface's own input-handling code. It belongs to the boundary of the
            # crate it is planted in, whose record binds the mutated file.
            parts = PurePosixPath(mutation["file"]).parts
            crate = parts[1] if len(parts) > 2 and parts[0] == "crates" else None
            owners = [boundaries[crate]] if crate in boundaries else []
        for surface in owners:
            surface.mutations.append(mutation["id"])
    for surface in surfaces:
        surface.fuzz.sort()
        surface.cases.sort()
        surface.mutations.sort()


def entry_id(lowers_to: list[str]) -> str:
    """An entry surface's id, from the routes and units its entry points lower to: the route when
    there is one, else the first route, how many more, and a digest of the whole set."""
    if not lowers_to:
        return "entry:none"
    if len(lowers_to) == 1:
        return f"entry:{lowers_to[0]}"
    digest = hashlib.sha256("\n".join(lowers_to).encode("utf-8")).hexdigest()[:10]
    return f"entry:{lowers_to[0]}+{len(lowers_to) - 1}~{digest}"


def _union(surfaces: list[Surface], name: str) -> list[str]:
    return sorted({value for surface in surfaces for value in getattr(surface, name)})


def group_entries(points: list[Surface]) -> list[Surface]:
    """One entry surface per distinct set of routes and units the entry points lower to. It lists
    its entry points (facade and Python) and carries the union of their evidence. Reviewed
    standalone Rust computations retain individual surfaces so each owes its own evidence."""
    groups: dict[tuple[str, ...], list[Surface]] = defaultdict(list)
    found = []
    for point in points:
        if point.standalone:
            if point.units or point.lowers_to:
                raise ValueError(f"{point.id}: standalone entry reaches compiled routes")
            point.members = [point.id.removeprefix("entry:")]
            point.crates = [point.crate]
            found.append(point)
        else:
            groups[tuple(sorted(set(point.lowers_to)))].append(point)
    for key, members in groups.items():
        crates = sorted({member.crate for member in members})
        found.append(Surface(
            id=entry_id(list(key)), kind="entry", crate=crates[0], crates=crates,
            files=_union(members, "files"), lowers_to=list(key),
            units=frozenset(unit for member in members for unit in member.units),
            fuzz=_union(members, "fuzz"), cases=_union(members, "cases"),
            mutations=_union(members, "mutations"),
            members=sorted(member.id.removeprefix("entry:") for member in members),
        ))
    return found


@cache
def unit_crates(root: Path) -> dict[tuple[str, str], frozenset]:
    """Unit -> the crates its compiled code lives in: the facade, which compiles every program,
    and the crates the facade source that names the unit's route or capability calls into."""
    routes, capabilities = route_units(root)
    generated = (root / "crates/antecedent/src/support/units_generated.rs").read_text(encoding="utf-8")
    constants = dict(_UNIT_CONSTANT_DEF.findall(generated))
    crates = {name.replace("-", "_"): name for name in
              {path.relative_to(root).parts[1] for path in production_files(root)}}
    by_target: dict[str, set[str]] = defaultdict(set)
    for path in production_files(root):
        if crate_of(root, path) != UNIT_CRATE:
            continue
        text = production_text(path)
        named = _named_targets(text, routes, capabilities, constants)
        if named:
            called = {crates[m] for m in _CRATE_REFERENCE.findall(text) if m in crates}
            for target in named:
                by_target[target] |= called
    found: dict[tuple[str, str], set[str]] = defaultdict(lambda: {UNIT_CRATE})
    for route, units in routes.items():
        for unit in units:
            found[unit] |= by_target.get(route, set())
    for capability in capabilities:
        found[("capability", capability)] |= by_target.get(capability, set())
    return {unit: frozenset(names) for unit, names in found.items()}


def group_boundaries(root: Path, modules: list[Surface]) -> list[Surface]:
    """One boundary surface per production crate, listing its modules. It reaches the units whose
    compiled code lives in its crate or the crates it depends on, never every unit: a defect in a
    crate reaches only units that run its code or the code it runs."""
    from evidence_fingerprint import closure, load_metadata, workspace_graph

    graph = workspace_graph(load_metadata(root), root)
    located = unit_crates(root)
    groups: dict[str, list[Surface]] = defaultdict(list)
    for module in modules:
        groups[module.crate].append(module)
    found = []
    for crate, members in sorted(groups.items()):
        below = set(closure(graph, crate, with_dev=False))
        found.append(Surface(
            id=f"boundary:{crate}", kind="boundary", crate=crate, files=_union(members, "files"),
            units=frozenset(unit for unit, lives in located.items() if lives & below),
            fuzz=_union(members, "fuzz"), cases=_union(members, "cases"),
            mutations=_union(members, "mutations"),
            members=sorted(member.id.removeprefix("boundary:") for member in members),
        ))
    return found


def derive(root: Path = REPO_ROOT) -> list[Surface]:
    """Every surface element, the units reachable through it and the evidence that reaches it.

    Evidence is attached to each entry point and boundary module, then the elements are formed:
    one entry surface per distinct set of routes its entry points lower to, one format surface
    per manifest kind, one boundary surface per production crate."""
    campaign = load_toml(root / CAMPAIGN)
    points = entries(root)
    kinds = formats(root, points)
    modules = boundaries(root, campaign)
    attach(root, points + kinds + modules, campaign)
    found = group_entries(points) + kinds + group_boundaries(root, modules)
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
        "# One [[surface]] per surface element: the entry points lowering to one set of",
        "# routes (entry_points), an artifact format, or the operation boundary of a production crate",
        "# (modules). lowers_to: the routes or units an entry surface lowers to, or the entry points",
        "# whose results a format carries. units: how many units are reachable through it (the",
        "# relation itself is computed on every run, never stored). fuzz, cases, mutations: the fuzz",
        "# targets, adversarial cases and mutations attached to it.",
    ]
    for surface in surfaces:
        out += [
            "",
            "[[surface]]",
            f"id = {json.dumps(surface.id)}",
            f"kind = {json.dumps(surface.kind)}",
            f"crate = {json.dumps(surface.crate)}",
        ]
        if surface.members:
            out.append(f"{'entry_points' if surface.kind == 'entry' else 'modules'} = "
                       f"{_toml_list(surface.members)}")
        if surface.files:
            out.append(f"files = {_toml_list(surface.files)}")
        if surface.lowers_to:
            out.append(f"lowers_to = {_toml_list(surface.lowers_to)}")
        out.append(f"units = {len(surface.units)}")
        if surface.standalone:
            out.append("standalone = true")
        if surface.reason:
            out.append(f"no_unit = {json.dumps(surface.reason)}")
        for name in ("fuzz", "cases", "mutations"):
            values = getattr(surface, name)
            if values:
                out.append(f"{name} = {_toml_list(values)}")
    return "\n".join(out) + "\n"


# -- records and standing ----------------------------------------------------------------------


def load_records(root: Path) -> dict:
    path = root / RECORDS
    data = load_toml(path) if path.is_file() else {}
    return {
        "record": data.get("record", []),
        "reason": data.get("reason", []),
        # The retired one-row-per-link table, read only so `migrate` can convert it and `check`
        # can refuse a file that still holds it.
        "legacy_carry": data.get("carry", []),
    }


_INCLUDED = re.compile(r"#\[path\s*=\s*\"([^\"]+)\"\]|include_(?:str|bytes)!\(\s*\"([^\"]+)\"")


def _with_includes(root: Path, files: list[Path]) -> list[Path]:
    """`files` and the files they pull in by `#[path]` or `include_str!`/`include_bytes!`."""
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
                if included.is_relative_to(root.resolve()):
                    todo.append(included)
    return seen


class Fingerprints:
    """The fingerprint of a surface's record: its input-handling code and the evidence it ran.

    It binds the surface's own files (the entry points' defining files, the format's sealing
    and decoding files, the boundary's module files), the fuzz harnesses or the case
    declarations and test sources, and the mutation declarations (each mutated file is the
    surface's own). It binds no dependency closure and none of the units reachable through the
    surface: the record exists so that a change to the code it tests prompts a re-run, and a
    change to an estimator or other unit code leaves it current."""

    def __init__(self, root: Path):
        from evidence_fingerprint import file_digest

        self.root = root
        self.digest = file_digest
        campaign = load_toml(root / CAMPAIGN)
        self.cases = {case["id"]: case for case in campaign.get("cases", [])}
        self.mutations = {m["id"]: m for m in campaign.get("mutations", [])}

    def _files(self, paths) -> dict[str, str]:
        """Digests of `paths`, less the files an assurance step writes from records or runs
        (`derived_outputs.ASSURANCE_OUTPUTS`, this module's standing among them)."""
        from derived_outputs import unbound

        root = self.root.resolve()
        files = {path.resolve().relative_to(root).as_posix(): path for path in sorted(set(paths))}
        return {rel: self.digest(path, self.root) for rel, path in files.items() if not unbound(rel)}

    def parts(self, surface: Surface, evidence: str) -> dict:
        root = self.root
        parts = {
            "surface": surface.id,
            "evidence": evidence,
            "code": self._files(root / rel for rel in surface.files),
        }
        if evidence == "fuzz":
            harnesses = [root / FUZZ_DIR / "fuzz_targets" / f"{target}.rs" for target in surface.fuzz]
            parts["targets"] = surface.fuzz
            parts["sources"] = self._files(_with_includes(root, harnesses))
        else:
            import adversarial

            cases = [self.cases[case] for case in surface.cases if case in self.cases]
            mutations = [self.mutations[m] for m in surface.mutations if m in self.mutations]
            sources = [path for case in cases
                       for path in adversarial._case_files(root, case["runner"], case["test"])]
            if any(case["runner"] == "rust" for case in cases):
                sources += sorted((root / "assurance/adversarial/tests/common").glob("*.rs"))
            sources += [root / mutation["file"] for mutation in mutations]
            parts["cases"] = cases
            parts["mutations"] = mutations
            parts["sources"] = self._files(_with_includes(root, sources))
        return parts

    def of(self, surface: Surface, evidence: str) -> str:
        payload = json.dumps(self.parts(surface, evidence), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _detections_current(surface: Surface, record: dict, campaign: dict) -> bool:
    """A carried or fingerprint-current record must document every mutation and required marker."""
    import adversarial

    mutations = {mutation["id"]: mutation for mutation in campaign.get("mutations", [])}
    ran = record.get("ran") or {}
    if isinstance(ran, str):
        try:
            ran = json.loads(ran)
        except json.JSONDecodeError:
            ran = {}
    if not isinstance(ran, dict) or not isinstance(ran.get("detected_by", {}), dict):
        return False
    detections = ran.get("detected_by", {})
    for mid in surface.mutations:
        mutation = mutations.get(mid)
        if mutation is None:
            return False
        if not adversarial.valid_detection(campaign, mutation, detections.get(mid)):
            return False
    return True


def standing(root: Path, surfaces: list[Surface], records: dict | None = None) -> dict[str, dict[str, str]]:
    """Surface id -> {evidence: current | flagged | owed | reason}. Surfaces outside the closure
    owe nothing and are left out. Fingerprints are computed only where a record exists."""
    records = load_records(root) if records is None else records
    stored = {(row["surface"], row["evidence"]): row for row in records["record"]}
    reasons = {(row["surface"], row["evidence"]) for row in records["reason"]}
    fingerprints: Fingerprints | None = None
    campaign = None
    states: dict[str, dict[str, str]] = {}
    for surface in surfaces:
        if not surface.in_closure:
            continue
        state = {}
        for evidence in EVIDENCE:
            key = (surface.id, evidence)
            if key in stored:
                fingerprints = fingerprints or Fingerprints(root)
                current = fingerprints.of(surface, evidence)
                recorded = stored[key].get("fingerprint")
                span = stored[key].get("carry")
                carried = (valid_span(span) and span["from_fingerprint"] == recorded
                           and span["to_fingerprint"] == current)
                valid = recorded == current or carried
                if valid and evidence == "adversarial" and surface.mutations:
                    import adversarial

                    if campaign is None:
                        campaign = adversarial.load(root)
                    valid = _detections_current(surface, stored[key], campaign)
                state[evidence] = "current" if valid else "flagged"
            elif key in reasons:
                state[evidence] = "reason"
            else:
                state[evidence] = "owed"
        states[surface.id] = state
    return states


def missing(state: dict[str, str]) -> list[str]:
    return [f"{evidence} {value}" for evidence, value in state.items() if value in ("owed", "flagged")]


def _rust(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


_HEADER = [
    "// Generated by scripts/surfaces.py from the surfaces and their records. Do not edit.",
    f"// Regenerate: {REGENERATE}",
    "",
]


def render_formats(surfaces: list[Surface], states: dict[str, dict[str, str]]) -> str:
    """The release standing of the artifact formats, as a Rust constant."""
    out = [*_HEADER, "const FORMATS: &[FormatStanding] = &["]
    for surface in surfaces:
        if surface.kind != "format" or surface.id not in states:
            continue
        lacking = missing(states[surface.id])
        if lacking:
            kind = surface.id.removeprefix("format:")
            items = ", ".join(_rust(f"surface {surface.id}: {item}") for item in lacking)
            out.append(f"    FormatStanding {{ kind: {_rust(kind)}, surface: {_rust(surface.id)}, missing: &[{items}] }},")
    out.append("];")
    return "\n".join(out) + "\n"


def render_entries(surfaces: list[Surface], states: dict[str, dict[str, str]]) -> str:
    """The units entry points with records not current reach, as Rust constants."""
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
                f"surface records not current for {len(key)} entry surface(s) reaching this unit: "
                f"{named}{more} (python3 scripts/surfaces.py report --owed)")
        rows.append((f"{unit[0]}:{unit[1]}", groups[key]))
    out = [*_HEADER, "const ENTRY_GROUPS: &[&str] = &["]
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
    fresh &= _compare_or_write(root, FORMATS_RS, render_formats(surfaces, states), write)
    fresh &= _compare_or_write(root, ENTRIES_RS, render_entries(surfaces, states), write)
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


def check(root: Path = REPO_ROOT) -> int:
    """Generated files current; every surface in the closure has current records or a reason."""
    from _source_cache import verified_source_snapshot

    with verified_source_snapshot():
        surfaces = derive(root)
        states = standing(root, surfaces)
        status = 0
        status |= not _compare_or_write(root, GENERATED, render_generated(surfaces), False)
        status |= not _compare_or_write(root, FORMATS_RS, render_formats(surfaces, states), False)
        status |= not _compare_or_write(root, ENTRIES_RS, render_entries(surfaces, states), False)
        records = load_records(root)
        known = {surface.id for surface in surfaces}
        if records["legacy_carry"]:
            print("surfaces: assurance/surfaces/records.toml holds [[carry]] rows; convert them with "
                  "python3 scripts/surfaces.py migrate --write", file=sys.stderr)
            status = 1
        for table in ("record", "reason"):
            for row in records[table]:
                if row.get("surface") not in known or row.get("evidence") not in EVIDENCE:
                    print(f"surfaces: {table} for {row.get('surface')} ({row.get('evidence')}) names no "
                          "surface element or kind of evidence", file=sys.stderr)
                    status = 1
        for row in records["record"]:
            span = row.get("carry")
            if span is not None and not (
                    valid_span(span) and span["from_fingerprint"] == row.get("fingerprint")
                    and span.get("from_commit", row.get("commit")) == row.get("commit")):
                print(f"surfaces: the carry span of {row['surface']} ({row['evidence']}) does not run "
                      "from the record's own earn", file=sys.stderr)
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
    states = standing(root, surfaces)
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


def _build_fuzz(root: Path, targets: list[str]) -> bool:
    """Build the selected harnesses before starting any parallel runs."""
    return subprocess.run(["bash", "scripts/fuzz.sh", "build", *targets], cwd=root).returncode == 0


def _run_fuzz_target(root: Path, target: str, seconds: int, log: Path) -> bool:
    with log.open("w", encoding="utf-8") as out:
        return subprocess.run(["bash", "scripts/fuzz.sh", "run", str(seconds), target], cwd=root,
                              stdout=out, stderr=subprocess.STDOUT).returncode == 0


def default_jobs() -> int:
    return max(1, (os.cpu_count() or 1) - 1)


def run_fuzz_targets(root: Path, targets: set[str], seconds: int, jobs: int,
                     interval: float = 60.0) -> dict[str, bool]:
    """Run each target once, `jobs` at a time after one build; target -> passed. Each run's
    output goes to its own log; a failed run's log is named."""
    if not targets:
        return {}
    ordered = sorted(targets)
    if not _build_fuzz(root, ordered):
        print("surfaces: the fuzz targets did not build", file=sys.stderr)
        return dict.fromkeys(targets, False)
    logs = Path(tempfile.mkdtemp(prefix="antecedent-fuzz-"))
    running: set[str] = set()
    results: dict[str, bool] = {}
    lock = threading.Lock()
    stop = threading.Event()
    started = time.monotonic()

    def line() -> str:
        with lock:
            elapsed = int(time.monotonic() - started)
            return (f"surfaces: fuzz targets {len(results)}/{len(ordered)} done, running "
                    f"{', '.join(sorted(running)) or 'none'}; elapsed "
                    f"{elapsed // 3600}:{elapsed // 60 % 60:02}:{elapsed % 60:02}")

    def report() -> None:
        while not stop.wait(interval):
            print(line(), flush=True)

    def one(target: str) -> None:
        with lock:
            running.add(target)
        log = logs / f"{target}.log"
        try:
            passed = _run_fuzz_target(root, target, seconds, log)
        except OSError as error:
            print(f"surfaces: fuzz target {target} could not run: {error}", file=sys.stderr)
            passed = False
        with lock:
            running.discard(target)
            results[target] = passed
        if not passed:
            print(f"surfaces: fuzz target {target} failed; its output is in {log}", file=sys.stderr)

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(jobs, len(ordered)))) as pool:
            list(pool.map(one, ordered))
    finally:
        stop.set()
        reporter.join()
    print(line(), flush=True)
    print(f"surfaces: fuzz logs are in {logs}")
    return results


def _fuzz_outcomes(root: Path, selected: list[Surface], seconds: int, jobs: int) -> dict[str, dict | None]:
    """Surface id -> the fuzz record's `ran`, or `None` when a target it names failed."""
    for surface in selected:
        if not surface.fuzz:
            print(f"surfaces: {surface.id} has no fuzz target; write one or state a [[reason]]",
                  file=sys.stderr)
    passed = run_fuzz_targets(root, {t for s in selected for t in s.fuzz}, seconds, jobs)
    outcomes: dict[str, dict | None] = {}
    for surface in selected:
        failed = [target for target in surface.fuzz if not passed.get(target)]
        if not surface.fuzz or failed:
            if failed:
                print(f"surfaces: {surface.id} not recorded: fuzz target(s) {failed} failed",
                      file=sys.stderr)
            outcomes[surface.id] = None
        else:
            outcomes[surface.id] = {"targets": surface.fuzz, "seconds": seconds, "outcome": "no crash"}
    return outcomes


def _adversarial_outcomes(root: Path, selected: list[Surface], workers: int, base: Path | None,
                          keep: bool) -> dict[str, dict | None]:
    """Surface id -> the adversarial record's `ran`, or `None` when a case did not pass or a
    mutation was not detected."""
    import adversarial

    for surface in selected:
        if not surface.cases:
            print(f"surfaces: {surface.id} has no adversarial case; write one or state a [[reason]]",
                  file=sys.stderr)
    with_cases = [surface for surface in selected if surface.cases]
    if not with_cases:
        return dict.fromkeys((surface.id for surface in selected), None)
    campaign = load_toml(root / CAMPAIGN)
    try:
        outcomes, results = adversarial.run_campaign(
            root, campaign, {c for s in with_cases for c in s.cases},
            {m for s in with_cases for m in s.mutations}, workers=workers, base=base, keep=keep)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"surfaces: the adversarial campaign did not run: {error}", file=sys.stderr)
        return dict.fromkeys((surface.id for surface in selected), None)
    ran = {surface.id: None for surface in selected}
    for surface in with_cases:
        ran[surface.id] = adversarial.surface_outcome(set(surface.cases), set(surface.mutations),
                                                      outcomes, results, surface.id)
    return ran


def _write_records(root: Path, rows: list[dict]) -> None:
    """Replace the records of `rows`' (surface, evidence) pairs and write the file once."""
    path = root / RECORDS
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    records = load_records(root)
    replaced = {(row["surface"], row["evidence"]) for row in rows}
    kept = [r for r in records["record"] if (r["surface"], r["evidence"]) not in replaced] + rows
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    path.write_text(render_records(header, kept, records["reason"]), encoding="utf-8")


def render_records(header: str, record_rows: list[dict], reason_rows: list[dict]) -> str:
    """The records file: records (each with its one inline carry span, last), then reasons."""
    body = []
    for table, entries in (("record", record_rows), ("reason", reason_rows)):
        for entry in sorted(entries, key=lambda r: (r["surface"], r["evidence"])):
            body.append(f"\n[[{table}]]")
            for key, value in entry.items():
                if key != "carry":
                    body.append(f"{key} = {json.dumps(value, sort_keys=True)}")
            if entry.get("carry"):
                body.append(f"carry = {render_span(entry['carry'])}")
    return header + "\n".join(body) + "\n"


def _clean_head(root: Path) -> str | None:
    """HEAD when the tracked tree is clean, else `None`."""
    if _git(root, "status", "--porcelain", "--untracked-files=no"):
        return None
    return _git(root, "rev-parse", "HEAD")


def earn(root: Path, surface_ids: list[str], evidence: list[str], seconds: int,
         all_owed: bool = False, jobs: int | None = None, worktrees: int = 3,
         checkouts: Path | None = None, keep_checkouts: bool = True) -> int:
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
    # A surface whose record of a kind is current (its fingerprint unchanged) is not run again.
    states = standing(root, derived)
    if all_owed:
        selection = {kind: [s for s in derived if states.get(s.id, {}).get(kind) in ("owed", "flagged")]
                     for kind in evidence}
    else:
        named = [surfaces[sid] for sid in dict.fromkeys(surface_ids)]
        selection = {kind: [s for s in named if states.get(s.id, {}).get(kind) != "current"]
                     for kind in evidence}
        for kind in evidence:
            for surface in named:
                if states.get(surface.id, {}).get(kind) == "current":
                    print(f"surfaces: {surface.id} already has a current {kind} record")
    for kind, chosen in selection.items():
        print(f"surfaces: earning {kind} for {len(chosen)} surface element(s)")
    fingerprints = Fingerprints(root)
    before = {(s.id, kind): fingerprints.of(s, kind) for kind, chosen in selection.items() for s in chosen}
    status = 0
    ran: dict[tuple[str, str], dict] = {}
    for kind, chosen in selection.items():
        if not chosen:
            continue
        outcomes = (_fuzz_outcomes(root, chosen, seconds, jobs or default_jobs()) if kind == "fuzz"
                    else _adversarial_outcomes(root, chosen, worktrees, checkouts, keep_checkouts))
        for sid, outcome in outcomes.items():
            if outcome is None:
                status = 1
            else:
                ran[(sid, kind)] = outcome
    if _clean_head(root) != head:
        print("surfaces: the checkout changed or moved while earning; nothing recorded", file=sys.stderr)
        return 2
    after = Fingerprints(root)
    recorded_at = datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat()
    rows = []
    for (sid, kind), outcome in sorted(ran.items()):
        if after.of(surfaces[sid], kind) != before[(sid, kind)]:
            print(f"surfaces: the code changed while {sid} ran; nothing recorded for it", file=sys.stderr)
            status = 1
            continue
        rows.append({
            "surface": sid,
            "evidence": kind,
            "fingerprint": before[(sid, kind)],
            "outcome": hashlib.sha256(json.dumps(outcome, sort_keys=True).encode("utf-8")).hexdigest(),
            "ran": json.dumps(outcome, sort_keys=True),
            "commit": head,
            "recorded_at": recorded_at,
        })
    if rows:
        _write_records(root, rows)
    for row in rows:
        print(f"surfaces: recorded {row['evidence']} for {row['surface']}")
    print(f"surfaces: recorded {len(rows)} record(s); {len(before) - len(rows)} withheld")
    if rows:
        print(f"surfaces: regenerate the standing with {REGENERATE}")
    return status


# -- carrying and migration --------------------------------------------------------------------


def _author() -> str:
    for key in ("user.email", "user.name"):
        done = subprocess.run(["git", "config", key], capture_output=True, text=True)
        if done.stdout.strip():
            return done.stdout.strip()
    return ""


def bound_files(parts: dict) -> list[str]:
    """The files a record binds, as repo-relative paths."""
    return sorted(set(parts.get("code", {})) | set(parts.get("sources", {})))


def changed_since(root: Path, commit: str | None, files: list[str]) -> list[str] | None:
    """The bound files that differ from `commit` (None when git does not know the commit)."""
    if not commit:
        return None
    known = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=root, capture_output=True)
    if known.returncode:
        return None
    done = subprocess.run(["git", "diff", "--name-only", commit, "--", *files], cwd=root,
                          capture_output=True, text=True)
    deleted = [rel for rel in files if not (root / rel).exists()]
    return sorted(set(done.stdout.split()) | set(deleted)) if done.returncode == 0 else None


def _flagged(root: Path, surfaces: list[Surface], states: dict, wanted: list[str] | None,
             kinds: list[str]) -> list[tuple[Surface, str, dict]]:
    stored = {(row["surface"], row["evidence"]): row for row in load_records(root)["record"]}
    by_id = {surface.id: surface for surface in surfaces}
    return [(by_id[sid], kind, stored[(sid, kind)]) for sid in sorted(states) if wanted is None or sid in wanted
            for kind in kinds if states[sid].get(kind) == "flagged" and (sid, kind) in stored]


def carry(root: Path, surface_ids: list[str], evidence: list[str], reason: str, author: str,
          plan: bool = False) -> int:
    """Carry flagged records forward by a written judgment, or list them (`plan`)."""
    surfaces = derive(root)
    unknown = [sid for sid in surface_ids if sid not in {surface.id for surface in surfaces}]
    if unknown:
        print(f"surfaces: unknown surface element(s): {unknown}", file=sys.stderr)
        return 2
    if not plan and (not surface_ids or not reason.strip() or not author.strip()):
        print("surfaces: a carry names --surface, a --reason and an author", file=sys.stderr)
        return 2
    states = standing(root, surfaces)
    chosen = _flagged(root, surfaces, states, surface_ids or None, evidence)
    fingerprints = Fingerprints(root)
    head = _git(root, "rev-parse", "HEAD")
    if not plan:
        dirty = [line for line in _git(root, "status", "--porcelain", "--untracked-files=no").splitlines()
                 if line[3:] != RECORDS.as_posix()]
        if dirty:
            print("surfaces: a carry binds the committed code; commit or stash first", file=sys.stderr)
            return 2
        for sid in surface_ids:
            for kind in evidence:
                if states.get(sid, {}).get(kind) != "flagged":
                    print(f"surfaces: {sid} ({kind}) is {states.get(sid, {}).get(kind, 'outside the closure')}, "
                          "not flagged; nothing to carry", file=sys.stderr)
    updated = []
    for surface, kind, row in chosen:
        parts = fingerprints.parts(surface, kind)
        changed = changed_since(root, row.get("commit"), bound_files(parts))
        if plan:
            shown = "unknown (earn commit not in git)" if changed is None else (
                ", ".join(changed) if changed else "none (a bound declaration changed)")
            print(f"{surface.id} ({kind}): earned at {str(row.get('commit'))[:10]}; changed: {shown}")
            continue
        current = fingerprints.of(surface, kind)
        updated.append({**row, "carry": make_span(
            "judgment", row["fingerprint"], current, reason.strip(), author.strip(),
            from_commit=row.get("commit"), to_commit=head, input_scope="manifest", covers=changed or None)})
        print(f"surfaces: carried {kind} for {surface.id}")
    if plan:
        print(f"surfaces: {len(chosen)} flagged record(s)")
    elif updated:
        _write_records(root, updated)
        print(f"surfaces: regenerate the standing with {REGENERATE}")
    return 0 if plan or updated else 1


def collapse_carries(rows: list[dict], recorded: str, current: str) -> list[dict]:
    """The links of one record's earlier `[[carry]]` rows that matter: a path of rows from the
    record's earn to the current fingerprint when there is one, else the last row leaving the
    earn. No row leaving the earn, or a record already current by fingerprint, keeps nothing."""
    if recorded == current:
        return []
    leaving: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        leaving[row.get("from_fingerprint")].append(row)
    path: dict[str, list[dict]] = {recorded: []}
    queue = [recorded]
    while queue:
        at = queue.pop(0)
        for row in leaving[at]:
            end = row.get("to_fingerprint")
            if end not in path:
                path[end] = path[at] + [row]
                queue.append(end)
    if current in path:
        return path[current]
    return leaving[recorded][-1:]


def migrate(root: Path, write: bool) -> int:
    """Convert the `[[carry]]` rows to one span per record; no record's standing changes."""
    records = load_records(root)
    rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in records["legacy_carry"]:
        rows[(row["surface"], row["evidence"])].append(row)
    surfaces = {surface.id: surface for surface in derive(root)}
    fingerprints = Fingerprints(root)
    chains = {}
    for row in records["record"]:
        key = (row["surface"], row["evidence"])
        if key in rows and row["surface"] in surfaces:
            current = fingerprints.of(surfaces[row["surface"]], row["evidence"])
            chains[key] = collapse_carries(rows[key], row["fingerprint"], current)
    ends = {chain[-1]["to_fingerprint"] for chain in chains.values() if chain}
    commits = introduced_commits(root, RECORDS.as_posix(), ends)
    migrated = []
    for row in records["record"]:
        chain = chains.get((row["surface"], row["evidence"]))
        if chain:
            span = collapse(chain, row["fingerprint"], row.get("commit"), commits.get(chain[-1]["to_fingerprint"]))
            migrated.append({**{k: v for k, v in row.items() if k != "carry"}, "carry": span})
        else:
            migrated.append(row)
    spans = sum(1 for row in migrated if row.get("carry"))
    joined = sum(1 for chain in chains.values() if len(chain) > 1)
    kept = sum(len(chain) for chain in chains.values())
    print(f"surfaces: {len(records['legacy_carry'])} [[carry]] row(s) over {len(rows)} record(s); "
          f"{spans} span(s) kept ({joined} joined from a chain); {len(records['legacy_carry']) - kept} "
          "row(s) dropped (links from a superseded earn, or of a record already current by fingerprint)")
    if write:
        path = root / RECORDS
        header = "".join(line + "\n" for line in path.read_text(encoding="utf-8").splitlines()
                         if line.startswith("#"))
        path.write_text(render_records(header, migrated, records["reason"]), encoding="utf-8")
        print(f"surfaces: wrote {RECORDS}")
    else:
        print("surfaces: nothing written (dry run)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--write", action="store_true")
    sub.add_parser("check")
    rep = sub.add_parser("report")
    rep.add_argument("--owed", action="store_true")
    car = sub.add_parser("carry", help="carry flagged records forward by a written judgment")
    car.add_argument("--surface", action="append", default=[], metavar="ID")
    car.add_argument("--evidence", choices=EVIDENCE, action="append")
    car.add_argument("--reason", default="", help="why the change leaves the record standing")
    car.add_argument("--author", default=None, help="default: git config user.email")
    car.add_argument("--plan", action="store_true",
                     help="list flagged records with the bound files that changed; writes nothing")
    mig = sub.add_parser("migrate", help="convert [[carry]] rows to one span per record")
    mode = mig.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--write", action="store_true")
    ern = sub.add_parser("earn")
    ern.add_argument("surfaces", nargs="*")
    ern.add_argument("--all", action="store_true",
                     help="every surface in the closure whose records are owed or flagged")
    ern.add_argument("--evidence", choices=EVIDENCE, action="append")
    ern.add_argument("--seconds", type=int, default=FUZZ_SECONDS,
                     help=f"seconds each fuzz target runs (default: {FUZZ_SECONDS})")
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
    if args.command == "report":
        return report(owed_only=args.owed)
    if args.command == "carry":
        return carry(REPO_ROOT, args.surface, args.evidence or list(EVIDENCE), args.reason,
                     args.author if args.author is not None else _author(), plan=args.plan)
    if args.command == "migrate":
        return migrate(REPO_ROOT, write=args.write)
    if args.command == "earn" and bool(args.all) == bool(args.surfaces):
        parser.error("earn takes SURFACE ... or --all, not both and not neither")
    return earn(REPO_ROOT, args.surfaces, args.evidence or list(EVIDENCE), args.seconds,
                all_owed=args.all, jobs=args.jobs, worktrees=max(1, args.worktrees),
                checkouts=args.checkouts, keep_checkouts=not args.remove_checkouts)


if __name__ == "__main__":
    sys.exit(main())
