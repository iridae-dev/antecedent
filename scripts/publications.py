"""The result types each compiled route publishes, derived from the publication sites.

A route publishes through one idiom: a body enters a family or gates a program, which names
the route (`ProgramCell::X`, `PlanRoute::X` or a `units_generated::` unit constant), and hands
its result to `publication.finish(..)` (or `publication.returned_interval(..)`). The result
type a route publishes is the type the publishing function returns: its `Ok` type, with `Self`
read as the type of the enclosing `impl`. A publishing function generic in its result (a
helper that takes the computation as a closure) publishes what each caller in the same file
returns, followed until a concrete type is reached. A function returning `StudyResult` is the
study path: it publishes every unit the study compiler lowers.

Nothing here is listed by hand. `publication_types` feeds the artifact-format relation of
scripts/surfaces.py (a format reaches the routes whose published types it carries) and the
result-type seed of scripts/gate_compiled_path.py (a new result type is a candidate as soon as
a route publishes it).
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

import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = "study"
STUDY_RESULT = "StudyResult"
_ROUTE_REFERENCE = re.compile(r"\b(?:PlanRoute|ProgramCell)::(\w+)")
_UNIT_CONSTANT = re.compile(r"\bunits_generated::(\w+)")
_UNIT_CONSTANT_DEF = re.compile(r"const (\w+): UnitId =\s*UnitId::new\(\"([^\"]+)\"\)")
_PUBLISHES = re.compile(r"\bpublication\s*\.\s*(?:finish|returned_interval)\s*\(")
_IMPL = re.compile(r"^\s*impl\b([^{;]*)\{", re.M)
_GENERIC_PARAM = re.compile(r"[<,]\s*([A-Z]\w*)\s*(?=[:,>=])")
_TYPE_WORD = re.compile(r"\b[A-Z]\w*")
# Types any signature names; they carry no result.
_CARRIERS = frozenset({
    "Result", "Option", "Vec", "Box", "Arc", "Rc", "String", "Self", "Cow", "BTreeMap", "HashMap",
    "BTreeSet", "HashSet", "Iterator", "IntoIterator", "Ok", "Err", "Some", "None", "PhantomData",
    "ExecutionContext", "NotSupported", "Send", "Sync", "Sized", "Fn", "FnOnce", "FnMut",
})
UNIT_CONSTANTS = "crates/antecedent/src/support/units_generated.rs"


def result_words(text: str, generics: frozenset[str] = frozenset()) -> set[str]:
    """The type names a return type spells that may carry a result: no carrier, error, refusal,
    generic parameter, trait of an `impl`/`dyn` type or associated type."""
    text = re.sub(r"\b(?:impl|dyn)\s+[\w:]+|\b\w+\s*=|\bSelf\s*::\s*\w+", " ", text)
    return {
        word for word in _TYPE_WORD.findall(text)
        if word not in _CARRIERS and word not in generics and len(word) > 2
        and not word.endswith(("Error", "Refusal"))
    }


# Wrappers a returned value passes through: the value is what they hold. `Result` holds its
# `Ok` type only; a map holds its values.
_HOLDING = {
    "Result": slice(0, 1), "Option": slice(None), "Vec": slice(None), "VecDeque": slice(None),
    "Box": slice(None), "Arc": slice(None), "Rc": slice(None), "Cow": slice(None),
    "BTreeSet": slice(None), "HashSet": slice(None), "BTreeMap": slice(1, None),
    "HashMap": slice(1, None), "IndexMap": slice(1, None), "Cell": slice(None),
    "RefCell": slice(None), "Mutex": slice(None), "RwLock": slice(None),
}
_NEVER_HELD = frozenset({"Self", "String", "ExecutionContext", "PhantomData", "NotSupported"})


def _top_level(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char in "<([":
            depth += 1
        elif char in ">)]" and not (char == ">" and text[index - 1:index] == "-"):
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _without_impl_generics(header: str) -> str:
    """`<T: Bound<U>> Owner<T>` -> `Owner<T>`."""
    header = header.strip()
    if not header.startswith("<"):
        return header
    depth = 0
    for index, char in enumerate(header):
        depth += {"<": 1, ">": -1}.get(char, 0)
        if depth == 0:
            return header[index + 1:].strip()
    return header


def held_types(
    text: str,
    generics: frozenset[str] = frozenset(),
    aliases: dict[str, tuple[tuple[str, ...], str]] | None = None,
    *,
    arguments: bool = False,
    borrowed: bool = False,
    spelled: bool = False,
    _behind: bool = False,
    _depth: int = 0,
) -> set[str]:
    """The types a value of type `text` is: the type itself, never its type arguments, seen
    through references, tuples, slices and the wrappers in `_HOLDING` (a `Result` is its `Ok`
    type). `IdentificationEnvelope<Dag>` is an `IdentificationEnvelope`; `Option<&[T]>` is a
    `T`. A type alias is its own name and what its definition is; a generic alias is what its
    definition is with the arguments put in. Errors, refusals, generic parameters and
    `impl`/`dyn` types are not held.

    With `arguments`, a type's arguments count too (`Envelope<Dag>` is both). With
    `borrowed`, only the types reached through a reference that is not `'static`. With
    `spelled`, each type as the text spells it (its path), not its name."""
    def again(part: str, behind: bool) -> set[str]:
        return held_types(part, generics, aliases, arguments=arguments, borrowed=borrowed,
                          spelled=spelled, _behind=behind, _depth=_depth + 1)

    text = text.strip()
    reference = re.match(r"&\s*(?:'(\w+)\s+)?(?:mut\s+)?", text)
    if reference:
        return again(text[reference.end():], _behind or reference.group(1) != "static")
    text = re.sub(r"^(?:\*(?:const|mut)\s+|(?:mut|const)\s+)+", "", text)
    if _depth > 16 or not text or re.match(r"(?:impl|dyn)\b", text):
        return set()
    if text[0] in "([" and text[-1] in ")]":
        inner = _top_level(text[1:-1].split(";")[0] if text[0] == "[" else text[1:-1])
        return set().union(*(again(part, _behind) for part in inner))
    match = re.fullmatch(r"((?:\w+::)*(\w+))\s*(<.*>)?", text, re.S)
    if match is None:
        return set()
    path, name = match.group(1), match.group(2)
    args = [arg for arg in (_top_level(match.group(3)[1:-1]) if match.group(3) else [])
            if not arg.startswith("'") and not re.match(r"\w+\s*=", arg)]
    if name in _HOLDING:
        return set().union(*(again(arg, _behind) for arg in args[_HOLDING[name]]))
    if (name in _NEVER_HELD or name in generics or not name[0].isupper() or len(name) <= 2
            or name.endswith(("Error", "Refusal"))):
        return set()
    found = {path if spelled else name} if _behind or not borrowed else set()
    if arguments:
        found = found.union(*(again(arg, _behind) for arg in args))
    if aliases and name in aliases:
        params, definition = aliases[name]
        if params:
            for param, arg in zip(params, args):
                definition = re.sub(rf"\b{re.escape(param)}\b", arg, definition)
            return again(definition, _behind)
        return found | again(definition, _behind)
    return found


@dataclass
class Publisher:
    path: Path
    name: str
    routes: set[str]
    types: set[str] = field(default_factory=set)
    public: bool = False
    # The return type as spelled, its generic parameters and, when it names `Self`, the
    # type of the enclosing impl: what `held_types` reads.
    returned: str = ""
    generics: frozenset[str] = frozenset()
    self_type: str | None = None

    def held(self, aliases: dict[str, tuple[tuple[str, ...], str]] | None = None) -> set[str]:
        """The types the published value is (`held_types`)."""
        found = held_types(self.returned, self.generics, aliases)
        if self.self_type:
            found |= held_types(self.self_type, frozenset(), aliases)
        return found


def _route_names(root: Path) -> tuple[set[str], dict[str, str]]:
    """Every route the compiler's generated unit tables name, and the unit constants."""
    from surfaces import route_units

    routes, _ = route_units(root)
    constants_file = root / UNIT_CONSTANTS
    constants = dict(_UNIT_CONSTANT_DEF.findall(constants_file.read_text(encoding="utf-8"))) \
        if constants_file.is_file() else {}
    return set(routes), constants


def _named(text: str, routes: set[str], constants: dict[str, str], units: set[str]) -> set[str]:
    named = {name for name in _ROUTE_REFERENCE.findall(text) if name in routes}
    named |= {constants[name] for name in _UNIT_CONSTANT.findall(text) if constants.get(name) in units}
    return named


@cache
def publishers(root: Path = ROOT) -> tuple[Publisher, ...]:
    """Every production function that publishes a route's result, with the concrete types it
    returns (generic publishers resolved through their callers in the same file)."""
    from surfaces import production_files, production_text, route_units
    from test_evidence import rust_items

    generated = root / "assurance/support/generated"
    tables = ("matrix_recipes.toml", "capability_units.toml", "graphless_units.toml",
              "construction_units.toml")
    if not (root / "crates").is_dir() or not all((generated / name).is_file() for name in tables):
        return ()
    routes, constants = _route_names(root)
    _, units = route_units(root)
    found: list[Publisher] = []
    for path in production_files(root):
        text = production_text(path)
        study = re.search(rf"->[^{{;]*\b{STUDY_RESULT}\b", text) is not None
        if not _PUBLISHES.search(text) and not study:
            continue
        file_routes = _named(text, routes, constants, units)
        masked, items = rust_items(path)
        skeleton = masked.skeleton
        impls = [(match.start(), match.group(1)) for match in _IMPL.finditer(skeleton)]
        functions = []
        for item in items:
            if item.kind != "fn":
                continue
            head = skeleton[item.start:item.body[0]]
            body = skeleton[item.body[0]:item.body[1]]
            declared = re.match(r"fn\s+\w+\s*<(.*?)>\s*\(", head, re.S)
            generics = frozenset(_GENERIC_PARAM.findall("<" + declared.group(1) + ">")) if declared else frozenset()
            returned = re.search(r"->\s*(.*)$", head, re.S)
            spelled = re.split(r"\bwhere\b", returned.group(1))[0] if returned else ""
            types = result_words(spelled, generics)
            self_type = None
            if re.search(r"\bSelf\b", spelled):
                owners = [header for start, header in impls if start < item.start]
                if owners:
                    subject = re.split(r"\s+where\b", owners[-1])[0].split(" for ")[-1]
                    types |= result_words(subject)
                    if re.search(r"\bSelf\b(?!\s*::)", spelled):
                        self_type = _without_impl_generics(subject)
            held = (spelled, generics, self_type)
            line = skeleton[skeleton.rfind("\n", 0, item.start) + 1:item.start]
            public = re.search(r"\bpub\s+(?:(?:const|async|unsafe)\s+)*$", line) is not None
            functions.append((item.name, body, types, STUDY_RESULT in _TYPE_WORD.findall(spelled), public, held))
        # Publishing functions, then callers of a generic one until a concrete type is reached.
        reached: dict[str, set[str]] = {}
        for name, body, types, returns_study, *_ in functions:
            if _PUBLISHES.search(body):
                reached[name] = _named(body, routes, constants, units) or set(file_routes)
            if returns_study:
                reached.setdefault(name, set()).add(STUDY)
        pending = [name for name, *_ in functions if name in reached]
        while pending:
            callee = pending.pop()
            if any(types for name, _, types, *_ in functions if name == callee):
                continue
            call = re.compile(rf"(?:\.|\bSelf::|(?<![\w:.])){re.escape(callee)}\s*\(")
            for name, body, *_ in functions:
                if name != callee and call.search(body) and not reached.get(name, set()) >= reached[callee]:
                    reached[name] = reached.get(name, set()) | reached[callee]
                    pending.append(name)
        for name, _, types, _, public, held in functions:
            if name in reached and reached[name] and types:
                found.append(Publisher(path, name, set(reached[name]), set(types), public, *held))
    return tuple(found)


@cache
def foundation_types(root: Path = ROOT) -> frozenset[str]:
    """Types the foundation crates define: the crate of the data containers a study reads
    (`TabularData`) and every workspace crate it depends on. Identifiers, digests, data
    containers and kernels are what results are made of and what units read; none is a result."""
    from evidence_fingerprint import closure, load_metadata, workspace_graph
    from surfaces import crate_of, source_index

    if not (root / "Cargo.toml").is_file():
        return frozenset()
    index = source_index(root)
    data_crates = {crate_of(root, path) for path, names in index.defined.items() if "TabularData" in names}
    graph = workspace_graph(load_metadata(root), root)
    crates: set[str] = set()
    for crate in data_crates:
        crates |= set(closure(graph, crate, with_dev=False))
    return frozenset(name for path, names in index.defined.items()
                     if crate_of(root, path) in crates for name in names)


def publication_types(root: Path = ROOT, public_only: bool = False,
                      aliases: dict[str, tuple[tuple[str, ...], str]] | None = None,
                      ) -> dict[str, set[str]]:
    """Type name -> the routes (or `study`) that publish it. With `public_only`, only what a
    public publishing function returns: the result types the publishing API hands out. With
    `aliases` (the public API's type aliases), only the types the returned value is
    (`held_types`), not every type it spells."""
    foundation = foundation_types(root)
    published: dict[str, set[str]] = defaultdict(set)
    for publisher in publishers(root):
        if public_only and not publisher.public:
            continue
        for name in (publisher.held(aliases) if aliases is not None else publisher.types) - foundation:
            published[name] |= publisher.routes
    return dict(published)
