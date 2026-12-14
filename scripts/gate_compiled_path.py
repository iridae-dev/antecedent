#!/usr/bin/env python3
"""Every scientific computation the facade or the Python package reaches goes through the compiler.

Static: reads only committed files (the public-API snapshots under release/public_api, the
lowering registry, python/, python/src) and the classification in assurance/support/compiled_path.toml.

Candidates (each needs a row):

* every kernel function the facade re-exports (`pub use antecedent::P = <kernel>::Q`), and every
  executing method of a re-exported struct, enum or module (it takes an `ExecutionContext` or a
  data value, or returns a scientific result), so a namespace re-export or a method of a
  re-exported estimator cannot slip past a name list;
* every facade function or method whose return type, after unwrapping Result, Option, Vec, Box,
  Arc, references and tuples, is a scientific result type, and every deprecated facade
  function. The result types are derived, never listed (`derived_result_seed`): what a route's
  publishing function returns and what a classified publishing row returns, closed over what a
  value holds (public fields and variants, and what a `&self` method hands out by reference),
  never a foundation or compiler type (`derived_results`);
* every public Python function that reaches, through a native binding, a direct forwarder;
* every verdict literal that a generated table must own: a Rust `const *_CAPABILITY: &str`
  outside crates/antecedent/src/support/units_generated.rs and a Python
  `support_status: str = "<literal>"` outside python/antecedent/_direct_status.py.

Dispositions:

* `owner`: publishes the result. `unit` is the PlanRoute or the capability that carries the
  check. `route`, when present, is that PlanRoute in the lowering registry;
* `forwarder`: returns an owner's result and adds no claim. `unit` names the owner path or the
  route. Without `direct`, it is a kernel-crate item the unit runs. `direct = true` is a facade
  entry the snapshot marks `#[deprecated]` (every such entry is direct, or a consumer with `of`);
  its Python wrappers call `_deprecation.direct_path_deprecated(` first, directly or inside an
  `if` that scopes the warning to the cases the route serves;
* `consumer`: reads an artifact or result a unit already sealed and adds no claim; it takes no
  data value. `of` names the bound form when the consumer admits bytes (`*_expecting` /
  `*_retained` binds them to a `RetainedArtifactIdentity` before reading);
* `not_scientific`: computes no result (construction, serialization, identity, gating, data
  access); `reason` says what it does. It returns no result type. A deprecated entry that
  returns no result type stays here: it is not a direct forwarder and it binds no artifact.

A candidate is classified by a row, by a reviewed `[[rust_result]]`, by the source classifiers
(`rust_execution_audit.classify_execution`) or by derivation (`derived_classifications`,
`forwarded_calls`): a reader of what its receiver holds, a decoder of artifact bytes, a reader of
published results into what no route publishes, a facade body that publishes through a family
or calls a same-file function that does, a body that only forwards to a classified function,
and a kernel item a publishing route calls. An unclassified
candidate owes a claim. A stale row (a row no candidate matches) fails.

The same entry point also fails when:

* a raw estimate, identification or ranking entry runs without a lowered program or a contract:
  it is re-exported from the facade, public where it must be crate-internal, missing its
  `#[doc(hidden)]`, still a row of the Python facade registry, or reached by a Python module
  or binding other than its staged wrapper (`compiler_bypass_problems`);
* a supported cell has no route in `supported_routes.toml`, a route has no supported cell, or
  a route records no lowering or names one that is not a registered route cell;
* a partial lowering survives, library code re-enters the public builder outside test items, or
  code outside antecedent-core writes an `ExecutionContext { .. }` literal;
* a Python result factory does not declare exactly the native bindings it calls
  (`direct_producer_problems`);
* a route lacks a lowered program, a sealed operation, or its dispatch and refusal guards
  (`gate_retained_routes.retained_route_problems`).

Usage:
  gate_compiled_path.py            check the repository
  gate_compiled_path.py --list     print the candidates by disposition
  gate_compiled_path.py --audit-rust [--json]
                                   census public Rust signatures and ownership debt
"""

from __future__ import annotations

import ast
import functools
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from _repo import load_toml
from _rust_source import lex, rust_mask
from gate_retained_routes import retained_route_problems

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "assurance/support/compiled_path.toml"
CAPABILITY_RECORDS = "assurance/support/capability_records.toml"
SNAPSHOTS = "release/public_api"
FACADE = "antecedent"
REGISTRY_FILES = (
    "crates/antecedent/src/analysis/lowering/registry.rs",
    "crates/antecedent/src/analysis/lowering/program_families.rs",
)
GENERATED_VERDICTS_RS = "crates/antecedent/src/support/units_generated.rs"
GENERATED_VERDICTS_PY = "python/antecedent/_direct_status.py"
DEPRECATION_MODULE = "python/antecedent/_deprecation.py"
ROUTE_REPLACEMENT_PREFIX = "route:"
# A deprecated unbound artifact loader names its bound form: `bound:<canonical path>` of a
# `*_expecting` / `*_retained` function that takes a RetainedArtifactIdentity and binds the bytes
# (load_expecting / bind_retained_artifact, through bound_identity::bind) before reading them.
BOUND_REPLACEMENT_PREFIX = "bound:"

DISPOSITIONS = ("owner", "forwarder", "consumer", "not_scientific")

# A `forwarder` row without `direct = true` is a non-deprecated kernel item the facade
# reaches. With this set, such a row fails: the item is deprecated as a direct wrapper, or it
# is classified as what it is. `COMPILED_PATH_STRICT_FORWARDERS=0` turns it off for a run.
STRICT_FORWARDERS = True
STRICT_FORWARDERS_ENV = "COMPILED_PATH_STRICT_FORWARDERS"


def strict_forwarders() -> bool:
    return STRICT_FORWARDERS and os.environ.get(STRICT_FORWARDERS_ENV) != "0"
DISPOSITION_FIELD = {"owner": "unit", "forwarder": "unit", "not_scientific": "reason"}
CONTEXT_TYPE = "ExecutionContext"
DATA_TYPES = frozenset(
    {
        "TabularData",
        "TimeSeriesData",
        "MultiEnvironmentData",
        "PanelData",
        "TableFile",
        "TableView",
        "NetworkData",
    }
)

_ATTRS = re.compile(r"^((?:#\[[^\]]*\] )*)")
_FN = re.compile(
    r'^pub (?:(?:const|async|unsafe|extern "[^"]+") )*fn '
    r"(?:<(?P<owner>.+?)>::(?:(?:const|async|unsafe) )*fn |(?P<path>[\w:]+::))(?P<name>\w+)(?P<rest>.*)$"
)
_TYPE = re.compile(r"^pub (struct|enum|trait|type|mod|union) ([\w:]+)")
_FIELD = re.compile(r"^pub field ([\w:]+)::\w+: (.*)$")
_VARIANT = re.compile(r"^pub variant ([\w:]+)::\w+(.*)$")
_USE = re.compile(r"^pub use (\S+) = (\S+)$")
_ALIAS = re.compile(r"^pub type ([\w:]+)\s*(?:<(.*?)>)?\s*=\s*(.*)$")
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Fn:
    key: str  # canonical `path::name` or `Owner::name`
    owner: str | None
    name: str
    params: str
    ret: str
    hidden: bool
    deprecated: bool
    crate: str
    impl_owner: str | None = None  # exact rustdoc receiver, including specialization
    abstract: bool = False

    @property
    def audit_key(self) -> str:
        return f"{self.impl_owner}::{self.name}" if self.impl_owner else self.key

    @property
    def registry_key(self) -> str:
        # Anonymous lifetimes describe the sole impl of these types and do not
        # select a Rust specialization. Concrete type arguments do select one.
        if self.impl_owner and re.search(r"<(?:'_,\s*)*'_>$", self.impl_owner):
            return self.key
        return self.audit_key


def _balanced(text: str, start: int, open_: str, close: str) -> int:
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == open_:
            depth += 1
        elif char == close and not (close == ">" and index and text[index - 1] == "-"):
            depth -= 1
            if depth == 0:
                return index
    return len(text) - 1


def _signature(rest: str) -> tuple[str, str]:
    """(parameters, return type) of what follows a function name in a snapshot line."""
    index = 0
    if rest.startswith("<"):
        index = _balanced(rest, 0, "<", ">") + 1
    if index >= len(rest) or rest[index] != "(":
        return "", ""
    end = _balanced(rest, index, "(", ")")
    params = rest[index + 1 : end]
    tail = rest[end + 1 :]
    ret = tail.split(" -> ", 1)[1] if " -> " in tail else ""
    return params, ret.split(" where ", 1)[0]


class Snapshots:
    """The committed public-API snapshots, parsed once."""

    def __init__(self, root: Path) -> None:
        self._merged: dict[str, str] | None = None
        self.fns: list[Fn] = []
        self.kinds: dict[str, str] = {}
        self.alias: dict[str, dict[str, str]] = defaultdict(dict)  # crate -> alias -> target
        self.fields: dict[str, list[str]] = defaultdict(list)  # simple type name -> field types
        # simple type name -> the crates whose type of that name holds each field type
        self.field_crates: dict[str, list[str]] = defaultdict(list)
        # simple alias name -> (generic parameters, definition)
        self.type_aliases: dict[str, tuple[tuple[str, ...], str]] = {}
        directory = root / SNAPSHOTS
        files = sorted(directory.glob("*.txt")) if directory.is_dir() else []
        self.crates = [path.stem.replace("-", "_") for path in files]
        for path in files:
            crate = path.stem.replace("-", "_")
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("# ") or not line:
                    continue
                self._line(crate, line)
        self._absolutize()

    def _absolutize(self) -> None:
        """Rewrite each relative `pub use a::b::X = super::X` target to the path it names.

        The snapshot prints a relative re-export target as written in the source. `super::X`
        in module `m` names `X` in the parent of `m`, which re-exports it in turn (and the
        crate root, which has no parent, names the facade's analysis namespace); the chain is
        then followed by [`Self::resolve`]. A target that no item or re-export answers to is
        kept as written and names nothing.
        """
        known = {name for table in self.alias.values() for name in table}
        known |= set(self.kinds) | {fn.key for fn in self.fns}
        for table in self.alias.values():
            for alias, target in list(table.items()):
                if not target.startswith("super::"):
                    continue
                parts = alias.split("::")[:-1]
                rest = target
                while rest.startswith("super::"):
                    rest = rest[len("super::") :]
                    parts = parts[:-1]
                candidates = ["::".join([*parts, rest])] if parts else []
                # A module that renames a kernel crate (`use antecedent_design as
                # design_crate;`) names its items through the rename.
                segments = rest.split("::")
                for index, segment in enumerate(segments):
                    if segment.endswith("_crate"):
                        crate = f"antecedent_{segment[: -len('_crate')]}"
                        candidates.append("::".join([crate, *segments[index + 1 :]]))
                if len(parts) <= 1:
                    candidates.append(f"{FACADE}::analysis::{rest}")
                for candidate in candidates:
                    if candidate != alias and candidate in known:
                        table[alias] = candidate
                        break

    def _line(self, crate: str, line: str) -> None:
        use = _USE.match(line)
        if use:
            self.alias[crate][use.group(1)] = use.group(2)
            return
        attrs = _ATTRS.match(line).group(1)
        body = line[len(attrs) :]
        declaration = body.startswith("pub trait fn ")
        abstract = declaration and not body.endswith(" {default}")
        if declaration:
            body = "pub " + body.removeprefix("pub trait fn ").removesuffix(" {default}")
        fn = _FN.match(body)
        if fn:
            impl_owner = fn.group("owner")
            owner = re.sub(r"<.*$", "", impl_owner) if impl_owner else None
            name = fn.group("name")
            params, ret = _signature(fn.group("rest"))
            key = f"{owner}::{name}" if owner else fn.group("path") + name
            self.fns.append(
                Fn(
                    key=key,
                    owner=owner,
                    name=name,
                    params=params,
                    ret=ret,
                    hidden="doc(hidden)" in attrs,
                    deprecated="#[deprecated" in attrs,
                    crate=crate,
                    impl_owner=impl_owner,
                    abstract=abstract,
                )
            )
            return
        typ = _TYPE.match(body)
        if typ:
            self.kinds[typ.group(2)] = typ.group(1)
            alias = _ALIAS.match(body)
            if alias:
                params = tuple(
                    part.split(":")[0].strip() for part in (alias.group(2) or "").split(",")
                    if part.strip() and not part.strip().startswith("'")
                )
                self.type_aliases[alias.group(1).split("::")[-1]] = (params, alias.group(3))
            return
        field = _FIELD.match(body)
        if field:
            self.fields[field.group(1).split("::")[-1]].append(field.group(2))
            self.field_crates[field.group(1).split("::")[-1]].append(field.group(1).split("::")[0])
            return
        variant = _VARIANT.match(body)
        if variant:
            self.fields[variant.group(1).split("::")[-1]].append(variant.group(2))
            self.field_crates[variant.group(1).split("::")[-1]].append(variant.group(1).split("::")[0])

    def resolve(self, path: str) -> str:
        """The canonical path of `path`, following item and module re-exports.

        A path can name an item through a re-exported module (`pub use k::m = core::m` makes
        `k::m::Item` name `core::m::Item`), so the longest aliased prefix is rewritten too.
        """
        merged = self._merged
        if merged is None:
            merged = {}
            for table in self.alias.values():
                merged.update(table)
            self._merged = merged
        for _ in range(16):
            if path in merged:
                path = merged[path]
                continue
            parts = path.split("::")
            for cut in range(len(parts) - 1, 0, -1):
                prefix = "::".join(parts[:cut])
                if prefix in merged:
                    path = merged[prefix] + "::" + "::".join(parts[cut:])
                    break
            else:
                return path
        return path


_RECEIVER_ONLY = re.compile(r"\s*(?:&\s*(?:'\w+\s+)?)?(?:mut\s+)?self(?:\s*:\s*[^,]+)?\s*")


def held(snaps: Snapshots | None, text: str, **options: bool) -> set[str]:
    """The types a value spelled `text` is (`publications.held_types`, aliases expanded)."""
    from publications import held_types

    return held_types(text, aliases=snaps.type_aliases if snaps else None, **options)


_BY_REFERENCE = re.compile(r"\s*&\s*(?:'_\s+)?(?:mut\s+)?self\s*(?:,|$)")


def borrowed_out(fn: Fn, snaps: Snapshots) -> set[str]:
    """What a `&self` method hands out by reference. Lifetime elision gives every elided
    output lifetime of a `&self` method the receiver's lifetime, so the receiver holds each
    of these (the other arguments only select). A `&self`-only method borrows from the
    receiver under any lifetime it names but `'static`."""
    if fn.owner is None or not _BY_REFERENCE.match(fn.params):
        return set()
    ret = fn.ret
    if not re.fullmatch(r"\s*&\s*(?:'_\s+)?(?:mut\s+)?self\s*", fn.params):
        ret = re.sub(r"&\s*'(?!_\b)\w+\s+", "*const ", ret)
    # A type whose lifetime argument is elided (`Ref<'_>`) borrows from the receiver too.
    ret = re.sub(r"((?:\w+::)*\w+\s*<\s*'_\b)", r"&\1", ret)
    return held(snaps, ret, borrowed=True)


def reads_receiver(fn: Fn) -> bool:
    """A method that takes nothing but its receiver: it can only return what the receiver
    holds or computes from what it holds."""
    return fn.owner is not None and _RECEIVER_ONLY.fullmatch(fn.params) is not None


def _simple(owner: str) -> str:
    return _owner_path(owner).rsplit("::", 1)[-1]


def _result_owner(fn: Fn, results: set[str]) -> bool:
    """The receiver's type is a result type."""
    if fn.owner is None:
        return False
    if isinstance(results, Results):
        return results.spelled(_owner_path(fn.owner))
    return _simple(fn.owner) in results


def result_types(seed: list[str] | set[str], snaps: Snapshots,
                 never: frozenset[str] = frozenset()) -> set[str]:
    """The seed closed over what a value holds: a type holding a result is a result. A type
    holds what its public fields and variants are and what its `&self`-only methods return
    by reference (`borrowed_out`: a private field read out by an accessor is held as surely
    as a public one). Types in `never` (the foundation types) hold no result."""
    holds: dict[tuple[str, str], set[str]] = defaultdict(set)
    for owner, types in snaps.fields.items():
        for spelled, crate in zip(types, snaps.field_crates[owner], strict=False):
            holds[(owner, crate)] |= held(snaps, spelled)
    for fn in snaps.fns:
        if fn.owner:
            holds[(_simple(fn.owner), fn.owner.split("::")[0])] |= borrowed_out(fn, snaps)
    closed = Results(seed)
    changed = True
    while changed:
        changed = False
        for (owner, crate), types in holds.items():
            if owner in never or not types & closed or crate in closed.crates.get(owner, ()):
                continue
            if owner in closed and owner not in closed.crates:
                continue
            closed.add(owner)
            closed.crates.setdefault(owner, set()).add(crate)
            changed = True
    return closed


class Results(set):
    """Result type names. A name the seed holds is a result wherever it is defined; a name
    the closure adds is a result only in the crates whose type of that name holds one
    (`crates`), so a type that merely shares its name is not one."""

    def __init__(self, names=()) -> None:
        super().__init__(names)
        self.crates: dict[str, set[str]] = {}

    def spelled(self, path: str) -> bool:
        """`path` (as a signature spells it) names a result type."""
        name = path.rsplit("::", 1)[-1]
        if name not in self:
            return False
        crates = self.crates.get(name)
        return crates is None or "::" not in path or path.split("::")[0] in crates


def _owner_path(owner: str) -> str:
    return re.sub(r"<.*$", "", owner)


def facade_reexports(snaps: Snapshots) -> dict[str, str]:
    """Facade alias -> canonical kernel path, for each `pub use antecedent::P = <kernel>::Q`."""
    out: dict[str, str] = {}
    kernel = {crate for crate in snaps.crates if crate != FACADE}
    for alias, target in snaps.alias.get(FACADE, {}).items():
        if not alias.startswith(FACADE + "::"):
            continue
        canonical = snaps.resolve(target)
        if canonical.split("::")[0] in kernel:
            out[alias] = canonical
    return out


def _returns_result(fn: Fn, results: set[str]) -> bool:
    """The returned value is a result or carries one as a type argument; an error type
    never makes it one."""
    names = held(None, fn.ret, arguments=True) & results
    if not names or not isinstance(results, Results):
        return bool(names)
    return any(results.spelled(path) for path in held(None, fn.ret, arguments=True, spelled=True))


def _takes_data(fn: Fn) -> bool:
    return bool(set(_WORD.findall(fn.params)) & DATA_TYPES)


def _executing(fn: Fn, results: set[str]) -> bool:
    return (
        CONTEXT_TYPE in _WORD.findall(fn.params) or _takes_data(fn) or _returns_result(fn, results)
    )


def rust_candidates(snaps: Snapshots, results: set[str]) -> dict[str, Fn]:
    """Candidate key -> function, from the facade re-exports and the facade's own results."""
    found: dict[str, Fn] = {}
    reexports = facade_reexports(snaps)
    canonical = set(reexports.values())
    fn_keys = {fn.key: fn for fn in snaps.fns if fn.crate != FACADE and not fn.abstract}
    types = {c for c in canonical if snaps.kinds.get(c) in ("struct", "enum", "type", "union")}
    modules = {c for c in canonical if snaps.kinds.get(c) == "mod"}
    # A module re-export carries what the module defines and what it re-exports.
    for table in snaps.alias.values():
        for alias, target in table.items():
            target = snaps.resolve(target)
            for module in modules:
                if alias.startswith(module + "::"):
                    if snaps.kinds.get(target) in ("struct", "enum", "type", "union"):
                        types.add(target)
                    elif target in fn_keys:
                        canonical.add(target)
    for key in list(fn_keys):
        if fn_keys[key].owner is None and any(key.startswith(module + "::") for module in modules):
            canonical.add(key)
    for kind_path, kind in snaps.kinds.items():
        if kind in ("struct", "enum", "type", "union") and any(
            kind_path.startswith(module + "::") for module in modules
        ):
            types.add(kind_path)
    for key in canonical:
        if key in fn_keys and fn_keys[key].owner is None:
            found[key] = fn_keys[key]
    for fn in snaps.fns:
        if fn.crate == FACADE or fn.owner is None or fn.abstract:
            continue
        if _owner_path(fn.owner) in types and _executing(fn, results):
            found[fn.key] = fn
    # The facade's own functions: results and deprecated wrappers.
    for fn in snaps.fns:
        if fn.crate != FACADE or fn.abstract:
            continue
        if _returns_result(fn, results) or fn.deprecated:
            found[fn.key] = fn
    return found


def registry_text(root: Path) -> str:
    return "\n".join(
        (root / rel).read_text(encoding="utf-8") for rel in REGISTRY_FILES if (root / rel).is_file()
    )


_ROUTE_TABLE = re.compile(r"route_lowerings!\s*\{(.*?)^\}", re.S | re.M)
_ROUTE_ROW = re.compile(r"^\s*(\w+)\s*=>\s*\w+\s+as\s+\w+(?:\s+in\s+capability)?\s*,", re.M)
_FAMILY_ROW = re.compile(r"^\s*([A-Z]\w*)\s*=>\s*[A-Z]\w*\s*;", re.M)


# A string-carrying plan route (`Self::CyclicFamily(_) => "CyclicFamily"`): the cyclic families,
# the standalone experiment plans and the propagation chains each lower under one stable name.
_STRING_ROUTE = re.compile(r'Self::\w+\(_\)\s*=>\s*"(\w+)"')


def route_names(registry: str) -> set[str]:
    """The route names of the `route_lowerings!` table, the program-family table and the
    string-carrying plan routes (`CyclicFamily`, `ExperimentPlanning`, `PropagationChain`)."""
    names: set[str] = set()
    for table in _ROUTE_TABLE.findall(registry):
        names |= set(_ROUTE_ROW.findall(table))
    names |= set(_FAMILY_ROW.findall(registry))
    names |= set(_STRING_ROUTE.findall(registry))
    return names


# -- Python ---------------------------------------------------------------------------------


_PYMETHODS = re.compile(r"#\[pymethods\]\s*impl(?:\s*<[^>{]*>)?\s+(\w+)")
_PYCLASS = re.compile(r"#\[pyclass\b([^\]]*)\]\s*(?:#\[[^\]]*\]\s*)*pub(?:\([^)]*\))?\s+(?:struct|enum)\s+(\w+)|#\[pyclass\b([^\]]*)\]\s*(?:#\[[^\]]*\]\s*)*(?:struct|enum)\s+(\w+)")
_PY_NAME = re.compile(r"\bname\s*=\s*\"(\w+)\"")
# How far before a `fn` its attributes are read; the head is cut at the previous item's end, so
# a long `#[pyo3(signature = ...)]` keeps the `#[pyfunction(name = ...)]` above it in view.
HEAD_WINDOW = 4000


def _python_name(raw_head: str) -> str | None:
    """The Python name an item's attributes give it (`#[pyfunction(name = ...)]`,
    `#[pyo3(name = ...)]`), when they rename it."""
    for attribute in re.findall(r"#\[(?:pyfunction|pyo3)\s*\(([^\]]*)\)\]", raw_head):
        found = _PY_NAME.search(attribute)
        if found:
            return found.group(1)
    return None


def _rust_functions(root: Path) -> tuple[dict[str, str], dict[str, str], Counter]:
    """Body text by function name over python/src, and the Rust function behind each name a
    Python caller can reach.

    A `#[pyfunction]` is reached by its Rust name and by the name `#[pyfunction(name = ...)]` or
    `#[pyo3(name = ...)]` gives it. A method of a `#[pymethods]` block is reached as
    `<Class>.<method>`, the Python names of both (`#[pyclass(name = ...)]`,
    `#[pyo3(name = ...)]`); its body is keyed `<RustType>::<rust fn>`.
    """
    bodies: dict[str, str] = defaultdict(str)
    exposed: dict[str, str] = {}
    definitions: Counter = Counter()
    base = root / "python" / "src"
    if not base.is_dir():
        return {}, {}, Counter()
    class_names: dict[str, str] = {}
    sources: list[tuple[str, str]] = []
    for path in sorted(base.rglob("*.rs")):
        raw = path.read_text(encoding="utf-8")
        sources.append((raw, lex(raw).skeleton))
        for match in _PYCLASS.finditer(raw):
            attributes = match.group(1) if match.group(2) else match.group(3)
            rust = match.group(2) or match.group(4)
            renamed = _PY_NAME.search(attributes or "")
            class_names[rust] = renamed.group(1) if renamed else rust
    for raw, skeleton in sources:
        blocks: list[tuple[int, int, str]] = []
        for match in _PYMETHODS.finditer(skeleton):
            brace = skeleton.find("{", match.end())
            if brace >= 0:
                blocks.append((brace, _balanced(skeleton, brace, "{", "}"), match.group(1)))
        for match in re.finditer(r"\bfn\s+(\w+)", skeleton):
            name = match.group(1)
            brace = skeleton.find("{", match.end())
            semi = skeleton.find(";", match.end())
            if brace < 0 or (0 <= semi < brace):
                continue
            end = _balanced(skeleton, brace, "{", "}")
            owner = next((cls for start, stop, cls in blocks if start < match.start() < stop), None)
            key = f"{owner}::{name}" if owner else name
            bodies[key] += " " + skeleton[match.end() : end]
            definitions[name] += 1
            head = skeleton[max(0, match.start() - HEAD_WINDOW) : match.start()]
            last_item = max(head.rfind("}"), head.rfind(";"))
            start = max(0, match.start() - HEAD_WINDOW) + (last_item + 1 if last_item >= 0 else 0)
            head = skeleton[start : match.start()]
            renamed = _python_name(raw[start : match.start()])
            if owner:
                python_class = class_names.get(owner, owner)
                exposed[f"{python_class}.{renamed or name}"] = key
            elif "#[pyfunction" in head:
                exposed[name] = key
                if renamed:
                    exposed[renamed] = key
    return dict(bodies), exposed, definitions


def _side_door_patterns(
    rows: list[dict], disposition: set[str], defined: frozenset[str] = frozenset()
) -> dict[str, tuple[str, re.Pattern[str]]]:
    """A pattern per row. A free function whose name a binding also defines (`seal`,
    `evaluate`) is matched only when called through its module path, so a binding's own helper
    of the same name does not reach it."""
    patterns: dict[str, tuple[str, re.Pattern[str]]] = {}
    for row in rows:
        if row.get("disposition") not in disposition:
            continue
        path = row["path"]
        segments = path.split("::")
        leaf = segments[-1]
        owner = _owner_path(segments[-2]) if len(segments) > 1 else ""
        if owner[:1].isupper():
            patterns[path] = (
                leaf,
                re.compile(
                    rf"(?s)(?:\b{re.escape(owner)}\b.*(?:\.|::)\s*{re.escape(leaf)}\s*(?:::<[^>]*>)?\s*\()"
                ),
            )
        elif leaf in defined and len(segments) > 1:
            module = segments[-2]
            patterns[path] = (
                leaf,
                re.compile(
                    rf"\b{re.escape(module)}::{re.escape(leaf)}\s*(?:::<[^>]*>)?\s*\("
                ),
            )
        else:
            patterns[path] = (
                leaf,
                re.compile(rf"(?<![\w.]){re.escape(leaf)}\s*(?:::<[^>]*>)?\s*\("),
            )
    return patterns


def _direct(row: dict) -> bool:
    return row.get("direct") in (True, "true")


RAW_NATIVE_PREFIX = "antecedent::support::raw_native::"


def raw_native_owners(root: Path) -> dict[str, dict]:
    from gate_support import raw_native_claims

    return {RAW_NATIVE_PREFIX + claim["native_binding"]: {"disposition": "owner", "unit": claim["id"]}
            for claim in raw_native_claims(root).values()}


def python_reach(root: Path, rows: list[dict]) -> dict[str, set[str]]:
    """Native binding name -> the direct forwarders it reaches (transitively)."""
    bodies, exposed, definitions = _rust_functions(root)
    # A consumer of a bound form is reached by natives that serve both forms; the Python loader
    # warns through `_retained.admit` when it is called unbound.
    rows = [row for row in rows if _direct(row) and row.get("disposition") == "forwarder"]
    defined_names = frozenset(name for name, count in definitions.items() if count)
    patterns = _side_door_patterns(rows, {"forwarder"}, defined_names)
    raw = set(raw_native_owners(root))
    raw_call = re.compile(rf"\b{RAW_NATIVE_PREFIX}\w+(?=\s*\()")
    direct = {}
    for name, text in bodies.items():
        remaining = raw_call.sub("", text)
        forwarded = {key for key, (needle, pattern) in patterns.items()
                     if needle in remaining and pattern.search(remaining)}
        direct[name] = forwarded | (set(raw_call.findall(text)) & raw)
    # A helper is followed only when its name is defined once, so a common name such as `new`
    # does not join unrelated bindings.
    # A method of a #[pymethods] block is keyed `<Type>::<name>`; a call names it bare.
    keys: dict[str, list[str]] = defaultdict(list)
    for key in bodies:
        keys[key.rsplit("::", 1)[-1]].append(key)
    calls = {
        name: {
            keys[callee][0]
            for callee in re.findall(r"\b(\w+)\s*\(", text)
            if definitions[callee] == 1 and len(keys.get(callee, ())) == 1 and keys[callee][0] != name
        }
        for name, text in bodies.items()
    }
    reach = {name: set(found) for name, found in direct.items()}
    changed = True
    while changed:
        changed = False
        for name, callees in calls.items():
            for callee in callees:
                extra = reach.get(callee, set()) - reach[name]
                if extra:
                    reach[name] |= extra
                    changed = True
    return {
        python: reach[rust] for python, rust in exposed.items() if rust in reach and reach[rust]
    }


@dataclass
class PyFunction:
    key: str
    natives: set[str]
    first_call_deprecated: bool


def _native_aliases(tree: ast.AST) -> tuple[dict[str, str], set[str]]:
    aliases: dict[str, str] = {}
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[-1] == "_native":
                for item in node.names:
                    aliases[item.asname or item.name] = item.name
            else:
                for item in node.names:
                    if item.name == "_native":
                        modules.add(item.asname or item.name)
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[-1] == "_native":
                    modules.add(item.asname or item.name.split(".")[-1])
    return aliases, modules


def _is_deprecation_call(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
        return False
    func = node.value.func
    return (isinstance(func, ast.Attribute) and func.attr == "direct_path_deprecated") or (
        isinstance(func, ast.Name) and func.id == "direct_path_deprecated"
    )


def _warns_first(node: ast.AST) -> bool:
    """The first statement warns, or is an `if` whose body warns first.

    The second form is a deprecation scoped to the cases the compiled route serves: the other
    cases keep the direct path, undeprecated, until the route accepts them.
    """
    if _is_deprecation_call(node):
        return True
    return isinstance(node, ast.If) and bool(node.body) and _is_deprecation_call(node.body[0])


def _function_info(node: ast.AST, aliases: dict[str, str], modules: set[str]) -> tuple[set[str], set[str], bool]:
    natives: set[str] = set()
    called: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in aliases:
            natives.add(aliases[child.id])
        elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id in modules:
                natives.add(child.attr)
            elif child.value.id in aliases:
                # A method of a native class imported from `_native`: `Class.method`.
                natives.add(f"{aliases[child.value.id]}.{child.attr}")
            elif child.value.id == "self":
                called.add(child.attr)
        elif (
            isinstance(child, ast.Attribute)
            and isinstance(child.value, ast.Attribute)
            and isinstance(child.value.value, ast.Name)
            and child.value.value.id in modules
        ):
            # A method of a native class reached through the module: `_native.Class.method`.
            natives.add(f"{child.value.attr}.{child.attr}")
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            called.add(child.func.id)
    body = list(node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    return natives, called, bool(body) and _warns_first(body[0])


def python_functions(root: Path) -> list[PyFunction]:
    def natives_of(
        infos: dict[str, tuple[set[str], set[str], bool]],
        qualname: str,
        cls: str | None,
        seen: set[str],
    ) -> set[str]:
        if qualname in seen or qualname not in infos:
            return set()
        seen.add(qualname)
        natives, called, _ = infos[qualname]
        result = set(natives)
        for callee in called:
            private = callee.startswith("_")
            if cls and f"{cls}.{callee}" in infos and private:
                result |= natives_of(infos, f"{cls}.{callee}", cls, seen)
            elif callee in infos and private:
                result |= natives_of(infos, callee, None, seen)
        return result

    out: list[PyFunction] = []
    package = root / "python" / "antecedent"
    if not package.is_dir():
        return out
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if path.name.startswith("_") or any(part.startswith("_") for part in path.relative_to(package).parts[:-1]):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        aliases, modules = _native_aliases(tree)
        if not aliases and not modules:
            continue
        infos: dict[str, tuple[set[str], set[str], bool]] = {}
        scopes: list[tuple[str, str | None, ast.AST]] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append((node.name, None, node))
            elif isinstance(node, ast.ClassDef):
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        scopes.append((member.name, node.name, member))
        for name, cls, node in scopes:
            infos[f"{cls}.{name}" if cls else name] = _function_info(node, aliases, modules)

        for name, cls, _node in scopes:
            if name.startswith("_") or (cls and cls.startswith("_")):
                continue
            qualname = f"{cls}.{name}" if cls else name
            natives = natives_of(infos, qualname, cls, set())
            if natives:
                out.append(PyFunction(f"{rel}::{qualname}", natives, infos[qualname][2]))
    return out


# -- verdict literals -----------------------------------------------------------------------

# A verdict literal is a string literal (the lexer blanks it, so its initializer holds no
# identifier); a constant that reads the generated unit table (`= units_generated::UNIT.as_str()`)
# names no verdict of its own.
_RUST_VERDICT = re.compile(r"\bconst\s+(\w*_CAPABILITY)\s*:\s*&(?:'static\s+)?str\s*=\s*(?!\s*[\w:]*[A-Za-z_])")
# Names of reason details (`external_response_binding.malformed_capability`), not support verdicts.
REASON_DETAILS_RS = "crates/antecedent-core/src/reason_details.rs"
_PY_VERDICT = re.compile(r"^\s*support_status\s*:\s*str\s*=\s*[\"']([^\"']+)[\"']", re.M)


def verdict_literals(root: Path) -> set[str]:
    found: set[str] = set()
    crates = root / "crates"
    if crates.is_dir():
        for path in sorted(crates.rglob("*.rs")):
            rel = path.relative_to(root).as_posix()
            if rel in (GENERATED_VERDICTS_RS, REASON_DETAILS_RS) or "/target/" in rel:
                continue
            raw = path.read_text(encoding="utf-8")
            if "_CAPABILITY" not in raw:
                continue
            for match in _RUST_VERDICT.finditer(lex(raw).skeleton):
                found.add(f"{rel}::{match.group(1)}")
    package = root / "python" / "antecedent"
    if package.is_dir():
        for path in sorted(package.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel == GENERATED_VERDICTS_PY:
                continue
            for match in _PY_VERDICT.finditer(path.read_text(encoding="utf-8")):
                found.add(f"{rel}::{match.group(1)}")
    return found


# -- the gate -------------------------------------------------------------------------------


_CRATE_SOURCES = {
    "antecedent": "crates/antecedent/src",
    "antecedent_io": "crates/antecedent-io/src",
    "antecedent_io_core": "crates/antecedent-io-core/src",
    "antecedent_design": "crates/antecedent-design/src",
}


def bound_form_files(root: Path, path: str) -> list[Path]:
    """Source files that define the bound form `path` names and bind before they read.

    Resolved by the leaf name inside the path's crate, since a canonical path may be a crate-root
    re-export of an item defined deeper.
    """
    import check_retained_artifact_loaders as loaders  # noqa: PLC0415 - sibling script

    segments = path.split("::")
    leaf = segments[-1]
    source = _CRATE_SOURCES.get(segments[0])
    if source is None or not (leaf.endswith("_expecting") or leaf.endswith("_retained")):
        return []
    loader = leaf[: -len("_expecting")] if leaf.endswith("_expecting") else leaf[: -len("_retained")]
    base = root / source
    if not base.is_dir():
        return []
    found: list[Path] = []
    for file in sorted(base.rglob("*.rs")):
        text = file.read_text(encoding="utf-8")
        if f"fn {leaf}" not in text:
            continue
        forms = loaders.bound_forms(loaders._strip_tests(text))
        if leaf in forms and loaders.form_problem(loader, forms[leaf], forms) is None:
            found.append(file)
    return found


def _row_problems(
    where: str,
    row: dict,
    line: str | None,
    registry: str,
    owner_paths: set[str],
    require_snapshot: bool,
    fn: Fn | None = None,
    results: set[str] | None = None,
    root: Path | None = None,
    strict: bool | None = None,
) -> list[str]:
    problems: list[str] = []
    disposition = row.get("disposition")
    if disposition not in DISPOSITIONS:
        return [f"{where}: disposition {disposition!r} is not one of {', '.join(DISPOSITIONS)}"]
    field = DISPOSITION_FIELD.get(disposition)
    if field and not str(row.get(field, "")).strip():
        problems.append(f"{where}: disposition {disposition} requires a non-empty {field!r}")
        return problems
    routes = route_names(registry)
    if disposition == "owner" and row.get("route") and row["route"] not in routes:
        problems.append(f"{where}: route {row['route']!r} is not in the lowering registry")
    if disposition == "forwarder":
        unit = str(row["unit"]).strip()
        if unit.startswith(ROUTE_REPLACEMENT_PREFIX):
            unit = unit[len(ROUTE_REPLACEMENT_PREFIX) :].strip()
        if unit not in routes and unit not in owner_paths:
            problems.append(f"{where}: unit {row['unit']!r} does not name an owner or a route")
        if _direct(row) and require_snapshot and (line is None or "#[deprecated" not in line):
            problems.append(f"{where}: direct forwarder, but the snapshot shows no #[deprecated]")
        if (
            not _direct(row)
            and not (fn is not None and fn.hidden)
            and (strict_forwarders() if strict is None else strict)
        ):
            problems.append(
                f"{where}: forwarder without direct = true is a non-deprecated kernel item "
                "reachable from the facade; deprecate it as a direct wrapper of its compiled "
                "route, or classify it as an input or an owner"
            )
        if not _direct(row) and fn is not None and fn.crate == FACADE:
            problems.append(
                f"{where}: a facade item forwards only as a #[deprecated] direct entry "
                "(direct = true); otherwise it is the owner"
            )
    deprecated = require_snapshot and line is not None and "#[deprecated" in line
    returns_result = fn is not None and _returns_result(fn, results or set())
    if deprecated and not (
        (disposition == "forwarder" and _direct(row))
        or (disposition == "consumer" and row.get("of"))
        or (disposition == "not_scientific" and not returns_result)
    ):
        problems.append(
            f"{where}: #[deprecated] in the snapshot; a deprecated entry is a direct forwarder "
            "(direct = true), a consumer that names its bound form (of), or not_scientific "
            "when it returns no result type"
        )
    if disposition == "consumer" and fn is not None and _takes_data(fn):
        problems.append(f"{where}: a consumer reads a sealed artifact, but this takes a data value")
    if disposition == "not_scientific" and fn is not None and _returns_result(fn, results or set()):
        problems.append(f"{where}: returns a result type, so it is an owner, a forwarder or a consumer")
    if disposition == "consumer" and row.get("of"):
        target = str(row["of"])
        if target.startswith(BOUND_REPLACEMENT_PREFIX):
            target = target[len(BOUND_REPLACEMENT_PREFIX) :].strip()
        if not bound_form_files(ROOT if root is None else root, target):
            problems.append(
                f"{where}: of {row['of']!r} does not name a bound form that binds "
                "the bytes to a RetainedArtifactIdentity before reading them"
            )
    return problems


def compiled_path_problems(root: Path = ROOT, sources: Path | None = None) -> list[str]:
    """`sources` is the checkout whose Rust sources, generated unit tables and source index
    the result types and dispositions are derived from (default `root`); a self-test plants
    snapshot lines and rows in a copy and derives from the checkout."""
    sources = root if sources is None else sources

    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        return [f"{MANIFEST}: missing"]
    manifest = load_toml(manifest_path)
    rows = manifest.get("row", [])
    python_rows = manifest.get("python", [])
    problems: list[str] = []
    if "verdict" in manifest:
        problems.append(f"{MANIFEST}: [[verdict]] waivers are forbidden")
    if "result_types" in manifest:
        problems.append(f"{MANIFEST}: [result_types] is derived (derived_result_seed), never listed")

    snaps = Snapshots(root)
    results = derived_results(sources, manifest, snaps)
    candidates = rust_candidates(snaps, results)
    reviewed, source_classified, derived, rust_problems = rust_classification(
        root, manifest, snaps, results, sources)
    problems += rust_problems
    registry = registry_text(root)
    routes = route_names(registry)
    capability_file = root / CAPABILITY_RECORDS
    capabilities = {
        row["id"] for row in load_toml(capability_file).get("record", [])
    } if capability_file.is_file() else set()
    from support_units import capability_routes

    bindings = capability_routes(root)

    by_path: dict[str, dict] = {}
    for row in rows:
        path = row.get("path", "")
        if path in by_path:
            problems.append(f"{MANIFEST}: duplicate row {path!r}")
        by_path[path] = row
    raw = raw_native_owners(root)
    capabilities |= {row["unit"] for row in raw.values()}
    for path in candidates.keys() & raw.keys():
        if path in by_path:
            problems.append(f"{path}: raw Rust owner is already declared in source")
        by_path[path] = raw[path]
    owner_paths = {p for p, r in by_path.items() if r.get("disposition") == "owner"}
    for path in sorted(owner_paths):
        row = by_path[path]
        unit = row.get("unit")
        route = row.get("route")
        if unit not in routes and unit not in capabilities:
            problems.append(f"{path}: owner {unit!r} names no compiler route or capability")
        if route and (unit in routes and unit != route
                      or route in bindings and unit not in (route, bindings[route])):
            problems.append(f"{path}: owner {unit!r} disagrees with compiler route {route!r}")

    for path, fn in sorted(candidates.items()):
        row = by_path.get(path)
        signature = (fn.crate, fn.audit_key, fn.params, fn.ret)
        if row is None and (fn.audit_key in reviewed or fn.registry_key in reviewed
                            or signature in source_classified or signature in derived):
            continue
        if row is None:
            problems.append(
                f"{path}: unclassified; claim is owed "
                f"(name an owner, a forwarder, or a consumer in {MANIFEST})"
            )
            continue
        # The snapshot line carries the attributes; rebuild just what the rows check.
        line = ("#[doc(hidden)] " if fn.hidden else "") + ("#[deprecated] " if fn.deprecated else "")
        problems += _row_problems(path, row, line, registry, owner_paths, True, fn, results, root)
    for path in sorted(set(by_path) - set(candidates)):
        problems.append(f"{MANIFEST}: stale row {path!r}; no candidate matches it")

    # Python.
    reach = python_reach(root, rows)
    py_by_key: dict[str, dict] = {}
    for row in python_rows:
        key = row.get("path", "")
        if key in py_by_key:
            problems.append(f"{MANIFEST}: duplicate python row {key!r}")
        py_by_key[key] = row
    py_candidates: dict[str, PyFunction] = {}
    for function in python_functions(root):
        reached: set[str] = set()
        for native in function.natives:
            reached |= reach.get(native, set())
        if reached:
            py_candidates[function.key] = function
            direct_reached = any(p.startswith(RAW_NATIVE_PREFIX) or _direct(by_path.get(p, {}))
                                 for p in reached)
            row = py_by_key.get(function.key)
            if row is None:
                if all(path.startswith(RAW_NATIVE_PREFIX) for path in reached):
                    if not function.first_call_deprecated:
                        problems.append(f"{function.key}: raw Rust publisher requires the direct-path deprecation")
                    continue
                problems.append(
                    f"{function.key}: unclassified Python wrapper; claim is owed; its native reaches "
                    f"{sorted(reached)[0]!r} (name an owner, a forwarder, or a consumer)"
                )
                continue
            problems += _row_problems(function.key, row, None, registry, owner_paths, False)
            if _direct(row):
                if not function.first_call_deprecated:
                    problems.append(
                        f"{function.key}: deprecated, but it does not call "
                        "_deprecation.direct_path_deprecated( first"
                    )
            elif direct_reached:
                problems.append(
                    f"{function.key}: reaches a direct forwarder, so it must be a forwarder "
                    "and call _deprecation.direct_path_deprecated("
                )
    for key in sorted(set(py_by_key) - set(py_candidates)):
        problems.append(f"{MANIFEST}: stale python row {key!r}; no wrapper reaches it")
    if py_by_key and not (root / DEPRECATION_MODULE).is_file():
        problems.append(f"{DEPRECATION_MODULE}: missing")

    # Verdict literals.
    for key in sorted(verdict_literals(root)):
        problems.append(
            f"{key}: a verdict literal outside the generated tables (units_generated.rs / "
            "_direct_status.py); read the support model instead"
        )
    return problems


def candidate_counts(root: Path = ROOT) -> Counter:
    manifest = load_toml(root / MANIFEST)
    counts: Counter = Counter()
    for section in ("row", "python"):
        for row in manifest.get(section, []):
            counts[(section, row.get("disposition"))] += 1
    return counts


def audited_rust_results(root: Path, manifest: dict, snapshots: Snapshots) -> tuple[dict, list[str]]:
    """Bind dynamic publications and consumers to their own actual Rust function body."""
    from test_evidence import rust_items

    known = {fn.registry_key: fn for fn in snapshots.fns}
    known.update({fn.audit_key: fn for fn in snapshots.fns})
    found = {}
    problems = []

    def local_type(spelling: str) -> str:
        return re.sub(r"(?:\b\w+::)+", "", re.sub(r"\s+", "", spelling))

    for row in manifest.get("rust_result", []):
        path, source = row.get("path", ""), row.get("source", "")
        evidence = row.get("witness", "")
        standalone = row.get("standalone")
        source_path = (root / source).resolve()
        if (path not in known or path in found or not source_path.is_relative_to(root.resolve())
                or not source_path.is_file() or source_path.suffix != ".rs"
                or row.get("disposition") not in {"computed", "forwarded", "consumer", "prepared"}
                or (standalone is not None and (not isinstance(standalone, str)
                    or not standalone.strip() or row.get("disposition") != "computed"
                    or path.startswith("antecedent::")))
                or not isinstance(evidence, str) or not evidence.strip()):
            problems.append(f"{path}: malformed Rust result attribution")
            continue
        masked, items = rust_items(source_path)
        function = known[path]
        owner = local_type(function.impl_owner) if function.impl_owner else None
        impls = []
        for match in re.finditer(r"(?m)^\s*impl\b", masked.skeleton):
            opening = masked.skeleton.find("{", match.end())
            if opening < 0:
                continue
            header = masked.skeleton[match.end():opening].strip()
            if header.startswith("<"):
                header = header[_balanced(header, 0, "<", ">") + 1:].strip()
            subject = re.split(r"\s+where\b", header, maxsplit=1)[0]
            subject = re.split(r"\s+for\s+", subject)[-1]
            impls.append((opening, _balanced(masked.skeleton, opening, "{", "}"),
                          local_type(subject)))

        def in_declared_scope(item, impls=impls, owner=owner) -> bool:
            subjects = [subject for start, end, subject in impls if start < item.start < end]
            return owner in subjects if owner else not subjects

        bodies = [masked.skeleton[slice(*item.body)] for item in items
                  if item.kind == "fn" and item.name == function.name and in_declared_scope(item)]
        if len(bodies) != 1 or "".join(evidence.split()) not in "".join(bodies[0].split()):
            problems.append(f"{path}: no exact Rust body witnesses {evidence!r} in {source}")
            continue
        found[path] = row
    return found, problems


def derived_result_seed(root: Path, manifest: dict, snapshots: Snapshots) -> set[str]:
    """The result types every candidate is found from, derived and never listed.

    A result type is what a publishing function returns: what a public function that publishes
    a route's result returns (`publications.publication_types`, read from the
    `publication.finish(..)` sites), and what a function classified as publishing returns (the
    owner and forwarder rows and the computed `[[rust_result]]` rows). A returned value is the
    type it is (`publications.held_types`): `Envelope<Dag>` makes `Envelope` a result, not
    `Dag`, and a `Result` contributes its `Ok` type only. Consumers and forwards are not read:
    what a consumer returns is what it read, and a forward returns what its target publishes.
    Types the foundation crates define (identifiers, digests, data containers, graphs) are what
    results are made of and what units read, never a result. A new estimator that publishes a
    new type through a route makes that type a result here, so every public function returning
    it owes a classification."""
    from publications import foundation_types

    return set(result_publishers(root, manifest, snapshots)) - foundation_types(root)


def result_publishers(root: Path, manifest: dict, snapshots: Snapshots) -> dict[str, set[str]]:
    """Seed type -> what publishes it: the routes of the publication sites, the unit of an
    owner or forwarder row, the path of a computed `[[rust_result]]` row."""
    from publications import publication_types

    known = {}
    for fn in snapshots.fns:
        for key in (fn.key, fn.audit_key, fn.registry_key):
            known.setdefault(key, fn)
    publishing = [(row, row.get("unit", "")) for row in manifest.get("row", [])
                  if row.get("disposition") in ("owner", "forwarder")]
    publishing += [(row, row.get("path", "")) for row in manifest.get("rust_result", [])
                   if row.get("disposition") == "computed"]
    seed: dict[str, set[str]] = defaultdict(set)
    for name, routes in publication_types(root, public_only=True,
                                          aliases=snapshots.type_aliases).items():
        seed[name] |= routes
    for row, unit in publishing:
        fn = known.get(row.get("path", ""))
        if fn is None:
            continue
        names = held(snapshots, fn.ret)
        if fn.owner and "Self" in re.findall(r"\bSelf\b(?!\s*::)", fn.ret):
            names.add(_simple(fn.owner))
        for name in names:
            seed[name].add(str(unit))
    return dict(seed)


# The compiler's own modules: the plans, lowered programs, views, routes, support verdicts and
# the causal contract that describe a run. A value holding one is a compiled program, a plan
# or a contract, not a result.
COMPILER_SOURCES = (
    "crates/antecedent/src/planner/",
    "crates/antecedent/src/support/",
    "crates/antecedent/src/analysis/contract",
)


def compiler_types(root: Path) -> frozenset[str]:
    """The types the compiler's modules (`COMPILER_SOURCES`) define."""
    from surfaces import source_index

    if not (root / "crates").is_dir():
        return frozenset()
    return frozenset(name for path, names in source_index(root).defined.items()
                     if path.relative_to(root).as_posix().startswith(COMPILER_SOURCES)
                     for name in names)


def derived_results(root: Path, manifest: dict, snapshots: Snapshots) -> set[str]:
    """The derived seed closed over what values hold (`result_types`). Neither the foundation
    types nor the compiler's own types (`COMPILER_SOURCES`) hold a result."""
    from publications import foundation_types

    return result_types(derived_result_seed(root, manifest, snapshots), snapshots,
                        foundation_types(root) | compiler_types(root))


_BYTES = re.compile(r"&\s*(?:'\w+\s+)?\[u8\]")


def _decodes(fn: Fn) -> bool:
    """Takes artifact bytes and neither a data value nor an execution context."""
    return (_BYTES.search(fn.params) is not None and not _takes_data(fn)
            and CONTEXT_TYPE not in _WORD.findall(fn.params))


def route_published_types(root: Path, snapshots: Snapshots) -> set[str]:
    """What a route's public publishing function returns (`publication_types`, held)."""
    from publications import publication_types

    return set(publication_types(root, public_only=True, aliases=snapshots.type_aliases))


def reads_published(fn: Fn, results: set[str], published: set[str], snaps: Snapshots) -> bool:
    """Takes a result (as an argument or as the receiver), neither a data value nor an
    execution context, and returns nothing a route publishes: it reads results already
    sealed into a value no route claims (a claim, a source, a projection, a contract)."""
    if _takes_data(fn) or CONTEXT_TYPE in _WORD.findall(fn.params):
        return False
    receiver = fn.owner is not None and re.match(r"\s*(?:&\s*(?:'\w+\s+)?)?(?:mut\s+)?self\b",
                                                 fn.params) is not None
    inputs = set(re.findall(r"\b[A-Z]\w*", re.sub(r"\bself\b", "", fn.params)))
    if not (inputs & results or (receiver and _result_owner(fn, results))):
        return False
    return not held(snaps, fn.ret, arguments=True) & published


def derived_classifications(root: Path, functions: list[Fn], results: set[str],
                            snapshots: Snapshots, manifest: dict) -> dict:
    """Dispositions that follow from the signature or the body, never listed.

    * a `&self`-only method handing out a reference reads what its receiver holds, and a
      receiver-only method of a result type reads the result it is: a `consumer` (what the
      receiver holds makes it a result, `result_types`, so its producers are candidates in
      their own right);
    * a function taking artifact bytes and neither a data value nor an execution context
      decodes a sealed artifact: a `consumer`;
    * a facade function whose own body hands its value to `publication.finish(..)` (or that
      a generic publisher in its file publishes for, `publications.publishers`) went through
      a lowered family: `computed`. `publication` exists only inside an entered family, so
      the body is the proof;
    * a kernel-crate function or method that a facade file publishing a route calls is what
      that route runs: a `forwarder` to it, as a kernel item a unit runs (the kernel never
      lowers; the route is its compiled path)."""
    from publications import _PUBLISHES, publishers
    from rust_execution_audit import _method_body
    from rust_execution_sources import RustExecutionSources

    published = {(publisher.path.resolve(), publisher.name) for publisher in publishers(root)}
    from publications import publication_types

    published_types = set(publication_types(root, public_only=True,
                                            aliases=snapshots.type_aliases))
    index = None
    runs = None
    found: dict[tuple, dict] = {}
    for fn in functions:
        key = (fn.crate, fn.audit_key, fn.params, fn.ret)
        if borrowed_out(fn, snapshots):
            found[key] = {"disposition": "consumer", "source": None,
                          "witness": "hands out by reference what its receiver holds"}
            continue
        if reads_receiver(fn) and _result_owner(fn, results):
            found[key] = {"disposition": "consumer", "source": None,
                          "witness": f"reads the {_simple(fn.owner)} result its receiver is"}
            continue
        if _decodes(fn):
            found[key] = {"disposition": "consumer", "source": None,
                          "witness": "decodes artifact bytes; takes no data value or context"}
            continue
        if reads_published(fn, results, published_types, snapshots):
            found[key] = {"disposition": "consumer", "source": None,
                          "witness": "reads published results into what no route publishes"}
            continue
        if fn.crate != FACADE:
            runs = runs if runs is not None else facade_route_calls(root)
            routes = runs(_simple(fn.owner) if fn.owner else fn.crate, fn.name)
            if routes:
                found[key] = {"disposition": "forwarder", "source": None,
                              "unit": sorted(routes)[0],
                              "witness": f"run by the routes {sorted(routes)}"}
            continue
        if not _executing(fn, results):
            continue
        index = index or RustExecutionSources.from_checkout(root)
        definitions = index.resolve(fn.audit_key)
        if len(definitions) != 1:
            continue
        try:
            body = _method_body(definitions[0].text(root), fn.name)
        except (ValueError, OSError):
            continue
        if body is not None and (_PUBLISHES.search(body)
                                 or ((root / definitions[0].source).resolve(), fn.name) in published):
            found[key] = {"disposition": "computed", "source": definitions[0].source,
                          "witness": "publication.finish("}
            continue
        if body is not None and (reached := reaching_publishers(root, definitions[0].source)):
            via = sorted(name for name in reached if re.search(
                rf"(?:\bSelf::|\.|(?<![\w:.])){re.escape(name)}\s*\(", body))
            if via:
                found[key] = {"disposition": "computed", "source": definitions[0].source,
                              "witness": f"calls {via[0]}, which publishes through its family"}
    return found


@functools.cache
def reaching_publishers(root: Path, source: str) -> frozenset[str]:
    """The functions of one facade file that hand a value to `publication.finish(..)`, or
    call (by name, in the same file) one that does: a call to one of them goes through the
    family the callee enters."""
    from publications import _PUBLISHES
    from test_evidence import rust_items

    path = root / source
    if not path.is_file():
        return frozenset()
    masked, items = rust_items(path)
    bodies = [(item.name, masked.skeleton[slice(*item.body)]) for item in items if item.kind == "fn"]
    reached = {name for name, body in bodies if _PUBLISHES.search(body)}
    changed = True
    while changed:
        changed = False
        for name, body in bodies:
            if name not in reached and any(re.search(
                    rf"(?:\bSelf::|\.|(?<![\w:.])){re.escape(callee)}\s*\(", body)
                    for callee in reached):
                reached.add(name)
                changed = True
    return frozenset(reached)


def facade_route_calls(root: Path):
    """A lookup (kernel type or crate, function) -> the routes whose publishing facade file
    calls it: a method as `Type::method(`, or as `.method(` in a file that names `Type`; a free
    function as `name(` or `path::name(` in a file that names its crate."""
    from publications import publishers
    from surfaces import production_text

    facade = (root / "crates" / FACADE).resolve()
    by_file: dict[Path, set[str]] = defaultdict(set)
    for publisher in publishers(root):
        if publisher.path.resolve().is_relative_to(facade):
            by_file[publisher.path] |= publisher.routes
    files = []
    for path, routes in by_file.items():
        text = production_text(path)
        named = set(re.findall(r"\b\w+", text))
        methods = set(re.findall(r"\.\s*([a-z_]\w*)\s*(?:::<[^>]*>)?\s*\(", text))
        calls = set(re.findall(r"(?<![\w.])(?:\w+::)*([a-z_]\w*)\s*(?:::<[^>]*>)?\s*\(", text))
        paths = set(re.findall(r"\b([A-Z]\w*)::([a-z_]\w*)\s*(?:::<[^>]*>)?\s*\(", text))
        files.append((named, methods, calls, paths, routes))

    def lookup(owner: str, name: str) -> set[str]:
        """`owner` is the method's type, or the crate of a free function (called as
        `name(` or `path::name(` in a file naming the crate)."""
        if owner[:1].islower():
            return set().union(*(routes for named, _, calls, _, routes in files
                                 if name in calls and owner in named))
        return set().union(*(routes for named, methods, _, paths, routes in files
                             if (owner, name) in paths or (owner in named and name in methods)))

    return lookup


def rust_classification(root: Path, manifest: dict, snapshots: Snapshots, results: set[str],
                        sources: Path | None = None):
    """Every Rust function's disposition: the reviewed rows (`[[row]]`, `[[rust_result]]`,
    raw native owners), then what the source classifiers prove of the facade's executing
    functions, then the derived dispositions (`derived_classifications`).

    Returns (reviewed by path, source and derived by (crate, key, params, ret), problems).
    The source classifiers and the derivation read `sources` (default `root`)."""
    sources = root if sources is None else sources
    from gate_support import raw_native_publication_problems
    from rust_execution_audit import borrowed_publication_problems, classify_execution

    classified = {row["path"]: row for row in manifest.get("row", [])}
    reviewed, problems = audited_rust_results(sources, manifest, snapshots)
    problems.extend(borrowed_publication_problems(sources))
    problems.extend(raw_native_publication_problems(root))
    classified.update(reviewed)
    classified.update(raw_native_owners(root))
    open_ = [fn for fn in snapshots.fns
             if not fn.abstract and fn.audit_key not in classified
             and fn.registry_key not in classified]
    execution_leads = [fn for fn in open_ if fn.crate == FACADE and _executing(fn, results)]
    source_classified = classify_execution(sources, execution_leads, classified)
    for key, row in source_classified.items():
        if (row.get("disposition") not in SOURCE_DISPOSITIONS
                or not row.get("source") or not row.get("witness")):
            problems.append(f"{key[1]}: malformed source-derived execution disposition")
    source_classified = {key: row for key, row in source_classified.items()
                         if row.get("disposition") in SOURCE_DISPOSITIONS
                         and row.get("source") and row.get("witness")}
    derived = derived_classifications(
        sources,
        [fn for fn in open_ if (fn.crate, fn.audit_key, fn.params, fn.ret) not in source_classified],
        results,
        snapshots,
        manifest,
    )
    derived.update(forwarded_calls(sources, snapshots, open_, results, classified,
                                   {**source_classified, **derived}))
    return classified, source_classified, derived, problems


def returned_types(fn: Fn, snapshots: Snapshots) -> set[str]:
    """What `fn` returns (`held`), `Self` read as its impl type."""
    types = held(snapshots, fn.ret)
    if fn.owner and re.search(r"\bSelf\b(?!\s*::)", fn.ret):
        types.add(_simple(fn.owner))
    return types


_CLOSED_CALL = re.compile(r"(?:self::|Self::)?(\w+)\(")


def forwarded_calls(root: Path, snapshots: Snapshots, functions: list[Fn], results: set[str],
                    classified: dict, settled: dict) -> dict:
    """A facade function whose whole body is one call to a classified facade function of its
    own module or impl (`f(..)`, `self::f(..)`, `Self::f(..)`, `self.f(..)`), its value passed
    through (`Ok(f(..)?)`, `.map_err(..)`), forwards that function's result: `forwarded`. A
    facade function that calls (`Type::f(..)`, `self.f(..)`) a facade function publishing the
    type it returns publishes through that function's family: `computed`. Followed until
    nothing changes; a cycle supplies no publisher."""
    from rust_execution_audit import _closed_call, _method_body
    from rust_execution_sources import RustExecutionSources

    index = RustExecutionSources.from_checkout(root)
    facade = {}
    for fn in snapshots.fns:
        if fn.crate == FACADE and not fn.abstract:
            module = (fn.owner or fn.key).rsplit("::", 1)[0] if fn.owner else fn.key.rsplit("::", 1)[0]
            facade.setdefault((module, fn.name), []).append(fn)
            if fn.owner:
                facade.setdefault((fn.owner, fn.name), []).append(fn)
                facade.setdefault(("#" + _simple(fn.owner), fn.name), []).append(fn)

    def publishes(fn: Fn) -> bool:
        """Settled as a publisher: an owner or forwarder row, or computed or forwarded."""
        row = (classified.get(fn.audit_key) or classified.get(fn.registry_key)
               or settled.get((fn.crate, fn.audit_key, fn.params, fn.ret))
               or found.get((fn.crate, fn.audit_key, fn.params, fn.ret)) or {})
        return row.get("disposition") in ("owner", "forwarder", "computed", "forwarded")

    def settled_fn(fn: Fn) -> bool:
        return (fn.audit_key in classified or fn.registry_key in classified
                or (fn.crate, fn.audit_key, fn.params, fn.ret) in settled)

    pending = {}
    calling = {}
    for fn in functions:
        key = (fn.crate, fn.audit_key, fn.params, fn.ret)
        if fn.crate != FACADE or key in settled or not _executing(fn, results):
            continue
        definitions = index.resolve(fn.audit_key)
        if len(definitions) != 1:
            continue
        try:
            body = _method_body(definitions[0].text(root), fn.name)
        except (ValueError, OSError):
            continue
        if body is None:
            continue
        mine = returned_types(fn, snapshots)
        callees = [target for owner, name in re.findall(
                       r"(?:\b([A-Z]\w*)::|\bself\.)([a-z_]\w*)\s*\(", body)
                   for target in facade.get(("#" + (owner or _simple(fn.owner or "")), name), [])
                   if target.key != fn.key and returned_types(target, snapshots) & mine]
        if callees:
            calling[key] = (callees, definitions[0].source)
        if re.search(r"\b(?:return|unsafe|let|if|match|for|while)\b", body):
            continue
        compact = re.sub(r"\s+", "", body)
        if _closed_call(compact, "Ok") and compact.endswith("?)"):
            compact = compact[3:-2]
        if ".map_err(" in compact:
            before, marker, callback = compact.rpartition(".map_err(")
            if not _closed_call(marker + callback, ".map_err"):
                continue
            compact = before
        receiver = re.match(r"self\.(\w+)\(", compact)
        call = receiver or _CLOSED_CALL.match(compact)
        if call is None or not _closed_call(compact, compact[:call.end() - 1]):
            continue
        name = call.group(1)
        module = (fn.key.rsplit("::", 2)[0] if fn.owner else fn.key.rsplit("::", 1)[0])
        scopes = [(fn.owner, name)] if receiver or compact.startswith("Self::") else [(module, name)]
        if fn.owner and not receiver and not compact.startswith("Self::"):
            scopes.append((fn.owner, name))
        targets = [target for scope in scopes for target in facade.get(scope, [])
                   if target.key != fn.key]
        if targets:
            pending[key] = (targets, definitions[0].source, name)
    found: dict = {}
    changed = True
    while changed:
        changed = False
        for key, (targets, source, name) in list(pending.items()):
            if any(settled_fn(target) or (target.crate, target.audit_key, target.params,
                                          target.ret) in found for target in targets):
                found[key] = {"disposition": "forwarded", "source": source,
                              "witness": f"returns the result of {name} directly"}
                del pending[key]
                changed = True
        for key, (callees, source) in list(calling.items()):
            if key in found:
                del calling[key]
                continue
            via = [target for target in callees if publishes(target)]
            if via:
                found[key] = {"disposition": "computed", "source": source,
                              "witness": f"calls {via[0].audit_key}, which publishes its type"}
                del calling[key]
                changed = True
    return found


SOURCE_DISPOSITIONS = frozenset({"computed", "forwarded", "consumer", "prepared", "refusal_only"})


def rust_publication_audit(root: Path = ROOT, sources: Path | None = None) -> dict:
    """An exhaustive signature census; unknowns are review debt, never waivers. `sources` as
    for `compiled_path_problems`."""
    sources = root if sources is None else sources
    manifest = load_toml(root / MANIFEST)
    snapshots = Snapshots(root)
    # An accessor returning an envelope still needs an explicit disposition.
    result_envelopes = derived_results(sources, manifest, snapshots)
    exposed = rust_candidates(snapshots, result_envelopes)
    classified, source_classified, derived, problems = rust_classification(
        root, manifest, snapshots, result_envelopes, sources)
    source_dispositions = Counter()
    rows = []
    for fn in sorted(snapshots.fns, key=lambda f: (f.crate, f.key, f.params, f.ret)):
        row = classified.get(fn.audit_key) or classified.get(fn.registry_key, {})
        key = (fn.crate, fn.audit_key, fn.params, fn.ret)
        if fn.abstract:
            state = "abstract_trait_contract"
        elif row:
            state = "classified"
        elif key in source_classified:
            row = source_classified[key]
            state = "source_classified"
            source_dispositions[row["disposition"]] += 1
        elif key in derived:
            row = derived[key]
            state = "derived_classified"
            source_dispositions[row["disposition"]] += 1
        elif fn.key in exposed and _returns_result(fn, result_envelopes):
            state = "result_classification_owed"
        elif fn.crate == FACADE and _executing(fn, result_envelopes):
            state = "execution_classification_owed"
        else:
            state = "outside_proven_classification"
        rows.append({
            "crate": fn.crate,
            "signature": fn.audit_key,
            "impl_owner": fn.impl_owner,
            "parameters": fn.params,
            "returns": fn.ret,
            "hidden": fn.hidden,
            "deprecated": fn.deprecated,
            "classification": state,
            "disposition": row.get("disposition"),
            "declared_owner": row.get("unit"),
            "compiler_route": row.get("route"),
            "source": row.get("source"),
            "witness": row.get("witness"),
        })
    route_owners: dict[str, set[str]] = defaultdict(set)

    def read(rel: str, section: str) -> list[dict]:
        path = root / rel
        return load_toml(path).get(section, []) if path.is_file() else []

    from support_units import capability_routes

    for route, unit in capability_routes(root).items():
        route_owners[route].add(f"capability:{unit}")
    for row in read(CAPABILITY_RECORDS, "record"):
        for route in row.get("plan_routes", []):
            route_owners[route].add(f"capability:{row['id']}")
    for row in read("assurance/support/supported_routes.toml", "route"):
        if route := row.get("lowering"):
            route_owners[route].add("matrix")
    # The graphless routes and the route cells that lower them, generated from the compiler.
    for row in read("assurance/support/generated/graphless_units.toml", "unit"):
        if route := row.get("route"):
            route_owners[route].add("graphless")
    from unit_index import CONSTRUCTIONS, temporal_modality_checks
    if (root / CONSTRUCTIONS.relative_to(ROOT)).is_file():
        for route, (key, _, _) in temporal_modality_checks(root).items():
            route_owners[route].add(f"construction:#{key}")
    routes = [{"lowering": route, "owners": sorted(route_owners[route])}
              for route in sorted(route_names(registry_text(root)))]
    return {
        "summary": dict(Counter(r["classification"] for r in rows)),
        "source_dispositions": dict(source_dispositions),
        "signatures": rows,
        "compiler_routes": routes,
        "problems": problems,
    }


RUST_CLASSIFICATION_DEBTS = frozenset({
    "result_classification_owed",
    "execution_classification_owed",
})


def rust_audit_failed(audit: dict) -> bool:
    return (
        any(audit["summary"].get(state) for state in RUST_CLASSIFICATION_DEBTS)
        or any(not route["owners"] for route in audit["compiler_routes"])
        or bool(audit["problems"])
    )


# -- Lowering, builder re-entry and raw entries ---------------------------------------------

MATRIX_RECIPES = "assurance/support/generated/matrix_recipes.toml"
SUPPORTED_ROUTES = "assurance/support/supported_routes.toml"
FACADE_SRC = "crates/antecedent/src"
LOWERING_REGISTRY = f"{FACADE_SRC}/analysis/lowering/registry.rs"
LOWERING_SOURCES = (
    f"{FACADE_SRC}/analysis/lowering",
    f"{FACADE_SRC}/planner/lowered.rs",
    f"{FACADE_SRC}/planner/lowered",
)
REENTRY_SOURCES = (
    f"{FACADE_SRC}/analysis/execute",
    f"{FACADE_SRC}/analysis/prepared",
    f"{FACADE_SRC}/analysis/lowering",
    f"{FACADE_SRC}/planner",
)
SUPPORT_AXES = ("query", "graph_class", "structure", "inference", "validation")
_PARTIAL_LOWERING = re.compile(
    r"\bLoweringDepth::Generic\b|\bWidthSource::SchemaBound\b|\bfn\s+generic\b"
    r"|\bSchemaBound\b|^\s*Generic\s*[,(]",
    re.M,
)
_BUILDER_BUILD = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_]*builder[A-Za-z0-9_]*\s*\.\s*build\s*\(\s*\)", re.I
)
_CONTEXT_LITERAL = re.compile(r"\bExecutionContext\s*\{")
_CONTEXT_DECLARATION = re.compile(
    r"(?:->|\bfor|\bimpl(?:\s*<[^>]*>)?|\bstruct|\benum|\btrait)\s*"
    r"(?:[A-Za-z_][A-Za-z0-9_]*::)*ExecutionContext\s*\{$"
)
_CFG_TEST = re.compile(r"#\s*\[\s*cfg\s*\(\s*(?:test|all\s*\(\s*test\b[^\]]*)\)\s*\]")
_STUDY_BUILDER = re.compile(
    r"\bStudy::(?:tabular|series|series_multi|panel|events)\b|\bStudyBuilder\b"
)


def route_cell_names(root: Path = ROOT) -> set[str]:
    """Every registered route cell: the registry rows and the graph-posterior cells."""
    text = (root / LOWERING_REGISTRY).read_text(encoding="utf-8")
    table = text[text.index("route_lowerings! {") :]
    table = table[: table.index("}")]
    names = set(
        re.findall(
            r'^\s*([A-Z][A-Za-z0-9]*)\s*=>\s*[a-z_]+\s+as\s+[A-Za-z]+(?:\s+in\s+(?:"[^"]+"|[a-z_]+))?\s*,',
            table,
            re.M,
        )
    )
    names |= set(re.findall(r'=>\s*"(GraphPosterior[A-Za-z]+)"', text))
    return names


def _coordinate(row: dict) -> str:
    return ":".join(str(row.get(key)) for key in SUPPORT_AXES)


def lowering_record_problems(root: Path = ROOT) -> list[str]:
    """Every coordinate with a compile recipe has one route, and each route names the registered
    cell it lowers to.

    The route record holds exactly one route per coordinate the recipes admit, so the expected
    count is the recipe count, not a constant.
    """
    if not (root / LOWERING_REGISTRY).is_file():
        return [f"{LOWERING_REGISTRY}: missing"]
    names = route_cell_names(root)
    if not names:
        return [f"{LOWERING_REGISTRY}: no route cells found"]
    routes = load_toml(root / SUPPORTED_ROUTES).get("route", [])
    recipes = load_toml(root / MATRIX_RECIPES).get("recipes", {})
    problems = []
    cell_coordinates = {coordinate.replace("/", ":") for coordinate in recipes}
    route_coordinates = [route.get("coordinate", "<no coordinate>") for route in routes]
    if len(route_coordinates) != len(set(route_coordinates)):
        problems.append(f"{SUPPORTED_ROUTES}: a supported cell holds more than one route")
    for coordinate in sorted(cell_coordinates - set(route_coordinates)):
        problems.append(f"{coordinate}: supported cell has no route in {SUPPORTED_ROUTES}")
    for coordinate in sorted(set(route_coordinates) - cell_coordinates):
        problems.append(f"{coordinate}: route has no supported cell in {MATRIX_RECIPES}")
    for route in routes:
        coordinate = route.get("coordinate", "<no coordinate>")
        lowering = route.get("lowering")
        if not isinstance(lowering, str) or not lowering.strip():
            problems.append(f"{coordinate}: supported route records no lowering")
        elif lowering not in names:
            problems.append(f"{coordinate}: lowering {lowering!r} is not a registered route cell")
    return problems


def rust_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else sorted(path.rglob("*.rs"))


def is_test_file(path: Path, root: Path = ROOT) -> bool:
    return (
        path.name == "tests.rs"
        or path.name.endswith("_tests.rs")
        or "tests" in path.relative_to(root).parts[:-1]
    )


def without_test_items(masked: str) -> str:
    """Blank every `#[cfg(test)]` item: an inline module or function, or a `mod x;`."""
    out = list(masked)
    for attribute in _CFG_TEST.finditer(masked):
        start = attribute.start()
        brace = masked.find("{", attribute.end())
        semicolon = masked.find(";", attribute.end())
        if semicolon != -1 and (brace == -1 or semicolon < brace):
            end = semicolon + 1
        elif brace == -1:
            continue
        else:
            depth = 0
            end = len(masked)
            for index in range(brace, len(masked)):
                if masked[index] == "{":
                    depth += 1
                elif masked[index] == "}":
                    depth -= 1
                    if depth == 0:
                        end = index + 1
                        break
        for index in range(start, end):
            if out[index] != "\n":
                out[index] = " "
    return "".join(out)


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def partial_lowering_problems(root: Path = ROOT) -> list[str]:
    problems = []
    for rel in LOWERING_SOURCES:
        base = root / rel
        if not base.exists():
            continue
        for path in rust_files(base):
            masked = rust_mask(path.read_text(encoding="utf-8"))
            for match in _PARTIAL_LOWERING.finditer(masked):
                problems.append(
                    f"{path.relative_to(root)}:{line_of(masked, match.start())}: partial lowering "
                    f"{match.group(0).strip()!r} survives; every route lowers completely"
                )
    return problems


def reentry_problems(root: Path = ROOT) -> list[str]:
    problems = []
    for rel in REENTRY_SOURCES:
        base = root / rel
        if not base.exists():
            continue
        for path in rust_files(base):
            if is_test_file(path, root):
                continue
            masked = without_test_items(rust_mask(path.read_text(encoding="utf-8")))
            for pattern in (_STUDY_BUILDER, _BUILDER_BUILD):
                for match in pattern.finditer(masked):
                    problems.append(
                        f"{path.relative_to(root)}:{line_of(masked, match.start())}: library "
                        f"code re-enters the public builder ({match.group(0).strip()!r})"
                    )
    return problems


def context_literal_problems(root: Path = ROOT) -> list[str]:
    problems = []
    crates = root / "crates"
    roots = [path for path in sorted(crates.iterdir()) if path.is_dir()] if crates.is_dir() else []
    roots.append(root / "python")
    for crate in roots:
        if crate.name == "antecedent-core" or not crate.exists():
            continue
        for path in sorted(crate.rglob("*.rs")):
            if "target" in path.relative_to(root).parts:
                continue
            masked = rust_mask(path.read_text(encoding="utf-8"))
            for match in _CONTEXT_LITERAL.finditer(masked):
                line_start = masked.rfind("\n", 0, match.start()) + 1
                if _CONTEXT_DECLARATION.search(masked[line_start : match.end()]):
                    continue
                problems.append(
                    f"{path.relative_to(root)}:{line_of(masked, match.start())}: "
                    "ExecutionContext struct literal outside antecedent-core"
                )
    return problems


BYPASS_CRATE_INTERNAL = {
    "crates/antecedent/src/strategy_table/dispatch.rs": (
        "estimate_static_effect",
        "identify_static",
        "identify_pag",
        "identify_admg",
    ),
    "crates/antecedent/src/design.rs": ("rank_designs",),
    # Structure identification is reached through `StudyBuilder::identify_structure`, which
    # assembles a compiled study over a table with no rows; the raw entries stay crate-internal.
    "crates/antecedent/src/identify_api.rs": (
        "identify_study",
        "identify",
        "identify_with",
        "identify_dag",
    ),
}
# Public only as hidden path items: absent from the crate root, the prelude and the docs.
BYPASS_DOC_HIDDEN: dict[str, tuple[str, ...]] = {}
BYPASS_FACADE_SURFACES = (
    "crates/antecedent/src/lib.rs",
    "crates/antecedent/src/prelude.rs",
    "crates/antecedent/src/strategy_table/mod.rs",
    "crates/antecedent/src/design.rs",
    "crates/antecedent/src/analysis/surface",
)
BYPASS_REEXPORTS = (
    "estimate_static_effect",
    "identify_static",
    "identify_pag",
    "identify_admg",
    "estimate_interference",
    "trial_to_target_effect",
    "evaluate_exact_transport",
    "identify",
    "identify_with",
    "identify_dag",
    "rank_designs",
)
# Python natives with no compiled twin. Only the staged wrapper that owns each may import it.
# None remain: identification reaches Python through `_identify_structure` and
# `_identify_tiered_structure`, which build a compiled study and call
# `identify_structure_within` under the call's execution context.
BYPASS_PYTHON_NATIVES: tuple[str, ...] = ()
# Natives that had no compiled twin and were retired when the compiled study replaced them. No
# Python module may name one again, the staged wrapper included: the wrapper goes through
# `analyze` (the compiled `IvBounds` study) or the compiled identification, and a native entry
# of the same name reopens the bypass.
RETIRED_PYTHON_NATIVES = ("_binary_iv_ate_bounds", "_identify_ate", "_identify_ate_admg")
RETIRED_NATIVE_SOURCES = ("python/src",)
BYPASS_PYTHON_WRAPPERS = ("estimation.py", "identify.py")
# Identification entry points are enumerated, not named: every `fn identify_*` the identify
# crate defines, and every one the facade's strategy table dispatches to. A new identifier
# gains the rule by its name. The transport, meta-transport and catalog families have their own
# staged gate (a transport query is not a study's identification).
IDENTIFY_ENTRY_SOURCES = (
    "crates/antecedent-identify/src",
    "crates/antecedent/src/strategy_table/dispatch.rs",
)
# A name is in those families when one of its `_`-separated words is a family word, or it begins
# with the meta prefix; a word buried inside a longer word does not exempt it.
IDENTIFY_ENTRY_FAMILY_WORDS = frozenset({"transport", "catalog"})
IDENTIFY_ENTRY_FAMILY_PREFIXES = ("identify_meta_",)
# Python binding code reaches identification through a compiled study, under the call's
# context. The no-context forms build `production_default` and are not a caller's context.
PYTHON_BINDING_SOURCES = ("python/src",)
_NO_CONTEXT_IDENTIFY = re.compile(r"\.\s*identify_(?:structure|only)\s*\(\s*\)")
_PUB_USE = re.compile(r"\bpub\s+use\b[^;]*;")


def _reexport_named(name: str) -> re.Pattern[str]:
    # The last path segment or a list item; `pub use crate::identify::{..}` is a module.
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w|\s*::)")


def identify_entry_points(root: Path = ROOT) -> set[str]:
    """Names of the raw identification functions: every `fn identify_*` in the sources.

    Enumerated from the identify crate and the strategy table so that a new identifier is
    covered by the rule that covers the existing ones. Falls back to the repository when
    `root` carries a partial copy.
    """
    names: set[str] = set()
    for source in IDENTIFY_ENTRY_SOURCES:
        base = root / source
        if not base.exists():
            base = ROOT / source
        files = [base] if base.is_file() else sorted(base.rglob("*.rs")) if base.is_dir() else []
        for path in files:
            if "target" in path.relative_to(base.parent if base.is_file() else base).parts:
                continue
            masked = rust_mask(path.read_text(encoding="utf-8"))
            names.update(re.findall(r"\bfn\s+(identify_\w+)", masked))
    return {
        name
        for name in names
        if not (
            IDENTIFY_ENTRY_FAMILY_WORDS.intersection(name.split("_"))
            or name.startswith(IDENTIFY_ENTRY_FAMILY_PREFIXES)
        )
    }


def compiler_bypass_problems(root: Path = ROOT) -> list[str]:
    """Raw estimate, identification and ranking entries stay behind the compiled path.

    The classification of every scientific computation the facade and the Python package reach
    is `compiled_path_problems`; this is the named-entry half of the same gate.
    """
    problems: list[str] = []
    entries = identify_entry_points(root)
    reexported = tuple(sorted({*BYPASS_REEXPORTS, *entries}))
    for surface in BYPASS_FACADE_SURFACES:
        target = root / surface
        files = (
            [target]
            if target.is_file()
            else sorted(target.rglob("*.rs"))
            if target.is_dir()
            else []
        )
        for path in files:
            masked = rust_mask(path.read_text(encoding="utf-8"))
            for statement in _PUB_USE.finditer(masked):
                for name in reexported:
                    if _reexport_named(name).search(statement.group(0)):
                        problems.append(
                            f"{path.relative_to(root)}:{line_of(masked, statement.start())}: "
                            f"the facade re-exports the raw entry {name!r}, which runs without a "
                            "lowered program or a contract"
                        )
    for rel, names in BYPASS_CRATE_INTERNAL.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel}: file not found; update the bypass gate with the move")
            continue
        masked = rust_mask(path.read_text(encoding="utf-8"))
        for name in names:
            for match in re.finditer(rf"(?m)^\s*pub\s+(?:const\s+)?fn\s+{name}\b", masked):
                problems.append(
                    f"{rel}:{line_of(masked, match.start())}: {name} is public; it must stay "
                    "pub(crate) so only compiled programs reach it"
                )
    # Structural: no identification entry the strategy table dispatches to is public.
    dispatch_rel = "crates/antecedent/src/strategy_table/dispatch.rs"
    dispatch = root / dispatch_rel
    if dispatch.is_file():
        masked = rust_mask(dispatch.read_text(encoding="utf-8"))
        for match in re.finditer(r"(?m)^\s*pub\s+(?:const\s+)?fn\s+(identify_\w+)", masked):
            problems.append(
                f"{dispatch_rel}:{line_of(masked, match.start())}: {match.group(1)} is public; "
                "an identification goes through the compiled study (identify_structure_within)"
            )
    python_src = root / PYTHON_BINDING_SOURCES[0]
    if python_src.is_dir():
        call = re.compile(
            rf"(?<!fn )(?<![\w])(?:{'|'.join(sorted(map(re.escape, entries)))})\s*\(", re.S
        ) if entries else None
        for path in sorted(python_src.rglob("*.rs")):
            masked = rust_mask(path.read_text(encoding="utf-8"))
            for match in _NO_CONTEXT_IDENTIFY.finditer(masked):
                problems.append(
                    f"{path.relative_to(root)}:{line_of(masked, match.start())}: identifies "
                    "without the caller's execution context; use identify_structure_within"
                )
            if call is None:
                continue
            for match in call.finditer(masked):
                problems.append(
                    f"{path.relative_to(root)}:{line_of(masked, match.start())}: binding code "
                    f"calls the raw identification entry {match.group(0).rstrip('( ')!r}; "
                    "build a compiled study and call identify_structure_within"
                )
    for rel, names in BYPASS_DOC_HIDDEN.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel}: file not found; update the bypass gate with the move")
            continue
        masked = rust_mask(path.read_text(encoding="utf-8"))
        for name in names:
            for match in re.finditer(rf"(?m)^pub\s+fn\s+{name}\b", masked):
                before = masked[: match.start()]
                item_end = max(before.rfind("}"), before.rfind(";"))
                if "#[doc(hidden)]" not in before[item_end + 1 :]:
                    problems.append(
                        f"{rel}:{line_of(masked, match.start())}: {name} lost #[doc(hidden)]; "
                        "an analysis goes through Study::compile"
                    )
    registry = root / "release" / "python_facade_surface.toml"
    if registry.is_file():
        raw_rows = {
            "antecedent::" + path
            for path in (
                "design::rank_designs",
                "estimate::estimate_static_effect",
                "estimate::identify_admg",
                "estimate::identify_pag",
                "estimate::identify_static",
                "estimate::estimate_interference",
                "estimate::trial_to_target_effect",
                "estimate::evaluate_exact_transport",
                "identify",
                "identify_api::identify",
                "identify_api::identify_with",
                "identify_api::identify_dag",
            )
        }
        for row in load_toml(registry).get("entry", []):
            if row.get("rust") in raw_rows:
                problems.append(
                    f"release/python_facade_surface.toml: row {row['rust']!r} names a raw entry "
                    "that the facade no longer exports"
                )
    package = root / "python" / "antecedent"
    pattern = (
        re.compile(rf"(?<!\w)(?:{'|'.join(BYPASS_PYTHON_NATIVES)})\b")
        if BYPASS_PYTHON_NATIVES
        else None
    )
    if package.is_dir() and pattern is not None:
        for path in sorted(package.rglob("*.py")):
            if path.name in BYPASS_PYTHON_WRAPPERS:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line) and not line.lstrip().startswith("#"):
                    problems.append(
                        f"{path.relative_to(root)}:{number}: names a native with no compiled twin "
                        f"({pattern.search(line).group(0)}); only {', '.join(BYPASS_PYTHON_WRAPPERS)} "
                        "own the staged wrappers"
                    )
    retired = re.compile(rf"(?<!\w)(?:{'|'.join(RETIRED_PYTHON_NATIVES)})\b")
    for source in (*RETIRED_NATIVE_SOURCES, "python/antecedent"):
        base = root / source
        if not base.is_dir():
            continue
        for path in sorted([*base.rglob("*.py"), *base.rglob("*.rs"), *base.rglob("*.pyi")]):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                comment = "//" if path.suffix == ".rs" else "#"
                if retired.search(line) and not line.lstrip().startswith(comment):
                    problems.append(
                        f"{path.relative_to(root)}:{number}: names the retired native "
                        f"{retired.search(line).group(0)!r}; the compiled IvBounds study "
                        "(analyze with quasi.IvBounds) is the entry"
                    )
    return problems



# -- Direct result producers ---------------------------------------------------------------

# A Python function that builds a result which carries direct evidence declares the native
# bindings it calls; the declaration must match the calls. Its standing is read from the native
# publication, never declared in Python.
PRODUCER_ANNOTATION = "_direct_evidence.producer"


def _class_field(node: ast.ClassDef, name: str) -> ast.AnnAssign | None:
    return next(
        (
            member
            for member in node.body
            if isinstance(member, ast.AnnAssign)
            and isinstance(member.target, ast.Name)
            and member.target.id == name
        ),
        None,
    )


def _imported_names(tree: ast.Module) -> dict[str, tuple[str, str]]:
    return {
        alias.asname or alias.name: (node.module or "", alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }


def _enclosing(node: ast.AST, parents: dict[ast.AST, ast.AST], kind):
    while node in parents:
        node = parents[node]
        if isinstance(node, kind):
            return node
    return None


def _qualified(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> str:
    names = [node.name]
    while scope := _enclosing(node, parents, (ast.FunctionDef, ast.ClassDef)):
        names.append(scope.name)
        node = scope
    return ".".join(reversed(names))


def _native_calls(
    function: ast.FunctionDef, imports: dict[str, tuple[str, str]]
) -> set[str]:
    def native_name(expression: ast.AST) -> str | None:
        if isinstance(expression, ast.Name):
            module, name = imports.get(expression.id, ("", ""))
            if module.rsplit(".", 1)[-1] == "_native":
                return name
        if (
            isinstance(expression, ast.Attribute)
            and ast.unparse(expression.value) == "_native"
        ):
            return expression.attr
        return None

    native = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            if name := native_name(node.func):
                native.add(name)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "_call"
                and node.args
                and (name := native_name(node.args[0]))
            ):
                native.add(name)
    return native


def direct_producer_claims(root: Path = ROOT) -> tuple[dict[tuple[str, str], dict], list[str]]:
    package = root / "python" / "antecedent"
    trees = {
        file.relative_to(root).as_posix(): ast.parse(file.read_text(encoding="utf-8"))
        for file in sorted(package.rglob("*.py"))
    }
    result_shapes = {}
    for path, tree in trees.items():
        for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
            status = _class_field(cls, "support_status")
            value = (
                ast.unparse(status.value) if status and status.value is not None else ""
            )
            if _class_field(cls, "direct_evidence") or (
                value.startswith("_direct_status.")
                and value != "_direct_status.NOT_ASSESSED"
            ):
                result_shapes[(Path(path).stem, cls.name)] = path, cls

    native_paths = defaultdict(list)
    names = re.compile(
        r"^\s*(?:pub(?:\([^\n]*\))?\s+)?fn\s+([a-z_][a-z_0-9]*)\s*\(", re.MULTILINE
    )
    exposed = re.compile(r"wrap_pyfunction!\(\s*([a-z_][a-z_0-9]*)\s*,")
    for source in sorted((root / "python" / "src").rglob("*.rs")):
        content = source.read_text(encoding="utf-8")
        bridge_names = set(exposed.findall(content))
        for name in (name for name in names.findall(content) if name in bridge_names):
            native_paths[name].append(f"{source.relative_to(root).as_posix()}::{name}")

    found = {}
    problems = []
    for path, tree in trees.items():
        parents = {
            child: node
            for node in ast.walk(tree)
            for child in ast.iter_child_nodes(node)
        }
        imports = _imported_names(tree)
        results = {
            name: value
            for (module, name), value in result_shapes.items()
            if module == Path(path).stem
        }
        for alias, (module, name) in imports.items():
            if (module.rsplit(".", 1)[-1], name) in result_shapes:
                results[alias] = result_shapes[module.rsplit(".", 1)[-1], name]

        factories = defaultdict(set)
        # _from_raw only projects an already executed native result. Its unit is the one carried
        # by that result. Calculations that create a new scientific answer declare their own unit.
        if path != "python/antecedent/_from_raw.py":
            for call in ast.walk(tree):
                if not isinstance(call, ast.Call) or not isinstance(
                    call.func, ast.Name
                ):
                    continue
                if call.func.id in results:
                    function = _enclosing(call, parents, ast.FunctionDef)
                    if function is not None:
                        factories[function].add(call.func.id)

        annotations = {
            node: [
                decorator
                for decorator in node.decorator_list
                if isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == PRODUCER_ANNOTATION
            ]
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        for function, declared in annotations.items():
            result_names = factories.get(function, set())
            where = f"{path}::{_qualified(function, parents)}"
            if not result_names and not declared:
                continue
            if len(result_names) != 1 or len(declared) != 1:
                problems.append(
                    f"{where}: each direct result factory needs one producer annotation and one result shape"
                )
                continue
            result_path, result_cls = results[next(iter(result_names))]
            if _class_field(result_cls, "direct_evidence") is None:
                problems.append(
                    f"{where}: result {result_cls.name} cannot carry direct evidence"
                )
                continue
            try:
                args = {
                    kw.arg: ast.literal_eval(kw.value) for kw in declared[0].keywords
                }
                native = args["native"]
                if declared[0].args or set(args) - {"native"}:
                    raise ValueError("unexpected producer metadata")
                if (
                    not isinstance(native, tuple)
                    or len(set(native)) != len(native)
                    or set(native) != _native_calls(function, imports)
                ):
                    raise ValueError(
                        "native binding differs from the calls the producer makes"
                    )
                if any(len(native_paths[name]) != 1 for name in native):
                    raise ValueError("native binding must name an exact Rust function")
            except (ValueError, TypeError, KeyError) as error:
                problems.append(f"{where}: {error}")
                continue
            module = Path(path).relative_to("python/antecedent").with_suffix("")
            qualified_name = ".".join(
                part.lstrip("_").lower()
                for part in _qualified(function, parents).split(".")
            )
            ident = f"direct.{'.'.join(module.parts)}.{qualified_name}"
            key = "direct", ident
            if key in found:
                problems.append(f"{where}: duplicate direct unit {ident}")
                continue
            row = {
                "id": ident,
                "producer": where,
                "result": f"{result_path}::{result_cls.name}",
                "native": [native_paths[name][0] for name in native],
                "claim": ast.get_docstring(function)
                or ast.get_docstring(result_cls)
                or result_cls.name,
            }
            found[key] = row
    return found, problems


def direct_producer_problems(root: Path = ROOT) -> list[str]:
    """Each Python result factory declares exactly the native bindings it calls."""
    return direct_producer_claims(root)[1]


def surface_problems(root: Path = ROOT) -> list[str]:
    """Every scientific result goes through the compiler and the public facade.

    The classification of every scientific computation (`compiled_path_problems`), the raw
    entries that stay behind the compiled path, the lowering record, the partial-lowering,
    builder re-entry and context-literal scans, the retained routes, and the pinned digest
    table the source classifiers compare against.
    """
    from rust_execution_digests import check_problems as digest_table_problems

    return (
        compiled_path_problems(root)
        + digest_table_problems(root)
        + compiler_bypass_problems(root)
        + lowering_record_problems(root)
        + partial_lowering_problems(root)
        + reentry_problems(root)
        + context_literal_problems(root)
        + direct_producer_problems(root)
        + retained_route_problems(root)
    )


def main(argv: list[str]) -> int:
    if "--audit-rust" in argv:
        audit = rust_publication_audit()
        if "--json" in argv:
            print(json.dumps(audit, sort_keys=True))
        else:
            for state, count in sorted(audit["summary"].items()):
                print(f"{state:35} {count}")
            for disposition, count in sorted(audit["source_dispositions"].items()):
                print(f"{'source ' + disposition:35} {count}")
            print(f"{'compiler route names':35} {len(audit['compiler_routes'])}")
            for route in audit["compiler_routes"]:
                if not route["owners"]:
                    print(f"OWED compiler route {route['lowering']}")
            for row in audit["signatures"]:
                if row["classification"] in RUST_CLASSIFICATION_DEBTS:
                    print(f"OWED {row['signature']}({row['parameters']}) -> {row['returns']}")
            for problem in audit["problems"]:
                print(f"FAIL {problem}")
        return int(rust_audit_failed(audit))
    if "--list" in argv:
        for (section, disposition), count in sorted(candidate_counts().items(), key=str):
            print(f"{section:8} {disposition:15} {count}")
        return 0
    problems = surface_problems()
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if problems:
        print(f"gate_compiled_path: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("gate_compiled_path: every scientific result goes through the compiler and the facade")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
