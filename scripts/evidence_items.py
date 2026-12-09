"""Item-level Rust evidence: which items a record depends on, and whether they changed.

Earning starts from the items coverage shows executed and follows the compiler
inventory (`tools/evidence-analyzer/driver.rs`): an executed function's whole text,
the signature of every function it names (its whole text, transitively, when the
coverage is a sample of the runs: `callee_bodies`, less what `evidence_reach` shows the
measurement cannot enter), the whole text of every type, constant,
static, trait, alias and macro it uses (and theirs, transitively), the header of
each impl it runs in, and the `mod` declarations that put each file in its crate
(for a file compiled in place, the `include!` that names it).
Name resolution and method selection are guarded rather than recorded:

* a *scope* guard keeps what decides how a used name resolves in a module: items
  and imports of that name, glob imports and item macros (and, where a method is
  resolved, every import and trait declared there);
* a *probe* guard keeps the inherent items of the method's name on the receiver's
  types, and the impls of the traits in scope that could apply to them;
* a *macro* guard keeps every `macro_rules!` of a used macro's name.

A record whose executed code observes source positions (`file!`, `line!`,
`column!`, `Location`, panic hooks or backtraces) keeps its files whole: any edit
that moves a line could change what it observes. Positions are otherwise not
inputs: they reach a binary only through panic locations and debug information,
which a passing assertion does not read.

Storage: a file's item table (its locators in order) is an object in
`assurance/evidence_objects/`, shared by every record and file version with that
structure; a manifest entry names the table and selects items by index. A file
whose bytes are unchanged is current without being parsed.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import posixpath
import re
import secrets
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from derived_outputs import unbound
from rust_items import (
    File,
    ParseError,
    canonical,
    const_only_macro,
    impl_parts,
    inert_invocation,
    invoked_macros,
    scope_entries,
)

if TYPE_CHECKING:
    from evidence_reach import Graph

PARTS = ("full", "sig", "head", "inner")
# A guard entry that does not name its own target reads every Rust file under its directories.
LEGACY = object()
_POSITION_MACRO = re.compile(r"\b(?:file|line|column)!\s*[(\[{]")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------- parse cache

_PARSED: dict[tuple, object] = {}


def parse(path: Path) -> File:
    """The parsed file, once per file state. Raises `ParseError` (or `OSError`)."""
    from evidence_manifests import _stat_signature
    signature = _stat_signature(path)
    key = (str(path), signature)
    if signature is None or key not in _PARSED:
        try:
            value: object = File(path.read_text(encoding="utf-8"))
        except (ParseError, UnicodeDecodeError) as error:
            value = ParseError(str(error))
        if signature is None:
            if isinstance(value, Exception):
                raise value
            return value  # type: ignore[return-value]
        _PARSED[key] = value
    value = _PARSED[key]
    if isinstance(value, Exception):
        raise value
    return value  # type: ignore[return-value]


# ---------------------------------------------------------------------- name filter

class Names:
    """A Bloom filter of identifiers. A false positive only adds a guard entry."""

    def __init__(self, bits: int, data: bytes):
        self.bits = bits
        self.data = bytes(data)
        self._membership: dict[str, bool] = {}

    @classmethod
    def of(cls, names: set[str]) -> Names:
        bits = max(1024, 12 * len(names))
        bits += (-bits) % 8
        data = bytearray(bits // 8)
        for name in names:
            for word in cls._words(name):
                index = word % bits
                data[index // 8] |= 1 << (index % 8)
        return cls(bits, data)

    @classmethod
    def load(cls, entry: dict) -> Names:
        return cls(int(entry["bits"]), bytes.fromhex(entry["filter"]))

    @staticmethod
    @functools.lru_cache(maxsize=65536)
    def _words(name: str) -> tuple[int, ...]:
        return struct.unpack_from(">7I", hashlib.sha256(name.encode()).digest())

    def __contains__(self, name: str) -> bool:
        if name not in self._membership:
            indices = (word % self.bits for word in self._words(name))
            self._membership[name] = all(self.data[i // 8] & (1 << (i % 8)) for i in indices)
        return self._membership[name]

    def entry(self) -> dict:
        return {"bits": self.bits, "filter": bytes(self.data).hex()}


# ---------------------------------------------------------------------- inventory

@dataclass
class Inventory:
    items: dict[str, dict] = field(default_factory=dict)
    modules: dict[str, dict] = field(default_factory=dict)
    globs: dict[str, set[str]] = field(default_factory=dict)
    by_file: dict[str, list[str]] = field(default_factory=dict)
    file_modules: dict[str, str] = field(default_factory=dict)
    node_index: dict[str, tuple] = field(default_factory=dict)

    @classmethod
    def read(cls, lines) -> Inventory:
        inventory = cls()
        for line in lines:
            if not line.strip():
                continue
            record = json.loads(line)
            kind = record["t"]
            if kind == "item":
                merged = inventory.items.get(record["key"])
                if merged is None:
                    merged = inventory.items[record["key"]] = {
                        "kind": record["kind"], "mod": record["mod"], "deps": set(), "bdeps": set(),
                        "lookups": set(), "probes": set(), "observes": False, "includes": False}
                merged["deps"].update(map(tuple, record["deps"]))
                merged["bdeps"].update(map(tuple, record["bdeps"]))
                merged["lookups"].update(map(tuple, record["lookups"]))
                merged["probes"].update(json.dumps(p, sort_keys=True) for p in record["probes"])
                merged["observes"] |= record["observes"]
                merged["includes"] |= record["includes"]
            elif kind == "mod":
                inventory.modules.setdefault(record["key"], record)
            elif kind == "glob":
                inventory.globs.setdefault(record["mod"], set()).add(record["src"])
            else:
                raise ValueError(f"unknown compiler inventory record {kind!r}")
        for key in inventory.items:
            inventory.by_file.setdefault(key.rsplit(":", 1)[0], []).append(key)
        for key, module in inventory.modules.items():
            if not module["chain"]:
                inventory.file_modules.setdefault(module["file"], key)
        return inventory


_INVENTORIES: dict[tuple, Inventory] = {}


def load_inventory(directory: Path) -> Inventory:
    from evidence_manifests import _stat_signature
    files = sorted(directory.glob("*.jsonl"))
    key = (str(directory), tuple(_stat_signature(f) for f in files))
    if key not in _INVENTORIES:
        def lines():
            for path in files:
                yield from path.read_text(encoding="utf-8").splitlines()
        _INVENTORIES[key] = Inventory.read(lines())
    return _INVENTORIES[key]


# ---------------------------------------------------------------------- selection

def crate_dir(root: Path, rel: str) -> str:
    """The nearest directory holding a Cargo.toml, relative to `root`."""
    path = (root / rel).parent
    while path != root and not (path / "Cargo.toml").is_file():
        path = path.parent
    return path.relative_to(root).as_posix() if path != root else "."


class Selection:
    """The items one record depends on, grown from its executed positions."""

    def __init__(self, root: Path, inventory: Inventory, *, callee_bodies: bool = False,
                 narrow: bool = False, within=None):
        self.root = root
        self.inventory = inventory
        # Coverage from a sample of the runs (a measurement slice): a function that
        # executed code names may run in a replicate the sample did not, so it is kept
        # whole, transitively, rather than by its signature.
        self.callee_bodies = callee_bodies
        # With `narrow`, a named function the measurement cannot enter is kept by its
        # signature, and what a function names only where it cannot run is not followed
        # (`evidence_reach`). Executed positions are then held until `settle`.
        self.narrow = narrow and callee_bodies
        self.reach = None
        self._executed: list[tuple[str, int]] = []
        # `within(file, locator, part)`: the largest part of an item this selection may
        # take (a record's existing binding, when it is being narrowed), or `None`.
        self.within = within
        self._includes: dict[str, str] = {}
        self._files: dict[str, File] = {}
        self.parts: dict[str, dict[str, set[str]]] = {}
        self.whole: dict[str, str] = {}
        self.names: set[str] = set()
        self.scopes: dict[str, bool] = {}
        self.probes: set[str] = set()
        self.macros: set[str] = set()
        self.observes = False
        self.reasons: list[str] = []
        self._key_nodes: dict[str, tuple[str, object] | None] = {}
        self._chained: set[str] = set()

    # --- files and nodes

    def file(self, rel: str) -> File | None:
        if rel in self.whole:
            return None
        if rel not in self._files:
            # One state of the tree per selection: each file is read once.
            try:
                self._files[rel] = parse(self.root / rel)
            except (ParseError, OSError) as error:
                self.keep_whole(rel, f"unparsed: {error}")
                return None
        return self._files[rel]

    def keep_whole(self, rel: str, reason: str) -> None:
        if rel not in self.whole:
            self.whole[rel] = reason
            self.parts.pop(rel, None)

    def node_items(self, rel: str, file: File) -> dict[str, list[dict]]:
        """The inventory items of each node of `rel`, shared by every selection of one inventory."""
        cache = self.inventory.node_index
        if cache.get(rel, (None,))[0] is not file:
            index: dict[str, list[dict]] = {}
            for key in self.inventory.by_file.get(rel, []):
                node = file.innermost(file.char_offset(int(key.rsplit(":", 1)[1])))
                index.setdefault(node.locator, []).append(self.inventory.items[key])
            cache[rel] = (file, index)
        return cache[rel][1]

    def key_node(self, key: str):
        if key not in self._key_nodes:
            rel, offset = key.rsplit(":", 1)
            file = self.file(rel)
            self._key_nodes[key] = None if file is None else (rel, file.innermost(file.char_offset(int(offset))))
        return self._key_nodes[key]

    # --- growth

    def execute(self, rel: str, offset: int) -> None:
        """An executed position (character offset)."""
        file = self.file(rel)
        if file is None:
            return
        node = file.innermost(offset)
        if node is file.root:
            self.keep_whole(rel, "executed code outside any item")
            return
        if self.narrow:
            self._executed.append((rel, offset))
            return
        self.need(rel, node, "full")

    def graph(self) -> Graph:
        """The build's items as `evidence_reach` reads them, parsed as this selection does."""
        from evidence_reach import Graph

        @functools.cache
        def files(rel: str):
            try:
                return parse(self.root / rel)
            except (ParseError, OSError):
                return None
        return Graph(files, self.inventory)

    def settle(self, graph: Graph | None = None) -> None:
        """Grow the selection from the executed positions held back for narrowing.

        The analysis is withdrawn, and the whole closure kept, when an executed position
        lies in a function it did not enter or in a region it closed."""
        if not self.narrow or self.reach is not None or not self._executed:
            return
        from evidence_reach import reach, unseen_macros, unseen_roots
        if graph is None:
            graph = self.graph()
        executed = {}
        for rel, offset in self._executed:
            file = self.file(rel)
            if file is not None:
                executed.setdefault((rel, file.innermost(offset).locator), []).append(offset)
        files = {rel for rel, _ in executed}
        found = reach(graph, set(executed) | unseen_roots(graph, files), executed=set(executed),
                      unseen=unseen_macros(graph, files))
        contradicted = [key for key, offsets in executed.items()
                        if graph.node(key) is not None and graph.node(key).kind == "fn" and (
                            key not in found.entered or any(
                                graph.body(key).region_at(o) in found.closed.get(key, ()) for o in offsets))]
        if contradicted:
            self.reasons.append("narrowing withdrawn: executed code where the analysis found none: "
                                + ", ".join(f"{rel}:{locator}" for rel, locator in sorted(contradicted)[:5]))
        else:
            self.reach = found
        held, self._executed = self._executed, []
        for rel, offset in held:
            file = self.file(rel)
            if file is not None:
                self.need(rel, file.innermost(offset), "full")

    def need(self, rel: str, node, part: str) -> None:
        file = self.file(rel)
        if file is None:
            return
        work = [(node, part)]
        while work:
            node, part = work.pop()
            if node is file.root:
                part = "inner"
            have = self.parts.setdefault(rel, {}).setdefault(node.locator, set())
            if part in have or ("full" in have and part != "inner"):
                continue
            have.add(part)
            if node is file.root:
                continue
            if part == "full" and _POSITION_MACRO.search(file.part(node, "full")):
                self.observes = True
            # Enclosing items decide what this one is (cfg, generics, the impl's type).
            parent = node.parent
            if parent is not None:
                if parent.kind == "mod":
                    work.append((parent, "head"))
                    if parent.inner:
                        work.append((parent, "inner"))
                elif parent.kind == "impl":
                    work.append((parent, "head"))
                elif parent.kind in ("trait", "fn", "macro", "foreign"):
                    work.append((parent, "full"))
                elif parent is file.root and parent.inner:
                    work.append((parent, "inner"))
            if node.kind == "macro_rules":
                self.macros.add(node.name)
            self.chain(rel)
            source = (rel, node.locator)
            for item in self.node_items(rel, file).get(node.locator, []):
                deps = item["deps"] | item["bdeps"] if part == "full" else item["deps"]
                for module, name in item["lookups"]:
                    self.names.add(name)
                    self.scopes.setdefault(module, False)
                if part == "full":
                    if any(json.loads(p)["early"] for p in item["probes"]):
                        # An earlier probe step could find a newly imported trait.
                        self.scopes[item["mod"]] = True
                    self.probes.update(item["probes"])
                    if item["observes"]:
                        self.observes = True
                for relation, key in deps:
                    target = self.key_node(key)
                    if target is None:
                        continue
                    target_rel, target_node = target
                    reached = (target_rel, target_node.locator)
                    if self.reach is not None and part == "full" and not self.reach.follows(source, reached):
                        continue
                    if relation == "fn" and self.callee_bodies and (
                            self.reach is None or target_node.kind != "fn" or self.reach.enters(reached)):
                        wanted = "full"
                    elif relation == "fn":
                        target_file = self.file(target_rel)
                        header = target_file.part(target_node, "sig") if target_file else ""
                        wanted = "full" if re.search(r"\bimpl\b|\basync\b", header) else "sig"
                        wanted = wanted if target_node.kind == "fn" else "full"
                    elif relation == "head":
                        wanted = "head" if target_node.kind == "impl" else "full"
                    else:
                        wanted = "full"
                    if self.within is not None:
                        wanted = self.within(target_rel, target_node.locator, wanted)
                        if wanted is None:
                            continue
                    if target_rel == rel:
                        work.append((target_node, wanted))
                    else:
                        self.need(target_rel, target_node, wanted)
            if rel in self.whole:
                return

    def chain(self, rel: str) -> None:
        """The `mod` declarations, up to the crate root, that compile this file."""
        if rel in self._chained:
            return
        self._chained.add(rel)
        module = self.inventory.file_modules.get(rel)
        parent_key = self.inventory.modules[module]["parent"] if module is not None else None
        if module is not None and parent_key is None:
            return
        parent = self.inventory.modules.get(parent_key) if parent_key is not None else None
        if parent is not None:
            name = self.inventory.modules[module]["name"]
            parent_file = self.file(parent["file"])
            container = parent_file.module(parent["chain"]) if parent_file else None
            found = [c for c in (container.children if container else []) if c.kind == "mod" and c.name == name]
            if len(found) == 1:
                self.need(parent["file"], found[0], "full")
                return
        # No `mod` declares it: a file another file's `include!` compiles in place.
        included = self._included(rel)
        if included is not None:
            owner, node = included
            self._includes[rel] = owner
            self.need(self.inventory.modules[owner]["file"], node, "full")
        elif module is None:
            self.keep_whole(rel, "no compiler module for this file")
        elif parent:
            self.keep_whole(parent["file"], f"module declaration of {rel} not found")

    def _included(self, rel: str):
        """(module, `include!` item) when exactly one module's file includes `rel` by a
        literal path, among the modules the compiler places its items in."""
        import posixpath
        owners = set()
        for key in self.inventory.by_file.get(rel, []):
            module = self.inventory.modules.get(self.inventory.items[key]["mod"])
            while module is not None and module["file"] == rel:
                module = self.inventory.modules.get(module["parent"]) if module["parent"] else None
            if module is not None:
                owners.add(module["key"])
        found = []
        for owner in sorted(owners):
            record = self.inventory.modules[owner]
            file = self.file(record["file"])
            container = file.module(record["chain"]) if file else None
            for child in (container.children if container else []):
                if child.kind != "macro" or child.name != "include":
                    continue
                literal = re.search(r'include\s*!\s*\(\s*"([^"\\]+)"\s*\)', file.kept[child.start:child.end])
                if literal and posixpath.normpath(
                        posixpath.join(posixpath.dirname(record["file"]), literal.group(1))) == rel:
                    found.append((owner, child))
        return found[0] if len(found) == 1 else None

    # --- output

    def entries(self, checker, crate_dirs: list[str], scope_dir: str,
                own_target=LEGACY) -> tuple[list[dict], dict[str, bytes]]:
        """Manifest inputs and the item tables they name (by address).

        `own_target` is the test target the record's binary is built from (`None` for a
        library's unit tests): the guard then reads only the Rust files that binary compiles
        (`own_files`). Left out, the guard reads every file under its directories."""
        self.settle()
        tables: dict[str, bytes] = {}
        inputs: list[dict] = []
        if self.observes:
            for rel in list(self.parts):
                self.keep_whole(rel, "executed code observes source positions")
        names = Names.of(self.names)
        inert_names: set[str] = set()
        selected: set[tuple[str, str]] = set()
        scope_files: dict[str, list[list]] = {}
        for module_key, traits in sorted(self._scope_closure().items()):
            module = self.inventory.modules.get(module_key)
            if module is None:
                continue
            scope_files.setdefault(module["file"], []).append([module["chain"], traits])
            if not module["chain"]:
                # A file the module includes is part of the same scope.
                for rel, owner in sorted(self._includes.items()):
                    if owner == module_key and [[], traits] not in scope_files.setdefault(rel, []):
                        scope_files[rel].append([[], traits])
        for rel in sorted(set(self.parts) | set(scope_files)):
            if rel in self.whole or unbound(rel):
                # An assurance output (`derived_outputs.ASSURANCE_OUTPUTS`) is never an input:
                # the code that reads it is bound, the data it was written with is not.
                continue
            file = self.file(rel)
            if file is None:
                continue
            table = list(file.by_locator)
            position = {locator: i for i, locator in enumerate(table)}
            select = {}
            for part in PARTS:
                chosen = sorted(position[loc] for loc, parts in self.parts.get(rel, {}).items()
                                if part in parts and loc in position
                                and (part in ("full", "inner") or "full" not in parts))
                if part == "inner" and "" in self.parts.get(rel, {}) and "inner" in self.parts[rel][""]:
                    chosen = [-1] + chosen
                if chosen:
                    select[part] = chosen
            data = canonical(table)
            address = sha(data)
            tables[address] = data
            entry = {"kind": "rust_items", "path": rel, "role": "compile",
                     "file": checker.input_digest("file", rel), "table": address,
                     "select": select, "scopes": scope_files.get(rel, [])}
            entry["inert"] = inert_macro_names(self.root, checker, crate_dirs, [
                path for chain, _ in entry["scopes"] if (module := file.module(chain)) is not None
                for path in invoked_macros(file, module)])
            inert_names.update(entry["inert"])
            selected.update((rel, table[i]) for i in select.get("full", ()))
            entry["digest"] = items_digest(file, table, entry, names)
            inputs.append(entry)
        for rel, reason in sorted(self.whole.items()):
            if unbound(rel):
                continue
            if (self.root / rel).is_file():
                inputs.append({"kind": "evidence_file", "path": rel, "role": "compile",
                               "digest": checker.input_digest("evidence_file", rel)})
            self.reasons.append(f"{rel}: {reason}")
        inputs.append({"kind": "rust_names", "path": scope_dir, "role": "selection",
                       **names.entry(), "digest": sha(canonical(names.entry()))})
        spec = self.guard_spec(crate_dirs)
        # An inert macro's definition is what keeps its invocations out of the scope rows.
        spec["macros"] = sorted(set(spec["macros"]) | inert_names)
        guard = {"kind": "rust_guards", "path": scope_dir, "role": "selection", "dirs": sorted(crate_dirs),
                 "spec": spec, "tree": guard_tree(checker, crate_dirs)}
        if own_target is not LEGACY:
            guard["own_target"] = own_target
        guard["digest"] = sha(canonical(guard_results(self.root, checker, spec, crate_dirs,
                                                      own_target=own_target, selected=selected)))
        inputs.append(guard)
        return inputs, tables

    def _scope_closure(self) -> dict[str, bool]:
        """Scope guards, through glob imports and the paths of the imports they keep."""
        from rust_items import use_bindings
        scopes = dict(self.scopes)
        work = list(scopes)
        followed: set[tuple[str, str]] = set()
        while work:
            module = work.pop()
            for source in self.inventory.globs.get(module, ()):
                traits = scopes[module] or scopes.get(source, False)
                if source not in scopes or (traits and not scopes[source]):
                    scopes[source] = traits
                    work.append(source)
            record = self.inventory.modules.get(module)
            file = self.file(record["file"]) if record else None
            container = file.module(record["chain"]) if file else None
            if container is None:
                continue
            for child in container.children:
                if child.kind != "use" or (record["file"], child.locator) in followed:
                    continue
                bound, glob = use_bindings(file.part(child, "full"))
                if not (glob or scopes[module] or bound & self.names):
                    continue
                followed.add((record["file"], child.locator))
                for item in self.node_items(record["file"], file).get(child.locator, []):
                    for target, name in item["lookups"]:
                        self.names.add(name)
                        if target not in scopes:
                            scopes[target] = False
                            work.append(target)
        return scopes

    def guard_spec(self, crate_dirs: list[str]) -> dict:
        inherent, impls = set(), set()
        for text in self.probes:
            probe = json.loads(text)
            heads = {name for _, name in probe["heads"]}
            for key, name in probe["heads"]:
                if key:
                    inherent.add((probe["name"], name, crate_dir(self.root, key.rsplit(":", 1)[0])))
            if not probe["early"]:
                # Found at the first step: only a same-named inherent item preempts it.
                continue
            concrete = sorted(heads - {"*"})
            for _, trait in probe["resolved"]:
                if concrete:
                    impls.add((trait, tuple(concrete), False))
            for _, trait in probe["traits"]:
                impls.add((trait, tuple(sorted(heads)), "*" in heads))
        return {"inherent": sorted(map(list, inherent)), "impls": sorted([t, list(h), o] for t, h, o in impls),
                "macros": sorted(self.macros)}


# ---------------------------------------------------------------------- digests

def items_digest(file: File, table: list[str], entry: dict, names) -> str:
    """The digest of an entry's selected parts and scopes in `file`; `KeyError` if gone."""
    rows = []
    for part in PARTS:
        for index in entry["select"].get(part, []):
            locator = "" if index == -1 else table[index]
            digest = file.digest(locator, part)
            if digest is None:
                raise KeyError(f"{locator} is gone")
            rows.append([locator, part, digest])
    for chain, traits in entry["scopes"]:
        module = file.module(chain)
        if module is None:
            raise KeyError(f"module {'::'.join(chain)} is gone")
        rows.append(["scope", chain, traits, scope_entries(file, module, names, traits, entry.get("inert") or ())])
    return sha(canonical(rows))


def _rust_files(checker, dirs: list[str]) -> list[str]:
    """The Rust files a guard reads under `dirs`; an assurance output is none of them."""
    files = []
    for directory in dirs:
        files.extend(rel for rel in checker.members(directory) if rel.endswith(".rs") and not unbound(rel))
    return sorted(set(files))


# Guard trees and indexes of pinned checkouts (`evidence_manifests.pinned_checkout`).
_PINNED_GUARDS: dict[tuple, object] = {}


def guard_tree(checker, dirs: list[str]) -> str:
    # A checker reads one state of the tree: many records share the same directories, and
    # every checker of a pinned checkout reads the same Rust files (none is a run output).
    from evidence_manifests import pin_key
    pin = pin_key(checker.root)
    cache = checker.__dict__.setdefault("_guard_trees", {}) if pin is None else _PINNED_GUARDS
    key = tuple(dirs) if pin is None else (pin, "tree", tuple(dirs))
    if key not in cache:
        cache[key] = sha(canonical([[rel, checker.input_digest("file", rel)] for rel in _rust_files(checker, dirs)]))
    return cache[key]


# Every module whose code reaches a stored digest: the item digests themselves, the Rust item
# reader, the derived-output rule that excludes run outputs from inputs, and the manifest code
# whose pin key and receipts the digest keys are built from.
_DIGEST_SOURCES = (
    "evidence_items.py",
    "rust_items.py",
    "_rust_source.py",
    "derived_outputs.py",
    "evidence_manifests.py",
)
_DIGESTS: dict[str, dict] = {}
_DIGESTS_USED: dict[str, set[str]] = {}


def _digest_code() -> str:
    """Identifies the code that computes the digests below: a change to any of its sources
    starts an empty store, so a stored digest never outlives the code that made it."""
    here = Path(__file__).resolve().parent
    return sha(b"".join(sha((here / name).read_bytes()).encode() for name in _DIGEST_SOURCES))


@functools.cache
def _digest_version() -> str:
    return _digest_code()[:20]


def _digest_path(root: Path) -> Path:
    return root / ".cache" / "evidence-items" / f"digests-{_digest_version()}.json"


def _stored_digest(root: Path, key: str) -> str | None:
    """A digest earned in an earlier run, by the content id of everything it read."""
    base = str(root)
    if base not in _DIGESTS:
        try:
            loaded = json.loads(_digest_path(root).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = {}
        _DIGESTS[base] = loaded if isinstance(loaded, dict) else {}
        _DIGESTS_USED[base] = set()
    value = _DIGESTS[base].get(key)
    if isinstance(value, str):
        _DIGESTS_USED[base].add(key)
        return value
    return None


def _store_digest(root: Path, key: str, value: str) -> None:
    _stored_digest(root, key)
    _DIGESTS[str(root)][key] = value
    _DIGESTS_USED[str(root)].add(key)


def _write_atomically(path: Path, text: str) -> None:
    """Write `text` to `path` through a temporary name no concurrent run shares, then replace."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_digests(root: Path) -> None:
    """Write the digests this run read or earned; those it did not touch are dropped."""
    base = str(root)
    if base not in _DIGESTS:
        return
    used = _DIGESTS_USED[base]
    kept = {key: value for key, value in _DIGESTS[base].items() if key in used}
    path = _digest_path(root)
    try:
        if kept and kept != _read_json(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomically(path, json.dumps(kept, sort_keys=True))
        for old in path.parent.glob("digests-*.json"):
            if old != path:
                old.unlink(missing_ok=True)
    except OSError:
        pass


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_FACTS: dict[tuple, dict] = {}
# Facts are a pure function of a file's bytes: kept across processes, keyed by content.
_FACTS_VERSION = 2
_DISK_FACTS: dict[str, dict] | None = None
_DISK_DIRTY = [False]


def _facts_cache_path(root: Path) -> Path:
    return root / ".cache" / "evidence-items" / f"facts-v{_FACTS_VERSION}.json"


def _disk_facts(root: Path) -> dict[str, dict]:
    global _DISK_FACTS
    if _DISK_FACTS is None:
        try:
            _DISK_FACTS = json.loads(_facts_cache_path(root).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _DISK_FACTS = {}
    return _DISK_FACTS


def save_facts(root: Path) -> None:
    """Write the content-keyed facts cache, if this process added to it."""
    if not _DISK_DIRTY[0] or _DISK_FACTS is None:
        return
    path = _facts_cache_path(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomically(path, json.dumps(_DISK_FACTS, sort_keys=True))
        _DISK_DIRTY[0] = False
    except OSError:
        pass


def _facts(root: Path, checker, rel: str) -> dict:
    """A file's inherent items, trait impls, macros and alias names, once per file state."""
    digest = checker.input_digest("file", rel)
    key = (rel, digest)
    if key not in _FACTS:
        stored = _disk_facts(root).get(digest) if isinstance(digest, str) else None
        if stored is not None:
            facts = {"aliases": set(stored["aliases"]), "unreadable": stored["unreadable"],
                     "refs": stored["refs"], "mods": stored["mods"], "inert": set(stored["inert"]),
                     **{k: [tuple(x) for x in stored[k]] for k in ("inherent", "impls", "macros")}}
        else:
            facts = _parse_facts(checker.path(rel), digest)  # the file the digest was read from
            if isinstance(digest, str):
                _disk_facts(root)[digest] = {**facts, "aliases": sorted(facts["aliases"]),
                                             "inert": sorted(facts["inert"])}
                _DISK_DIRTY[0] = True
        _FACTS[key] = facts
    return _FACTS[key]


def _parse_facts(path: Path, digest) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    facts = {"aliases": set(re.findall(r"\btype\s+([A-Za-z_][A-Za-z0-9_]*)", text)),
             # Files this one can pull in: a string naming a Rust file (`#[path]`, `include!`) and
             # the out-of-line modules it declares, over-approximated from the text.
             "refs": sorted(set(re.findall(r'"([^"\n\\]*\.rs)"', text))),
             "mods": sorted(set(re.findall(r"\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", text))),
             "inherent": [], "impls": [], "macros": [], "inert": set(), "unreadable": None}
    try:
        file = parse(path)
    except ParseError:
        facts["unreadable"] = digest
    else:
        for node in _walk(file.root):
            if node.kind == "impl":
                trait, head, _ = impl_parts(node.name)
                if trait is None:
                    facts["inherent"].extend((head, c.name, c.locator) for c in node.children)
                else:
                    facts["impls"].append((trait, head, node.locator))
            elif node.kind == "macro_rules":
                facts["macros"].append((node.name, node.locator, sha(file.part(node, "full").encode())))
                if const_only_macro(file, node):
                    facts["inert"].add(node.locator)
    return facts


_ROOT_DIRS = ("tests", "benches", "examples")


def _own_base(root: Path, checker, dirs: list[str], files: list[str]) -> tuple[dict, dict, set[str]]:
    """What `own_files` shares between targets: the root files of `files` (file -> the target stem
    it is the root of, `None` for a bench or example), the targets by stem, and the roots the
    other files pull in. Once per checker, directories and file list: it reads no target."""
    cache = checker.__dict__.setdefault("_own_bases", {})
    key = tuple(dirs), tuple(files)
    if key not in cache:
        prefixes = {"" if d in (".", "") else re.escape(d.rstrip("/")) + "/" for d in dirs}
        pattern = re.compile(f"(?:{'|'.join(sorted(prefixes))})({'|'.join(_ROOT_DIRS)})/([^/]+)\\.rs") if dirs else None
        roots: dict[str, str | None] = {}
        for rel in files:
            m = pattern.fullmatch(rel) if pattern else None
            if m:
                roots[rel] = m.group(2) if m.group(1) == "tests" else None
        by_stem: dict[str, list[str]] = {}
        for rel, stem in roots.items():
            if stem is not None:
                by_stem.setdefault(stem, []).append(rel)
        kept = [rel for rel in files if rel not in roots]
        pulled = _pull_roots(root, checker, kept, roots, set(kept), set())
        cache[key] = roots, by_stem, pulled
    return cache[key]


def _pull_roots(root: Path, checker, work: list[str], roots: dict, seen: set[str], pulled: set[str]) -> set[str]:
    """The root files the files of `work` can pull in, and the roots those pull in, added to `pulled`."""
    work = list(work)
    seen = set(seen) | pulled
    while work:
        rel = work.pop()
        facts = _facts(root, checker, rel)
        folder = posixpath.dirname(rel)
        named = {posixpath.normpath(posixpath.join(folder, ref)) for ref in facts["refs"]}
        named |= {posixpath.join(folder, f"{name}.rs") for name in facts["mods"]}
        for target in sorted(named & roots.keys() - seen):
            seen.add(target)
            pulled.add(target)
            work.append(target)
    return pulled


def own_files(root: Path, checker, dirs: list[str], files: list[str], own_target: str | None) -> list[str]:
    """The Rust files of `files` that the binary of test target `own_target` compiles.

    A top-level file of a crate's `tests/`, `benches/` or `examples/` is the root of a binary of
    its own; the binary of another target never reads it. It is kept when it is the target's own
    root (`own_target`, `None` for a library's unit tests) or when a kept file can pull it in: a
    string that names it (`#[path]`, `include!`) or a `mod` declaring a file of that name."""
    roots, by_stem, base = _own_base(root, checker, dirs, files)
    pulled = set(base)
    if own_target is not None and by_stem.get(own_target):
        own = sorted(by_stem[own_target])
        pulled.update(_pull_roots(root, checker, own, roots, set(own), set(base)))
        pulled.update(own)
    return [rel for rel in files if rel not in roots or rel in pulled]


def _guard_index(root: Path, checker, dirs: list[str]) -> dict:
    """The facts of every Rust file under `dirs`, indexed by name; once per checker and `dirs`,
    or once per pinned checkout and `dirs` (no Rust file is a run output). A target's own files
    are a subset of these: `alias_files` and the row lists name the files they come from."""
    from evidence_manifests import pin_key
    pin = pin_key(checker.root)
    cache = checker.__dict__.setdefault("_guard_indexes", {}) if pin is None else _PINNED_GUARDS
    key = tuple(dirs) if pin is None else (pin, tuple(dirs))
    if key not in cache:
        index = {"aliases": {}, "alias_files": {}, "alias_any": {}, "unreadable": [], "inherent": {},
                 "impls": {}, "macros": {}, "inert": set()}
        files = _rust_files(checker, dirs)
        for rel in files:
            facts = _facts(root, checker, rel)
            directory = next((d for d in dirs if rel.startswith(d.rstrip("/") + "/")), ".")
            index["aliases"].setdefault(directory, set()).update(facts["aliases"])
            holders = index["alias_files"].setdefault(directory, {})
            for alias in facts["aliases"]:
                holders.setdefault(alias, []).append(rel)
                index["alias_any"].setdefault(alias, []).append(rel)
            if facts["unreadable"] is not None:
                index["unreadable"].append([rel, "file", facts["unreadable"]])
                continue
            for head, name, locator in facts["inherent"]:
                index["inherent"].setdefault(name, []).append((rel, head, locator))
            for trait, head, locator in facts["impls"]:
                index["impls"].setdefault(trait, []).append((rel, head, locator))
            for name, locator, digest in facts["macros"]:
                index["macros"].setdefault(name, []).append([rel, locator, digest])
            index["inert"].update((rel, locator) for locator in facts["inert"])
        index["any_alias"] = set().union(*index["aliases"].values()) if index["aliases"] else set()
        index["files"] = files
        cache[key] = index
        save_facts(root)
    return cache[key]


def _guard_kept(root: Path, checker, dirs: list[str], own_target, index: dict) -> frozenset[str] | None:
    """The files a guard reads: those of the target's binary, or `None` for every file."""
    if own_target is LEGACY:
        return None
    cache = checker.__dict__.setdefault("_guard_kept", {})
    key = tuple(dirs), own_target
    if key not in cache:
        cache[key] = frozenset(own_files(root, checker, dirs, index["files"], own_target))
    return cache[key]


def inert_macro_names(root: Path, checker, dirs: list[str], invoked) -> list[str]:
    """The macros among the invoked paths `invoked` that define nothing nameable, sorted.

    A macro is inert when it is defined under `dirs`, every definition of its name there is
    const-only (`const_only_macro`), and no file under `dirs` is unreadable. The guard binds
    those definitions, so a changed or added one is a change to every record that dropped the
    macro's invocations from its scopes."""
    index = _guard_index(root, checker, dirs)
    if index["unreadable"]:
        return []
    found = set()
    for path in invoked:
        if not inert_invocation(path, {path.split("::")[-1]}):
            continue
        name = path.split("::")[-1]
        definitions = index["macros"].get(name)
        if definitions and all((rel, locator) in index["inert"] for rel, locator, _ in definitions):
            found.add(name)
    return sorted(found)


def guard_results(root: Path, checker, spec: dict, dirs: list[str], *, own_target=LEGACY,
                  selected=None) -> list:
    """What each guard keeps: the inherent items, impls and macros it found.

    With `own_target` (`None` for a library's unit tests) the guard reads the files that
    target's binary compiles (`own_files`), and keeps no row for an item the record already
    binds whole: `selected` holds those `(file, locator)` pairs (a mapping of file to
    locators is accepted)."""
    results = _guard_rows(root, checker, spec, dirs, own_target)
    if own_target is LEGACY or not selected:
        return results
    return drop_selected(results, selected)


def drop_selected(results: list, selected) -> list:
    """`results` without the rows of items in `selected`: the item entry binds their text."""
    if not isinstance(selected, Mapping):
        by_file: dict[str, set[str]] = {}
        for rel, locator in selected:
            by_file.setdefault(rel, set()).add(locator)
        selected = by_file

    def keep(row) -> bool:
        return row[1] not in selected.get(row[0], ())
    inherent, impls, macros = results
    if not any(not keep(row) for _, rows in (*inherent, *impls, *macros) for row in rows):
        return results
    return [[[key, [row for row in rows if keep(row)]] for key, rows in inherent],
            [[key, [row for row in rows if keep(row)]] for key, rows in impls],
            [[key, [row for row in rows if keep(row)]] for key, rows in macros]]


def _guard_rows(root: Path, checker, spec: dict, dirs: list[str], own_target=LEGACY) -> list:
    inherent: dict[tuple, list] = {tuple(g): [] for g in spec["inherent"]}
    impls: dict[tuple, list] = {(t, tuple(h), o): [] for t, h, o in spec["impls"]}
    macros: dict[str, list] = {m: [] for m in spec["macros"]}
    if not (inherent or impls or macros):
        return [[], [], []]
    index = _guard_index(root, checker, dirs)
    kept = _guard_kept(root, checker, dirs, own_target, index)

    def read(rel: str) -> bool:
        return kept is None or rel in kept

    def aliased(holders) -> bool:
        return any(read(rel) for rel in holders)
    alias_files, alias_any = index["alias_files"], index["alias_any"]
    unreadable = [row for row in index["unreadable"] if read(row[0])]
    # The rows a query finds depend on the files read, not on the record asking: records of one
    # target and directories repeat the same queries.
    asked = checker.__dict__.setdefault("_guard_queries", {}).setdefault(
        (tuple(dirs), "all" if kept is None else ("own", own_target)), {})
    # An unreadable file may hold anything: every guard keeps its bytes.
    for bucket in (*inherent.values(), *impls.values(), *macros.values()):
        bucket.extend(unreadable)
    for (method, type_name, directory), bucket in inherent.items():
        query = "inherent", method, type_name, directory
        if query not in asked:
            prefix = directory.rstrip("/") + "/"
            holders = alias_files.get(directory, {})
            asked[query] = [
                [rel, locator] for rel, head, locator in index["inherent"].get(method, ())
                if read(rel) and (directory == "." or rel.startswith(prefix))
                and (head == type_name or head == "*" or aliased(holders.get(head, ())))]
        bucket.extend(asked[query])
    for (name, heads, open_), bucket in impls.items():
        query = "impls", name, heads, open_
        if query not in asked:
            wanted = set(heads)
            asked[query] = [
                [rel, locator] for rel, head, locator in index["impls"].get(name, ())
                if read(rel) and (open_ or head in wanted or head == "*" or aliased(alias_any.get(head, ())))]
        bucket.extend(asked[query])
    for name, bucket in macros.items():
        query = "macros", name
        if query not in asked:
            asked[query] = [row for row in index["macros"].get(name, ()) if read(row[0])]
        bucket.extend(asked[query])
    return [sorted([list(k), sorted(v)] for k, v in inherent.items()),
            sorted([[k[0], list(k[1]), k[2]], sorted(v)] for k, v in impls.items()),
            sorted([k, sorted(v)] for k, v in macros.items())]


def _walk(node):
    for child in node.children:
        yield child
        yield from _walk(child)


# ---------------------------------------------------------------------- checking

class _SelectedFull(Mapping):
    """File -> the locators a manifest binds whole there, read from the item tables when a file
    is asked for. Empty exactly when no entry binds an item whole."""

    def __init__(self, groups: dict[str, list[tuple[str, list[str], list[int]]]]):
        self._groups = groups
        self._read: dict[str, set[str]] = {}

    def fingerprint(self) -> str:
        """Content id of what is selected: item tables are addressed by content."""
        return sha(canonical(sorted((rel, [(address, full) for address, _, full in groups])
                                    for rel, groups in self._groups.items())))

    def __getitem__(self, rel: str) -> set[str]:
        if rel not in self._read:
            self._read[rel] = {table[i] for _, table, full in self._groups[rel] for i in full}
        return self._read[rel]

    def __iter__(self):
        return iter(self._groups)

    def __len__(self) -> int:
        return len(self._groups)


def _selected_fingerprint(chosen) -> str:
    """Content id of the items a manifest binds whole."""
    if isinstance(chosen, _SelectedFull):
        return chosen.fingerprint()
    if isinstance(chosen, Mapping):
        return sha(canonical(sorted((rel, sorted(locators)) for rel, locators in chosen.items())))
    return sha(canonical(sorted(map(list, chosen))))


class ItemChecker:
    """Currency of `rust_items`, `rust_names` and `rust_guards` entries."""

    def __init__(self, checker):
        self.checker = checker
        self.tables: dict[str, list[str]] = {}
        self.names: dict[tuple[int, str], Names] = {}
        self.cache: dict[tuple, bool] = {}
        # Tables of a manifest being published, before they are written.
        self.pending: dict[str, bytes] = {}

    def table(self, address: str) -> list[str]:
        if address not in self.tables:
            data = self.pending.get(address) or self.checker.objects.get(address)
            if sha(data) != address:
                raise ValueError("item table content does not match its address")
            table = json.loads(data)
            if not isinstance(table, list) or not all(isinstance(t, str) for t in table):
                raise ValueError("invalid item table")
            self.tables[address] = table
        return self.tables[address]

    def parsed(self, rel: str) -> File:
        """`rel` parsed once per state of its bytes: many entries select items of one file."""
        key = ("parsed", rel, self.checker.input_digest("file", rel))
        if key not in self.cache:
            self.cache[key] = parse(self.checker.path(rel))
        return self.cache[key]

    def items_current(self, entry: dict, names_entry: dict | None) -> bool:
        return self.item_digest(entry, names_entry) == entry["digest"]

    def item_digest(self, entry: dict, names_entry: dict | None) -> str | None:
        rel = entry["path"]
        try:
            file_digest = self.checker.input_digest("file", rel)
        except (FileNotFoundError, IsADirectoryError):
            return None
        if file_digest == entry["file"]:
            # Unchanged bytes: the table must still exist for later checks.
            self.table(entry["table"])
            return entry["digest"]
        if names_entry is None:
            return None
        name_key = names_entry["bits"], names_entry["filter"]
        key = ("items", rel, file_digest, entry["digest"], name_key)
        if key not in self.cache:
            # The digest is a function of the file's bytes, the entry and the name filter.
            names_id = self.cache.get(("names id", name_key))
            if names_id is None:
                names_id = self.cache[("names id", name_key)] = sha(canonical(names_entry))
            stored_key = sha(canonical(["item", _digest_version(), file_digest, entry, names_id]))
            stored = _stored_digest(self.checker.root, stored_key) if isinstance(file_digest, str) else None
            if stored is not None:
                self.table(entry["table"])
                self.cache[key] = stored
                return stored
            try:
                file = self.parsed(rel)
                if name_key not in self.names:
                    self.names[name_key] = Names.load(names_entry)
                self.cache[key] = items_digest(file, self.table(entry["table"]), entry,
                                               self.names[name_key])
                if isinstance(file_digest, str):
                    _store_digest(self.checker.root, stored_key, self.cache[key])
            except (ParseError, KeyError, IndexError, OSError):
                self.cache[key] = None
        return self.cache[key]

    def guards_current(self, entry: dict, selected=None) -> bool:
        return self.guard_digest(entry, selected) == entry["digest"]

    def selected_full(self, manifest: dict) -> dict[str, set[str]]:
        """The items a manifest binds whole, by file: its item entries already keep their text.
        The locators of a file are read from its table when the file is asked for."""
        key = ("selected", id(manifest["inputs"]))
        held = self.cache.get(key)
        if held is None or held[0] is not manifest["inputs"]:
            groups: dict[str, list[tuple[str, list[str], list[int]]]] = {}
            for entry in manifest["inputs"]:
                if entry["kind"] == "rust_items" and entry["select"].get("full"):
                    groups.setdefault(entry["path"], []).append(
                        (entry["table"], self.table(entry["table"]), entry["select"]["full"]))
            held = self.cache[key] = (manifest["inputs"], _SelectedFull(groups))
        return held[1]

    def _drops(self, results: list, selected: Mapping) -> bool:
        """Whether `selected` holds an item that some row of `results` names."""
        held = self.cache.get(("row locators", id(results)))
        if held is None or held[0] is not results:
            rows: dict[str, set[str]] = {}
            inherent, impls, macros = results
            for _, found in (*inherent, *impls, *macros):
                for row in found:
                    rows.setdefault(row[0], set()).add(row[1])
            held = self.cache[("row locators", id(results))] = results, rows
        return any(not locators.isdisjoint(selected.get(rel, ())) for rel, locators in held[1].items())

    def _kept_digest(self, results: list, selected: Mapping) -> str:
        """`sha(canonical(drop_selected(results, selected)))`, assembled from the encoding of each
        row, which is kept per `results`: the rows are lists of strings, so the encoding of the
        whole is the join of its parts."""
        held = self.cache.get(("row encodings", id(results)))
        if held is None or held[0] is not results:
            def encode(value) -> str:
                return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
            sections = [[(encode(key), [(row[0], row[1], encode(row)) for row in rows]) for key, rows in section]
                        for section in results]
            held = self.cache[("row encodings", id(results))] = results, sections
        parts = []
        for section in held[1]:
            groups = []
            for key, rows in section:
                kept = ",".join(text for rel, locator, text in rows if locator not in selected.get(rel, ()))
                groups.append(f"[{key},[{kept}]]")
            parts.append("[" + ",".join(groups) + "]")
        return sha(("[" + ",".join(parts) + "]").encode())

    def _spec_key(self, spec: dict) -> str:
        """`canonical(spec)`, once per spec object (a manifest's specs are loaded once)."""
        held = self.cache.setdefault(("spec keys",), {})
        found = held.get(id(spec))
        if found is None or found[0] is not spec:
            found = held[id(spec)] = spec, canonical(spec)
        return found[1]

    def guard_digest(self, entry: dict, selected=None) -> str:
        """The digest of what a guard keeps now. `selected` is the manifest's whole items (or a
        function that gives them), read only when the entry drops those rows."""
        dirs = entry["dirs"]
        tree = guard_tree(self.checker, dirs)
        if tree == entry["tree"]:
            return entry["digest"]
        own = entry.get("own_target", LEGACY)
        chosen = None
        if own is not LEGACY:
            chosen = selected() if callable(selected) else selected
        # What a guard keeps is a function of its spec, directories and target alone: records
        # that bind the same guard at different digests share one reading.
        spec_key = self._spec_key(entry["spec"])
        # The digest is a function of the Rust files under the directories (`tree` names each
        # by content), the guard and the items the manifest binds whole.
        stored_key = sha(canonical(["guard", _digest_version(), spec_key.decode(), list(dirs),
                                    "legacy" if own is LEGACY else ["own", own], tree,
                                    _selected_fingerprint(chosen) if chosen else None]))
        stored = _stored_digest(self.checker.root, stored_key)
        if stored is not None:
            return stored
        result = self._guard_digest(spec_key, entry["spec"], dirs, own, chosen)
        _store_digest(self.checker.root, stored_key, result)
        return result

    def _guard_digest(self, spec_key, spec: dict, dirs: list[str], own, chosen) -> str:
        key = ("guards", spec_key, tuple(dirs), own)
        if key not in self.cache:
            results = guard_results(self.checker.root, self.checker, spec, dirs, own_target=own)
            self.cache[key] = results, sha(canonical(results))
        results, whole = self.cache[key]
        if own is not LEGACY:
            if chosen and not isinstance(chosen, Mapping):
                kept = drop_selected(results, chosen)
                if kept is not results:
                    return sha(canonical(kept))
            elif chosen and self._drops(results, chosen):
                return self._kept_digest(results, chosen)
        return whole
