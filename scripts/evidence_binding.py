"""How an evidence record's inputs are bound, below the granularity of a whole file.

* a test target's guard reads only the files that target's binary compiles (`own_target`);
* a `Cargo.toml` is bound as the build of the record's executable reads it (`bind_cargo`): the
  package version only when a bound text reads it, development dependencies only of a package
  whose tests are built, and a seam feature that only switches items on is not an input
  (`inert_feature`).

Earning applies them to every new manifest (`evidence_earning.select_items`).
"""
from __future__ import annotations

import hashlib
import json
import re
import tomllib
from pathlib import Path


class Mismatch(RuntimeError):
    """A manifest whose bytes are not the ones its entry names."""


# A bound text that reads the package version (through `CARGO_PKG_*` or a macro that expands to it).
_VERSION_READ = re.compile(r"CARGO_PKG_|\bcrate_(?:version|authors|description)\s*!")
# A bound text that reads a manifest as data.
_MANIFEST_READ = re.compile(r"Cargo\.toml|CARGO_MANIFEST")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def own_target(tree: Path, dirs: list[str], artifact: dict):
    """The test target a guard may confine itself to: `None` for a library's unit tests, the
    target's name for a test whose root file the tree has, and `LEGACY` (the guard reads
    everything) when the root cannot be found."""
    from evidence_items import LEGACY
    if artifact.get("target_kind") == "lib":
        return None
    name = artifact.get("target_name")
    if artifact.get("target_kind") == "test" and isinstance(name, str) and name and any(
            (tree / d / "tests" / f"{name}.rs").is_file() for d in dirs):
        return name
    return LEGACY


def _closing(text: str, start: int) -> int:
    """The end of the bracket group opening at the first bracket at or after `start`."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] in "([{":
            depth += 1
        elif text[index] in ")]}":
            depth -= 1
            if depth == 0:
                return index + 1
    return len(text)


def feature_only_enables(source: str, feature: str) -> bool:
    """Whether every mention of `feature` in a crate's Rust `source` is a positive condition.

    A feature that only switches items on cannot change what code outside those items does.
    A mention under `not(...)`, in a runtime `cfg!`, in `cfg_attr` (which can switch off an
    attribute) or outside any cfg predicate is not positive; neither is a build script reading
    the feature."""
    if "CARGO_FEATURE_" in source:
        return False
    for match in re.finditer(r'feature\s*=\s*"%s"' % re.escape(feature), source):
        opening = max(source.rfind(head, 0, match.start()) for head in ("#[", "#![", "cfg!(", "cfg_attr("))
        if opening < 0:
            return False
        group = source[opening:_closing(source, opening)]
        if match.start() >= opening + len(group) or re.search(r"\bnot\s*\(|\bcfg!\s*\(|cfg_attr", group):
            return False
    return True


def inert_feature(tree: Path, crate: str, feature: str, named, cache: dict | None = None) -> bool:
    """Whether enabling `feature` of the workspace crate `crate` changes nothing a record binds.

    The feature must only enable other inert features of workspace crates (`[]` is
    the common case), nothing in the crate may switch behavior off by it
    (`feature_only_enables`, over every Rust file of the crate), and no bound text may name
    it or a feature it enables (`named(feature)`): an item gated on it that the record
    selected, or a scope row that lists one, would be one the feature adds. Items it adds
    that nothing bound names were already in the guards, which read every file's text
    whether or not it is compiled.

    `cache` keeps the part that reads the tree, per (crate, feature): it must be that
    tree's alone."""
    key = crate, feature
    if cache is None:
        closure = _feature_closure(tree, crate, feature, frozenset(), None)
    else:
        if key not in cache:
            cache[key] = _feature_closure(tree, crate, feature, frozenset(), cache)
        closure = cache[key]
    return closure is not None and not any(named(name) for name in closure)


def _feature_closure(tree: Path, crate: str, feature: str, seen: frozenset, cache: dict | None):
    """The features `feature` stands for (itself and what it enables) when the tree switches
    nothing off by them; `None` when it does."""
    if (crate, feature) in seen:
        return frozenset()
    directory = tree / "crates" / crate
    try:
        package = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if package.get("package", {}).get("name") != crate or feature not in package.get("features", {}):
        return None
    closure = {feature}
    seen = seen | {(crate, feature)}
    for implied in package["features"][feature]:
        if implied.startswith("dep:") or "?/" in implied:
            return None
        other, slash, name = implied.partition("/")
        part = _feature_closure(tree, other if slash else crate, name if slash else implied, seen, None)
        if part is None:
            return None
        closure |= part
    sources = [path for path in sorted(directory.rglob("*.rs")) if "target" not in path.relative_to(directory).parts]
    if not all(feature_only_enables(path.read_text(encoding="utf-8", errors="replace"), feature) for path in sources):
        return None
    return frozenset(closure)


# The features of the workspace's seam crates that a bound manifest may gain or lose without
# a record being owed, when `inert_feature` holds: they only switch on items for tests.
INERT_FEATURES = ("test-util",)


def _dependency_names(table: dict) -> set[str]:
    """The names of the dependencies a manifest declares, in any table."""
    names: set[str] = set()
    owners = [table, *[v for v in (table.get("target") or {}).values() if isinstance(v, dict)]]
    for owner in owners:
        for name in ("dependencies", "build-dependencies", "dev-dependencies"):
            if isinstance(owner.get(name), dict):
                names.update(owner[name])
    if isinstance((table.get("workspace") or {}).get("dependencies"), dict):
        names.update(table["workspace"]["dependencies"])
    return names


def scope_rows(parsed, names):
    """A function giving the scope rows an item entry binds, in the file `parsed(path)`."""
    from rust_items import scope_entries

    def rows(entry: dict) -> list:
        file = parsed(entry["path"])
        return [scope_entries(file, module, names, traits, entry.get("inert") or ())
                for chain, traits in entry["scopes"] if (module := file.module(chain)) is not None]
    return rows


def entry_flags(tree: Path, table, parsed, scopes=None):
    """`flags(entry)` as `bind_cargo` reads it from the bound texts themselves: whether they
    read the package version, read a manifest as data, and name a feature (`has(feature)`).

    The texts are an item entry's selected parts and its scope rows (`scopes(entry)`, bound
    text as well), and the whole of a Rust file bound as a file."""
    def flags(entry: dict):
        texts: list[str] = []
        if entry["kind"] == "rust_items":
            file, locators = parsed(entry["path"]), table(entry["table"])
            for part, indexes in entry["select"].items():
                texts += [file.part(file.root if i == -1 else file.by_locator[locators[i]], part) for i in indexes]
            if scopes is not None:
                texts.append(json.dumps(scopes(entry)))
        elif entry["kind"] == "evidence_file" and entry["path"].endswith(".rs") and (tree / entry["path"]).is_file():
            texts.append((tree / entry["path"]).read_text(encoding="utf-8", errors="replace"))
        return (any(_VERSION_READ.search(text) for text in texts), any(_MANIFEST_READ.search(text) for text in texts),
                lambda feature: any(f'"{feature}"' in text for text in texts))
    return flags


def bind_cargo(tree: Path, inputs: list[dict], artifact: dict, table, parsed, scopes=None, *, flags=None,
               features: dict | None = None, entries: dict | None = None) -> list[dict]:
    """`inputs` with each `Cargo.toml` bound whole replaced by its projection as the build reads
    it, computed from `tree`'s bytes (which must be the bound ones; `Mismatch` otherwise).

    Which parts of a manifest a build reads depends on the record: the package version only
    when a bound text reads `CARGO_PKG_*`; the development dependencies only of a package whose
    tests are built; the declaration of the record's own test target only; the features a
    development dependency enables only when something bound could tell (`inert_feature`). A
    record whose bound text reads a manifest as data keeps the bytes.

    `scopes(entry)` gives an item entry's scope rows, which are bound text as well. `flags`
    replaces `entry_flags` (a migration over many records of one tree answers it from what it
    has already read); `features` and `entries` keep what is read from the tree, and the
    projections, across the records of one tree."""
    from evidence_recipes import cargo_entry, cargo_options
    flags = flags or entry_flags(tree, table, parsed, scopes)
    reads_version = reads_manifest = False
    named = []
    for entry in inputs:
        if entry["kind"] not in ("rust_items", "evidence_file"):
            continue
        version, manifest, has = flags(entry)
        reads_version |= version
        reads_manifest |= manifest
        named.append(has)
    mentioned = lambda feature: any(has(feature) for has in named)  # noqa: E731
    built = {t["crate"] for t in artifact.get("build_targets") or [] if isinstance(t, dict)} | {artifact.get("crate")}
    out = []
    for entry in inputs:
        if entry["kind"] != "evidence_file" or entry["path"].rsplit("/", 1)[-1] != "Cargo.toml":
            out.append(entry)
            continue
        path = entry["path"]
        data = (tree / path).read_bytes()
        if _sha(data) != entry["digest"]:
            raise Mismatch(f"{path}: the build commit's bytes are not the bound manifest")
        if reads_manifest:
            out.append(entry)
            continue
        manifest = entries[path, "table"] if entries is not None and (path, "table") in entries else None
        if manifest is None:
            manifest = tomllib.loads(data.decode("utf-8"))
            if entries is not None:
                entries[path, "table"] = manifest
        package = manifest.get("package", {}).get("name")
        target = (artifact.get("target_name")
                  if artifact.get("target_kind") == "test" and package == artifact.get("crate") else None)
        inert = {name: [f for f in INERT_FEATURES if inert_feature(tree, name, f, mentioned, features)]
                 for name in _dependency_names(manifest)}
        source = target is not None and (tree / path).parent.joinpath("tests", f"{target}.rs").is_file()
        options = cargo_options(
            selected=package is None or package in built, target=target, version=reads_version, target_file=source,
            inert_features={name: found for name, found in inert.items() if found})
        key = path, json.dumps(options, sort_keys=True)
        if entries is None or key not in entries:
            projected = cargo_entry(path, data, options)
            if entries is not None:
                entries[key] = projected
        else:
            projected = entries[key]
        out.append({**projected, "role": entry["role"]})
    return out
