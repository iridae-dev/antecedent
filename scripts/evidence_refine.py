"""Narrow an earned record's inputs to what its execution actually depended on, without
re-running anything.

A record earned before a precision rule existed binds inputs the rule would now drop or
bind more finely. Its manifest still records everything needed to apply the rule: the
commit its Nix build used, the items its run executed (item tables and selections), and
every input's digest at that commit. Refinement checks out that commit, recomputes the
reads the earn-time analysis saw there, and rewrites the manifest's inputs:

* `assurance/fingerprint_inputs.toml` bound whole becomes the rows of the sources the row's
  dynamic reads consulted (`declarations`), and only those rows' globs stay;
* a data file or directory listing read only at sites outside the executed items, and not
  a fixed or declared input, is dropped; so is a data file bound only as a member of a
  shared test directory that no source of the target reads;
* a Rust file bound whole by raw bytes is bound as code (`text = "rust"`), after checking
  the commit's bytes are the ones bound; one the build never compiled (outside every
  crate's `src/`, not a build script, not read as data) is dropped;
* the guards and manifests are bound as the current rules read them (`rebind`): item macros
  that define nothing leave the scope rows, the guard reads the files the record's binary
  compiles and keeps no row for an item the record binds whole, and a `Cargo.toml` is bound
  as its build reads it.

The record, its fingerprint and its Nix build are unchanged; only inputs it provably did
not depend on are removed, and finer bindings are computed from the same bytes. Nothing
runs. The result is checked like any manifest, against today's tree.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

from evidence_platforms import PLATFORMS

DECLARATIONS = "assurance/fingerprint_inputs.toml"
# Bound whatever the assertion runs (Snapshot's fixed inputs).
FIXED = {".cargo/config.toml", ".cargo/config", "scripts/compile_time_environment.py", "flake.lock",
         "assurance/nix/evidence-target.nix", "assurance/nix/evidence-deps.nix", "assurance/nix/evidence-common.nix",
         "assurance/nix/evidence-driver.nix", "assurance/nix/evidence-toolchain.nix", "scripts/nix_evidence_policy.py",
         "scripts/nix_evidence_deps.py", "assurance/nix/compile-time-reviewed.json", "Cargo.lock"}
# The same inputs on every other earning platform.
FIXED |= {rel for p in PLATFORMS.values() for rel in (*p.recipes, *p.policy_sources, p.registry)}


def _selected_spans(tree: Path, inputs: list[dict], tables) -> tuple[dict[str, list[tuple[int, int]]], set[str]]:
    """The byte spans the executed items cover per file, and files bound whole."""
    from evidence_items import PARTS
    from rust_items import File
    spans: dict[str, list[tuple[int, int]]] = {}
    whole = {i["path"] for i in inputs if i["kind"] == "evidence_file" and i["path"].endswith(".rs")}
    for entry in inputs:
        if entry["kind"] != "rust_items":
            continue
        rel = entry["path"]
        try:
            file = File((tree / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            whole.add(rel)
            continue
        table = tables(entry["table"])
        parts: dict[str, set[str]] = {}
        for part in PARTS:
            for index in entry["select"].get(part, []):
                if index != -1:
                    parts.setdefault(table[index], set()).add(part)
        # As `select_items` decides a read is selected: inside a full item, or a head.
        for locator, chosen in parts.items():
            node = file.by_locator.get(locator)
            if node is None:
                whole.add(rel)
                continue
            spans.setdefault(rel, []).append((node.start, node.end if "full" in chosen else node.head_end))
    return spans, whole


def refine(root: Path, tree: Path, manifest: dict, row: dict, fingerprinter) -> list[dict] | None:
    """Refined inputs for `manifest`, computed in `tree` (a checkout of its build commit);
    `None` when no input changes."""
    from evidence_items import load_inventory
    from evidence_manifests import Checker, declarations_digest, rust_text_digest
    checker = Checker(root)
    inputs = manifest["inputs"]
    with fingerprinter.tracking() as used:
        fingerprinter.parts(row)
    consulted = sorted(used.declaration_sources)
    sites: dict[str, set[tuple[str, int]]] = {}
    for scan, _ in fingerprinter._file_scans.values():
        for source, position, target in scan.sites:
            try:
                sites.setdefault(Path(target).relative_to(tree).as_posix(), set()).add(
                    (Path(source).relative_to(tree).as_posix(), position))
            except ValueError:
                continue
    consumers = {Path(p).relative_to(tree).as_posix() for p in used.data_reads(None) if Path(p).is_relative_to(tree)}
    unread_members = {Path(p).relative_to(tree).as_posix()
                      for p in used.shared_tree_files - used.declared_files - used.data_reads(None)
                      if Path(p).is_relative_to(tree)}
    spans, whole = _selected_spans(tree, inputs, checker.items.table)
    fixtures = set()
    for rel in row.get("fixtures", []):
        fixtures |= {rel, f"{rel}.json"}
    rows = []
    if (tree / DECLARATIONS).is_file():
        import _repo
        rows = _repo.load_toml(tree / DECLARATIONS).get("input", [])
    kept_globs = {p for r in rows if r.get("source") in used.declaration_sources for p in r.get("inputs", [])}
    crate_srcs = sorted({i["path"].rsplit("/src/", 1)[0] for i in inputs if i["kind"] == "rust_items" and "/src/" in i["path"]})
    output = (manifest.get("nix_build") or {}).get("artifact", {}).get("output")
    compiled = None
    if output and (Path(output) / "compiler-inventory").is_dir():
        inventory = load_inventory(Path(output) / "compiler-inventory")
        compiled = set(inventory.by_file) | {m["file"] for m in inventory.modules.values()}

    def selected(source: str, position: int) -> bool:
        if source in whole:
            return True
        return any(lo <= position < hi for lo, hi in spans.get(source, ()))

    out, changed = [], False
    for entry in inputs:
        kind, path = entry["kind"], entry.get("path")
        if kind == "evidence_file" and path == DECLARATIONS:
            out.append(dict(kind="declarations", path=DECLARATIONS, sources=consulted,
                            digest=declarations_digest(tree, consulted), role="identity"))
            changed = True
            continue
        if kind == "glob" and path not in kept_globs:
            changed = True
            continue
        if kind in ("evidence_file", "membership") and path not in FIXED and path not in fixtures \
                and not path.endswith("Cargo.toml") and not path.endswith(".rs"):
            reads = sites.get(path)
            if (path in unread_members and not reads) or (reads and not any(selected(s, p) for s, p in reads)):
                changed = True
                continue
        if kind == "evidence_file" and path.endswith(".rs") and entry.get("text") is None:
            bound = tree / path
            if bound.is_file() and checker_digest(bound) == entry["digest"]:
                if (compiled is not None and path not in compiled and not path.endswith("/build.rs")
                        and not any(path.startswith(f"{c}/src/") for c in crate_srcs) and path not in consumers):
                    changed = True
                    continue
                out.append({**entry, "digest": rust_text_digest(bound.read_text(encoding="utf-8", errors="replace")),
                            "text": "rust"})
                changed = True
                continue
        out.append(entry)
    return out if changed else None


class Mismatch(RuntimeError):
    """A bound digest that its build commit's bytes do not reproduce: the record cannot be
    rebound from them, and nothing is rewritten."""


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


def rebind(root: Path, tree: Path, manifest: dict, *, checker, table, files: dict,
           notes: list[str] | None = None) -> dict | None:
    """`manifest` bound as the current rules read it, computed in `tree` (a checkout of its
    build commit; `checker` reads it, `table` loads an item table, `files` caches its parsed
    files); `None` when it is already so bound.

    Every old digest is reproduced from the commit's bytes first: raw file digests, item
    entries, the guard and each `Cargo.toml`. A digest that is not reproduced raises
    `Mismatch`. Only the manifest's inputs and analyzer change: the record, its fingerprint,
    its Nix build and the stored item tables stay.

    A guard whose results digest is reproduced but whose tree digest is not (the earning
    checkout held a file the commit does not) is bound to the commit's tree, which is what
    the new digests are computed from; `notes` says so."""
    from evidence_items import (LEGACY, Names, guard_results, guard_tree, inert_macro_names, items_digest, sha)
    from evidence_manifests import ANALYZER, canonical
    from rust_items import File, invoked_macros
    if manifest.get("analyzer") == ANALYZER:
        return None
    inputs = manifest["inputs"]
    artifact = (manifest.get("nix_build") or {}).get("artifact") or {}
    names_entry = next((e for e in inputs if e["kind"] == "rust_names"), None)
    names = Names.load(names_entry) if names_entry else None
    guard = next((e for e in inputs if e["kind"] == "rust_guards"), None)
    dirs = guard["dirs"] if guard else []

    def parsed(rel: str) -> File:
        if rel not in files:
            files[rel] = File((tree / rel).read_text(encoding="utf-8"))
        return files[rel]

    out: list[dict] = []
    inert_all: set[str] = set()
    selected: set[tuple[str, str]] = set()
    for entry in inputs:
        if entry["kind"] != "rust_items":
            out.append(entry)
            continue
        path = entry["path"]
        if _sha((tree / path).read_bytes()) != entry["file"]:
            raise Mismatch(f"{path}: the build commit's bytes are not the bound file")
        file, locators = parsed(path), table(entry["table"])
        if items_digest(file, locators, entry, names) != entry["digest"]:
            raise Mismatch(f"{path}: the item digest is not reproduced at the build commit")
        inert = inert_macro_names(root, checker, dirs, [
            name for chain, _ in entry["scopes"] if (module := file.module(chain)) is not None
            for name in invoked_macros(file, module)]) if guard else []
        bound = {**entry, "inert": inert}
        bound["digest"] = items_digest(file, locators, bound, names)
        inert_all.update(inert)
        selected.update((path, locators[i]) for i in entry["select"].get("full", ()))
        out.append(bound)
    if guard is not None:
        if sha(canonical(guard_results(root, checker, guard["spec"], dirs))) != guard["digest"]:
            raise Mismatch("the resolution guard is not reproduced at the build commit")
        if guard_tree(checker, dirs) != guard["tree"] and notes is not None:
            notes.append("the guard's file tree is not the build commit's; bound to the commit's")
        own = own_target(tree, dirs, artifact)
        spec = {**guard["spec"], "macros": sorted(set(guard["spec"]["macros"]) | inert_all)}
        bound = {**guard, "spec": spec, "tree": guard_tree(checker, dirs)}
        if own is not LEGACY:
            bound["own_target"] = own
        bound["digest"] = sha(canonical(guard_results(root, checker, spec, dirs, own_target=own, selected=selected)))
        out[out.index(guard)] = bound
    return bind_cargo(tree, out, artifact, table, parsed, scope_rows(parsed, names))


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


def inert_feature(tree: Path, crate: str, feature: str, texts: list[str], _seen: frozenset = frozenset()) -> bool:
    """Whether enabling `feature` of the workspace crate `crate` changes nothing a record
    whose bound `texts` are given binds.

    The feature must only enable other inert features of workspace crates (`[]` is
    the common case), nothing in the crate may switch behavior off by it
    (`feature_only_enables`, over every Rust file of the crate), and no bound text may name
    it: an item gated on it that the record selected, or a scope row that lists one, would
    be one the feature adds. Items it adds that nothing bound names were already in the
    guards, which read every file's text whether or not it is compiled."""
    if (crate, feature) in _seen:
        return True
    directory = tree / "crates" / crate
    try:
        package = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if package.get("package", {}).get("name") != crate or feature not in package.get("features", {}):
        return False
    quoted = f'"{feature}"'
    if any(quoted in text for text in texts):
        return False
    seen = _seen | {(crate, feature)}
    for implied in package["features"][feature]:
        if implied.startswith("dep:") or "?/" in implied:
            return False
        other, slash, name = implied.partition("/")
        if not (inert_feature(tree, other, name, texts, seen) if slash
                else inert_feature(tree, crate, implied, texts, seen)):
            return False
    sources = [path for path in sorted(directory.rglob("*.rs")) if "target" not in path.relative_to(directory).parts]
    return all(feature_only_enables(path.read_text(encoding="utf-8", errors="replace"), feature) for path in sources)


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


def bind_cargo(tree: Path, inputs: list[dict], artifact: dict, table, parsed, scopes=None) -> list[dict]:
    """`inputs` with each `Cargo.toml` bound whole replaced by its projection as the build reads
    it, computed from `tree`'s bytes (which must be the bound ones; `Mismatch` otherwise).

    Which parts of a manifest a build reads depends on the record: the package version only
    when a bound text reads `CARGO_PKG_*`; the development dependencies only of a package whose
    tests are built; the declaration of the record's own test target only; the features a
    development dependency enables only when something bound could tell (`inert_feature`). A
    record whose bound text reads a manifest as data keeps the bytes.

    `scopes(entry)` gives an item entry's scope rows, which are bound text as well."""
    from evidence_recipes import cargo_entry, cargo_options
    reads_version = reads_manifest = False
    bound_texts: list[str] = []
    for entry in inputs:
        texts = []
        if entry["kind"] == "rust_items":
            file, locators = parsed(entry["path"]), table(entry["table"])
            for part, indexes in entry["select"].items():
                texts += [file.part(file.root if i == -1 else file.by_locator[locators[i]], part) for i in indexes]
            if scopes is not None:
                bound_texts.append(json.dumps(scopes(entry)))
        elif entry["kind"] == "evidence_file" and entry["path"].endswith(".rs") and (tree / entry["path"]).is_file():
            texts.append((tree / entry["path"]).read_text(encoding="utf-8", errors="replace"))
        reads_version |= any(_VERSION_READ.search(text) for text in texts)
        reads_manifest |= any(_MANIFEST_READ.search(text) for text in texts)
        bound_texts += texts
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
        manifest = tomllib.loads(data.decode("utf-8"))
        package = manifest.get("package", {}).get("name")
        target = (artifact.get("target_name")
                  if artifact.get("target_kind") == "test" and package == artifact.get("crate") else None)
        inert = {name: [f for f in INERT_FEATURES if inert_feature(tree, name, f, bound_texts)]
                 for name in _dependency_names(manifest)}
        source = target is not None and (tree / path).parent.joinpath("tests", f"{target}.rs").is_file()
        out.append({**cargo_entry(path, data, cargo_options(
            selected=package is None or package in built, target=target, version=reads_version, target_file=source,
            inert_features={name: found for name, found in inert.items() if found})),
            "role": entry["role"]})
    return out


def checker_digest(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkout(root: Path, commit: str, into: Path) -> Path:
    """A detached checkout of `commit` (the bytes a record's build used)."""
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(into), commit], cwd=root, check=True,
                   capture_output=True)
    return into


def release(root: Path, path: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=root, capture_output=True)


def store(root: Path, manifest: dict) -> str:
    """Store a manifest and the objects it names; its address."""
    from evidence_manifests import store_manifest
    return store_manifest(root, manifest)[0]


def refine_records(root: Path, records: list[tuple[dict, dict, dict]]) -> dict[str, str]:
    """Refine each (record, manifest, row); `old ref -> new ref` for those that changed.

    Records are grouped by the commit their build used; each commit is checked out once."""
    from evidence_fingerprint import Fingerprinter
    from evidence_manifests import ANALYZER, Checker
    by_commit: dict[str, list] = {}
    for record, manifest, row in records:
        commit = (manifest.get("nix_build") or {}).get("source", {}).get("commit")
        if commit:
            by_commit.setdefault(commit, []).append((record, manifest, row))
    moved: dict[str, str] = {}
    held = Checker(root)
    with tempfile.TemporaryDirectory(prefix="antecedent-refine-") as tmp:
        for n, (commit, items) in enumerate(sorted(by_commit.items())):
            tree = checkout(root, commit, Path(tmp).resolve() / f"c{n}")
            try:
                fp = Fingerprinter(tree, platform=False, verification_build=True)
                at_tree, files = Checker(tree), {}
                for record, manifest, row in items:
                    inputs = refine(root, tree.resolve(), manifest, row, fp)
                    base = manifest if inputs is None else {**manifest, "inputs": inputs}
                    bound = rebind(root, tree.resolve(), base, checker=at_tree, table=held.items.table, files=files)
                    if inputs is None and bound is None:
                        continue
                    new = {k: v for k, v in base.items() if k != "inputs"}
                    new["inputs"] = base["inputs"] if bound is None else bound
                    new["analyzer"] = ANALYZER
                    ref = record["dependency_manifest"]
                    if isinstance(ref, str) and ref.startswith("pass:"):
                        from claim_passes import write_pass
                        write_pass(root, ref, new)
                    else:
                        moved[ref] = store(root, new)
            finally:
                release(root, tree)
    return moved


# ------------------------------------------------------------------------------ checks

def extract_sources(root: Path, commit: str, into: Path) -> Path:
    """The Rust sources and manifests of `commit` in `into` (`git archive`): the files a
    rebinding reads, without a checkout of the whole tree."""
    archive = subprocess.Popen(["git", "archive", commit, "--", "*.rs", "*Cargo.toml"], cwd=root,
                               stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(into)], stdin=archive.stdout, check=True)
    archive.stdout.close()
    if archive.wait():
        raise RuntimeError(f"git archive {commit} failed")
    return into


def self_check(facts_root: Path, checker, manifest: dict, table) -> list[str]:
    """The inputs of `manifest` that `checker`, reading the tree it was bound from, does not
    find current when each digest is computed afresh (the unchanged-bytes shortcut is not
    taken). A rebinding is sound only if this is empty."""
    from evidence_items import LEGACY, Names, guard_results, items_digest, parse, sha
    from evidence_manifests import canonical
    from evidence_recipes import digest as recipe_digest
    failed = []
    names_entry = next((e for e in manifest["inputs"] if e["kind"] == "rust_names"), None)
    names = Names.load(names_entry) if names_entry else None
    whole: dict[str, set[str]] = {}
    for entry in manifest["inputs"]:
        if entry["kind"] == "rust_items" and entry["select"].get("full"):
            whole.setdefault(entry["path"], set()).update(table(entry["table"])[i] for i in entry["select"]["full"])
    for entry in manifest["inputs"]:
        kind, path = entry["kind"], entry.get("path")
        try:
            if kind == "rust_items":
                current = items_digest(parse(checker.root / path), table(entry["table"]), entry, names) == entry["digest"]
            elif kind == "rust_guards":
                own = entry["own_target"] if "own_target" in entry else LEGACY
                results = guard_results(facts_root, checker, entry["spec"], entry["dirs"], own_target=own,
                                        selected=whole)
                current = sha(canonical(results)) == entry["digest"] and checker.items.guards_current(
                    entry, whole)
            elif kind == "build_recipe" and entry["form"] == "cargo-manifest":
                current = recipe_digest(entry["form"], (checker.root / path).read_bytes(),
                                        options=entry["options"]) == entry["digest"] and checker.recipe_current(entry)
            else:
                continue
        except (OSError, ValueError, KeyError, IndexError):
            current = False
        if not current:
            failed.append(f"{kind}:{path}")
    return failed


def dry_run(root: Path, kind: str = "all", *, commits: tuple[str, ...] = (), facts_root: Path | None = None,
            log=print) -> dict:
    """Rebind every record of `kind` in memory, write nothing, and report what it would change.

    Reports the old digests that were not reproduced from the build commit's bytes, each
    rewritten record's failed self-check, how many records and flag instances the tip tree
    shows before and after, and whether the newly flagged set stays inside the old one."""
    from evidence_manifests import ANALYZER, Checker, inventory, validate
    facts_root = facts_root or root
    tip = Checker(root)
    records = inventory(root, kind)
    log(f"checking {len(records)} records at the tip as bound")
    before = {r["record"]: r["reasons"] for r in tip.report(records)["records"]}
    groups: dict[str, list] = {}
    skipped = 0
    for binding, ref in records:
        manifest = tip.load(ref)
        commit = (manifest.get("nix_build") or {}).get("source", {}).get("commit")
        if not commit or (commits and not commit.startswith(commits)):
            skipped += 1
            continue
        groups.setdefault(commit, []).append((f"{binding['kind']}:{binding['key']}", binding, ref, manifest))
    seeded: dict[str, dict] = {}
    report = {"mismatches": [], "notes": [], "self_check": [], "own_target": {}, "rewritten": 0, "skipped_without_commit": skipped}
    with tempfile.TemporaryDirectory(prefix="antecedent-rebind-") as scratch:
        for n, (commit, items) in enumerate(sorted(groups.items())):
            tree = Path(scratch).resolve() / f"c{n}"
            tree.mkdir()
            extract_sources(root, commit, tree)
            at_tree, files = Checker(tree), {}
            for label, binding, ref, manifest in items:
                notes: list[str] = []
                try:
                    inputs = rebind(facts_root, tree, manifest, checker=at_tree, table=tip.items.table, files=files,
                                    notes=notes)
                except Mismatch as error:
                    report["mismatches"].append(f"{label}: {error}")
                    continue
                except (OSError, ValueError, KeyError, IndexError, tomllib.TOMLDecodeError) as error:
                    report["mismatches"].append(f"{label}: {type(error).__name__}: {error}")
                    continue
                report["notes"].extend(f"{label}: {note}" for note in notes)
                if inputs is None:
                    continue
                new = {**manifest, "inputs": inputs, "analyzer": ANALYZER}
                validate(new, binding)
                failed = self_check(facts_root, at_tree, new, tip.items.table)
                if failed:
                    report["self_check"].append(f"{label}: {', '.join(failed)}")
                guard = next((e for e in inputs if e["kind"] == "rust_guards"), None)
                state = "none" if guard is None else "legacy" if "own_target" not in guard else (
                    "lib" if guard["own_target"] is None else "test")
                report["own_target"][state] = report["own_target"].get(state, 0) + 1
                seeded[ref] = new
                report["rewritten"] += 1
            log(f"commit {commit[:10]}: {len(items)} records, {report['rewritten']} rebound so far, "
                f"{len(report['mismatches'])} mismatches")
            shutil_rmtree(tree)
    after_checker = Checker(root)
    after_checker.manifests.update(seeded)
    after = {r["record"]: r["reasons"] for r in after_checker.report(records)["records"]}
    labels = [lbl for lbl in before if before[lbl] or after.get(lbl)]
    flagged_before = {lbl for lbl in labels if before[lbl]}
    flagged_after = {lbl for lbl in labels if after.get(lbl)}
    report.update({
        "records": len(records),
        "flagged_before": len(flagged_before), "flagged_after": len(flagged_after),
        "instances_before": sum(len(v) for v in before.values()), "instances_after": sum(len(v) for v in after.values()),
        "newly_flagged": sorted(flagged_after - flagged_before),
        "reasons_added": sorted({f"{lbl}: {r}" for lbl in labels for r in set(after.get(lbl, ())) - set(before.get(lbl, ()))})[:50],
    })
    return report


class _Everything:
    """A name filter that holds every name: the scope rows that bind the most."""

    def __contains__(self, name: str) -> bool:
        return True

    def __hash__(self) -> int:
        return 1

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Everything)


def _versions(root: Path, path: str) -> list[tuple[str, bytes]]:
    """Every committed version of `path`, oldest first, once per distinct content."""
    log = subprocess.run(["git", "log", "--format=%H", "--", path], cwd=root, capture_output=True, text=True,
                         check=True).stdout.split()
    seen, found = set(), []
    for commit in reversed(log):
        shown = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=root, capture_output=True)
        if shown.returncode == 0 and _sha(shown.stdout) not in seen:
            seen.add(_sha(shown.stdout))
            found.append((commit, shown.stdout))
    return found


def _rust_rows(data: bytes, inert: tuple[str, ...]):
    """The digest of a source file's items and scope rows as bound before and as bound now,
    with every item selected and every name used; `None` when it does not parse. The items
    are every one but the invocations of inert macros, which no record selects."""
    from evidence_items import sha
    from rust_items import File, ParseError, canonical, inert_invocation, scope_entries
    try:
        file = File(data.decode("utf-8"))
    except (ParseError, UnicodeDecodeError):
        return None
    items = [[locator, file.digest(locator, "full")] for locator, node in file.by_locator.items()
             if not (node.kind == "macro" and inert_invocation(node.name, inert))]
    everything = _Everything()
    modules = [file.root] + [n for n in file.by_locator.values() if n.kind == "mod" and n.head_end < n.end]
    old = [[m.locator, scope_entries(file, m, everything, True)] for m in modules]
    new = [[m.locator, scope_entries(file, m, everything, True, inert)] for m in modules]
    return {"items": sha(canonical(items)), "old": old, "new": new,
            "old_digest": sha(canonical([items, old])), "new_digest": sha(canonical([items, new]))}


def _independent_projection(data: bytes, *, selected: bool, version: bool) -> dict:
    """A second reading of what `cargo_projection` drops, written from the description of the
    build: used only to cross-check it over a manifest's history."""
    table = tomllib.loads(data.decode("utf-8"))
    metadata = {"description", "authors", "license", "license-file", "repository", "homepage", "documentation",
                "readme", "keywords", "categories", "publish", "exclude", "include", "metadata"}
    for owner in (table.get("package"), (table.get("workspace") or {}).get("package")):
        for key in [k for k in (owner or {}) if k in metadata or (k == "version" and not version)]:
            del owner[key]
    table.pop("lints", None)
    (table.get("package") or {}).pop("autotests", None)
    for key in ("members", "default-members", "exclude", "metadata", "lints"):
        (table.get("workspace") or {}).pop(key, None)
    for key in ("test", "bench", "example"):
        table.pop(key, None)

    def walk(node, drop_dev):
        for key in list(node):
            if key == "dev-dependencies" and drop_dev:
                del node[key]
            elif key in ("dependencies", "build-dependencies", "dev-dependencies") and isinstance(node[key], dict):
                for spec in node[key].values():
                    if isinstance(spec, dict) and "path" in spec:
                        spec.pop("version", None)
    walk(table, not selected)
    for platform in (table.get("target") or {}).values():
        walk(platform, not selected)
    for spec in ((table.get("workspace") or {}).get("dependencies") or {}).values():
        if isinstance(spec, dict) and "path" in spec:
            spec.pop("version", None)
    return table


def history_check(root: Path, path: str, *, inert: tuple[str, ...] = ("statement",)) -> dict:
    """Compare the old and the current binding of `path` over its committed history.

    Rust source: for every pair of versions, equal under the old binding must be equal under
    the current one; a difference in an item must still differ; and what the current binding
    no longer sees must be an inert item macro invocation. `Cargo.toml`: equal bytes must give
    equal projections, and the projection must differ exactly when a second reading of what
    the build reads differs. Returns the counts and every violation."""
    from evidence_recipes import cargo_options, cargo_projection
    versions = _versions(root, path)
    report = {"path": path, "versions": len(versions), "pairs": 0, "violations": []}
    if path.endswith(".rs"):
        from rust_items import file_macro_name, inert_invocation
        rows = [(commit, _rust_rows(data, inert)) for commit, data in versions]
        rows = [(c, r) for c, r in rows if r is not None]
        for i, (ci, a) in enumerate(rows):
            for cj, b in rows[i + 1:]:
                report["pairs"] += 1
                label = f"{ci[:10]}..{cj[:10]}"
                if a["old_digest"] == b["old_digest"] and a["new_digest"] != b["new_digest"]:
                    report["violations"].append(f"{label}: equal as bound before, different now")
                if a["items"] != b["items"] and a["new_digest"] == b["new_digest"]:
                    report["violations"].append(f"{label}: an item changed and the binding did not")
                if a["new_digest"] == b["new_digest"] and a["old_digest"] != b["old_digest"]:
                    for (module, was), (_, now) in zip(a["old"], b["old"]):
                        for text in {json.dumps(e) for e in was} ^ {json.dumps(e) for e in now}:
                            entry = json.loads(text)
                            if entry[0] != "macro" or not inert_invocation(file_macro_name(entry), inert):
                                report["violations"].append(
                                    f"{label}: {module or 'root'} differs by {text[:60]}, not an inert macro")
        return report
    from evidence_manifests import build_manifest_digest
    for left, (_, a_data) in enumerate(versions):
        # The rule a manifest was bound under before: what it ignored the projection ignores.
        options = cargo_options(selected=True, target=None, version=True)
        for _, b_data in versions[left + 1:]:
            try:
                if build_manifest_digest(a_data, None) == build_manifest_digest(b_data, None) is not None and \
                        cargo_projection(a_data, options) != cargo_projection(b_data, options):
                    report["violations"].append("a manifest the build read as equal is a different projection")
            except (ValueError, KeyError, TypeError):
                continue
    for selected in (False, True):
        for version in (False, True):
            options = cargo_options(selected=selected, target=None, version=version)
            kept = []
            for commit, data in versions:
                try:
                    kept.append((commit, data, cargo_projection(data, options),
                                 _independent_projection(data, selected=selected, version=version)))
                except (ValueError, KeyError, TypeError):
                    continue
            for i, (ci, da, pa, ia) in enumerate(kept):
                for cj, db, pb, ib in kept[i + 1:]:
                    report["pairs"] += 1
                    if da == db and pa != pb:
                        report["violations"].append(f"{ci[:10]}..{cj[:10]}: equal bytes, different projections")
                    if (pa == pb) != (ia == ib):
                        report["violations"].append(
                            f"{ci[:10]}..{cj[:10]} (selected={selected}, version={version}): the projection "
                            f"{'merges' if pa == pb else 'separates'} what the build reading does not")
    return report


def shutil_rmtree(path: Path) -> None:
    import shutil
    shutil.rmtree(path, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Check the rebinding of earned records, writing nothing.")
    parser.add_argument("--dry-run", action="store_true",
                        help="rebind every record in memory and report; the rewrite itself is "
                             "`verification_records.py refine`")
    parser.add_argument("--history", nargs="+", metavar="PATH",
                        help="compare the old and the current binding of each file over its committed history")
    parser.add_argument("--kind", choices=("all", "verification", "measurement", "probe"), default="all")
    parser.add_argument("--commit", action="append", default=[], help="only records built from this commit (prefix)")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    if args.history:
        results = [history_check(args.root, path) for path in args.history]
        print(json.dumps(results, indent=2))
        return 1 if any(r["violations"] for r in results) else 0
    if not args.dry_run:
        parser.error("name --dry-run or --history")
    with tempfile.TemporaryDirectory(prefix="antecedent-facts-") as facts:
        result = dry_run(args.root, args.kind, commits=tuple(args.commit), facts_root=Path(facts),
                         log=lambda line: print(line, flush=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if result["mismatches"] or result["self_check"] or result["newly_flagged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
