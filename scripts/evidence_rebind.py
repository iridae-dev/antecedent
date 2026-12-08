"""Port stored evidence manifests to the narrower bindings, without re-earning anything.

A manifest written before the bindings of `evidence_binding` binds more than the build read:
the scope rows of a file that invokes a const-only macro, a guard over every test target's
files, a `Cargo.toml` as bytes. Only those entries are rewritten here; every other entry is
copied as it is, and the record, its fingerprint and its Nix build stay.

* the scope rows of an item entry whose scopes invoke a const-only macro leave those
  invocations out (`inert`), and the guard binds the macro's definition;
* the `rust_guards` entry reads the files of its own test target and keeps no row for an item
  the record binds whole (`own_target`);
* each `Cargo.toml` becomes the projection the build reads (`evidence_binding.bind_cargo`).

Each digest is computed from the bytes of the commit the record's build used, once per
(commit, file): the sources of a commit are extracted once and what is read from them is kept
for every record built there. The old digest of an entry that is rewritten is first
reproduced from the same bytes; one that is not stops that record (`Mismatch`) and nothing of
it is written. A guard whose results are reproduced but whose file tree is not (the earning
checkout held a file the commit does not) is bound to the commit's tree.

`--dry-run` rewrites nothing and reports how many records the tip tree flags before and after.
`--write` stores the rewritten manifests and repoints each record's pass.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

from evidence_binding import Mismatch, bind_cargo, entry_flags, own_target, scope_rows, _sha


class Tree:
    """What is read from the sources of one commit, kept for every record built there."""

    def __init__(self, root: Path, tree: Path, facts_root: Path, table):
        from evidence_manifests import Checker
        self.root, self.tree, self.facts_root, self.table = root, tree, facts_root, table
        self.checker = Checker(tree)
        self.files: dict[str, object] = {}
        self.texts: dict[str, str | None] = {}
        self.digests: dict[str, str | None] = {}
        self.names: dict[tuple, object] = {}
        self.inert_screen: dict[tuple, object] = {}
        self.inert_text: dict[tuple, bool] = {}
        self.inert_found: dict[tuple, list[str]] = {}
        self.guards: dict[tuple, tuple] = {}
        self.trees: dict[tuple, str] = {}
        self.features: dict = {}
        self.projections: dict = {}
        self.file_flags: dict[str, tuple] = {}
        self.entry_flags: dict[int, tuple] = {}

    def text(self, rel: str) -> str | None:
        if rel not in self.texts:
            try:
                data = (self.tree / rel).read_bytes()
                self.digests[rel] = _sha(data)
                self.texts[rel] = data.decode("utf-8", errors="replace")
            except OSError:
                self.digests[rel] = self.texts[rel] = None
        return self.texts[rel]

    def digest(self, rel: str) -> str | None:
        self.text(rel)
        return self.digests[rel]

    def parsed(self, rel: str):
        from rust_items import File
        if rel not in self.files:
            self.files[rel] = File((self.tree / rel).read_text(encoding="utf-8"))
        return self.files[rel]

    def names_of(self, entry: dict):
        from evidence_items import Names
        key = entry["bits"], entry["filter"]
        if key not in self.names:
            self.names[key] = Names.load(entry)
        return self.names[key]

    def const_only(self, dirs: list[str]):
        """A regex of the macros under `dirs` every definition of which is const-only, or `None`."""
        from evidence_items import _guard_index
        key = tuple(dirs)
        if key not in self.inert_screen:
            index = _guard_index(self.facts_root, self.checker, dirs)
            names = sorted(name for name, found in index["macros"].items()
                           if not index["unreadable"] and all((rel, locator) in index["inert"]
                                                              for rel, locator, _ in found))
            self.inert_screen[key] = re.compile(r"\b(?:%s)\s*!" % "|".join(map(re.escape, names))) if names else None
        return self.inert_screen[key]

    def inert(self, entry: dict, dirs: list[str]) -> list[str]:
        """The const-only macros an item entry's scopes invoke. A file whose text names none
        needs no parse."""
        from evidence_items import inert_macro_names
        from rust_items import invoked_macros
        rel = entry["path"]
        key = rel, tuple(dirs), json.dumps(entry["scopes"])
        if key in self.inert_found:
            return self.inert_found[key]
        if (rel, tuple(dirs)) not in self.inert_text:
            screen, text = self.const_only(dirs), self.text(rel)
            self.inert_text[rel, tuple(dirs)] = bool(screen and text is not None and screen.search(text))
        found: list[str] = []
        if self.inert_text[rel, tuple(dirs)]:
            file = self.parsed(rel)
            found = inert_macro_names(self.facts_root, self.checker, dirs, [
                name for chain, _ in entry["scopes"] if (module := file.module(chain)) is not None
                for name in invoked_macros(file, module)])
        self.inert_found[key] = found
        return found

    def guard(self, spec: dict, dirs: list[str], own) -> tuple[list, str]:
        from evidence_items import canonical, guard_results, sha
        key = canonical(spec), tuple(dirs), own if isinstance(own, str) else repr(own)
        if key not in self.guards:
            results = guard_results(self.facts_root, self.checker, spec, dirs, own_target=own)
            self.guards[key] = results, sha(canonical(results))
        return self.guards[key]

    def guard_tree(self, dirs: list[str]) -> str:
        from evidence_items import guard_tree
        key = tuple(dirs)
        if key not in self.trees:
            self.trees[key] = guard_tree(self.checker, dirs)
        return self.trees[key]

    def flags(self, names, manifest: dict):
        """`bind_cargo`'s `flags`: what a bound text reads. A file whose whole text does not
        read it has no part that does, so only a file that does is read part by part."""
        from evidence_binding import _MANIFEST_READ, _VERSION_READ
        precise = entry_flags(self.tree, self.table, self.parsed, scope_rows(self.parsed, names) if names else None)

        def flags(entry: dict):
            rel = entry["path"]
            text = self.text(rel) if rel.endswith(".rs") else None
            if text is None:
                return precise(entry)
            if rel not in self.file_flags:
                self.file_flags[rel] = (bool(_VERSION_READ.search(text)), bool(_MANIFEST_READ.search(text)))
            version, data = self.file_flags[rel]
            held = None

            def has(feature: str) -> bool:
                nonlocal held
                if f'"{feature}"' not in text:
                    return False
                if held is None:
                    held = precise(entry)
                return held[2](feature)
            if not (version or data):
                return False, False, has
            found = precise(entry)
            return found[0], found[1], has
        return flags


def rebind(tree: Tree, manifest: dict, notes: list[str] | None = None) -> dict | None:
    """`manifest` with the entries the narrower bindings change rewritten, read from `tree`;
    `None` when none is. `Mismatch` when an old digest is not reproduced from the commit's bytes."""
    from evidence_items import LEGACY, drop_selected, items_digest, sha
    from evidence_manifests import ANALYZER, canonical
    if manifest.get("analyzer") == ANALYZER:
        return None
    inputs = manifest["inputs"]
    artifact = (manifest.get("nix_build") or {}).get("artifact") or {}
    names_entry = next((e for e in inputs if e["kind"] == "rust_names"), None)
    names = tree.names_of(names_entry) if names_entry else None
    guard = next((e for e in inputs if e["kind"] == "rust_guards"), None)
    dirs = guard["dirs"] if guard else []
    out: list[dict] = []
    inert_all: set[str] = set()
    selected: dict[str, set[str]] = {}
    for entry in inputs:
        if entry["kind"] != "rust_items":
            out.append(entry)
            continue
        rel = entry["path"]
        locators = tree.table(entry["table"])
        selected.setdefault(rel, set()).update(locators[i] for i in entry["select"].get("full", ()))
        inert = tree.inert(entry, dirs) if guard else []
        if not inert:
            out.append(entry)
            continue
        if tree.digest(rel) != entry["file"]:
            raise Mismatch(f"{rel}: the build commit's bytes are not the bound file")
        file = tree.parsed(rel)
        if items_digest(file, locators, entry, names) != entry["digest"]:
            raise Mismatch(f"{rel}: the item digest is not reproduced at the build commit")
        bound = {**entry, "inert": inert}
        bound["digest"] = items_digest(file, locators, bound, names)
        inert_all.update(inert)
        out.append(bound)
    if guard is not None:
        if tree.guard(guard["spec"], dirs, LEGACY)[1] != guard["digest"]:
            raise Mismatch("the resolution guard is not reproduced at the build commit")
        current = tree.guard_tree(dirs)
        if current != guard["tree"] and notes is not None:
            notes.append("the guard's file tree is not the build commit's; bound to the commit's")
        own = own_target(tree.tree, dirs, artifact)
        spec = {**guard["spec"], "macros": sorted(set(guard["spec"]["macros"]) | inert_all)}
        bound = {**guard, "spec": spec, "tree": current}
        if own is not LEGACY:
            bound["own_target"] = own
        results = tree.guard(spec, dirs, own)[0]
        if own is not LEGACY and selected:
            results = drop_selected(results, selected)
        bound["digest"] = sha(canonical(results))
        out[out.index(guard)] = bound
    out = bind_cargo(tree.tree, out, artifact, tree.table, tree.parsed, None, flags=tree.flags(names, manifest),
                     features=tree.features, entries=tree.projections)
    if out == inputs:
        return None
    return {**manifest, "inputs": out, "analyzer": ANALYZER}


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


def _commit_of(manifest: dict) -> str | None:
    return (manifest.get("nix_build") or {}).get("source", {}).get("commit")


def run(root: Path, kind: str = "all", *, write: bool = False, commits: tuple[str, ...] = (), log=print) -> dict:
    """Port every record of `kind`; one commit at a time, so no more than one commit's sources
    and the manifests of its records are held."""
    import shutil
    from evidence_manifests import Checker, inventory, validate
    started = time.perf_counter()
    tip = Checker(root)
    records = inventory(root, kind)
    groups: dict[str, list] = {}
    skipped = 0
    for binding, ref in records:
        if not isinstance(ref, str):
            skipped += 1
            continue
        manifest = tip.load(ref)
        commit = _commit_of(manifest)
        if not commit or (commits and not commit.startswith(commits)):
            skipped += 1
            continue
        groups.setdefault(commit, []).append((binding, ref))
        tip.manifests.pop(ref, None)
    log(f"{len(records)} records, {sum(map(len, groups.values()))} in {len(groups)} commits, {skipped} skipped "
        f"({time.perf_counter() - started:.0f}s)")
    report = {"records": len(records), "skipped_without_commit": skipped, "mismatches": [], "notes": [],
              "rewritten": 0, "flagged_before": 0, "flagged_after": 0, "instances_before": 0, "instances_after": 0,
              "newly_flagged": [], "pass_refs": 0, "other_refs": 0}
    moved: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="antecedent-rebind-") as scratch:
        scratch = Path(scratch).resolve()
        for n, (commit, items) in enumerate(sorted(groups.items())):
            began = time.perf_counter()
            sources = scratch / f"c{n}"
            sources.mkdir()
            extract_sources(root, commit, sources)
            tree = Tree(root, sources, scratch / "facts", tip.items.table)
            before = {r["record"]: r["reasons"] for r in tip.report(items)["records"]}
            seeded: dict[str, dict] = {}
            changed = failed = 0
            done: set[str] = set()
            for binding, ref in items:
                if ref in done:
                    continue
                done.add(ref)
                label = f"{binding['kind']}:{binding['key']}"
                notes: list[str] = []
                try:
                    new = rebind(tree, tip.load(ref), notes)
                except Mismatch as error:
                    report["mismatches"].append(f"{label}: {error}")
                    failed += 1
                    continue
                except (OSError, ValueError, KeyError, IndexError, tomllib.TOMLDecodeError) as error:
                    report["mismatches"].append(f"{label}: {type(error).__name__}: {error}")
                    failed += 1
                    continue
                report["notes"].extend(f"{label}: {note}" for note in notes)
                if new is None:
                    continue
                validate(new, binding)
                seeded[ref] = new
                changed += 1
            after_checker = Checker(root)
            after_checker.manifests.update(seeded)
            after = {r["record"]: r["reasons"] for r in after_checker.report(
                [(b, r) for b, r in items if r in seeded])["records"]}
            for label, reasons in before.items():
                now = after.get(label, reasons)
                report["instances_before"] += len(reasons)
                report["instances_after"] += len(now)
                report["flagged_before"] += bool(reasons)
                report["flagged_after"] += bool(now)
                if now and not reasons:
                    report["newly_flagged"].append(label)
            if write:
                for ref, new in seeded.items():
                    if ref.startswith("pass:"):
                        from claim_passes import write_pass
                        write_pass(root, ref, new)
                        report["pass_refs"] += 1
                    else:
                        from evidence_manifests import store_manifest
                        moved[ref] = store_manifest(root, new)[0]
                        report["other_refs"] += 1
            report["rewritten"] += changed
            for ref in done:
                tip.manifests.pop(ref, None)
            tip.items.tables.clear()
            shutil.rmtree(sources, ignore_errors=True)
            log(f"commit {commit[:10]} ({n + 1}/{len(groups)}): {len(items)} records, {changed} rewritten, "
                f"{failed} mismatched, flagged {report['flagged_before']} -> {report['flagged_after']} so far, "
                f"{time.perf_counter() - began:.0f}s (total {time.perf_counter() - started:.0f}s)")
    if moved:
        _repoint(root, moved)
    report["seconds"] = round(time.perf_counter() - started)
    return report


def _repoint(root: Path, moved: dict[str, str]) -> None:
    """Point each record that named a manifest by its address at the rewritten one."""
    for rel in ("assurance/verification/records.toml", "assurance/measurement/records.toml",
                "assurance/measurement/measurement_probe_attestations.toml"):
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for old, new in moved.items():
            text = text.replace(f'dependency_manifest = "{old}"', f'dependency_manifest = "{new}"')
        path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="rewrite nothing; report before and after")
    mode.add_argument("--write", action="store_true", help="store the rewritten manifests")
    parser.add_argument("--kind", choices=("all", "verification", "measurement", "probe"), default="all")
    parser.add_argument("--commit", action="append", default=[], metavar="PREFIX", help="only builds at these commits")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    report = run(args.root.resolve(), args.kind, write=args.write, commits=tuple(args.commit))
    for key in ("mismatches", "newly_flagged"):
        report[key] = report[key][:50] if len(report[key]) > 50 else report[key]
    report["notes"] = [f"{len(report['notes'])} notes"] + report["notes"][:5]
    print(json.dumps(report, indent=2))
    return 1 if report["mismatches"] else 0


if __name__ == "__main__":
    sys.exit(main())
