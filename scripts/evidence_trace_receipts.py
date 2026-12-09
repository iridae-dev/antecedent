"""Portable receipts for the smoke execution that establishes evidence-to-unit links.

A receipt records successful libtest observations, including each tally's originating
test. Its source identity covers the target, transitive crate sources, fixtures, build
configuration and the trace reader. The release gate can replay the join without Cargo
test executables or a developer's target directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import derived_outputs
import evidence_fingerprint as ef

# `pub fn name(relative: &str) -> PathBuf { <directory>.join(relative) }`: a library helper that
# names a file under a fixed directory for its caller, which is what reads it.
_PATH_HELPER = re.compile(
    r"\bpub\s+fn\s+(\w+)\s*\(\s*(\w+)\s*:\s*&\s*str\s*\)\s*->\s*PathBuf\s*\{"
    r"\s*((?:Path\s*::\s*new|PathBuf\s*::\s*from)\s*\(\s*env\s*!\s*\(\s*\"CARGO_MANIFEST_DIR\"\s*\)\s*\)"
    r"(?:\s*\.\s*join\s*\(\s*\"[^\"\\\n]*\"\s*\))+)\s*\.\s*join\s*\(\s*\2\s*\)\s*\}",
    re.S)
_SEGMENT = re.compile(r'\.\s*join\s*\(\s*"([^"\\\n]*)"\s*\)')

# The digest of every file a post-trace generator writes from the trace: a function of the
# trace cannot be an input to it.
TRACE_OUTPUT = "trace-output"


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


class TraceInputs(ef.Fingerprinter):
    """Hash the bytes the trace build sees, including the embedded support decisions."""

    def __init__(self, root: Path, replacements: dict[Path, str] | None = None):
        super().__init__(root, platform=False, verification_build=True)
        self.replacements = replacements or {}
        self.libraries: dict[str, str] = {}
        self.file_states: dict[Path, tuple | None] = {}
        self.watched_trees: set[Path] = set()
        self.helpers: dict[str, dict[str, Path]] = {}
        # Directories a library scan reaches only through a path helper: its callers read them.
        self._helper_directories: set[Path] = set()

    def watch_tree(self, path: Path) -> None:
        if path in self.watched_trees:
            return
        self.watched_trees.add(path)
        self.file_states.setdefault(path, self.file_state(path))
        for directory, _, _ in os.walk(path):
            member = Path(directory)
            self.file_states.setdefault(member, self.file_state(member))

    def _use(self, usage: ef.Usage) -> None:
        for directory in usage.directories - self._helper_directories:
            self.watch_tree(directory)
        super()._use(usage)

    @staticmethod
    def file_state(path: Path) -> tuple | None:
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def check_unchanged(self) -> None:
        for path, state in self.file_states.items():
            if self.file_state(path) != state:
                raise ValueError(f"{path}: trace inputs changed since the build started")

    def trace_output(self, path: Path) -> bool:
        """A file the steps after a trace regenerate from it (`derived_outputs.TRACE_OUTPUTS`)."""
        try:
            return path.relative_to(self.root).as_posix() in derived_outputs.TRACE_OUTPUTS
        except ValueError:
            return False

    def _digest(self, path: Path) -> str:
        if path in self.replacements:
            return self.replacements[path]
        if self.trace_output(path):
            return TRACE_OUTPUT
        if path not in self._fd:
            self.file_states[path] = self.file_state(path)
            if path.is_file():
                with path.open("rb") as src:
                    self._fd[path] = hashlib.file_digest(src, "sha256").hexdigest()
            else:
                self._fd[path] = "missing"
        return self._fd[path]

    def path_helpers(self, crate: str) -> dict[str, tuple[Path, Path, tuple[int, int]]]:
        """name -> (directory, source, span) of each `_PATH_HELPER` of `crate`'s library."""
        import _rust_source

        found = {}
        for path in self.crate_files(crate):
            if path.suffix != ".rs":
                continue
            text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
            if "CARGO_MANIFEST_DIR" not in text:
                continue  # a helper names the manifest directory; lexing the rest cannot find one
            kept = _rust_source.lex(text).kept
            for m in _PATH_HELPER.finditer(kept):
                directory = ef._bounded(self.root, self.crate_dir(crate).joinpath(*_SEGMENT.findall(m.group(3))))
                if directory is not None and directory.is_dir() and directory != self.root:
                    found[m.group(1)] = (directory, path, m.span())
        return found

    def library_inputs(self, crate: str) -> str:
        """A library's sources and what it reads. A directory the library reaches only inside a
        path helper is not one of them: each target hashes what its own calls name."""
        if crate not in self.libraries:
            self.watch_tree(self.crate_dir(crate) / "src")
            build_script = self.crate_dir(crate) / "build.rs"
            self.file_states.setdefault(build_script, self.file_state(build_script))
            helpers = self.path_helpers(crate)
            self._helper_directories = {directory for directory, _, _ in helpers.values()}
            try:
                scan = self.crate_scan(crate)
            finally:
                self._helper_directories = set()
            # A read of a helper's directory outside the helper keeps the directory an input.
            for name, (directory, source, (start, end)) in list(helpers.items()):
                if any(read.is_relative_to(directory) and not (site == source and start <= at < end)
                       for site, at, read in scan.sites):
                    del helpers[name]
            self.helpers[crate] = {name: directory for name, (directory, _, _) in helpers.items()}
            narrowed = set(self.helpers[crate].values())
            for directory in {d for d in scan.directories if d not in narrowed}:
                self.watch_tree(directory)
            declared, _ = self.declared(scan.dynamic)
            if narrowed:
                d = self.crate_dir(crate)
                files = ef.tree_files(d / "src") + [d / "Cargo.toml", d / "build.rs"]
                reads = [f for f in scan.files if not any(f.is_relative_to(n) for n in narrowed)]
                library = ef._sha(self._tree(files), ef._sha(self._tree(reads), *sorted(scan.markers)))
                helper_names = {n: v.relative_to(self.root).as_posix() for n, v in self.helpers[crate].items()}
                self.libraries[crate] = digest([library, declared, helper_names])
            else:
                self.libraries[crate] = digest([self.crate_digest(crate), declared])
        return self.libraries[crate]

    def helper_reads(self, files: list[Path], helpers: dict[str, Path]) -> tuple[set[Path], set[str]]:
        """The files a target's sources name through the path helpers of its libraries: the
        directory or file a literal argument names; the whole directory for any other use."""
        import _rust_source

        reads: set[Path] = set()
        markers: set[str] = set()
        if not helpers:
            return reads, markers
        mention = re.compile(r"\b(" + "|".join(map(re.escape, sorted(helpers))) + r")\b")
        literal = re.compile(r'\s*\(\s*"([^"\\\n]*)"\s*\)')
        for path in sorted(set(files)):
            if path.suffix != ".rs" or not path.is_file():
                continue
            views = _rust_source.lex(path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n"))
            kept, skeleton = views.kept, views.kept_skeleton
            uses = [m.span() for m in re.finditer(r"\buse\b[^;]*;", skeleton)]
            local = set(re.findall(r"\bfn\s+(\w+)", skeleton))
            for m in mention.finditer(skeleton):
                name = m.group(1)
                if name in local:
                    continue  # this file's own function of that name
                directory = helpers[name]
                call = literal.match(kept, m.end())
                rest = skeleton[m.end():].lstrip()[:1]
                if call:
                    target = ef._bounded(self.root, directory / call.group(1))
                    if target is None or not target.is_relative_to(directory):
                        reads.update(ef.tree_files(directory))
                        self._use(ef.Usage(directories={directory}))
                    elif target.exists():
                        reads.update(ef.expand(target))
                        if target.is_dir():
                            self._use(ef.Usage(directories={target}))
                    else:
                        markers.add(f"missing-helper-read:{target.relative_to(self.root).as_posix()}")
                elif any(a <= m.start() < b for a, b in uses) and rest in (",", "}", ";"):
                    continue  # imported, not used
                else:
                    reads.update(ef.tree_files(directory))
                    self._use(ef.Usage(directories={directory}))
        return reads, markers

    def target_key(self, crate: str, source: Path, features: tuple[str, ...],
                   selection: list[str], profile: list[str], env: dict[str, str]) -> str:
        scan = self.scan_rust([source], self.crate_dir(crate), test_build=True)
        declared, _ = self.declared(scan.dynamic)
        config = [self.root / p for p in (
            "Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml",
            ".cargo/config", ".cargo/config.toml", "tools/evidence-analyzer/pin.toml", "scripts/evidence_links.py",
            "scripts/evidence_trace_receipts.py", "scripts/evidence_fingerprint.py", "scripts/derived_outputs.py",
        )]
        crates = {c: self.library_inputs(c) for c in ef.closure(self.graph, crate)}
        helpers = {name: directory for c in crates for name, directory in self.helpers.get(c, {}).items()}
        reads, helper_markers = self.helper_reads([source, *scan.files], helpers)
        return digest({
            "workspace": self._tree(config),
            "crates": crates, "helper_reads": self._tree(reads),
            "test": self._tree([source, *scan.files]), "markers": sorted(scan.markers | helper_markers),
            "declared_inputs": declared, "features": features, "profile": profile,
            "environment": env, "ignored_tests_selected": selection,
        })


def _carried(unmarked: dict[tuple[str, str], int], test: str, unit: str) -> str:
    """`none` when a no-product mark of `unit` in `test` precedes this return, else `value`."""
    key = (test, unit)
    if unmarked.get(key, 0) > 0:
        unmarked[key] -= 1
        return "none"
    return "value"


def observations(path: Path, binary: str, passed: set[str]) -> dict:
    """Read one successful target. Distinct packages may use the same libtest binary name."""
    tests = {name: {} for name in sorted(passed)}
    routes: dict[str, set[str]] = {}
    intervals: dict[str, set[str]] = {}
    # What each return of a unit carried: `none` when a `product` mark preceded it (the route
    # returned no scorable value), otherwise `value`.
    products: dict[str, set[str]] = {}
    unmarked: dict[tuple[str, str], int] = {}
    unowned: set[str] = set()
    record_events: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            for line in source:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 4 or fields[1] != binary or fields[2] not in tests:
                    raise ValueError(f"{path.name}: event has no successful test in this binary: {fields[:3]}")
                op, _, name, *args = fields
                test = tests[name]
                if op in ("output", "output-v2") and len(args) == 1:
                    continue
                if op == "unit" and len(args) == 3 and args[2] in ("supported", "not_supported", "not_applicable"):
                    field = "executed" if args[2] == "supported" else "refused"
                    test.setdefault(field, set()).add("\t".join(args[:2]))
                elif op == "declare" and len(args) == 2:
                    test.setdefault("declared", set()).add("\t".join(args))
                elif op == "unit-return" and len(args) == 2:
                    unit = "\t".join(args)
                    test.setdefault("returned", set()).add(unit)
                    products.setdefault(unit, set()).add(_carried(unmarked, name, unit))
                elif op == "product" and len(args) == 3 and args[2] == "none":
                    key = (name, "\t".join(args[:2]))
                    unmarked[key] = unmarked.get(key, 0) + 1
                elif op == "interval" and len(args) == 3:
                    intervals.setdefault("\t".join(args[:2]), set()).add(args[2])
                elif (op == "record" and len(args) % 2 == 1) or (op == "record-owner" and len(args) == 3):
                    rid = args[0]
                    units = tuple(sorted({"\t".join(args[i:i + 2]) for i in range(1, len(args), 2)}))
                    event = (op, units)
                    if record_events.setdefault((name, rid), event) != event:
                        raise ValueError(f"{path.name}: conflicting emissions of record {rid} in {name}")
                    if op == "record-owner":
                        test.setdefault("record_owners", {})[rid] = units[0]
                    else:
                        test.setdefault("records", {})[rid] = units
                elif op == "route-outside-graphless-scope" and len(args) == 1:
                    test.setdefault("outside_graphless_scope", set()).add(args[0])
                elif op in ("route", "route-diagnostic") and len(args) >= 3 and len(args) % 2 == 1:
                    units = ["\t".join(args[i:i + 2]) for i in range(1, len(args), 2)]
                    owners = routes.setdefault(args[0], set())
                    if units[0] != "-\t-":
                        owners.add(units[0])
                        field = "returned" if op == "route" else "diagnostic_returns"
                        test.setdefault(field, set()).add(units[0])
                        if op == "route":
                            products.setdefault(units[0], set()).add(
                                _carried(unmarked, name, units[0]))
                    else:
                        unowned.add(args[0])
                else:
                    raise ValueError(f"{path.name}: malformed {op} event for {name}")
    for test in tests.values():
        # A diagnostic alone cannot turn the underlying admission into evidence of an
        # admitted publication. Another actual return of the same unit still counts.
        owed = test.pop("diagnostic_returns", set()) - set(test.get("returned", ()))
        if owed:
            test.setdefault("executed", set()).difference_update(owed)
            test.setdefault("refused", set()).update(owed)
        for key in test:
            if key == "records":
                test[key] = {rid: sorted(units) for rid, units in test[key].items()}
            elif key == "record_owners":
                continue
            else:
                test[key] = sorted(test[key])
    return {"tests": tests, "unowned_routes": sorted(unowned), "routes": {k: sorted(v) for k, v in routes.items()},
            "intervals": {k: sorted(v) for k, v in intervals.items()},
            "products": {k: sorted(v) for k, v in products.items()}}
