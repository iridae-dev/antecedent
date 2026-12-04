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
from pathlib import Path

import derived_outputs
import evidence_fingerprint as ef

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

    def watch_tree(self, path: Path) -> None:
        if path in self.watched_trees:
            return
        self.watched_trees.add(path)
        self.file_states.setdefault(path, self.file_state(path))
        for directory, _, _ in os.walk(path):
            member = Path(directory)
            self.file_states.setdefault(member, self.file_state(member))

    def _use(self, usage: ef.Usage) -> None:
        for directory in usage.directories:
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

    def library_inputs(self, crate: str) -> str:
        if crate not in self.libraries:
            self.watch_tree(self.crate_dir(crate) / "src")
            build_script = self.crate_dir(crate) / "build.rs"
            self.file_states.setdefault(build_script, self.file_state(build_script))
            scan = self.crate_scan(crate)
            declared, _ = self.declared(scan.dynamic)
            self.libraries[crate] = digest([self.crate_digest(crate), declared])
        return self.libraries[crate]

    def target_key(self, crate: str, source: Path, features: tuple[str, ...],
                   selection: list[str], profile: list[str], env: dict[str, str]) -> str:
        scan = self.scan_rust([source], self.crate_dir(crate), test_build=True)
        declared, _ = self.declared(scan.dynamic)
        config = [self.root / p for p in (
            "Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml",
            ".cargo/config", ".cargo/config.toml", "tools/evidence-analyzer/pin.toml", "scripts/evidence_links.py",
            "scripts/evidence_trace_receipts.py", "scripts/evidence_fingerprint.py", "scripts/derived_outputs.py",
        )]
        return digest({
            "workspace": self._tree(config),
            "crates": {c: self.library_inputs(c) for c in ef.closure(self.graph, crate)},
            "test": self._tree([source, *scan.files]), "markers": sorted(scan.markers),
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
