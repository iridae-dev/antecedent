#!/usr/bin/env python3
"""Assurance records: machine-checked properties of Antecedent operations.

`assurance/proof_records.toml` holds one record per property. A record states its
proposition and scope, what it trusts, the operations it is about (`operations`, each
described by its record in `assurance/operation_records.toml`, checked by
scripts/operation_records.py), and one or more checks. Each check has one kind, never merged into a single
"verified" label:

* `machine_checked_proof`: a Lean theorem about a specification;
* `verified_implementation`: a Lean theorem about the production Rust as Charon and
  Aeneas translate it (`assurance/proofs/rust/extract.sh`);
* `bounded_model_check`: a Kani proof harness run on the production Rust;
* `trace_replay`: regenerated finite cases compared on named Rust runners.

A record binds its inputs by digest: the Lean and harness files, the Rust items it covers
(by token, so comment and whitespace edits are neutral), and the pinned toolchain. A
`machine_checked_proof` may also name `model_items`: production items its specification
models without translating them. They are bound by digest the same way, so editing one
stales the record, but nothing about them is machine-checked against the code. A
change to any of them makes the record stale until its checks run again.

    python3 assurance/proofs.py check            # the whole formal group, files only
    python3 assurance/proofs.py run [ID ...]     # run the checks, then earn receipts

`check` is the one entry point for the formal group. It reads files only and runs, in order:
the assurance records (schema, theorems, no sorry, inputs resolve, the lean pins agree), their
receipts in the shared evidence store, the identity and standing site inventories
(assurance/identity/site_inventory.py), the operation records (scripts/operation_records.py),
the adversarial campaign declaration (scripts/adversarial.py) and the retained
artifact loader scan (scripts/check_retained_artifact_loaders.py). A record without a current
receipt is owed: `check` lists the owed records and names the command that earns them. The
scripts/test_proofs.py, test_site_inventory.py, test_operation_records.py,
test_check_retained_artifact_loaders.py and test_adversarial.py unit tests show that each of
these rejects deliberately broken inputs.

`run` needs `lake` (assurance/proofs/lean-toolchain), `cargo kani` at the version in
`assurance/proofs/toolchain.toml`, and, for a `verified_implementation`, `AENEAS_DIR` pointing
to the pinned Aeneas release: it retranslates the Rust and fails if the committed translation
differs. Adversarial evidence is recorded per surface element (`python3 scripts/surfaces.py`).
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401


import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import adversarial
import check_retained_artifact_loaders
import formal_receipts
import lean_packages
import limitation_entries
import operation_records
import rust_items
import site_inventory
from _repo import REPO_ROOT, load_toml

RECORDS = Path("assurance/proof_records.toml")
TOOLCHAIN = Path("assurance/proofs/toolchain.toml")

CHECK_KINDS = {
    "machine_checked_proof": "lean",
    "verified_implementation": "lean+aeneas",
    "bounded_model_check": "kani",
    "trace_replay": "replay",
}
# Pins every record depends on, whatever its kind.
TOOLCHAIN_FILES = [
    "assurance/proofs/toolchain.toml",
    "assurance/proofs/lean-toolchain",
    "assurance/proofs/lakefile.toml",
    "assurance/proofs/lake-manifest.json",
]
KIND_TOOLCHAIN_FILES = {
    "machine_checked_proof": [],
    "verified_implementation": [
        "assurance/proofs/rust/lean-toolchain",
        "assurance/proofs/rust/lakefile.toml",
        "assurance/proofs/rust/lake-manifest.json",
        "assurance/proofs/rust/extract.sh",
    ],
    "bounded_model_check": ["assurance/proofs/kani/Cargo.toml", "assurance/proofs/kani/Cargo.lock"],
    "trace_replay": [],
}
RECORD_KEYS = {"id", "proposition", "scope", "trusted", "limitations", "operations", "checks"}
# Statements that end a proof without proving it, or assume what should be proved.
UNPROVED = re.compile(r"\b(sorry|admit|native_decide)\b|^\s*axiom\s", re.MULTILINE)


class Problem(Exception):
    pass


def _read(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise Problem(f"missing input {rel}")
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


_lean_code = formal_receipts.lean_code


def _scope_bound(scope: dict) -> dict:
    """Check every parent/operation pair in the generator's breadth-first order."""
    width, length = len(scope["alphabet"]), scope["length"]
    start, records = len(scope["prefix"]), scope["records"]
    name = scope["name"]
    if not width or not isinstance(length, int) or length <= 0 or length > len(records):
        raise ValueError(f"{name}: invalid scope bound")

    def require(pos: int, parent: int, op: int) -> None:
        if pos >= len(records) or records[pos][:2] != [parent, op] or len(records[pos]) != 3:
            raise ValueError(f"{name}: missing or wrong prefix at record {pos}")

    for pos in range(start):
        require(pos, pos - 1, -pos - 1)
    first, end = start - 1, start
    for _ in range(length):
        pos = end
        for parent in range(first, end):
            for op in range(width):
                require(pos, parent, op)
                pos += 1
        first, end = end, pos
    if end != len(records):
        raise ValueError(f"{name}: unexpected extra records")
    return {"name": name, "alphabet": width, "length": length, "prefix": start}


def _trace_replay_errors(root: Path, rid: str, check: dict) -> list[str]:
    errors = []
    if check.get("theorems") or check.get("model_items") or check.get("rust_items"):
        errors.append(f"{rid}: a trace replay is not a proof of the model")
    replay = formal_receipts.REPLAYS.get(rid)
    if not replay:
        return [f"{rid}: unregistered replay"]
    if check.get("replay_test") != replay.runner:
        errors.append(f"{rid}: wrong replay target, expected {replay.runner}")
    files = [f"assurance/proofs/{replay.generator}", replay.fixture, *replay.adapters]
    if check.get("files") != files:
        errors.append(f"{rid}: expected generator, fixture and adapters {files}")
    try:
        if not replay.facade:
            package = root / replay.package
            targets = load_toml(package / "Cargo.toml").get("test", [])
            if (len(targets) != 1 or targets[0].get("name") != Path(replay.runner).stem
                    or (package / targets[0].get("path", "")).resolve() != (root / replay.runner).resolve()):
                errors.append(f"{rid}: replay package must compile {replay.runner}")
        test = _read(root, replay.runner)
        for name in replay.tests:
            leaf = name.split("::")[-1]
            if not re.search(rf"#\[test\]\s+fn\s+{leaf}\b", test):
                errors.append(f"{rid}: {replay.runner} does not declare test {name}")
        if replay.generator in {"LedgerTraces.lean", "AreaTraces.lean"}:
            scopes = json.loads(_read(root, replay.fixture))["scopes"]
            found = [_scope_bound(scope) for scope in scopes]
            if not found or found != check.get("scopes"):
                errors.append(f"{rid}: wrong scope bounds, found {found}")
        elif replay.generator == "CompositionTraces.lean":
            graph = json.loads(_read(root, replay.fixture))
            if (len(graph["groups"]) != 14 or len(graph["fixtures"]) != 126
                    or any(len(group["steps"]) != 126 for group in graph["groups"])):
                errors.append(f"{rid}: expected 14 groups over 126 declarations")
        elif not _read(root, replay.fixture).strip():
            errors.append(f"{rid}: no compiler cases")
    except (Problem, ValueError, KeyError, TypeError, OSError) as problem:
        errors.append(f"{rid}: {problem}")
    return errors


def check_files(check: dict) -> list[str]:
    files = list(check.get("files", []))
    if check["kind"] == "bounded_model_check":
        files += [h["file"] for h in check.get("harnesses", [])]
    if check["kind"] == "trace_replay" and check.get("replay_test"):
        files.append(check["replay_test"])
    return files


def resolve_inputs(root: Path, record: dict) -> None:
    """Raise Problem unless every file and Rust item a record's checks depend on exists."""
    pins = list(TOOLCHAIN_FILES)
    for check in record["checks"]:
        pins += KIND_TOOLCHAIN_FILES[check["kind"]]
        for rel in check_files(check):
            _read(root, rel)
        for field in ("rust_items", "model_items"):
            for binding in check.get(field, []):
                parsed = rust_items.File(_read(root, binding["file"]))
                for locator in binding["items"]:
                    if parsed.digest(locator, "full") is None:
                        raise Problem(f"{record['id']}: no Rust item {locator} in {binding['file']}")
    for rel in sorted(set(pins)):
        _read(root, rel)


def _theorem_declared(text: str, name: str) -> bool:
    """Whether `name` (fully qualified) is declared as a theorem in `text`.

    A declaration's full name is the enclosing namespace followed by its declared name,
    which may itself be dotted (`theorem Contract.means_add_premise`)."""
    code = _lean_code(text)
    declared = re.findall(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+)?theorem\s+([\w.']+)", code, re.M)
    namespaces = [""] + re.findall(r"^namespace\s+([\w.]+)", code, re.M)
    return any((f"{ns}.{d}" if ns else d) == name for ns in namespaces for d in declared)


def validate(root: Path, data: dict, toolchain: dict) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    records = data.get("records", [])
    if not records:
        errors.append("no assurance records")
    for record in records:
        rid = record.get("id", "<no id>")
        missing = RECORD_KEYS - set(record)
        extra = set(record) - RECORD_KEYS
        if missing or extra:
            errors.append(f"{rid}: missing {sorted(missing)} unexpected {sorted(extra)}")
            continue
        if rid in seen:
            errors.append(f"{rid}: duplicate id")
        seen.add(rid)
        ops = record["operations"]
        if not ops or not all(isinstance(o, str) and o for o in ops) or len(set(ops)) != len(ops):
            errors.append(f"{rid}: `operations` lists each operation the record is about once, by Rust path")
        if not record["trusted"]:
            errors.append(f"{rid}: a check always trusts something; list it")
        if not isinstance(record["limitations"], list):
            errors.append(f"{rid}: `limitations` must be a list")
        else:
            for entry in record["limitations"]:
                errors += [f"{rid}: {problem}" for problem in limitation_entries.entry_problems(entry)]
        if not record["checks"]:
            errors.append(f"{rid}: no checks")
        kinds_known = True
        for check in record["checks"]:
            kind = check.get("kind")
            if kind not in CHECK_KINDS:
                errors.append(f"{rid}: unknown check kind {kind!r}")
                kinds_known = False
                continue
            if check.get("tool") != CHECK_KINDS[kind]:
                errors.append(f"{rid}: {kind} runs on {CHECK_KINDS[kind]}, not {check.get('tool')!r}")
            if kind in {"verified_implementation", "bounded_model_check"} and not check.get("rust_items"):
                errors.append(f"{rid}: a {kind} names the production Rust items it covers")
            if kind == "machine_checked_proof" and check.get("rust_items"):
                errors.append(f"{rid}: a proof about a specification covers no Rust item; use verified_implementation")
            if kind != "machine_checked_proof" and check.get("model_items"):
                errors.append(f"{rid}: model_items bind the production items a specification models; only a machine_checked_proof has them")
            if kind == "bounded_model_check":
                for harness in check.get("harnesses", []):
                    text = _read(root, harness["file"])
                    if not re.search(rf"#\[kani::proof\][^{{]*?fn\s+{re.escape(harness['name'])}\b", text, re.S):
                        errors.append(f"{rid}: no #[kani::proof] fn {harness['name']} in {harness['file']}")
                if not check.get("harnesses"):
                    errors.append(f"{rid}: a bounded_model_check names its harnesses")
            elif kind == "trace_replay":
                errors.extend(_trace_replay_errors(root, rid, check))
            else:
                texts = []
                for rel in check.get("files", []):
                    try:
                        texts.append(_read(root, rel))
                    except Problem as problem:
                        errors.append(f"{rid}: {problem}")
                for name in check.get("theorems", []):
                    if not any(_theorem_declared(t, name) for t in texts):
                        errors.append(f"{rid}: theorem {name} is not declared in {check.get('files')}")
                if not check.get("theorems"):
                    errors.append(f"{rid}: a {kind} names its theorems")
        if kinds_known:
            kinds = {check.get("kind") for check in record["checks"]}
            if "trace_replay" in kinds and kinds != {"trace_replay"}:
                errors.append(f"{rid}: a trace replay is its own record, not a proof")
            try:
                resolve_inputs(root, record)
            except Problem as problem:
                errors.append(f"{rid}: {problem}")
    registered = [r["id"] for r in records for c in r.get("checks", [])
                  if c.get("kind") == "trace_replay" and "id" in r]
    if sorted(registered) != sorted(formal_receipts.REPLAYS):
        errors.append("each registered replay needs exactly one trace_replay check")
    for path in sorted((root / "assurance/proofs").rglob("*.lean")):
        if ".lake" in path.parts:
            continue
        if UNPROVED.search(_lean_code(path.read_text(encoding="utf-8"))):
            errors.append(f"{path.relative_to(root)}: sorry, admit, native_decide or axiom in a proof source")
    for key in ("lean", "aeneas", "charon", "kani"):
        if not toolchain.get(key):
            errors.append(f"{TOOLCHAIN}: no {key} pin")
    lean_pin = _read(root, "assurance/proofs/lean-toolchain").strip()
    for rel in ("assurance/proofs/lean-toolchain", "assurance/proofs/rust/lean-toolchain"):
        if _read(root, rel).strip() != toolchain.get("lean"):
            errors.append(f"{rel} is {lean_pin!r}; {TOOLCHAIN} pins {toolchain.get('lean')!r}")
    extract = _read(root, "assurance/proofs/rust/extract.sh")
    if f'CHARON_VERSION="{toolchain.get("charon")}"' not in extract or \
            f'AENEAS_RELEASE="{toolchain.get("aeneas")}"' not in extract:
        errors.append(f"assurance/proofs/rust/extract.sh pins differ from {TOOLCHAIN}")
    return errors


def owed_report(owed: dict[str, list[str]], total: int, command: str) -> list[str]:
    """Lines saying which records owe a receipt, why, and how to earn them."""
    if not owed:
        return []
    lines = [f"{len(owed)} of {total} owe a receipt; earn with: {command}"]
    for rid, reasons in owed.items():
        shown = "; ".join(reasons[:3]) + (f"; ... {len(reasons) - 3} more" if len(reasons) > 3 else "")
        lines.append(f"  owed {rid}: {shown}")
    return lines


def load_records(path: Path) -> dict:
    """The record definitions. A `[records.result]` block is not read: receipts are the only
    evidence this module checks."""
    data = load_toml(path)
    for record in data.get("records", []):
        record.pop("result", None)
    return data


def check(root: Path = REPO_ROOT) -> int:
    """The formal group: proof records and receipts, site inventories, operation records,
    the adversarial campaign declaration, and the retained artifact loader scan."""
    data = load_records(root / RECORDS)
    records = data["records"]
    groups: list[tuple[str, list[str]]] = []
    structural = validate(root, data, load_toml(root / TOOLCHAIN))
    groups.append(("assurance", structural))
    owed: dict[str, list[str]] = {}
    if not structural:
        owed = formal_receipts.owed(root, records)
    groups.append(("sites", site_inventory.errors(root)))
    groups.append(("operation records", operation_records.errors(root)))
    groups.append(("adversarial", adversarial.errors(root)))
    groups.append(("retained loaders", check_retained_artifact_loaders.errors(root)))
    failed = False
    for name, errors in groups:
        for error in errors:
            failed = True
            print(f"{name}: {error}", file=sys.stderr)
    for name, entries, total, command in (
        ("assurance", owed, len(records), "python3 assurance/proofs.py run"),
    ):
        for line in owed_report(entries, total, command):
            failed = True
            print(f"{name}: {line}", file=sys.stderr)
    if not failed:
        print(f"assurance: {len(records)} records current; sites, operation records, "
              f"adversarial campaign and retained loaders hold")
    return 1 if failed else 0


HEARTBEAT_SECONDS = 60
TAIL_LINES = 40


class PhaseFailed(Exception):
    """A phase of the earning run failed; `tail` is the end of its output."""

    def __init__(self, message: str, tail: str = ""):
        super().__init__(message)
        self.tail = tail


def _tail(text: str, lines: int = TAIL_LINES) -> str:
    return "\n".join(text.rstrip().splitlines()[-lines:])


def _invoke(command: list[str], cwd: Path, *, label: str | None = None) -> str:
    """Run a command, capturing its output, with a heartbeat while it runs."""
    import threading
    import time

    name = label or " ".join(command)
    print(f"+ {' '.join(command)}", flush=True)
    process = subprocess.Popen(command, cwd=cwd, env=formal_receipts.clean_environment(),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    chunks: list[str] = []
    reader = threading.Thread(target=lambda: chunks.extend(process.stdout), daemon=True)
    reader.start()
    started = time.monotonic()
    while True:
        try:
            process.wait(timeout=HEARTBEAT_SECONDS)
            break
        except subprocess.TimeoutExpired:
            print(f"  ... {name}: still running after {time.monotonic() - started:.0f}s", flush=True)
    reader.join()
    process.stdout.close()
    output = "".join(chunks)
    if process.returncode:
        raise PhaseFailed(f"{name} exited with status {process.returncode}", _tail(output))
    return output


def _timed(label: str, action):
    """Run `action()`, announcing the start and the outcome with elapsed time."""
    import time

    print(f"[start] {label}", flush=True)
    started = time.monotonic()
    try:
        result = action()
    except (PhaseFailed, ValueError, OSError) as error:
        print(f"[FAIL]  {label} after {time.monotonic() - started:.0f}s: {error}", flush=True)
        raise
    print(f"[done]  {label} in {time.monotonic() - started:.0f}s", flush=True)
    return result


def kani_jobs() -> int:
    """Parallel Kani harness processes: a quarter of the cores unless ANTECEDENT_KANI_JOBS says."""
    configured = os.environ.get("ANTECEDENT_KANI_JOBS")
    if configured:
        return max(1, int(configured))
    return max(1, (os.cpu_count() or 1) // 4)


def _translation(directory: Path) -> dict[str, bytes]:
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


def _audit_axioms(package: Path, modules: tuple[str, ...], theorems: set[str]) -> None:
    from tempfile import NamedTemporaryFile

    allowed = {"propext", "Classical.choice", "Quot.sound"}
    with NamedTemporaryFile(mode="w", dir=package, suffix=".lean", encoding="utf-8") as audit:
        for module in modules:
            audit.write(f"import {module}\n")
        audit.write("set_option warningAsError true\n")
        for theorem in sorted(theorems):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.']*", theorem):
                raise ValueError(f"unsupported theorem name {theorem!r}")
            audit.write(f"#print axioms {theorem}\n")
        audit.flush()
        output = _invoke(["lake", "env", "lean", Path(audit.name).name], package)
    reports = re.finditer(
        r"^\s*'([^'\n]+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
        output, re.MULTILINE,
    )
    results = {theorem: {name.strip() for name in axioms.split(",")} if axioms else set()
               for theorem, axioms in (report.groups() for report in reports)}
    for theorem in sorted(theorems):
        if theorem not in results:
            raise ValueError(f"no elaborated axiom report for {theorem}")
        extra = results[theorem] - allowed
        if extra:
            raise ValueError(f"{theorem}: unapproved axioms {sorted(extra)}")


def _lean_phase(source: Path, kind: str, relative: str, module: str, selected: list[dict],
                toolchain: dict) -> str:
    import hashlib
    import shutil

    package = source / relative
    lean_packages.require([relative], source)
    version = _invoke(["lake", "env", "lean", "--version"], package).strip()
    if f"version {toolchain['lean'].split(':v')[-1]}," not in version:
        raise ValueError(f"unexpected Lean toolchain: {version}")
    if kind == "verified_implementation":
        aeneas = os.environ.get("AENEAS_DIR")
        if not aeneas or not Path(aeneas).is_absolute():
            raise ValueError("set AENEAS_DIR to the absolute path of the pinned Aeneas release")
        directory = package / "AntecedentRust/Extracted"
        expected = _translation(directory)
        release = _invoke([str(Path(aeneas) / "aeneas"), "-version"], source).strip()
        if release != f"aeneas {toolchain['aeneas']}":
            raise ValueError(f"unexpected Aeneas toolchain: {release}")
        shutil.rmtree(directory)
        relative_model = "Framing/FunsExternal.lean"
        model = directory / relative_model
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(expected[relative_model])
        _invoke(["bash", "assurance/proofs/rust/extract.sh"], source)
        actual = _translation(directory)
        differences = sorted(path for path in expected.keys() | actual.keys()
                             if expected.get(path) != actual.get(path))
        if differences:
            raise ValueError(f"translation differs from committed output: {differences}")
        binaries = ("aeneas", "charon", "charon-driver")
        version += " " + " ".join(
            f"{name}:{hashlib.sha256((Path(aeneas) / name).read_bytes()).hexdigest()}"
            for name in binaries)
        _invoke(["lake", "exe", "cache", "get"], package)
    # Batch compilation, but never let a theorem resolve through another
    # record's imports. The audit sees only that record's declared roots.
    audits: dict[tuple[str, ...], set[str]] = {}
    for check in selected:
        roots = formal_receipts.lean_roots(check)
        if not roots:
            raise ValueError(f"{module}: missing proof modules")
        audits.setdefault(roots, set()).update(check["theorems"])
    _invoke(["lake", "build", *sorted({m for roots in audits for m in roots})], package)
    for roots, names in audits.items():
        _audit_axioms(package, roots, names)
    return version


def _replay_phase(source: Path, rid: str) -> str:
    """Rerun the Lean generator, then attest only the named successful Rust tests."""
    replay = formal_receipts.REPLAYS[rid]
    package = source / "assurance/proofs"
    lean_packages.require(["assurance/proofs"], source)
    lean = _invoke(["lake", "env", "lean", "--version"], package).strip()
    with tempfile.TemporaryDirectory() as directory:
        generated = Path(directory) / "fixture"
        if replay.generator == "LedgerTraces.lean":
            _invoke(["lake", "exe", "ledger_traces", str(generated)], package)
        else:
            _invoke(["lake", "build", *replay.modules], package)
            _invoke(["lake", "env", "lean", "--run", replay.generator, str(generated)], package)
        if generated.read_bytes() != (source / replay.fixture).read_bytes():
            raise ValueError(f"{rid}: stale generated fixture {replay.fixture}")

    cwd = source / replay.package
    cargo = _invoke(["cargo", "--version"], cwd).strip()
    target = (["-p", "antecedent", "--features", "development", "--lib"] if replay.facade
              else ["--test", Path(replay.runner).stem])
    output = _invoke(["cargo", "test", "--locked", "-j", "2", *target, "--",
                      "--exact", "--format", "pretty", *replay.tests], cwd)
    passed = sorted(re.findall(r"^test (\S+) \.\.\. ok$", output, re.M))
    counts = re.findall(r"^test result: ok\. (\d+) passed; 0 failed; 0 ignored;", output, re.M)
    if not passed or passed != sorted(replay.tests) or counts != [str(len(passed))]:
        raise ValueError(f"{rid}: expected {replay.tests}, observed {passed} with counts {counts}")
    return json.dumps({"lean": lean, "cargo": cargo, "selection": replay.selection()}, sort_keys=True)


def _phase_key(record: dict, check: dict) -> str:
    if check["kind"] == "trace_replay":
        return f"replay:{record['id']}"
    return formal_receipts.TOOLS[check["kind"]]


def _kani_phase(source: Path, harnesses: list[str], toolchain: dict,
                failures: dict[str, str]) -> str:
    from concurrent.futures import ThreadPoolExecutor

    package = source / "assurance/proofs/kani"
    version = _invoke(["cargo", "kani", "--version"], package).strip()
    if f"Kani Rust Verifier {toolchain['kani']}" not in version:
        raise ValueError(f"unexpected Kani toolchain: {version}")

    def one(harness: str) -> None:
        try:
            _timed(f"kani harness {harness}",
                   lambda: _invoke(["cargo", "kani", "--harness", harness], package,
                                   label=f"kani harness {harness}"))
        except (PhaseFailed, ValueError, OSError) as error:
            failures[harness] = f"{error}\n{getattr(error, 'tail', '')}".rstrip()

    jobs = kani_jobs()
    print(f"kani: {len(harnesses)} harness(es), up to {jobs} at a time", flush=True)
    # The first harness builds the shared package alone; the rest reuse that build.
    first, rest = harnesses[:1], harnesses[1:]
    for harness in first:
        one(harness)
    if rest:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(one, rest))
    return version


def _earn(source: Path, records: list[dict], toolchain: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Run every phase; return the tool versions of the phases that passed and the failures.

    A failure is keyed by the tool (`lean`, `lean+aeneas`) or, for Kani, by the harness
    (`kani:<name>`), and holds the tail of the output."""
    checks = [check for record in records for check in record["checks"]]
    execution: dict[str, str] = {}
    failures: dict[str, str] = {}
    for kind, relative, module in (
        ("machine_checked_proof", "assurance/proofs", "Antecedent"),
        ("verified_implementation", "assurance/proofs/rust", "AntecedentRust"),
    ):
        selected = [check for check in checks if check["kind"] == kind]
        if not selected:
            continue
        tool = formal_receipts.TOOLS[kind]
        try:
            execution[tool] = _timed(f"{tool} ({len(selected)} check(s))", lambda: _lean_phase(
                source, kind, relative, module, selected, toolchain))
        except (PhaseFailed, ValueError, OSError) as error:
            failures[tool] = f"{error}\n{getattr(error, 'tail', '')}".rstrip()
    for record in records:
        if not any(c["kind"] == "trace_replay" for c in record["checks"]):
            continue
        key = _phase_key(record, record["checks"][0])
        try:
            execution[key] = _timed(key, lambda: _replay_phase(source, record["id"]))
        except (PhaseFailed, ValueError, OSError) as error:
            failures[key] = f"{error}\n{getattr(error, 'tail', '')}".rstrip()
    harnesses = sorted({harness["name"] for check in checks
                        for harness in check.get("harnesses", [])})
    if harnesses:
        harness_failures: dict[str, str] = {}
        try:
            execution["kani"] = _timed("kani", lambda: _kani_phase(
                source, harnesses, toolchain, harness_failures))
        except (PhaseFailed, ValueError, OSError) as error:
            failures["kani"] = f"{error}\n{getattr(error, 'tail', '')}".rstrip()
        for harness, tail in harness_failures.items():
            failures[f"kani:{harness}"] = tail
    return execution, failures


def _record_failures(record: dict, execution: dict[str, str], failures: dict[str, str]) -> list[str]:
    """The failed phases a record depends on; empty when every check of it passed."""
    reasons = []
    for check in record["checks"]:
        tool = _phase_key(record, check)
        if tool not in execution or tool in failures:
            reasons.append(tool)
        for harness in check.get("harnesses", []):
            if f"kani:{harness['name']}" in failures:
                reasons.append(f"kani:{harness['name']}")
    return sorted(set(reasons))


def run(ids: list[str], root: Path = REPO_ROOT) -> int:
    try:
        with formal_receipts.committed_source(root) as (source, head):
            data = load_records(source / RECORDS)
            toolchain = load_toml(source / TOOLCHAIN)
            chosen = [record for record in data["records"] if not ids or record["id"] in ids]
            unknown = set(ids) - {record["id"] for record in chosen}
            if unknown:
                raise ValueError(f"unknown assurance records {sorted(unknown)}")
            if errors := validate(source, data, toolchain):
                raise ValueError("\n".join(errors))
            checker = formal_receipts.evidence.Checker(source)
            receipts = [formal_receipts.manifest(record, head, {}, checker) for record in chosen]
            execution, failures = _earn(source, chosen, toolchain)
            earned, failed = [], {}
            for record, receipt in zip(chosen, receipts, strict=True):
                reasons = _record_failures(record, execution, failures)
                if reasons:
                    failed[record["id"]] = reasons
                    continue
                receipt["formal_execution"] = {
                    formal_receipts.TOOLS[check["kind"]]: execution[_phase_key(record, check)]
                    for check in record["checks"]
                }
                earned.append(receipt)
        if earned:
            formal_receipts.publish(root, earned)
    except (OSError, ValueError, PhaseFailed, subprocess.CalledProcessError) as error:
        print(f"assurance: {error}", file=sys.stderr)
        return 1
    if earned:
        print(f"assurance: {len(earned)} evidence pass(es) earned at {head[:12]}")
    if failed:
        print(f"assurance: {len(failed)} record(s) not earned", file=sys.stderr)
        for record_id, reasons in sorted(failed.items()):
            print(f"  {record_id}: failed {', '.join(reasons)}", file=sys.stderr)
        for key, tail in sorted(failures.items()):
            print(f"--- {key} (output tail) ---\n{tail}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str]) -> int:
    if argv == ["check"]:
        return check()
    if argv[:1] == ["run"]:
        return run(argv[1:])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
