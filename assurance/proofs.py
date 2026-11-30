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
* `bounded_model_check`: a Kani proof harness run on the production Rust.

A record binds its inputs by digest: the Lean and harness files, the Rust items it covers
(by token, so comment and whitespace edits are neutral), and the pinned toolchain. A
`machine_checked_proof` may also name `model_items`: production items its specification
models without translating them. They are bound by digest the same way, so editing one
stales the record, but nothing about them is machine-checked against the code. A
change to any of them makes the record stale until its checks run again.

    python3 assurance/proofs.py check            # schema, theorems, no sorry, digests current
    python3 assurance/proofs.py run [ID ...]     # run the checks, then rebind the records
    python3 assurance/proofs.py --self-test      # the check rejects deliberately broken inputs

`check` reads files only. `run` needs `lake` (assurance/proofs/lean-toolchain), `cargo kani` at the
version in `assurance/proofs/toolchain.toml`, and, for a `verified_implementation`, `AENEAS_DIR`
pointing to the pinned Aeneas release: it retranslates the Rust and fails if the committed
translation differs. The legacy CI proof jobs stay in place until the proof receipts have been earned.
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


import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import formal_receipts
import identity_sites
import rust_items
import standing_sites
from _repo import REPO_ROOT, load_toml

RECORDS = Path("assurance/proof_records.toml")
TOOLCHAIN = Path("assurance/proofs/toolchain.toml")

CHECK_KINDS = {
    "machine_checked_proof": "lean",
    "verified_implementation": "lean+aeneas",
    "bounded_model_check": "kani",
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
}
RECORD_KEYS = {"id", "proposition", "scope", "trusted", "limitations", "operations", "checks", "result"}
RESULT_KEYS = {"inputs_digest", "checked_commit"}
# Statements that end a proof without proving it, or assume what should be proved.
UNPROVED = re.compile(r"\b(sorry|admit|native_decide)\b|^\s*axiom\s", re.MULTILINE)
LEAN_LEXEME = re.compile(r'/\-|\-/|--|"|\\.|\n')


class Problem(Exception):
    pass


def _sha(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def _read(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise Problem(f"missing input {rel}")
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _lean_code(text: str) -> str:
    # Preserve offsets and lines for diagnostics. Block comments nest in Lean.
    output = []
    depth = 0
    in_string = False
    line_comment = False
    start = 0
    for match in LEAN_LEXEME.finditer(text):
        hidden = depth or in_string or line_comment
        segment = text[start:match.start()]
        output.append(" " * len(segment) if hidden else segment)
        token = match.group()
        if line_comment:
            line_comment = token != "\n"
        elif in_string:
            in_string = token != '"'
        elif depth:
            depth += (token == "/-") - (token == "-/")
        elif token == '"':
            in_string = True
        elif token == "--":
            line_comment = True
        elif token == "/-":
            depth = 1
        output.append(" " * len(token) if token != "\n"
                      and (hidden or depth or in_string or line_comment) else token)
        start = match.end()
    rest = text[start:]
    output.append(" " * len(rest) if depth or in_string or line_comment else rest)
    return "".join(output)


def check_files(check: dict) -> list[str]:
    files = list(check.get("files", []))
    if check["kind"] == "bounded_model_check":
        files += [h["file"] for h in check.get("harnesses", [])]
    return files


def inputs_digest(root: Path, record: dict) -> str:
    """Digest of everything the record's checks depend on."""
    parts: list[str] = [record["id"], record["proposition"], record["scope"]]
    pins = list(TOOLCHAIN_FILES)
    for check in record["checks"]:
        pins += KIND_TOOLCHAIN_FILES[check["kind"]]
        parts.append(json.dumps(
            {k: check[k] for k in sorted(check) if k not in {"files", "rust_items", "model_items"}},
            sort_keys=True,
        ))
        for rel in check_files(check):
            parts += [rel, _read(root, rel)]
        for field in ("rust_items", "model_items"):
            for binding in check.get(field, []):
                parsed = rust_items.File(_read(root, binding["file"]))
                for locator in binding["items"]:
                    digest = parsed.digest(locator, "full")
                    if digest is None:
                        raise Problem(f"{record['id']}: no Rust item {locator} in {binding['file']}")
                    # Rust items keep their unlabelled form, so existing digests are unchanged.
                    parts += ([field] if field == "model_items" else []) + [binding["file"], locator, digest]
    for rel in sorted(set(pins)):
        parts += [rel, _read(root, rel)]
    return _sha(*parts)


def _theorem_declared(text: str, name: str) -> bool:
    """Whether `name` (fully qualified) is declared as a theorem in `text`.

    A declaration's full name is the enclosing namespace followed by its declared name,
    which may itself be dotted (`theorem Contract.means_add_premise`)."""
    code = _lean_code(text)
    declared = re.findall(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+)?theorem\s+([\w.']+)", code, re.M)
    namespaces = [""] + re.findall(r"^namespace\s+([\w.]+)", code, re.M)
    return any((f"{ns}.{d}" if ns else d) == name for ns in namespaces for d in declared)


def validate(root: Path, data: dict, toolchain: dict, *, legacy: bool = True) -> list[str]:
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
        if not legacy:
            if kinds_known:
                try:
                    inputs_digest(root, record)
                except Problem as problem:
                    errors.append(f"{rid}: {problem}")
            continue
        result = record["result"]
        if set(result) != RESULT_KEYS:
            errors.append(f"{rid}: result fields must be exactly {sorted(RESULT_KEYS)}")
            continue
        if not kinds_known:
            continue
        if not re.fullmatch(r"[0-9a-f]{40}", result["checked_commit"]):
            errors.append(f"{rid}: checked_commit must be a full commit id")
        try:
            current = inputs_digest(root, record)
        except Problem as problem:
            errors.append(f"{rid}: {problem}")
            continue
        if current != result["inputs_digest"]:
            errors.append(
                f"{rid}: stale; an input changed since its checks ran at {result['checked_commit'][:12]}. "
                f"Rerun: python3 assurance/proofs.py run {rid}"
            )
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


def check(root: Path = REPO_ROOT, *, legacy: bool = False) -> int:
    data = load_toml(root / RECORDS)
    errors = validate(root, data, load_toml(root / TOOLCHAIN), legacy=legacy)
    if not errors and not legacy:
        errors += formal_receipts.check(root, data["records"])
    # The identity-site inventory the identity records cite must resolve against the code.
    errors += [f"identity sites: {e}" for e in identity_sites.validate(root, *identity_sites._load(root))]
    # So must the standing-site inventory the standing records cite.
    errors += [f"standing sites: {e}" for e in standing_sites.validate(root, *standing_sites._load(root))]
    for error in errors:
        print(f"assurance: {error}", file=sys.stderr)
    if not errors:
        print(f"assurance: {len(load_toml(root / RECORDS)['records'])} records current")
    return 1 if errors else 0


def _invoke(command: list[str], cwd: Path) -> str:
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, env=formal_receipts.clean_environment(),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        result.check_returncode()
    return result.stdout


def _translation(directory: Path) -> dict[str, bytes]:
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


def _audit_axioms(package: Path, module: str, theorems: set[str]) -> None:
    from tempfile import NamedTemporaryFile

    allowed = {"propext", "Classical.choice", "Quot.sound"}
    with NamedTemporaryFile(mode="w", dir=package, suffix=".lean", encoding="utf-8") as audit:
        audit.write(f"import {module}\nset_option warningAsError true\n")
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


def _earn(source: Path, records: list[dict], toolchain: dict) -> dict[str, str]:
    import hashlib
    import shutil

    checks = [check for record in records for check in record["checks"]]
    execution = {}
    for kind, relative, module in (
        ("machine_checked_proof", "assurance/proofs", "Antecedent"),
        ("verified_implementation", "assurance/proofs/rust", "AntecedentRust"),
    ):
        selected = [check for check in checks if check["kind"] == kind]
        if not selected:
            continue
        package = source / relative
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
        _invoke(["lake", "build"], package)
        _audit_axioms(package, module, {name for check in selected for name in check["theorems"]})
        execution[formal_receipts.TOOLS[kind]] = version
    harnesses = sorted({harness["name"] for check in checks
                        for harness in check.get("harnesses", [])})
    if harnesses:
        package = source / "assurance/proofs/kani"
        version = _invoke(["cargo", "kani", "--version"], package).strip()
        if f"Kani Rust Verifier {toolchain['kani']}" not in version:
            raise ValueError(f"unexpected Kani toolchain: {version}")
        for harness in harnesses:
            _invoke(["cargo", "kani", "--harness", harness], package)
        execution["kani"] = version
    return execution


def run(ids: list[str], root: Path = REPO_ROOT) -> int:
    try:
        with formal_receipts.committed_source(root) as (source, head):
            data = load_toml(source / RECORDS)
            toolchain = load_toml(source / TOOLCHAIN)
            chosen = [record for record in data["records"] if not ids or record["id"] in ids]
            unknown = set(ids) - {record["id"] for record in chosen}
            if unknown:
                raise ValueError(f"unknown assurance records {sorted(unknown)}")
            if errors := validate(source, data, toolchain, legacy=False):
                raise ValueError("\n".join(errors))
            checker = formal_receipts.evidence.Checker(source)
            receipts = [formal_receipts.manifest(record, head, {}, checker) for record in chosen]
            execution = _earn(source, chosen, toolchain)
            for record, receipt in zip(chosen, receipts, strict=True):
                receipt["formal_execution"] = {
                    formal_receipts.TOOLS[check["kind"]]: execution[formal_receipts.TOOLS[check["kind"]]]
                    for check in record["checks"]
                }
        formal_receipts.publish(root, receipts)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"assurance: {error}", file=sys.stderr)
        return 1
    print(f"assurance: {len(receipts)} evidence pass(es) earned at {head[:12]}")
    return 0


def self_test(root: Path = REPO_ROOT) -> int:
    """Deliberately broken declarations must each be rejected."""
    data = load_toml(root / RECORDS)
    toolchain = load_toml(root / TOOLCHAIN)
    if errors := validate(root, data, toolchain, legacy=False):
        print("\n".join(errors), file=sys.stderr)
        return 1

    mutations = {
        "unknown check kind": lambda r: r["checks"][0].update(kind="verified"),
        "theorem not declared": lambda r: r["checks"][0]["theorems"].append(
            "Antecedent.Missing.no_such"),
        "no operations": lambda r: r.update(operations=[]),
        "nothing trusted": lambda r: r.update(trusted=[]),
    }
    for name, mutate in mutations.items():
        broken = copy.deepcopy(data)
        mutate(broken["records"][0])
        if not validate(root, broken, toolchain, legacy=False):
            print(f"assurance self-test: {name} was accepted", file=sys.stderr)
            return 1
    print(f"assurance self-test: {len(mutations)} broken declarations rejected")
    return 0


def main(argv: list[str]) -> int:
    if argv == ["check"]:
        return check()
    if argv == ["check", "--legacy"]:
        return check(legacy=True)
    if argv[:1] == ["run"]:
        return run(argv[1:])
    if argv[:1] == ["--self-test"]:
        return self_test()
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
