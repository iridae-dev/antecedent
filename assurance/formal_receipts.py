"""Earn and verify formal passes in the shared evidence store."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import _paths  # noqa: E402, F401


import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import claim_passes
import evidence_manifests as evidence

POLICY = "formal-source-trees-v1"
TOOLS = {"machine_checked_proof": "lean", "verified_implementation": "lean+aeneas",
         "bounded_model_check": "kani", "campaign": "campaign", "trace_replay": "replay"}
# Capture whole source trees until both compiler frontends report a complete closure.
RUST_INPUTS = (".cargo", "crates", "python")
RUST_FILES = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")
RECIPE_FILES = ("assurance/proofs.py", "assurance/formal_receipts.py")
CARRIES = "assurance/formal_carries.toml"


@dataclass(frozen=True)
class Replay:
    """The executable side of a finite check. A receipt must identify this exact run."""
    generator: str
    fixture: str
    runner: str
    tests: tuple[str, ...]
    modules: tuple[str, ...]
    adapters: tuple[str, ...] = ()

    @property
    def facade(self) -> bool:
        return self.runner.startswith("crates/antecedent/")

    @property
    def package(self) -> str:
        return "." if self.facade else f"assurance/replay/{Path(self.runner).stem}"

    def selection(self) -> dict:
        return {"package": self.package, "runner": self.runner, "tests": sorted(self.tests), "passed": len(self.tests),
                "features": ["development"] if self.facade else []}


REPLAYS = {
    "ledger.machine_traces": Replay(
        "LedgerTraces.lean", "assurance/proofs/traces/ledger_machine_traces.json",
        "assurance/adversarial/tests/ledger_machine_replay.rs",
        ("the_trace_file_lists_every_sequence_of_its_scopes",
         "the_production_ledger_follows_every_enumerated_sequence",
         "the_shortest_seeded_fault_sequences_match_the_specification"),
        ("Antecedent.LedgerMachine",),
        ("assurance/adversarial/counterexamples/ledger_faults.json",)),
    "state.operation_traces": Replay(
        "AreaTraces.lean", "assurance/proofs/traces/operation_traces.json",
        "crates/antecedent/src/analysis/prepared/tests/trace_replay.rs",
        tuple("analysis::prepared::tests::trace_replay::" + name for name in (
            "the_operation_trace_file_lists_a_scope_per_stated_area",
            "prepared_sequences_replay_on_the_production_study",
            "artifact_sequences_distinguish_load_with_and_without_an_expected_identity",
            "identity_sequences_replay_reorder_against_a_relevant_change",
            "the_shortest_identity_fault_sequence_matches",
            "reuse_after_a_dependency_change_is_refused_in_the_scope")),
        ("Antecedent.ArtifactAuthority", "Antecedent.PreparedReuse"),
        ("assurance/adversarial/counterexamples/identity_reorder.json",)),
    "composition.declaration_traces": Replay(
        "CompositionTraces.lean", "assurance/proofs/traces/composition_traces.json",
        "assurance/adversarial/tests/composition_replay.rs",
        ("generated_composition_sequences_replay_on_production_admission",
         "composition_oracle_rejects_mutations"),
        ("Antecedent.Composition",),
        ("contract/composition_acceptance.json", "assurance/proofs/composition_methods.tsv",
         "crates/antecedent-stats/examples/composition_acceptance.rs")),
    "compiler.handoff_traces": Replay(
        "CompilerCases.lean", "crates/antecedent/src/planner/lowered/handoff_cases.txt",
        "crates/antecedent/src/planner/lowered/site_tests.rs",
        ("planner::lowered::site_tests::static_linear_handoff_replays_lean_cases",
         "planner::lowered::site_tests::static_linear_layers_agree_with_the_sealed_operation"),
        ("Antecedent.Compiler.HandoffCases",)),
}


def replay_matches(rid: str, identity: str) -> bool:
    try:
        run = json.loads(identity)
    except (ValueError, TypeError):
        return False
    return (rid in REPLAYS and isinstance(run, dict) and bool(run.get("cargo"))
            and bool(run.get("lean")) and run.get("selection") == REPLAYS[rid].selection())


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root)


@contextmanager
def committed_source(root: Path):
    """Run in a fresh archive so local configuration and ignored build products cannot enter."""
    head = git(root, "rev-parse", "HEAD").decode().strip()
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("earning formal evidence requires a clean checkout")
    if git(root, "rev-parse", "HEAD").decode().strip() != head:
        raise ValueError("HEAD changed while selecting the source commit")
    with tempfile.TemporaryDirectory(prefix="antecedent-formal-") as directory:
        snapshot = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(git(root, "archive", head))) as archive:
            archive.extractall(snapshot, filter="data")
        yield snapshot, head
        if git(root, "rev-parse", "HEAD").decode().strip() != head or git(
            root, "status", "--porcelain", "--untracked-files=all"
        ):
            raise ValueError("checkout changed while earning formal evidence")


def binding(record: dict) -> dict:
    definition = {key: value for key, value in record.items() if key != "result"}
    return {"kind": "formal", "key": record["id"],
            "fingerprint": evidence.digest(evidence.canonical(definition))}


def campaign_record() -> dict:
    return {"id": "adversarial_campaign", "checks": [{"kind": "campaign"}]}


def _path_dependencies(checker, base: str, *, tests=False) -> set[str]:
    """Resolve local paths relative to their declaring manifest, including
    target-specific and renamed dependencies. Include optional features too."""
    workspace = tomllib.loads(checker.path("Cargo.toml").read_text(encoding="utf-8"))
    shared = workspace.get("workspace", {}).get("dependencies", {})
    manifest = tomllib.loads(checker.path(f"{base}/Cargo.toml").read_text(encoding="utf-8"))
    tables = ["dependencies", "build-dependencies"]
    if tests:
        tables.append("dev-dependencies")
    found = set()
    for section in (manifest, *manifest.get("target", {}).values()):
        for table in tables:
            for name, spec in section.get(table, {}).items():
                directory = base
                if isinstance(spec, dict) and spec.get("workspace"):
                    directory, spec = "", shared[name]
                if not isinstance(spec, dict) or "path" not in spec:
                    continue
                path = Path(os.path.normpath(Path(directory) / spec["path"]))
                if len(path.parts) != 2 or path.parts[0] != "crates":
                    raise ValueError(f"{base}: untracked local dependency {path}")
                found.add(path.name)
    return found


def crate_closure(checker: evidence.Checker, crates: set[str]) -> set[str]:
    closure, pending = set(), sorted(crates)
    while pending:
        crate = pending.pop()
        if crate in closure:
            continue
        closure.add(crate)
        pending.extend(_path_dependencies(checker, f"crates/{crate}"))
    return closure


def kani_package_crates(checker: evidence.Checker) -> set[str]:
    return _path_dependencies(checker, "assurance/proofs/kani", tests=True)


def _item_crates(record: dict) -> set[str]:
    return {Path(binding["file"]).parts[1]
            for check in record["checks"] for binding in check.get("rust_items", [])
            if Path(binding["file"]).parts[:1] == ("crates",)}


def crate_sources(checker: evidence.Checker, crate: str) -> tuple[set[str], set[str]]:
    """The source a crate's build reads, as (files, trees): its manifest, build script, `src`,
    and the `data` files that are not assurance outputs (`derived_outputs.unbound`); a tree
    leaves those out as it is hashed."""
    import derived_outputs

    base = f"crates/{crate}"
    files = {f"{base}/Cargo.toml"}
    if checker.path(f"{base}/build.rs").is_file():
        files.add(f"{base}/build.rs")
    if checker.path(f"{base}/data").is_dir():
        files.update(path for path in checker.members(f"{base}/data")
                     if not derived_outputs.unbound(path))
    return files, {f"{base}/src"}


LEAN_LEXEME = re.compile(r'/\-|\-/|--|"|\\.|\n')


def lean_code(text: str) -> str:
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


LEAN = "assurance/proofs"
MODULE = r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*"


def lean_roots(check: dict) -> tuple[str, ...]:
    prefix = LEAN + ("/rust/" if check["kind"] == "verified_implementation" else "/")
    roots = set()
    for path in check.get("files", []):
        if not path.endswith(".lean"):
            continue
        name = path.removeprefix(prefix)[:-5].replace("/", ".")
        if not path.startswith(prefix) or not re.fullmatch(MODULE, name):
            raise ValueError(f"invalid Lean root: {path}")
        roots.add(name)
    return tuple(sorted(roots))


def lean_closure(checker: evidence.Checker, roots: set[str]) -> set[str]:
    """Local source imports only. Lake pins external packages and the toolchain.
    Reject unfamiliar syntax rather than silently dropping a dependency."""
    pending = list(roots)
    files: set[str] = set()
    visited = set()
    while pending:
        module = pending.pop()
        base = LEAN + ("/rust" if module.split(".")[0] == "AntecedentRust" else "")
        path = f"{base}/{module.replace('.', '/')}.lean"
        if path in visited:
            continue
        visited.add(path)
        files.add(path)
        text = checker.path(path).read_text(encoding="utf-8")
        code = lean_code(text)
        for token in re.finditer(r"\binclude_str\b", code):
            literal = re.match(r'\s*"([^"\\]+)"', text[token.end():])
            if not literal:
                raise ValueError(f"{path}: unsupported Lean file inclusion")
            included = os.path.normpath(Path(path).parent / literal[1])
            if Path(included).is_absolute() or ".." in Path(included).parts:
                raise ValueError(f"{path}: inclusion outside repository")
            files.add(included)
        for line in code.splitlines():
            if not re.search(r"\bimport\b", line):
                continue
            match = re.fullmatch(rf"\s*(?:(?:public|private|meta)\s+)*import\s+({MODULE})\s*", line)
            if not match:
                raise ValueError(f"{path}: unsupported Lean import {line.strip()!r}")
            dependency = match[1]
            if dependency.split(".")[0] in {"Lean", "Init", "Std", "Aeneas", "Plausible"}:
                continue
            pending.append(dependency)
    return files


def lean_inputs(checker, record, kinds, paths, trees):
    if not kinds.intersection({"machine_checked_proof", "verified_implementation",
                               "trace_replay", "campaign"}):
        return
    paths.update(f"{LEAN}/{file}" for file in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"))
    roots = {m for check in record["checks"] for m in lean_roots(check)}
    if "campaign" in kinds or not roots:
        trees.add(f"{LEAN}/Antecedent")
        paths.add(f"{LEAN}/Antecedent.lean")
        if "verified_implementation" in kinds:
            trees.add(f"{LEAN}/rust")
        return
    if "verified_implementation" in kinds:
        paths.update(f"{LEAN}/rust/{file}" for file in
                     ("lean-toolchain", "lakefile.toml", "lake-manifest.json", "extract.sh"))
    paths.update(lean_closure(checker, roots))


def inputs(checker: evidence.Checker, record: dict) -> list[dict]:
    kinds = {check["kind"] for check in record["checks"]}
    paths = {"assurance/proofs/toolchain.toml", *RECIPE_FILES}
    trees: set[str] = set()
    lean_inputs(checker, record, kinds, paths, trees)
    paths.update(model["file"] for check in record["checks"]
                 for model in check.get("model_items", []))
    crates: set[str] = set()
    if "trace_replay" in kinds:
        replay = REPLAYS[record["id"]]
        paths.update((replay.runner, *replay.adapters))
        paths.update(RUST_FILES)
        trees.add(".cargo")
        if replay.facade:
            # Facade lib tests consume cross-crate fixtures and path modules.
            # Keep the workspace guard until rustc reports those inputs.
            trees.add("crates")
        else:
            paths.update(("assurance/replay/Cargo.toml", "assurance/replay/Cargo.lock"))
            trees.add(replay.package)
            crates = _path_dependencies(checker, replay.package, tests=True)
    elif "campaign" in kinds:
        # The campaign runs the built extension, so it reads every Rust and Python source.
        trees.update(RUST_INPUTS)
        paths.update(RUST_FILES)
    elif kinds - {"machine_checked_proof"}:
        paths.update(RUST_FILES)
        trees.add(".cargo")
        crates = _item_crates(record)
        if "bounded_model_check" in kinds:
            crates |= kani_package_crates(checker)
    for crate in crate_closure(checker, crates):
        crate_files, crate_trees = crate_sources(checker, crate)
        paths |= crate_files
        trees |= crate_trees
    if "bounded_model_check" in kinds:
        trees.add("assurance/proofs/kani")
    if "campaign" in kinds:
        # The digest pin (assurance/proofs/python-version) binds review digests, not the campaign.
        paths.update(("assurance/adversarial/adversarial_campaign.toml", "scripts/adversarial.py"))
        for replay in REPLAYS.values():
            paths.add(f"assurance/proofs/{replay.generator}")
            paths.update((replay.fixture, *replay.adapters))
        trees.update(("assurance/proofs/rust", "assurance/proofs/kani", "assurance/adversarial", "assurance/verification/conformance", "spec"))
    # Check files outside the normal source trees include site inventories,
    # fixture generators and case files. Avoid rebinding already covered modules.
    paths.update(path for check in record["checks"] for path in check.get("files", [])
                 if not any(path.startswith(tree + "/") for tree in trees))
    entries = [*(("file", path) for path in sorted(paths)),
               *(("tree", path) for path in sorted(trees))]
    return [{"kind": kind, "path": path, "role": "execution",
             "digest": checker.input_digest(kind, path)} for kind, path in entries]


def manifest(record: dict, head: str, execution: dict, checker: evidence.Checker) -> dict:
    return {
        "schema": evidence.SCHEMA,
        "normalization": evidence.NORMALIZATION,
        "record": binding(record),
        "commit": head,
        "compiler": {key: checker.pin[key] for key in ("release", "commit")},
        "analyzer": POLICY,
        "inputs": inputs(checker, record),
        "fallbacks": [],
        "formal_execution": execution,
    }


def publish(root: Path, manifests: list[dict]) -> None:
    updates = {}
    for receipt in manifests:
        address, _, _ = evidence.store_manifest(root, receipt)
        updates[claim_passes.pass_ref("formal", receipt["record"]["key"])] = address
    claim_passes.write_index(root, lambda index: index.update(updates))


def carry_fingerprint(checker: evidence.Checker, record: dict, address: str,
                      current_inputs: list[dict]) -> str:
    """Bind the written review to both the earned receipt and today's formal inputs."""
    compiler = {key: checker.pin[key] for key in ("release", "commit")}
    return evidence.digest(evidence.canonical(
        ["formal-judgment-v1", address, binding(record), compiler, current_inputs]
    ))


def owed(root: Path, records: list[dict]) -> dict[str, list[str]]:
    """Each record without a current, complete receipt, with the reasons it owes one."""
    checker = evidence.Checker(root)
    path = root / CARRIES
    carries = tomllib.loads(path.read_text(encoding="utf-8")).get("carry", {}) if path.is_file() else {}
    owing: dict[str, list[str]] = {}
    for record in records:
        ref = claim_passes.pass_ref("formal", record["id"])
        verdict = checker.check(binding(record), ref)
        reasons = list(verdict["reasons"])
        carry = carries.get(record["id"], {})
        reviewing = bool(carry) and all(reason.startswith("input_changed:") for reason in reasons)
        # A carry can review changes to inputs. The prior receipt must still bind the
        # same proof definition, analyzer, compiler and complete tool outcomes.
        if reasons and not reviewing:
            owing[record["id"]] = reasons
            continue
        receipt = checker.load(ref)
        try:
            current = inputs(checker, record)
        except (OSError, ValueError) as error:
            owing[record["id"]] = [*reasons, f"invalid formal inputs: {error}"]
            continue
        if {(i["kind"], i["path"], i["role"]) for i in receipt["inputs"]} != {
                (i["kind"], i["path"], i["role"]) for i in current}:
            reasons.append("incomplete formal input coverage")
        expected = {TOOLS[entry["kind"]] for entry in record["checks"]}
        if set(receipt["formal_execution"]) != expected:
            reasons.append("incomplete formal execution")
        elif "replay" in expected and not replay_matches(record["id"], receipt["formal_execution"]["replay"]):
            reasons.append("missing or mismatched replay selection")
        if (reviewing and reasons and all(reason.startswith("input_changed:") for reason in reasons)
                and all(isinstance(carry.get(key), str) and carry[key].strip()
                        for key in ("reason", "author"))
                and (address := checker.pass_index[ref]) == carry.get("from_receipt")
                and carry_fingerprint(checker, record, address, current) == carry.get("to_fingerprint")):
            reasons.clear()
        if reasons:
            owing[record["id"]] = reasons
    return owing


def check(root: Path, records: list[dict]) -> list[str]:
    return [f"{rid}: {reason}" for rid, reasons in owed(root, records).items() for reason in reasons]


def clean_environment() -> dict[str, str]:
    """Keep compiler and package resolution on the repository's recipes."""
    excluded = ("CARGO_", "RUST", "CHARON_", "EXTRACT_", "LEAN_", "LAKE_",
                "PYTHONPATH", "PYTHONHOME", "PYO3_", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    return {key: value for key, value in os.environ.items()
            if not key.startswith(excluded) or key in {"CARGO_HOME", "RUSTUP_HOME"}}
