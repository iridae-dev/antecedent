#!/usr/bin/env python3
"""Recorded passes of the verification assertions, current while their dependency manifests match.

    bash assurance/verification.sh status [--check]   flagged versus current records; --check exits 1 when any
                                             is flagged and executes nothing (CI and releases)
    bash assurance/verification.sh run [--all] [--carry] [--only PATTERN]
                                             earn flagged Rust assertions
    bash assurance/verification.sh justify --only PATTERN --reason TEXT [--author NAME]
                                             carry flagged passes forward by a written judgment

`assurance/verification/records.toml` holds one row per assertion that passed. Its
`dependency_manifest` is `pass:verification:<selector>` (`scripts/claim_passes.py`): one file,
updated in place. `status` checks that file with `scripts/evidence_manifests.py` only: no
compiler, Cargo or test runs. A row without a pass, or whose pass no longer matches, is
flagged: it needs a new run or a written justification. The recorded pass stays in the file.

`run` builds each flagged Rust test target once with coverage instrumentation in one Nix
derivation, then executes each assertion exactly. A rerun withdraws the old pass first, so a failed or
interrupted run never leaves a superseded pass standing. `--all` reruns every selected assertion.

A flagged pass is carried forward by the cheapest sufficient step. A facade
assertion with a complete, attributed trace binds its typed `output_digest` to the earned
pass. The current encoding covers scalar, policy, and continuous-dose answers whose report
layers can all be represented. A rerun
that reproduces a verified digest replaces the record's carry span with an `output_equivalent`
one from the original earn to the rerun. A rerun with other output earns a new pass. `run --carry` selects only flagged rows with a
verified digest. `justify` binds a `judgment` to the prior receipt and the reviewed inputs, over the whole of
earn to target, and replaces the record's span. A record carries at most one span, never a chain;
`scripts/carry_spans.py` holds its shape and the migration of the earlier chains. `status`
reports spans by kind and the records that owe a span judgment.

A recorded pass is evidence for support only. It is not a measurement and no
coverage or support claim reads it as one.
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


import argparse
import fnmatch
import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from _repo import REPO_ROOT, load_toml
from carry_spans import make_span, owes_judgment, render_span, valid_span
from evidence_fingerprint import Fingerprinter, UnresolvedInput, locate

RECORDS = "assurance/verification/records.toml"


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------

HEADER = """# Recorded passes of the verification assertions (see assurance/verification/verification_records.py).
#
# One [[record]] per verification assertion that passed, written by
# `bash assurance/verification.sh run`, the one place verification assertions
# run. A record is current while its pass matches; a flagged assertion is rerun or
# justified in that same file, and a current one carries forward. A recorded pass is evidence for
# support only. It is never a measurement or a coverage claim.
#
# test         exact selector: rust `crate::binary::module::name` (`lib` for the
#              library target)
# roles        evidence roles of the citing claims
# passed       always true; failures are reported, never recorded
# commit       HEAD when the pass was recorded
# dirty        whether the working tree differed from that commit
# fingerprint  sha256 of the assertion's dependency closure when it passed (identity only)
# recorded_at  UTC time of the pass
# dependency_manifest  pass:verification:<selector>, the standing pass file
# output_digest  digest of the typed results bound by the pass receipt (facade tests only)
# carry        at most one span that carries the pass forward from its earn: kind
#              output_equivalent (a rerun reproduced output_digest) or judgment
#              (`verification_records.py justify`), from_commit, from_fingerprint, to_commit,
#              to_fingerprint, reason, author, and for a judgment input_scope = "manifest" and
#              covers, the inputs changed since the earn. A new carry replaces the span; a span
#              with owes = "span_judgment" ends at its earn and owes one judgment to the tip
"""


FINGERPRINT = re.compile(r"[0-9a-f]{64}")
OUTPUT_DIGEST = re.compile(r"v2:[0-9a-f]{64}")
TRACE_UNIT_KINDS = {"matrix", "construction", "graphless", "capability"}


def valid_carry(record: dict) -> bool:
    """A record carries no span or one span that says what its own earn can support."""
    span = record.get("carry")
    if span is None:
        return True
    if not valid_span(span):
        return False
    if span["kind"] == "output_equivalent":
        digest = record.get("output_digest")
        return (isinstance(digest, str) and bool(OUTPUT_DIGEST.fullmatch(digest))
                and span["to_fingerprint"] == record.get("fingerprint")
                and span.get("to_commit", record.get("commit")) == record.get("commit"))
    return (span["from_fingerprint"] == record.get("fingerprint")
            and span.get("from_commit", record.get("commit")) == record.get("commit"))


def prior_binding(selector: str, record: dict) -> dict:
    """The exact pass a carry would extend."""
    from evidence_earning import binding

    fingerprint = record.get("fingerprint")
    if (record.get("passed") is not True or not isinstance(fingerprint, str)
            or not FINGERPRINT.fullmatch(fingerprint) or not valid_carry(record)):
        raise ValueError("no valid recorded pass or carry span")
    return binding("verification", selector, fingerprint)


def reviewed_fingerprint(checker, selector: str, record: dict, row: dict,
                         legacy: Fingerprinter | None = None) -> str:
    from evidence_earning import declarations

    bound = prior_binding(selector, record)
    if not row["evidence_test"].endswith(".rs"):
        raise ValueError("verification standing requires a Rust test")
    context = declarations(row)
    if legacy is not None:
        context = [legacy.fingerprint(row), context]
    return checker.judgment_fingerprint(bound, record.get("dependency_manifest"),
                                       context=context, project=legacy is None)


def verified_carry_records(root: Path, records: dict[str, dict], selectors) -> dict[str, dict]:
    """Select only prior receipts with an authenticated digest of the current trace format."""
    from evidence_manifests import run_checker

    checker = None
    eligible = {}
    for selector in selectors:
        record = records.get(selector) or {}
        output = record.get("output_digest")
        if not isinstance(output, str) or not OUTPUT_DIGEST.fullmatch(output):
            continue
        try:
            checker = checker or run_checker(root)
            receipt = checker.prior_receipt(prior_binding(selector, record), record.get("dependency_manifest"))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if receipt.get("output_digest") == output:
            eligible[selector] = record
    return eligible


def load_records(root: Path) -> dict[str, dict]:
    path = root / RECORDS
    if not path.is_file():
        return {}
    data = load_toml(path)
    return {r["test"]: r for r in data.get("record", [])}


def write_records(root: Path, records: dict[str, dict]) -> None:
    out = [HEADER]
    for test in sorted(records):
        r = records[test]
        out.append(
            "\n[[record]]\n"
            f"test = {json.dumps(test)}\n"
            f"roles = {json.dumps(list(r['roles']))}\n"
            "passed = true\n"
            f"commit = {json.dumps(r['commit'])}\n"
            f"dirty = {'true' if r.get('dirty') else 'false'}\n"
            f"fingerprint = {json.dumps(r['fingerprint'])}\n"
            f"recorded_at = {json.dumps(r['recorded_at'])}\n"
            + (f"dependency_manifest = {json.dumps(r['dependency_manifest'])}\n" if r.get("dependency_manifest") else "")
            + (f"output_digest = {json.dumps(r['output_digest'])}\n" if r.get("output_digest") else "")
            + (f"carry = {render_span(r['carry'])}\n" if r.get("carry") else "")
        )
    (root / RECORDS).parent.mkdir(parents=True, exist_ok=True)
    (root / RECORDS).write_text("".join(out), encoding="utf-8", newline="\n")


def git_state(root: Path) -> tuple[str, bool]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, text=True, capture_output=True)
    return head.stdout.strip() or "unknown", bool(dirty.stdout.strip())


def classify(root: Path, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(owed, current) rows, each annotated with its selector. A row is current only when its
    recorded pass has a dependency manifest whose inputs and declarations still match, or a
    judgment carried it to the row's current fingerprint."""
    from evidence_earning import binding, declarations
    from evidence_manifests import run_checker

    records = load_records(root)
    checker = fp = None
    owed, current = [], []
    for row in rows:
        if not row["evidence_test"].endswith(".rs"):
            raise ValueError("verification standing requires a Rust test")
        info = locate(root, row)
        rec = records.get(info["selector"])
        item = {**row, "selector": info["selector"], "fingerprint": None, "manifest_reasons": ["no_manifest"]}
        if rec and not valid_carry(rec):
            item["manifest_reasons"] = ["invalid_carry_span"]
            owed.append(item)
            continue
        if rec and rec.get("passed") is True and rec.get("dependency_manifest"):
            checker = checker or run_checker(root)
            status = checker.check(binding("verification", info["selector"], rec.get("fingerprint")), rec["dependency_manifest"])
            if status["current"]:
                manifest = checker.load(rec["dependency_manifest"])
                if manifest.get("declarations") != declarations(row):
                    status["current"] = False
                    status["reasons"].append("verification_declarations_changed")
            item.update(fingerprint=rec.get("fingerprint"), manifest_reasons=status["reasons"])
            if status["current"]:
                current.append(item)
                continue
        span = (rec or {}).get("carry")
        if owes_judgment(span):
            item["manifest_reasons"].append("span_judgment_owed")
        elif span and span["kind"] == "judgment":
            try:
                checker = checker or run_checker(root)
                legacy = None
                if "input_scope" not in span:
                    fp = legacy = fp or current_fingerprinter(root)
                reviewed = reviewed_fingerprint(checker, info["selector"], rec, row, legacy)
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
                item["manifest_reasons"].append(f"judgment_owed:{error}")
                owed.append(item)
                continue
            if reviewed == span["to_fingerprint"]:
                item.update(fingerprint=rec.get("fingerprint"), manifest_reasons=[*item["manifest_reasons"], "justified"])
                current.append(item)
                continue
        owed.append(item)
    return owed, current


def current_fingerprinter(root: Path) -> Fingerprinter:
    """Conservative source closure supplementing the prior receipt when reviewing a judgment."""
    return Fingerprinter(root, platform=False, environ={}, verification_build=True)


def carry_span(old: dict | None, item: dict, commit: str) -> dict | None:
    """The span of a new pass: its rerun reproduced the earned output, else none. The span
    starts at the original earn, so a further rerun replaces its end and never lengthens it."""
    digest = item.get("output_digest")
    if not old or not digest or not OUTPUT_DIGEST.fullmatch(digest) or old.get("output_digest") != digest:
        return None
    span = old.get("carry")
    earn = span if span and span["kind"] == "output_equivalent" else old
    origin = earn["from_fingerprint"] if earn is span else old["fingerprint"]
    if origin == item["fingerprint"]:
        return None
    return make_span("output_equivalent", origin, item["fingerprint"], "output digest unchanged",
                     "verification_records.py", to_commit=commit,
                     from_commit=span.get("from_commit") if earn is span else old.get("commit"))


def record_passes(root: Path, items: list[dict], *, source_state: tuple[str, bool] | None = None,
                  previous: dict[str, dict] | None = None) -> int:
    """Merge passing rows, each with the dependency manifest it earned, into the ledger.
    `previous` holds verified carry candidates from before the run withdrew them."""
    if not items:
        return 0
    if any(not item["evidence_test"].endswith(".rs") or item["selector"].partition("::")[0].endswith(".py")
           for item in items):
        raise ValueError("verification standing requires a Rust test")
    commit, dirty = source_state if source_state is not None else git_state(root)
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = load_records(root)  # reread: another gate may have written meanwhile
    for item in items:
        old = (previous or {}).get(item["selector"])
        record = {
            "roles": item.get("roles") or ["verification"],
            "commit": commit,
            "dirty": dirty,
            "fingerprint": item["fingerprint"],
            "recorded_at": now,
            "dependency_manifest": item["dependency_manifest"],
        }
        if item.get("output_digest"):
            record["output_digest"] = item["output_digest"]
        if span := carry_span(old, item, commit):
            record["carry"] = span
        records[item["selector"]] = record
    write_records(root, records)
    return len(items)


def withdraw_records(root: Path, items: list[dict]) -> None:
    """A rerun supersedes old passes, including if it fails or is interrupted."""
    records = load_records(root)
    changed = False
    for item in items:
        if item["selector"] in records:
            del records[item["selector"]]
            changed = True
    if changed:
        write_records(root, records)


def all_verification_rows(root: Path) -> list[dict]:
    """The verification assertions: the same set the engineering filter leaves out."""
    import evidence_audit

    return evidence_audit.all_verification_rows(root)


# --------------------------------------------------------------------------
# Execution capture
# --------------------------------------------------------------------------

PASSED_ONE = re.compile(r"test result: ok\. 1 passed")

from evidence_capture import (  # noqa: E402  (shared with measurement)
    region_coverage,  # noqa: F401  (re-exported)
)


class SelectorError(ValueError):
    """A verification row does not name exactly one test: an infrastructure error, not a failure."""


def exact_test_name(root: Path, row: dict, info: dict) -> str:
    """The libtest name of a Rust row, including inline modules around its test function.

    The selector carries the file's module path; a test inside `mod tests { ... }` (or any
    inline module) is named through those modules too. Resolved from source before any
    build, so a row that names no unique test stops the run immediately."""
    import test_evidence as te

    base = info["selector"].split("::", 2)[2]
    prefix, _, function = base.rpartition("::")
    masked = te.source_masked(root / row["evidence_test"])
    found = [m.start() for m in re.finditer(rf"\bfn\s+{re.escape(function)}\s*[<(]", masked.skeleton)]
    if len(found) != 1:
        raise SelectorError(f"{info['selector']}: {len(found)} functions named {function} in {row['evidence_test']}")
    # The module path is where the file is declared, which a `#[path]` attribute can make
    # differ from where it sits. A test can also be reachable from a second Cargo target.
    # Use a discovered module path only for the target the scheduler actually selected.
    target = te.target_root(root / row["evidence_test"])
    scheduled = info.get("target")
    if target is not None and (not scheduled or target[2][:len(scheduled)] == scheduled):
        prefix = te.module_path(root / row["evidence_test"], target[0]).rstrip(":")
    inner = [block.name for block in sorted(te.module_items(masked), key=lambda block: block.body[0])
             if block.body[0] < found[0] < block.body[1]]
    return "::".join([part for part in (prefix, *inner) if part] + [function])


def rust_execution_info(root: Path, row: dict) -> dict:
    """Resolve the exact executable test name separately from its stable evidence selector."""
    info = locate(root, row)
    if info["lang"] != "rust":
        raise ValueError("Rust earning requires Rust assertions")
    info["libtest"] = exact_test_name(root, row, info)
    return info


FACADE = "antecedent"
TRACES = Path("target") / "verification-traces"


def trace_file(root: Path, selector: str) -> Path:
    """Where one assertion's run writes its evidence trace."""
    return root / TRACES / f"{hashlib.sha256(selector.encode()).hexdigest()[:16]}.tsv"


def trace_digest(text: str, test: str) -> str | None:
    """Ordered typed answers of one test, available only when every result is represented."""
    answers = []
    route = None
    binary = None
    for line in text.splitlines():
        fields = line.split("\t")
        if fields[0] in ("route-diagnostic", "unit-return"):
            return None
        if fields[0] not in ("route", "output", "output-v2"):
            continue
        # An exact-binary capture runs one test. An output from an unnamed or foreign worker
        # belongs to an unaccounted part of that test, so no digest can describe the whole run.
        if len(fields) < 3 or fields[2] != test or not fields[1] or binary not in (None, fields[1]):
            return None
        binary = fields[1]
        if fields[0] == "route":
            if route is not None or len(fields) < 6 or len(fields) % 2 != 0 or not fields[3]:
                return None
            units = list(zip(fields[4::2], fields[5::2], strict=True))
            if any(kind not in TRACE_UNIT_KINDS or not ident or ident == "-" for kind, ident in units):
                return None
            route = fields[3:]
            continue
        if route is None or fields[0] != "output-v2" or len(fields) != 4 or not FINGERPRINT.fullmatch(fields[3]):
            return None
        answers.append((route, fields[3]))
        route = None
    if route is not None or not answers:
        return None
    return "v2:" + hashlib.sha256(json.dumps(answers, separators=(",", ":")).encode()).hexdigest()


def output_digest(root: Path, info: dict) -> str | None:
    """The output digest of an assertion that just passed (`capture_one`)."""
    path = trace_file(root, info["selector"])
    if info.get("crate") != FACADE or not path.is_file():
        return None
    return trace_digest(path.read_text(encoding="utf-8"), info.get("libtest") or info["selector"].split("::", 2)[2])


def publication_observations(root: Path, info: dict, binary: Path) -> dict:
    """The publication events from the exact Nix assertion that just passed."""
    from evidence_trace_receipts import observations

    path = trace_file(root, info["selector"])
    facts = observations(path, binary.stem, {info["libtest"]})["tests"][info["libtest"]]
    return {name: facts[name] for name in ("executed", "declared", "returned", "refused") if facts.get(name)}


def capture_one(root: Path, binary: str, info: dict, env: dict[str, str], run=subprocess.run,
                *, llvm_tools: dict[str, str]) -> dict[str, set[int]] | None:
    """Run one Rust assertion's instrumented binary; its executed regions, or `None` on failure.

    Running no test at all is an infrastructure error and raises: a wrong name or a missing
    test must stop the run, not be recorded as one more failure. A facade assertion writes
    a fresh evidence trace (`output_digest`). The tools are the pinned `llvm-profdata` and
    `llvm-cov` from the Nix build that produced `binary`."""
    from evidence_capture import instrumented_run
    libtest = info.get("libtest") or info["selector"].split("::", 2)[2]
    if info.get("crate") == FACADE:
        trace = trace_file(root, info["selector"])
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.unlink(missing_ok=True)
        env = {**env, "ANTECEDENT_EVIDENCE_TRACE": str(trace)}
    tools = llvm_tools
    status, output, coverage, problem = instrumented_run(
        binary, ["--exact", libtest, "--include-ignored", "--test-threads", "1"],
        cwd=root / "crates" / info["crate"], env=env, tools=tools, run=run)
    if re.search(r"^running 0 tests$", output, re.M):
        raise SelectorError(f"{info['selector']}: the test binary has no test named {libtest}")
    if status != 0 or not PASSED_ONE.search(output):
        print(f"FAIL: {info['selector']}: not captured\n{output[-400:]}")
        return None
    if coverage is None:
        print(f"FAIL: {info['selector']}: {problem}")
        return None
    return coverage


def earn_rust(root: Path, items: list[dict], run=subprocess.run, *,
              check_reproducible: bool = False, previous: dict[str, dict] | None = None,
              allowed_outputs: dict[str, str] | None = None) -> int:
    """Earn the given Rust rows from committed HEAD.

    One Nix derivation builds the owed targets. Each assertion then runs exactly.
    The ledger is written as each target finishes, so an interrupted run keeps what
    it finished. Returns the number of failures. `previous` (default: the ledger now)
    holds the records whose verified carry spans the new passes may replace."""
    root = root.resolve()
    from evidence_earning import require_compile_environment
    require_compile_environment(root)
    return earn_rust_nix(root, items, run, check_reproducible=check_reproducible,
                         previous=previous, allowed_outputs=allowed_outputs)


def _remember_nix_output(root: Path, allowed: dict[str, str], relative: str) -> None:
    """Remember only this run's exact output bytes for subsequent source checks."""
    path = root / relative
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise RuntimeError(f"evidence output is missing or linked: {relative}")
    allowed[relative] = hashlib.sha256(path.read_bytes()).hexdigest()


# A run writes its accumulated records once this many targets, or this many seconds, have
# finished since the last write, and once at the end; passes are written as each target ends.
RECORD_FLUSH_TARGETS = 20
RECORD_FLUSH_SECONDS = 60.0


def earn_rust_nix(root: Path, items: list[dict], run=subprocess.run, *,
                  scientific_targets: list[tuple[str, str, str]] | None = None,
                  check_reproducible: bool = False, previous: dict[str, dict] | None = None,
                  allowed_outputs: dict[str, str] | None = None) -> int:
    """Build every owed target in one audited Nix derivation, then capture and record each."""
    import contextlib
    import time
    from concurrent.futures import as_completed

    from evidence_earning import (Preparation, Snapshot, _validated_build, binding, publish_executed,
                                  require_compile_environment)
    from evidence_platforms import earning_platform
    from nix_artifact_identity import target_binary
    from nix_evidence_build import build_committed_targets
    from evidence_manifests import pinned_checkout
    from nix_evidence_capture import (CHECKOUT_LOCK, _checkout_at, finish_built_target, prepare_built_target,
                                      submit_rows, verify_run_snapshots)
    from nix_evidence_source import _clean_head

    root = root.resolve()
    previous = load_records(root) if previous is None else previous
    # Refuse before any work on a host that cannot earn; a platform that prepares
    # itself realises its build inputs here on first use. The sandbox rule is
    # checked here, before the boundary fixture or the derivation.
    from evidence_platforms import require_sandbox
    require_sandbox(root, earning_platform(root, prepare=True))
    require_compile_environment(root)
    allowed = {} if allowed_outputs is None else allowed_outputs
    _clean_head(root, allowed)  # Run outputs may be allowed only after starting clean.
    groups: dict[tuple[str, tuple[str, ...]], list[tuple[dict, dict]]] = {}
    unresolved = []
    for row in items:
        try:
            info = rust_execution_info(root, row)
        except SelectorError as error:
            unresolved.append(str(error))
            continue
        groups.setdefault((info["crate"], tuple(info["target"])), []).append((row, info))
    if unresolved:
        # Before any build: a row that names no unique test cannot be earned.
        raise SelectorError("verification rows name no unique test:\n  " + "\n  ".join(unresolved))
    if not groups:
        return 0
    # Before the full build: a disposable crate built through the same recipe must run
    # on the host, find its test by its exact name and read a committed file through
    # CARGO_MANIFEST_DIR. A boundary defect then stops the run in seconds, not after
    # every target has been compiled.
    from nix_evidence_engineering_fixture import run_fixture
    print("verification records: boundary preflight", flush=True)
    run_fixture()
    fp = Fingerprinter(root, verification_build=True)
    failed = recorded = 0

    def cargo_target(crate: str, target: tuple[str, ...]) -> tuple[str, str, str]:
        if target == ("--lib",):
            return crate, "lib", ""
        if len(target) == 2 and target[0] == "--test":
            return crate, "test", target[1]
        raise ValueError("unsupported Cargo target")

    _clean_head(root, allowed)
    print(f"verification records: resolving Nix binaries for {len(groups)} target(s)", flush=True)
    deps_features = None
    if scientific_targets is None:
        # The cached dependency build covers every verification and measurement target,
        # owed or not: the measurement earning builds the same dependency derivation.
        from nix_evidence_build import evidence_deps_targets
        scientific_targets, deps_features = evidence_deps_targets(root)
    builds = build_committed_targets(root, [cargo_target(c, t) for c, t in groups],
                                     deps_targets=scientific_targets, check_reproducible=check_reproducible,
                                     allowed_outputs=allowed, reuse_built_targets=True,
                                     deps_features=deps_features)
    ledger = "assurance/verification/records.toml"
    prepared = []
    # The build, artifact and checkout checks every snapshot of a target would repeat run
    # once before the target's snapshots and once after; its rows share one checker of
    # the checkout state those checks hold fixed.
    preparation = Preparation(root, allowed)
    commits = {built["source"]["commit"] for built in builds.values()}
    if len(commits) != 1:
        raise RuntimeError("one earning run records one source commit")
    commit = commits.pop()
    # The rows of every target read one checkout, which `preparation.target` checks clean
    # at `commit` before and after each target's snapshots: its files are read once.
    with pinned_checkout(root, commit):
        for (crate, target), todo in sorted(groups.items()):
            built = builds[cargo_target(crate, target)]
            # Audit and builder policy must be checked before withdrawing or running: once per
            # unchanged daemon configuration, audit and unit graph, which every target of one
            # derivation shares. `preparation.target` checks the checkout before and after.
            _validated_build(root, built)
            with preparation.target(built):
                snapshots = {
                    info["selector"]: Snapshot(root, row, binding("verification", info["selector"], None), fp,
                                               nix_build=built, allowed_outputs=allowed, prepared=preparation)
                    for row, info in todo
                }
            prepared.append((crate, target, todo, built, snapshots))
            if len(prepared) % 10 == 0 or len(prepared) == len(groups):
                print(f"verification records: prepared {len(prepared)}/{len(groups)} targets", flush=True)
    # Every build is validated and every snapshot taken before any pass is withdrawn,
    # and the ledger is rewritten once rather than once per target.
    _clean_head(root, allowed)
    selections = [info for _, _, todo, _, _ in prepared for _, info in todo]
    previous = verified_carry_records(root, previous, (info["selector"] for info in selections))
    withdraw_records(root, selections)
    if (root / ledger).is_file():
        _remember_nix_output(root, allowed, ledger)
    # Every row of every target is queued at once, longest first by the last recorded wall
    # times, so one long assertion never starts last and the capture slots never wait on
    # recording. A test runs a store executable: its execution takes no checkout lock.
    from evidence_capture import last_durations, longest_first
    from nix_evidence_capture import VERIFICATION_TIMINGS
    seconds = last_durations(root / VERIFICATION_TIMINGS)
    targets = []
    for crate, target, todo, built, snapshots in prepared:
        captured = prepare_built_target(root, [row for row, _ in todo], built, allowed_outputs=allowed)
        targets.append({"crate": crate, "target": target, "todo": todo, "built": built,
                        "snapshots": snapshots, "captured": captured, "futures": [None] * len(todo)})
    queue = longest_first([(t, i) for t in targets for i in range(len(t["todo"]))],
                          lambda pair: seconds.get(pair[0]["todo"][pair[1]][1]["selector"]))
    owner = {}
    for t, i in queue:
        future, = submit_rows(t["captured"], [t["captured"]["infos"][i]], run)
        t["futures"][i] = future
        owner[future] = t
    remaining = {id(t): len(t["todo"]) for t in targets}
    earned: list[dict] = []
    flushed = time.monotonic()
    targets_since_flush = 0

    def flush() -> int:
        """Write the accumulated records; called under the lock right after a checkout check."""
        nonlocal earned, flushed, targets_since_flush
        count = record_passes(root, earned, source_state=(commit, False), previous=previous)
        if count and (root / ledger).is_file():
            _remember_nix_output(root, allowed, ledger)
        earned, flushed, targets_since_flush = [], time.monotonic(), 0
        return count

    def record(t: dict) -> None:
        """Publish one finished target. Everything read and digested here runs outside the
        lock; the lock covers one checkout check, the writes, and the allowing of what was
        written, so a check never sees an output not yet allowed."""
        nonlocal failed, recorded, targets_since_flush
        built, snapshots = t["built"], t["snapshots"]
        result = finish_built_target(t["captured"], [f.result() for f in t["futures"]],
                                     continue_on_failure=True)
        failed += len(result["failures"])
        # The per-row checks of the build's policy and artifact, once for the target: the
        # artifact was rechecked as its rows finished, and the checkout is checked below
        # before anything is written.
        require_compile_environment(root)
        policy = _validated_build(root, built)
        staged = []
        for row, info in t["todo"]:
            selector = info["selector"]
            if selector not in result["coverage"]:
                continue
            snapshot = snapshots[selector]
            output = output_digest(root, info)
            if output:
                snapshot.manifest["output_digest"] = output
            try:
                if snapshot.nix_policy != policy:
                    raise RuntimeError("Nix evidence build policy changed during execution")
                if info["crate"] == FACADE:
                    snapshot.manifest["verification_publication"] = publication_observations(
                        root, info, target_binary(built["artifact"]),
                    )
                ref = publish_executed(snapshot, built, result["coverage"][selector],
                                       checkout_checked=True, stage=True)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"FAIL: {selector}: {error}")
                failed += 1
                continue
            staged.append((row, info, ref, output))
        from claim_passes import pass_ref, read_stored_pass
        from evidence_manifests import manifest_id
        with CHECKOUT_LOCK:
            # The only checkout check per target, and the only Git call under the lock.
            _checkout_at(root, commit, allowed)
            for row, info, ref, output in staged:
                selector = info["selector"]
                snapshot = snapshots[selector]
                # The pass and the objects it names are this run's own outputs.
                for path in snapshot.write_staged():
                    _remember_nix_output(root, allowed, path)
                if manifest_id(read_stored_pass(root, pass_ref("verification", selector))) != ref:
                    raise RuntimeError("published evidence pass does not match its content address")
                earned.append({**row, "selector": selector,
                               "dependency_manifest": pass_ref("verification", selector),
                               "fingerprint": snapshot.manifest["record"]["fingerprint"],
                               "output_digest": output})
            targets_since_flush += 1
            if earned and (targets_since_flush >= RECORD_FLUSH_TARGETS
                           or time.monotonic() - flushed >= RECORD_FLUSH_SECONDS):
                recorded += flush()
        print(f"  {t['crate']} {' '.join(t['target'])}: {len(staged)}/{len(t['todo'])} earned", flush=True)

    try:
        # Read once for the run, not once per checker: the checkout stays at `commit`
        # but for this run's outputs, which every write checks first.
        with pinned_checkout(root, commit):
            for future in as_completed(owner):
                t = owner[future]
                remaining[id(t)] -= 1
                if not remaining[id(t)]:
                    record(t)
    except BaseException:
        for future in owner:
            future.cancel()
        if earned:
            # Passes already written keep their records, unless the checkout changed.
            with contextlib.suppress(Exception), CHECKOUT_LOCK:
                _checkout_at(root, commit, allowed)
                recorded += flush()
        raise
    if earned:
        with CHECKOUT_LOCK:
            _checkout_at(root, commit, allowed)
            recorded += flush()
    # The snapshots each target checked the checkout against, checked in full once.
    verify_run_snapshots(root, allowed)
    print(f"verification records: earned {recorded} Rust pass(es); {failed} failed")
    return failed


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def force_all(args: argparse.Namespace | None = None) -> bool:
    return bool(getattr(args, "all", False)) or os.environ.get("ANTECEDENT_VERIFICATION_ALL") == "1"


def cmd_status(root: Path, args: argparse.Namespace) -> int:
    from _source_cache import frozen_sources

    # Status only reads: one snapshot of the tree serves every row.
    with frozen_sources():
        rows = all_verification_rows(root)
        owed, current = classify(root, rows)
        return report_status(root, owed, current, check=args.check)


def report_status(root: Path, owed: list[dict], current: list[dict], *, check: bool) -> int:
    rows = owed + current
    # A row with no record has never been earned: it is owed. One whose record no longer
    # matches is flagged.
    unearned = [item for item in owed if item["manifest_reasons"] == ["no_manifest"]]
    flagged = [item for item in owed if item["manifest_reasons"] != ["no_manifest"]]
    print(f"verification records: {len(current)} current, {len(flagged)} flagged, "
          f"{len(unearned)} owed of {len(rows)}")
    for item in flagged:
        print(f"  flagged: {item['selector']} ({', '.join(item['manifest_reasons'][:3])})")
    for item in unearned:
        print(f"  owed: {item['selector']}")
    # Every row must name exactly one test, so a run never builds for a name it cannot find.
    unresolved = []
    for row in rows:
        try:
            exact_test_name(root, row, locate(root, row))
        except SelectorError as error:
            unresolved.append(str(error))
    for problem in unresolved:
        print(f"FAIL: {problem}")
    records = load_records(root)
    carried = (selector for selector, record in records.items() if record.get("carry"))
    report_carry(records, set(verified_carry_records(root, records, carried)))
    # Evidence no record reaches is never committed: a run prunes it as it finishes.
    from evidence_manifests import unreachable_evidence
    orphans = unreachable_evidence(root)
    if orphans:
        print(f"FAIL: {len(orphans)} stored evidence file(s) no record reaches; "
              "run `bash assurance/verification.sh prune`")
    return int(bool(unresolved) or (check and bool(owed or orphans)))


def report_carry(records: dict[str, dict], verified_outputs: set[str]) -> None:
    """Carried passes by span kind, the records that owe a span judgment, and every record a
    judgment carries."""
    kinds: dict[str, int] = {}
    owing, judged, legacy = [], [], []
    for selector in sorted(records):
        record = records[selector]
        span = record.get("carry")
        if not span or not valid_carry(record):
            continue
        if owes_judgment(span):
            owing.append(selector)
            continue
        kinds[span["kind"]] = kinds.get(span["kind"], 0) + 1
        if span["kind"] == "judgment":
            judged.append(selector)
        elif selector not in verified_outputs:
            legacy.append(selector)
    if kinds:
        print("verification records: carried passes by span: "
              + ", ".join(f"{kind}: {kinds[kind]}" for kind in sorted(kinds)))
    for selector in owing:
        print(f"  owes a span judgment: {selector}")
    for selector in judged:
        print(f"  judged: {selector}")
    for selector in legacy:
        print(f"  historical, unverified output equivalence: {selector}")


NOT_INPUT_REASONS = ("no_manifest", "invalid_carry_span", "span_judgment_owed", "judgment_owed", "justified")


def cmd_justify(root: Path, args: argparse.Namespace) -> int:
    """Carry flagged passes forward by a written judgment, to their current fingerprints."""
    from evidence_manifests import Checker

    if not args.reason.strip() or not args.author.strip():
        print("FAIL: a judgment needs a reason and an author")
        return 2
    owed, _ = classify(root, all_verification_rows(root))
    selected = [item for item in owed if matches_only(item, args.only)]
    if not selected:
        print(f"FAIL: --only {args.only!r} matches no flagged verification assertion")
        return 2
    records = load_records(root)
    checker = Checker(root)
    commit = git_state(root)[0]
    updates = {}
    refused = []
    for item in selected:
        selector = item["selector"]
        record = records.get(selector) or {}
        row = {k: v for k, v in item.items() if k not in ("selector", "fingerprint", "manifest_reasons")}
        try:
            reviewed = reviewed_fingerprint(checker, selector, record, row)
            changed = [reason for reason in item["manifest_reasons"] if not reason.startswith(NOT_INPUT_REASONS)]
            updates[selector] = make_span("judgment", record["fingerprint"], reviewed, args.reason, args.author,
                                          from_commit=record.get("commit"), to_commit=commit,
                                          input_scope="manifest", covers=changed)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            refused.append(f"{selector}: {error}")
    if refused:
        print("FAIL: these assertions have no verifiable prior pass to carry:\n  " + "\n  ".join(refused))
        return 1
    for selector, entry in updates.items():
        record = records[selector]
        record["carry"] = entry
        print(f"  justified: {selector} ({len(entry['covers'])} changed input(s) covered)")
    write_records(root, records)
    print(f"verification records: justified {len(selected)} pass(es)")
    return 0


def cmd_refine(root: Path, args: argparse.Namespace) -> int:
    """Narrow earned records' inputs by the current precision rules, running nothing
    (`evidence_refine`), then prune what no record reaches."""
    from evidence_manifests import Checker
    from evidence_refine import refine_records
    from nix_evidence_source import _clean_head
    _clean_head(root)
    rows = {locate(root, row)["selector"]: row for row in all_verification_rows(root)}
    records = load_records(root)
    checker = Checker(root)
    work = []
    for selector, record in records.items():
        ref = record.get("dependency_manifest")
        if ref and selector in rows:
            work.append((record, checker.load(ref), rows[selector]))
    # Measurements and probe attestations are bound by the same rules, from the
    # row of the measurement's test. A manifest is content-addressed and named nowhere but
    # its record, so the reference is rewritten in place.
    import _repo
    from measurement_status import load_attestations
    from evidence_fingerprint import coverage_row
    coverage = {str(r.get("id")): r for r in _repo.load_toml(root / "assurance/measurement/records.toml").get("record", [])}
    stores = {"assurance/measurement/records.toml": list(coverage.values()),
              "assurance/measurement/measurement_probe_attestations.toml":
                  [r for r in load_attestations(root / "assurance/measurement/measurement_probe_attestations.toml")
                   if str(r.get("record_id")) in coverage]}
    for rows_ in stores.values():
        for row in rows_:
            measured = coverage[str(row.get("record_id", row.get("id")))]
            if row.get("dependency_manifest") and measured.get("test"):
                work.append((row, checker.load(row["dependency_manifest"]),
                             coverage_row(measured["test"], measured.get("dgp", ""))))
    moved = refine_records(root, work)
    if moved:
        for record in records.values():
            if record.get("dependency_manifest") in moved:
                record["dependency_manifest"] = moved[record["dependency_manifest"]]
        write_records(root, records)
        for rel in stores:
            path = root / rel
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for old, new in moved.items():
                text = text.replace(f'dependency_manifest = "{old}"', f'dependency_manifest = "{new}"')
            path.write_text(text, encoding="utf-8")
    print(f"evidence records: refined {len(moved)} manifest(s) without running anything")
    return cmd_prune(root, args)


def cmd_prune(root: Path, args: argparse.Namespace) -> int:
    from evidence_manifests import prune_evidence
    removed = prune_evidence(root)
    print(f"verification records: pruned {len(removed)} stored evidence file(s) no record reaches")
    return 0


def matches_only(item: dict, patterns: list[str]) -> bool:
    """Does a row match any `--only` pattern (substring or glob) on its selector, test path or id?"""
    if not patterns:
        return True
    fields = [str(item.get(k) or "") for k in ("selector", "evidence_test", "id")]
    return any(
        pattern in field or fnmatch.fnmatchcase(field, pattern) for pattern in patterns for field in fields
    )


def cmd_run(root: Path, args: argparse.Namespace) -> int:
    from evidence_earning import require_compile_environment
    require_compile_environment(root)
    rows = all_verification_rows(root)
    owed, current = classify(root, rows)
    only = list(getattr(args, "only", None) or [])
    if only and not any(matches_only(i, only) for i in owed + current):
        print(f"FAIL: --only {only!r} matches no verification assertion")
        return 2
    carry = bool(getattr(args, "carry", False))
    candidates = (owed + current) if force_all(args) and not carry else owed
    previous = load_records(root)
    run_items = [i for i in candidates if matches_only(i, only)]
    if carry:
        verified = verified_carry_records(root, previous, (i["selector"] for i in run_items))
        run_items = [i for i in run_items if i["selector"] in verified]
    print(
        f"verification records: running {len(run_items)} of {len(rows)} "
        f"({len(current) if not force_all(args) or carry else 0} carried forward"
        + (f", filtered by --only {only}" if only else "")
        + (", carry candidates only" if carry else "")
        + ")",
        flush=True,
    )
    if not run_items:
        return 0
    # Each target is recorded as soon as it finishes, so an interrupted or partly failing
    # run keeps every pass it earned.
    if any(not item["evidence_test"].endswith(".rs") for item in run_items):
        raise ValueError("verification standing requires a Rust test")
    failed = earn_rust(root, run_items, check_reproducible=bool(getattr(args, "check_reproducible", False)),
                       previous=previous)
    recorded, status = len(run_items) - failed, int(bool(failed))
    print(f"verification records: recorded {recorded} pass(es); {len(run_items) - recorded} not recorded")
    # Withdrawn passes leave their evidence behind; nothing reaches it any more.
    cmd_prune(root, args)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prune", help="delete stored evidence no record reaches (a run does this as it finishes)")
    sub.add_parser("refine", help="narrow earned records' inputs by the current precision rules; runs nothing")
    status = sub.add_parser("status")
    status.add_argument(
        "--check", action="store_true", help="exit 1 when any assertion is owed or stored evidence is unreachable; executes nothing"
    )
    run = sub.add_parser("run")
    run.add_argument("--all", action="store_true", help="rerun and re-record every assertion (manual)")
    run.add_argument("--check-reproducible", action="store_true",
                     help="also rebuild the Nix evidence derivation and require identical output, once per "
                          "recipe and lock")
    run.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="PATTERN",
        help="limit to rows whose selector, test path or id contains PATTERN or matches it as a glob (repeatable)",
    )
    run.add_argument("--carry", action="store_true",
                     help="rerun only flagged rows whose record has an output digest a rerun may reproduce")
    justify = sub.add_parser("justify", help="carry flagged passes forward by a written judgment")
    justify.add_argument("--only", action="append", required=True, metavar="PATTERN",
                         help="flagged rows to justify, matched as by run --only (repeatable)")
    justify.add_argument("--reason", required=True, help="why the change leaves the passes standing")
    justify.add_argument("--author", default="charles")
    args = parser.parse_args()
    try:
        return {"status": cmd_status, "run": cmd_run, "prune": cmd_prune,
            "refine": cmd_refine, "justify": cmd_justify}[args.command](REPO_ROOT, args)
    except UnresolvedInput as problem:
        # An input the fingerprint cannot account for owes its record; it is never silently current.
        print(f"FAIL: a verification assertion has an undeclared input: {problem}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
