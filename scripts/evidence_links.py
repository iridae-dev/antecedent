#!/usr/bin/env python3
"""Project structural and measurement smoke traces and retain historical pass links.

    python3 scripts/evidence_links.py run [--only NAME ...] [--jobs N] [--batch N] [--again]
    python3 scripts/evidence_links.py link              # write assurance/evidence_links.json
    python3 scripts/evidence_links.py link --check      # fail when the traces give another file

`run` builds the facade's test binaries with the test-only `evidence-trace` feature and
runs them with `ANTECEDENT_EVIDENCE_TRACE` set and a two-replicate measurement budget, so
each test pays for one pass through its support decisions, not for its measurement. Each
binary writes `target/evidence-trace/<binary>.tsv`, and its test list
`target/evidence-trace/<binary>.tests`; a line naming no listed test is an error, since its
decisions could be attributed to none:

    unit    <binary> <test> <kind> <record id> <status>    a support decision
    record  <binary> <test> <record id> [<kind> <unit>]... a historical or unbound tally
    record-owner <binary> <test> <record id> <kind> <unit> an exact publisher for all scored attempts
    declare <binary> <test> <kind> <record id>             evidence_unit!(kind, id)
    interval <binary> <test> <kind> <record id> <method>  the interval a result of the unit
                                                           reported (`none` for no interval)
    route   <binary> <test> <route> <kind> <record id> [<kind> <record id>]...
                                                           a result bound to its compiled route,
                                                           the unit it carries (`- -` for none) and
                                                           the units decided since the last route
    route-outside-graphless-scope <binary> <test> <route>  the checked graphless scope did not
                                                           admit a supported publication

`link` projects structural and measurement diagnostics into `assurance/evidence_links.json`.
The verification ledger uses exact Nix publication receipts for current standing.
Smoke links to verification assertions remain readable. A coverage record links to its exact returned publisher when the protected
measurement and traced tally identify the same owner. `CoverageTally::measures` preserves
manual declarations for historical lower-crate records.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import _paths  # noqa: F401
import derived_outputs
from _repo import parse_toml, test_target
from evidence_trace_receipts import TraceInputs, digest, observations

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / derived_outputs.EVIDENCE_LINKS
TRACES = ROOT / "target" / "evidence-trace"
FACADE = "antecedent"
MANIFEST = ROOT / "crates" / FACADE / "Cargo.toml"
TRACE_FEATURE = "evidence-trace"
# A target that exceeds its time budget cannot provide a successful receipt.
TIMEOUT_SECONDS = 1800
# Optimized, with the test profile's assertions: a test reaches its support decisions in a
# fraction of the debug time. Only the facade is unoptimized, so a change to its publication
# code does not spend the trace run optimizing orchestration. Defined on the command line,
# not in Cargo.toml, whose profile
# tables are an input of every evidence manifest; its artifacts sit in target/evidence-links/.
PROFILE = [
    "--config", 'profile.evidence-links.inherits="dev"',
    "--config", "profile.evidence-links.opt-level=2",
    "--config", "profile.evidence-links.package.antecedent.opt-level=0",
    "--config", "profile.evidence-links.debug=false",
    "--config", "profile.evidence-links.debug-assertions=true",
    "--config", "profile.evidence-links.overflow-checks=true",
    "--config", "profile.evidence-links.incremental=false",
    "--profile", "evidence-links",
]
# A link needs one replicate that reaches the unit; smoke tallies never gate.
RUN_ENV = {"ANTECEDENT_MEASUREMENT_NSIM": "2", "ANTECEDENT_MEASUREMENT_SMOKE": "1"}
NO_UNIT = "-\t-"
KINDS = ("matrix", "construction", "graphless", "capability", "direct")


def facade_targets() -> dict[str, str]:
    """Integration test target name -> its source path, relative to the repository."""
    return crate_targets(FACADE)


def crate_dir(crate: str, root: Path | None = None) -> Path:
    """The Python extension is a workspace package outside crates/."""
    return (root or ROOT) / ("python" if crate == "antecedent-py" else f"crates/{crate}")


@functools.cache
def crate_targets(crate: str) -> dict[str, str]:
    """`crate`'s integration test targets and its `lib`, by name -> source path. A target of a
    crate below the facade is named `<crate>/<target>`."""
    base = crate_dir(crate)
    rel = base.relative_to(ROOT).as_posix()
    cargo = parse_toml((base / "Cargo.toml").read_text(encoding="utf-8"))
    prefix = "" if crate == FACADE else f"{crate}/"
    out = {f"{prefix}{t['name']}": f"{rel}/" + t.get("path", f"tests/{t['name']}.rs")
           for t in cargo.get("test", [])}
    if (base / "src/lib.rs").is_file():
        out[f"{prefix}lib"] = f"{rel}/src"
    return out


@functools.cache
def facade_paths() -> dict[str, str]:
    return {path: name for name, path in facade_targets().items()}


def crate_of(target: str) -> str:
    return target.split("/", 1)[0] if "/" in target else FACADE


def target_features(target: str) -> tuple[str, ...]:
    from _repo import scientific_target_feature_args

    crate = crate_of(target)
    name = binary_of(target)
    args = ["--lib"] if target.rpartition("/")[2] == "lib" else ["--test", name]
    found = scientific_target_feature_args(crate_dir(crate) / "Cargo.toml", args)
    features = set(found[1].split(",")) if found else set()
    if crate != FACADE:
        features |= workspace_features(crate)
    # Below the facade a test reaches no support decision; its records declare their units.
    return tuple(sorted(features | ({TRACE_FEATURE, "development"} if crate == FACADE else set())))


@functools.cache
def workspace_features(crate: str) -> frozenset[str]:
    """The features the workspace test build (`WORKSPACE_TEST_FEATURES`) unifies onto `crate`:
    a lower crate's measurement tests are gated on them."""
    from _repo import WORKSPACE_TEST_FEATURES

    pending, seen = list(WORKSPACE_TEST_FEATURES), set()
    while pending:
        owner, feature = pending.pop().split("/", 1)
        if (owner, feature) in seen:
            continue
        seen.add((owner, feature))
        cargo = parse_toml((ROOT / "crates" / owner / "Cargo.toml").read_text(encoding="utf-8"))
        for entry in cargo.get("features", {}).get(feature, []):
            # A weak edge (dep?/feature) does not activate the optional dependency.
            # Workspace test features do not select optional backends.
            if "?/" in entry or entry.startswith("dep:"):
                continue
            pending.append(entry if "/" in entry else f"{owner}/{entry}")
    return frozenset(feature for owner, feature in seen if owner == crate)


@functools.cache
def below_facade_targets() -> dict[str, str]:
    """Source path -> target, for the crates below the facade that hold a coverage record's test:
    their records name the units they measure, which no trace observes."""
    crates = {path.split("/")[1] for r in registry("coverage_records")
              if (path := str(r.get("test", ""))).startswith("crates/") and path.split("/")[1] != FACADE}
    out: dict[str, str] = {}
    for crate in sorted(crates):
        if (ROOT / "crates" / crate / "Cargo.toml").is_file():
            out.update({path: name for name, path in crate_targets(crate).items()})
    return out


def target_of(path: str, below: dict[str, str]) -> str | None:
    """The target whose source holds the test file `path`: a `[[test]]` path, else its crate's lib."""
    facade = facade_paths()
    if path in facade:
        return facade[path]
    if path in below:
        return below[path]
    parts = path.split("/")
    if len(parts) > 3 and parts[2] == "src":
        return {**below, **facade}.get("/".join(parts[:3]))
    if len(parts) > 3 and parts[2] == "tests":
        crate = parts[1]
        name, _ = test_target(crate, parts[3].removesuffix(".rs"), ROOT)
        target = name if crate == FACADE else f"{crate}/{name}"
        if target in crate_targets(crate):
            return target
    return None


def wanted_targets() -> list[str]:
    """The facade targets holding a recorded verification pass or a coverage record's test."""
    return sorted(selectors_by_target())


def batches(targets: list[str], size: int) -> list[tuple[tuple[str, tuple[str, ...]], list[str]]]:
    """Targets grouped by crate and feature set, then cut into batches of at most `size`."""
    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for target in targets:
        groups.setdefault((crate_of(target), target_features(target)), []).append(target)
    return [(group, members[i:i + size])
            for group, members in sorted(groups.items())
            for i in range(0, len(members), size)]


def build(group: tuple[str, tuple[str, ...]], members: list[str], jobs: int | None = None) -> dict[str, str]:
    """Build one batch; target -> test executable. A target that fails to build is absent.
    `jobs` bounds the parallel compiler processes; it does not change what is built."""
    return build_test_binaries(group, members, jobs, PROFILE, {
        **clean_env(), "RUSTFLAGS": "--cfg antecedent_trace_attribution",
        "ANTECEDENT_ATTRIBUTION_SNAPSHOT_ROOT": str(TRACES / "snapshots"),
    })


def build_test_binaries(group, members, jobs, profile, env) -> dict[str, str]:
    """Compile the selected Cargo test targets with the caller's instrumentation."""
    crate, features = group
    executables: dict[str, str] = {}
    if members:
        names = {t.rpartition("/")[2]: t for t in members}
        selection = [arg for n in names for arg in (["--lib"] if n == "lib" else ["--test", n])]
        command = ["cargo", "test", "--locked", "--no-run", "--no-fail-fast", "--message-format=json-render-diagnostics",
                   *profile, *(["-j", str(jobs)] if jobs else []),
                   "-p", crate, *(["--features", ",".join(features)] if features else []), *selection]
        print(f"evidence links: building {len(members)} {crate} target(s) with {','.join(features)}", flush=True)
        done = subprocess.run(command, cwd=ROOT, env=env,
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            errors = [line for line in done.stderr.splitlines() if line.startswith("error")]
            print("\n".join(errors[:40]) or done.stderr[-4000:], file=sys.stderr)
        for line in done.stdout.splitlines():
            if not line.startswith("{"):
                continue
            message = json.loads(line)
            if message.get("reason") != "compiler-artifact" or not message.get("executable"):
                continue
            target = message["target"]
            name = "lib" if any(kind in target.get("kind", []) for kind in ("lib", "cdylib")) else target["name"]
            if name in names:
                executables[names[name]] = message["executable"]
    return executables


def binary_of(target: str) -> str:
    """The binary name a trace line carries for `target` (a facade target, `<crate>/<target>`, or
    the file stem `<crate>.<target>` of its trace)."""
    crate, _, name = target.replace(".", "/").rpartition("/")
    if name == "lib":
        return (crate or FACADE).replace("-", "_")
    return name


def trace_stem(target: str) -> str:
    return target.replace("/", ".")


@functools.cache
def selectors_by_target() -> dict[str, set[str]]:
    """Tests whose ignored flag must be overridden, scoped to their Cargo target."""
    out: dict[str, set[str]] = defaultdict(set)
    from evidence_audit import all_verification_rows
    from evidence_fingerprint import locate

    selectors = {row["test"] for row in registry("verification_records")}
    selectors.update(locate(ROOT, row)["selector"] for row in all_verification_rows(ROOT))
    for selector in selectors:
        crate, binary, path = selector_parts(selector)
        if crate == FACADE:
            out[binary].add(path.rsplit("::", 1)[-1])
    measured = measurement_receipt_links()
    for row in registry("coverage_records"):
        if row["id"] in measured:
            continue
        target, path = coverage_test(row["test"])
        if target is not None:
            out[target].add(path.rsplit("::", 1)[-1])
    return out


def clean_env() -> dict[str, str]:
    """Run the fixed trace profile independently of a caller's evidence/measurement mode."""
    from compile_time_environment import noncanonical_compile_environment
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTECEDENT_") and k not in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")}
    overrides = noncanonical_compile_environment(ROOT, env)
    overrides += [name for name in ("RUSTFLAGS", "RUSTC", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET", "RUSTC_BOOTSTRAP") if env.get(name)]
    if overrides:
        raise ValueError("trace build has noncanonical compiler settings: " + ", ".join(overrides))
    return {**env, **RUN_ENV}


SNAPSHOT_PATHS = (
    derived_outputs.SUPPORT_SNAPSHOT,
    derived_outputs.UNIT_STATUS_SNAPSHOT,
    derived_outputs.COVERAGE_SNAPSHOT,
)


def attribution_snapshots(directory: Path) -> dict[Path, str]:
    """Materialize precisely the structural tables the smoke binaries compile against."""
    from generate_support_matrix_docs import (
        coverage_snapshot,
        write_attribution_snapshots,
    )

    write_attribution_snapshots(directory)
    target = directory / "coverage_records.json"
    encoded = render(coverage_snapshot(attesting_ids=[], records=[]))
    if not target.is_file() or target.read_text(encoding="utf-8") != encoded:
        target.write_text(encoded, encoding="utf-8")
    return {ROOT / rel: hashlib.sha256((directory / Path(rel).name).read_bytes()).hexdigest()
            for rel in SNAPSHOT_PATHS}


@functools.cache
def verification_snapshots() -> dict[Path, str]:
    # Release verification also runs on a clean checkout with no compiled test binaries.
    with tempfile.TemporaryDirectory() as tmp:
        return attribution_snapshots(Path(tmp))


def ignored_selection(path: Path, names: set[str]) -> list[str]:
    """The selected tests a run actually overrides: those the target source marks `#[ignore]`.

    A selected test that is not ignored runs the same with or without a selection, so a
    regenerated verification row naming it must not stale the trace. A name the source does not
    define directly (a test in a module file) stays selected."""
    text = path.read_text(encoding="utf-8")
    # One pass over the source: each name's first definition, with the attributes and comments
    # directly above it.
    found: dict[str, str] = {}
    if names:
        pattern = re.compile(r"((?:#\[[^\]]*\]|//[^\n]*|\s)*)(?:pub\s+)?(?:async\s+)?fn\s+("
                             + "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)) + r")\b")
        for match in pattern.finditer(text):
            found.setdefault(match.group(2), match.group(1))
    kept = [name for name in sorted(names) if name not in found or "ignore" in found[name]]
    return kept


def source_key(target: str, inputs: TraceInputs) -> str:
    crate = crate_of(target)
    path = ROOT / crate_targets(crate)[target]
    if path.is_dir():
        path = path / "lib.rs"
    key = inputs.target_key(crate, path, target_features(target),
                            ignored_selection(path, selectors_by_target().get(target, ())),
                            PROFILE, RUN_ENV)
    from evidence_fingerprint import closure
    packages = set(closure(inputs.graph, crate))
    snapshots = {p.name: h for p, h in inputs.replacements.items()
                 if p.relative_to(ROOT).parts[1] in packages}
    return digest([key, snapshots])


def run_one(target: str, executable: str, timeout: int = TIMEOUT_SECONDS) -> dict:
    trace = TRACES / f"{trace_stem(target)}.tsv"
    trace.unlink(missing_ok=True)
    listed = subprocess.run([executable, "--list", "--format", "terse", "--include-ignored"],
                            capture_output=True, text=True, check=False)
    listed_names = [line.rsplit(": ", 1)[0] for line in listed.stdout.splitlines() if line.endswith(": test")]
    (TRACES / f"{trace_stem(target)}.tests").write_text("".join(name + "\n" for name in listed_names), encoding="utf-8")
    if listed.returncode or not listed_names:
        # A binary whose tests a feature gate compiled out would otherwise pass and link nothing.
        return {"status": "no_tests", "seconds": 0.0, "failed_tests": []}
    ignored = subprocess.run([executable, "--list", "--format", "terse", "--ignored"],
                             capture_output=True, text=True, check=False)
    if ignored.returncode:
        return {"status": "discovery_failed"}
    # An ignored test no record names (a regeneration helper, a manual measurement) links
    # nothing and may need setup a trace run does not give it.
    skips = [arg for line in ignored.stdout.splitlines() if line.endswith(": test")
             for name in [line.rsplit(": ", 1)[0]] if name.rsplit("::", 1)[-1] not in selectors_by_target().get(target, ())
             for arg in ("--skip", name)]
    listed_names = [name for name in listed_names if name not in skips]
    env = {**clean_env(), "ANTECEDENT_EVIDENCE_TRACE": str(trace)}
    started = time.monotonic()
    try:
        done = subprocess.run([executable, "--include-ignored", "--exact", *skips],
                              cwd=ROOT / "crates" / crate_of(target), env=env,
                              capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        # A killed test may have emitted a tally before it reached its assertions.
        return {"status": "timeout", "seconds": round(time.monotonic() - started, 1)}
    except OSError:
        return {"status": "build_failed"}
    # libtest reports a passing `#[should_panic]` test as `test <name> - should panic ... ok`.
    passed = set(re.findall(r"^test (\S+)(?: - should panic)? \.\.\. ok$", done.stdout, re.MULTILINE))
    if done.returncode or not passed or passed != set(listed_names):
        trace.with_suffix(".failures.txt").write_text(done.stdout[-8000:] + done.stderr[-8000:], encoding="utf-8")
        return {"status": "failed", "failed_tests": sorted(set(listed_names) - passed)}
    return {"status": "ok", **observations(trace, binary_of(target), passed)}


def atomic_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(render(value))
    os.replace(tmp.name, path)


@contextmanager
def trace_lock():
    TRACES.mkdir(parents=True, exist_ok=True)
    with (TRACES / ".capture.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def receipt_path(target: str) -> Path:
    return TRACES / f"{trace_stem(target)}.receipt.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def cmd_run(args: argparse.Namespace) -> int:
    with trace_lock():
        return capture(args)


@functools.cache
def compiler_pin() -> dict:
    return parse_toml((ROOT / "tools/evidence-analyzer/pin.toml").read_text(encoding="utf-8"))


def pinned_tools(tools: dict) -> bool:
    pin = compiler_pin()
    return (tools.get("release") == pin["release"] and tools.get("commit-hash") == pin["commit"]
            and isinstance(tools.get("host"), str) and bool(tools["host"])
            and str(tools.get("cargo", "")).startswith("cargo " + pin["release"] + " "))


def capture_tools() -> dict:
    env = clean_env()
    version = subprocess.check_output(["rustc", "-vV"], cwd=ROOT, env=env, text=True)
    fields = dict(line.split(": ", 1) for line in version.splitlines() if ": " in line)
    tools = {key: fields.get(key) for key in ("release", "commit-hash", "host")}
    tools["cargo"] = subprocess.check_output(["cargo", "-V"], cwd=ROOT, env=env, text=True).strip()
    if not pinned_tools(tools):
        raise ValueError("trace capture requires the repository's pinned Rust toolchain")
    return tools


def capture(args: argparse.Namespace) -> int:
    targets = sorted(set(args.only or wanted_targets()))
    known = set(wanted_targets())
    if unknown := set(targets) - known:
        raise ValueError(f"unknown evidence targets: {sorted(unknown)}")
    tools = capture_tools()
    snapshot_dir = TRACES / "snapshots"
    inputs = TraceInputs(ROOT, attribution_snapshots(snapshot_dir))
    for path in inputs.replacements:
        snapshot = snapshot_dir / path.name
        inputs.file_states[snapshot] = inputs.file_state(snapshot)
    keys = {t: source_key(t, inputs) for t in targets}
    if not args.again:
        committed = load_json(OUT).get("receipts", {})
        targets = [t for t in targets if not current_receipt(
            load_json(receipt_path(t)) or committed.get(t, {}), keys[t])]
    failures = 0
    for group, members in batches(targets, args.batch):
        executables = build(group, members, args.build_jobs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_one, t, binary, args.timeout): t for t, binary in executables.items()}
            results = {t: {"status": "build_failed"} for t in set(members) - set(executables)}
            for future in concurrent.futures.as_completed(futures):
                target = futures[future]
                results[target] = future.result()
                Path(executables[target]).unlink(missing_ok=True)
            inputs.check_unchanged()
            for target, result in results.items():
                receipt = {"inputs": keys[target], "toolchain": tools, **result}
                receipt["digest"] = digest(receipt)
                atomic_json(receipt_path(target), receipt)
                failures += result["status"] != "ok"
                print(f"  {target}: {result['status']}", flush=True)
    return int(bool(failures))


def current_receipt(receipt: dict, source: str) -> bool:
    return (receipt.get("status") == "ok" and receipt.get("inputs") == source
            and isinstance(receipt.get("toolchain"), dict) and pinned_tools(receipt["toolchain"])
            and isinstance(receipt.get("tests"), dict) and bool(receipt["tests"])
            and isinstance(receipt.get("routes"), dict) and isinstance(receipt.get("intervals"), dict)
            and isinstance(receipt.get("unowned_routes"), list)
            and receipt.get("digest") == digest({k: v for k, v in receipt.items() if k != "digest"}))


def carried_trace(receipt: dict, source: str, review: dict) -> bool:
    """Check a written review of one unchanged structural observation receipt."""
    return (
        review["receipt_digest"] == receipt.get("digest")
        and review["to_source"] == source
        and current_receipt(receipt, review["from_source"])
    )


def trace_reviews(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = parse_toml(path.read_text(encoding="utf-8"))["carry"]
    reviews = {}
    for number, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or set(row)
            != {
                "target",
                "receipt_digest",
                "from_source",
                "to_source",
                "reason",
                "author",
            }
            or any(
                not isinstance(value, str) or not value.strip()
                for value in row.values()
            )
            or any(
                re.fullmatch(r"[0-9a-f]{64}", row[key]) is None
                for key in ("receipt_digest", "from_source", "to_source")
            )
            or row["from_source"] == row["to_source"]
            or row["target"] in reviews
        ):
            raise ValueError(
                f"{path}: invalid or duplicate trace carry at row {number}"
            )
        reviews[row["target"]] = row
    return reviews


def test_matches(selector_path: str, test: str) -> bool:
    """Whether the libtest name `test` is the selector path's test: the same function, inside
    the selector's module path (a test may sit in further inline modules)."""
    module, _, function = selector_path.rpartition("::")
    head, _, leaf = test.rpartition("::")
    return leaf == function and (not module or head == module or head.startswith(module + "::"))


def cited_units() -> dict[str, set[str]]:
    """Check `path::name` -> the construction units whose exact check it is.

    A construction's exact check is declared beside its scope on the construction
    (`support::Construction::checks`). No other unit cites a check: a unit is backed by a test handed its
    result or declaring it with `evidence_unit!`."""
    import unit_index as ui
    import unit_sources as us

    cited: dict[str, set[str]] = {}
    for (kind, ident), check in ui.construction_units(us.claim_sources()).items():
        if check is not None:
            cited.setdefault(check, set()).add(f"{kind}\t{ident}")
    return cited


def claimable_units() -> set[str]:
    """`<kind>\t<id>` of every unit a record may name: a claim source that is not an alias."""
    import unit_index as ui
    import unit_sources as us

    sources = {key: row for key, row in us.claim_sources().items() if not us.is_alias(key, row)}
    return {f"{kind}\t{ident}" for kind, ident in sources.keys() | ui.construction_units(sources).keys()}


LEDGERS = {
    "coverage_records": "assurance/measurement/records.toml",
    "verification_records": "assurance/verification/records.toml",
}


@functools.cache
def registry(name: str) -> list[dict]:
    return parse_toml((ROOT / LEDGERS[name]).read_text(encoding="utf-8")).get("record", [])


@functools.cache
def measurement_receipt_links() -> dict[str, dict]:
    """Use the formal run's authenticated publisher instead of a second smoke execution.

    A formal diagnostic with no owner or declared assay stays unadmitted. Legacy
    records still use smoke observations when they lack a sufficient receipt.
    """
    from claim_passes import pass_ref
    from collect_coverage_records import measurement_owner, source_assays
    from evidence_earning import measurement_binding
    from evidence_manifests import run_checker
    from unit_index import earned_measurement_links

    records = {row["id"]: row for row in registry("coverage_records")}
    if not records:
        return {}
    definitions = source_assays(ROOT)
    links = earned_measurement_links(records, definitions)
    checker = run_checker(ROOT)
    for ident, record in records.items():
        ref = pass_ref("measurement", ident)
        if ident in definitions or record.get("dependency_manifest") != ref:
            continue
        try:
            if measurement_owner(record) is not None:
                continue
            manifest = checker.prior_receipt(measurement_binding(record), ref)
            if "release" in manifest["nix_build"] and "measurement_publication" not in manifest:
                links[ident] = {}
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return links


def selector_parts(selector: str) -> tuple[str, str, str]:
    # Python selectors have no Cargo crate or target.
    parts = selector.split("::", 2)
    return tuple(parts) if len(parts) == 3 and not parts[0].endswith(".py") else ("", "", selector)


@functools.cache
def coverage_test(spec: str) -> tuple[str | None, str]:
    from evidence_fingerprint import lib_module

    path, _, function = spec.partition("::")
    target = target_of(path, below_facade_targets())
    parts = path.split("/")
    prefix = ""
    if target is not None and len(parts) > 3:
        if parts[2] == "src":
            prefix = lib_module(path)
        elif path not in facade_paths() and path not in below_facade_targets():
            _, prefix = test_target(parts[1], parts[3].removesuffix(".rs"), ROOT)
    return target, prefix + function


class TestIndex:
    """Index by Cargo target and libtest leaf once for the entire registry join."""

    def __init__(self, receipts: dict):
        self.by_name: dict[tuple[str, str], list[tuple[str, dict]]] = defaultdict(list)
        for target, receipt in receipts.items():
            for name, facts in receipt["tests"].items():
                self.by_name[target, name.rsplit("::", 1)[-1]].append((name, facts))

    def match(self, target: str | None, path: str) -> list[dict]:
        return [facts for name, facts in self.by_name.get((target, path.rsplit("::", 1)[-1]), [])
                if test_matches(path, name)]


def linked(facts: dict) -> dict[str, set[str]]:
    executed = set(facts.get("executed", ()))
    refused = set(facts.get("refused", ())) - executed
    chosen = set(facts.get("declared", ()))
    if missing := chosen - (executed | refused):
        raise ValueError(f"asserts about units it never executed: {sorted(missing)}")
    return {
        "executed": executed & chosen if chosen else executed,
        "refused": refused & chosen if chosen else refused,
        "declared": chosen & executed,
        "returned": set(facts.get("returned", ())) & (chosen or (executed | refused)),
    }


def verification_link(facts: dict, cited: set[str]) -> dict[str, set[str]]:
    """Restrict one assertion to its declared and source-cited publication scope."""
    entry = linked(facts)
    if cited:
        return {field: units & cited for field, units in entry.items()}
    if not facts.get("declared") and len(entry["returned"]) > 1:
        # Several returns say which code ran but do not identify what the assertion tests.
        return {"refused": entry["refused"]}
    return entry


def record_link(facts: dict, rid: str, claimable: set[str], *, facade: bool = True,
                measured_owner: str | None = None, current: bool = True) -> tuple[dict, bool]:
    """Credit only the returned unit bound by the emitted tally for this record.

    A stored record that is not current establishes nothing: it attaches nothing and stays owed.
    """
    emissions = facts.get("records", {})
    owner = facts.get("record_owners", {}).get(rid)
    if rid not in emissions and owner is None:
        return {}, False
    executed, refused = set(facts.get("executed", ())), set(facts.get("refused", ()))
    if owner is None:
        declared = set(emissions[rid])
        if not facade and declared and not (executed or refused):
            if unknown := declared - claimable:
                raise ValueError(f"tally names unknown evidence units: {sorted(unknown)}")
            return {"declared": declared}, False
        # A legacy or unbound tally can describe observations without establishing ownership.
        return {"refused": refused - executed}, bool(refused) and not executed
    if rid in emissions:
        raise ValueError(f"{rid}: mixed owned and unowned tally emissions")
    if owner not in executed:
        if owner not in refused:
            raise ValueError(f"tally names a unit without executing it: {owner}")
        return {"refused": {owner}}, not executed
    if owner not in facts.get("returned", ()):
        raise ValueError(f"tally names a unit whose output never returned: {owner}")
    if owner not in claimable:
        raise ValueError(f"tally names an unknown evidence unit: {owner}")
    # A structural smoke trace cannot attach scores from a full assay that did not bind an owner.
    if measured_owner is None:
        return {}, False
    if not current:
        return {}, False
    if measured_owner != owner:
        raise ValueError(f"{rid}: measured owner {measured_owner} differs from returned owner {owner}")
    return {"executed": {owner}, "returned": {owner}}, False


def stale_measurements() -> set[str]:
    """Ids of stored measurement records that are not current in this tree."""
    import measurement_status as ms

    records = ms.load_records()
    statuses = ms.classify(records, ms.load_attestations(), ms.tree_fingerprints(records))
    return {rid for rid, status in statuses.items() if status.status != ms.CURRENT}


def project(receipts: dict) -> tuple[dict, list[str]]:
    """Deterministically join verified target observations to the current ledger selectors."""
    import evidence_fingerprint as ef
    tests = TestIndex(receipts)
    problems = []
    verification_records = registry("verification_records")
    science = {row["test"] for row in verification_records if row.get("passed") is True}
    cited: dict[str, set[str]] = defaultdict(set)
    for check, units in cited_units().items():
        path, _, name = check.partition("::")
        try:
            selector = ef.locate(ROOT, {"evidence_test": path, "evidence_assertion": name})["selector"]
        except (OSError, ValueError, KeyError):
            continue
        if selector in science:
            cited[selector].update(units)

    passes, records = {}, {}
    for selector in sorted(science):
        crate, target, path = selector_parts(selector)
        matches = tests.match(target, path) if crate == FACADE else []
        entry = {}
        if len(matches) > 1:
            problems.append(f"{selector}: ambiguous libtest selector")
        elif matches:
            try:
                entry = verification_link(matches[0], cited.get(selector, set()))
            except ValueError as exc:
                problems.append(f"{selector}: {exc}")
        if crate and crate != FACADE and not any(entry.values()) and selector in cited:
            entry["cited"] = cited[selector]
        passes[selector] = entry

    claimable = claimable_units()
    unadmitted = []
    measured = measurement_receipt_links()
    stale = stale_measurements()
    from collect_coverage_records import measurement_owner
    for row in registry("coverage_records"):
        rid = row["id"]
        if row["test"].partition("::")[0].endswith(".py"):
            # Historical binding receipts cannot attest a Rust computation.
            records[rid] = {}
            continue
        if rid in measured:
            owner = measurement_owner(row)
            if owner is None:
                records[rid] = {}
                unadmitted.append(rid)
            elif owner in claimable:
                records[rid] = {"executed": {owner}, "returned": {owner}}
            else:
                problems.append(f"{rid}: receipt names an unknown evidence unit: {owner}")
                records[rid] = {}
            continue
        target, path = coverage_test(row["test"])
        matches = tests.match(target, path)
        entry = {}
        if len(matches) > 1:
            problems.append(f"{rid}: ambiguous libtest selector {path}")
        elif matches:
            try:
                entry, witnessed = record_link(matches[0], rid, claimable,
                                               facade=crate_of(target) == FACADE,
                                               measured_owner=measurement_owner(row),
                                               current=rid not in stale)
                if witnessed:
                    unadmitted.append(rid)
            except ValueError as exc:
                problems.append(f"{rid}: {exc}")
        records[rid] = entry

    routes: dict[str, set[str]] = defaultdict(set)
    intervals: dict[str, set[str]] = defaultdict(set)
    products: dict[str, set[str]] = defaultdict(set)
    for receipt in receipts.values():
        for field, merged in (("routes", routes), ("intervals", intervals), ("products", products)):
            # A receipt traced before returns were marked carries no `products`.
            for key, values in receipt.get(field, {}).items():
                merged[key].update(values)
    units = sorted({u for table in (passes, records) for entry in table.values()
                    for values in entry.values() for u in values})
    positions = {u: i for i, u in enumerate(units)}

    def pack(table: dict) -> dict:
        return {key: {field: sorted(positions[u] for u in values) for field, values in entry.items() if values}
                for key, entry in table.items()}
    return {
        "about": "Evidence links; generated by scripts/evidence_links.py; never edited",
        "schema": 2, "receipts": receipts, "units": units,
        "passes": pack(passes), "records": pack(records),
        "unadmitted_records": sorted(unadmitted),
        "routes": {k: sorted(v) for k, v in routes.items()},
        "unowned_routes": sorted({route for report in receipts.values() for route in report["unowned_routes"]}),
        "intervals": {k: sorted(v) for k, v in intervals.items()},
        "products": {k: sorted(v) for k, v in products.items()},
    }, problems


def render(data: dict) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n"


def unpack(packed: dict) -> dict:
    data = dict(packed)
    units = [tuple(u.split("\t", 1)) for u in data["units"]]
    for table in ("passes", "records"):
        data[table] = {key: {field: [units[i] for i in values] for field, values in entry.items()}
                       for key, entry in packed[table].items()}
    return data


def load(root: Path = ROOT) -> dict:
    return unpack(load_json(root / "assurance/evidence_links.json"))


def verified(receipts: dict) -> tuple[dict, list[str]]:
    current, problems = {}, []
    targets = set(wanted_targets())
    reviews = trace_reviews(ROOT / "assurance" / "trace_carries.toml")
    problems.extend(
        f"trace carry names an unknown target: {target}"
        for target in sorted(reviews.keys() - targets)
    )
    inputs = TraceInputs(ROOT, verification_snapshots()) if receipts else None
    for target in sorted(targets):
        receipt = receipts.get(target, {})
        if receipt:
            source = source_key(target, inputs)
            review = reviews.get(target)
            if current_receipt(receipt, source) or (
                review and carried_trace(receipt, source, review)
            ):
                current[target] = receipt
                continue
        problems.append(
            f"{target}: missing, failed or stale evidence trace; run evidence_links.py run --only {target}"
        )
    return current, problems


def verified_projection(links: dict) -> tuple[dict, list[str]]:
    receipts, debt = verified(links.get("receipts", {}))
    projection, problems = project(receipts)
    return unpack(projection), debt + problems


def current_link_ids(links: dict, projection: dict) -> tuple[set[str], set[str]]:
    """Only attach evidence whose committed links equal the current verified projection."""
    passes = {name for name, entry in projection["passes"].items()
              if entry and links["passes"].get(name) == entry}
    records = {name for name, entry in projection["records"].items()
               if entry.get("returned") and links["records"].get(name) == entry}
    return passes, records


def provenance_problems(links: dict) -> list[str]:
    projection, problems = verified_projection(links)
    if projection != links:
        problems.append("assurance/evidence_links.json differs from its verified trace receipts")
    return problems


def publish_subset(stored: dict, selected: dict) -> dict:
    """Replace attachments for observed targets while retaining everyone else's history.

    The full closure check independently projects all receipts and still reports outstanding
    targets. Retaining a historical attachment cannot make it current.
    """
    combined = {**stored.get("receipts", {}), **selected}
    projected, problems = project(selected)
    if problems:
        raise ValueError("\n".join(problems))
    rows = unpack(stored)
    fresh = unpack(projected)
    for name, entry in fresh["passes"].items():
        crate, target, _ = selector_parts(name)
        if crate == FACADE and target in selected:
            rows["passes"][name] = entry
    for record in registry("coverage_records"):
        target, _ = coverage_test(record["test"])
        if target in selected:
            rows["records"][record["id"]] = fresh["records"][record["id"]]
    # Global observations must be rebuilt from portable receipts; an earlier site's address
    # cannot identify which target supplied an interval or an unowned return.
    rows["receipts"] = combined
    rows.update(about=projected["about"], schema=2)
    if stored.get("schema", 1) == 1:
        # The legacy aggregate has no per-target provenance. Keep it available for
        # debt diagnostics until a complete verified publication replaces it.
        rows["historical_observations"] = {
            key: stored[key] for key in ("routes", "unowned_routes", "intervals") if stored.get(key)
        }
    rows.pop("runs", None)
    rows.pop("traced_at", None)
    for field in ("routes", "intervals", "products"):
        merged = defaultdict(set)
        for receipt in combined.values():
            for name, values in receipt.get(field, {}).items():
                merged[name].update(values)
        rows[field] = {name: sorted(values) for name, values in merged.items()}
    rows["unowned_routes"] = sorted({route for r in combined.values() for route in r["unowned_routes"]})
    held = set(rows.get("unadmitted_records", []))
    for record in registry("coverage_records"):
        if coverage_test(record["test"])[0] in selected:
            held.discard(record["id"])
    rows["unadmitted_records"] = sorted(held | set(fresh["unadmitted_records"]))
    units = sorted({u for table in ("passes", "records") for entry in rows[table].values()
                    for values in entry.values() for u in values})
    positions = {u: i for i, u in enumerate(units)}
    rows["units"] = ["\t".join(u) for u in units]
    for table in ("passes", "records"):
        rows[table] = {key: {field: sorted(positions[u] for u in values)
                             for field, values in entry.items() if values}
                       for key, entry in rows[table].items()}
    return rows


def cmd_link(args: argparse.Namespace) -> int:
    with trace_lock():
        stored = load_json(OUT)
        receipts = dict(stored.get("receipts", {}))
        if args.only:
            wanted = set(wanted_targets())
            if unknown := set(args.only) - wanted:
                raise ValueError(f"unknown evidence targets: {sorted(unknown)}")
            inputs = TraceInputs(ROOT, verification_snapshots())
            selected = {}
            for target in sorted(set(args.only)):
                receipt = load_json(receipt_path(target)) or receipts.get(target, {})
                if not current_receipt(receipt, source_key(target, inputs)):
                    raise ValueError(f"{target}: no successful current trace")
                selected[target] = receipt
            data = publish_subset(stored, selected)
            if args.check:
                return int(data != stored)
            atomic_json(OUT, data)
            print(f"evidence links: updated {len(selected)} target receipt(s)")
            return 0
        for target in wanted_targets():
            if local := load_json(receipt_path(target)):
                receipts[target] = local
        current, debt = verified(receipts)
        data, problems = project(current)
        if args.check and stored != data:
            problems.append("assurance/evidence_links.json differs from the current verified traces")
        for issue in debt + problems:
            print(f"evidence links: {issue}", file=sys.stderr)
        if debt or problems:
            return 1
        if not args.check:
            atomic_json(OUT, data)
        print(f"evidence links: verified {len(current)} target receipts")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--only", action="append", default=[], metavar="TARGET")
    run.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    run.add_argument("--build-jobs", type=int, default=None, metavar="N",
                     help="parallel compiler processes for each batch build (cargo -j)")
    run.add_argument("--batch", type=int, default=24, help="test executables built and held on disk at once")
    run.add_argument("--timeout", type=int, default=TIMEOUT_SECONDS, metavar="SECONDS",
                     help="wall-clock limit for a complete target run")
    run.add_argument("--again", action="store_true", help="rerun targets that already ran ok")
    run.set_defaults(func=cmd_run)
    link = sub.add_parser("link")
    link.add_argument("--check", action="store_true")
    link.add_argument("--only", action="append", metavar="TARGET",
                      help="refresh verified target attachments while retaining unrelated historical links")
    link.set_defaults(func=cmd_link)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
