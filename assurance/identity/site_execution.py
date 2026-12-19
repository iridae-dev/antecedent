"""Measure which production functions each Rust test actually enters.

Run from the repository root with an output JSONL path. This is diagnostic
execution evidence only. It never credits verification or creates units.

Instrumented builds go to `target/site-execution`. That directory is retained
between refreshes on purpose, so each refresh rebuilds only what changed. Delete
it only to reclaim disk space. Each row of a profile is one function the test
entered. Production functions are plain rows. Entered helpers outside the
production boundary (test support, test files, test-only items) carry
`support=True` so the reuse check can follow everything a test executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import _paths  # noqa: E402,F401
import evidence_links
import site_coverage
import site_inventory
from _repo import REPO_ROOT, load_toml, test_target
from evidence_capture import instrumented_run
from formal_index import Index


def attribution_key(root):
    files = ("assurance/identity/site_execution.py", "assurance/identity/site_coverage.py",
             "scripts/evidence_capture.py", "scripts/coverage_mapping.py", "assurance/formal_index.py", "scripts/rust_items.py")
    return hashlib.sha256(b"".join(hashlib.sha256((root / p).read_bytes()).digest()
                                   for p in files)).hexdigest()


def target(ref):
    path, leaf = ref.removeprefix("unit:").split("::")
    file = Path(path)
    if ".." in file.parts or file.suffix != ".rs":
        return None
    if len(file.parts) >= 3 and file.parts[:2] == ("python", "src"):
        return "antecedent-py", "", "", leaf
    if len(file.parts) < 4 or file.parts[0] != "crates" or file.parts[2] not in {"src", "tests"}:
        return None
    crate = file.parts[1]
    suite, prefix = test_target(crate, file.stem) if file.parts[2] == "tests" else ("", "")
    return crate, suite, prefix, leaf


def required_features(ref):
    """The Cargo features the suite module holding `ref`'s test needs to be compiled, or ().

    Read from the `#[cfg(...)]` on the suite's `#[path = ...] mod` line: every `feature = "..."`
    atom it names (an `all(...)` needs each; `any(...)` is read the same way, so a module is
    only treated as compiled when every named feature is on)."""
    found = target(ref)
    if not found or not found[1]:
        return ()
    crate, suite = found[0], found[1]
    suite_file = REPO_ROOT / "crates" / crate / "tests" / f"{suite}.rs"
    if not suite_file.is_file():
        return ()
    name = Path(ref.removeprefix("unit:").split("::")[0]).name
    lines = suite_file.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f'#[path = "{name}"]':
            for back in range(i - 1, max(-1, i - 3), -1):
                attr = lines[back].strip()
                if attr.startswith("#[cfg("):
                    return tuple(re.findall(r'feature\s*=\s*"([^"]+)"', attr))
            return ()
    return ()


def test_member(crate, suite):
    prefix = "" if crate == evidence_links.FACADE else f"{crate}/"
    return prefix + (suite or "lib")


# Concurrent selector runs per test binary; bounded so a profile run leaves the machine usable.
JOBS = max(1, int(os.environ.get("SITE_EXECUTION_JOBS", "6")))

RUSTFLAGS = "-Cinstrument-coverage"

PROFILE = [arg for name in ("estimate", "stats", "kernels", "io-core", "io")
           for arg in ("--config", f"profile.test.package.antecedent-{name}.opt-level=0")]


class Capture:
    """Bind the compiled dependency closure using the existing evidence trace rules."""

    def __init__(self, root):
        self.root = root
        self.inputs = evidence_links.TraceInputs(root)
        self.keys = {}

    def key(self, member):
        if member not in self.keys:
            crate = evidence_links.crate_of(member)
            source = self.root / evidence_links.crate_targets(crate)[member]
            if source.is_dir():
                source = source / "lib.rs"
            self.keys[member] = self.inputs.target_key(
                crate, source, evidence_links.target_features(member), [], PROFILE,
                {"RUSTFLAGS": RUSTFLAGS})
        return self.keys[member]


def select(names, prefix, leaf, source=None):
    hits = [n for n in names if n.startswith(prefix) and n.split("::")[-1] == leaf]
    if len(hits) > 1 and source:
        # Distinguish same-named tests across modules. The executed source
        # signature below must still match, including for path attributes.
        stem = Path(source).stem
        hits = [n for n in hits if stem in n.split("::")[:-1]]
    if len(hits) != 1:
        raise ValueError(f"{prefix}{leaf}: expected one test, found {hits}")
    return hits[0]


def entered(source, item, regions):
    node = source.by_locator[item]
    # Body regions can belong to a nested helper or closure. Require entry.
    return node.kind == "fn" and any(
        node.start <= source.offset(*point) < node.head_end for point in regions
    )


def observe(binary, cwd, ref, sites, index, env, tools, names):
    _, _, prefix, leaf = target(ref)
    name = select(names, prefix, leaf, ref[5:].split("::")[0])
    code, output, regions, problem = instrumented_run(
        binary, ["--exact", name, "--include-ignored", "--test-threads", "1", "--format", "pretty"],
        cwd=cwd, env=env, tools=tools)
    if code or problem or f"test {name} ... ok" not in output or "1 passed; 0 failed" not in output:
        raise ValueError(f"{ref}: {problem}: {output[-600:]}")
    def hit(path, item):
        return entered(index.parsed(path), item, regions.get(str((REPO_ROOT / path).resolve()), set()))
    items = site_coverage.unit_items(index, ref)
    if len(items) != 1:
        raise ValueError(f"{ref}: expected a unique source test")
    test_src, fn = items[0]
    if not hit(ref[5:].split("::")[0], fn.locator):
        raise ValueError(f"{ref}: named test source absent from profile")
    if sites is None:
        test_source = test_src.digest(fn.locator, "full")
        # Derive reachability from the run, including functions outside the review inventory.
        test_path = ref[5:].split("::")[0]
        for path, points in sorted(regions.items()):
            file = Path(path)
            if not file.is_relative_to(REPO_ROOT):
                continue
            rel = file.relative_to(REPO_ROOT)
            if rel.parts[0] == "target":
                continue
            src = index.parsed(str(rel))
            if src is None:
                continue
            in_production = site_coverage.production_file(rel)
            for locator, node in src.by_locator.items():
                if not entered(src, locator, points):
                    continue
                row = dict(file=str(rel), item=locator, selector=ref, test=name,
                           source=src.digest(locator, "full"), test_source=test_source, entered=True)
                if in_production and site_coverage._production(src, node):
                    yield row
                elif (str(rel), locator) != (test_path, fn.locator):
                    # Entered helper outside the production boundary: it can change behaviour.
                    yield dict(row, support=True)
        return
    for group, site in sites:
        yield dict(inventory=group, site=site["id"], selector=ref, test=name,
                   binding=site_coverage.evidence(site, index)[0],
                   entered=hit(site["file"], site["item"]))


def _source_tests(src, path):
    for node in src.by_locator.values():
        if node.kind == "fn" and any(re.fullmatch(r"#\s*\[\s*test\s*\]", src.skel[a:b])
                                     for a, b in node.attrs):
            yield f"unit:{path}::{node.name}", node.locator


def test_sources(root, crate, index):
    """Discover unique source tests. Exact libtest and source hits are still required."""
    base = evidence_links.crate_dir(crate, root)
    folders = ("src",) if crate == "antecedent-py" else ("src", "tests")
    for folder in folders:
        for path in sorted((base / folder).rglob("*.rs")):
            rel = str(path.relative_to(root))
            if not re.search(r"#\s*\[\s*test\s*\]", path.read_text(encoding="utf-8")):
                continue
            for ref, _ in _source_tests(index.parsed(rel), rel):
                yield ref


def _test_signatures(text, path):
    from rust_items import File

    src = File(text)
    found = {}
    for ref, locator in _source_tests(src, path):
        if ref in found:
            raise ValueError(f"{ref}: ambiguous test selector")
        ignored = any(re.match(r"#\s*\[\s*ignore\b", src.skel[a:b])
                      for a, b in src.by_locator[locator].attrs)
        found[ref] = (src.digest(locator, "full"), ignored)
    return found


def changed_tests(root, baseline):
    """Return changed, removed and changed-but-ignored selectors since a Git commit.

    Includes untracked Rust files. A rename changes the selector even when its body is unchanged.
    This identifies candidates only; exact execution still establishes coverage.
    """
    def eligible(path):
        parts = Path(path).parts
        return (path.endswith(".rs") and (
            len(parts) >= 4 and parts[0] == "crates" and parts[2] in {"src", "tests"}
            or len(parts) >= 3 and parts[:2] == ("python", "src")))

    if baseline.startswith("-") or not baseline:
        raise ValueError("expected a Git revision")
    diff = subprocess.check_output(
        ["git", "diff", "--name-status", "-z", "--find-renames", baseline, "--", "crates", "python/src"], cwd=root)
    fields = iter(diff.decode("utf-8").split("\0")[:-1])
    pairs = []
    for status in fields:
        old = next(fields)
        if status[0] in "RC":
            pairs.append((old, next(fields)))
        elif status[0] == "A":
            pairs.append((None, old))
        elif status[0] == "D":
            pairs.append((old, None))
        else:
            pairs.append((old, old))
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", "crates", "python/src"], cwd=root)
    pairs.extend((None, path) for path in untracked.decode("utf-8").split("\0") if path)
    before, after = {}, {}
    for old, new in pairs:
        if old and eligible(old):
            text = subprocess.check_output(["git", "show", f"{baseline}:{old}"], cwd=root).decode("utf-8")
            before.update(_test_signatures(text, old))
        if new and eligible(new) and (root / new).is_file():
            after.update(_test_signatures((root / new).read_text(encoding="utf-8"), new))
    changed = {ref for ref, signature in after.items() if before.get(ref) != signature}
    ignored = {ref for ref in changed if after[ref][1]}
    return changed - ignored, before.keys() - after.keys(), ignored


def changed_kernel_campaign_tests(root, baseline):
    """Selectors newly registered or named by changed mutations since baseline."""
    import tomllib

    if not baseline or baseline.startswith("-"):
        raise ValueError("expected a Git revision")
    path = "assurance/adversarial/adversarial_campaign.toml"
    before = tomllib.loads(subprocess.check_output(
        ["git", "show", f"{baseline}:{path}"], cwd=root).decode("utf-8"))
    current = load_toml(root / path)
    old_cases = {case["id"]: case for case in before.get("cases", [])}
    old_mutations = {mutation["id"]: mutation for mutation in before.get("mutations", [])}
    cases = {case["id"]: case for case in current.get("cases", [])}
    selected = {cid for cid, case in cases.items()
                if case.get("runner") == "kernel" and old_cases.get(cid) != case}
    for mutation in current.get("mutations", []):
        if old_mutations.get(mutation["id"]) != mutation:
            selected.update(cid for cid in mutation.get("caught_by", [])
                            if cid in cases and cases[cid].get("runner") == "kernel")
    names = {cases[cid]["test"] for cid in selected}
    import adversarial

    refs = set()
    for name in sorted(names):
        paths = adversarial._case_files(root, "kernel", name)
        if len(paths) != 1:
            raise ValueError(f"kernel test {name}: expected one source, found {paths}")
        path = str(paths[0].relative_to(root))
        ref = f"unit:{path}::{name}"
        signatures = _test_signatures(paths[0].read_text(encoding="utf-8"), path)
        if ref not in signatures or signatures[ref][1]:
            raise ValueError(f"{ref}: missing or ignored kernel test")
        refs.add(ref)
    return refs


def check_targets(tasks):
    """Report every unresolved target before starting any instrumented build."""
    missing = []
    for member, refs in tasks.items():
        targets = evidence_links.crate_targets(evidence_links.crate_of(member))
        if member not in targets:
            missing.append(f"{member} ({', '.join(sorted(refs))})")
    if missing:
        raise ValueError("unresolved Cargo test targets: " + "; ".join(sorted(missing)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crate", action="append")
    parser.add_argument("--selector", action="append")
    parser.add_argument("--resume", action="store_true",
                        help="keep rows already in OUTPUT whose target and attribution keys still "
                             "match, and profile only the selectors they do not cover")
    parser.add_argument("--discover", action="store_true",
                        help="report production functions reached by exact test selectors without registry links")
    args = parser.parse_args()
    index = Index(REPO_ROOT)
    tasks = defaultdict(lambda: defaultdict(list))
    if args.discover:
        if not args.selector and not args.crate:
            parser.error("--discover needs --crate or --selector")
        selectors = args.selector or (ref for crate in args.crate for ref in test_sources(REPO_ROOT, crate, index))
        for ref in selectors:
            if not ref.startswith("unit:") or not target(ref) or len(site_coverage.unit_items(index, ref)) != 1:
                parser.error(f"not a unique Rust test: {ref}")
            crate, suite, _, _ = target(ref)
            tasks[test_member(crate, suite)][ref] = None
    for group, inv in (() if args.discover else site_inventory.INVENTORIES.items()):
        for site in site_inventory.load(REPO_ROOT, inv)["sites"]:
            for ref in site["checks"]:
                if not ref.startswith("unit:") or not target(ref):
                    continue
                crate, suite, _, _ = target(ref)
                if (args.crate and crate not in args.crate) or (args.selector and ref not in args.selector):
                    continue
                tasks[test_member(crate, suite)][ref].append((group, site))
    if not tasks:
        parser.error("no matching Rust test selectors")
    try:
        check_targets(tasks)
    except ValueError as error:
        parser.error(str(error))
    env = dict(os.environ, RUSTFLAGS=RUSTFLAGS, LLVM_PROFILE_FILE=os.devnull,
               CARGO_TARGET_DIR=str(REPO_ROOT / "target/site-execution"))
    # The interpreter scripts/test.sh gives pyo3: PYO3_PYTHON, else the project's venv. Without
    # it pyo3 takes the first python3 on PATH, which may be a static build the antecedent-py
    # test harness cannot link.
    venv_python = REPO_ROOT / "python" / ".venv" / "bin" / "python"
    if "PYO3_PYTHON" not in env and venv_python.is_file():
        env["PYO3_PYTHON"] = str(venv_python)
    tools_dir = Path(subprocess.check_output(["rustc", "--print", "target-libdir"], text=True).strip()).parent / "bin"
    tools = {name: str(tools_dir / name) for name in ("llvm-cov", "llvm-profdata")}
    failed = False
    capture = Capture(REPO_ROOT) if args.discover else None
    attribution = attribution_key(REPO_ROOT) if capture else None
    kept = []
    if args.resume and capture and args.output.is_file():
        # A row is kept only while its member's build inputs and the attribution code are the
        # ones this run would profile under, so a kept row is what a rerun would write.
        member_of = {ref: member for member, refs in tasks.items() for ref in refs}
        for line in args.output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            member = member_of.get(row.get("selector"))
            if (member is not None and row.get("attribution_key") == attribution
                    and row.get("target_key") == capture.key(member)):
                kept.append(row)
        covered = {row["selector"] for row in kept}
        for member in list(tasks):
            for ref in [ref for ref in tasks[member] if ref in covered]:
                del tasks[member][ref]
            if not tasks[member]:
                del tasks[member]
        print(f"site_execution: resumed {len(covered)} selector(s) from {args.output}",
              file=sys.stderr, flush=True)
    with args.output.open("w") as stream:
        for row in kept:
            print(json.dumps(row, sort_keys=True), file=stream)
        stream.flush()
        for group, members in evidence_links.batches(sorted(tasks), 12):
            cwd = evidence_links.crate_dir(group[0])
            # Cargo sets CARGO_MANIFEST_DIR when it runs a test; the binary runs directly here, so
            # set it the same way for tests that read it at run time.
            run_env = dict(env, CARGO_MANIFEST_DIR=str(Path(cwd).resolve()))
            if capture:
                for member in members:
                    capture.key(member)
            built_features = set(group[1])
            for member in members:
                for ref in list(tasks[member]):
                    needs = set(required_features(ref)) - built_features
                    if needs:
                        print(f"{ref}: not compiled without {', '.join(sorted(needs))}; not profiled",
                              file=sys.stderr, flush=True)
                        del tasks[member][ref]
            binaries = evidence_links.build_test_binaries(group, members, 4, PROFILE, env)
            for member in members:
                if member not in binaries:
                    print(f"{member}: missing test binary", file=sys.stderr)
                    failed = True
                    continue
                # Keep the instrumented executable and its coverage mapping together
                # even if Cargo publishes a new binary at the original path.
                built = Path(binaries[member])
                with tempfile.TemporaryDirectory(dir=built.parent) as tmp:
                    binary = str(Path(tmp) / built.name)
                    os.link(built, binary)
                    refs = tasks[member]
                    listed = subprocess.check_output([binary, "--list"], cwd=cwd, env=run_env, text=True)
                    names = [s[:-6] for s in listed.splitlines() if s.endswith(": test")]
                    # Each selector runs alone under its own profile file, so selectors of one
                    # binary can run concurrently; rows are written in selector order.
                    def run_one(item, binary=binary, cwd=cwd, names=names, run_env=run_env):
                        ref, sites = item
                        try:
                            return ref, list(observe(binary, cwd, ref, sites, index, run_env, tools, names)), None
                        except (ValueError, IndexError) as exc:
                            return ref, None, exc
                    with ThreadPoolExecutor(max_workers=JOBS) as pool:
                        outcomes = list(pool.map(run_one, refs.items()))
                    for ref, rows, exc in outcomes:
                        if exc is not None:
                            print(exc, file=sys.stderr, flush=True)
                            failed = True
                            continue
                        for row in rows:
                            if capture:
                                row["target_key"] = capture.key(member)
                                row["attribution_key"] = attribution
                            print(json.dumps(row, sort_keys=True), file=stream)
                        stream.flush()
        if capture:
            capture.inputs.check_unchanged()
            if attribution_key(REPO_ROOT) != attribution:
                raise ValueError("execution attribution code changed during capture")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
