"""Measure which production functions each Rust test actually enters.

Run from the repository root with an output JSONL path. This is diagnostic
execution evidence only. It never credits verification or creates units.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import re
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import _paths  # noqa: E402,F401
from _repo import REPO_ROOT, test_target
import evidence_links
from evidence_capture import instrumented_run
from formal_index import Index
import site_inventory
import site_coverage


def target(ref):
    path, leaf = ref.removeprefix("unit:").split("::")
    file = Path(path)
    if file.parts[0] != "crates":
        return None
    crate = file.parts[1]
    suite, prefix = test_target(crate, file.stem) if file.parts[2] == "tests" else ("", "")
    return crate, suite, prefix, leaf


def test_member(crate, suite):
    prefix = "" if crate == evidence_links.FACADE else f"{crate}/"
    return prefix + (suite or "lib")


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
                {"RUSTFLAGS": "-Cinstrument-coverage"})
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
        for path, points in sorted(regions.items()):
            file = Path(path)
            if not file.is_relative_to(REPO_ROOT / "crates"):
                continue
            rel = file.relative_to(REPO_ROOT)
            if len(rel.parts) < 4 or rel.parts[2] != "src" or rel.suffix != ".rs":
                continue
            src = index.parsed(str(rel))
            if src is None:
                continue
            for locator, node in src.by_locator.items():
                if entered(src, locator, points) and site_coverage._production(src, node):
                    yield dict(file=str(rel), item=locator, selector=ref, test=name,
                               source=src.digest(locator, "full"), test_source=test_source, entered=True)
        return
    for group, site in sites:
        yield dict(inventory=group, site=site["id"], selector=ref, test=name,
                   binding=site_coverage.evidence(site, index)[0],
                   entered=hit(site["file"], site["item"]))


def test_sources(root, crate, index):
    """Discover unique source tests. Exact libtest and source hits are still required."""
    base = root / "crates" / crate
    for folder in ("src", "tests"):
        for path in sorted((base / folder).rglob("*.rs")):
            rel = str(path.relative_to(root))
            if not re.search(r"#\s*\[\s*test\s*\]", path.read_text(encoding="utf-8")):
                continue
            src = index.parsed(rel)
            for node in src.by_locator.values():
                if node.kind == "fn" and any(re.fullmatch(r"#\s*\[\s*test\s*\]", src.skel[a:b])
                                             for a, b in node.attrs):
                    yield f"unit:{rel}::{node.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crate", action="append")
    parser.add_argument("--selector", action="append")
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
    env = dict(os.environ, RUSTFLAGS="-Cinstrument-coverage", LLVM_PROFILE_FILE=os.devnull,
               CARGO_TARGET_DIR=str(REPO_ROOT / "target/site-execution"))
    tools_dir = Path(subprocess.check_output(["rustc", "--print", "target-libdir"], text=True).strip()).parent / "bin"
    tools = {name: str(tools_dir / name) for name in ("llvm-cov", "llvm-profdata")}
    failed = False
    with args.output.open("w") as stream:
        capture = Capture(REPO_ROOT) if args.discover else None
        for group, members in evidence_links.batches(sorted(tasks), 12):
            cwd = REPO_ROOT / "crates" / group[0]
            if capture:
                for member in members:
                    capture.key(member)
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
                    listed = subprocess.check_output([binary, "--list"], cwd=cwd, env=env, text=True)
                    names = [s[:-6] for s in listed.splitlines() if s.endswith(": test")]
                    for ref, sites in refs.items():
                        try:
                            rows = list(observe(binary, cwd, ref, sites, index, env, tools, names))
                        except (ValueError, IndexError) as exc:
                            print(exc, file=sys.stderr, flush=True)
                            failed = True
                            continue
                        for row in rows:
                            if capture:
                                row["target_key"] = capture.key(member)
                            print(json.dumps(row, sort_keys=True), file=stream)
                        stream.flush()
        if capture:
            capture.inputs.check_unchanged()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
