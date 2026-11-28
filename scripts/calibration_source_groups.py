"""Read append-only calibration groups declared on Rust integration tests.

Place `#[doc = "antecedent-calibration-group 1840 grid"]` on a top-level
`#[test]` in a direct Cargo integration target, using the actual next slot.
`once` runs a single measurement instead of the three grid points, and the
optional suffix `whole` declares a pooled, unshardable procedure. The exact
selector, Cargo features and ignored status come from the declaration and its
Cargo manifest. These declarations are visible to planning immediately.
Use `#[doc = "antecedent-calibration-assay capability:unit.name product_name cov.record.id"]`
on the same test to declare each prospective assay. The product name must be
the functional from the program's runtime receipt.
Formal measurement still requires the normal frozen-family and label review.
"""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path, PurePosixPath

from test_evidence import _FN, _attrs_before, _match_bracket, mask_rust

MARKER = "antecedent-calibration-group"
ASSAY_MARKER = "antecedent-calibration-assay"
Assay = tuple[str, str, str]
_DOC = re.compile(r'#\[\s*doc\s*=\s*"((?:' + MARKER + "|" + ASSAY_MARKER + r')[^"\n]*)"\s*\]')
_MARKERS = re.compile(MARKER + "|" + ASSAY_MARKER)
_DECLARATION = re.compile(MARKER + r" ([1-9][0-9]*) (once|grid)( whole)?")
_ASSAY = re.compile(
    ASSAY_MARKER
    + r" ((?:matrix|construction|graphless|capability):[\w.:/#-]+) ([\w.+:-]+) (cov\.[\w.+:-]+)"
)
_TEST = re.compile(r"#\[\s*test\s*\]")
_IGNORE = re.compile(r"#\[\s*ignore\b")
_CFG = re.compile(r"#\s*!?\[\s*cfg(?:_attr)?\b")
_FEATURE = re.compile(r'#\s*!?\[\s*cfg\(\s*feature\s*=\s*"([\w-]+)"\s*\)\s*\]')
_CFG_TEST = re.compile(r"#\s*!?\[\s*cfg\(\s*test\s*\)\s*\]")
_DELIMITERS = re.compile(r"[{}\[\]()]")


def _paths(root: Path, sha: str | None) -> list[str]:
    if sha is None and not (root / ".git").exists():
        return sorted(path.relative_to(root).as_posix()
                      for path in (root / "crates").rglob("*.rs")
                      if _MARKERS.search(path.read_text(encoding="utf-8")))
    tree = ["--untracked", "--exclude-standard"] if sha is None else [sha]
    result = subprocess.run(
        ["git", "grep", "-l", "-z", "-F", "-e", MARKER, "-e", ASSAY_MARKER,
         *tree, "--", ":(glob)crates/**/*.rs"],
        cwd=root, capture_output=True, check=False,
    )
    if result.returncode not in (0, 1):
        raise ValueError(result.stderr.decode().strip())
    return sorted(part.partition(":")[2] if sha else part
                  for part in result.stdout.decode().split("\0") if part)


def _annotations(text: str, path: str) -> list[tuple[int, str, bool, bool, set[str], bool, list[Assay]]]:
    masked = mask_rust(text)
    marked = [match[0] for match in _DOC.finditer(masked.code)
              if masked.skeleton[match.start()] == "#"]
    if not marked:
        return []
    remaining = list(marked)
    source = masked.skeleton
    file_cfgs = [masked.code[m.start():_match_bracket(source, m.start() + 2) + 1]
                 for m in re.finditer(r"#!\[\s*cfg(?:_attr)?\b", source)]
    cursor = depth = 0
    rows = []
    for function in _FN.finditer(source):
        for token in _DELIMITERS.finditer(source, cursor, function.start()):
            depth += 1 if token[0] in "([{" else -1
        cursor = function.start()
        attrs = _attrs_before(source, masked.code, cursor)
        declarations = [m[1] for attr in attrs if (m := _DOC.fullmatch(attr))]
        if not declarations:
            continue
        group = [item for item in declarations if item.startswith(MARKER)]
        name = function[1]
        definition = f"{path}::{name}"
        if (depth or len(group) != 1 or not any(_TEST.fullmatch(attr) for attr in attrs)
                or not re.match(r"\s*\(\s*\)\s*(?:->[^;{}]+)?\{", source[function.end():])):
            raise ValueError(f"{definition}: calibration group must annotate a top-level #[test]")
        if not (declaration := _DECLARATION.fullmatch(group[0])):
            raise ValueError(f"{definition}: invalid calibration group declaration")
        assays = []
        for item in declarations:
            if item.startswith(ASSAY_MARKER):
                if not (assay := _ASSAY.fullmatch(item)):
                    raise ValueError(f"{definition}: invalid typed calibration assay declaration")
                assays.append(assay.groups())
        features = set()
        for attr in (*file_cfgs, *attrs):
            if feature := _FEATURE.fullmatch(attr):
                features.add(feature[1])
            elif _CFG.match(attr) and not _CFG_TEST.fullmatch(attr):
                raise ValueError(f"{definition}: calibration group has an unsupported cfg")
        rows.append((int(declaration[1]), name, declaration[2] == "grid", bool(declaration[3]),
                     features, any(_IGNORE.match(attr) for attr in attrs), sorted(assays)))
        for attr in attrs:
            if _DOC.fullmatch(attr):
                remaining.remove(attr)
    if remaining:
        raise ValueError(f"{path}: a calibration group must annotate a top-level #[test]")
    return rows


def source_groups(root: Path, sha: str | None = None) -> dict[int, dict]:
    """Read test identity and build metadata from one tree, without Cargo."""
    from calibration_family import read_source

    groups = {}
    assay_tests = {}
    for path in _paths(root, sha):
        rows = _annotations(read_source(root, path, sha).decode(), path)
        if not rows:
            continue
        parts = PurePosixPath(path).parts
        if len(parts) != 4 or parts[0] != "crates" or parts[2] != "tests":
            raise ValueError(f"{path}: source-declared groups require a direct integration test file")
        cargo_path = "/".join((*parts[:2], "Cargo.toml"))
        cargo = tomllib.loads(read_source(root, cargo_path, sha).decode())
        filename = parts[-1]
        implicit = PurePosixPath(filename).stem
        entries = cargo.get("test", ())
        targets = [entry for entry in entries if PurePosixPath(
            entry.get("path", f"tests/{entry['name']}.rs")
        ) == PurePosixPath("tests") / filename]
        if len(targets) == 1:
            target = targets[0]["name"]
            required = targets[0].get("required-features", [])
        elif not targets and cargo["package"].get("autotests", True) and not any(
            entry["name"] == implicit for entry in entries
        ):
            target, required = implicit, []
        else:
            raise ValueError(f"{path}: no unique Cargo integration target")
        if not isinstance(required, list) or not all(isinstance(name, str) and name for name in required):
            raise ValueError(f"{cargo_path}: invalid required features for target {target}")
        for index, test, grid, whole, features, ignored, assays in rows:
            if index in groups:
                raise ValueError(f"{path}::{test}: repeated calibration group slot {index}")
            together = sorted(features | set(required))
            missing = set(together) - cargo.get("features", {}).keys()
            if missing:
                raise ValueError(f"{path}::{test}: undeclared Cargo features {sorted(missing)}")
            for _, _, assay in assays:
                if assay in assay_tests:
                    raise ValueError(f"{path}::{test}: repeated calibration assay {assay}")
                assay_tests[assay] = f"{path}::{test}"
            groups[index] = dict(
                label=f"{target}: {test}", package=cargo["package"]["name"], target=target,
                features=together, tests=[test], ignored=ignored, grid=grid, whole=whole, source=path,
            )
            if assays:
                groups[index]["assays"] = assays
    return groups
