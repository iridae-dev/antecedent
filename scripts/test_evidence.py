#!/usr/bin/env python3
"""The one reader of test source for the evidence gates.

A cited test is evidence only when it executes and its own body, together with
the helpers it calls, does what the citation says. This module answers three
questions for the gates, the same way everywhere:

* which Rust test functions are compiled, non-ignored tests (`cargo test --
  --list`, minus `--list --ignored`, for the targets a citation names), and which
  Python tests pytest collects without a static skip;
* what a test function's *closure* is: its body with comments removed plus the
  bodies of every same-target function, constant and `macro_rules!` it reaches
  (the test file and the modules it declares with `mod`);
* whether a closure consumes a fixture (names `assurance/verification/conformance/<category>/<name>` or
  the category directory plus the quoted name, parses it and asserts), and
  whether it exercises support-matrix axis values.

Used by gate_support_matrix.sh and gate_graphless_support.sh (cited evidence),
gate_evidence_reachability.sh, check_registry_integrity.py and
gate_metadata_consistency.py (fixture consumers).

    python3 scripts/test_evidence.py consumers assurance/verification/conformance/estimate/aipw
    python3 scripts/test_evidence.py closure crates/antecedent/tests/pag.rs lpcmci_chain
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import ast
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import _py_closure
import _rust_source as _rust
from _repo import REPO_ROOT as ROOT
from _repo import cargo_target_feature_args, load_toml
from _repo import test_target as cargo_test_target
from _source_cache import sorted_glob, source_cache
from detail_constants import resolve_rust
from evidence_kinds import KNOWN_TRUTH_KINDS, fixture_kind_problems
from _repo import parse_toml

PARSE_MARKERS = re.compile(
    r"serde_json::from_str|serde_json::from_slice|from_str::<|json\.loads|"
    r"json\.load\(|tomllib\.loads|tomllib\.load\(|load_expected|load_json\(|toml::from_str"
)
ASSERT_MARKERS = re.compile(r"\bassert(?:_eq|_ne)?!|\bassert\s|pytest\.approx|\bpanic!")


# ------------------------------------------------------------------ Rust lexing


@dataclass(frozen=True)
class Masked:
    """`code` keeps string literals and blanks comments; `skeleton` also blanks
    literal contents, so brackets inside strings never count. Offsets agree."""

    code: str
    skeleton: str


def mask_rust(text: str) -> Masked:
    parsed = _rust.lex(text)
    return Masked(parsed.kept, parsed.kept_skeleton)


_BRACKETS = {"{": re.compile(r"[{}]"), "(": re.compile(r"[()]"), "[": re.compile(r"[\[\]]")}


def _match_bracket(skel: str, open_at: int) -> int:
    opener = skel[open_at]
    depth = 0
    for m in _BRACKETS[opener].finditer(skel, open_at):
        depth += 1 if m.group(0) == opener else -1
        if depth == 0:
            return m.start()
    return len(skel) - 1


@dataclass
class RustItem:
    kind: str  # fn | const | macro | mod
    name: str
    start: int
    body: tuple[int, int]
    attrs: list[str] = field(default_factory=list)


_FN = re.compile(r"\bfn\s+([A-Za-z_]\w*)")
_CONST = re.compile(r"\b(?:const|static)\s+([A-Z_][A-Z0-9_]*)\s*:")
_MACRO = re.compile(r"\bmacro_rules!\s*([A-Za-z_]\w*)\s*[{(\[]")
_MOD_BLOCK = re.compile(r"\bmod\s+([A-Za-z_]\w*)\s*\{")
_MOD_DECL = re.compile(r"\bmod\s+([A-Za-z_]\w*)\s*;")


_PREFIX_WORD = re.compile(r"(?:pub|async|const|unsafe|extern|crate|super|self|in|\"C\")\Z")


def _attrs_before(skel: str, code: str, pos: int) -> list[str]:
    """Outer attributes (`#[...]`) directly before the item keyword at `pos`,
    skipping visibility and qualifier words."""
    attrs = []
    k = pos
    while True:
        while k > 0 and skel[k - 1].isspace():
            k -= 1
        if k == 0:
            break
        if skel[k - 1] == ")":
            # `pub(crate)` / `pub(in path)`
            j = k - 1
            depth = 0
            while j >= 0:
                if skel[j] == ")":
                    depth += 1
                elif skel[j] == "(":
                    depth -= 1
                    if depth == 0:
                        break
                j -= 1
            w = j
            while w > 0 and (skel[w - 1].isalnum() or skel[w - 1] == "_"):
                w -= 1
            if skel[w:j] == "pub":
                k = w
                continue
            break
        if skel[k - 1].isalnum() or skel[k - 1] in '_"':
            w = k
            while w > 0 and (skel[w - 1].isalnum() or skel[w - 1] in '_"'):
                w -= 1
            if _PREFIX_WORD.match(code[w:k]):
                k = w
                continue
            break
        if skel[k - 1] == "]":
            j, depth = k - 1, 0
            while j >= 0:
                if skel[j] == "]":
                    depth += 1
                elif skel[j] == "[":
                    depth -= 1
                    if depth == 0:
                        break
                j -= 1
            if j > 0 and skel[j - 1] == "#":
                attrs.append(code[j - 1 : k])
                k = j - 1
                continue
        break
    return list(reversed(attrs))


@source_cache
def source_masked(path: Path) -> Masked:
    return mask_rust(resolve_rust(path.read_text(errors="ignore", encoding="utf-8")))


def module_items(masked: Masked) -> list[RustItem]:
    """Module traversal does not need to parse every function and constant body."""
    skel, code = masked.skeleton, masked.code
    return [RustItem("mod", m.group(1), m.start(),
                     (m.end() - 1, _match_bracket(skel, m.end() - 1) + 1),
                     _attrs_before(skel, code, m.start()))
            for m in _MOD_BLOCK.finditer(skel)]


@source_cache
def rust_items(path: Path) -> tuple[Masked, tuple[RustItem, ...]]:
    masked = source_masked(path)
    skel, code = masked.skeleton, masked.code
    items: list[RustItem] = []
    for m in _FN.finditer(skel):
        j, depth = m.end(), 0
        while j < len(skel):
            ch = skel[j]
            if ch in "(<[":
                depth += 1
            elif ch in ")]" or (ch == ">" and skel[j - 1] != "-"):
                depth -= 1
            elif ch == "{" and depth <= 0:
                break
            elif ch == ";" and depth <= 0:
                j = -1
                break
            j += 1
        if j == -1 or j >= len(skel):
            continue
        end = _match_bracket(skel, j)
        items.append(
            RustItem(
                "fn", m.group(1), m.start(), (j, end + 1), _attrs_before(skel, code, m.start())
            )
        )
    for m in _CONST.finditer(skel):
        end, depth = m.end(), 0
        while end < len(skel):
            ch = skel[end]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == ";" and depth == 0:
                break
            end += 1
        items.append(RustItem("const", m.group(1), m.start(), (m.start(), end + 1)))
    for m in _MACRO.finditer(skel):
        end = _match_bracket(skel, m.end() - 1)
        items.append(RustItem("macro", m.group(1), m.start(), (m.start(), end + 1)))
    items.extend(module_items(masked))
    return masked, tuple(items)


_FEATURE_ONLY_CFG = re.compile(
    r'#!?\[cfg\((?:feature="[^"]+"|all\(feature="[^"]+"(?:,feature="[^"]+")*,?\))\)\]'
)


def _cfg_features(attr: str) -> list[str]:
    return re.findall(r'feature="([^"]+)"', re.sub(r"\s+", "", attr))


def _disabling_cfg(attrs: list[str], features: bool = False) -> str | None:
    """The first attribute that may compile the item out.

    With `features`, a `cfg` that is only a conjunction of `feature = "..."`
    does not disable: a run that enables those features compiles the item.
    """
    for attr in attrs:
        inner = re.sub(r"\s+", "", attr)
        if features and _FEATURE_ONLY_CFG.fullmatch(inner):
            continue
        if inner.startswith("#[cfg(") and inner != "#[cfg(test)]":
            return attr
        if inner.startswith("#[cfg_attr(") and "ignore" in inner:
            return attr
    return None


def rust_file_attrs(masked: Masked) -> list[str]:
    """Inner attributes at the start of the file, excluding nested modules."""
    attrs = []
    cursor = 0
    prefix = re.compile(r"\s*#!\s*\[")
    while match := prefix.match(masked.skeleton, cursor):
        end = _match_bracket(masked.skeleton, match.end() - 1)
        attrs.append(masked.code[match.start():end + 1].strip())
        cursor = end + 1
    return attrs


def _file_cfg_disabled(masked: Masked, features: bool = False) -> bool:
    # File attributes use the same predicates as attributes on the test itself.
    attrs = [re.sub(r"^#!", "#", attr) for attr in rust_file_attrs(masked)]
    return _disabling_cfg(attrs, features) is not None


# --------------------------------------------------------------- compilation units


def _is_cfg_test(attrs: list[str]) -> bool:
    return any(re.sub(r"\s+", "", a) == "#[cfg(test)]" for a in attrs)


@source_cache
def _module_declarations(path: Path) -> tuple[tuple[str, str | None, bool, bool], ...]:
    """(name, `#[path]` literal, test-only, inside an inline module) per enabled `mod name;`.

    A pure function of the file's text, so it is cached with the source; whether the
    declared files exist is checked live by `_declared_modules`.
    """
    masked = source_masked(path)
    blocks = module_items(masked)
    out = []
    for m in _MOD_DECL.finditer(masked.skeleton):
        attrs = _attrs_before(masked.skeleton, masked.code, m.start())
        # A feature-only cfg compiles the module in the lanes, which enable the workspace's
        # test features.
        if _disabling_cfg(attrs, features=True):
            continue
        around = [b for b in blocks if b.body[0] < m.start() < b.body[1]]
        if any(_disabling_cfg(b.attrs) for b in around):
            continue
        test_only = _is_cfg_test(attrs) or any(_is_cfg_test(b.attrs) for b in around)
        out.append((m.group(1), _rust_path_attribute(attrs), test_only, bool(around)))
    return tuple(out)


def _declared_modules(path: Path, boundary: Path | None = None) -> list[tuple[Path, bool]]:
    """(module file, declared test-only) for every enabled `mod name;` in `path`."""
    out = []
    limit = None
    for name, declared_path, test_only, nested in _module_declarations(path):
        if declared_path is not None:
            # For this reader, honor `#[path]` only on a declaration at file
            # scope. Nested module path bases depend on Rust's inline-module
            # directory rules; guessing from `path.parent` could attest a file
            # the compiler did not include.
            if nested:
                continue
            candidate = (path.parent / declared_path).resolve()
            if limit is None:
                limit = (boundary or ROOT).resolve()
            try:
                candidate.relative_to(limit)
            except ValueError:
                continue
            if candidate.is_file():
                out.append((candidate, test_only))
            continue
        if path.name in ("mod.rs", "lib.rs", "main.rs") or path.parent.name == "tests":
            base = path.parent
        else:
            base = path.with_suffix("")
        for cand in (base / f"{name}.rs", base / name / "mod.rs"):
            if cand.is_file():
                out.append((cand.resolve(), test_only))
                break
    return out


def _rust_path_attribute(attrs: list[str]) -> str | None:
    """Read a literal `#[path = "..."]`; comments and string decoys are absent from attrs."""
    for attr in attrs:
        match = re.fullmatch(r"#\[\s*path\s*=\s*(.*?)\s*\]", attr, re.S)
        if not match:
            continue
        literal = match.group(1)
        if literal.startswith("r"):
            raw = re.fullmatch(r'r(#{0,})"(.*?)"\1', literal, re.S)
            if raw:
                return raw.group(2)
            return None
        if not literal.startswith('"'):
            return None
        try:
            value = ast.literal_eval(literal)
        except (SyntaxError, ValueError):
            return None
        return value if isinstance(value, str) else None
    return None


@source_cache
def target_modules(root_file: Path, boundary: Path | None = None) -> dict[Path, bool]:
    """Every file compiled into the target rooted at `root_file`, mapped to whether it
    is compiled only under `cfg(test)`."""
    seen: dict[Path, bool] = {}
    todo = [(root_file.resolve(), False)]
    while todo:
        p, test_only = todo.pop()
        if p in seen or not p.is_file():
            continue
        seen[p] = test_only
        todo.extend((child, test_only or flag) for child, flag in _declared_modules(p, boundary))
    return seen


def target_files(root_file: Path, boundary: Path | None = None) -> tuple[Path, ...]:
    return tuple(target_modules(root_file, boundary))


@source_cache
def _test_target_owners(manifest: Path, listing: tuple[str, ...]) -> dict[Path, tuple[Path, str]]:
    """Each file compiled into one of a crate's test targets -> (target root file, target name).

    The first target in manifest order, then auto-discovered files in name order, that
    compiles a file owns it. `listing` is the current `tests/*.rs` file names, so a file
    added or removed between calls changes the key rather than a stale entry.
    """
    crate_dir = manifest.parent
    cargo = parse_toml(_read(manifest))
    entries = list(cargo.get("test", []))
    if cargo.get("package", {}).get("autotests", True):
        explicit = {e.get("path", f"tests/{e['name']}.rs") for e in entries}
        entries += [{"name": name[:-3], "path": f"tests/{name}"}
                    for name in listing if f"tests/{name}" not in explicit]
    owners: dict[Path, tuple[Path, str]] = {}
    for entry in entries:
        root_file = crate_dir / entry.get("path", f"tests/{entry['name']}.rs")
        for member in target_modules(root_file.resolve()):
            owners.setdefault(member, (root_file, entry["name"]))
    return owners


@source_cache
def target_root(path: Path) -> tuple[Path, str, list[str]] | None:
    """(crate root file, crate name, cargo target args) for a Rust source file."""
    path = path.resolve()
    root = ROOT.resolve()
    try:
        rel = path.relative_to(root).parts
    except ValueError:
        # Gate self-test overlays may link the Python tree to the checkout.
        # Rebase only that declared tree; unrelated external paths are not targets.
        python_tree = root / "python"
        if not python_tree.is_symlink():
            return None
        try:
            rel = ("python", *path.relative_to(python_tree.resolve()).parts)
        except ValueError:
            return None
    if rel[0] == "python" and len(rel) >= 3 and rel[1] == "src":
        crate_dir = ROOT / "python"
        manifest = parse_toml(_read(crate_dir / "Cargo.toml"))
        return crate_dir / "src/lib.rs", manifest["package"]["name"], ["--lib"]
    if len(rel) < 4 or rel[0] != "crates":
        return None
    crate_dir = ROOT / "crates" / rel[1]
    crate = rel[1]
    manifest = _read(crate_dir / "Cargo.toml")
    m = re.search(r'^name\s*=\s*"([^"]+)"', manifest, re.M)
    crate = m.group(1) if m else crate
    if rel[2] == "tests":
        listing = tuple(p.name for p in sorted_glob(crate_dir / "tests", "*.rs"))
        owner = _test_target_owners(crate_dir / "Cargo.toml", listing).get(path)
        if owner is None:
            return None
        root_file, name = owner
        target = ["--test", name]
        target.extend(cargo_target_feature_args(crate_dir / "Cargo.toml", target))
        return root_file, crate, target
    if rel[2] == "src":
        lib = crate_dir / "src" / "lib.rs"
        if lib.is_file():
            target = ["--lib"]
            target.extend(cargo_target_feature_args(crate_dir / "Cargo.toml", target))
            return lib, crate, target
    return None


@source_cache
def compiled(path: Path) -> bool:
    root = target_root(path)
    return bool(root) and path.resolve() in target_files(root[0].resolve())


# ------------------------------------------------------------------ test functions


@dataclass
class StaticTest:
    name: str
    problems: list[str]


def rust_defining_file(path: Path, name: str) -> Path | None:
    """The file that defines fn `name` for a citation of the Rust module file `path`.

    A test may be cited by its module file even when it lives in a child module file that
    file declares (`mod tests;` in `x.rs` lives in `x/tests.rs`). The defining file is
    `path` itself when it defines the fn, else the one declared child module file that does;
    None when neither does or two children do. Every reader that keys a citation (gates,
    registries, records) resolves it here first, so a citation by module file and one by
    defining file name the same test."""
    if not path.is_file():
        return None

    def defines(file: Path) -> bool:
        return any(it.kind == "fn" and it.name == name for it in rust_items(file)[1])

    if defines(path):
        return path
    found = [child for child, _ in _declared_modules(path) if defines(child)]
    if len(found) != 1:
        return None
    child = found[0]
    try:
        return ROOT / child.relative_to(ROOT.resolve())
    except ValueError:
        return child


@source_cache
def rust_test_features(path: Path, name: str) -> list[str]:
    """Cargo features a test needs from its function, module and target."""
    masked, items = rust_items(path)
    fns = [it for it in items if it.kind == "fn" and it.name == name]
    if not fns:
        return []
    attrs = [*rust_file_attrs(masked), *fns[0].attrs]
    for block in (it for it in items if it.kind == "mod"):
        if block.body[0] < fns[0].start < block.body[1]:
            attrs.extend(block.attrs)
    # Consolidated Cargo test targets include support files with `#[path] mod`.
    # A cfg on that declaration controls whether the cited test exists, even
    # though the test function itself lives in the included file. Carry that
    # feature through so cargo listing and evidence execution compile the test.
    target = target_root(path)
    if target and target[0].resolve() != path.resolve():
        root_file = target[0]
        attrs.extend(rust_file_attrs(source_masked(root_file)))
        source = _rust.lex(_read(root_file)).kept
        declarations = re.finditer(
            r"(?P<prefix>(?:\s*#\[[^\]]+\]\s*)*)mod\s+[A-Za-z_]\w*\s*;",
            source,
        )
        for declaration in declarations:
            prefix = declaration.group("prefix")
            path_attr = re.search(r'#\[path\s*=\s*"([^"]+)"\]', prefix)
            if not path_attr:
                continue
            included = (root_file.parent / path_attr.group(1)).resolve()
            if included != path.resolve():
                continue
            attrs.extend(re.findall(r"#\[[^\]]+\]", prefix))
            break
    return sorted({feature for attr in attrs
                   if _FEATURE_ONLY_CFG.fullmatch(re.sub(r"\s+", "", attr))
                   for feature in _cfg_features(attr)})


@source_cache
def rust_test_declaration_problems(
    path: Path, name: str, features: bool = False, *, allow_ignored: bool = False,
) -> list[str]:
    """Declaration checks shared by inventories; no execution claim.

    `features=True` accepts a test gated only on Cargo features; the caller
    must then enable `rust_test_features(path, name)` when it runs the test."""
    problems: list[str] = []
    if not path.is_file():
        return [f"{path} does not exist"]
    masked, items = rust_items(path)
    fns = [it for it in items if it.kind == "fn" and it.name == name]
    if not fns:
        return [f"no fn {name} outside comments and string literals"]
    if len(fns) > 1:
        problems.append(f"fn {name} is defined {len(fns)} times")
    item = fns[0]
    attrs = [re.sub(r"\s+", "", a) for a in item.attrs]
    if not any(a in ("#[test]", "#[tokio::test]") or a.startswith("#[tokio::test(") for a in attrs):
        problems.append(f"fn {name} has no #[test] attribute")
    if not allow_ignored and any(a.startswith("#[ignore") for a in attrs):
        problems.append(f"fn {name} is #[ignore]d")
    if (cfg := _disabling_cfg(item.attrs, features)) is not None:
        problems.append(f"fn {name} is compiled only under {cfg.strip()}")
    for block in (it for it in items if it.kind == "mod"):
        if block.body[0] < item.start < block.body[1] and (cfg := _disabling_cfg(block.attrs, features)):
            problems.append(f"fn {name} sits in mod {block.name} under {cfg.strip()}")
    target = target_root(path)
    sources = [(path, masked)]
    if target and target[0].resolve() != path.resolve():
        sources.append((target[0], source_masked(target[0])))
    for path, masked in sources:
        if not _file_cfg_disabled(masked, features):
            continue
        problems.append(f"{path} is compiled out by an inner #![cfg(...)]")
    return problems


@source_cache
def static_rust_test(
    path: Path, name: str, *, features: bool = False, allow_ignored: bool = False,
) -> StaticTest:
    """Why a citation cannot be selected under the requested execution policy."""
    problems = list(rust_test_declaration_problems(path, name, features, allow_ignored=allow_ignored))
    if not path.is_file():
        return StaticTest(name, problems)
    masked, items = rust_items(path)
    fns = [it for it in items if it.kind == "fn" and it.name == name]
    if not fns:
        return StaticTest(name, problems)
    item = fns[0]
    root = target_root(path)
    file_test_only = bool(root) and target_modules(root[0].resolve()).get(path.resolve(), False)
    if "/src/" in path.as_posix() and not file_test_only:
        in_test_mod = any(
            b.body[0] < item.start < b.body[1]
            and any(re.sub(r"\s+", "", a) == "#[cfg(test)]" for a in b.attrs)
            for b in items
            if b.kind == "mod"
        ) or re.search(r"#!\[cfg\(test\)\]", masked.code)
        if not in_test_mod:
            problems.append(f"fn {name} in library source is not inside a #[cfg(test)] module")
    if not compiled(path):
        problems.append(f"{path} is not compiled into any cargo target (no `mod` declares it)")
    return StaticTest(name, problems)


_CARGO_LIST_CACHE: dict[
    tuple[str, tuple[str, ...], tuple[str, ...]], tuple[set[str], set[str], str | None]
] = {}


class ReleasePasses:
    """Exact assertions proved executable by the candidate's successful prerequisite lanes."""

    def __init__(self, directory: Path) -> None:
        self.verification = {tuple(row) for row in json.loads((directory / "current.json").read_text(encoding="utf-8"))}
        self.binaries: dict[str, list[str]] = {}
        for metadata in sorted(directory.glob("binaries-*.json")):
            for binary, row in json.loads(metadata.read_text(encoding="utf-8"))["rust-binaries"].items():
                self.binaries.setdefault(binary, []).append(row["binary-path"])
        self.listed: dict[str, set[str]] = {}
        self.engineering = set()
        for report in sorted(directory.glob("rust-*.xml")):
            for suite in ET.parse(report).getroot().findall("testsuite"):
                for case in suite.findall("testcase"):
                    if all(case.find(tag) is None for tag in ("error", "failure", "skipped")):
                        self.engineering.add((suite.attrib["name"], case.attrib["name"]))
        self.python_nodes: set[tuple[str, str]] | None = None
        self.used: dict[str, set] = {"verification": set(), "engineering": set(), "engineering binary listings": set()}

    @staticmethod
    def runnable_names(executable: str) -> set[str]:
        """List an already-built libtest target once, excluding every ignored case."""
        names = []
        for extra in ([], ["--ignored"]):
            result = subprocess.run([executable, "--list", "--format", "terse", *extra],
                                    cwd=ROOT, capture_output=True, text=True)
            if result.returncode:
                return set()  # A special runtime environment may require the Cargo fallback.
            names.append({line.removesuffix(": test") for line in result.stdout.splitlines() if line.endswith(": test")})
        return names[0] - names[1]

    def collect_python(self) -> None:
        """One pytest session for all Python citations, including marker-deselected suites."""
        proc = subprocess.run(
            ["uv", "run", "--quiet", "--no-sync", "pytest", "--collect-only", "-o", "addopts=",
             "-q", "-p", "no:cacheprovider", "tests"],
            cwd=ROOT / "python", capture_output=True, text=True,
        )
        if proc.returncode:
            raise RuntimeError(f"pytest collection failed:\n{proc.stdout[-2000:]}{proc.stderr[-2000:]}")
        nodes = set()
        for line in proc.stdout.splitlines():
            if line.startswith("tests/") and "::" in line:
                parts = line.partition("[")[0].split("::")
                nodes.add(("python/" + parts[0], parts[-1]))
        if not nodes:
            raise RuntimeError("pytest returned no test nodes")
        self.python_nodes = nodes

    def contains(self, path: Path, name: str) -> bool:
        relative = path.relative_to(ROOT).as_posix()
        if (relative, name) in self.verification:
            self.used["verification"].add((relative, name))
            return True
        owner = target_root(path) if path.suffix == ".rs" else None
        if owner:
            root_file, crate, target = owner
            binary = crate if target[0] == "--lib" else f"{crate}::{target[1]}"
            key = binary, libtest_name(path, name, root_file)
            if key in self.engineering:
                self.used["engineering"].add(key)
                return True
            for executable in self.binaries.get(binary, []):
                if executable not in self.listed:
                    self.listed[executable] = self.runnable_names(executable)
                if key[1] in self.listed[executable]:
                    self.used["engineering binary listings"].add(key)
                    return True
        return False


# Set only by the candidate citation command after both prerequisite lanes pass.
release_passes: ReleasePasses | None = None


def prefetch_rust_listings(citations: list[tuple[Path, str]]) -> None:
    """List all requested targets in one Cargo invocation per package and feature set."""
    if not shutil.which("cargo-nextest"):
        return  # cargo_listed also works on hosts with just Cargo and libtest.
    groups = {}
    for path, name in sorted(set(citations)):
        if path.suffix != ".rs" or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            continue
        if release_passes and release_passes.contains(path, name):
            continue
        owner = target_root(path)
        if owner is None:
            continue
        _, crate, target = owner
        features = tuple(sorted(set(rust_test_features(path, name))))
        key = crate, tuple(target), features
        if key in _CARGO_LIST_CACHE:
            continue
        required = target[target.index("--features") + 1].split(",") if "--features" in target else []
        build = crate, tuple(sorted(set(required).union(features)))
        selector = tuple(target[:1] if target[0] == "--lib" else target[:2])
        groups.setdefault(build, {}).setdefault(selector, set()).add(key)

    for (crate, features), targets in groups.items():
        command = ["cargo", "nextest", "list", "--message-format", "json",
                   "--ignore-default-filter", "-p", crate]
        if features:
            command.extend(["--features", ",".join(features)])
        for selector in sorted(targets):
            command.extend(selector)
        listed = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
        suites = json.loads(listed.stdout)["rust-suites"]
        for selector, keys in targets.items():
            binary = crate if selector == ("--lib",) else f"{crate}::{selector[1]}"
            cases = suites[binary]["testcases"]
            ignored = {name for name, case in cases.items() if case["ignored"]}
            for key in keys:
                _CARGO_LIST_CACHE[key] = set(cases), ignored, None


def cargo_listed(
    crate: str, target: list[str], cwd: Path = ROOT, features: list[str] | None = None
) -> tuple[set[str], set[str], str | None]:
    """(all listed test names, ignored test names, error) for one cargo target."""
    features = sorted(set(features or ()))
    key = (crate, tuple(target), tuple(features))
    if key in _CARGO_LIST_CACHE:
        return _CARGO_LIST_CACHE[key]

    def listing(extra: list[str]) -> tuple[set[str], str | None]:
        command = ["cargo", "test", "-q", "-p", crate, *target]
        if features:
            command.extend(["--features", ",".join(features)])
        command.extend(["--", "--list", *extra])
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        if (
            proc.returncode != 0
            and os.environ.get("RUSTC_WRAPPER", "").endswith("sccache")
            and "sccache: error: Timed out waiting for server startup" in proc.stderr
        ):
            print(
                f"cargo listing: sccache server unavailable; retrying {crate} without wrapper",
                flush=True,
            )
            proc = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                env={**os.environ, "RUSTC_WRAPPER": ""},
            )
        if proc.returncode != 0:
            return set(), (proc.stdout + proc.stderr)[-2000:]
        return {
            ln[: -len(": test")] for ln in proc.stdout.splitlines() if ln.endswith(": test")
        }, None

    everything, err = listing([])
    ignored, err2 = listing(["--ignored"]) if err is None else (set(), None)
    out = (everything, ignored, err or err2)
    _CARGO_LIST_CACHE[key] = out
    return out


@source_cache
def _path_module_aliases(root_file: Path) -> dict[Path, list[tuple[Path, str]]]:
    """Map enabled, file-scope #[path] modules to their actual declaring names."""
    aliases: dict[Path, list[tuple[Path, str]]] = {}
    boundary = root_file.parent.parent
    for parent in target_modules(root_file, boundary):
        masked = source_masked(parent)
        blocks = module_items(masked)
        enabled = {child for child, _ in _declared_modules(parent, boundary)}
        for match in _MOD_DECL.finditer(masked.skeleton):
            attrs = _attrs_before(masked.skeleton, masked.code, match.start())
            declared = _rust_path_attribute(attrs)
            if declared is None or _disabling_cfg(attrs):
                continue
            if any(b.body[0] < match.start() < b.body[1] for b in blocks):
                continue
            child = (parent.parent / declared).resolve()
            if child in enabled:
                aliases.setdefault(child, []).append((parent, match.group(1)))
    return aliases


def module_path(path: Path, root_file: Path) -> str:
    """Module prefix (`a::b::`) of a source file inside its target."""
    path, root_file = path.resolve(), root_file.resolve()
    if path == root_file:
        return ""
    aliases = _path_module_aliases(root_file).get(path, [])
    if aliases:
        if len(aliases) != 1:
            raise ValueError(f"ambiguous #[path] declarations for {path}")
        parent, name = aliases[0]
        return module_path(parent, root_file) + name + "::"
    rel = path.relative_to(root_file.parent).with_suffix("").parts
    parts = [p for p in rel if p not in ("mod", "lib", "main")]
    if root_file.parent.name == "tests" and parts and parts[0] == root_file.stem:
        parts = parts[1:]
    return "".join(f"{p}::" for p in parts)


def libtest_name(path: Path, name: str, root_file: Path) -> str:
    """The full libtest name (`module::tests::name`) of fn `name` in `path`."""
    _, items = rust_items(path)
    fns = [it for it in items if it.kind == "fn" and it.name == name]
    enclosing = (
        [b for b in items if b.kind == "mod" and b.body[0] < fns[0].start < b.body[1]]
        if fns
        else []
    )
    return (
        module_path(path, root_file)
        + "".join(f"{b.name}::" for b in sorted(enclosing, key=lambda b: b.start))
        + name
    )


def resolve_rust_test(
    path: Path, name: str, cwd: Path = ROOT, *, verification: bool = False,
) -> tuple[str | None, list[str]]:
    """Full libtest name of a cited Rust test, or the reasons it is not executing evidence."""
    problems = static_rust_test(path, name, features=verification, allow_ignored=verification).problems
    root = target_root(path)
    if root is None:
        return None, problems + [f"{path} is not under a cargo test or library target"]
    root_file, crate, target = root
    if cwd == ROOT and release_passes and release_passes.contains(path, name):
        return libtest_name(path, name, root_file), problems
    listed, ignored, err = cargo_listed(
        crate, target, cwd, rust_test_features(path, name)
    )
    if err:
        return None, problems + [
            f"`cargo test -p {crate} {' '.join(target)} -- --list` failed:\n{err}"
        ]
    full = libtest_name(path, name, root_file)
    if full not in listed:
        return None, problems + [
            f"cargo does not list the test {full} in {crate} {' '.join(target)}"
        ]
    if full in ignored and not verification:
        return None, problems + [f"cargo lists {full} as ignored"]
    return full, problems


def registered_measurement_acceptance(root: Path = ROOT) -> list[dict]:
    """Exact Rust acceptance assertions from the existing source registry.

    Classification does not grant support or verify execution. Ordinary
    nextest runs exclude these assertions; the explicit measurement-acceptance
    lane runs them after the required records exist.
    """
    return _registered_measurement_assertions(root, "calibration_acceptance_assertions")


def registered_measurement_simulations(root: Path = ROOT) -> list[dict]:
    """Repeated-sampling measurement checks, available via explicit opt-in."""
    return _registered_measurement_assertions(root, "measurement_simulation_assertions")


def _registered_measurement_assertions(root: Path, field: str) -> list[dict]:
    registry = root / "engineering/test_registry.toml"
    rows = load_toml(registry).get("test", [])
    found = []
    seen = set()
    for row in rows:
        names = row.get(field, [])
        if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
            raise ValueError(f"invalid measurement acceptance assertions: {row['path']}")
        if not names:
            continue
        path = root / row["path"]
        crate = root / "crates" / row["crate"]
        manifest = load_toml(crate / "Cargo.toml")
        target = row["cargo_target"]
        if target == "lib":
            source = manifest.get("lib", {}).get("path", "src/lib.rs")
        else:
            entries = [t for t in manifest.get("test", []) if t["name"] == target]
            source = entries[0].get("path", f"tests/{target}.rs") if entries else f"tests/{target}.rs"
        target_source = crate / source
        if path.resolve() not in target_files(target_source.resolve(), crate.resolve()):
            raise ValueError(f"acceptance source is outside its registered target: {row['path']}")
        for name in names:
            key = (row["path"], name)
            problems = rust_test_declaration_problems(path, name)
            if key in seen or problems:
                raise ValueError(f"invalid measurement acceptance assertion {key}: {problems or 'duplicate'}")
            seen.add(key)
            libtest = libtest_name(path, name, target_source)
            if field == "measurement_simulation_assertions" and "measurement_simulation_module" in row:
                libtest = f"{row['measurement_simulation_module']}::{name}"
            found.append({"evidence_test": row["path"], "evidence_assertion": name,
                          "crate": row["crate"], "cargo_target": target,
                          "libtest_name": libtest})
    return found


def _unregistered_target(path_text: str, root: Path) -> dict | None:
    """Crate and cargo target of a cited file with no registry row, from the manifest."""
    m = re.fullmatch(r"crates/([^/]+)/(tests|src)/(.+)\.rs", path_text)
    if not m or not (root / path_text).is_file():
        return None
    crate, kind, stem = m.groups()
    if kind == "src":
        return {"crate": crate, "cargo_target": "lib"}
    name, _ = cargo_test_target(crate, stem.split("/")[0], root)
    return {"crate": crate, "cargo_target": name}


@functools.lru_cache(maxsize=4)
def _registry_rows_at(root: Path, stamp: tuple[int, int]) -> dict[str, dict]:
    registry = root / "engineering/test_registry.toml"
    return {row["path"]: row for row in load_toml(registry).get("test", [])}


def _registry_rows(root: Path) -> dict[str, dict]:
    registry = root / "engineering/test_registry.toml"
    if not registry.is_file():
        return {}
    stat = registry.stat()
    return _registry_rows_at(root, (stat.st_mtime_ns, stat.st_size))


def registered_rust_assertions(
    cited: list[tuple[str, str]], root: Path = ROOT, *,
    isolated: frozenset[tuple[str, str]] = frozenset(),
) -> list[dict]:
    """Exact libtest identity of each cited Rust assertion.

    The cargo target comes from the test registry row of the file, or from the
    crate manifest when the file has no row. Each `(path, name)` must lie in the
    target's compiled files and declare exactly one runnable test `name`
    (a test gated only on Cargo features is accepted and names them in
    `features`); anything else raises. The result has the shape
    `measurement_discovery_problems` and `nextest_selection` consume, so a lane
    built from these rows is discovered and run the same way as the
    measurement-acceptance lane.
    """
    by_path = _registry_rows(root)
    manifests: dict[str, dict] = {}
    found, seen, problems = [], set(), []
    for path_text, name in cited:
        if (path_text, name) in seen:
            continue
        seen.add((path_text, name))
        row = by_path.get(path_text) or _unregistered_target(path_text, root)
        if row is None:
            problems.append(f"{path_text}::{name}: file is not in engineering/test_registry.toml")
            continue
        crate = root / "crates" / row["crate"]
        manifest = manifests.setdefault(
            row["crate"], load_toml(crate / "Cargo.toml")
        )
        target = row["cargo_target"]
        if target == "lib":
            source = manifest.get("lib", {}).get("path", "src/lib.rs")
        else:
            entries = [t for t in manifest.get("test", []) if t["name"] == target]
            source = entries[0].get("path", f"tests/{target}.rs") if entries else f"tests/{target}.rs"
        path = root / path_text
        target_source = crate / source
        if path.resolve() not in target_files(target_source.resolve(), crate.resolve()):
            problems.append(
                f"{path_text}::{name}: file is not in engineering/test_registry.toml for target {target} "
                f"(outside its registered target)"
                if path_text not in by_path
                else f"{path_text}::{name}: outside its registered target {target}"
            )
            continue
        declaration = rust_test_declaration_problems(
            path, name, True, allow_ignored=(path_text, name) in isolated,
        )
        if declaration:
            problems.append(f"{path_text}::{name}: {declaration}")
            continue
        found.append({"evidence_test": path_text, "evidence_assertion": name,
                      "crate": row["crate"], "cargo_target": target,
                      "libtest_name": libtest_name(path, name, target_source),
                      "features": rust_test_features(path, name)})
    if problems:
        raise ValueError("unresolvable cited Rust assertions:\n" + "\n".join(problems))
    return found


def nextest_selection(rows: list[dict]) -> str:
    """One nextest filter expression selecting exactly the given resolved rows."""
    expressions = []
    for row in rows:
        target = "kind(lib)" if row["cargo_target"] == "lib" else f"binary(={row['cargo_target']})"
        expressions.append(f"(package(={row['crate']}) and {target} and test(={row['libtest_name']}))")
    return " or ".join(expressions)


def measurement_discovery_problems(rows: list[dict], listing: dict) -> list[str]:
    """Require each classified assertion in its exact, non-ignored binary."""
    problems = []
    for row in rows:
        target = row["cargo_target"]
        identity = row["crate"] + ("" if target == "lib" else f"::{target}")
        suite = listing.get("rust-suites", {}).get(identity, {})
        case = suite.get("testcases", {}).get(row["libtest_name"])
        if not case or case.get("ignored") or case.get("filter-match", {}).get("status", "matches") != "matches":
            problems.append(f"missing, ignored or deselected acceptance assertion: {identity}::{row['libtest_name']}")
    return problems


_SKIP_ATTRS = {"skip", "skipif", "xfail"}


def _mark_names(node: ast.AST) -> set[str]:
    """Names of the marks an expression applies: `pytest.mark.skipif(c)` -> {"skipif"}.

    Only the mark expression itself is read (through a call's callee, and through a
    list or tuple of marks), never a call's arguments."""
    if isinstance(node, (ast.List, ast.Tuple)):
        return set().union(*(_mark_names(e) for e in node.elts)) if node.elts else set()
    if isinstance(node, ast.Call):
        return _mark_names(node.func)
    if isinstance(node, ast.Attribute):
        return {node.attr} | _mark_names(node.value)
    return set()


def _is_pytest_call(node: ast.AST, attr: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "pytest"
    )


@source_cache
def python_test_markers(path: Path) -> dict[str, set[str]]:
    """Explicit pytest markers on module-level tests, using the shared AST reader."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_marks = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in node.targets
        ):
            module_marks.update(_mark_names(node.value))
    return {
        node.name: module_marks.union(*(_mark_names(d) for d in node.decorator_list))
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test")
    }


@source_cache
def python_test_declarations(path: Path) -> list[dict]:
    """Source declarations for pytest and imported unittest TestCase methods.

    This supports software inventory/dispositions. It does not certify runtime
    discovery, inherited tests, assertion quality or verification propositions.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    unittest_names = {
        alias.asname or alias.name
        for node in tree.body if isinstance(node, ast.Import)
        for alias in node.names if alias.name == "unittest"
    }
    testcase_names = {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "unittest"
        for alias in node.names if alias.name == "TestCase"
    }
    rows = []
    module_marks = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets
        ):
            module_marks.update(_mark_names(node.value))

    def add(function, prefix="", runner="pytest", class_marks=None):
        if not function.name.startswith("test"):
            return
        marks = module_marks | (class_marks or set())
        marks = marks.union(*(_mark_names(d) for d in function.decorator_list))
        rows.append({
            "selector": prefix + function.name,
            "runner": runner,
            "line": function.lineno,
            "static_skip_or_xfail": bool(marks & (_SKIP_ATTRS | {"skipIf", "skipUnless"})),
            "assertion_nodes": sum(
                isinstance(n, ast.Assert) or (
                    isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and (n.func.attr.startswith("assert") or n.func.attr == "raises")
                ) for n in ast.walk(function)
            ),
            "discovery_verified": False,
        })

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node)
        elif isinstance(node, ast.ClassDef):
            bases = {ast.unparse(base) for base in node.bases}
            unittest_case = bool(bases & testcase_names) or any(
                f"{alias}.TestCase" in bases for alias in unittest_names
            )
            pytest_case = node.name.startswith("Test") and not any(
                isinstance(member, ast.FunctionDef) and member.name == "__init__"
                for member in node.body
            )
            if unittest_case or pytest_case:
                marks = set().union(*(_mark_names(d) for d in node.decorator_list))
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        add(member, node.name + ".", "unittest" if unittest_case else "pytest", marks)
    return rows


def script_test_declaration_problems(path: Path, selector: str) -> list[str]:
    if not path.is_file() or not path.name.startswith("test_"):
        return ["script assertion requires an existing test_*.py source"]
    matches = [row for row in python_test_declarations(path) if row["selector"] == selector]
    if len(matches) != 1:
        return [f"script assertion missing or ambiguous: {selector}"]
    if matches[0]["static_skip_or_xfail"]:
        return [f"script assertion is skipped or xfailed: {selector}"]
    return []


@source_cache
def static_python_test(path: Path, name: str) -> list[str]:
    """Why `name` in `path` is not a collected, runnable pytest function (empty = it is).

    Read from the syntax tree, so a decorator spread over several lines, a
    multi-line `pytestmark = [...]`, an unconditional `pytest.skip()` in the
    body and a parametrisation over an empty list are all seen."""
    problems = []
    if not path.is_file():
        return [f"{path} does not exist"]
    if not path.name.startswith("test_"):
        problems.append(f"{path} is not a pytest module (test_*.py)")
    if not name.startswith("test"):
        problems.append(f"{name} is not a collected pytest name (test*)")
    try:
        tree = ast.parse(path.read_text(errors="ignore", encoding="utf-8"))
    except SyntaxError as error:
        return problems + [f"{path} does not parse: {error.msg}"]
    funcs = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ]
    if not funcs:
        nested = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
        ]
        if nested:
            return problems + [f"def {name} is not a module-level test function"]
        return problems + [f"no def {name} outside comments and strings"]
    fn = funcs[-1]
    for dec in fn.decorator_list:
        if _mark_names(dec) & _SKIP_ATTRS:
            problems.append(f"def {name} carries a skip/xfail marker")
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and dec.func.attr == "parametrize"
            and len(dec.args) >= 2
            and isinstance(dec.args[1], (ast.List, ast.Tuple))
            and not dec.args[1].elts
        ):
            problems.append(f"def {name} is parametrised over an empty list, so it never runs")
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr) and _is_pytest_call(stmt.value, "skip"):
            problems.append(f"def {name} calls pytest.skip() unconditionally")
            break
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(tg, ast.Name) and tg.id == "pytestmark" for tg in node.targets
        ):
            if _mark_names(node.value) & _SKIP_ATTRS:
                problems.append(f"{path} skips the whole module")
        elif isinstance(node, ast.Expr) and _is_pytest_call(node.value, "skip"):
            problems.append(f"{path} skips the whole module")
    return problems


@source_cache
def _python_collection(path: Path, cwd: Path) -> tuple[int, str]:
    rel = path.resolve().relative_to((cwd / "python").resolve())
    # Evidence collection is read-only. CI and local release gates install the
    # project environment first; resolving one test must not fetch packages.
    # Override marker filters only while collecting: excluded measurement tests
    # can be cited as evidence without executing them or creating records.
    proc = subprocess.run(
        [
            "uv",
            "run",
            "--quiet",
            "--no-sync",
            "--project",
            ".",
            "pytest",
            "--collect-only",
            "-o",
            "addopts=",
            "-q",
            "-p",
            "no:cacheprovider",
            str(rel),
        ],
        cwd=cwd / "python",
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout + proc.stderr


@source_cache
def resolve_python_test(path: Path, name: str, cwd: Path = ROOT) -> list[str]:
    problems = static_python_test(path, name)
    if problems:
        return problems
    rel = path.resolve().relative_to((cwd / "python").resolve())
    if cwd == ROOT and release_passes and release_passes.contains(path, name):
        return []
    if cwd == ROOT and release_passes and release_passes.python_nodes is not None and rel.parts[0] == "tests":
        if (str(path.relative_to(ROOT)), name) not in release_passes.python_nodes:
            return [f"pytest does not collect {rel}::{name}"]
        return []
    code, listing = _python_collection(path, cwd)
    nodes = (line.split()[0] for line in listing.splitlines() if line.startswith(str(rel) + "::"))
    if code != 0 or not any(
        node.endswith("::" + name) or node.split("[")[0].endswith("::" + name) for node in nodes
    ):
        return [f"pytest does not collect {rel}::{name}: {listing[-500:]}"]
    return []


# --------------------------------------------------------------------- closures


def _strip_python(text: str) -> str:
    text = re.sub(r'(?s)("""|\'\'\').*?\1', lambda m: " " * len(m.group(0)), text)
    return re.sub(r"(?m)#[^\n]*", "", text)


@source_cache
def _rust_index(root_file: Path) -> dict[str, list[tuple[Path, RustItem]]]:
    index: dict[str, list[tuple[Path, RustItem]]] = {}
    for f in target_files(root_file):
        _, items = rust_items(f)
        for it in items:
            if it.kind != "mod":
                index.setdefault(it.name, []).append((f, it))
    # The workspace's dev-only utility crate moved fixture loading out of test
    # targets. Follow only explicitly imported public functions, and only when
    # the target really declares that dependency; unrelated helpers are not
    # evidence for a test that never calls them.
    root = target_root(root_file)
    if root:
        parts = root[0].relative_to(ROOT).parts
        manifest = (ROOT / "python/Cargo.toml" if parts[0] == "python"
                    else ROOT / "crates" / parts[1] / "Cargo.toml")
        data = parse_toml(_read(manifest))
        dependency = data.get("dev-dependencies", {}).get("antecedent-test-support", {})
        base = manifest.parent
        if isinstance(dependency, dict) and dependency.get("workspace"):
            dependency = (
                parse_toml(_read(ROOT / "Cargo.toml"))
                .get("workspace", {})
                .get("dependencies", {})
                .get("antecedent-test-support", {})
            )
            base = ROOT
        if isinstance(dependency, dict) and "path" in dependency:
            support = ROOT / "crates/antecedent-test-support/src/lib.rs"
            if (
                base / dependency["path"] / "src/lib.rs"
            ).resolve() == support.resolve() and support.is_file():
                masked, items = rust_items(support)
                public = {
                    it.name: it
                    for it in items
                    if it.kind == "fn"
                    and re.search(r"\bpub\s+(?:\#\[[^\]]+\]\s*)?$", masked.skeleton[: it.start])
                }
                for f in target_files(root_file):
                    for imported in re.findall(
                        r"\buse\s+antecedent_test_support::([^;]+);",
                        rust_items(f)[0].skeleton,
                    ):
                        for entry in imported.strip().strip("{}").split(","):
                            names = entry.strip().split(" as ")
                            original = names[0].strip()
                            if original in public:
                                index.setdefault(names[-1].strip(), []).append(
                                    (support, public[original])
                                )
    return index


# A reference to another item: a bare call or macro (`name(`, `name!`, `name::<`;
# never a method `.name(` or path `Type::name(`), a
# constant (`ALL_CAPS`), or a function passed as a value (`f(x, helper)`).
_REF = re.compile(
    r"(?<![.:\w])([A-Za-z_]\w*)\s*(?:\(|!|::<)|\b([A-Z][A-Z0-9_]{2,})\b|(?<=[(,])\s*([a-z_]\w*)\s*(?=[,)])"
)
_QUALIFIED_FN = re.compile(r"(?<![.:\w])([A-Za-z_]\w*)::([A-Za-z_]\w*)\s*\(")


@source_cache
def _declared_module_file(path: Path, name: str) -> Path | None:
    """Resolve one enabled module declared directly in `path` (including `#[path]`)."""
    masked, items = rust_items(path)
    blocks = [it for it in items if it.kind == "mod"]
    for match in _MOD_DECL.finditer(masked.skeleton):
        if match.group(1) != name:
            continue
        attrs = _attrs_before(masked.skeleton, masked.code, match.start())
        if _disabling_cfg(attrs):
            continue
        around = [b for b in blocks if b.body[0] < match.start() < b.body[1]]
        if around:
            continue
        declared_path = _rust_path_attribute(attrs)
        if declared_path is not None:
            candidate = (path.parent / declared_path).resolve()
            try:
                candidate.relative_to(ROOT.resolve())
            except ValueError:
                return None
            return candidate if candidate.is_file() else None
        if path.name in ("mod.rs", "lib.rs", "main.rs") or path.parent.name == "tests":
            base = path.parent
        else:
            base = path.with_suffix("")
        for candidate in (base / f"{name}.rs", base / name / "mod.rs"):
            if candidate.is_file():
                return candidate.resolve()
        return None
    return None


@source_cache
def _item_refs(path: Path, start: int) -> tuple[str, str, frozenset[str]]:
    """(code with comments removed, skeleton, referenced identifiers) of one item."""
    masked, items = rust_items(path)
    item = next(it for it in items if it.start == start)
    lo, hi = item.body
    refs = {name for groups in _REF.findall(masked.skeleton[lo:hi]) for name in groups if name}
    return masked.code[lo:hi], masked.skeleton[lo:hi], frozenset(refs)


def rust_closure(path: Path, name: str) -> str:
    """The test function's code plus every same-target item it reaches."""
    return _rust_closure_parts(path, name)[0]


@source_cache
def _rust_closure_parts(path: Path, name: str) -> tuple[str, str]:
    """(code, skeleton) of the closure; offsets agree, so a match in the code can be
    checked against the skeleton to tell code from string-literal contents."""
    path = path.resolve()
    root = target_root(path)
    root_file = root[0].resolve() if root else path
    index = _rust_index(root_file)
    live = frozenset(target_files(root_file))
    if path not in live:
        index = dict(index)
        for it in rust_items(path)[1]:
            if it.kind != "mod":
                index.setdefault(it.name, []).append((path, it))
    out, skel_out, seen = [], [], set()
    todo = [(ff, it) for ff, it in index.get(name, []) if ff == path]
    if not todo:
        # Direct query for a helper imported by this target.
        todo = list(index.get(name, ()))
    while todo:
        ff, it = todo.pop()
        key = (ff, it.start)
        if key in seen:
            continue
        seen.add(key)
        code, skel, refs = _item_refs(ff, it.start)
        out.append(code)
        skel_out.append(skel)
        for ref in refs:
            if ref != it.name:
                todo.extend(index.get(ref, ()))
        # A qualified call is normally a method or associated function, so it
        # is not followed by the unqualified identifier index above. Follow it
        # only when its prefix is a real module declaration in this file and
        # the module is part of the current Cargo target.
        for module_name, function_name in _QUALIFIED_FN.findall(skel):
            module_file = _declared_module_file(ff, module_name)
            if module_file is None or module_file not in live:
                continue
            module_masked, module_items = rust_items(module_file)
            module_blocks = [child for child in module_items if child.kind == "mod"]
            if _file_cfg_disabled(module_masked):
                continue
            todo.extend(
                (module_file, child)
                for child in module_items
                if child.kind == "fn"
                and child.name == function_name
                and not _disabling_cfg(child.attrs)
                and not any(block.body[0] < child.start < block.body[1] for block in module_blocks)
                and not any(
                    block.body[0] < child.start < block.body[1] and _disabling_cfg(block.attrs)
                    for block in module_blocks
                )
            )
    return "\n".join(out), "\n".join(skel_out)


@source_cache
def python_closure(path: Path, name: str) -> str:
    try:
        return _py_closure.closure_source(path, name)
    except SyntaxError:
        return ""


def closure(path: Path, name: str) -> str:
    path = path.resolve()
    return python_closure(path, name) if path.suffix == ".py" else rust_closure(path, name)


# ------------------------------------------------------------ fixture consumption


def _names_category(text: str, category: str) -> bool:
    """The closure builds `assurance/verification/conformance/<category>`: as one path, or by joining a
    `conformance` path with the quoted category (possibly one of several searched)."""
    if re.search(rf"assurance/verification/conformance/{re.escape(category)}(?![\w-])", text):
        return True
    return bool(
        re.search(r"conformance[\"'/)]", text)
        and re.search(rf"[\"']{re.escape(category)}[\"']", text)
    )


def names_fixture(path: Path, test_name: str, body: str, fixture: str) -> bool:
    """`assurance/verification/conformance/<category>/<name>` as a path in the closure, or the quoted
    `<name>` passed straight to a helper whose own closure names the category
    directory (`load_expected("aipw")` with `join("assurance/verification/conformance/estimate")`). A quoted
    name used any other way (an estimator id that happens to match) does not count."""
    parts = Path(fixture).parts
    if parts[:3] != ("assurance", "verification", "conformance") or len(parts) < 5:
        return False
    category, name = parts[3], parts[4]
    if name not in body:
        return False
    full = f"assurance/verification/conformance/{category}/{name}"
    if full in body and re.search(rf"{re.escape(full)}(?![\w-])", body):
        return True
    call = re.compile(r"([A-Za-z_]\w*)\s*\(\s*&?\Z")
    # The helper call must be code, not text inside another string literal.
    code = _rust_closure_parts(path.resolve(), test_name)[1] if path.suffix == ".rs" else body
    for m in re.finditer(rf"[\"']{re.escape(name)}[\"']", body):
        helper = call.search(code, max(0, m.start() - 80), m.start())
        if helper and _names_category(closure(path, helper.group(1)), category):
            return True
    # conformance_dir("category/name") joins a relative fixture path with the
    # shared conformance root. Require the called helper's actual closure to
    # build that root; the relative string alone proves nothing.
    for m in re.finditer(rf"[\"']{re.escape(category + '/' + name)}[\"']", body):
        helper = call.search(code, max(0, m.start() - 80), m.start())
        if helper and re.search(r"conformance[\"'/)]", closure(path, helper.group(1))):
            return True
    return False


@source_cache
def _markers(path: Path, name: str) -> tuple[bool, bool]:
    body = closure(path, name)
    return bool(PARSE_MARKERS.search(body)), bool(ASSERT_MARKERS.search(body))


def definite_vacuity_problems(body: str) -> list[str]:
    """Reject only provably trivial Rust assertions, not general semantic claims.

    Parsing a fixture and asserting `true` or `x == x` cannot demonstrate its
    truth. Other assertions still require verification review; this is not a
    general data-flow or independence proof.
    """
    masked = mask_rust(body)
    meaningful = False
    count = 0
    for match in re.finditer(r"\b(assert(?:_eq|_ne)?)!\s*\(", masked.skeleton):
        count += 1
        start = match.end()
        end = _match_bracket(masked.skeleton, start - 1)
        code, skeleton = masked.code[start:end], masked.skeleton[start:end]
        args = []
        depth = 0
        mark = 0
        for index, char in enumerate(skeleton):
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            elif char == "," and depth == 0:
                args.append(code[mark:index].strip())
                mark = index + 1
        args.append(code[mark:].strip())
        if match[1] == "assert":
            trivial = args[0] in {"true", "false"}
            equality = re.fullmatch(r"\s*([\w.]+)\s*==\s*([\w.]+)\s*", args[0])
            trivial = trivial or bool(equality and equality[1] == equality[2])
        else:
            trivial = len(args) >= 2 and args[0] == args[1] and bool(
                re.fullmatch(r'[\w.]+|"[^"\\]*"', args[0]))
        meaningful |= not trivial
    conditional_panic = re.search(r"\b(?:if|match)\b", masked.skeleton) and re.search(
        r"\bpanic!", masked.skeleton)
    return (["fixture is parsed but every assertion is a constant or self-comparison"]
            if count and not meaningful and not conditional_panic else [])


def consumption_problems(path: Path, name: str, fixture: str) -> list[str]:
    body = closure(path, name)
    parses, asserts = _markers(path, name)
    problems = []
    if not names_fixture(path, name, body, fixture):
        problems.append(f"{name} (with the helpers it calls) never names {fixture}")
    if not parses:
        problems.append(f"{name} (with the helpers it calls) parses no fixture")
    if not asserts:
        problems.append(f"{name} (with the helpers it calls) asserts nothing")
    if path.suffix == ".rs":
        problems.extend(definite_vacuity_problems(body))
    return problems


@source_cache
def _read(path: Path) -> str:
    return path.read_text(errors="ignore", encoding="utf-8")


@functools.cache
def _candidate_files() -> tuple[Path, ...]:
    # Globbed from the resolved root without resolving each file, so a symlinked
    # `python/` (a gate self-test overlay) stays inside the tree being checked.
    base = ROOT.resolve()
    files = [p for p in base.glob("crates/*/tests/**/*.rs")]
    files += [p for p in base.glob("crates/*/src/**/*.rs")]
    files += [p for p in base.glob("python/tests/**/test_*.py")]
    files += [p for p in base.glob("python/src/**/*.rs")]
    return tuple(p for p in files if "target" not in p.parts)


def _fixture_consumers(fixture: str, files: tuple[Path, ...]) -> Iterator[str]:
    """`file::test` for every executing test whose closure consumes `fixture`.

    Static: the test must be a compiled, non-ignored, non-cfg-disabled `#[test]`
    (or a collected pytest without a static skip); comments never count."""
    parts = Path(fixture).parts
    if len(parts) < 3:
        return
    name = parts[2]
    for f in files:
        raw = _read(f)
        if name not in raw:
            continue
        if f.suffix == ".py":
            text = _strip_python(raw)
            tests = re.findall(r"^(?:async\s+)?def\s+(test\w*)\s*\(", text, re.M)
            for t in tests:
                if static_python_test(f, t) or name not in closure(f, t):
                    continue
                if not consumption_problems(f, t, fixture):
                    yield f"{f.relative_to(ROOT.resolve())}::{t}"
            continue
        masked, items = rust_items(f)
        if name not in masked.code:
            continue
        for it in items:
            if it.kind != "fn" or not any(re.sub(r"\s+", "", a) == "#[test]" for a in it.attrs):
                continue
            if static_rust_test(f, it.name).problems or name not in closure(f, it.name):
                continue
            if not consumption_problems(f, it.name, fixture):
                yield f"{f.relative_to(ROOT.resolve())}::{it.name}"


def fixture_consumers(fixture: str) -> list[str]:
    return list(_fixture_consumers(fixture, _candidate_files()))


def fixture_has_consumer(fixture: str) -> bool:
    """Stop at the first verified consumer. Check namesake test files first."""
    name = Path(fixture).name
    files = sorted(_candidate_files(), key=lambda path: name not in path.stem)
    return next(_fixture_consumers(fixture, tuple(files)), None) is not None


# ------------------------------------------------------------------- matrix axes


def _snake(camel: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", camel).lower()


# Tokens whose presence in a test closure shows it builds the axis value. Queries
# are named by their type, facade constructor or functional variant.
QUERY_TOKENS: dict[str, list[str]] = {
    "AverageEffect": [r"AverageEffectQuery", r"\bate\(", r"binary_ate"],
    "ConditionalEffect": [r"ConditionalEffectQuery", r"CausalQuery::ConditionalEffect"],
    "ResponseCurve": [r"MeanCurve", r"ResponseCurve", r"response_curve", r"curve_query"],
    "InterventionResponse": [r"InterventionResponse", r"intervention_response", r"joint_query"],
    "InterventionalDistribution": [
        r"InterventionalDistribution",
        r"interventional_distribution",
        r"DistributionQuery",
    ],
    "MediationEffect": [r"MediationQuery", r"MediationEffect", r"CausalQuery::Mediation"],
    "NestedCounterfactualEffect": [
        r"NestedCounterfactualQuery",
        r"NestedCounterfactualEffect",
        r"CausalQuery::NestedCounterfactual",
    ],
    "PathSpecificEffect": [r"PathSpecific", r"path_specific"],
    "Counterfactual": [r"Counterfactual"],
    "AverageDerivative": [r"AverageDerivative"],
    "PointDerivative": [r"PointDerivative"],
    "DirectionalDerivative": [r"DirectionalDerivative"],
    "Elasticity": [r"\bElasticity\b", r"elasticity", r"DerivativeScale::LogLog"],
    "SemiElasticity": [
        r"SemiElasticity",
        r"semi_elasticity",
        r"DerivativeScale::Log(?:Treatment|Outcome)",
    ],
    "ResponseJacobian": [r"ResponseJacobian", r"Jacobian"],
    "PulseEffect": [
        r"TemporalEffectQuery::pulse",
        r"pulse_query",
        r"PulseEffect",
        r"TemporalPolicy::pulse",
    ],
    "SustainedEffect": [
        r"TemporalEffectQuery::sustained",
        r"SustainedEffect",
        r"TemporalPolicy::sustained",
    ],
    # A MediationQuery on a temporal graph (the graph-class check binds the class).
    "TemporalMediationEffect": [r"with_horizons", r"TemporalMediation", r"MediationQuery"],
    "TemporalConditionalPulse": [
        r"with_effect_modifiers",
        r"TemporalPolicy::pulse",
        r"TemporalConditionalPulse",
    ],
    "TemporalConditionalSustained": [
        r"TemporalPolicy::sustained",
        r"TemporalConditionalSustained",
    ],
    "AnomalyAttribution": [r"AnomalyAttribution", r"anomaly"],
    "ChangeAttribution": [r"ChangeAttribution", r"distribution_change", r"change_attribution"],
    "TransportQuery": [r"Transport"],
    "InterferenceQuery": [r"Interference"],
}
GRAPH_TOKENS: dict[str, list[str]] = {
    # A static graph posterior's atoms are DAGs.
    "Dag": [
        r"(?<![A-Za-z])Dag(?![A-Za-z])",
        r"\bdag\(",
        r"AcceptedGraph::dag",
        r"_dag\b",
        r"\bdag_",
        r"\.graph_posterior\(",
    ],
    "Admg": [r"Admg", r"admg"],
    "Cpdag": [r"(?<![A-Za-z])Cpdag(?![A-Za-z])", r"\bcpdag", r"AcceptedGraph::cpdag"],
    "Pag": [r"(?<![A-Za-z])Pag(?![A-Za-z])", r"\bpag", r"AcceptedGraph::pag", r"Mag"],
    "TemporalAdmg": [r"TemporalAdmg", r"temporal_admg"],
    "TemporalDag": [r"TemporalDag", r"temporal_dag", r"DbnPosterior", r"dbn"],
    "TemporalCpdag": [r"TemporalCpdag", r"temporal_cpdag"],
    "TemporalPag": [r"TemporalPag", r"temporal_pag"],
    "CoDetermined": [r"CoDetermined", r"codetermined", r"WithinTier"],
    "Unknown": [r"Unknown", r"unknown"],
}
STRUCTURE_TOKENS: dict[str, list[str]] = {
    "explicit": [r"\.graph\(", r"explicit", r"\.tiered_background\("],
    "accepted": [r"AcceptedGraph", r"accepted", r"accept\("],
    "graph_posterior": [
        r"graph_posterior",
        r"GraphPosterior",
        r"DbnPosterior",
        r"dag_posterior",
        r"discover_",
    ],
}
INFERENCE_TOKENS: dict[str, list[str]] = {
    "Bayesian": [r"Bayesian", r"bayes"],
    "Frequentist": [
        r"Frequentist",
        r"frequentist",
        r"bootstrap_replicates",
        r"se_analytic",
        r"\.estimate\b",
    ],
}
VALIDATION_TOKENS: dict[str, list[str]] = {
    "none": [r"RefuteSuite::None", r"\"none\"", r"refute\(suite\)", r"Validation::None"],
    "cheap": [r"RefuteSuite::Cheap", r"\"cheap\"", r"RefuteSuite::ALL"],
    "full": [r"RefuteSuite::Full", r"\"full\"", r"RefuteSuite::ALL"],
}


def axis_problems(body: str, row: dict) -> list[str]:
    tables = (
        ("query", QUERY_TOKENS),
        ("graph_class", GRAPH_TOKENS),
        ("structure", STRUCTURE_TOKENS),
        ("inference", INFERENCE_TOKENS),
        ("validation", VALIDATION_TOKENS),
    )
    problems = []
    for key, table in tables:
        value = row.get(key)
        tokens = table.get(value)
        if tokens is None:
            problems.append(f"no exercise tokens are defined for {key} {value!r}")
            continue
        if not any(re.search(tok, body) for tok in tokens):
            problems.append(f"never exercises {key} {value!r}")
    return problems


AXIS_KEYS = ("query", "graph_class", "structure", "inference", "validation")


def row_evidence_problems(row: dict) -> list[str]:
    """Why a supported row's `evidence_test` / `evidence_assertion` is not evidence for it.

    The cited test must be an executing test (Rust: listed by `cargo test -- --list`
    and not by `--list --ignored`; Python: collected by pytest with no static skip).
    When the row claims known truth, the cited function itself (with the helpers it
    calls) must name, parse and assert on its `known_truth_fixture`. It must build
    every axis value of the row."""
    test_rel, name = row.get("evidence_test"), row.get("evidence_assertion")
    path = ROOT / str(test_rel)
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return ["evidence_test must remain inside the repository"]
    if not path.is_file():
        return [f"evidence_test {test_rel!r} does not exist"]
    if path.suffix == ".rs":
        _, problems = resolve_rust_test(path, str(name))
    elif path.suffix == ".py":
        problems = resolve_python_test(path, str(name))
    else:
        return ["evidence_test must be Rust or Python test code"]
    problems = [f"evidence_assertion {name!r} in {test_rel}: {p}" for p in problems]
    if problems:
        return problems
    fixture = row.get("known_truth_fixture")
    problems += fixture_kind_problems(ROOT, row)
    if row.get("evidence_kind") in KNOWN_TRUTH_KINDS and isinstance(fixture, str):
        problems += consumption_problems(path.resolve(), str(name), fixture)
    if all(isinstance(row.get(k), str) for k in AXIS_KEYS):
        problems += [f"{name} {p}" for p in axis_problems(closure(path, str(name)), row)]
    return problems


# ------------------------------------------------------------ checked execution


_BUILDER = r"(?:[A-Za-z_][A-Za-z0-9_]*)?builder[A-Za-z0-9_]*"
_BUILDER_DISCARDS = (
    re.compile(rf"\bdrop\s*\(\s*{_BUILDER}\s*\)", re.I),
    re.compile(rf"\bdel\s+{_BUILDER}\b", re.I),
    re.compile(rf"\b{_BUILDER}\s*=\s*None\b", re.I),
)
_EXECUTES = re.compile(
    r"\b(?:execute|estimate(?:_[A-Za-z0-9_]+)?|interval|refresh_series|run|evaluate_exact)\s*\("
)
_INSPECTS_PLAN = re.compile(
    r"\b(?:program|plan|lowering)\b"
    r"|\.retained_operation\s*\("
    r"|\.logical_plan\b"
    r"|\.checked_(?:temporal_response_info|temporal_mediation_info|bayesian_basis_cate_query)\b",
    re.I,
)


def checked_execution_body_problems(body: str, assertion: str) -> list[str]:
    """Why `body` (a test with the helpers it calls) is not checked-execution evidence.

    Checked execution runs a supported route from its retained checked operation
    with no builder alive: the test discards its builder (`drop(builder…)`,
    `del builder`, `builder = None`), executes the prepared plan (`execute`,
    `estimate…`, `interval`, `refresh_series`, `run`, `evaluate_exact`), and inspects the
    retained program or plan."""
    if not any(pattern.search(body) for pattern in _BUILDER_DISCARDS):
        return [
            f"evidence assertion {assertion!r} does not explicitly discard its builder before execution"
        ]
    if not _EXECUTES.search(body):
        return [f"evidence assertion {assertion!r} does not execute the prepared plan"]
    if not _INSPECTS_PLAN.search(body):
        return [f"evidence assertion {assertion!r} does not inspect a retained program or plan"]
    return []


def checked_execution_citation_problems(test_rel: str, assertion: str) -> list[str]:
    """The cited test resolves as an executing test and its body proves checked execution.

    Python citations are checked statically here (no pytest collection per
    citation); running the cited node in the test lane proves collection."""
    path = ROOT / str(test_rel)
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return ["test must remain inside the repository"]
    if not path.is_file():
        return [f"test {test_rel!r} does not exist"]
    if path.suffix == ".py":
        problems = static_python_test(path, assertion)
    elif path.suffix == ".rs":
        _, problems = resolve_rust_test(path, assertion)
    else:
        return ["test must be Rust or Python test code"]
    if problems:
        return [f"evidence assertion {assertion!r} is not an executing test: {p}" for p in problems]
    body = (
        _rust_closure_parts(path.resolve(), assertion)[1]
        if path.suffix == ".rs"
        else closure(path, assertion)
    )
    return checked_execution_body_problems(body, assertion)


def checked_execution_problems(row: dict) -> list[str]:
    """Why a supported row's `checked_execution` does not cover its `estimators`.

    One entry per supported estimator, in the same set as `estimators` with no
    duplicates; each entry names the executing test that drops its builder,
    executes the retained plan for that estimator, and inspects it."""
    estimators = row.get("estimators")
    entries = row.get("checked_execution")
    if not isinstance(estimators, list) or not estimators:
        return ["checked_execution requires a non-empty estimators list"]
    if not isinstance(entries, list) or not entries:
        return ["checked_execution is required: one entry per supported estimator"]
    problems: list[str] = []
    named: list[str] = []
    for i, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            problems.append(f"checked_execution entry #{i} must be an inline table")
            continue
        estimator, test_rel, assertion = (
            entry.get("estimator"),
            entry.get("test"),
            entry.get("assertion"),
        )
        if not all(isinstance(v, str) and v.strip() for v in (estimator, test_rel, assertion)):
            problems.append(f"checked_execution entry #{i} needs estimator, test and assertion")
            continue
        named.append(estimator)
        problems += [
            f"checked_execution[{estimator}] {p}"
            for p in checked_execution_citation_problems(test_rel, assertion)
        ]
    if len(named) != len(set(named)):
        problems.append("checked_execution names an estimator twice")
    if set(named) != set(estimators):
        problems.append(
            f"checked_execution estimators {sorted(set(named))} != supported estimators {sorted(set(estimators))}"
        )
    return problems


def main(argv: list[str]) -> int:
    if argv[:1] == ["rows"] and len(argv) == 2:
        failed = 0
        for i, row in enumerate(
            load_toml(Path(argv[1])).get("cell", []), 1
        ):
            problems = row_evidence_problems(row)
            if "checked_execution" in row:
                problems += checked_execution_problems(row)
            for problem in problems:
                failed += 1
                print(f"cell #{i}: {problem}")
        return 1 if failed else 0
    if argv[:1] == ["consumers"] and len(argv) == 2:
        for c in fixture_consumers(argv[1]):
            print(c)
        return 0
    if argv[:1] == ["closure"] and len(argv) == 3:
        print(closure(ROOT / argv[1], argv[2]))
        return 0
    if argv[:1] == ["static"] and len(argv) == 3:
        path = ROOT / argv[1]
        problems = (
            static_python_test(path, argv[2])
            if path.suffix == ".py"
            else static_rust_test(path, argv[2]).problems
        )
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
