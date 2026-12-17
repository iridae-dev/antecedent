#!/usr/bin/env python3
"""Lay out the integration-test binaries of every crate.

Every file under `crates/*/tests/*.rs` is either its own test binary or a module of a
suite aggregator that includes it in place with `#[path]`, so file paths cited by
registries do not move. The layout follows from what each file holds:

* A file holding an assurance test (a derived or registered verification assertion or a
  measurement test the generated nextest default-filter excludes, or a test ignored as
  measurement, verification or timing work) stays in the binary that compiles it now:
  verification and measurement records pin its tests as `binary::module::name`. An
  assurance file no binary compiles yet becomes its own binary.
* An assurance file stays one: a file other than `<stem>_engineering.rs` that a `suite_NN`
  binary compiles now keeps that binary, whether or not a record or the evidence trace
  currently names its tests. The layout is what says a file is an assurance file, and
  `verification_tests.py` derives no verification test from a file a `suite_engineering_NN`
  binary compiles, whatever it declares, so a test changes lane by moving between an
  assurance file and its `<stem>_engineering.rs` sibling.
* A file with a `[[test]]` entry of its own keeps that binary only when the binary is
  pinned (`pinned_binary`): a script, workflow or instruction names it with `--test`, or a
  record, registry or nextest filter cites one of its tests as `<binary>::<module>::<test>`
  or `binary(=<binary>)`. Citations by file path (`crates/<crate>/tests/<stem>.rs`) are
  not pins: the paths do not move. An own entry nothing pins is only history of how the
  file was compiled, so the file is folded like any other engineering file.
* `suite_NN` binaries keep only the assurance files they already hold.
* A file named `<stem>_engineering.rs` is engineering, whatever its tests declare or the
  filter excludes: engineering tests are never verification tests
  (`verification_tests.py`), and `evidence_audit.py rust-engineering-filter` fails when the
  filter would exclude one.
* Every other file is engineering. Files a script names with `--test`, binaries with
  `harness = false`, files installing a global allocator and files whose modules name
  `crate::` stay their own binaries; the rest are folded, in name order, into
  `ENGINEERING_SUITES[crate]` binaries `suite_engineering_NN` of nearly equal file counts.
  Nextest runs each test in its own process, so process-wide state (statics,
  environment variables) does not force a file into a binary of its own.

The engineering lane then builds only engineering binaries
(`evidence_audit.py rust-engineering-targets`), and no engineering binary compiles an
assurance test.

`--write` rewrites the suite aggregators, `tests/suite_map.txt`, the `[[test]]` targets
of each `Cargo.toml`, and the `cargo_target`/`suite_map_line` of every row of
`engineering/test_registry.toml`, adding a row for a test file that has none.

    python3 scripts/consolidate_tests.py            # report only
    python3 scripts/consolidate_tests.py --write    # rewrite the layout
    python3 scripts/consolidate_tests.py --check    # fail when the layout has drifted
"""

from __future__ import annotations

import functools
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

# Engineering suite binaries per crate; a crate not listed gets one. More binaries
# shorten the longest compile and link; fewer cut the per-binary link of the crate graph.
ENGINEERING_SUITES = {
    "antecedent": 12,
    "antecedent-estimate": 4,
    "antecedent-design": 3,
    "antecedent-model": 2,
    "antecedent-stats": 2,
}
ENGINEERING_PREFIX = "suite_engineering_"
ENGINEERING_SUFFIX = "_engineering"
ASSURANCE_IGNORE = {"measurement", "verification", "timing"}
REGISTRY = ROOT / "engineering" / "test_registry.toml"
TEST_ATTR = re.compile(r"#\[\s*(?:tokio\s*::\s*)?test\s*(?:\(|\])")
IGNORE_REASON = re.compile(r'#\[\s*ignore\s*=\s*"((?:[^"\\]|\\.)*)"\s*\]', re.S)
# A file that installs its own global allocator (allocation counting) needs a binary of its own.
OWN_BINARY = re.compile(r"#\[global_allocator\]")
PATH_INCLUDE = re.compile(r'((?:[ \t]*#\[[^\]]*\][ \t]*\n)*)[ \t]*#\[path\s*=\s*"([^"]+)"\]\s*\n\s*mod\s+(\w+)\s*;')


# Where a test binary is named by something that runs or reads it. Instructions
# (markdown) are read only for `--test`; everything else is read for every pin form.
PIN_ROOTS = ("assurance", "engineering", "release", "contract", "scripts", ".config", ".github", "benchmarks", "tools")
PIN_SUFFIXES = {".toml", ".json", ".yml", ".yaml", ".sh", ".py", ".txt"}
# Generated listings that name every binary or only restate paths and digests.
PIN_SKIP = (
    "engineering/test_registry.toml",
    "assurance/evidence_objects/",
    "scripts/consolidate_tests.py",
)
INSTRUCTION_ROOTS = ("docs", "assurance")


@functools.cache
def pin_texts() -> tuple[tuple[str, str], ...]:
    """(repo path, text) of every file that selects or cites a test binary by name."""
    found = []
    for root in PIN_ROOTS:
        base = ROOT / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if not path.is_file() or path.suffix not in PIN_SUFFIXES or "/target/" in rel:
                continue
            if any(rel == skip or rel.startswith(skip) for skip in PIN_SKIP):
                continue
            found.append((rel, path.read_text(encoding="utf-8", errors="ignore")))
    return tuple(found)


@functools.cache
def instruction_texts() -> tuple[str, ...]:
    """Markdown that tells a reader to run `cargo test --test <binary>`."""
    out = []
    for root in INSTRUCTION_ROOTS:
        base = ROOT / root
        if base.is_dir():
            out += [p.read_text(encoding="utf-8", errors="ignore") for p in sorted(base.rglob("*.md"))]
    return tuple(out)


def named_by_scripts() -> set[str]:
    """Test targets that a script, workflow or instruction selects by name (`--test <name>`
    or a (crate, target) pair)."""
    names: set[str] = set()
    for rel, text in pin_texts():
        if not rel.startswith(("scripts/", ".github/")):
            continue
        names.update(re.findall(r"--test\s+([A-Za-z0-9_]+)", text))
        names.update(re.findall(r"""["']--test["'],\s*["']([A-Za-z0-9_]+)["']""", text))
        # (crate, target) pairs a registry runs as `cargo test -p <crate> --test <target>`
        names.update(re.findall(r'\("antecedent[a-z-]*",\s*"([A-Za-z0-9_]+)"\)', text))
    for text in instruction_texts():
        names.update(re.findall(r"--test\s+([A-Za-z0-9_]+)", text))
    return names


NAMED = re.compile(
    r"""--test[ =\"',]+(\w+)|binary\(\s*=?\s*(\w+)\s*\)|cargo_target[\"']?\s*[=:]\s*[\"'](\w+)[\"']"""
)
TEST_ID = re.compile(r"(?<![\w/.:-])(\w+)::((?:\w+::)*\w+)")


@functools.cache
def pin_index() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """One pass over every pin file: (binary -> first file naming it as a binary, binary ->
    {last segment of a `binary::path::to::item` id -> first file citing it})."""
    named: dict[str, str] = {}
    ids: dict[str, dict[str, str]] = {}
    for rel, text in pin_texts():
        if "--test" in text or "binary(" in text or "cargo_target" in text:
            for match in NAMED.finditer(text):
                named.setdefault(next(g for g in match.groups() if g), rel)
        if "::" in text:
            for binary, path in TEST_ID.findall(text):
                ids.setdefault(binary, {}).setdefault(path.rsplit("::", 1)[-1], rel)
    for text in instruction_texts():
        for match in NAMED.finditer(text):
            named.setdefault(next(g for g in match.groups() if g), "instructions")
    return named, ids


def pinned_binary(name: str, test_fns: set[str]) -> str | None:
    """The first file that pins the test binary `name`, else None.

    Derived, not listed. A binary is pinned when a record, registry, nextest filter or
    script names it as a binary: `--test <name>`, `binary(=<name>)`, a `cargo_target`
    field, or a test id `<name>::<module path>::<test>` whose last segment is a test
    function of the binary (a bare `<name>::` is also a module path of the crate, which
    pins nothing). Citations by file path do not pin: the files do not move."""
    named, ids = pin_index()
    if name in named:
        return named[name]
    cited = ids.get(name, {})
    return next((cited[fn] for fn in sorted(test_fns) if fn in cited), None)


def is_suite(name: str) -> bool:
    return name.startswith("suite_")


@dataclass
class Target:
    name: str
    path: str  # crate-relative
    meta: dict


@dataclass
class Crate:
    directory: Path
    package: str
    manifest_text: str
    targets: dict[str, Target] = field(default_factory=dict)
    # stem -> [(suite name, attribute lines on its mod declaration)]
    suite_members: dict[str, list[tuple[str, str]]] = field(default_factory=dict)


def load_crate(directory: Path) -> Crate | None:
    if not (directory / "tests").is_dir() or not list((directory / "tests").glob("*.rs")):
        return None
    text = (directory / "Cargo.toml").read_text(encoding="utf-8")
    manifest = tomllib.loads(text)
    crate = Crate(directory, manifest["package"]["name"], text)
    for entry in manifest.get("test", []):
        path = entry.get("path", f"tests/{entry['name']}.rs")
        crate.targets[entry["name"]] = Target(entry["name"], path, entry)
    if manifest["package"].get("autotests", True):
        declared = {t.path for t in crate.targets.values()}
        for path in sorted((directory / "tests").glob("*.rs")):
            rel = f"tests/{path.name}"
            if rel not in declared:
                crate.targets[path.stem] = Target(path.stem, rel, {"name": path.stem, "path": rel})
    for target in crate.targets.values():
        suite = directory / target.path
        if not is_suite(target.name) or not suite.is_file():
            continue
        for match in PATH_INCLUDE.finditer(suite.read_text(encoding="utf-8")):
            attrs, rel, _module = match.groups()
            crate.suite_members.setdefault(Path(rel).stem, []).append((target.name, attrs.strip()))
    return crate


def segments(text: str) -> list[str]:
    """The manifest split before every table header; comments directly above a header go with it."""
    lines = text.splitlines(keepends=True)
    starts = [0]
    for i, line in enumerate(lines):
        if i and line.startswith("["):
            j = i
            while j > starts[-1] and lines[j - 1].lstrip().startswith("#"):
                j -= 1
            starts.append(j)
    starts.append(len(lines))
    return ["".join(lines[a:b]) for a, b in zip(starts, starts[1:], strict=False) if b > a]


def test_names(text: str) -> list[str]:
    out = []
    for segment in segments(text):
        if segment.lstrip("#\n").lstrip().startswith("[[test]]") or "\n[[test]]" in "\n" + segment:
            name = re.search(r'(?m)^name\s*=\s*"([^"]+)"', segment)
            out.append(name.group(1) if name else "")
    return out


def is_test_segment(segment: str) -> bool:
    return any(line.startswith("[[test]]") for line in segment.splitlines())


def holds_assurance(crate: Crate, path: Path, excluded: dict) -> bool:
    """True when the file holds a derived verification test, a test the default-filter
    excludes in a binary compiling it now, or a test ignored as measurement, verification or
    timing work."""
    from check_ignored_tests import rule_class
    from test_evidence import libtest_name, rust_items

    if path.resolve().relative_to(ROOT.resolve()).as_posix() in derived_verification_files():
        return True
    text = path.read_text(encoding="utf-8")
    for reason in IGNORE_REASON.findall(text):
        if rule_class(re.sub(r"\s+", " ", reason)) in ASSURANCE_IGNORE:
            return True
    _masked, items = rust_items(path)
    tests = [it for it in items if it.kind == "fn" and any(TEST_ATTR.match(re.sub(r"\s+", "", a)) for a in it.attrs)]
    for target in current_targets(crate, path.stem):
        patterns = excluded.get((crate.package, target.name), [])
        root = crate.directory / target.path
        for item in tests if patterns else ():
            try:
                name = libtest_name(path, item.name, root)
            except ValueError:
                continue
            if any(p.fullmatch(name) for p in patterns):
                return True
    return False


@functools.cache
def derived_verification_files() -> frozenset[str]:
    """The files holding a derived verification test (`verification_tests.py`)."""
    import verification_tests

    return frozenset(row["evidence_test"] for row in verification_tests.load(ROOT))


def current_targets(crate: Crate, stem: str) -> list[Target]:
    found = [t for t in crate.targets.values() if t.path == f"tests/{stem}.rs" and not is_suite(t.name)]
    found += [crate.targets[s] for s, _ in crate.suite_members.get(stem, []) if s in crate.targets]
    return found


def names_crate_root(crate: Crate, path: Path) -> bool:
    """True when the file or a module it compiles names `crate::`: inside a suite that is
    the suite, not this file."""
    from test_evidence import source_masked, target_modules

    boundary = crate.directory.parent.parent.resolve()
    return any(
        re.search(r"\bcrate::", source_masked(module).skeleton)
        for module in target_modules(path.resolve(), boundary)
    )


def included_elsewhere(crate: Crate) -> set[Path]:
    """Top-level test files that another non-suite test file compiles as one of its modules."""
    from test_evidence import target_modules

    tests = crate.directory / "tests"
    top = {p.resolve() for p in tests.glob("*.rs")}
    found: set[Path] = set()
    for path in sorted(tests.glob("*.rs")):
        if is_suite(path.stem):
            continue
        for module in target_modules(path.resolve(), crate.directory.parent.parent.resolve()):
            if module != path.resolve() and module in top:
                found.add(module)
    return found


@dataclass
class Layout:
    crate: Crate
    standalone: list[Target]
    assurance_suites: dict[str, list[str]]  # suite -> stems
    engineering_suites: dict[str, list[str]]
    attrs: dict[str, str]  # stem -> attribute lines on its mod declaration


def feature_cfg(features: list[str]) -> str:
    if not features:
        return ""
    parts = [f'feature = "{f}"' for f in features]
    return f"#[cfg({parts[0]})]" if len(parts) == 1 else f"#[cfg(all({', '.join(parts)}))]"


def own_target(crate: Crate, stem: str) -> Target | None:
    own = [t for t in crate.targets.values() if t.path == f"tests/{stem}.rs" and not is_suite(t.name)]
    return own[0] if own else None


def declaration_attrs(crate: Crate, stem: str) -> str:
    """What a suite puts on the mod declaration of `stem`: its former binary's required
    features, or the attributes a suite declared it with."""
    own = own_target(crate, stem)
    if own is not None:
        return feature_cfg(own.meta.get("required-features", []))
    suites = crate.suite_members.get(stem, [])
    return suites[0][1] if suites else ""


def is_pinned(own: Target, path: Path) -> bool:
    """True when something outside the test file pins its own binary (`pinned_binary`)."""
    from test_evidence import rust_items

    if own.name not in pin_index()[0] and own.name not in pin_index()[1]:
        return False
    key = path.as_posix()
    if key not in _pinned:
        _masked, items = rust_items(path)
        _pinned[key] = pinned_binary(own.name, {it.name for it in items if it.kind == "fn"}) is not None
    return _pinned[key]


_pinned: dict[str, bool] = {}


def plan(crate: Crate, excluded: dict, named: set[str]) -> Layout:
    tests = crate.directory / "tests"
    helpers = included_elsewhere(crate)
    standalone: list[Target] = []
    assurance: dict[str, list[str]] = {}
    engineering: list[Path] = []
    attrs: dict[str, str] = {}
    for path in sorted(tests.glob("*.rs")):
        stem = path.stem
        if is_suite(stem) or path.resolve() in helpers:
            continue
        own = own_target(crate, stem)
        suites = crate.suite_members.get(stem, [])
        text = path.read_text(encoding="utf-8")
        if not TEST_ATTR.search(text) and own is None and not suites:
            continue
        if own is not None and (own.meta.get("harness") is False or own.name in named):
            standalone.append(own)
        elif OWN_BINARY.search(text) or names_crate_root(crate, path):
            rel = f"tests/{path.name}"
            standalone.append(own or Target(stem, rel, {"name": stem, "path": rel}))
        elif not stem.endswith(ENGINEERING_SUFFIX) and (
            (own is not None and is_pinned(own, path))
            or (suites and not suites[0][0].startswith(ENGINEERING_PREFIX))
            or holds_assurance(crate, path, excluded)
        ):
            if own is not None and is_pinned(own, path):
                standalone.append(own)
            elif suites and not suites[0][0].startswith(ENGINEERING_PREFIX):
                assurance.setdefault(suites[0][0], []).append(stem)
                attrs[stem] = suites[0][1]
            elif own is not None:
                standalone.append(own)  # holds an assurance test: keeps the binary that compiles it
            else:
                # No binary compiles it as assurance yet (an engineering suite never holds an
                # assurance test): it becomes its own binary.
                rel = f"tests/{path.name}"
                standalone.append(Target(stem, rel, {"name": stem, "path": rel}))
        else:
            engineering.append(path)
            attrs[stem] = declaration_attrs(crate, stem)
            origin = stem.removesuffix("_engineering")
            if not attrs[stem] and origin != stem and (tests / f"{origin}.rs").is_file():
                attrs[stem] = declaration_attrs(crate, origin)
    count = min(ENGINEERING_SUITES.get(crate.package, 1), max(len(engineering), 1))
    groups = partition(engineering, count) if engineering else []
    names = [f"{ENGINEERING_PREFIX}{i + 1:02d}" for i in range(len(groups))]
    engineering_suites = {name: [p.stem for p in group] for name, group in zip(names, groups, strict=True)}
    order = {name: i for i, name in enumerate(crate.targets)}
    standalone.sort(key=lambda t: order.get(t.name, len(order)))
    assurance = dict(sorted(assurance.items()))
    return Layout(crate, standalone, assurance, engineering_suites, attrs)


def partition(files: list[Path], count: int) -> list[list[Path]]:
    """Name-ordered files cut into `count` contiguous groups of nearly equal size.

    Group sizes depend only on the number of files, so editing a file never moves
    another one between binaries."""
    size, extra = divmod(len(files), count)
    groups, start = [], 0
    for index in range(count):
        end = start + size + (1 if index < extra else 0)
        groups.append(files[start:end])
        start = end
    return [g for g in groups if g]


def render_suite(stems: list[str], attrs: dict[str, str], engineering: bool) -> str:
    kind = "Engineering integration tests" if engineering else "Consolidated integration tests"
    lines = [
        f"//! {kind}: one binary for this group of files, each",
        "//! included in place so its path, helpers and registry citations are unchanged.",
        "//! Laid out by `scripts/consolidate_tests.py`.",
        '#![allow(clippy::all, reason = "each included file carries its own lint scope")]',
        "// consolidated-suite",
        "",
    ]
    for stem in stems:
        if attrs.get(stem):
            lines.extend(line.strip() for line in attrs[stem].splitlines())
        lines.append(f'#[path = "{stem}.rs"]')
        lines.append(f"mod {stem};")
    return "\n".join(lines) + "\n"


def wanted_suites(layout: Layout) -> dict[str, str]:
    out = {name: render_suite(stems, layout.attrs, False) for name, stems in layout.assurance_suites.items()}
    out.update({name: render_suite(stems, layout.attrs, True) for name, stems in layout.engineering_suites.items()})
    return out


def new_manifest(layout: Layout) -> str:
    crate = layout.crate
    keep = {t.name for t in layout.standalone} | set(layout.assurance_suites)
    out = []
    for segment in segments(crate.manifest_text):
        if is_test_segment(segment):
            name = re.search(r'(?m)^name\s*=\s*"([^"]+)"', segment)
            if not (name and name.group(1) in keep):
                continue
        out.append(segment)
    text = "".join(out)
    if not re.search(r"(?m)^autotests\s*=", text):
        head, _, rest = text.partition("\n[")
        text = head.rstrip("\n") + "\nautotests = false\n\n[" + rest
    declared = {
        re.search(r'(?m)^name\s*=\s*"([^"]+)"', s).group(1)
        for s in segments(text) if is_test_segment(s)
    }
    additions = [
        f'[[test]]\nname = "{t.name}"\npath = "{t.path}"\n' for t in layout.standalone if t.name not in declared
    ]
    additions += [
        f'[[test]]\nname = "{name}"\npath = "tests/{name}.rs"\n'
        for name in [*layout.assurance_suites, *layout.engineering_suites] if name not in declared
    ]
    text = text.rstrip("\n") + "\n"
    return text + ("\n" + "\n".join(additions) if additions else "")


def suite_map_text(layout: Layout) -> str:
    rows = {**layout.assurance_suites, **layout.engineering_suites}
    return "".join(f"{name}: {', '.join(stems)}\n" for name, stems in rows.items())


def write_layout(layout: Layout) -> None:
    tests = layout.crate.directory / "tests"
    wanted = wanted_suites(layout)
    for name, text in wanted.items():
        (tests / f"{name}.rs").write_text(text, encoding="utf-8")
    for path in tests.glob("suite_*.rs"):
        if path.stem not in wanted:
            path.unlink()
    mapping = tests / "suite_map.txt"
    if wanted:
        mapping.write_text(suite_map_text(layout), encoding="utf-8")
    elif mapping.is_file():
        mapping.unlink()
    (layout.crate.directory / "Cargo.toml").write_text(new_manifest(layout), encoding="utf-8")


def layout_drift(layout: Layout) -> list[str]:
    tests = layout.crate.directory / "tests"
    wanted = wanted_suites(layout)
    drift = [
        f"{tests / name}.rs" for name, text in wanted.items()
        if not (tests / f"{name}.rs").is_file() or (tests / f"{name}.rs").read_text(encoding="utf-8") != text
    ]
    drift += [str(p) for p in tests.glob("suite_*.rs") if p.stem not in wanted]
    mapping = tests / "suite_map.txt"
    if wanted and (not mapping.is_file() or mapping.read_text(encoding="utf-8") != suite_map_text(layout)):
        drift.append(str(mapping))
    if layout.crate.manifest_text != new_manifest(layout):
        drift.append(str(layout.crate.directory / "Cargo.toml"))
    return [str(Path(d).relative_to(ROOT)) for d in drift]


def registry_text(text: str) -> str:
    """The registry with every crate test row pinned to the binary that compiles its file now,
    and a row for each test file that has none."""
    from check_test_registry import compiled_by, suite_map

    maps: dict[str, tuple[dict, dict]] = {}

    def where(crate: str, rel: str) -> tuple[str, str | None] | None:
        directory = ROOT / "crates" / crate
        if crate not in maps:
            manifest = tomllib.loads((directory / "Cargo.toml").read_text(encoding="utf-8"))
            consolidated = manifest["package"].get("autotests", True) is False
            maps[crate] = (compiled_by(directory, manifest), suite_map(directory)) if consolidated else ({}, {})
        how, lines = maps[crate]
        if rel not in how:
            return None
        target, kind = how[rel]
        return target, (lines[target][0] if kind == "suite" and target in lines else None)

    out = []
    registered = set()
    for block in re.split(r"(?m)^(?=\[\[test\]\]\s*$)", text):
        crate = re.search(r'(?m)^crate\s*=\s*"([^"]+)"', block)
        path = re.search(r'(?m)^path\s*=\s*"([^"]+)"', block)
        if path:
            registered.add(path.group(1))
        prefix = f"crates/{crate.group(1)}/" if crate else ""
        if not (block.startswith("[[test]]") and crate and path and path.group(1).startswith(prefix + "tests/")):
            out.append(block)
            continue
        found = where(crate.group(1), path.group(1)[len(prefix):])
        if found is None:
            out.append(block)
            continue
        target, line = found
        block = re.sub(r'(?m)^cargo_target\s*=\s*"[^"]*"', f'cargo_target = "{target}"', block)
        block = re.sub(r'(?m)^suite_map_line\s*=\s*"[^"]*"\n', "", block)
        if line is not None:
            block = re.sub(
                r'(?m)^(cargo_target\s*=\s*"[^"]*"\n)', lambda m, line=line: m.group(1) + f'suite_map_line = "{line}"\n', block, count=1
            )
        out.append(block)
    text = "".join(out)
    ids = set(re.findall(r'(?m)^id\s*=\s*"([^"]+)"', text))
    additions = []
    for path in sorted(ROOT.glob("crates/*/tests/*.rs")):
        rel = path.relative_to(ROOT).as_posix()
        if rel in registered or is_suite(path.stem) or not TEST_ATTR.search(path.read_text(encoding="utf-8")):
            continue
        crate = path.parent.parent.name
        found = where(crate, f"tests/{path.name}")
        if found is None:
            continue
        target, line = found
        entry_id = f"{crate}-{path.stem}".replace("_", "-")
        while entry_id in ids:
            entry_id += "-file"
        ids.add(entry_id)
        row = f'[[test]]\nid = "{entry_id}"\ncrate = "{crate}"\ncargo_target = "{target}"\n'
        if line is not None:
            row += f'suite_map_line = "{line}"\n'
        additions.append(row + f'path = "{rel}"\ngates = ["inventory"]\n')
    if additions:
        text = text.rstrip("\n") + "\n\n" + "\n".join(additions)
    return text


def main() -> int:
    import evidence_audit

    write = "--write" in sys.argv
    check = "--check" in sys.argv
    excluded = evidence_audit.default_filter_exclusions(ROOT)
    named = named_by_scripts()
    layouts = []
    for directory in sorted((ROOT / "crates").iterdir()):
        crate = load_crate(directory)
        if crate is None:
            continue
        layout = plan(crate, excluded, named)
        layouts.append(layout)
        if not check:
            after = len(layout.standalone) + len(layout.assurance_suites) + len(layout.engineering_suites)
            print(
                f"{crate.package:28} {len(crate.targets):4} binaries -> {after:3} "
                f"(own {len(layout.standalone)}, assurance suites {len(layout.assurance_suites)}, "
                f"engineering suites {len(layout.engineering_suites)})"
            )
    if check:
        drift = [d for layout in layouts for d in layout_drift(layout)]
        registry = REGISTRY.read_text(encoding="utf-8")
        if registry != registry_text(registry):
            drift.append(str(REGISTRY.relative_to(ROOT)))
        if drift:
            print("test layout drifted; run python3 scripts/consolidate_tests.py --write:\n  " + "\n  ".join(drift))
            return 1
        print("test layout is current")
        return 0
    if write:
        for layout in layouts:
            write_layout(layout)
        REGISTRY.write_text(registry_text(REGISTRY.read_text(encoding="utf-8")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
