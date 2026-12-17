"""Repository root and UTF-8 text IO for scripts.

``Path.read_text()`` and ``Path.write_text()`` follow the process locale, and
``write_text`` translates ``\\n`` to ``os.linesep``. Windows cp1252 cannot
round-trip the support-matrix times sign. Go through these helpers (or pass
``encoding="utf-8"``) when a script reads or writes repository text.
"""

from __future__ import annotations

import pickle
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from _source_cache import frozen, sorted_glob  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# The workspace feature set the Rust tests build with (`workspace=` in scripts/test.sh);
# the verification run uses the same set so a recorded pass means the same thing.
WORKSPACE_TEST_FEATURES = (
    "antecedent/development",
    "antecedent/measurement-internal",
    "antecedent-identify/test-util",
    "antecedent-io/measurement-internal",
    "antecedent-validate/measurement-internal",
)


_IMPORT_PATHS = (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
)


def install_import_paths() -> None:
    """Make the assurance workstreams importable beside ``scripts/``."""
    for relative in _IMPORT_PATHS:
        entry = str(REPO_ROOT / relative)
        if entry not in sys.path:
            sys.path.append(entry)


def ensure_scripts_on_path() -> None:
    """Make sibling scripts and the assurance workstreams importable.

    ``python3 scripts/foo.py`` already puts ``scripts/`` on ``sys.path``. An
    import of that module from another directory does not.
    """
    install_import_paths()


def read_text(path: Path | str, *, errors: str = "strict") -> str:
    return Path(path).read_text(encoding="utf-8", errors=errors)


def write_text(path: Path | str, data: str) -> int:
    return Path(path).write_text(data, encoding="utf-8", newline="\n")


_FILE_TEXTS: dict[str, tuple[tuple[int, int, int], str]] = {}


def read_text_stamped(path: Path | str) -> str:
    """UTF-8 text of a file, re-read only when its mtime, size or inode changes."""
    path = Path(path)
    info = path.stat()
    stamp = info.st_mtime_ns, info.st_size, info.st_ino
    key = str(path)
    saved = _FILE_TEXTS.get(key)
    if saved is None or saved[0] != stamp:
        saved = _FILE_TEXTS[key] = stamp, read_text(path)
    return saved[1]


_TOML_PARSES: dict[str, bytes] = {}


def parse_toml(text: str) -> dict[str, Any]:
    """``tomllib.loads`` memoized by content for the life of the process.

    Tooling parses the same large manifests and ledgers hundreds of times in one
    run. The key is the text itself, so an edited file never sees a stale parse.
    Each caller gets a fresh copy (rebuilt from a pickle), so one that mutates
    its result cannot corrupt another's.
    """
    saved = _TOML_PARSES.get(text)
    if saved is None:
        saved = _TOML_PARSES[text] = pickle.dumps(tomllib.loads(text), pickle.HIGHEST_PROTOCOL)
    return pickle.loads(saved)


def load_toml(path: Path | str) -> dict[str, Any]:
    return parse_toml(read_text_stamped(path))


REPOSITORY_URL = "https://github.com/iridae-dev/antecedent"


def documented_ref(root: Path | str = REPO_ROOT) -> str:
    """The Git ref the documentation in this tree describes: the release tag.

    `v<target_version>` from the optional `docs/release-notes/preparation.toml`,
    else the workspace version. Published pages link repository sources at this
    ref, so a released page keeps naming the evidence it shipped with. The tag
    is created from the release commit, so until then the ref names nothing on
    GitHub; `scripts/check_doc_links.py` checks every such link against the
    working tree instead, which is the tree the tag will carry.
    """
    root = Path(root)
    preparation = root / "docs/release-notes/preparation.toml"
    if preparation.is_file():
        target = load_toml(preparation).get("target_version")
        if isinstance(target, str):
            return f"v{target}"
    return "v" + load_toml(root / "Cargo.toml")["workspace"]["package"]["version"]


def source_url(path: str, root: Path | str = REPO_ROOT) -> str:
    """Link to a repository file as it is in the documented release."""
    return f"{REPOSITORY_URL}/blob/{documented_ref(root)}/{path}"


def load_toml_binary(path: Path | str) -> dict[str, Any]:
    """Parse a binary TOML file without universal-newline translation."""
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def strict_git_head(root: Path | str) -> str:
    """Read HEAD, propagating Git failures to the caller."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def strict_git_dirty(root: Path | str) -> bool:
    """Whether tracked or normally reported untracked files are present."""
    return bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=root,
            text=True,
        ).strip()
    )


def cargo_target_feature_args(
    manifest: Path | str, target_args: list[str] | tuple[str, ...]
) -> list[str]:
    """Return only the declared required features for one selected Cargo target.

    Cargo skips a target with ``required-features`` unless the matching feature
    set is enabled. Evidence listing and execution both use this helper so they
    discover and run the same target without enabling unrelated features.
    """
    args = list(target_args)
    target_kind: str | None = None
    target_name: str | None = None
    for switch, kind in (
        ("--test", "test"),
        ("--bench", "bench"),
        ("--bin", "bin"),
        ("--example", "example"),
    ):
        if switch in args:
            index = args.index(switch)
            if index + 1 < len(args):
                target_kind = kind
                target_name = args[index + 1]
            break
    if target_kind is None and "--lib" in args:
        target_kind = "lib"

    if target_kind is None:
        return []

    cargo = load_toml(manifest)
    if target_kind == "lib":
        targets = [cargo.get("lib")] if isinstance(cargo.get("lib"), dict) else []
    else:
        targets = cargo.get(target_kind, [])
        if not isinstance(targets, list):
            targets = []
        targets = [
            target
            for target in targets
            if isinstance(target, dict) and target.get("name") == target_name
        ]
    if len(targets) > 1:
        raise ValueError(f"{manifest}: duplicate Cargo {target_kind} target {target_name!r}")
    if not targets:
        return []

    required = targets[0].get("required-features", [])
    if not isinstance(required, list) or not all(
        isinstance(feature, str) and feature for feature in required
    ):
        raise ValueError(
            f"{manifest}: invalid required-features for {target_kind} target {target_name!r}"
        )
    if not required:
        return []
    return ["--features", ",".join(required)]


def scientific_target_feature_args(manifest: Path, args: list[str]) -> list[str]:
    """Stable, manifest-declared verification-build features for a Cargo target.

    Unlike Cargo `required-features`, these do not change ordinary test discovery.
    The evidence fingerprint and earning build must use the same selection. Every
    target of a crate that has the `development` feature builds with it: a
    development build admits each unit with an admitted compile recipe whatever the
    currency of its records, so an owed route runs while recording the refusal a
    public build would return. Facade targets also build `evidence-trace`.
    """
    cargo = load_toml(manifest)
    table = cargo.get("package", {}).get("metadata", {}).get("verification-test-features", {})
    if not isinstance(table, dict):
        raise ValueError(f"{manifest}: verification-test-features must be a table")
    target_name = "lib" if "--lib" in args else None
    if "--test" in args:
        index = args.index("--test")
        if index + 1 < len(args):
            target_name = args[index + 1]
    selected = table.get(target_name, [])
    if not isinstance(selected, list) or not all(isinstance(f, str) and f for f in selected):
        raise ValueError(f"{manifest}: invalid verification features for target {target_name!r}")
    available = cargo.get("features", {})
    if any(f not in available for f in selected):
        raise ValueError(f"{manifest}: scientific target names an unknown feature")
    required = cargo_target_feature_args(manifest, args)
    features = set(selected) | (set(required[1].split(",")) if required else set())
    features.update({"development"} & available.keys())
    if manifest.parent.name == "antecedent":
        features.update({"evidence-trace"} & available.keys())
    return ["--features", ",".join(sorted(features))] if features else []


def workspace_package_version(root: Path | None = None) -> str:
    """``[workspace.package] version`` from the repo ``Cargo.toml``."""
    cargo = load_toml((root or REPO_ROOT) / "Cargo.toml")
    version = cargo["workspace"]["package"]["version"]
    if not isinstance(version, str) or not version:
        raise ValueError("Cargo.toml workspace.package.version is missing")
    return version


def test_target(crate: str, stem: str, root: Path = REPO_ROOT) -> tuple[str, str]:
    """The test target that compiles `crates/<crate>/tests/<stem>.rs`, and the module prefix of its tests.

    A file with its own target has an empty prefix. A file included by a suite
    or an explicitly declared integration target runs under its module prefix.
    """
    crate_dir = root / "crates" / crate
    suites = sorted_glob(crate_dir / "tests", "suite_*.rs")
    # One index per crate, rebuilt only when the manifest, a suite, or a declared
    # target file changes: a status check asks this of every row, and the manifests of
    # large crates take most of that time to parse.
    key = str(crate_dir)
    cached = _TEST_TARGETS.get(key)
    if cached is not None:
        inspected, index, _ = cached
        if frozen() or inspected == _stat_states(crate_dir, suites, cached[2]):
            return index.get(stem, (stem, ""))
    index, declared = _test_target_index(crate_dir, suites)
    _TEST_TARGETS[key] = (
        _stat_states(crate_dir, suites, declared), index, declared,
    )
    return index.get(stem, (stem, ""))


_TEST_TARGETS: dict[str, tuple] = {}


def _stat_states(crate_dir: Path, suites: list[Path], declared) -> tuple:
    paths = (crate_dir / "Cargo.toml", *suites, *declared)
    return tuple((str(path), _stat_state(path)) for path in paths)


def _stat_state(path: Path) -> tuple[int, int, int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_mtime_ns, info.st_size, info.st_ino


_INCLUDE = re.compile(r'#\[path\s*=\s*"([^"]+)\.rs"\]\s*mod\s+([A-Za-z_]\w*)\s*;')


def _includes(path: Path) -> list[tuple[str, str]]:
    """Source stem and runtime module name of each path-declared test module."""
    return [(match[1], match[2]) for match in _INCLUDE.finditer(read_text(path))]


def _test_target_index(
    crate_dir: Path, suites: list[Path],
) -> tuple[dict[str, tuple[str, str]], list[Path]]:
    """Map each stem to (target, prefix), and the declared files the answer depends on.

    Precedence per stem: its own `[[test]]` target, then the first suite (sorted) that
    includes it, then, when `autotests` is off, the first declared target that does.
    """
    manifest = load_toml(crate_dir / "Cargo.toml")
    index: dict[str, tuple[str, str]] = {}
    declared: dict[Path, str] = {}
    for entry in manifest.get("test", []):
        path = entry.get("path", f"tests/{entry['name']}.rs")
        if path.startswith("tests/") and path.endswith(".rs"):
            index.setdefault(path[len("tests/"):-len(".rs")], (entry["name"], ""))
        if Path(path).parent == Path("tests"):
            declared[crate_dir / path] = entry["name"]
    for suite in suites:
        for stem, module in _includes(suite):
            index.setdefault(stem, (suite.stem, f"{module}::"))
    inspected: list[Path] = []
    if manifest.get("package", {}).get("autotests") is False:
        inspected = [path for path in declared if path not in suites]
        for path in inspected:
            if path.is_file():
                for stem, module in _includes(path):
                    index.setdefault(stem, (declared[path], f"{module}::"))
    # Follow path modules below the direct declarations only after assigning
    # direct targets. Their runtime prefix follows Rust module names at each level.
    tests = (crate_dir / "tests").resolve()
    pending = list(index)
    visited = set()
    for parent in pending:
        target, prefix = index[parent]
        if not prefix:
            continue
        path = (tests / f"{parent}.rs").resolve()
        if path in visited or not path.is_relative_to(tests):
            continue
        visited.add(path)
        inspected.append(path)
        if not path.is_file():
            continue
        for stem, module in _includes(path):
            child = (path.parent / f"{stem}.rs").resolve()
            if not child.is_relative_to(tests):
                continue
            key = child.relative_to(tests).with_suffix("").as_posix()
            if key not in index:
                index[key] = (target, f"{prefix}{module}::")
                pending.append(key)
    return index, inspected


install_import_paths()
