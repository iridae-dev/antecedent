"""Materialize and check committed inputs for a prospective Nix build.

This is an engineering helper, not proof that a Nix build was sandboxed or an
authorization to issue evidence. Evidence earning does not use it yet.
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


import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from claim_passes import PASS_INDEX


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout


_OUTPUT_HASHES: dict[tuple, str] = {}


def _output_hash(path: Path) -> str:
    """A run output's digest, once per file state: every check rereads every output so far."""
    info = path.stat()
    key = (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    if key not in _OUTPUT_HASHES:
        _OUTPUT_HASHES[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _OUTPUT_HASHES[key]


def _signature(path: Path) -> tuple | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


# The committed bytes of every evidence output a run may append to, by (root, commit): read
# in one `git cat-file --batch` the first time a commit is checked, not once per shard.
_COMMITTED: dict[tuple[str, str], dict[str, bytes]] = {}
# The longest prefix of each dirty shard already found to be its committed bytes plus whole,
# valid lines, by (root, name, commit), with the file state it was read in. A shard only
# grows, so a later check compares that prefix and parses only the lines after it.
_VERIFIED: dict[tuple[str, str, str], tuple[tuple | None, bytes]] = {}


def _self_verifying_paths() -> list[str]:
    from evidence_objects import OBJECTS
    return [f"{OBJECTS}/{prefix:02x}.txt" for prefix in range(256)] + [PASS_INDEX]


def _committed(root: Path, commit: str, name: str) -> bytes:
    """`name`'s bytes at `commit` (empty when absent), for the run's evidence outputs."""
    key = (str(root), commit)
    if key not in _COMMITTED:
        names = _self_verifying_paths()
        # Git streams hundreds of megabytes of blobs while it reads the requests.
        # A file-backed input leaves only the output pipe for the parent to drain.
        with tempfile.TemporaryFile() as batch:
            batch.write("".join(f"{commit}:{n}\n" for n in names).encode())
            batch.seek(0)
            out = subprocess.run(
                ["git", "cat-file", "--batch"],
                cwd=root,
                check=True,
                capture_output=True,
                stdin=batch,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            ).stdout
        blobs: dict[str, bytes] = {}
        at = 0
        for n in names:
            end = out.index(b"\n", at)
            header = out[at:end].split(b" ")
            at = end + 1
            if header[-1] == b"missing":
                blobs[n] = b""
                continue
            size = int(header[2])
            blobs[n] = out[at:at + size]
            at += size + 1
        _COMMITTED[key] = blobs
    return _COMMITTED[key].get(name, b"")


def _appended_only(root: Path, name: str, commit: str) -> bool:
    """`evidence_objects.appended_only` against `commit`, rereading only lines added since the
    last passing check of this shard."""
    from evidence_objects import SHARD, CorruptObject, parse
    if not SHARD.fullmatch(name):
        return False
    path = root / name
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        return False
    key = (str(root), name, commit)
    state, verified = _VERIFIED.get(key, (None, b""))
    if state is not None and state == _signature(path):
        return True
    data = path.read_bytes()
    if not verified:
        verified = _committed(root, commit, name)
    if not data.startswith(verified):
        return False
    # An address names the hash of its body, so lines parsed apart can never disagree.
    try:
        parse(data[len(verified):], name)
    except CorruptObject:
        return False
    _VERIFIED[key] = (_signature(path), data)
    return True


_STORES: dict[str, object] = {}


def _index_only_adds_stored(root: Path, commit: str) -> bool:
    """`claim_passes.index_only_adds_stored` against `commit`, with one object store per
    checkout that reads each shard's appends once."""
    import json

    from claim_passes import read_index, render_index
    from evidence_objects import Store
    try:
        committed = _committed(root, commit, PASS_INDEX)
        before = json.loads(committed) if committed else {}
        after = read_index(root)
    except ValueError:
        return False
    store = _STORES.setdefault(str(root), Store(root))
    return (set(before) <= set(after)
            and (root / PASS_INDEX).read_text(encoding="utf-8") == render_index(after)
            and all(store.has(a) for ref, a in after.items() if before.get(ref) != a))


def _self_verified(root: Path, name: str, head: str) -> bool:
    return _appended_only(root, name, head) or (
        name == PASS_INDEX and _index_only_adds_stored(root, head))


# Counts of `_clean_head` checks, for tests that bound how often a run checks the checkout.
CLEAN_CHECKS = [0]


def _clean_head(root: Path, allowed_outputs: dict[str, str] | None = None) -> tuple[str, str]:
    """Reject edits except exact, content-verified evidence outputs written by this run.

    One `git status` reports the commit it compared the work tree with and every change from
    it; dirty evidence outputs are checked against that same commit's bytes."""
    CLEAN_CHECKS[0] += 1
    allowed = allowed_outputs or {}
    entries = _git(root, "status", "--porcelain=v2", "--branch", "--no-ahead-behind", "-z",
                   "--untracked-files=all").split(b"\0")
    head = next((e[len(b"# branch.oid "):].decode() for e in entries if e.startswith(b"# branch.oid ")), "")
    if len(head) == 40:
        algorithm = "sha1"
    elif len(head) == 64:
        algorithm = "sha256"
    else:
        raise ValueError("source checkout has no commit")
    if not re.fullmatch(r"[0-9a-f]+", head):
        raise ValueError("source checkout has no commit")
    # The committed evidence outputs, read once per commit by its first check (a run's
    # first, while nothing is dirty): every later check then runs `git status` alone.
    _committed(root, head, PASS_INDEX)
    for entry in entries:
        if not entry or entry.startswith(b"# "):
            continue
        kind = entry[:2]
        if kind == b"1 ":
            name = os.fsdecode(entry.split(b" ", 8)[8])
        elif kind == b"? ":
            name = os.fsdecode(entry[2:])
        else:
            # A rename or copy (and its extra path), an unmerged path or an ignored file
            # listed here is never a run output.
            raise ValueError("source checkout must have no tracked or untracked changes")
        # Evidence outputs verify themselves: an object shard is its committed bytes plus lines
        # that hash to their address, and the pass index only points passes at stored objects.
        if _self_verified(root, name, head):
            continue
        is_output = name == "assurance/verification/records.toml"
        path = root / name
        expected = allowed.get(name)
        if (not is_output or not isinstance(expected, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected)
                or path.is_symlink() or not path.is_file()
                or path.resolve() != path or _output_hash(path) != expected):
            raise ValueError("source checkout must have no tracked or untracked changes")
    return head, algorithm


def _safe_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError(f"unsafe source path: {name!r}")
    return path


# Paths no target compiles or reads (no `include_str!`/`include_bytes!`, build script,
# `env!` path or Nix recipe names them, and no test reads them through
# `CARGO_MANIFEST_DIR`), left out of the build source: the evidence a run writes, the
# earning scripts and pipeline code, and the measurement registries only that code reads.
# A record commit or a pipeline fix then leaves the next build's source, and its cached
# derivation, unchanged. `test_nix_evidence_source` checks every exclusion against the
# crates' sources. The conformance tree stays whole (its tests run its reference scripts),
# and so do `measurement_groups.toml` and `records.toml`, which tests read and include.
RUN_OUTPUT_DIRS = ("assurance/evidence_objects/", "assurance/measurement/checkpoints/", "scripts/")
RUN_OUTPUT_FILES = (
    "assurance/verification/records.toml", "assurance/passes.json",
    "assurance/measurement/measurement_gates.toml",
    "assurance/measurement/measurement_probe_attestations.toml",
    "assurance/measurement/measurement_gate_carries.toml",
    "assurance/measurement/measurement_obligations.toml",
    "assurance/measurement/pending_measurement.toml",
    "assurance/measurement/unmeasured_statements.toml",
    "assurance/measurement/short_series_thresholds.toml",
    "assurance/measurement/measurement_family_labels.json",
    "assurance/measurement/measurement_family_manifest.json",
    "assurance/measurement/measurement_decision_allocations.json",
    "assurance/measurement/measurement-runtime.md",
)
# Python under `assurance/` is pipeline code, outside this tree.
PIPELINE_PYTHON_KEPT = ("assurance/verification/conformance/",)


def build_input(name: str) -> bool:
    """Whether a committed path belongs in the build source."""
    if name.startswith("assurance/") and name.endswith(".py") and not name.startswith(PIPELINE_PYTHON_KEPT):
        return False
    return name not in RUN_OUTPUT_FILES and not name.startswith(RUN_OUTPUT_DIRS) \
        and name.rstrip("/") + "/" not in RUN_OUTPUT_DIRS


def _expected_tree(root: Path, head: str) -> dict[str, tuple[str, str]]:
    expected: dict[str, tuple[str, str]] = {}
    for entry in _git(root, "ls-tree", "-r", "-z", "--full-tree", head).split(b"\0"):
        if not entry:
            continue
        info, filename = entry.split(b"\t", 1)
        mode, kind, oid = info.decode("ascii").split(" ")
        name = os.fsdecode(filename)
        _safe_path(name)
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError(f"unsupported source tree entry: {name}")
        if build_input(name):
            expected[name] = (mode, oid)
    return expected


def _blob_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    digest.update(b"blob " + str(path.stat().st_size).encode() + b"\0")
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_committed_snapshot(root: Path, destination: Path, commit: str, *, allowed_outputs: dict[str, str] | None = None) -> None:
    """Revalidate source immediately before or after an external import.

    Rechecking both the checkout and snapshot narrows races but does not make
    the Nix import atomic or establish that any build used this snapshot.
    """
    root = root.resolve()
    head, algorithm = _clean_head(root, allowed_outputs)
    if head != commit:
        raise ValueError("checkout HEAD changed since source snapshot")
    expected = _expected_tree(root, head)
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("source snapshot is missing or is a symlink")
    found: set[str] = set()
    expected_dirs = {str(parent) for name in expected for parent in PurePosixPath(name).parents if str(parent) != "."}
    found_dirs: set[str] = set()
    for parent, directories, files in os.walk(destination, followlinks=False):
        for name in directories:
            directory = Path(parent) / name
            if directory.is_symlink():
                raise ValueError("source snapshot contains a symlink")
            found_dirs.add(directory.relative_to(destination).as_posix())
        for name in files:
            path = Path(parent) / name
            relative = path.relative_to(destination).as_posix()
            if path.is_symlink() or not path.is_file() or relative not in expected:
                raise ValueError(f"unexpected source snapshot entry: {relative}")
            mode, oid = expected[relative]
            executable = bool(path.stat().st_mode & 0o111)
            if executable != (mode == "100755") or _blob_hash(path, algorithm) != oid:
                raise ValueError(f"source snapshot differs from committed blob: {relative}")
            found.add(relative)
    if found != set(expected) or found_dirs != expected_dirs:
        raise ValueError("source snapshot membership differs from committed tree")
    if _clean_head(root, allowed_outputs)[0] != head:
        raise ValueError("source checkout changed while checking the snapshot")


_STORE_SOURCE = re.compile(r"/nix/store/[0123456789abcdfghijklmnpqrsvwxyz]{32}-antecedent-source\Z")
_NAR_HASH = re.compile(r"sha256-[A-Za-z0-9+/]{43}=\Z")


def import_committed_snapshot(root: Path, snapshot: Path, commit: str, *, run=subprocess.run,
                              allowed_outputs: dict[str, str] | None = None) -> dict[str, str]:
    """Import a verified snapshot and compare its NAR with the store copy.

    The returned identity does not attest Nix daemon policy or a build. Callers
    must independently establish those facts before using it for any evidence.
    """
    verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
    snapshot = snapshot.resolve()

    def nix(*args: str) -> str:
        result = run(["nix", "--extra-experimental-features", "nix-command", "--offline", *args],
                     check=True, capture_output=True, text=True)
        return result.stdout.strip()

    def nar(path: Path) -> str:
        value = nix("hash", "path", "--algo", "sha256", "--format", "sri", str(path))
        if not _NAR_HASH.fullmatch(value):
            raise ValueError("invalid Nix NAR hash")
        return value

    before = nar(snapshot)
    store = nix("store", "add-path", "--name", "antecedent-source", str(snapshot))
    if not _STORE_SOURCE.fullmatch(store):
        raise ValueError("invalid imported Nix store path")
    stored = nar(Path(store))
    verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
    after = nar(snapshot)
    if not before == stored == after:
        raise ValueError("Nix store source differs from the verified snapshot")
    verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
    return {"commit": commit, "store_path": store, "nar_hash": stored}


def materialize_committed_source(root: Path, destination: Path, *, allowed_outputs: dict[str, str] | None = None) -> dict[str, str]:
    """Copy the exact clean HEAD tree, checking every archived Git blob.

    `destination` must not exist. Symlinks and submodules are refused rather
    than allowing a snapshot to depend on a host path or another checkout.
    No change to Git or the source checkout is made.
    """
    root = root.resolve()
    head, algorithm = _clean_head(root, allowed_outputs)
    expected = _expected_tree(root, head)
    destination.mkdir(parents=True, exist_ok=False)
    found: set[str] = set()
    try:
        with tempfile.TemporaryFile() as archive:
            subprocess.run(["git", "archive", "--format=tar", head], cwd=root,
                           stdout=archive, stderr=subprocess.PIPE, check=True)
            archive.seek(0)
            with tarfile.open(fileobj=archive, mode="r:", encoding="utf-8") as tar:
                _extract_archive(tar, destination, expected, algorithm, found)
        if found != set(expected):
            raise ValueError("archive membership differs from committed tree")
        verify_committed_snapshot(root, destination, head, allowed_outputs=allowed_outputs)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return {"commit": head, "object_format": algorithm}


def _extract_archive(tar: tarfile.TarFile, destination: Path,
                     expected: dict[str, tuple[str, str]], algorithm: str,
                     found: set[str]) -> None:
    for member in tar:
        name = member.name.rstrip("/") if member.isdir() else member.name
        path = _safe_path(name)
        if not build_input(name):
            continue
        if member.isdir():
            (destination / path).mkdir(parents=True, exist_ok=True)
            continue
        if not member.isfile() or name not in expected or name in found:
            raise ValueError(f"unexpected source archive entry: {name}")
        data_file = tar.extractfile(member)
        if data_file is None:
            raise ValueError(f"unreadable source archive entry: {name}")
        mode, oid = expected[name]
        output = destination / path
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            shutil.copyfileobj(data_file, stream, 1024 * 1024)
        if _blob_hash(output, algorithm) != oid:
            raise ValueError(f"archive content differs from committed blob: {name}")
        output.chmod(0o755 if mode == "100755" else 0o644)
        found.add(name)


def map_coverage_sources(coverage: dict[str, set[int]], source: Path, checkout: Path) -> dict[str, set[int]]:
    """Map fixture coverage from an immutable source snapshot to matching files.

    Only source paths inside `source` are mapped; external dependency paths are
    not treated as checkout coverage. Each mapped file must still match bytes.
    This translation does not prove build provenance or sandbox enforcement.
    """
    source, checkout = source.resolve(), checkout.resolve()
    mapped: dict[str, set[int]] = {}
    virtual_root = Path('/antecedent-source')
    for filename, lines in coverage.items():
        reported = Path(filename)
        try:
            virtual_relative = reported.relative_to(virtual_root)
        except ValueError:
            virtual_relative = None
        if virtual_relative is not None:
            if not virtual_relative.parts or '..' in virtual_relative.parts:
                raise ValueError("invalid virtual coverage source path")
            reported = source / virtual_relative
        try:
            if reported.is_symlink():
                raise ValueError(f"symlink coverage source: {filename}")
            path = reported.resolve()
        except PermissionError:
            # A dependency's generated source in another build's private directory: it
            # is outside the snapshot, as every unreadable path is.
            if virtual_relative is not None:
                raise
            continue
        try:
            relative = path.relative_to(source)
        except ValueError as error:
            if virtual_relative is not None:
                raise ValueError(
                    f"virtual coverage source escapes the verified snapshot: {filename}"
                ) from error
            continue
        if not relative.parts or ".." in relative.parts:
            raise ValueError("invalid coverage source path")
        target = checkout / relative
        if target.resolve() != target:
            raise ValueError(f"symlink or non-canonical coverage path: {filename}")
        if not path.is_file() or not target.is_file() or path.read_bytes() != target.read_bytes():
            raise ValueError(f"coverage source differs from checkout: {relative}")
        mapped.setdefault(str(target), set()).update(lines)
    return mapped
