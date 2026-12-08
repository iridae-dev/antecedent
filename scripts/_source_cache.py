"""Dependency-aware memoization for synchronous source readers.

Cached closures inherit files read by nested source readers. Replacing an
assertion or a transitive helper must invalidate the cached proof in the same
process, including fault-injection tests. This is a cache, not an integrity
attestation; durable evidence uses content digests separately.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from pathlib import Path

_active: list[dict] = []
_validation: dict = {}
# Bumped whenever the per-run stat memo is cleared, i.e. at the start of every
# top-level cached call. An entry validated in the current generation was checked
# against the same stat results, so nested lookups skip re-checking its dependencies.
_generation = [0]
# Set by `frozen_sources()`: a generator that only reads the tree for one run does
# not need every cached lookup to re-stat its dependencies.
_frozen = [False]
_globs: dict[tuple[Path, str], list[Path]] = {}
_run_memos: dict[str, dict] = {}


@contextmanager
def frozen_sources():
    """Treat the tree as unchanged for the duration of a read-only generator run.

    Stat results and directory listings are taken once and reused; cached readers are
    validated against that one snapshot instead of re-statting every dependency on
    every lookup. Not for code that rewrites files it later re-reads, nor for tests
    that edit sources between calls.
    """
    if _frozen[0]:
        yield
        return
    _validation.clear()
    _globs.clear()
    _run_memos.clear()
    _generation[0] += 1
    _frozen[0] = True
    try:
        yield
    finally:
        _frozen[0] = False
        _validation.clear()
        _globs.clear()
        _run_memos.clear()
        _generation[0] += 1


def run_memo(name: str) -> dict:
    """A table that lives for one `frozen_sources` run, for values derived from the tree.

    Outside a frozen run every call returns a fresh table, so nothing computed from one
    state of the tree is reused against another.
    """
    if not _frozen[0]:
        return {}
    return _run_memos.setdefault(name, {})


def frozen() -> bool:
    return _frozen[0]


def sorted_glob(directory: Path, pattern: str) -> list[Path]:
    """`sorted(directory.glob(pattern))`, listed once per run under `frozen_sources`."""
    if not _frozen[0]:
        return sorted(directory.glob(pattern))
    key = directory, pattern
    found = _globs.get(key)
    if found is None:
        found = _globs[key] = sorted(directory.glob(pattern))
    return list(found)


def signature(path: Path):
    if path in _validation:
        return _validation[path]
    try:
        stat = path.stat()
    except FileNotFoundError:
        value = None
    else:
        value = stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino
    _validation[path] = value
    return value


@contextmanager
def verified_source_snapshot():
    """Share stat results across a read-only gate, then verify every observed file."""
    if _active:
        raise RuntimeError("source snapshot requires a top-level reader")
    _validation.clear()
    _generation[0] += 1
    _active.append({})
    try:
        yield
        observed = dict(_validation)
        _validation.clear()
        for path, stamp in observed.items():
            if signature(path) != stamp:
                raise RuntimeError(f"source changed during verification: {path}")
    finally:
        _active.pop()
        _validation.clear()


def source_cache(function):
    entries = {}

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if not _active and not _frozen[0]:
            _validation.clear()
            _generation[0] += 1
        key = args, tuple(sorted(kwargs.items()))
        saved = entries.get(key)
        if saved is not None:
            result, dependencies, checked = saved
            if checked == _generation[0] or all(
                signature(path) == stamp for path, stamp in dependencies.items()
            ):
                entries[key] = result, dependencies, _generation[0]
                if _active:
                    _active[-1].update(dependencies)
                return result
        dependencies = {
            path: signature(path)
            for path in (*args, *kwargs.values())
            if isinstance(path, Path)
        }
        _active.append(dependencies)
        try:
            result = function(*args, **kwargs)
        finally:
            _active.pop()
            if _active:
                _active[-1].update(dependencies)
        entries[key] = result, dependencies, _generation[0]
        return result

    wrapped.cache_clear = entries.clear
    return wrapped
