"""One warning for a direct entry that a compiled study replaces.

A Python function that reaches a scientific computation without the causal compiler calls
``direct_path_deprecated`` first, so a caller learns which compiled entry to use before the direct
entry is removed.
"""

from __future__ import annotations

import os
import sys
import types
import warnings


class AntecedentDeprecationWarning(FutureWarning):
    """A deprecated entry that will be removed.

    A ``FutureWarning`` so it reaches end users (a ``DeprecationWarning`` is hidden outside
    ``__main__`` by default).
    """


def compiled_wrapper_deprecated(name: str, replacement: str) -> None:
    """Name the supported entry for a legacy wrapper that now compiles its request."""
    warnings.warn(
        f"{name} is deprecated; use {replacement} instead",
        AntecedentDeprecationWarning,
        stacklevel=_caller_level(),
    )


def direct_path_deprecated(name: str, replacement: str) -> None:
    """Warn that ``name`` bypasses the compiler and names the compiled ``replacement``."""
    warnings.warn(
        f"{name} runs without the causal compiler and is deprecated; use {replacement} instead",
        AntecedentDeprecationWarning,
        stacklevel=3,
    )


def unbound_artifact_deprecated(name: str, replacement: str) -> None:
    """Warn that ``name`` admitted an artifact without an identity its consumer retained.

    Called through ``antecedent._retained.admit``, often under a decorator, so the warning is
    attributed to the first frame outside the ``antecedent`` package: the caller of the loader.
    """
    warnings.warn(
        f"{name} admits an artifact without a retained identity and is deprecated; use "
        f"{replacement} with a retained identity (removed in 4.0)",
        AntecedentDeprecationWarning,
        stacklevel=_caller_level(),
    )


def accessor_deprecated(name: str, replacement: str) -> None:
    """Warn that the result accessor ``name`` is replaced by ``replacement`` (removed in 4.0).

    The accessor keeps returning what it returned; the warning names the one canonical
    accessor that carries the same information.
    """
    warnings.warn(
        f"{name} is deprecated; use {replacement} instead (removed in 4.0)",
        AntecedentDeprecationWarning,
        stacklevel=_caller_level(),
    )


def limit_deprecated(name: str, bound_by: str, *, since: str) -> None:
    """Warn that the constant ``name`` is no longer a limit; ``bound_by`` names what bounds it now.

    ``since`` is the release that deprecated it; the table of deprecated items reads it from the
    call. The warning is a ``DeprecationWarning``, as the constant is read rather than called.
    """
    del since
    warnings.warn(
        f"{name} is no longer a limit: {bound_by}",
        DeprecationWarning,
        stacklevel=_caller_level(),
    )


def _caller_level() -> int:
    """``stacklevel`` of the first frame outside this package, as seen from ``warnings.warn``."""
    package = os.path.dirname(os.path.abspath(__file__))
    level = 1
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame = frame.f_back
        level += 1
    return level


def field_read_deprecated(name: str, replacement: str) -> None:
    """Warn that the model field ``name`` is replaced by ``replacement`` (removed in 4.0).

    Called from a model's attribute lookup, two frames below the reader. A read by this
    package or by the model library (rendering, serialization, comparison) is not a caller's
    read and does not warn.
    """
    reader = sys._getframe(2)
    origin = os.path.abspath(reader.f_code.co_filename)
    package = os.path.dirname(os.path.abspath(__file__))
    if origin.startswith(package) or f"{os.sep}pydantic{os.sep}" in origin:
        return
    warnings.warn(
        f"{name} is deprecated; use {replacement} instead (removed in 4.0)",
        AntecedentDeprecationWarning,
        stacklevel=3,
    )
