"""One warning for a direct entry that a compiled study replaces.

A Python function that reaches a scientific computation without the causal compiler calls
``direct_path_deprecated`` first, so a caller learns which compiled entry to use before the direct
entry is removed.
"""

from __future__ import annotations

import dis
import os
import sys
import sysconfig
import types
import warnings
from collections.abc import Callable
from functools import lru_cache
from typing import Any, TypeVar

_C = TypeVar("_C", bound=type)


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


_MISSING: Any = object()
_MATCH_CLASS = dis.opmap.get("MATCH_CLASS", -1)
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_STDLIB_DIR = os.path.abspath(sysconfig.get_paths()["stdlib"])


@lru_cache(maxsize=512)
def _internal_origin(origin: str) -> bool:
    """Whether code in the file ``origin`` reads a model field on its own account.

    Reads by this package, by the standard library (``dataclasses``, ``copy``, ``pickle``,
    ``pprint``), by a generated dataclass method (``<string>``) and by pydantic (rendering,
    serialization, comparison) are not a caller's read of the field.
    """
    if origin == "<string>" or origin.startswith("<frozen"):
        return True
    path = os.path.abspath(origin)
    if path.startswith(_PACKAGE_DIR):
        return True
    if f"{os.sep}pydantic{os.sep}" in path or f"{os.sep}pydantic_core{os.sep}" in path:
        return True
    return path.startswith(_STDLIB_DIR + os.sep) and "site-packages" not in path


def _is_class_pattern(frame: types.FrameType) -> bool:
    """Whether ``frame`` is executing a ``match`` class pattern, which reads fields by name."""
    try:
        return frame.f_code.co_code[frame.f_lasti] == _MATCH_CLASS
    except (IndexError, AttributeError):  # pragma: no cover - interpreter without f_lasti
        return False


class _DeprecatedField:
    """A data descriptor that keeps a dataclass or model field readable and warns on a read.

    It replaces the class attribute of the field after the class is built, so construction,
    ``repr``, ``==``, ``dataclasses.asdict`` and ``replace``, serialization, pickling, copying and
    ``match`` class patterns read and write the same storage as before and stay silent. Only a
    read of the attribute by code outside this package warns. Slot storage is reached through the
    slot's own descriptor; every other class stores the value in the instance ``__dict__``.
    """

    __slots__ = ("_default", "_name", "_owner", "_replacement", "_slot")

    def __init__(self, owner: str, name: str, replacement: str, existing: Any) -> None:
        self._owner = owner
        self._name = name
        self._replacement = replacement
        is_slot = type(existing).__name__ == "member_descriptor"
        self._slot = existing if is_slot else None
        self._default = _MISSING if is_slot else existing

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            if self._slot is not None:
                return self._slot
            if self._default is _MISSING:
                raise AttributeError(self._name)
            return self._default
        value = self._read(obj)
        frame = sys._getframe(1)
        if not _internal_origin(frame.f_code.co_filename) and not _is_class_pattern(frame):
            warnings.warn(
                f"{self._owner}.{self._name} is deprecated; use {self._replacement} instead "
                "(removed in 4.0)",
                AntecedentDeprecationWarning,
                stacklevel=2,
            )
        return value

    def _read(self, obj: Any) -> Any:
        if self._slot is not None:
            return self._slot.__get__(obj, type(obj))
        try:
            return obj.__dict__[self._name]
        except KeyError:
            if self._default is _MISSING:
                raise AttributeError(self._name) from None
            return self._default

    def __set__(self, obj: Any, value: Any) -> None:
        if self._slot is not None:
            self._slot.__set__(obj, value)
        else:
            obj.__dict__[self._name] = value

    def __delete__(self, obj: Any) -> None:
        if self._slot is not None:
            self._slot.__delete__(obj)
        else:
            try:
                del obj.__dict__[self._name]
            except KeyError:
                raise AttributeError(self._name) from None


def fields_deprecated(**replacements: str) -> Callable[[_C], _C]:
    """Deprecate dataclass or pydantic fields in favour of ``replacements`` (removed in 4.0).

    ``@fields_deprecated(calibration="measurement")`` placed above ``@dataclass`` keeps the field
    stored, constructed, compared, serialized and rendered as before. Reading it from code outside
    the package warns and names the replacement. Works for slotted and unslotted dataclasses
    (frozen or not) and for pydantic models, and adds no cost to the other attributes.
    """

    def apply(cls: _C) -> _C:
        declared = set(getattr(cls, "__dataclass_fields__", ())) | set(
            getattr(cls, "model_fields", ())
        )
        for name, replacement in replacements.items():
            if name not in declared:
                raise TypeError(f"{cls.__name__}.{name} is not a declared field")
            existing = _MISSING
            for base in cls.__mro__:
                if name in base.__dict__:
                    existing = base.__dict__[name]
                    break
            if isinstance(existing, _DeprecatedField):
                existing = existing._slot if existing._slot is not None else existing._default
            setattr(cls, name, _DeprecatedField(cls.__name__, name, replacement, existing))
        return cls

    return apply


class _Unset:
    """The type of :data:`UNSET`, the value of a keyword the caller did not pass."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


#: Default of a keyword that is accepted under its old name; ``None`` stays a usable value.
UNSET: Any = _Unset()


def keyword_renamed(owner: str, old: str, new: str, old_value: Any, new_value: Any) -> Any:
    """The value of a keyword renamed from ``old`` to ``new`` (the old name is removed in 4.0).

    ``old_value`` is the argument passed under the old name (:data:`UNSET` when absent) and
    ``new_value`` the argument under the new one. The old name still works and warns naming the
    new one; passing both refuses with a :class:`~antecedent.errors.CausalValueError`.
    """
    if old_value is UNSET:
        return new_value
    if new_value is not None and new_value is not UNSET:
        from .errors import CausalValueError

        raise CausalValueError(f"{owner} got both {old}= and {new}=; pass {new}= only")
    warnings.warn(
        f"{owner}: the {old}= keyword is deprecated; use {new}= instead (removed in 4.0)",
        AntecedentDeprecationWarning,
        stacklevel=_caller_level(),
    )
    return old_value
