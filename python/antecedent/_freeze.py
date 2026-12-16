"""One recursive freeze for report payloads.

Call sites used to disagree: some recursed into every :class:`Mapping` and
every tuple, and some only into ``dict`` and ``list``. A tuple of dicts then
stayed mutable. JSON objects and arrays are ``dict`` and ``list``, so a
payload that came from ``json.loads`` freezes to the same proxies and tuples
as before. A tuple or a non-dict mapping is now frozen all the way down.
"""

from __future__ import annotations

import copy
import weakref
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

_ATOMIC_TYPES = frozenset((type(None), bool, int, float, complex, str, bytes))

#: Frozen containers retained by a live owner, keyed by ``id``: ``[value, owners, scalar_rows, packed]``.
#: Each entry holds a strong reference, so its ``id`` cannot be reused while it is
#: here; :func:`freeze` returns such a value as is instead of copying it again.
_RETAINED: dict[int, list[Any]] = {}


def _map_dataclass(value: Any, transform: Callable[[Any], Any]) -> Any:
    """Copy the declaration header and keep detached matrix ownership across branches."""
    result = copy.copy(value)
    shared = []
    for field in fields(value):
        item = getattr(value, field.name)
        # Only matrices made from built-in scalars have no mutable dataclasses
        # to detach and no mappings to reconstruct during declaration replay.
        entry = _RETAINED.get(id(item)) if type(item) is tuple else None
        if entry is not None and entry[0] is item and entry[2]:
            shared.append(item)
        else:
            object.__setattr__(result, field.name, transform(item))
    if shared:
        _register(result, shared, scalar_rows=True)
    return result


def _map_tuple(value: tuple[Any, ...], transform: Callable[[Any], Any]) -> tuple[Any, ...]:
    if len(value) >= 64 and set(map(type, value)) <= _ATOMIC_TYPES:
        return value
    for index, item in enumerate(value):
        updated = transform(item)
        if updated is not item:
            return (*value[:index], updated, *(transform(other) for other in value[index + 1 :]))
    return value


def freeze(value: Any) -> Any:
    """Return an immutable copy of mappings, lists and tuples."""
    # Report schemas have many absent fields and scalar leaves. Exact types
    # avoid treating a scalar subclass with dataclass fields as immutable.
    kind = type(value)
    if kind in _ATOMIC_TYPES:
        return value
    # A mutable JSON container cannot be a retained frozen value.
    if kind is dict:
        return MappingProxyType(
            {
                key: item if type(item) in _ATOMIC_TYPES else freeze(item)
                for key, item in value.items()
            }
        )
    if kind is list:
        if len(value) >= 64:
            # Snapshot before checking types. A concurrent mutation of the
            # input must never smuggle a mutable element into a frozen report.
            snapshot = tuple(value)
            if set(map(type, snapshot)) <= _ATOMIC_TYPES:
                return snapshot
            value = snapshot
        return tuple(item if type(item) in _ATOMIC_TYPES else freeze(item) for item in value)
    # Fold ownership and other scalar pairs need no recursive transformation.
    if (
        kind is tuple
        and len(value) == 2
        and type(value[0]) in _ATOMIC_TYPES
        and type(value[1]) in _ATOMIC_TYPES
    ):
        return value
    if is_retained_frozen(value):
        return value
    if kind is tuple:
        return _map_tuple(value, freeze)
    if is_dataclass(value) and not isinstance(value, type):
        return _map_dataclass(value, freeze)
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return tuple(freeze(item) for item in value.tolist())
        # An immutable bytes owner prevents callers from re-enabling writes.
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    return value


def is_retained_frozen(value: Any) -> bool:
    """Whether ``value`` is a frozen container a live owner retains (see :func:`retain_frozen`)."""
    retained = _RETAINED.get(id(value))
    return retained is not None and retained[0] is value


def _frozen_containers(value: Any, found: list[Any]) -> None:
    # Only containers ``freeze`` produced are shared as is. A dataclass is
    # detached afresh on every freeze, so only its fields are recorded.
    kind = type(value)
    if kind in _ATOMIC_TYPES:
        return
    if (
        kind is MappingProxyType
        or kind is tuple
        or (kind is np.ndarray and not value.flags.writeable)
    ):
        found.append(value)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _frozen_containers(getattr(value, field.name), found)


def _release(keys: tuple[int, ...]) -> None:
    for key in keys:
        entry = _RETAINED.get(key)
        if entry is None:
            continue
        entry[1] -= 1
        if entry[1] <= 0:
            del _RETAINED[key]


def retain_frozen(owner: Any, *values: Any) -> None:
    """Record ``values``, already returned by :func:`freeze`, for ``owner``'s lifetime.

    A later freeze of the same object (a model copy, a report built from the
    owner's retained contract) then shares it instead of copying it again.
    An owner that cannot be weakly referenced records nothing.
    """
    found: list[Any] = []
    for value in values:
        _frozen_containers(value, found)
    if not found:
        return
    _register(owner, found, scalar_rows=False)


def frozen_rows(owner: Any, matrix: np.ndarray) -> tuple[tuple[Any, ...], ...]:
    """Detach a validated bool or binary64 matrix as ordinary immutable tuples."""
    if matrix.ndim != 2 or matrix.dtype not in (np.dtype(bool), np.dtype(float)):
        raise TypeError("expected a binary or float64 matrix")
    array = np.asarray(matrix)
    n, periods = array.shape
    packed = None
    if n >= 64 and periods:
        # Broadcast policies and constant probability histories can share a
        # detached tuple. Compare the snapshot as bits so signed zero and NaN
        # payloads survive, even when the source is strided or later mutated.
        # Keep the immutable backing bytes with the rows for native preparation.
        # Both views must originate from the very same snapshot.
        data = array.tobytes(order="C")
        packed = (array.dtype, data)
        snapshot = np.frombuffer(data, dtype=array.dtype).reshape(array.shape)
        bits = snapshot.view(np.uint64) if array.dtype == np.float64 else snapshot
        if np.all(bits == bits[0]):
            rows = (tuple(snapshot[0].tolist()),) * n
        else:
            # Group one flat conversion without allocating n temporary lists.
            values = iter(snapshot.ravel().tolist())
            rows = tuple(zip(*([values] * periods), strict=True))
    else:
        rows = tuple(map(tuple, array.tolist()))
    _register(owner, [rows], scalar_rows=True, packed=packed)
    return rows


def regime_column(rows: Any, dtype: type) -> Any:
    """Reuse a detached scalar matrix, falling back for small or replayed rows."""
    entry = _RETAINED.get(id(rows))
    if entry is not None and entry[0] is rows and entry[3] is not None:
        stored, data = entry[3]
        if stored == np.dtype(dtype):
            return data if dtype is bool else np.frombuffer(data, dtype=stored)
    values: list[Any] = []
    for row in rows:
        values.extend(row)
    return values


def _register(
    owner: Any,
    found: list[Any],
    *,
    scalar_rows: bool,
    packed: tuple[np.dtype, bytes] | None = None,
) -> None:
    keys = tuple(id(value) for value in found)
    try:
        weakref.finalize(owner, _release, keys)
    except TypeError:
        return
    for key, value in zip(keys, found, strict=True):
        entry = _RETAINED.get(key)
        if entry is not None and entry[0] is value:
            entry[1] += 1
        else:
            _RETAINED[key] = [value, 1, scalar_rows, packed]


def thaw(value: Any) -> Any:
    """An independent JSON-compatible copy of a frozen read model."""
    from enum import Enum

    if isinstance(value, Mapping):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(item) for item in value]
    if isinstance(value, np.ndarray):
        return thaw(value.tolist())
    if isinstance(value, np.generic):
        return thaw(value.item())
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: thaw(getattr(value, f.name))
            for f in fields(value)
            if not f.name.startswith("_")
        }
    if isinstance(value, bytes):
        return value.hex()
    return value
