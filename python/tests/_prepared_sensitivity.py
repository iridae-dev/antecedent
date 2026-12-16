"""Run each direct comparison against both execution modes."""

import struct
from collections.abc import Mapping
from dataclasses import fields, is_dataclass

from antecedent import validation


def _snapshot(value):
    if isinstance(value, float):
        return struct.pack("!d", value)
    if is_dataclass(value):
        return type(value), tuple(
            (f.name, _snapshot(getattr(value, f.name))) for f in fields(value)
        )
    if isinstance(value, Mapping):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value), tuple(map(_snapshot, value))
    return value


def checked(operation, /, *args, **kwargs):
    fresh = operation(*args, **kwargs)
    expected = _snapshot(fresh)
    prepared = validation.prepare(operation, *args, **kwargs)
    for _ in range(2):
        retained = prepared.run()
        assert _snapshot(retained) == expected
        assert retained.measurement == fresh.measurement
    return fresh
