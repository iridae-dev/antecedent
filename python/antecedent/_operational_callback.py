"""The marker on an exception raised by a user callback.

A callback (a progress or stage observer, a provider, a validator) can raise the same class as a
scientific refusal. The marker keeps its operational origin through composed outcome calls, so a
caller sorts a callback's failure from a refusal of the engine. The attribute name is defined
once, by the native layer that also sets it.
"""

from __future__ import annotations

from . import _native

OPERATIONAL_CALLBACK_ATTRIBUTE: str = _native.operational_callback_attribute()


def mark_operational_callback(error: BaseException) -> None:
    """Record that ``error`` was raised by a user callback."""
    object.__setattr__(error, OPERATIONAL_CALLBACK_ATTRIBUTE, True)


def is_operational_callback(error: BaseException) -> bool:
    """Whether ``error`` was raised by a user callback."""
    return bool(getattr(error, OPERATIONAL_CALLBACK_ATTRIBUTE, False))
