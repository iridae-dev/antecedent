"""One admission step for caller-supplied JSON text, run before any parser allocates.

A public inspection or replay entry that receives artifact bytes or text from the caller calls
:func:`loads_untrusted` instead of ``json.loads``. The encoded length is checked against the
execution's artifact ceiling (its memory limit, else the untrusted-artifact default the native
readers share), and, when a memory limit is set, the decoded tree is quoted against it, both
before the parser runs. Digest, identity and semantic checks stay with the caller and run on the
parsed value; they never run on text this step refused.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from . import _native
from .errors import CausalSerializationError

if TYPE_CHECKING:
    from .execution import Execution

_TREE_FACTOR = 8
"""Bytes held per encoded byte while text is parsed: the text, its object tree and one copy."""


def artifact_ceiling(execution: Execution | None = None) -> int:
    """The most encoded bytes ``execution`` admits for one untrusted artifact."""
    memory = None if execution is None else execution.limits.memory_bytes
    return int(_native.untrusted_artifact_ceiling(memory))


def admit_encoded_length(length: int, what: str, execution: Execution | None = None) -> None:
    """Refuse ``length`` encoded bytes the execution's budget cannot hold, before parsing."""
    ceiling = artifact_ceiling(execution)
    if length > ceiling:
        raise CausalSerializationError(
            f"{what} exceeds the untrusted artifact ceiling of {ceiling} bytes"
        )
    memory = None if execution is None else execution.limits.memory_bytes
    if memory is not None and length * _TREE_FACTOR > memory:
        raise CausalSerializationError(
            f"{what} cannot be parsed within the execution memory limit of {memory} bytes"
        )


def encoded_length(data: bytes | bytearray | memoryview | str) -> int:
    """The UTF-8 length of ``data``, without copying an ASCII text."""
    if isinstance(data, str):
        return len(data) if data.isascii() else len(data.encode("utf-8"))
    if isinstance(data, (bytes, bytearray, memoryview)):
        return data.nbytes if isinstance(data, memoryview) else len(data)
    raise CausalSerializationError("an artifact is JSON bytes or text")


def loads_untrusted(
    data: bytes | bytearray | memoryview | str, what: str, execution: Execution | None = None
) -> Any:
    """``json.loads`` of caller text after the length admission.

    Raises ``CausalSerializationError`` for an oversize, malformed or too deeply nested
    document (the parser's recursion guard bounds the depth).
    """
    admit_encoded_length(encoded_length(data), what, execution)
    try:
        return json.loads(data)
    except (TypeError, ValueError, RecursionError) as error:
        raise CausalSerializationError(f"{what} is not valid JSON") from error
