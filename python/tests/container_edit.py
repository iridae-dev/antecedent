"""Edit the family bytes a one-family study container wraps, and seal the container again.

A container checks every section's checksum before any family reader runs, so a test that
changes a family's stored number must write the edited family into a fresh container to
reach the family's own consistency check.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from antecedent import _native


def in_container(kind: str, identity: object, family: bytes) -> bytes:
    """A frozen family artifact in the one-family study container an export writes it in.

    Only the container is built here: the recorded artifact is carried unchanged, so a frozen
    fixture is consumed as it was recorded. ``identity`` is the identity the family retains for it.
    """
    sealed, _ = _native.wrap_family_artifact(kind, json.dumps(identity), bytes(family))
    return bytes(sealed)


def family_of(container: bytes) -> bytes:
    """The one family artifact ``container`` wraps, as the family's own reader takes it."""
    _, sections = _native.open_study_container(bytes(container), None, None, None, None)
    return bytes(sections["embedded:artifact"])


def edit_family(container: bytes, edit: Callable[[bytes], bytes]) -> bytes:
    """``container`` with its one embedded family artifact replaced by ``edit(family)``."""
    status, sections = _native.open_study_container(bytes(container), None, None, None, None)
    family = json.loads(status)["family"]
    assert family is not None, "not a one-family container"
    original = bytes(sections["embedded:artifact"])
    edited = edit(original)
    assert edited != original, "the edit changed nothing"
    sealed, _ = _native.wrap_family_artifact(family["kind"], family["identity"], edited)
    return bytes(sealed)


def _head(buf: bytes, i: int) -> tuple[int, int, int]:
    major, info = buf[i] >> 5, buf[i] & 31
    if info < 24:
        return major, info, i + 1
    width = {24: 1, 25: 2, 26: 4, 27: 8}[info]
    return major, int.from_bytes(buf[i + 1 : i + 1 + width], "big"), i + 1 + width


def _encode_head(major: int, n: int) -> bytes:
    if n < 24:
        return bytes([major << 5 | n])
    for info, width in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if n < 1 << (8 * width):
            return bytes([major << 5 | info]) + n.to_bytes(width, "big")
    raise ValueError(n)


def edit_frame(frame: bytes, prefix: bytes, edit: Callable[[bytes], bytes]) -> bytes:
    """A ``prefix`` + CBOR ``(names, artifact)`` frame whose embedded container is edited.

    ``artifact`` is a byte string or an array of one unsigned integer per byte. ``edit`` takes
    the family bytes the embedded container wraps; the container is sealed again around the
    result and the frame is rewritten with it.
    """
    assert frame.startswith(prefix)
    body = frame[len(prefix) :]
    _, _, i = _head(body, 0)
    _, count, i = _head(body, i)
    for _ in range(count):
        _, length, i = _head(body, i)
        i += length
    names_end = i
    major, length, i = _head(body, i)
    if major == 2:
        inner = bytes(body[i : i + length])
    else:
        values = bytearray()
        for _ in range(length):
            _, value, i = _head(body, i)
            values.append(value)
        inner = bytes(values)
    assert i == len(body)
    edited = edit_family(inner, edit)
    out = bytearray(prefix) + body[:names_end] + _encode_head(4, len(edited))
    for byte in edited:
        out += _encode_head(0, byte)
    return bytes(out)


def edit_nested(blob: bytes, edit: Callable[[bytes], bytes]) -> bytes:
    """Apply ``edit`` at the outermost layer of ``blob`` that it applies to.

    ``edit`` raises ``LookupError`` when what it changes is not in the bytes it is given. Then
    the next layer is tried: the family a study container wraps, or the container a frame
    embeds. Every container is sealed again around the edit.
    """
    try:
        return edit(blob)
    except LookupError:
        pass
    if blob.startswith(b"CAUSAL\0\0"):
        return edit_family(blob, lambda family: edit_nested(family, edit))
    if blob.startswith(b"ANTECEDENT-") and b"\x01" in blob:
        prefix = blob[: blob.index(b"\x01") + 1]
        if blob[len(prefix) :].startswith(b"CAUSAL\0\0"):
            # A frame whose body is one container: edit inside it and keep the prefix.
            return prefix + edit_nested(blob[len(prefix) :], edit)
        return edit_frame(blob, prefix, lambda family: edit_nested(family, edit))
    raise LookupError("the edit applies to no layer of the artifact")
