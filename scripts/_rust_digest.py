"""Shared digest helpers and the pinned digest table of the Rust execution audits.

Every `rust_execution_*` audit pins the digest of the Rust text it reviewed. The
pins live in `engineering/rust_execution_digests.json`, never in the audit
modules: an audit names a pin with `pin("<key>")` and compares it with the
digest of the live text. `scripts/rust_execution_digests.py` rewrites the table
(`--write`) and verifies it (`--check`), so no digest is edited by hand.

`compact` and `digest` are the one definition of "whitespace-stripped source"
and its SHA-256 for all of those audits.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "engineering" / "rust_execution_digests.json"

# Keys whose pins `--write` may replace, or None for the normal (verifying) mode.
_ADOPT: tuple[str, ...] | None = None
_ADOPTED: dict[str, str] = {}
_VISITED: set[str] = set()
# Live digest -> the pins it was compared with, and the digest each pin held.
_OFFERS: dict[str, list[tuple[str, str]]] = {}


def compact(text: str) -> str:
    """The text with every whitespace run removed."""
    return re.sub(r"\s+", "", text)


def sha_hex(data: str | bytes) -> str:
    """SHA-256 of `data` (text is UTF-8 encoded), as lower-case hex."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def digest(text: str) -> str:
    """SHA-256 of the whitespace-stripped `text`."""
    return sha_hex(compact(text))


def load_table(path: Path = TABLE) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_table(table: dict[str, str]) -> str:
    return json.dumps(dict(sorted(table.items())), indent=1) + "\n"


class Pin(str):
    """A pinned digest. It compares as the stored digest, except while the table
    is being rewritten, when a pin of a selected audit adopts the live digest."""

    key: str

    def __new__(cls, key: str, value: str):
        obj = super().__new__(cls, value)
        obj.key = key
        return obj

    def record(self, other: str) -> bool:
        """Compare with a live digest. A mismatch is remembered until :func:`commit_offers`."""
        return self == other

    def __eq__(self, other: object) -> bool:
        _VISITED.add(self.key)
        if _ADOPT is not None and isinstance(other, str) and self.key.startswith(_ADOPT):
            if str.__eq__(self, other):
                return True
            if other == sha_hex(""):
                # Several source readers return an empty body when a witness is absent.
                return False
            if other in _sibling_digests(self.key):
                # The text is another reviewed text of this audit: it is not this pin's text.
                return False
            # Record the unedited text. Adoption waits until every comparison is known,
            # so one text checked against several pins cannot overwrite the first.
            offers = _OFFERS.setdefault(other, [])
            if not any(key == self.key for key, _stored in offers):
                offers.append((self.key, str(self)))
            return False
        return str.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    __hash__ = str.__hash__


_TABLE: dict[str, str] | None = None


def _sibling_digests(key: str) -> frozenset[str]:
    """The digests the other pins of `key`'s audit hold."""
    global _TABLE
    if _TABLE is None:
        _TABLE = load_table()
    audit = key.partition(".")[0] + "."
    return frozenset(v for k, v in _TABLE.items() if k != key and k.startswith(audit))


def pin(key: str) -> Pin:
    """The pinned digest named `key` in the table."""
    global _TABLE
    if _TABLE is None:
        _TABLE = load_table()
    try:
        return Pin(key, _TABLE[key])
    except KeyError:
        if _ADOPT is not None and key.startswith(_ADOPT):
            return Pin(key, "")
        raise KeyError(f"no pinned digest {key!r}: run scripts/rust_execution_digests.py --write") from None


def adopting(prefixes: tuple[str, ...] | None) -> None:
    """Enter (or, with None, leave) the mode in which pins under `prefixes` adopt live digests."""
    global _ADOPT
    _ADOPT = prefixes
    _ADOPTED.clear()
    _VISITED.clear()
    _OFFERS.clear()


def recording() -> bool:
    """True while `--write` is collecting comparisons instead of deciding them one by one."""
    return _ADOPT is not None


def commit_offers() -> None:
    """Adopt recorded texts. A text compared with several pins refreshes every pin that
    held the same digest, and does not replace the first when the pins differ."""
    by_pin: dict[str, set[str]] = {}
    for live, pairs in _OFFERS.items():
        for key, _stored in pairs:
            by_pin.setdefault(key, set()).add(live)
    for live, pairs in _OFFERS.items():
        if any(len(by_pin[key]) != 1 for key, _stored in pairs):
            continue
        stored = {stored for _key, stored in pairs}
        if len(stored) != 1 or live in stored:
            continue
        if any(live in _sibling_digests(key) for key, _stored in pairs):
            continue
        for key, _stored in pairs:
            _ADOPTED[key] = live


def offer_unedited(texts: dict[str, str]) -> None:
    """Compare each pin with the digest of its unedited text, outside the audit's order."""
    table = _TABLE or {}
    for key, text in texts.items():
        Pin(key, table.get(key, "")).record(digest(text))


def adopted() -> dict[str, str]:
    return dict(_ADOPTED)


def visited() -> set[str]:
    return set(_VISITED)
