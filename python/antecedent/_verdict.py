"""Single identification renderer keyed by exact Rust Debug status strings.

Every human-readable identification label — ``Identification.verdict`` /
``statement``, ``IdentificationView`` / ``AnalysisResult`` reprs, and the
notebook HTML banner — comes from the Rust support model through
``antecedent._native.identification_label``. This module holds no verdict
table: it reads the label and warns on a status the native model does not know.
"""

from __future__ import annotations

import warnings
from typing import Literal

from . import _native

Tone = Literal["identified", "caution", "not_identified", "noncausal"]


def _warn_unknown(status: str) -> None:
    warnings.warn(
        f"unrecognized identification status {status!r}; treating as not identified",
        RuntimeWarning,
        stacklevel=4,
    )


def _label(status: str) -> tuple[str, str | None, Tone, str]:
    label = _native.identification_label(status)
    if label is None:
        _warn_unknown(status)
        label = _native.identification_label("NotIdentified")
        assert label is not None
    return label


def known_statuses() -> tuple[str, ...]:
    """Every status string the native support model labels."""
    return tuple(_native.identification_label_statuses())


def verdict_for(status: str) -> str:
    """Exact lookup. Unknown statuses warn and close as not identified."""
    return _label(status)[0]


def describe_status(status: str) -> str:
    """Verdict plus its restriction qualifier, e.g. ``identified under parametric restrictions``."""
    return _label(status)[3]


def verdict_tone(status: str) -> Tone:
    """Display tone: identified, caution (partial / graph-dependent), or not identified."""
    return _label(status)[2]
