"""The omitted-default table, read from the Rust study builder.

``analyze`` / ``prepare`` and ``estimation.analyze_many`` / ``estimation.prepare_many``
preserve omitted scientific defaults: an omitted ``refute`` or inference budget reaches
the study builder as omitted, and the builder applies this table, its
latency-tier mapping, and its refute downgrade. This module exposes what the
builder would use, for display and for tests.
"""

from __future__ import annotations

from typing import Any

from ._native import default_user_threads, method_defaults, omitted_defaults

#: ``bootstrap`` (on routes that resample), ``refute`` (before any cell
#: downgrade), ``latency`` (never injected), the Bayesian draw budgets, the
#: default propensity ``overlap`` clip/trim, and the transport query inference
#: settings. Every Python-side default of these is read from here.
OMITTED: dict[str, Any] = omitted_defaults()

#: Keyword defaults of the native methods that carry their own engine configuration or binding
#: constant, grouped by method. Python signatures read their numbers from here.
METHOD: dict[str, dict[str, Any]] = method_defaults()

TEMPORAL_QUERY_KINDS = frozenset({"pulse", "sustained", "temporal_mediation"})


def resolve_threads(threads: int | None) -> int:
    """Omitted ``threads`` uses the machine; ``threads=1`` remains an explicit pin."""
    if threads is None:
        return int(default_user_threads())
    if threads < 1:
        raise ValueError("threads must be >= 1")
    return int(threads)


def is_temporal_query(query: Any = None, *, kind: str = "") -> bool:
    """True when the query carries temporal structure or a temporal kind tag."""
    resolved = kind or getattr(query, "kind", "") or ""
    return bool(getattr(query, "is_temporal", False)) or resolved in TEMPORAL_QUERY_KINDS
