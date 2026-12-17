"""A relational nuisance learner and the view each of its folds may read.

The learner declares the tables, relationships and entity identities it may read, and a
per-entity time cutoff. Each fold path opens only that view. A held-out label and a column
past its cutoff are refused. The result carries the snapshot and the information scope.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import _native
from .errors import CausalValueError

__all__ = ["FoldView", "RelationalLearnerRefusal", "read_fold"]

PATHS = ("cross_fit", "assigned", "weighted", "selected")


class RelationalLearnerRefusal(CausalValueError):
    """A fold was asked for a column its view does not contain."""

    def __init__(self, message: str, *, reason: str, view: FoldView | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.view = view


@dataclass(frozen=True, slots=True)
class FoldView:
    """One fold: the snapshot, the columns it may read, and the value when a read succeeded."""

    snapshot: str
    path: str
    tables: tuple[str, ...]
    readable: tuple[tuple[str, str], ...]
    excluded: tuple[tuple[str, str], ...]
    value: float | None


def _pairs(columns: Sequence[Mapping[str, str]]) -> tuple[tuple[str, str], ...]:
    return tuple((str(column["table"]), str(column["name"])) for column in columns)


def _view(body: Mapping[str, Any]) -> FoldView:
    return FoldView(
        snapshot=str(body["snapshot"]),
        path=str(body["path"]),
        tables=tuple(body["tables"]),
        readable=_pairs(body["readable"]),
        excluded=_pairs(body["excluded"]),
        value=None if body["value"] is None else float(body["value"]),
    )


def read_fold(
    *,
    snapshot: str,
    path: str,
    tables: Sequence[str],
    relationships: Sequence[Mapping[str, str]],
    cutoffs: Sequence[Mapping[str, Any]],
    inputs: Sequence[Mapping[str, Any]],
    label: Mapping[str, str],
    read: Mapping[str, str] | None = None,
) -> FoldView:
    """Open `path` on `snapshot` and read `read` when it is given.

    `path` is ``cross_fit``, ``assigned``, ``weighted`` or ``selected``. A held-out label and a
    column past its entity cutoff raise :class:`RelationalLearnerRefusal` with the typed reason.
    The returned view still carries the scope, including the columns the fold cannot read.
    """
    if path not in PATHS:
        raise CausalValueError(f"path must be one of {', '.join(PATHS)}, got {path!r}")
    request: dict[str, Any] = {
        "snapshot": snapshot,
        "path": path,
        "tables": list(tables),
        "relationships": [dict(item) for item in relationships],
        "cutoffs": [dict(item) for item in cutoffs],
        "inputs": [dict(item) for item in inputs],
        "label": dict(label),
    }
    if read is not None:
        request["read"] = dict(read)
    text, refusal = _native.relational_fold_read(json.dumps(request))
    body = json.loads(text) if text else None
    if refusal:
        detail = json.loads(refusal)
        view = _view(body) if body is not None else None
        raise RelationalLearnerRefusal(
            str(detail["message"]), reason=str(detail["reason"]), view=view
        )
    assert body is not None
    return _view(body)
