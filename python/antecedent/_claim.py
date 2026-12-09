"""One claim sentence. Identification.statement and result.claim() share this.

The sentences are authored in Rust (``antecedent._native``). This module gathers the
names a query object carries and the answer's kind and value, and reads the text back.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import _native
from ._verdict import verdict_for


def query_phrase(query: object) -> str:
    question = getattr(query, "question", None)
    target = getattr(query, "target", None)
    if type(query).__name__ == "Transport" and question is not None and isinstance(target, str):
        return _native.transport_phrase(query_phrase(question), target)
    treatment = getattr(query, "treatment", None)
    outcome = getattr(query, "outcome", None)
    named = isinstance(treatment, str) and isinstance(outcome, str)
    mediators = getattr(query, "mediators", None) if named else None
    modifiers = getattr(query, "modifiers", None) if named else None
    modifier = getattr(query, "modifier", None) if named else None
    given = (
        [str(item) for item in modifiers]
        if modifiers
        else [modifier]
        if isinstance(modifier, str)
        else []
    )
    return _native.query_phrase(
        type(query).__name__,
        treatment if named else None,
        outcome if named else None,
        [str(item) for item in mediators] if mediators else [],
        given,
    )


def identification_statement(
    query: object,
    status: str,
    method: str | None,
    adjustment_set: Sequence[str],
) -> str:
    """One-sentence identification state. Data, not a display hook."""
    verdict_for(status)  # warns on a status the native model does not label
    return _native.identification_statement(
        query_phrase(query), status, method, [str(name) for name in adjustment_set]
    )


def result_claim(
    *,
    query: object | None,
    status: str,
    method: str | None,
    adjustment_set: Sequence[str],
    answer: Any,
    calibration: str | None,
) -> str:
    """Identification sentence plus the executed answer and calibration line."""
    verdict_for(status)
    bounds = getattr(answer, "bounds", None)
    value = getattr(answer, "value", None)
    return _native.result_claim(
        "this query" if query is None else query_phrase(query),
        status,
        method,
        [str(name) for name in adjustment_set],
        getattr(answer, "kind", None),
        None if value is None else float(value),
        None if bounds is None else (float(bounds[0]), float(bounds[1])),
        getattr(answer, "detail", None),
        calibration,
    )
