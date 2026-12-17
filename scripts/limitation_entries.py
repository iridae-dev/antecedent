"""One reader for limitation entries and structured bounds.

A limitation in a proof or operation record is either a string or an inline table
`{ text = "...", disposition = "bounded" | "external" | "assigned", owner = "..." }`.
A site or collection concern may carry `bound = { kind, reason, owner }` with the
same kinds. Every reader of these fields goes through this module so both forms
are accepted everywhere.
"""
from __future__ import annotations

KINDS = ("bounded", "external", "assigned")
ENTRY_KEYS = {"text", "disposition", "owner"}
BOUND_KEYS = {"kind", "reason", "owner"}


def text(entry) -> str:
    """The prose of a limitation, whichever form it has."""
    return entry["text"] if isinstance(entry, dict) else entry


def texts(entries) -> list:
    return [text(entry) for entry in entries]


def entry_problems(entry, open_work=None) -> list[str]:
    """Why `entry` is not a valid limitation; an empty list when it is."""
    if isinstance(entry, str):
        return [] if entry.strip() else ["blank limitation"]
    if not isinstance(entry, dict):
        return [f"limitation must be a string or a table, not {type(entry).__name__}"]
    problems = []
    extra = set(entry) - ENTRY_KEYS
    if extra or "text" not in entry or "disposition" not in entry:
        problems.append(f"limitation table needs text and disposition and only {sorted(ENTRY_KEYS)}")
        return problems
    if not isinstance(entry["text"], str) or not entry["text"].strip():
        problems.append("limitation text is blank")
    problems += _kind_problems(entry["disposition"], entry.get("owner"), open_work, ())
    return problems


def bound_problems(bound, open_work, reserved=()) -> list[str]:
    """Why a site or concern `bound` is invalid; `reserved` owners may not receive assignments."""
    if not isinstance(bound, dict):
        return ["bound must be a table {kind, reason, owner?}"]
    extra = set(bound) - BOUND_KEYS
    if extra or {"kind", "reason"} - set(bound):
        return [f"bound needs kind and reason and only {sorted(BOUND_KEYS)}"]
    problems = []
    if not isinstance(bound["reason"], str) or not bound["reason"].strip():
        problems.append("bound reason is blank")
    return problems + _kind_problems(bound["kind"], bound.get("owner"), open_work, reserved)


def _kind_problems(kind, owner, open_work, reserved) -> list[str]:
    if kind not in KINDS:
        return [f"unknown disposition {kind!r}, expected one of {list(KINDS)}"]
    if kind != "assigned":
        return [] if owner is None else [f"a {kind} disposition takes no owner"]
    if not isinstance(owner, str) or not owner.strip():
        return ["an assigned disposition needs an owner"]
    if open_work is not None and owner not in open_work:
        return [f"owner {owner} is not open work"]
    if owner in reserved:
        return [f"owner {owner} is the item whose evidence this bound would excuse"]
    return []
