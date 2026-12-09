"""Written carries of a measurement, anchored to exact executed receipts.

A row holds the anchor receipts and at most one carry span (`scripts/carry_spans.py`): the
judgment over the whole of the anchor to the tree it was written at. A new judgment replaces
the span; a measurement's output equivalence is its probe attestation, which replays the digest.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import collections
import json
import os
import subprocess
import tempfile
from pathlib import Path

import measurement_probe as probe
from _repo import load_toml
from carry_spans import render_span, valid_span

LEDGER = "assurance/measurement/measurement_judgments.toml"
RECEIPT_FIELDS = ("measurement_receipt", "probe_receipt")
REVIEW_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    subprocess.CalledProcessError,
)


def rows(root: Path) -> list[dict]:
    path = root / LEDGER
    return load_toml(path).get("judgment", []) if path.is_file() else []


def hex_digest(value: object) -> bool:
    return isinstance(value, str) and probe.FINGERPRINT.fullmatch(value) is not None


def shape(row: dict) -> bool:
    fields = {"record_id", "measurement_digest", "measurement_receipt", "carry"}
    return (
        fields <= row.keys() <= fields | {"probe_receipt"}
        and isinstance(row["record_id"], str)
        and bool(row["record_id"])
        and all(
            hex_digest(row[key])
            for key in (*RECEIPT_FIELDS, "measurement_digest")
            if key in row
        )
        and valid_span(row["carry"])
        and row["carry"]["kind"] == "judgment"
    )


def key(row: dict) -> tuple[str, str]:
    return row["record_id"], row["measurement_digest"]


def load(root: Path) -> tuple[dict[tuple[str, str], dict], list[str]]:
    valid: dict[tuple[str, str], dict] = {}
    problems: list[str] = []
    duplicates: set[tuple[str, str]] = set()
    for number, row in enumerate(rows(root), 1):
        if not isinstance(row, dict) or not shape(row):
            problems.append(f"{LEDGER} row {number}: invalid anchored judgment span")
        elif key(row) in valid:
            duplicates.add(key(row))
            problems.append(
                f"{LEDGER} row {number}: duplicate judgment for {row['record_id']}"
            )
        else:
            valid[key(row)] = row
    for duplicate in duplicates:
        del valid[duplicate]
    return valid, problems


def references(root: Path) -> set[str]:
    """Keep anchor receipts reachable after another measurement or probe replaces an alias."""
    judgments, _ = load(root)
    return {
        row[field]
        for row in judgments.values()
        for field in RECEIPT_FIELDS
        if field in row
    }


def exact_receipt(checker, binding: dict, reference: str) -> dict:
    receipt = checker.prior_receipt(binding, reference)
    if (receipt.get("nix_build") or {}).get("execution") != "exact-binary":
        raise ValueError("prior evidence does not attest execution of the exact binary")
    return receipt


def receipt_address(checker, reference: str) -> str:
    address = (
        checker.pass_index.get(reference)
        if reference.startswith("pass:")
        else reference
    )
    if not hex_digest(address):
        raise ValueError("no content-addressed prior receipt")
    return address


def failed_probe(record: dict, attestations: list[dict]) -> bool:
    return any(
        row.get("record_id") == record["id"]
        and row.get("measurement_sha") == record["measurement_sha"]
        and row.get("result") == "mismatch"
        for row in attestations
    )


def source_binding(checker, record: dict, judgment: dict) -> tuple[dict, str]:
    from evidence_earning import measurement_binding, probe_binding
    from evidence_platforms import receipt_platform

    bound = measurement_binding(record)
    if bound["measurement_digest"] != judgment["measurement_digest"]:
        raise ValueError("the judgment belongs to another measurement")
    reference = judgment["measurement_receipt"]
    measurement = exact_receipt(checker, bound, reference)
    if probed := judgment.get("probe_receipt"):
        probe_record = checker.load(probed).get("record") or {}
        attestation = {
            "record_id": probe_record.get("key"),
            "measurement_sha": probe_record.get("measurement"),
            "dependency_manifest": probed,
            **{
                key: probe_record.get(key)
                for key in (
                    "fingerprint",
                    "sha",
                    "k",
                    "bound",
                    "result",
                    "measurement_digest",
                )
            },
        }
        if not probe.covers(record, attestation):
            raise ValueError("prior probe does not reproduce this exact measurement")
        bound, reference = probe_binding(attestation), probed
        prior_probe = exact_receipt(checker, bound, reference)
        if receipt_platform(prior_probe["nix_build"]) != receipt_platform(
            measurement["nix_build"]
        ):
            raise ValueError("prior probe used another measurement platform")
    if not hex_digest(bound.get("fingerprint")):
        raise ValueError("prior receipt has no valid dependency fingerprint")
    return bound, reference


def review(
    checker, record: dict, judgment: dict, attestations: list[dict], *, legacy=None
) -> tuple[str, str]:
    """Bind the receipt's current selected inputs, with support for older written carries."""
    if failed_probe(record, attestations):
        raise ValueError("the recorded probe found a mismatch")
    bound, reference = source_binding(checker, record, judgment)
    start = bound["fingerprint"]
    if "carry" in judgment and judgment["carry"]["from_fingerprint"] != start:
        raise ValueError("judgment span does not begin at its prior receipt")
    context = [judgment["measurement_receipt"]]
    if legacy is not None:
        from evidence_fingerprint import coverage_fingerprint

        current = coverage_fingerprint(legacy, record)
        if not hex_digest(current):
            raise ValueError(
                "no comparable legacy dependency fingerprint for this measurement"
            )
        context.append(current)
    reviewed = checker.judgment_fingerprint(
        bound,
        reference,
        context=context,
        project=legacy is None,
    )
    return start, reviewed


def changed_inputs(checker, record: dict, judgment: dict) -> list[str]:
    """What changed since the anchor, as the manifest checker reports it over the receipt's own
    inputs: the whole of anchor to tree, never the part since an earlier carry."""
    bound, reference = source_binding(checker, record, judgment)
    return list(checker.check(bound, reference).get("reasons", []))


def new_anchor(checker, record: dict, attestations: list[dict]) -> dict:
    from evidence_earning import measurement_digest

    row = {
        "record_id": record["id"],
        "measurement_digest": measurement_digest(record),
        "measurement_receipt": receipt_address(
            checker, record.get("dependency_manifest") or ""
        ),
    }
    source_binding(checker, record, row)
    for attestation in sorted(
        attestations, key=lambda item: str(item.get("sha")), reverse=True
    ):
        if not attestation.get("dependency_manifest") or not probe.covers(
            record, attestation
        ):
            continue
        try:
            address = receipt_address(checker, attestation["dependency_manifest"])
            candidate = {**row, "probe_receipt": address}
            source_binding(checker, record, candidate)
        except REVIEW_ERRORS:
            continue
        return candidate
    return row


def render(judgments: dict[tuple[str, str], dict]) -> str:
    lines = [
        "# Written carries of executed measurement evidence. Write with measurement_status.py justify."
    ]
    for _, row in sorted(judgments.items()):
        lines.extend(("", "[[judgment]]"))
        for field in ("record_id", "measurement_digest", *RECEIPT_FIELDS):
            if field in row:
                lines.append(f"{field} = {json.dumps(row[field])}")
        lines.append(f"carry = {render_span(row['carry'])}")
    return "\n".join(lines) + "\n"


def write(root: Path, updates: dict[tuple[str, str], dict]) -> None:
    from evidence_objects import locked

    path = root / LEDGER
    with locked(root):
        existing, problems = load(root)
        if problems:
            raise ValueError("cannot extend malformed measurement judgments")
        for index, row in updates.items():
            if not shape(row) or key(row) != index:
                raise ValueError("cannot save an invalid measurement judgment")
            earlier = existing.get(index)
            anchors = ("measurement_receipt", "probe_receipt")
            if earlier is not None and any(
                earlier.get(field) != row.get(field) for field in anchors
            ):
                raise ValueError(
                    f"{row['record_id']}: judgment anchor changed during review"
                )
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, delete=False, encoding="utf-8"
        ) as output:
            output.write(render(existing | updates))
        scratch = Path(output.name)
        try:
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def by_record(attestations: list[dict]) -> dict[str, list[dict]]:
    grouped = collections.defaultdict(list)
    for row in attestations:
        grouped[row.get("record_id")].append(row)
    return grouped
