"""Bind a producer's declared generation to native evidence-ledger standing.

The producer adapter or host is responsible for authenticating the authority identity and for
asserting that the declared observations belong to that generation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from . import evidence_ledger as el
from .errors import CausalTypeError, CausalValueError

__all__ = ["EvidenceGenerationBinding", "check_evidence_generation", "register_evidence_generation"]


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class EvidenceGenerationBinding:
    """Versioned link between a producer authority and a native ledger result."""

    authority: str
    source: str
    result: str
    source_kind: str
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, wire: Mapping[str, Any]) -> EvidenceGenerationBinding:
        try:
            value = cls(**dict(wire))
        except (TypeError, ValueError) as error:
            raise CausalValueError(f"invalid evidence generation binding: {error}") from error
        if value.version != 1:
            raise CausalValueError("unsupported evidence generation binding version")
        return value

    @property
    def identity(self) -> str:
        """Digest to retain independently of this declaration."""
        return _digest(self.to_dict())


def register_evidence_generation(
    ledger: el.EvidenceLedger,
    *,
    authority_identity: str,
    source_kind: str,
    observations: Sequence[tuple[str, el.ObservationKey]],
    expected_count: int,
) -> EvidenceGenerationBinding:
    """Register a producer-attested source generation and its native ledger result.

    Authority and row-to-source association are supplied by the caller or a checked producer
    adapter; the ledger checks overlap and standing. A retry verifies any existing source and
    result exactly. The two operations are not atomic, so callers must serialize writes.
    """
    if not isinstance(ledger, el.EvidenceLedger):
        raise CausalTypeError("registration needs an EvidenceLedger")
    if (
        not isinstance(authority_identity, str)
        or len(authority_identity) != 64
        or any(c not in "0123456789abcdef" for c in authority_identity)
    ):
        raise CausalValueError("authority identity must be a lowercase 64-hex digest")
    rows = tuple(observations)
    ids = tuple(el.observation_id(domain, key) for domain, key in rows)
    if (
        not isinstance(expected_count, int)
        or isinstance(expected_count, bool)
        or expected_count <= 0
        or len(ids) != expected_count
        or len(set(ids)) != len(ids)
    ):
        raise CausalValueError(
            "declared row identities must be unique and match the positive sample size"
        )
    label = "evidence-generation-v1:" + authority_identity
    matches = [item for item in ledger.sources if item.label == label]
    if len(matches) > 1:
        raise CausalValueError("generation source label is ambiguous")
    if matches:
        existing = matches[0]
        if existing.status != "active" or not ledger._handle.source_matches_original(
            existing.id, label, source_kind, list(ids)
        ):
            raise CausalValueError("generation source aliases a different declaration")
        source = existing.id
    else:
        if any(record.label == label for record in ledger.results):
            raise CausalValueError("generation result label already exists without its source")
        source = ledger.add_source(el.SourceDeclaration(label, source_kind, observations=rows))
    records = [record for record in ledger.results if record.label == label]
    if len(records) > 1:
        raise CausalValueError("generation result label is ambiguous")
    if records:
        record = records[0]
        if ledger.standing(record.id) != "still_valid" or not ledger._handle.result_matches_repeat(
            record.id, label, source
        ):
            raise CausalValueError("generation result aliases a different declaration")
        result = record.id
    else:
        result = ledger.repeat_observations(label, [source], "decision")
    return EvidenceGenerationBinding(authority_identity, source, result, source_kind)


def check_evidence_generation(
    ledger: el.EvidenceLedger,
    binding: EvidenceGenerationBinding,
    *,
    retained_binding: str,
    expected_authority: str,
    expected_head: str,
) -> None:
    """Check retained binding, authority, trusted current head and native result standing.

    Historical replay does not require this check. Host publication must be atomic with respect
    to concurrent ledger revisions; this method checks the head before and after the read.
    """
    if not isinstance(ledger, el.EvidenceLedger) or not isinstance(
        binding, EvidenceGenerationBinding
    ):
        raise CausalTypeError("current use needs a ledger and evidence generation binding")
    if binding.version != 1:
        raise CausalValueError("unsupported evidence generation binding version")
    if binding.identity != retained_binding or binding.authority != expected_authority:
        raise CausalValueError("evidence binding differs from retained authority")
    if ledger.head != expected_head:
        raise CausalValueError("ledger head differs from the trusted current revision")
    source = next((s for s in ledger.sources if s.id == binding.source), None)
    record = ledger.result(binding.result)
    label = "evidence-generation-v1:" + binding.authority
    if (
        source is None
        or source.label != label
        or source.kind != binding.source_kind
        or source.lineage != "original"
        or record is None
        or record.label != label
        or record.sources != (binding.source,)
        or record.kind != "repeated_observation_use"
        or not ledger._handle.result_matches_repeat(record.id, label, binding.source)
    ):
        raise CausalValueError("evidence binding does not match the ledger source lineage")
    if source.status != "active" or ledger.standing(binding.result) != "still_valid":
        raise CausalValueError("evidence generation is no longer current in the ledger")
    if ledger.head != expected_head:
        raise CausalValueError("ledger head changed during current-use check")
