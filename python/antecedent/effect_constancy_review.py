"""Downstream advisory consumers of independently verified effect-constancy evidence.

Transport still needs identification. Prior preferences are data dependent and do not
support pooling. Policy agreement is a point comparison with no generalization guarantee.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from . import _native
from ._prepared_request import PreparedRequest
from .decision import Contract, Decision, MeanSource
from .errors import CausalValueError
from .execution import resolve_execution
from .external import ScientificQuantity
from .priors import CompatibilityReport, EstimandFingerprint, PriorCatalog
from .temporal import Contrast, EffectConstancyIdentity, EffectConstancyResult

__all__ = [
    "prepare_policy_review",
    "prepare_prior_ranking",
    "prepare_transport_diagnostic",
    "TransportDiagnostic",
    "PriorSourceRanking",
    "PolicyPartition",
    "PolicyReview",
    "transport_diagnostic",
    "rank_prior_sources",
    "policy_review",
]


def _request(source: EffectConstancyResult, request: Mapping[str, Any]) -> tuple[bytes, str, str]:
    artifact = bytes(source.export())
    text = json.dumps(request)
    return artifact, json.dumps(source.identity._wire()), text


@dataclass(frozen=True, slots=True)
class TransportDiagnostic:
    """Advisory transport diagnostic from verified effect-constancy evidence.

    Holds the source ``identity``, the oriented ``contrast``, the ``calibration`` and
    ``inference_claim`` labels and the ``caveats``. Transport identification is still required.
    """

    identity: EffectConstancyIdentity
    contrast: Contrast
    calibration: str
    inference_claim: str
    caveats: tuple[str, ...]
    separate_transport_identification_required: bool


@dataclass(frozen=True, slots=True)
class PriorSourceRanking:
    """Advisory ranking of prior sources against verified effect-constancy evidence.

    ``ranked`` orders the compatibility reports by ``scores``. The selection is data dependent,
    so posterior transfer is not supported (``posterior_transfer_supported``).
    """

    identity: EffectConstancyIdentity
    compatibility: tuple[CompatibilityReport, ...]
    scores: tuple[tuple[str, float], ...]
    ranked: tuple[CompatibilityReport, ...]
    calibration: str
    inference_claim: str
    caveats: tuple[str, ...]
    data_dependent_selection: bool
    posterior_transfer_supported: bool


@dataclass(frozen=True, slots=True)
class PolicyPartition:
    """One partition of a policy review: its label, coordinate, mean source and decision."""

    label: str
    coordinate: str
    source: MeanSource
    decision: Decision


@dataclass(frozen=True, slots=True)
class PolicyReview:
    """Advisory policy review over partitions of verified effect-constancy evidence.

    Lists each partition's decision and the leaders ``common_leaders`` they share. Agreement is
    a point comparison: ``generalization_guarantee`` is false.
    """

    identity: EffectConstancyIdentity
    partitions: tuple[PolicyPartition, ...]
    common_leaders: tuple[str, ...]
    calibration: str
    inference_claim: str
    caveats: tuple[str, ...]
    generalization_guarantee: bool


def transport_diagnostic(
    source: EffectConstancyResult, *, left: str, right: str
) -> TransportDiagnostic:
    """Original oriented covariance-aware Holm contrast, with unchanged family and caveats."""
    return _transport_diagnostic_result(
        _native.review_effect_constancy(
            *_transport_diagnostic_request(source, left=left, right=right)
        )
    )


def prepare_transport_diagnostic(
    source: EffectConstancyResult, *, left: str, right: str
) -> PreparedRequest[TransportDiagnostic]:
    """Verify source evidence once and prepare a published advisory review."""
    program = _native.prepare_effect_constancy_review(
        *_transport_diagnostic_request(source, left=left, right=right)
    )
    return PreparedRequest(program.run, _transport_diagnostic_result, resolve_execution(None))


def _transport_diagnostic_request(
    source: EffectConstancyResult, *, left: str, right: str
) -> tuple[bytes, str, str]:
    return _request(source, {"mode": "transport", "left": left, "right": right})


def _transport_diagnostic_result(raw: str) -> TransportDiagnostic:
    out = json.loads(raw)
    ev = out["evidence"]
    return TransportDiagnostic(
        EffectConstancyIdentity(**ev["identity"]),
        Contrast(**{("se" if k == "standard_error" else k): v for k, v in out["contrast"].items()}),
        ev["calibration"],
        ev["inference_claim"],
        tuple(ev["caveats"]),
        out["separate_transport_identification_required"],
    )


def rank_prior_sources(
    source: EffectConstancyResult,
    *,
    catalog: PriorCatalog,
    target: EstimandFingerprint,
    target_partition: str,
    partitions: Mapping[str, str],
    variables: Sequence[str] = (),
    tags: Mapping[str, str] | None = None,
    allow_unidentified: bool = False,
) -> PriorSourceRanking:
    """Original catalog filtering followed by explicit data-dependent effect proximity ranking."""
    return _rank_prior_sources_result(
        _native.review_effect_constancy(
            *_rank_prior_sources_request(
                source,
                catalog=catalog,
                target=target,
                target_partition=target_partition,
                partitions=partitions,
                variables=variables,
                tags=tags,
                allow_unidentified=allow_unidentified,
            )
        )
    )


def prepare_prior_ranking(
    source: EffectConstancyResult,
    *,
    catalog: PriorCatalog,
    target: EstimandFingerprint,
    target_partition: str,
    partitions: Mapping[str, str],
    variables: Sequence[str] = (),
    tags: Mapping[str, str] | None = None,
    allow_unidentified: bool = False,
) -> PreparedRequest[PriorSourceRanking]:
    """Verify source evidence once and prepare a published advisory review."""
    program = _native.prepare_effect_constancy_review(
        *_rank_prior_sources_request(
            source,
            catalog=catalog,
            target=target,
            target_partition=target_partition,
            partitions=partitions,
            variables=variables,
            tags=tags,
            allow_unidentified=allow_unidentified,
        )
    )
    return PreparedRequest(program.run, _rank_prior_sources_result, resolve_execution(None))


def _rank_prior_sources_request(
    source: EffectConstancyResult,
    *,
    catalog: PriorCatalog,
    target: EstimandFingerprint,
    target_partition: str,
    partitions: Mapping[str, str],
    variables: Sequence[str] = (),
    tags: Mapping[str, str] | None = None,
    allow_unidentified: bool = False,
) -> tuple[bytes, str, str]:
    if len(catalog.sources) > 1024 or len(partitions) > 1024:
        raise CausalValueError(
            "effect_constancy_consumer.invalid_request: catalog exceeds bounds",
            reason_code="invalid_argument",
        )
    return _request(
        source,
        {
            "mode": "prior",
            "sources": [
                {
                    "meta": s.meta.to_dict(),
                    "artifact": None if s.artifact is None else list(s.artifact),
                }
                for s in catalog.sources
            ],
            "target": {
                "estimand": asdict(target),
                "variables": list(variables),
                "tags": dict(tags or {}),
                "allow_unidentified": allow_unidentified,
            },
            "target_partition": target_partition,
            "bindings": [
                {"artifact_id": key, "partition": value} for key, value in partitions.items()
            ],
        },
    )


def _rank_prior_sources_result(raw: str) -> PriorSourceRanking:
    out = json.loads(raw)
    ev = out["evidence"]
    return PriorSourceRanking(
        EffectConstancyIdentity(**ev["identity"]),
        tuple(CompatibilityReport.from_dict(r) for r in out["compatibility"]),
        tuple((key, float(value)) for key, value in out["scores"]),
        tuple(CompatibilityReport.from_dict(r) for r in out["ranked"]),
        ev["calibration"],
        ev["inference_claim"],
        tuple(ev["caveats"]),
        out["data_dependent_selection"],
        out["posterior_transfer_supported"],
    )


def policy_review(
    source: EffectConstancyResult, *, contract: Contract, effect: ScientificQuantity
) -> PolicyReview:
    """Original affine mean-policy evaluation over every fully supported original partition."""
    return _policy_review_result(
        _native.review_effect_constancy(
            *_policy_review_request(source, contract=contract, effect=effect)
        ),
        contract,
        effect,
    )


def prepare_policy_review(
    source: EffectConstancyResult, *, contract: Contract, effect: ScientificQuantity
) -> PreparedRequest[PolicyReview]:
    """Verify source evidence once and prepare a published advisory review."""
    program = _native.prepare_effect_constancy_review(
        *_policy_review_request(source, contract=contract, effect=effect)
    )
    return PreparedRequest(
        program.run,
        lambda raw: _policy_review_result(raw, contract, effect),
        resolve_execution(None),
    )


def _policy_review_request(
    source: EffectConstancyResult, *, contract: Contract, effect: ScientificQuantity
) -> tuple[bytes, str, str]:
    return _request(
        source, {"mode": "policy", "contract": contract._wire(), "effect": effect._wire()}
    )


def _policy_review_result(raw: str, contract: Contract, effect: ScientificQuantity) -> PolicyReview:
    out = json.loads(raw)
    ev = out["evidence"]
    results = []
    for partition in out["partitions"]:
        body = partition["result"]
        means = MeanSource(
            (effect,),
            (float(partition["mean"]),),
            body["provider_id"],
            body["snapshot_id"],
            body["causal_contract_id"],
            body["rng_id"],
        )
        results.append(
            PolicyPartition(
                partition["label"], partition["coordinate"], means, Decision(contract, means, body)
            )
        )
    return PolicyReview(
        EffectConstancyIdentity(**ev["identity"]),
        tuple(results),
        tuple(out["common_leaders"]),
        ev["calibration"],
        ev["inference_claim"],
        tuple(ev["caveats"]),
        out["generalization_guarantee"],
    )
