"""Effect constancy across a declared time or region partition.

One question: does *the same defined effect* take the same value in every declared partition?
You supply one effect estimate and standard error per partition (disjoint periods or regions),
the shared effect definition, and, when the partition estimates are dependent, their full
covariance. The test is a global heterogeneity statistic (Cochran's ``Q`` for independent
partitions, the Wald chi-square of the contrasts against the first partition when a covariance
is supplied) with per-pair contrasts adjusted by Holm's step-down procedure::

    from antecedent import temporal

    effect = temporal.EffectEstimand("ate_difference", "outcome_units", "treat_vs_control", "h2")
    result = temporal.effect_constancy(
        [("p1", 1.0, 0.5), ("p2", 2.0, 0.5)], estimand=effect
    )
    result.statistic, result.p_value, result.conclusion      # 2.0, 0.157..., NOT_REJECTED
    again = temporal.consume_effect_constancy_artifact(result.export(), expected_identity=result.identity)

What the answer is **not**:

* Failing to reject (:attr:`ConstancyConclusion.NOT_REJECTED`) never proves the effect is
  constant. It is the absence of evidence against the null at the stated level.
* The test's Type I error and power are **not_measured** (``calibration == "not_measured"``): no
  false-positive or power claim is made, and the result grants no causal or interval support.
  The claim is a point (``inference_claim == "point_only"``).
* The null (the effect is equal across all declared partitions) is frozen; it is not a
  parameter.

Partitions that change the effect definition, units, regime or population refuse the global
test (:class:`TemporalRefusal`, ``reason_code="route_not_supported"``, detail
``effect_constancy.incompatible_partitions``). Partitions are put in label order before any
arithmetic, so permuting the input (and a covariance consistently) gives bit-identical output.

Every statistic, identity digest, refusal rule and artifact is computed in Rust; this module
builds the declaration and presents the result. The exported artifact is a checksummed
container whose consumer recomputes the statistic, p-value and Holm values from the embedded
effects, standard errors and covariance. Pass the :attr:`EffectConstancyResult.identity` you
retained out-of-band as ``expected_identity=`` to refuse a *resealed* change of partition identity,
estimand, covariance, null or multiplicity family.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from antecedent import _reason_details

from . import _native, _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._columns import coerce_fields
from ._deprecation import fields_deprecated
from ._native import consume_effect_constancy_artifact as _consume
from ._prepared_request import PreparedRequest
from ._refusal import raise_refusal
from ._scientific import ScientificResult
from ._validate import non_finite_refusal, real
from ._validate import nonempty_name as _name
from .errors import CausalTypeError, CausalValueError, StructuredRefusal
from .execution import resolve_execution

if TYPE_CHECKING:
    from ._artifact_protocol import ExportedArtifact


def require_ordinary_temporal_curve_posterior(
    serial_error_model: Literal["unmodeled", "independent_innovations"] = "unmodeled",
) -> None:
    """Require the ordinary-likelihood reading of a temporal response-curve posterior.

    The temporal curve posterior is a tempered generalized posterior: each horizon's Gaussian
    working likelihood is divided by a long-run-variance factor so serially dependent
    innovations do not make the interval too narrow. It is not the posterior of a joint law of
    the series. With ``"unmodeled"`` serial dependence this refuses
    (``distribution_meaning_mismatch``, ``temporal_curve.ordinary_posterior_not_supported``) and names the
    next attempt: attest independent innovations given the modelled history, add an explicit
    autoregressive innovation law to the likelihood, or read the tempered posterior as a
    generalized posterior. ``"independent_innovations"`` is the caller's attestation that
    supports the ordinary reading; it is never inferred.
    """
    _native.require_ordinary_temporal_curve_posterior_native(serial_error_model)


__all__ = [
    "prepare_effect_constancy",
    "require_ordinary_temporal_curve_posterior",
    "ConstancyConclusion",
    "Contrast",
    "EffectConstancyIdentity",
    "EffectConstancyResult",
    "EffectEstimand",
    "Partition",
    "PartitionEffect",
    "TemporalRefusal",
    "consume_effect_constancy_artifact",
    "effect_constancy",
]

#: Frozen null of the global test; it is not configurable.
NULL = "effect equal across all declared partitions"
_SUPPORT = ("supported", "partial", "unsupported")
_MAX_PARTITIONS = 1024


class TemporalRefusal(StructuredRefusal):
    """A :class:`StructuredRefusal` for the structured Rust refusal fields.

    ``reason_code`` and ``remedy`` are the inherited, registered fields; ``detail`` is the
    namespaced ``family.slot`` slot (for example ``effect_constancy.incompatible_partitions``
    or ``temporal_counterfactual.unpaired_histories``). ``witness`` is the refusing witness
    the evaluator retained (unit, history, world, node, residual, bound) and
    ``missing_gates`` / ``missing_factors`` list what a unsupported transported route lacks.
    """

    def __init__(self, refusal: Mapping[str, Any]) -> None:
        super().__init__(refusal)
        #: The refusing witness as a mapping, when the evaluator retained one.
        self.witness: Mapping[str, Any] | None = refusal.get("witness")
        #: Prerequisite gates a unsupported route lacks, in a fixed order.
        self.missing_gates: tuple[str, ...] = tuple(refusal.get("missing_gates", ()))
        #: Regime factors (``source:<regime>`` / ``target:<regime>``) the evidence map lacks.
        self.missing_factors: tuple[str, ...] = tuple(refusal.get("missing_factors", ()))


class ConstancyConclusion(StrEnum):
    """Decision of the global test at the declared level."""

    #: The null was not rejected. This does **not** establish constancy.
    NOT_REJECTED = "not_rejected"
    #: The null was rejected: the effect differs across partitions.
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class EffectEstimand:
    """The effect every partition must estimate, identically.

    ``estimand`` defines the effect (for example ``"ate_difference"``), ``units`` its scale,
    ``regime`` the intervention contrast and ``population`` the population and horizon.
    Partitions that disagree on any of the four refuse the global test.
    """

    estimand: str
    units: str
    regime: str
    population: str

    def __post_init__(self) -> None:
        for field_name in ("estimand", "units", "regime", "population"):
            _name(getattr(self, field_name), field_name)

    def _wire(self) -> dict[str, str]:
        return {
            "estimand": self.estimand,
            "units": self.units,
            "regime": self.regime,
            "population": self.population,
        }


@dataclass(frozen=True, slots=True)
class Partition:
    """One partition's effect estimate.

    ``coordinate`` is the partition's typed coordinate (a period or region identifier); when
    omitted it is derived as ``"<kind>:<label>"`` from the ``coordinate=`` kind given to
    :func:`effect_constancy`. ``estimand`` overrides the shared one for this partition (a
    partition that changes it refuses the test). ``support`` is ``"supported"``,
    ``"partial"`` or ``"unsupported"``; an unsupported partition refuses.
    """

    label: str
    effect: float
    se: float
    coordinate: str | None = None
    estimand: EffectEstimand | None = None
    support: str = "supported"

    def __post_init__(self) -> None:
        _name(self.label, "label")
        if self.support not in _SUPPORT:
            raise CausalValueError(f"support must be one of {_SUPPORT}")
        if self.coordinate is not None:
            _name(self.coordinate, "coordinate")
        if self.estimand is not None and not isinstance(self.estimand, EffectEstimand):
            raise CausalTypeError("estimand must be an EffectEstimand")
        coerce_fields(self, effect=_finite_estimate(self.effect, "effect"))
        coerce_fields(self, se=_finite_estimate(self.se, "se"))


_finite_estimate = partial(
    real,
    finite=True,
    non_finite=non_finite_refusal(
        TemporalRefusal, stage="test", detail=_reason_details.effect_constancy.NON_FINITE_ESTIMATE
    ),
)


def _partition(item: Partition | Mapping[str, Any] | Sequence[Any]) -> Partition:
    if isinstance(item, Partition):
        return item
    if isinstance(item, Mapping):
        try:
            return Partition(**dict(item))
        except TypeError as error:
            raise CausalTypeError(f"a partition mapping has unexpected keys: {error}") from error
    if isinstance(item, Sequence) and not isinstance(item, str) and len(item) in (3, 4):
        return Partition(*item)
    raise CausalTypeError(
        "a partition is a Partition, a mapping with label/effect/se, or a "
        "(label, effect, se[, coordinate]) tuple"
    )


@dataclass(frozen=True, slots=True)
class PartitionEffect:
    """One partition as reported, in canonical (label) order."""

    label: str
    coordinate: str
    support: str
    effect: float
    se: float


@dataclass(frozen=True, slots=True)
class Contrast:
    """One multiplicity-adjusted contrast ``effect(left) - effect(right)``."""

    left: str
    right: str
    difference: float
    se: float
    z: float
    p_value: float
    #: Holm-adjusted p-value over the declared family.
    p_holm: float
    #: Whether ``p_holm`` is below the level.
    rejected: bool


@dataclass(frozen=True, slots=True)
class EffectConstancyIdentity:
    """Identity digests a consumer retains independently of the artifact bytes.

    Each is BLAKE3 over a canonical encoding in label order. Pass it to
    :func:`consume_effect_constancy_artifact` as ``expected_identity=``.
    """

    partition_id: str
    estimand_id: str
    covariance_id: str
    null: str
    family_id: str
    evidence_id: str
    digest: str

    def _wire(self) -> dict[str, str]:
        return {
            "partition_id": self.partition_id,
            "estimand_id": self.estimand_id,
            "covariance_id": self.covariance_id,
            "null": self.null,
            "family_id": self.family_id,
            "evidence_id": self.evidence_id,
            "digest": self.digest,
        }


@fields_deprecated(calibration="measurement")
@dataclass(frozen=True, slots=True)
class EffectConstancyResult(ScientificResult):
    """The global constancy test, its per-partition table and its portable artifact.

    ``partitions`` carries each partition's effect (canonical label order) so transport
    diagnostics, prior transfer and policy generalization can consume them directly.
    ``conclusion`` is never a proof of constancy and ``calibration`` is ``"not_measured"``;
    read :attr:`caveats`. ``pooled_effect`` is the inverse-variance pooled effect and exists
    only for independent partitions.
    """

    null: str
    estimand: EffectEstimand
    partitions: tuple[PartitionEffect, ...]
    statistic_kind: str
    statistic: float
    degrees_of_freedom: int
    p_value: float
    alpha: float
    conclusion: ConstancyConclusion
    dependence: str
    family: str
    reference: str | None
    contrasts: tuple[Contrast, ...]
    pooled_effect: float | None
    caveats: tuple[str, ...]
    calibration: str
    inference_claim: str
    identity: EffectConstancyIdentity
    _artifact_bytes: bytes
    #: The measurement of the unit the test ran under, as the native result carries it.
    _measurement: Any = field(default=None, repr=False, compare=False)

    @artifact_export
    def export(self) -> ExportedArtifact[EffectConstancyResult]:
        """The checksummed ``effect_constancy_v1`` artifact."""
        return artifact_from_receipt(self, self._artifact_bytes)

    def table(self) -> list[dict[str, Any]]:
        """The per-partition table: label, coordinate, support, effect and standard error."""
        return [
            {
                "label": p.label,
                "coordinate": p.coordinate,
                "support": p.support,
                "effect": p.effect,
                "se": p.se,
            }
            for p in self.partitions
        ]

    def to_dict(self) -> dict[str, Any]:
        """A plain, JSON-serializable summary (no artifact bytes)."""
        return {
            "null": self.null,
            "statistic_kind": self.statistic_kind,
            "statistic": self.statistic,
            "degrees_of_freedom": self.degrees_of_freedom,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "conclusion": self.conclusion.value,
            "calibration": self.calibration,
            "inference_claim": self.inference_claim,
            "partitions": self.table(),
            "contrasts": [
                {
                    "left": c.left,
                    "right": c.right,
                    "difference": c.difference,
                    "se": c.se,
                    "z": c.z,
                    "p_value": c.p_value,
                    "p_holm": c.p_holm,
                    "rejected": c.rejected,
                }
                for c in self.contrasts
            ],
            "caveats": list(self.caveats),
            "identity": self.identity._wire(),
        }


def _result(report_json: str, artifact: bytes) -> EffectConstancyResult:
    artifact = container_bytes(artifact)
    report = json.loads(report_json)
    result = report["result"]
    family = report["family"]
    return EffectConstancyResult(
        null=report["null"],
        estimand=EffectEstimand(**report["estimand"]),
        partitions=tuple(
            PartitionEffect(
                label=p["label"],
                coordinate=p["coordinate"],
                support=p["support"],
                effect=float(p["effect"]),
                se=float(p["standard_error"]),
            )
            for p in report["partitions"]
        ),
        statistic_kind=result["statistic_kind"],
        statistic=float(result["statistic"]),
        degrees_of_freedom=int(result["degrees_of_freedom"]),
        p_value=float(result["p_value"]),
        alpha=float(report["alpha"]),
        conclusion=ConstancyConclusion(result["conclusion"]),
        dependence=report["dependence"],
        family=family["kind"],
        reference=family["reference"],
        contrasts=tuple(
            Contrast(
                left=c["left"],
                right=c["right"],
                difference=float(c["difference"]),
                se=float(c["standard_error"]),
                z=float(c["z"]),
                p_value=float(c["p_value"]),
                p_holm=float(c["p_holm"]),
                rejected=bool(c["rejected"]),
            )
            for c in result["contrasts"]
        ),
        pooled_effect=None if result["pooled_effect"] is None else float(result["pooled_effect"]),
        caveats=tuple(report["caveats"]),
        calibration=report["calibration"],
        inference_claim=report["inference_claim"],
        identity=EffectConstancyIdentity(**report["identity"]),
        _artifact_bytes=artifact,
        _measurement=report.get("measurement"),
    )


def _covariance(covariance: Any) -> list[float]:
    """Row-major flattening; Rust owns the shape, symmetry and definiteness rules."""
    try:
        flat = np.asarray(covariance, dtype=np.float64).ravel()
    except (TypeError, ValueError) as error:
        raise CausalTypeError("covariance must be a numeric square matrix") from error
    if not np.all(np.isfinite(flat)):
        # JSON cannot carry a non-finite number, so this one rule is applied here with the
        # same code and detail the Rust test reports.
        raise TemporalRefusal(
            {
                "code": "invalid_argument",
                "stage": "test",
                "detail": _reason_details.effect_constancy.INVALID_COVARIANCE,
                "message": "the covariance has a non-finite entry",
            }
        )
    return [float(x) for x in flat]


def effect_constancy(
    partitions: Sequence[Partition | Mapping[str, Any] | Sequence[Any]],
    *,
    estimand: EffectEstimand | None = None,
    covariance: Any = None,
    against: str | None = None,
    alpha: float = 0.05,
    coordinate: str = "partition",
) -> EffectConstancyResult:
    """Test whether one effect is constant across the declared ``partitions``.

    ``partitions`` are :class:`Partition` objects, ``{"label", "effect", "se"}`` mappings or
    ``(label, effect, se)`` tuples; their order does not matter. ``estimand`` is the effect
    definition shared by every partition that does not carry its own; every partition must end
    up with one, and they must all be equal. ``covariance`` is the full ``k x k`` covariance of
    the estimates *in the order supplied* (omit it only when the partitions use disjoint,
    independent evidence); its diagonal must equal the squared standard errors. ``against``
    names a reference partition for the multiplicity family (every other partition against
    it); otherwise every pair is tested. ``alpha`` is the level of the decisions and
    ``coordinate`` the kind used to derive a missing partition coordinate
    (``"<kind>:<label>"``).

    Raises :class:`TemporalRefusal` (a :class:`~antecedent.errors.CausalUnsupportedError`) for
    incompatible partitions (``route_not_supported``,
    ``effect_constancy.incompatible_partitions`` / ``.unsupported_partition``) and for invalid
    numbers (``invalid_argument``: ``.too_few_partitions``, ``.invalid_covariance``,
    ``.invalid_standard_error``, ``.unknown_reference``, ``.invalid_alpha``, ...).
    """
    request = _constancy_request(partitions, estimand, covariance, against, alpha, coordinate)
    return _prepared_result(_native.evaluate_effect_constancy(request, "effect_constancy"))


def prepare_effect_constancy(
    partitions: Sequence[Partition | Mapping[str, Any] | Sequence[Any]],
    *,
    estimand: EffectEstimand | None = None,
    covariance: Any = None,
    against: str | None = None,
    alpha: float = 0.05,
    coordinate: str = "partition",
) -> PreparedRequest[EffectConstancyResult]:
    """Bind the inputs for repeated :func:`effect_constancy` calls without running the estimator."""
    request = _constancy_request(partitions, estimand, covariance, against, alpha, coordinate)
    execution = resolve_execution(None)
    program = execution._call(_native.prepare_effect_constancy, request, "effect_constancy")
    return PreparedRequest(program.run, _prepared_result, execution)


def _constancy_request(
    partitions: Sequence[Partition | Mapping[str, Any] | Sequence[Any]],
    estimand: EffectEstimand | None,
    covariance: Any,
    against: str | None,
    alpha: float,
    coordinate: str,
) -> str:
    if isinstance(partitions, str | bytes) or not isinstance(partitions, Sequence):
        raise CausalTypeError("partitions must be a sequence")
    if estimand is not None and not isinstance(estimand, EffectEstimand):
        raise CausalTypeError("estimand must be an EffectEstimand")
    kind = _name(coordinate, "coordinate")
    declared = [_partition(item) for item in partitions]
    if len(declared) > _MAX_PARTITIONS:
        raise CausalValueError(
            f"effect_constancy.too_many_partitions: at most {_MAX_PARTITIONS} partitions",
            reason_code="invalid_argument",
        )
    wire_partitions = []
    for p in declared:
        shared = p.estimand if p.estimand is not None else estimand
        if shared is None:
            raise CausalValueError(
                "effect_constancy.estimand_missing: declare the shared effect with estimand= or "
                f"on partition {p.label!r}; the global test never assumes partitions estimate "
                "the same effect",
                reason_code="invalid_argument",
            )
        wire_partitions.append(
            {
                "label": p.label,
                "coordinate": p.coordinate if p.coordinate is not None else f"{kind}:{p.label}",
                "support": p.support,
                "estimand": shared._wire(),
                "effect": p.effect,
                "standard_error": p.se,
            }
        )
    if covariance is None:
        dependence: dict[str, Any] = {"kind": "independent", "covariance": []}
    else:
        dependence = {"kind": "covariance", "covariance": _covariance(covariance)}
    if against is not None:
        _name(against, "against")
    family = {
        "kind": "all_pairs" if against is None else "against_reference",
        "reference": against,
    }
    request = {
        "partitions": wire_partitions,
        "dependence": dependence,
        "family": family,
        "alpha": real(
            alpha,
            "alpha",
            finite=True,
            non_finite=non_finite_refusal(
                TemporalRefusal, stage="test", detail=_reason_details.effect_constancy.INVALID_ALPHA
            ),
        ),
    }
    return json.dumps(request, allow_nan=False)


def _prepared_result(raw: Any) -> EffectConstancyResult:
    report, artifact, refusal = raw
    raise_refusal(refusal, TemporalRefusal)
    if report is None or artifact is None:  # pragma: no cover - the native contract
        raise CausalValueError(
            "the native effect-constancy test returned neither a result nor a refusal"
        )
    return _result(report, bytes(artifact))


@artifact_consumer(
    proof="temporal.consume_effect_constancy_artifact: independent semantic consumer checks declarations, identities and stored result; recomputes the scientific result",
    replayable=True,
)
def consume_effect_constancy_artifact(
    artifact: bytes,
    *,
    expected_identity: EffectConstancyIdentity | Mapping[str, str] | None = None,
    retained_identity: str | None = None,
) -> EffectConstancyResult:
    """Recompute an exported constancy artifact and accept only an identical one.

    The statistic, p-value, per-pair contrasts and Holm values are recomputed from the
    embedded effects, standard errors and covariance, and every stored value must reproduce
    bit for bit. With ``expected_identity`` (the :attr:`EffectConstancyResult.identity` retained
    out-of-band) a changed partition identity, estimand, covariance, null or multiplicity
    family is refused even when the artifact was resealed consistently
    (:class:`TemporalRefusal`, ``route_not_supported``, ``effect_constancy.wrong_contract``).
    Corruption and unknown major versions raise
    :class:`~antecedent.errors.CausalSerializationError`.
    """
    _retained.admit(
        artifact,
        retained_identity,
        "antecedent.temporal.consume_effect_constancy_artifact",
        "antecedent.temporal.consume_effect_constancy_artifact(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=expected_identity is not None,
    )
    artifact = container_bytes(artifact)
    if not isinstance(artifact, bytes | bytearray | memoryview):
        raise CausalTypeError("artifact must be bytes")
    if expected_identity is None:
        expected_json = None
    elif isinstance(expected_identity, EffectConstancyIdentity):
        expected_json = json.dumps(expected_identity._wire())
    elif isinstance(expected_identity, Mapping):
        expected_json = json.dumps(dict(expected_identity))
    else:
        raise CausalTypeError("expected_identity must be an EffectConstancyIdentity or a mapping")
    data = bytes(artifact)
    report, refusal = _consume(data, expected_json)
    raise_refusal(refusal, TemporalRefusal)
    if report is None:  # pragma: no cover - the native contract
        raise CausalValueError("the native consumer returned neither a result nor a refusal")
    return _result(report, data)
