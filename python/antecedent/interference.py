"""Randomization designs and exposure mappings for interference queries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np

from . import _direct_evidence, _direct_status, _native
from . import _reason_details as reason_details
from ._columns import hold_unresolved, scalar_or_values
from ._data import as_columns
from ._deprecation import direct_path_deprecated
from ._native import estimate_network_interference as _estimate_network_interference
from ._native import (
    estimate_observational_network_exposure as _estimate_observational_network_exposure,
)
from ._native import estimate_saturation_interference as _estimate_saturation_interference
from ._prepared_contrasts import ContrastSetResult as _ContrastSetResult
from .errors import (
    CausalEstimateError,
    CausalSerializationError,
    CausalTypeError,
    CausalValueError,
    StructuredRefusal,
)
from .execution import Execution, native_controls

if TYPE_CHECKING:
    from .decision import Decision


class _ComparableReal(Protocol):
    """Ordering used on an already checked Real before its float conversion."""

    def __gt__(self, other: float, /) -> bool: ...
    def __lt__(self, other: float, /) -> bool: ...


@dataclass(frozen=True, slots=True)
class BernoulliAssignment:
    """Independent assignment with one or unit-specific probabilities."""

    probabilities: float | Sequence[float]

    def __post_init__(self) -> None:
        probabilities = self.probabilities
        if isinstance(probabilities, (Real, float)):
            # Real supplies ordering; the cast narrows only this checked branch
            # and retains the original value for the comparison (e.g. Fraction).
            comparable = cast(_ComparableReal, probabilities)
            if not 0.0 < comparable < 1.0:
                raise CausalValueError("probabilities must be strictly between 0 and 1")
            object.__setattr__(self, "probabilities", float(probabilities))
            return
        if len(probabilities) == 0 or any(not 0.0 < value < 1.0 for value in probabilities):
            raise CausalValueError("probabilities must be strictly between 0 and 1")


@dataclass(frozen=True, slots=True)
class CompleteRandomization:
    """Complete randomization: exactly ``treated`` units (a positive count) are assigned to
    treatment, uniformly at random.
    """

    treated: int

    def __post_init__(self) -> None:
        if self.treated <= 0:
            raise CausalValueError("treated must be positive")


@dataclass(frozen=True, slots=True)
class ClusterRandomization:
    """Cluster randomization: ``treated_clusters`` of the clusters are treated as wholes.

    ``clusters`` gives each unit's cluster label (nonempty); ``treated_clusters`` is the
    positive number of clusters assigned to treatment.
    """

    clusters: Sequence[int]
    treated_clusters: int

    def __post_init__(self) -> None:
        if not self.clusters or self.treated_clusters <= 0:
            raise CausalValueError("clusters and a positive treated_clusters are required")


@dataclass(frozen=True, slots=True)
class PartialInterference:
    """Explicit partial-interference assumption, checked against the supplied network.

    Cluster labels are in unit-row order. Every network edge must remain within a
    label, and the labels must describe the same partition used for cluster
    randomization. This is an assumption plus a topology check, not evidence that
    unrecorded interference is absent.
    """

    clusters: Sequence[int]

    def __post_init__(self) -> None:
        if len(self.clusters) == 0:
            raise CausalValueError("partial-interference clusters must not be empty")


@dataclass(frozen=True, slots=True)
class SaturationDesign:
    """Two-stage design: complete cluster allocation, then Bernoulli units.

    ``realized_saturation`` has one probability per row; rows in the same
    cluster must carry the same declared low or high saturation probability.
    Exactly ``high_clusters`` clusters receive the high saturation arm.
    """

    clusters: Sequence[int]
    low_probability: float
    high_probability: float
    high_clusters: int
    realized_saturation: Sequence[float]

    def __post_init__(self) -> None:
        if len(self.clusters) == 0 or len(self.realized_saturation) == 0:
            raise CausalValueError(
                "saturation design requires cluster labels and realized saturation"
            )
        if (
            not np.isfinite(self.low_probability)
            or not np.isfinite(self.high_probability)
            or not 0.0 < self.low_probability < self.high_probability < 1.0
        ):
            raise CausalValueError("saturation probabilities must satisfy 0 < low < high < 1")
        if self.high_clusters <= 0:
            raise CausalValueError("high_clusters must be positive")


@dataclass(frozen=True, slots=True)
class ObservedExposureDesign:
    """Observed network assignment with supplied exposure probabilities.

    ``assume_network_exchangeability`` declares no unmeasured network-exposure
    confounding given the variables used to supply the probability vectors.
    Antecedent checks positivity and network partition but cannot verify this
    assumption or external propensity fitting.

    ``propensity_from`` and ``propensity_to`` are one probability per row, or one number that
    holds for every row (it is stored as that many equal values).
    """

    clusters: Sequence[int]
    propensity_from: float | Sequence[float]
    propensity_to: float | Sequence[float]
    propensity_provenance: Literal["known", "externally_estimated"]
    assume_network_exchangeability: bool

    def __post_init__(self) -> None:
        n = len(self.clusters)
        for name in ("propensity_from", "propensity_to"):
            value = getattr(self, name)
            if np.ndim(value) == 0:
                object.__setattr__(self, name, (float(value),) * n)
        propensity_from = cast("Sequence[float]", self.propensity_from)
        propensity_to = cast("Sequence[float]", self.propensity_to)
        if n == 0 or len(propensity_from) != n or len(propensity_to) != n:
            raise CausalValueError(
                "observational exposure probabilities and clusters must align by row"
            )
        if self.propensity_provenance not in {"known", "externally_estimated"}:
            raise CausalValueError("propensity_provenance must be known or externally_estimated")
        if self.assume_network_exchangeability is not True:
            raise CausalValueError(
                "observational exposure requires assume_network_exchangeability=True"
            )
        for values in (propensity_from, propensity_to):
            if any(not np.isfinite(p) or p <= 0.0 or p > 1.0 for p in values):
                raise CausalValueError("exposure probabilities must lie in (0, 1]")


@dataclass(frozen=True, slots=True)
class SaturationEffectEstimate:
    """One effect of a two-stage saturation design.

    ``horvitz_thompson`` and ``hajek`` are the two point estimates; ``conservative_variance``
    is a covariance-free variance bound, not an interval. The unit and cluster counts give the
    exposed support at each level, and ``minimum_exposure_probability`` the smallest exposure
    probability used in weighting.
    """

    horvitz_thompson: float
    hajek: float
    conservative_variance: float
    from_exposed_units: int
    to_exposed_units: int
    from_exposed_clusters: int
    to_exposed_clusters: int
    minimum_exposure_probability: float


@dataclass(frozen=True, slots=True)
class SaturationEffects:
    """Direct, spillover and total effects under a two-stage saturation design.

    Each is a :class:`SaturationEffectEstimate`. ``uncertainty_semantics`` and ``assumptions``
    state what the variance bounds cover and the assumptions the effects rest on; no
    confidence interval or calibration claim is made.
    """

    direct: SaturationEffectEstimate
    spillover: SaturationEffectEstimate
    total: SaturationEffectEstimate
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )
    uncertainty_semantics: str = "Covariance-free variance bounds cover both randomization stages; no confidence interval or calibration claim is made."
    assumptions: tuple[str, ...] = (
        "Clusters are completely randomized to the declared low/high saturation counts.",
        "Units are independently Bernoulli assigned within each cluster at its realized saturation probability.",
        "Partial interference holds within the supplied network clusters; consistency holds.",
    )


@dataclass(frozen=True, slots=True)
class SaturationEffectsResult(_ContrastSetResult):
    """The direct, spillover and total effects of one two-stage saturation study.

    The result of an :class:`InterferenceQuery` whose ``functional`` is a
    :class:`SaturationContrasts`. ``direct``, ``spillover`` and ``total`` are the compiled
    :class:`~antecedent.AnalysisResult` of each effect (read ``.interference`` for its
    :class:`InterferenceEstimate`, with its pointwise interval when its support gate passes);
    :meth:`effect` gives the same effect as a :class:`SaturationEffectEstimate`. Each effect has
    its own exposure probabilities, support, interval and measurement, and the study reports no
    covariance between them: ``uncertainty_semantics`` and ``assumptions`` state what the
    variance bounds cover and the assumptions the effects rest on.
    """

    members: Mapping[str, Any]
    query: Any = field(repr=False, compare=False)
    uncertainty_semantics: str = "Covariance-free variance bounds cover both randomization stages; no confidence interval or calibration claim is made."
    assumptions: tuple[str, ...] = (
        "Clusters are completely randomized to the declared low/high saturation counts.",
        "Units are independently Bernoulli assigned within each cluster at its realized saturation probability.",
        "Partial interference holds within the supplied network clusters; consistency holds.",
    )

    @property
    def direct(self) -> Any:
        """The compiled result of the direct effect."""
        return self["direct"]

    @property
    def spillover(self) -> Any:
        """The compiled result of the spillover effect."""
        return self["spillover"]

    @property
    def total(self) -> Any:
        """The compiled result of the total effect."""
        return self["total"]

    def effect(self, name: str) -> SaturationEffectEstimate:
        """The named effect as its point estimates, variance bound and exposed support."""
        fit = self[name].interference
        support = fit.support
        return SaturationEffectEstimate(
            fit.contrast.horvitz_thompson,
            fit.contrast.hajek,
            fit.contrast.conservative_variance,
            support.from_exposed_units,
            support.to_exposed_units,
            support.from_observed_clusters,
            support.to_observed_clusters,
            fit.minimum_exposure_probability,
        )


@dataclass(frozen=True, slots=True)
class ObservationalNetworkExposureEstimate:
    """An observational network-exposure contrast weighted by supplied exposure propensities.

    ``horvitz_thompson`` and ``hajek`` are the point estimates and ``cluster_robust_variance``
    a cluster sandwich variance treating the supplied propensities as fixed; no interval is
    reported. The counts give the exposed support; ``assumptions`` lists the identifying
    assumptions, including no unmeasured network confounding.
    """

    horvitz_thompson: float
    hajek: float
    cluster_robust_variance: float
    from_exposed_units: int
    to_exposed_units: int
    from_exposed_clusters: int
    to_exposed_clusters: int
    minimum_exposure_probability: float
    maximum_exposure_probability: float
    clusters: int
    propensity_provenance: str
    uncertainty_semantics: str = (
        "Cluster sandwich variance for the HT contrast, treating supplied exposure "
        "propensities as fixed; no interval is reported and no calibration claim is made."
    )
    assumptions: tuple[str, ...] = (
        "No unmeasured network confounding conditional on the covariates used for the supplied exposure probabilities.",
        "Consistency, correct fixed network, and positivity at every requested exposure for every unit.",
        "Partial interference across the explicitly supplied cluster partition.",
        "Supplied exposure probabilities are correctly specified or known.",
    )
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )


@dataclass(frozen=True, slots=True)
class OwnTreatment:
    """Exposure is the unit's own treatment only."""


@dataclass(frozen=True, slots=True)
class NeighborCount:
    """Exposure includes the number of treated incoming neighbors."""


@dataclass(frozen=True, slots=True)
class NeighborFraction:
    """Exposure includes the fraction of treated incoming neighbors."""


@dataclass(frozen=True, slots=True)
class WeightedNeighborExposure:
    """Exposure includes a weighted mean of incoming-neighbor treatment."""


@dataclass(frozen=True, slots=True)
class ExposureLevel:
    """An exposure value: the unit's ``own`` treatment and its ``neighbors`` exposure.

    ``neighbors`` defaults to ``0.0``; both are on the scale of the query's exposure mapping.
    """

    own: float
    neighbors: float = 0.0


@dataclass(frozen=True, slots=True)
class ExposureContrast:
    """The contrast of ``outcome`` between two distinct exposure levels, ``from_`` and ``to``."""

    outcome: str
    from_: ExposureLevel
    to: ExposureLevel

    def __post_init__(self) -> None:
        if not self.outcome.strip():
            raise CausalValueError("outcome must be a non-empty variable name")
        if self.from_ == self.to:
            raise CausalValueError("exposure levels must be distinct")


_SATURATION_EFFECTS = ("direct", "spillover", "total")


@dataclass(frozen=True, slots=True)
class SaturationContrasts:
    """The direct, spillover and total effects of one two-stage saturation design.

    As the ``functional`` of an :class:`InterferenceQuery` over a :class:`SaturationDesign`, it
    names the three exposure contrasts one study answers. The direct effect compares own
    treatment at the reference neighbor exposure; the spillover effect compares the low and the
    high neighbor exposure among untreated units; the total effect compares untreated at the
    low neighbor exposure with treated at the high one. Each is estimated by the compiled
    saturation contrast with its own exposure probabilities, support and interval; the study
    reports no covariance between them. ``effects`` selects a subset, in the order given.
    """

    outcome: str
    reference_neighbor_exposure: float
    low_neighbor_exposure: float
    high_neighbor_exposure: float
    effects: tuple[str, ...] = _SATURATION_EFFECTS

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, str) or not self.outcome.strip():
            raise CausalValueError("outcome must be a non-empty variable name")
        targets = (
            self.reference_neighbor_exposure,
            self.low_neighbor_exposure,
            self.high_neighbor_exposure,
        )
        if not all(np.isfinite(targets)):
            raise CausalValueError("neighbor exposure targets must be finite")
        if any(value < 0.0 for value in targets):
            raise CausalValueError("neighbor exposure targets must be non-negative")
        if abs(self.low_neighbor_exposure - self.high_neighbor_exposure) <= 1e-12:
            raise CausalValueError("low and high neighbor exposure targets must differ")
        if isinstance(self.effects, str):
            raise CausalValueError("effects must be a sequence of effect names")
        effects = tuple(self.effects)
        if not effects or any(name not in _SATURATION_EFFECTS for name in effects):
            raise CausalValueError(f"effects must be drawn from {_SATURATION_EFFECTS}")
        if len(set(effects)) != len(effects):
            raise CausalValueError("effects must not repeat an effect")
        object.__setattr__(self, "effects", effects)

    def contrast(self, effect: str) -> ExposureContrast:
        """The exposure contrast the named effect compares."""
        reference, low, high = (
            self.reference_neighbor_exposure,
            self.low_neighbor_exposure,
            self.high_neighbor_exposure,
        )
        if effect == "direct":
            return ExposureContrast(
                self.outcome, ExposureLevel(0.0, reference), ExposureLevel(1.0, reference)
            )
        if effect == "spillover":
            return ExposureContrast(self.outcome, ExposureLevel(0.0, low), ExposureLevel(0.0, high))
        if effect == "total":
            return ExposureContrast(self.outcome, ExposureLevel(0.0, low), ExposureLevel(1.0, high))
        raise CausalValueError(f"effects must be drawn from {_SATURATION_EFFECTS}")


@dataclass(frozen=True, slots=True)
class InterferenceQuery:
    """An exposure contrast on a fixed unit network.

    ``assignment`` is the declared assignment or observation design, ``exposure`` the exposure
    mapping and ``functional`` the contrast between two exposure levels.

    :func:`antecedent.analyze` estimates the supported cell (explicit ``Dag``,
    Frequentist, validation ``none``): Bernoulli or complete randomization with
    any built-in exposure mapping (``OwnTreatment``, ``NeighborCount``,
    ``NeighborFraction``, ``WeightedNeighborExposure``), Horvitz–Thompson / Hájek
    with the conservative Young variance bound (its coverage record was measured
    under Bernoulli assignment with NeighborCount exposure). A separate
    unsupported construction accepts cluster randomization,
    NeighborFraction, an explicit partial-interference partition, and the
    total contrast from ``(0, 0)`` to ``(1, 1)``; its cluster-level variance
    has no interval claim. ``SaturationDesign`` estimates exact two-stage
    direct, spillover, and total exposure contrasts; the graphless support
    matrix row ``two_stage_saturation`` states when its pointwise interval is
    supported. ``ObservedExposureDesign`` uses supplied exposure probabilities
    and an explicit network-exchangeability declaration; row
    ``observational_known_exposure`` states when its interval is supported,
    and otherwise it reports a point contrast and descriptive cluster variance.
    These paths need the keyword-only design facts: ``network``, the fixed
    directed exposure edges between unit rows (``NetworkEdge`` or
    ``(from, to[, weight])``; an empty sequence is a network without edges),
    and ``realized_assignment``, the binary assignment in unit-row order. Both
    freeze at prepare; the unit table is the data, so a refresh executes on
    new outcomes under the same network and assignment.

    ``functional`` may instead be a :class:`SaturationContrasts` over a :class:`SaturationDesign`:
    the one study then answers the direct, spillover and total effects together and
    :func:`antecedent.analyze` returns a :class:`SaturationEffectsResult` holding the compiled
    result of each. ``antecedent.prepare`` prepares one compiled study per effect (reachable as
    ``study.members``), and ``rebind`` and ``reconfigure`` act on all of them.

    Exposure probabilities are exact: each unit's comes from the assignments of its own
    neighbourhood. ``probability_draws`` sizes the Monte Carlo estimate used only where that
    law is out of reach (a ``WeightedNeighborExposure`` neighbour total with more than 2**20
    distinct values, or a network so dense that the exact law costs more than the draws).
    """

    assignment: object
    exposure: object
    functional: ExposureContrast | SaturationContrasts
    probability_draws: int = 10_000
    _: KW_ONLY
    network: Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]] | None = None
    realized_assignment: Sequence[bool] | str | None = None
    partial_interference: PartialInterference | None = None
    kind: Literal["interference"] = field(default="interference", init=False, repr=False)
    _deferred_columns: bool = field(default=False, init=False, repr=False, compare=False)

    #: The row-aligned realized assignment may instead name a data column; ``network``
    #: is an edge list, not a per-row column, so it stays inline.
    _COLUMN_FIELDS = {"realized_assignment": "bool"}

    def __post_init__(self) -> None:
        if hold_unresolved(self):
            return
        if self.probability_draws <= 0:
            raise CausalValueError("probability_draws must be positive")
        if (self.network is None) != (self.realized_assignment is None):
            raise CausalValueError(
                "network and realized_assignment are the design together; supply both"
            )
        if isinstance(self.functional, SaturationContrasts):
            if not isinstance(self.assignment, SaturationDesign):
                raise CausalValueError(
                    "SaturationContrasts are the contrasts of a SaturationDesign; "
                    "declare an ExposureContrast for another design"
                )
            if not isinstance(
                self.exposure, (NeighborCount, NeighborFraction, WeightedNeighborExposure)
            ):
                raise CausalTypeError(
                    "saturation effects require NeighborCount, NeighborFraction, or "
                    "WeightedNeighborExposure"
                )

    def _declares_contrast_set(self) -> bool:
        return isinstance(self.functional, SaturationContrasts)

    def _contrast_members(self, data: Any) -> Any:
        """The direct, spillover and total contrasts as compiled member queries."""
        import copy

        from ._prepared_contrasts import ContrastMembers, results_in_order

        functional = self.functional
        if not isinstance(functional, SaturationContrasts):
            return None
        queries = []
        for effect in functional.effects:
            member = copy.copy(self)
            object.__setattr__(member, "functional", functional.contrast(effect))
            queries.append(member)

        def assemble(query: Any, results: Mapping[str, Any]) -> SaturationEffectsResult:
            return SaturationEffectsResult(
                results_in_order(functional.effects, results), query=query
            )

        return ContrastMembers(
            functional.effects, tuple(queries), lambda table, _index: table, assemble
        )


@dataclass(frozen=True, slots=True)
class NetworkEdge:
    """Directed weighted exposure edge between unit-row indexes."""

    from_: int
    to: int
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.from_ < 0 or self.to < 0:
            raise CausalValueError("network edge indexes must be non-negative")
        if self.from_ == self.to:
            raise CausalValueError("network self-edges are not allowed")
        if not np.isfinite(self.weight) or self.weight < 0.0:
            raise CausalValueError("network edge weights must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class RandomizationContrast:
    """A design-based exposure contrast: Horvitz-Thompson and Hajek estimates and a
    conservative (covariance-free) variance bound.
    """

    horvitz_thompson: float
    hajek: float
    conservative_variance: float


@dataclass(frozen=True, slots=True)
class InterferencePointwiseInterval:
    """A 95% interval for one declared exposure contrast across independent clusters.

    ``first_stage_arm_clusters`` counts control/treated clusters for complete
    cluster randomization and low/high clusters for two-stage saturation.
    The interval applies only to this contrast, not to an exposure-response curve.
    """

    lower: float
    upper: float
    standard_error: float
    degrees_of_freedom: float
    first_stage_arm_clusters: tuple[int, int]
    method: str
    level: float = 0.95


@dataclass(frozen=True, slots=True)
class InterferenceEstimate:
    """The result of :func:`estimate`: a randomized exposure contrast on a fixed network.

    Read ``contrast`` (:class:`RandomizationContrast`), then ``pointwise_interval`` (or
    ``interval_unavailable_reason``) and ``support``. ``uncertainty_semantics`` states what the
    variance covers; ``support_status`` marks the result as an unsupported point utility.
    """

    contrast: RandomizationContrast
    from_probability_method: str
    to_probability_method: str
    minimum_exposure_probability: float
    support: InterferenceSupport | None = None
    uncertainty_semantics: str = (
        "Conservative covariance-free Young variance bound under the declared "
        "randomization; it is not a cluster-robust interval or a calibrated CI."
    )
    provenance: Mapping[str, Any] = field(
        default_factory=lambda: {"operation_ids": ["stats.randomized_interference"]}
    )
    pointwise_interval: InterferencePointwiseInterval | None = None
    interval_unavailable_reason: str | None = None
    support_status: str = _direct_status.UNSUPPORTED_POINT_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )


@dataclass(frozen=True, slots=True)
class InterferenceSupport:
    """Observed exposure counts for a direct utility result."""

    from_exposed_units: int
    to_exposed_units: int
    from_observed_clusters: int | None
    to_observed_clusters: int | None
    minimum_exposure_probability: float
    partial_interference_checked: bool
    maximum_exposure_probability: float | None = None
    clusters: int | None = None


def _assignment_args(design: object) -> dict[str, Any]:
    if isinstance(design, ObservedExposureDesign):
        return {
            "assignment_kind": "observed_exposure",
            "assignment_probabilities": [],
            "treated": 0,
            "clusters": list(design.clusters),
            "treated_clusters": 0,
            "propensity_from": list(cast("Sequence[float]", design.propensity_from)),
            "propensity_to": list(cast("Sequence[float]", design.propensity_to)),
            "propensity_provenance": design.propensity_provenance,
            "assume_network_exchangeability": design.assume_network_exchangeability,
        }
    if isinstance(design, SaturationDesign):
        return {
            "assignment_kind": "saturation",
            "assignment_probabilities": [],
            "treated": 0,
            "clusters": list(design.clusters),
            "treated_clusters": design.high_clusters,
            "low_probability": design.low_probability,
            "high_probability": design.high_probability,
            "realized_saturation": list(design.realized_saturation),
        }
    if isinstance(design, BernoulliAssignment):
        probabilities = scalar_or_values(design.probabilities)
        return {
            "assignment_kind": "bernoulli",
            "assignment_probabilities": probabilities,
            "treated": 0,
            "clusters": [],
            "treated_clusters": 0,
        }
    if isinstance(design, CompleteRandomization):
        return {
            "assignment_kind": "complete",
            "assignment_probabilities": [],
            "treated": design.treated,
            "clusters": [],
            "treated_clusters": 0,
        }
    if isinstance(design, ClusterRandomization):
        return {
            "assignment_kind": "cluster",
            "assignment_probabilities": [],
            "treated": 0,
            "clusters": list(design.clusters),
            "treated_clusters": design.treated_clusters,
        }
    raise CausalTypeError("unsupported assignment design")


def _exposure_name(exposure: object) -> str:
    if isinstance(exposure, OwnTreatment):
        return "own_treatment"
    if isinstance(exposure, NeighborCount):
        return "neighbor_count"
    if isinstance(exposure, NeighborFraction):
        return "neighbor_fraction"
    if isinstance(exposure, WeightedNeighborExposure):
        return "weighted_neighbor_exposure"
    raise CausalTypeError("unsupported exposure mapping")


def _edge_values(
    edges: Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]],
) -> list[tuple[int, int, float]]:
    values: list[tuple[int, int, float]] = []
    for edge in edges:
        if isinstance(edge, NetworkEdge):
            values.append((edge.from_, edge.to, edge.weight))
        elif len(edge) == 2:
            values.append((edge[0], edge[1], 1.0))
        else:
            values.append((edge[0], edge[1], edge[2]))
    return values


@_direct_evidence.producer(
    native=("estimate_network_interference",),
)
def estimate(
    data: Any,
    *,
    assignment: Sequence[bool],
    edges: Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]],
    query: InterferenceQuery,
    execution: Execution | None = None,
    work_limit: int | None = None,
) -> InterferenceEstimate:
    """Estimate a known randomized exposure contrast on a fixed unit network.

    Deprecated direct path. It returns bare numbers (the Horvitz-Thompson and Hajek
    contrasts, a conservative variance and the exposure-probability diagnostics) and carries
    no study, contract, export, interval or calibration slot; the only things it checks are
    the input shapes, the design and the work limit. ``antecedent.analyze`` runs the same
    estimator through the compiler for Bernoulli and complete randomization under every
    built-in exposure mapping, and those designs are deprecated here; the one difference is
    the seed of Monte Carlo exposure probabilities (used only where the exact exposure law is out
    of reach), which the compiled route derives from its execution context instead of taking
    ``execution.seed``. Cluster randomization keeps this
    path: the compiled cluster route runs the cluster-level Neyman estimator of the total
    effect, a different variance from the Young bound computed here.
    ``execution`` supplies that seed and the cancellation and memory policy.

    ``work_limit`` sets the total logical-operation ceiling for both exposure
    probabilities; exceeding it refuses the request without reducing the Monte Carlo draw
    count. ``antecedent.analyze(data, graph=[], query=InterferenceQuery(...,
    network=, realized_assignment=))`` is the compiled, study-retaining path for the
    supported Bernoulli and complete-randomization cell and the separately checked,
    unsupported cluster total-effect construction, and the one to use for a claim.
    """

    # The compiled Python route serves Bernoulli and complete randomization under every
    # built-in exposure mapping; cluster randomization keeps this path, undeprecated, because
    # the compiled cluster route is a different (cluster-level Neyman) estimator.
    if (
        isinstance(query, InterferenceQuery)
        and isinstance(query.assignment, (BernoulliAssignment, CompleteRandomization))
        and isinstance(
            query.exposure,
            (OwnTreatment, NeighborCount, NeighborFraction, WeightedNeighborExposure),
        )
    ):
        direct_path_deprecated(
            "antecedent.interference.estimate",
            "antecedent.analyze(data, graph=[], query=InterferenceQuery(..., network=, "
            "realized_assignment=))",
        )
    if not isinstance(query, InterferenceQuery):
        raise CausalTypeError("query must be an InterferenceQuery")
    if isinstance(query.assignment, ObservedExposureDesign):
        raise CausalValueError(
            "ObservedExposureDesign runs through analyze/prepare; use "
            "estimate_observational_network_exposure for the direct utility"
        )
    if isinstance(query.assignment, SaturationDesign):
        raise CausalValueError(
            "SaturationDesign runs through analyze/prepare; use estimate_saturation_effects "
            "for the direct utility"
        )
    functional = query.functional
    if not isinstance(functional, ExposureContrast):
        raise CausalValueError("the direct estimator requires an ExposureContrast")
    names, columns = as_columns(data)
    try:
        outcome_index = names.index(functional.outcome)
    except ValueError as error:
        raise CausalValueError(
            f"outcome column {functional.outcome!r} is missing from data"
        ) from error
    edge_values = _edge_values(edges)
    n = len(columns[outcome_index])
    if len(assignment) != n:
        raise CausalValueError("assignment length must match data rows")
    if any(
        source < 0 or target < 0 or source >= n or target >= n for source, target, _ in edge_values
    ):
        raise CausalValueError("network edge index is outside data rows")
    partial_clusters: list[int] | None = None
    if query.partial_interference is not None:
        if not isinstance(query.assignment, ClusterRandomization):
            raise CausalValueError(
                "partial_interference requires ClusterRandomization so cluster assignment is explicit"
            )
        partial_clusters = list(query.partial_interference.clusters)
        assignment_clusters = list(query.assignment.clusters)
        if len(partial_clusters) != n or len(assignment_clusters) != n:
            raise CausalValueError(
                "partial-interference and assignment clusters must match data rows"
            )
        if _partition(partial_clusters) != _partition(assignment_clusters):
            raise CausalValueError(
                "partial-interference clusters must match the cluster-randomization partition"
            )
        if any(
            partial_clusters[source] != partial_clusters[target]
            for source, target, _ in edge_values
        ):
            raise CausalValueError(
                "partial-interference assumption violated: network edge crosses cluster boundary"
            )
    cluster_labels = partial_clusters
    if cluster_labels is None and isinstance(query.assignment, ClusterRandomization):
        cluster_labels = list(query.assignment.clusters)
    execution = Execution() if execution is None else execution
    raw = execution._call(
        _estimate_network_interference,
        columns[outcome_index],
        list(assignment),
        edge_values,
        exposure=_exposure_name(query.exposure),
        from_level=(functional.from_.own, functional.from_.neighbors),
        to_level=(functional.to.own, functional.to.neighbors),
        probability_draws=query.probability_draws,
        work_limit=work_limit,
        support_clusters=None if cluster_labels is None else [int(c) for c in cluster_labels],
        **native_controls(execution, seed="seed", cancel="cancel"),
        **_assignment_args(query.assignment),
    )
    return InterferenceEstimate(
        RandomizationContrast(
            raw.horvitz_thompson,
            raw.hajek,
            raw.conservative_variance,
        ),
        raw.from_probability_method,
        raw.to_probability_method,
        raw.minimum_exposure_probability,
        InterferenceSupport(
            raw.from_rows,
            raw.to_rows,
            raw.from_clusters,
            raw.to_clusters,
            raw.minimum_exposure_probability,
            partial_clusters is not None,
        ),
    )


@_direct_evidence.producer(
    native=("estimate_saturation_interference",),
)
def estimate_saturation_effects(
    data: Any,
    *,
    assignment: Sequence[bool],
    edges: Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]],
    design: SaturationDesign,
    partial_interference: PartialInterference,
    exposure: NeighborCount | NeighborFraction | WeightedNeighborExposure,
    outcome: str,
    reference_neighbor_exposure: float,
    low_neighbor_exposure: float,
    high_neighbor_exposure: float,
) -> SaturationEffects:
    """Estimate direct, spillover, and total effects under two-stage saturation.

    Direct effect compares own treatment at the reference neighbor exposure.
    Spillover compares low/high neighbor exposure among untreated units. Total
    compares untreated/low with treated/high. Exact cluster allocations and
    within-cluster Bernoulli assignments provide each unit's exposure
    probabilities. Deprecated: ``antecedent.analyze`` runs the same exact estimator
    through the compiler: ``InterferenceQuery`` with a :class:`SaturationContrasts` functional
    returns the three effects from one prepared study.
    """

    direct_path_deprecated(
        "antecedent.interference.estimate_saturation_effects",
        "antecedent.analyze(data, graph=[], query=InterferenceQuery(SaturationDesign(...), "
        "exposure, SaturationContrasts(outcome, reference_neighbor_exposure, "
        "low_neighbor_exposure, high_neighbor_exposure), network=, realized_assignment=, "
        "partial_interference=))",
    )
    if not isinstance(design, SaturationDesign):
        raise CausalTypeError("design must be a SaturationDesign")
    if not isinstance(partial_interference, PartialInterference):
        raise CausalTypeError("partial_interference must explicitly state cluster labels")
    if not isinstance(exposure, (NeighborCount, NeighborFraction, WeightedNeighborExposure)):
        raise CausalTypeError(
            "saturation effects require NeighborCount, NeighborFraction, or WeightedNeighborExposure"
        )
    names, columns = as_columns(data)
    try:
        y = np.asarray(columns[names.index(outcome)], dtype=np.float64)
    except ValueError as error:
        raise CausalValueError(f"outcome column {outcome!r} is missing from data") from error
    n = len(y)
    assignments = _assignment_values(assignment, n)
    clusters = list(design.clusters)
    partial_clusters = list(partial_interference.clusters)
    saturation = list(design.realized_saturation)
    if len(clusters) != n or len(partial_clusters) != n or len(saturation) != n:
        raise CausalValueError("saturation and partial-interference vectors must match data rows")
    if _partition(clusters) != _partition(partial_clusters):
        raise CausalValueError(
            "partial-interference clusters must match saturation-design clusters"
        )
    edge_values = _edge_values(edges)
    if any(
        source < 0 or target < 0 or source >= n or target >= n for source, target, _ in edge_values
    ):
        raise CausalValueError("network edge index is outside data rows")
    if any(
        partial_clusters[source] != partial_clusters[target] for source, target, _ in edge_values
    ):
        raise CausalValueError(
            "partial-interference assumption violated: network edge crosses cluster boundary"
        )
    # The engine checks that each realized saturation is the design's low or high probability
    # and that the low and high neighbor-exposure targets differ.
    if not all(
        np.isfinite([reference_neighbor_exposure, low_neighbor_exposure, high_neighbor_exposure])
    ):
        raise CausalValueError("neighbor exposure targets must be finite")
    if (
        low_neighbor_exposure < 0.0
        or high_neighbor_exposure < 0.0
        or reference_neighbor_exposure < 0.0
    ):
        raise CausalValueError("neighbor exposure targets must be non-negative")
    raw = _estimate_saturation_interference(
        y,
        assignments,
        edge_values,
        clusters,
        saturation,
        design.low_probability,
        design.high_probability,
        design.high_clusters,
        _exposure_name(exposure),
        reference_neighbor_exposure,
        low_neighbor_exposure,
        high_neighbor_exposure,
    )
    direct, spillover, total = raw
    return SaturationEffects(
        SaturationEffectEstimate(*direct),
        SaturationEffectEstimate(*spillover),
        SaturationEffectEstimate(*total),
    )


@_direct_evidence.producer(
    native=("estimate_observational_network_exposure",),
)
def estimate_observational_network_exposure(
    data: Any,
    *,
    outcome: str,
    assignment: Sequence[bool],
    edges: Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]],
    clusters: Sequence[int],
    partial_interference: PartialInterference,
    exposure: NeighborCount | NeighborFraction | WeightedNeighborExposure,
    from_level: ExposureLevel,
    to_level: ExposureLevel,
    propensity_from: float | Sequence[float],
    propensity_to: float | Sequence[float],
    propensity_provenance: str,
) -> ObservationalNetworkExposureEstimate:
    """Estimate an observational network-exposure contrast from supplied propensities.

    This point utility does not identify effects from the network alone. The
    caller must justify the declared network-confounding assumptions and the
    known or externally estimated probabilities for both queried exposures.
    """

    direct_path_deprecated(
        "antecedent.interference.estimate_observational_network_exposure",
        "antecedent.analyze(data, graph=[], query=InterferenceQuery(ObservedExposureDesign(...), "
        "exposure, ExposureContrast(...), network=, realized_assignment=, "
        "partial_interference=))",
    )
    if not isinstance(partial_interference, PartialInterference):
        raise CausalTypeError("partial_interference must explicitly state cluster labels")
    if not isinstance(exposure, (NeighborCount, NeighborFraction, WeightedNeighborExposure)):
        raise CausalTypeError("observational network exposure requires a neighbor exposure mapping")
    if not isinstance(propensity_provenance, str) or propensity_provenance not in {
        "known",
        "externally_estimated",
    }:
        raise CausalValueError("propensity_provenance must be known or externally_estimated")
    if not isinstance(from_level, ExposureLevel) or not isinstance(to_level, ExposureLevel):
        raise CausalTypeError("from_level and to_level must be ExposureLevel values")
    if from_level == to_level:
        raise CausalValueError("from_level and to_level must differ")
    names, columns = as_columns(data)
    try:
        y = np.asarray(columns[names.index(outcome)], dtype=np.float64)
    except ValueError as error:
        raise CausalValueError(f"outcome column {outcome!r} is missing from data") from error
    n = len(y)
    assignments = _assignment_values(assignment, n)
    cluster_values = list(clusters)
    partial_clusters = list(partial_interference.clusters)
    if len(cluster_values) != n or len(partial_clusters) != n:
        raise CausalValueError("cluster labels must have one value per data row")
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
        or value > 2**32 - 1
        for value in cluster_values
    ):
        raise CausalValueError("cluster labels must be non-negative 32-bit integers")
    if _partition(cluster_values) != _partition(partial_clusters):
        raise CausalValueError("partial-interference clusters must match cluster labels")
    edge_values = _edge_values(edges)
    if any(
        source < 0 or target < 0 or source >= n or target >= n for source, target, _ in edge_values
    ):
        raise CausalValueError("network edge index is outside data rows")
    if any(
        partial_clusters[source] != partial_clusters[target] for source, target, _ in edge_values
    ):
        raise CausalValueError(
            "partial-interference assumption violated: network edge crosses cluster boundary"
        )
    p_from = _exposure_probability_vector(propensity_from, n, "propensity_from")
    p_to = _exposure_probability_vector(propensity_to, n, "propensity_to")
    try:
        raw = _estimate_observational_network_exposure(
            y,
            assignments,
            edge_values,
            [int(value) for value in cluster_values],
            _exposure_name(exposure),
            (from_level.own, from_level.neighbors),
            (to_level.own, to_level.neighbors),
            p_from,
            p_to,
            propensity_provenance,
        )
    except (ValueError, CausalEstimateError) as error:
        raise CausalValueError(str(error)) from error
    return ObservationalNetworkExposureEstimate(
        float(raw[0]),
        float(raw[1]),
        float(raw[2]),
        int(raw[3]),
        int(raw[4]),
        int(raw[5]),
        int(raw[6]),
        float(raw[7]),
        float(raw[8]),
        int(raw[9]),
        propensity_provenance,
    )


def _assignment_values(values: Sequence[bool], n: int) -> list[bool]:
    result = list(values)
    if len(result) != n:
        raise CausalValueError("assignment length must match data rows")
    if any(not isinstance(value, (bool, np.bool_)) for value in result):
        raise CausalTypeError("assignment must contain only booleans")
    return [bool(value) for value in result]


def _exposure_probability_vector(values: float | Sequence[float], n: int, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim == 0:
        vector = np.full(n, float(vector), dtype=np.float64)
    if vector.ndim != 1 or len(vector) != n:
        raise CausalValueError(f"{name} must be scalar or have one value per row")
    if not np.isfinite(vector).all() or ((vector <= 0.0) | (vector > 1.0)).any():
        raise CausalValueError(f"{name} values must lie in (0, 1]")
    return vector


def _partition(labels: Sequence[int]) -> frozenset[frozenset[int]]:
    groups: dict[int, set[int]] = {}
    for row, label in enumerate(labels):
        groups.setdefault(int(label), set()).add(row)
    return frozenset(frozenset(rows) for rows in groups.values())


@dataclass(frozen=True, slots=True)
class DependentPolicyEvaluation:
    """Policy values under an exposure-response, decided through the ordinary contract.

    ``values`` are the policy values fitted to the observed rows; ``standard_errors`` are
    cluster-bootstrap standard deviations and ``intervals`` the 95% percentile
    cluster-bootstrap intervals (resampling summaries; the result itself makes no
    calibration claim). ``decision`` is the ordinary decision of the contract on the
    aligned bootstrap law, so its expected utilities are bootstrap means.
    ``receipt`` and ``retained_identity`` replay every exposure law, fit, resample and
    decision with :func:`consume_dependent_policy_evaluation`.
    """

    decision: Decision
    values: dict[str, float]
    standard_errors: dict[str, float]
    intervals: dict[str, tuple[float, float]]
    kept_resamples: int
    dropped_resamples: int
    structure_identity: str
    receipt: bytes
    retained_identity: str


def policy_value_quantity(policy_id: str, *, population: str, units: str) -> Any:
    """The scientific coordinate of one policy's value: an outcome mean in regime ``policy``."""
    from .joint_distribution import ScientificQuantity

    return ScientificQuantity.outcome(
        policy_id, units=units, population=population, regime="policy", functional="mean"
    )


def _dependent_policy_result(
    produced: tuple[str, str, Any, str], *, receipt: bytes, retained: str
) -> DependentPolicyEvaluation:
    import json

    from .decision import Contract, Decision
    from .joint_distribution import JointDistributionArtifact

    result_json, contract_json, law, summary = produced
    report = json.loads(summary)
    decision = Decision(
        Contract._from_wire(json.loads(contract_json)),
        JointDistributionArtifact._from_native(law),
        json.loads(result_json),
    )
    ids = report["policies"]
    return DependentPolicyEvaluation(
        decision=decision,
        values=dict(zip(ids, report["value"], strict=True)),
        standard_errors=dict(zip(ids, report["standard_error"], strict=True)),
        intervals={
            name: (float(low), float(high))
            for name, (low, high) in zip(ids, report["interval"], strict=True)
        },
        kept_resamples=int(report["kept_resamples"]),
        dropped_resamples=int(report["dropped_resamples"]),
        structure_identity=str(report["structure_identity"]),
        receipt=receipt,
        retained_identity=retained,
    )


def _unsupported_dependent_declaration(message: str) -> StructuredRefusal:
    return StructuredRefusal(
        {
            "code": "route_not_supported",
            "detail": reason_details.dependent_policy.INVALID_DECLARATION,
            "stage": "dependent_policy",
            "message": message,
        }
    )


def _dependent_refusal(error: Exception) -> Exception:
    """Surface a native ``dependent_policy.*`` refusal with its typed ``detail``."""
    import re

    from . import _reason_details

    match = re.search(r"(dependent_policy\.[a-z_]+): (.*)", str(error), re.DOTALL)
    if match is None or match.group(1) not in _reason_details.ALL:
        return error
    return StructuredRefusal(
        {
            "code": "route_not_supported",
            "detail": match.group(1),
            "stage": "dependent_policy",
            "message": match.group(2),
        }
    )


def _dependent_column(
    columns: Mapping[str, Any], reference: str | Sequence[Any], name: str
) -> list[Any]:
    if isinstance(reference, str):
        if reference not in columns:
            raise CausalValueError(f"{name} column {reference!r} is missing from data")
        return list(columns[reference])
    return list(reference)


def _dependent_edges(
    network: str | Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]] | None,
) -> str | dict[str, list[list[int]]] | None:
    if network is None or isinstance(network, str):
        return network
    edges = _edge_values(network)
    if any(weight != 1.0 for _, _, weight in edges):
        raise _unsupported_dependent_declaration(
            "an edge weight other than 1.0 is not supported: a policy's exposure law is the "
            "exact Poisson-binomial law of an unweighted neighbour count"
        )
    return {"edges": [[source, target] for source, target, _ in edges]}


def evaluate_dependent_policies(
    data: Any,
    *,
    population: str,
    outcome_units: str,
    outcome: str | Sequence[float],
    treatment: str | Sequence[bool],
    policies: Mapping[str, float | Sequence[float]],
    exposure: NeighborCount | NeighborFraction,
    response_model: Literal["no_interference", "exposure_cells", "linear_exposure"],
    ignorability_assumption: str,
    dependence: Literal["network_dependent", "no_interference"] = "network_dependent",
    clusters: str | Sequence[int] | None = None,
    network: (
        Literal["within_cluster"]
        | Sequence[NetworkEdge | tuple[int, int] | tuple[int, int, float]]
        | None
    ) = None,
    resampling: Literal["cluster", "unit"] = "cluster",
    min_cell_units: int = 1,
    resamples: int = 400,
    seed: int = 0,
    contract: Any = None,
    execution: Execution | None = None,
) -> DependentPolicyEvaluation:
    """Value and rank policies when a unit's response depends on the treatment of others.

    ``data`` is the table every analysis entry takes (a mapping of columns, a data frame or a
    table file); ``outcome``, ``treatment`` and ``clusters`` name its columns, or give the
    values row by row. ``policies`` maps a policy name to the probability each unit is
    treated (one number for every unit, or one per unit; zero and one are deterministic).
    ``clusters`` labels each unit's cluster and ``network`` is ``"within_cluster"`` (every
    other member is a neighbour) or a sequence of :class:`NetworkEdge` (or ``(source, target)``
    pairs) whose source's treatment affects its target; both must be declared, and an edge may
    not leave its cluster. ``exposure`` is the :class:`NeighborCount` or
    :class:`NeighborFraction` of treated neighbours. ``response_model`` maps own treatment and
    exposure to the expected outcome: ``exposure_cells`` is the mean in every observed cell,
    ``linear_exposure`` a line in exposure within each own-treatment arm (an arm
    with fewer than ``min_cell_units`` weighted units supports no line). A cell
    needs at least ``min_cell_units`` weighted units to be supported. Under
    ``dependence="network_dependent"`` a ``no_interference`` model is refused.

    Each policy's exposure law is exact (the Poisson-binomial count of treated neighbours),
    so a policy that induces an exposure no observed row supports is refused. Uncertainty
    resamples whole clusters; ``resampling="unit"`` is refused. ``contract`` is a
    :class:`antecedent.decision.Contract` over the coordinates from
    :func:`policy_value_quantity`; by default the policy with the highest expected value
    is chosen. Retain the returned receipt's identity independently for replay.

    Raises:
        StructuredRefusal: a ``dependent_policy.*`` refusal, including a
            :class:`WeightedNeighborExposure` exposure or a weighted edge, whose exposure law
            is not the unweighted neighbour count.
    """
    import json

    from . import decision
    from ._retained import artifact_identity
    from .execution import resolve_execution

    if isinstance(exposure, WeightedNeighborExposure):
        raise _unsupported_dependent_declaration(
            "WeightedNeighborExposure is not supported: a policy's exposure law is the exact "
            "Poisson-binomial law of an unweighted neighbour count or fraction"
        )
    if not isinstance(exposure, (NeighborCount, NeighborFraction)):
        raise CausalTypeError("exposure must be NeighborCount or NeighborFraction")
    if not isinstance(policies, Mapping) or not policies:
        raise CausalTypeError("policies must be a non-empty mapping")
    table: dict[str, Any] = {}
    if data is not None:
        names, columns = as_columns(data)
        table = dict(zip(names, columns, strict=True))
    outcome_values = [float(value) for value in _dependent_column(table, outcome, "outcome")]
    treatment_values = _dependent_column(table, treatment, "treatment")
    if any(float(value) not in (0.0, 1.0) for value in treatment_values):
        raise CausalValueError("treatment must be 0/1 or boolean")
    cluster_values = (
        None
        if clusters is None
        else [int(value) for value in _dependent_column(table, clusters, "clusters")]
    )
    n = len(outcome_values)
    declared = []
    for name, probability in policies.items():
        values = (
            [float(probability)] * n
            if isinstance(probability, (int, float, Real))
            else [float(value) for value in probability]
        )
        declared.append(
            {
                "id": str(name),
                "treatment_probability": values,
                "quantity": policy_value_quantity(
                    str(name), population=population, units=outcome_units
                )._wire(),
            }
        )
    if contract is None:
        coordinates = tuple(
            policy_value_quantity(str(name), population=population, units=outcome_units)
            for name in policies
        )
        actions = tuple(
            decision.Action(str(name), (coordinate,), decision.x(0))
            for name, coordinate in zip(policies, coordinates, strict=True)
        )
        if len(actions) == 1:
            # A decision compares two actions: a lone policy is compared with declining it,
            # which has zero utility.
            declined = str(actions[0].id) + ".declined"
            actions += (decision.Action(declined, (coordinates[0],), decision.x(0) * 0.0),)
        contract = decision.Contract(
            actions=actions,
            target_population=population,
            utility_units=outcome_units,
            criterion=decision.Criterion.expected_utility(),
        )
    elif not isinstance(contract, decision.Contract):
        raise CausalTypeError("contract must be a decision.Contract")
    request = {
        "population": population,
        "outcome_units": outcome_units,
        "outcome": outcome_values,
        "treatment": [bool(float(value)) for value in treatment_values],
        "clusters": cluster_values,
        "neighborhood": _dependent_edges(network),
        "exposure": _exposure_name(exposure),
        "dependence": dependence,
        "response_model": response_model,
        "ignorability_assumption": ignorability_assumption,
        "resampling": resampling,
        "min_cell_units": int(min_cell_units),
        "resamples": int(resamples),
        "seed": int(seed),
        "policies": declared,
    }
    policy = resolve_execution(execution)
    ordinary = contract._ordinary()
    try:
        *produced, receipt = policy._call(
            _native.dependent_policy_produce,
            json.dumps(request),
            json.dumps(ordinary._wire()),
            policy.seed,
        )
    except (CausalValueError, CausalSerializationError) as error:
        raise _dependent_refusal(error) from error
    data_bytes = bytes(receipt)
    return _dependent_policy_result(
        tuple(produced),  # type: ignore[arg-type]
        receipt=data_bytes,
        retained=artifact_identity(data_bytes),
    )


def consume_dependent_policy_evaluation(
    receipt: bytes,
    *,
    retained_identity: str,
    structure_identity: str | None = None,
    execution: Execution | None = None,
) -> DependentPolicyEvaluation:
    """Replay a retained dependent-policy receipt into a fresh evaluation.

    The replay covers the exposure mapping, cluster and neighbourhood declaration, response
    model, every fit, resample and the decision.

    ``structure_identity``, when given, is the identity the caller retained for the
    declaration; a receipt whose declaration differs is refused.
    """
    from .execution import resolve_execution

    policy = resolve_execution(execution)
    data = bytes(receipt)
    try:
        produced = policy._call(
            _native.dependent_policy_consume,
            data,
            retained_identity,
            policy.seed,
            structure_identity,
        )
    except (CausalValueError, CausalSerializationError) as error:
        raise _dependent_refusal(error) from error
    return _dependent_policy_result(produced, receipt=data, retained=retained_identity)


__all__ = [
    "BernoulliAssignment",
    "ClusterRandomization",
    "CompleteRandomization",
    "ExposureContrast",
    "ExposureLevel",
    "InterferenceQuery",
    "InterferenceEstimate",
    "InterferencePointwiseInterval",
    "NetworkEdge",
    "NeighborCount",
    "NeighborFraction",
    "OwnTreatment",
    "RandomizationContrast",
    "PartialInterference",
    "SaturationDesign",
    "ObservedExposureDesign",
    "SaturationContrasts",
    "SaturationEffectEstimate",
    "SaturationEffects",
    "SaturationEffectsResult",
    "ObservationalNetworkExposureEstimate",
    "InterferenceSupport",
    "WeightedNeighborExposure",
    "estimate",
    "estimate_saturation_effects",
    "estimate_observational_network_exposure",
    "DependentPolicyEvaluation",
    "policy_value_quantity",
    "evaluate_dependent_policies",
    "consume_dependent_policy_evaluation",
]
