"""Conditional odds ratio from matched case-control sets.

The data are matched sets sampled on the outcome: each stratum holds one or more
cases and their matched controls, with a binary exposure. The one estimand is the
**conditional odds ratio** of exposure, estimated by the exact conditional
likelihood (conditional logistic regression), which removes the set-specific
intercepts that outcome-dependent sampling distorts. The declaration is explicit:
``sampling="matched_case_control"`` is required.

Sets that cannot inform the odds ratio are counted, never silently dropped: sets
with no case or no control (singletons included) and sets whose members all share
one exposure value contribute nothing to the likelihood.

``level=...`` adds the Wald interval of the odds ratio (``interval``) with its calibration
slot (``interval_calibration``). No coverage record measures the construction, so the slot
status is ``not_measured``; the interval is reported regardless and is not part of the
exported artifact.

``result.export()`` writes a JSON artifact carrying the set-shape sufficient statistic
and a digest; :func:`replay_matched_case_control` rebuilds the sets from it and
recomputes the estimate and counts bit for bit.

Refused, with a registered reason code:

* any risk-scale estimand (``population_risk``, ``absolute_risk``, ``risk_difference``,
  ``risk_ratio``): ``effect_not_identified``, because the case fraction is fixed by the
  design and no prevalence or selection information is taken;
* a ``level`` outside ``(0, 1)``: ``invalid_argument``;
* a set collection with no informative set (``effect_not_identified``) or whose
  conditional likelihood has no finite maximizer (``route_not_supported``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    container_bytes,
)
from ._deprecation import fields_deprecated
from ._native import matched_case_control_consume as _matched_case_control_consume
from ._native import matched_case_control_export as _matched_case_control_export
from ._native import matched_case_control_odds_ratio as _matched_case_control_odds_ratio
from ._scientific import ScientificResult
from ._treatment_labels import _is_missing
from ._untrusted_text import admit_encoded_length, encoded_length
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, resolve_execution

if TYPE_CHECKING:
    from ._artifact_protocol import ExportedArtifact

__all__ = [
    "MatchedCaseControlResult",
    "MatchedSetCounts",
    "matched_case_control_odds_ratio",
    "replay_matched_case_control",
]

_FORMAT = "matched_case_control_v1"


@dataclass(frozen=True, slots=True)
class MatchedSetCounts:
    """What every matched set contributed; the last three classes carry no information.

    ``total == informative + exposure_concordant + outcome_degenerate``.
    ``singleton`` counts sets of one member and is a subset of ``outcome_degenerate``.
    """

    total: int
    informative: int
    exposure_concordant: int
    outcome_degenerate: int
    singleton: int


@fields_deprecated(interval_calibration="measurement")
@dataclass(frozen=True, slots=True)
class MatchedCaseControlResult(ScientificResult):
    """The conditional odds ratio, with an optional Wald ``interval`` and its calibration slot.

    ``interval`` is ``(lower, upper)`` of the odds ratio at ``interval_level`` when a level
    was requested, ``None`` otherwise; ``interval_calibration`` is its calibration slot
    (``status`` is ``not_measured`` while no coverage record measures the construction).
    The exported artifact carries the point and counts only.

    ``set_types`` is the sufficient statistic of the declared sets: one
    ``(members, cases, exposed, exposed_cases, sets)`` row per distinct set shape,
    sorted. The conditional likelihood depends on the data only through it.
    """

    odds_ratio: float
    log_odds_ratio: float
    counts: MatchedSetCounts
    set_types: tuple[tuple[int, int, int, int, int], ...]
    estimand: str = "conditional_odds_ratio"
    sampling: str = "matched_case_control"
    claim: str = "point_only"
    interval: tuple[float, float] | None = None
    interval_level: float | None = None
    interval_calibration: Mapping[str, Any] | None = None
    _measurement: Any = field(default=None, repr=False, compare=False)

    @property
    def identity(self) -> str:
        """Content identity retained independently for artifact consumption."""
        return str(self._sealed()[1])

    @artifact_export
    def export(self) -> ExportedArtifact[MatchedCaseControlResult]:
        return ExportedArtifact(self._sealed()[0], _FORMAT)

    def _sealed(self) -> tuple[bytes, str]:
        """The study container :func:`replay_matched_case_control` re-derives, and its digest."""
        container, digest = _matched_case_control_export(
            self.sampling,
            self.estimand,
            self.claim,
            [tuple(row) for row in self.set_types],
            (
                self.counts.total,
                self.counts.informative,
                self.counts.exposure_concordant,
                self.counts.outcome_degenerate,
                self.counts.singleton,
            ),
            self.log_odds_ratio,
            self.odds_ratio,
        )
        return bytes(container), str(digest)


def _set_types(
    labels: list[str], case: list[float], exposed: list[float]
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Distinct set shapes ``(members, cases, exposed, exposed_cases)`` with their multiplicity."""
    tallies: dict[str, list[int]] = {}
    for label, y, x in zip(labels, case, exposed, strict=True):
        tally = tallies.setdefault(label, [0, 0, 0, 0])
        tally[0] += 1
        tally[1] += int(y)
        tally[2] += int(x)
        tally[3] += int(y and x)
    shapes: dict[tuple[int, int, int, int], int] = {}
    for n, k, t, a in tallies.values():
        shapes[(n, k, t, a)] = shapes.get((n, k, t, a), 0) + 1
    return tuple((n, k, t, a, sets) for (n, k, t, a), sets in sorted(shapes.items()))


def _floats(name: str, values: Iterable[Any]) -> list[float]:
    try:
        return [float(v) for v in values]
    except (TypeError, ValueError) as error:
        raise CausalTypeError(f"{name} must be a sequence of 0/1 numbers") from error


def matched_case_control_odds_ratio(
    *,
    stratum: Iterable[Any],
    case: Iterable[Any],
    exposed: Iterable[Any],
    sampling: str,
    estimand: str = "conditional_odds_ratio",
    level: float | None = None,
    execution: Execution | None = None,
) -> MatchedCaseControlResult:
    """Conditional odds ratio of matched sets by exact conditional likelihood.

    ``stratum``, ``case`` (1 = case, 0 = control) and ``exposed`` (1 = exposed) are
    parallel row sequences; non-missing stratum labels are compared as their ``str``. ``sampling``
    must be ``"matched_case_control"`` (sets sampled on the outcome). A ``level`` in ``(0, 1)``
    adds the odds-ratio Wald interval with its calibration slot.
    """
    execution = resolve_execution(execution)
    labels = []
    for value in stratum:
        if _is_missing(value):
            raise CausalValueError("stratum labels must not be missing")
        labels.append(str(value))
    case_values = _floats("case", case)
    exposed_values = _floats("exposed", exposed)
    estimate = _matched_case_control_odds_ratio(
        labels,
        case_values,
        exposed_values,
        sampling=sampling,
        estimand=estimand,
        level=level,
        cancel=execution.cancel,
    )
    log_or, odds_ratio, total, informative, concordant, degenerate, singleton, bounds, measured = (
        estimate
    )
    return MatchedCaseControlResult(
        set_types=_set_types(labels, case_values, exposed_values),
        odds_ratio=odds_ratio,
        log_odds_ratio=log_or,
        counts=MatchedSetCounts(
            total=total,
            informative=informative,
            exposure_concordant=concordant,
            outcome_degenerate=degenerate,
            singleton=singleton,
        ),
        interval=None if bounds is None else (bounds[0], bounds[1]),
        interval_level=None if bounds is None else level,
        interval_calibration=None if bounds is None else json.loads(bounds[2]),
        _measurement=json.loads(measured),
    )


@artifact_consumer(
    proof="matched.replay_matched_case_control: independent semantic consumer checks declarations, identities and stored result; recomputes the scientific result",
    replayable=True,
)
def replay_matched_case_control(
    artifact: bytes | str,
    *,
    expected_identity: str | None = None,
    max_rows: int | None = None,
    execution: Execution | None = None,
    retained_identity: str | None = None,
) -> MatchedCaseControlResult:
    """Re-derive an exported result from its stored sufficient statistic.

    The digest is checked, the sets are rebuilt from ``set_types`` and the conditional
    odds ratio and every count are recomputed natively and compared bit for bit with the stored
    ones. A tampered, unknown-format or non-reproducing artifact is refused with
    :class:`~antecedent.errors.CausalSerializationError`; one that would expand past
    ``max_rows`` rows is refused with ``CausalResourceError`` before any work. The expansion is
    always admitted against the execution's memory budget (its memory limit, else the
    untrusted-artifact ceiling) as well, so ``max_rows`` only tightens it. Artifact text over that
    ceiling is refused before it is parsed.
    """
    execution = resolve_execution(execution)
    artifact = (
        container_bytes(artifact)
        if isinstance(artifact, (bytes, bytearray, memoryview, ExportedArtifact))
        else artifact
    )
    if isinstance(artifact, (bytes, bytearray, memoryview, str)):
        admit_encoded_length(encoded_length(artifact), "matched case-control artifact", execution)
    _retained.admit(
        artifact,
        retained_identity,
        "replay_matched_case_control",
        "replay_matched_case_control",
        bound=expected_identity is not None,
    )
    log_or, odds_ratio, total, informative, concordant, degenerate, singleton, shapes, measured = (
        _matched_case_control_consume(
            artifact.encode("utf-8") if isinstance(artifact, str) else bytes(artifact),
            expected_identity=expected_identity,
            max_rows=max_rows,
            cancel=execution.cancel,
        )
    )
    return MatchedCaseControlResult(
        set_types=tuple((n, k, t, a, sets) for n, k, t, a, sets in shapes),
        odds_ratio=odds_ratio,
        log_odds_ratio=log_or,
        counts=MatchedSetCounts(
            total=total,
            informative=informative,
            exposure_concordant=concordant,
            outcome_degenerate=degenerate,
            singleton=singleton,
        ),
        _measurement=json.loads(measured),
    )
