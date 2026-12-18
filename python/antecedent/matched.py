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
import struct
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import _retained
from ._artifact_protocol import (
    ExportedArtifact,
    artifact_consumer,
    artifact_export,
    artifact_from_receipt,
    container_bytes,
)
from ._deprecation import fields_deprecated
from ._digest import canonical_digest
from ._native import matched_case_control_odds_ratio as _matched_case_control_odds_ratio
from ._scientific import ScientificResult
from ._treatment_labels import _is_missing
from ._untrusted_text import admit_encoded_length, artifact_ceiling, encoded_length, loads_untrusted
from .errors import CausalResourceError, CausalSerializationError, CausalTypeError, CausalValueError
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
_POINTER = struct.calcsize("P")
_EXPANDED_ROW_BYTES = (
    # The expansion keeps one pointer per row in each of the stratum, case and exposed lists
    # (the labels and the 0/1 floats themselves are shared objects).
    3 * _POINTER
    # The odds-ratio entry rebuilds the labels (one str object and its pointer per row) and
    # converts case and exposed to fresh float lists (a float object and a pointer each).
    + (_POINTER + sys.getsizeof("0"))
    + 2 * (_POINTER + sys.getsizeof(1.0))
    # The native call copies them: a String header per label (pointer, capacity, length) and
    # two f64 vectors.
    + 3 * _POINTER
    + 2 * struct.calcsize("d")
)
"""Planned bytes one rebuilt row occupies across the Python lists and their native copies."""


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
        return str(json.loads(self._export_bytes())["digest"])

    @artifact_export
    def export(self) -> ExportedArtifact[MatchedCaseControlResult]:
        return artifact_from_receipt(self, self._export_bytes())

    def _export_bytes(self) -> bytes:
        """A self-describing JSON artifact that :func:`replay_matched_case_control` re-derives."""
        body: dict[str, Any] = {
            "format": _FORMAT,
            "sampling": self.sampling,
            "estimand": self.estimand,
            "claim": self.claim,
            "set_types": [list(row) for row in self.set_types],
            "counts": _counts_dict(self.counts),
            "log_odds_ratio": self.log_odds_ratio,
            "odds_ratio": self.odds_ratio,
        }
        return json.dumps({**body, "digest": _digest(body)}, sort_keys=True).encode("utf-8")


def _counts_dict(counts: MatchedSetCounts) -> dict[str, int]:
    return {
        "total": counts.total,
        "informative": counts.informative,
        "exposure_concordant": counts.exposure_concordant,
        "outcome_degenerate": counts.outcome_degenerate,
        "singleton": counts.singleton,
    }


def _digest(body: dict[str, Any]) -> str:
    return canonical_digest("antecedent.matched.result.v2", body)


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


def _bad(why: str) -> CausalSerializationError:
    return CausalSerializationError(f"matched case-control artifact: {why}")


def _expanded_rows(
    set_types: object, max_rows: int | None
) -> tuple[list[str], list[float], list[float]]:
    """Rebuild one representative row list from the stored sufficient statistic."""
    if not isinstance(set_types, list):
        raise _bad("set_types must be a list")
    stratum: list[str] = []
    case: list[float] = []
    exposed: list[float] = []
    for row in set_types:
        if not (
            isinstance(row, list)
            and len(row) == 5
            and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in row)
        ):
            raise _bad("a set type must be five non-negative integers")
        n, k, t, a, sets = row
        if not (0 <= a <= min(k, t) and t - a <= n - k and k <= n and n >= 1 and sets >= 1):
            raise _bad("a set type is not a possible matched set")
        if max_rows is not None and len(stratum) + n * sets > max_rows:
            raise CausalResourceError(
                f"matched case-control artifact expands past max_rows={max_rows}"
            )
        members = [(1.0, 1.0)] * a + [(1.0, 0.0)] * (k - a)
        members += [(0.0, 1.0)] * (t - a) + [(0.0, 0.0)] * (n - k - (t - a))
        for _ in range(sets):
            label = str(len(stratum))
            for y, x in members:
                stratum.append(label)
                case.append(y)
                exposed.append(x)
    return stratum, case, exposed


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
    odds ratio and every count are recomputed and compared bit for bit with the stored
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
    try:
        body = loads_untrusted(artifact, "matched case-control artifact", execution)
    except CausalSerializationError as error:
        raise _bad("not valid JSON") from error
    if not isinstance(body, dict) or body.get("format") != _FORMAT:
        raise _bad(f"format must be {_FORMAT!r}")
    stored = body.pop("digest", None)
    if stored != _digest(body):
        raise _bad("digest does not match the content")
    if expected_identity is not None and stored != expected_identity:
        raise _bad("identity differs from independently retained expected_identity")
    expected_keys = {
        "format",
        "sampling",
        "estimand",
        "claim",
        "set_types",
        "counts",
        "log_odds_ratio",
        "odds_ratio",
    }
    if set(body) != expected_keys or body["claim"] != "point_only":
        raise _bad("unexpected fields or claim")
    if not (isinstance(body["sampling"], str) and isinstance(body["estimand"], str)):
        raise _bad("sampling and estimand must be strings")
    # The expansion is quoted against the execution's memory budget (its memory limit, else the
    # untrusted-artifact default) before any row is built; a caller's max_rows only tightens it.
    budget_rows = artifact_ceiling(execution) // _EXPANDED_ROW_BYTES
    max_rows = budget_rows if max_rows is None else min(max_rows, budget_rows)
    stratum, case, exposed = _expanded_rows(body["set_types"], max_rows)
    again = matched_case_control_odds_ratio(
        stratum=stratum,
        case=case,
        exposed=exposed,
        sampling=body["sampling"],
        estimand=body["estimand"],
        execution=execution,
    )
    if (
        again.log_odds_ratio != body["log_odds_ratio"]
        or again.odds_ratio != body["odds_ratio"]
        or _counts_dict(again.counts) != body["counts"]
        or json.loads(json.dumps(again.set_types)) != body["set_types"]
    ):
        raise _bad("the stored result does not reproduce from its sufficient statistic")
    return again
