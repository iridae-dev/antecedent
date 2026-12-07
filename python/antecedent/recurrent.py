"""Compile fully observed recurrent-event outcomes into ordinary unit-level studies.

The native preparer validates and reduces trajectories. An off-risk period means the subject
is observed but ineligible; it is not missing follow-up. Both the risk process and the fixed
window are part of the target outcome. Censoring and dependent units are not supported here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from . import _native
from ._table_snapshot import Table
from .errors import CausalTypeError, CausalValueError
from .prepared import PreparedAnalysis

__all__ = ["PreparedRecurrentStudy", "prepare"]


@dataclass(frozen=True, slots=True)
class PreparedRecurrentStudy:
    """Ordinary compiled study and native trajectory-preparation provenance.

    ``study`` is the same ordinary compiled study accepted by :func:`antecedent.estimate` and
    downstream operations. Its source-data identity binds the source snapshot and native
    preparation identity. The caller asserts independent units and complete observation;
    arbitrary dependence within each unit is retained in its one outcome row.
    """

    study: PreparedAnalysis[Any]
    source_snapshot: str
    preparation_identity: str
    estimand: Literal["count", "first_event"]
    start: float
    end: float
    periods: int
    units: int

    def estimate(self) -> Any:
        """Execute the ordinary prepared study."""
        return self.study.estimate()


def prepare(
    data: Mapping[str, Sequence[float]],
    *,
    units: Sequence[str],
    boundaries: Sequence[float],
    counts: Sequence[Sequence[int]],
    at_risk: Sequence[Sequence[bool]],
    observed: Sequence[Sequence[bool]],
    source_snapshot: str,
    independent_units: bool,
    risk_is_outcome: bool,
    within_unit_dependence: Literal["arbitrary"],
    estimand: Literal["count", "first_event"],
    outcome: str,
    treatment: str,
    graph: Any,
    **study_options: Any,
) -> PreparedRecurrentStudy:
    """Compile a count or first-event effect over a fixed, fully observed risk window.

    ``data`` contains one numeric baseline row per unit. ``counts``, ``at_risk`` and
    ``observed`` are unit-major matrices with one column per interval between adjacent
    ``boundaries``. Counts may exceed one. Complete observation, eligibility and independent
    units are caller declarations; ``within_unit_dependence="arbitrary"`` specifies that
    periods within a unit may depend on one another. The native preparer refuses incomplete
    follow-up and events
    outside eligibility. A false ``at_risk`` means observed and ineligible, not censoring.
    The risk process is part of the outcome, so ``risk_is_outcome=True`` is required.
    """
    from . import AverageEffect
    from .prepared import prepare as prepare_study

    if not isinstance(data, Mapping):
        raise CausalTypeError("data must map numeric baseline column names to columns")
    names = list(data)
    try:
        snapshot, identity, n, periods, start, end = _native.recurrent_table(
            names,
            [list(data[name]) for name in names],
            list(units),
            list(boundaries),
            [list(row) for row in counts],
            [list(row) for row in at_risk],
            [list(row) for row in observed],
            independent_units,
            risk_is_outcome,
            within_unit_dependence,
            estimand,
            outcome,
            source_snapshot,
        )
    except (TypeError, OverflowError) as error:
        raise CausalValueError(f"invalid recurrent trajectory declaration: {error}") from error
    table = Table(snapshot, (*names, outcome))
    study = prepare_study(
        table, query=AverageEffect(treatment, outcome), graph=graph, **study_options
    )
    return PreparedRecurrentStudy(
        study, source_snapshot, identity, estimand, start, end, periods, n
    )
