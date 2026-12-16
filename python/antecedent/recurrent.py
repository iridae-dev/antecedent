"""Compile fully observed recurrent-event outcomes into ordinary unit-level studies.

The native preparer validates and reduces trajectories. An off-risk period means the subject
is observed but ineligible; it is not missing follow-up. Both the risk process and the fixed
window are part of the target outcome. Censoring and dependent units are not supported here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, Literal

from . import _native
from ._table_snapshot import Table
from .errors import CausalTypeError, CausalValueError
from .execution import resolve_execution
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

    run = estimate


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
    if len(data) > 1024:
        raise CausalValueError("baseline table exceeds its bounded size")
    names = list(islice(iter(data), 1025))
    if len(names) != len(data):
        raise CausalValueError("baseline names changed during preparation")
    try:
        n_units, periods = len(units), len(boundaries) - 1
        if (
            n_units == 0
            or n_units > 1_000_000
            or periods <= 0
            or periods > 4096
            or n_units * periods > 10_000_000
            or len(names) > 1024
            or n_units * (len(names) + 1) > 10_000_000
        ):
            raise CausalValueError("recurrent input exceeds its bounded size")
        if any(len(data[name]) != n_units for name in names):
            raise CausalValueError("each baseline column must have one value per unit")
        if any(
            len(matrix) != n_units or any(len(matrix[i]) != periods for i in range(n_units))
            for matrix in (counts, at_risk, observed)
        ):
            raise CausalValueError("each unit must have every declared period")
        if sum(len(units[i]) * 4 for i in range(n_units)) > 16_000_000:
            raise CausalValueError("unit identities exceed their bounded size")
        execution = resolve_execution(study_options.get("execution"))
        snapshot, identity, n, periods, start, end = execution._call(
            _native.recurrent_table,
            names,
            [data[name] for name in names],
            units,
            boundaries,
            counts,
            at_risk,
            observed,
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
    study_options["execution"] = execution
    study = prepare_study(
        table, query=AverageEffect(treatment, outcome), graph=graph, **study_options
    )
    return PreparedRecurrentStudy(
        study, source_snapshot, identity, estimand, start, end, periods, n
    )
