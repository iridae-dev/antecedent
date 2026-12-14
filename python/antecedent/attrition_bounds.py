"""Extreme-value bounds for the ATE of a randomized experiment with missing outcomes."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ._native import randomized_attrition_bounds_native

__all__ = [
    "AttritionBounds",
    "AttritionConfidenceInterval",
    "AttritionIdentifiedSet",
    "randomized_attrition_bounds",
]


@dataclass(frozen=True, slots=True)
class AttritionIdentifiedSet:
    """Plug-in lower and upper endpoints of the population identified set."""

    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class AttritionConfidenceInterval:
    """Finite-sample confidence interval for the entire population identified set."""

    lower: float
    upper: float
    level: float
    method: str = "hoeffding_union_bound"


@dataclass(frozen=True, slots=True)
class AttritionBounds:
    """Extreme-value bounds, counts by arm, and optional sampling inference."""

    identified_set: AttritionIdentifiedSet
    arm_sizes: tuple[int, int]
    arm_observed: tuple[int, int]
    outcome_support: tuple[float, float]
    sampling_interval: AttritionConfidenceInterval | None


def randomized_attrition_bounds(
    assignment: Sequence[int],
    outcome: Iterable[float | None],
    *,
    outcome_support: tuple[float, float],
    level: float | None = None,
) -> AttritionBounds:
    """Bound the full-population ATE under binary randomized assignment.

    Provide one row per independently sampled unit, including every randomized
    unit whose outcome is missing. Arm 0 is control and arm 1 is treatment.
    None and NaN represent missing outcomes. The declared outcome support covers both
    potential outcomes. Missing outcomes can take any values within this support.

    If requested, level produces a conservative Hoeffding interval for the
    entire population identified set, conditional on the assignment. Counts
    are ordered control, then treatment.
    """
    values = [None if value is None or math.isnan(value) else value for value in outcome]
    payload = json.loads(
        randomized_attrition_bounds_native(assignment, values, outcome_support, level)
    )
    interval = payload["sampling_interval"]
    return AttritionBounds(
        identified_set=AttritionIdentifiedSet(**payload["identified_set"]),
        arm_sizes=tuple(payload["arm_sizes"]),
        arm_observed=tuple(payload["arm_observed"]),
        outcome_support=tuple(payload["outcome_support"]),
        sampling_interval=None if interval is None else AttritionConfidenceInterval(**interval),
    )
