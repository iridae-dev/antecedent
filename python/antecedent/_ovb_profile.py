"""Omitted-variable-bias contours and grouped observed-covariate benchmarks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._native import ovb_contour_native, ovb_profile_native
from .errors import CausalValueError


@dataclass(frozen=True, slots=True)
class OvbPoint:
    """Adjustment at a single pair of hypothetical confounding strengths."""

    r2dz: float
    r2yz: float
    adjusted_estimate: float
    adjusted_standard_error: float
    adjusted_t: float | None
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class OvbContour:
    """Pointwise adjustments, ordered by treatment strength, then outcome strength."""

    alpha: float
    treatment_grid: tuple[float, ...]
    outcome_grid: tuple[float, ...]
    points: tuple[OvbPoint, ...]


@dataclass(frozen=True, slots=True)
class OvbBenchmark:
    """Joint observed partial R²s and the adjusted effect at one bound."""

    name: str
    observed_treatment_r2: float
    observed_outcome_r2: float
    kd: float
    ky: float
    point: OvbPoint


@dataclass(frozen=True, slots=True)
class OvbProfile:
    """Unweighted OLS summary, grouped benchmarks, and the full two-axis contour."""

    estimate: float
    standard_error: float
    dof: float
    contour: OvbContour
    benchmarks: tuple[OvbBenchmark, ...]
    program: str | None = None
    original_executions: int | None = None


def _contour(payload: dict[str, Any]) -> OvbContour:
    return OvbContour(
        alpha=payload["alpha"],
        treatment_grid=tuple(payload["treatment_grid"]),
        outcome_grid=tuple(payload["outcome_grid"]),
        points=tuple(OvbPoint(**point) for point in payload["points"]),
    )


def omitted_variable_bias_contour(
    estimate: float,
    standard_error: float,
    dof: float,
    *,
    treatment_grid: Sequence[float],
    outcome_grid: Sequence[float],
    alpha: float = 0.05,
) -> OvbContour:
    """Evaluate an OLS summary over two ascending partial-R² axes.

    The treatment axis is in [0, 1) and the outcome axis in [0, 1]. Each point moves
    the estimate toward zero by the maximum bias for those strengths. Its t interval
    is conditional on the scenario. The grid has no simultaneous coverage claim.
    Supply a classical unweighted OLS standard error and residual degrees of freedom.
    """
    return _contour(
        json.loads(
            ovb_contour_native(estimate, standard_error, dof, treatment_grid, outcome_grid, alpha)
        )
    )


def omitted_variable_bias_profile(
    data: Mapping[str, Sequence[float]],
    *,
    outcome: str,
    treatment: str,
    covariates: Sequence[str],
    treatment_grid: Sequence[float],
    outcome_grid: Sequence[float],
    benchmark_groups: Mapping[str, Sequence[str]] | None = None,
    multipliers: Sequence[tuple[float, float]] = ((1.0, 1.0),),
    alpha: float = 0.05,
) -> OvbProfile:
    """Fit unweighted OLS on complete data and benchmark named covariate groups.

    Declare each group as a sequence of fitted covariate column names. A group can
    represent all dummy columns of a factor or all columns of a spline basis. Each
    multiplier pair scales the group's treatment and outcome strengths, respectively.
    The contour is computed for the coefficient of this OLS fit.
    """
    columns = {name: index for index, name in enumerate(covariates)}
    if len(columns) != len(covariates) or treatment in columns or outcome in columns:
        raise CausalValueError(
            "covariate names must be distinct from each other, treatment and outcome"
        )
    if treatment == outcome:
        raise CausalValueError("treatment and outcome must name different columns")
    try:
        groups = [
            (name, [columns[column] for column in members])
            for name, members in (benchmark_groups or {}).items()
        ]
    except KeyError as error:
        raise CausalValueError(
            f"benchmark column {error.args[0]!r} is not a fitted covariate"
        ) from error
    payload = json.loads(
        ovb_profile_native(
            data[outcome],
            data[treatment],
            [data[name] for name in covariates],
            groups,
            multipliers,
            treatment_grid,
            outcome_grid,
            alpha,
        )
    )
    return _decode_ovb_profile(payload)


def _decode_ovb_profile(payload: dict[str, Any]) -> OvbProfile:
    benchmarks = tuple(
        OvbBenchmark(**{**row, "point": OvbPoint(**row["point"])}) for row in payload["benchmarks"]
    )
    return OvbProfile(
        estimate=payload["estimate"],
        standard_error=payload["standard_error"],
        dof=payload["dof"],
        contour=_contour(payload["contour"]),
        benchmarks=benchmarks,
        program=payload.get("program"),
        original_executions=payload.get("original_executions"),
    )
