"""A family result's ``measurement`` names the evidence unit its route runs under.

Each case builds the result the way its own tests do and asserts the unit id the measurement
reports. A result a compiled route produced names that route's unit. A result replayed from an
artifact names its unit when the artifact itself records which evaluation produced it (a design
ranking, a choice ranking), as the calibration state those results carried before did; a replayed
result without such a record, or an object decided outside any unit, names none.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from antecedent import adaptive_inference as ai
from antecedent import discretized_composition as dc
from antecedent._api import RefusalReport
from antecedent.matched import matched_case_control_odds_ratio
from antecedent.outcomes import require_success

from _transport_fixtures import compose, gaussian_chain


def _matched() -> Any:
    return matched_case_control_odds_ratio(
        stratum=["a", "a", "b", "b", "c", "c"],
        case=[1, 0, 1, 0, 1, 0],
        exposed=[1, 0, 0, 1, 1, 0],
        sampling="matched_case_control",
        level=0.95,
    )


def _discretized_contrast() -> Any:
    bridged = compose(gaussian_chain()).discretize(4)
    return require_success(bridged.mean_contrast(dc.DiscreteContrast.ate("Y", "X", high=3, low=0)))


def _repeated_measures_procedure() -> Any:
    return ai.RepeatedMeasuresProcedure.declare(
        ai.RepeatedMeasuresDeclaration(
            arms=2,
            assignment=ai.UnitAssignment.fixed((0.5, 0.5)),
            enrolment=(2,),
            structure=ai.OutcomeStructure.repeated_measures(
                4, 2.0, ai.WithinUnitCorrelation.compound_symmetric(0.3)
            ),
            analysis=ai.FinalAnalysis.cluster_robust(),
            stopping=ai.ProcedureStopping.no_stopping(),
            lag_looks=0,
        )
    )


def _repeated_measures_report() -> Any:
    return _repeated_measures_procedure().closed_form((0.0, 0.5))


def _refusal_report() -> Any:
    return RefusalReport(operation="estimate", code="invalid_argument", message="declined")


CASES: list[tuple[str, Callable[[], Any], str | None]] = [
    ("matched_case_control", _matched, "capability:design_based.matched_case_control"),
    (
        "discretized_contrast",
        _discretized_contrast,
        "capability:structural.discretized_linear_gaussian_bridge",
    ),
    (
        "repeated_measures_report",
        _repeated_measures_report,
        "capability:propagation_chain.adaptive_repeated_measures",
    ),
    ("refusal_report", _refusal_report, None),
]


@pytest.mark.parametrize(("name", "build", "unit"), CASES, ids=[case[0] for case in CASES])
def test_a_family_result_names_the_unit_of_its_route(
    name: str, build: Callable[[], Any], unit: str | None
) -> None:
    assert build().measurement.unit == unit
