"""Each structural program reports the support decision of the unit its route runs under."""

import random

import pytest
from antecedent import events, latent_soft_intervention, mnar_fixed_shift


def _assert_decision(decision: dict | None, unit: str) -> None:
    assert decision is not None
    assert decision["unit"] == unit
    assert decision["supported"] == (decision["status"] == "supported")
    assert decision["status"] in {"supported", "not_supported"}
    if decision["supported"]:
        assert decision["missing_evidence"] == []


def _event_process():
    declaration = {
        "operation": "forecast",
        "request": {
            "history": {
                "catalog": ["mention"],
                "time_unit": "hour",
                "origin": "launch",
                "source": "news",
                "empty_origin": 0.0,
                "window": {"start": 0.0, "end": 1.0},
                "left": [],
                "events": [],
            },
            "forecast": {"start": 1.0, "end": 3.0},
            "source": {"kind": "fixture", "paths": [[{"time": 1.25, "kind": 0}], []]},
            "paths": 2,
            "max_events": 8,
            "seed": 33,
        },
    }
    return events.prepare(declaration)


def _latent_soft_intervention():
    rng = random.Random(230)
    groups: list[list[list[float]]] = [[], []]
    for arm, group in enumerate(groups):
        for _ in range(240):
            x = rng.gauss(0.0, 1.0)
            first = 0.3 * x + rng.gauss(0.0, 0.5) + 2.0 * arm
            second = -0.3 * x + rng.gauss(0.0, 0.5)
            group.append([x, first, second, first + second + rng.gauss(0.0, 0.5)])
    prepared = latent_soft_intervention.prepare(
        variables=("x", "first", "second", "outcome"),
        edges=(("x", "first"), ("x", "second"), ("first", "outcome"), ("second", "outcome")),
        context=("x",),
        candidates=("first", "second"),
        baseline=groups[0],
        action=groups[1],
        population="path_population",
        randomized=True,
        version_exogenous_given_context=True,
    )
    return prepared


def _mnar_fixed_shift():
    ids: list[int] = []
    arm: list[float] = []
    outcome: list[float | None] = []
    for flag, (assigned, observed) in ((0.0, (30, 24)), (1.0, (40, 28))):
        for i in range(assigned):
            ids.append(len(ids))
            arm.append(flag)
            outcome.append((i * 7 % 11) / 3.0 + flag if i < observed else None)
    prepared = mnar_fixed_shift.prepare_fixed_shift(
        ids,
        arm,
        outcome,
        population="target",
        design="independent_randomized_arms",
        treated_shift=0.8,
    )
    return prepared


@pytest.mark.parametrize(
    ("build", "unit"),
    [
        (_event_process, "forecast.event_process"),
        (_latent_soft_intervention, "estimate.latent_soft_intervention"),
        (_mnar_fixed_shift, "mnar_fixed_shift.compiled_candidate"),
    ],
    ids=["event-process", "latent-soft-intervention", "mnar-fixed-shift"],
)
def test_each_structural_program_reports_the_unit_its_route_runs_under(build, unit) -> None:
    _assert_decision(build().unit_support(), unit)
