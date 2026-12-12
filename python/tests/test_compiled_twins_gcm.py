"""The direct fitted-model contrasts warn and agree with the compiled counterfactual route."""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.outcomes import require_success

EDGES = [("x", "m"), ("m", "y"), ("x", "y")]


def _data(n: int = 2000, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=3.0, scale=1.0, size=n)
    m = 1.0 + 0.8 * x + rng.normal(scale=0.3, size=n)
    y = 0.5 * m + 0.2 * x + rng.normal(scale=0.1, size=n)
    return {"x": x, "m": m, "y": y}


ROUTE_CANDIDATES = ["linear", "interactions", "additive_spline"]


def _fit(data: dict[str, np.ndarray]):
    """The model the compiled counterfactual route refits: its own candidate set."""
    return ant.model.fit_gcm(
        list(data), list(data.values()), EDGES, candidates=ROUTE_CANDIDATES
    )


def _counterfactual_contrasts_case() -> None:
    data = _data()
    gcm = _fit(data)
    with pytest.warns(
        AntecedentDeprecationWarning,
        match="antecedent.counterfactual.FittedGcm.counterfactual_contrasts",
    ):
        direct = gcm.counterfactual_contrasts(
            ["m", "y"], {"x": 1.0}, {"x": 0.0}, execution=ant.Execution(seed=5)
        )
    compiled = require_success(
        ant.analyze(
            data,
            graph=EDGES,
            query=ant.Counterfactual("x", "m", also_outcomes=("y",)),
            refute="none",
            execution=ant.Execution(seed=5),
        )
    ).counterfactual_contrasts
    assert [c.outcome for c in compiled] == [c.outcome for c in direct.contrasts] == ["m", "y"]
    for route, kernel in zip(compiled, direct.contrasts, strict=True):
        np.testing.assert_allclose(route.unit_effects, kernel.unit_effects, rtol=1e-9)
        assert route.mean_effect == pytest.approx(kernel.mean_ite, rel=1e-9)


def _joint_baseline_case() -> None:
    data = _data()
    gcm = _fit(data)
    with pytest.warns(AntecedentDeprecationWarning):
        direct = gcm.counterfactual_contrasts(
            ["y"], {"x": 1.0, "m": 2.0}, {"x": 0.0, "m": 0.0}, execution=ant.Execution(seed=5)
        )
    compiled = require_success(
        ant.analyze(
            data,
            graph=EDGES,
            query=ant.Counterfactual(
                "x",
                "y",
                active_interventions={"m": 2.0},
                control_interventions={"m": 0.0},
            ),
            refute="none",
            execution=ant.Execution(seed=5),
        )
    )
    np.testing.assert_allclose(compiled.unit_effects, direct.contrast("y").unit_effects, rtol=1e-9)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_counterfactual_contrasts_case, id="counterfactual_contrasts"),
        pytest.param(_joint_baseline_case, id="joint_baseline"),
    ],
)
def test_direct_counterfactual_contrasts_warn_and_match_the_compiled_route(case) -> None:
    case()


def test_model_from_the_standard_candidates_keeps_the_direct_contrasts_undeprecated() -> None:
    """A standard-candidate model can select other mechanisms than the route, so no warning."""
    import warnings

    data = _data()
    gcm = ant.model.fit_gcm(list(data), list(data.values()), EDGES)
    assert not gcm._native.counterfactual_route_refits_this_model
    with warnings.catch_warnings():
        warnings.simplefilter("error", AntecedentDeprecationWarning)
        gcm.counterfactual_contrasts(["y"], {"x": 1.0}, {"x": 0.0}, execution=ant.Execution(seed=5))


def test_model_with_its_own_splits_keeps_the_direct_contrasts_undeprecated() -> None:
    import warnings

    data = _data()
    gcm = ant.model.fit_gcm(
        list(data),
        list(data.values()),
        EDGES,
        candidates=ROUTE_CANDIDATES,
        splits="time_ordered",
    )
    assert not gcm._native.counterfactual_route_refits_this_model
    with warnings.catch_warnings():
        warnings.simplefilter("error", AntecedentDeprecationWarning)
        gcm.counterfactual_contrasts(["y"], {"x": 1.0}, {"x": 0.0}, execution=ant.Execution(seed=5))
