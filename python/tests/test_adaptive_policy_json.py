"""Policy-search configuration refuses wrongly typed or out-of-range members."""

from __future__ import annotations

import json

import numpy as np
import pytest
from antecedent import _native
from antecedent import adaptive_policy as ap
from antecedent.errors import CausalResourceError
from antecedent.execution import Execution, ResourceLimits

from test_adaptive_policy import TreatmentSource


def _config(**overrides):
    feature = {"variable": 0, "lag": 0, "range": [-4.0, 4.0]}
    config = {
        "families": [
            {
                "id": "threshold",
                "kind": "threshold",
                "feature": 0,
                "features": [feature],
                "action_bounds": [0.0, 1.0],
            }
        ],
        "seed": 1,
        "max_evaluations": 30,
    }
    config.update(overrides)
    return config


def _search(config):
    return _native.adaptive_policy_search(json.dumps(config), TreatmentSource())


def test_valid_configuration_runs():
    assert json.loads(_search(_config()))["families"]


def _search_with(**overrides):
    return lambda: _search(_config(**overrides))


def _search_with_feature(feature):
    def run():
        config = _config()
        config["families"][0]["features"] = [feature]
        return _search(config)

    return run


def _search_with_negative_variable_index():
    feature = ap.Feature(variable=-1, range=(-4.0, 4.0))
    family = ap.Threshold("threshold", action_bounds=(0.0, 1.0), features=[feature], feature=0)
    return ap.search([family], TreatmentSource(), max_evaluations=30)


_RANGE = [-4.0, 4.0]


@pytest.mark.parametrize(
    ("call", "match"),
    [
        pytest.param(_search_with(held_out=True), "field", id="held_out-bool"),
        pytest.param(_search_with(standing=3), "field", id="standing-int"),
        pytest.param(_search_with(objective=1), "field", id="objective-int"),
        pytest.param(_search_with(polish="yes"), "field", id="polish-str"),
        pytest.param(_search_with(max_evaluations="5000"), "field", id="max_evaluations-str"),
        pytest.param(_search_with(population=24.5), "field", id="population-float"),
        pytest.param(_search_with(seed=-1), "field", id="seed-negative"),
        pytest.param(_search_with(baseline=-1), "field", id="baseline-negative"),
        pytest.param(_search_with(spread_tolerance="tight"), "field", id="spread_tolerance-str"),
        pytest.param(
            _search_with_feature({"variable": 0, "lag": 1.0, "range": _RANGE}),
            "field",
            id="feature-lag-float",
        ),
        pytest.param(
            _search_with_feature({"variable": 0, "lag": -1, "range": _RANGE}),
            "field",
            id="feature-lag-negative",
        ),
        pytest.param(
            _search_with_feature({"variable": 0, "lag": "1", "range": _RANGE}),
            "field",
            id="feature-lag-str",
        ),
        pytest.param(
            _search_with_feature({"variable": -1, "lag": 0, "range": _RANGE}),
            "field",
            id="feature-variable-negative",
        ),
        pytest.param(
            _search_with_feature({"variable": 0.5, "lag": 0, "range": _RANGE}),
            "field",
            id="feature-variable-float",
        ),
        pytest.param(
            _search_with(
                constraints={"cumulative_cost": {"bound": 5.0, "max_violation_probability": "0.1"}}
            ),
            "max_violation_probability",
            id="chance-bound-probability-str",
        ),
        pytest.param(
            _search_with_negative_variable_index, "variable", id="negative-variable-index"
        ),
    ],
)
def test_wrongly_typed_or_out_of_range_members_are_refused(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_rows_over_bound_refused():
    from antecedent.counterfactual import fit_gcm

    rng = np.random.default_rng(5)
    price = rng.normal(25.0, 4.0, 200)
    demand = 50.0 - 0.8 * price + rng.normal(0.0, 1.0, 200)
    fitted = fit_gcm(["price", "demand"], [price, demand], [("price", "demand")])
    feature = ap.Feature(variable="demand", lag=1, range=(0.0, 60.0))
    family = ap.Schedule("schedule", action_bounds=(0.0, 60.0), features=[feature], steps=3)
    model = ap.ModelSource(
        action="price",
        outcome="demand",
        horizon=3,
        observed=["demand"],
        rows=10**12,
        held_out_rows=10,
        initial_state={"demand": 30.0},
    )
    # The rollout is admitted against the execution's memory limit; a trillion simulated rows
    # do not fit in it.
    bounded = Execution(limits=ResourceLimits(memory_bytes=1 << 30))
    with pytest.raises(CausalResourceError):
        ap.search_model(fitted, [family], model, max_evaluations=10, execution=bounded)
