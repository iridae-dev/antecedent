"""Soft overlays act on propagated means, not clipped stochastic draws."""

import antecedent
import numpy as np
import pytest
from antecedent.errors import CausalValueError
from antecedent.intervention import Soft
from antecedent.outcomes import require_success

from _repo_text import REPO_ROOT, load_json


@pytest.mark.parametrize(
    "family,params", [("multiplicative", [2.0]), ("truncated_shift", [3.0, 0.0, 2.0])]
)
def test_extra_soft_families_consume_native_mean_dynamics(family, params):
    fixture = load_json(
        REPO_ROOT
        / "assurance/verification/conformance/response/temporal_soft_mean_mechanisms/expected.json"
    )
    n = fixture["generation"]["n"]
    t = 1.0 + np.sin(np.arange(n) * 1.719)
    y = 1.0 + 2.0 * np.roll(t, 1) + 3.0 * np.roll(t, 2)
    result = require_success(
        antecedent.analyze(
            {"t": t, "y": y},
            graph=[("t", 1, "y", 0), ("t", 2, "y", 0)],
            query=antecedent.InterventionResponse(
                "y",
                intervention=Soft("t", family, parameters=params),
                horizons=[1],
                policy="pulse",
                treatment_lag=1,
            ),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=17),
        )
    )
    assert result.response.values[0][0] == pytest.approx(
        fixture["python_reduced_graph"]["mean"], abs=fixture["python_reduced_graph"]["atol"]
    )


@pytest.mark.parametrize(
    "family,params,message",
    [
        ("multiplicative", [], "multiplicative requires exactly one parameter"),
        ("multiplicative", [1.0, 2.0], "multiplicative requires exactly one parameter"),
        ("multiplicative", [float("nan")], "parameters must be finite"),
        ("truncated_shift", [1.0], "truncated_shift requires delta, lower, upper"),
        ("truncated_shift", [1.0, 3.0, 2.0], "lower bound exceeds upper bound"),
        ("truncated_shift", [1.0, 0.0, float("inf")], "parameters must be finite"),
    ],
)
def test_extra_soft_malformed_parameters_fail_at_construction(family, params, message):
    with pytest.raises(CausalValueError, match=message):
        Soft("t", family, parameters=params)
