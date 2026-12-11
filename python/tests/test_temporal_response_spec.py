"""Temporal-response query policy is owned by Rust, not mirrored in Python."""

from __future__ import annotations

import antecedent
import pytest
from antecedent._native import temporal_response_spec as native_spec
from antecedent.errors import CausalValueError
from antecedent.query import temporal_response_spec as spec


def test_python_support_is_the_native_support():
    raw = native_spec()
    with pytest.deprecated_call(match="max_horizons is no longer a limit"):
        assert spec.max_horizons == raw["max_horizons"]
    with pytest.deprecated_call(match="max_cells is no longer a limit"):
        assert spec.max_cells == raw["max_cells"]
    assert list(spec.allowed_policies) == list(raw["allowed_policies"])
    assert spec.default_policy == raw["default_policy"]
    assert spec.default_treatment_lag == raw["default_treatment_lag"]
    assert spec.default_policy in spec.allowed_policies


def test_query_defaults_come_from_the_support():
    assert antecedent.PulseEffect("t", "y").treatment_lag == spec.default_treatment_lag
    assert antecedent.SustainedEffect("t", "y").treatment_lag == spec.default_treatment_lag
    curve = antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1])
    assert curve.treatment_lag == spec.default_treatment_lag
    assert curve.policy == spec.default_policy
    path = antecedent.InterventionResponse("y", intervention={"t": 1.0}, horizons=[1])
    assert path.treatment_lag == spec.default_treatment_lag
    assert path.policy == spec.default_policy


def test_construction_refuses_unknown_policies_and_states_no_fixed_horizon_or_cell_cap():
    # The native support states no fixed horizon count or cell ceiling: execution memory bounds
    # materialization when the response is computed, not construction.
    with pytest.deprecated_call():
        assert spec.max_horizons == native_spec()["max_horizons"]
        assert spec.max_cells == native_spec()["max_cells"]
    with pytest.raises(CausalValueError, match=spec.allowed_policies[0]):
        antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1], policy="dynamic")
    long = list(range(1, 513))
    curve = antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=long)
    assert curve.horizons == tuple(long)
    with pytest.raises(CausalValueError, match="strictly increasing"):
        antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[*long, 3])
    horizons = list(range(1, 1001))
    doses = [float(i) for i in range(1001)]
    curve = antecedent.ResponseCurve("t", "y", grid=doses, horizons=horizons)
    assert len(curve.grid) * len(curve.horizons) == 1_001_000
