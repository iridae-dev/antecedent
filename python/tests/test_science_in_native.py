"""The estimates, defaults and refusals the Python layer used to compute now come from Rust."""

from __future__ import annotations

import math

import numpy as np
import pytest

from antecedent import _native
from antecedent.mnar_sensitivity import MnarSensitivityRefusal, mnar_ate_sensitivity
from antecedent.msm_sensitivity import msm_ate_sensitivity


def test_exceedance_outcome_keeps_an_unknown_outcome_unknown() -> None:
    events = _native.exceedance_outcome([0.5, math.nan, 2.0], [1.0, 0.0])
    assert events[0][0] == 0.0 and events[0][2] == 1.0 and math.isnan(events[0][1])
    assert events[1][0] == 1.0 and math.isnan(events[1][1])


def test_a_raw_contrast_replays_from_its_arm_statistics() -> None:
    difference, se = _native.raw_contrast_from_arms((4, 3.0, 8.0), (3, 1.0, 2.0))
    assert difference == 2.0
    assert se == pytest.approx(math.sqrt(8.0 / 3 / 4 + 2.0 / 2 / 3))
    assert _native.raw_contrast_from_arms((1, 3.0, 0.0), (3, 1.0, 2.0))[1] is None


def test_draws_spread_is_the_sample_mean_and_deviation() -> None:
    mean, sd = _native.draws_spread([1.0, 2.0, 3.0, 4.0])
    assert mean == 2.5 and sd == pytest.approx(math.sqrt(5.0 / 3.0))
    with pytest.raises(ValueError, match="two draws"):
        _native.draws_spread([1.0])


def test_forward_effect_refuses_a_constant_treatment_residual() -> None:
    names = ["t", "y"]
    columns = [np.array([1.0, 1.0, 0.0]), np.array([1.0, 2.0, 3.0])]
    with pytest.raises(Exception, match="no variation"):
        _native.forward_external_effect(
            names,
            columns,
            [("t", "y")],
            "t",
            "y",
            "dml",
            np.array([1.0, 1.0]),
            np.array([1.0, 2.0]),
            treatment_hat=np.array([1.0, 1.0]),
            outcome_hat=np.array([0.0, 0.0]),
        )


def test_msm_defaults_come_from_the_library() -> None:
    result = msm_ate_sensitivity([_stratum()], 3.0)
    assert len(result.grid) == 17
    assert result.tolerance == 1e-10


def test_mnar_defaults_and_estimator_choice_come_from_the_library() -> None:
    treatment = [0.0, 1.0] * 20
    outcome = [float(i % 5) for i in range(40)]
    outcome[3] = math.nan
    result = mnar_ate_sensitivity(
        treatment, outcome, model="delta_pattern_mixture", lower=-1.0, upper=1.0
    )
    assert len(result.grid) == 21
    with pytest.raises(MnarSensitivityRefusal):
        mnar_ate_sensitivity(
            treatment, outcome, model="delta_pattern_mixture", lower=1.0, upper=2.0
        )


def test_the_empirical_strata_are_grouped_in_rust() -> None:
    strata = _native.msm_empirical_strata(
        [
            np.array([0.0, 1.0, 0.0, 1.0]),
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([0.0, 0.0, 1.0, 1.0]),
        ],
        0.0,
        1.0,
    )
    assert [s[0] for s in strata] == [0.5, 0.5]
    with pytest.raises(Exception, match="both treatment arms"):
        _native.msm_empirical_strata([np.array([0.0, 0.0]), np.array([1.0, 2.0])], 0.0, 1.0)
    with pytest.raises(Exception, match="finite"):
        _native.msm_empirical_strata([np.array([0.0, 1.0]), np.array([1.0, math.nan])], 0.0, 1.0)


def _stratum():
    from antecedent.msm_sensitivity import MsmStratum, OutcomeLaw

    return MsmStratum(1.0, 0.5, OutcomeLaw.binary(0.8), OutcomeLaw.binary(0.4))


def test_grid_and_weight_tolerances_are_decided_by_the_engine():
    from antecedent import _native

    assert _native.grid_point_matches([0.0, 0.5, 1.0], 0.5) == [1]
    assert _native.grid_point_matches([0.0, 0.5, 1.0], 0.5 + 1e-14) == [1]
    assert _native.grid_point_matches([0.0, 0.5, 1.0], 0.75) == []
    assert _native.grid_point_matches([0.5, 0.5], 0.5) == [0, 1]
    assert _native.weights_are_equal([0.25, 0.25, 0.25, 0.25])
    assert not _native.weights_are_equal([0.2, 0.3])
    assert _native.scenario_weight_tolerance() == pytest.approx(1e-12)
