"""Design and posterior preparation refuse arguments they would otherwise drop."""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import _native
from antecedent.errors import CausalError
from antecedent.quasi import StaggeredRollout

from known_truth import TEMPORAL, temporal_posterior, white_noise_pulse_series


def test_replicates_without_resampling_refused():
    with pytest.raises(CausalError, match="replicates"):
        StaggeredRollout("y", "unit", "period", "cohort", replicates=99)
    query = StaggeredRollout("y", "unit", "period", "cohort", resampling="cluster_bootstrap")
    assert query.replicates == 999


def _accepted_flag_on_panel_did():
    columns = [np.array([float(i % 2) for i in range(8)]) for _ in range(4)]
    return _native.PreparedAnalysis.prepare_panel_did(
        ["y", "treated", "post", "unit"],
        columns,
        "y",
        [True, False] * 4,
        [False, True] * 4,
        [f"u{i}" for i in range(8)],
        [f"c{i}" for i in range(8)],
        accepted=True,
    )


def _foreign_randomized_design_argument():
    return _native.PreparedAnalysis.prepare_randomized_effect(
        ["y"],
        [np.array([1.0, 2.0])],
        "y",
        [True, False],
        [0.5, 0.5],
        ["a", "b"],
        ["a", "b"],
        ("control", "treated"),
        "bernoulli",
        treated_units=1,
    )


def _dbn_fitting_options_beside_a_posterior():
    series = white_noise_pulse_series(int(TEMPORAL["n"]), int(TEMPORAL["seed"]))
    return _native.PreparedAnalysis.prepare_dbn_posterior_temporal(
        ["pressure", "defect"],
        [series["pressure"], series["defect"]],
        "pressure",
        "defect",
        max_lag=3,
        posterior=temporal_posterior(),
    )


@pytest.mark.parametrize(
    ("prepare", "error", "match"),
    [
        (_accepted_flag_on_panel_did, ValueError, "accepted"),
        (_foreign_randomized_design_argument, CausalError, "treated_units"),
        (_dbn_fitting_options_beside_a_posterior, ValueError, "supplied posterior"),
    ],
    ids=["accepted-flag", "foreign-randomized-argument", "dbn-options-beside-posterior"],
)
def test_native_prepare_refuses_a_foreign_design_argument(prepare, error, match):
    with pytest.raises(error, match=match):
        prepare()
