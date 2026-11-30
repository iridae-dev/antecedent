"""Panel / event / multi-env frames prepare through PyO3."""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import PulseEffect
from antecedent.data import event, multi_env, panel
from antecedent.outcomes import require_success


def _series(n: int = 40, seed: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = rng.normal(size=n)
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.5 * t[i - 1]
    return {"t": t, "y": y}


@pytest.mark.parametrize(
    ("build", "round_trips_as_analysis_result"),
    [
        (lambda series: panel([series, series]), True),
        (
            lambda series: event(
                series,
                event_times_ns=np.arange(len(series["t"])) * 1_000_000,
                align_interval_ns=1_000_000,
            ),
            False,
        ),
        (lambda series: multi_env([series, series]), True),
    ],
    ids=["panel", "event", "multi_env"],
)
def test_modality_frame_prepares_estimates_and_exports_through_pyo3(
    build, round_trips_as_analysis_result
):
    series = _series()
    prepared = ant.prepare(
        build(series),
        graph=[("t", 1, "y", 0)],
        query=PulseEffect("t", "y"),
        refute="none",
        inference=ant.Frequentist(bootstrap=0),
    )
    result = require_success(prepared.estimate())
    encoded = bytes(result.export())
    assert encoded
    if round_trips_as_analysis_result:
        loaded = ant.artifacts.loads(encoded)
        assert loaded.payload_kind == "analysis_result"
