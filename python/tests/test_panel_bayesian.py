"""PanelFrame Bayesian pulse through the prepared panel route."""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success


def _lag1_unit(n: int = 200, seed: int = 3, coef: float = 0.9):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.empty(n)
    y[0] = rng.normal()
    for t in range(1, n):
        y[t] = coef * x[t - 1] + 0.05 * rng.normal()
    return {"x": x, "y": y}


@pytest.mark.parametrize(
    ("kind", "seeds", "run_seed"), [("bayesian", (3, 4, 5), 42), ("frequentist", (3, 4), 1)]
)
def test_panel_pulse_matches_pooled_least_squares(kind, seeds, run_seed):
    panel = antecedent.data.panel([_lag1_unit(seed=seed) for seed in seeds])
    inference = (
        antecedent.Bayesian(n_draws=128)
        if kind == "bayesian"
        else antecedent.Frequentist(bootstrap=0)
    )
    result = require_success(
        antecedent.analyze(
            panel,
            graph=[("x", 1, "y", 0)],
            query=antecedent.PulseEffect(
                treatment="x",
                outcome="y",
                treatment_lag=1,
                horizon_steps=1,
                active_level=1.0,
            ),
            inference=inference,
            refute=False,
            execution=antecedent.Execution(seed=run_seed),
        )
    )
    # Independent pooled least squares of y_t on x_{t-1} over the units' rows.
    units = [_lag1_unit(seed=seed) for seed in seeds]
    lagged = np.concatenate([u["x"][:-1] for u in units])
    response = np.concatenate([u["y"][1:] for u in units])
    slope = np.linalg.lstsq(np.column_stack([np.ones_like(lagged), lagged]), response, rcond=None)[
        0
    ][1]
    if kind == "bayesian":
        assert result.posterior is not None
        assert np.isfinite(result.posterior.effect_mean)
        assert np.isfinite(result.ate)
        assert abs(result.ate - result.posterior.effect_mean) < 1e-12
        assert "bayesian" in result.estimate.estimator_id.lower()
        assert abs(result.posterior.effect_mean - slope) < 1e-3
    else:
        assert abs(result.ate - slope) < 1e-9
        assert result.posterior is None
