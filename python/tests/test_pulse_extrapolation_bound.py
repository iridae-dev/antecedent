"""A pulse far outside the observed treatment range is flagged, then refused past a bound."""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent.outcomes import require_success


def _series(n: int = 160) -> dict[str, np.ndarray]:
    t = np.sin(0.7 * np.arange(n))
    y = np.zeros(n)
    y[1:] = 2.0 * t[:-1] + 0.1 * np.sin(0.13 * np.arange(1, n))
    return {"t": t, "y": y}


def _pulse(level: float, execution: ant.Execution | None = None):
    return ant.analyze(
        _series(),
        graph=[("t", 1, "y", 0)],
        query=ant.PulseEffect("t", "y", treatment_lag=1, active_level=level),
        inference=ant.Frequentist(bootstrap=0),
        execution=execution or ant.Execution(seed=5),
    )


def test_the_pulse_extrapolation_bound_flags_refuses_and_is_declarable() -> None:
    inside = require_success(_pulse(0.5))
    assert not any("extrapol" in str(d).lower() for d in inside.diagnostics), "inside the range"
    assert inside.ate == pytest.approx(2.0 * 0.5, abs=0.05)  # y_t = 2 t_{t-1} + small noise

    with pytest.raises(ant.errors.CausalError) as caught:
        _pulse(1000.0)
    assert caught.value.reason_code == "positivity_violated", "beyond the default bound"

    wide = ant.Execution(seed=5, pulse_extrapolation_ranges=1000.0)
    assert require_success(_pulse(1000.0, wide)) is not None, "declared wide bound"
    tight = ant.Execution(seed=5, pulse_extrapolation_ranges=1.0)
    with pytest.raises(ant.errors.CausalError) as caught:
        _pulse(7.0, tight)
    assert caught.value.reason_code == "positivity_violated", "declared tight bound"


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_an_invalid_bound_is_refused(bad: float) -> None:
    with pytest.raises(ant.errors.CausalValueError):
        ant.Execution(pulse_extrapolation_ranges=bad)
    with pytest.raises(ant.errors.CausalTypeError):
        ant.Execution(pulse_extrapolation_ranges="10")  # type: ignore[arg-type]
