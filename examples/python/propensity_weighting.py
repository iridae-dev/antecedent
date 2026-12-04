#!/usr/bin/env python3
"""What is the average effect when a measured variable drives who gets treated?

The data are 1,200 simulated rows. The baseline variable z raises the probability of treatment
(logistic in z) and also raises the outcome, so a raw group comparison mixes the treatment
effect with differences in z. Inverse-probability weighting adjusts for that selection; the
simulated treatment effect is 2.

This example selects `propensity.weighting` explicitly and prints the overlap diagnostics,
which show whether the weights rely on too few rows. The script asserts the estimate lies
within 0.35 of 2; the overlap numbers are printed, not held to a threshold, and the DAG is
declared rather than tested.

Run: `python examples/python/propensity_weighting.py`."""

from __future__ import annotations

import math
import random

import antecedent as _ant_api
import numpy as np
from antecedent import AverageEffect, analyze
from antecedent.outcomes import require_success


def main() -> None:
    rng = random.Random(7)
    n = 1200
    z = np.empty(n, dtype=np.float64)
    t = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        zi = rng.gauss(0.0, 1.0)
        p = 1.0 / (1.0 + math.exp(-(-0.4 + 0.9 * zi)))
        ti = 1.0 if rng.random() < p else 0.0
        yi = 2.0 * ti + zi + rng.gauss(0.0, 0.4)
        z[i] = zi
        t[i] = ti
        y[i] = yi

    result = require_success(
        analyze(
            {"t": t, "y": y, "z": z},
            graph=[("z", "t"), ("z", "y"), ("t", "y")],
            query=AverageEffect(treatment="t", outcome="y"),
            estimator="propensity.weighting",
            inference=_ant_api.Frequentist(bootstrap=30),
            execution=_ant_api.Execution(seed=11),
        )
    )
    assert result.answer.kind == "point"
    print("Calibration:", result.inspect().calibration.status)
    print(
        f"ATE={result.answer.value:.4f} method={result.estimate.method} "
        f"estimator={result.estimate.estimator_id} "
        f"overlap_ess={result.estimate.overlap_ess} "
        f"overlap_propensity_min={result.estimate.overlap_propensity_min}"
    )
    assert abs(result.answer.value - 2.0) < 0.35, result.answer.value
    assert result.estimate.estimator_id == "propensity.weighting"
    assert result.estimate.overlap_ess is not None


if __name__ == "__main__":
    main()
