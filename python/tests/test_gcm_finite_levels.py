"""Non-finite intervention levels and contrast widths are refused at the binding."""

from __future__ import annotations

import antecedent
import numpy as np
import pytest


def _model(n: int = 200, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 2.0 * x + rng.normal(scale=0.1, size=n)
    names, cols, edges = ["x", "y"], [x, y], [("x", "y")]
    return names, cols, edges, antecedent.counterfactual.fit_gcm(names, cols, edges)


def _sample_do(fitted, level):
    fitted.sample_do({"x": level}, 10)


def _ite_from_fitted_model(fitted, level):
    fitted.counterfactual_ite("x", "y", level, 0.0)


def _ite_free_function(fitted, level):
    names, cols, edges, _ = _model()
    antecedent.counterfactual.counterfactual_ite(names, cols, edges, "x", "y", 1.0, level)


def _population_do_width(fitted, delta):
    fitted.population_do_contrast("x", "y", delta)


@pytest.mark.parametrize(
    ("entry", "value", "match"),
    [
        pytest.param(_sample_do, float("nan"), "finite", id="sample_do-nan"),
        pytest.param(_sample_do, float("inf"), "finite", id="sample_do-inf"),
        pytest.param(_ite_from_fitted_model, float("nan"), "finite", id="ite-fitted-nan"),
        pytest.param(_ite_from_fitted_model, float("-inf"), "finite", id="ite-fitted-neg-inf"),
        pytest.param(_ite_free_function, float("nan"), "finite", id="ite-free-nan"),
        pytest.param(_ite_free_function, float("-inf"), "finite", id="ite-free-neg-inf"),
        pytest.param(_population_do_width, float("nan"), "delta", id="contrast-nan-width"),
        pytest.param(_population_do_width, 0.0, "delta", id="contrast-zero-width"),
    ],
)
def test_a_non_finite_level_or_undefined_width_is_refused(entry, value, match):
    *_, fitted = _model()
    with pytest.raises(ValueError, match=match):
        entry(fitted, value)
