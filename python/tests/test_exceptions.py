"""Typed exception mapping at the Python boundary."""

from __future__ import annotations

import re

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success


def test_unknown_ci_raises_compile_error():
    n = 40
    x = np.linspace(0.0, 1.0, n)
    y = x + 0.01
    # The refusal carries no registered reason code, so pin the class and the offending name.
    with pytest.raises(antecedent.errors.CausalCompileError, match="not_a_real_ci"):
        antecedent.discovery.PCMCI(max_lag=1, ci="not_a_real_ci").run(
            (["x", "y"], [x, y]), execution=antecedent.Execution(seed=1)
        )


def test_unknown_edge_variable_raises_data_error():
    n = 30
    t = np.zeros(n)
    y = np.ones(n)
    with pytest.raises(antecedent.errors.CausalDataError, match="unknown variable name `missing`"):
        require_success(
            antecedent.analyze(
                {"t": t, "y": y},
                graph=[("missing", "y")],
                query=antecedent.AverageEffect(treatment="t", outcome="y"),
                refute=False,
                inference=antecedent.Frequentist(bootstrap=0),
                execution=antecedent.Execution(seed=1),
            )
        )


def test_column_length_mismatch_is_value_error():
    with pytest.raises(ValueError, match="column length"):
        antecedent.data.load_float64_columns(
            ["a", "b"],
            [np.array([1.0, 2.0]), np.array([1.0])],
        )


_EXPORTED_ERROR_CLASSES = sorted(
    name
    for name in antecedent.errors.__all__
    if re.fullmatch(r"Causal\w+Error", name) and name != "CausalError"
)


@pytest.mark.parametrize("name", _EXPORTED_ERROR_CLASSES)
def test_exported_error_classes_subclass_causal_error(name):
    assert issubclass(getattr(antecedent.errors, name), antecedent.CausalError)
