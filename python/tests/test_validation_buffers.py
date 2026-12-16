"""Public validation snapshots and native row-major buffer contracts."""

import numpy as np
import pytest
from antecedent import CausalError
from antecedent import _native as native
from antecedent import validation as v


@pytest.mark.parametrize("layout", ["C", "F", "reverse", "stepped", "swapped"])
def test_draw_rows_preserve_coordinates_and_program_identity(layout):
    rows = np.random.default_rng(42).normal(size=(128, 2))
    if layout == "F":
        rows = np.asfortranarray(rows)
    elif layout == "reverse":
        rows = rows[::-1, ::-1]
    elif layout == "stepped":
        rows = rows[::2]
    elif layout == "swapped":
        rows = rows.astype(">f8")
    rows.flags.writeable = False
    observed = np.array([0.0, -0.0])
    args = (["a", "b"], observed, rows, rows[::-1])
    expected = v.supplied_posterior_predictive_target(
        args[0], observed.tolist(), rows.tolist(), rows[::-1].tolist()
    )
    actual = v.supplied_posterior_predictive_target(*args)
    assert actual == expected
    assert actual.program == expected.program
    # Exercise the native entry without the facade's early snapshot.
    assert native.target_posterior_predictive(*args) == native.target_posterior_predictive(
        args[0], observed.tolist(), rows.tolist(), rows[::-1].tolist()
    )


def test_draw_rows_preserve_width_refusal():
    with pytest.raises(CausalError, match="every baseline draw row"):
        v.supplied_prior_sensitivity_target(["a"], np.zeros((8, 2)), {"alt": np.ones((8, 1))})


def test_validation_snapshots_each_column_before_next_conversion():
    data = np.linspace(1.2, 1.8, 256)
    expected = v.supplied_evalue_posterior([data.tolist(), (data + 1).tolist()], ["a", "b"])

    def columns():
        yield data
        data[:] += 1
        yield data

    actual = v.supplied_evalue_posterior(columns(), ["a", "b"])
    assert actual.summary == expected.summary
    assert actual.range == expected.range


def test_policy_argmax_uses_logical_row_order_with_ties():
    scores = np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 3.0], [2.0, -1.0, 2.0]])
    for view in (scores, scores[::-1], scores[:, ::-1], np.asfortranarray(scores)):
        assert native.argmax_available_actions(view) == view.argmax(axis=1).tolist()
