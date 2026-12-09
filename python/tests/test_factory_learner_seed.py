from __future__ import annotations

import pytest
from antecedent._factory_learners import _apply_seed


class _BrokenParams:
    random_state = None

    def get_params(self):
        raise RuntimeError("not fitted")

    def set_params(self, **params):
        raise AssertionError("set_params must not be reached")


def test_a_raising_get_params_is_reported_and_the_seed_goes_to_random_state():
    model = _BrokenParams()
    with pytest.warns(UserWarning, match="get_params raised RuntimeError"):
        _apply_seed(model, 7)
    assert model.random_state == 7
