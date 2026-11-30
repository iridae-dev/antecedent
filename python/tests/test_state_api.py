"""Sufficient-statistics slots keep their dimension and refuse an unbounded one."""

import antecedent
import pytest
from antecedent.execution import CachePolicy, Execution


def _state():
    return antecedent.state.CausalState(execution=Execution(cache=CachePolicy.bounded(1 << 20)))


@pytest.mark.parametrize("family", ["ols", "cov"])
def test_ensure_keeps_its_dimension_and_refuses_a_different_or_unbounded_one(family):
    state = _state()
    ensure = getattr(state, f"{family}_ensure")
    ensure("k", 2)
    with pytest.raises(ValueError, match="already holds"):
        ensure("k", 3)
    ensure("k", 2)
    if family == "ols":
        assert state.ols_get("k")["ncols"] == 2
    with pytest.raises(ValueError, match="exceeds the bound"):
        ensure("big", 10**9)
