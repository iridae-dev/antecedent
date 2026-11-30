"""prepare() validates the refusal handling it is given and never drops it."""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.estimation import _PreparedEngine


def _data(n: int = 60):
    rng = np.random.default_rng(3)
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(float)
    return {"z": z, "t": t, "y": 2.0 * t + z}


@pytest.mark.parametrize(
    ("option", "error", "match"),
    [
        ({"on_refusal": "describ"}, CausalValueError, "on_refusal"),
        ({"evidence_candidates": [object()]}, CausalUnsupportedError, "evidence_candidates"),
    ],
    ids=["on-refusal-typo", "candidates-without-describe"],
)
def test_prepare_refuses_invalid_refusal_handling_options(option, error, match):
    with pytest.raises(error, match=match):
        _PreparedEngine.prepare(
            _data(),
            graph=[("z", "t"), ("z", "y"), ("t", "y")],
            query=ant.AverageEffect("t", "y"),
            **option,
        )
