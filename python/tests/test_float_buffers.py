"""Numerical identity and ownership at the PyO3 sequence boundary."""

import numpy as np
import pytest
from antecedent import _native


@pytest.mark.parametrize("dtype", ["f8", ">f8", "f4", "i8"])
def test_posterior_draws_snapshot_in_logical_order(dtype):
    source = np.arange(4, 0, -1, dtype=dtype)[::-1]
    source.flags.writeable = False
    artifact = _native.PosteriorArtifact(
        n_draws=4,
        mean=[2.5],
        sd=[1.2909944487358056],
        q025=[1.075],
        q975=[3.925],
        draws=source,
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["ate"],
    )
    source.flags.writeable = True
    source[:] = 0
    assert artifact.draws.tobytes() == np.arange(1.0, 5.0).tobytes()


def test_graph_cache_mixed_columns_preserve_parent_score_bits():
    x, y = np.random.default_rng(7).normal(size=(2, 128))
    reference = _native.GraphScoreCache([x[::-2].tolist(), y[::2].tolist()])
    actual = _native.GraphScoreCache([x[::-2], y[::2].tolist()])
    x.fill(np.nan)
    expected = reference.set_parents(1, [0])
    assert np.asarray(actual.set_parents(1, [0])).tobytes() == np.asarray(expected).tobytes()
