"""PosteriorArtifact zero-copy / copy contract for np.asarray."""

from __future__ import annotations

import gc

import numpy as np
import pytest
from antecedent._native import (
    PosteriorArtifact,
    decode_posterior_artifact,
    encode_posterior_artifact,
)
from antecedent.results._views import PosteriorView


def _artifact_with_draws() -> PosteriorArtifact:
    draws = [1.0, 2.0, 3.0, 4.0]
    return PosteriorArtifact(
        n_draws=4,
        mean=[2.5],
        sd=[1.2909944487358056],
        q025=[1.075],
        q975=[3.925],
        draws=draws,
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["ate"],
    )


def test_asarray_default_is_readonly_view():
    art = _artifact_with_draws()
    arr = np.asarray(art)
    assert arr.dtype == np.float64
    assert arr.shape == (4,)
    assert np.allclose(arr, [1.0, 2.0, 3.0, 4.0])
    assert not arr.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        arr[0] = 99.0


def test_asarray_keeps_artifact_alive_after_name_drop():
    art = _artifact_with_draws()
    arr = np.asarray(art)
    del art
    gc.collect()
    # Buffer must remain valid while `arr` holds the PyBuffer object ref.
    assert float(arr.sum()) == 10.0


@pytest.mark.parametrize(
    ("kwargs", "dtype", "writeable"),
    [
        ({"copy": True}, np.float64, True),
        ({"dtype": np.float32}, np.float32, None),
        ({"dtype": np.float32, "copy": True}, np.float32, True),
        ({"dtype": np.float32, "copy": False}, None, None),
    ],
    ids=["copy-true", "dtype-default-copy", "dtype-copy-true", "dtype-copy-false-errors"],
)
def test_asarray_copy_and_dtype_combinations(kwargs, dtype, writeable):
    art = _artifact_with_draws()
    if dtype is None:
        with pytest.raises(ValueError, match="copy"):
            np.asarray(art, **kwargs)
        return
    result = np.asarray(art, **kwargs)
    assert result.dtype == dtype
    assert np.allclose(result, [1.0, 2.0, 3.0, 4.0])
    if writeable:
        assert result.flags.writeable
        view = np.asarray(art, copy=False)
        assert view.dtype == np.float64 and not view.flags.writeable
        # An owned copy is independent of the artifact and of the zero-copy view.
        result[0] = -1.0
        assert np.asarray(art)[0] == 1.0
        assert view[0] == 1.0


def test_posterior_view_forwards_copy():
    art = _artifact_with_draws()
    encoded = encode_posterior_artifact(art)
    view = PosteriorView(
        effect_mean=2.5,
        effect_sd=1.0,
        q025=1.0,
        q975=4.0,
        n_draws=4,
        p_below_zero=0.0,
        backend="conjugate",
        artifact=encoded,
    )
    owned = np.asarray(view, copy=True)
    assert owned.flags.writeable
    assert np.allclose(owned, [1.0, 2.0, 3.0, 4.0])
    # Round-trip decode still matches (copy did not mutate artifact bytes).
    decoded = decode_posterior_artifact(encoded)
    assert np.allclose(np.asarray(decoded, copy=True), owned)
    with pytest.raises(ValueError, match="copy"):
        np.asarray(view, dtype=np.float32, copy=False)
