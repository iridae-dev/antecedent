"""Rust return buffers must preserve values, ownership and public types."""

import json

import numpy as np
import pytest
from antecedent import Execution, _native
from antecedent._posterior_artifact import consume_posterior
from antecedent.errors import CausalValueError
from antecedent.outcomes import require_success
from antecedent.state import RetainedBootstrap

from test_nowcast import nc, pair_declaration, plan
from test_recalc_cell import BASE_EDGES, SEED, UTILITY, VARIABLES, CellSession, request
from test_transport_decisions import joint_effect, trial_effect


def test_posterior_scalar_access_matches_bulk_getters():
    artifact = _native.PosteriorArtifact.from_moments(
        32,
        [-0.0, 0.125],
        [1.0, 0.5],
        [-2.0, -0.75],
        [2.0, 1.0],
        "conjugate",
        "NonparametricallyIdentified",
        ["a", "β"],
    )
    record = consume_posterior(bytes(_native.encode_posterior_artifact(artifact)))
    for i, name in enumerate(record.quantity_names):
        selected = record.quantity(name)
        assert selected.name == name
        for key in ("mean", "sd", "q025", "q975"):
            assert getattr(selected, key).hex() == getattr(record, key)[i].hex()
    with pytest.raises(CausalValueError, match="missing or ambiguous"):
        record.quantity("\ud800")
    values = record.to_dict()
    assert type(values["mean"]) is list
    values["mean"].clear()
    assert len(record.mean) == 2


def test_score_snapshots_are_independent_of_live_and_resumed_state():
    live = CellSession()
    require_success(live.execute(request(), execution=Execution(seed=SEED)))
    resumed = require_success(
        live.export_frozen_scores().resume(variables=VARIABLES, edges=BASE_EDGES, utility=UTILITY)
    )
    for session in (live, resumed):
        arrays = session.score_columns()
        original = {key: values.tobytes() for key, values in arrays.items()}
        for array in arrays.values():
            assert type(array) is np.ndarray and array.dtype == np.float64
            array.fill(np.nan)
        assert original == {k: v.tobytes() for k, v in session.score_columns().items()}
    ids = resumed.row_ids
    assert ids.dtype == np.uint64
    snapshot = ids.tobytes()
    ids.fill(0)
    assert resumed.row_ids.tobytes() == snapshot


def test_nowcast_draws_are_independent_and_reconciliation_is_read_only():
    result = nc.nowcast(pair_declaration())
    first = result.draws(64, seed=7)
    assert first.shape == (64, 3) and first.dtype == np.float64
    original = first.tobytes()
    first.fill(np.nan)
    assert result.draws(64, seed=7).tobytes() == original
    composed = nc.nowcast(pair_declaration(plan())).reconciliation.draws
    after = result.reconcile(plan()).draws
    assert not composed.flags.writeable and not after.flags.writeable
    assert composed.tobytes() == after.tobytes()


@pytest.mark.parametrize("fit", [trial_effect, joint_effect])
def test_transport_draws_match_json_and_do_not_alias_the_fit(fit):
    _, result = fit()
    handle = result._native
    wire = json.loads(handle.summary_json())
    expected = np.asarray(wire["effect_draws"], dtype=np.float64).tobytes()
    assert result.effect_draws.tobytes() == expected
    with pytest.raises(ValueError, match="WRITEABLE"):
        result.effect_draws.setflags(write=True)
    metadata, effect, predictive = handle.summary_arrays()
    assert effect.tobytes() == expected and predictive is None
    effect.fill(np.nan)
    assert handle.summary_arrays()[1].tobytes() == expected
    wire.pop("effect_draws")
    wire.pop("predictive_draws")
    assert json.loads(metadata) == wire


def test_retained_tuple_preserves_signed_zero_and_subnormals():
    values = [-0.0, 0.0, 5e-324, -5e-324]
    estimates = RetainedBootstrap(values).estimates
    assert type(estimates) is tuple
    assert all(type(v) is float for v in estimates)
    assert np.asarray(estimates).tobytes() == np.asarray(values).tobytes()
