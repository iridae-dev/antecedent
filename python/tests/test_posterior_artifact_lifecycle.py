"""Posterior bytes load independently as records, without restoring a study."""

import gc
import subprocess
import sys
from dataclasses import FrozenInstanceError
from hashlib import sha256

import antecedent as ac
import numpy as np
import pytest
from antecedent import _native
from antecedent._artifact_protocol import ExportedArtifact
from antecedent._posterior_artifact import consume_posterior
from antecedent.errors import CausalSerializationError, CausalTypeError, CausalValueError
from antecedent.outcomes import require_success


def posterior_bytes(*, summaries_only=False, multiple=False):
    names = ["ate", "coefficient"] if multiple else ["ate"]
    means = [2.0, 5.0] if multiple else [2.0]
    lower = [1.05, 4.05] if multiple else [1.05]
    upper = [2.95, 5.95] if multiple else [2.95]
    kwargs = {
        "n_draws": 3,
        "mean": means,
        "sd": [1.0] * len(names),
        "q025": lower,
        "q975": upper,
        "backend_id": "conjugate",
        "identification": "NonparametricallyIdentified",
        "quantity_names": names,
    }
    if summaries_only:
        native = _native.PosteriorArtifact.from_moments(**kwargs)
    else:
        native = _native.PosteriorArtifact(
            **kwargs, draws=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0] if multiple else [1.0, 2.0, 3.0]
        )
    return _native.encode_posterior_artifact(native)


def encoding_of(container):
    """The posterior encoding a posterior container wraps."""
    from antecedent.compiled_study import open_family_payload

    return open_family_payload(container, None)[2]


def exported_posterior(data):
    """The saved-study container an export of these posterior bytes is."""
    return ExportedArtifact(data, "causal_posterior")


def test_historical_summary_only_bytes_load_as_sealed_record():
    data = posterior_bytes(summaries_only=True)
    result = require_success(ac.load(exported_posterior(data)))
    assert result.acceptance.status == "loaded"
    assert result.acceptance.replayed is False
    assert result.acceptance.identity_bound is False
    assert result.acceptance.replayable is False
    assert result.acceptance.resumable is False
    assert result.study is None
    assert result.quantity_names == ("ate",)
    assert result.n_draws == 3
    assert result.mean == (2.0,)
    assert result.sd == (1.0,)
    assert result.quantity("ate").draws.size == 0
    assert result.inspect().stage == "consumed"
    assert result.inspect().identification.available is False
    assert result.answer.kind == "structured"
    assert result.export().family_data == encoding_of(data)


@pytest.mark.parametrize("mass", [None, 0.0, 0.25])
def test_unevaluable_mass_survives_native_and_consumed_round_trips(mass):
    native = _native.PosteriorArtifact.from_moments(
        n_draws=3,
        mean=[2.0],
        sd=[1.0],
        q025=[1.0],
        q975=[3.0],
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["ate"],
        unevaluable_mass=mass,
    )
    data = _native.encode_posterior_artifact(native)
    decoded = _native.decode_posterior_artifact(data)
    assert decoded.unevaluable_mass == mass
    assert (
        _native.decode_posterior_artifact(
            _native.encode_posterior_artifact(decoded)
        ).unevaluable_mass
        == mass
    )
    consumed = consume_posterior(data)
    assert consumed.unevaluable_mass == mass
    assert consumed.to_dict()["unevaluable_mass"] == mass


@pytest.mark.parametrize("mass", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_unevaluable_mass_is_refused(mass):
    with pytest.raises(CausalValueError, match="unevaluable mass"):
        _native.PosteriorArtifact.from_moments(
            n_draws=3,
            mean=[2.0],
            sd=[1.0],
            q025=[1.0],
            q975=[3.0],
            backend_id="conjugate",
            identification="NonparametricallyIdentified",
            quantity_names=["ate"],
            unevaluable_mass=mass,
        )


def test_posterior_mass_parts_must_fit_the_total():
    with pytest.raises(CausalValueError, match="unevaluable mass"):
        _native.PosteriorArtifact(
            n_draws=3,
            mean=[2.0],
            sd=[1.0],
            q025=[1.0],
            q975=[3.0],
            draws=[1.0, 2.0, 3.0],
            backend_id="conjugate",
            identification="NonparametricallyIdentified",
            quantity_names=["ate"],
            unidentified_mass=0.5,
            subsampled_out_mass=0.3,
            unevaluable_mass=0.3,
        )


def test_explicit_encoding_digest_binds_only_bytes():
    data = posterior_bytes()
    digest = sha256(encoding_of(data)).hexdigest()
    consumed = consume_posterior(data, expected_encoding_sha256=digest)
    assert consumed.acceptance.identity_bound
    assert consumed.acceptance.status == "loaded"
    assert not consumed.acceptance.replayed
    exported = exported_posterior(data)
    loaded = require_success(ac.load(exported, expected=exported.expectation))
    assert loaded.acceptance.identity_bound
    assert bytes(loaded.export()) == bytes(exported)
    assert loaded.export().family_identity == {"expected_encoding_sha256": digest}
    with pytest.raises(CausalValueError, match="differs"):
        consume_posterior(data, expected_encoding_sha256="0" * 64)
    with pytest.raises(CausalValueError, match="hexadecimal"):
        consume_posterior(data, expected_encoding_sha256="not a digest")
    with pytest.raises(
        CausalTypeError, match=r"expected_encoding_sha256 must be a hexadecimal string"
    ):
        consume_posterior(data, expected_encoding_sha256=12)


def test_matching_digest_still_requires_native_semantic_parser(monkeypatch):
    original = _native.decode_posterior_artifact
    calls = []

    def checked_decode(data, retained_identity=None):
        calls.append(data)
        return original(data, retained_identity)

    monkeypatch.setattr(_native, "decode_posterior_artifact", checked_decode)
    malformed = b"invalid posterior layout"
    with pytest.raises(CausalSerializationError, match="retired_format"):
        consume_posterior(malformed, expected_encoding_sha256=sha256(malformed).hexdigest())
    assert calls == [malformed]


def test_quantity_selection_is_explicit_and_retains_native_owner():
    result = consume_posterior(posterior_bytes(multiple=True))
    with pytest.raises(CausalValueError, match="explicitly"):
        result.quantity()
    with pytest.raises(CausalValueError, match="missing"):
        result.quantity("absent")
    first = result.quantity("ate")
    second = result.quantity("coefficient")
    assert first.mean == 2.0
    assert second.mean == 5.0
    assert first.sd == 1.0
    assert first.answer.kind == "structured"
    assert first.answer.kind != "distribution"
    draws = second.draws
    del result, second
    gc.collect()
    np.testing.assert_array_equal(draws, [4.0, 5.0, 6.0])
    assert not draws.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        draws[0] = -10
    with pytest.raises(ValueError, match="WRITEABLE"):
        draws.setflags(write=True)
    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field '_index'"):
        first._index = 1


def test_repr_and_inspection_do_not_serialize_posterior(monkeypatch):
    result = consume_posterior(posterior_bytes())

    def no_serialization(*args, **kwargs):
        raise AssertionError("full posterior serialization was not requested")

    monkeypatch.setattr(type(result), "to_dict", no_serialization)
    representation = repr(result)
    assert "loaded" in representation
    assert "array" not in representation
    assert len(representation) < 400
    assert "mean" not in result.inspect().details
    assert "draws" not in result.inspect().details
    assert "array" not in result._repr_html_()


def test_fresh_process_load_has_no_live_preparation_or_data(tmp_path):
    exported = exported_posterior(posterior_bytes())
    path = tmp_path / "posterior.bin"
    path.write_bytes(bytes(exported))
    script = """
from pathlib import Path
from hashlib import sha256
import sys
import antecedent as ac
from antecedent.outcomes import require_success
data = Path(sys.argv[1]).read_bytes()
loaded = require_success(ac.load(data))
assert loaded.study is None
assert not hasattr(loaded, '_prepared')
assert not hasattr(loaded, '_data')
assert loaded.quantity('ate').mean == 2.0
assert loaded.quantity('ate').draws.tolist() == [1.0, 2.0, 3.0]
assert loaded.acceptance.status == 'loaded'
assert not loaded.acceptance.replayable and not loaded.acceptance.resumable
assert bytes(loaded.export()) == data
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_retained_bayesian_result_exports_and_loads_without_refitting(monkeypatch):
    rng = np.random.default_rng(41)
    z = rng.normal(size=48)
    t = z + rng.normal(size=48)
    y = 2.0 * t + z + rng.normal(size=48)
    study = ac.prepare(
        {"t": t, "z": z, "y": y},
        query=ac.AverageEffect("t", "y"),
        graph=[("z", "t"), ("z", "y"), ("t", "y")],
        inference=ac.Bayesian(n_draws=32, backend="conjugate"),
        refute=False,
    )
    outcome = ac.estimate(study)
    result = require_success(outcome)

    def unexpected_refit(*args, **kwargs):
        raise AssertionError("posterior export or load attempted another fit")

    monkeypatch.setattr(type(study._engine), "estimate", unexpected_refit)
    exported = outcome.export(quantity="posterior")
    assert exported.kind == "causal_posterior"
    loaded = require_success(ac.load(exported, expected=exported.expectation))
    assert loaded.quantity("ate").mean == pytest.approx(result.posterior.effect_mean)
    assert loaded.n_draws == 32
    assert loaded.acceptance.status == "loaded"
    assert loaded.acceptance.identity_bound
    assert not loaded.acceptance.replayable
    assert not loaded.acceptance.resumable
    assert loaded.study is None
    assert bytes(loaded.export()) == bytes(exported)


_MOMENTS_REFUSALS = [
    ({"mean": []}, "summaries must match"),
    ({"sd": []}, "summaries must match"),
    ({"q025": []}, "summaries must match"),
    ({"q975": []}, "summaries must match"),
    ({"quantity_names": []}, "summaries must match"),
    ({"mean": [float("nan")]}, "summaries must be finite"),
    ({"sd": [float("inf")]}, "summaries must be finite"),
    ({"q025": [float("nan")]}, "summaries must be finite"),
    ({"q975": [float("inf")]}, "summaries must be finite"),
    ({"sd": [-0.1]}, "non-negative SD"),
    ({"q025": [3.0], "q975": [1.0]}, "ordered quantiles"),
    ({"n_draws": 0}, "draw count must be positive"),
    ({"n_draws": 2**32}, "n_draws exceeds u32"),
    ({"unidentified_mass": float("nan")}, "unidentified mass"),
    ({"unidentified_mass": 0.8, "subsampled_out_mass": 0.3}, "subsampled-out mass"),
    ({"backend_id": "  "}, "backend id"),
    ({"identification": "invented"}, "identification status"),
]

_DRAW_REFUSALS = [
    ({"draws": [1.0, 2.0]}, "draws length"),
    ({"n_draws": 2}, "draws length"),
    ({"draws": [1.0, float("nan"), 3.0]}, "draws must be finite"),
    ({"draws": [1.0, 2.0, float("inf")]}, "draws must be finite"),
    ({"mean": [3.0]}, "disagree with the embedded draws"),
    ({"sd": [-1.0]}, "non-negative SD"),
    ({"q975": []}, "summaries must match"),
    ({"n_draws": 0}, "draw count must be positive"),
    ({"n_draws": 2**32}, "n_draws exceeds u32"),
]


def _construct_moments(**change):
    kwargs = dict(
        n_draws=3,
        mean=[2.0],
        sd=[1.0],
        q025=[1.0],
        q975=[3.0],
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["ate"],
    )
    kwargs.update(change)
    return _native.PosteriorArtifact.from_moments(**kwargs)


def test_unevaluable_mass_survives_moments_and_public_view_serialization():
    from antecedent.results._views import EffectEnvelope, PosteriorView

    native = _construct_moments(unevaluable_mass=0.25)
    assert native.unevaluable_mass == 0.25
    assert _construct_moments().unevaluable_mass is None
    assert _construct_moments(unevaluable_mass=None).unevaluable_mass is None
    assert _construct_draws().unevaluable_mass is None
    assert (
        _native.decode_posterior_artifact(
            _native.encode_posterior_artifact(_construct_draws())
        ).unevaluable_mass
        is None
    )
    envelope = EffectEnvelope(
        effect_mean=2.0,
        effect_sd=1.0,
        q025=1.0,
        q975=3.0,
        unidentified_mass=0.0,
        unevaluable_mass=0.25,
        n_draws=3,
    )
    view = PosteriorView(
        effect_mean=2.0,
        effect_sd=1.0,
        q025=1.0,
        q975=3.0,
        n_draws=3,
        p_below_zero=None,
        backend="conjugate",
        unevaluable_mass=0.25,
        envelope=envelope,
    )
    restored = PosteriorView.model_validate(view.model_dump())
    assert restored.unevaluable_mass == 0.25
    assert restored.envelope is not None
    assert restored.envelope.unevaluable_mass == 0.25
    assert "unevaluable_mass=" in repr(restored)
    assert "unevaluable_mass=" in repr(restored.envelope)


def _construct_draws(**change):
    kwargs = dict(
        n_draws=3,
        mean=[2.0],
        sd=[1.0],
        q025=[1.05],
        q975=[2.95],
        draws=[1.0, 2.0, 3.0],
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["ate"],
    )
    kwargs.update(change)
    return _native.PosteriorArtifact(**kwargs)


@pytest.mark.parametrize(
    ("construct", "change", "message"),
    [
        pytest.param(_construct_moments, change, message, id=f"moments-{index}")
        for index, (change, message) in enumerate(_MOMENTS_REFUSALS)
    ]
    + [
        pytest.param(_construct_draws, change, message, id=f"draws-{index}")
        for index, (change, message) in enumerate(_DRAW_REFUSALS)
    ],
)
def test_posterior_constructors_refuse_invalid_summaries_metadata_and_draws(
    construct, change, message
):
    with pytest.raises(CausalValueError, match=message):
        construct(**change)


def _decoded(artifact):
    return _native.decode_posterior_artifact(_native.encode_posterior_artifact(artifact))


# Zero SD is a legitimate point mass; a nonzero-SD mean need not lie inside its central quantile
# interval for a skewed distribution; a variance calculation can underflow to zero while
# quantiles remain distinct; names and draws survive an encode/decode round trip.
_ROUND_TRIPS = [
    pytest.param(
        lambda: _construct_moments(
            mean=[2.0, 2.0],
            sd=[0.0, 10.0],
            q025=[2.0, 0.0],
            q975=[2.0, 1.0],
            quantity_names=["ate", "skewed"],
        ),
        {
            "mean": [2.0, 2.0],
            "sd": [0.0, 10.0],
            "q025": [2.0, 0.0],
            "q975": [2.0, 1.0],
            "quantity_names": ["ate", "skewed"],
            "draws": [],
        },
        True,
        id="deterministic-and-skewed-summaries",
    ),
    pytest.param(
        lambda: _construct_moments(n_draws=2, mean=[0.0], sd=[0.0], q025=[-1e-200], q975=[1e-200]),
        {"sd": [0.0], "q025": [-1e-200], "q975": [1e-200]},
        False,
        id="zero-sd-with-tiny-quantiles",
    ),
    pytest.param(
        lambda: _construct_draws(),
        {"draws": [1.0, 2.0, 3.0]},
        True,
        id="valid-draws",
    ),
    pytest.param(
        lambda: _construct_draws(draws=[]),
        {"draws": [], "mean": [2.0]},
        False,
        id="explicit-empty-draws-summary",
    ),
    pytest.param(
        lambda: _construct_moments(
            mean=[2.0, 3.0],
            sd=[1.0, 0.5],
            q025=[1.0, 2.0],
            q975=[3.0, 4.0],
            quantity_names=["coef_7", "my_named_effect"],
        ),
        {"quantity_names": ["coef_7", "my_named_effect"], "mean": [2.0, 3.0]},
        False,
        id="indexed-coefficient-and-named-effect",
    ),
]


@pytest.mark.parametrize(("construct", "expected", "no_hessian"), _ROUND_TRIPS)
def test_valid_posterior_artifacts_round_trip_through_the_encoding(construct, expected, no_hessian):
    decoded = _decoded(construct())
    for field, value in expected.items():
        np.testing.assert_array_equal(getattr(decoded, field), value, err_msg=field)
        assert len(getattr(decoded, field)) == len(value), field
    if no_hessian:
        assert np.isnan(decoded.hessian_condition)


@pytest.mark.parametrize(
    "name", ["coef_", "coef_x", "coef_-1", "coef_01", "coef_+1", "coef_4294967296"]
)
def test_posterior_encoding_refuses_invalid_reserved_coefficient_indices(name):
    artifact = _native.PosteriorArtifact.from_moments(
        n_draws=3,
        mean=[2.0],
        sd=[1.0],
        q025=[1.0],
        q975=[3.0],
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=[name],
    )
    with pytest.raises(CausalValueError, match="invalid indexed coefficient quantity"):
        _native.encode_posterior_artifact(artifact)
