"""Run once per development extension with python/tests on PYTHONPATH."""

import hashlib
import statistics
import timeit

import numpy as np
from antecedent import _native as native
from antecedent import selective_discovery as sd
from antecedent.categorical_treatment import categorical_effects
from antecedent.dose_grid import dose_support_table
from antecedent.vector_treatment import joint_effects
from test_survey_weighted_split import contract, survey_weighted_sparse_scm

assert native.build_flavor() == "development"
print(native.__file__)
rng = np.random.default_rng(42)
x, y, z = rng.normal(size=(3, 65536))


def posterior(a):
    return native.PosteriorArtifact(
        len(a),
        [1.0],
        [0.0],
        [1.0],
        [1.0],
        a,
        "conjugate",
        "NonparametricallyIdentified",
        ["ate"],
    )


def rolling():
    state = native.RollingMechanismDiagnostics(2, 32)
    state.append_batch(x[:1024], y[:1024:2])
    return state


def measure(label, call, encode, number=1):
    digest = hashlib.sha256(encode(call())).hexdigest()
    samples = timeit.repeat(call, repeat=9, number=number)
    print(
        label, round(statistics.median(samples) * 1e6 / number, 2), digest, flush=True
    )


ones = np.ones_like(x)
for name, data in [
    ("array", ones),
    ("reverse", ones[::-1]),
    ("step", ones[::2]),
    ("broadcast", np.broadcast_to(ones[0], x.shape)),
    ("list", ones.tolist()),
]:
    measure(
        name,
        lambda a=data: posterior(a),
        lambda p: bytes(native.encode_posterior_artifact(p)),
    )

measure(
    "graph",
    lambda: native.GraphScoreCache([x, y, z]),
    lambda g: np.float64(g.score()).tobytes(),
)


def coefficients(state):
    state.refresh()
    return np.asarray(state.beta).tobytes()


measure("rolling", rolling, coefficients)
measure(
    "dose",
    lambda: dose_support_table(x, [0.0], bandwidth=0.5),
    lambda v: repr(v).encode(),
)
data, weights, keep = survey_weighted_sparse_scm(9290586)
split = sd.discover_on_split(
    contract(), data, discovery_fraction=0.5, split_seed=7, weights=weights, mask=keep
)
for key in ("analysis_weights", "analysis_row_ids", "discovery_row_ids"):
    measure(key, lambda k=key: getattr(split, k), lambda a: a.tobytes(), 200)

levels = ["a", "b"] * 4096
measure(
    "vector",
    lambda: joint_effects(x[:8192], {"a": y[:8192], "b": z[:8192]}),
    lambda v: bytes(v.export()),
)
measure(
    "categorical",
    lambda: categorical_effects(
        x[:8192],
        levels,
        categories=["a", "b"],
        reference="a",
        adjust={"control": y[:8192]},
    ),
    lambda v: bytes(v.export()),
)
