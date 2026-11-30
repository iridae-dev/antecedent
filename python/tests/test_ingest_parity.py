"""Arrow CDI vs NumPy ingest parity for analyze and prepared studies.

Requires pyarrow. Skipped when unavailable.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from antecedent.outcomes import require_success

from _scm import confounded_scm

pytest.importorskip("pyarrow")

import antecedent
import pyarrow as pa


def _as_table(data: dict[str, np.ndarray]) -> pa.Table:
    return pa.table({k: pa.array(v, type=pa.float64()) for k, v in data.items()})


def _ate_case():
    data, edges = confounded_scm(n=500, seed=19)
    query = antecedent.AverageEffect(treatment="t", outcome="y")
    # Parity alone would pass if both routes were wrong: anchor to the true effect 2.0
    # (the unadjusted contrast is biased upward by z).
    return data, edges, query, 0.2


def _conditional_effect_case():
    # Separate modifier W from confounder Z so the design is full rank.
    n, seed = 450, 23
    rng = random.Random(seed)
    z = np.empty(n, dtype=np.float64)
    w = np.empty(n, dtype=np.float64)
    t = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        zi = rng.gauss(0.0, 1.0)
        wi = rng.gauss(0.0, 1.0)
        p = 1.0 / (1.0 + math.exp(-(-0.4 + 0.9 * zi)))
        ti = 1.0 if rng.random() < p else 0.0
        yi = 2.0 * ti + zi + 0.5 * wi * ti + rng.gauss(0.0, 0.4)
        z[i] = zi
        w[i] = wi
        t[i] = ti
        y[i] = yi
    data = {"t": t, "y": y, "z": z, "w": w}
    edges = [("z", "t"), ("z", "y"), ("w", "y"), ("t", "y")]
    query = antecedent.ConditionalEffect(treatment="t", outcome="y", modifier="w")
    # E[effect] = 2 + 0.5 E[w] with E[w] = 0.
    return data, edges, query, 0.25


@pytest.mark.parametrize(
    "case", [_ate_case, _conditional_effect_case], ids=["average-effect", "conditional-effect"]
)
def test_analyze_gives_the_same_effect_for_a_dict_and_a_dense_arrow_table(case):
    data, edges, query, anchor_tolerance = case()
    table = _as_table(data)
    dict_r = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=query,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    arrow_r = require_success(
        antecedent.analyze(
            table,
            graph=edges,
            query=query,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert abs(dict_r.ate - arrow_r.ate) < 1e-12
    assert dict_r.ate == pytest.approx(2.0, abs=anchor_tolerance)


@pytest.mark.parametrize(
    ("prepare_on_arrow", "n", "seed"), [(True, 500, 19), (False, 400, 11)], ids=["arrow", "dict"]
)
def test_a_study_prepared_on_one_container_estimates_the_same_on_the_other(
    prepare_on_arrow, n, seed
):
    """Prepare on one container, rebind to the other (same dense float64): same effect."""
    data, edges = confounded_scm(n=n, seed=seed)
    table = _as_table(data)
    q = antecedent.AverageEffect(treatment="t", outcome="y")
    inference = antecedent.Frequentist(profile="interactive")
    prepared = antecedent.prepare(
        table if prepare_on_arrow else data,
        graph=edges,
        query=q,
        inference=inference,
        execution=antecedent.Execution(seed=1),
    )
    first = require_success(antecedent.estimate(prepared))
    second = require_success(
        antecedent.estimate(antecedent.rebind(prepared, data=data if prepare_on_arrow else table))
    )
    assert abs(first.ate - second.ate) < 1e-12
    if prepare_on_arrow:
        fresh = require_success(
            antecedent.analyze(
                data,
                graph=edges,
                query=q,
                inference=inference,
                execution=antecedent.Execution(seed=1),
            )
        )
        assert abs(second.ate - fresh.ate) < 1e-12
        assert first.ate == pytest.approx(2.0, abs=0.2)


def test_arrow_nulls_are_invalid_rows_not_zero():
    """Nullable Arrow must not silently treat null as 0.0."""
    data, edges = confounded_scm(n=400, seed=3)
    y = data["y"].copy()
    null_idx = np.arange(0, len(y), 10)
    mask = np.zeros(len(y), dtype=bool)
    mask[null_idx] = True
    y_arrow = pa.array(y, type=pa.float64(), mask=mask)
    table = pa.table(
        {
            "t": pa.array(data["t"], type=pa.float64()),
            "y": y_arrow,
            "z": pa.array(data["z"], type=pa.float64()),
        }
    )
    y_zero = y.copy()
    y_zero[null_idx] = 0.0
    zero_filled = {"t": data["t"], "y": y_zero, "z": data["z"]}
    q = antecedent.AverageEffect(treatment="t", outcome="y")
    arrow_r = require_success(
        antecedent.analyze(
            table,
            graph=edges,
            query=q,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    zero_r = require_success(
        antecedent.analyze(
            zero_filled,
            graph=edges,
            query=q,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert math.isfinite(arrow_r.ate)
    assert abs(arrow_r.ate - zero_r.ate) > 1e-3
    # A null cell is a dropped row: the nullable column equals the same table minus those rows.
    keep = np.setdiff1d(np.arange(len(y)), null_idx)
    dropped_r = require_success(
        antecedent.analyze(
            {k: v[keep] for k, v in data.items()},
            graph=edges,
            query=q,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert arrow_r.ate == pytest.approx(dropped_r.ate, rel=1e-9, abs=1e-12)


def _response_curve_scm(n: int = 300, seed: int = 29) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    a = 0.7 * x + rng.normal(size=n)
    y = 2.0 * a + x + rng.normal(scale=0.2, size=n)
    return {"x": x, "a": a, "y": y}


def _response_curve_values(data) -> list[float]:
    result = require_success(
        antecedent.analyze(
            data,
            query=antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
            graph=[("x", "a"), ("x", "y"), ("a", "y")],
            execution=antecedent.Execution(seed=1),
        )
    )
    return [float(v) for row in result.response.values for v in row]


@pytest.mark.parametrize("column", ["x", "a", "y"])
@pytest.mark.parametrize("source", ["numpy_nan", "pandas_nan", "arrow_null", "arrow_nan"])
def test_missing_cell_matches_dropped_row_for_response_curve(source, column):
    """A NaN / null cell is excluded like a dropped row, never read as 0.0."""
    data = _response_curve_scm()
    missing = 37
    dropped = {k: np.delete(v, missing) for k, v in data.items()}
    if source == "arrow_nan":
        # A non-null Arrow NaN value is a missing cell too, not an observation.
        holed = {k: v.copy() for k, v in data.items()}
        holed[column][missing] = np.nan
        holed = pa.table({k: pa.array(v, type=pa.float64()) for k, v in holed.items()})
        assert holed.column(column).null_count == 0
    elif source == "arrow_null":
        mask = np.zeros(len(data[column]), dtype=bool)
        mask[missing] = True
        holed = pa.table(
            {
                k: pa.array(v, type=pa.float64(), mask=mask if k == column else None)
                for k, v in data.items()
            }
        )
    else:
        holed = {k: v.copy() for k, v in data.items()}
        holed[column][missing] = np.nan
        if source == "pandas_nan":
            pd = pytest.importorskip("pandas")
            holed = pd.DataFrame(holed)
    reference = _response_curve_values(dropped)
    # Anchor: E[y | do(a)] = 2a + E[x], so the curve at -0.5, 0, 0.5 is about -1, 0, 1.
    assert reference == pytest.approx([-1.0, 0.0, 1.0], abs=0.15)
    assert _response_curve_values(holed) == pytest.approx(reference, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("column", ["t", "y", "z"])
def test_arrow_nan_value_matches_dropped_row_for_ate(column):
    """An Arrow NaN value (null_count 0) is dropped like a null, for every role."""
    data, edges = confounded_scm(n=400, seed=5)
    missing = 37
    dropped = {k: np.delete(v, missing) for k, v in data.items()}
    holed = {k: v.copy() for k, v in data.items()}
    holed[column][missing] = np.nan
    table = _as_table(holed)
    q = antecedent.AverageEffect(treatment="t", outcome="y")
    arrow_r = require_success(
        antecedent.analyze(
            table,
            graph=edges,
            query=q,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    numpy_r = require_success(
        antecedent.analyze(
            holed,
            graph=edges,
            query=q,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    dropped_r = require_success(
        antecedent.analyze(
            dropped,
            graph=edges,
            query=q,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert math.isfinite(arrow_r.ate)
    assert dropped_r.ate == pytest.approx(2.0, abs=0.2)
    assert arrow_r.ate == pytest.approx(dropped_r.ate, rel=1e-9, abs=1e-12)
    assert arrow_r.ate == pytest.approx(numpy_r.ate, rel=1e-9, abs=1e-12)
