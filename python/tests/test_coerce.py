"""``antecedent._coerce`` — the only module allowed to accept union input types.

Covers every accepted input shape and every rejection for ``coerce_data``,
``coerce_query``, ``coerce_refute``, ``coerce_latency``.
"""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent import _coerce
from antecedent.ids import Latency, Refute
from antecedent.query import (
    AnomalyAttribution,
    AverageEffect,
    ChangeAttribution,
    ConditionalEffect,
    Counterfactual,
    InterventionalDistribution,
    MediationEffect,
    PathSpecificEffect,
    PulseEffect,
    SustainedEffect,
    TemporalMediationEffect,
)

# --------------------------------------------------------------------------
# coerce_data
# --------------------------------------------------------------------------


class _FakeSeries:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=np.float64)

    def to_numpy(self):
        return self._values


class _FakeFrame:
    def __init__(self, mapping):
        self._data = {k: _FakeSeries(v) for k, v in mapping.items()}

    @property
    def columns(self):
        return list(self._data.keys())

    def __getitem__(self, key):
        return self._data[key]

    def to_numpy(self):  # only needs to exist for the duck-type check
        raise NotImplementedError


def _event_frame():
    n = 5
    data = {"x": np.arange(n, dtype=np.float64), "y": np.ones(n)}
    return antecedent.data.event(data, np.arange(n, dtype=np.int64), align_interval_ns=1)


_MAPPING = {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}


@pytest.mark.parametrize(
    ("data", "expected_names", "expected_cols"),
    [
        pytest.param(_MAPPING, ["a", "b"], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], id="mapping"),
        pytest.param(
            (["a", "b"], [[1.0, 2.0], [3.0, 4.0]]),
            ["a", "b"],
            [[1.0, 2.0], [3.0, 4.0]],
            id="names_columns_pair",
        ),
        pytest.param(
            (["a", "b"], [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]),
            ["a", "b"],
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            id="pair_matches_mapping_form",
        ),
        pytest.param(
            _event_frame(),
            ["x", "y"],
            [np.arange(5, dtype=np.float64), np.ones(5)],
            id="event_frame",
        ),
        pytest.param(
            _FakeFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}),
            ["a", "b"],
            [[1.0, 2.0], [3.0, 4.0]],
            id="dataframe_like",
        ),
    ],
)
def test_coerce_data_accepts_each_input_form(data, expected_names, expected_cols):
    names, cols = _coerce.coerce_data(data)
    assert names == expected_names
    assert len(cols) == len(expected_cols)
    for col, expected in zip(cols, expected_cols, strict=True):
        assert col.dtype == np.float64
        np.testing.assert_allclose(col, expected)


def test_coerce_data_panel_frame_pools_every_unit():
    """``Config.run(panel)`` must see every unit, not silently only unit 0.

    Two units with disjoint value ranges: pooling both units' columns means
    every value from both units is present. Reading only ``unit_columns[0]``
    (the pre-fix behaviour) would leave the second unit's distinctive values
    (100..104) entirely absent from the coerced columns.
    """
    panel = antecedent.data.panel(
        [
            {"x": [0.0, 1.0, 2.0, 3.0, 4.0]},
            {"x": [100.0, 101.0, 102.0, 103.0, 104.0]},
        ]
    )
    names, cols = _coerce.coerce_data(panel)
    assert names == ["x"]
    np.testing.assert_allclose(
        np.sort(cols[0]), [0.0, 1.0, 2.0, 3.0, 4.0, 100.0, 101.0, 102.0, 103.0, 104.0]
    )


def test_coerce_data_refuses_environment_pooling():
    frame = antecedent.data.multi_env(
        [
            {"x": [0.0, 1.0, 2.0]},
            {"x": [50.0, 51.0, 52.0]},
        ]
    )
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match="mixture") as info:
        _coerce.coerce_data(frame)
    assert info.value.reason_code == "data_modality_not_supported"
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match="mixture"):
        _coerce.discovery_table([{"x": [0.0, 1.0]}, {"x": [5.0, 6.0]}])


def test_coerce_data_refuses_lagged_panel_pooling():
    """Row-pooling units into one series is refused; the per-unit design is not."""
    panel = antecedent.data.panel(
        [
            {"x": [0.0, 1.0, 2.0, 3.0]},
            {"x": [100.0, 101.0, 102.0, 103.0]},
        ]
    )
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match="unit boundary") as info:
        _coerce.coerce_data(panel, temporal=True)
    assert info.value.reason_code == "data_modality_not_supported"
    # A lagged algorithm with a per-unit design keeps the panel as a panel.
    assert _coerce.discovery_table(panel, temporal=True) is panel
    static = _coerce.discovery_table(panel)
    assert list(static) == ["x"]
    assert len(static["x"]) == 8


def test_coerce_temporal_data_passes_unit_lengths_for_a_panel():
    panel = antecedent.data.panel(
        [
            {"x": [0.0, 1.0, 2.0, 3.0]},
            {"x": [100.0, 101.0, 102.0]},
        ]
    )
    names, cols, unit_lengths = _coerce.coerce_temporal_data(panel)
    assert names == ["x"]
    assert unit_lengths == [4, 3]
    np.testing.assert_array_equal(cols[0], [0.0, 1.0, 2.0, 3.0, 100.0, 101.0, 102.0])
    names, cols, unit_lengths = _coerce.coerce_temporal_data({"x": [0.0, 1.0, 2.0]})
    assert unit_lengths is None
    assert len(cols[0]) == 3


# --------------------------------------------------------------------------
# coerce_query
# --------------------------------------------------------------------------

_QUERY_INSTANCES = [
    AverageEffect("t", "y"),
    PulseEffect("t", "y"),
    SustainedEffect("t", "y"),
    InterventionalDistribution("y"),
    PathSpecificEffect("t", "y"),
    ConditionalEffect("t", "y", "m"),
    MediationEffect("t", "y", mediators=["m"]),
    Counterfactual("t", "y"),
    TemporalMediationEffect("t", "m", "y"),
    AnomalyAttribution(["y"]),
    ChangeAttribution(
        "y", baseline_start=0, baseline_end=40, comparison_start=40, comparison_end=80
    ),
]


@pytest.mark.parametrize(
    "query", _QUERY_INSTANCES, ids=[type(q).__name__ for q in _QUERY_INSTANCES]
)
def test_coerce_query_accepts_each_query_type(query):
    assert _coerce.coerce_query(query) is query


# --------------------------------------------------------------------------
# coerce_refute
# --------------------------------------------------------------------------


def test_coerce_refute_false_and_strings_pass_through_and_enum_maps_to_string():
    assert _coerce.coerce_refute(False) is False
    assert _coerce.coerce_refute(Refute.FULL) == "full"
    assert _coerce.coerce_refute(Refute.PLACEBO) == "placebo"
    assert _coerce.coerce_refute("placebo") == "placebo"
    assert _coerce.coerce_refute("cheap") == "cheap"


# --------------------------------------------------------------------------
# coerce_latency
# --------------------------------------------------------------------------


def test_coerce_latency_accepts_none_enum_members_and_normalised_strings():
    assert _coerce.coerce_latency(None) is None
    assert _coerce.coerce_latency(Latency.STANDARD) == "standard"
    assert _coerce.coerce_latency(Latency.INTERACTIVE) == "interactive"
    assert _coerce.coerce_latency("Interactive") == "interactive"
    assert _coerce.coerce_latency(" report ") == "report"


# --------------------------------------------------------------------------
# rejected inputs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("coerce", "value", "error", "message"),
    [
        pytest.param(
            _coerce.coerce_data, 5, TypeError, "data must be a mapping", id="data_unsupported_type"
        ),
        pytest.param(
            _coerce.coerce_query,
            {"kind": "average"},
            TypeError,
            "unsupported query type",
            id="query_unsupported_type",
        ),
        pytest.param(
            _coerce.coerce_refute,
            True,
            TypeError,
            "refute=True is ambiguous",
            id="refute_true",
        ),
        pytest.param(
            _coerce.coerce_refute,
            5,
            TypeError,
            "unsupported refute type",
            id="refute_unsupported_type",
        ),
        pytest.param(
            _coerce.coerce_latency,
            "blazing_fast",
            ValueError,
            "unknown latency",
            id="latency_unknown_string",
        ),
        pytest.param(
            _coerce.coerce_latency,
            5,
            TypeError,
            "unsupported latency type",
            id="latency_unsupported_type",
        ),
    ],
)
def test_coerce_rejects_unsupported_inputs(coerce, value, error, message):
    with pytest.raises(error, match=message):
        coerce(value)
