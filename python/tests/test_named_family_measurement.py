"""Each named family answers a measurement of its own unit beside the deprecated calibration."""

from __future__ import annotations

import pytest
from antecedent import design as dr
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.measurement import Measurement
from antecedent.outcomes import require_success

from _multi_source_fixtures import native_claim
from test_design_ranking import _frozen, _rank


def test_a_consumed_ranking_measures_the_ranking_evaluation_unit() -> None:
    ranked = _rank(_frozen())
    consumed = require_success(
        dr.consume(bytes(ranked.export()), expected_identity=ranked.expectation())
    )
    assert consumed.measurement.unit == "capability:planning.design_ranking_evaluation"
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert consumed.calibration == "not_measured"


def test_a_native_claim_measures_the_unit_of_the_response_it_reads() -> None:
    claim = native_claim()
    measurement = claim.measurement
    assert isinstance(measurement, Measurement)
    assert measurement.unit is not None
