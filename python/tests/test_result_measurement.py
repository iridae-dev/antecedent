"""Every result's ``measurement`` reads the records of the unit it ran under.

The Rust side derives each product's measurement from the unit index, the record and the
generated assay-to-product table (``crates/antecedent-io-core/src/unit_measurement.rs``); these
tests check that the Python surface reaches it and that the accessors it replaces warn.
"""

from __future__ import annotations

import warnings

import antecedent as ant
import numpy as np
import pytest
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.estimators import Aipw
from antecedent.measurement import Measurement, measurement_of

QUERY = ant.AverageEffect("t", "y")
GRAPH = [("z", "t"), ("z", "y"), ("t", "y")]
REASONS = {"not_measured_yet", "publishes_no_product", "owed_after_code_change", "no_evidence_unit"}


def confounded(seed: int = 5, n: int = 300) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    return {"z": z, "t": t, "y": 2.0 * t + z + rng.normal(size=n)}


def _well_formed(measurement: Measurement) -> None:
    assert isinstance(measurement, Measurement)
    assert measurement.reason is None or measurement.reason in REASONS
    assert measurement.is_measured == (measurement.reason is None)
    for product in measurement.products:
        assert product.product and product.record_id
        assert product.currency in {"current", "owed_after_change", "not_measured"}
        assert product.is_current == (product.currency == "current")
    assert repr(measurement).startswith("<Measurement ")


def test_an_analysis_result_reads_its_units_measurement() -> None:
    outcome = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0))
    measurement = outcome.value.measurement
    _well_formed(measurement)
    assert measurement.unit is not None
    assert outcome.measurement == measurement
    assert measurement_of(outcome.value) == measurement


def test_a_unit_without_products_says_why() -> None:
    _well_formed(Measurement.without_unit())
    assert Measurement.without_unit().reason == "no_evidence_unit"
    assert Measurement.without_unit().unit is None


def test_the_replaced_accessors_warn_and_keep_their_values() -> None:
    result = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0)).value
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        slot = result.calibration
    assert slot.status
    with pytest.warns(AntecedentDeprecationWarning, match="citations"):
        records = result.method_provenance
    assert [record.id for record in records.records] == ["identify.backdoor", "estimate.aipw"]
    assert result.citations()


def test_the_inspection_calibration_field_warns_but_serialization_does_not() -> None:
    result = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0)).value
    report = result.inspect()
    with pytest.warns(AntecedentDeprecationWarning, match="result.measurement"):
        slot = report.calibration
    assert slot.status == report.to_dict()["calibration"]["status"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", AntecedentDeprecationWarning)
        report.to_dict()
        repr(report)
        report.model_dump()


def test_a_loaded_result_reads_the_unit_its_producer_ran_under() -> None:
    outcome = ant.analyze(confounded(), graph=GRAPH, query=QUERY, estimator=Aipw(bootstrap=0))
    artifact = outcome.export()
    loaded = ant.load(bytes(artifact))
    assert loaded.measurement == outcome.value.measurement
    _well_formed(loaded.measurement)
