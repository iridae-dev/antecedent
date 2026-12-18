"""A measurement is a trail of per-operation entries; a single operation is a trail of one.

The Rust side builds the trail (``crates/antecedent-io-core/src/unit_measurement.rs``); these
tests check how the Python surface reads the JSON it emits, and that a single-operation
measurement reads exactly as it did before the trail existed.
"""

from __future__ import annotations

from antecedent.measurement import ComposedError, Measurement, TrailEntry


def _product(record_id: str, currency: str = "current") -> dict[str, object]:
    return {"product": "effect", "record_id": record_id, "currency": currency}


def test_a_single_operation_is_a_trail_of_one_entry() -> None:
    measurement = Measurement._from_mapping(
        {"unit": "capability:a", "reason": None, "products": [_product("r1")]}
    )
    assert len(measurement.entries) == 1
    entry = measurement.entries[0]
    assert entry.operation is None
    assert entry.unit == measurement.unit == "capability:a"
    assert entry.products == measurement.products
    assert entry.design is None
    assert entry.treatment == "no_error_claim"
    assert measurement.composed_error is None
    assert measurement.is_measured
    assert measurement.is_complete
    assert repr(measurement) == "<Measurement capability:a: 1 of 1 current>"


def test_a_measurement_built_directly_keeps_its_single_entry() -> None:
    measurement = Measurement(unit=None, products=(), reason="no_evidence_unit")
    assert measurement.entries == (TrailEntry(None, None, (), "no_evidence_unit"),)
    assert not measurement.is_measured


def test_a_composed_trail_reads_the_terminal_entry_and_states_no_calibration() -> None:
    measurement = Measurement._from_mapping(
        {
            "unit": "capability:b",
            "reason": "not_measured_yet",
            "products": [],
            "entries": [
                {
                    "operation": "source",
                    "unit": "capability:a",
                    "reason": None,
                    "products": [_product("r1")],
                    "design": {"membership": "inside"},
                    "incoming_error": {"kind": "non_expansive"},
                    "running_bound": {"error": 0.02, "exceedance": 0.05, "confidence": 0.95},
                },
                {
                    "operation": "condition",
                    "unit": "capability:b",
                    "reason": "not_measured_yet",
                    "products": [],
                    "design": {"membership": "determined_at_run"},
                    "incoming_error": {"kind": "amplifying", "factor": None, "quantities": ["p"]},
                    "running_bound": None,
                },
            ],
            "composed_error": {
                "reason": "outside_design",
                "operation": "condition",
                "quantity": "sample size",
            },
        }
    )
    source, condition = measurement.entries
    assert measurement.unit == condition.unit
    assert source.running_bound is not None and source.running_bound.error == 0.02
    assert source.design == "inside"
    assert condition.design == "determined_at_run"
    assert condition.treatment == "amplifying"
    assert condition.amplification_factor is None
    assert condition.amplification_quantities == ("p",)
    assert not measurement.is_measured
    assert not measurement.is_complete
    assert measurement.composed_error == ComposedError(
        reason="outside_design", operation="condition", quantity="sample size"
    )
    assert "no calibration of the composition" in repr(measurement)


def test_a_returned_composed_bound_carries_its_confidences() -> None:
    measurement = Measurement._from_mapping(
        {
            "unit": None,
            "reason": None,
            "products": [],
            "composed_error": {"bound": {"error": 0.1, "exceedance": 0.05, "confidence": 0.9}},
        }
    )
    composed = measurement.composed_error
    assert composed is not None and composed.reason is None
    assert composed.bound is not None
    assert (composed.bound.error, composed.bound.exceedance, composed.bound.confidence) == (
        0.1,
        0.05,
        0.9,
    )
