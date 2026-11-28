"""Reporting performance evidence does not change an analysis or its serialized data."""

from __future__ import annotations

from dataclasses import dataclass

from antecedent import _native
from antecedent._direct_evidence import DirectEvidence, producer
from antecedent.results import (
    AnalysisResult,
    EstimateView,
    IdentificationView,
    PerformanceView,
    ValidationView,
)


def test_study_performance_evidence_is_live_metadata() -> None:
    result = AnalysisResult(
        identification=IdentificationView(
            status="NonparametricallyIdentified",
            method="none",
            adjustment_set=[],
            assumption_count=0,
            derivation_step_count=0,
        ),
        estimate=EstimateView(
            ate=2.0, se_analytic=0.1, se_bootstrap=None, estimator_id="example", method="none"
        ),
        posterior=None,
        validation=ValidationView(passed=False, ran=False, count=0, reports=[]),
        performance=PerformanceView(),
        diagnostics=[],
        provenance={},
        performance_evidence="assay_specific",
        performance_assays={"decision.regret": "current", "interval.coverage": "owed"},
    )
    assert result.performance_evidence == "assay_specific"
    assert result.performance_assays == {"decision.regret": "current", "interval.coverage": "owed"}
    stored = result.model_dump()
    assert "performance_assays" not in stored
    assert "performance_evidence" not in stored
    assert AnalysisResult.model_validate(stored).performance_evidence == "not_applicable"


def test_point_evidence_stays_separate_from_interval_and_support(monkeypatch) -> None:
    @dataclass(frozen=True)
    class Point:
        support_status: str = "unsupported_point_utility"
        direct_evidence: DirectEvidence | None = None

    @producer(
        native=("example",),
        calibration_reason="no_interval_reported",
    )
    def estimate() -> Point:
        return Point()

    def capture(factory, args, kwargs):
        return factory(*args, **kwargs), (
            "example",
            "raw_native.example",
            False,
            "no_interval_reported",
            "owed",
            ["known_truth"],
        )

    monkeypatch.setattr(_native, "capture_direct_publication", capture, raising=False)
    result = estimate()
    assert result.direct_evidence is not None
    assert result.direct_evidence.unit_id == "raw_native.example"
    assert result.direct_evidence.calibration_state == "no_interval_reported"
    assert result.direct_evidence.performance_evidence == "owed"
    assert result.direct_evidence.missing_evidence == ("known_truth",)
    assert result.support_status == "unsupported_point_utility"

    def capture_attested(factory, args, kwargs):
        return factory(*args, **kwargs), (
            "example",
            "raw_native.example",
            True,
            "no_interval_reported",
            "assay_specific",
            [],
            {"point.bias": "current", "decision.regret": "owed"},
        )

    monkeypatch.setattr(_native, "capture_direct_publication", capture_attested)
    measured = estimate()
    assert measured.direct_evidence is not None
    assert measured.direct_evidence.performance_evidence == "assay_specific"
    assert measured.direct_evidence.performance_assays == {"point.bias": "current", "decision.regret": "owed"}
    assert measured.direct_evidence.calibration_state == "no_interval_reported"
    assert measured.support_status == "supported"

    def capture_sibling(factory, args, kwargs):
        return factory(*args, **kwargs), (
            "sibling",
            "raw_native.sibling",
            True,
            "calibrated",
            "assay_specific",
            [],
            {"point.bias": "current", "decision.regret": "owed"},
        )

    monkeypatch.setattr(_native, "capture_direct_publication", capture_sibling)
    mismatch = estimate()
    assert mismatch.direct_evidence is not None
    assert mismatch.direct_evidence.unit_id is None
    assert mismatch.direct_evidence.performance_evidence == "owed"
    assert mismatch.support_status == "unsupported_point_utility"

    monkeypatch.delattr(_native, "capture_direct_publication")
    monkeypatch.setattr(
        _native,
        "direct_producer_evidence",
        lambda _: ("supported", "calibrated", []),
        raising=False,
    )
    legacy = estimate()
    assert legacy.direct_evidence is not None
    assert legacy.direct_evidence.unit_id is None
    assert legacy.direct_evidence.performance_evidence == "owed"
    assert legacy == mismatch
