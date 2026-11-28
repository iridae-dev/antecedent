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
        performance_evidence="flagged",
    )
    assert result.performance_evidence == "flagged"
    stored = result.model_dump()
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
        performance=("example", "fixture"),
    )
    def estimate() -> Point:
        return Point()

    monkeypatch.setattr(
        _native,
        "direct_producer_evidence",
        lambda unit: ("not_supported", "no_interval_reported", ["known_truth"]),
        raising=False,
    )
    monkeypatch.setattr(
        _native, "direct_producer_performance_evidence", lambda unit: "current", raising=False
    )
    result = estimate()
    assert result.direct_evidence is not None
    assert result.direct_evidence.calibration_state == "no_interval_reported"
    assert result.direct_evidence.performance_evidence == "current"
    assert result.direct_evidence.missing_evidence == ("known_truth",)
    assert result.support_status == "unsupported_point_utility"

    monkeypatch.delattr(_native, "direct_producer_performance_evidence")
    legacy = estimate()
    assert legacy.direct_evidence is not None
    assert legacy.direct_evidence.performance_evidence == "owed"
    assert legacy == result
