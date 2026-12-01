"""``__repr__`` coverage for every view in :mod:`antecedent.results`.

Views are constructed directly (no native calls needed) so these tests
exercise the Python-only formatting layer independently of the compiled
extension.
"""

from __future__ import annotations

import pytest
from antecedent.errors import CausalUnsupportedError
from antecedent.results import (
    AnalysisResult,
    ConflictSummaryView,
    EffectEnvelope,
    EstimateView,
    IdentificationView,
    MediationView,
    PerformanceView,
    PhysicalPlanView,
    PlanView,
    PosteriorView,
    PredictiveCheckReport,
    PriorSensitivityReport,
    RefutationReport,
    ValidationView,
)


def _identification(**overrides: object) -> IdentificationView:
    base = dict(
        status="NonparametricallyIdentified",
        method="backdoor.adjustment",
        adjustment_set=["market_demand_index"],
        assumption_count=1,
        derivation_step_count=2,
    )
    base.update(overrides)
    return IdentificationView(**base)  # type: ignore[arg-type]


def _estimate(**overrides: object) -> EstimateView:
    base = dict(
        ate=0.412,
        se_analytic=0.031,
        se_bootstrap=None,
        estimator_id="ols",
        method="backdoor.adjustment",
    )
    base.update(overrides)
    return EstimateView(**base)  # type: ignore[arg-type]


def _refutation(passed: bool = True, refuter: str = "placebo_treatment") -> RefutationReport:
    return RefutationReport(
        refuter=refuter,
        original_ate=0.412,
        refuted_ate=0.001 if passed else 0.39,
        comparison=0.02,
        informative=True,
        passed=passed,
        failure_condition=None if passed else "|refuted| too close to original",
        replicates=100,
    )


def _validation(
    *, ran: bool = True, reports: list[RefutationReport] | None = None
) -> ValidationView:
    reports = reports if reports is not None else [_refutation(True), _refutation(True)]
    return ValidationView(
        passed=all(r.passed for r in reports) if reports else False,
        ran=ran,
        count=len(reports),
        reports=reports,
    )


def _performance(**overrides: object) -> PerformanceView:
    base: dict[str, object] = {}
    base.update(overrides)
    return PerformanceView(**base)  # type: ignore[arg-type]


def _result(
    *,
    identified: bool = True,
    posterior: PosteriorView | None = None,
    validation: ValidationView | None = None,
) -> AnalysisResult:
    ident = _identification() if identified else _identification(status="NotIdentified")
    return AnalysisResult(
        identification=ident,
        estimate=_estimate(),
        posterior=posterior,
        validation=validation if validation is not None else _validation(),
        performance=_performance(),
        diagnostics=[],
        provenance={"node_count": 3},
    )


# --- IdentificationView -----------------------------------------------------


def test_identification_view_repr_by_status():
    identified = repr(_identification())
    assert "identified" in identified
    assert "not identified" not in identified
    assert "backdoor.adjustment" in identified

    assert "not identified" in repr(_identification(status="NotIdentified", adjustment_set=[]))

    parametric = repr(_identification(status="IdentifiedUnderParametricRestrictions"))
    prior = repr(_identification(status="IdentifiedUnderPriorRestrictions"))
    assert "identified under parametric restrictions" in parametric
    assert "identified under prior restrictions" in prior
    assert "identified under" not in repr(_identification(status="NonparametricallyIdentified"))


def test_identification_view_bool_by_status():
    for status in (
        "NonparametricallyIdentified",
        "IdentifiedUnderParametricRestrictions",
        "IdentifiedUnderPriorRestrictions",
    ):
        assert bool(_identification(status=status)), status

    for status in ("NotIdentified", "PartiallyIdentified", "GraphDependent"):
        assert not bool(_identification(status=status)), status

    with pytest.warns(RuntimeWarning, match="unrecognized identification status"):
        assert not bool(_identification(status="SomeFutureStatus"))


# --- MediationView -----------------------------------------------------


def test_mediation_view_repr_with_and_without_values():
    text = repr(MediationView(total=None, direct=None, mediated=None))
    assert "None" in text
    assert "nan" not in text

    assert "1.500" in repr(MediationView(total=1.5, direct=0.9, mediated=0.6))


# --- EstimateView -----------------------------------------------------


def test_estimate_view_repr_variants():
    absent = repr(_estimate(ate=None))
    assert "ate=None" in absent, "absent function-valued ate"
    assert "nan" not in absent, "absent function-valued ate"

    default = repr(_estimate())
    assert "analytic" in default, "analytic se by default"
    assert "ols" in default, "analytic se by default"
    assert "0.412" in default, "analytic se by default"

    bootstrap = repr(_estimate(se_bootstrap=0.05))
    assert "bootstrap" in bootstrap, "bootstrap se preferred"
    assert "0.050" in bootstrap, "bootstrap se preferred"


def test_repr_marks_a_nan_se_unavailable_and_shows_no_interval():
    counterfactual = repr(_estimate(estimator_id="gcm.fit", se_analytic=float("nan")))
    assert "mean_ite=0.412" in counterfactual, "estimate counterfactual"
    assert "se=unavailable" in counterfactual, "estimate counterfactual"
    assert "ate=" not in counterfactual, "estimate counterfactual"
    assert "nan" not in counterfactual, "estimate counterfactual"

    mediation = repr(_estimate(estimator_id="mediation.linear", se_analytic=float("nan")))
    assert "ate=0.412" in mediation, "estimate every estimator"
    assert "se=unavailable" in mediation, "estimate every estimator"
    assert "nan" not in mediation, "estimate every estimator"
    assert "±" not in mediation, "estimate every estimator"

    result_counterfactual = AnalysisResult(
        identification=_identification(
            status="IdentifiedUnderParametricRestrictions", method="gcm.parametric"
        ),
        estimate=_estimate(estimator_id="gcm.fit", se_analytic=float("nan")),
        posterior=None,
        validation=_validation(ran=False, reports=[]),
        performance=_performance(),
        diagnostics=[],
        provenance={"node_count": 3},
        unit_effects=[0.4, 0.5],
    )
    text = repr(result_counterfactual)
    assert "mean_ite=0.412" in text, "result counterfactual"
    assert "±" not in text, "result counterfactual"
    assert "nan" not in text, "result counterfactual"
    assert result_counterfactual.mean_ite == 0.412, "result counterfactual"

    result_scalar = AnalysisResult(
        identification=_identification(),
        estimate=_estimate(estimator_id="mediation.linear", se_analytic=float("nan")),
        posterior=None,
        validation=_validation(ran=False, reports=[]),
        performance=_performance(),
        diagnostics=[],
        provenance={"node_count": 3},
    )
    text = repr(result_scalar)
    assert "effect=0.412" in text, "result scalar"
    assert "se=unavailable" in text, "result scalar"
    assert "±" not in text, "result scalar"
    assert "nan" not in text, "result scalar"


# --- PosteriorView / EffectEnvelope -----------------------------------------------------


def test_posterior_view_repr_empty():
    view = PosteriorView(
        effect_mean=None,
        effect_sd=None,
        q025=None,
        q975=None,
        n_draws=None,
        p_below_zero=None,
        backend=None,
    )
    assert repr(view) == "<PosteriorView empty>"


def _posterior(unidentified_mass: float) -> PosteriorView:
    return PosteriorView(
        effect_mean=2.29,
        effect_sd=0.03,
        q025=2.2,
        q975=2.4,
        n_draws=200,
        p_below_zero=0.0,
        backend="conjugate",
        unidentified_mass=unidentified_mass,
    )


def test_unidentified_mass_is_shown_only_when_positive():
    assert "unidentified_mass" not in repr(_posterior(0.0)), "posterior zero mass"
    assert "unidentified_mass=50.0%" in repr(_posterior(0.5)), "posterior positive mass"

    envelope = EffectEnvelope(
        effect_mean=2.29,
        effect_sd=0.03,
        q025=2.2,
        q975=2.4,
        unidentified_mass=0.5,
        n_draws=200,
    )
    assert "unidentified_mass=50.0%" in repr(envelope), "envelope always shows mass"

    positive = repr(_result(posterior=_posterior(0.5)))
    assert "unidentified_mass=50.0%" in positive, "result positive mass"
    assert "unidentified_mass" not in repr(_result(posterior=None)), "result no posterior"
    assert "unidentified_mass" not in repr(_result(posterior=_posterior(0.0))), "result zero mass"


# --- small views -----------------------------------------------------


def test_small_view_reprs_name_their_contents():
    conflict = repr(
        ConflictSummaryView(
            source_ids=["s1", "s2"],
            alphas_requested=[0.5, 0.5],
            alphas_applied=[0.3, 0.4],
        )
    )
    assert "s1" in conflict and "s2" in conflict, "conflict summary"
    assert "0.300" in conflict and "0.400" in conflict, "conflict summary"

    predictive = repr(
        PredictiveCheckReport(
            kind="prior_predictive",
            observed=10.0,
            predictive_mean=9.5,
            predictive_sd=1.2,
            p_value=0.42,
            n_sims=500,
        )
    )
    assert "prior_predictive" in predictive, "predictive check"
    assert "500" in predictive, "predictive check"

    scales = repr(
        PriorSensitivityReport(
            scales=[0.5, 1.0, 2.0], effect_means=[1, 2, 3], effect_sds=[0.1] * 3
        )
    )
    assert "scales" in scales, "prior sensitivity scales"
    assert "n=3" in scales, "prior sensitivity scales"

    alphas = repr(
        PriorSensitivityReport(
            scales=[], effect_means=[1, 2], effect_sds=[0.1, 0.1], alphas=[0.5, 0.6]
        )
    )
    assert "alphas" in alphas, "prior sensitivity alphas"

    passed = repr(_refutation(True))
    failed = repr(_refutation(False))
    assert "pass" in passed, "refutation report"
    assert "fail" in failed, "refutation report"
    assert "placebo_treatment" in passed, "refutation report"

    assert repr(ValidationView(passed=False, ran=False, count=0)) == "<ValidationView not run>"
    counts = repr(_validation(reports=[_refutation(True), _refutation(False)]))
    assert "2 refuters" in counts, "validation counts"
    assert "1 failed" in counts, "validation counts"

    assert repr(_performance()) == "<PerformanceView no timing data>"
    timing = repr(_performance(wall_time_ns=1_500_000, peak_memory_bytes=2_000_000))
    assert "wall=1.5ms" in timing, "performance timing"
    assert "peak_mem=2.0MB" in timing, "performance timing"
    flags = repr(_performance(cancelled=True, early_stopped=True, bytes_borrowed=128))
    assert "cancelled" in flags, "performance flags"
    assert "early_stopped" in flags, "performance flags"
    assert "borrowed=128" in flags, "performance flags"

    plan = repr(PlanView(plan_id="p1", identifier="backdoor", estimator="ols"))
    assert "p1" in plan, "plan view"
    assert "backdoor" in plan, "plan view"
    physical = repr(PhysicalPlanView(plan_id="p1", worker_threads=4, expected_python_crossings=2))
    assert "worker_threads=4" in physical, "physical plan view"
    assert "expected_python_crossings=2" in physical, "physical plan view"


def test_analysis_result_mean_ite_and_prepared_only_actions():
    result = AnalysisResult(
        identification=_identification(),
        estimate=_estimate(),
        posterior=None,
        validation=_validation(ran=False, reports=[]),
        performance=_performance(),
        diagnostics=[],
        provenance={"node_count": 3},
    )
    with pytest.raises(AttributeError, match="counterfactual"):
        _ = result.mean_ite
    with pytest.raises(CausalUnsupportedError, match="no retained study"):
        _ = result.study
    assert not hasattr(result, "refresh"), "branching is ant.rebind on a retained study"
    with pytest.raises(CausalUnsupportedError, match="no retained statistical preparation"):
        result.refute({"a": [1.0]})


# --- AnalysisResult -----------------------------------------------------


def test_analysis_result_repr_by_state():
    text = repr(_result())
    assert text.startswith("<AnalysisResult identified"), "identified"
    assert "effect=0.412" in text, "identified"
    assert "±0.031" in text, "identified"
    assert "refute=2/2 pass" in text, "identified"
    assert "unsupported" not in text, "identified"

    assert "<AnalysisResult not identified" in repr(_result(identified=False)), "not identified"

    unsupported = AnalysisResult(
        identification=_identification(),
        estimate=_estimate(),
        posterior=None,
        validation=_validation(),
        performance=_performance(),
        diagnostics=[],
        provenance={"node_count": 3},
        evidence_status="not_supported",
    )
    assert "unsupported" in repr(unsupported), "not supported"

    no_refutations = _result(validation=ValidationView(passed=False, ran=False, count=0))
    assert "refute=" not in repr(no_refutations), "no refutations ran"


def test_fmt_helpers_handle_nan_inf_none_and_foreign_values():
    from antecedent.results._format import fmt_float, fmt_pct, fmt_se

    assert fmt_float(None) == "None"
    assert fmt_float(float("nan")) == "nan"
    assert fmt_float(float("inf")) == "inf"
    assert fmt_float(float("-inf")) == "-inf"
    assert fmt_float(1.23456, ndigits=2) == "1.23"
    assert fmt_float(object()) == "None"
    assert fmt_se(None) is None
    assert fmt_se(float("nan")) is None
    assert fmt_se(float("inf")) is None
    assert fmt_se(float("-inf")) is None
    assert fmt_se(0.031) == "0.031"
    assert fmt_se(object()) is None
    assert fmt_pct(None) == "None"
    assert fmt_pct(object()) == "None"
    assert fmt_pct(float("nan")) == "nan"
    assert fmt_pct(float("inf")) == "inf"
    assert fmt_pct(float("-inf")) == "-inf"
    assert fmt_pct(0.5) == "50.0%"
