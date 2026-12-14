"""Predictive assessment through the Python facade.

Closed forms are recomputed here in pure Python (``math.erf``), never by native code:

* Gaussian CRPS ``sigma (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))``, ``z = (y - mu)/sigma``;
  the log score ``ln sigma + ln sqrt(2 pi) + z^2/2``;
* Bernoulli ``p = 0.7``: Brier ``0.09`` (hit) and ``0.49`` (miss), log score ``-ln 0.7`` and
  ``-ln 0.3``, CRPS equal to the Brier score;
* a sample ``{0, 1, 2}`` at ``1.5``: the energy form ``7/18`` and the fair form ``1/6``;
* a finite law ``{0: 1/2, 1: 1/2}`` at ``0.5``: CRPS ``1/4``;
* the variance of a mean difference: iid ``s^2/n``, Bartlett-kernel serial and cluster-robust,
  recomputed from the per-case scores the report returns.

The assessment is point-only: no test asserts an interval, and the ones that ask for one assert the
typed refusal.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys

import antecedent as ant
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import conformal_interval as ci
from antecedent import evidence_ledger as el
from antecedent import predictive_assessment as pa
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import (
    CausalResourceError,
    CausalTypeError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.outcomes import require_success
from antecedent.predictive_assessment import PredictiveAssessmentRefusal

from _refusal import assert_registered_refusal

TOL = 1e-12
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def test_rolling_ledger_binds_assessment_and_calibration_cases():
    ledger = el.EvidenceLedger()

    def source(name, rows):
        return ledger.add_source(
            el.SourceDeclaration(name, "observation_set", el.rows("cohort", rows))
        )

    early_fit = source("early fit", [0])
    later_fit = source("later fit", [0, 1])
    early_test = source("early test", [1])
    later_test = source("later test", [2])

    def errors(name, first_fit):
        lineage = el.Lineage(
            {
                "kind": "rolling_errors",
                "origins": [
                    {"training": first_fit, "test": early_test},
                    {"training": later_fit, "test": later_test},
                ],
                "content": "61" * 32,
            }
        )
        return ledger.add_source(el.SourceDeclaration(name, "observation_set", lineage=lineage))

    clean = errors("held out", early_fit)
    leaked = errors("early leak", later_fit)
    target = pa.Target("outcome", "cohort", "mmHg", 1)
    observations = observed([1.0, 2.0], target=target, start=1)
    model = predictor("m", [pa.Gaussian(0.0, 1.0)] * 2, target=target)
    test = predictor("m", [pa.Gaussian(0.0, 1.0)], target=target)

    def assess(source):
        return pa.assess(
            observations,
            [model],
            pa.ValidationDesign.rolling_origin([0, 1], 1),
            scores=("crps",),
            require_held_out=True,
            ledger=ledger,
            rolling_sources=[source],
        )

    def calibrate(source):
        return ci.conformal_interval(
            model,
            observations,
            test,
            method=ci.Rolling(2),
            alpha=0.4,
            ledger=ledger,
            rolling_source=source,
        )

    assert assess(clean).report.predictor("m").score("crps").mean > 0
    assert calibrate(clean).calibration_count == 2
    for run, refusal_type in (
        (assess, PredictiveAssessmentRefusal),
        (calibrate, ci.ConformalIntervalRefusal),
    ):
        with pytest.raises(refusal_type) as caught:
            run(leaked)
        assert caught.value.reason_code == "evidence_double_counted"
        assert_registered_refusal(caught.value)


# --------------------------------------------------------------------------- oracles


def phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def big_phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def crps_gaussian(mean: float, sd: float, y: float) -> float:
    z = (y - mean) / sd
    return sd * (z * (2.0 * big_phi(z) - 1.0) + 2.0 * phi(z) - INV_SQRT_PI)


def log_gaussian(mean: float, sd: float, y: float) -> float:
    z = (y - mean) / sd
    return math.log(sd) + 0.5 * math.log(2.0 * math.pi) + 0.5 * z * z


def sample_crps(draws: list[float], y: float, *, fair: bool = False) -> float:
    m = len(draws)
    first = sum(abs(x - y) for x in draws) / m
    pairs = sum(abs(a - b) for a in draws for b in draws)
    return first - pairs / (2.0 * m * (m - 1) if fair else 2.0 * m * m)


def mean_of(values: list[float]) -> float:
    return sum(values) / len(values)


def iid_variance(d: list[float]) -> float:
    m = mean_of(d)
    return sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)


def serial_variance(d: list[float], lag: int) -> float:
    n = len(d)
    m = mean_of(d)
    c = [x - m for x in d]

    def gamma(k: int) -> float:
        return sum(c[i] * c[i - k] for i in range(k, n)) / n

    long_run = gamma(0) + 2.0 * sum((1.0 - k / (lag + 1.0)) * gamma(k) for k in range(1, lag + 1))
    return max(long_run, 0.0) / n


def cluster_variance(d: list[float], labels: list[int]) -> float:
    n = len(d)
    m = mean_of(d)
    sums: dict[int, float] = {}
    for x, label in zip(d, labels, strict=True):
        sums[label] = sums.get(label, 0.0) + (x - m)
    g = len(sums)
    return g / (g - 1.0) * sum(v * v for v in sums.values()) / (n * n)


# --------------------------------------------------------------------------- fixtures


TARGET = pa.Target("outcome", "cohort", "mmHg")


def observed(values: list[float], *, target: pa.Target = TARGET, start: int = 0) -> pa.Observations:
    ids = pa.keys("cohort", range(start, start + len(values)))
    return pa.Observations(target, ids, "real", values)


def predictor(name: str, laws, *, target: pa.Target = TARGET, **kw) -> pa.Predictor:
    return pa.Predictor(name, laws, target, fit=pa.FitDeclaration.not_fitted(), **kw)


def normals(n: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def simulation() -> pa.ValidationDesign:
    return pa.ValidationDesign.simulation_stream("python random.Random seed 20240611")


def refused(call) -> PredictiveAssessmentRefusal:
    with pytest.raises(PredictiveAssessmentRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def expect(error: PredictiveAssessmentRefusal, code: str, detail: str) -> None:
    assert error.reason_code == code, (error.reason_code, str(error))
    assert error.detail == detail, (error.detail, str(error))


# --------------------------------------------------------------------------- closed forms


@pytest.mark.parametrize(
    ("mean", "sd", "y"), [(0.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 2.0, -1.0), (-0.5, 0.3, 0.4)]
)
def test_gaussian_scores_equal_the_closed_forms(mean: float, sd: float, y: float) -> None:
    law = pa.Gaussian(mean, sd)
    assert pa.score_case("crps", law, y) == pytest.approx(crps_gaussian(mean, sd, y), abs=TOL)
    assert pa.score_case("log_score", law, y) == pytest.approx(log_gaussian(mean, sd, y), abs=TOL)


def test_bernoulli_brier_log_and_crps_equal_the_hand_values() -> None:
    law = pa.Bernoulli(0.7)
    assert pa.score_case("brier", law, 1) == pytest.approx(0.09, abs=TOL)
    assert pa.score_case("brier", law, 0) == pytest.approx(0.49, abs=TOL)
    assert pa.score_case("log_score", law, 1) == pytest.approx(-math.log(0.7), abs=TOL)
    assert pa.score_case("log_score", law, 0) == pytest.approx(-math.log(0.3), abs=TOL)
    # The CRPS of a binary law is its Brier score.
    assert pa.score_case("crps", law, 1) == pytest.approx(0.09, abs=TOL)
    assert pa.score_case("crps", law, 0) == pytest.approx(0.49, abs=TOL)


def test_categorical_brier_and_log_equal_the_hand_values() -> None:
    law = pa.Categorical([0.5, 0.3, 0.2])
    assert pa.score_case("brier", law, 1) == pytest.approx(0.25 + 0.49 + 0.04, abs=TOL)
    assert pa.score_case("log_score", law, 2) == pytest.approx(-math.log(0.2), abs=TOL)


def test_finite_and_sample_crps_equal_the_energy_form() -> None:
    finite = pa.FiniteReal([0.0, 1.0], [0.5, 0.5])
    assert pa.score_case("crps", finite, 0.5) == pytest.approx(0.25, abs=TOL)
    draws = [0.0, 1.0, 2.0]
    sample = pa.EmpiricalSample(draws)
    assert pa.score_case("crps", sample, 1.5) == pytest.approx(7.0 / 18.0, abs=TOL)
    assert pa.score_case("crps", sample, 1.5) == pytest.approx(sample_crps(draws, 1.5), abs=TOL)
    assert pa.score_case("crps", sample, 1.5, fair=True) == pytest.approx(1.0 / 6.0, abs=TOL)
    assert pa.score_case("crps", sample, 1.5, fair=True) == pytest.approx(
        sample_crps(draws, 1.5, fair=True), abs=TOL
    )
    rng = random.Random(7)
    wide = [rng.gauss(0.0, 1.0) for _ in range(40)]
    assert pa.score_case("crps", pa.EmpiricalSample(wide), 0.3) == pytest.approx(
        sample_crps(wide, 0.3), abs=1e-10
    )


def test_a_sample_converges_to_the_gaussian_crps() -> None:
    rng = random.Random(11)
    wide = [rng.gauss(0.0, 1.0) for _ in range(2000)]
    value = pa.score_case("crps", pa.EmpiricalSample(wide), 0.7)
    assert value == pytest.approx(crps_gaussian(0.0, 1.0, 0.7), abs=0.05)


def test_energy_score_equals_the_hand_value_and_the_crps_in_one_dimension() -> None:
    joint = pa.JointFinite([[0.0, 0.0], [1.0, 0.0]], [0.5, 0.5])
    assert pa.score_case("energy_score", joint, [0.0, 0.0]) == pytest.approx(0.25, abs=TOL)
    line = pa.JointFinite([[0.0], [1.0]], [0.5, 0.5])
    assert pa.score_case("energy_score", line, [0.5]) == pytest.approx(0.25, abs=TOL)
    sample = pa.JointSample([[0.0, 0.0], [1.0, 0.0]])
    assert pa.score_case("energy_score", sample, [0.0, 0.0]) == pytest.approx(0.25, abs=TOL)


def test_unsupported_scores_and_infinite_log_scores_are_refused() -> None:
    error = refused(lambda: pa.score_case("log_score", pa.EmpiricalSample([0.0, 1.0]), 0.5))
    expect(error, "route_not_supported", reason_details.predictive_assessment.SCORE_NOT_DEFINED)
    error = refused(lambda: pa.score_case("log_score", pa.Bernoulli(0.0), 1))
    expect(error, "invalid_argument", reason_details.predictive_assessment.LOG_SCORE_INFINITE)
    error = refused(lambda: pa.score_case("energy_score", pa.Gaussian(0.0, 1.0), 0.0))
    expect(error, "route_not_supported", reason_details.predictive_assessment.SCORE_NOT_DEFINED)


def test_the_true_finite_law_has_the_smallest_expected_score() -> None:
    support = [-1.0, 0.0, 2.0]
    truth = {"kind": "real", "support": support, "probabilities": [0.2, 0.5, 0.3]}
    honest = pa.FiniteReal(support, [0.2, 0.5, 0.3])
    entropy = -sum(p * math.log(p) for p in (0.2, 0.5, 0.3))
    assert pa.exact_expected_score("log_score", honest, truth) == pytest.approx(entropy, abs=TOL)
    for score in ("log_score", "crps"):
        best = pa.exact_expected_score(score, honest, truth)
        for q in ([0.3, 0.4, 0.3], [0.2, 0.4, 0.4], [1 / 3, 1 / 3, 1 / 3], [0.1, 0.7, 0.2]):
            assert pa.exact_expected_score(score, pa.FiniteReal(support, q), truth) > best + 1e-6
    # E Brier(q) = p (1 - p) + (q - p)^2 under a Bernoulli(p) truth.
    p = 0.3
    category = {"kind": "category", "probabilities": [1 - p, p]}
    for q in (0.0, 0.1, 0.3, 0.5, 0.9):
        value = pa.exact_expected_score("brier", pa.Bernoulli(q), category)
        assert value == pytest.approx(p * (1 - p) + (q - p) ** 2, abs=TOL)


# --------------------------------------------------------------------------- generators


def generator_assessment(n: int = 1000, seed: int = 20240611) -> pa.PredictiveAssessment:
    values = normals(n, seed)
    return pa.assess(
        observed(values),
        [
            predictor("calibrated", [pa.Gaussian(0.0, 1.0)] * n),
            predictor("overconfident", [pa.Gaussian(0.0, 0.5)] * n),
            predictor("biased", [pa.Gaussian(1.0, 1.0)] * n),
        ],
        simulation(),
        scores=("log_score", "crps"),
        dependence=pa.Dependence.iid(),
    )


def test_a_calibrated_generator_has_a_uniform_pit_and_nominal_coverage() -> None:
    n = 1000
    report = generator_assessment(n).report
    d = report.predictor("calibrated").diagnostics
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        calibration = d.calibration
    assert (d.label, calibration) == ("diagnostic", "not_measured")
    assert d.measurement.unit == "capability:design_based.predictive_calibration_diagnostics"
    assert d.pit is not None and d.coverage is not None
    # Recomputed from the returned mid-PIT values: Kolmogorov-Smirnov against U(0, 1).
    u = sorted(d.pit.mid_pit)
    ks = max(max((i + 1) / n - x, x - i / n) for i, x in enumerate(u))
    assert ks == pytest.approx(d.pit.ks_distance, abs=TOL)
    assert ks < 0.07  # a 99.9% critical value of n = 1000 is about 0.062
    assert sum(d.pit.counts) == pytest.approx(n, abs=1e-9)
    assert abs(d.coverage[0].empirical_coverage - 0.5) < 0.06
    assert abs(d.coverage[1].empirical_coverage - 0.9) < 0.04
    # The expected CRPS of the true law is 1 / sqrt(pi).
    assert report.predictor("calibrated").score("crps").mean == pytest.approx(INV_SQRT_PI, abs=0.05)


def test_miscalibrated_generators_are_flagged_with_the_expected_outcomes() -> None:
    report = generator_assessment().report
    calibrated = report.predictor("calibrated").diagnostics
    overconfident = report.predictor("overconfident").diagnostics
    biased = report.predictor("biased").diagnostics
    assert calibrated.pit is not None and overconfident.pit is not None and biased.pit is not None
    # Population KS distances: 0.161 for sd 0.5 against unit-sd outcomes and 0.383 for mean 1.
    assert overconfident.pit.ks_distance > 0.10
    assert biased.pit.ks_distance > 0.25
    assert overconfident.pit.chi_square > 10 * calibrated.pit.chi_square
    assert (
        overconfident.coverage is not None and overconfident.coverage[1].empirical_coverage < 0.72
    )
    assert overconfident.mean_predictive_sd == pytest.approx(0.5, abs=TOL)
    for score in ("log_score", "crps"):
        good = report.predictor("calibrated").score(score).mean
        assert good < report.predictor("overconfident").score(score).mean
        assert good < report.predictor("biased").score(score).mean


def test_score_differences_are_paired_with_the_stated_dependence() -> None:
    report = generator_assessment(600).report
    assert len(report.differences) == 4
    for diff in report.differences:
        assert diff.reference == "calibrated"
        assert diff.pairing == "paired_on_shared_observations"
        assert diff.dependence == "iid"
        with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
            calibration = diff.calibration
        assert (diff.label, calibration, diff.interval) == (
            "diagnostic",
            "not_measured",
            "not_reported",
        )
        assert diff.measurement.unit == "capability:design_based.predictive_score_differences"
        assert diff.mean_difference > 0
        assert diff.standard_error is not None and diff.standard_error > 0
        assert diff.dm_statistic is not None and diff.dm_statistic > 3
        cand = report.predictor(diff.candidate).score(diff.score).per_case
        ref = report.predictor("calibrated").score(diff.score).per_case
        d = [a - b for a, b in zip(cand, ref, strict=True)]
        assert diff.mean_difference == pytest.approx(mean_of(d), abs=TOL)
        assert diff.standard_error == pytest.approx(math.sqrt(iid_variance(d)), abs=1e-10)


def test_without_a_declared_dependence_no_standard_error_is_reported() -> None:
    n = 100
    result = pa.assess(
        observed(normals(n, 3)),
        [
            predictor("a", [pa.Gaussian(0.0, 1.0)] * n),
            predictor("b", [pa.Gaussian(0.5, 1.0)] * n),
        ],
        simulation(),
        scores=("crps",),
    )
    assert result.report.dependence == "undeclared"
    diff = result.report.differences[0]
    assert diff.standard_error is None and diff.dm_statistic is None
    assert diff.dependence == "undeclared"
    ys = normals(n, 3)
    for name, mu in (("a", 0.0), ("b", 0.5)):
        expected = mean_of([crps_gaussian(mu, 1.0, y) for y in ys])
        assert result.report.predictor(name).score("crps").mean == pytest.approx(
            expected, abs=1e-10
        )
    assert diff.mean_difference == pytest.approx(
        mean_of([crps_gaussian(0.5, 1.0, y) - crps_gaussian(0.0, 1.0, y) for y in ys]), abs=1e-10
    )


# --------------------------------------------------------------------------- dependence


def rolling_result(dependence: pa.Dependence, horizon: int = 2) -> pa.PredictiveAssessment:
    n = 40
    target = pa.Target("outcome", "cohort", "mmHg", horizon)
    rng = random.Random(5)
    # An AR(1) series of outcomes so that serial dependence is real.
    y, prev = [], 0.0
    for _ in range(n):
        prev = 0.6 * prev + rng.gauss(0.0, 1.0)
        y.append(prev)
    return pa.assess(
        observed(y, target=target),
        [
            predictor("a", [pa.Gaussian(0.0, 1.3)] * n, target=target),
            predictor("b", [pa.Gaussian(0.4, 1.0)] * n, target=target),
        ],
        pa.ValidationDesign.rolling_origin([i // 4 for i in range(n)], horizon),
        scores=("crps",),
        dependence=dependence,
    )


def test_a_serial_standard_error_is_the_bartlett_long_run_variance() -> None:
    n = 40
    result = rolling_result(pa.Dependence.serial(list(range(n)), 3))
    diff = result.report.differences[0]
    cand = result.report.predictor("b").score("crps").per_case
    ref = result.report.predictor("a").score("crps").per_case
    d = [x - y for x, y in zip(cand, ref, strict=True)]
    assert diff.dependence == "serial"
    assert diff.standard_error == pytest.approx(math.sqrt(serial_variance(d, 3)), abs=1e-10)
    folds = result.report.predictor("a").score("crps").folds
    assert [f.fold for f in folds] == list(range(10))
    assert all(f.cases == 4 for f in folds)
    # Case order is a time order, so the PIT drift between the halves is reported.
    drift = result.report.predictor("a").diagnostics.drift
    assert drift is not None and (drift.reference_cases, drift.comparison_cases) == (20, 20)


def test_a_cluster_standard_error_is_the_cluster_robust_variance() -> None:
    n = 40
    labels = [i // 5 for i in range(n)]
    rng = random.Random(9)
    values = [rng.gauss(0.0, 1.0) + 0.5 * (i // 5) for i in range(n)]
    result = pa.assess(
        observed(values),
        [
            predictor("a", [pa.Gaussian(0.0, 1.0)] * n),
            predictor("b", [pa.Gaussian(1.0, 1.0)] * n),
        ],
        pa.ValidationDesign.blocked(labels),
        scores=("crps",),
        dependence=pa.Dependence.cluster(labels),
    )
    diff = result.report.differences[0]
    cand = result.report.predictor("b").score("crps").per_case
    ref = result.report.predictor("a").score("crps").per_case
    d = [x - y for x, y in zip(cand, ref, strict=True)]
    # Canonical order sorts by observation key; recompute with the labels in that order.
    by_key = dict(zip(pa.keys("cohort", range(n)), labels, strict=True))
    canonical = [by_key[k] for k in result.report.case_keys]
    assert diff.standard_error == pytest.approx(
        math.sqrt(cluster_variance(d, canonical)), abs=1e-10
    )
    assert diff.dependence == "cluster"


def test_iid_is_refused_for_temporal_and_clustered_designs_and_short_lags_too() -> None:
    error = refused(lambda: rolling_result(pa.Dependence.iid()))
    expect(
        error,
        "sampling_dependence_unknown",
        reason_details.predictive_assessment.IID_NOT_SUPPORTED_FOR_DEPENDENT_DESIGN,
    )
    n = 40
    error = refused(lambda: rolling_result(pa.Dependence.serial(list(range(n)), 0), horizon=4))
    expect(
        error,
        "sampling_dependence_unknown",
        reason_details.predictive_assessment.SERIAL_LAG_BELOW_HORIZON,
    )
    error = refused(
        lambda: pa.assess(
            observed([0.1, 0.2, 0.3, 0.4]),
            [predictor("a", [pa.Gaussian(0.0, 1.0)] * 4)],
            pa.ValidationDesign.blocked([0, 0, 1, 1]),
            scores=("crps",),
            dependence=pa.Dependence.iid(),
        )
    )
    expect(
        error,
        "sampling_dependence_unknown",
        reason_details.predictive_assessment.IID_NOT_SUPPORTED_FOR_DEPENDENT_DESIGN,
    )


# --------------------------------------------------------------------------- refusals


def test_a_mismatched_target_or_horizon_is_refused_not_converted() -> None:
    obs = observed([0.1, 0.2, 0.3])
    laws = [pa.Gaussian(0.0, 1.0)] * 3
    other_units = pa.Target("outcome", "cohort", "kPa")
    error = refused(
        lambda: pa.assess(
            obs, [predictor("a", laws, target=other_units)], simulation(), scores=("crps",)
        )
    )
    expect(
        error, "quantity_semantics_mismatch", reason_details.predictive_assessment.TARGET_MISMATCH
    )
    error = refused(
        lambda: pa.assess(
            obs,
            [predictor("a", laws, target=pa.Target("outcome", "cohort", "mmHg", 3))],
            simulation(),
            scores=("crps",),
        )
    )
    expect(
        error, "quantity_semantics_mismatch", reason_details.predictive_assessment.HORIZON_MISMATCH
    )


def test_callback_laws_and_incomplete_provider_identities_are_refused_by_name() -> None:
    obs = observed([0.1, 0.2])
    laws = [pa.Gaussian(0.0, 1.0)] * 2
    callback = predictor("cb", laws, source=pa.LawSource.callback("python closure"))
    error = refused(lambda: pa.assess(obs, [callback], simulation(), scores=("crps",)))
    expect(
        error, "route_not_supported", reason_details.predictive_assessment.LAW_CALLBACK_NOT_BUILT
    )
    incomplete = predictor(
        "svc",
        laws,
        source=pa.LawSource.provider(
            provider_id="svc", object_id="law", version_id="1", snapshot_id="", request_id="r"
        ),
    )
    error = refused(lambda: pa.assess(obs, [incomplete], simulation(), scores=("crps",)))
    expect(
        error, "invalid_argument", reason_details.predictive_assessment.PROVIDER_IDENTITY_INCOMPLETE
    )


def test_the_unsupported_routes_raise_typed_refusals() -> None:
    n = 20
    result = pa.assess(
        observed(normals(n, 1)),
        [predictor("a", [pa.Gaussian(0.0, 1.0)] * n)],
        simulation(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )
    assert result.report.inference_claim == "point_only"
    assert result.report.causal_validity == "not_established"
    assert result.report.interval == "not reported"
    expect(
        refused(result.score_interval),
        "quantity_semantics_mismatch",
        reason_details.predictive_assessment.INTERVAL_NOT_SUPPORTED,
    )
    expect(
        refused(result.causal_validity),
        "route_not_supported",
        reason_details.predictive_assessment.NOT_A_CAUSAL_CLAIM,
    )
    expect(
        refused(result.score_as_probability),
        "route_not_supported",
        reason_details.predictive_assessment.SCORE_NOT_PROBABILITY,
    )
    error = refused(
        lambda: pa.assess(
            observed(normals(n, 1)),
            [predictor("a", [pa.Gaussian(0.0, 1.0)] * n)],
            simulation(),
            scores=("crps",),
            score_interval=(0.95, "stationary bootstrap"),
        )
    )
    expect(
        error,
        "quantity_semantics_mismatch",
        reason_details.predictive_assessment.INTERVAL_NOT_SUPPORTED,
    )


@pytest.mark.requires_measurement
def test_a_scoped_score_interval_is_calibrated_inside_a_measured_design_and_annotated_outside() -> (
    None
):
    # 800 iid cases of a fixed (never fitted) Gaussian forecast on a held-out split, level 0.95:
    # inside the measured iid records (400 to 1600 cases).
    n = 800
    laws = [pa.Gaussian(0.3, 1.2)] * n
    result = pa.assess(
        observed(normals(n, 7)),
        [predictor("a", laws)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps", "log_score"),
        dependence=pa.Dependence.iid(),
    )
    interval = result.score_interval("a", "crps")
    assert interval.lower < interval.mean < interval.upper
    assert interval.cases == n
    assert interval.construction == "student_t_iid"
    assert interval.coverage_record.startswith("cov.predictive_score_interval.")
    assert "finite variance" in interval.assumptions
    # An unscoped request is still the closed route.
    expect(
        refused(result.score_interval),
        "quantity_semantics_mismatch",
        reason_details.predictive_assessment.INTERVAL_NOT_SUPPORTED,
    )
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert interval.calibration == "calibrated"
    assert interval.measurement.unit == "capability:design_based.predictive_score_interval"
    # Below the measured number of cases, and at another level: reported, not calibrated.
    small = pa.assess(
        observed(normals(100, 7)),
        [predictor("a", [pa.Gaussian(0.3, 1.2)] * 100)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert small.score_interval("a", "crps").calibration != "calibrated"
        assert result.score_interval("a", "crps", level=0.9).calibration != "calibrated"
    # No declared dependence: independence is never assumed.
    undeclared = pa.assess(
        observed(normals(n, 7)),
        [predictor("a", laws)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
    )
    expect(
        refused(lambda: undeclared.score_interval("a", "crps")),
        "sampling_dependence_unknown",
        reason_details.predictive_assessment.INTERVAL_DEPENDENCE_UNDECLARED,
    )


def test_malformed_declarations_are_typed_input_errors() -> None:
    obs = observed([0.1, 0.2])
    laws = [pa.Gaussian(0.0, 1.0)] * 2
    with pytest.raises(CausalValueError):
        pa.assess(obs, [predictor("a", laws)], simulation(), scores=("nope",))
    with pytest.raises(CausalTypeError):
        pa.assess("not observations", [], simulation(), scores=("crps",))  # type: ignore[arg-type]
    with pytest.raises(CausalValueError):
        pa.Gaussian(0.0, float("nan")).to_wire()
    error = refused(
        lambda: pa.assess(
            obs, [predictor("a", [pa.Gaussian(0.0, 0.0)] * 2)], simulation(), scores=("crps",)
        )
    )
    expect(error, "invalid_argument", reason_details.predictive_assessment.INVALID_LAW)
    # Repeated observation identities are refused, not scored twice.
    twice = pa.Observations(TARGET, [pa.keys("cohort", [1])[0]] * 2, "real", [0.0, 1.0])
    error = refused(
        lambda: pa.assess(twice, [predictor("a", laws)], simulation(), scores=("crps",))
    )
    expect(error, "invalid_argument", reason_details.predictive_assessment.INVALID_OBSERVATIONS)


# --------------------------------------------------------------------------- overlap


def overlap_result(fit: pa.FitDeclaration, *, strict: bool = False) -> pa.PredictiveAssessment:
    n = 6
    return pa.assess(
        observed(normals(n, 4)),
        [pa.Predictor("model", [pa.Gaussian(0.0, 1.0)] * n, TARGET, fit=fit)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
        require_held_out=strict,
    )


def test_overlap_is_decided_from_row_identities() -> None:
    disjoint = pa.FitDeclaration.fitted_on(pa.keys("cohort", range(100, 110)))
    ok = overlap_result(disjoint, strict=True)
    assert ok.report.predictor("model").overlap.label == "held_out_verified"
    shared = pa.FitDeclaration.fitted_on(pa.keys("cohort", range(4, 10)))
    labelled = overlap_result(shared)
    overlap = labelled.report.predictor("model").overlap
    assert (overlap.label, overlap.shared) == ("in_sample", 2)
    error = refused(lambda: overlap_result(shared, strict=True))
    expect(error, "evidence_double_counted", reason_details.predictive_assessment.IN_SAMPLE)


def test_an_undeclared_fit_is_unverified_and_never_held_out() -> None:
    undeclared = pa.FitDeclaration.undeclared("provider declared no fit data")
    assert overlap_result(undeclared).report.predictor("model").overlap.label == "unverified"
    error = refused(lambda: overlap_result(undeclared, strict=True))
    expect(error, "evidence_overlap_unknown", reason_details.predictive_assessment.OVERLAP_UNKNOWN)


def test_the_fit_set_is_resolved_from_the_evidence_ledger() -> None:
    ledger = el.EvidenceLedger()
    train = ledger.add_source(
        el.SourceDeclaration(
            "train", "observation_set", observations=el.rows("cohort", range(0, 50))
        )
    )
    test = ledger.add_source(
        el.SourceDeclaration(
            "test", "observation_set", observations=el.rows("cohort", range(100, 104))
        )
    )
    model = ledger.add_source(
        el.SourceDeclaration(
            "model", "fitted_model", lineage=el.Lineage.derived_from_used_data([train])
        )
    )
    fit = pa.FitDeclaration.from_ledger(ledger, [model])
    assert len(fit.wire["keys"]) == 50
    assessed = pa.ledger_observations(ledger, test)
    assert len(assessed) == 4
    outcomes = [0.0, 1.0, 0.0, 1.0]
    held = pa.assess(
        pa.Observations(TARGET, assessed, "real", outcomes),
        [pa.Predictor("m", [pa.Gaussian(0.0, 1.0)] * 4, TARGET, fit=fit)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
        require_held_out=True,
    )
    assert held.report.predictor("m").overlap.label == "held_out_verified"
    # A model derived from the test rows too is in sample, by lineage and not by label.
    leaky = ledger.add_source(
        el.SourceDeclaration(
            "leaky", "fitted_model", lineage=el.Lineage.derived_from_used_data([train, test])
        )
    )
    leaky_fit = pa.FitDeclaration.from_ledger(ledger, [leaky])
    error = refused(
        lambda: pa.assess(
            pa.Observations(TARGET, assessed, "real", outcomes),
            [pa.Predictor("m", [pa.Gaussian(0.0, 1.0)] * 4, TARGET, fit=leaky_fit)],
            pa.ValidationDesign.held_out_split(),
            scores=("crps",),
            dependence=pa.Dependence.iid(),
            require_held_out=True,
        )
    )
    expect(error, "evidence_double_counted", reason_details.predictive_assessment.IN_SAMPLE)
    # An undeclared source is unknown, never held out.
    vendor = ledger.add_source(el.SourceDeclaration("vendor", "external_claim"))
    assert pa.FitDeclaration.from_ledger(ledger, [vendor]).wire["kind"] == "undeclared"
    unknown = refused(lambda: pa.ledger_observations(ledger, vendor))
    expect(
        unknown, "evidence_overlap_unknown", reason_details.predictive_assessment.OVERLAP_UNKNOWN
    )


# --------------------------------------------------------------------------- drift and adapters


def test_drift_compares_the_pit_of_two_windows() -> None:
    same = pa.distribution_drift([0.1, 0.4, 0.6, 0.9], [0.1, 0.4, 0.6, 0.9], 4)
    assert same.ks_distance == pytest.approx(0.0, abs=TOL)
    assert same.population_stability_index == pytest.approx(0.0, abs=TOL)
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        calibration = same.calibration
    assert (same.label, calibration, same.route) == (
        "diagnostic",
        "not_measured",
        "distribution_drift",
    )
    assert same.measurement.unit == "capability:design_based.predictive_distribution_drift"
    moved = pa.distribution_drift([0.1, 0.2, 0.3], [0.7, 0.8, 0.9], 4)
    assert moved.ks_distance == pytest.approx(1.0, abs=TOL)
    # Hand value with a half-count pseudocount: sum (pb - pa) ln(pb / pa).
    pa_, pb = [0.5, 0.3, 0.1, 0.1], [0.1, 0.1, 0.3, 0.5]
    expected = sum((b - a) * math.log(b / a) for a, b in zip(pa_, pb, strict=True))
    assert moved.population_stability_index == pytest.approx(expected, abs=1e-9)
    error = refused(lambda: pa.distribution_drift([], [0.5], 4))
    expect(error, "invalid_argument", reason_details.predictive_assessment.DIAGNOSTIC_NOT_DEFINED)


def test_posterior_predictive_replicates_are_scored_as_sample_laws() -> None:
    replicates = [[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]]
    laws = pa.replicate_laws(replicates)
    assert [law.draws for law in laws] == [[0.0, 1.0, 2.0], [5.0, 5.0, 5.0]]
    result = pa.assess(
        observed([1.5, 5.0]),
        [
            pa.Predictor(
                "ppc",
                laws,
                TARGET,
                fit=pa.FitDeclaration.undeclared("fitted on the scored rows"),
            )
        ],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )
    crps = result.report.predictor("ppc").score("crps")
    assert crps.mean == pytest.approx(0.5 * (7.0 / 18.0 + 0.0), abs=TOL)
    assert result.report.predictor("ppc").overlap.label == "unverified"


def test_a_discrete_law_pit_and_reliability_equal_the_hand_values() -> None:
    n = 5
    result = pa.assess(
        pa.Observations(TARGET, pa.keys("cohort", range(n)), "category", [1, 0, 0, 0, 0]),
        [predictor("event", [pa.Bernoulli(0.2)] * n)],
        pa.ValidationDesign.held_out_split(),
        scores=("brier", "log_score"),
        dependence=pa.Dependence.iid(),
        pit_bins=2,
    )
    d = result.report.predictor("event").diagnostics
    assert d.reliability is not None
    assert d.reliability[2].count == 5
    assert d.reliability[2].observed_frequency == pytest.approx(0.2, abs=TOL)
    assert d.pit is not None
    # Each non-event has PIT interval (0, 0.8): mass 0.5/0.8 in the lower of two bins.
    assert d.pit.counts[0] == pytest.approx(4 * 0.5 / 0.8, abs=TOL)
    assert result.report.predictor("event").score("brier").mean == pytest.approx(
        (0.64 + 4 * 0.04) / 5, abs=TOL
    )


# --------------------------------------------------------------------------- bayesian replicates

REPLICATE_DAG = [("z", "t"), ("z", "y"), ("t", "y")]
REPLICATE_ROWS = 60
REPLICATE_SIMS = 120


def replicate_data(n: int = REPLICATE_ROWS, seed: int = 41) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (z + rng.normal(size=n) > 0).astype(float)
    y = 1.5 * t + z + 0.5 * rng.normal(size=n)
    return {"z": z, "t": t, "y": y}


def analyze_replicates(
    data: dict[str, np.ndarray],
    bounds: pa.ReplicateBounds | None,
    *,
    execution: ant.Execution | None = None,
):
    return require_success(
        ant.analyze(
            data,
            graph=REPLICATE_DAG,
            query=ant.AverageEffect("t", "y"),
            inference=ant.Bayesian(n_draws=300, predictive_replicates=bounds),
            execution=execution or ant.Execution(seed=5),
            refute="none",
        )
    )


def declared_replicates() -> tuple[dict[str, np.ndarray], pa.PosteriorReplicates]:
    data = replicate_data()
    result = analyze_replicates(data, pa.ReplicateBounds(REPLICATE_SIMS, 500))
    return data, pa.posterior_replicates(result)


def test_a_declared_bayesian_fit_retains_replicates_the_one_scoring_surface_scores() -> None:
    data, replicates = declared_replicates()
    # The laws are laws of the rows the study fitted, with their observed outcomes.
    assert replicates.rows == tuple(range(REPLICATE_ROWS))
    assert len(replicates.laws) == REPLICATE_ROWS
    assert replicates.n_sims == REPLICATE_SIMS
    assert replicates.target == pa.Target("y", "analysis sample", "outcome units")
    assert replicates.model == "bayesian.gcomp"
    assert np.array_equal(np.asarray(replicates.outcomes), data["y"])
    # Independent oracle for the replicate location: the replicate mean of a row is the least
    # squares fitted value of the outcome model, up to Monte Carlo and posterior spread.
    design = np.column_stack([np.ones(REPLICATE_ROWS), data["t"], data["z"]])
    beta, *_ = np.linalg.lstsq(design, data["y"], rcond=None)
    fitted = design @ beta
    draws = np.asarray([law.draws for law in replicates.laws])
    assert draws.shape == (REPLICATE_ROWS, REPLICATE_SIMS)
    assert np.mean(np.abs(draws.mean(axis=1) - fitted)) < 0.1
    residual_sd = float(np.sqrt(np.sum((data["y"] - fitted) ** 2) / (REPLICATE_ROWS - 3)))
    assert draws.std(axis=1, ddof=1).mean() == pytest.approx(residual_sd, rel=0.25)
    # The scored CRPS equals an independent CRPS of the returned replicates.
    result = pa.assess(
        replicates.observations(),
        [replicates.predictor()],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )
    expected = mean_of(
        [
            sample_crps(list(law.draws), y)
            for law, y in zip(replicates.laws, replicates.outcomes, strict=True)
        ]
    )
    scored = result.report.predictor("posterior_predictive")
    assert scored.score("crps").mean == pytest.approx(expected, abs=1e-9)
    assert 0.0 < expected < 1.0
    # Fitted to the very rows it is scored on: in sample, never held out.
    assert scored.overlap.label == "in_sample"
    assert scored.overlap.shared == REPLICATE_ROWS


def test_replicates_fitted_to_the_scored_rows_are_refused_as_held_out() -> None:
    _, replicates = declared_replicates()

    def strict(fit: pa.FitDeclaration | None) -> pa.PredictiveAssessment:
        return pa.assess(
            replicates.observations(),
            [replicates.predictor(fit=fit)],
            pa.ValidationDesign.held_out_split(),
            scores=("crps",),
            dependence=pa.Dependence.iid(),
            require_held_out=True,
        )

    expect(
        refused(lambda: strict(None)),
        "evidence_double_counted",
        reason_details.predictive_assessment.IN_SAMPLE,
    )
    undeclared = pa.FitDeclaration.undeclared("the fit rows were not recorded")
    expect(
        refused(lambda: strict(undeclared)),
        "evidence_overlap_unknown",
        reason_details.predictive_assessment.OVERLAP_UNKNOWN,
    )
    # A target other than the one the laws are laws of is refused, never converted.
    other = pa.Target("y", "another population", "outcome units")
    error = refused(
        lambda: pa.assess(
            pa.Observations(
                other, replicates.ids("analysis_rows"), "real", list(replicates.outcomes)
            ),
            [replicates.predictor()],
            pa.ValidationDesign.held_out_split(),
            scores=("crps",),
            dependence=pa.Dependence.iid(),
        )
    )
    assert error.reason_code == "quantity_semantics_mismatch"


def test_replicates_are_retained_only_when_declared_and_within_the_row_bound() -> None:
    data = replicate_data()
    plain = analyze_replicates(data, None)
    assert plain.posterior.predictive_replicates is None
    with pytest.raises(CausalUnsupportedError) as missing:
        pa.posterior_replicates(plain)
    assert missing.value.reason_code == "option_not_applicable"
    with pytest.raises(CausalUnsupportedError) as bounded:
        analyze_replicates(data, pa.ReplicateBounds(REPLICATE_SIMS, REPLICATE_ROWS - 1))
    assert bounded.value.reason_code == "invalid_argument"
    assert "max_rows" in str(bounded.value)
    # The bound is inclusive and the declaration is a typed value.
    exact = analyze_replicates(data, pa.ReplicateBounds(REPLICATE_SIMS, REPLICATE_ROWS))
    assert len(pa.posterior_replicates(exact).laws) == REPLICATE_ROWS
    with pytest.raises(CausalValueError):
        pa.ReplicateBounds(n_sims=0)
    with pytest.raises(CausalValueError):
        pa.ReplicateBounds(max_rows=0)
    with pytest.raises(CausalTypeError):
        ant.Bayesian(predictive_replicates=(REPLICATE_SIMS, 500))  # type: ignore[arg-type]


def test_retained_replicates_are_admitted_against_the_execution_memory() -> None:
    data = replicate_data()
    # 120 x 60 doubles retained plus the transient draw-major copy cannot both fit in 70 kB.
    tight = ant.ResourceLimits(memory_bytes=70_000)
    control = analyze_replicates(data, None, execution=ant.Execution(seed=5, limits=tight))
    assert control.answer.value == pytest.approx(1.5, abs=0.6)
    with pytest.raises(CausalResourceError):
        analyze_replicates(
            data,
            pa.ReplicateBounds(REPLICATE_SIMS, 500),
            execution=ant.Execution(seed=5, limits=tight),
        )
    funded = analyze_replicates(
        data,
        pa.ReplicateBounds(REPLICATE_SIMS, 500),
        execution=ant.Execution(seed=5, limits=ant.ResourceLimits(memory_bytes=10_000_000)),
    )
    assert len(pa.posterior_replicates(funded).laws) == REPLICATE_ROWS


# --------------------------------------------------------------------------- artifact


def artifact_assessment(seed: int = 21, shift: float = 0.0) -> pa.PredictiveAssessment:
    n = 30
    rng = random.Random(seed)
    values = [rng.gauss(0.0, 1.0) for _ in range(n)]
    return pa.assess(
        observed(values),
        [
            predictor("a", [pa.Gaussian(0.0, 1.0)] * n),
            predictor("b", [pa.Gaussian(0.3 + shift, 1.2)] * n),
            predictor("sample", [pa.EmpiricalSample([-1.0, 0.0, 0.5, 1.0])] * n),
        ],
        simulation(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )


def test_assess_and_consume_are_bounded_by_the_execution_memory_limit_not_a_case_ceiling() -> None:
    tight = ant.Execution(limits=ant.ResourceLimits(memory_bytes=1))
    n = 30
    with pytest.raises((CausalResourceError, PredictiveAssessmentRefusal)) as caught:
        pa.assess(
            observed(normals(n, 3)),
            [predictor("a", [pa.Gaussian(0.0, 1.0)] * n)],
            simulation(),
            scores=("crps",),
            dependence=pa.Dependence.iid(),
            execution=tight,
        )
    assert caught.value.reason_code == "execution_resource_limit"
    assert caught.value.detail == reason_details.predictive_assessment.RESOURCE_LIMIT_EXCEEDED

    result = artifact_assessment()
    artifact = bytes(result.export("assessment-test"))
    # No case count is capped by default; a caller's own cap below the artifact refuses it.
    assert pa.consume_predictive_assessment_artifact(artifact, result.identity).report == (
        result.report
    )
    with pytest.raises((CausalResourceError, PredictiveAssessmentRefusal)) as caught:
        pa.consume_predictive_assessment_artifact(artifact, result.identity, execution=tight)
    assert caught.value.reason_code == "execution_resource_limit"
    assert caught.value.detail == reason_details.predictive_assessment.RESOURCE_LIMIT_EXCEEDED


def test_a_consumer_rescores_every_case_and_reproduces_the_report() -> None:
    result = artifact_assessment()
    artifact = bytes(result.export("assessment-test"))
    consumed = pa.consume_predictive_assessment_artifact(artifact, result.identity)
    assert consumed.report == result.report
    assert consumed.identity == result.identity
    rng = random.Random(21)
    ys = [rng.gauss(0.0, 1.0) for _ in range(30)]
    for name, mu, sd in (("a", 0.0, 1.0), ("b", 0.3, 1.2)):
        closed = mean_of([crps_gaussian(mu, sd, y) for y in ys])
        assert consumed.report.predictor(name).score("crps").mean == pytest.approx(
            closed, abs=1e-10
        )
    for name in ("a", "b", "sample"):
        assert (
            consumed.report.predictor(name).score("crps").mean
            == result.report.predictor(name).score("crps").mean
        )
    # Same inputs, same bytes: the artifact is deterministic.
    assert bytes(artifact_assessment().export("assessment-test")) == artifact


def test_an_assessment_of_other_laws_fails_the_retained_identity() -> None:
    original = artifact_assessment()
    other = artifact_assessment(shift=0.25)
    assert other.identity != original.identity
    error = refused(
        lambda: pa.consume_predictive_assessment_artifact(bytes(other.export()), original.identity)
    )
    expect(error, "route_not_supported", reason_details.predictive_assessment.WRONG_CONTRACT)
    # An identity edited in transit is refused the same way.
    wire = dict(original.identity.wire)
    wire["configuration"] = "0" * 64
    error = refused(
        lambda: pa.consume_predictive_assessment_artifact(bytes(original.export()), wire)
    )
    expect(error, "route_not_supported", reason_details.predictive_assessment.WRONG_CONTRACT)


def test_a_damaged_artifact_is_refused_and_never_consumed() -> None:
    original = artifact_assessment()
    artifact = bytes(original.export())
    for position in (len(artifact) // 2, len(artifact) // 3, len(artifact) - 5):
        flipped = bytearray(artifact)
        flipped[position] ^= 0xFF
        try:
            consumed = pa.consume_predictive_assessment_artifact(bytes(flipped))
        except PredictiveAssessmentRefusal as error:
            assert_registered_refusal(error)
            assert error.detail.startswith("predictive_assessment.")
        else:  # a byte the container does not cover must not change what is consumed
            assert consumed.identity == original.identity
    error = refused(
        lambda: pa.consume_predictive_assessment_artifact(artifact[: len(artifact) // 2])
    )
    assert error.reason_code == "invalid_argument"
    bounded = refused(lambda: pa.consume_predictive_assessment_artifact(artifact, max_cases=5))
    expect(bounded, "invalid_argument", reason_details.predictive_assessment.INVALID_ARTIFACT)
    with pytest.raises(CausalTypeError):
        pa.consume_predictive_assessment_artifact("not bytes")  # type: ignore[arg-type]


def test_a_refused_assessment_exports_nothing() -> None:
    error = refused(
        lambda: pa.assess(
            observed([0.1, 0.2]),
            [predictor("cb", [pa.Gaussian(0.0, 1.0)] * 2, source=pa.LawSource.callback("closure"))],
            simulation(),
            scores=("crps",),
        )
    )
    assert error.detail == reason_details.predictive_assessment.LAW_CALLBACK_NOT_BUILT


def test_listing_the_cases_in_another_order_gives_the_same_assessment() -> None:
    n = 12
    values = normals(n, 8)
    keys = pa.keys("cohort", range(n))
    laws = [pa.Gaussian(0.05 * i, 1.0 + 0.02 * i) for i in range(n)]

    def run(order: list[int]) -> pa.PredictiveAssessment:
        return pa.assess(
            pa.Observations(TARGET, [keys[i] for i in order], "real", [values[i] for i in order]),
            [predictor("a", [laws[i] for i in order])],
            pa.ValidationDesign.held_out_split(),
            scores=("crps", "log_score"),
            dependence=pa.Dependence.iid(),
        )

    forward = run(list(range(n)))
    backward = run(list(reversed(range(n))))
    assert forward.identity == backward.identity
    assert forward.report == backward.report


def test_a_fresh_process_rescores_the_artifact_against_the_retained_identity(tmp_path) -> None:
    result = artifact_assessment()
    path = tmp_path / "assessment.bin"
    path.write_bytes(bytes(result.export("fresh")))
    script = (
        "import json, sys\n"
        "from antecedent import predictive_assessment as pa\n"
        "bytes_ = open(sys.argv[1], 'rb').read()\n"
        "identity = json.loads(sys.argv[2])\n"
        "c = pa.consume_predictive_assessment_artifact(bytes_, identity)\n"
        "print(json.dumps({'digest': c.identity.digest, "
        "'means': {p.name: p.score('crps').mean for p in c.report.predictors}}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(path), result.identity.to_json()],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=True,
    )
    wire = json.loads(done.stdout)
    assert wire["digest"] == result.identity.digest
    for name, mean in wire["means"].items():
        assert mean == pytest.approx(result.report.predictor(name).score("crps").mean, abs=TOL)
    other = artifact_assessment(shift=0.5).identity
    refusal = subprocess.run(
        [sys.executable, "-c", script, str(path), other.to_json()],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert refusal.returncode != 0
    assert "wrong_contract" in refusal.stderr


# --------------------------------------------------------------------------- assessment scope

SCOPE_TARGET = pa.Target("outcome", "cohort", "units")
SPLIT_OUTCOMES = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]


def scope_predictor(name, laws) -> pa.Predictor:
    return pa.Predictor(name, laws, SCOPE_TARGET, fit=pa.FitDeclaration.not_fitted())


def scope_split(model="m", **changes):
    fields = {
        "calibration": scope_predictor(model, [pa.Gaussian(0.0, 1.0)] * 9),
        "observations": pa.Observations(
            SCOPE_TARGET, pa.keys("calibration", range(9)), "real", SPLIT_OUTCOMES
        ),
        "test": scope_predictor(model, [pa.Gaussian(10.0, 1.0)]),
        "method": ci.Split(),
        "alpha": 0.2,
    }
    fields.update(changes)
    return ci.conformal_interval(
        fields.pop("calibration"), fields.pop("observations"), fields.pop("test"), **fields
    )


def refused_conformal(call) -> ci.ConformalIntervalRefusal:
    with pytest.raises(ci.ConformalIntervalRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def scope_assessment(model="m") -> pa.PredictiveAssessment:
    laws = [pa.Gaussian(0.0, 1.0)] * 4
    observations = pa.Observations(
        SCOPE_TARGET, pa.keys("assessed", range(4)), "real", [0.0, 0.25, 0.5, 0.75]
    )
    return pa.assess(
        observations,
        [scope_predictor(model, laws)],
        pa.ValidationDesign.held_out_split(),
        scores=("crps",),
        dependence=pa.Dependence.iid(),
    )


def test_an_assessment_is_attested_for_its_own_law_and_leaves_the_standing_alone():
    scored = scope_assessment()
    own = scope_split(assessment=scored, assessment_predictor="m")
    attested = own.assessment
    assert attested.predictor == "m" and attested.scores == ("crps",)
    assert attested.assessment_digest and attested.record_digest == scored.scope().digest
    assert own.standing == "not_measured"
    # The same interval without the assessment is the same interval.
    assert own.identity == scope_split().identity
    assert own.intervals == scope_split().intervals


def test_an_assessment_is_rejected_for_another_law_population_or_horizon():
    scored = scope_assessment()
    error = refused_conformal(
        lambda: scope_split(model="other_model", assessment=scored, assessment_predictor="m")
    )
    assert error.reason_code == "quantity_semantics_mismatch"
    assert error.detail == reason_details.predictive_assessment.SCOPE_LAW_MISMATCH
    error = refused_conformal(
        lambda: scope_split(
            target=pa.Target("outcome", "sub-cohort", "units"),
            assessment=scored,
            assessment_predictor="m",
        )
    )
    assert error.detail == reason_details.predictive_assessment.SCOPE_POPULATION_MISMATCH
    error = refused_conformal(
        lambda: scope_split(
            target=pa.Target("outcome", "cohort", "units", horizon_steps=2),
            assessment=scored,
            assessment_predictor="m",
        )
    )
    assert error.detail == reason_details.predictive_assessment.SCOPE_HORIZON_MISMATCH
    with pytest.raises(CausalValueError):
        scope_split(assessment=scored)


def test_the_scope_of_an_assessment_names_its_laws_target_and_scores():
    scored = scope_assessment()
    scope = scored.scope()
    assert scope.bound and len(scope.digest) == 64
    entry = scope.predictor("m")
    assert entry.target == SCOPE_TARGET and entry.scores == ("crps",)
    assert entry.dependence == "iid" and len(entry.law_identity) == 64
    # The law the interval is calibrated on is the law assessed, so the attestation agrees.
    interval = scope_split()
    assert entry.law_identity == interval.law_identity
    again = scored.attest("m", interval.law_identity, SCOPE_TARGET, score="crps")
    assert again == entry
    wrong_score = refused_assessment(
        lambda: scored.attest("m", interval.law_identity, SCOPE_TARGET, score="brier")
    )
    assert wrong_score.detail == reason_details.predictive_assessment.SCOPE_SCORE_MISMATCH
    other_quantity = refused_assessment(
        lambda: scored.attest("m", interval.law_identity, pa.Target("other", "cohort", "units"))
    )
    assert other_quantity.detail == reason_details.predictive_assessment.SCOPE_QUANTITY_MISMATCH


def refused_assessment(call) -> pa.PredictiveAssessmentRefusal:
    with pytest.raises(pa.PredictiveAssessmentRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def test_a_consumed_assessment_keeps_its_scope_and_binds_only_to_the_retained_digest():
    scored = scope_assessment()
    consumed = pa.consume_predictive_assessment_artifact(bytes(scored.export()), scored.identity)
    # The artifact stores its scope under the seal: the consumed assessment names the same
    # scope and attests for exactly that use.
    assert consumed.scope().bound
    assert consumed.scope().digest == scored.scope().digest
    assert scope_split(assessment=consumed, assessment_predictor="m").assessment is not None

    # Only the digest the producer retained binds; another digest does not.
    wrong = refused_assessment(lambda: consumed.bind_scope("not-a-scope-digest"))
    assert wrong.detail == reason_details.predictive_assessment.SCOPE_LAW_MISMATCH
    bound = consumed.bind_scope(scored.scope().digest)
    assert bound.scope().bound
    assert scope_split(assessment=bound, assessment_predictor="m").assessment is not None


def test_a_scope_record_binds_only_the_assessment_it_names():
    scored = scope_assessment()
    before = scored.scope().digest
    record = scored.export_scope_record()
    assert scored.scope().bound and scored.scope().digest == before
    consumed = pa.consume_predictive_assessment_artifact(bytes(scored.export()), scored.identity)
    bound = consumed.bind_scope_record(record)
    assert bound.scope().bound and bound.scope().digest == before
    foreign = scope_assessment(model="other").export_scope_record()
    wrong = refused_assessment(lambda: consumed.bind_scope_record(foreign))
    assert wrong.detail == reason_details.predictive_assessment.WRONG_CONTRACT
    assert consumed.scope().digest == before
