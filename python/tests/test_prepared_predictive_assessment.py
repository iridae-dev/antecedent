"""Retaining assessment inputs preserves accounting, scope, scoring and native refusals."""

import pytest
from antecedent import Execution, ResourceLimits
from antecedent import evidence_ledger as el
from antecedent import predictive_assessment as pa
from antecedent.errors import CausalCancelledError, CausalResourceError
from antecedent.state import CancellationToken

from test_predictive_assessment import TARGET, normals, observed, predictor, refused, simulation


def test_repeated_assessment_and_calibration_preserve_all_bits():
    n = 48
    obs = observed(normals(n, 12))
    predictors = [
        predictor("a", [pa.Gaussian(0.1, 0.9)] * n),
        predictor("b", [pa.EmpiricalSample([-1.0, 0.0, 1.0])] * n),
    ]
    options = dict(scores=["crps"], dependence=pa.Dependence.iid(), fair=True)
    reference = pa.assess(obs, predictors, simulation(), **options)
    plan = pa.prepare(obs, predictors, simulation(), **options)
    diagnostics = pa.prepare_calibration_diagnostics(obs, predictors, simulation(), **options)
    predictors.clear()
    options["scores"].clear()
    for _ in range(2):
        result = plan.run()
        assert bytes(result.export()) == bytes(reference.export())
        assert result.export_scope_record() == reference.export_scope_record()
        assert result.report == diagnostics.run() == reference.report
        replay = pa.consume_predictive_assessment_artifact(bytes(result.export()), result.identity)
        assert replay.report == reference.report
    tight = Execution(limits=ResourceLimits(memory_bytes=1))
    with pytest.raises(CausalResourceError):
        plan.run(execution=tight)
    token = CancellationToken()
    token.cancel()
    cancelled = Execution(cancel=token)
    for operation in (plan, diagnostics):
        with pytest.raises((pa.PredictiveAssessmentRefusal, CausalCancelledError)):
            operation.run(execution=cancelled)
    assert bytes(plan.run().export()) == bytes(reference.export())


def test_overlapping_evidence_refuses_at_execution_for_both_plans():
    model = pa.Predictor(
        "m",
        [pa.Gaussian(0, 1)] * 5,
        TARGET,
        fit=pa.FitDeclaration.fitted_on(pa.keys("cohort", [3])),
    )
    args = (observed(normals(5, 5)), [model], pa.ValidationDesign.held_out_split())
    options = dict(scores=["crps"], require_held_out=True)
    expected = refused(lambda: pa.assess(*args, **options))
    for prepare in (pa.prepare, pa.prepare_calibration_diagnostics):
        problem = refused(prepare(*args, **options).run)
        assert (problem.reason_code, problem.detail) == (expected.reason_code, expected.detail)


def test_live_rolling_source_withdrawal_invalidates_both_programs():
    ledger = el.EvidenceLedger()

    def source(name, rows):
        return ledger.add_source(
            el.SourceDeclaration(name, "observation_set", el.rows("cohort", rows))
        )

    origins = [
        {"training": source(f"fit {i}", list(range(i))), "test": source(f"test {i}", [i])}
        for i in [1, 2]
    ]
    lineage = el.Lineage({"kind": "rolling_errors", "origins": origins, "content": "61" * 32})
    rolling = ledger.add_source(
        el.SourceDeclaration("validation", "observation_set", lineage=lineage)
    )
    target = pa.Target("outcome", "cohort", "mmHg", 1)
    args = (
        observed([1.0, 2.0], target=target, start=1),
        [predictor("m", [pa.Gaussian(0, 1)] * 2, target=target)],
        pa.ValidationDesign.rolling_origin([0, 1], 1),
    )
    options = dict(
        scores=("crps",), require_held_out=True, ledger=ledger, rolling_sources=[rolling]
    )
    plan = pa.prepare(*args, **options)
    calibration = pa.prepare_calibration_diagnostics(*args, **options)
    expected = pa.assess(*args, **options)
    assert calibration.run() == expected.report
    assert bytes(plan.run().export()) == bytes(expected.export())
    ledger.revise_source(el.SourceRevision.withdraw(rolling, "invalidated test cohort"))
    refusal = refused(lambda: pa.assess(*args, **options))
    for operation in (plan, calibration):
        problem = refused(operation.run)
        assert (problem.reason_code, problem.detail) == (refusal.reason_code, refusal.detail)


@pytest.mark.parametrize(
    ("kind", "law", "outcome"),
    [
        ("crps", pa.Gaussian(-0.2, 1.25), 0.1),
        ("log_score", pa.Gaussian(0, 1), 0.7),
        ("brier", pa.Bernoulli(0.7), 1),
        ("crps", pa.EmpiricalSample([-1.0, 0.0, 1.0]), 0.2),
        ("energy_score", pa.JointFinite([[0.0, 0.0], [0.0, 1.0]], [0.5, 0.5]), [0.0, 0.0]),
    ],
)
def test_case_scores_bitwise(kind, law, outcome):
    expected = pa.score_case(kind, law, outcome)
    plan = pa.prepare_case_score(kind, law, outcome)
    for _ in range(2):
        assert plan.run().hex() == expected.hex()


def test_finite_truth_and_drift_snapshot_inputs_and_reject_bad_scores():
    law = pa.Bernoulli(0.3)
    truth = {"kind": "category", "probabilities": [0.4, 0.6]}
    expected = pa.exact_expected_score("brier", law, truth)
    plan = pa.prepare_exact_expected_score("brier", law, truth)
    truth["probabilities"].clear()
    left, right = [0.1, 0.2, 0.3], [0.7, 0.8, 0.9]
    reference = pa.distribution_drift(left, right, 4)
    drift = pa.prepare_distribution_drift(left, right, 4)
    left.clear()
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        drift.run(execution=Execution(cancel=token))
    for _ in range(2):
        actual = drift.run()
        assert actual == reference
        assert actual.measurement == reference.measurement
        assert actual.ks_distance.hex() == reference.ks_distance.hex()
        assert actual.population_stability_index.hex() == reference.population_stability_index.hex()
        assert plan.run().hex() == expected.hex()
    for direct, compiled, args in (
        (pa.score_case, pa.prepare_case_score, ("log_score", pa.Bernoulli(0.0), 1)),
        (pa.distribution_drift, pa.prepare_distribution_drift, ([], right, 4)),
    ):
        error = refused(lambda direct=direct, args=args: direct(*args))
        retained = refused(compiled(*args).run)
        assert (retained.reason_code, retained.detail) == (error.reason_code, error.detail)


def test_variance_preserves_pair_order_and_refuses_misaligned_clusters():
    differences = [1e8, 1e8 + 1, 1e8 + 2, 1e8 + 3]
    for dependence, expected in (
        (pa.Dependence.iid(), 5 / 12),
        (pa.Dependence.cluster([1, 1, 2, 2]), 1.0),
        (pa.Dependence.serial([0, 1, 2, 3], 0), 5 / 16),
    ):
        plan = pa.prepare_score_difference_variance(differences, dependence)
        assert plan.run().hex() == plan.run().hex() == expected.hex()
    with pytest.raises(pa.PredictiveAssessmentRefusal):
        pa.prepare_score_difference_variance(differences, pa.Dependence.cluster([1, 2]))
