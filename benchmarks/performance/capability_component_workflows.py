"""Public predictive, measurement, adaptive, and decision-reliability stages."""

from __future__ import annotations

import math

from route_stages import Stage, fingerprint
from workflows import require


def close(value, expected, tolerance=1e-8):
    require(
        math.isclose(value, expected, abs_tol=tolerance, rel_tol=0.0),
        f"observed {value}, expected {expected}",
    )


def forecast(stage, _scale):
    from antecedent import Execution
    from antecedent import predictive_assessment as pa

    kind, phase = stage.split(":")
    n = 256
    fit = pa.FitDeclaration.fitted_on(pa.keys("training", range(64)))
    keys = pa.keys("assessment", range(n))
    if kind == "rolling_binary":
        target = pa.Target("outcome", "cohort", "probability", 2)
        obs = pa.Observations(target, keys, "category", [i % 2 for i in range(n)])
        laws = [pa.Bernoulli(0.5), pa.Bernoulli(0.75)]
        design = pa.ValidationDesign.rolling_origin([i // 16 for i in range(n)], 2)
        dependence = pa.Dependence.serial(list(range(n)), 3)
        score, expected = "brier", 0.25
    else:
        target = pa.Target("outcome", "cohort", "units")
        data = [0.25 + i % 4 for i in range(n)]
        draws = [0.0, 1.0, 2.0, 3.0]
        obs = pa.Observations(target, keys, "real", data)
        laws = [pa.EmpiricalSample(draws), pa.EmpiricalSample([v + 1 for v in draws])]
        design = pa.ValidationDesign.held_out_split()
        dependence = pa.Dependence.iid()
        score = "crps"
        expected = sum(abs(v - y) for y in data for v in draws) / (n * len(draws))
        expected -= sum(abs(v - w) for v in draws for w in draws) / (2 * len(draws) ** 2)
    predictors = [
        pa.Predictor(name, [law] * n, target, fit=fit)
        for name, law in zip(("reference", "candidate"), laws, strict=True)
    ]
    execution = Execution(seed=17, threads=1)

    def evaluate():
        return pa.assess(
            obs,
            predictors,
            design,
            scores=(score,),
            dependence=dependence,
            require_held_out=True,
            execution=execution,
        )

    def check(value):
        reference = value.report.predictor("reference")
        point = reference.score(score)
        close(point.mean, expected)
        difference = value.report.differences[0]
        require(difference.standard_error is not None, "score uncertainty was withheld")
        if kind == "rolling_binary":
            d = [
                x - y
                for x, y in zip(
                    value.report.predictor("candidate").score(score).per_case,
                    point.per_case,
                    strict=True,
                )
            ]
            centre = sum(d) / n
            residual = [x - centre for x in d]
            variance = sum(x * x for x in residual) / n
            for lag in (1, 2, 3):
                variance += (
                    2.0
                    * (1.0 - lag / 4)
                    * sum(x * y for x, y in zip(residual[lag:], residual[:-lag], strict=True))
                    / n
                )
            close(difference.standard_error, math.sqrt(variance / n))
            require(
                len(point.folds) == 16 and difference.dependence == "serial",
                "rolling assessment changed",
            )
        return {
            "score": point.mean,
            "difference_standard_error": difference.standard_error,
            "dependence": difference.dependence,
        }

    fixture = {"operation": kind, "cases": n, "predictors": 2, "score": score}
    if phase == "complete":
        return Stage(evaluate, check, fixture)
    value = evaluate()
    artifact = value.export()
    if phase == "export":

        def check_export(candidate):
            require(fingerprint(candidate) == fingerprint(artifact), "predictive artifact changed")
            return {"sha256": fingerprint(candidate), "bytes": len(bytes(candidate))}

        return Stage(value.export, check_export, fixture)
    return Stage(
        lambda: pa.consume_predictive_assessment_artifact(
            artifact, value.identity, execution=execution
        ),
        check,
        dict(fixture, artifact_bytes=len(bytes(artifact))),
    )


def measurement(stage, _scale):
    from antecedent import Execution
    from antecedent import measurement_exposure as mx

    execution = Execution(seed=17, threads=1)
    if stage.startswith("detection"):
        x = [0.0] * 500 + [1.0] * 500
        found = [i < 100 for i in range(500)] + [i < 140 for i in range(500)]
        if stage == "detection_point":
            declared = mx.TableDetection([0.0, 1.0], [0.5, 0.7])
        else:
            declared = mx.MonotoneDetection("nondecreasing", [(0.0, 0.4, 0.6), (1.0, 0.6, 0.8)])

        def check(value):
            if stage == "detection_point":
                close(value.prevalence, 0.4)
                return {"prevalence": value.prevalence}
            close(value.lower, 0.24 / 0.7)
            close(value.upper, 0.24 / 0.5)
            return {"lower": value.lower, "upper": value.upper}

        return Stage(
            lambda: mx.detection_dependent_prevalence(found, x, declared, execution=execution),
            check,
            {"observations": len(x), "operation": stage},
        )
    rates = mx.ExposureError.by_outcome(
        cases=mx.ValidationCounts(80, 20, 90, 10), controls=mx.ValidationCounts(75, 25, 95, 5)
    )

    def check(value):
        close(value.prevalence_cases, 0.6)
        close(value.prevalence_controls, 0.3)
        close(value.odds_ratio, 3.5)
        return {"odds_ratio": value.odds_ratio, "standard_error": value.standard_error}

    if stage == "correct_from_counts":
        return Stage(
            lambda: mx.correct_exposure_misclassification(
                exposed_cases=520,
                cases=1000,
                exposed_controls=260,
                controls=1000,
                error=rates,
                execution=execution,
            ),
            check,
            {"observations": 2000, "input": "counts"},
        )
    recorded = [i < 520 for i in range(1000)] + [i < 260 for i in range(1000)]
    outcomes = [1.0] * 1000 + [0.0] * 1000
    return Stage(
        lambda: mx.correct_exposure_misclassification_rows(
            recorded, outcomes, error=rates, execution=execution
        ),
        check,
        {"observations": 2000, "input": "rows"},
    )


def adaptive(stage, _scale):
    from antecedent import adaptive_inference as ai
    from antecedent.outcomes import require_success

    sizes = [40, 80, 120]
    arms = [i % 2 for i in range(120)]
    outcomes = [[0.35 * arm + math.sin(i * 1.8)] for i, arm in enumerate(arms)]
    design = ai.AdaptiveDesign(
        label="three-planned-looks",
        assignment="fixed_randomization",
        outcome="single_outcome",
        monitoring="group_sequential",
        stopping="efficacy",
        arm_labels=("control", "treatment"),
        assigned_arm=arms,
        outcomes=outcomes,
        exposure=arms,
        policy_history=[ai.PolicyEpoch(0, ai.policy_identity("fixed/1:1"))],
        assignment_probabilities=[[0.5, 0.5]] * len(arms),
        availability=ai.Availability([i // 40 for i in range(120)], "immediate"),
        interim_analyses=[ai.InterimAnalysis(n, n / 120) for n in sizes],
        stopping_rule=ai.StoppingRule.alpha_spending(
            "obrien_fleming_type", 0.025, "one_sided_upper"
        ),
        probability_floor=0.5,
    )
    request = ai.GroupSequential(look=2)
    fixture = {"subjects": len(arms), "scheduled_looks": sizes, "alpha": 0.025}

    def prepare():
        return ai.AdaptiveInferenceSession.prepare(design)

    def check(result):
        value = require_success(result)
        critical = value._wire_values[1::3]
        require(len(critical) == 3, "the group sequential fit omitted a look")
        for actual, expected in zip(critical, (3.7103, 2.5114, 1.9930), strict=True):
            close(actual, expected, 2e-4)
        return {"first_crossing_index": value._wire_values[0], "critical_values": list(critical)}

    if stage == "prepare":
        return Stage(prepare, lambda session: check(session.analyse(request)), fixture)
    if stage == "complete":
        return Stage(lambda: prepare().analyse(request), check, fixture)
    session = prepare()
    if stage == "analyse_final":
        return Stage(lambda: session.analyse(request), check, fixture)
    artifact = bytes(session.export(request))
    if stage == "export_result":

        def check_export(value):
            require(bytes(value) == artifact, "group sequential result artifact changed")
            return {"bytes": len(artifact), "sha256": fingerprint(artifact)}

        return Stage(lambda: session.export(request), check_export, fixture)
    retained = require_success(ai.consume_adaptive_inference_result_artifact(artifact)).identity
    return Stage(
        lambda: ai.consume_adaptive_inference_result_artifact(artifact, retained),
        check,
        dict(fixture, artifact_bytes=len(artifact)),
    )


def reliability(stage, _scale):
    from antecedent import decision_reliability as dr
    from antecedent.outcomes import require_success

    values = {
        "A": [3.0, 3.0, 2.0, 2.0] * 128,
        "B": [2.0, 1.0, 3.0, 2.0] * 128,
        "C": [1.0, 2.0, 1.0, 2.0] * 128,
    }
    stream = dr.StreamId(run_seed=1, purpose="selection", replicate=0, label="states")
    request = dr.ReliabilityRequest(ranking=dr.RankingRequest())
    interval = dr.IntervalRequest(level=0.95)
    fixture = {"draws": 512, "candidates": 3, "source": "enumerated paired utilities"}

    def bind():
        return dr.DecisionDraws.from_arrays(
            values,
            stream=stream,
            source="known_law",
            coupling="shared_simulation",
            within_stream="independent",
        )

    def assess(draws):
        return dr.assess(draws, request)

    def check_derived(value):
        result = require_success(value)
        require(result.decided_id == "A", "expected-utility leader changed")
        utility = next(u for u in result.numerical["utilities"] if u["id"] == "A")
        close(utility["interval"]["estimate"], 2.5)
        best = next(
            p
            for p in result.numerical["probabilities"]
            if p["id"] == "A" and p["quantity"] == "best"
        )
        close(best["interval"]["estimate"], 7.0 / 12.0)
        return {
            "decided": result.decided_id,
            "utility": utility["interval"]["estimate"],
            "probability_best": best["interval"]["estimate"],
            "intervals": result.numerical["intervals_reported"],
        }

    if stage == "complete":
        return Stage(
            lambda: require_success(assess(bind())).derive_uncertainty(interval),
            check_derived,
            fixture,
        )
    draws = bind()
    if stage == "assess":

        def check_assessment(value):
            result = require_success(value)
            require(result.report.decided_id == "A", "expected-utility leader changed")
            return {"decided": result.report.decided_id}

        return Stage(lambda: assess(draws), check_assessment, fixture)
    result = require_success(assess(draws))
    if stage == "derive_from_report":
        return Stage(lambda: result.derive_uncertainty(interval), check_derived, fixture)
    artifact = bytes(result.export())
    return Stage(
        lambda: dr.consume_derived_uncertainty(artifact, interval, draws_digest=draws.digests()[0]),
        check_derived,
        dict(fixture, artifact_bytes=len(artifact)),
    )


COMPONENT_CASES = {
    "predictive_laws": (
        forecast,
        ("rolling_binary:complete", "ensemble:complete", "ensemble:export", "ensemble:replay"),
    ),
    "measurement_error": (
        measurement,
        ("correct_from_counts", "correct_from_rows", "detection_point", "detection_bounds"),
    ),
    "adaptive": (
        adaptive,
        ("prepare", "complete", "analyse_final", "export_result", "verified_replay"),
    ),
    "reliability": (reliability, ("complete", "assess", "derive_from_report", "verified_replay")),
}
