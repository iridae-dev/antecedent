from dataclasses import replace

import antecedent as ant
import pytest
from antecedent import forecasting as fc
from antecedent import predictive_assessment as pa
from antecedent.extensibility import (
    CausalProviderSpec,
    ProviderCapability,
    ProviderExecution,
    ProviderRegistry,
    ProviderTrust,
    ProviderVerificationFixture,
)


class SampleForecaster:
    spec = CausalProviderSpec(
        query_family="forecast",
        identification_requirements=("predictive_only",),
        observed_distributions=("history",),
        nuisance_functions=(),
        support_conditions=("history",),
        data_dependence=("origin_history",),
        inference_claims=("sample_law",),
        influence_function=None,
        fold_policy="origin_scoped",
        output_shape="samples",
        uncertainty_semantics="sample_trajectories",
        artifact_codec="none",
        deterministic=True,
        provenance={"package": "test", "version": "1"},
        capabilities=(ProviderCapability.SAMPLE,),
    )

    def __init__(self):
        self.origins = []

    def execute(self, request):
        self.origins.append(request["case"]["origin"])
        return ProviderExecution([[1, 2], [2, 3]], None, (), "supported", {"version": "1"})


def test_origin_scoped_joint_forecast_preserves_provider_trust_and_unknown_lineage():
    provider = SampleForecaster()
    registry = ProviderRegistry()
    registry.register("sample", provider)
    keys = pa.keys("forecast", [1, 2])
    target = pa.Target("temperature", "site", "C", horizon_steps=2)
    first = fc.forecast(
        registry,
        "sample",
        fc.ForecastOrigin(2, [1, 2], [[0], [1]], keys),
        target=target,
        kind="joint_samples",
    )
    second = fc.forecast(
        registry,
        "sample",
        fc.ForecastOrigin(3, [1, 2, 3], [[0], [1], [2]], [*keys, pa.keys("forecast", [3])[0]]),
        target=target,
        kind="joint_samples",
    )
    assert provider.origins == [2, 3]
    assert first.execution.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert first.predictor("forecast").laws[0].to_wire()["dimension"] == 2
    assert first.fit.wire["kind"] == "undeclared"
    assert second.validation_design().wire["origins"] == [3]
    with pytest.raises(ValueError, match="not exceed"):
        fc.forecast(
            registry,
            "sample",
            fc.ForecastOrigin(1, [2], [[1]], [keys[0]]),
            target=target,
            kind="joint_samples",
        )


def test_forecast_rejects_a_specification_changed_during_execution():
    class ChangesSpec(SampleForecaster):
        def execute(self, request):
            result = super().execute(request)
            self.spec = replace(self.spec, provenance={"package": "test", "version": "2"})
            return result

    registry = ProviderRegistry()
    registry.register("sample", ChangesSpec())
    target = pa.Target("x", "site", "m", horizon_steps=2)
    origin = fc.ForecastOrigin(1, [1], [[1]], pa.keys("x", [1]))
    with pytest.raises(ValueError, match="changed during execution"):
        fc.forecast(registry, "sample", origin, target=target, kind="joint_samples")


def test_forecast_refuses_untimed_or_future_training_lineage_before_execution():
    provider = SampleForecaster()
    registry = ProviderRegistry()
    registry.register("sample", provider)
    key = pa.keys("lineage", [1])[0]
    origin = fc.ForecastOrigin(1, [1], [[1]], [key])
    target = pa.Target("x", "site", "m", horizon_steps=2)
    with pytest.raises(ValueError, match="training times"):
        fc.forecast(
            registry,
            "sample",
            origin,
            target=target,
            kind="joint_samples",
            prior_training_keys=[key],
        )
    with pytest.raises(ValueError, match="not exceed"):
        fc.forecast(
            registry,
            "sample",
            origin,
            target=target,
            kind="joint_samples",
            prior_training_keys=[key],
            prior_training_times=[2],
        )
    assert provider.origins == []


def test_forecast_builds_an_assessable_single_origin_law():
    registry = ProviderRegistry()
    registry.register("sample", SampleForecaster())
    target = pa.Target("x", "site", "m", horizon_steps=2)
    origin = fc.ForecastOrigin(1, [1], [[1]], pa.keys("x", [1]))
    result = fc.forecast(
        registry, "sample", origin, target=target, kind="joint_samples", prior_training_keys=[]
    )
    observations = pa.Observations(target, pa.keys("x", [3]), "vector", [[1.5, 2.5]])
    assessment = pa.assess(
        observations,
        [result.predictor("sample")],
        result.validation_design(),
        scores=["energy_score"],
        require_held_out=True,
    )
    assert assessment.report.predictor("sample").score("energy_score").mean >= 0


def test_point_forecast_is_not_promoted_to_a_distribution():
    class PointForecaster(SampleForecaster):
        spec = replace(
            SampleForecaster.spec,
            capabilities=(ProviderCapability.MEAN,),
            uncertainty_semantics="point_only",
        )

        def execute(self, request):
            return ProviderExecution([2.0], None, (), "supported", {"version": "1"})

    registry = ProviderRegistry()
    registry.register("point", PointForecaster())
    target = pa.Target("x", "site", "m", horizon_steps=1)
    origin = fc.ForecastOrigin(1, [1], [[1]], pa.keys("x", [1]))
    result = fc.forecast(registry, "point", origin, target=target, kind="point")
    assert result.execution.estimate.tolist() == [2.0]
    with pytest.raises(ValueError, match="not a predictive law"):
        result.predictor("point")


def test_rolling_batch_does_not_promote_one_verified_origin():
    registry = ProviderRegistry()
    registry.register("sample", SampleForecaster())
    keys = pa.keys("forecast-verification", [1, 2])
    target = pa.Target("x", "site", "m", horizon_steps=2)
    origins = [
        fc.ForecastOrigin(1, [1], [[1]], keys[:1]),
        fc.ForecastOrigin(2, [1, 2], [[1], [2]], keys),
    ]
    request = {
        "operation": "forecast",
        "version": 1,
        "target": target.to_wire(),
        "kind": "joint_samples",
        "case": origins[0]._wire(2),
        "training_lineage": None,
        "configuration": {},
    }
    fixture = ProviderVerificationFixture(
        name="first-origin",
        request=request,
        expected_estimate=[[1, 2], [2, 3]],
        expected_uncertainty=None,
        expected_assumptions=(),
        expected_support_status="supported",
        expected_provenance={"package": "test", "version": "1"},
    )
    registry.verify("sample", [fixture], evidence_origin="independent fixture")
    result = fc.rolling(registry, "sample", origins, target=target, kind="joint_samples")
    assert result.results[0].execution.trust is ProviderTrust.VERIFIED_EXTENSION
    assert result.results[1].execution.trust is ProviderTrust.EXTERNALLY_ATTESTED
    assert result.source.wire["trust"] == "externally_attested"


def test_rolling_forecasts_compare_each_outcome_only_with_its_own_fit_and_replay():
    registry = ProviderRegistry()
    registry.register("sample", SampleForecaster())
    target = pa.Target("x", "site", "m", horizon_steps=1)
    keys = pa.keys("rolling", [1, 2, 3, 4])
    origins = [
        fc.ForecastOrigin(i, list(range(1, i + 1)), [[float(j)] for j in range(1, i + 1)], keys[:i])
        for i in range(1, 4)
    ]
    batch = fc.rolling(
        registry,
        "sample",
        origins,
        target=target,
        kind="joint_samples",
        prior_training_keys=[[], [], []],
    )
    observed = pa.Observations(target, keys[1:], "vector", [[1, 2], [2, 3], [3, 4]])
    result = pa.assess(
        observed,
        [batch.predictor("forecast")],
        batch.validation_design(),
        scores=["energy_score"],
        dependence=pa.Dependence.serial([1, 2, 3], 1),
        require_held_out=True,
    )
    assert len(batch.results) == 3
    artifact = bytes(result.export("rolling-provider"))
    replayed = pa.consume_predictive_assessment_artifact(artifact, result.identity)
    assert replayed.identity == result.identity
    with pytest.raises(ValueError, match="different times"):
        fc.rolling(
            registry,
            "sample",
            origins,
            target=target,
            kind="joint_samples",
            prior_training_keys=[[keys[1]], [], []],
            prior_training_times=[[1], [], []],
        )
    future_leak = fc.rolling(
        registry,
        "sample",
        origins,
        target=target,
        kind="joint_samples",
        prior_training_keys=[[keys[3]], [], []],
        prior_training_times=[[1], [], []],
    )
    with pytest.raises(Exception, match="assessed outcome unavailable"):
        pa.assess(
            observed,
            [future_leak.predictor("future")],
            future_leak.validation_design(),
            scores=["energy_score"],
            require_held_out=True,
        )
    unknown = fc.rolling(registry, "sample", origins, target=target, kind="joint_samples")
    with pytest.raises(Exception, match="unknown|declared|lineage"):
        pa.assess(
            observed,
            [unknown.predictor("unknown")],
            unknown.validation_design(),
            scores=["energy_score"],
            require_held_out=True,
        )


class _SeriesMean:
    """Constant-mean nuisance whose fold policy is origin-scoped."""

    spec = CausalProviderSpec(
        query_family="nuisance_learner",
        identification_requirements=("caller_identifies",),
        observed_distributions=("X,Y",),
        nuisance_functions=("mean",),
        support_conditions=("finite",),
        data_dependence=("training_rows",),
        inference_claims=("point_only",),
        influence_function=None,
        fold_policy="origin_scoped",
        output_shape="one per prediction row",
        uncertainty_semantics="point_only",
        artifact_codec="ascii",
        deterministic=True,
        provenance={"package": "test", "version": "1"},
        capabilities=(ProviderCapability.MEAN,),
    )

    def execute(self, request):
        if request["operation"] == "fit":
            total = sum(float(value) for value in request["y"])
            mean = total / len(request["y"])
            return ProviderExecution(
                [], None, (), "supported", {"version": "1"}, str(mean).encode()
            )
        import base64

        value = float(base64.b64decode(request["model_base64"]))
        return ProviderExecution(
            [value] * len(request["x"]), None, (), "supported", {"version": "1"}
        )


def test_origin_scoped_fit_stops_at_the_origin_and_refuses_shuffled_folds():
    from antecedent.external_learners import OriginScopedLearner

    registry = ProviderRegistry()
    registry.register("series", _SeriesMean())
    learner = OriginScopedLearner(registry, "series", "regression")
    times = [0, 1, 2, 3, 4, 5]
    fits = learner.fit_at_origins([[1.0]] * 6, [1, 3, 1, 3, 1, 3], times, [1, 3])
    assert [fit.origin for fit in fits] == [1, 3]
    assert len({id(fit.receipt) for fit in fits}) == len(fits)
    for fit in fits:
        assert max(times[index] for index in fit.history_rows) <= fit.origin
        assert min(times[index] for index in fit.predicted_rows) > fit.origin
    fc.refuse_shuffled_folds(times, [0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="shuffled folds"):
        fc.refuse_shuffled_folds(list(range(8)), [0, 1, 0, 1, 0, 1, 0, 1])


def test_origin_scoped_learners_supply_a_forward_temporal_average_effect():
    from antecedent.errors import CausalUnsupportedError
    from antecedent.external_learners import OriginScopedLearner, OriginScopedLearners
    from antecedent.query import AverageEffect

    registry = ProviderRegistry()
    registry.register("outcome", _SeriesMean())
    registry.register("treatment", _SeriesMean())
    learners = OriginScopedLearners(
        OriginScopedLearner(registry, "outcome", "regression"),
        OriginScopedLearner(registry, "treatment", "binary_probability"),
    )
    arms = [float(i % 2) for i in range(40)]
    data = {
        "z": [float(i) for i in range(40)],
        "t": arms,
        "y": [1 + 2 * arm for arm in arms],
        "time": list(range(40)),
    }
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = AverageEffect("t", "y")
    outcome = ant.analyze(data, graph=graph, query=query, learners=learners, estimator="aipw")
    assert outcome.refusal is None
    assert outcome.answer.value == pytest.approx(2.0)
    # The identification and its adjustment set are the compiler's, not a Python claim.
    assert outcome.value.identification.adjustment_set == ("z",)
    assert outcome.value.identification.status == "NonparametricallyIdentified"
    assert outcome.value.identification.derivation_step_count >= 1
    receipts = outcome.value.provenance["fold_receipts"]
    assert receipts
    assert len({item.origin for item in receipts}) == len(receipts)
    for item in receipts:
        assert item.fits
        for fit in item.fits:
            assert fit.origin == item.origin
            assert max(data["time"][index] for index in fit.history_rows) <= item.origin
            assert min(data["time"][index] for index in fit.predicted_rows) > item.origin
    dml = ant.analyze(data, graph=graph, query=query, learners=learners, estimator="dml")
    assert dml.answer.value == pytest.approx(2.0)
    assert dml.value.estimate.estimator_id == "dml"
    assert dml.value.estimate.method == "partially_linear"
    with pytest.raises(CausalUnsupportedError, match="temporal AIPW or DML") as caught:
        ant.analyze(data, graph=graph, query=query, learners=learners, estimator="dr_learner")
    assert caught.value.reason_code == "option_not_applicable"


def test_origin_windows_and_fit_checks_are_native_refusals():
    from antecedent.external_learners import OriginScopedLearner

    registry = ProviderRegistry()
    registry.register("series", _SeriesMean())
    learner = OriginScopedLearner(registry, "series", "regression")
    times = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="strictly increasing"):
        learner.fit_at_origins([[1.0]] * 4, [1, 3, 1, 3], times, [2, 1])
    with pytest.raises(ValueError, match="needs history and a row after it"):
        learner.fit_at_origins([[1.0]] * 4, [1, 3, 1, 3], times, [3])
    with pytest.raises(ValueError, match="only after the origin"):
        fc.fit_origin(
            learner, [[1.0]] * 4, [1, 3, 1, 3], origin=1, times=times, history=[0, 1], predict=[1]
        )


def _temporal_study(*, clip=None, rows=40):
    from antecedent.external_learners import OriginScopedLearner, OriginScopedLearners
    from antecedent.query import AverageEffect

    registry = ProviderRegistry()
    registry.register("outcome", _SeriesMean())
    registry.register("treatment", _SeriesMean())
    learners = OriginScopedLearners(
        OriginScopedLearner(registry, "outcome", "regression"),
        OriginScopedLearner(registry, "treatment", "binary_probability"),
        propensity_clip=clip,
    )
    arms = [float(i % 2) for i in range(rows)]
    data = {
        "z": [float(i) for i in range(rows)],
        "t": arms,
        "y": [1 + 2 * arm for arm in arms],
        "time": list(range(rows)),
    }
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    return data, graph, AverageEffect("t", "y"), learners


def test_the_temporal_propensity_clip_defaults_to_the_library_and_can_be_declared():
    data, graph, query, learners = _temporal_study()
    default = ant.analyze(data, graph=graph, query=query, learners=learners, estimator="aipw")
    assert default.refusal is None
    data, graph, query, learners = _temporal_study(clip=0.2)
    clipped = ant.analyze(data, graph=graph, query=query, learners=learners, estimator="aipw")
    assert clipped.refusal is None
    assert clipped.answer.value == pytest.approx(2.0)


def test_a_forward_plan_with_fewer_than_two_scored_rows_is_refused_by_the_native_route():
    import numpy as np

    from antecedent import _native

    with pytest.raises(ValueError, match="at least two"):
        _native.forward_external_effect(
            ["t", "y"],
            [np.array([0.0, 1.0]), np.array([1.0, 2.0])],
            [("t", "y")],
            "t",
            "y",
            "aipw",
            np.array([1.0]),
            np.array([2.0]),
            control_mean=np.array([1.0]),
            treated_mean=np.array([2.0]),
            propensity=np.array([0.5]),
        )
