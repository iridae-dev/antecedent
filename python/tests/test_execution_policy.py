"""Explicit execution policies survive detached work and restore nested scopes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import antecedent as ant
import numpy as np
import pytest
from antecedent.execution import CachePolicy, Execution, ResourceLimits
from antecedent.outcomes import require_success


def _prepare(execution=None):
    t = np.tile([0.0, 1.0], 32)
    z = np.repeat(np.linspace(-1.0, 1.0, len(t) // 2), 2)
    return ant.prepare(
        {"t": t, "y": 2 * t + z, "z": z},
        graph=[("t", "y"), ("z", "y")],
        query=ant.AverageEffect("t", "y"),
        inference=ant.Frequentist(bootstrap=0),
        refute="none",
        execution=execution,
    )


def test_memory_policy_reaches_native_prepare_and_restores_after_failure():
    tiny = Execution(limits=ResourceLimits(memory_bytes=0), cache=CachePolicy.disabled())
    roomy = Execution(limits=ResourceLimits(memory_bytes=1_000_000))
    with pytest.raises(ant.errors.CausalResourceError, match="admission wait"):
        _prepare(tiny)
    study = _prepare(roomy)
    assert ant.estimate(study).answer.value == pytest.approx(2.0)
    assert ant.estimate(_prepare()).answer.value == pytest.approx(2.0)


def test_nested_policy_restores_the_outer_caller_after_exception():
    outer = Execution(limits=ResourceLimits(memory_bytes=1_000_000))
    inner = Execution(limits=ResourceLimits(memory_bytes=0))

    def operation():
        with pytest.raises(ant.errors.CausalResourceError, match="admission wait"):
            _prepare(inner)
        return ant.estimate(_prepare(outer)).answer.value

    assert outer._call(operation) == pytest.approx(2.0)


def test_concurrent_callers_do_not_inherit_each_others_resource_policy():
    barrier = Barrier(2)

    def run(memory):
        policy = Execution(limits=ResourceLimits(memory_bytes=memory))

        def operation():
            barrier.wait(timeout=10)
            return ant.estimate(_prepare(policy)).answer.value

        try:
            return policy._call(operation)
        except ant.errors.CausalResourceError:
            return "resource_refused"

    with ThreadPoolExecutor(max_workers=2) as pool:
        tiny = pool.submit(run, 0)
        roomy = pool.submit(run, 1_000_000)
        assert tiny.result(timeout=20) == "resource_refused"
        assert roomy.result(timeout=20) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "kwargs", [{"seed": True}, {"threads": False}, {"threads": 0}, {"threads": 2**32}, {"seed": -1}]
)
def test_execution_rejects_ambiguous_or_out_of_range_integers(kwargs):
    with pytest.raises((TypeError, ValueError), match="integer|range"):
        Execution(**kwargs)


def test_work_limits_are_validated_and_leave_positional_fields_in_place():
    from antecedent.errors import CausalTypeError, CausalValueError

    execution = Execution(composition_work_limit=10, fit_work_limit=20, exact_fit_work_limit=30)
    assert (
        execution.composition_work_limit,
        execution.fit_work_limit,
        execution.exact_fit_work_limit,
    ) == (10, 20, 30)
    for name in ("composition_work_limit", "fit_work_limit", "exact_fit_work_limit"):
        with pytest.raises(CausalTypeError):
            Execution(**{name: 1.5})
        with pytest.raises(CausalValueError):
            Execution(**{name: -1})
    # The fields existing callers pass positionally keep their positions.
    fields = [f for f in Execution.__dataclass_fields__ if not f.startswith("_")]
    assert fields[:14] == [
        "seed",
        "threads",
        "limits",
        "cache",
        "kernels",
        "cancel",
        "on_progress",
        "on_stage",
        "callback_failure_capacity",
        "pulse_extrapolation_ranges",
        "exposure_probability_work_limit",
        "hmc_work_limit",
        "temporal_materialization",
        "randomization_test",
    ]


def test_id_work_limit_is_validated_and_follows_the_existing_fields():
    from antecedent.errors import CausalTypeError, CausalValueError

    assert Execution(id_work_limit=7).id_work_limit == 7
    with pytest.raises(CausalTypeError):
        Execution(id_work_limit=1.5)
    with pytest.raises(CausalValueError):
        Execution(id_work_limit=-1)
    fields = [f for f in Execution.__dataclass_fields__ if not f.startswith("_")]
    assert fields[-5] == "id_work_limit"


def test_event_draw_limit_is_validated_and_comes_last():
    from antecedent.errors import CausalTypeError, CausalValueError

    assert Execution(event_draw_limit=7).event_draw_limit == 7
    assert Execution().event_draw_limit is None
    with pytest.raises(CausalTypeError):
        Execution(event_draw_limit=1.5)
    with pytest.raises(CausalValueError):
        Execution(event_draw_limit=-1)
    fields = [f for f in Execution.__dataclass_fields__ if not f.startswith("_")]
    assert fields[-1] == "event_draw_limit"


def test_evsi_limits_are_validated_and_follow_the_existing_fields():
    from antecedent.errors import CausalTypeError, CausalValueError

    execution = Execution(evsi_exact_compositions=1000, evsi_monte_carlo_draws=500)
    assert (execution.evsi_exact_compositions, execution.evsi_monte_carlo_draws) == (1000, 500)
    assert Execution().evsi_exact_compositions is None
    assert Execution().evsi_monte_carlo_draws is None
    for name in ("evsi_exact_compositions", "evsi_monte_carlo_draws"):
        with pytest.raises(CausalTypeError):
            Execution(**{name: 1.5})
        with pytest.raises(CausalValueError):
            Execution(**{name: -1})
    fields = [f for f in Execution.__dataclass_fields__ if not f.startswith("_")]
    assert fields[-4:-2] == ["evsi_exact_compositions", "evsi_monte_carlo_draws"]


def test_a_declared_size_is_admitted_against_the_execution_memory_limit():
    from antecedent import _native

    rows = "[" + " " * 4096 + "]"
    tight = Execution(limits=ResourceLimits(memory_bytes=1024))
    from antecedent.errors import CausalResourceError

    with pytest.raises(CausalResourceError, match="too large") as raised:
        tight._call(_native.project_winning_design, rows)
    assert raised.value.reason_code == "execution_resource_limit"
    # With no memory limit the same declaration is no longer refused for its size.
    with pytest.raises(ValueError, match="not the stored ranking") as parsed:
        Execution()._call(_native.project_winning_design, rows)
    assert "too large" not in str(parsed.value)


def test_device_selects_cpu_only_and_is_validated():
    from antecedent.errors import CausalValueError
    from antecedent.estimators import DML
    from antecedent.learners import Logistic, NeuralNet

    assert Execution().device is None
    assert Execution(device="auto") != Execution(device="cpu")
    with pytest.raises(CausalValueError, match="device"):
        Execution(device="gpu")  # type: ignore[arg-type]

    rng = np.random.default_rng(19)
    z = rng.normal(size=160)
    t = rng.binomial(1, 0.5, size=160).astype(float)
    data = {"z": z, "t": t, "y": 2.0 * t + z + rng.normal(size=160) * 0.3}

    result = require_success(
        ant.analyze(
            data,
            graph=[("z", "t"), ("z", "y"), ("t", "y")],
            query=ant.AverageEffect(treatment="t", outcome="y"),
            estimator=DML(
                outcome=NeuralNet(hidden=4, epochs=3, learning_rate=0.01, device="auto"),
                treatment=Logistic(),
                folds=2,
            ),
            inference=ant.Frequentist(bootstrap=0),
            refute=False,
            execution=Execution(seed=3, device="cpu"),
        )
    )
    labels = {i for spec, i, _ in result.estimate.learner_provenance if spec == "neural_net"}
    assert labels and all("wgpu" not in label for label in labels)
