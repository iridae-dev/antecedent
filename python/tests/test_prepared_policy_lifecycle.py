# SPDX-License-Identifier: MIT OR Apache-2.0
"""Policy preparation owns and checks inputs before its first statistical run."""

import antecedent as ac
import numpy as np
import pytest
from antecedent.errors import CausalResourceError, CausalUnsupportedError
from antecedent.execution import Execution, ResourceLimits
from antecedent.intervention_programs import (
    PolicyProgramValue,
    assign,
    generated,
    transform,
    var,
)


def observations():
    rng = np.random.default_rng(417)
    x = rng.normal(size=160)
    return {"x": x, "y": 2 * x + rng.normal(size=len(x))}


def question():
    return PolicyProgramValue((transform("x", generated() + 1),), "y", 100)


def test_policy_preparation_defers_fit_and_forks_share_actual_native_fit():
    study = ac.prepare(observations(), query=question(), graph=[("x", "y")])
    assert study.inspect().stage == "prepared"
    assert not study._engine._native.fit_materialized
    first = ac.estimate(study)
    assert first.accepted
    assert first.answer.kind == "policy_value"
    assert study._engine._native.fit_materialized
    assert first.study.inspect().stage == "executed"
    assert study.inspect().stage == "prepared"
    second = ac.estimate(study)
    assert second.value.value == first.value.value
    assert first.value.preparation.program_compilations == 1


def test_policy_fit_is_shared_across_execution_seeds():
    progress = []

    def observe(fraction, stage):
        if stage == "policy_fit":
            progress.append(fraction)

    study = ac.prepare(
        observations(),
        query=question(),
        graph=[("x", "y")],
        execution=Execution(seed=1, on_progress=observe),
    )
    assert ac.estimate(study).accepted
    assert progress == [0.0, 1.0]
    branch = study._engine._branch(Execution(seed=2, on_progress=observe))
    assert branch._native.fit_materialized
    assert branch.estimate().accepted
    # Selection's folds use a fixed seed; execution seed affects later draws,
    # so a seed-only branch retains the actual fitted model without refitting.
    assert progress == [0.0, 1.0]


def test_policy_owned_rows_and_pure_data_branch():
    rows = observations()
    baseline = ac.prepare(rows, query=question(), graph=[("x", "y")])
    source = ac.prepare(rows, query=question(), graph=[("x", "y")])
    rows["y"][:] = 1e8
    assert ac.estimate(source).value.value == ac.estimate(baseline).value.value
    changed = observations()
    changed["y"] += 20
    branch = ac.rebind(source, data=changed)
    assert not branch._engine._native.fit_materialized
    assert (
        ac.estimate(branch).value.value.policy_mean
        > ac.estimate(source).value.value.policy_mean + 10
    )


def test_program_dependency_cycle_is_checked_before_fitting():
    query = PolicyProgramValue((assign("x", var("y")),), "y", 100)
    study = ac.prepare(observations(), query=query, graph=[("x", "y")])
    refused = ac.estimate(study)
    assert not refused.accepted
    assert refused.refusal.code == "policy_dependency_circular"


def test_progress_callback_can_read_materialization_state_without_deadlock():
    # The watchdog bounds the pre-fix deadlock and leaves the main test process usable.
    import subprocess
    import sys

    script = """
import runpy, sys
scope = runpy.run_path(sys.argv[1])
ac, Execution = scope['ac'], scope['Execution']
seen = []
study = None
def progress(*_):
    seen.append(study._engine._native.fit_materialized)
study = ac.prepare(scope['observations'](), query=scope['question'](),
                   graph=[('x', 'y')], execution=Execution(on_progress=progress))
assert ac.estimate(study).accepted
assert False in seen
assert study._engine._native.fit_materialized
"""
    subprocess.run([sys.executable, "-c", script, __file__], check=True, timeout=30)


def test_policy_execution_preserves_progress_callback_exception():
    class ObserverFailed(RuntimeError):
        pass

    error = ObserverFailed("policy observer failed")

    def fail(*_):
        raise error

    study = ac.prepare(
        observations(),
        query=question(),
        graph=[("x", "y")],
        execution=Execution(on_progress=fail),
    )
    with pytest.raises(ObserverFailed) as caught:
        ac.estimate(study)
    assert caught.value is error
    assert not study._engine._native.fit_materialized


def test_policy_fit_resource_limit_remains_an_operational_exception():
    study = ac.prepare(observations(), query=question(), graph=[("x", "y")])
    # Bind a strict run context after input admission, so the fit itself is checked.
    branch = study._engine._branch(Execution(limits=ResourceLimits(memory_bytes=0)))
    with pytest.raises(
        CausalResourceError, match=r"admission wait of 0ns ended before the budget had room"
    ):
        branch.estimate()


def test_policy_program_export_does_not_claim_a_saved_value():
    result = ac.estimate(ac.prepare(observations(), query=question(), graph=[("x", "y")]))
    artifact = result.export(quantity="program")
    assert artifact.family_data.startswith(b"ANTPOLICYPROG")
    with pytest.raises(CausalUnsupportedError) as refused:
        result.export(quantity="value")
    assert refused.value.reason_code == "route_not_supported"


def test_policy_progress_failure_keeps_the_user_traceback():
    import traceback

    original = RuntimeError("observer traceback retained")

    def observer_with_traceback(*_):
        raise original

    study = ac.prepare(
        observations(),
        query=question(),
        graph=[("x", "y")],
        execution=Execution(on_progress=observer_with_traceback),
    )
    with pytest.raises(RuntimeError) as caught:
        ac.estimate(study)
    assert caught.value is original
    frames = traceback.extract_tb(caught.value.__traceback__)
    assert any(frame.name == "observer_with_traceback" for frame in frames)


def test_policy_observer_scientific_error_remains_operational():
    original = CausalUnsupportedError(
        "raised by observer, not by policy support",
        reason_code="policy_route_not_supported",
    )

    def observer_raises_scientific_error(*_):
        raise original

    study = ac.prepare(
        observations(),
        query=question(),
        graph=[("x", "y")],
        execution=Execution(on_progress=observer_raises_scientific_error),
    )
    with pytest.raises(CausalUnsupportedError) as caught:
        ac.estimate(study)
    assert caught.value is original
    assert caught.value._antecedent_operational_callback


@pytest.mark.parametrize("spawn_thread", [False, True])
def test_progress_reentry_refuses_without_deadlock(spawn_thread):
    # The timeout makes a regression safe even if the fit lock deadlocks again.
    import subprocess
    import sys

    script = r"""
import runpy, sys, threading
scope = runpy.run_path(sys.argv[1])
ac, Execution = scope['ac'], scope['Execution']
from antecedent.errors import CausalStateError
seen = []
study = None
def attempt():
    try:
        ac.estimate(study)
    except CausalStateError as error:
        assert 'busy invoking a progress observer' in str(error)
        seen.append(True)
    else:
        raise AssertionError('reentry should refuse while observer is running')
def progress(_fraction, stage):
    if stage != 'policy_fit':
        return
    if sys.argv[2] == 'thread':
        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join()
    else:
        attempt()
study = ac.prepare(scope['observations'](), query=scope['question'](),
                   graph=[('x', 'y')], execution=Execution(on_progress=progress))
assert ac.estimate(study).accepted
assert len(seen) == 2
assert study._engine._native.fit_materialized
"""
    subprocess.run(
        [sys.executable, "-c", script, __file__, "thread" if spawn_thread else "direct"],
        check=True,
        timeout=30,
    )


def test_final_progress_failure_does_not_publish_and_can_retry():
    failing = True

    def progress(fraction, stage):
        if failing and stage == "policy_fit" and fraction == 1.0:
            raise RuntimeError("final observer failed")

    study = ac.prepare(
        observations(),
        query=question(),
        graph=[("x", "y")],
        execution=Execution(on_progress=progress),
    )
    with pytest.raises(RuntimeError, match="final observer failed"):
        ac.estimate(study)
    assert not study._engine._native.fit_materialized
    failing = False
    assert ac.estimate(study).accepted
    assert study._engine._native.fit_materialized
