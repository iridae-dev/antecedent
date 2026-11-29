"""Ctrl-C reaches native runs, and Python callback exceptions keep their identity."""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import threading
import time

import antecedent
import numpy as np
import pytest
from antecedent import _native


def _series(n: int = 120, k: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    names = [f"v{i}" for i in range(k)]
    return names, [rng.normal(size=n) for _ in names]


def _static(n: int = 120, k: int = 4, seed: int = 0):
    return _series(n, k, seed)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT delivery via os.kill is POSIX")
def test_sigint_interrupts_a_running_native_discovery():
    """A slow CI callback keeps the native run busy; Ctrl-C must end it promptly.

    Before the interrupt watcher, the GIL-released run never returned to CPython's signal
    machinery, so the KeyboardInterrupt only surfaced after the whole discovery finished.
    """
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        pytest.skip("SIGINT is ignored (background job): Python never raises KeyboardInterrupt")
    names, columns = _static()

    def slow_independent(_columns, queries):
        time.sleep(0.05 * max(1, len(queries)))
        return [(0.0, 1.0) for _ in queries]

    timer = threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT))
    started = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _native.discover_pcmci(
                names, columns, max_lag=3, alpha=0.05, fdr=False, seed=1, ci=slow_independent
            )
    finally:
        timer.cancel()
    # The full run needs thousands of 50 ms callbacks; a prompt exit is seconds, not minutes.
    assert time.monotonic() - started < 30.0


def test_a_cancelled_token_stops_discovery_with_the_cancelled_error():
    names, columns = _series()
    token = _native.CancellationToken()
    token.cancel()
    with pytest.raises(antecedent.errors.CausalCancelledError, match="cancelled during discover"):
        _native.discover_pcmci(names, columns, max_lag=2, seed=1, cancel=token)


def test_callback_exception_is_chained_not_stringified():
    names, columns = _static()

    def boom(_columns, _queries):
        raise ValueError("ci exploded")

    with pytest.raises(_native.CausalError) as raised:
        _native.discover_pc(names, columns, ci=boom, fdr=False, seed=1)
    cause = raised.value.__cause__
    assert isinstance(cause, ValueError)
    assert str(cause) == "ci exploded"
    assert cause.__traceback__ is not None


def test_concurrent_runs_with_identical_callback_failures_keep_their_own_exception():
    """Two runs whose callbacks fail with byte-identical text each get their own cause."""
    names, columns = _static()
    barrier = threading.Barrier(2)
    causes: dict[int, BaseException | None] = {}

    def run(owner: int) -> None:
        def boom(_columns, _queries):
            error = ValueError("ci exploded")
            error.owner = owner  # type: ignore[attr-defined]
            raise error

        barrier.wait()
        try:
            _native.discover_pc(names, columns, ci=boom, fdr=False, seed=1)
        except _native.CausalError as raised:
            causes[owner] = raised.__cause__

    for _ in range(5):
        causes.clear()
        threads = [threading.Thread(target=run, args=(owner,)) for owner in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert set(causes) == {1, 2}
        for owner, cause in causes.items():
            assert isinstance(cause, ValueError)
            assert cause.owner == owner  # type: ignore[attr-defined]


def test_keyboard_interrupt_in_a_callback_is_not_swallowed_by_except_causalerror():
    names, columns = _static()

    def interrupted(_columns, _queries):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        try:
            _native.discover_pc(names, columns, ci=interrupted, fdr=False, seed=1)
        except _native.CausalError:  # a retry loop like this used to eat the interrupt
            pytest.fail("KeyboardInterrupt was converted into a CausalError")


class _Mechanism:
    def __init__(self, extra: int = 0):
        self.extra = extra

    def sample_noise(self, n):
        return np.zeros(n + self.extra)

    def evaluate(self, parents, noise):
        return np.zeros(len(noise))


def _do(mechanism, seed=1):
    rng = np.random.default_rng(3)
    z = rng.normal(size=60)
    t = z + rng.normal(size=60)
    y = t + rng.normal(size=60)
    return _native.sample_do(
        ["z", "t", "y"],
        [z, t, y],
        [("z", "t"), ("t", "y")],
        "t",
        1.0,
        20,
        seed=seed,
        mechanism_wrappers={"y": mechanism},
    )


def test_mechanism_output_longer_than_requested_is_a_shape_error():
    assert _do(_Mechanism()).n_draws == 20
    with pytest.raises(_native.CausalError, match="expected exactly 20"):
        _do(_Mechanism(extra=3))


class _Seeded:
    def sample_noise(self, n, rng):
        return rng.normal(size=n)

    def evaluate(self, parents, noise):
        return np.asarray(noise, dtype=np.float64)


def test_seed_governs_a_mechanism_that_accepts_an_rng():
    a = np.asarray(_do(_Seeded(), seed=7).draws)
    b = np.asarray(_do(_Seeded(), seed=7).draws)
    c = np.asarray(_do(_Seeded(), seed=8).draws)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def _gil_holding_pause():
    """A 200 ms native sleep through PyDLL, which retains the GIL: the negative control.

    Loading the library releases the GIL, so it happens here, before the witness is
    released; the returned call is the only thing that runs while the witness waits."""
    if sys.platform == "win32":
        pause = ctypes.PyDLL("kernel32").Sleep
        pause.argtypes = [ctypes.c_uint32]
        pause.restype = None
        return lambda: pause(200)
    pause = ctypes.PyDLL(None).usleep
    pause.argtypes = [ctypes.c_uint]
    pause.restype = ctypes.c_int

    def control():
        assert pause(200_000) == 0

    return control


def _python_thread_progresses_during(operation):
    ready = threading.Event()
    go = threading.Event()
    progressed = threading.Event()

    def witness():
        ready.set()
        go.wait()
        progressed.set()

    worker = threading.Thread(target=witness)
    previous_interval = sys.getswitchinterval()
    # With a one-second switch interval this thread keeps the GIL after releasing the
    # witness, so the witness can only run while `operation` releases the GIL. No timing
    # window: a short native call still lets the waiting witness through.
    sys.setswitchinterval(1.0)
    try:
        worker.start()
        assert ready.wait(timeout=5.0)
        go.set()
        assert not progressed.is_set(), "the witness ran before the operation"
        operation()
        return progressed.is_set()
    finally:
        sys.setswitchinterval(previous_interval)
        worker.join(timeout=5.0)
        assert not worker.is_alive()


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_a_long_native_estimator_lets_other_python_threads_run():
    """Observe a waiting Python witness run during one 2**20-allocation native call.

    A GIL-holding native sleep is the negative control. This tests concurrency,
    without treating a busy counter's contended throughput as a release budget.
    """
    assert not _python_thread_progresses_during(_gil_holding_pause())
    outcome = np.random.default_rng(3).normal(size=20)
    assignment = [bool(i % 2) for i in range(20)]
    assert _python_thread_progresses_during(
        lambda: _native.exact_randomization_test(outcome, assignment, np.full(20, 0.5))
    )
