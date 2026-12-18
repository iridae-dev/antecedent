"""Session-wide guard: a run that mostly skips is not a passing run.

A broken or missing `antecedent._native` makes module-level skips (or collection
errors) out of the tests that exercise it, and `pytest` can still exit 0 with "N
skipped". The handful of opt-in tests skip by design; if more than
`ANTECEDENT_MAX_SKIP_FRACTION` (default 5 %) of the collected tests skip, the
session fails.
"""

from __future__ import annotations

import os

import pytest

from _repo_text import REPO_ROOT

# Select a renderer before collection imports pyplot in any xdist worker.
# Interactive show() otherwise waits for a user to dismiss each example plot.
os.environ["MPLBACKEND"] = "Agg"


@pytest.fixture
def repo_root():
    """Repository root. Tests that only need the path import REPO_ROOT."""
    return REPO_ROOT


@pytest.fixture
def raw_native_diagnostics() -> None:
    """Exercise diagnostics on a wheel that permits unearned Rust producers."""
    from antecedent import build_flavor

    if build_flavor() != "development":
        pytest.skip("unearned raw native diagnostics require a development wheel")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    collected = session.testscollected
    if reporter is None or collected < 20 or exitstatus != 0:
        return
    skipped = len(reporter.stats.get("skipped", []))
    bound = float(os.environ.get("ANTECEDENT_MAX_SKIP_FRACTION", "0.05"))
    if skipped > bound * collected:
        reporter.write_line(
            f"FAILED: {skipped} of {collected} collected tests skipped "
            f"(more than {bound:.0%}); is antecedent._native importable?",
            red=True,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(scope="session")
def surface_artifacts() -> dict[str, bytes]:
    """Both surfaces' containers, built in process once per session.

    Keys are ``rust_<family>.bin`` (the native producer through the binding) and
    ``py_<family>.bin`` (the Python API export), for the families ``external_claim``,
    ``decision_contract``, ``decision_result``, ``decision_source`` and ``joint_law``.
    """
    from cross_surface_builders import artifact_set

    return artifact_set()
