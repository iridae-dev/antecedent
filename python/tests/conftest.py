"""Session-wide guard: a run that mostly skips is not a passing run.

A broken or missing `antecedent._native` makes module-level skips (or collection
errors) out of the tests that exercise it, and `pytest` can still exit 0 with "N
skipped". The handful of opt-in tests skip by design; if more than
`ANTECEDENT_MAX_SKIP_FRACTION` (default 5 %) of the collected tests skip, the
session fails.
"""

from __future__ import annotations

import json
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


@pytest.fixture(scope="session")
def raw_native_support() -> dict[str, bool]:
    """Raw Rust admission recorded for the wheel built from this checkout."""
    status = REPO_ROOT / "crates/antecedent-io-core/data/unit_support_status.json"
    rows = json.loads(status.read_text(encoding="utf-8"))["capabilities"]
    return {
        row["id"]: row["status"] == "supported"
        for row in rows
        if row["id"].startswith("raw_native.")
    }


@pytest.fixture
def raw_native_diagnostics(raw_native_support: dict[str, bool]) -> None:
    """Exercise diagnostics on a wheel that permits unearned Rust producers."""
    from antecedent import build_flavor

    if build_flavor() != "development" and not all(raw_native_support.values()):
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
