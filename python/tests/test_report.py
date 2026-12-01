"""The readable report of a prepared handle, end to end from Python.

``prepared.report(format)`` renders Markdown or one self-contained HTML page from the
records the handle holds: the executed claim and contract, or the prepared contract alone,
with the plan view. The renderer is the Rust one; Python only selects the format. Golden
files pin the output for a supported static effect, a route that executes without support,
a Bayesian effect and a temporal effect; regenerate them deliberately with
``ANTECEDENT_REGENERATE_REPORTS=1 python -m pytest python/tests/test_report.py`` and review
the diff. A cell the support matrix refuses raises at prepare, so no handle exists to report
on; that refusal is pinned here and its report is the Rust one.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import CausalValueError
from antecedent.outcomes import require_success
from antecedent.policy import ConditionalDoseResponse

GOLDEN = Path(__file__).parent / "golden" / "report"
REGENERATE = "ANTECEDENT_REGENERATE_REPORTS"
# The execution identity records the thread budget, so a fixed budget keeps the golden
# execution ids and memory facts the same on every machine.
THREADS = 1
# The claim id and the data snapshot digest the estimate and the table at full precision;
# they are masked so a last-bit difference between platforms' floating-point kernels cannot
# fail the comparison. The inputs are built from exact arithmetic, and every rendered value
# and every other identity is compared as is.
_PLATFORM_DIGEST = re.compile(
    r"(Claim id:\*\* |<dt>Claim id</dt><dd>|Data snapshot:\*\* |<dt>Data snapshot</dt><dd>"
    r"|snapshot:)[0-9a-f]{64}"
)


_NO_LIMIT = (
    "No limit is recorded beyond the blockers below.",
    "<p>No limit is recorded beyond the blockers below.</p>",
)


def _is_heading(line: str) -> bool:
    return line.startswith(("#", "<h2", "<h3"))


def _is_calibration_standing(line: str) -> bool:
    text = line.removeprefix("- ").removeprefix("<li>")
    return text.startswith(("Calibration status is ", "Calibration is "))


def _record_neutral(report: str) -> str:
    """The report with its calibration standing masked.

    The standing comes from the measurement records, not from the code under test. The
    calibration section is compared as a placeholder (as the Rust report goldens do). The
    calibration lines of the summary and limits, which a standing adds or omits, are dropped,
    and a limits section that held nothing else reads as the report that records no limit."""
    out: list[str] = []
    lines = report.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line in ("### Calibration", "<h3>Calibration</h3>", "### Limits", "<h3>Limits</h3>"):
            end = index + 1
            while end < len(lines) and not _is_heading(lines[end]):
                end += 1
            body = lines[index + 1 : end]
            if "Calibration" in line:
                out.append("<calibration section>")
            else:
                kept = [entry for entry in body if not _is_calibration_standing(entry)]
                if all(entry.strip() in ("", "<ul>", "</ul>") for entry in kept):
                    # The section's own trailing blank line separates it from the next one,
                    # as it does after the no-limit sentence.
                    out.extend(["<no limit>"] + ([""] if body and body[-1] == "" else []))
                else:
                    out.extend([line, *kept])
            index = end
            continue
        if line in _NO_LIMIT:
            out.append("<no limit>")
        elif not _is_calibration_standing(line):
            out.append(line)
        index += 1
    return "\n".join(out)


def _portable(report: str) -> str:
    return _PLATFORM_DIGEST.sub(r"\1<digest>", _record_neutral(report))


_SECTIONS = [
    "Summary",
    "Claim",
    "Identification",
    "Assumptions",
    "Diagnostics and evidence",
    "Uncertainty",
    "Support",
    "Refusals and limits",
    "Program plan",
    "Identities",
]

_EDGES = [("z", "t"), ("z", "y"), ("t", "y")]


def _wave(i: int, period: int) -> float:
    """A triangle wave in [-1, 1] from correctly rounded arithmetic: the same on every
    platform, unlike `sin` and `cos`, whose last bits depend on the math library."""
    return 4.0 * abs((i % period) / period - 0.5) - 1.0


def _table(n: int = 240, names: tuple[str, str, str] = ("t", "y", "z")) -> dict[str, np.ndarray]:
    t_name, y_name, z_name = names
    z = np.array([_wave(i, 34) for i in range(n)])
    t = (z + np.array([_wave(i + 5, 22) for i in range(n)]) > 0).astype(float)
    y = 1.0 + 2.0 * t + 0.8 * z
    return {t_name: t, y_name: y, z_name: z}


def _supported_outcome():
    prepared = ant.prepare(
        _table(),
        graph=_EDGES,
        query=ant.AverageEffect("t", "y"),
        refute="none",
        inference=ant.Frequentist(bootstrap=0),
        execution=ant.Execution(seed=3, threads=THREADS),
    )
    return ant.estimate(prepared)


def _supported():
    return _supported_outcome().study


def _bayesian():
    prepared = ant.prepare(
        _table(),
        graph=_EDGES,
        query=ant.AverageEffect("t", "y"),
        inference=ant.Bayesian(backend="conjugate", n_draws=64, prior_scale=30.0),
        refute="none",
        execution=ant.Execution(seed=3, threads=THREADS),
    )
    return ant.estimate(prepared).study


def _dose_data():
    doses = [-1.0, -0.5, 0.0, 0.5, 1.0]
    groups = [group for group in ("control", "treated") for _ in doses]
    dose = doses * 2
    outcome = [
        (1.0 if group == "control" else 10.0) + 2.0 * value
        for group, value in zip(groups, dose, strict=True)
    ]
    return {
        "y": np.asarray(outcome),
        "dose": np.asarray(dose),
        "group": groups,
        "density": np.full(len(dose), 0.5),
    }


def _unsupported():
    prepared = ant.prepare(
        _dose_data(),
        query=ConditionalDoseResponse(
            outcome="y",
            dose="dose",
            baseline_group="group",
            dose_density="density",
            target_doses=(0.0, 0.5),
            bandwidth=0.6,
            density_provenance="known",
        ),
        execution=ant.Execution(threads=THREADS),
    )
    return ant.estimate(prepared).study


def _temporal():
    n = 400
    rng = np.random.default_rng(7)
    pressure = np.array([_wave(i, 157) for i in range(n)])
    defect = np.zeros(n)
    for t in range(1, n):
        defect[t] = 0.9 * pressure[t - 1] + 0.05 * rng.uniform(-1.0, 1.0)
    data = {"pressure": pressure, "defect": defect}
    prepared = ant.prepare(
        data,
        graph=[("pressure", 1, "defect", 0)],
        query=ant.PulseEffect(
            treatment="pressure",
            outcome="defect",
            treatment_lag=1,
            horizon_steps=1,
            active_level=1.0,
        ),
        refute=False,
        execution=ant.Execution(seed=7, threads=THREADS),
    )
    return ant.estimate(prepared).study


SCENARIOS: dict[str, Callable[[], ant.PreparedAnalysis]] = {
    "supported_static_effect": _supported,
    "unsupported_executing_route": _unsupported,
    "bayesian_effect": _bayesian,
    "temporal_effect": _temporal,
}


def _check_golden(name: str, extension: str, actual: str) -> None:
    path = GOLDEN / f"{name}.{extension}"
    if os.environ.get(REGENERATE):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8", newline="\n")
        return
    if not path.is_file():
        pytest.fail(f"golden report {path} is missing; generate it with {REGENERATE}=1")
    assert _portable(actual) == _portable(path.read_text(encoding="utf-8")), (
        f"report {name}.{extension} differs from its golden file; regenerate deliberately "
        f"with {REGENERATE}=1 and review the diff"
    )


def _fact(markdown: str, key: str) -> str:
    prefix = f"- **{key}:** "
    for line in markdown.splitlines():
        if line.startswith(prefix):
            return line.removeprefix(prefix)
    raise AssertionError(f"no fact {key!r} in\n{markdown}")


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_report_matches_its_golden_markdown_and_html(name: str) -> None:
    prepared = SCENARIOS[name]()
    _check_golden(name, "md", prepared.report("markdown"))
    _check_golden(name, "html", prepared.report("html"))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_report_is_deterministic_from_the_study_to_the_bytes(name: str) -> None:
    first = SCENARIOS[name]()
    second = SCENARIOS[name]()
    for form in ("markdown", "html"):
        rendered = first.report(form)
        assert rendered == first.report(form), "rendering twice differs"
        assert rendered == second.report(form), f"rebuilding the study changed the {form} report"
    assert first.report() == first.report("markdown"), "markdown is the default"


def test_report_carries_every_section_and_the_claim_of_the_execution() -> None:
    outcome = _supported_outcome()
    markdown = outcome.study.report("markdown")
    assert re.findall(r"^## (.+)$", markdown, re.MULTILINE) == _SECTIONS
    result = require_success(outcome)
    assert float(_fact(markdown, "Value")) == pytest.approx(result.ate, abs=1e-9)
    assert _fact(markdown, "Support status") == "supported"
    assert _fact(markdown, "Claim kind") == "point"
    assert "adjustment" in markdown.lower() or "backdoor" in markdown.lower()


def test_report_before_an_estimate_reads_the_contract_and_executes_nothing() -> None:
    prepared = ant.prepare(
        _table(),
        graph=_EDGES,
        query=ant.AverageEffect("t", "y"),
        refute="none",
        inference=ant.Frequentist(bootstrap=0),
        execution=ant.Execution(seed=3, threads=THREADS),
    )
    markdown = prepared.report("markdown")
    assert prepared.inspect().stage == "prepared", "a report executes nothing"
    assert "a contract before execution" in markdown
    assert "No claim is attached" in markdown
    assert "## Claim" not in markdown
    assert re.findall(r"^## (.+)$", markdown, re.MULTILINE) == [
        section for section in _SECTIONS if section != "Claim"
    ]
    assert prepared.report("markdown") == markdown, "reading it twice changes nothing"
    executed = ant.estimate(prepared)
    assert "## Claim" in executed.study.report("markdown")
    assert "## Claim" not in prepared.report("markdown"), "the prepared branch stays unexecuted"


def test_bayesian_report_states_its_posterior_plan_and_calibration() -> None:
    markdown = _bayesian().report("markdown")
    assert _fact(markdown, "Inference").lower() == "bayesian"
    assert "posterior" in markdown
    assert _fact(markdown, "Calibration status")
    assert _fact(markdown, "Governing record")


def test_the_unsupported_route_states_that_no_support_applies() -> None:
    markdown = _unsupported().report("markdown")
    assert _fact(markdown, "Support status") != "supported"
    assert "## Refusals and limits" in markdown


def test_a_temporal_query_without_lagged_edges_is_refused_at_prepare() -> None:
    data = _table()
    with pytest.raises(CausalValueError) as raised:
        ant.prepare(
            data,
            graph=_EDGES,
            query=ant.PulseEffect("t", "y", treatment_lag=1, horizon_steps=1),
            refute="none",
            inference=ant.Frequentist(bootstrap=0),
        )
    assert raised.value.reason_code == "invalid_argument"


def test_an_unknown_format_is_a_typed_refusal() -> None:
    prepared = _supported()
    with pytest.raises(CausalValueError, match="unknown report format"):
        prepared.report("pdf")  # type: ignore[arg-type]


def test_html_is_inert_and_escapes_every_value() -> None:
    hostile = ("t<b>", 'y&"q"\'', "z|`<script>alert(1)</script>*_[l](u)")
    prepared = ant.prepare(
        _table(names=hostile),
        graph=[(hostile[2], hostile[0]), (hostile[2], hostile[1]), (hostile[0], hostile[1])],
        query=ant.AverageEffect(hostile[0], hostile[1]),
        refute="none",
        inference=ant.Frequentist(bootstrap=0),
        execution=ant.Execution(seed=3, threads=THREADS),
    )
    prepared = ant.estimate(prepared).study

    html = prepared.report("html")
    assert "<script" not in html
    assert "<b>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "y&amp;&quot;q&quot;&#39;" in html
    assert "t&lt;b&gt;" in html
    assert html.startswith("<!doctype html>")
    assert "default-src 'none'" in html
    assert "http://" not in html and "https://" not in html

    markdown = prepared.report("markdown")
    assert "<script>" not in markdown and "<b>" not in markdown
    assert "\\<script\\>alert(1)\\</script\\>" in markdown
    assert "z\\|\\`\\<script" in markdown
