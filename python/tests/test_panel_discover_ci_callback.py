"""`ci=` (a Python callable CI test) reaching the PanelFrame discovery path.

`discover(panel, method=...)` for `PanelFrame` routes through the panel
discovery route. That route previously had no `ci` parameter
at all, so a caller-supplied CI test was accepted by `PCMCI`/`PCMCIPlus`/
`LPCMCI`/`JPCMCIPlus` (which all carry a `ci` field) and then silently dropped
before crossing into Rust — the panel path always ran the default `parcorr`
test regardless of what was requested.

These tests assert the callable actually runs during panel discovery (a call
counter is incremented), not merely that passing `ci=` is accepted without
error — the latter would also have passed against the broken code.
"""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success


def _lag1_unit(n: int = 100, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.empty(n)
    y[0] = rng.normal()
    for t in range(1, n):
        y[t] = 0.55 * x[t - 1] + 0.2 * rng.normal()
    return {"x": x, "y": y}


def _counting_ci(calls: list[int]):
    """Batch CI callback: always-independent, records how many queries it saw."""

    def _ci(columns, queries):
        calls.append(len(queries))
        return [(0.0, 1.0) for _ in queries]

    return _ci


@pytest.mark.parametrize(
    ("method_name", "allowed"),
    [
        # The counting callback always reports independence, so discovery finds no edges and the
        # requested x->y pulse can then legitimately be unidentifiable against the empty graph.
        # Either a clean estimate or one of the fail-closed errors below proves the callback
        # reached native discovery; any other exception is a real wiring break.
        ("PCMCI", ("CausalIdentifyError", "CausalCompileError")),
        (
            "JPCMCIPlus",
            (
                "CausalReviewError",
                "CausalIdentifyError",
                "CausalCompileError",
                "CausalUnsupportedError",
            ),
        ),
    ],
)
def test_panel_discover_ci_callback_invoked(method_name, allowed):
    """Each panel discovery branch must forward `ci=` to the native call."""
    calls: list[int] = []
    panel = antecedent.data.panel([_lag1_unit(seed=3), _lag1_unit(seed=4), _lag1_unit(seed=5)])
    method = getattr(antecedent.discovery, method_name)(
        max_lag=1, alpha=0.2, fdr=False, ci=_counting_ci(calls)
    )
    expected = tuple(getattr(antecedent.errors, name) for name in allowed)
    try:
        require_success(
            antecedent.analyze(
                panel,
                graph=antecedent.discovery.discover(
                    panel,
                    method=method,
                    execution=antecedent.Execution(seed=1),
                    accept_discovered=True,
                ),
                query=antecedent.PulseEffect(
                    treatment="x",
                    outcome="y",
                    treatment_lag=1,
                    horizon_steps=1,
                    active_level=1.0,
                ),
                inference=antecedent.Frequentist(bootstrap=0),
                execution=antecedent.Execution(seed=1),
                refute=False,
            )
        )
    except expected as exc:
        assert str(exc)
        if isinstance(exc, antecedent.errors.CausalReviewError):
            assert exc.kind
            assert exc.hint
    assert calls, f"ci callback was never invoked on the PanelFrame + {method_name} path"
    assert sum(calls) > 0
