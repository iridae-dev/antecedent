"""Every exception reads ``detail``: a registered id when the refusal names one, else ``None``."""

from __future__ import annotations

from antecedent.errors import CausalError, CausalUnsupportedError


def test_detail_defaults_to_none_on_every_error():
    assert CausalError.detail is None
    assert CausalUnsupportedError("plain").detail is None


def test_result_diagnostic_fields_align_with_diagnostics():
    import antecedent
    import numpy as np
    from antecedent.outcomes import require_success

    rng = np.random.default_rng(5)
    x = rng.normal(size=300)
    t = 0.5 * x + rng.normal(size=300)
    y = 1.0 + t + x + rng.normal(scale=0.3, size=300)
    result = require_success(
        antecedent.analyze(
            {"x": x, "t": t, "y": y},
            query=antecedent.ResponseJacobian(["t"], ["y"], at=[0.0]),
            graph=[("x", "t"), ("x", "y"), ("t", "y")],
        )
    )
    assert len(result.diagnostic_fields) == len(result.diagnostics)
    for fields in result.diagnostic_fields:
        assert all(isinstance(k, str) and isinstance(v, str) for k, v in fields.items())
