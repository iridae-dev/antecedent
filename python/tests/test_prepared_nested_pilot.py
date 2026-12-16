"""Checked point likelihood pilot, including numerical refusal diagnostics."""

import json

import pytest
from antecedent import Execution
from antecedent.errors import CausalError
from antecedent.transport import advanced

from test_nested_bayesian_activation import graph


def pilots():
    for label, counts in [("saturated", [1] * 16), ("projected", [17] + [10] * 15)]:
        yield label, {"graph": graph(), "regimes": [{"counts": counts}]}


def encoded(report):
    return json.dumps(report, sort_keys=True, allow_nan=False).encode()


def test_pilot_rechecks_budget_and_preserves_every_diagnostic():
    for label, kwargs in pilots():
        expected = advanced.binary_nested_markov_pilot(**kwargs)
        program = advanced.prepare(advanced.binary_nested_markov_pilot, **kwargs)
        kwargs["regimes"][0]["counts"][0] = 0
        with pytest.raises(CausalError) as caught:
            program.run(execution=Execution(fit_work_limit=1))
        assert caught.value.reason_code == "execution_resource_limit"
        report = program.run()
        assert encoded(expected) == encoded(report) == encoded(program.run())
        assert len(report["cells"]) == 16
        assert report["status"]["identification"] == "nonparametrically_identified"
        assert not report["diagnostics"]["positivity"]["failed"]
        assert report["diagnostics"]["normalization"]["normalized"]
        if label == "saturated":
            assert report["contrast"]["model_contrast"] == 0.0
            assert report["diagnostics"]["method"] == "saturated_feasible"
        else:
            assert report["diagnostics"]["method"] == "coordinate_ascent"
            assert report["diagnostics"]["constraint_status"] == "violated_by_data"


def test_rejected_pilot_preserves_fit_and_route_diagnostics():
    _, kwargs = list(pilots())[1]
    kwargs["refuse_constraint_residual_above"] = 0.0
    program = advanced.prepare(advanced.binary_nested_markov_pilot, **kwargs)
    with pytest.raises(CausalError) as fresh:
        advanced.binary_nested_markov_pilot(**kwargs)
    with pytest.raises(CausalError) as repeat:
        program.run()
    assert repeat.value.reason_code == fresh.value.reason_code
    assert repeat.value.route_diagnostics == fresh.value.route_diagnostics
    assert repeat.value.route_diagnostics[0]["failed"]
    assert encoded(repeat.value.fit_diagnostics) == encoded(fresh.value.fit_diagnostics)
    assert repeat.value.fit_diagnostics["empirical_residuals"]["max_abs"] > 0
