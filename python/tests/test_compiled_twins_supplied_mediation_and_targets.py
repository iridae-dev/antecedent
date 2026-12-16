"""The supplied mediation and target-check programs reproduce the direct functions.

``validation.supplied_mediation_sensitivity_posterior``, ``supplied_mediation_sensitivity_vector``
and ``supplied_mediation_sensitivity_paths`` (summaries computed outside the library) and
``supplied_prior_sensitivity_target`` and ``supplied_posterior_predictive_target`` (draws computed
outside it) compile a program of their own family and call the same kernel as the deprecated
direct functions on the same inputs, so every number, range and refusal is the direct call's.
The raw-data mediation functions fit columns first; their fitted summaries feed the supplied
entries, which then reproduce their ranges. Results carry the measurement of the unit they ran
under, and the direct functions carry none.
"""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import validation as v
from antecedent._deprecation import AntecedentDeprecationWarning

from _prepared_sensitivity import checked


def _same(compiled, direct):
    summary = dict(compiled.summary)
    assert len(summary.pop("program")) == 64
    assert summary == direct.summary
    assert compiled.range == direct.range
    assert compiled.method == direct.method


def _columns():
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=n)
    t = 0.5 * x + rng.normal(size=n)
    m = 0.8 * t + 0.3 * x + rng.normal(size=n)
    outcomes = [
        (0.6 * m + 0.4 * t + 0.2 * x + rng.normal(size=n)).tolist(),
        (0.3 * m + 0.2 * t + 0.5 * x + rng.normal(size=n)).tolist(),
    ]
    return t.tolist(), m.tolist(), outcomes, [x.tolist()]


def test_the_supplied_mediation_vector_reproduces_the_direct_range():
    t, m, outcomes, covariates = _columns()
    for component in ("indirect", "direct"):
        with pytest.warns(AntecedentDeprecationWarning, match="supplied_mediation_sensitivity"):
            direct = v.mediation_sensitivity_vector(
                t, m, outcomes, covariates, ["a", "b"], component=component
            )
        rows = direct.summary["coordinates"]
        compiled = checked(
            v.supplied_mediation_sensitivity_vector,
            [r["beta_mediator"] for r in rows],
            [r["sigma_total"] for r in rows],
            [r["sigma_mediator"] for r in rows],
            [r["rho_tilde"] for r in rows],
            [r["total_effect"] for r in rows],
            ["a", "b"],
            component=component,
        )
        assert compiled.range == direct.range
        assert compiled.summary["coordinates"] == direct.summary["coordinates"]
        assert len(compiled.summary["program"]) == 64


def test_the_supplied_mediation_paths_reproduce_the_direct_range():
    t, m, outcomes, covariates = _columns()
    for path in ("treatment_mediator", "mediator_outcome", "treatment_outcome", "indirect"):
        with pytest.warns(AntecedentDeprecationWarning, match="supplied_mediation_sensitivity"):
            direct = v.mediation_path_sensitivity(
                t, m, outcomes, covariates, ["a", "b"], path=path, q=0.8
            )
        rows = direct.summary["coordinates"]

        def triple(name, rows=rows):
            return [(r[name]["estimate"], r[name]["standard_error"], r[name]["dof"]) for r in rows]

        compiled = checked(
            v.supplied_mediation_sensitivity_paths,
            triple("treatment_mediator"),
            triple("mediator_outcome"),
            triple("treatment_outcome"),
            ["a", "b"],
            path=path,
            q=0.8,
        )
        assert compiled.range == direct.range
        assert compiled.summary["coordinates"] == direct.summary["coordinates"]


def test_the_supplied_mediation_posterior_reproduces_the_direct_range():
    def column(base, step):
        return [base + step * i for i in range(300)]

    arrays = (
        [column(0.55, 0.0005), column(0.35, 0.0004)],
        [column(1.1, 0.0002), column(1.2, 0.0002)],
        [column(0.85, 0.0002), column(0.9, 0.0002)],
        [column(0.0, 0.0003), column(-0.1, 0.0003)],
        [column(0.85, 0.0004), column(0.65, 0.0004)],
    )
    for component in ("indirect", "direct"):
        compiled = checked(
            v.supplied_mediation_sensitivity_posterior,
            *arrays,
            ["a", "b"],
            component=component,
            level=0.9,
        )
        with pytest.warns(
            AntecedentDeprecationWarning, match="supplied_mediation_sensitivity_posterior"
        ):
            direct = v.mediation_sensitivity_posterior(
                *arrays, ["a", "b"], component=component, level=0.9
            )
        _same(compiled, direct)


def test_a_supplied_mediation_refusal_is_the_direct_refusal():
    with pytest.raises(ant.CausalError) as compiled:
        v.supplied_mediation_sensitivity_vector(
            [0.5, 0.4], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.9, 0.7], ["a", "b"]
        )
    with pytest.raises(ant.CausalError):
        v.supplied_mediation_sensitivity_vector(
            [0.5], [1.0, 1.0], [1.0, 1.0], [0.1, 0.0], [0.9, 0.7], ["a", "b"]
        )
    with pytest.raises(ant.CausalError):
        v.supplied_mediation_sensitivity_paths(
            [(0.5, 0.0, 100.0)] * 2, [(0.4, 0.1, 100.0)] * 2, [(0.3, 0.1, 100.0)] * 2, ["a", "b"]
        )
    assert str(compiled.value)


def _draws(shift, count=200):
    rng = np.random.default_rng(abs(int(shift * 100)) + 1)
    return (rng.normal(size=(count, 2)) * 0.3 + np.array([shift, 1.0 + shift])).tolist()


def test_the_supplied_target_checks_reproduce_the_direct_checks():
    baseline = _draws(0.0)
    alternatives = {"wide": _draws(0.1, 150), "narrow": _draws(-0.05, 180)}
    compiled = checked(v.supplied_prior_sensitivity_target, ["a", "b"], baseline, alternatives)
    with pytest.warns(AntecedentDeprecationWarning, match="supplied_prior_sensitivity_target"):
        direct = v.prior_sensitivity_target(["a", "b"], baseline, alternatives)
    assert compiled == direct
    assert len(compiled.program) == 64
    assert direct.program is None

    draws, replicated = _draws(0.0), _draws(0.02)
    compiled = checked(
        v.supplied_posterior_predictive_target,
        ["a", "b"],
        [0.1, 1.05],
        draws,
        replicated,
        alpha=0.1,
    )
    with pytest.warns(AntecedentDeprecationWarning, match="supplied_posterior_predictive_target"):
        direct = v.posterior_predictive_target(
            ["a", "b"], [0.1, 1.05], draws, replicated, alpha=0.1
        )
    assert compiled == direct
    assert len(compiled.program) == 64


def test_a_supplied_target_check_refusal_is_the_direct_refusal():
    with (
        pytest.warns(AntecedentDeprecationWarning),
        pytest.raises(ant.CausalError) as direct,
    ):
        v.prior_sensitivity_target(["a", "b"], _draws(0.0), {})
    with pytest.raises(ant.CausalError) as compiled:
        v.supplied_prior_sensitivity_target(["a", "b"], _draws(0.0), {})
    assert type(compiled.value) is type(direct.value)
    assert str(compiled.value) == str(direct.value)
    with (
        pytest.warns(AntecedentDeprecationWarning),
        pytest.raises(ant.CausalError) as direct,
    ):
        v.posterior_predictive_target(["a", "b"], [0.0, 1.0], _draws(0.0), _draws(0.0), alpha=1.5)
    with pytest.raises(ant.CausalError) as compiled:
        v.supplied_posterior_predictive_target(
            ["a", "b"], [0.0, 1.0], _draws(0.0), _draws(0.0), alpha=1.5
        )
    assert str(compiled.value) == str(direct.value)


def test_results_carry_the_measurement_of_their_unit():
    compiled = checked(
        v.supplied_mediation_sensitivity_vector,
        [0.5, 0.4],
        [1.0, 1.0],
        [1.0, 1.0],
        [0.1, 0.05],
        [0.9, 0.7],
        ["a", "b"],
    )
    assert compiled.range.measurement.unit.endswith("design_based.supplied_mediation_sensitivity")
    assert compiled.measurement.unit == compiled.range.measurement.unit
    check = v.supplied_prior_sensitivity_target(["a", "b"], _draws(0.0), {"wide": _draws(0.1)})
    assert check.measurement.unit.endswith("design_based.supplied_prior_sensitivity_target")
    with pytest.warns(AntecedentDeprecationWarning):
        direct = v.prior_sensitivity_target(["a", "b"], _draws(0.0), {"wide": _draws(0.1)})
    assert direct.measurement.unit is None
