"""Bayesian temporal-class envelope pins."""

from __future__ import annotations

import json

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success

from _repo_text import REPO_ROOT, load_json

_ROOT = REPO_ROOT
_PIN = load_json(_ROOT / "assurance/verification/conformance" / "bayesian" / "temporal_class_envelope" / "expected.json")
_TRANSFER = load_json(
    _ROOT / "assurance/verification/conformance" / "bayesian" / "temporal_class_prior_transfer" / "expected.json"
)
_OBS = load_json(
    _ROOT / "assurance/verification/conformance" / "response" / "temporal_class_observation" / "expected.json"
)


def _series(pin: dict, *, two_lag: bool = False) -> dict[str, np.ndarray]:
    n = int(pin["n"])
    z = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(n)], dtype=np.float64)
    t = 0.3 + 0.4 * z + 0.05 * np.sin(np.arange(n, dtype=np.float64) * 0.017)
    y = np.zeros(n, dtype=np.float64)
    if two_lag:
        y[2:] = 1.0 + 2.0 * t[1:-1] + 3.0 * t[:-2]
    else:
        y[1:] = 1.0 + 2.0 * t[:-1] + 0.5 * z[:-1]
    return {"t": t, "y": y, "z": z}


def _pulse(pin: dict) -> antecedent.PulseEffect:
    spec = pin["query"]
    return antecedent.PulseEffect(
        treatment=spec["treatment"],
        outcome=spec["outcome"],
        treatment_lag=abs(int(spec["treatment_offset"])),
        horizon_steps=int(spec["horizon_steps"]),
        active_level=float(spec["active_level"]),
    )


def _cpdag():
    return antecedent.graph.TemporalCpdag.from_lagged_edges(
        _PIN["columns"],
        [tuple(edge) for edge in _PIN["cpdag"]["directed"]],
        [tuple(edge) for edge in _PIN["cpdag"]["undirected"]],
    )


def test_temporal_class_bayesian_pulse_without_prior_is_identified_set() -> None:
    data = _series(_PIN)
    result = require_success(
        antecedent.analyze(
            data,
            graph=_cpdag(),
            query=_pulse(_PIN),
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
            refute=False,
            execution=antecedent.Execution(seed=7),
        )
    )
    assert result.posterior is None or result.posterior.n_draws is None
    assert result.ate is None or not np.isfinite(result.ate)
    assert result.estimate.estimator_id == "bayesian.temporal.gcomp"
    assert result.structural_weight_basis == "completion_enumeration"
    assert any(
        "estimate.temporal_class.enumeration_not_probability" in diagnostic
        for diagnostic in result.diagnostics
    )
    assert result.structural_identified_set_interval is not None
    assert result.structural_identified_set_interval_method == "product_posterior_envelope_quantile"
    assert result.structural_identified_set_interval_truncated is False


def test_temporal_class_bayesian_pulse_with_class_prior_mixes() -> None:
    data = _series(_PIN)
    prior = antecedent.ClassPrior(ordered=tuple(_PIN["class_prior_ordered"]))
    result = require_success(
        antecedent.analyze(
            data,
            graph=_cpdag(),
            query=_pulse(_PIN),
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
            class_prior=prior,
            refute=False,
            execution=antecedent.Execution(seed=7),
        )
    )
    assert result.ate is not None and np.isfinite(result.ate)
    # Independent truth: the two completions are the z-adjusted pulse effect (OLS coefficient 2
    # of y[t+1] on t[t], z[t]) and the unadjusted one (simple-regression slope), mixed 0.3/0.7.
    yy, tt = data["y"][1:], data["t"][:-1]
    design = np.column_stack([np.ones(len(yy)), tt, data["z"][:-1]])
    adjusted = float(np.linalg.lstsq(design, yy, rcond=None)[0][1])
    unadjusted = float(np.polyfit(tt, yy, 1)[0])
    assert adjusted == pytest.approx(2.0, abs=1e-9)
    assert result.ate == pytest.approx(0.3 * adjusted + 0.7 * unadjusted, abs=0.03)
    assert result.structural_weight_basis == "caller_supplied_class_prior"
    assert result.structural_unidentified_mass == pytest.approx(0.0, abs=1e-9)
    prepared = antecedent.prepare(
        data,
        graph=_cpdag(),
        query=_pulse(_PIN),
        inference=antecedent.Bayesian(n_draws=64, backend="conjugate", profile="interactive"),
        class_prior=prior,
        refute=False,
        execution=antecedent.Execution(seed=7),
    )
    click = require_success(antecedent.estimate(prepared))
    assert any(diagnostic.startswith("exec.identify.cached") for diagnostic in click.diagnostics)


def test_temporal_class_identify_exposes_completion_keys() -> None:
    identified = antecedent.identify(graph=_cpdag(), query=_pulse(_PIN))
    assert identified.status == "PartiallyIdentified"
    assert identified.completion_keys
    assert _PIN["cpdag"]["identification"]["status"] == "PartiallyIdentified"


def test_temporal_class_observation_fixture_names_supported_pairs() -> None:
    assert _OBS["case"] == "temporal_class_observation"
    assert _OBS["supported_pairs"] == [
        "Selected x OutcomeIndependentGiven",
        "RightCensored x IndependentGiven([])",
        "LeftCensored x IndependentGiven([])",
        "RightCensored x IndependentGiven([T])",
        "LeftCensored x IndependentGiven([T])",
    ]
    assert _OBS["refused"] == ["delayed_entry", "interval", "truncation"]


def test_temporal_class_prior_transfer_fixture_names_filter() -> None:
    assert _TRANSFER["compatibility_filter"] == "PriorCatalog.filter_compatible"
    assert _TRANSFER["conflict_does_not_flip_identification"] is True
    assert (
        _TRANSFER["source_cells"]["same_design_pulse"]
        == "PulseEffect \u00d7 TemporalCpdag \u00d7 explicit \u00d7 Bayesian \u00d7 none"
    )
    assert (
        _TRANSFER["target_cells"]["mapped_coefficient_response_curve"]
        == "ResponseCurve \u00d7 TemporalCpdag \u00d7 explicit \u00d7 Bayesian \u00d7 none"
    )
    assert (
        _TRANSFER["target_cells"]["mapped_mediation"]
        == "TemporalMediationEffect \u00d7 TemporalCpdag \u00d7 explicit \u00d7 Bayesian \u00d7 none"
    )


@pytest.mark.parametrize(
    "inference", [antecedent.Frequentist(), antecedent.Bayesian(n_draws=64, backend="conjugate")]
)
def test_class_curve_executes_without_collapsing_graph(inference) -> None:
    from antecedent import artifacts

    query = antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1, 2])
    prepared = antecedent.prepare(
        _series(_PIN),
        graph=_cpdag(),
        query=query,
        inference=inference,
        refute=False,
        execution=antecedent.Execution(seed=17),
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    assert result.envelope.weight_basis == "completion_enumeration"
    assert len(result.envelope.atom_keys) == 4
    decoded = artifacts.loads(bytes(outcome.export()))
    atoms = decoded.to_dict()["payload"]["structural_response"]["atoms"]
    assert len(atoms) == 4
    assert all(atom["response"] is not None for atom in atoms)


def test_class_curve_prior_withholds_conditional_when_unidentified_mass() -> None:
    from antecedent import artifacts

    n = 400
    index = np.arange(n, dtype=np.float64)
    r = np.sin(index * 0.29)
    z = 0.4 * r + np.cos(index * 0.13)
    t = 0.3 + 0.5 * r + 0.2 * z
    y = np.zeros(n, dtype=np.float64)
    y[1:] = 1.0 + 2.0 * t[:-1] + 0.6 * z[:-1]
    data = {"t": t, "y": y, "z": z, "r": r}
    graph = antecedent.graph.TemporalPag.from_marked_lagged_edges(
        ["t", "y", "z", "r"],
        [
            ("r", 1, "z", 1, "tail", "arrow"),
            ("r", 1, "t", 1, "tail", "arrow"),
            ("z", 1, "t", 1, "circle", "circle"),
            ("z", 1, "y", 0, "tail", "arrow"),
            ("t", 1, "y", 0, "tail", "arrow"),
        ],
    )
    identified = antecedent.identify(
        graph=graph,
        query=antecedent.PulseEffect("t", "y", treatment_lag=1, horizon_steps=1, active_level=1.0),
    )
    n_cases = len(identified.completion_keys)
    assert n_cases >= 2
    masses = [0.4] + [0.6 / (n_cases - 1)] * (n_cases - 1)
    prepared = antecedent.prepare(
        data,
        graph=graph,
        query=antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1]),
        inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
        class_prior=antecedent.ClassPrior.from_ordered(masses),
        refute=False,
        execution=antecedent.Execution(seed=19),
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    assert result.envelope.weight_basis == "caller_supplied_class_prior"
    assert result.envelope.unidentified_mass > 0.0
    structural = artifacts.loads(bytes(outcome.export())).payload["structural_response"]
    assert structural["unidentified_mass"] > 0.0
    assert structural["conditional_on_identified"] is None


def test_class_curve_prior_survives_artifact_roundtrip() -> None:
    from antecedent import artifacts

    query = antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1, 2])
    prepared = antecedent.prepare(
        _series(_PIN),
        graph=_cpdag(),
        query=query,
        inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
        class_prior=antecedent.ClassPrior.from_ordered([0.2, 0.8]),
        refute=False,
        execution=antecedent.Execution(seed=17),
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    assert result.envelope.weight_basis == "caller_supplied_class_prior"
    payload = artifacts.loads(bytes(outcome.export())).payload
    structural = payload["structural_response"]
    assert structural["conditional_on_identified"] is not None
    assert structural["identified_mass"] == pytest.approx(1.0)
    restored = artifacts.loads(
        artifacts.dumps(
            "analysis_result",
            payload,
            artifact_id="roundtrip",
            variable_names=list(_PIN["columns"]),
        )
    )
    assert restored.payload == payload


@pytest.mark.parametrize("masses", [[float("inf")], [float("nan")], [1e308, 1e308]])
def test_class_prior_rejects_nonfinite_total(masses) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative|total mass"):
        antecedent.ClassPrior.from_ordered(masses)


@pytest.mark.parametrize("key", [1.5, True, "1", -1, 2**64])
def test_class_prior_does_not_coerce_invalid_completion_keys(key) -> None:
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        antecedent.ClassPrior.from_pairs([(key, 1.0)])


def test_prepared_scalar_keeps_atom_posterior_artifacts() -> None:
    from antecedent import artifacts

    prepared = antecedent.prepare(
        _series(_PIN),
        graph=_cpdag(),
        query=_pulse(_PIN),
        inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
        refute=False,
    )
    outcome = antecedent.estimate(prepared)
    require_success(outcome)
    payload = artifacts.loads(bytes(outcome.export())).payload
    assert payload["posterior_artifact"] is None
    assert all(atom["posterior_artifact"] for atom in payload["structural_response"]["atoms"])


def test_temporal_class_identify_preserves_response_schedule() -> None:
    from antecedent.intervention import Sequence, Set

    query = antecedent.InterventionResponse(
        "y",
        intervention=Sequence([Set("t", 1.0), Set("t", 1.0)]),
        horizons=[1, 2],
        treatment_lag=2,
    )
    identified = antecedent.identify(graph=_cpdag(), query=query)
    assert len(identified.completion_keys) == 2
    assert "sequential" in json.dumps(identified.to_dict()["certificate"])
    # Sequence ends at -treatment_lag, preserving both preceding interventions.
    assert [node["offset"] for node in identified.certificate["treatments"]] == [-3, -2]
    assert identified.certificate["outcome"]["offset"] == 0


def test_class_mediation_preserves_functional_and_atom_posterior() -> None:
    from antecedent import artifacts

    index = np.arange(300, dtype=np.float64)
    treatment = np.sin(index * 0.31)
    mediator = 0.8 * np.roll(treatment, 1) + 0.1 * np.sin(index * 0.51)
    outcome = 0.25 * np.roll(treatment, 1) + 0.55 * mediator + 0.01 * np.cos(index * 0.19)
    data = {"t": treatment, "m": mediator, "y": outcome}
    graph = antecedent.graph.TemporalCpdag.from_lagged_edges(
        list(data),
        [("t", 1, "m", 0), ("t", 1, "y", 0), ("m", 0, "y", 0)],
        [],
    )
    query = antecedent.TemporalMediationEffect("t", "m", "y", horizons=[1])
    identified = antecedent.identify(graph=graph, query=query)
    assert len(identified.completion_keys) == 1
    assert "temporal_mediation" in json.dumps(identified.to_dict()["certificate"])
    assert identified.certificate["treatments"][0]["offset"] == -1
    assert identified.certificate["outcome"]["offset"] == 0
    prepared = antecedent.prepare(
        data,
        graph=graph,
        query=query,
        inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
        class_prior=antecedent.ClassPrior.from_ordered([1.0]),
        refute=False,
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    # With a single completion the shared-design condition holds trivially, so the
    # canonical shared-design contrast is a real BayesianPointwise summary (not NaN).
    # The 64-draw value below is a deterministic function of the hashed per-(horizon,
    # mechanism) mediation stream derivation, not a numerical truth: any change to that
    # derivation moves it by Monte Carlo scatter (sd ~7.6e-4 across seeds at 64 draws;
    # the earlier pins, 0.43924 and 0.43824, and this one are each within one sd of the mean).
    # Re-baseline it on such a change, and rely on the large-n_draws reference below
    # for the estimand.
    assert result.ate == pytest.approx(0.4378822213934731, abs=1e-9)
    # Closed-form truth: mediator = 0.8 t[-1] + noise, outcome = 0.25 t[-1] + 0.55 m + noise, so
    # the indirect effect per unit of treatment is 0.8 * 0.55 = 0.44 (noise terms move it < 2e-3).
    assert result.ate == pytest.approx(0.8 * 0.55, abs=3e-3)
    # Stream-independent reference: the 8192-draw posterior mean is ~0.43873 (0.43875 at
    # 65536 draws), so the estimand is pinned loosely, independent of RNG streams.
    large = antecedent.prepare(
        data,
        graph=graph,
        query=query,
        inference=antecedent.Bayesian(n_draws=8192, backend="conjugate"),
        class_prior=antecedent.ClassPrior.from_ordered([1.0]),
        refute=False,
    )
    large_ate = require_success(antecedent.estimate(large)).ate
    assert large_ate == pytest.approx(0.43875, abs=1e-3)
    assert large_ate == pytest.approx(0.8 * 0.55, abs=3e-3)
    payload = artifacts.loads(bytes(outcome.export())).payload
    atom = payload["structural_response"]["atoms"][0]
    assert atom["posterior_artifact"]
    assert payload["structural_response"]["conditional_on_identified"] is not None


def test_capped_audit_does_not_publish_a_full_class_mixture() -> None:
    data = _series(_PIN)
    result = require_success(
        antecedent.analyze(
            data,
            graph=_cpdag(),
            query=_pulse(_PIN),
            inference=antecedent.Bayesian(n_draws=32, backend="conjugate"),
            class_prior=antecedent.ClassPrior.from_ordered([1.0]),
            max_completions=1,
            refute=False,
            execution=antecedent.Execution(seed=7),
        )
    )
    assert result.posterior is None or result.posterior.n_draws is None
    assert result.identification.status != "NonparametricallyIdentified"
    assert any(
        "response_posterior_not_mixed" in diagnostic or "enumeration_not_probability" in diagnostic
        for diagnostic in result.diagnostics
    )
    # The identified-set interval spans the retained completion only: it is
    # still published, flagged and warned.
    assert result.structural_identified_set_interval is not None
    assert result.structural_identified_set_interval_truncated is True
    assert any(
        "identified_set_interval_truncated" in diagnostic for diagnostic in result.diagnostics
    )


def test_two_completion_sequence_and_soft_match_fixtures() -> None:
    from antecedent.intervention import Sequence, Set, Soft

    dose = load_json(_ROOT / "assurance/verification/conformance" / "response" / "temporal_dose_horizon" / "expected.json")
    n = int(dose["generation"]["n"])
    t = np.array([0.0 if i % 4 in (0, 2) else (1.0 if i % 4 == 1 else -1.0) for i in range(n)])
    y = np.array(
        [
            1.0 + 2.0 * (t[i - 1] if i >= 1 else 0.0) + 3.0 * (t[i - 2] if i >= 2 else 0.0)
            for i in range(n)
        ]
    )
    z = (np.arange(n) % 3).astype(np.float64) - 1.0
    graph = antecedent.graph.TemporalCpdag.from_lagged_edges(
        ["t", "y", "z"],
        [("t", 1, "y", 0), ("t", 2, "y", 0)],
        [("z", 1, "t", 1)],
    )
    query = antecedent.InterventionResponse(
        "y",
        intervention=Sequence([Set("t", 1.0), Set("t", 1.0)]),
        horizons=[1, 2],
        policy="pulse",
        treatment_lag=1,
    )
    result = require_success(
        antecedent.analyze(
            {"t": t, "y": y, "z": z},
            graph=graph,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=22),
        )
    )
    expected = np.asarray(
        dose["contract"]["intervention_paths"]["sequence_two_step_set_1"], dtype=float
    )
    if result.response is not None:
        values = np.asarray([row[0] for row in result.response.values], dtype=float)
    else:
        assert result.envelope is not None
        values = np.asarray([row[0] for row in result.envelope.lower], dtype=float)
    np.testing.assert_allclose(values, expected, atol=float(dose["tolerance"]["atol"]))

    soft = load_json(
        _ROOT / "assurance/verification/conformance" / "response" / "temporal_soft_mean_mechanisms" / "expected.json"
    )
    n = int(soft["generation"]["n"])
    t = 1.0 + np.sin(np.arange(n) * 1.719)
    z = 2.0 + np.cos(np.arange(n) * 0.813)
    y = (
        1.0
        + 2.0 * np.roll(t, 1)
        + 3.0 * np.roll(t, 2)
        + 4.0 * np.roll(z, 1)
        + 0.05 * np.sin(np.arange(n) * 0.419)
    )
    w = (np.arange(n) % 5).astype(np.float64) / 2.0 - 1.0
    soft_graph = antecedent.graph.TemporalCpdag.from_lagged_edges(
        ["t", "z", "y", "w"],
        [("t", 1, "y", 0), ("t", 2, "y", 0), ("z", 1, "y", 0)],
        [("w", 1, "t", 1)],
    )
    for family, params, case in (
        ("multiplicative", [2.0], soft["cases"][0]),
        ("truncated_shift", [3.0, 0.0, 2.0], soft["cases"][1]),
    ):
        result = require_success(
            antecedent.analyze(
                {"t": t, "z": z, "y": y, "w": w},
                graph=soft_graph,
                query=antecedent.InterventionResponse(
                    "y",
                    intervention=Soft("t", family, parameters=params),
                    horizons=[1],
                    policy="pulse",
                    treatment_lag=1,
                ),
                refute=False,
                inference=antecedent.Frequentist(bootstrap=0),
                execution=antecedent.Execution(seed=22),
            )
        )
        if result.response is not None:
            got = result.response.values[0][0]
        else:
            assert result.envelope is not None
            got = result.envelope.lower[0][0]
        assert got == pytest.approx(case["mean"], abs=float(soft["atol"]))
