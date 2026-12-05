"""Every entry-point parameter reaches the executed plan, or the call raises.

Each ``binding = "contract"`` row of ``release/python_products.toml`` names a
``contract_key``: a dotted path into the decoded contract of ``result.export()``.
Each row's test passes
a non-default value and reads it back through :func:`_bound`, which resolves the
row's own key, so a key that stops resolving or a value that stops binding fails
the test named for that parameter. ``execution_control`` rows observe the control
itself (callbacks called, cancellation honoured, draws retained).
"""

from __future__ import annotations

import inspect
import struct
import sys
import tomllib
import warnings
from dataclasses import replace
from typing import Any, get_type_hints

import antecedent as ant
import numpy as np
import pytest
from antecedent.discovery import PC, RPCMCI
from antecedent.errors import CausalCancelled, CausalUnsupportedError, ReviewRequired
from antecedent.inference import Bayesian, Frequentist
from antecedent.outcomes import require_success
from antecedent.population import CustomDistribution, PopulationRegistry, Treated

from _loaded_results import assert_loaded_outcome
from _repo_text import REPO_ROOT

ROOT = REPO_ROOT
PRODUCTS = tomllib.loads((ROOT / "release" / "python_products.toml").read_text(encoding="utf-8"))
ROWS = {row["name"]: row for row in PRODUCTS.get("parameter", [])}
GRAPH = [("z", "t"), ("z", "y"), ("t", "y")]
_ABSENT = object()


def _data(n: int = 200, seed: int = 5) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    y = 1.0 * t + 0.36 * t * (t > 0.5) + z + rng.normal(scale=0.2, size=n)
    return {"t": t, "y": y, "z": z}


def _declared(kwargs: dict[str, Any]) -> None:
    """Move the budget, tier and execution controls under test into their typed declarations."""
    bootstrap = kwargs.pop("bootstrap", 0)
    latency = kwargs.pop("latency", None)
    inference = kwargs.pop("inference", None)
    if inference is None:
        inference = Frequentist(bootstrap=bootstrap, profile=latency)
    elif latency is not None:
        inference = replace(inference, profile=latency)
    if isinstance(inference, Frequentist) and inference.bootstrap is None and bootstrap is not None:
        inference = replace(inference, bootstrap=bootstrap)
    kwargs["inference"] = inference
    controls = {
        name: kwargs.pop(name)
        for name in ("seed", "threads", "cancel", "on_progress", "on_stage")
        if name in kwargs
    }
    if controls:
        kwargs["execution"] = ant.Execution(**controls)


def _analyze(**kwargs: Any):
    kwargs.setdefault("graph", GRAPH)
    kwargs.setdefault("query", ant.AverageEffect("t", "y"))
    kwargs.setdefault("refute", "none")
    data = kwargs.pop("data", None)
    _declared(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return require_success(ant.analyze(_data() if data is None else data, **kwargs))


def _contract(result: Any) -> dict[str, Any]:
    loaded = require_success(ant.load(bytes(result.export())))
    # Refutation or validation reports leave the load recognized but withheld; the decoded
    # contract still names the executed plan either way.
    assert_loaded_outcome(loaded)
    return loaded.decoded_artifact.to_dict()["contract"]


def _resolve(contract: dict[str, Any], key: str) -> Any:
    current: Any = contract
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return _ABSENT
        current = current[part]
    return current


def _bound(result: Any, name: str) -> Any:
    """The value at parameter ``name``'s ``contract_key`` in ``result``'s exported contract."""
    row = ROWS[name]
    assert row["binding"] == "contract", row
    value = _resolve(_contract(result), row["contract_key"])
    if value is _ABSENT:
        pytest.fail(f"{name}: contract_key {row['contract_key']!r} does not resolve")
    return value


def _bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", value))[0]


# --- the table itself ------------------------------------------------------------------


def test_parameter_rows_exist():
    assert {"cancel", "threads", "data", "query"} <= set(ROWS)


def test_every_signature_parameter_has_a_row():
    for key in inspect.signature(ant.prepare).parameters:
        assert key in ROWS, key
    assert inspect.signature(ant.analyze).parameters == inspect.signature(ant.prepare).parameters
    from antecedent.external_learners import Learners, OriginScopedLearners

    for entry in (ant.prepare, ant.analyze):
        assert get_type_hints(entry)["learners"] == Learners | OriginScopedLearners | None


def test_declared_learners_reach_the_fold_receipts():
    from test_external_learners import _binary_study

    data, graph, learners = _binary_study()
    declarations = dict(graph=graph, query=ant.AverageEffect("t", "y"), learners=learners)
    staged = require_success(ant.estimate(ant.prepare(data, **declarations)))
    one_shot = require_success(ant.analyze(data, inference=ant.Frequentist(), **declarations))
    assert one_shot.estimate.method == staged.estimate.method == "partially_linear"
    assert one_shot.effect == staged.effect
    receipts = one_shot.provenance["fold_receipts"]
    assert receipts
    for one, other in zip(receipts, staged.provenance["fold_receipts"], strict=True):
        fold, fit, prediction = one
        staged_fold, staged_fit, staged_prediction = other
        assert fold == staged_fold
        assert fit.host_artifact and fit.host_artifact == staged_fit.host_artifact
        assert prediction.provenance == staged_prediction.provenance
        np.testing.assert_array_equal(prediction.estimate, staged_prediction.estimate)


def test_every_row_names_a_test_that_reads_its_binding():
    import test_route_options_reach_rust

    modules = {
        "python/tests/test_parameter_bindings.py": sys.modules[__name__],
        "python/tests/test_route_options_reach_rust.py": test_route_options_reach_rust,
    }
    for name, row in ROWS.items():
        path, _, test_name = row["test"].partition("::")
        assert path in modules, row
        fn = getattr(modules[path], test_name, None)
        assert callable(fn), f"{name}: {test_name} is not defined"
        if row["binding"] == "contract":
            source = inspect.getsource(fn)
            assert "_bound(" in source and f'"{name}"' in source, (
                f"{name}: {test_name} must read its value through _bound(result, {name!r})"
            )


# --- contract bindings --------------------------------------------------------------------


def test_data_reaches_plan():
    small = _analyze(data=_data(n=150))
    large = _analyze(data=_data(n=220, seed=6))
    assert _bound(small, "data")["row_count"] == 150
    assert _bound(large, "data")["row_count"] == 220
    assert small.inspect().data_snapshot_id != large.inspect().data_snapshot_id


def test_query_reaches_plan():
    forward = _bound(_analyze(), "query")
    assert forward["average_effect"]["treatment"] == 0
    assert forward["average_effect"]["outcome"] == 1
    reverse = _bound(
        _analyze(graph=[("z", "t"), ("z", "y"), ("y", "t")], query=ant.AverageEffect("y", "t")),
        "query",
    )
    assert reverse["average_effect"]["treatment"] == 1
    assert reverse["average_effect"]["outcome"] == 0
    # The query owns its target population; there is no second spelling on the entry points.
    treated = _bound(
        _analyze(query=ant.AverageEffect("t", "y", target_population=Treated()), estimator="aipw"),
        "query",
    )
    assert treated["average_effect"]["target_population"] == "treated"
    assert forward["average_effect"]["target_population"] == "all_observed"
    assert "target_population" not in inspect.signature(ant.prepare).parameters


def test_graph_reaches_plan():
    graph = _bound(_analyze(), "graph")
    edges = {tuple(edge) for edge in graph["dag"]["edges"]}
    # schema order t=0, y=1, z=2
    assert edges == {(2, 0), (2, 1), (0, 1)}


def test_discovery_reaches_plan():
    data = _data(n=300)
    structure = ant.discovery.discover(data, method=PC(), accept_discovered=True)
    result = _analyze(data=data, graph=structure)
    assert _bound(result, "discovery") == PC().run(data).algorithm_id


def test_accept_discovered_reaches_plan():
    """`False` declines auto-acceptance: a review with anything pending refuses.

    PC's undirected marks are the CPDAG class, not pending review, so the flag
    can only be observed where the review artifact really has something to
    accept — FCI's circle marks do.
    """
    from antecedent.discovery import FCI

    data = _data(n=300)
    structure = ant.discovery.discover(data, method=PC(), accept_discovered=True)
    accepted = _analyze(data=data, graph=structure)
    assert _bound(accepted, "accept_discovered") == "accepted"
    with pytest.raises(ReviewRequired, match="static PAG review incomplete"):
        ant.discovery.discover(
            data,
            method=FCI(alpha=0.2, fdr=False),
            accept_discovered=False,
        )


def test_identifier_reaches_plan():
    assert _bound(_analyze(identifier="backdoor.adjustment"), "identifier") == "backdoor.adjustment"


def test_estimator_reaches_plan():
    aipw = _bound(_analyze(estimator="aipw"), "estimator")
    linear = _bound(_analyze(estimator="linear.adjustment.ate"), "estimator")
    assert "aipw" in str(aipw)
    assert aipw != linear


def test_estimator_config_reaches_plan():
    hc1 = _analyze(estimator="linear.adjustment.ate", estimator_config={"se_kind": "hc1"})
    hc3 = _analyze(estimator="linear.adjustment.ate", estimator_config={"se_kind": "hc3"})
    assert _bound(hc1, "estimator_config") != _bound(hc3, "estimator_config")


def test_bootstrap_reaches_plan():
    assert _bound(_analyze(bootstrap=11), "bootstrap") == 11
    with_config = _analyze(
        bootstrap=11, estimator="linear.adjustment.ate", estimator_config={"se_kind": "hc1"}
    )
    assert _bound(with_config, "bootstrap") == 11
    assert with_config.performance.bootstrap_requested == 11


def test_inference_reaches_plan():
    assert _bound(_analyze(inference=Frequentist()), "inference") == "frequentist"
    assert _bound(_analyze(inference=Bayesian(n_draws=32)), "inference") == "bayesian"


def test_refute_reaches_plan():
    assert _bound(_analyze(refute="none"), "refute") is None
    assert _bound(_analyze(refute="placebo", bootstrap=11), "refute")


def test_validators_reaches_plan():
    def always_pass(*, ate, **_kwargs):
        return {"passed": True, "refuted_ate": ate, "comparison": 0.0}

    def always_fail(*, ate, **_kwargs):
        return {"passed": False, "refuted_ate": ate, "comparison": 1.0}

    passing = _analyze(validators=[always_pass])
    failing = _analyze(validators=[always_fail])
    attested = _bound(passing, "validators")
    assert attested, "a custom validator result must be attested in the claim"
    assert _bound(failing, "validators") != attested
    assert passing.claim_id != failing.claim_id != _analyze().claim_id


def _temporal_class(**kwargs: Any):
    from test_temporal_class_bayesian_envelope import _PIN, _cpdag, _pulse, _series

    kwargs.setdefault("inference", Bayesian(n_draws=32, backend="conjugate"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return require_success(
            ant.analyze(
                _series(_PIN),
                graph=_cpdag(),
                query=_pulse(_PIN),
                refute=False,
                execution=ant.Execution(seed=7),
                **kwargs,
            )
        )


def test_class_prior_reaches_plan():
    enumeration = _temporal_class()
    prior = _temporal_class(class_prior=ant.ClassPrior.from_ordered([0.9, 0.1]))
    assert prior.structural_weight_basis == "caller_supplied_class_prior"
    assert _bound(prior, "class_prior") != _bound(enumeration, "class_prior")


def test_max_completions_reaches_plan():
    prior = ant.ClassPrior.from_ordered([1.0])
    capped = _temporal_class(class_prior=prior, max_completions=1)
    full = _temporal_class(class_prior=ant.ClassPrior.from_ordered([0.5, 0.5]), max_completions=2)
    assert _bound(capped, "max_completions") != _bound(full, "max_completions")


def test_participant_reaches_plan():
    """Participant labels bind to the data snapshot by label text and by row assignment."""
    data = _data(n=120)
    first = {**data, "pid": [f"p{i // 2}" for i in range(120)]}
    renamed = {**data, "pid": [f"q{i // 2}" for i in range(120)]}
    regrouped = {**data, "pid": [f"p{i // 3}" for i in range(120)]}
    bound = _bound(_analyze(data=first, participant="pid"), "participant")
    assert bound["rows"] == 120
    assert bound != _bound(_analyze(data=renamed, participant="pid"), "participant")
    assert bound != _bound(_analyze(data=regrouped, participant="pid"), "participant")
    assert bound == _bound(_analyze(data=first, participant="pid"), "participant")
    # Without participants the snapshot carries none: earlier identities are unchanged.
    plain = _contract(_analyze(data=first))
    assert _resolve(plain, "data_snapshot.participants") is _ABSENT


def test_missing_reaches_plan():
    """A policy that differs from the route's default binds to the data snapshot."""
    explicit = _bound(_analyze(missing="error"), "missing")
    assert explicit == {"policy": "error", "covariates": []}
    # The adjustment route's own default is complete case: declaring it changes nothing, so
    # the snapshot carries none and earlier identities are unchanged.
    for plain in (_analyze(), _analyze(missing="complete_case")):
        assert _resolve(_contract(plain), "data_snapshot.missing") is _ABSENT


def test_sampling_design_reaches_plan():
    """A declared sampling design binds to the data snapshot; an undeclared study carries none."""
    declared = _analyze(sampling_design="independent_subject_trajectories")
    assert _bound(declared, "sampling_design") == "independent_subject_trajectories"
    assert _resolve(_contract(_analyze()), "data_snapshot.sampling_design") is _ABSENT


def test_latency_reaches_plan():
    """A tier sets the omitted budgets; the bound inference differs between tiers."""
    interactive = _analyze(bootstrap=None, refute=None, latency="interactive")
    report = _analyze(bootstrap=None, refute=None, latency="report")
    assert interactive.performance.latency_mode == "interactive"
    assert (
        _bound(interactive, "latency")["bootstrap_replicates"]
        != _bound(report, "latency")["bootstrap_replicates"]
    )


def test_regimes_reaches_plan():
    from test_analyze_discovery import _lag1_series

    data = _lag1_series(n=160)
    regimes = [0] * len(data["x"])
    query = ant.PulseEffect("x", "y", treatment_lag=1, horizon_steps=1, active_level=1.0)
    config = RPCMCI(max_lag=1, alpha=0.2, fdr=False)
    structure = ant.discovery.discover(data, method=config, regimes=regimes, accept_discovered=True)
    result = _analyze(data=data, graph=structure, query=query)
    assert config.run(data, regimes=regimes).n_regimes == 1
    assert _bound(result, "regimes") == config.algorithm_id


def test_population_registry_reaches_plan():
    data = _data(n=240)
    registry = PopulationRegistry()
    weights = [0.5] * 120 + [1.0] * 120
    registry.insert_distribution(7, weights)
    result = _analyze(
        data=data,
        query=ant.AverageEffect("t", "y", target_population=CustomDistribution(7)),
        population_registry=registry,
        estimator="propensity.weighting",
    )
    target = _bound(result, "population_registry")
    assert "7" in str(target["average_effect"]["target_population"])


def test_return_posterior_artifact_reaches_plan():
    # The posterior artifact is no longer a preparation flag: it is selected from the
    # executed result, and ordinary execution carries only the posterior summary.
    summary = _analyze(inference=Bayesian(n_draws=32))
    assert summary.posterior is not None and summary.posterior.artifact is None
    exported = summary.export(quantity="posterior")
    decoded = ant.inference.decode_posterior_artifact(bytes(exported))
    assert decoded.n_draws == 32
    assert len(decoded.draws) == 32 * len(decoded.quantity_names)


def test_data_diagnostics_reaches_plan():
    def study(**kwargs):
        return ant.prepare(
            _data(),
            graph=GRAPH,
            query=ant.AverageEffect("t", "y"),
            refute="none",
            inference=Frequentist(bootstrap=0),
            **kwargs,
        )

    def duplicate_rows(prepared):
        (check,) = (c for c in prepared.data_diagnostics.checks if c.code == "data.duplicate_rows")
        return check.status

    assert duplicate_rows(study()) == "evaluated"
    assert study(data_diagnostics=False).data_diagnostics is None
    custom = study(data_diagnostics=ant.DataDiagnostics(skewness=3.0, duplicate_rows=False))
    assert duplicate_rows(custom) == "not_evaluated"


def test_running_variable_reaches_plan():
    data = _rd_data()
    assert _bound(_rd(data), "running_variable") == 0
    assert _bound(_rd(data, running_variable="r2"), "running_variable") == 3


def test_cutoff_reaches_plan():
    data = _rd_data()
    assert _bound(_rd(data, cutoff=0.25), "cutoff") == _bits(0.25)


def test_bandwidth_reaches_plan():
    data = _rd_data()
    assert _bound(_rd(data, bandwidth=0.8), "bandwidth") == _bits(0.8)
    assert _bound(_rd(data, bandwidth=1.2), "bandwidth") == _bits(1.2)


def _rd_data(n: int = 400) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(9)
    r = rng.normal(size=n)
    t = (r >= 0).astype(float)
    y = 0.5 * r + 2.0 * t + rng.normal(scale=0.3, size=n)
    return {"r": r, "t": t, "y": y, "r2": r + 0.01 * rng.normal(size=n)}


def _rd(data: dict[str, np.ndarray], **kwargs: Any):
    rv = kwargs.pop("running_variable", "r")
    cutoff = kwargs.pop("cutoff", 0.0)
    bandwidth = kwargs.pop("bandwidth", 1.2)
    # A sharp design's treatment column is that design's threshold rule.
    data = {**data, "t": (data[rv] >= cutoff).astype(float)}
    return _analyze(
        data=data,
        graph=None,
        query=ant.quasi.SharpRegressionDiscontinuity("y", "t", rv, cutoff, bandwidth),
        **kwargs,
    )


def test_seed_reaches_plan():
    assert _bound(_analyze(seed=3), "seed") == 3
    assert _analyze(seed=3).claim_id != _analyze(seed=4).claim_id


def test_threads_reaches_plan():
    assert _bound(_analyze(threads=2), "threads") == 2


def test_unit_key_reaches_plan():
    # The unit key declares the identifier space a decision judges shared evidence in; it is
    # read only by the static ResponseCurve route a decision joins, and refused elsewhere.
    with pytest.raises(CausalUnsupportedError) as refused:
        _analyze(unit_key=ant.UnitKey("z", "fixture_units"))
    assert refused.value.reason_code == "option_not_applicable"


# --- execution controls -----------------------------------------------------------------------


def test_cancel_reaches_plan():
    from antecedent.state import CancellationToken

    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelled, match="cancelled during"):
        _analyze(bootstrap=199, cancel=token)


def test_on_progress_reaches_plan():
    seen: list[tuple[float, str]] = []
    _analyze(bootstrap=40, on_progress=lambda fraction, stage: seen.append((fraction, stage)))
    assert seen, "on_progress was never called"


def test_on_stage_reaches_plan():
    stages: list[str] = []
    _analyze(bootstrap=40, on_stage=lambda stage, _payload: stages.append(stage))
    assert stages[:2] == ["identify", "estimate_point"]


def _bow_fixture():
    bow = ant.Admg.from_edges(["t", "y"], [("t", "y")], [("t", "y")])
    rng = np.random.default_rng(2003140)
    return {"t": rng.normal(size=300), "y": rng.normal(size=300)}, bow


def test_on_refusal_reaches_workflow():
    from antecedent.errors import EffectNotIdentified

    data, bow = _bow_fixture()
    with pytest.raises(EffectNotIdentified):
        require_success(ant.analyze(data, graph=bow, query=ant.AverageEffect("t", "y")))
    with pytest.raises(EffectNotIdentified):
        require_success(
            ant.analyze(data, graph=bow, query=ant.AverageEffect("t", "y"), on_refusal="refuse")
        )
    outcome = ant.analyze(data, graph=bow, query=ant.AverageEffect("t", "y"), on_refusal="describe")
    # A described refusal keeps the causal refusal and adds a separate associational description.
    assert outcome.refusal is not None and outcome.associational is not None
    with pytest.raises(EffectNotIdentified):
        require_success(outcome)
    with pytest.raises(ValueError, match="on_refusal"):
        require_success(
            ant.analyze(data, graph=bow, query=ant.AverageEffect("t", "y"), on_refusal="substitute")
        )


def test_evidence_candidates_reach_the_plan():
    from antecedent import repair
    from antecedent.errors import CausalUnsupportedError

    data, bow = _bow_fixture()
    trial = repair.StudyCandidate.experiment(
        "randomized trial",
        population="study",
        interventions=["t"],
        measured=["y"],
        cost=9,
        sample_size=100,
        recruitment="consecutive recruitment",
        timing="baseline",
        unit="patient",
        cost_unit="usd",
        sample_budget=100,
        feasible=True,
    )
    outcome = ant.analyze(
        data,
        graph=bow,
        query=ant.AverageEffect("t", "y"),
        on_refusal="describe",
        evidence_candidates=[trial],
    )
    plan = outcome.evidence_plan.plan
    assert plan is not None and plan.best is not None
    assert plan.best.labels == ("randomized trial",)
    with pytest.raises(CausalUnsupportedError):
        require_success(
            ant.analyze(
                data, graph=bow, query=ant.AverageEffect("t", "y"), evidence_candidates=[trial]
            )
        )


def _transport_query():
    from antecedent import transport

    graph = ant.Admg.from_edges(["x", "y"], [("x", "y")])
    evidence = transport.Evidence(
        source=transport.Source(
            "source", kind="experimental", interventions=["x"], sampling="independent"
        ),
        target_sampling="representative_sample",
    )
    data = transport.StatisticalTransportData(
        samples=(
            transport.RegimeSample(
                "source",
                "source",
                "v1",
                {"y": [0.0] * 50 + [1.0] * 50},
                interventions=(("x", 0.0),),
            ),
            transport.RegimeSample(
                "source",
                "source",
                "v1",
                {"y": [0.0] * 20 + [1.0] * 80},
                interventions=(("x", 1.0),),
            ),
        )
    )
    query = transport.Transport(ant.AverageEffect("x", "y"), target="target", evidence=evidence)
    return graph, data, query


def test_provider_reaches_plan():
    """Applies only to transport.Transport: prepare_transport rejects it elsewhere
    (see the reason on the ``provider`` row of release/python_products.toml)."""
    from antecedent import transport

    graph, data, query = _transport_query()
    default = require_success(ant.analyze(data, query=query, graph=graph))
    learned = require_success(
        ant.analyze(data, query=query, graph=graph, provider=transport.LearnedCategorical())
    )
    assert default.transport.provider == "empirical_table"
    assert learned.transport.provider == "learned_categorical"
    assert default.estimate.estimator_id != learned.estimate.estimator_id


def test_execution_cancellation_reaches_transport_plan():
    """Transport cancellation is owned by the same reusable Execution policy."""
    from antecedent.state import CancellationToken

    graph, data, query = _transport_query()
    token = CancellationToken()
    token.cancel()
    with pytest.raises(ant.errors.CausalCancelledError, match="cancelled"):
        require_success(
            ant.analyze(data, query=query, graph=graph, execution=ant.Execution(cancel=token))
        )


def _response_with_coordinates(**metadata):
    rng = np.random.default_rng(411)
    a = rng.normal(size=160)
    data = {"a": a, "y": 2.0 * a + rng.normal(scale=0.1, size=160)}
    return require_success(
        ant.analyze(
            data,
            query=ant.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
            graph=[("a", "y")],
            inference=ant.Frequentist(bootstrap=0),
            refute="none",
            **metadata,
        )
    )


def test_outcome_units_reaches_plan():
    base = _response_with_coordinates(outcome_units="kg")
    declared = _response_with_coordinates(outcome_units="lb")
    assert _bound(base, "outcome_units") != _bound(declared, "outcome_units")
    assert {quantity.units for quantity in declared.quantities} == {"lb"}
    np.testing.assert_array_equal(base.response.values, declared.response.values)
    assert base.program_id == declared.program_id


def test_quantity_population_reaches_plan():
    base = _response_with_coordinates(outcome_units="kg")
    declared = _response_with_coordinates(outcome_units="kg", quantity_population="clinic")
    assert _bound(base, "quantity_population") != _bound(declared, "quantity_population")
    assert {quantity.population_id for quantity in declared.quantities} == {"clinic"}
    np.testing.assert_array_equal(base.response.values, declared.response.values)
    assert base.program_id == declared.program_id


def test_quantity_transform_reaches_plan():
    base = _response_with_coordinates(outcome_units="kg")
    declared = _response_with_coordinates(outcome_units="kg", quantity_transform="log")
    assert _bound(base, "quantity_transform") != _bound(declared, "quantity_transform")
    assert {quantity.transform_id for quantity in declared.quantities} == {"log"}
    np.testing.assert_array_equal(base.response.values, declared.response.values)
    assert base.program_id == declared.program_id


def test_retain_joint_horizons_reaches_plan():
    from antecedent.external import ExternalRefusal
    from antecedent.horizon_composition import JointHorizonDraws

    rng = np.random.default_rng(11)
    x, y = np.zeros(300), np.zeros(300)
    for t in range(2, 300):
        x[t] = 0.3 + 0.2 * x[t - 1] + 0.3 * rng.standard_normal()
        y[t] = 1.0 + 2.0 * x[t - 1] + 3.0 * x[t - 2] + 0.5 * rng.standard_normal()
    data = {"x": x, "y": y}
    query = ant.ResponseCurve(
        "x", "y", grid=[0.0, 1.0], horizons=[1, 2], policy="pulse", treatment_lag=1
    )

    def prepared(**kwargs):
        return ant.prepare(
            data,
            graph=[("x", 1, "y", 0), ("x", 2, "y", 0)],
            query=query,
            refute=False,
            inference=Frequentist(bootstrap=60),
            execution=ant.Execution(seed=21),
            **kwargs,
        )

    kept = require_success(ant.estimate(prepared(retain_joint_horizons=True)))
    dropped = require_success(ant.estimate(prepared()))
    assert isinstance(kept.horizon_draws(0), JointHorizonDraws)
    with pytest.raises(ExternalRefusal):
        dropped.horizon_draws(0)
    # The option is part of the prepared program, so it binds the claim; the surface is unchanged.
    assert kept.claim_id != dropped.claim_id
    np.testing.assert_array_equal(kept.response.values, dropped.response.values)


def test_dose_units_reaches_plan():
    from antecedent import decision
    from antecedent.errors import CausalValueError

    mg = _response_with_coordinates(outcome_units="kg", dose_units="mg")
    grams = _response_with_coordinates(outcome_units="kg", dose_units="g")
    assert mg.program_binding.dose_units == "mg"
    assert grams.program_binding.dose_units == "g"
    assert mg.program_binding.identity != grams.program_binding.identity
    np.testing.assert_array_equal(mg.response.values, grams.response.values)
    assert mg.program_id == grams.program_id
    assert mg.claim_id == grams.claim_id
    low, _, high = mg.quantities
    contract = decision.Contract(
        (
            decision.Action("low", (low,), decision.x(0)),
            decision.Action("high", (high,), decision.x(0)),
        ),
        "kg",
        decision.Criterion.expected_utility(),
        "target",
    )
    assert (
        require_success(contract.evaluate(mg)).selected
        == require_success(contract.evaluate(grams)).selected
        == ("high",)
    )
    with pytest.raises(CausalValueError, match="requires outcome_units"):
        _response_with_coordinates(dose_units="mg")
    with pytest.raises(CausalValueError, match="static ResponseCurve"):
        _analyze(outcome_units="kg", dose_units="mg")


def test_loaded_scalar_result_has_no_implicit_empirical_msm_authority():
    from antecedent.errors import CausalTypeError

    live = _analyze()
    loaded = require_success(ant.load(bytes(live.export())))
    with pytest.raises(CausalTypeError, match="AverageEffect analysis result"):
        loaded.msm_sensitivity(data=_data(), lambda_max=2.0)


# --- measured exposure and pooled imputations ----------------------------------------------


def _measured(declaration_rates=(0.85, 0.9), **kwargs):
    from antecedent import exposure_measurement as em
    from antecedent import measurement_exposure as mx
    from antecedent.measurement_models import BinaryRates

    rng = np.random.default_rng(3)
    z = rng.normal(size=600)
    x = (rng.random(600) < 1 / (1 + np.exp(-0.3 * z))).astype(float)
    y = 1.0 + 2.0 * x + 0.5 * z + rng.normal(size=600)
    se, sp = declaration_rates
    w = np.where(x == 1, rng.random(600) < se, rng.random(600) >= sp).astype(float)
    declaration = em.MisclassifiedExposure(
        "x", mx.ExposureError.shared(BinaryRates(se, sp)), covariates=("z",)
    )
    outcome = ant.analyze(
        {"x": w, "y": y, "z": z},
        graph=[("z", "x"), ("z", "y"), ("x", "y")],
        query=ant.AverageEffect(treatment="x", outcome="y"),
        measurement=declaration,
        execution=ant.Execution(seed=3),
        **kwargs,
    )
    return declaration, require_success(outcome)


def test_measurement_reaches_plan():
    from antecedent import exposure_measurement as em

    declaration, measured = _measured()
    other, other_measured = _measured((0.8, 0.95))
    assert isinstance(measured, em.MeasuredAnalysis)
    assert measured.measurement is declaration
    identity = measured.identities["declaration_identity"]
    assert identity != other_measured.identities["declaration_identity"]
    assert other_measured.measurement is other


def test_measurement_draws_reaches_plan():
    _, few = _measured(measurement_draws=4)
    _, many = _measured(measurement_draws=9)
    assert len(few.analyses) == 4 and few.exposure.draw_count == 4
    assert len(many.analyses) == 9 and many.exposure.draw_count == 9


def test_imputations_reaches_plan():
    from antecedent.discovery import ExactDagPosterior

    tables = [_data(n=150, seed=seed) for seed in (1, 2, 3)]
    outcome = ant.analyze(
        tables[0],
        discovery=ExactDagPosterior(),
        imputations=tables,
        query=ant.AverageEffect(treatment="t", outcome="y"),
        inference=Bayesian(backend="conjugate", n_draws=64),
        refute=False,
        execution=ant.Execution(seed=1),
    )
    require_success(outcome)
    pooled = outcome.study._declarations["discovery"]
    assert pooled.algorithm.startswith("pooled_imputations")
    single = ant.prepare(
        tables[0],
        discovery=ExactDagPosterior(),
        query=ant.AverageEffect(treatment="t", outcome="y"),
        inference=Bayesian(backend="conjugate", n_draws=64),
        refute=False,
        execution=ant.Execution(seed=1),
    )
    assert not str(single._declarations["discovery"].algorithm).startswith("pooled_imputations")
