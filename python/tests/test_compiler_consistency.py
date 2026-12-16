"""The compiler surface says the same thing everywhere it is read.

- An estimator never runs under an inference mode it does not implement; the
  request is refused with a registered code instead of executing the other mode
  under the requested support coordinate.
- A refusal reaching Python carries a registered reason code.
- A not-identified question is a typed refusal carrying its identification
  outcome.
- A study's cheap preflight reports no program identity it has not compiled.
- A live report and the report of its loaded export agree: one ``contract``
  shape, and the same identification, validation and unit-effect evidence.
- Sharp RD's contract names its per-execution identification.
- A retarget preview reports the refusal the retarget raises.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from typing import Any

import antecedent as ant
import numpy as np
import pytest
from antecedent import _native
from antecedent import _reason_details as reason_details
from antecedent.ids import Estimator
from antecedent.outcomes import require_success

from _loaded_results import assert_refutation_replay_withheld

REGISTERED = frozenset(_native.runtime_refusal_codes())
GRAPH = [("z", "treatment"), ("z", "outcome"), ("treatment", "outcome")]


def _static(seed: int, n: int = 600) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    y = 1.5 * t + z + rng.normal(size=n)
    return {"z": z, "treatment": t, "outcome": y}


def _binary_outcome(seed: int, n: int = 600) -> dict[str, np.ndarray]:
    data = _static(seed, n)
    data["outcome"] = (data["outcome"] > np.median(data["outcome"])).astype(float)
    return data


def _rd(seed: int, n: int = 2000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    t = (x >= 0).astype(float)
    return {"x": x, "t": t, "y": 2 * t + x + 0.5 * rng.normal(size=n)}


RD_GRAPH = [("x", "t"), ("x", "y"), ("t", "y")]


def _cpdag() -> Any:
    return ant.Cpdag.from_directed_undirected(
        ["z", "treatment", "outcome"],
        [("z", "treatment"), ("z", "outcome")],
        [("treatment", "outcome")],
    )


def _admg() -> Any:
    return ant.Admg.from_edges(["z", "treatment", "outcome"], GRAPH, [])


def _iv(seed: int, n: int = 800) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z, u = rng.normal(size=n), rng.normal(size=n)
    t = (0.8 * z + 0.5 * u + 0.3 * rng.normal(size=n) > 0).astype(float)
    return {"t": t, "y": 1.5 * t + u + 0.3 * rng.normal(size=n), "z": z}


def _binary_iv(seed: int, n: int = 1_200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = (rng.uniform(size=n) < 0.5).astype(float)
    u = rng.normal(size=n)
    t = (1.6 * z + 0.4 * u + 0.2 * rng.normal(size=n) > 0.9).astype(float)
    return {"t": t, "y": 1.5 * t + u + 0.2 * rng.normal(size=n), "z": z}


def _frontdoor(seed: int, n: int = 800) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = (rng.uniform(size=n) < 0.5).astype(float)
    m = t + 0.4 * rng.normal(size=n)
    return {"t": t, "m": m, "y": m + 0.4 * rng.normal(size=n)}


def _assert_sealed_estimator(accepted: Any) -> None:
    """A checked estimator operation replays from its retained inputs."""
    assert accepted["replayed"] == "true"
    assert accepted["not_replayable"] == ""


# (data, prepare kwargs, (expected effect, tolerance), (column, amount, column it scales) added to
# the outcome on refresh, (change in the refreshed effect, tolerance), sealed replay)
PREPARED_REFRESH_CASES = [
    pytest.param(
        lambda: _static(27, 512),
        {
            "graph": GRAPH,
            "query": ant.AverageEffect("treatment", "outcome"),
            "estimator": "aipw",
        },
        (1.5, 0.3),
        ("outcome", 0.75, "treatment"),
        (0.75, 0.05),
        False,
        id="aipw",
    ),
    pytest.param(
        lambda: _frontdoor(31),
        {
            "graph": [("t", "m"), ("m", "y")],
            "query": ant.AverageEffect("t", "y"),
            "identifier": "frontdoor",
            "estimator": "frontdoor.linear_two_stage",
        },
        (1.0, 0.15),
        ("y", 0.4, None),
        (0.0, 1e-10),
        True,
        id="frontdoor",
    ),
    *(
        pytest.param(
            lambda: _binary_iv(41),
            {
                "graph": [("z", "t"), ("t", "y")],
                "query": ant.AverageEffect("t", "y"),
                "identifier": "iv",
                "estimator": estimator,
            },
            (1.5, 0.35),
            ("y", 0.5, None),
            (0.0, 1e-10),
            True,
            id=estimator,
        )
        for estimator in ("iv.wald", "iv.2sls")
    ),
]


@pytest.mark.parametrize(
    ("make_data", "options", "expected", "shift", "refreshed_change", "sealed"),
    PREPARED_REFRESH_CASES,
)
def test_prepared_refresh_and_independent_artifact_consumption(
    make_data: Callable[[], Any],
    options: dict[str, Any],
    expected: tuple[float, float],
    shift: tuple[str, float, str | None],
    refreshed_change: tuple[float, float],
    sealed: bool,
) -> None:
    """Checked estimators retain their identity and row binding across Python refreshes."""
    data = make_data()
    prepared = ant.prepare(data, refute="none", inference=ant.Frequentist(bootstrap=0), **options)
    original = prepared.inspect()
    first = require_success(prepared.estimate())
    assert first.effect == pytest.approx(expected[0], abs=expected[1])
    accepted = ant.artifacts.accept(bytes(first.export()), replay=True)
    assert accepted["replayed"] == "true"
    if sealed:
        _assert_sealed_estimator(accepted)

    column, amount, scaled_by = shift
    shifted = data[column] + (amount * data[scaled_by] if scaled_by else amount)
    refreshed = require_success(prepared.rebind(data={**data, column: shifted}).estimate())
    assert prepared.inspect() == original
    assert refreshed.effect == pytest.approx(
        first.effect + refreshed_change[0], abs=refreshed_change[1]
    )
    accepted_refresh = ant.artifacts.accept(bytes(refreshed.export()), replay=True)
    assert accepted_refresh["replayed"] == "true"
    if sealed:
        _assert_sealed_estimator(accepted_refresh)
    assert accepted_refresh["program"] == accepted["program"]
    assert refreshed.data_snapshot_id != first.data_snapshot_id


# (name, data, graph, query, extra analyze kwargs)
ESTIMATOR_ROUTES: list[tuple[str, Callable[[], Any], Any, Any, dict[str, Any]]] = [
    ("dag", lambda: _static(1), GRAPH, ant.AverageEffect("treatment", "outcome"), {}),
    (
        "dag_binary",
        lambda: _binary_outcome(1),
        GRAPH,
        ant.AverageEffect("treatment", "outcome"),
        {},
    ),
    ("cpdag", lambda: _static(1), _cpdag(), ant.AverageEffect("treatment", "outcome"), {}),
    ("admg", lambda: _static(1), _admg(), ant.AverageEffect("treatment", "outcome"), {}),
    (
        "iv",
        lambda: _iv(1),
        [("z", "t"), ("t", "y")],
        ant.AverageEffect("t", "y"),
        {"identifier": "iv"},
    ),
    (
        "frontdoor",
        lambda: _frontdoor(1),
        [("t", "m"), ("m", "y")],
        ant.AverageEffect("t", "y"),
        {"identifier": "frontdoor"},
    ),
    (
        "rd",
        lambda: _rd(1),
        None,
        ant.quasi.SharpRegressionDiscontinuity("y", "t", "x", 0.0, 0.3),
        {},
    ),
    (
        "conditional",
        lambda: _static(1),
        GRAPH,
        ant.ConditionalEffect("treatment", "outcome", modifier="z"),
        {},
    ),
    (
        "mediation",
        lambda: {**_static(1), "m": _static(2)["z"]},
        GRAPH + [("treatment", "m"), ("m", "outcome")],
        ant.MediationEffect("treatment", "outcome", mediators=["m"]),
        {},
    ),
    ("counterfactual", lambda: _static(1), GRAPH, ant.Counterfactual("treatment", "outcome"), {}),
]


@pytest.mark.parametrize(
    "name, make, graph, query, extra", ESTIMATOR_ROUTES, ids=[r[0] for r in ESTIMATOR_ROUTES]
)
def test_no_estimator_runs_under_an_inference_mode_it_does_not_implement(
    name: str, make: Callable[[], Any], graph: Any, query: Any, extra: dict[str, Any]
) -> None:
    """Every estimator override × inference mode either refuses or runs the
    requested mode: a Bayesian request returns a posterior and a Frequentist
    request does not. ``estimator_inference_mismatch`` is the refusal when the
    estimator implements only the other mode."""
    data = make()
    silent: list[str] = []
    ran: list[str] = []
    mismatches = 0
    for estimator in [None, *(member.value for member in Estimator)]:
        for inference in (ant.Frequentist(), ant.Bayesian(n_draws=32)):
            bayesian = isinstance(inference, ant.Bayesian)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = require_success(
                        ant.analyze(
                            data,
                            graph=graph,
                            query=query,
                            inference=inference,
                            estimator=estimator,
                            refute="none",
                            execution=ant.Execution(seed=1),
                            **extra,
                        )
                    )
            except Exception as error:  # noqa: BLE001 - every refusal is acceptable here
                code = getattr(error, "reason_code", None)
                if code == "estimator_inference_mismatch":
                    mismatches += 1
                continue
            ran.append(f"{estimator} under {type(inference).__name__}")
            if (result.posterior is not None) != bayesian:
                silent.append(ran[-1])
    assert not silent, f"{name}: ran a different inference mode than requested: {silent}"
    # The route is exercised: at least one Frequentist execution ran.
    assert any(entry.endswith("Frequentist") for entry in ran), (name, ran)
    # (The "rd" route is a query that selects its own estimator and refuses
    # estimator= overrides with option_not_applicable, not estimator_inference_mismatch.)
    if name in ("dag", "dag_binary", "cpdag", "admg", "iv", "frontdoor"):
        assert mismatches > 0


def test_bayesian_request_with_a_frequentist_estimator_is_refused_by_code() -> None:
    for estimator in ("aipw", "linear.adjustment.ate", "propensity.weighting"):
        with pytest.raises(ant.errors.CausalUnsupportedError) as caught:
            require_success(
                ant.analyze(
                    _static(3),
                    graph=GRAPH,
                    query=ant.AverageEffect("treatment", "outcome"),
                    inference=ant.Bayesian(n_draws=32),
                    estimator=estimator,
                    refute="none",
                )
            )
        message = str(caught.value)
        if estimator == "propensity.weighting":
            # A propensity posterior is not an effect posterior, so the boundary names the
            # missing outcome law instead of the generic mismatch.
            assert caught.value.reason_code == "route_not_supported"
            assert reason_details.penalized_propensity.EFFECT_POSTERIOR in message
        else:
            assert caught.value.reason_code == "estimator_inference_mismatch"
            # Nothing is lost: the estimator still runs under the inference it implements.
        frequentist = require_success(
            ant.analyze(
                _static(3),
                graph=GRAPH,
                query=ant.AverageEffect("treatment", "outcome"),
                estimator=estimator,
                refute="none",
            )
        )
        assert frequentist.answer.kind == "point"
    with pytest.raises(ant.errors.CausalUnsupportedError) as caught:
        ant.prepare(
            _static(3),
            graph=GRAPH,
            query=ant.AverageEffect("treatment", "outcome"),
            estimator="bayesian.gcomp",
        )
    assert caught.value.reason_code == "estimator_inference_mismatch"


# --- reason codes on refusals ------------------------------------------------------


def _refusals() -> list[tuple[str, Callable[[], Any]]]:
    data = _static(0, 400)
    n = len(data["z"])
    query = ant.AverageEffect("treatment", "outcome")
    linear = ant.prepare(data, graph=GRAPH, query=query)
    return [
        (
            "ResponseCurve refute=full",
            lambda: require_success(
                ant.analyze(
                    data,
                    graph=GRAPH,
                    query=ant.ResponseCurve("z", "outcome", grid=[0.0, 1.0]),
                    refute="full",
                )
            ),
        ),
        (
            "unknown estimator",
            lambda: require_success(ant.analyze(data, graph=GRAPH, query=query, estimator="bogus")),
        ),
        (
            "sharp RD estimator off route",
            lambda: require_success(
                ant.analyze(data, graph=GRAPH, query=query, estimator="rd.sharp")
            ),
        ),
        (
            "regimes without RPCMCI",
            lambda: require_success(ant.analyze(data, graph=GRAPH, query=query, regimes=[0] * n)),
        ),
        (
            "unknown variable",
            lambda: require_success(
                ant.analyze(data, graph=GRAPH, query=ant.AverageEffect("treatment", "zz"))
            ),
        ),
        (
            "graph cycle",
            lambda: require_success(
                ant.analyze(data, graph=GRAPH + [("outcome", "z")], query=query)
            ),
        ),
        (
            "unknown keyword",
            lambda: require_success(ant.analyze(data, graph=GRAPH, query=query, estimater="aipw")),
        ),
        (
            "refute=True",
            lambda: require_success(ant.analyze(data, graph=GRAPH, query=query, refute=True)),
        ),
        (
            "Pulse on static edges",
            lambda: require_success(
                ant.analyze(
                    data,
                    graph=GRAPH,
                    query=ant.PulseEffect("treatment", "outcome", horizon_steps=1),
                )
            ),
        ),
        (
            "retarget on Bayesian",
            lambda: require_success(
                ant.prepare(
                    data, graph=GRAPH, query=query, inference=ant.Bayesian(n_draws=32)
                ).retarget(np.ones(n), depends_on=[])
            ),
        ),
        (
            "retarget without scores",
            lambda: require_success(linear.retarget(np.linspace(1, 2, n), depends_on=[])),
        ),
        (
            "rebind with a missing column",
            lambda: require_success(
                linear.rebind(data={"z": data["z"], "treatment": data["treatment"]})
            ),
        ),
        (
            "estimator ipw",
            lambda: require_success(ant.analyze(data, graph=GRAPH, query=query, estimator="ipw")),
        ),
        (
            "identifier frontdoor",
            lambda: require_success(
                ant.analyze(data, graph=GRAPH, query=query, identifier="frontdoor")
            ),
        ),
        (
            "unknown estimator_config key",
            lambda: require_success(
                ant.analyze(data, graph=GRAPH, query=query, estimator_config={"nonsense": 1})
            ),
        ),
        (
            "interactive discovery",
            lambda: require_success(
                ant.analyze(data, discovery=ant.discovery.PC(), query=query, latency="interactive")
            ),
        ),
    ]


# The typed error class and the exact registered code each probed misuse is refused with.
EXPECTED_REFUSALS = {
    "ResponseCurve refute=full": ("CausalUnsupportedError", "refutation_not_applicable"),
    "unknown estimator": ("CausalValueError", "unknown_strategy"),
    "sharp RD estimator off route": ("CausalUnsupportedError", "option_not_applicable"),
    "regimes without RPCMCI": ("CausalUnsupportedError", "option_not_applicable"),
    "unknown variable": ("CausalDataError", "unknown_variable"),
    "graph cycle": ("CausalGraphError", "graph_invalid"),
    "refute=True": ("CausalTypeError", "invalid_argument"),
    "Pulse on static edges": ("CausalValueError", "invalid_argument"),
    "retarget on Bayesian": ("CausalUnsupportedError", "score_table_unavailable"),
    "retarget without scores": ("CausalUnsupportedError", "score_table_unavailable"),
    "rebind with a missing column": ("CausalValueError", "invalid_argument"),
    "estimator ipw": ("CausalValueError", "unknown_strategy"),
    "identifier frontdoor": ("StrategyIncompatible", "strategy_incompatible"),
    "unknown estimator_config key": ("CausalValueError", "invalid_argument"),
}


@pytest.mark.parametrize("label, call", _refusals(), ids=[label for label, _ in _refusals()])
def test_every_probed_refusal_carries_a_registered_reason_code(
    label: str, call: Callable[[], Any]
) -> None:
    if label in ("unknown keyword", "interactive discovery"):
        # Root Python call-shape errors precede the native scientific boundary.
        with pytest.raises(TypeError, match="unexpected keyword argument") as caught:
            call()
        assert type(caught.value) is TypeError
        return
    with pytest.raises(ant.errors.CausalError) as caught:
        call()
    error = caught.value
    assert error.reason_code in REGISTERED, (label, error.reason_code, str(error))
    assert (type(error).__name__, error.reason_code) == EXPECTED_REFUSALS[label], label
    report = getattr(error, "report", None)
    if report is not None:
        assert report.code == error.reason_code


@pytest.mark.parametrize("field", ["estimator", "identifier"])
def test_an_unknown_strategy_name_is_refused_with_its_accepted_names(field: str) -> None:
    data = _static(0, 400)
    query = ant.AverageEffect("treatment", "outcome")
    with pytest.raises(ant.errors.CausalError) as caught:
        require_success(ant.analyze(data, graph=GRAPH, query=query, **{field: "bogus"}))
    assert caught.value.reason_code == "unknown_strategy"
    assert "bogus" in str(caught.value) and "expected one of" in str(caught.value)


def test_refusal_report_code_falls_back_when_the_attribute_is_none() -> None:
    from antecedent._api import describe_refusal

    @describe_refusal
    def refuse() -> None:
        raise ant.errors.CausalUnsupportedError("no code on this refusal")

    with pytest.raises(ant.errors.CausalUnsupportedError) as caught:
        refuse()
    assert caught.value.reason_code is None
    assert caught.value.report.code == "CausalUnsupportedError"


# --- not identified ---------------------------------------------------------------


def test_unidentified_question_is_a_typed_refusal_with_its_outcome() -> None:
    bow = ant.Admg.from_edges(["t", "y"], [("t", "y")], [("t", "y")])
    rng = np.random.default_rng(0)
    data = {"t": rng.normal(size=300), "y": rng.normal(size=300)}
    with pytest.raises(ant.errors.EffectNotIdentified) as caught:
        require_success(ant.analyze(data, graph=bow, query=ant.AverageEffect("t", "y")))
    error = caught.value
    assert isinstance(error, ant.errors.CausalUnsupportedError)
    assert isinstance(error, ant.errors.CausalCompileError)
    assert error.reason_code == "effect_not_identified"
    assert error.identification_status == "not_identified"
    assert error.search_complete is True and error.search_capped is False
    assert "the search completed" in str(error)


# --- identities, report shape and evidence --------------------------------------------


def test_preflight_reports_no_program_it_has_not_compiled() -> None:
    study = ant.prepare(_static(0), graph=GRAPH, query=ant.AverageEffect("treatment", "outcome"))
    original = study.inspect()
    assert original.program_id is not None
    assert study.preflight().program_id is None
    result = require_success(study.estimate())
    assert study.inspect() == original
    assert result.study.inspect().program_id == result.program_id
    loaded = require_success(ant.load(bytes(result.export())))
    assert loaded.inspect().program_id == result.program_id


def _failing(*, ate: float, se_analytic: float, method: str, adjustment_set: Any) -> dict[str, Any]:
    return {"passed": False, "refuted_ate": 0.0, "comparison": 0.0, "failure_condition": "fails"}


def _evidence(report: dict[str, Any]) -> dict[str, Any]:
    identification = report["identification"]["payload"]
    return {
        "contract_keys": sorted(report["contract"]),
        "method": identification["method"],
        "adjustment_set": identification["adjustment_set"],
        "assumption_count": identification["assumption_count"],
        "derivation_step_count": identification["derivation_step_count"],
        "validation": report["support"]["payload"]["validation"],
        "unit_effects": report["uncertainty"]["payload"].get("unit_effects"),
        "inference_binding": report["inference_binding"],
    }


def test_a_failed_validation_survives_export_and_load() -> None:
    result = require_success(
        ant.analyze(
            _static(4),
            graph=GRAPH,
            query=ant.AverageEffect("treatment", "outcome"),
            refute="none",
            validators=[_failing],
        )
    )
    live = result.inspect().to_dict()
    loaded_result = require_success(ant.load(bytes(result.export())))
    loaded = loaded_result.inspect().to_dict()
    assert live["support"]["payload"]["validation"]["passed"] is False
    # The body carries validation reports with no checked replay: recognized, withheld.
    assert_refutation_replay_withheld(loaded_result)
    assert loaded["support"]["payload"]["validation"]["passed"] is False
    assert loaded["support"]["payload"]["validation"]["count"] == 1
    assert _evidence(live) == _evidence(loaded)
    assert live["identification"]["payload"]["adjustment_set"] == ["z"]
    assert live["identification"]["payload"]["method"] == "backdoor.adjustment"


@pytest.mark.parametrize(
    "inference", [ant.Frequentist(), ant.Bayesian(n_draws=64)], ids=["freq", "bayes"]
)
def test_counterfactual_unit_effects_survive_export_and_load(inference: Any) -> None:
    result = require_success(
        ant.analyze(
            _static(5, 200),
            graph=GRAPH,
            query=ant.Counterfactual("treatment", "outcome"),
            inference=inference,
            refute="none",
        )
    )
    live = result.inspect().to_dict()
    loaded = require_success(ant.load(bytes(result.export()))).inspect().to_dict()
    units = loaded["uncertainty"]["payload"]["unit_effects"]
    assert units["effects"] == pytest.approx(list(result.unit_effects))
    assert units["homogeneous"] == result.estimate.unit_effects_homogeneous
    assert _evidence(live) == _evidence(loaded)


def test_live_and_loaded_reports_share_one_contract_shape() -> None:
    result = require_success(
        ant.analyze(
            _static(6),
            graph=GRAPH,
            query=ant.AverageEffect("treatment", "outcome"),
            refute="placebo",
        )
    )
    live = result.inspect().to_dict()
    loaded_result = require_success(ant.load(bytes(result.export())))
    loaded = loaded_result.inspect().to_dict()
    json.dumps(live, allow_nan=False)
    # The body carries validation reports with no checked replay: recognized, withheld.
    assert_refutation_replay_withheld(loaded_result)
    assert isinstance(live["contract"], dict) and isinstance(loaded["contract"], dict)
    assert live["contract"] == loaded["contract"]
    assert live["inference_binding"] == loaded["inference_binding"]
    assert isinstance(live["contract"]["identities"], dict)


# --- sharp RD and previews --------------------------------------------------------


def test_sharp_rd_identifies_at_prepare() -> None:
    # Sharp RD identifies at compile and prepare (a design whose running variable does not
    # assign treatment is refused at prepare), so a prepared design no longer defers
    # identification to each execution.
    study = ant.prepare(
        _rd(0),
        query=ant.quasi.SharpRegressionDiscontinuity("y", "t", "x", 0.0, 0.3),
    )
    identification = study.inspect().identification
    assert identification.available is True
    assert identification.summary == "nonparametrically_identified"
    assert (
        require_success(study.estimate()).inspect().identification.summary
        == "nonparametrically_identified"
    )


def test_retarget_preview_reports_the_refusal_the_retarget_raises() -> None:
    data = _static(7)
    query = ant.AverageEffect("treatment", "outcome")
    n = len(data["z"])
    linear = ant.prepare(data, graph=GRAPH, query=query)
    preview = linear.preview_transform("retarget")
    assert preview["refused"] == "true"
    assert preview["refusal_code"] == "score_table_unavailable"
    with pytest.raises(ant.errors.CausalUnsupportedError) as caught:
        require_success(linear.retarget(np.ones(n), depends_on=[]))
    assert caught.value.reason_code == preview["refusal_code"]
    assert str(caught.value) == preview["refusal"]

    aipw = require_success(
        ant.prepare(data, graph=GRAPH, query=query, estimator="aipw").estimate()
    ).study
    preview = aipw.preview_transform("retarget")
    assert preview["refused"] == "false"
    assert "refusal" not in preview
    require_success(aipw.retarget(np.ones(n), depends_on=[]))


@pytest.mark.parametrize("counterfactual", [False, True])
def test_execution_inspection_uses_metadata_captured_before_display(monkeypatch, counterfactual):
    query = (
        ant.Counterfactual("treatment", "outcome")
        if counterfactual
        else ant.AverageEffect("treatment", "outcome")
    )
    result = require_success(
        ant.analyze(
            _static(9, 200),
            graph=GRAPH,
            query=query,
            inference=ant.Bayesian(n_draws=64),
            refute="none",
        )
    )

    class NoNativeReads:
        def execution_record(self, **kwargs):
            pytest.fail("inspection materialized native execution metadata")

        def execution_record_json(self):
            pytest.fail("inspection materialized native execution metadata")

        def export_contracted_artifact(self, **kwargs):
            pytest.fail("inspection exported an artifact")

        def export_artifact(self, **kwargs):
            pytest.fail("inspection exported a result payload")

    monkeypatch.setattr(result, "_execution", NoNativeReads())
    report = result.inspect()
    assert report.contract["format"] == 2
    assert report.inference_binding["bayesian"]["n_draws"] == 64
    assert result.inspect().contract == report.contract
    if counterfactual:
        assert report.uncertainty.payload["unit_effects"]["effects"] == tuple(result.unit_effects)
    assert len(repr(result)) < 1000


def test_live_reasoning_retains_the_complete_contract_without_duplicate_history():
    from antecedent.regimes import LongitudinalRegime
    from antecedent.results._slots import ReasoningSlots

    data = {"y": [2.0, 0.0, 0.0, 0.0]}
    query = LongitudinalRegime(
        outcome="y",
        treatment_history=[[True, True], [True, False], [False, True], [False, False]],
        actions=[True, True],
        treatment_probabilities=[[0.5, 0.5]] * 4,
        subject_ids=list("abcd"),
    )
    result = require_success(ant.analyze(data, query=query))
    full = json.loads(result._execution.execution_record_json())
    live = json.loads(result._execution.execution_record_json(slots_only=True))
    assert result._execution.execution_record(slots_only=True) == live
    assert live["contract"] == full["contract"]
    assert "query" not in live["evidence"]["identification"]
    assert full["evidence"]["identification"]["query"] == full["contract"]["target"]["query"]
    expected = ReasoningSlots.from_result_section(full["contract"], full["evidence"])
    assert (
        live["evidence"]["identification"]["estimands"]
        == full["evidence"]["identification"]["estimands"]
    )
    assert result.reasoning.to_dict() == expected.to_dict()


@pytest.mark.parametrize("slots_only", [True, False])
def test_native_record_preserves_wire_types_order_and_ownership(slots_only):
    result = require_success(
        ant.analyze(
            _static(22, 200),
            graph=GRAPH,
            query=ant.Counterfactual("treatment", "outcome"),
            inference=ant.Bayesian(n_draws=64),
            execution=ant.Execution(seed=2**63 + 13, threads=1),
            refute="none",
        )
    )
    native = result._execution
    wire = native.execution_record_json(slots_only=slots_only)
    expected = json.loads(wire)
    record = native.execution_record(slots_only=slots_only)
    # Re-encoding both sides distinguishes bool/int, float/int, signed zero
    # and insertion order, which Python container equality does not.
    assert json.dumps(record, allow_nan=False) == json.dumps(expected, allow_nan=False)
    assert record["contract"]["execution"]["seed"] == 2**63 + 13
    record["contract"]["target"].clear()
    record["evidence"]["unit_effects"]["effects"].clear()
    assert native.execution_record(slots_only=slots_only) == expected
    assert native.execution_record_json(slots_only=slots_only) == wire


@pytest.mark.parametrize("n", [63, 64, 65])
def test_row_aligned_evidence_matches_canonical_record_at_transfer_boundary(n):
    from antecedent.quasi import PanelDifferenceInDifferences
    from antecedent.regimes import LongitudinalRegime

    ids = [f"subject-λ-{i}" for i in range(n)]
    folds = [i % 3 for i in range(n)]
    treatment = [i % 2 for i in range(n)]
    y = [float(i % 7) for i in range(n)]
    panel = require_success(
        ant.analyze(
            {"id": ids * 2, "t": treatment * 2, "post": [0] * n + [1] * n, "y": y + y[::-1]},
            query=PanelDifferenceInDifferences("y", "id", "t", "post"),
        )
    )
    regime = require_success(
        ant.analyze(
            {"y": y},
            query=LongitudinalRegime(
                outcome="y",
                method="sequential_dr",
                treatment_history=[[bool(i % 2), bool((i // 2) % 2)] for i in range(n)],
                actions=[True, True],
                treatment_probabilities=[[0.5, 0.5]] * n,
                q_predictions=[[-0.0, i / 7] for i in range(n)],
                observation_history=[[True, True]] * n,
                subject_ids=ids,
                fold_ids=folds,
                prediction_fold_ids=folds,
                excluded_fold_predictions=True,
            ),
        )
    )
    for result in (panel, regime):
        native = result._execution
        for mode in (True, False):
            canonical = json.loads(native.execution_record_json(slots_only=mode))
            direct = native.execution_record(slots_only=mode)
            assert json.dumps(direct, allow_nan=False) == json.dumps(canonical, allow_nan=False)
            query = next(iter(direct["contract"]["target"]["query"].values()))
            query["subjects" if result is panel else "subject_ids"].clear()
            assert native.execution_record(slots_only=mode) == canonical
