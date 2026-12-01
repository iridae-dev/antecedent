"""The five lines that are the Antecedent Python API, pinned on every major route.

```python
result = ant.analyze(data, graph=graph, query=ant.AverageEffect("treatment", "outcome"))
study = result.study
updated = ant.estimate(ant.rebind(study, data=new_data))
report = result.inspect().to_dict()
artifact = result.export()
loaded = ant.load(artifact, expected=artifact.expectation)
```

Each case runs exactly those statements with every warning turned into an
error, then checks that the report is JSON, the loaded execution is verified,
and the live and loaded answers agree (kind, value or bounds, and identities).
A route that needs one more argument (``inference=``) passes it through ``options``;
a discovered structure is executed and accepted explicitly first and passed as ``graph``.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Any

import antecedent as ant
import numpy as np
import pytest
from antecedent.outcomes import require_success
from antecedent.transport.advanced import SelectionDiagram, TransportQuery

from _loaded_results import (
    assert_answer_kept,
    assert_loaded_outcome,
    assert_refutation_replay_withheld,
    carries_refutation_replay,
)


def _static(seed: int, n: int = 1200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(float)
    y = 1.5 * t + z + rng.normal(size=n)
    return {"z": z, "treatment": t, "outcome": y}


def _continuous(seed: int, n: int = 1500) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    t = a + b + rng.normal(size=n)
    y = 1.5 * t + rng.normal(size=n)
    return {"a": a, "b": b, "treatment": t, "outcome": y}


def _temporal(seed: int, n: int = 400) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pressure = rng.normal(size=n)
    defect = np.zeros(n)
    for i in range(1, n):
        defect[i] = 0.9 * pressure[i - 1] + 0.3 * rng.normal()
    return {"pressure": pressure, "defect": defect}


def _mediated(seed: int, n: int = 800) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    treatment = rng.normal(size=n)
    mediator = 0.8 * treatment + rng.normal(size=n)
    outcome = 0.5 * treatment + 1.2 * mediator + rng.normal(size=n)
    return {"treatment": treatment, "mediator": mediator, "outcome": outcome}


def _moderated(seed: int, n: int = 800) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 3, size=n).astype(float)
    t = rng.binomial(1, 0.5, size=n).astype(float)
    y = 1.0 + 2.0 * t + 0.5 * t * w + rng.normal(scale=0.5, size=n)
    return {"treatment": t, "outcome": y, "w": w}


def _transport(seed: int, n: int = 600) -> dict[str, np.ndarray]:
    """Trial membership ``S | x ~ Bern(σ(x/2))`` with known probabilities, ``a`` randomized."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    s = 1 / (1 + np.exp(-0.5 * x))
    trial = rng.uniform(size=n) < s
    a = np.where(trial, (rng.uniform(size=n) < 0.5).astype(float), 0.0)
    y = np.where(trial, 1.0 + a * (1.0 + x) + x + rng.normal(size=n), 0.0)
    return {"a": a, "y": y, "trial": trial.astype(float), "s": s, "e": np.full(n, 0.5), "x": x}


UNITS = 60
#: A fixed ring network and one realized Bernoulli(1/2) assignment: the design.
RING = [((i + 1) % UNITS, i) for i in range(UNITS)] + [((i - 1) % UNITS, i) for i in range(UNITS)]
ASSIGNMENT = [bool(v) for v in np.random.default_rng(0).uniform(size=UNITS) < 0.5]


def _network_outcomes(seed: int) -> dict[str, np.ndarray]:
    """Outcomes of the fixed design; the data a refresh replaces."""
    rng = np.random.default_rng(seed)
    treated = np.array(ASSIGNMENT, dtype=float)
    neighbors = np.array([treated[(i + 1) % UNITS] + treated[i - 1] for i in range(UNITS)])
    return {"y": 1.0 + 2.0 * treated + 0.5 * neighbors + rng.normal(size=UNITS)}


def _check_cpdag_bounds(result: Any, data: dict[str, np.ndarray]) -> None:
    """The identified set of the two completions of ``z - treatment``.

    ``z -> treatment`` adjusts for ``z`` (least squares coefficient of the treatment), and
    ``treatment -> z`` adjusts for nothing (the raw contrast, which carries the ``z`` path).
    Generating values: the lower end is 1.5; the upper end is 1.5 + 4 E[z sigma(z)] = 2.326.
    """
    z, t, y = data["z"], data["treatment"], data["outcome"]
    design = np.column_stack([np.ones_like(z), t, z])
    lower = np.linalg.lstsq(design, y, rcond=None)[0][1]
    upper = y[t == 1].mean() - y[t == 0].mean()
    got_lower, got_upper = result.answer.bounds
    assert got_lower == pytest.approx(lower, abs=1e-8)
    assert got_upper == pytest.approx(upper, abs=1e-8)
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    propensity = 1 / (1 + np.exp(-nodes))
    upper_truth = 1.5 + 4 * np.sum(weights * nodes * propensity)
    # Observed deviations from the generating ends: 0.067 (lower), 0.023 (upper).
    assert got_lower == pytest.approx(1.5, abs=0.2)
    assert got_upper == pytest.approx(upper_truth, abs=0.1)


def _check_transport(result: Any, data: dict[str, np.ndarray]) -> None:
    """Trial-to-target IPW: sum psi / sum (1 - S), psi = S (+-1) (1 - s) / (s e) y.

    The target is the non-trial population, ``E[x | S = 0] = -0.236`` under ``S | x ~
    Bernoulli(sigma(x / 2))``, so the generating effect ``1 + x`` averages to 0.764 there.
    """
    a, y, trial, s, e = (data[k] for k in ("a", "y", "trial", "s", "e"))
    prob = np.where(a == 1, e, 1 - e)
    sign = np.where(a == 1, 1.0, -1.0)
    ipw = np.sum(trial * sign * (1 - s) / (s * prob) * y) / np.sum(1 - trial)
    assert result.answer.value == pytest.approx(ipw, abs=1e-9)
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    outside = 1 - 1 / (1 + np.exp(-0.5 * nodes))
    truth = 1 + np.sum(weights * nodes * outside) / np.sum(weights * outside)
    # Observed deviations from the generating target effect: 0.089 and 0.147 (n = 600).
    assert result.answer.value == pytest.approx(truth, abs=0.4)


def _check_interference(result: Any, data: dict[str, np.ndarray]) -> None:
    """Horvitz-Thompson direct effect with no treated neighbour: levels (own 0, 0) -> (1, 0).

    Under Bernoulli(1/2) on a ring a unit has own = a and no treated neighbour with
    probability 1/2 * 1/4 = 1/8 at either level; the answer is the sum over exposed units of
    y / (1/8) divided by n, difference of the two levels. The product draws the exposure
    probabilities by Monte Carlo (observed deviation from 1/8: 0.8%, so 0.015 in the answer);
    the generating direct effect is 2.0 but only 18 units inform it.
    """
    y = data["y"]
    treated = np.array(ASSIGNMENT, dtype=float)
    neighbors = np.array([treated[(i + 1) % UNITS] + treated[i - 1] for i in range(UNITS)])
    probability = 0.125
    ht = (
        np.sum(y[(treated == 1) & (neighbors == 0)]) - np.sum(y[(treated == 0) & (neighbors == 0)])
    ) / (probability * UNITS)
    assert result.answer.value == pytest.approx(ht, abs=0.04)


def _check_response_curve(result: Any, data: dict[str, np.ndarray]) -> None:
    """``E[outcome | do(treatment = t)] = 1.5 t`` at the grid.

    Observed deviations over seeds 1-4 are at most 0.19 at the grid ends and 0.06 at 0
    (local-polynomial sampling noise, n = 1500), so the tolerances are 0.3 and 0.15: they
    exclude the confounded slope (1.5 + 0.5 = 2.0 would give 0.5 at the ends) and a flat curve.
    """
    del data
    response = result.response
    assert [point[0] for point in response.points] == [-1.0, 0.0, 1.0]
    for point, value in zip(response.points, response.values, strict=True):
        tolerance = 0.15 if point[0] == 0.0 else 0.3
        assert value[0] == pytest.approx(1.5 * point[0], abs=tolerance)


STATIC_DAG = [("z", "treatment"), ("z", "outcome"), ("treatment", "outcome")]


@dataclass(frozen=True)
class Case:
    name: str
    make: Callable[[int], dict[str, np.ndarray]]
    graph: Any
    query: Any
    kind: str
    options: dict[str, Any] = field(default_factory=dict)
    #: The generating value of a scalar answer (``None`` when the answer is not a point).
    truth: float | None = None
    #: Independent structural check of a result against the data it was computed on: an exact
    #: recomputation of the estimator or identified set from the data in numpy, and the
    #: generating value at a tolerance of a few times the observed sampling deviation.
    check: Callable[[Any, dict[str, np.ndarray]], None] | None = None


CASES = [
    Case(
        "dag-average-frequentist",
        _static,
        STATIC_DAG,
        ant.AverageEffect("treatment", "outcome"),
        "point",
        truth=1.5,
    ),
    Case(
        "dag-average-bayesian",
        _static,
        STATIC_DAG,
        ant.AverageEffect("treatment", "outcome"),
        "point",
        {"inference": ant.Bayesian(n_draws=200)},
        truth=1.5,
    ),
    Case(
        "dag-average-treated",
        _static,
        STATIC_DAG,
        ant.AverageEffect("treatment", "outcome", target_population=ant.population.Treated()),
        "point",
        {"estimator": "aipw"},
        truth=1.5,
    ),
    Case(
        "cpdag-average-bounds",
        _static,
        ant.Cpdag.from_directed_undirected(
            ["z", "treatment", "outcome"],
            [("z", "outcome"), ("treatment", "outcome")],
            [("z", "treatment")],
        ),
        ant.AverageEffect("treatment", "outcome"),
        "bounds",
        check=_check_cpdag_bounds,
    ),
    Case(
        "discovery-pc-average",
        _continuous,
        None,
        ant.AverageEffect("treatment", "outcome"),
        "point",
        {"discovery": ant.discovery.PC(alpha=0.05)},
        truth=1.5,
    ),
    Case(
        "temporal-pulse",
        _temporal,
        [("pressure", 1, "defect", 0)],
        ant.PulseEffect("pressure", "defect", treatment_lag=1, horizon_steps=1),
        "point",
        truth=0.9,
    ),
    Case(
        "counterfactual",
        _static,
        STATIC_DAG,
        ant.Counterfactual("treatment", "outcome"),
        "point",
        truth=1.5,
    ),
    Case(
        "mediation",
        _mediated,
        [("treatment", "mediator"), ("treatment", "outcome"), ("mediator", "outcome")],
        ant.MediationEffect("treatment", "outcome", mediators=["mediator"]),
        "point",
        truth=0.96,
    ),
    Case(
        "conditional",
        _moderated,
        [("treatment", "outcome"), ("w", "outcome")],
        ant.ConditionalEffect("treatment", "outcome", "w"),
        "point",
        truth=2.5,
    ),
    Case(
        "transport-trial-ipw",
        _transport,
        ant.Admg.from_edges(["a", "y", "trial", "s", "e", "x"], [("a", "y"), ("x", "y")]),
        TransportQuery(
            ant.ResponseCurve("a", "y", grid=[0.0, 1.0]),
            SelectionDiagram("trial", "target", ["x"]),
            source_experiments=["a"],
            trial="trial",
            selection_probability="s",
            treatment_probability="e",
        ),
        "point",
        check=_check_transport,
    ),
    Case(
        "interference-neighbor-count",
        _network_outcomes,
        [],
        ant.InterferenceQuery(
            ant.interference.BernoulliAssignment(0.5),
            ant.interference.NeighborCount(),
            ant.interference.ExposureContrast(
                "y", ant.interference.ExposureLevel(0.0), ant.interference.ExposureLevel(1.0)
            ),
            network=RING,
            realized_assignment=ASSIGNMENT,
        ),
        "point",
        check=_check_interference,
    ),
    Case(
        "response-curve",
        _continuous,
        [("a", "treatment"), ("b", "treatment"), ("treatment", "outcome")],
        ant.ResponseCurve("treatment", "outcome", grid=[-1.0, 0.0, 1.0]),
        "response",
        check=_check_response_curve,
    ),
]


@pytest.mark.parametrize("refute", ["default", "none"])
@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_golden_path(case: Case, refute: str) -> None:
    """With refutation reports the loaded artifact is recognized but withheld; without, kept."""
    data, new_data = case.make(1), case.make(2)
    graph, query, options = case.graph, case.query, dict(case.options)
    if refute == "none":
        options["refute"] = "none"
    method = options.pop("discovery", None)
    if method is not None:
        graph = ant.discovery.discover(data, method=method, accept_discovered=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = require_success(ant.analyze(data, graph=graph, query=query, **options))
        study = result.study
        updated = require_success(ant.estimate(ant.rebind(study, data=new_data)))
        report = result.inspect().to_dict()
        artifact = result.export()
        loaded = require_success(ant.load(artifact, expected=artifact.expectation))

        # Refresh re-executed the same program on new data, of the same result type,
        # and the earlier result still exports its own execution (checked below
        # through the loaded snapshot identity).
        assert type(updated) is type(result)
        assert updated.program_id == result.program_id
        assert updated.data_snapshot_id != result.data_snapshot_id

        # The report is JSON and carries the same top-level fields as the loaded report.
        json.dumps(report, allow_nan=False)
        loaded_report = loaded.inspect().to_dict()
        json.dumps(loaded_report, allow_nan=False)
        assert set(report) == set(loaded_report)

        # Live and loaded answers agree when the body carries no refutation reports; a body
        # that does is recognized, names the missing replay and keeps no recorded answer.
        if refute == "none":
            assert not carries_refutation_replay(loaded)
            assert_answer_kept(loaded)
        else:
            assert_loaded_outcome(loaded)
        withheld = carries_refutation_replay(loaded)
        assert result.answer.kind == case.kind
        if case.truth is not None:
            # The point answer is the generating value (the confounded contrast would be off by
            # about 0.9 in the static cases), on the first data and on the refreshed data.
            for answer in (result.answer, updated.answer):
                assert answer.value == pytest.approx(case.truth, abs=0.12), case.name
        if case.check is not None:
            case.check(result, data)
            case.check(updated, new_data)
        if withheld:
            assert_refutation_replay_withheld(loaded)
        assert loaded.answer == result.answer
        assert report["answer"] == loaded_report["answer"]
        assert loaded.program_id == result.program_id
        assert loaded.claim_id == result.claim_id
        assert loaded_report["data_snapshot_id"] == result.data_snapshot_id


# --- refusals on the same verbs ------------------------------------------------------


@pytest.mark.parametrize(
    "graph",
    [
        STATIC_DAG,
        ant.Cpdag.from_directed_undirected(
            ["z", "treatment", "outcome"],
            [("z", "outcome"), ("treatment", "outcome")],
            [("z", "treatment")],
        ),
    ],
    ids=["dag", "cpdag"],
)
def test_response_curve_on_a_binary_treatment_is_a_coded_refusal(graph: Any) -> None:
    """A local-quadratic dose response has three coefficients and a binary
    treatment has two support points, so the design is singular everywhere.
    That is refused by name, with the queries that do answer a binary treatment,
    rather than surfacing the backend's singular-matrix message."""
    with pytest.raises(ant.errors.CausalUnsupportedError) as caught:
        require_success(
            ant.analyze(
                _static(1),
                graph=graph,
                query=ant.ResponseCurve("treatment", "outcome", grid=[0.0, 1.0]),
            )
        )
    assert caught.value.reason_code == "treatment_support_too_discrete"


def _autoregressive(seed: int, n: int = 1000) -> dict[str, np.ndarray]:
    """An autoregressive treatment confounded by ``z``; the lag-one pulse is 0.8.

    ``t[i] = 0.6 t[i-1] + 0.8 z[i-1] + noise`` and
    ``y[i] = 0.8 t[i-1] + 0.9 z[i-2] + noise``.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = np.zeros(n)
    y = np.zeros(n)
    for i in range(2, n):
        t[i] = 0.6 * t[i - 1] + 0.8 * z[i - 1] + 0.5 * rng.normal()
        y[i] = 0.8 * t[i - 1] + 0.9 * z[i - 2] + 0.5 * rng.normal()
    return {"t": t, "y": y, "z": z}


AUTOREGRESSIVE_DAG = [("t", 1, "t", 0), ("z", 1, "t", 0), ("z", 2, "y", 0), ("t", 1, "y", 0)]
PARENT_ADJUSTMENT = "temporal.parent_adjustment"


@pytest.fixture(
    scope="module",
    params=[
        {"graph": AUTOREGRESSIVE_DAG},
        {"discovery": ant.discovery.PCMCI(max_lag=2, alpha=0.01)},
    ],
    ids=["explicit", "pcmci"],
)
def autoregressive_pulse(request: pytest.FixtureRequest) -> dict[str, Any]:
    """An autoregressive treatment edge, which PCMCI finds on most real series,
    makes the treatment's ancestry unbounded, so unfolding cannot certify. The
    single-step pulse is identified by adjusting for the treatment's own parents
    ``{t[t-2], z[t-2]}``; this runs it live, rebound to fresh data, and loaded."""
    query = ant.PulseEffect("t", "y", treatment_lag=1, horizon_steps=1)
    options = dict(request.param)
    method = options.pop("discovery", None)
    if method is not None:
        accepted = ant.discovery.discover(_autoregressive(1), method=method, accept_discovered=True)
        assert set(accepted.graph.edges()) == set(AUTOREGRESSIVE_DAG)
        options["graph"] = accepted

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = require_success(ant.analyze(_autoregressive(1), query=query, **options))
        updated = require_success(ant.estimate(ant.rebind(result.study, data=_autoregressive(2))))
        report = result.inspect().to_dict()
        artifact = result.export()
        loaded = require_success(ant.load(artifact, expected=artifact.expectation))
    return {
        "result": result,
        "updated": updated,
        "report": report,
        "loaded": loaded,
        "loaded_report": loaded.inspect().to_dict(),
    }


def test_autoregressive_treatment_pulse_recovers_the_known_effect_live_and_rebound(
    autoregressive_pulse: dict[str, Any],
) -> None:
    for answer in (autoregressive_pulse["result"].answer, autoregressive_pulse["updated"].answer):
        assert answer.kind == "point"
        assert answer.value == pytest.approx(0.8, abs=0.08)


def test_autoregressive_treatment_pulse_is_identified_by_parent_adjustment(
    autoregressive_pulse: dict[str, Any],
) -> None:
    result = autoregressive_pulse["result"]
    report = autoregressive_pulse["report"]
    # The inspection payload reports the native reasoning slot's wire spelling, the same
    # live and loaded; the typed identification view keeps the CamelCase verdict.
    assert report["identification"]["payload"]["status"] == "nonparametrically_identified"
    assert result.identification.status == "NonparametricallyIdentified"
    assert result.identification.adjustment_set == tuple(["t", "z"])
    (case,) = report["assumptions"]["payload"]["certificate"]["cases"]
    assert [step["rule"] for step in case["identification"]["derivation"]][0] == PARENT_ADJUSTMENT
    assert [(c["name"], c["offset"]) for c in case["adjustment_coordinates"][0]] == [
        ("t", -2),
        ("z", -2),
    ]


def test_autoregressive_treatment_pulse_reports_adjustment_nodes_by_name_live_and_loaded(
    autoregressive_pulse: dict[str, Any],
) -> None:
    report = autoregressive_pulse["report"]
    loaded_report = autoregressive_pulse["loaded_report"]
    # The unfolded adjustment nodes are reported by variable name (with their
    # offsets), never as unfolded node ids, live and loaded.
    for view in (report, loaded_report):
        payload = view["identification"]["payload"]
        assert payload["adjustment_set"] == ["t", "z"]
        assert [(c["name"], c["offset"]) for c in payload["adjustment_coordinates"]] == [
            ("t", -2),
            ("z", -2),
        ]


def test_autoregressive_treatment_pulse_loaded_contract_names_the_parent_adjustment(
    autoregressive_pulse: dict[str, Any],
) -> None:
    loaded = autoregressive_pulse["loaded"]
    # The default refutations make the loaded body unreplayable: recognized, withheld.
    assert_refutation_replay_withheld(loaded)
    product = loaded.inspect().to_dict()["contract"]["identification_product"]
    assert product["derivation_rules"][0] == PARENT_ADJUSTMENT
    assert len(product["estimands"][0]["adjustment_set"]) == 2
    assert (
        autoregressive_pulse["loaded_report"]["identification_product_id"]
        == autoregressive_pulse["report"]["identification_product_id"]
    )


def test_sustained_effect_on_an_autoregressive_treatment_still_refuses() -> None:
    """Parent adjustment identifies a single-step pulse only: a multi-step
    sustained window meets time-varying confounding through the treatment's own
    past, so the refusal still names the lagged cycle."""
    with pytest.raises(ant.errors.CausalIdentifyError) as caught:
        require_success(
            ant.analyze(
                _autoregressive(1),
                graph=AUTOREGRESSIVE_DAG,
                query=ant.SustainedEffect("t", "y", window=(-2, -1)),
            )
        )
    message = str(caught.value)
    assert "lagged cycle" in message
    # SustainedEffect takes max_history_lag, but no finite history certifies a
    # lagged cycle: the refusal must not advise raising a cap that cannot help.
    # (A caller-set cap below the chain bound is advised; see
    # test_estimator_options_parity.py.)
    assert "max_history_lag" in {f.name for f in fields(ant.SustainedEffect)}
    assert "max_history_lag" not in message
