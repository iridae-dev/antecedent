"""Cross-language conformance for format-0.5 causal payload artifacts."""

from __future__ import annotations

import json

import pytest
from antecedent import artifacts, model
from antecedent._native import decode_causal_artifact, encode_causal_artifact
from antecedent.errors import CausalSerializationError
from antecedent.outcomes import require_success


def _response_query(functional: object) -> dict[str, object]:
    return {
        "response": {
            "functional": functional,
            "target_population": "all_observed",
            "observation": "complete",
            "observation_assumptions": [],
        }
    }


def test_dynamic_temporal_effect_policy_is_not_accepted_as_response_query() -> None:
    payload = _response_query(
        {
            "mean_curve": {
                "outcome": 1,
                "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}},
            }
        }
    )
    response = payload["response"]
    assert isinstance(response, dict)
    response["temporal"] = {
        "horizons": [1, 3],
        "policy": {"dynamic": {"rule": 7, "active_at": [-2, -1]}},
        "max_history_lag": 2,
    }
    with pytest.raises(Exception, match="must be pulse or sustained"):
        artifacts.dumps(
            "query",
            payload,
            variable_names=["a", "y"],
            artifact_id="dynamic-temporal-effect-as-response",
        )


def test_native_encode_causal_artifact_returns_real_bytes() -> None:
    """`encode_causal_artifact` must return Python `bytes`, not `list[int]`.

    A bare PyO3 `Vec<u8>` return converts to `list[int]`, which is not what
    the `bytes` return-type annotation promises and forced `artifacts.dumps`
    to defensively wrap every call in `bytes(...)`. The Rust boundary now
    returns real `PyBytes` directly.
    """
    payload = _response_query(
        {"mean_curve": {"outcome": 1, "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}}}}
    )
    encoded = encode_causal_artifact(
        "query",
        ["a", "y"],
        json.dumps(payload, allow_nan=False, separators=(",", ":")),
        "response-query",
    )
    assert isinstance(encoded, bytes)
    assert not isinstance(encoded, list)

    decoded = decode_causal_artifact(encoded)
    assert decoded.payload_kind == "query"
    assert decoded.artifact_id == "response-query"


def _response_result(
    *,
    estimand: object,
    status: str,
    estimate: object,
    uncertainty: object,
    support_dim: int = 1,
) -> dict[str, object]:
    return {
        "estimand": estimand,
        "identification_status": status,
        "estimate": estimate,
        "uncertainty": uncertainty,
        "support": {
            "status": "supported",
            "query_region": {
                "minima": [0.0] * support_dim,
                "maxima": [1.0] * support_dim,
            },
            "diagnostics": [],
            "warnings": [],
        },
        "assumptions": [],
        "provenance_id": "estimate.response.test",
    }


_MEAN_CURVE = {
    "mean_curve": {
        "outcome": 1,
        "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}},
    }
}
_SURFACE = {"surface": {"grid": [0.0, 1.0], "dimension": 1, "mean": [1.0, 2.0]}}
_ENVELOPE = {
    "envelope": {
        "grid": [0.0, 1.0],
        "dimension": 1,
        "lower": [0.0, 1.0],
        "upper": [1.0, 2.0],
    }
}


def test_temporal_response_result_rejects_horizon_id_outside_name_table() -> None:
    payload = _response_result(
        estimand=_MEAN_CURVE,
        status="nonparametrically_identified",
        estimate={
            "point_identified": {
                "surface": {
                    "grid": [0.0, 1.0, 1.0, 1.0],
                    "dimension": 2,
                    "mean": [1.0, 2.0],
                }
            }
        },
        uncertainty="none",
        support_dim=2,
    )
    payload["horizon_identification"] = [
        {
            "horizon": 1,
            "identification_status": "nonparametrically_identified",
            "method": "temporal.backdoor.unfolded",
            "adjustment": [{"variable": 2, "offset": -1}],
        }
    ]

    with pytest.raises(CausalSerializationError, match="outside causal payload header bounds"):
        artifacts.dumps(
            "response_result",
            payload,
            variable_names=["a", "y"],
            artifact_id="invalid-temporal-response",
        )


_RESPONSE_FUNCTIONALS = [
    {
        "mean_curve": {
            "outcome": 2,
            "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}},
        }
    },
    {"average_derivative": {"outcome": 2, "treatment": 0, "weighting": "observed"}},
    {
        "point_derivative": {
            "outcome": 2,
            "treatment": 0,
            "at": 0.5,
            "order": 1,
            "scale": "identity",
        }
    },
    {
        "directional_derivative": {
            "outcomes": [2],
            "treatments": [0, 1],
            "at": [0.0, 1.0],
            "direction": [1.0, -1.0],
        }
    },
    {
        "jacobian": {
            "outcomes": [2],
            "treatments": [0, 1],
            "at": [0.5, 1.0],
            "scale": "log_treatment",
        }
    },
    {
        "intervention_response": {
            "outcome": 2,
            "interventions": [{"set": {"variable": 0, "value": {"float64": 1.0}}}],
        }
    },
]

_OBSERVATION_VARIANTS = [
    ("complete", []),
    (
        {"right_censored": {"latent": 2, "observed": 3, "censoring": 4, "event": 5}},
        [{"independent_given": []}],
    ),
    (
        {"left_censored": {"latent": 2, "observed": 3, "censoring": 4, "event": 5}},
        [{"independent_given": [1]}],
    ),
    (
        {"interval_censored": {"latent": 2, "lower": 3, "upper": 4}},
        [{"structural": "gaussian_interval"}],
    ),
    (
        {"truncated": {"latent": 2, "observed": 3, "lower": 4, "upper": None}},
        [{"structural": "gaussian_truncation"}],
    ),
    (
        {"selected": {"latent": 2, "observed": 3, "indicator": 4}},
        [{"outcome_independent_given": [1]}],
    ),
]

_GRID_AND_SCALE_FUNCTIONALS = [
    {
        "mean_curve": {
            "outcome": 1,
            "treatment": {
                "variable": 0,
                "grid": {"linspace": {"start": 0.0, "end": 1.0, "points": 3}},
            },
        }
    },
    {
        "average_derivative": {
            "outcome": 1,
            "treatment": 0,
            "weighting": {"uniform": {"lower": 0.0, "upper": 1.0}},
        }
    },
    {
        "average_derivative": {
            "outcome": 1,
            "treatment": 0,
            "weighting": {"custom": [0.25, 0.75]},
        }
    },
    {
        "point_derivative": {
            "outcome": 1,
            "treatment": 0,
            "at": 1.0,
            "order": 1,
            "scale": "log_treatment",
        }
    },
    {
        "point_derivative": {
            "outcome": 1,
            "treatment": 0,
            "at": 1.0,
            "order": 1,
            "scale": "log_outcome",
        }
    },
    {
        "point_derivative": {
            "outcome": 1,
            "treatment": 0,
            "at": 1.0,
            "order": 1,
            "scale": "log_log",
        }
    },
]

_TEMPORAL_POLICIES = [
    {"pulse": {"at": -1}},
    {"sustained": {"from": -2, "until": -1}},
]

_MEAN_CURVE_VALUES = {
    "mean_curve": {"outcome": 1, "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}}}
}


def _label(index: int, value: object) -> str:
    key = next(iter(value)) if isinstance(value, dict) else str(value)
    return f"{key}-{index}"


def _observation_query(observation: object, assumptions: object) -> dict[str, object]:
    payload = _response_query(
        {"mean_curve": {"outcome": 2, "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}}}}
    )
    response = payload["response"]
    assert isinstance(response, dict)
    response["observation"] = observation
    response["observation_assumptions"] = assumptions
    return payload


def _temporal_query(policy: object) -> dict[str, object]:
    payload = _response_query(
        {
            "mean_curve": {
                "outcome": 1,
                "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}},
            }
        }
    )
    response = payload["response"]
    assert isinstance(response, dict)
    response["temporal"] = {
        "horizons": [1, 3],
        "policy": policy,
        "max_history_lag": 2,
    }
    return payload


def _transport_query() -> dict[str, object]:
    response = _response_query(_MEAN_CURVE_VALUES)["response"]
    return {
        "transport": {
            "response": response,
            "source_population": "trial",
            "target_population": "target",
            "source_experiments": [0],
        }
    }


def _interference_query(assignment: object, exposure: object) -> dict[str, object]:
    return {
        "interference": {
            "assignment": assignment,
            "exposure": exposure,
            "functional": {
                "exposure_contrast": {
                    "outcome": 1,
                    "from": {"own": 0.0, "neighbors": 0.0},
                    "to": {"own": 0.0, "neighbors": 1.0},
                }
            },
            "probability_draws": 500,
        }
    }


def _composite_analysis() -> dict[str, object]:
    query = _response_query(
        {"average_derivative": {"outcome": 1, "treatment": 0, "weighting": "observed"}}
    )
    return {
        "query": query,
        "identification": {
            "status": "nonparametrically_identified",
            "query": query,
            "estimands": [],
            "arena": {"var_sets": [], "interventions": [], "lists": [], "nodes": []},
            "derivation": [],
            "required_assumptions": [],
            "diagnostics": [],
            "candidates_examined": 0,
            "sets_returned": 0,
        },
        "estimate": 1.0,
        "standard_error": 0.2,
        "assumptions": [],
        "diagnostics": [],
        "refutations": [],
        "response": None,
        "posterior_artifact": None,
        "mediation_grid": None,
        "structural_response": None,
    }


def _query_cases() -> list[object]:
    cases = []
    for index, functional in enumerate(_RESPONSE_FUNCTIONALS):
        cases.append(
            pytest.param(
                "query",
                _response_query(functional),
                ["a", "b", "y"],
                "response-query",
                True,
                id=f"response-functional-{_label(index, functional)}",
            )
        )
    cases.append(
        pytest.param(
            "query",
            _response_query(_MEAN_CURVE_VALUES),
            ["a", "y"],
            "response-query",
            False,
            id="mean-curve-values-public-api",
        )
    )
    for index, (observation, assumptions) in enumerate(_OBSERVATION_VARIANTS):
        cases.append(
            pytest.param(
                "query",
                _observation_query(observation, assumptions),
                ["a", "x", "y", "observed", "censor", "event"],
                "observation-query",
                False,
                id=f"observation-{_label(index, observation)}",
            )
        )
    for index, functional in enumerate(_GRID_AND_SCALE_FUNCTIONALS):
        cases.append(
            pytest.param(
                "query",
                _response_query(functional),
                ["a", "y"],
                "response-options",
                False,
                id=f"grid-or-scale-{_label(index, functional)}",
            )
        )
    for index, policy in enumerate(_TEMPORAL_POLICIES):
        cases.append(
            pytest.param(
                "query",
                _temporal_query(policy),
                ["a", "y"],
                "temporal-query",
                False,
                id=f"temporal-policy-{_label(index, policy)}",
            )
        )
    cases.append(
        pytest.param("query", _transport_query(), ["a", "y"], "q", False, id="transport-query")
    )
    index = 0
    for assignment in (
        {"bernoulli": {"probabilities": [0.4, 0.6]}},
        {"complete_randomization": {"treated": 2}},
        {"cluster_randomization": {"clusters": [0, 0, 1, 1], "treated_clusters": 1}},
    ):
        for exposure in (
            "own_treatment",
            "neighbor_count",
            "neighbor_fraction",
            "weighted_neighbor_exposure",
            {"custom": "registry.mapping"},
        ):
            cases.append(
                pytest.param(
                    "query",
                    _interference_query(assignment, exposure),
                    ["a", "y"],
                    "q",
                    False,
                    id=f"interference-{_label(index, assignment)}-{_label(index, exposure)}",
                )
            )
            index += 1
    cases.append(
        pytest.param(
            "analysis_result",
            _composite_analysis(),
            ["a", "y"],
            "first",
            True,
            id="composite-analysis-result",
        )
    )
    return cases


@pytest.mark.parametrize(("kind", "payload", "names", "artifact_id", "reencode"), _query_cases())
def test_query_and_analysis_payloads_round_trip_through_rust_and_python(
    kind: str, payload: dict[str, object], names: list[str], artifact_id: str, reencode: bool
) -> None:
    encoded = artifacts.dumps(kind, payload, variable_names=names, artifact_id=artifact_id)  # type: ignore[arg-type]
    assert isinstance(encoded, bytes)
    decoded = artifacts.loads(encoded)
    assert decoded.format_version == (0, 5)
    assert decoded.to_dict()["payload"] == payload
    assert decoded.artifact_id == artifact_id
    if reencode:
        again = artifacts.loads(
            artifacts.dumps(
                decoded.payload_kind,
                decoded.to_dict()["payload"],
                variable_names=decoded.variable_names,
                artifact_id=decoded.artifact_id,
            )
        )
        assert again == decoded
        renamed = artifacts.loads(
            artifacts.dumps(
                decoded.payload_kind,
                decoded.payload,
                variable_names=decoded.variable_names,
                artifact_id=f"{artifact_id}-again",
            )
        )
        assert renamed.payload == decoded.payload
        assert renamed.payload_kind == kind


@pytest.mark.parametrize(
    ("estimand", "status", "estimate", "uncertainty", "support_dim", "variable_names"),
    [
        (
            _MEAN_CURVE,
            "nonparametrically_identified",
            {"point_identified": _SURFACE},
            "none",
            1,
            ["a", "y"],
        ),
        (
            _MEAN_CURVE,
            "nonparametrically_identified",
            {"point_identified": _SURFACE},
            {
                "pointwise_band": {
                    "level": 0.95,
                    "lower": [0.0, 1.0],
                    "upper": [1.0, 2.0],
                    "interpretation": "confidence",
                }
            },
            1,
            ["a", "y"],
        ),
        (
            _MEAN_CURVE,
            "nonparametrically_identified",
            {"point_identified": _SURFACE},
            {
                "simultaneous_band": {
                    "level": 0.95,
                    "lower": [0.0, 1.0],
                    "upper": [1.0, 2.0],
                    "replicates": 500,
                    "interpretation": "confidence",
                }
            },
            1,
            ["a", "y"],
        ),
        (
            _MEAN_CURVE,
            "nonparametrically_identified",
            {"point_identified": _SURFACE},
            {
                "identified_envelope_band": {
                    "level": 0.95,
                    "lower_outer": [0.0, 1.0],
                    "upper_outer": [1.0, 2.0],
                    "interpretation": "confidence",
                }
            },
            1,
            ["a", "y"],
        ),
        (
            _MEAN_CURVE,
            "nonparametrically_identified",
            {"point_identified": _SURFACE},
            {"posterior": {"artifact_id": "posterior-1"}},
            1,
            ["a", "y"],
        ),
        (
            _MEAN_CURVE,
            "partially_identified",
            {"partially_identified": _ENVELOPE},
            "none",
            1,
            ["a", "y"],
        ),
        (
            {"average_derivative": {"outcome": 1, "treatment": 0, "weighting": "observed"}},
            "nonparametrically_identified",
            {"point_identified": {"scalar": 1.0}},
            {
                "scalar": {
                    "standard_error": 0.1,
                    "level": 0.95,
                    "lower": 0.8,
                    "upper": 1.2,
                    "interpretation": "confidence",
                }
            },
            1,
            ["a", "y"],
        ),
        (
            {
                "directional_derivative": {
                    "outcomes": [1],
                    "treatments": [0],
                    "at": [0.5],
                    "direction": [1.0],
                }
            },
            "partially_identified",
            {"partially_identified": {"vector": [1.0]}},
            "none",
            1,
            ["a", "y"],
        ),
        (
            {
                "jacobian": {
                    "outcomes": [2],
                    "treatments": [0, 1],
                    "at": [0.5, 1.0],
                    "scale": "identity",
                }
            },
            "nonparametrically_identified",
            {
                "point_identified": {
                    "jacobian": {"outcomes": 1, "treatments": 2, "values": [1.0, 2.0]}
                }
            },
            "none",
            2,
            ["a", "b", "y"],
        ),
        (
            _MEAN_CURVE,
            "graph_dependent",
            {"graph_dependent": [[7, _SURFACE], [9, _SURFACE]]},
            "none",
            1,
            ["a", "y"],
        ),
        (
            _MEAN_CURVE,
            "not_identified",
            {"unidentified": {"certificate": "not identified"}},
            "none",
            1,
            ["a", "y"],
        ),
    ],
)
def test_every_response_result_wire_variant_round_trips(
    estimand: object,
    status: str,
    estimate: object,
    uncertainty: object,
    support_dim: int,
    variable_names: list[str],
) -> None:
    payload = _response_result(
        estimand=estimand,
        status=status,
        estimate=estimate,
        uncertainty=uncertainty,
        support_dim=support_dim,
    )
    decoded = artifacts.loads(
        artifacts.dumps(
            "response_result",
            payload,
            variable_names=variable_names,
            artifact_id="response",
        )
    )
    assert decoded.to_dict()["payload"] == payload


def test_response_assumption_evidence_crosses_rust_and_python_without_loss() -> None:
    payload = _response_result(
        estimand={"average_derivative": {"outcome": 1, "treatment": 0, "weighting": "observed"}},
        status="identified_under_parametric_restrictions",
        estimate={"point_identified": {"scalar": 1.0}},
        uncertainty="none",
    )
    payload["assumptions"] = [
        {
            "assumption": {
                "parametric_restriction": {
                    "id": "linear.outcome",
                    "description": "linear conditional outcome model",
                }
            },
            "source": "derived:model-check-7",
            "scope": "identification",
            "status": "untestable",
        }
    ]
    decoded = artifacts.loads(
        artifacts.dumps(
            "response_result",
            payload,
            variable_names=["a", "y"],
            artifact_id="parametric-response",
        )
    )
    assert decoded.to_dict()["payload"] == payload


def test_temporal_response_result_crosses_rust_and_python() -> None:
    """The 0.4 result wire retains dose × horizon geometry and I(h) metadata."""
    payload = _response_result(
        estimand=_MEAN_CURVE,
        status="nonparametrically_identified",
        estimate={
            "point_identified": {
                "surface": {
                    "grid": [0.0, 1.0, 0.0, 3.0, 1.0, 1.0, 1.0, 3.0],
                    "dimension": 2,
                    "mean": [1.0, 1.5, 2.0, 2.5],
                }
            }
        },
        uncertainty={
            "pointwise_band": {
                "level": 0.95,
                "lower": [0.5, 1.0, 1.5, 2.0],
                "upper": [1.5, 2.0, 2.5, 3.0],
                "interpretation": "confidence",
            }
        },
        support_dim=2,
    )
    support = payload["support"]
    assert isinstance(support, dict)
    support["point_status"] = ["supported"] * 4
    payload["horizon_identification"] = [
        {
            "horizon": horizon,
            "identification_status": "nonparametrically_identified",
            "method": "temporal.backdoor.unfolded",
            "adjustment": [{"variable": 0, "offset": -1}],
        }
        for horizon in (1, 3)
    ]

    decoded = artifacts.loads(
        artifacts.dumps(
            "response_result",
            payload,
            variable_names=["a", "y"],
            artifact_id="temporal-response",
        )
    )
    assert decoded.format_version == (0, 5)
    assert decoded.to_dict()["payload"] == payload


@pytest.mark.parametrize(
    ("kind", "payload", "variable_names"),
    [
        (
            "transport_identification",
            {
                "not_certified": {
                    "reason": "subset",
                    "witness": [0],
                    "message": "no impossibility claim",
                }
            },
            ["a", "y"],
        ),
        (
            "transport_identification",
            {
                "transportable": {
                    "formula": {
                        "standardize": {
                            "over": [2],
                            "source_response": {
                                "population": "trial",
                                "variables": [1],
                                "conditioned_on": [2],
                                "interventions": [0],
                            },
                            "target_law": {
                                "population": "target",
                                "variables": [2],
                                "conditioned_on": [],
                                "interventions": [],
                            },
                        }
                    },
                    "certificate": {
                        "rule": "transport.sid.standardize",
                        "selection_targets": [2],
                        "premises": ["selection is blocked by the standardized variables"],
                    },
                }
            },
            ["a", "y", "z"],
        ),
        (
            "transport_identification",
            {
                "transportable": {
                    "formula": {
                        "recursive_factorization": {
                            "sum_out": [2],
                            "factors": [
                                {
                                    "population": "target",
                                    "variables": [2],
                                    "conditioned_on": [],
                                    "interventions": [],
                                },
                                {
                                    "population": "trial",
                                    "variables": [1],
                                    "conditioned_on": [2],
                                    "interventions": [],
                                },
                            ],
                        }
                    },
                    "certificate": {
                        "rule": "transport.sid.target_g_formula",
                        "selection_targets": [2],
                        "premises": ["the target factorization identifies the response"],
                    },
                }
            },
            ["a", "y", "z"],
        ),
        (
            "transport_identification",
            {
                "transportable": {
                    "formula": {
                        "direct": {
                            "population": "trial",
                            "variables": [1],
                            "conditioned_on": [],
                            "interventions": [0],
                        }
                    },
                    "certificate": {
                        "rule": "transport.sid.direct",
                        "selection_targets": [],
                        "premises": ["same mechanism"],
                    },
                }
            },
            ["a", "y"],
        ),
        (
            "transport_estimate",
            {
                "ipw": 1.1,
                "aipw": 1.0,
                "selection_overlap": {
                    "probability_min": 0.2,
                    "probability_max": 0.8,
                    "effective_sample_size": 20.0,
                    "extreme_weight_count": 1,
                },
                "treatment_overlap": {
                    "probability_min": 0.3,
                    "probability_max": 0.7,
                    "effective_sample_size": 24.0,
                    "extreme_weight_count": 0,
                },
            },
            ["a", "y"],
        ),
        (
            "interference_estimate",
            {
                "contrast": {
                    "horvitz_thompson": 1.0,
                    "hajek": 0.9,
                    "conservative_variance": 0.2,
                },
                "from_probability_method": "exact",
                "to_probability_method": {"monte_carlo": {"draws": 500, "seed": 7}},
                "minimum_exposure_probability": 0.1,
            },
            ["a", "y"],
        ),
    ],
)
def test_transport_and_interference_result_artifacts(
    kind: str, payload: dict[str, object], variable_names: list[str]
) -> None:
    decoded = artifacts.loads(
        artifacts.dumps(kind, payload, variable_names=variable_names, artifact_id="result")  # type: ignore[arg-type]
    )
    assert decoded.to_dict()["payload"] == payload


def test_identified_set_interval_survives_export_and_reencode() -> None:
    """Format 0.5: a class-aware Pulse result keeps its Imbens-Manski interval."""
    import antecedent
    import numpy as np

    rng = np.random.default_rng(3)
    n = 240
    z = rng.normal(size=n)
    t = 0.5 * z + rng.normal(size=n)
    y = np.zeros(n)
    y[1:] = 0.8 * t[:-1] + 0.6 * z[:-1] + 0.5 * rng.normal(size=n - 1)
    data = {"t": t, "y": y, "z": z}
    graph = antecedent.graph.TemporalCpdag.from_lagged_edges(
        ["t", "y", "z"], [("z", 1, "y", 0), ("t", 1, "y", 0)], [("z", 1, "t", 1)]
    )
    prepared = antecedent.prepare(
        data,
        graph=graph,
        query=antecedent.PulseEffect("t", "y", treatment_lag=1, horizon_steps=1, active_level=1.0),
        inference=antecedent.Frequentist(bootstrap=60),
        refute=False,
        execution=antecedent.Execution(seed=5),
    )
    outcome = antecedent.estimate(prepared)
    result = require_success(outcome)
    assert result.structural_identified_set_interval is not None
    assert result.structural_identified_set_interval_method == "imbens_manski_shared_block"
    assert result.structural_identified_set_interval_truncated is False

    decoded = artifacts.loads(bytes(outcome.export()))
    assert decoded.format_version == (0, 5)
    interval = decoded.to_dict()["payload"]["structural_response"]["identified_set_interval"]
    assert interval["method"] == "imbens_manski_shared_block"
    # A complete CPDAG enumeration: the truncation flag is omitted (false).
    assert "truncated" not in interval
    assert (interval["lower"], interval["upper"]) == pytest.approx(
        result.structural_identified_set_interval
    )
    assert interval["level"] == pytest.approx(result.structural_identified_set_interval_level)
    assert interval["lower"] <= interval["bound_lower"] <= interval["bound_upper"]
    assert interval["bound_upper"] <= interval["upper"]
    assert interval["completions"] == 2

    again = artifacts.loads(
        artifacts.dumps(
            decoded.payload_kind,
            decoded.to_dict()["payload"],
            variable_names=decoded.variable_names,
            artifact_id="again",
        )
    )
    assert again.to_dict()["payload"] == decoded.to_dict()["payload"]

    corrupt = json.loads(json.dumps(decoded.to_dict()["payload"]))
    corrupt["structural_response"]["identified_set_interval"]["level"] = 1.5
    with pytest.raises(CausalSerializationError, match="identified-set interval"):
        artifacts.dumps(
            decoded.payload_kind,
            corrupt,
            variable_names=decoded.variable_names,
            artifact_id="corrupt",
        )


def test_a_model_bundle_round_trips_its_names_edges_and_mechanism_slots() -> None:
    mechanisms = [
        ("constant", 1.5, None, None),
        ("linear_gaussian", 0.5, [2.0], 0.3),
    ]
    encoded = bytes(model.encode_model_bundle(["x", "y"], [(0, 1)], mechanisms))
    assert len(encoded) > 0
    names, edges, slots = model.decode_model_bundle(encoded)
    assert list(names) == ["x", "y"]
    assert [tuple(edge) for edge in edges] == [(0, 1)]
    assert slots == len(mechanisms)
    # The same declaration encodes to the same bytes; another edge set is another artifact.
    assert bytes(model.encode_model_bundle(["x", "y"], [(0, 1)], mechanisms)) == encoded
    edgeless = [("constant", 1.5, None, None), ("linear_gaussian", 0.5, [], 0.3)]
    other = bytes(model.encode_model_bundle(["x", "y"], [], edgeless))
    assert other != encoded
    assert [tuple(edge) for edge in model.decode_model_bundle(other)[1]] == []


def test_a_model_bundle_refuses_a_bad_edge_and_bytes_that_are_not_a_bundle() -> None:
    with pytest.raises(CausalSerializationError, match="unknown dense node 5"):
        model.encode_model_bundle(["x", "y"], [(0, 5)], [("constant", 0.0, None, None)] * 2)
    encoded = bytes(
        model.encode_model_bundle(["x", "y"], [(0, 1)], [("constant", 0.0, None, None)] * 2)
    )
    with pytest.raises(CausalSerializationError):
        model.decode_model_bundle(b"not a model bundle")
    damaged = bytearray(encoded)
    damaged[len(damaged) // 2] ^= 0x55
    with pytest.raises(CausalSerializationError):
        model.decode_model_bundle(bytes(damaged))
    with pytest.raises(CausalSerializationError):
        model.decode_model_bundle(encoded[:20])
