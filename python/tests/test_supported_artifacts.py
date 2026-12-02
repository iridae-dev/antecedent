"""Artifact round trips for supported matrix queries only."""

from __future__ import annotations

import pytest
from antecedent import artifacts

from _repo_text import REPO_ROOT, load_toml

_ROOT = REPO_ROOT
_RECIPES = load_toml(_ROOT / "assurance" / "support" / "generated" / "matrix_recipes.toml")

_QUERY_PAYLOADS: dict[str, tuple[dict[str, object], list[str]]] = {
    "NestedCounterfactualEffect": (
        {
            "nested_counterfactual": {
                "treatment": 0,
                "mediator": 1,
                "outcome": 2,
                "control_bits": 0,
                "active_bits": 4607182418800017408,
            }
        },
        ["t", "m", "y"],
    ),
    "AverageEffect": (
        {
            "average_effect": {
                "treatment": 0,
                "outcome": 1,
                "effect_modifiers": [],
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "target_population": "all_observed",
            }
        },
        ["t", "y"],
    ),
    "ResponseCurve": (
        {
            "response": {
                "functional": {
                    "mean_curve": {
                        "outcome": 1,
                        "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}},
                    }
                },
                "target_population": "all_observed",
                "observation": "complete",
                "observation_assumptions": [],
            }
        },
        ["t", "y"],
    ),
    "ConditionalEffect": (
        {
            "conditional_effect": {
                "inner": {
                    "average_effect": {
                        "treatment": 0,
                        "outcome": 1,
                        "effect_modifiers": [2],
                        "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                        "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                        "target_population": "all_observed",
                    }
                }
            }
        },
        ["t", "y", "w"],
    ),
    "PathSpecificEffect": (
        {
            "path_specific": {
                "treatment": 0,
                "outcome": 1,
                "path_nodes": [2],
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "target_population": "all_observed",
                "max_paths": 64,
                "max_len": 16,
            }
        },
        ["t", "y", "m"],
    ),
    "InterventionalDistribution": (
        {
            "distribution": {
                "outcomes": [1],
                "interventions": [{"set": {"variable": 0, "value": {"float64": 1.0}}}],
                "conditioning": [],
                "target_population": "all_observed",
            }
        },
        ["t", "y"],
    ),
    "InterventionResponse": (
        {
            "response": {
                "functional": {
                    "intervention_response": {
                        "outcome": 1,
                        "interventions": [{"set": {"variable": 0, "value": {"float64": 0.25}}}],
                    }
                },
                "target_population": "all_observed",
                "observation": "complete",
                "observation_assumptions": [],
            }
        },
        ["t", "y"],
    ),
    "PulseEffect": (
        {
            "temporal_effect": {
                "treatment": 0,
                "outcome": 1,
                "policy": {"pulse": {"at": 0}},
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "horizon_steps": 1,
                "max_history_lag": None,
                "target_population": "all_observed",
            }
        },
        ["t", "y"],
    ),
    "TemporalMediationEffect": (
        {
            "mediation": {
                "treatment": 0,
                "outcome": 2,
                "mediators": [1],
                "contrast": "mediated",
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "target_population": "all_observed",
                "horizons": [1],
            }
        },
        ["t", "m", "y"],
    ),
    "SustainedEffect": (
        {
            "temporal_effect": {
                "treatment": 0,
                "outcome": 1,
                # Single-step: multi-step Sustained is estimator-refused (ADR 0021).
                "policy": {"sustained": {"from": 0, "until": 0}},
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "horizon_steps": 1,
                "max_history_lag": None,
                "target_population": "all_observed",
            }
        },
        ["t", "y"],
    ),
    "TemporalConditionalPulse": (
        {
            "temporal_effect": {
                "treatment": 0,
                "outcome": 1,
                "policy": {"pulse": {"at": 0}},
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "horizon_steps": 1,
                "max_history_lag": None,
                "target_population": "all_observed",
                "effect_modifiers": [2],
            }
        },
        ["t", "y", "w"],
    ),
    "TemporalConditionalSustained": (
        {
            "temporal_effect": {
                "treatment": 0,
                "outcome": 1,
                "policy": {"sustained": {"from": 0, "until": 0}},
                "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
                "active": {"set": {"variable": 0, "value": {"float64": 1.0}}},
                "horizon_steps": 1,
                "max_history_lag": None,
                "target_population": "all_observed",
                "effect_modifiers": [2],
            }
        },
        ["t", "y", "w"],
    ),
}

# Format-0.4 temporal attachment on a response functional. The `temporal` field is
# what distinguishes a supported temporal ResponseCurve / InterventionResponse cell
# from its static namesake, so it needs its own round trip: the entries above cover
# the static shape only (absent `temporal` == static response).
_TEMPORAL_RESPONSE_PAYLOADS: dict[str, dict[str, object]] = {
    "ResponseCurve": {
        "response": {
            "functional": {
                "mean_curve": {
                    "outcome": 1,
                    "treatment": {"variable": 0, "grid": {"values": [0.0, 1.0]}},
                }
            },
            "target_population": "all_observed",
            "observation": "complete",
            "observation_assumptions": [],
            "temporal": {
                "horizons": [1, 2],
                "policy": {"pulse": {"at": 0}},
                "max_history_lag": 2,
            },
        }
    },
    "InterventionResponse": {
        "response": {
            "functional": {
                "intervention_response": {
                    "outcome": 1,
                    "interventions": [{"set": {"variable": 0, "value": {"float64": 1.0}}}],
                }
            },
            "target_population": "all_observed",
            "observation": "complete",
            "observation_assumptions": [],
            # `max_history_lag` omitted on purpose: it is an optional wire field
            # (skip_serializing_if = Option::is_none), so an absent cap must survive
            # the round trip as absent rather than as an explicit null.
            "temporal": {
                "horizons": [1, 2],
                "policy": {"pulse": {"at": 0}},
            },
        }
    },
}


def _supported_queries() -> list[str]:
    return sorted({coordinate.split("/", 1)[0] for coordinate in _RECIPES.get("recipes") or {}})


# Existing query wire shapes for supported derivative / functional cells.
for name, functional in {
    "PointDerivative": {
        "point_derivative": {
            "outcome": 1,
            "treatment": 0,
            "at": 1.0,
            "order": 1,
            "scale": "identity",
        }
    },
    "Elasticity": {
        "point_derivative": {
            "outcome": 1,
            "treatment": 0,
            "at": 1.0,
            "order": 1,
            "scale": "log_log",
        }
    },
    "SemiElasticity": {
        "point_derivative": {
            "outcome": 1,
            "treatment": 0,
            "at": 1.0,
            "order": 1,
            "scale": "log_treatment",
        }
    },
    "AverageDerivative": {
        "average_derivative": {"outcome": 1, "treatment": 0, "weighting": "observed"}
    },
    "DirectionalDerivative": {
        "directional_derivative": {
            "outcomes": [1],
            "treatments": [0],
            "at": [1.0],
            "direction": [1.0],
        }
    },
    "ResponseJacobian": {
        "jacobian": {"outcomes": [1], "treatments": [0], "at": [1.0], "scale": "identity"}
    },
}.items():
    _QUERY_PAYLOADS[name] = (
        {
            "response": {
                "functional": functional,
                "target_population": "all_observed",
                "observation": "complete",
                "observation_assumptions": [],
            }
        },
        ["t", "y"],
    )
_QUERY_PAYLOADS["Counterfactual"] = (
    {
        "counterfactual": {
            "outcomes": [1],
            "interventions": [{"set": {"variable": 0, "value": {"float64": 1.0}}}],
            "control": {"set": {"variable": 0, "value": {"float64": 0.0}}},
            "allow_nested": False,
        }
    },
    ["t", "y"],
)
_QUERY_PAYLOADS["MediationEffect"] = _QUERY_PAYLOADS["TemporalMediationEffect"]
_QUERY_PAYLOADS["AnomalyAttribution"] = (
    {
        "anomaly_attribution": {
            "targets": [1],
            "unit_rows": None,
            "max_units": 100,
            "reference": None,
        }
    },
    ["t", "y"],
)
_QUERY_PAYLOADS["ChangeAttribution"] = (
    {
        "change_attribution": {
            "outcome": 1,
            "baseline": {"time_range": {"start": 0, "end": 40}},
            "comparison": {"time_range": {"start": 40, "end": 80}},
            "components": "mechanisms",
            "allocation": {
                "shapley": {
                    "mode": "monte_carlo",
                    "n": 2000,
                    "max_exact_components": 12,
                    "allow_exact_override": False,
                    "seed": 0,
                }
            },
            "max_components": 64,
        }
    },
    ["t", "y"],
)
_QUERY_PAYLOADS["TransportQuery"] = (
    {
        "transport": {
            "response": _QUERY_PAYLOADS["ResponseCurve"][0]["response"],
            "source_population": "trial",
            "target_population": "target",
            "source_experiments": [0],
        }
    },
    ["t", "y"],
)
_QUERY_PAYLOADS["InterferenceQuery"] = (
    {
        "interference": {
            "assignment": {"bernoulli": {"probabilities": [0.4, 0.6]}},
            "exposure": "neighbor_count",
            "functional": {
                "exposure_contrast": {
                    "outcome": 1,
                    "from": {"own": 0.0, "neighbors": 0.0},
                    "to": {"own": 0.0, "neighbors": 1.0},
                }
            },
            "probability_draws": 500,
        }
    },
    ["t", "y"],
)


@pytest.mark.parametrize("query", _supported_queries())
def test_supported_query_artifact_round_trips(query: str) -> None:
    assert query in _QUERY_PAYLOADS, f"supported query {query} has no artifact payload"
    payload, names = _QUERY_PAYLOADS[query]
    encoded = artifacts.dumps("query", payload, variable_names=names, artifact_id=query)
    decoded = artifacts.loads(encoded)
    assert decoded.to_dict()["payload"] == payload
    again = artifacts.loads(
        artifacts.dumps(
            decoded.payload_kind,
            decoded.to_dict()["payload"],
            variable_names=decoded.variable_names,
            artifact_id=decoded.artifact_id,
        )
    )
    assert again == decoded


@pytest.mark.parametrize("query", sorted(_TEMPORAL_RESPONSE_PAYLOADS))
def test_temporal_response_attachment_round_trips(query: str) -> None:
    """Format-0.4 `temporal` attachment survives encode/decode unchanged."""
    payload = _TEMPORAL_RESPONSE_PAYLOADS[query]
    encoded = artifacts.dumps(
        "query", payload, variable_names=["t", "y"], artifact_id=f"{query}_temporal"
    )
    decoded = artifacts.loads(encoded)
    assert decoded.to_dict()["payload"] == payload
    assert decoded.to_dict()["payload"]["response"]["temporal"]["horizons"] == [1, 2]
    assert decoded.to_dict()["payload"]["response"]["temporal"]["policy"] == {"pulse": {"at": 0}}


def test_response_without_temporal_field_decodes_as_static() -> None:
    """A format-0.3 response payload (no `temporal` key) stays static, not temporal."""
    static_payload, names = _QUERY_PAYLOADS["ResponseCurve"]
    decoded = artifacts.loads(
        artifacts.dumps("query", static_payload, variable_names=names, artifact_id="static")
    )
    assert "temporal" not in decoded.to_dict()["payload"]["response"]
    assert decoded.to_dict()["payload"] == static_payload
