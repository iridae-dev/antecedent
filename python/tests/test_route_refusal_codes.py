"""Prepare-time routing refusals come from the engine with their reason codes."""

from __future__ import annotations

import antecedent
import numpy as np
import pandas as pd
import pytest
from antecedent import _reason_details as reason_details
from antecedent import intervention
from antecedent.errors import (
    CausalCompileError,
    CausalError,
    CausalUnsupportedError,
    StrategyIncompatible,
    StructuredRefusal,
)
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success


def _survival_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "duration": [1, 2, 3, 4, 2, 4, 4, 6],
            "event": [1, 0, 1, 0, 1, 1, 0, 1],
            "treated": [0, 0, 0, 0, 1, 1, 1, 1],
            "w": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


def _reason(error: pytest.ExceptionInfo[BaseException]) -> str | None:
    return getattr(error.value, "reason_code", None)


def test_survival_requires_randomization_with_a_route_code() -> None:
    query = antecedent.survival.SurvivalOutcome(
        "duration", "event", "treated", tau=4, observation_assumption=IndependentGiven(())
    )
    with pytest.raises(CausalError, match="requires randomized=True") as error:
        require_success(antecedent.analyze(_survival_data(), query=query))
    assert _reason(error) == "route_not_supported"


def test_survival_conditioning_without_known_censoring_is_refused() -> None:
    # Conditioning without a known censoring law is refused when the query is declared: the
    # unadjusted route reads only the marginal assumption.
    with pytest.raises(ValueError, match="accepts only marginal IndependentGiven"):
        antecedent.survival.SurvivalOutcome(
            "duration",
            "event",
            "treated",
            tau=4,
            randomized=True,
            observation_assumption=IndependentGiven(("w",)),
        )


def test_admg_conditional_refuses_a_backdoor_identifier_with_a_strategy_code() -> None:
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {"t": rng.normal(size=60), "y": rng.normal(size=60), "m": rng.normal(size=60)}
    )
    graph = antecedent.Admg.from_edges(["t", "y", "m"], [("t", "y"), ("m", "y")])
    with pytest.raises(CausalUnsupportedError) as error:
        require_success(
            antecedent.analyze(
                data,
                graph=graph,
                query=antecedent.ConditionalEffect("t", "y", "m"),
                identifier="backdoor.adjustment",
            )
        )
    assert _reason(error) == "strategy_incompatible"


def test_survival_missing_conditional_columns_carry_the_detail() -> None:
    query = antecedent.survival.SurvivalOutcome(
        "duration",
        "event",
        "treated",
        tau=4,
        randomized=True,
        observation_assumption=IndependentGiven(("entry", "censor")),
        stratified_censoring=antecedent.survival.StratifiedCensoringSurvival(
            "entry", "censor", (0.5, 0.5), 0.05
        ),
    )
    with pytest.raises(StructuredRefusal) as error:
        require_success(antecedent.analyze(_survival_data(), query=query))
    assert error.value.reason_code == "route_not_supported"
    assert (
        error.value.detail == reason_details.survival.CONDITIONAL_OBSERVATION_IDENTIFICATION_INPUTS
    )


def test_survival_missing_known_censoring_columns_are_refused() -> None:
    query = antecedent.survival.SurvivalOutcome(
        "duration",
        "event",
        "treated",
        tau=4,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=antecedent.survival.KnownCensoringSurvival(
            times=(0.0, 2.0, 4.0), columns=("c0", "c2", "c4"), minimum_probability=0.01
        ),
    )
    with pytest.raises(CausalError, match="columns are missing") as error:
        require_success(antecedent.analyze(_survival_data(), query=query))
    assert _reason(error) == "route_not_supported"


def test_strategy_incompatible_is_caught_by_each_class_it_was_raised_as() -> None:
    assert issubclass(StrategyIncompatible, CausalCompileError)
    assert issubclass(StrategyIncompatible, CausalUnsupportedError)
    assert issubclass(StrategyIncompatible, ValueError)
    data = {"a": np.arange(40, dtype=float), "y": np.arange(40, dtype=float)}
    query = antecedent.InterventionResponse("y", intervention=intervention.Set("a", 1.0))
    with pytest.raises(StrategyIncompatible) as error:
        require_success(
            antecedent.analyze(
                data, query=query, graph=[("a", "y")], estimator="response.kennedy_dr"
            )
        )
    assert error.value.reason_code == "strategy_incompatible"


def test_a_resource_limit_refusal_is_also_the_resource_error_class() -> None:
    import pickle

    from antecedent.errors import CausalResourceError

    refusal = StructuredRefusal(
        {
            "code": "execution_resource_limit",
            "detail": reason_details.evidence_ledger.LIMIT_EXCEEDED,
            "message": "synthesis work limit",
        }
    )
    assert isinstance(refusal, CausalResourceError)
    assert isinstance(refusal, CausalUnsupportedError)
    assert refusal.reason_code == "execution_resource_limit"
    restored = pickle.loads(pickle.dumps(refusal))
    assert isinstance(restored, CausalResourceError)
    assert restored.detail == reason_details.evidence_ledger.LIMIT_EXCEEDED
