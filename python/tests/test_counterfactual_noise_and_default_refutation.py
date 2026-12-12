"""Counterfactual noise inference, default refutation of contrast sets and model-operation refute."""

import antecedent as ant
import numpy as np
import pytest
from antecedent import model_operations as mo
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import CausalUnsupportedError
from antecedent.outcomes import require_success

EDGES = [("x", "m"), ("m", "y"), ("x", "y")]


def _data(n: int = 1500, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=3.0, scale=1.0, size=n)
    m = 1.0 + 0.8 * x + rng.normal(scale=0.3, size=n)
    y = 0.5 * m + 0.2 * x + rng.normal(scale=0.1, size=n)
    return {"x": x, "m": m, "y": y}


def test_noise_inference_equals_the_deprecated_contrast_set() -> None:
    data = _data()
    gcm = ant.model.fit_gcm(
        list(data),
        list(data.values()),
        EDGES,
        candidates=["linear", "interactions", "additive_spline"],
    )
    with pytest.warns(AntecedentDeprecationWarning):
        direct = gcm.counterfactual_contrasts(
            ["m", "y"], {"x": 1.0}, {"x": 0.0}, execution=ant.Execution(seed=5)
        )
    compiled = require_success(
        ant.analyze(
            data,
            graph=EDGES,
            query=ant.Counterfactual("x", "m", also_outcomes=("y",)),
            execution=ant.Execution(seed=5),
        )
    )
    assert compiled.noise_inference == direct.noise_inference == "Invertible"


def test_single_outcome_counterfactual_names_its_noise_inference() -> None:
    result = require_success(
        ant.analyze(
            _data(),
            graph=EDGES,
            query=ant.Counterfactual("x", "y"),
            execution=ant.Execution(seed=5),
        )
    )
    assert result.noise_inference == "Invertible"


def test_other_queries_have_no_noise_inference() -> None:
    result = require_success(ant.analyze(_data(), graph=EDGES, query=ant.AverageEffect("x", "y")))
    assert result.noise_inference is None


def test_multi_outcome_counterfactual_refutes_the_contrast_vector_by_default() -> None:
    result = require_success(
        ant.analyze(
            _data(),
            graph=EDGES,
            query=ant.Counterfactual("x", "m", also_outcomes=("y",)),
            execution=ant.Execution(seed=5),
        )
    )
    assert [c.outcome for c in result.counterfactual_contrasts] == ["m", "y"]
    assert result.validation.ran
    assert result.validation.count > 0


def test_multi_outcome_counterfactual_accepts_an_explicit_suite() -> None:
    result = require_success(
        ant.analyze(
            _data(),
            graph=EDGES,
            query=ant.Counterfactual("x", "m", also_outcomes=("y",)),
            refute="cheap",
            execution=ant.Execution(seed=5),
        )
    )
    assert result.validation.ran


@pytest.mark.parametrize("refute", [None, "none"])
def test_model_operation_accepts_a_request_for_no_refutation(refute) -> None:
    options = {} if refute is None else {"refute": refute}
    result = require_success(ant.analyze(_data(), graph=EDGES, query=mo.ArrowStrengths(), **options))
    assert result.arrow_strengths


@pytest.mark.parametrize("refute", ["cheap", "full", True])
def test_model_operation_refuses_an_explicit_refuter_request(refute) -> None:
    with pytest.raises(CausalUnsupportedError) as refused:
        require_success(
            ant.analyze(_data(), graph=EDGES, query=mo.ArrowStrengths(), refute=refute)
        )
    assert refused.value.reason_code == "option_not_applicable"
    assert "refute" in str(refused.value)
