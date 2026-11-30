"""Input validation and NumPy normalization for the typed native objective facade."""

import numpy as np
import pytest
from antecedent import design
from antecedent.errors import CausalDesignError, CausalTypeError, CausalValueError


def test_real_numpy_inputs_retain_native_objective_values():
    objective = design.EffectWidth(np.array([4, 0, 0, 9], dtype=np.float32), np.float32(4), 1, 20)
    assert objective.xtx == (4.0, 0.0, 0.0, 9.0)
    assert isinstance(objective.sigma2, float)
    models = design.ModelDistinction(
        np.array([10, 20]), np.array([[1, 1], [4, 4]], dtype=np.float32)
    )
    assert models.model_ids == (10, 20)
    assert models.log_likelihoods == ((1.0, 1.0), (4.0, 4.0))
    assert isinstance(design.MeasurementColumn(1, [np.int64(1)], np.float32(2)).self_dot, float)


def _effect_width_vector(invalid):
    return design.EffectWidth(invalid, 1.0, 0, 1)


def _effect_width_element(invalid):
    return design.EffectWidth([invalid], 1.0, 0, 1)


def _effect_width_nested(field):
    return design.EffectWidth([1.0], 1.0, 0, 1, **{field: None})


def _model_distinction_nested(field):
    inputs = {"model_ids": [1, 2], "log_likelihoods": [[1.0], [2.0]]}
    inputs[field] = None
    return design.ModelDistinction(**inputs)


def _nested_unlocks(invalid):
    return design.rank_designs(
        [design.Sampling(1)],
        prior=design.StructurePrior.uniform([False]),
        variable_unlocks={0: invalid},
    )


def _monte_carlo_options(invalid):
    return design.rank_designs(
        [design.Sampling(1)],
        objective=design.GraphEntropy(),
        prior=design.StructurePrior.uniform([False]),
        monte_carlo=invalid,
    )


# (case, constructor, exception, message pattern, malformed inputs)
MALFORMED_DESIGN_INPUTS = [
    (
        "boolean_or_complex_vector_element",
        _effect_width_element,
        CausalTypeError,
        r"xtx must contain numbers",
        [True, np.bool_(False), 1 + 2j, np.complex64(1)],
    ),
    (
        "nonfinite_or_overflowing_vector_element",
        _effect_width_element,
        CausalValueError,
        "finite",
        [float("nan"), float("inf"), 10**1000],
    ),
    (
        "flattened_vector_is_not_one_dimensional",
        _effect_width_vector,
        CausalValueError,
        "1-dimensional",
        [np.array(1.0), np.eye(2), np.ones((1, 1, 1))],
    ),
    (
        "missing_nested_effect_information",
        _effect_width_nested,
        CausalTypeError,
        "sequence",
        ["measurement_columns", "environments"],
    ),
    (
        "missing_nested_model_information",
        _model_distinction_nested,
        CausalTypeError,
        "sequence",
        ["model_ids", "log_likelihoods"],
    ),
    (
        "malformed_nested_unlocks",
        _nested_unlocks,
        CausalTypeError,
        "sequence",
        [None, 3, "ids"],
    ),
    (
        "malformed_monte_carlo_options",
        _monte_carlo_options,
        CausalTypeError,
        "MonteCarlo",
        [{}, 3, "config"],
    ),
]


@pytest.mark.parametrize(
    ("construct", "invalid", "error", "match"),
    [
        pytest.param(construct, invalid, error, match, id=f"{case}-{index}")
        for case, construct, error, match, invalids in MALFORMED_DESIGN_INPUTS
        for index, invalid in enumerate(invalids)
    ],
)
def test_malformed_design_inputs_raise_causal_errors(construct, invalid, error, match):
    with pytest.raises(error, match=match):
        construct(invalid)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_callable_utilities_refuse_nonfinite_tables(invalid):
    def utility(actions, outcomes):
        return np.full(len(actions) * len(outcomes), invalid, dtype=np.float64)

    with pytest.raises(CausalDesignError, match="non-finite"):
        design.rank_designs(
            [design.Sampling(1)],
            objective=design.DecisionRegret(
                np.array([0.0, 1.0]),
                utility,
                design.StatePrior.draws([0.25, 0.75]),
                design.BinomialSignal(),
            ),
        )


def test_callable_utilities_retain_original_domain_exception_as_cause():
    original = CausalValueError("utility domain failure")

    def utility(actions, outcomes):
        raise original

    with pytest.raises(CausalDesignError) as caught:
        design.rank_designs(
            [design.Sampling(1)],
            objective=design.DecisionRegret(
                [0.0, 1.0],
                utility,
                design.StatePrior.draws([0.25, 0.75]),
                design.BinomialSignal(),
            ),
        )
    assert caught.value.__cause__ is original
