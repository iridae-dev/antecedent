"""The multi-level difference-in-differences contrast against an exact rational reference.

``generate_categorical_did_reference.py`` forms every figure in ``Fraction`` arithmetic from the
definitions (cell means, change-score means, the cluster score sandwich with its G/(G-1)
factor, the odds-weighted augmented comparison). The cases are unbalanced groups with a two-subject
level, tied changes (a level of zero variance), a 1e8 outcome offset and string levels with a
non-smallest reference.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import CausalError, CausalValueError
from antecedent.outcomes import require_success
from antecedent.quasi import (
    AugmentedPanelDiD,
    DifferenceInDifferences,
    PanelDifferenceInDifferences,
    estimate_categorical_did,
    estimate_did,
)

from _repo_text import load_json

CASES = load_json(Path(__file__).parent / "fixtures" / "categorical_did_reference.json")["cases"]


def exact(text: str) -> Fraction:
    numerator, denominator = text.split("/")
    return Fraction(int(numerator), int(denominator))


def close(got: float, want: Fraction, rel: float, what: str) -> None:
    want = float(want)
    assert abs(got - want) <= rel * max(abs(want), 1e-300) + 1e-12, f"{what}: got {got} want {want}"


def long_panel(case):
    ids, y, group, after = [], [], [], []
    for index, (pre, post, level) in enumerate(case["subjects"]):
        for value, period in ((pre, False), (post, True)):
            ids.append(f"s{index}")
            y.append(float(value))
            group.append(level)
            after.append(period)
    return {"y": np.array(y), "id": ids, "group": group, "after": after}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
@pytest.mark.usefixtures("raw_native_diagnostics")
def test_the_two_by_two_contrast_of_every_level_equals_the_exact_cell_mean_reference(case):
    _check_two_by_two_reference(case)


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_categorical_did_exact_reference_cases():
    assert CASES
    for case in CASES:
        _check_two_by_two_reference(case)


def _check_two_by_two_reference(case):
    data = long_panel(case)
    fit = estimate_categorical_did(
        data, DifferenceInDifferences("y", "group", "after"), reference=case["reference"]
    )
    assert fit.reference == case["reference"]
    assert {entry.level for entry in fit.contrasts} == {
        entry["level"] for entry in case["contrasts"].values()
    }
    for entry in fit.contrasts:
        want = case["contrasts"][str(entry.level)]
        close(
            entry.estimate,
            exact(want["did_2x2"]),
            1e-12 if case["name"] != "offset_four_string_levels" else 1e-7,
            f"{case['name']} {entry.level}",
        )
        assert entry.standard_error is None


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_panel_contrast_and_cluster_standard_error_equal_the_exact_reference(case):
    data = long_panel(case)
    fit = estimate_categorical_did(
        data,
        PanelDifferenceInDifferences("y", "id", "group", "after"),
        reference=case["reference"],
    )
    assert fit.design == "categorical_balanced_two_period_panel"
    for entry in fit.contrasts:
        want = case["contrasts"][str(entry.level)]
        rel = 1e-7 if case["name"] == "offset_four_string_levels" else 1e-9
        close(entry.estimate, exact(want["panel"]), rel, f"{case['name']} {entry.level} estimate")
        variance = float(exact(want["panel_variance"]))
        close(
            entry.standard_error,
            Fraction(math.sqrt(variance)),
            1e-6 if rel > 1e-8 else 1e-9,
            f"{case['name']} {entry.level} se",
        )
        assert entry.level_units == want["level_subjects"]
        assert entry.reference_units == want["reference_subjects"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_augmented_panel_contrast_equals_the_exact_odds_weighted_reference(case):
    n = len(case["subjects"])
    data = {
        "pre": np.array([float(row[0]) for row in case["subjects"]]),
        "post": np.array([float(row[1]) for row in case["subjects"]]),
        "id": [f"s{i}" for i in range(n)],
        "group": [row[2] for row in case["subjects"]],
        "p": np.array(case["propensity"]),
        "m": np.array(case["prediction"]),
    }
    query = AugmentedPanelDiD("pre", "post", "id", "group", "p", "m", True)
    levels = [entry["level"] for entry in case["contrasts"].values()]
    fit = estimate_categorical_did(
        data, query, reference=case["reference"], nuisance={level: ("p", "m") for level in levels}
    )
    for entry in fit.contrasts:
        want = case["contrasts"][str(entry.level)]
        rel = 1e-6 if case["name"] == "offset_four_string_levels" else 1e-9
        close(entry.estimate, exact(want["augmented"]), rel, f"{case['name']} {entry.level}")


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_a_binary_treated_column_still_matches_the_binary_kernel_bit_for_bit():
    case = CASES[0]
    data = long_panel(case)
    keep = [g in (0, 1) for g in data["group"]]
    subset = {
        "y": data["y"][keep],
        "id": [v for v, k in zip(data["id"], keep, strict=False) if k],
        "group": [g == 1 for g, k in zip(data["group"], keep, strict=False) if k],
        "after": [v for v, k in zip(data["after"], keep, strict=False) if k],
    }
    query = DifferenceInDifferences("y", "group", "after")
    binary = estimate_did(subset, query).estimate
    categorical = estimate_categorical_did(
        {**subset, "group": [int(g) for g in subset["group"]]}, query, reference=0
    )
    assert categorical.contrast(1).estimate == binary
    panel = require_success(
        ant.analyze(subset, query=PanelDifferenceInDifferences("y", "id", "group", "after"))
    ).panel_did
    categorical_panel = estimate_categorical_did(
        {**subset, "group": [int(g) for g in subset["group"]]},
        PanelDifferenceInDifferences("y", "id", "group", "after"),
        reference=0,
    )
    assert categorical_panel.contrast(1).estimate == panel.estimate
    assert categorical_panel.contrast(1).standard_error == panel.standard_error


def test_the_binary_forms_still_refuse_a_third_level_and_name_the_categorical_contrast():
    data = long_panel(CASES[0])
    with pytest.raises(
        CausalValueError, match="Next attempt: CategoricalDifferenceInDifferences"
    ) as caught:
        estimate_did(data, DifferenceInDifferences("y", "group", "after"))
    assert caught.value.reason_code == "treatment_level_undeclared"
    with pytest.raises(CausalError, match="Next attempt: CategoricalDifferenceInDifferences"):
        require_success(
            ant.analyze(data, query=PanelDifferenceInDifferences("y", "id", "group", "after"))
        )


def test_the_categorical_contrast_refuses_what_it_cannot_read():
    data = long_panel(CASES[0])
    with pytest.raises(CausalValueError) as caught:
        estimate_categorical_did(
            data, PanelDifferenceInDifferences("y", "id", "group", "after"), reference=9
        )
    assert caught.value.reason_code == "treatment_level_undeclared"
    one_level = {**data, "group": [0] * len(data["group"])}
    with pytest.raises(CausalValueError) as caught:
        estimate_categorical_did(
            one_level, PanelDifferenceInDifferences("y", "id", "group", "after")
        )
    assert caught.value.reason_code == "arm_not_populated"
    n = len(CASES[0]["subjects"])
    augmented = {
        "pre": np.zeros(n),
        "post": np.ones(n),
        "id": [f"s{i}" for i in range(n)],
        "group": [row[2] for row in CASES[0]["subjects"]],
        "p": np.full(n, 0.5),
        "m": np.zeros(n),
    }
    with pytest.raises(CausalError) as caught:
        estimate_categorical_did(
            augmented, AugmentedPanelDiD("pre", "post", "id", "group", "p", "m", True)
        )
    assert caught.value.reason_code == "required_option_missing"


def _augmented_case(case):
    n = len(case["subjects"])
    data = {
        "pre": np.array([float(row[0]) for row in case["subjects"]]),
        "post": np.array([float(row[1]) for row in case["subjects"]]),
        "id": [f"s{i}" for i in range(n)],
        "group": [row[2] for row in case["subjects"]],
        "p": np.array(case["propensity"]),
        "m": np.array(case["prediction"]),
    }
    levels = [entry["level"] for entry in case["contrasts"].values()]
    return data, {level: ("p", "m") for level in levels}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
@pytest.mark.usefixtures("raw_native_diagnostics")
def test_the_categorical_query_returns_every_contrast_of_the_deprecated_function(case):
    from antecedent._deprecation import AntecedentDeprecationWarning
    from antecedent.quasi import CategoricalDifferenceInDifferences

    long = long_panel(case)
    augmented, nuisance = _augmented_case(case)
    designs = (
        (long, PanelDifferenceInDifferences("y", "id", "group", "after"), None),
        (long, DifferenceInDifferences("y", "group", "after"), None),
        (augmented, AugmentedPanelDiD("pre", "post", "id", "group", "p", "m", True), nuisance),
    )
    for data, design, nuisance_columns in designs:
        with pytest.warns(
            AntecedentDeprecationWarning, match="antecedent.quasi.estimate_categorical_did"
        ):
            direct = estimate_categorical_did(
                data, design, reference=case["reference"], nuisance=nuisance_columns
            )
        combined = require_success(
            ant.analyze(
                data,
                query=CategoricalDifferenceInDifferences(
                    design, reference=case["reference"], nuisance=nuisance_columns
                ),
            )
        )
        assert combined.reference == direct.reference
        assert combined.design == direct.design
        assert combined.assumptions == direct.assumptions
        assert [entry.level for entry in combined.contrasts] == [
            entry.level for entry in direct.contrasts
        ]
        for got, want in zip(combined.contrasts, direct.contrasts, strict=True):
            assert got.reference == want.reference
            assert got.estimate == want.estimate
            assert got.level_units == want.level_units
            assert got.reference_units == want.reference_units
            if want.standard_error is not None:
                assert got.standard_error == want.standard_error
            assert combined.contrast(got.level) is got


def test_the_categorical_query_is_one_prepared_study_that_rebinds_and_reconfigures():
    from antecedent.execution import Execution
    from antecedent.quasi import CategoricalDifferenceInDifferences

    data = long_panel(CASES[0])
    query = CategoricalDifferenceInDifferences(
        PanelDifferenceInDifferences("y", "id", "group", "after"), reference=0
    )
    study = ant.prepare(data, query=query)
    assert study.refusal is None
    assert tuple(study.members) == ("1", "2")
    first = ant.estimate(study)
    assert first.refusal is None
    again = require_success(ant.estimate(ant.rebind(first.study, data=data)))
    assert [entry.estimate for entry in again.contrasts] == [
        entry.estimate for entry in first.value.contrasts
    ]
    reseeded = ant.reconfigure(first.study, execution=Execution(seed=7))
    assert tuple(reseeded.members) == ("1", "2")
    assert tuple(first.value.export()) == ("1", "2")
    # A declared subset of levels contrasts only those against the reference.
    subset = require_success(
        ant.analyze(
            data,
            query=CategoricalDifferenceInDifferences(
                PanelDifferenceInDifferences("y", "id", "group", "after"),
                reference=0,
                levels=[2],
            ),
        )
    )
    assert [entry.level for entry in subset.contrasts] == [2]
    assert subset.contrast(2).estimate == first.value.contrast(2).estimate


def test_the_categorical_query_refuses_what_it_cannot_read():
    from antecedent.quasi import CategoricalDifferenceInDifferences

    data = long_panel(CASES[0])
    design = PanelDifferenceInDifferences("y", "id", "group", "after")
    with pytest.raises(CausalValueError) as caught:
        ant.prepare(data, query=CategoricalDifferenceInDifferences(design, reference=9))
    assert caught.value.reason_code == "treatment_level_undeclared"
    with pytest.raises(CausalValueError) as caught:
        ant.prepare(data, query=CategoricalDifferenceInDifferences(design, levels=[0, 7]))
    assert caught.value.reason_code == "treatment_level_undeclared"
    with pytest.raises(CausalError) as caught:
        CategoricalDifferenceInDifferences(
            AugmentedPanelDiD("pre", "post", "id", "group", "p", "m", True)
        )
    assert caught.value.reason_code == "required_option_missing"
    study = ant.prepare(data, query=CategoricalDifferenceInDifferences(design, reference=0))
    with pytest.raises(CausalValueError) as caught:
        ant.rebind(study, data={**data, "group": [3] + list(data["group"][1:])})
    assert caught.value.reason_code == "treatment_level_undeclared"
