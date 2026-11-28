"""Prespecified point-performance assays for the three public direct DiD estimators."""

from random import Random

from antecedent.quasi import (
    DifferenceInDifferences,
    StaggeredAdoption,
    estimate_categorical_did,
    estimate_did,
    estimate_group_time_att,
)


def _point_plan(field, trial, seed):
    return {
        "field": field,
        "criterion": "absolute_error",
        "tolerance": 0.5,
        "minimum_success": 0.90,
        "sizes": [48, 96, 192],
        "replicates": 400,
        "seed": seed,
        "trial": trial,
    }


def test_binary_did_performance():
    return _point_plan(["estimate"], binary_cross_section, 731920)


def test_staggered_att_performance():
    return _point_plan(["effects", 0, "estimate"], adoption_period_att, 624830)


def test_categorical_did_performance():
    return _point_plan(["contrasts", 1, "estimate"], third_arm_contrast, 420193)


def _cross_section(size, rng, effects):
    """Balanced independent cross-sections with parallel untreated mean trends."""
    data = {"group": [], "post": [], "y": []}
    for i in range(size):
        group, post = (i // 2) % len(effects), bool(i % 2)
        data["group"].append(group)
        data["post"].append(post)
        data["y"].append(3.0 + group + 0.75 * post + effects[group] * post + rng.gauss(0, 0.5))
    return data


def binary_cross_section(size, seed):
    effect = 1.5
    data = _cross_section(size, Random(seed), [0, effect])
    return estimate_did(data, DifferenceInDifferences("y", "group", "post")), effect


def third_arm_contrast(size, seed):
    effects = [0, 1.0, -1.5]
    data = _cross_section(size, Random(seed), effects)
    result = estimate_categorical_did(data, DifferenceInDifferences("y", "group", "post"), reference=0)
    assert result.contrasts[1].level == 2
    return result, effects[2]


def adoption_period_att(size, seed):
    """Score ATT(2,2) on balanced panels with a shared untreated time trend."""
    rng = Random(seed)
    data = {"id": [], "period": [], "cohort": [], "y": []}
    effect = 2.0
    for subject in range(size // 3):
        cohort = (0, 2, 3)[subject % 3]
        intercept = rng.gauss(0, 1)
        for period in (1, 2, 3):
            active = cohort > 0 and period >= cohort
            data["id"].append(str(subject))
            data["period"].append(period)
            data["cohort"].append(cohort)
            data["y"].append(intercept + period + effect * active + rng.gauss(0, 0.5))
    result = estimate_group_time_att(data, StaggeredAdoption("y", "id", "period", "cohort"))
    assert (result.effects[0].cohort, result.effects[0].period) == (2, 2)
    return result, effect
