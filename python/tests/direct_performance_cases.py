"""Frozen synthetic data-generating processes for exact Python producer measurements."""

from random import Random

from antecedent import experiment
from antecedent.outcomes import require_success


def test_switchback_effect_performance():
    return {
        "field": ["effect"],
        "criterion": "absolute_error",
        "tolerance": 0.30,
        "minimum_success": 0.90,
        "sizes": [16, 32, 64],
        "replicates": 400,
        "seed": 3176401,
        "trial": switchback_gaussian_period_noise,
    }


def switchback_gaussian_period_noise(size: int, seed: int):
    rng = Random(seed)
    true_itt = 2.0
    sequences, periods, assignment, outcomes = [], [], [], []
    for sequence in range(size // 4):
        first = bool(rng.getrandbits(1))
        baseline = rng.gauss(0.0, 1.0)
        for period, active in enumerate((first, not first, not first, first)):
            sequences.append(f"s{sequence}")
            periods.append(f"p{period}")
            assignment.append(active)
            outcomes.append(baseline + true_itt * active + rng.gauss(0.0, 0.3))
    design = experiment.SwitchbackDesign(assignment, sequences, periods, [0.5] * size)
    return require_success(
        experiment.SwitchbackEffect("y", design).estimate({"y": outcomes})
    ), true_itt
