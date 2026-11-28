"""Frozen synthetic performance cases for direct experiment, network, and policy producers."""

from itertools import product
from math import pi, sqrt
from random import Random

from antecedent import experiment, interference, policy
from antecedent.outcomes import require_success


def _point_assay(field, sizes, seed, tolerance, trial, minimum_success=0.90):
    return {
        "field": field,
        "criterion": "absolute_error",
        "tolerance": tolerance,
        "minimum_success": minimum_success,
        "sizes": sizes,
        "replicates": 400,
        "seed": seed,
        "trial": trial,
    }


def test_cuped_performance():
    return _point_assay(["effect"], [96, 192, 384], 3176402, 0.40, cuped_gaussian_covariate)


def cuped_gaussian_covariate(size: int, seed: int):
    rng = Random(seed)
    effect = 1.5
    covariate = [rng.gauss(0, 1) for _ in range(size)]
    assignment = [bool(rng.getrandbits(1)) for _ in range(size)]
    outcomes = [
        effect * active + 0.6 * x + rng.gauss(0, 0.25)
        for active, x in zip(assignment, covariate, strict=True)
    ]
    return experiment.estimate_cuped_effect(outcomes, covariate, assignment, 0.5), effect


def test_ancova_performance():
    return _point_assay(["effect"], [32, 64, 128], 3176403, 0.30, ancova_two_covariates)


def ancova_two_covariates(size: int, seed: int):
    rng = Random(seed)
    effect = 1.8
    x1 = [rng.gauss(0, 1) for _ in range(size)]
    x2 = [rng.gauss(0, 1) for _ in range(size)]
    assignment = [bool(rng.getrandbits(1)) for _ in range(size)]
    outcomes = [
        2.0 + effect * active + 0.8 * left - 0.7 * right + rng.gauss(0, 0.35)
        for active, left, right in zip(assignment, x1, x2, strict=True)
    ]
    ids = [f"subject-{i}" for i in range(size)]
    design = experiment.ExperimentDesign(
        interference.BernoulliAssignment(0.5), assignment, ids, ids
    )
    return experiment.estimate_ancova_effect(
        {"y": outcomes, "x1": x1, "x2": x2},
        outcome="y",
        design=design,
        covariates=("x1", "x2"),
    ), effect


def test_exact_randomization_performance():
    return _point_assay(
        ["exact_two_sided_p_value"],
        [6, 8, 10],
        3176404,
        1e-12,
        randomization_integer_outcome,
        minimum_success=0.99,
    )


def randomization_integer_outcome(size: int, seed: int):
    rng = Random(seed)
    outcomes = [rng.randint(-4, 6) for _ in range(size)]
    assignment = [bool(rng.getrandbits(1)) for _ in range(size)]
    # Under p = 1/2 all treatment vectors are equally likely. The HT statistic is
    # proportional to this integer signed sum, so the two-sided ties are exact.
    cutoff = abs(
        sum((1 if active else -1) * y for active, y in zip(assignment, outcomes, strict=True))
    )
    extreme = sum(
        abs(sum(z * y for z, y in zip(signs, outcomes, strict=True))) >= cutoff
        for signs in product((-1, 1), repeat=size)
    )
    truth = extreme / (1 << size)
    return experiment.exact_randomization_test(outcomes, assignment, 0.5), truth


def test_randomized_interference_performance():
    return _point_assay(
        ["contrast", "hajek"], [128, 256, 512], 3176405, 0.30, randomized_pair_exposure
    )


def randomized_pair_exposure(size: int, seed: int):
    rng = Random(seed)
    own_effect, spillover = 1.4, 0.8
    assignment = [bool(rng.getrandbits(1)) for _ in range(size)]
    outcomes = [
        own_effect * assignment[row] + spillover * assignment[row ^ 1] + rng.gauss(0, 0.35)
        for row in range(size)
    ]
    query = interference.InterferenceQuery(
        interference.BernoulliAssignment(0.5),
        interference.NeighborCount(),
        interference.ExposureContrast(
            "y", interference.ExposureLevel(0.0, 0.0), interference.ExposureLevel(1.0, 1.0)
        ),
    )
    result = interference.estimate(
        {"y": outcomes},
        assignment=assignment,
        edges=[(row ^ 1, row) for row in range(size)],
        query=query,
    )
    return require_success(result), own_effect + spillover


def test_saturation_interference_performance():
    return _point_assay(
        ["total", "hajek"], [192, 384, 768], 3176406, 0.30, randomized_saturation_triads
    )


def randomized_saturation_triads(size: int, seed: int):
    rng = Random(seed)
    cluster_count = size // 3
    high_count = cluster_count // 2
    high = set(rng.sample(range(cluster_count), high_count))
    low_probability, high_probability = 0.3, 0.7
    own_effect, spillover, interaction = 1.5, 1.2, 0.5
    clusters = [row // 3 for row in range(size)]
    saturation = [high_probability if cluster in high else low_probability for cluster in clusters]
    assignment = [rng.random() < probability for probability in saturation]
    edges = []
    outcomes = []
    for row, cluster in enumerate(clusters):
        neighbors = [peer for peer in range(3 * cluster, 3 * cluster + 3) if peer != row]
        edges.extend((peer, row) for peer in neighbors)
        treated_share = sum(assignment[peer] for peer in neighbors) / len(neighbors)
        active = assignment[row]
        outcomes.append(
            own_effect * active
            + spillover * treated_share
            + interaction * active * treated_share
            + rng.gauss(0, 0.20)
        )
    design = interference.SaturationDesign(
        clusters, low_probability, high_probability, high_count, saturation
    )
    result = interference.estimate_saturation_effects(
        {"y": outcomes},
        assignment=assignment,
        edges=edges,
        design=design,
        partial_interference=interference.PartialInterference(clusters),
        exposure=interference.NeighborFraction(),
        outcome="y",
        reference_neighbor_exposure=0.5,
        low_neighbor_exposure=0.0,
        high_neighbor_exposure=1.0,
    )
    return result, own_effect + spillover + interaction


def test_observational_network_performance():
    return _point_assay(["hajek"], [128, 256, 512], 3176407, 0.40, observed_network_strata)


def observed_network_strata(size: int, seed: int):
    rng = Random(seed)
    own_effect, spillover = 1.6, 0.7
    assignment, propensity, outcomes = [], [], []
    for _ in range(size // 2):
        stratum = rng.choice((-1, 1))
        probability = 0.65 if stratum > 0 else 0.35
        active = rng.random() < probability
        assignment.extend([active, active])
        propensity.extend([probability, probability])
        outcomes.extend(
            0.5 * stratum + own_effect * active + spillover * active + rng.gauss(0, 0.30)
            for _ in range(2)
        )
    clusters = [row // 2 for row in range(size)]
    return interference.estimate_observational_network_exposure(
        {"y": outcomes},
        outcome="y",
        assignment=assignment,
        edges=[(row ^ 1, row) for row in range(size)],
        clusters=clusters,
        partial_interference=interference.PartialInterference(clusters),
        exposure=interference.NeighborCount(),
        from_level=interference.ExposureLevel(0.0, 0.0),
        to_level=interference.ExposureLevel(1.0, 1.0),
        propensity_from=[1.0 - probability for probability in propensity],
        propensity_to=propensity,
        propensity_provenance="known",
    ), own_effect + spillover


def test_doubly_robust_policy_performance():
    return _point_assay(
        ["incremental_value"], [96, 192, 384], 3176408, 0.20, threshold_policy_gaussian
    )


def threshold_policy_gaussian(size: int, seed: int):
    rng = Random(seed)
    covariate = [rng.gauss(0, 1) for _ in range(size)]
    actions = [x > 0 for x in covariate]
    propensity = [0.65 if active else 0.35 for active in actions]
    assignment = [rng.random() < probability for probability in propensity]
    mu0 = [1.0 + 0.3 * x for x in covariate]
    mu1 = [mean + 1.25 + 0.2 * x for mean, x in zip(mu0, covariate, strict=True)]
    outcomes = [
        (treated if active else control) + rng.gauss(0, 0.25)
        for active, control, treated in zip(assignment, mu0, mu1, strict=True)
    ]
    estimate = policy.evaluate_policy_doubly_robust(
        {"y": outcomes},
        outcome="y",
        assignment=assignment,
        propensity=propensity,
        mu0=mu0,
        mu1=mu1,
        policy=policy.BinaryPolicy(actions, costs=0.25),
        reference=policy.BinaryPolicy([False] * size),
        evaluation_subject_ids=[f"evaluation-{i}" for i in range(size)],
        training_subject_ids=["separate-nuisance-source"],
    )
    # E[(1 + 0.2X) 1{X > 0}] for a standard Gaussian baseline.
    return estimate, 0.5 + 0.2 / sqrt(2.0 * pi)
