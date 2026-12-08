"""Policy values under interference: exact enumeration, cluster resampling and refusals."""

import itertools
import math

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import decision
from antecedent.errors import CausalError
from antecedent.interference import (
    NeighborCount,
    NeighborFraction,
    NetworkEdge,
    WeightedNeighborExposure,
    consume_dependent_policy_evaluation,
    evaluate_dependent_policies,
    policy_value_quantity,
)

BASE, OWN, SPILL = 3.0, 1.0, -2.0
SIZE = 4
POPULATION = "wards"
UNITS = "points"
ASSUMPTION = "Saturation was assigned independently of potential outcomes."


def _design(clusters, saturations, *, noise=0.0, effect=0.0, seed=0):
    """Clusters of four whose first ``k`` members are treated; linear exposure-response."""
    rng = np.random.default_rng(seed)
    labels, treatment, outcome = [], [], []
    for cluster in range(clusters):
        k = saturations[cluster % len(saturations)]
        shift = effect * rng.standard_normal()
        for member in range(SIZE):
            labels.append(cluster)
            treatment.append(member < k)
        for member in range(SIZE):
            others = k - (1 if member < k else 0)
            outcome.append(
                BASE
                + OWN * (member < k)
                + SPILL * others / (SIZE - 1)
                + shift
                + noise * rng.standard_normal()
            )
    return labels, treatment, outcome


def _evaluate(labels, treatment, outcome, policies, **overrides):
    table = {"y": outcome, "t": [int(value) for value in treatment], "cluster": labels}
    arguments = {
        "population": POPULATION,
        "outcome_units": UNITS,
        "outcome": "y",
        "treatment": "t",
        "policies": policies,
        "exposure": NeighborFraction(),
        "response_model": "exposure_cells",
        "ignorability_assumption": ASSUMPTION,
        "clusters": "cluster",
        "network": "within_cluster",
        "resamples": 200,
        "seed": 3,
    }
    arguments.update(overrides)
    return evaluate_dependent_policies(table, **arguments)


def _cell_means(labels, treatment, outcome):
    """Mean outcome by (own treatment, exact exposure fraction), computed row by row."""
    cells = {}
    for start in range(0, len(labels), SIZE):
        for member in range(SIZE):
            unit = start + member
            others = sum(treatment[start + j] for j in range(SIZE) if j != member)
            key = (bool(treatment[unit]), others)
            cells.setdefault(key, []).append(outcome[unit])
    return {key: sum(values) / len(values) for key, values in cells.items()}


def _enumerated_value(cells, probabilities):
    """Brute-force expectation over every assignment of each cluster of four."""
    total = 0.0
    for start in range(0, len(probabilities), SIZE):
        p = probabilities[start : start + SIZE]
        for assignment in itertools.product((0, 1), repeat=SIZE):
            weight = math.prod(q if a else 1 - q for q, a in zip(p, assignment, strict=True))
            if weight == 0.0:
                continue
            for member in range(SIZE):
                others = sum(assignment[j] for j in range(SIZE) if j != member)
                total += weight * cells[(bool(assignment[member]), others)]
    return total / len(probabilities)


def test_policy_values_match_exact_enumeration_of_assignments():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4), noise=0.3, effect=1.0, seed=4)
    n = len(outcome)
    targeted = [0.8, 0.2, 0.5, 0.5] * (n // SIZE)
    result = _evaluate(
        labels,
        treatment,
        outcome,
        {"targeted": targeted, "half": 0.5, "none": 0.0},
    )
    cells = _cell_means(labels, treatment, outcome)
    for name, probabilities in (
        ("targeted", targeted),
        ("half", [0.5] * n),
        ("none", [0.0] * n),
    ):
        assert result.values[name] == pytest.approx(
            _enumerated_value(cells, probabilities), abs=1e-9
        )


def test_edges_equal_to_the_full_neighbourhood_reproduce_the_cluster_declaration():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4), noise=0.2, seed=1)
    edges = [
        NetworkEdge(start + a, start + b)
        for start in range(0, len(labels), SIZE)
        for a in range(SIZE)
        for b in range(SIZE)
        if a != b
    ]
    declared = _evaluate(labels, treatment, outcome, {"half": 0.5})
    listed = _evaluate(labels, treatment, outcome, {"half": 0.5}, network=edges)
    assert listed.values["half"] == pytest.approx(declared.values["half"], abs=1e-12)
    assert listed.structure_identity != declared.structure_identity


def test_no_interference_evaluation_ranks_policies_wrongly_and_is_refused_for_network_responses():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4))
    policies = {"none": 0.0, "half": 0.5, "all": 1.0}
    aware = _evaluate(labels, treatment, outcome, policies)
    # Known truth of the linear response: value(p) = BASE + (OWN + SPILL) * p.
    for name, p in (("none", 0.0), ("half", 0.5), ("all", 1.0)):
        assert aware.values[name] == pytest.approx(BASE + (OWN + SPILL) * p, abs=1e-9)
    assert aware.decision.choice == "none"
    linear = _evaluate(labels, treatment, outcome, policies, response_model="linear_exposure")
    for name in policies:
        assert linear.values[name] == pytest.approx(aware.values[name], abs=1e-9)

    # Treated units sit in more saturated clusters, so the own-treatment contrast alone
    # overstates the effect and reverses the ranking.
    treated = [y for y, t in zip(outcome, treatment, strict=True) if t]
    untreated = [y for y, t in zip(outcome, treatment, strict=True) if not t]
    m1, m0 = sum(treated) / len(treated), sum(untreated) / len(untreated)
    assert m1 > m0
    blind = _evaluate(
        labels,
        treatment,
        outcome,
        policies,
        response_model="no_interference",
        dependence="no_interference",
    )
    assert blind.values["all"] == pytest.approx(m1)
    assert blind.values["none"] == pytest.approx(m0)
    assert blind.decision.choice == "all"
    assert aware.decision.choice != blind.decision.choice

    with pytest.raises(CausalError) as refused:
        _evaluate(labels, treatment, outcome, policies, response_model="no_interference")
    assert (
        refused.value.detail
        == reason_details.dependent_policy.NO_INTERFERENCE_MODEL_FOR_NETWORK_RESPONSE
    )


def _cluster_bootstrap_se(labels, treatment, outcome, probability, draws, seed):
    """Reference cluster bootstrap of the exposure-cell policy value at a common probability."""
    clusters = len(labels) // SIZE
    rng = np.random.default_rng(seed)
    pmf = [
        math.comb(SIZE - 1, k) * probability**k * (1 - probability) ** (SIZE - 1 - k)
        for k in range(SIZE)
    ]
    values = []
    for _ in range(draws):
        picks = rng.integers(0, clusters, size=clusters)
        sums, counts = {}, {}
        for pick in picks:
            start = pick * SIZE
            for member in range(SIZE):
                others = sum(treatment[start + j] for j in range(SIZE) if j != member)
                key = (bool(treatment[start + member]), others)
                sums[key] = sums.get(key, 0.0) + outcome[start + member]
                counts[key] = counts.get(key, 0) + 1
        try:
            values.append(
                sum(
                    mass * (own_p * sums[(own, k)] / counts[(own, k)])
                    for k, mass in enumerate(pmf)
                    for own, own_p in ((True, probability), (False, 1 - probability))
                    if own_p > 0
                )
            )
        except KeyError:
            continue
    return float(np.std(values, ddof=1))


def test_uncertainty_resamples_clusters_not_units():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4), noise=0.3, effect=1.5, seed=9)
    result = _evaluate(labels, treatment, outcome, {"half": 0.5}, resamples=800, seed=11)
    reference = _cluster_bootstrap_se(labels, treatment, outcome, 0.5, 800, seed=12)
    ratio = result.standard_errors["half"] / reference
    assert 0.8 < ratio < 1.25, ratio
    assert result.kept_resamples + result.dropped_resamples == 800
    # Cluster effects make the clustered error exceed what unit-level resampling would show.
    cells = _cell_means(labels, treatment, outcome)
    assert result.values["half"] == pytest.approx(
        _enumerated_value(cells, [0.5] * len(outcome)), abs=1e-9
    )
    with pytest.raises(CausalError) as refused:
        _evaluate(labels, treatment, outcome, {"half": 0.5}, resampling="unit")
    assert refused.value.detail == reason_details.dependent_policy.UNIT_RESAMPLING_UNDER_CLUSTERING


def test_undeclared_structure_and_unsupported_exposure_are_refused():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4))
    for override, detail in (
        ({"clusters": None}, reason_details.dependent_policy.UNDECLARED_CLUSTER_STRUCTURE),
        ({"network": None}, reason_details.dependent_policy.UNDECLARED_NETWORK_STRUCTURE),
        ({"network": [(0, SIZE)]}, reason_details.dependent_policy.EDGE_CROSSES_CLUSTERS),
        (
            {"exposure": WeightedNeighborExposure()},
            reason_details.dependent_policy.INVALID_DECLARATION,
        ),
        (
            {"network": [NetworkEdge(0, 1, 0.5)]},
            reason_details.dependent_policy.INVALID_DECLARATION,
        ),
    ):
        with pytest.raises(CausalError) as refused:
            _evaluate(labels, treatment, outcome, {"half": 0.5}, **override)
        assert refused.value.detail == detail

    # Rows never observe a unit with all neighbours treated, so a policy that treats
    # everyone induces an exposure outside the support.
    thin_labels, thin_treatment, thin_outcome = _design(30, (0, 1, 2))
    with pytest.raises(CausalError) as refused:
        _evaluate(thin_labels, thin_treatment, thin_outcome, {"all": 1.0})
    assert refused.value.detail == reason_details.dependent_policy.EXPOSURE_OUTSIDE_SUPPORT
    supported = _evaluate(thin_labels, thin_treatment, thin_outcome, {"none": 0.0})
    assert supported.values["none"] == pytest.approx(BASE)


def test_receipt_binds_the_exposure_cluster_and_response_declaration():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4), noise=0.2, seed=2)
    policies = {"none": 0.0, "half": 0.5}
    result = _evaluate(labels, treatment, outcome, policies)
    replay = consume_dependent_policy_evaluation(
        result.receipt,
        retained_identity=result.retained_identity,
        structure_identity=result.structure_identity,
    )
    assert replay.values == result.values
    assert replay.decision.choice == result.decision.choice

    other_exposure = _evaluate(labels, treatment, outcome, policies, exposure=NeighborCount())
    other_model = _evaluate(labels, treatment, outcome, policies, response_model="linear_exposure")
    identities = {
        result.structure_identity,
        other_exposure.structure_identity,
        other_model.structure_identity,
    }
    assert len(identities) == 3

    with pytest.raises(CausalError):
        consume_dependent_policy_evaluation(
            result.receipt,
            retained_identity=result.retained_identity,
            structure_identity=other_exposure.structure_identity,
        )
    with pytest.raises(CausalError):
        consume_dependent_policy_evaluation(
            result.receipt + b"\0", retained_identity=result.retained_identity
        )


def test_decision_is_the_ordinary_decision_over_a_table_and_a_custom_contract():
    labels, treatment, outcome = _design(30, (0, 1, 2, 3, 4), noise=0.2, seed=5)
    policies = {"none": 0.0, "half": 0.5, "all": 1.0}
    coordinates = {
        name: policy_value_quantity(name, population=POPULATION, units=UNITS) for name in policies
    }
    # Each policy costs its treated share, so the contract ranks net value rather than value.
    contract = decision.Contract(
        actions=tuple(
            decision.Action(name, (coordinates[name],), decision.x(0) - 0.5 * share)
            for name, share in (("none", 0.0), ("half", 0.5), ("all", 1.0))
        ),
        target_population=POPULATION,
        utility_units=UNITS,
        criterion=decision.Criterion.expected_utility(),
    )
    result = _evaluate(labels, treatment, outcome, policies, contract=contract)
    assert isinstance(result.decision, decision.Decision)
    net = {
        name: result.values[name] - 0.5 * share
        for name, share in (("none", 0.0), ("half", 0.5), ("all", 1.0))
    }
    assert result.decision.choice == max(net, key=net.get)
    # Rows may also be supplied directly, without a table.
    direct = evaluate_dependent_policies(
        None,
        population=POPULATION,
        outcome_units=UNITS,
        outcome=outcome,
        treatment=[bool(value) for value in treatment],
        policies=policies,
        exposure=NeighborFraction(),
        response_model="exposure_cells",
        ignorability_assumption=ASSUMPTION,
        clusters=labels,
        network="within_cluster",
        resamples=200,
        seed=3,
    )
    plain = _evaluate(labels, treatment, outcome, policies)
    assert direct.values == plain.values
    assert direct.structure_identity == plain.structure_identity
