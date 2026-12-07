"""An original terminal constraint is reapplied to each attainable study posterior."""

import math

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import decision, design
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success


def _problem(good_mass, *, fallback=True):
    q = ScientificQuantity.outcome(
        "risk",
        units="probability",
        population="target",
        regime="active",
        functional="mean",
    )
    probabilities = (0.25, 0.75)
    weights = (good_mass, 1 - good_mass)
    joint = JointDistributionArtifact(
        DistributionIdentity(
            semantic="causal_functional_posterior",
            quantities=(q,),
            alignment="joint",
            source_id="risk",
            provider_id="fixture",
            rng_id="exact",
            snapshot_id="risk-v1",
            causal_contract_id="risk-contract",
        ),
        np.array(probabilities).reshape(2, 1),
        weights=weights,
    )
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", (q,), decision.x(0) * 0),
            decision.Action("act", (q,), decision.x(0) * 0 + 1),
        ),
        target_population="target",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        constraints=(
            decision.Constraint(
                "safety",
                decision.x(0),
                0.5,
                "probability",
                min_probability=0.65,
                applies_to=("act",) if fallback else (),
            ),
        ),
    )
    valuation = design.DesignDecision.from_contract(terminal, prior=joint, state=q)
    prior_id = valuation.retained_prior_identity
    assert prior_id is not None
    signal = design.SignalSpec(prior_id, q, q, ("risk-follow-up",))
    sizes = (1, 2)
    candidates = [
        design.Candidate(f"n{n}", n, design.BinomialSignal(), cost=0, cost_unit="utility")
        for n in sizes
    ]
    return valuation, signal, candidates, probabilities, weights


def _enumerated_value(probabilities, weights, n):
    prior = float(weights[0] >= 0.65)
    after = 0.0
    for k in range(n + 1):
        masses = [
            w * math.comb(n, k) * p**k * (1 - p) ** (n - k)
            for w, p in zip(weights, probabilities, strict=True)
        ]
        total = sum(masses)
        if masses[0] / total >= 0.65:
            after += total
    return after - prior, weights[0] - prior


@pytest.mark.parametrize("good_mass", [0.55, 0.7])
def test_original_constraint_is_rechecked_after_each_study_signal(good_mass):
    valuation, signal, candidates, p, weights = _problem(good_mass)
    ranking = design.rank_designs(candidates, decision=valuation, signal=signal)
    expected = {f"n{n}": _enumerated_value(p, weights, n) for n in (1, 2)}
    for row in ranking.candidates:
        assert (row.evsi, row.evpi) == pytest.approx(expected[row.id])
    data = bytes(ranking.export())
    replay = require_success(
        design.consume(
            data, expected_identity=ranking.expectation(), retained_identity=artifact_identity(data)
        )
    )
    for row in replay.entries:
        assert (row.evsi, row.evpi) == pytest.approx(expected[row.id])


def test_a_possible_outcome_with_no_feasible_action_refuses():
    valuation, signal, candidates, _, _ = _problem(0.7, fallback=False)
    with pytest.raises(CausalError):
        design.rank_designs(candidates, decision=valuation, signal=signal)


# -- continuous signals and a design engine's own posteriors ------------------------------

STATES = np.array([-1.0, 0.5, 2.0])
PRIOR_MASS = np.array([0.3, 0.5, 0.2])
ACT_UTILITY = STATES**2 - 1.0  # nonlinear in the state: (0, -0.75, 3)
SAFE = STATES <= 1.0
MIN_SAFE = 0.65
NOISE = 1.0
N = 4


def _state_quantity(units="points"):
    return ScientificQuantity.outcome(
        "risk", units=units, population="target", regime="active", functional="mean"
    )


def _joint(states, weights):
    q = _state_quantity()
    return q, JointDistributionArtifact(
        DistributionIdentity(
            semantic="causal_functional_posterior",
            quantities=(q,),
            alignment="joint",
            source_id="risk",
            provider_id="fixture",
            rng_id="exact",
            snapshot_id="risk-v1",
            causal_contract_id="risk-contract",
        ),
        np.asarray(states, dtype=float).reshape(-1, 1),
        weights=tuple(weights),
    )


def _constrained_decision(states=STATES, weights=PRIOR_MASS):
    q, joint = _joint(states, weights)
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", (q,), decision.x(0) * 0),
            decision.Action("act", (q,), decision.x(0) * decision.x(0) - 1.0),
        ),
        target_population="target",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        constraints=(
            decision.Constraint(
                "safe", decision.x(0), 1.0, "points", min_probability=MIN_SAFE, applies_to=("act",)
            ),
        ),
    )
    valuation = design.DesignDecision.from_contract(terminal, prior=joint, state=q)
    signal = design.SignalSpec(valuation.retained_prior_identity, q, q, ("follow-up",))
    return valuation, signal


def _best_value(q, *, constrained):
    """Posterior value of the best feasible action, written out directly."""
    act = float(q @ ACT_UTILITY)
    if constrained and float(q[SAFE].sum()) < MIN_SAFE:
        return 0.0
    return max(act, 0.0)


def _quadrature_evsi(*, constrained):
    sd = math.sqrt(NOISE / N)
    y = np.linspace(-7.0, 8.0, 60_001)
    density = np.exp(-0.5 * ((y[:, None] - STATES) / sd) ** 2) / (sd * math.sqrt(math.tau))
    joint = density * PRIOR_MASS
    predictive = joint.sum(axis=1)
    posterior = joint / predictive[:, None]
    after = np.array([_best_value(q, constrained=constrained) for q in posterior])
    integrand = predictive * after
    integral = float(np.sum((integrand[1:] + integrand[:-1]) * np.diff(y)) / 2.0)
    return integral - _best_value(PRIOR_MASS, constrained=constrained)


def _ranked(candidate, valuation, signal, batch_size=2_000):
    return design.rank_designs(
        [candidate],
        decision=valuation,
        signal=signal,
        monte_carlo=design.MonteCarlo(min_batches=4, max_batches=4, batch_size=batch_size),
    )


def test_continuous_signal_constrained_value_matches_quadrature_and_replays():
    valuation, signal = _constrained_decision()
    candidate = design.Candidate(
        "gauss", N, design.GaussianMeanSignal(NOISE), cost=0, cost_unit="utility"
    )
    ranking = _ranked(candidate, valuation, signal)
    row = ranking.candidates[0]
    oracle = _quadrature_evsi(constrained=True)
    # The constraint matters: without it the same utilities give a different value of information.
    assert abs(oracle - _quadrature_evsi(constrained=False)) > 0.01
    assert row.integration.method == "monte_carlo"
    assert row.integration.replicates == 8_000
    assert row.evsi == pytest.approx(oracle, abs=4.5 * row.integration.stderr)
    assert row.provider_trust == "native_supported"

    data = bytes(ranking.export())
    replay = require_success(
        design.consume(
            data, expected_identity=ranking.expectation(), retained_identity=artifact_identity(data)
        )
    )
    entry = replay.entries[0]
    # The consumer re-simulated the retained constrained table from the retained seed.
    assert entry.replay == "monte_carlo_recomputed" and entry.natively_replayed
    assert entry.evsi == pytest.approx(row.evsi, rel=1e-8)
    assert entry.mc_stderr == pytest.approx(row.integration.stderr, rel=1e-8)


def _fork_decision():
    """Two rows, two actions, each safe in one row: a balanced posterior has none feasible."""
    q, joint = _joint([0.0, 1.0], (0.8, 0.2))
    terminal = decision.Contract(
        actions=(
            decision.Action("a", (q,), 1.0 - decision.x(0) * 2.0),
            decision.Action("b", (q,), decision.x(0) * 2.0),
        ),
        target_population="target",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        constraints=(
            decision.Constraint(
                "a_safe", decision.x(0), 0.5, "points", min_probability=0.7, applies_to=("a",)
            ),
            decision.Constraint(
                "b_safe", -decision.x(0), -0.5, "points", min_probability=0.7, applies_to=("b",)
            ),
        ),
    )
    valuation = design.DesignDecision.from_contract(terminal, prior=joint, state=q)
    return valuation, design.SignalSpec(valuation.retained_prior_identity, q, q, ("follow-up",))


def test_a_continuous_posterior_with_no_feasible_action_refuses():
    valuation, signal = _fork_decision()
    candidate = design.Candidate(
        "gauss", 1, design.GaussianMeanSignal(1.0), cost=0, cost_unit="utility"
    )
    with pytest.raises(CausalError) as caught:
        _ranked(candidate, valuation, signal, batch_size=200)
    assert caught.value.detail == reason_details.evsi.NO_FEASIBLE_ACTION


def _engine_posteriors(replicates, seed=17):
    """A design engine's simulated signals and posteriors over the prior rows."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(STATES), size=replicates, p=PRIOR_MASS)
    y = STATES[rows] + rng.normal(0.0, math.sqrt(NOISE / N), size=replicates)
    joint = PRIOR_MASS * np.exp(-0.5 * (y[:, None] - STATES) ** 2 * N / NOISE)
    return y, joint / joint.sum(axis=1, keepdims=True)


def _engine(y, posterior, *, weights=PRIOR_MASS, **law_options):
    law = design.ExternalLaw.posterior_rows(
        STATES, weights, y, posterior, **law_options
    )
    return design.ExternalSignal("design-engine", "boed-object", "v1", "snapshot", "lab-qa", law)


def test_engine_posteriors_are_revalued_under_the_constraint_and_replayed_from_the_artifact():
    valuation, signal = _constrained_decision()
    y, posterior = _engine_posteriors(3_000)
    candidate = design.Candidate(
        "engine", N, _engine(y, posterior), cost=0, cost_unit="utility"
    )
    ranking = _ranked(candidate, valuation, signal)
    row = ranking.candidates[0]

    values = np.array([_best_value(q, constrained=True) for q in posterior])
    expected = float(values.mean()) - _best_value(PRIOR_MASS, constrained=True)
    assert row.evsi == pytest.approx(expected, abs=1e-9)
    assert row.integration.method == "monte_carlo" and row.integration.replicates == 3_000
    assert row.integration.stderr == pytest.approx(
        float(values.std(ddof=1)) / math.sqrt(3_000), rel=1e-9
    )
    oracle = _quadrature_evsi(constrained=True)
    assert row.evsi == pytest.approx(oracle, abs=4.5 * row.integration.stderr)
    # Identity, trust and update mode of the engine travel with the result.
    assert row.provider_trust == "externally_attested"
    assert row.update_mode == "external_posterior"
    assert row.attestor == "lab-qa"
    assert row.provider is not None and row.provider.provider_id == "design-engine"

    data = bytes(ranking.export())
    replay = require_success(
        design.consume(
            data, expected_identity=ranking.expectation(), retained_identity=artifact_identity(data)
        )
    )
    entry = replay.entries[0]
    assert entry.replay == "attested_law_arithmetic" and not entry.natively_replayed
    assert entry.provider_trust == "externally_attested"
    assert entry.evsi == pytest.approx(row.evsi, rel=1e-8)
    assert entry.mc_stderr == pytest.approx(row.integration.stderr, rel=1e-8)


def test_engine_enumeration_is_exact():
    valuation, signal = _constrained_decision()
    # A two-outcome engine: the signal says whether the state exceeds 1.
    high = STATES > 1.0
    mass = np.array([float(PRIOR_MASS[~high].sum()), float(PRIOR_MASS[high].sum())])
    posterior = np.array(
        [np.where(high, 0.0, PRIOR_MASS) / mass[0], np.where(high, PRIOR_MASS, 0.0) / mass[1]]
    )
    candidate = design.Candidate(
        "engine",
        N,
        _engine([0.0, 1.0], posterior, branch_masses=mass),
        cost=0,
        cost_unit="utility",
    )
    row = design.rank_designs([candidate], decision=valuation, signal=signal).candidates[0]
    expected = sum(
        float(m) * _best_value(q, constrained=True) for m, q in zip(mass, posterior, strict=True)
    ) - _best_value(PRIOR_MASS, constrained=True)
    assert row.integration.method == "exact"
    assert row.evsi == pytest.approx(expected, abs=1e-12)


def test_engine_posteriors_that_do_not_match_the_decision_refuse():
    valuation, signal = _constrained_decision()
    y, posterior = _engine_posteriors(50)

    def rank(provider):
        return design.rank_designs(
            [design.Candidate("engine", N, provider, cost=0, cost_unit="utility")],
            decision=valuation,
            signal=signal,
        )

    cases = [
        (
            "not normalized",
            _engine(y, posterior * 0.9),
            reason_details.signal_provider.POSTERIOR_INCOHERENT,
        ),
        (
            "non-finite",
            _engine(y, np.where(posterior > 0.5, np.nan, posterior)),
            reason_details.signal_provider.INVALID_TABLE,
        ),
        (
            "updated from other prior masses",
            _engine(y, posterior, weights=(0.5, 0.3, 0.2)),
            reason_details.evsi.PRIOR_STATES_MISMATCH,
        ),
        (
            "an enumeration that does not average back to the prior",
            _engine(y[:2], posterior[:2], branch_masses=(0.5, 0.5)),
            reason_details.signal_provider.POSTERIOR_INCOHERENT,
        ),
        (
            "one simulated draw has no standard error",
            _engine(y[:1], posterior[:1]),
            reason_details.signal_provider.INVALID_TABLE,
        ),
    ]
    for case, provider, detail in cases:
        with pytest.raises(CausalError) as caught:
            rank(provider)
        assert caught.value.detail == detail, case

    fork, fork_signal = _fork_decision()
    balanced = design.ExternalSignal(
        "design-engine",
        "boed-object",
        "v1",
        "snapshot",
        "lab-qa",
        design.ExternalLaw.posterior_rows(
            [0.0, 1.0], (0.8, 0.2), [0.0, 1.0], [[0.5, 0.5], [0.5, 0.5]]
        ),
    )
    with pytest.raises(CausalError) as caught:  # a supplied posterior with no feasible action
        design.rank_designs(
            [design.Candidate("engine", 1, balanced, cost=0, cost_unit="utility")],
            decision=fork,
            signal=fork_signal,
        )
    assert caught.value.detail == reason_details.evsi.NO_FEASIBLE_ACTION
