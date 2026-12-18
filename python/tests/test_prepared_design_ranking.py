"""Retaining design declarations must preserve every gate and the replayed artifact."""

import json

import numpy as np
import pytest
from antecedent import Admg, design, repair
from antecedent import _reason_details as reason_details
from antecedent.errors import CausalResourceError, CausalValueError

import test_design_objectives as objectives
import test_design_ranking as ranking
import test_evidence_plan as evidence


def report(result):
    return json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("bound", [False, True])
def test_prepared_rankings_own_unlocks_and_keep_bound_violations(bound):
    candidates = [design.Sampling(1, id="base"), design.Measurement((5,), id="unlock")]
    unlocks = {0: [5]}
    inputs = dict(
        prior=design.StructurePrior((3.0, 1.0), (True, False), (1, 2)),
        variable_unlocks=unlocks,
        study=objectives._supported_study() if bound else None,
    )
    reference = design.rank_designs(candidates, **inputs)
    plan = design.prepare(design.rank_designs, candidates, **inputs)
    candidates.clear()
    unlocks[0].clear()
    for _ in range(2):
        result = plan.run()
        assert report(result) == report(reference)
        assert result.violations == reference.violations


def test_regret_callback_only_runs_during_each_ranking():
    calls = []

    def utility(actions, outcomes):
        calls.append(len(actions))
        return np.outer(actions, outcomes**2 - 0.25).ravel()

    objective = design.DecisionRegret(
        (0.0, 1.0), utility, design.StatePrior.draws((0.25, 0.75)), design.BinomialSignal()
    )
    plan = design.prepare_ranking(
        [design.Sampling(1, id="one")], objective=objective, monte_carlo=objectives.MC, rng_seed=5
    )
    assert not calls
    first = plan.run()
    count = len(calls)
    assert count > 0
    second = plan.run()
    assert len(calls) == 2 * count
    assert report(first) == report(second)


@pytest.mark.parametrize("gated", [False, True])
def test_value_ranking_preserves_identification_and_replay(gated):
    candidates = [
        ranking._guess_candidate("cand-1", 0.75, plan=design.Measurement([3])),
        ranking._guess_candidate("cand-2", 0.625, plan=design.Sampling(10)),
    ]
    options = dict(decision=ranking.GUESS, signal=ranking._signal(), cost_map=ranking.UTILITY_MAP)
    if gated:
        options.update(
            prior=design.StructurePrior.uniform([True, False]),
            variable_unlocks={0: [3]},
            min_identification=0.75,
            monte_carlo=design.MonteCarlo(2, 4, 4, 1.0),
        )
    expected = design.rank_designs(candidates, **options)
    plan = design.prepare(design.rank_designs, candidates, **options)
    candidates.clear()
    if gated:
        options["variable_unlocks"].clear()
    for _ in range(2):
        actual = plan.run()
        assert actual.gate == expected.gate
        assert bytes(actual.export()) == bytes(expected.export())
        assert report(actual) == report(expected)


def test_structural_declaration_retains_sufficiency_and_cost():
    candidates = [
        design.StructuralCandidate("enough", True, 5),
        design.StructuralCandidate("cheap", False, 1),
    ]
    expected = design.rank_designs(candidates)
    plan = design.prepare_ranking(candidates)
    candidates.clear()
    for _ in range(2):
        assert report(plan.run()) == report(expected)


def test_structures_are_aligned_once_and_unknown_targets_still_refuse():
    graphs = [
        Admg.from_edges(["t", "y"], [("t", "y")], [("t", "y")]),
        Admg.from_edges(["y", "t"], [("t", "y")]),
    ]
    prior = design.prepare(
        design.StructurePrior.from_graphs, graphs, treatment="t", outcome="y", interventions=["t"]
    )
    unknown = design.StructurePrior.prepare(
        graphs, treatment="t", outcome="y", interventions=["absent"]
    )
    graphs.clear()
    for _ in range(2):
        result = prior.run()
        assert result.identified == (False, True)
        assert result.identified_under_intervention == (True, True)
        with pytest.raises(CausalValueError, match="unknown variable absent"):
            unknown.run()


@pytest.mark.parametrize("budget", [1, 1000])
def test_evidence_routes_recompute_the_original_budget_and_artifact(budget):
    contract = evidence.backdoor_contract()
    candidates = [evidence.obs("a", ["t", "y"], 1), evidence.obs("b", ["t", "y"], 1, n=4)]
    limits = repair.RepairLimits(max_operations=budget, max_depth=2)
    expected = design.evidence_plan(contract, candidates, limits=limits)
    plan = design.prepare(design.evidence_plan, contract, candidates, limits=limits)
    candidates.clear()
    for _ in range(2):
        actual = plan.run()
        assert actual.outcome == ("budget_exhausted" if budget == 1 else "none_certified")
        assert report(actual) == report(expected)
        assert bytes(actual.export()) == bytes(expected.export())


def test_execution_override_does_not_replace_the_declared_ranking_seed():
    from antecedent import Execution

    candidates = ranking._frozen()
    plan = design.prepare_ranking(
        candidates, decision=ranking.GUESS, signal=ranking._signal(), rng_seed=177
    )
    expected = ranking._rank(candidates, rng_seed=177)
    for policy in (Execution(seed=1), Execution(seed=2, threads=1)):
        assert bytes(plan.run(execution=policy).export()) == bytes(expected.export())


def test_search_policy_rebinds_the_cap_and_retries_after_cancellation():
    from antecedent import Execution, ResourceLimits
    from antecedent.state import CancellationToken

    candidates = [evidence.obs("a", ["t", "y"], 1)]
    contract = evidence.backdoor_contract()
    search = design.prepare_evidence_plan(contract, candidates)
    limited = Execution(limits=ResourceLimits(memory_bytes=1))
    stopped = search.run(execution=limited)
    assert stopped.outcome == "budget_exhausted"
    # A declaration admitted under the limit itself is refused before any search: the direct call
    # builds its declaration under the caller's execution, the prepared one was admitted at
    # preparation and stops its search instead.
    with pytest.raises(CausalResourceError, match="artifact ceiling"):
        design.evidence_plan(contract, candidates, execution=limited)
    token = CancellationToken()
    token.cancel()
    cancelled = Execution(cancel=token)
    with pytest.raises(repair.RepairBudgetRefusal, match="transport_budget_cancel"):
        search.run(execution=cancelled)
    assert search.run().outcome == "none_certified"


def test_value_ranking_admits_each_run_after_a_cancelled_execution():
    from antecedent import Execution
    from antecedent.errors import CausalCancelledError
    from antecedent.state import CancellationToken

    candidates = ranking._frozen()
    program = design.prepare_ranking(candidates, decision=ranking.GUESS, signal=ranking._signal())
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError, match=reason_details.evsi.CANCELLED):
        program.run(execution=Execution(cancel=token))
    assert bytes(program.run().export()) == bytes(ranking._rank(candidates).export())


@pytest.mark.parametrize("verified", [False, True])
def test_prepared_study_ranking_rechecks_repair_and_preserves_every_record(verified):
    from dataclasses import asdict

    from antecedent import Execution, ResourceLimits
    from antecedent.state import CancellationToken

    contract = evidence.backdoor_contract()
    candidates = [evidence.obs("blind", ["t", "y"], 1)]
    if verified:
        template = evidence.template_measuring(contract, {"t", "y", "z"})
        candidates.append(evidence.complete(template, 3, label="cohort"))
    prior = design.StructurePrior((1.0, 1.0), (True, False), (1, 2))
    args = (evidence.supported_study(), contract, candidates, prior)
    expected = design.rank_studies(*args, route="backdoor", rng_seed=57)
    plan = design.prepare(design.rank_studies, *args, route="backdoor", rng_seed=57)
    limited = Execution(limits=ResourceLimits(memory_bytes=1))
    # The direct call builds its declaration under the limited execution, which cannot admit it;
    # the prepared plan was admitted at preparation and its run stops under the same limit.
    with pytest.raises(CausalResourceError, match="artifact ceiling"):
        design.rank_studies(*args, route="backdoor", rng_seed=57, execution=limited)
    candidates.clear()
    stopped = plan.run(execution=limited)
    assert asdict(plan.run(execution=limited)) == asdict(stopped)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(repair.RepairBudgetRefusal, match="transport_budget_cancel"):
        plan.run(execution=Execution(cancel=token))
    for policy in (None, Execution(seed=999, threads=1)):
        actual = plan.run(execution=policy)
        assert actual is not expected
        assert json.dumps(asdict(actual), sort_keys=True, allow_nan=False) == json.dumps(
            asdict(expected), sort_keys=True, allow_nan=False
        )
