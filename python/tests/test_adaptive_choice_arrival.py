"""An adaptive choice experiment arrives only as the log its declaration authorizes."""

import math
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from antecedent import Dag, decision, design, proposal_arrival, proposals, repair
from antecedent import _reason_details as reason_details
from antecedent import evidence_ledger as el
from antecedent.arrival_ledger import (
    ArrivalLedgerBinding,
    current_arrival_decision,
    register_arrival_decision,
)
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success
from antecedent.proposal_arrival import (
    AdaptiveChoiceArrivedStudy,
    AdaptiveChoiceLog,
    AdaptiveChoicePlan,
    ChoiceResponse,
)

from test_proposals import observation, semantic_ids

choice_detail = reason_details.adaptive_choice

PROFILES = {"a": ("low",), "b": ("mid",), "c": ("high",)}
TASKS = ((0, 1), (1, 2), (0, 2))
TRUTH = np.array([0.5, 0.3, 0.2])
RESOLUTION = 8
CONCENTRATION = (1.0, 2.0, 1.5)
UTILITY_OFFSET = 0.08


def quantities():
    return tuple(
        ScientificQuantity(
            variable_id="choice_weight",
            variable_name="choice_weight",
            role="outcome",
            units="probability",
            population_id="source",
            regime_id=f"profile:{name}",
            horizon=0,
            functional_id="mean",
        )
        for name in PROFILES
    )


def make_plan(*, selection, exploration, looks, margin=None, tasks_per_participant=2):
    return AdaptiveChoicePlan(
        label="pricing",
        population="source",
        participant_namespace="responses",
        attributes=("price",),
        profiles=PROFILES,
        tasks=TASKS,
        tasks_per_participant=tasks_per_participant,
        quantities=quantities(),
        looks=looks,
        selection=selection,
        exploration=exploration,
        leader_margin=margin,
        prior_resolution=RESOLUTION,
        prior_concentration=CONCENTRATION,
    )


class Rule:
    """The declared rule written out independently of the native implementation."""

    def __init__(self, plan):
        self.plan = plan
        self.shown = [0, 0, 0]
        self.wins = [0, 0, 0]
        self.presented = [0] * len(TASKS)

    def rate(self, i):
        return (self.wins[i] + 1) / (self.shown[i] + 2)

    def score(self, task):
        if self.plan.selection == "balanced":
            return self.presented[task]
        rates = [self.rate(i) for i in TASKS[task]]
        return max(rates) - min(rates)

    def distribution(self, seen):
        admissible = [t for t in range(len(TASKS)) if t not in seen]
        best, greedy = math.inf, 0
        for position, task in enumerate(admissible):
            if self.score(task) < best - 1e-12:
                best, greedy = self.score(task), position
        eps = self.plan.exploration
        probs = [eps / len(admissible)] * len(admissible)
        probs[greedy] += 1.0 - eps
        return admissible, probs

    def record(self, task, chosen):
        self.presented[task] += 1
        for i in TASKS[task]:
            self.shown[i] += 1
        self.wins[chosen] += 1

    def should_stop(self, completed):
        margin = self.plan.leader_margin
        if margin is None or completed not in self.plan.looks:
            return False
        rates = sorted((self.rate(i) for i in range(3) if self.shown[i] > 0), reverse=True)
        return len(rates) >= 2 and rates[0] - rates[1] >= margin - 1e-12


def simulate(plan, *, seed=11, honour_stop=True):
    """Run the declared adaptive experiment against a hidden truth."""
    rng = np.random.default_rng(seed)
    rule, responses, participants = Rule(plan), [], []
    for index in range(plan.looks[-1]):
        name = f"p{index}"
        participants.append(name)
        seen = set()
        for position in range(plan.tasks_per_participant):
            admissible, probs = rule.distribution(seen)
            if plan.exploration > 0:
                task = admissible[int(rng.choice(len(admissible), p=probs))]
            else:
                task = admissible[int(np.argmax(probs))]
            members = TASKS[task]
            pool = TRUTH[list(members)]
            chosen = members[int(rng.choice(len(members), p=pool / pool.sum()))]
            selection = dict(zip(admissible, probs, strict=True)) if plan.exploration > 0 else None
            responses.append(ChoiceResponse(name, position, task, chosen, selection))
            rule.record(task, chosen)
            seen.add(task)
        if honour_stop and rule.should_stop(index + 1):
            break
    return AdaptiveChoiceLog(participants, responses)


def grid():
    for parts in product(range(1, RESOLUTION), repeat=3):
        if sum(parts) == RESOLUTION:
            yield np.array(parts) / RESOLUTION


def oracle(log):
    """Exact enumeration of the full adaptive path probability over every grid hypothesis.

    The joint probability of the realized path is the product of the recorded selection
    probabilities and the Luce choice probabilities. The selection factors do not involve the
    weights, so they cancel when the hypotheses are normalized.
    """
    log_selection = 0.0
    for response in log.responses:
        if response.selection is not None:
            log_selection += math.log(response.selection[response.task])
    points, log_joint = [], []
    for w in grid():
        log_prior = sum((a - 1.0) * math.log(x) for a, x in zip(CONCENTRATION, w, strict=True))
        log_likelihood = 0.0
        for response in log.responses:
            members = TASKS[response.task]
            log_likelihood += math.log(w[response.chosen]) - math.log(sum(w[list(members)]))
        points.append(w)
        log_joint.append(log_prior + log_selection + log_likelihood)
    log_joint = np.array(log_joint)
    mass = np.exp(log_joint - log_joint.max())
    mass /= mass.sum()
    return np.array(points), mass


def expected_act_utility(log):
    points, mass = oracle(log)
    return float(mass @ (points[:, 0] * points[:, 1] - UTILITY_OFFSET))


def build(plan, log, *, sample_count="exact", representation="joint_draws"):
    qs = plan.quantities
    candidate = replace(
        observation("cohort", ["x", "y", "z"], 3, population="source"),
        sample_size=plan.looks[-1],
        arrival_requirement=plan.requirement(
            sample_count=sample_count, representation=representation
        ),
    )
    # A mean carrier supports only a utility that is linear in the profile means.
    act_utility = (
        decision.x(0) - UTILITY_OFFSET
        if representation == "mean"
        else decision.x(0) * decision.x(1) - UTILITY_OFFSET
    )
    graph = Dag.from_edges(["x", "y", "z", "w"], [("z", "x"), ("z", "y"), ("x", "y")])
    failure = repair.BackdoorContract(
        graph=graph, treatment="x", outcome="y", population="source", observed=["x", "y"]
    )
    repaired = repair.repair(failure, [candidate])
    assert repaired.classification(candidate.label) == "verified_sufficient"
    identifier = semantic_ids(repaired)[candidate.label]
    contract = decision.Contract(
        actions=(
            decision.Action("hold", qs, decision.x(0) * 0.0),
            decision.Action("act", qs, act_utility),
        ),
        target_population="source",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    prior_identity = DistributionIdentity(
        semantic="causal_functional_posterior",
        quantities=qs,
        alignment="joint",
        source_id="prospective-prior",
        provider_id="prior-provider",
        rng_id="prior-rng",
        snapshot_id="prior-snapshot",
        causal_contract_id="prior-contract",
    )
    joint_prior = JointDistributionArtifact(
        prior_identity,
        np.array(
            [[0.2, 0.3, 0.5], [0.4, 0.4, 0.2], [0.5, 0.2, 0.3], [0.3, 0.5, 0.2]], dtype=np.float64
        ),
    )
    valuation = design.DesignDecision.from_contract(contract, prior=joint_prior, state=qs[0])
    signal = design.SignalSpec(valuation.retained_prior_identity, qs[0], qs[0], ("prior",))
    ranked = design.rank_designs(
        [
            design.Candidate(
                identifier,
                plan.looks[-1],
                design.BinomialSignal(),
                cost=candidate.cost,
                cost_unit=candidate.cost_unit,
            )
        ],
        decision=valuation,
        signal=signal,
    )
    repair_bytes, ranking_bytes = bytes(repaired.export()), bytes(ranked.export())
    bundle = proposals.ProposalBundle.build(repair_bytes, ranking_bytes, contract=failure)
    study = AdaptiveChoiceArrivedStudy.from_log(plan, log)
    return bundle, identifier, contract, study, repair_bytes, ranking_bytes


def refused(bundle, identifier, contract, study, detail):
    with pytest.raises(CausalError) as caught:
        bundle.recompute_decision(identifier, study, contract)
    assert caught.value.detail == detail


def keys(log):
    return el.rows("responses", [f"{r.participant}#{r.position}" for r in log.responses])


def test_default_prior_grid_always_holds_one_positive_weight_per_profile():
    base = make_plan(selection="balanced", exploration=0.0, looks=(3,))
    plan = replace(base, prior_resolution=None)
    assert plan._wire()["prior"]["resolution"] == 8
    many = replace(plan, profiles={f"p{i}": (f"l{i}",) for i in range(10)})
    assert many._wire()["prior"]["resolution"] == 12
    assert replace(plan, prior_resolution=5)._wire()["prior"]["resolution"] == 5


def test_randomized_adaptive_choice_replays_exact_posterior_and_ledger_standing():
    plan = make_plan(selection="contested_first", exploration=0.25, looks=(2, 4))
    log = simulate(plan)
    assert len(log.participants) == 4
    # The rule adapts: tasks shown depend on earlier answers, so the sequence is not a cycle.
    assert len({r.task for r in log.responses}) > 1
    bundle, identifier, contract, study, repair_bytes, ranking_bytes = build(plan, log)
    assert bundle.proposal(identifier).arrival_requirement == plan.requirement(
        representation="joint_draws"
    )

    updated = bundle.recompute_decision(identifier, study, contract)
    points, mass = oracle(log)
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    assert values["act"] == pytest.approx(expected_act_utility(log), abs=1e-12)
    assert values["hold"] == pytest.approx(0.0, abs=1e-12)
    assert updated.currentness == "not_checked"
    # The delivered aligned law is the oracle's exact posterior over the grid.
    law = np.asarray(updated.decision.source)
    assert law.shape == points.shape
    assert law == pytest.approx(points, abs=1e-12)
    assert (mass @ law) == pytest.approx(mass @ points, abs=1e-12)

    receipt = bytes(updated.export())
    replay = proposal_arrival.consume_arrival_decision(
        receipt, expected_proposal=bundle.identity, retained_identity=artifact_identity(receipt)
    )
    assert replay.verdict == updated.decision.verdict
    assert replay.contract.identity == contract.identity

    ledger = el.EvidenceLedger()
    args = dict(
        repair_artifact=repair_bytes,
        ranking_artifact=ranking_bytes,
        expected_proposal=bundle.identity,
        retained_repair=artifact_identity(repair_bytes),
        retained_ranking=artifact_identity(ranking_bytes),
    )
    wrong = keys(log)[:-1] + (("responses", "ghost#0"),)
    with pytest.raises(CausalError) as caught:
        register_arrival_decision(
            ledger, bundle, identifier, study, contract, observations=wrong, **args
        )
    assert caught.value.detail == choice_detail.LEDGER_IDENTITY_MISMATCH
    assert not ledger.sources
    binding, registered = register_arrival_decision(
        ledger, bundle, identifier, study, contract, observations=keys(log), **args
    )
    restored = ArrivalLedgerBinding.from_dict(binding.to_dict())
    current = current_arrival_decision(
        ledger, restored, registered, retained_binding=binding.identity, expected_head=ledger.head
    )
    assert current.verdict == replay.verdict
    require_success(ledger.revise_source(el.SourceRevision.withdraw(binding.source, "withdrawn")))
    with pytest.raises(CausalError, match="no longer current"):
        current_arrival_decision(
            ledger,
            binding,
            registered,
            retained_binding=binding.identity,
            expected_head=ledger.head,
        )
    historical = proposal_arrival.consume_arrival_decision(
        receipt, expected_proposal=bundle.identity, retained_identity=artifact_identity(receipt)
    )
    assert historical.verdict == replay.verdict


def test_selection_records_and_proposal_bindings_are_enforced():
    plan = make_plan(selection="contested_first", exploration=0.25, looks=(2, 4))
    log = simulate(plan)
    bundle, identifier, contract, study, _, _ = build(plan, log)

    def altered(responses):
        return AdaptiveChoiceArrivedStudy.from_log(plan, replace(log, responses=responses))

    rows = list(log.responses)
    missing = rows[:1] + [replace(rows[1], selection=None)] + rows[2:]
    refused(bundle, identifier, contract, altered(missing), choice_detail.SELECTION_RECORD_MISSING)

    unnormalized = dict(rows[0].selection)
    unnormalized[rows[0].task] += 0.1
    refused(
        bundle,
        identifier,
        contract,
        altered([replace(rows[0], selection=unnormalized)] + rows[1:]),
        choice_detail.SELECTION_NOT_NORMALIZED,
    )

    skewed = dict(rows[0].selection)
    first, second = sorted(skewed)[:2]
    skewed[first], skewed[second] = skewed[second] + 0.05, skewed[first] - 0.05
    refused(
        bundle,
        identifier,
        contract,
        altered([replace(rows[0], selection=skewed)] + rows[1:]),
        choice_detail.SELECTION_DIFFERS_FROM_RULE,
    )

    refused(
        bundle,
        identifier,
        contract,
        altered([replace(rows[0], task=9)] + rows[1:]),
        choice_detail.INADMISSIBLE_TASK,
    )
    refused(
        bundle,
        identifier,
        contract,
        altered([rows[0], replace(rows[1], task=rows[0].task)] + rows[2:]),
        choice_detail.INADMISSIBLE_TASK,
    )
    refused(
        bundle,
        identifier,
        contract,
        altered([rows[0], replace(rows[1], position=0)] + rows[2:]),
        choice_detail.DUPLICATE_OR_MISORDERED_ROWS,
    )
    refused(
        bundle,
        identifier,
        contract,
        altered(rows + [replace(rows[0], participant="ghost")]),
        choice_detail.UNMATCHED_ROWS,
    )
    refused(bundle, identifier, contract, altered(rows[:-1]), choice_detail.UNMATCHED_ROWS)

    # Identities and declaration are bound to the proposal.
    refused(
        bundle,
        identifier,
        contract,
        replace(study, retained_artifact="0" * 64),
        choice_detail.IDENTITY_MISMATCH,
    )
    refused(
        bundle,
        identifier,
        contract,
        replace(study, artifact=study.artifact + b" "),
        choice_detail.IDENTITY_MISMATCH,
    )
    other = replace(plan, label="other")
    refused(
        bundle,
        identifier,
        contract,
        replace(study, plan=other),
        choice_detail.PLAN_MISMATCH,
    )
    with pytest.raises(CausalError, match="retained proposal identity"):
        proposals.ProposalBundle.from_dict(bundle.to_dict()).recompute_decision(
            identifier, study, contract
        )


def test_deterministic_rule_refuses_selection_that_uses_unrecorded_information():
    plan = make_plan(selection="balanced", exploration=0.0, looks=(3,))
    log = simulate(plan)
    assert all(r.selection is None for r in log.responses)
    bundle, identifier, contract, study, _, _ = build(plan, log)
    updated = bundle.recompute_decision(identifier, study, contract)
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    assert values["act"] == pytest.approx(expected_act_utility(log), abs=1e-12)

    rows = list(log.responses)
    other = next(t for t in range(len(TASKS)) if t not in (rows[0].task, rows[1].task))
    swapped = replace(rows[1], task=other, chosen=TASKS[other][0])
    tampered = AdaptiveChoiceArrivedStudy.from_log(
        plan, replace(log, responses=[rows[0], swapped, *rows[2:]])
    )
    refused(bundle, identifier, contract, tampered, choice_detail.SELECTION_DIFFERS_FROM_RULE)


def test_declared_stopping_is_honoured_early_and_refused_when_violated():
    stopping = make_plan(
        selection="contested_first", exploration=0.25, looks=(1, 2, 3), margin=0.02
    )
    early = simulate(stopping)
    assert len(early.participants) < stopping.looks[-1]
    bundle, identifier, contract, study, _, _ = build(stopping, early, sample_count="up_to_planned")
    updated = bundle.recompute_decision(identifier, study, contract)
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    assert values["act"] == pytest.approx(expected_act_utility(early), abs=1e-12)

    # Enrolling past the look at which the declared rule fires is a late stop.
    late = simulate(stopping, honour_stop=False)
    assert len(late.participants) == stopping.looks[-1]
    refused(
        bundle,
        identifier,
        contract,
        AdaptiveChoiceArrivedStudy.from_log(stopping, late),
        choice_detail.LATE_STOP,
    )

    # Stopping before the rule fires or the cap is reached is an early stop.
    fixed = make_plan(selection="contested_first", exploration=0.25, looks=(2, 4))
    full = simulate(fixed)
    short = AdaptiveChoiceLog(full.participants[:2], full.responses[:4])
    bundle, identifier, contract, _, _, _ = build(fixed, full)
    refused(
        bundle,
        identifier,
        contract,
        AdaptiveChoiceArrivedStudy.from_log(fixed, short),
        choice_detail.EARLY_STOP,
    )
    # An exact-count requirement does not admit even a rule-satisfying early stop.
    bundle, identifier, contract, _, _, _ = build(stopping, early, sample_count="exact")
    refused(
        bundle,
        identifier,
        contract,
        AdaptiveChoiceArrivedStudy.from_log(stopping, early),
        choice_detail.PLAN_MISMATCH,
    )


def test_mean_representation_delivers_the_exact_posterior_means():
    plan = make_plan(selection="contested_first", exploration=0.25, looks=(2, 4))
    log = simulate(plan)
    bundle, identifier, contract, study, _, _ = build(plan, log, representation="mean")
    assert bundle.proposal(identifier).arrival_requirement == plan.requirement(
        representation="mean"
    )
    updated = bundle.recompute_decision(identifier, study, contract)
    points, mass = oracle(log)
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    assert values["act"] == pytest.approx(float(mass @ points[:, 0]) - UTILITY_OFFSET, abs=1e-12)
    assert values["hold"] == pytest.approx(0.0, abs=1e-12)
    assert updated.currentness == "not_checked"
