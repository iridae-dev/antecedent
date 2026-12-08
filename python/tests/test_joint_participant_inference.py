"""Joint inference over continuous, hierarchical and mixed outcomes from shared participants.

Every numerical claim is checked against an independent brute-force computation that does not
share the module's cell-sum or log-domain arithmetic.
"""

import itertools
import math
import subprocess
import sys
from copy import deepcopy

import pytest
from antecedent import CancellationToken, Execution, ResourceLimits, decision
from antecedent import _reason_details as reason_details
from antecedent import evidence_ledger as el
from antecedent import scientific_bridge as bridge
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalCancelledError, CausalError, CausalResourceError
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

GRID = (0.2, 0.4, 0.6, 0.8)
BEHAVE = (0.2, 0.7)
SHIFT = 1.5


def _point(prevalence):
    """Latent state, behaviour given state, and a unit-variance score centred on the state."""
    cells = []
    for state, act in itertools.product((0, 1), repeat=2):
        p_state = prevalence if state else 1 - prevalence
        p_act = BEHAVE[state] if act else 1 - BEHAVE[state]
        cells.append(p_state * p_act)
    return {
        "parameters": [prevalence],
        "cells": cells,
        "gaussians": [[[0.0, 1.0], [0.0, 1.0], [SHIFT, 1.0], [SHIFT, 1.0]]],
    }


def _density(x, mean):
    return math.exp(-0.5 * (x - mean) ** 2) / math.sqrt(2 * math.pi)


def _participant(prevalence, act=None, score=None):
    """Integrate the latent state out of one participant's joint likelihood term."""
    total = 0.0
    for state in (0, 1):
        term = prevalence if state else 1 - prevalence
        if act is not None:
            term *= BEHAVE[state] if act else 1 - BEHAVE[state]
        if score is not None:
            term *= _density(score, SHIFT * state)
        total += term
    return total


def _normalize(values):
    total = math.fsum(values)
    return [value / total for value in values]


def _quantities(target):
    def make(name, units, functional):
        return ScientificQuantity.outcome(
            name, units=units, population=target, regime="observational", functional=functional
        )

    return (
        make("prevalence", "probability", "parameter"),
        make("act", "probability", "probability=1"),
    )


def _fields():
    return [
        {"id": "state", "role": "outcome", "kind": "categorical", "levels": ["0", "1"]},
        {"id": "act", "role": "outcome", "kind": "categorical", "levels": ["0", "1"]},
        {"id": "score", "role": "outcome", "kind": "gaussian", "units": "points"},
    ]


def _request(sources, quantities, composition="joint_participants"):
    prevalence, act = quantities
    return {
        "target_population": "target",
        "iid_assumption": "Participants are independently sampled.",
        "missingness_assumption": "The collection design fixes which fields each source records.",
        "composition": composition,
        "parameters": [{"id": "prevalence", "units": "probability"}],
        "fields": _fields(),
        "sources": sources,
        "support": [_point(p) for p in GRID],
        "prior": [0.25] * 4,
        "projections": [
            {"kind": "parameter", "index": 0, "quantity": prevalence._wire()},
            {"kind": "level", "field": 1, "level": 1, "quantity": act._wire()},
        ],
    }


def _source(name, family, fields, rows, namespace="people"):
    return {
        "id": name,
        "family": family,
        "namespace": namespace,
        "fields": fields,
        "rows": [{"key": key, "values": values, **extra} for key, values, extra in rows],
    }


def _contract(quantities):
    return decision.Contract(
        actions=(
            decision.Action("hold", quantities, decision.x(0) * 0),
            decision.Action("act", quantities, decision.x(0) * decision.x(1) - 0.2),
        ),
        target_population="target",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )


def _run(request, contract, **kwargs):
    """Decide, then read the composition back by replaying the retained receipt."""
    decision_result, receipt = bridge.joint_participant_decision(request, contract, **kwargs)
    composition = bridge.joint_participant_composition(
        receipt, retained_identity=artifact_identity(receipt)
    )
    return decision_result, composition, receipt


def _act_probability(prevalence):
    return (1 - prevalence) * BEHAVE[0] + prevalence * BEHAVE[1]


def test_overlapping_sources_compose_through_one_joint_term_per_participant():
    quantities = _quantities("target")
    survey = _source("survey", "measurement_survey", [2], [("a", [1.2], {}), ("b", [-0.3], {})])
    log = _source("log", "behavioural_log", [1], [("a", [1], {}), ("c", [0], {})])
    # A third family records both fields for participant "a" again, consistently.
    choices = _source(
        "choices", "choice_responses", [1, 2], [("a", [1, 1.2], {}), ("d", [None, 0.7], {})]
    )
    request = _request([survey, log, choices], quantities)
    result, composition, receipt = _run(request, _contract(quantities))
    assert composition.participants == 4
    assert composition.contributions == 6
    assert sorted(composition.overlaps) == [
        ("log", "choices", 1),
        ("survey", "choices", 1),
        ("survey", "log", 1),
    ]
    # One joint term for a, one each for b, c and d.
    totals = [
        0.25
        * _participant(p, act=1, score=1.2)
        * _participant(p, score=-0.3)
        * _participant(p, act=0)
        * _participant(p, score=0.7)
        for p in GRID
    ]
    expected = _normalize(totals)
    assert result.source.weights == pytest.approx(expected, abs=1e-12)
    # Naive independent pooling counts a's survey, log and choice rows as three people.
    naive = _normalize(
        [
            0.25
            * _participant(p, score=1.2)
            * _participant(p, score=-0.3)
            * _participant(p, act=1)
            * _participant(p, act=0)
            * _participant(p, act=1, score=1.2)
            * _participant(p, score=0.7)
            for p in GRID
        ]
    )
    assert max(abs(a - b) for a, b in zip(naive, expected, strict=True)) > 1e-3
    value = math.fsum(
        w * (p * _act_probability(p) - 0.2) for w, p in zip(expected, GRID, strict=True)
    )
    assert result.actions[1].expected_utility == pytest.approx(value, abs=1e-12)
    assert result.choice == ("act" if value > 0 else "hold")

    identity = artifact_identity(receipt)
    replay = bridge.consume_joint_participant_decision(receipt, retained_identity=identity)
    assert replay.verdict == result.verdict
    with pytest.raises(CausalError):
        bridge.consume_joint_participant_decision(receipt + b"x", retained_identity=identity)
    worker = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from antecedent.scientific_bridge import consume_joint_participant_decision\n"
            "data = bytes.fromhex(sys.argv[1])\n"
            "print(consume_joint_participant_decision(data, retained_identity=sys.argv[2])"
            ".choice)",
            receipt.hex(),
            identity,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert worker.stdout.strip() == result.choice

    # Declaring the sources independent while they share participants is refused.
    with pytest.raises(CausalError, match=reason_details.joint_participant.INDEPENDENT_POOLING):
        bridge.joint_participant_decision(
            _request([survey, log, choices], quantities, "independent_sources"),
            _contract(quantities),
        )
    # Disjoint sources compose identically under either declaration.
    other = _source("other", "trial_arm", [1], [("x", [1], {}), ("y", [0], {})])
    alone = _request([survey, other], quantities, "independent_sources")
    pooled, pooled_composition, _ = _run(alone, _contract(quantities))
    assert pooled_composition.overlaps == ()
    assert pooled.source.weights == pytest.approx(
        _normalize(
            [
                0.25
                * _participant(p, score=1.2)
                * _participant(p, score=-0.3)
                * _participant(p, act=1)
                * _participant(p, act=0)
                for p in GRID
            ]
        ),
        abs=1e-12,
    )


def test_hierarchical_groups_integrate_group_parameters_exactly():
    quantities = _quantities("target")
    scores = {"east": (1.4, 0.9), "west": (-0.2,)}
    rows = [
        (f"{group}-{i}", [score], {"group": group})
        for group, values in scores.items()
        for i, score in enumerate(values)
    ]
    survey = _source("survey", "measurement_survey", [2], rows)
    low, high = (0.5, 0.3, 0.1, 0.1), (0.1, 0.1, 0.3, 0.5)
    request = _request([survey], quantities)
    request["prior"] = [0.5, 0.5]
    request["hierarchy"] = {
        "exchangeability_assumption": "Regions are exchangeable draws from one population.",
        "groups": ["east", "west"],
        "target_group": "east",
        "population": [list(low), list(high)],
    }
    result, _, receipt = _run(request, _contract(quantities))

    def group_term(group, j):
        return math.prod(_participant(GRID[j], score=s) for s in scores[group])

    # Brute-force enumeration over every pair of group parameters.
    def hyper_mass(law):
        return math.fsum(
            law[i] * law[j] * group_term("east", i) * group_term("west", j)
            for i, j in itertools.product(range(4), repeat=2)
        )

    mass = _normalize([0.5 * hyper_mass(low), 0.5 * hyper_mass(high)])
    expected = []
    for m, law in enumerate((low, high)):
        east_total = math.fsum(law[i] * group_term("east", i) for i in range(4))
        expected.extend(mass[m] * law[j] * group_term("east", j) / east_total for j in range(4))
    assert result.source.weights == pytest.approx(expected, abs=1e-12)
    value = math.fsum(
        w * (GRID[j % 4] * _act_probability(GRID[j % 4]) - 0.2) for j, w in enumerate(expected)
    )
    assert result.actions[1].expected_utility == pytest.approx(value, abs=1e-12)
    assert (
        bridge.consume_joint_participant_decision(
            receipt, retained_identity=artifact_identity(receipt)
        ).verdict
        == result.verdict
    )

    # Without a target group the delivered rows predict a new group from the population.
    population = deepcopy(request)
    del population["hierarchy"]["target_group"]
    fresh, _ = bridge.joint_participant_decision(population, _contract(quantities))
    expected_new = [mass[m] * law[j] for m, law in enumerate((low, high)) for j in range(4)]
    assert fresh.source.weights == pytest.approx(expected_new, abs=1e-12)

    missing = deepcopy(request)
    missing["hierarchy"]["exchangeability_assumption"] = ""
    with pytest.raises(CausalError, match=reason_details.joint_participant.EXCHANGEABILITY_MISSING):
        bridge.joint_participant_decision(missing, _contract(quantities))
    undeclared = deepcopy(request)
    undeclared["sources"][0]["rows"][0]["group"] = "north"
    with pytest.raises(CausalError, match=reason_details.joint_participant.GROUP_UNDECLARED):
        bridge.joint_participant_decision(undeclared, _contract(quantities))
    ungrouped = deepcopy(request)
    del ungrouped["sources"][0]["rows"][0]["group"]
    with pytest.raises(CausalError, match=reason_details.joint_participant.GROUP_UNDECLARED):
        bridge.joint_participant_decision(ungrouped, _contract(quantities))


def test_unidentified_inconsistent_and_unsupported_evidence_is_refused():
    quantities = _quantities("target")
    survey = _source("survey", "measurement_survey", [2], [("a", [1.2], {}), ("b", [-0.3], {})])
    log = _source("log", "behavioural_log", [1], [("a", [1], {})])
    contract = _contract(quantities)

    foreign = deepcopy(log)
    foreign["namespace"] = "panel"
    with pytest.raises(CausalError, match=reason_details.joint_participant.NAMESPACE_UNDECIDABLE):
        bridge.joint_participant_decision(_request([survey, foreign], quantities), contract)
    declared = _request([survey, foreign], quantities)
    declared["disjoint_assumption"] = "The panel and the survey recruit from separate frames."
    assert _run(declared, contract)[1].overlaps == ()

    clash = _source("clash", "choice_responses", [2], [("a", [2.4], {})])
    with pytest.raises(
        CausalError, match=reason_details.joint_participant.INCONSISTENT_PARTICIPANT
    ):
        bridge.joint_participant_decision(_request([survey, clash], quantities), contract)

    duplicate = deepcopy(survey)
    duplicate["rows"].append(duplicate["rows"][0])
    with pytest.raises(CausalError, match=reason_details.joint_participant.DUPLICATE_PARTICIPANT):
        bridge.joint_participant_decision(_request([duplicate], quantities), contract)

    ordinal = _request([survey], quantities)
    ordinal["fields"][2] = {
        "id": "score",
        "role": "outcome",
        "kind": "ordinal",
        "levels": ["1", "2"],
    }
    with pytest.raises(CausalError, match=reason_details.joint_participant.UNSUPPORTED_FIELD_KIND):
        bridge.joint_participant_decision(ordinal, contract)

    unknown = _request([_source("s", "wearable_stream", [2], [("a", [1.0], {})])], quantities)
    with pytest.raises(
        CausalError, match=reason_details.joint_participant.INVALID_DECLARATION
    ) as invalid:
        bridge.joint_participant_decision(unknown, contract)
    assert invalid.value.reason_code == "invalid_argument"

    wrong_mean = _request([survey], quantities)
    wrong_mean["projections"][1]["quantity"] = quantities[0]._wire()
    with pytest.raises(
        CausalError, match=reason_details.joint_participant.PROJECTION_MISMATCH
    ) as mismatch:
        bridge.joint_participant_decision(wrong_mean, contract)
    assert mismatch.value.reason_code == "quantity_semantics_mismatch"

    # A declaration larger than the execution's memory limit is a resource refusal, not an
    # invalid declaration.
    crowded = _request([deepcopy(survey) for _ in range(9)], quantities)
    for index, source in enumerate(crowded["sources"]):
        source["id"] = f"survey-{index}"
    with pytest.raises(CausalResourceError):
        bridge.joint_participant_decision(
            crowded, contract, execution=Execution(limits=ResourceLimits(memory_bytes=2048))
        )

    cancel = CancellationToken()
    cancel.cancel()
    with pytest.raises(CausalCancelledError):
        bridge.joint_participant_decision(
            _request([survey], quantities), contract, execution=Execution(cancel=cancel)
        )
    budget = Execution(limits=ResourceLimits(memory_bytes=2048))
    with pytest.raises(CausalResourceError):
        bridge.joint_participant_decision(
            _request([survey], quantities), contract, execution=budget
        )


def test_participants_bind_to_ledger_sources_and_go_stale_with_them():
    quantities = _quantities("target")
    held = {
        "survey": ["a", "b"],
        "log": ["a", "c"],
    }
    survey = _source("survey", "measurement_survey", [2], [("a", [1.2], {}), ("b", [-0.3], {})])
    log = _source("log", "behavioural_log", [1], [("a", [1], {}), ("c", [0], {})])
    result, receipt = bridge.joint_participant_decision(
        _request([survey, log], quantities), _contract(quantities)
    )
    retained = artifact_identity(receipt)
    ledger = el.EvidenceLedger()
    sources = {
        name: ledger.add_source(
            el.SourceDeclaration(
                name, "observation_set", observations=[("people", key) for key in keys]
            )
        )
        for name, keys in held.items()
    }
    wrong = ledger.add_source(
        el.SourceDeclaration(
            "wrong", "observation_set", observations=[("people", "z"), ("people", "y")]
        )
    )
    head = ledger.head
    with pytest.raises(CausalError, match="survey ledger membership"):
        bridge.register_joint_participant_decision(
            ledger, receipt, retained_identity=retained, sources={**sources, "survey": wrong}
        )
    with pytest.raises(CausalError):
        bridge.register_joint_participant_decision(
            ledger, receipt, retained_identity=retained, sources={"survey": sources["survey"]}
        )
    assert ledger.head == head
    binding = bridge.register_joint_participant_decision(
        ledger, receipt, retained_identity=retained, sources=sources
    )
    head = ledger.head
    assert (
        bridge.register_joint_participant_decision(
            ledger, receipt, retained_identity=retained, sources=sources
        )
        == binding
    )
    restored = bridge.JointParticipantEvidenceBinding.from_dict(binding.to_dict())
    current = bridge.current_joint_participant_decision(
        ledger,
        restored,
        receipt,
        retained_binding=binding.identity,
        expected_head=head,
    )
    assert current.verdict == result.verdict
    record = ledger.result(binding.result)
    assert record is not None and record.data_reuse
    require_success(ledger.revise_source(el.SourceRevision.withdraw(sources["log"], "withdrawn")))
    with pytest.raises(CausalError, match="trusted current revision"):
        bridge.current_joint_participant_decision(
            ledger, restored, receipt, retained_binding=binding.identity, expected_head=head
        )
    with pytest.raises(CausalError, match="no longer current"):
        bridge.current_joint_participant_decision(
            ledger,
            restored,
            receipt,
            retained_binding=binding.identity,
            expected_head=ledger.head,
        )
    assert (
        bridge.consume_joint_participant_decision(receipt, retained_identity=retained).verdict
        == result.verdict
    )
