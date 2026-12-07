"""Checkpointed compiled operations: resume equals the uninterrupted run bit for bit.

The oracles are the direct, uninterrupted routes (``scenario_shared_covariance`` and the
fixed-sampler nested-Markov posterior); a checkpoint carries computation state only.
"""

import dataclasses
import json
import subprocess
import sys

import antecedent
import pytest
from antecedent import checkpointed
from antecedent.errors import CausalCancelledError
from antecedent.graph import Admg
from antecedent.transport import advanced as transport
from antecedent.transport._advanced_producers import (
    _nested_posterior_candidate as direct_posterior,
)

ROWS = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1), (1, 1, 0)]
SEED = 20_260_101
REPLICATES = 40


def table():
    return transport.RowTable(["z", "x", "y"], ROWS, [f"u{i}" for i in range(len(ROWS))])


def scenarios():
    def linear(name, terms):
        return transport.ScenarioEstimator(
            name, transport.LinearScore([transport.ScoreTerm(c, w) for c, w in terms])
        )

    return [
        linear("a", [(1.0, {"x": 1, "y": 1}), (-1.0, {"x": 0, "y": 1})]),
        linear("b", [(1.0, {"x": 1, "y": 1}), (-1.0, {"x": 1, "y": 0})]),
    ]


def covariance_start(work=None, execution=None):
    return checkpointed.scenario_covariance(
        table(),
        scenarios(),
        replicates=REPLICATES,
        work=work,
        execution=execution or antecedent.Execution(seed=SEED),
    )


def direct_covariance():
    return transport.scenario_shared_covariance(
        table(),
        scenarios(),
        execution=antecedent.Execution(seed=SEED),
        replicates=REPLICATES,
    )


def same(left, right):
    assert left.covariance == right.covariance
    assert left.replicate_digest == right.replicate_digest


def graph():
    return Admg.from_edges(
        ["X1", "X2", "X3", "X4"], [("X1", "X2"), ("X2", "X3"), ("X3", "X4")], [("X2", "X4")]
    )


REGIMES = [{"counts": [1] * 16}]


def posterior_start(work=None, execution=None):
    return checkpointed.nested_markov_posterior(
        graph=graph(),
        regimes=REGIMES,
        work=work,
        execution=execution or antecedent.Execution(seed=817),
    )


def test_covariance_interrupted_and_resumed_equals_uninterrupted():
    first = covariance_start(work=15)
    assert (first.completed, first.total, first.remaining) == (15, REPLICATES, 25)
    second = checkpointed.resume(first, work=10)
    assert second.completed == 25
    same(checkpointed.resume(second), direct_covariance())
    same(covariance_start(), direct_covariance())


def test_covariance_duplicate_and_overlapping_delivery_contribute_once():
    first = covariance_start(work=25)
    other = checkpointed.resume(covariance_start(work=10), work=20)
    done = checkpointed.resume(first, deliveries=[other, first])
    same(done, direct_covariance())


def test_covariance_tampered_or_incompatible_state_is_refused():
    state = covariance_start(work=10)
    tampered = dataclasses.replace(state, data=state.data[:-1] + bytes([state.data[-1] ^ 1]))
    with pytest.raises(checkpointed.CheckpointRefusal) as caught:
        checkpointed.resume(tampered)
    assert caught.value.detail.startswith("unit_checkpoint.")
    other = checkpointed.scenario_covariance(
        table(), scenarios(), replicates=REPLICATES + 1, work=5,
        execution=antecedent.Execution(seed=SEED),
    )
    with pytest.raises(checkpointed.CheckpointRefusal) as caught:
        checkpointed.resume(state, deliveries=[other])
    assert caught.value.detail == "unit_checkpoint.binding_mismatch"


def test_covariance_cancellation_before_publication_publishes_nothing():
    token = antecedent.CancellationToken()
    token.cancel()
    with pytest.raises((CausalCancelledError, checkpointed.CheckpointRefusal)):
        covariance_start(execution=antecedent.Execution(seed=SEED, cancel=token))
    state = covariance_start(work=10)
    with pytest.raises((CausalCancelledError, checkpointed.CheckpointRefusal)):
        checkpointed.resume(state, execution=antecedent.Execution(seed=SEED, cancel=token))


def test_exact_enumeration_has_no_unit_boundary_and_is_refused():
    with pytest.raises(checkpointed.CheckpointRefusal) as caught:
        checkpointed.scenario_covariance(
            table(), scenarios(), method="exact_enumeration", work=1,
            execution=antecedent.Execution(seed=SEED),
        )
    assert caught.value.detail == "unit_checkpoint.not_eligible"


def test_work_must_be_positive():
    with pytest.raises((checkpointed.CheckpointRefusal, ValueError, antecedent.errors.CausalValueError)):
        covariance_start(work=0)


def test_posterior_interrupted_and_resumed_equals_uninterrupted():
    oracle = direct_posterior(graph=graph(), regimes=REGIMES, seed=817)
    first = posterior_start(work=2)
    assert (first.completed, first.total) == (2, 4)
    done = checkpointed.resume(first)
    assert done.to_dict() == oracle.to_dict()
    assert posterior_start().to_dict() == oracle.to_dict()


def test_posterior_duplicate_delivery_and_tamper():
    oracle = direct_posterior(graph=graph(), regimes=REGIMES, seed=817)
    first = posterior_start(work=3)
    done = checkpointed.resume(first, deliveries=[first, posterior_start(work=1)])
    assert done.to_dict() == oracle.to_dict()
    tampered = dataclasses.replace(first, data=first.data[:-1] + bytes([first.data[-1] ^ 1]))
    with pytest.raises(checkpointed.CheckpointRefusal):
        checkpointed.resume(tampered)


def test_progress_and_stages_are_reported_with_exact_counts():
    fractions, stages = [], []
    execution = antecedent.Execution(
        seed=SEED,
        on_progress=lambda fraction, stage: fractions.append((fraction, stage)),
        on_stage=lambda name, payload: stages.append((name, payload)),
    )
    checkpointed.resume(covariance_start(work=10), execution=execution)
    assert fractions[-1] == (1.0, "reduce")
    names = [name for name, _ in stages]
    assert names == ["checkpoint_restore", "replicates", "reduce"]
    assert stages[1][1]["completed"] == stages[1][1]["total"] == REPLICATES


def test_saved_checkpoint_reopens_under_retained_identity_and_rejects_others():
    saved = checkpointed.save(covariance_start(work=12))
    reopened = checkpointed.open_operation(saved.data, saved.expected_identity)
    assert reopened.completed == 12
    same(checkpointed.resume(reopened), direct_covariance())
    with pytest.raises(Exception):
        checkpointed.open_operation(saved.data, "0" * len(saved.expected_identity))


_CHILD = """
import json, sys
from antecedent import checkpointed
payload = json.load(open(sys.argv[1]))
state = checkpointed.open_operation(bytes.fromhex(payload["data"]), payload["identity"])
result = checkpointed.resume(state)
print(json.dumps({"covariance": result.covariance, "digest": result.replicate_digest}))
"""


def test_checkpoint_resumes_to_completion_in_a_fresh_process(tmp_path):
    saved = checkpointed.save(covariance_start(work=12))
    path = tmp_path / "saved.json"
    path.write_text(json.dumps({"data": saved.data.hex(), "identity": saved.expected_identity}))
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path)], capture_output=True, text=True, check=True
    )
    reported = json.loads(out.stdout)
    oracle = direct_covariance()
    assert reported["digest"] == oracle.replicate_digest
    assert [tuple(r) for r in reported["covariance"]] == [tuple(r) for r in oracle.covariance]
