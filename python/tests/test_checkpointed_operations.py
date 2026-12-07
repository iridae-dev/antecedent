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
from antecedent import compiled_study
from antecedent.execution import CheckpointRefusal
from antecedent.errors import CausalCancelledError
from antecedent.graph import Admg
from antecedent.transport import advanced as transport
from antecedent.transport._advanced_producers import (
    binary_nested_markov,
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


def covariance(work=None, checkpoint=None, execution=None, **options):
    return transport.scenario_shared_covariance(
        table(),
        scenarios(),
        replicates=REPLICATES,
        work=work,
        checkpoint=checkpoint,
        execution=execution or antecedent.Execution(seed=SEED),
        **options,
    )


def covariance_start(work=None, execution=None):
    return covariance(work=work, execution=execution)


def resume_covariance(state, work=None, execution=None):
    return covariance(work=work, checkpoint=state, execution=execution)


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


def posterior(work=None, checkpoint=None, execution=None):
    return binary_nested_markov(
        graph=graph(),
        regimes=REGIMES,
        work=work,
        checkpoint=checkpoint,
        execution=execution or antecedent.Execution(seed=817),
    )


def posterior_start(work=None, execution=None):
    return posterior(work=work, execution=execution)


def test_covariance_interrupted_and_resumed_equals_uninterrupted():
    first = covariance_start(work=15)
    assert (first.completed, first.total, first.remaining) == (15, REPLICATES, 25)
    second = resume_covariance(first, work=10)
    assert second.completed == 25
    same(resume_covariance(second), direct_covariance())
    same(covariance_start(), direct_covariance())


def test_covariance_duplicate_and_overlapping_delivery_contribute_once():
    first = covariance_start(work=25)
    other = resume_covariance(covariance_start(work=10), work=20)
    done = resume_covariance([first, other, first])
    same(done, direct_covariance())


def test_covariance_tampered_or_incompatible_state_is_refused():
    state = covariance_start(work=10)
    tampered = dataclasses.replace(state, data=state.data[:-1] + bytes([state.data[-1] ^ 1]))
    with pytest.raises(CheckpointRefusal) as caught:
        resume_covariance(tampered)
    assert caught.value.detail.startswith("unit_checkpoint.")
    other = transport.scenario_shared_covariance(
        table(), scenarios(), replicates=REPLICATES + 1, work=5,
        execution=antecedent.Execution(seed=SEED),
    )
    with pytest.raises(CheckpointRefusal) as caught:
        resume_covariance([state, other])
    assert caught.value.detail == "unit_checkpoint.binding_mismatch"


def test_covariance_cancellation_before_publication_publishes_nothing():
    token = antecedent.CancellationToken()
    token.cancel()
    with pytest.raises((CausalCancelledError, CheckpointRefusal)):
        covariance_start(execution=antecedent.Execution(seed=SEED, cancel=token))
    state = covariance_start(work=10)
    with pytest.raises((CausalCancelledError, CheckpointRefusal)):
        resume_covariance(state, execution=antecedent.Execution(seed=SEED, cancel=token))


def test_exact_enumeration_has_no_unit_boundary_and_is_refused():
    with pytest.raises(CheckpointRefusal) as caught:
        transport.scenario_shared_covariance(
            table(), scenarios(), method="exact_enumeration", work=1,
            execution=antecedent.Execution(seed=SEED),
        )
    assert caught.value.detail == "unit_checkpoint.not_eligible"


def test_work_must_be_positive():
    with pytest.raises((CheckpointRefusal, ValueError, antecedent.errors.CausalValueError)):
        covariance_start(work=0)


def test_posterior_interrupted_and_resumed_equals_uninterrupted():
    oracle = posterior()
    first = posterior_start(work=2)
    assert (first.completed, first.total) == (2, 4)
    done = posterior(checkpoint=first)
    assert done.inspect() == oracle.inspect()


def test_posterior_duplicate_delivery_and_tamper():
    oracle = posterior()
    first = posterior_start(work=3)
    done = posterior(checkpoint=[first, posterior_start(work=1), first])
    assert done.inspect() == oracle.inspect()
    tampered = dataclasses.replace(first, data=first.data[:-1] + bytes([first.data[-1] ^ 1]))
    with pytest.raises(CheckpointRefusal):
        posterior(checkpoint=tampered)


def test_progress_and_stages_are_reported_with_exact_counts():
    fractions, stages = [], []
    execution = antecedent.Execution(
        seed=SEED,
        on_progress=lambda fraction, stage: fractions.append((fraction, stage)),
        on_stage=lambda name, payload: stages.append((name, payload)),
    )
    resume_covariance(covariance_start(work=10), execution=execution)
    assert fractions[-1] == (1.0, "reduce")
    names = [name for name, _ in stages]
    assert names == ["checkpoint_restore", "replicates", "reduce"]
    assert stages[1][1]["completed"] == stages[1][1]["total"] == REPLICATES


def test_saved_checkpoint_reopens_under_retained_identity_and_rejects_others():
    saved = compiled_study.save_checkpoint(covariance_start(work=12))
    reopened = compiled_study.open_checkpoint(saved.data, saved.expected_identity)
    assert reopened.completed == 12
    same(resume_covariance(reopened), direct_covariance())
    with pytest.raises(Exception):
        compiled_study.open_checkpoint(saved.data, "0" * len(saved.expected_identity))


_CHILD = """
import json, sys
import antecedent
from antecedent import compiled_study
from antecedent.transport import advanced as transport
payload = json.load(open(sys.argv[1]))
state = compiled_study.open_checkpoint(bytes.fromhex(payload["data"]), payload["identity"])
rows = [tuple(r) for r in payload["rows"]]
table = transport.RowTable(["z", "x", "y"], rows, [f"u{i}" for i in range(len(rows))])
def linear(name, terms):
    return transport.ScenarioEstimator(
        name, transport.LinearScore([transport.ScoreTerm(c, w) for c, w in terms])
    )
scenarios = [
    linear("a", [(1.0, {"x": 1, "y": 1}), (-1.0, {"x": 0, "y": 1})]),
    linear("b", [(1.0, {"x": 1, "y": 1}), (-1.0, {"x": 1, "y": 0})]),
]
result = transport.scenario_shared_covariance(
    table, scenarios, replicates=payload["replicates"], checkpoint=state,
    execution=antecedent.Execution(seed=payload["seed"]),
)
print(json.dumps({"covariance": result.covariance, "digest": result.replicate_digest}))
"""


def test_checkpoint_resumes_to_completion_in_a_fresh_process(tmp_path):
    saved = compiled_study.save_checkpoint(covariance_start(work=12))
    path = tmp_path / "saved.json"
    path.write_text(
        json.dumps(
            {
                "data": saved.data.hex(),
                "identity": saved.expected_identity,
                "rows": ROWS,
                "replicates": REPLICATES,
                "seed": SEED,
            }
        )
    )
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(path)], capture_output=True, text=True, check=True
    )
    reported = json.loads(out.stdout)
    oracle = direct_covariance()
    assert reported["digest"] == oracle.replicate_digest
    assert [tuple(r) for r in reported["covariance"]] == [tuple(r) for r in oracle.covariance]
