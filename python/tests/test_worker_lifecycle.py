"""A cancelled worker does not invalidate a separately retained discovery checkpoint."""

import asyncio
import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest
from antecedent import Execution, ResourceLimits, aio
from antecedent import selective_discovery as sd


def test_cancelled_worker_drains_and_checkpoint_restarts_in_another_process(tmp_path):
    rng = np.random.default_rng(23)
    a, b = rng.normal(size=(2, 400))
    c = 0.8 * a + 0.8 * b + 0.6 * rng.normal(size=400)
    data = {"a": a, "b": b, "c": c, "d": 0.9 * c + 0.5 * rng.normal(size=400)}
    contract = sd.StaticContract(tuple(data), algorithm="pc", alpha=0.01, seed=0)
    source = sd.SelectiveDiscovery("static")
    source.run(contract, data)
    expected = source.outcome
    checkpoint = source.export_state("worker-lifecycle")
    artifact_path = tmp_path / "checkpoint.bin"
    data_path = tmp_path / "data.npz"
    np.savez(data_path, **data)
    producer_script = r"""
import sys, time
import numpy as np
from antecedent import selective_discovery as sd
with np.load(sys.argv[1], allow_pickle=False) as source:
    data = {name: source[name] for name in ("a", "b", "c", "d")}
contract = sd.StaticContract(tuple(data), algorithm="pc", alpha=0.01, seed=0)
adapter = sd.SelectiveDiscovery("static")
adapter.run(contract, data)
checkpoint = adapter.export_state("worker-lifecycle")
with open(sys.argv[2], "wb") as output:
    output.write(checkpoint.artifact)
print(checkpoint.identity, flush=True)
time.sleep(30)
"""
    producer = subprocess.Popen(
        [sys.executable, "-c", producer_script, str(data_path), str(artifact_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    published = threading.Event()
    producer_identity = []

    def read_identity():
        assert producer.stdout is not None
        producer_identity.append(producer.stdout.readline().strip())
        published.set()

    reader = threading.Thread(target=read_identity, daemon=True)
    reader.start()
    try:
        assert published.wait(30), "producer did not publish a checkpoint"
        assert producer_identity == [checkpoint.identity]
        assert producer.poll() is None
    finally:
        producer.terminate()
        reader.join(timeout=10)
        producer.communicate(timeout=10)
    assert producer.returncode != 0
    execution = Execution(threads=1, limits=ResourceLimits(memory_bytes=10_000_000))
    available = execution._handle.available_memory_bytes
    entered = threading.Event()
    exited = threading.Event()

    def interrupted(*, execution):
        entered.set()
        try:
            # This boundary makes the interruption deterministic without relying on
            # machine speed or pretending that an in-progress kernel is checkpointed.
            assert execution.cancel is not None
            for _ in range(500):
                if execution.cancel.is_cancelled():
                    break
                threading.Event().wait(0.01)
            else:
                raise AssertionError("worker did not receive cancellation")
            return sd.resume_compiled(
                contract, data, checkpoint.artifact, checkpoint.identity, execution=execution
            )
        finally:
            exited.set()

    async def cancel_and_retry():
        task = asyncio.create_task(aio.run(interrupted, execution=execution))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # aio.run must drain the started worker before returning cancellation.
        assert exited.is_set()
        assert execution._handle.available_memory_bytes == available
        return await aio.run(
            sd.resume_compiled,
            contract,
            data,
            checkpoint.artifact,
            checkpoint.identity,
            execution=execution,
        )

    retried = asyncio.run(cancel_and_retry())
    assert expected is not None
    assert retried.outcome.result_identity == expected.result_identity
    assert retried.outcome.structure_identity == expected.structure_identity
    assert retried.report.work.ci_tests_attempted == 0

    script = r"""
import json, os, sys
import numpy as np
from antecedent import Execution, selective_discovery as sd
with np.load(sys.argv[2], allow_pickle=False) as source:
    data = {name: source[name] for name in ("a", "b", "c", "d")}
contract = sd.StaticContract(tuple(data), algorithm="pc", alpha=0.01, seed=0)
result = sd.resume_compiled(contract, data, open(sys.argv[1], "rb").read(), sys.argv[3],
                            execution=Execution(threads=1))
print(json.dumps({"pid": os.getpid(), "result": result.outcome.result_identity,
                  "structure": result.outcome.structure_identity,
                  "attempted": result.report.work.ci_tests_attempted,
                  "program": result.program}))
"""
    worker = subprocess.run(
        [sys.executable, "-c", script, str(artifact_path), str(data_path), checkpoint.identity],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert worker.returncode == 0, worker.stderr
    actual = json.loads(worker.stdout)
    assert actual["pid"] != os.getpid()
    assert actual["result"] == retried.outcome.result_identity
    assert actual["structure"] == retried.outcome.structure_identity
    assert actual["attempted"] == retried.report.work.ci_tests_attempted
    assert actual["program"] == retried.program
