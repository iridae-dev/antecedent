"""The direct ``SelectiveDiscovery.resume`` warns, and ``resume_compiled`` resumes the same search
through the compiled structure-discovery route with the same outcome and the same run report."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import selective_discovery as sd
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.outcomes import require_success

NAMES = ("a", "b", "c", "d")


def _data(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    c = 0.8 * a + 0.8 * b + 0.6 * rng.normal(size=n)
    d = 0.9 * c + 0.5 * rng.normal(size=n)
    return {"a": a, "b": b, "c": c, "d": d}


def test_resume_warns_and_the_compiled_resume_matches_it():
    data = _data(800, 3)
    contract = sd.StaticContract(NAMES, algorithm="pc", alpha=0.01, seed=0)
    adapter = sd.SelectiveDiscovery("static")
    adapter.run(contract, data)
    exported = adapter.export_state("run-compiled")

    with pytest.warns(AntecedentDeprecationWarning, match="SelectiveDiscovery.resume"):
        resumed, report = require_success(
            sd.SelectiveDiscovery.resume(contract, data, exported.artifact, exported.identity)
        )
    compiled = sd.resume_compiled(contract, data, exported.artifact, exported.identity)

    assert resumed.outcome is not None
    assert compiled.outcome.result_identity == resumed.outcome.result_identity
    assert compiled.outcome.structure_identity == resumed.outcome.structure_identity
    assert compiled.report == report
    assert compiled.report.work.ci_tests_attempted == 0
    assert compiled.program is not None and len(compiled.program) == 64


def test_the_compiled_resume_returns_the_live_search_the_direct_resume_returns():
    data = _data(800, 3)
    contract = sd.StaticContract(NAMES, algorithm="pc", alpha=0.01, seed=0)
    adapter = sd.SelectiveDiscovery("static")
    adapter.run(contract, data)
    exported = adapter.export_state("run-live")

    compiled = sd.resume_compiled(contract, data, exported.artifact, exported.identity)
    live = compiled.session
    assert isinstance(live, sd.SelectiveDiscovery)
    assert live.outcome is not None
    assert live.outcome.result_identity == compiled.outcome.result_identity
    assert live.retained_statistics == adapter.retained_statistics
    assert live.plan(contract, data)
    assert live.run(contract, data).work.is_pure_reuse
    again = live.export_state("run-live")
    assert again.identity == exported.identity
    claims = live.add_claims()
    assert claims.keys is not None


def test_the_compiled_resume_refuses_an_unusable_artifact():
    data = _data(200, 5)
    contract = sd.StaticContract(NAMES, algorithm="pc", alpha=0.01, seed=0)
    with pytest.raises(sd.SelectiveDiscoveryRefusal):
        sd.resume_compiled(contract, data, b"not an artifact")


def test_compiled_resume_across_processes_refuses_mismatches(tmp_path):
    data = _data(400, 23)
    contract = sd.StaticContract(NAMES, algorithm="pc", alpha=0.01, seed=0)
    original = sd.SelectiveDiscovery("static")
    original.run(contract, data)
    expected = original.outcome
    assert expected is not None
    exported = original.export_state("portable-resume")
    artifact_path = tmp_path / "state.bin"
    data_path = tmp_path / "data.npz"
    artifact_path.write_bytes(exported.artifact)
    np.savez(data_path, **data)

    script = r"""
import json, os, sys
import numpy as np
from antecedent import selective_discovery as sd
from antecedent.errors import CausalCompileError
names = ("a", "b", "c", "d")
with np.load(sys.argv[2], allow_pickle=False) as source:
    data = {name: source[name] for name in names}
artifact = open(sys.argv[1], "rb").read()
contract = sd.StaticContract(names, algorithm="pc", alpha=0.01, seed=0)
resumed = sd.resume_compiled(contract, data, artifact, sys.argv[3])
normal = sd.SelectiveDiscovery("static")
normal.run(contract, data)
def rejected(contract, data, identity):
    try:
        sd.resume_compiled(contract, data, artifact, identity)
    except (sd.SelectiveDiscoveryRefusal, CausalCompileError) as exc:
        return str(exc)
    raise AssertionError("mismatched resume was accepted")
changed = dict(data)
changed["a"] = data["a"].copy()
changed["a"][0] += 1.0
other = sd.StaticContract(names, algorithm="pc", alpha=0.05, seed=0)
print(json.dumps({
    "pid": os.getpid(),
    "result": resumed.outcome.result_identity,
    "structure": resumed.outcome.structure_identity,
    "normal_result": normal.outcome.result_identity,
    "normal_structure": normal.outcome.structure_identity,
    "attempted": resumed.report.work.ci_tests_attempted,
    "program": resumed.program,
    "data_refusal": rejected(contract, changed, sys.argv[3]),
    "contract_refusal": rejected(other, data, sys.argv[3]),
    "identity_refusal": rejected(contract, data, "0" * 64),
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(artifact_path), str(data_path), exported.identity],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    observed = json.loads(completed.stdout)
    assert observed["pid"] != os.getpid()
    assert observed["result"] == observed["normal_result"] == expected.result_identity
    assert observed["structure"] == observed["normal_structure"] == expected.structure_identity
    assert observed["attempted"] == 0
    assert len(observed["program"]) == 64
    assert reason_details.selective_discovery.DATA_MISMATCH in observed["data_refusal"]
    assert "discovery_statistics_invalid" in observed["contract_refusal"]
    assert reason_details.selective_discovery.IDENTITY_MISMATCH in observed["identity_refusal"]
