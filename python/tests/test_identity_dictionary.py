"""Identity dictionary: every domain is inspectable where advertised."""

from __future__ import annotations

import re
from collections.abc import Mapping

import antecedent as ant
import numpy as np
from antecedent.outcomes import require_success

from _repo_text import REPO_ROOT, load_toml

ROOT = REPO_ROOT
IDENTITY = load_toml(ROOT / "contract" / "identity.toml")
GRAPH = [("t", "y"), ("z", "y")]


def _data(seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=128)
    t = (rng.uniform(size=128) < 0.5).astype(float)
    return {"t": t, "y": 2 * t + z + rng.normal(scale=0.1, size=128), "z": z}


def test_identity_domains_match_native_order():
    assert [row["domain"] for row in IDENTITY["identity"]] == [
        "target",
        "identification",
        "identification_product",
        "program",
        "inference_binding",
        "observation",
        "data_snapshot",
        "execution",
        "claim",
        "score_reuse",
        "target_weights",
        "learned_trial",
        "transport_certificate",
        "cyclic_solution",
        "cyclic_recovery",
        "obligation_coordinate",
    ]


def test_naming_rows_are_complete():
    seen = set()
    for row in IDENTITY["identity"]:
        assert row["naming_row"] not in seen
        seen.add(row["naming_row"])
        assert row["python"] in row["doc_python"]
        assert row["doc_rust"] and row["doc_python"]


HEX64 = re.compile(r"[0-9a-f]{64}")


def _contract_value(section: dict, key_path: str):
    cur = section
    for key in key_path.split("."):
        assert isinstance(cur, Mapping) and key in cur, f"{key_path} missing from the contract"
        cur = cur[key]
    return cur


def _hex(value) -> str:
    return value if isinstance(value, str) else bytes(value).hex()


def test_prepared_and_loaded_availability():
    # A prepared study materializes no score table, so score_reuse (like the data
    # snapshot) is advertised from the completed execution and its artifact; a
    # nonconstant retarget of the completed study adds target_weights.
    data = _data()
    prepared = ant.prepare(
        data,
        graph=[("z", "t"), ("z", "y"), ("t", "y")],
        query=ant.AverageEffect("t", "y"),
        estimator="aipw",
        refute="none",
        inference=ant.Frequentist(bootstrap=0),
    )
    slots = prepared.inspect()
    outcome = ant.estimate(prepared)
    executed = require_success(outcome)
    # The prepared branch is immutable; the completed study the outcome retains owns the scores.
    retargeted = outcome.study.retarget(np.exp(data["z"] / 3), depends_on=["z"])
    artifact = retargeted.export()
    exported = bytes(artifact)
    loaded_slots = require_success(ant.load(exported, expected=artifact.expectation)).inspect()
    section = ant.artifacts.loads(exported).contract
    for row in IDENTITY["identity"]:
        if not row["python"].startswith("inspect()."):
            # Artifact-manifest-only identities (learned_trial, transport_certificate)
            # have no inspect() slot: they identify a whole exported artifact, not a
            # prepared/loaded study, so there is no contract key to cross-check here.
            continue
        attr = row["python"].removeprefix("inspect().")
        prepared_value = getattr(slots, attr)
        loaded_value = getattr(loaded_slots, attr)
        if "prepared" in row["availability"]:
            assert isinstance(prepared_value, str) and HEX64.fullmatch(prepared_value), attr
        else:
            assert prepared_value is None, attr
        assert "loaded" in row["availability"], attr
        assert isinstance(loaded_value, str) and HEX64.fullmatch(loaded_value), attr
        assert _hex(_contract_value(section, row["contract_key"])) == loaded_value, attr
    assert executed.inspect().target_weights_id is None
    assert HEX64.fullmatch(executed.inspect().score_reuse_id)
