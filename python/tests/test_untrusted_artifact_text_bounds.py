"""Caller-supplied artifact text is bounded before any parser or expansion allocates."""

from __future__ import annotations

import json

import pytest
from antecedent import Execution, ResourceLimits, _native
from antecedent._artifact_protocol import inspect_artifact
from antecedent._untrusted_text import artifact_ceiling, loads_untrusted
from antecedent.descriptive import replay_descriptive_comparison
from antecedent.errors import CausalResourceError, CausalSerializationError
from antecedent.matched import replay_matched_case_control


def _compact(set_types: list[list[int]]) -> bytes:
    """A matched case-control container declaring ``set_types``, written by the native exporter."""
    container, _ = _native.matched_case_control_export(
        "matched_case_control",
        "conditional_odds_ratio",
        "point_only",
        [tuple(row) for row in set_types],
        (0, 0, 0, 0, 0),
        0.0,
        1.0,
    )
    return bytes(container)


def test_declared_set_count_is_quoted_before_expansion_with_no_memory_limit():
    huge = _compact([[2, 1, 1, 1, 10**12]])
    with pytest.raises(CausalResourceError, match="expands past"):
        replay_matched_case_control(huge, retained_identity=None)


def test_explicit_max_rows_cannot_exceed_the_memory_budget():
    huge = _compact([[2, 1, 1, 1, 10**12]])
    execution = Execution(limits=ResourceLimits(memory_bytes=1024**2))
    with pytest.raises(CausalResourceError, match="expands past"):
        replay_matched_case_control(huge, max_rows=10**15, execution=execution)


def test_oversize_text_is_refused_before_parsing():
    execution = Execution(limits=ResourceLimits(memory_bytes=1024))
    blob = b'{"format": "matched_case_control_v1", "pad": "' + b"x" * 4096 + b'"}'
    assert artifact_ceiling(execution) == 1024
    for replay in (replay_matched_case_control, replay_descriptive_comparison):
        with pytest.raises(CausalSerializationError, match="ceiling"):
            replay(blob, execution=execution)
    with pytest.raises(CausalSerializationError, match="ceiling"):
        loads_untrusted(blob.decode(), "artifact", execution)


def test_tree_is_quoted_against_the_memory_limit():
    execution = Execution(limits=ResourceLimits(memory_bytes=1000))
    with pytest.raises(CausalSerializationError, match="memory limit"):
        loads_untrusted(b"[" + b"1," * 200 + b"1]", "artifact", execution)


def test_default_ceiling_is_the_native_untrusted_default():
    assert artifact_ceiling(None) == 80 * 1024 * 1024


def test_inspect_refuses_oversize_json_and_deep_nesting():
    deep = b"{" + b'"a":{' * 100000 + b"}" * 100001
    with pytest.raises(CausalSerializationError):
        inspect_artifact(deep)


def test_native_json_over_the_ceiling_is_an_execution_resource_refusal():
    from antecedent import _native

    execution = Execution(limits=ResourceLimits(memory_bytes=1024))
    text = json.dumps({"pad": "x" * 4096})
    with pytest.raises(CausalResourceError, match=r"bytes needed, ceiling 1024 bytes") as raised:
        execution._call(_native.planning_program_identity_py, text)
    assert raised.value.reason_code == "execution_resource_limit"
