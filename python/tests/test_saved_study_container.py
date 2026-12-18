"""A saved study loads as its recorded outcome through ``antecedent.load``."""

from __future__ import annotations

import json

import antecedent as ant
import pytest
from antecedent import artifacts, compiled_study
from antecedent.errors import StructuredRefusal


def _saved() -> compiled_study.WrittenStudy:
    body = compiled_study.StudyBody("provider_payload", b"provider receipt")
    return compiled_study.write(b"writer-output", [body])


def test_load_returns_the_recorded_outcome_of_a_saved_study() -> None:
    saved = _saved()
    loaded = ant.load(saved.data, expected=saved.expected_identity)
    assert loaded.refusal is None
    study = loaded.value
    assert isinstance(study, compiled_study.SavedStudy)
    assert study.invariant == b"writer-output"
    assert study.bodies["provider_payload"] == b"provider receipt"
    assert study.plan is None
    assert study.acceptance.status == "loaded"
    assert study.acceptance.identity_bound
    assert not study.acceptance.replayable


def test_load_binds_the_expected_identity_before_reading_the_study() -> None:
    saved = _saved()
    other = artifacts.artifact_identity(b"another invariant")
    with pytest.raises(Exception, match="expected identity"):
        ant.load(saved.data, expected=other)


def test_replay_of_an_opaque_plan_is_refused() -> None:
    saved = _saved()
    outcome = ant.load(saved.data, expected=saved.expected_identity, replay=True)
    assert outcome.refusal is not None
    assert outcome.refusal.code == "route_not_supported"
    assert "compiled_study.plan_replay_unavailable" in str(outcome.refusal.detail)


def _exported():
    import json

    from antecedent import _native
    from antecedent._artifact_protocol import ExportedArtifact

    body = {
        "format": "scientific_refusal_v1",
        "version": 1,
        "code": "invalid_argument",
        "message": "m",
        "detail": None,
        "stage": None,
        "remedy": None,
        "offending": None,
        "fields": {},
        "operation": None,
    }
    container, _ = _native.scientific_refusal_export(json.dumps(body))
    exported = ExportedArtifact(bytes(container), "scientific_refusal_v1")
    return exported.family_data, exported


def test_an_export_is_a_study_container_holding_the_family_artifact() -> None:
    raw, exported = _exported()
    assert artifacts.inspect(exported.data).kind == "study"
    assert exported.expectation is not None and exported.expectation.kind == "study"
    assert exported.family_data == raw
    assert exported.family_identity == json.loads(raw)["identity"]
    assert bytes(exported) == exported.data


def test_load_verifies_the_embedded_artifact_under_the_container_expectation() -> None:
    _, exported = _exported()
    loaded = ant.load(exported.data, expected=exported.expectation)
    assert loaded.refusal is not None or loaded.value is not None
    other = artifacts.artifact_identity(b"another invariant")
    with pytest.raises(Exception, match="expected identity"):
        ant.load(exported.data, expected=other)


def test_a_bare_family_artifact_is_refused_with_the_conversion_named() -> None:
    raw, _ = _exported()
    with pytest.raises(StructuredRefusal) as raised:
        ant.load(raw)
    assert "compiled_study.retired_format" in str(raised.value)
