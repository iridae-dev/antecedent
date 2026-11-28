"""Verify the retained choice source and exact historical choice reader."""

from functools import lru_cache

from rust_execution_kernel_preparation import _module_functions
from rust_execution_temporal_transport import _body, _fingerprint

_FACADE = "crates/antecedent/src/analysis/choice_inference.rs"
_FACADE_CHECKS = {
    "ChoiceInferenceSession::prepare_with_context":
        "76169d9e59663679906eefe25c5d38a17f29b42f2ce4da26f542141d1f70ba95",
    "ChoiceInferenceSession::consume_current":
        "22b5b63600a01c6652d41be3b740e181e56c0812334eebed9749dd4cf68d8a6b",
    "consume_choice_inference_result_artifact":
        "114fd2445386c8736086f823aaf99f9b397c0041d0dcd8d7f8725e23033ec24b",
    "retained_source_from_artifact":
        "aa410c4db52147bd012e8e0d025a06d5bedac1790440eea361ffc42044fe76e8",
}

_READER = "crates/antecedent-io/src/choice_inference_result_artifact.rs"
_READER_CHECKS = {
    "check":
        "26d1068aa4c7ddbc0d46a4c3ac0b65536f77ed5de3464eb22be91a88022bcefc",
    "ChoiceInferenceResultArtifact::from_bytes":
        "e46a815fd143d9aeab66c770d5b1905cf3173d766f35901d195e89be0d7082c5",
    "decode_meta":
        "b446ed924a35d3227bddd9cb1d1652d807071ea431f371000a5e90216f1f3394",
    "retained_choice_source_from_artifact":
        "70d6cd716946620b6c493bd759e1e712581eff81e9094a707f9737f6763e3ae3",
    "verify_retained_choice_sources":
        "6ea9376903245b40fe7afe1dd932c604e610fdd6e9f77604b56850f8fdf4b155",
    "replay_choice_result":
        "5000f153a17863d2a2db329d54d9cf82ab8e956ce331e9b57d7a483f2f7e5361",
}

@lru_cache(maxsize=8)
def _methods(root, source, text):
    return _module_functions(root, source, text)[0]


def _matches(root, source, expected):
    methods = _methods(root, source, (root / source).read_text(encoding="utf-8"))
    return all(_fingerprint(_body(methods, key)) == digest for key, digest in expected.items())


def classify_choice_lifecycle(root, fn, definition, body):
    if definition.source != _FACADE:
        return None
    owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
    key = f"{owner}::{fn.name}" if owner else fn.name
    if key not in _FACADE_CHECKS or _fingerprint(body) != _FACADE_CHECKS[key]:
        return None
    if key == "ChoiceInferenceSession::consume_current" and not _matches(
        root, _FACADE, {"consume_choice_inference_result_artifact":
                         _FACADE_CHECKS["consume_choice_inference_result_artifact"]},
    ):
        return None
    if not _matches(root, _READER, _READER_CHECKS):
        return None
    if key == "ChoiceInferenceSession::prepare_with_context":
        return dict(
            source=_FACADE, disposition="prepared",
            witness="Checks the choice contract, source replay, and retained memory before preparing the session",
        )
    return dict(
        source=_FACADE, disposition="consumer",
        witness="Checks provenance, identities and numerical replay without using the live choice publication",
    )
