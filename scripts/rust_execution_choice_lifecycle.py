"""Verify the retained choice source and exact historical choice reader."""

from functools import lru_cache

from _rust_digest import pin
from rust_execution_kernel_preparation import _module_functions
from rust_execution_temporal_transport import _body, _fingerprint

_FACADE = "crates/antecedent/src/analysis/choice_inference.rs"
_FACADE_CHECKS = {
    "ChoiceInferenceSession::prepare_with_context":
        pin("choice_lifecycle.ChoiceInferenceSession::prepare_with_context"),
    "ChoiceInferenceSession::consume_current":
        pin("choice_lifecycle.ChoiceInferenceSession::consume_current"),
    "consume_choice_inference_result_artifact":
        pin("choice_lifecycle.consume_choice_inference_result_artifact"),
    "retained_source_from_artifact":
        pin("choice_lifecycle.retained_source_from_artifact"),
}

_READER = "crates/antecedent-io/src/choice_inference_result_artifact.rs"
_READER_CHECKS = {
    "check":
        pin("choice_lifecycle.check"),
    "check_against":
        pin("choice_lifecycle.check_against"),
    "ChoiceInferenceResultArtifact::from_bytes":
        pin("choice_lifecycle.ChoiceInferenceResultArtifact::from_bytes"),
    "decode_meta":
        pin("choice_lifecycle.decode_meta"),
    "retained_choice_source_from_artifact":
        pin("choice_lifecycle.retained_choice_source_from_artifact"),
    "verify_retained_choice_sources":
        pin("choice_lifecycle.verify_retained_choice_sources"),
    "replay_choice_result":
        pin("choice_lifecycle.replay_choice_result"),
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
