"""Check typed transport publication, identity replay and claim standing."""

from hashlib import sha256

from rust_execution_joint_panel import _compact, _free_item, _typed_item
from rust_execution_prepared_families import _checked_body

_FACADE = "crates/antecedent/src/analysis/typed_transported_mechanism.rs"
_SUPPORT = "crates/antecedent/src/support/unit.rs"
_COMPOSITION = "crates/antecedent/src/analysis/mechanism_composition.rs"
_MODEL = "crates/antecedent-model/src/typed_mechanism_transport.rs"
_ADMISSION = "crates/antecedent-model/src/typed_mechanism_transport/admission.rs"
_EVALUATION = "crates/antecedent-model/src/typed_mechanism_transport/evaluation.rs"
_FITTING = "crates/antecedent-model/src/typed_mechanism_transport/fitting.rs"
_OWNER = "antecedent::analysis::typed_transported_mechanism::TypedTransportedComposition"

_GATE = (
    (_FACADE, None, "publication_refusal",
     "6e5b2b36ff04bcb402b47297d80bea402dc1f1dd6f555458e1e0e5ef1e70934d"),
    (_SUPPORT, None, "begin_publication",
     "18e284196b9270c6f5b090a6b2ba2432a89558911a374a0ed215b263d1ad7a39"),
    (_SUPPORT, 'UnitPublication', "finish",
     "f8a3e20648896c1b1ceab6c09daaabf726b99c5c25f63ebf9c55b0f3b2d87f84"),
)
_FIT = (
    *_GATE,
    (_FITTING, None, "fit_mechanism_polled",
     "41c166134df0ac0f034b6ee7b5c0f3b7d0df1cc87381feebf04440631d2d4d1c"),
)
_REFIT = (
    *_GATE,
    (_FITTING, None, "refit_in_target_polled",
     "8648342d66911824fd7df8c53d862bb784afea15172193d212f5dac3de718783"),
    (_FITTING, None, "fit_mechanism_polled",
     "41c166134df0ac0f034b6ee7b5c0f3b7d0df1cc87381feebf04440631d2d4d1c"),
)
_REBUILD = (
    (_FACADE, None, "rebuild_typed_transport",
     "5873fee8695b6d2c543e5d534235cd34a5b006ec59b514caa3f81f59bedeaeac"),
    (_FACADE, None, "assumptions_of",
     "c66f1a100b56f97743175d852a1e83820a5e879d9558b3fb06f4b2f893c52d62"),
    (_MODEL, None, "invariance_check",
     "c605d10eccab1c142678513b64e87dbac7af7a12960d3458e1c3bd7a00bb59db"),
    (_ADMISSION, None, "transport_typed",
     "c26c7a63d66ae951f6148979dc840a9bb478996d63529c1b68d94437fb3e8d0d"),
    (_ADMISSION, None, "identity_of",
     "7ed0e4352d8c982f10ab6f14f10d3ce7c52ded3df3487e222fedf8f46edc4e81"),
    (_ADMISSION, None, "write_mechanism",
     "a74ee82620abdaba8d4ac20d379c6bc22d34daa8d92a30d63c550bcfd6f4ca69"),
)
_VERIFY = (
    *_REBUILD,
    (_FACADE, 'TypedTransportedComposition', "identity_hex",
     "6b0276c3aff48eabceaad65e3a221634e589bdea1c99a1374c6ec145bc9c9df7"),
    (_EVALUATION, 'TransportedTypedModel', "identity_hex",
     "d39039a0f75feb31078bd40b44a52002749b49498801407d4794190dffa83af0"),
)
_POINT = (
    *_GATE,
    (_EVALUATION, 'TransportedTypedModel', "mean_contrast",
     "5204f69201ed16fe59e5c83054bee2436ef882f64614fea33686102b36e83b0c"),
)
_UNCERTAINTY = (
    *_GATE,
    (_EVALUATION, 'TransportedTypedModel', "mean_contrast_uncertainty",
     "fa70738f352c8035aedfe895ef71d3490cf61dddf22c6d054c76b3ccad0e8095"),
)
_INTERVAL = (
    *_UNCERTAINTY,
    (_COMPOSITION, 'FirstOrderInterval', "wald",
     "f1260a12e35422a2f2ab1b1971d372a6104570262fad85ad09d53cdada0feee8"),
    (_SUPPORT, 'UnitPublication', "returned_interval",
     "fe98cf178fe475d9c1233bd66dd963f1c4f13a37f544c7a38314af3323525d4f"),
)
_STANDING = (
    (_FACADE, None, "typed_transport_standing",
     "7f603d840ba62fb53632f194206c3eae8eece853e921650ce99a6ac10fb248b3"),
    (_SUPPORT, None, "decide",
     "5c067c47ed7d45e882cb180164f512079cf19aa5af1924db3b6f2b8834f86336"),
)
_NODE = (
    *_STANDING,
    (_FACADE, 'TypedTransportedComposition', "claim_standing",
     "d5991f088d4f3b40a7277a3ba3202973201eff8beb79bd6a127a0beeedd41e07"),
)

# Compiler spans bind the complete entry body, including literal owner and route.
_ENTRIES = {
    (None, "fit_typed_mechanism"): (
        "58dcf7eeff565840f415c7f829e5be372d6137bf180f0c03e8635e7a34123186", _FIT, "computed",
        "The typed fit unit admits and publishes the completed fitted mechanism",
    ),
    (None, "refit_typed_mechanism_in_target"): (
        "3ed5c3a57bc89e89397b7a209b24cd44f3026d2248431647fc9a895b9507c831", _REFIT, "computed",
        "The typed target refit unit admits and publishes the completed refit on the source design",
    ),
    (None, "transport_typed_mechanisms"): (
        "46caac4a3369b4f3266109a3550580952570c3b75827cb3b4e482ca86bcafc7d", (*_GATE, *_REBUILD), "computed",
        "The composition unit publishes the rebuilt model and all accepted consistency diagnostics",
    ),
    (None, "verify_typed_transport"): (
        "6cf65703d38b53846bde0462a63839ef4582a5de75d614072738928fb1acb25f", _VERIFY, "consumer",
        "Rebuilds without live publication authority and requires the exact comparator and diagnostic identity",
    ),
    (_OWNER, "mean_contrast"): (
        "689a434f51834cb078ff9b89111cd9e400a5b7c167dded1e661429689a4d0fe0", _POINT, "computed",
        "The point unit publishes the returned contrast under its own admission",
    ),
    (_OWNER, "mean_contrast_uncertainty"): (
        "57e04e446efc3260c3ecb2b81e307092b7099917d633aed2db43cb72b64559c0", _UNCERTAINTY, "computed",
        "The parameter uncertainty unit publishes the fitted-parameter contrast uncertainty",
    ),
    (_OWNER, "interval"): (
        "da69fec62eba6dccee69fea263888b67637dd37bb62dc2681bc6625267bd9b68", _INTERVAL, "computed",
        "The interval unit publishes only the completed Wald interval under its own admission",
    ),
    (_OWNER, "claim_standing"): (
        "8c29bb19f494e6b34bc762e527b826974932e1dafba79dbf554fac9e8931f9a3", _STANDING, "consumer",
        "Reads canonical composition support on live metadata access and withholds live authority for replay",
    ),
    (_OWNER, "composition_node"): (
        "7db7de5e13e8c8e185d6fedda04037de9bfe277404627b83d5043192a88ee8ce", _NODE, "consumer",
        "Uses canonical composition claim standing while retaining the extrapolative transport premise",
    ),
}


def classify_typed_transport(root, fn, definition, body: str) -> dict | None:
    if definition.source != _FACADE or not body:
        return None
    entry = _ENTRIES.get((fn.impl_owner, fn.name))
    if entry is None:
        return None
    expected, helpers, disposition, witness = entry
    try:
        if sha256(_checked_body(definition, root).encode()).hexdigest() != expected:
            return None
        for source, owner, name, expected_helper in helpers:
            helper = _typed_item(root, source, name, owner) if owner else _free_item(root, source, name)
            if sha256(_compact(helper).encode()).hexdigest() != expected_helper:
                return None
    except (OSError, ValueError):
        return None
    return dict(source=_FACADE, disposition=disposition, witness=witness)
