"""Check exact counterfactual transport's live and retained boundaries."""

from hashlib import sha256

from rust_execution_joint_panel import _compact, _free_item, _typed_item
from rust_execution_prepared_families import _checked_body

_FACADE = "crates/antecedent/src/analysis/counterfactual_transport.rs"
_TERMINAL = "crates/antecedent/src/analysis/supplied_terminal.rs"
_IDENTIFY = "crates/antecedent-identify/src/sid/counterfactual_transport.rs"
_ESTIMATE = "crates/antecedent-estimate/src/counterfactual_transport.rs"
_ARTIFACT = "crates/antecedent-io/src/counterfactual_transport_artifact.rs"
_WIRE = "crates/antecedent-io-core/src/counterfactual_transport_wire.rs"
_PREPARED = "antecedent::PreparedCounterfactualTransport"
_OBSTRUCTION = "antecedent::CounterfactualTransportObstructionReport"

_WITNESS = (
    (_IDENTIFY, 'CounterfactualTransportObstruction', "verify",
     "efdc9a00b9cf81e0f689281a9f5872c65418d9628b74d67b22841f4e41fad540"),
    (_IDENTIFY, None, "verify_counterfactual_transport_witness",
     "6bf9a18b90f9966b6badee5b112517611dbca6e2429c9913c3b8a01b4038d387"),
)
_RETAINED = (
    (_FACADE, 'PreparedCounterfactualTransport', "refresh",
     "311ced0938a2f2e80f522fef05ddcdd1f8bf373bc3ffdb0fc5721438c13acc67"),
    (_FACADE, None, "prepare_counterfactual_transport",
     "1bd177abeab02019661a9b5fe6b5ee541a5008ad1eea667d7ad452094b15e832"),
)
_LIVE = (
    (_FACADE, 'PreparedCounterfactualTransport', "evaluate_retained",
     "d8bc07423222075e209307701734e66a220ac229fd06c96e544ecb78b3b8cf23"),
    (_ESTIMATE, None, "evaluate_counterfactual_transport",
     "5a92468144d3064f991dd01a024bb5e4fdd7f996ec600aad7c24d0f15b8fd333"),
    (_TERMINAL, None, "enter_family",
     "c766e7408ec2ced830ad6b7d62bde48ccf6d804acbda1238edee6d1685bbeb84"),
    (_TERMINAL, 'FamilyPublication', "finish",
     "505d37145c827e6525bec756657e52a4de9be86816039b9912fe340a6d6acb6a"),
)
_PREPARE = (
    *_LIVE,
    (_IDENTIFY, None, "identify_counterfactual_transport",
     "967f0d96ca611916dfc59b6a82d06992e3c08e962c749e0b6a613c27ba0926bc"),
    (_FACADE, 'PreparedCounterfactualTransport', "refresh",
     "311ced0938a2f2e80f522fef05ddcdd1f8bf373bc3ffdb0fc5721438c13acc67"),
)
_REPLAY = (
    (_ARTIFACT, None, "consume_counterfactual_transport",
     "af91180347d6d95f2e5f6be10cbaba25ba9bb51dc905577acbd9bebc8cfab662"),
    (_ARTIFACT, None, "consume_counterfactual_transport_with_limits",
     "460266df69512e435220358f66624e0131c36271fac670e112e94d6cdcb00722"),
    (_ARTIFACT, None, "check_limits",
     "f39b599121977011ac57de94ffe672914589271203f0be962a71202200701050"),
    (_WIRE, 'CounterfactualTransportArtifactWire', "decode",
     "cfd107738a49c25927440d7731d1c1700d75cd3d49b3cbab356a2578a8017f3b"),
    (_WIRE, 'CounterfactualTransportArtifactWire', "validate_shape",
     "1c38ce6942e925e29e6efb9b4489d8f7e25b20b1bf60efb0f618dde21c8a5079"),
    (_WIRE, 'CounterfactualTransportArtifactWire', "check_digests",
     "7797eba7ee5d610c268d4e7b8678658c541bb17302bd816fbf876763e44595e3"),
    (_ARTIFACT, None, "consume_identified",
     "5d5589d3062dca68ffbf7a12b523ed05979b3ca3fc6456c5e955522d8507983f"),
    (_ARTIFACT, None, "consume_obstructed",
     "e7a3bbe72f0d5eec02132522c0411f31c3fd5d81171744a292e33c867f658970"),
    (_ARTIFACT, None, "first_difference",
     "f9dd181093a2cc842810f5ac3077436e9c67aa7492655c7b1596d4ef93346d6e"),
    (_ARTIFACT, None, "accept_v1_law_identities",
     "ddcee8f9b5af3d7e9ea1fb802e687c8b27411846793b9efb97cd8b06fe70e599"),
    (_ARTIFACT, None, "counterfactual_transport_result_wire",
     "a579450121dc3c217c3e85cde1dcfda9a425b04537a87cdd84d3e2831d093f01"),
    (_IDENTIFY, None, "replay_counterfactual_transport",
     "fe79f94d6803f2986e082a66504f195814fd405673b8b73fcb3b894075f5d305"),
    (_IDENTIFY, None, "verify_counterfactual_transport_witness",
     "6bf9a18b90f9966b6badee5b112517611dbca6e2429c9913c3b8a01b4038d387"),
    (_ESTIMATE, None, "evaluate_counterfactual_transport",
     "5a92468144d3064f991dd01a024bb5e4fdd7f996ec600aad7c24d0f15b8fd333"),
)

# Each compiler definition must still contain its complete reviewed body.
_ENTRIES = {
    (_OBSTRUCTION, "verify"): (
        "0296e351c7bc5bf0c80d8077620721283f6e2440d6cfc215f3e874f1354fd43e", _WITNESS, "consumer",
        "Re-verifies a retained obstruction by exact two-model witness enumeration",
    ),
    (_PREPARED, "estimate"): (
        "9a8c738ab55672d31ce1ea0774e7c66d3c13c4bd8a5cf9980d5282ce166d9e47", _RETAINED, "consumer",
        "Returns the retained bound point after caller cancellation check",
    ),
    (_PREPARED, "evaluate"): (
        "28e0f374c6a9b3e640b5afb08fb2a9e3bcd96ba70098ea145aa6eb2cda26d332", _LIVE, "computed",
        "The general finite-transport unit publishes the result of evaluating the frozen derivation",
    ),
    (_PREPARED, "refresh"): (
        "2ed1cec4f24c9c1336ffaba4ad7b1e064b4722b65c5ebe2fa9b671a96ec59e3d", _LIVE, "computed",
        "The general finite-transport unit publishes the handle only after the replacement point and state are ready",
    ),
    (None, "prepare_counterfactual_transport"): (
        "be58597ec5f5aab03b8bfe4e8a248cdf8d225e12e238cbcd8803a2b09ec1e7f8", _PREPARE, "forwarded",
        "Retains the decided derivation or verified obstruction, and routes supplied numerical evidence through gated refresh",
    ),
    (None, "consume_counterfactual_transport_artifact"): (
        "9a9cd0d419a0cf5fb2197d19d98ab66655dfdbd500f82ef141dc2a67ef38f79c", _REPLAY, "consumer",
        "Validates the artifact and expected digests, then replays the identified point or re-verifies the obstruction without live publication",
    ),
}


def classify_counterfactual_transport(root, fn, definition, body: str) -> dict | None:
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
