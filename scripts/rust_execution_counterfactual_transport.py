"""Check exact counterfactual transport's live and retained boundaries."""


from _rust_digest import digest as _digest
from _rust_digest import pin, sha_hex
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
     pin("counterfactual_transport.identify.CounterfactualTransportObstruction.verify")),
    (_IDENTIFY, None, "verify_counterfactual_transport_witness",
     pin("counterfactual_transport.identify.verify_counterfactual_transport_witness")),
)
_RETAINED = (
    (_FACADE, 'PreparedCounterfactualTransport', "refresh",
     pin("counterfactual_transport.facade.PreparedCounterfactualTransport.refresh")),
    (_FACADE, None, "prepare_counterfactual_transport",
     pin("counterfactual_transport.facade.prepare_counterfactual_transport")),
)
_LIVE = (
    (_FACADE, 'PreparedCounterfactualTransport', "evaluate_retained",
     pin("counterfactual_transport.facade.PreparedCounterfactualTransport.evaluate_retained")),
    (_ESTIMATE, None, "evaluate_counterfactual_transport",
     pin("counterfactual_transport.estimate.evaluate_counterfactual_transport")),
    (_TERMINAL, None, "enter_family",
     pin("counterfactual_transport.terminal.enter_family")),
    (_TERMINAL, 'FamilyPublication', "finish",
     pin("counterfactual_transport.terminal.FamilyPublication.finish")),
)
_PREPARE = (
    *_LIVE,
    (_IDENTIFY, None, "identify_counterfactual_transport",
     pin("counterfactual_transport.identify.identify_counterfactual_transport")),
    (_FACADE, 'PreparedCounterfactualTransport', "refresh",
     pin("counterfactual_transport.facade.PreparedCounterfactualTransport.refresh#2")),
)
_REPLAY = (
    (_ARTIFACT, None, "consume_counterfactual_transport",
     pin("counterfactual_transport.artifact.consume_counterfactual_transport")),
    (_ARTIFACT, None, "consume_counterfactual_transport_with_limits",
     pin("counterfactual_transport.artifact.consume_counterfactual_transport_with_limits")),
    (_ARTIFACT, None, "check_limits",
     pin("counterfactual_transport.artifact.check_limits")),
    (_WIRE, 'CounterfactualTransportArtifactWire', "decode",
     pin("counterfactual_transport.wire.CounterfactualTransportArtifactWire.decode")),
    (_WIRE, 'CounterfactualTransportArtifactWire', "validate_shape",
     pin("counterfactual_transport.wire.CounterfactualTransportArtifactWire.validate_shape")),
    (_WIRE, 'CounterfactualTransportArtifactWire', "check_digests",
     pin("counterfactual_transport.wire.CounterfactualTransportArtifactWire.check_digests")),
    (_ARTIFACT, None, "consume_identified",
     pin("counterfactual_transport.artifact.consume_identified")),
    (_ARTIFACT, None, "consume_obstructed",
     pin("counterfactual_transport.artifact.consume_obstructed")),
    (_ARTIFACT, None, "first_difference",
     pin("counterfactual_transport.artifact.first_difference")),
    (_ARTIFACT, None, "accept_v1_law_identities",
     pin("counterfactual_transport.artifact.accept_v1_law_identities")),
    (_ARTIFACT, None, "counterfactual_transport_result_wire",
     pin("counterfactual_transport.artifact.counterfactual_transport_result_wire")),
    (_IDENTIFY, None, "replay_counterfactual_transport",
     pin("counterfactual_transport.identify.replay_counterfactual_transport")),
    (_IDENTIFY, None, "verify_counterfactual_transport_witness",
     pin("counterfactual_transport.identify.verify_counterfactual_transport_witness#2")),
    (_ESTIMATE, None, "evaluate_counterfactual_transport",
     pin("counterfactual_transport.estimate.evaluate_counterfactual_transport#2")),
)

# Each compiler definition must still contain its complete reviewed body.
_ENTRIES = {
    (_OBSTRUCTION, "verify"): (
        pin("counterfactual_transport.25"), _WITNESS, "consumer",
        "Re-verifies a retained obstruction by exact two-model witness enumeration",
    ),
    (_PREPARED, "estimate"): (
        pin("counterfactual_transport.26"), _RETAINED, "consumer",
        "Returns the retained bound point after caller cancellation check",
    ),
    (_PREPARED, "evaluate"): (
        pin("counterfactual_transport.27"), _LIVE, "computed",
        "The general finite-transport unit publishes the result of evaluating the frozen derivation",
    ),
    (_PREPARED, "refresh"): (
        pin("counterfactual_transport.28"), _LIVE, "computed",
        "The general finite-transport unit publishes the handle only after the replacement point and state are ready",
    ),
    (None, "prepare_counterfactual_transport"): (
        pin("counterfactual_transport.29"), _PREPARE, "forwarded",
        "Retains the decided derivation or verified obstruction, and routes supplied numerical evidence through gated refresh",
    ),
    (None, "consume_counterfactual_transport_artifact"): (
        pin("counterfactual_transport.30"), _REPLAY, "consumer",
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
        if sha_hex(_checked_body(definition, root)) != expected:
            return None
        for source, owner, name, expected_helper in helpers:
            helper = _typed_item(root, source, name, owner) if owner else _free_item(root, source, name)
            if _digest(helper) != expected_helper:
                return None
    except (OSError, ValueError):
        return None
    return dict(source=_FACADE, disposition=disposition, witness=witness)
