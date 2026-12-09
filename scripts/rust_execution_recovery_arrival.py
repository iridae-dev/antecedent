"""Verify canonical recovery forwarding and live proposal-arrival publication."""

from _rust_digest import pin
from rust_execution_shared_publishers import (
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    _digest,
    _entry_contents,
    _has_binding,
    _item_contents,
)
from rust_execution_shared_readers import _bindings

_ANALYSIS = "crates/antecedent/src/analysis/"
_RECOVERY = _ANALYSIS + "recovery_chain.rs"
_IDENTIFICATION = _ANALYSIS + "transport_identification.rs"
_KERNEL = _ANALYSIS + "kernel_programs/chain_recovery.rs"
_ARRIVAL = _ANALYSIS + "proposal_arrival.rs"
_FAMILIES = _ANALYSIS + "lowering/program_families.rs"
_UNIT = "crates/antecedent/src/support/unit.rs"
_TRACE = "crates/antecedent/src/support/trace.rs"

_BINDINGS = {
    _RECOVERY: pin("recovery_arrival.recovery"),
    _ARRIVAL: pin("recovery_arrival.arrival"),
}
_ARRIVAL_GATE = (
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    (_ARRIVAL, None, "arrival_publication",
     pin("recovery_arrival.arrival.arrival_publication")),
    (_ARRIVAL, None, "evaluate_arrival",
     pin("recovery_arrival.arrival.evaluate_arrival")),
)
_ARRIVAL_PREFIX = "antecedent::analysis::proposal_arrival::"
_RECOVERY_PREFIX = "antecedent::analysis::recovery_chain::RecoveryChain::"
_ENTRIES = {
    _RECOVERY_PREFIX + "decide": (
        _RECOVERY,
        pin("recovery_arrival.recovery#2"),
        (
            (_RECOVERY, None, "identification_refusal",
             pin("recovery_arrival.recovery.identification_refusal")),
            (_IDENTIFICATION, "CompiledTransportIdentification", "identify",
             pin("recovery_arrival.identification.CompiledTransportIdentification.identify")),
            (_IDENTIFICATION, None, "compile_transport_identification",
             pin("recovery_arrival.identification.compile_transport_identification")),
            (_IDENTIFICATION, None, "run",
             pin("recovery_arrival.identification.run")),
            (_IDENTIFICATION, None, "cell_of",
             pin("recovery_arrival.identification.cell_of")),
            (_TRACE, "DeferredPublications", "capture",
             pin("recovery_arrival.trace.DeferredPublications.capture")),
        ),
        ((_FAMILIES, "ChainRecoveryIdentification => DesignBased;"),),
        "forwarded",
        "Forwards compiled chain identification and releases its publication after witness verification",
    ),
    _RECOVERY_PREFIX + "recover_with_context": (
        _RECOVERY,
        pin("recovery_arrival.recovery#3"),
        (
            (_KERNEL, "Study", "compile_chain_observation_recovery",
             pin("recovery_arrival.kernel.Study.compile_chain_observation_recovery")),
            (_KERNEL, "CompiledChainObservationRecovery", "evaluate",
             pin("recovery_arrival.kernel.CompiledChainObservationRecovery.evaluate")),
        ),
        ((_FAMILIES, "ChainObservationRecovery => Structural;"),),
        "forwarded",
        "Returns the complete compiled recovery law alongside its bound observed law",
    ),
    _ARRIVAL_PREFIX + "execute_with_limits": (
        _ARRIVAL,
        pin("recovery_arrival.arrival#2"),
        _ARRIVAL_GATE,
        (),
        "computed",
        "Admits proposal-arrival evaluation and publishes only the completed arrived-study point",
    ),
    _ARRIVAL_PREFIX + "ArrivalArtifact::produce_with_limits": (
        _ARRIVAL,
        pin("recovery_arrival.arrival#3"),
        (*_ARRIVAL_GATE,
         (_ARRIVAL, "ArrivalArtifact", "digest",
          pin("recovery_arrival.arrival.ArrivalArtifact.digest"))),
        (),
        "computed",
        "Admits the arrived-study point and publishes only after the artifact digest is complete",
    ),
}


def classify_recovery_arrival(root, fn, definition, body):
    """Resolve only the reviewed compiler entries and their exact gate and replay boundaries."""
    entry = _ENTRIES.get(fn.audit_key)
    if not entry or not body:
        return None
    source, expected, helpers, bindings, disposition, witness = entry
    if definition.source != source:
        return None
    try:
        if _digest(_entry_contents(definition, root)) != expected:
            return None
        if _bindings((root / source).read_text(encoding="utf-8")) != _BINDINGS[source]:
            return None
        if any(_digest(_item_contents(root, file, owner, method)) != digest
               for file, owner, method, digest in helpers):
            return None
        if any(not _has_binding(root, file, binding) for file, binding in bindings):
            return None
    except (OSError, ValueError):
        return None
    return dict(disposition=disposition, source=source, witness=witness)
