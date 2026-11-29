"""Verify canonical recovery forwarding and live proposal-arrival publication."""

from rust_execution_shared_publishers import (
    _digest, _entry_contents, _has_binding, _item_contents,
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
    _RECOVERY: "76bdba8aae4e4d5ec65dd4bbf6eeaa7d8c130de4528f406fb8bb2d0d3b94421f",
    _ARRIVAL: "1f1c972fc4b4032317099999a3c5c99a113ba521663ddb5199c3b24f8b7215ce",
}
_RECOVERY_ROUTE = "unit \"recovery.chain_observation\";"
_ARRIVAL_GATE = (
    (_UNIT, None, "begin_publication",
     "ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384"),
    (_UNIT, "UnitPublication", "finish",
     "3db7cc895e11e14cc75bebb51143c285d2e2b311786611a4d4cb38f8589346f8"),
    (_ARRIVAL, None, "arrival_publication",
     "0d83c3bc60ab6b43ee3e13d0df398d686e85a6f53735f9993b7b8b3313435a07"),
    (_ARRIVAL, None, "evaluate_arrival",
     "9d6a87ab5e2e8597164c94becbc92541eaab61886c346d04c4ccba467e986b77"),
)
_ARRIVAL_PREFIX = "antecedent::analysis::proposal_arrival::"
_RECOVERY_PREFIX = "antecedent::analysis::recovery_chain::RecoveryChain::"
_ENTRIES = {
    _RECOVERY_PREFIX + "decide": (
        _RECOVERY,
        "68d5a540101d3267b3d868cb2642800a63458de9b0693ffa8976b8d91b4ae73a",
        (
            (_RECOVERY, None, "identification_refusal",
             "565c10b4aa6c4802c9486ef78d19f50e96e22ab25be021e7831ce039e37fbf24"),
            (_IDENTIFICATION, "CompiledTransportIdentification", "identify",
             "ab262146e132fbb4c085aace8139ca803b2d907d133de78d0c9ae2265abe1e0f"),
            (_IDENTIFICATION, None, "compile_transport_identification",
             "2698c132a4e39a077a8f53531c6b1966b6e36dade1879f3f0af271d7c992bbbf"),
            (_IDENTIFICATION, None, "run",
             "3c75b4cb99ff3c7a75437f10686574c61b7a183c2678b621528286f098f77d1b"),
            (_IDENTIFICATION, None, "cell_of",
             "8b2839fd7aa4c5cec1639a6b0b32010994d99a6717e2418bdb4f31725db3c2a6"),
            (_TRACE, "DeferredPublications", "capture",
             "eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951"),
        ),
        ((_FAMILIES, "ChainRecoveryIdentification => DesignBased, " + _RECOVERY_ROUTE),),
        "forwarded",
        "Forwards compiled chain identification and releases its publication after witness verification",
    ),
    _RECOVERY_PREFIX + "recover_with_context": (
        _RECOVERY,
        "319153ea1a9082c2b94caa949f3145aef0677158fe506598128e277a385f040b",
        (
            (_KERNEL, "Study", "compile_chain_observation_recovery",
             "3558c57c60324fbe095a0de318d7a34a2f2ff37c0e47246fb7ca5424723c4baa"),
            (_KERNEL, "CompiledChainObservationRecovery", "evaluate",
             "cb1d6f8829f3d6bd09935bdd637cbc8e7dc59479853008347b710690616d17d7"),
        ),
        ((_FAMILIES, "ChainObservationRecovery => Structural, " + _RECOVERY_ROUTE),),
        "forwarded",
        "Returns the complete compiled recovery law alongside its bound observed law",
    ),
    _ARRIVAL_PREFIX + "execute_with_limits": (
        _ARRIVAL,
        "9aef1163d6fe0363838cc9b4d6d6d981285c995887168613e7efeb2fe2c94791",
        _ARRIVAL_GATE,
        (),
        "computed",
        "Admits proposal-arrival evaluation and publishes only the completed arrived-study point",
    ),
    _ARRIVAL_PREFIX + "ArrivalArtifact::produce_with_limits": (
        _ARRIVAL,
        "1446dca02ac3cf41fd2361194318b6803c83dd89e7ff633df3d37bd6d659d67d",
        (*_ARRIVAL_GATE,
         (_ARRIVAL, "ArrivalArtifact", "digest",
          "9ac5a96228cc547ee7da37b6e038a61e44e277dad025440fc3ff8f4e7a966cf0")),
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
