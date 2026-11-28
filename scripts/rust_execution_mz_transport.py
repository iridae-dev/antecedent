"""Verify preparation and independent replay for multi-source limited experiments."""

from hashlib import sha256

from rust_execution_joint_panel import _compact, _free_item, _typed_item

_SOURCE = "crates/antecedent/src/analysis/mz_transport.rs"
_EXACT = "crates/antecedent-estimate/src/transport_exact.rs"
_STATS = "crates/antecedent-estimate/src/statistical_transport.rs"
_IDENTIFY = "crates/antecedent-identify/src/sid/mz_transport.rs"
_WIRE = "crates/antecedent-io/src/mz_transport_artifact.rs"
_POINT = "crates/antecedent-io-core/src/transport_point_wire.rs"

# The prepared routes stop at exact plans, after verifying the graph-bound
# derivation, the cited levels, and the supplied provider laws.
_PREPARE = (
    (_SOURCE, None, "compile", "e7a2d83d7968e972e928a10b3aa09559f63c23bb4fce2fef197eb777dc907c56"),
    (_IDENTIFY, None, "bind_mz_transport_catalog",
     "f264c3dca7dea3d991d8ccbd22f8a837806e59703d03d89331984924e5b8af64"),
    ("crates/antecedent/src/analysis/transport_common.rs", None, "compile_plans",
     "758e40229be7b4b7ed49ace6e5d2bee856a64a59c669d0e36511cf3ef0abf3bd"),
    (_EXACT, None, "prepare_exact_mz_transport",
     "d96f268a9c2859df3b8785020c6dd19ff86e0494c301880f378f706610b14cb9"),
    (_EXACT, None, "compile_exact_z_transport",
     "f078cd63f108fd5e30344635bfca980c2fb8f2ab2d4e0b850aa170f5cea807ed"),
)
_COUNTS = (
    _SOURCE, None, "require_counts",
    "31d8dfbfc8f3fd256fa16c64243bc077f774ea0cb5dacc20016411d34b1f1b18",
)
_EXACT_BUILDER = (
    _SOURCE, "StudyBuilder", "mz_transport",
    "cdc7552b23e5a8e2b87b8ae05c32b539a3980e24e19937710811793144421334",
)
# Replay independently verifies the stored derivation and law inputs, checks
# every point and contrast, and recomputes any interval from its archived seed.
# Only after that succeeds can the facade look up current interval metadata.
_REPLAY = (
    (_WIRE, "MzTransportArtifactWire", "consume_with_limits",
     "0a0f86c34b4dfd03aa587728f30727c8cd238666e3931f251bdef31f5a25882b"),
    (_WIRE, "MzTransportArtifactWire", "consume_checked",
     "7770a818f45417ef35e28f2755a5b0f8868b55bd7554a4d103a3cc06a998aa80"),
    (_WIRE, "MzTransportArtifactWire", "decode",
     "b098ccf486f22001b9d195b2bcf3eaff871f45358100053d6dfea415248c7210"),
    (_WIRE, "MzTransportArtifactWire", "validate_shape",
     "a2770ce40d61a5fbeb81b9339cf4b1cf91b25c4181e198b0ef9cd271718bb48f"),
    (_WIRE, "MzTransportArtifactWire", "check_limits",
     "58fd000c4b4e0532b2df7223ef1b51eacf919febe1202ce245ca5e9f0df74c16"),
    (_POINT, "MzTransportPointWire", "replays",
     "8e3e26efc66ddeb66e2d5e7ea154f22499c187e860cfb803a3c19339607a62e4"),
    (_EXACT, None, "evaluate_exact_mz_transport",
     "cc8ef3a85923990622ce8e9f7e1c2b5a40b9516634ad986eef242ff817f51c6f"),
    (_WIRE, None, "check_uncertainty", "53e5262489d986103246f8aca8795c0f0a7e15f7e9d40eadeaea0e9c0d031e15"),
    (_WIRE, None, "recompute_interval", "29b7e63de4d130368fdb7f5c1814acc0f9f41a988897c7af4c0113770fc55be4"),
    (_STATS, None, "mz_interval_withheld_reason",
     "e6f5a907dfc6517d0e327beaf8183d2a96067dad197364f48952efdc4151144b"),
    (_STATS, None, "mz_transport_bootstrap_interval",
     "719207403cab00a0a08adc68f4bce6b73faa09a5fb92d128afb19172e8032e8f"),
    (_SOURCE, None, "interval_calibration", "861339196b4abb29a09f2569cac4110d00f242d9fa7ff8d0fb196f8aa7735cac"),
    (_SOURCE, None, "mz_interval_basis", "90075605653b417783f231751575e2a4fd0ab97fc5034dcf08055fc4b6c6d59e"),
)
_ENTRIES = {
    ("antecedent::StudyBuilder", "mz_transport"): (
        _EXACT_BUILDER[-1], _PREPARE, "prepared",
        "Checks the functional against its graph and catalog and compiles each requested intervention",
    ),
    ("antecedent::StudyBuilder", "mz_transport_empirical"): (
        "3a4521a75430e82a469b8ba42fe5d761e7e1c19455b11790352e7b04dbdfc31c",
        (_COUNTS, _EXACT_BUILDER, *_PREPARE), "prepared",
        "Checks for counts before retaining the same exact plans for empirical providers",
    ),
    ("antecedent::PreparedMzTransport", "refresh"): (
        "54bfcabb542ef8944f01d0fbf65564b0bbf915627209ce11ac28edc51e595043",
        (_COUNTS, *_PREPARE), "prepared",
        "Recompiles replacement laws under the retained proof, catalog, and intervention requests",
    ),
    (None, "consume_mz_transport_artifact"): (
        "1854e69cd66bb85faf15004599f300a1b387c500f8268cc27c92b08f910a5a4d",
        (*_PREPARE, *_REPLAY), "consumer",
        "Independently checks the retained proof and replays every point, contrast, and stored interval",
    ),
}


def _digest(body: str) -> str:
    return sha256(_compact(body).encode()).hexdigest()


def _helpers_match(root, helpers) -> bool:
    return all(
        _digest(_typed_item(root, source, name, owner) if owner else _free_item(root, source, name))
        == expected
        for source, owner, name, expected in helpers
    )


def classify_mz_transport(root, fn, definition, body):
    if definition.source != _SOURCE:
        return None
    entry = _ENTRIES.get((fn.impl_owner, fn.name))
    if entry is None:
        return None
    expected, helpers, disposition, witness = entry
    if _digest(body) == expected and _helpers_match(root, helpers):
        return dict(disposition=disposition, source=_SOURCE, witness=witness)
    return None
