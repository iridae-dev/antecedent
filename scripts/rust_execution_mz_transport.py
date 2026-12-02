"""Verify preparation and independent replay for multi-source limited experiments."""

from hashlib import sha256

from rust_execution_joint_panel import _compact, _free_item, _typed_item

_SOURCE = "crates/antecedent/src/analysis/mz_transport.rs"
_EXACT = "crates/antecedent-estimate/src/transport_exact.rs"
_STATS = "crates/antecedent-estimate/src/statistical_transport.rs"
_IDENTIFY = "crates/antecedent-identify/src/sid/mz_transport.rs"
_WIRE = "crates/antecedent-io/src/mz_transport_artifact.rs"
_POINT = "crates/antecedent-io-core/src/transport_point_wire.rs"
_PLAN = "crates/antecedent-expr/src/exact_plan.rs"

# The prepared routes stop at exact plans, after verifying the graph-bound
# derivation, the cited levels, and the supplied provider laws.
_PREPARE = (
    (_SOURCE, None, "compile", "65936289cbdebf65cf09bda73e39d472832efe06397578991155f6e7de8a0835"),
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
# The facade never consults live standing for replay.
_REPLAY = (
    (_WIRE, "MzTransportArtifactWire", "consume_with_limits",
     "0a0f86c34b4dfd03aa587728f30727c8cd238666e3931f251bdef31f5a25882b"),
    (_WIRE, "MzTransportArtifactWire", "consume_checked",
     "3250eab3b216a8c2a3803dcd9d1976dd9eb854350e3599c9b043d9312d912075"),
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
    (_WIRE, None, "replay_points", "2784bb7ed19dc2d75fb5b0bf3ca1bd2a182177cdff4013683e9c44eddb724d78"),
)
_LIVE = (
    (_SOURCE, "PreparedMzTransport", "estimate_empirical", "091f234ea5717b121e8ccc25b4329120a430a8ff8006fb15b8e00924dc1262b0"),
    (_SOURCE, "PreparedMzTransport", "evaluate", "225d98e56ebc6ad98a6adea9bfe8992b4e882b2549e71e1c093f088c04727d9b"),
    (_SOURCE, None, "publication_refusal", "f705250849202d2df87d7de0778bca90caf0b3f4f086741939a4a453fecb4a7a"),
    (_STATS, None, "mz_transport_bootstrap_interval",
     "719207403cab00a0a08adc68f4bce6b73faa09a5fb92d128afb19172e8032e8f"),
)
_EXPORT = (
    (_SOURCE, None, "compile", "65936289cbdebf65cf09bda73e39d472832efe06397578991155f6e7de8a0835"),
    (_PLAN, "ExactEvaluationPlan", "with_distinct_output_layout", "c58008dcc69f9aaddd46065ec5bc7b7fe8300db383a4a4b06053e92c7b77f44d"),
    (_PLAN, "ExactEvaluationPlan", "shares_output_layout", "a8b1a8ff6a115148327c1da58abeecb75284f4dca282dc6e1d31a70e29674e17"),
    (_WIRE, "MzTransportArtifactWire", "checked", "b9817ffd1dd397921fc8946a385762e3e82f9b72d87e3d3a1dabb2d976f0bcc4"),
    (_WIRE, "MzTransportArtifactWire", "build", "75cfaa28ed2347db900ff80e0240a2dfd5969c4ea19b3c717061efcf3922b31b"),
    *_REPLAY,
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
        "6f04c73c5f9a0df37809b85c01b31d14bf12a9c72a8b0bc0c2e0324cf3e6ff7a",
        (*_PREPARE, *_REPLAY), "consumer",
        "Independently checks the retained proof and replays every point, contrast, and stored interval",
    ),
    ("antecedent::PreparedMzTransport", "estimate"): (
        "4117bb4ac48c8820894fdb4168f8cd636ada1dd69e51b33532f9fd9dc2a9fc0d", _LIVE, "computed",
        "Exact and counted MZ estimates admit and publish distinct Rust units, with interval credit only when reported",
    ),
    ("antecedent::MzTransportResult", "export_named"): (
        "3696ff92528a967d3b48795a00f723f11b11754392bcb213441843364b1c64bc", _EXPORT, "consumer",
        "Checks the originating plan for every retained point and independently recomputes the sealed result",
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
