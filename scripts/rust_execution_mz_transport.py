"""Verify preparation and independent replay for multi-source limited experiments."""


from _rust_digest import digest as _digest
from _rust_digest import pin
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
    (_SOURCE, None, "compile", pin("mz_transport.source.compile")),
    (_IDENTIFY, None, "bind_mz_transport_catalog",
     pin("mz_transport.identify.bind_mz_transport_catalog")),
    ("crates/antecedent/src/analysis/transport_common.rs", None, "compile_plans",
     pin("mz_transport.transport_common.rs.compile_plans")),
    (_EXACT, None, "prepare_exact_mz_transport",
     pin("mz_transport.exact.prepare_exact_mz_transport")),
    (_EXACT, None, "compile_exact_z_transport",
     pin("mz_transport.exact.compile_exact_z_transport")),
)
_COUNTS = (
    _SOURCE, None, "require_counts",
    pin("mz_transport.source.require_counts"),
)
_EXACT_BUILDER = (
    _SOURCE, "StudyBuilder", "mz_transport",
    pin("mz_transport.source.StudyBuilder.mz_transport"),
)
# Replay independently verifies the stored derivation and law inputs, checks
# every point and contrast, and recomputes any interval from its archived seed.
# The facade never consults live standing for replay.
_REPLAY = (
    (_WIRE, "MzTransportArtifactWire", "consume_with_limits",
     pin("mz_transport.wire.MzTransportArtifactWire.consume_with_limits")),
    (_WIRE, "MzTransportArtifactWire", "consume_checked",
     pin("mz_transport.wire.MzTransportArtifactWire.consume_checked")),
    (_WIRE, "MzTransportArtifactWire", "decode",
     pin("mz_transport.wire.MzTransportArtifactWire.decode")),
    (_WIRE, "MzTransportArtifactWire", "validate_shape",
     pin("mz_transport.wire.MzTransportArtifactWire.validate_shape")),
    (_WIRE, "MzTransportArtifactWire", "check_limits",
     pin("mz_transport.wire.MzTransportArtifactWire.check_limits")),
    (_POINT, "MzTransportPointWire", "replays",
     pin("mz_transport.point.MzTransportPointWire.replays")),
    (_EXACT, None, "evaluate_exact_mz_transport",
     pin("mz_transport.exact.evaluate_exact_mz_transport")),
    (_WIRE, None, "check_uncertainty", pin("mz_transport.wire.check_uncertainty")),
    (_WIRE, None, "recompute_interval", pin("mz_transport.wire.recompute_interval")),
    (_STATS, None, "mz_interval_withheld_reason",
     pin("mz_transport.stats.mz_interval_withheld_reason")),
    (_STATS, None, "mz_transport_bootstrap_interval",
     pin("mz_transport.stats.mz_transport_bootstrap_interval")),
    (_WIRE, None, "replay_points", pin("mz_transport.wire.replay_points")),
)
_LIVE = (
    (_SOURCE, "PreparedMzTransport", "estimate_empirical", pin("mz_transport.source.PreparedMzTransport.estimate_empirical")),
    (_SOURCE, "PreparedMzTransport", "evaluate", pin("mz_transport.source.PreparedMzTransport.evaluate")),
    (_SOURCE, None, "publication_refusal", pin("mz_transport.source.publication_refusal")),
    (_STATS, None, "mz_transport_bootstrap_interval",
     pin("mz_transport.stats.mz_transport_bootstrap_interval#2")),
)
_EXPORT = (
    (_SOURCE, None, "compile", pin("mz_transport.source.compile#2")),
    (_PLAN, "ExactEvaluationPlan", "with_distinct_output_layout", pin("mz_transport.plan.ExactEvaluationPlan.with_distinct_output_layout")),
    (_PLAN, "ExactEvaluationPlan", "shares_output_layout", pin("mz_transport.plan.ExactEvaluationPlan.shares_output_layout")),
    (_WIRE, "MzTransportArtifactWire", "checked", pin("mz_transport.wire.MzTransportArtifactWire.checked")),
    (_WIRE, "MzTransportArtifactWire", "build", pin("mz_transport.wire.MzTransportArtifactWire.build")),
    *_REPLAY,
)
_ENTRIES = {
    ("antecedent::StudyBuilder", "mz_transport"): (
        _EXACT_BUILDER[-1], _PREPARE, "prepared",
        "Checks the functional against its graph and catalog and compiles each requested intervention",
    ),
    ("antecedent::StudyBuilder", "mz_transport_empirical"): (
        pin("mz_transport.29"),
        (_COUNTS, _EXACT_BUILDER, *_PREPARE), "prepared",
        "Checks for counts before retaining the same exact plans for empirical providers",
    ),
    ("antecedent::PreparedMzTransport", "refresh"): (
        pin("mz_transport.30"),
        (_COUNTS, *_PREPARE), "prepared",
        "Recompiles replacement laws under the retained proof, catalog, and intervention requests",
    ),
    (None, "consume_mz_transport_artifact"): (
        pin("mz_transport.31"),
        (*_PREPARE, *_REPLAY), "consumer",
        "Independently checks the retained proof and replays every point, contrast, and stored interval",
    ),
    ("antecedent::PreparedMzTransport", "estimate"): (
        pin("mz_transport.32"), _LIVE, "computed",
        "Exact and counted MZ estimates admit and publish distinct Rust units, with interval credit only when reported",
    ),
    ("antecedent::MzTransportResult", "export_named"): (
        pin("mz_transport.33"), _EXPORT, "consumer",
        "Checks the originating plan for every retained point and independently recomputes the sealed result",
    ),
}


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
