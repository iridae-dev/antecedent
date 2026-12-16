"""Audit exact live policy scoring and independent archive replay."""


from _rust_digest import digest as _digest
from _rust_digest import pin
from _rust_source import lex
from rust_execution_joint_panel import _compact, _free_item, _typed_item

_SOURCE = "crates/antecedent/src/analysis/observational_policy.rs"
_MODULE = "antecedent::analysis::observational_policy::"
_POLICY = "CompiledObservationalPolicy"
_SUBSAMPLE = "CompiledPolicySubsampling"
_VALUE = "ObservationalPolicyValue"

# Archived reports recompute the same bound numerical operation but cannot
# consult current support or calibration. Subsample fits own no child result.
_SCORE = (
    (_VALUE, "score", pin("observational_policy.value.score")),
    (_POLICY, "score_retained", pin("observational_policy.policy.score_retained")),
    ("PolicyReadout", "report_calibration", pin("observational_policy.PolicyReadout.report_calibration")),
    (None, "compile_observational_policy_as", pin("observational_policy.compile_observational_policy_as")),
)
_LIVE = (
    (_VALUE, "prepare", pin("observational_policy.value.prepare")),
    (None, "compile_observational_policy", pin("observational_policy.compile_observational_policy")),
    (_POLICY, "execute", pin("observational_policy.policy.execute")),
    *_SCORE,
)
_PUBLIC_VALUE = (_VALUE, "evaluate", pin("observational_policy.value.evaluate"))
_SUBSAMPLE_SCORE = (
    (_SUBSAMPLE, "score_retained", pin("observational_policy.subsample.score_retained")),
    (_POLICY, "cross_fitted_subsampling_candidate", pin("observational_policy.policy.cross_fitted_subsampling_candidate")),
    (_POLICY, "cross_fitted_value_with_readout", pin("observational_policy.policy.cross_fitted_value_with_readout")),
    ("PolicyReadout", "interval_slot", pin("observational_policy.PolicyReadout.interval_slot")),
    (None, "compile_policy_subsampling_as", pin("observational_policy.compile_policy_subsampling_as")),
    *_SCORE,
)
_REPORT_DIGEST = (
    (None, "policy_report_fingerprint", pin("observational_policy.policy_report_fingerprint")),
)
_SUBSAMPLE_DIGEST = (
    (None, "policy_subsampling_fingerprint", pin("observational_policy.policy_subsampling_fingerprint")),
    (None, "policy_subsampling_fingerprint_parts", pin("observational_policy.policy_subsampling_fingerprint_parts")),
)
_ENTRIES = {
    (_MODULE + _VALUE, "evaluate"): (
        _PUBLIC_VALUE[-1], _LIVE, "forwarded",
        "Compiles even declaration-only policy requests and returns the single gated score",
    ),
    (_MODULE + _VALUE, "evaluate_many"): (
        pin("observational_policy.15"),
        (_PUBLIC_VALUE, *_LIVE), "forwarded",
        "Returns each member through the same gated scoring entry under the shared fit cache",
    ),
    (_MODULE + _POLICY, "export"): (
        pin("observational_policy.16"), (*_SCORE, *_REPORT_DIGEST),
        "consumer", "Verifies every report value under its bound request before writing the archive",
    ),
    (_MODULE + _SUBSAMPLE, "export"): (
        pin("observational_policy.17"),
        (*_SUBSAMPLE_SCORE, *_SUBSAMPLE_DIGEST), "consumer",
        "Replays the retained full-refit schedule privately before writing its archive",
    ),
    (None, "consume_compiled_observational_policy"): (
        pin("observational_policy.18"),
        (*_SCORE, *_REPORT_DIGEST,
         (None, "matches_policy_archive", pin("observational_policy.matches_policy_archive"))),
        "consumer", "Recompiles the archived policy and checks the complete report without live admission",
    ),
    (None, "consume_policy_subsampling"): (
        pin("observational_policy.20"),
        (*_SUBSAMPLE_SCORE, *_SUBSAMPLE_DIGEST,
         (None, "matches_subsampling_archive", pin("observational_policy.matches_subsampling_archive"))),
        "consumer", "Verifies the externally identified schedule and numerical replay before returning",
    ),
}


def _helpers_match(root, helpers):
    return all(
        _digest(_typed_item(root, _SOURCE, name, owner) if owner else _free_item(root, _SOURCE, name))
        == expected
        for owner, name, expected in helpers
    )


def classify_observational_policy(root, fn, definition, body):
    if definition.source != _SOURCE:
        return None
    entry = _ENTRIES.get((fn.impl_owner, fn.name))
    if entry is None:
        return None
    expected, helpers, disposition, witness = entry
    source = _compact(lex((root / _SOURCE).read_text(encoding="utf-8")).kept)
    if (
        _digest(body) == expected and _helpers_match(root, helpers)
        and "usecrate::analysis::program_handle::gate_program;" in source
        and 'constRELEASED_POLICY_CALIBRATIONS:[&str;2]=[LEGACY_WIRE_STATUS,"calibrated"];' in source
        and "constSUBSAMPLING_UNIT:UnitId=units_generated::DESIGN_BASED_POLICY_SUBSAMPLING;" in source
    ):
        return dict(disposition=disposition, source=_SOURCE, witness=witness)
    return None
