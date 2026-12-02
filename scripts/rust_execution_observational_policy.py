"""Audit exact live policy scoring and independent archive replay."""

from hashlib import sha256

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
    (_VALUE, "score", "42c474577b725be0162d25fff2550be4af31985baaaea971b3cfe06eac5f2a8a"),
    (_POLICY, "score_retained", "984d7ad96ca6754fda0c861852675ae6ad2bc909596c430ad5a67fbc66c0d542"),
    ("PolicyReadout", "report_calibration", "ea6caf4b2551d461480aeceb641136f6d3b9c75cdbf2c786a3f754b12eef3b69"),
    (None, "compile_observational_policy_as", "1ca115932a66cf564f5efb117fb4d22ea99278a47dd1c9b34e428365864e3af8"),
)
_LIVE = (
    (_POLICY, "execute", "4f5f5aef1e4fa7cb04a517b5e9b65afb46a3a1cc847f0b656a280bf089f4299e"),
    *_SCORE,
)
_PUBLIC_VALUE = (_VALUE, "evaluate", "14ea8d88b3194e5ff3349062e8acab67962df407e51f78c8f9b0a91cfe68b31d")
_SUBSAMPLE_SCORE = (
    (_SUBSAMPLE, "score_retained", "91443ddbcb629302af42d2125c70a500663a482ae5f8c41be55672b409ac09aa"),
    (_POLICY, "cross_fitted_subsampling_candidate", "8eabadba4a9282d7b919ff0c9bd4c8ab89d93b21610974d29cd6a6822d0afa81"),
    (_POLICY, "cross_fitted_value_with_readout", "7db6bb674a59b23acf0936b4c6f9cfdcdb7893468a6f9056e45fb8a9ca826b68"),
    ("PolicyReadout", "interval_slot", "e8f7b399b41be569c4e24150654eae4bfe44f7ab7853e4580f2dcdcf33821e4e"),
    (None, "compile_policy_subsampling_as", "fd6124378597c506cf5a82d2e7a265e3eeda2bf9b5c52d8714e91dc0b2ac1d4a"),
    *_SCORE,
)
_REPORT_DIGEST = (
    (None, "policy_report_fingerprint", "53c0470e6fcb8ec39ecd5bc40d5694e02969cd6ed6156539151ec474bdbfce3a"),
)
_SUBSAMPLE_DIGEST = (
    (None, "policy_subsampling_fingerprint", "8b9d7de378c34b648f26c9c81599e410607f5d3de36a3b13d68d2c08388ce81d"),
    (None, "policy_subsampling_fingerprint_parts", "55ff23887ef2537a893687cdf434107b025c89e7a12046a3c79a06eabf958847"),
)
_ENTRIES = {
    (_MODULE + _VALUE, "evaluate"): (
        _PUBLIC_VALUE[-1], _LIVE, "forwarded",
        "Compiles even declaration-only policy requests and returns the single gated score",
    ),
    (_MODULE + _VALUE, "evaluate_many"): (
        "f3a86f4371bc63bbeca07916eb84aa41243d3aefbf891a965a9f668d44046d74",
        (_PUBLIC_VALUE, *_LIVE), "forwarded",
        "Returns each member through the same gated scoring entry under the shared fit cache",
    ),
    (_MODULE + _POLICY, "export"): (
        "79ea13dfa6a7b1eda032f468b4819ab28c2199d79dfd8a8a2c18f70a02aac2dd", (*_SCORE, *_REPORT_DIGEST),
        "consumer", "Verifies every report value under its bound request before writing the archive",
    ),
    (_MODULE + _SUBSAMPLE, "export"): (
        "ade8c21d23a6da08aa13ae0d82188ce11f7426e1e9df2fb087babb2bd9f0b539",
        (*_SUBSAMPLE_SCORE, *_SUBSAMPLE_DIGEST), "consumer",
        "Replays the retained full-refit schedule privately before writing its archive",
    ),
    (None, "consume_compiled_observational_policy"): (
        "02a50bdb0e81024eda7743320692276c83cb425e37037e270ad302bfd77eacdd",
        (*_SCORE, *_REPORT_DIGEST,
         (None, "matches_policy_archive", "56b0add470cddddf5d36c8494362864669be7ffb85e91c9c16ad9d70c1ab9b88")),
        "consumer", "Recompiles the archived policy and checks the complete report without live admission",
    ),
    (None, "consume_policy_subsampling"): (
        "d08f589723b9ce6764fd558a6cfd0ea1b15863577b4c2f90fcc771de44ef1560",
        (*_SUBSAMPLE_SCORE, *_SUBSAMPLE_DIGEST,
         (None, "matches_subsampling_archive", "54d2bb6b4ab087338b8e89e8153c4cc1933a299b82148d7d087bcc79434aeb56")),
        "consumer", "Verifies the externally identified schedule and numerical replay before returning",
    ),
}


def _digest(body):
    return sha256(_compact(body).encode()).hexdigest()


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
        and "constSUBSAMPLING_UNIT:UnitId=units_generated::ESTIMATE_OBSERVATIONAL_POLICY_VALUE_SUBSAMPLING;" in source
    ):
        return dict(disposition=disposition, source=_SOURCE, witness=witness)
    return None
