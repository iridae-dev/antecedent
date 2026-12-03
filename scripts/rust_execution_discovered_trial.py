"""Check live trial-refinement publication and independent bounded replay."""

from hashlib import sha256
import re

from _rust_source import lex
from rust_execution_joint_panel import _compact, _free_item, _typed_item

_SOURCE = "crates/antecedent/src/analysis/discovered_transport_trial.rs"
_ESTIMATE = "crates/antecedent/src/analysis/discovered_transport_estimate.rs"
_VERIFY = "crates/antecedent/src/analysis/discovered_transport_estimate/verify.rs"
_FISHER = "crates/antecedent/src/analysis/discovered_transport_trial/fisher.rs"
_UNITS = {
    "TRIAL_ESTIMATE_UNIT": "design_based.discovered_trial_compatible_estimate",
    "TRIAL_CONFIDENCE_SET_UNIT": "design_based.discovered_trial_confidence_set",
}

# Pin the actual protocol between declared trial rows, exact test and retained
# members. A live result must carry the same refinement that replay can verify.
_TRIAL = (
    (_SOURCE, None, "trial_compatibility_proof",
     "992c60a5983a23d4710b2471162b99aef1e6a456c0f61ca034a4137dee85768e"),
    (_SOURCE, None, "has_directed_path",
     "37344c4a61c93a4ae13a9525d977b2a23a614068a4cd7285c16709d847208c88"),
    (_SOURCE, None, "trial_identity",
     "7fe1c800ca477ad95a916b92bf9bc7c15bb15b2811b12864984b2d278fd3fb81"),
    (_SOURCE, "TrialCompatibilityProof", "identity",
     "d148ed9f80bb6ebc804dd1b68ce1d63706058bbaa306adbb10427a11f8478537"),
    (_FISHER, None, "fisher_exact",
     "968194f792fcdfba9a36877cb28145c57adc110f2fd8da88692cdff483384e32"),
)
_LIVE = (
    (_SOURCE, None, "trial_publication_refusal",
     "517817d0fe6f7f3aa5b8f394ada0481973e73cefb18eafd4468367149f92fc13"),
    (_ESTIMATE, None, "discovered_transport_io_failure",
     "d987ecff0bb6b4ad5aedc1f25a9652e5a3a28daa0228c9f12a5fdcadcf834401"),
)
_COMPUTE = (
    (_ESTIMATE, None, "estimate_selected_discovered_transport",
     "48526d593c52b3657831fcd33c0baf5dd8cd8f68995110db2bc502f42835aa8d"),
)
_ESTIMATE_REPLAY = (
    (_SOURCE, "TrialCompatibilityProof", "validate_replay_budget",
     "f6aab4c50d6a67941ff9618e1906178736be0d62d8e82359ba5ec797f11b0b93"),
    (_SOURCE, "TrialCompatibilityProof", "validate",
     "2e834bfc6d2dbbef4cbb9160e2fe75cf597bc4a48a16fb9f9d26967f4af68728"),
    (_SOURCE, "TrialCompatibilityProof", "validate_with_empty",
     "6490526f68b4e1dbe326f49f4a0dbd5a30cfdbe3517e55aa70d710121c787384"),
    (_SOURCE, "TrialCompatibilityProof", "replay_original_report_identity",
     "0432f8b3e1a69c824c90a00ae425be74580de7e88a97602979770f3980dd16fc"),
    (_VERIFY, None, "verify_trial_member_estimate",
     "76ee08d536452be70ffdb1fa19a62c39ed8d7e5c22df6f142c7a9a7fad242bac"),
    (_VERIFY, None, "verify_estimate_with_member_count",
     "6f033b39f440359f743da6698d7168e56193eb7c6b7c8f2349f1c3da2abcd523"),
    *_TRIAL,
)
# Confidence-set replay uses the same calculation without the publication
# gate. That keeps the padded logical fallback and archived intervals neutral.
_SET = (
    (_SOURCE, None, "evaluate_trial_confidence_set",
     "2d7190e370045eaccb08c3394ac660c9bc36f60c07053247f80cc2ae9ef18316"),
    (_SOURCE, None, "confidence_set_input_identity",
     "598252503ed4ebbe4a730909b01712ffa0154004e3a04d9f69fa617cef20bd28"),
    (_SOURCE, None, "scientific_nonidentification",
     "a1a2394d25c10dbc58038fa79a41e520f18dce5ff260ce1e89749f41a5e5e9d7"),
    *_COMPUTE,
    *_ESTIMATE_REPLAY,
)
_ESTIMATE_WITHIN = (
    _SOURCE, None, "verify_trial_compatible_transport_estimate_within",
    "3dd8f92d789073bebb5ee99021306ce9873289de5b04c16b8939cb5287f204f2",
)
_SET_WITHIN = (
    _SOURCE, None, "verify_trial_compatible_transport_confidence_set_against_within",
    "2026c9a47150ccf6053c9ff76b3fe1b6ec5d0672a33aba49519144afbe20fd82",
)
_SET_REPLAY = (
    (_SOURCE, "TrialCompatibleTransportConfidenceSet", "export_within",
     "471069a0478e21a0bb7e684fe4a84cad9650355733757bfd5948b87cf712df07"),
    _ESTIMATE_WITHIN,
    *_SET,
)
_ENTRIES = {
    "estimate_trial_compatible_discovered_transport": (
        "880679db053d59aaffd9a1d33e59f12aac12db7382bf598c45d64d8c257bb9c2",
        (*_TRIAL, *_COMPUTE, *_LIVE), "computed",
        "Admits the refined trial estimate and reports an interval only when its answer includes it",
    ),
    "estimate_trial_compatible_transport_confidence_set": (
        "e410fa05423873a0c34e141607abc83257568a5f6903dd212529cdcb4294ff69",
        (*_SET, *_LIVE), "computed",
        "Admits this exact confidence set and reports a sampling interval only on the identified branch",
    ),
    "verify_trial_compatible_transport_estimate": (
        "692cd1a00138413c001d63a294a60e7275db933393ddfde13b40bd89b12994b8",
        (_ESTIMATE_WITHIN, *_ESTIMATE_REPLAY), "consumer",
        "Uses the default artifact budget for independent trial and retained-member replay",
    ),
    _ESTIMATE_WITHIN[2]: (
        _ESTIMATE_WITHIN[-1], _ESTIMATE_REPLAY, "consumer",
        "Checks the byte and replay budgets and verifies the original trial and every retained member",
    ),
    "verify_trial_compatible_transport_confidence_set_against": (
        "e8abd99e62f3ea4b697dcfbdaba1edea47425589e74514130029f6b8027df9f2",
        (_SET_WITHIN, *_SET_REPLAY), "consumer",
        "Uses the default artifact budget for neutral confidence-set replay against supplied inputs",
    ),
    _SET_WITHIN[2]: (
        _SET_WITHIN[-1], _SET_REPLAY, "consumer",
        "Rechecks the supplied inputs, retained trial evidence and full neutral confidence-set computation",
    ),
}


def _digest(body):
    return sha256(_compact(body).encode()).hexdigest()


def _helpers_match(root, helpers):
    return all(
        _digest(_typed_item(root, source, name, owner) if owner else _free_item(root, source, name))
        == expected
        for source, owner, name, expected in helpers
    )


def _live_units_match(root):
    text = lex((root / _SOURCE).read_text(encoding="utf-8")).kept
    units = dict(re.findall(
        r'^const\s+(\w+):\s*UnitId\s*=\s*UnitId::new\("([^"\n]+)"\);', text, re.M
    ))
    compact = _compact(text)
    return units == _UNITS and all(binding in compact for binding in (
        "usecrate::analysis::supplied_terminal::{enter_family,rendered_question};",
        "usecrate::planner::lowered::ProgramCell;",
        "usecrate::support::unit::UnitId;",
    ))


def classify_discovered_trial(root, fn, definition, body):
    """Verify the exact live receipt or bounded consumer without transferring either role."""
    if definition.source != _SOURCE or fn.impl_owner is not None:
        return None
    entry = _ENTRIES.get(fn.name)
    if entry is None:
        return None
    expected, helpers, disposition, witness = entry
    if (_digest(body) == expected and _helpers_match(root, helpers)
            and (disposition != "computed" or _live_units_match(root))):
        return dict(disposition=disposition, source=_SOURCE, witness=witness)
    return None
