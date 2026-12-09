"""Check live trial-refinement publication and independent bounded replay."""

import re

from _rust_digest import digest as _digest
from _rust_digest import pin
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
     pin("discovered_trial.source.trial_compatibility_proof")),
    (_SOURCE, None, "has_directed_path",
     pin("discovered_trial.source.has_directed_path")),
    (_SOURCE, None, "trial_identity",
     pin("discovered_trial.source.trial_identity")),
    (_SOURCE, "TrialCompatibilityProof", "identity",
     pin("discovered_trial.source.TrialCompatibilityProof.identity")),
    (_FISHER, None, "fisher_exact",
     pin("discovered_trial.fisher.fisher_exact")),
)
_LIVE = (
    (_SOURCE, None, "trial_publication_refusal",
     pin("discovered_trial.source.trial_publication_refusal")),
    (_ESTIMATE, None, "discovered_transport_io_failure",
     pin("discovered_trial.estimate.discovered_transport_io_failure")),
)
_COMPUTE = (
    (_ESTIMATE, None, "estimate_selected_discovered_transport",
     pin("discovered_trial.estimate.estimate_selected_discovered_transport")),
)
_ESTIMATE_REPLAY = (
    (_SOURCE, "TrialCompatibilityProof", "validate_replay_budget",
     pin("discovered_trial.source.TrialCompatibilityProof.validate_replay_budget")),
    (_SOURCE, "TrialCompatibilityProof", "validate",
     pin("discovered_trial.source.TrialCompatibilityProof.validate")),
    (_SOURCE, "TrialCompatibilityProof", "validate_with_empty",
     pin("discovered_trial.source.TrialCompatibilityProof.validate_with_empty")),
    (_SOURCE, "TrialCompatibilityProof", "replay_original_report_identity",
     pin("discovered_trial.source.TrialCompatibilityProof.replay_original_report_identity")),
    (_VERIFY, None, "verify_trial_member_estimate",
     pin("discovered_trial.verify.verify_trial_member_estimate")),
    (_VERIFY, None, "verify_estimate_with_member_count",
     pin("discovered_trial.verify.verify_estimate_with_member_count")),
    *_TRIAL,
)
# Confidence-set replay uses the same calculation without the publication
# gate. That keeps the padded logical fallback and archived intervals neutral.
_SET = (
    (_SOURCE, None, "evaluate_trial_confidence_set",
     pin("discovered_trial.source.evaluate_trial_confidence_set")),
    (_SOURCE, None, "confidence_set_input_identity",
     pin("discovered_trial.source.confidence_set_input_identity")),
    (_SOURCE, None, "scientific_nonidentification",
     pin("discovered_trial.source.scientific_nonidentification")),
    *_COMPUTE,
    *_ESTIMATE_REPLAY,
)
_ESTIMATE_WITHIN = (
    _SOURCE, None, "verify_trial_compatible_transport_estimate_within",
    pin("discovered_trial.source.verify_trial_compatible_transport_estimate_within"),
)
_SET_WITHIN = (
    _SOURCE, None, "verify_trial_compatible_transport_confidence_set_against_within",
    pin("discovered_trial.source.verify_trial_compatible_transport_confidence_set_against_within"),
)
_SET_REPLAY = (
    (_SOURCE, "TrialCompatibleTransportConfidenceSet", "export_within",
     pin("discovered_trial.source.TrialCompatibleTransportConfidenceSet.export_within")),
    _ESTIMATE_WITHIN,
    *_SET,
)
_ENTRIES = {
    "estimate_trial_compatible_discovered_transport": (
        pin("discovered_trial.21"),
        (*_TRIAL, *_COMPUTE, *_LIVE), "computed",
        "Admits the refined trial estimate and reports an interval only when its answer includes it",
    ),
    "estimate_trial_compatible_transport_confidence_set": (
        pin("discovered_trial.22"),
        (*_SET, *_LIVE), "computed",
        "Admits this exact confidence set and reports a sampling interval only on the identified branch",
    ),
    "verify_trial_compatible_transport_estimate": (
        pin("discovered_trial.23"),
        (_ESTIMATE_WITHIN, *_ESTIMATE_REPLAY), "consumer",
        "Uses the default artifact budget for independent trial and retained-member replay",
    ),
    _ESTIMATE_WITHIN[2]: (
        _ESTIMATE_WITHIN[-1], _ESTIMATE_REPLAY, "consumer",
        "Checks the byte and replay budgets and verifies the original trial and every retained member",
    ),
    "verify_trial_compatible_transport_confidence_set_against": (
        pin("discovered_trial.24"),
        (_SET_WITHIN, *_SET_REPLAY), "consumer",
        "Uses the default artifact budget for neutral confidence-set replay against supplied inputs",
    ),
    _SET_WITHIN[2]: (
        _SET_WITHIN[-1], _SET_REPLAY, "consumer",
        "Rechecks the supplied inputs, retained trial evidence and full neutral confidence-set computation",
    ),
}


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
