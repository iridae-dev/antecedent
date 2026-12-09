"""Verify derived reliability, composed forward source and checked-claim boundaries."""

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
_RELIABILITY = _ANALYSIS + "decision_reliability.rs"
_PROGRAMS = _ANALYSIS + "decision_reliability_programs.rs"
_FAMILIES = _ANALYSIS + "lowering/program_families.rs"
_INVERSE = _ANALYSIS + "inverse_sources.rs"
_MECHANISM = _ANALYSIS + "mechanism_composition.rs"
_FORWARD = "crates/antecedent-design/src/inverse_forward_source.rs"
_CLAIM = _ANALYSIS + "checked_claim_composition.rs"
_COHORT = _ANALYSIS + "cohort_decision.rs"
_COHORT_BUILD = "crates/antecedent-io-core/src/cohort_decision.rs"
_COHORT_SHIFT = "crates/antecedent-io-core/src/cohort_decision/prediction.rs"
_REPAIR = _ANALYSIS + "repair.rs"
_REPAIR_ENGINE = "crates/antecedent-design/src/repair.rs"
_UNIT = "crates/antecedent/src/support/unit.rs"
_TRACE = "crates/antecedent/src/support/trace.rs"

_BINDINGS = {
    _RELIABILITY: pin("claim_products.reliability"),
    _INVERSE: pin("claim_products.inverse"),
    _CLAIM: pin("claim_products.claim"),
    _COHORT: pin("claim_products.cohort"),
    _REPAIR: pin("claim_products.repair"),
}
_PUBLICATION = (
    (_UNIT, None, "begin_publication",
     pin("claim_products.unit.begin_publication")),
    (_UNIT, "UnitPublication", "finish",
     pin("claim_products.unit.UnitPublication.finish")),
)
_FAMILY_PUBLICATION = (_FAMILY_ENTER, _FAMILY_FINISH)
_ENTRIES = {
    "antecedent::analysis::decision_reliability::consume_derived_uncertainty": (
        _RELIABILITY,
        pin("claim_products.reliability#2"),
        (
            (_RELIABILITY, None, "consume_decision_reliability_artifact",
             pin("claim_products.reliability.consume_decision_reliability_artifact")),
            (_PROGRAMS, None, "compile_decision_reliability_derivation",
             pin("claim_products.programs.compile_decision_reliability_derivation")),
            (_PROGRAMS, "CompiledDecisionReliabilityDerivation", "execute",
             pin("claim_products.programs.CompiledDecisionReliabilityDerivation.execute")),
            # The compiled derivation also publishes each derived component under its own unit.
            (_PROGRAMS, None, "publish_derived_components",
             pin("claim_products.programs.publish_derived_components")),
            (_PROGRAMS, None, "publish_component",
             pin("claim_products.programs.publish_component")),
        ),
        ((_FAMILIES, 'DecisionReliabilityDerivation => PropagationChain;'),),
        "forwarded",
        "Checks the retained draws and claim, then returns their new compiled uncertainty derivation, "
        "which publishes each derived component under its own unit",
    ),
    "antecedent::PreparedMechanismComposition::inverse_forward_source_typed": (
        _INVERSE,
        pin("claim_products.inverse#2"),
        (
            *_FAMILY_PUBLICATION,
            (_TRACE, "DeferredPublications", "capture",
             pin("claim_products.trace.DeferredPublications.capture")),
            (_MECHANISM, "PreparedMechanismComposition", "export",
             pin("claim_products.mechanism.PreparedMechanismComposition.export")),
            (_MECHANISM, None, "consume_mechanism_composition_artifact",
             pin("claim_products.mechanism.consume_mechanism_composition_artifact")),
            (_FORWARD, None, "composed_forward_source_accepting",
             pin("claim_products.forward.composed_forward_source_accepting")),
        ),
        (),
        "computed",
        "Publishes the source after every action artifact replays and the whole source passes admission",
    ),
    "antecedent::analysis::api::compose_checked_study_claims": (
        _CLAIM,
        pin("claim_products.claim#2"),
        (
            *_FAMILY_PUBLICATION,
            (_CLAIM, None, "admit_checked_claim_composition",
             pin("claim_products.claim.admit_checked_claim_composition")),
            (_CLAIM, None, "add_target_coefficients",
             pin("claim_products.claim.add_target_coefficients")),
            (_CLAIM, None, "finish_checked_claim",
             pin("claim_products.claim.finish_checked_claim")),
        ),
        (),
        "computed",
        "Publishes the bounded conditional synthesis after checking all parent bindings and coefficients",
    ),
    "antecedent::analysis::cohort_decision::FittedEffectModel::decision_source": (
        _COHORT,
        pin("claim_products.cohort#2"),
        (
            *_FAMILY_PUBLICATION,
            (_COHORT_BUILD, "CohortDecisionSource", "build",
             pin("claim_products.cohort_build.CohortDecisionSource.build")),
            (_COHORT_BUILD, "CohortDecisionSource", "build_within",
             pin("claim_products.cohort_build.CohortDecisionSource.build_within")),
            (_COHORT_SHIFT, None, "resolve_shift",
             pin("claim_products.cohort_shift.resolve_shift")),
        ),
        (),
        "computed",
        "Publishes the weighted cohort source under the precise native or declared-shift owner",
    ),
    "antecedent::analysis::repair::repair_contract": (
        _REPAIR,
        pin("claim_products.repair#2"),
        (
            *_PUBLICATION,
            (_REPAIR_ENGINE, None, "repair",
             pin("claim_products.repair_engine.repair")),
        ),
        (),
        "computed",
        "Publishes bounded subset ranking conditional on the caller-supplied family checker",
    ),
}


def classify_claim_products(root, fn, definition, body):
    """Recognize compiler-resolved entries and their reviewed publication dependencies."""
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
