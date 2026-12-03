"""Verify derived reliability, composed forward source and checked-claim boundaries."""

from rust_execution_shared_publishers import (
    _FAMILY_ENTER, _FAMILY_FINISH, _digest, _entry_contents, _has_binding, _item_contents,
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
    _RELIABILITY: "b5eef7be8686a16ba82045a2473d86dab3dac03e0642ce7e231623d26824f967",
    _INVERSE: "8829b56dce8a54a9c99b228c224317459ce65f97ad818caf6d5fb1fc8439396d",
    _CLAIM: "e37cf6b9eda516726f6787494028e0cdd168b3fda442fa2294d4987dcb61075a",
    _COHORT: "9939b68a963bdf7ca41116a12a7835e06c6205ea094061a3b930835cc51748db",
    _REPAIR: "4eb6dbc2da4e7d6085d9ae68072723df84fb2a02e1b336bd8d75c96ef83a74cf",
}
_PUBLICATION = (
    (_UNIT, None, "begin_publication",
     "ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384"),
    (_UNIT, "UnitPublication", "finish",
     "3db7cc895e11e14cc75bebb51143c285d2e2b311786611a4d4cb38f8589346f8"),
)
_FAMILY_PUBLICATION = (_FAMILY_ENTER, _FAMILY_FINISH)
_ENTRIES = {
    "antecedent::analysis::decision_reliability::consume_derived_uncertainty": (
        _RELIABILITY,
        "636c0217a45aef265b275f28fa52694864f11b4abd60d9101a46f80cb37fcbe4",
        (
            (_RELIABILITY, None, "consume_decision_reliability_artifact",
             "dd5f9fa8f7cca48365d94640c2b2ec6a7d9adb754559e8d03ab5cd3a97be669a"),
            (_PROGRAMS, None, "compile_decision_reliability_derivation",
             "6d4a16ea4bab927c0fc605c9a69a6cb3bfb5879ba91a6122e658e731a360787f"),
            (_PROGRAMS, "CompiledDecisionReliabilityDerivation", "execute",
             "cc64cf8018ff35ebfa5b1d66f23d937d12b5d38ae379cc258343da8891b12046"),
            # The compiled derivation also publishes each derived component under its own unit.
            (_PROGRAMS, None, "publish_derived_components",
             "5183deebb9bef625790f77c989512e6c6474ca5afae03d069229b93d89747d27"),
            (_PROGRAMS, None, "publish_component",
             "5bb7227faef2ec11aa1970bf2ea6ac6abed8922eca1c3658ba8e05974d02045c"),
        ),
        ((_FAMILIES, 'DecisionReliabilityDerivation => PropagationChain, unit "propagation_chain.decision_reliability_derivation";'),),
        "forwarded",
        "Checks the retained draws and claim, then returns their new compiled uncertainty derivation, "
        "which publishes each derived component under its own unit",
    ),
    "antecedent::PreparedMechanismComposition::inverse_forward_source_typed": (
        _INVERSE,
        "649f6caa9e2377583629cbeb2409d6a0cf93fe86f693a5bfa76fe81e6a5092e4",
        (
            *_FAMILY_PUBLICATION,
            (_TRACE, "DeferredPublications", "capture",
             "eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951"),
            (_MECHANISM, "PreparedMechanismComposition", "export",
             "8d23d9eb04385831f569aebcd03181ddae0c294b5e2cda912aa475a804b0afdb"),
            (_MECHANISM, None, "consume_mechanism_composition_artifact",
             "15beea1b6b03ef0a54fc61f2245b9da3c1ff411a931564d9de5127ecfb749659"),
            (_FORWARD, None, "composed_forward_source_accepting",
             "ed1eb76b6b213f3fd51c5a583ff67105f3ab0b02725a62a11953620f942c3a01"),
        ),
        (),
        "computed",
        "Publishes the source after every action artifact replays and the whole source passes admission",
    ),
    "antecedent::analysis::api::compose_checked_study_claims": (
        _CLAIM,
        "64f97a8dd5ac0e1c9e1f2796259b409c18a9be45e7da6a8eb6e2789be0f0da80",
        (
            *_FAMILY_PUBLICATION,
            (_CLAIM, None, "admit_checked_claim_composition",
             "aa27af7fab867adc44dfe9b1044ca7493a54552b1eb3f7635a0e58a712957845"),
            (_CLAIM, None, "add_target_coefficients",
             "f64c264814386f6908cf37fd5780c8d550f492a6796b605dc679b106fd970035"),
            (_CLAIM, None, "finish_checked_claim",
             "893f481d1433bbabdd156479e493f4b29f4f7cfcf21e6f72ababe23f98fe117a"),
        ),
        (),
        "computed",
        "Publishes the bounded conditional synthesis after checking all parent bindings and coefficients",
    ),
    "antecedent::analysis::cohort_decision::FittedEffectModel::decision_source": (
        _COHORT,
        "1150cef576be64f8e8b2860148c068c02694cc89cb87c9d1af9b1ad931224905",
        (
            *_FAMILY_PUBLICATION,
            (_COHORT_BUILD, "CohortDecisionSource", "build",
             "a8db3c2969e1e990a343a16d963af6ea3267ad68d756cb683075d1d3d5d74f96"),
            (_COHORT_BUILD, "CohortDecisionSource", "build_within",
             "fd013fcb4aebf02ec3a76ab70b923dbaff72d09e68c3ae30eafab6a41efae7d1"),
            (_COHORT_SHIFT, None, "resolve_shift",
             "ef8c9a398e3f66bdc228192fa174b4a5895d54180f4c03dd07ffdc79c951965c"),
        ),
        (),
        "computed",
        "Publishes the weighted cohort source under the precise native or declared-shift owner",
    ),
    "antecedent::analysis::repair::repair_contract": (
        _REPAIR,
        "960ea278676b583180e18495f0020e5ab60b2a0d03d859093ac6b07cabad6ce7",
        (
            *_PUBLICATION,
            (_REPAIR_ENGINE, None, "repair",
             "65f39578cda094e6ddea8c7351e493aa7df620bd38c4012215e0df37ee6eb80e"),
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
