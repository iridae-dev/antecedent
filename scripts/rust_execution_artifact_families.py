"""Witnesses for direct artifact publishers and evidence-neutral replay."""

from __future__ import annotations

from hashlib import sha256
import re

from _rust_source import lex
from detail_constants import resolve_rust
from test_evidence import rust_items


_ANALYSIS = "crates/antecedent/src/analysis/"
_POSTERIOR = "bayesian_posterior_row.rs"
_CANDIDATE = "categorical_posterior_candidate.rs"
_DOSE_BIAS = "compiled_dose_grid_bias_aware.rs"
_SEQUENTIAL = "sequential_policy_reliability.rs"
_PREPARED = "PreparedStudy<PosteriorRowPreparedState>"
_RELIABILITY = "SequentialPolicyReliabilityPlan"


def _declaration(root, source: str, owner: str, name: str) -> str:
    from rust_execution_audit import _top_level_semicolons

    masked, items = rust_items(root / (_ANALYSIS + source))
    syntax = masked.skeleton
    declarations = []
    for item in items:
        if item.kind != "fn" or item.name != name:
            continue
        if owner:
            for match in re.finditer(r"\bimpl\s+([^{}]+)\{", syntax[:item.start]):
                actual = re.sub(r"(?:\w+::)+", "", re.sub(r"\s+", "", match[1]))
                if (actual == owner
                        and _top_level_semicolons(syntax[:match.start()]) is not None
                        and _top_level_semicolons(syntax[match.end():item.start]) is not None):
                    declarations.append(masked.code[item.start:item.body[1]])
        elif _top_level_semicolons(syntax[:item.start]) is not None:
            declarations.append(masked.code[item.start:item.body[1]])
    return declarations[0] if len(declarations) == 1 else ""


def _digest(declaration: str) -> str:
    source = lex(resolve_rust(declaration))
    start = source.kept_skeleton.find("{")
    end = source.kept_skeleton.rfind("}")
    if not 0 <= start < end or source.kept_skeleton[end + 1:].strip():
        return ""
    return sha256(source.kept[start + 1:end].encode()).hexdigest()


# Exact function bodies pin operation order, owner ids, admitted output and replay checks.
_REVIEWS = {
    (_POSTERIOR, _PREPARED, "estimate"): (
        "computed", "Admits the polynomial dose posterior and credits its sealed posterior interval",
        (),
    ),
    (_POSTERIOR, _PREPARED, "estimate_observed"): (
        "forwarded", "Returns the admitted prepared posterior with attempt telemetry attached",
        ((_POSTERIOR, _PREPARED, "estimate"),),
    ),
    (_POSTERIOR, "BayesianPosteriorRow", "evaluate_with_context"): (
        "forwarded", "Prepares the dose posterior and returns its unchanged admitted estimate",
        ((_POSTERIOR, "Study", "prepare_posterior_row"), (_POSTERIOR, _PREPARED, "estimate")),
    ),
    (_POSTERIOR, "BayesianPosteriorRow", "evaluate_observed"): (
        "forwarded", "Returns the admitted posterior with attempt telemetry attached",
        (
            (_POSTERIOR, "BayesianPosteriorRow", "evaluate_with_context"),
            (_POSTERIOR, "Study", "prepare_posterior_row"),
            (_POSTERIOR, _PREPARED, "estimate"),
        ),
    ),
    (_CANDIDATE, "", "consume_source"): (
        "consumer", "Decodes the source and matches a separately retained preparation receipt",
        ((_CANDIDATE, "", "replay"), (_CANDIDATE, "", "prepare")),
    ),
    (_CANDIDATE, "", "replay"): (
        "consumer", "Checks source identity and returns only the prepared candidate",
        ((_CANDIDATE, "", "prepare"),),
    ),
    ("categorical_treatment.rs", "CategoricalTreatment", "evaluate_with"): (
        "forwarded", "Returns the admitted declared categorical fit with default row declarations",
        (("categorical_treatment.rs", "CategoricalTreatment", "evaluate_declared"),),
    ),
    ("categorical_treatment.rs", "CategoricalTreatment", "evaluate_declared"): (
        "computed", "Admits and seals the exact categorical fit with the declared row semantics", (),
    ),
    ("dose_grid_functional.rs", "DoseGridFunctional", "evaluate_with_context"): (
        "computed", "Admits the local quadratic row (under the quadratic-dose unit when it attests an exact quadratic mean) or forwards the declared bias-aware artifact",
        (
            (_DOSE_BIAS, "Study", "seal_dose_grid_bias_aware"),
            (_DOSE_BIAS, "CompiledDoseGridBiasAware", "evaluate"),
        ),
    ),
    (_DOSE_BIAS, "Study", "seal_dose_grid_bias_aware"): (
        "computed", "Publishes the exact bias-aware fit only after successful artifact sealing",
        ((_DOSE_BIAS, "CompiledDoseGridBiasAware", "evaluate"),),
    ),
    (_DOSE_BIAS, "CompiledDoseGridBiasAware", "execute"): (
        "computed", "Admits and publishes the compiled bias-aware run",
        ((_DOSE_BIAS, "CompiledDoseGridBiasAware", "evaluate"),),
    ),
    ("latent_class_effects.rs", "LatentClassEffects", "fit_with"): (
        "computed", "Admits and seals the fitted latent class effects", (),
    ),
    ("nonlinear_mediation.rs", "NonlinearMediation", "estimate_with"): (
        "computed", "Admits and seals the nonlinear mediation fit", (),
    ),
    ("temporal_counterfactual.rs", "TemporalCounterfactual", "evaluate"): (
        "computed", "Admits and seals the fixed-population two-world temporal counterfactual", (),
    ),
    ("vector_treatment.rs", "VectorTreatment", "evaluate_with"): (
        "computed", "Admits and seals the joint treatment vector fit", (),
    ),
    (_SEQUENTIAL, _RELIABILITY, "export"): (
        "consumer", "Checks program identity and rescored draws and report before encoding",
        (
            (_SEQUENTIAL, _RELIABILITY, "recompute"),
            (_SEQUENTIAL, _RELIABILITY, "evaluate_within_program"),
            (_SEQUENTIAL, "", "report_digest"),
        ),
    ),
    (_SEQUENTIAL, "", "consume_sequential_policy_reliability"): (
        "consumer", "Rebuilds the exact program and checks rescored draw and report identities",
        (
            (_SEQUENTIAL, "", "compile_sequential_policy_reliability_as"),
            (_SEQUENTIAL, _RELIABILITY, "recompute"),
            (_SEQUENTIAL, _RELIABILITY, "evaluate_within_program"),
            (_SEQUENTIAL, "", "report_digest"),
        ),
    ),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity'): (
        "computed", 'Admits and evaluates shared outcome-kernel contamination on the checked exact-law transport', (),
    ),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_at_treatment_level'): (
        "computed", 'Admits and evaluates contamination of the selected treatment arm, holding the other fixed', (),
    ),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_root_mechanism'): (
        "computed", 'Admits and evaluates one isolated root mechanism with the outcome kernel held fixed', (),
    ),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_conditional_mechanism'): (
        "computed", 'Admits and evaluates the selected conditional parent mechanism by parent stratum', (),
    ),
}

_BODIES = {
    ('bayesian_posterior_row.rs', 'BayesianPosteriorRow', 'evaluate_observed'): "d19470aa0d443daa25e65ec93b1bf7fe2909ca8e80bdde159e1c9078ab7c4365",
    ('bayesian_posterior_row.rs', 'BayesianPosteriorRow', 'evaluate_with_context'): "6b645482090d6a52e154a93ca51b6476b3f0670d2bcd448c6a55a14559dfae9e",
    ('bayesian_posterior_row.rs', 'PreparedStudy<PosteriorRowPreparedState>', 'estimate'): "ce8313e752e258144d580f15fa09876f555169449555db6a16f756d16694f695",
    ('bayesian_posterior_row.rs', 'PreparedStudy<PosteriorRowPreparedState>', 'estimate_observed'): "8b84acbe3a1ea96e55bd22a44192886d8aec354226e4781286530af691383475",
    ('bayesian_posterior_row.rs', 'Study', 'prepare_posterior_row'): "de100d0d32c1d63b7eaf644c9c5e082e8442cdf0e0731d704592133fa6c8c8c4",
    ('categorical_posterior_candidate.rs', '', 'consume_source'): "5d97252e13a6eb42e3b040f5d4a87eb52786402ac39081b8f58779ed30726efc",
    ('categorical_posterior_candidate.rs', '', 'prepare'): "b0335928cb808dfbdcb8a66add6cc99815e7b406e5f3b744d68a2941b4436a3a",
    ('categorical_posterior_candidate.rs', '', 'replay'): "d2cebee5e52f336a471f36aa95d051f5a0a6ec0efb214457466b9256ae7a3b9e",
    ('categorical_treatment.rs', 'CategoricalTreatment', 'evaluate_declared'): "1c3c528f330cefd2b0e3bd2a2985dc4fbc8d8aa425ca194d16c0c0a952fb7984",
    ('categorical_treatment.rs', 'CategoricalTreatment', 'evaluate_with'): "b9dfa3d98e8a391260a3f2ee418d8ab18d75a6adc6931ae7fcf7ee2c2db66161",
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'evaluate'): "58946b577b2beb6e74c1b716782c32af3cbdb5d37a4ad2c91a4f978cdb128c41",
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'execute'): "475df70094a85c6c36299fd74f7f70a09c19d396381200356160124dba6ae86f",
    ('compiled_dose_grid_bias_aware.rs', 'Study', 'seal_dose_grid_bias_aware'): "e48274abb5b8851c28e698dad9a82170fa8ad5e33bb9d97a86e2ca6bde45ae17",
    ('dose_grid_functional.rs', 'DoseGridFunctional', 'evaluate_with_context'): "a694f0be4390240d1e5a693202a259cd84ffb735aec0aca2ac1878d82e8a9894",
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity'): "3201f797ca5999c467f78d9410cf6fab0b4b1549dd8bb77c620e93478141e6e6",
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_at_treatment_level'): "ae86c3f47e44deba43bd0fd4f60d1149c9839be846c95641301b658dd3927a32",
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_conditional_mechanism'): "0040897cca86db375fce9f48eeb97796af87084e985a685f4341c7eba56cd2a9",
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_root_mechanism'): "41773b670c601af5c758ca0673c956d9eff0180b3f20526fcf52f61b77576b5a",
    ('latent_class_effects.rs', 'LatentClassEffects', 'fit_with'): "6751b986301440badbd0d146f65aa6b766c3d66e8edbd9c61700dc4842b1293d",
    ('nonlinear_mediation.rs', 'NonlinearMediation', 'estimate_with'): "59cfd622943d62e3b7b487545424c5b27e44c4835bf06e5d7cb92449f19f4f42",
    ('sequential_policy_reliability.rs', '', 'compile_sequential_policy_reliability_as'): "fd232eaa8985d4b5478befc920dcef4f4ef96d680517d808cc0360d4cc795424",
    ('sequential_policy_reliability.rs', '', 'consume_sequential_policy_reliability'): "cf8a5689137ba0656a1ca4db51b4df22fed1b0884fbc7dfd7ef2f9d63f64c898",
    ('sequential_policy_reliability.rs', '', 'report_digest'): "b1c6d30bfcad5747b09ffe64d77fac93cd0c64a221db727e253187448e4edcde",
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'evaluate_within_program'): "50e3aeba9e7c7eb0735ff15cdd99b085dfbd4cf829e3b1da7d515c25f2f13b2f",
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'export'): "a8c3ae51a49f965520aff501af5dc96c0ffb6a2c5ac52af9677e4237b7a7ba6f",
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'recompute'): "085fe7c9725401d5d79f32b13aad836100ebd01852782f05bd453380b1b28114",
    ('temporal_counterfactual.rs', 'TemporalCounterfactual', 'evaluate'): "4269b85fa13d7043ad4aaa22bb653c59514e83e78afff4ae5146ad080efa9beb",
    ('vector_treatment.rs', 'VectorTreatment', 'evaluate_with'): "786ef134af328e7d1de7380b18ecd88485983959057df1421bae59660015eb54",
}


def classify_artifact_family(root, fn, definition, body: str) -> dict | None:
    source = definition.source
    if not body or not source.startswith(_ANALYSIS):
        return None
    owner = re.sub(r"(?:\w+::)+", "", fn.impl_owner or "")
    key = (source.removeprefix(_ANALYSIS), owner, fn.name)
    if key not in _REVIEWS:
        return None
    disposition, witness, helpers = _REVIEWS[key]
    try:
        if _digest(definition.text(root)) != _BODIES[key] or any(
            _digest(_declaration(root, *helper)) != _BODIES[helper] for helper in helpers
        ):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=source, disposition=disposition, witness=witness)
