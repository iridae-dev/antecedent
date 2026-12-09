"""Witnesses for direct artifact publishers and evidence-neutral replay."""

from __future__ import annotations

import re

from _rust_digest import pin, sha_hex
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
    return sha_hex(source.kept[start + 1:end])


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
    ('bayesian_posterior_row.rs', 'BayesianPosteriorRow', 'evaluate_observed'): pin("artifact_families.bayesian_posterior_row.rs.BayesianPosteriorRow.evaluate_observed"),
    ('bayesian_posterior_row.rs', 'BayesianPosteriorRow', 'evaluate_with_context'): pin("artifact_families.bayesian_posterior_row.rs.BayesianPosteriorRow.evaluate_with_context"),
    ('bayesian_posterior_row.rs', 'PreparedStudy<PosteriorRowPreparedState>', 'estimate'): pin("artifact_families.bayesian_posterior_row.rs.PreparedStudy<PosteriorRowPreparedState>.estimate"),
    ('bayesian_posterior_row.rs', 'PreparedStudy<PosteriorRowPreparedState>', 'estimate_observed'): pin("artifact_families.bayesian_posterior_row.rs.PreparedStudy<PosteriorRowPreparedState>.estimate_observed"),
    ('bayesian_posterior_row.rs', 'Study', 'prepare_posterior_row'): pin("artifact_families.bayesian_posterior_row.rs.Study.prepare_posterior_row"),
    ('categorical_posterior_candidate.rs', '', 'consume_source'): pin("artifact_families.categorical_posterior_candidate.rs.consume_source"),
    ('categorical_posterior_candidate.rs', '', 'prepare'): pin("artifact_families.categorical_posterior_candidate.rs.prepare"),
    ('categorical_posterior_candidate.rs', '', 'replay'): pin("artifact_families.categorical_posterior_candidate.rs.replay"),
    ('categorical_treatment.rs', 'CategoricalTreatment', 'evaluate_declared'): pin("artifact_families.categorical_treatment.rs.CategoricalTreatment.evaluate_declared"),
    ('categorical_treatment.rs', 'CategoricalTreatment', 'evaluate_with'): pin("artifact_families.categorical_treatment.rs.CategoricalTreatment.evaluate_with"),
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'evaluate'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.CompiledDoseGridBiasAware.evaluate"),
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'execute'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.CompiledDoseGridBiasAware.execute"),
    ('compiled_dose_grid_bias_aware.rs', 'Study', 'seal_dose_grid_bias_aware'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.Study.seal_dose_grid_bias_aware"),
    ('dose_grid_functional.rs', 'DoseGridFunctional', 'evaluate_with_context'): pin("artifact_families.dose_grid_functional.rs.DoseGridFunctional.evaluate_with_context"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_at_treatment_level'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity_at_treatment_level"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_conditional_mechanism'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity_conditional_mechanism"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_root_mechanism'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity_root_mechanism"),
    ('latent_class_effects.rs', 'LatentClassEffects', 'fit_with'): pin("artifact_families.latent_class_effects.rs.LatentClassEffects.fit_with"),
    ('nonlinear_mediation.rs', 'NonlinearMediation', 'estimate_with'): pin("artifact_families.nonlinear_mediation.rs.NonlinearMediation.estimate_with"),
    ('sequential_policy_reliability.rs', '', 'compile_sequential_policy_reliability_as'): pin("artifact_families.sequential_policy_reliability.rs.compile_sequential_policy_reliability_as"),
    ('sequential_policy_reliability.rs', '', 'consume_sequential_policy_reliability'): pin("artifact_families.sequential_policy_reliability.rs.consume_sequential_policy_reliability"),
    ('sequential_policy_reliability.rs', '', 'report_digest'): pin("artifact_families.sequential_policy_reliability.rs.report_digest"),
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'evaluate_within_program'): pin("artifact_families.sequential_policy_reliability.rs.SequentialPolicyReliabilityPlan.evaluate_within_program"),
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'export'): pin("artifact_families.sequential_policy_reliability.rs.SequentialPolicyReliabilityPlan.export"),
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'recompute'): pin("artifact_families.sequential_policy_reliability.rs.SequentialPolicyReliabilityPlan.recompute"),
    ('temporal_counterfactual.rs', 'TemporalCounterfactual', 'evaluate'): pin("artifact_families.temporal_counterfactual.rs.TemporalCounterfactual.evaluate"),
    ('vector_treatment.rs', 'VectorTreatment', 'evaluate_with'): pin("artifact_families.vector_treatment.rs.VectorTreatment.evaluate_with"),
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
