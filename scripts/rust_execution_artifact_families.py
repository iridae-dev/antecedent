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


# Both entry points of each supplied calculation reach the same private runner.
# A retained run also relies on the constructor choosing the right program cell.
_RETAINED = (
    ("supplied_terminal.rs", "PreparedFamily", "new"),
    ("supplied_terminal.rs", "PreparedFamily", "enter"),
)
_GRID = "dose_grid_functional.rs"
_BIAS_PROGRAM = "CompiledDoseGridBiasAware"
_GRID_RUN = (
    (_GRID, "DoseGridFunctional", "run_grid"),
    (_GRID, "", "grid_cell"),
    (_GRID, "", "evaluate_question"),
)
_BIAS_SEAL = (
    (_DOSE_BIAS, _BIAS_PROGRAM, "from_wire"),
    (_DOSE_BIAS, "", "bound_request"),
    (_DOSE_BIAS, "Study", "compile_dose_grid_bias_aware"),
    (_DOSE_BIAS, "", "lower"),
    (_DOSE_BIAS, _BIAS_PROGRAM, "seal_retained"),
    (_DOSE_BIAS, _BIAS_PROGRAM, "evaluate"),
)
_CATEGORICAL_RUN = (
    ("categorical_treatment.rs", "CategoricalTreatment", "run_request"),
    ("categorical_treatment.rs", "", "declared_question"),
)
_LATENT_RUN = (
    ("latent_class_effects.rs", "LatentClassEffects", "run_request"),
    ("latent_class_effects.rs", "", "fit_question"),
)
_MEDIATION_RUN = (
    ("nonlinear_mediation.rs", "NonlinearMediation", "run_request"),
    ("nonlinear_mediation.rs", "", "estimate_question"),
)
_TEMPORAL_RUN = (
    ("temporal_counterfactual.rs", "TemporalCounterfactual", "run_request"),
    ("temporal_counterfactual.rs", "", "request_question"),
)
_VECTOR_RUN = (
    ("vector_treatment.rs", "VectorTreatment", "run_request"),
    ("vector_treatment.rs", "", "vector_treatment_question"),
)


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
        (("categorical_treatment.rs", "CategoricalTreatment", "evaluate_declared"), *_CATEGORICAL_RUN),
    ),
    (_GRID, "DoseGridFunctional", "evaluate_with_context"): (
        "computed", "Admits the selected ordinary row or forwards the declared bias-aware artifact",
        (*_GRID_RUN, (_DOSE_BIAS, "Study", "seal_dose_grid_bias_aware"), *_BIAS_SEAL),
    ),
    (_GRID, "PreparedDoseGridFunctional", "run"): (
        "computed", "Uses the retained grid cell or seals the retained bias-aware fit before publication",
        ((_GRID, "DoseGridFunctional", "prepare"), *_RETAINED, *_GRID_RUN, *_BIAS_SEAL),
    ),
    (_DOSE_BIAS, "Study", "seal_dose_grid_bias_aware"): (
        "computed", "Publishes the exact bias-aware fit only after successful artifact sealing",
        _BIAS_SEAL,
    ),
    (_DOSE_BIAS, _BIAS_PROGRAM, "execute"): (
        "computed", "Admits and publishes the compiled bias-aware run",
        ((_DOSE_BIAS, _BIAS_PROGRAM, "evaluate"),),
    ),
    ("categorical_treatment.rs", "CategoricalTreatment", "evaluate_declared"): (
        "computed", "Admits and seals the categorical treatment with the declared row semantics",
        _CATEGORICAL_RUN,
    ),
    ("categorical_treatment.rs", "PreparedCategoricalTreatment", "run"): (
        "computed", "Rechecks the retained program and seals the categorical treatment with the declared row semantics",
        (
            ("categorical_treatment.rs", "CategoricalTreatment", "prepare"), *_RETAINED,
            *_CATEGORICAL_RUN,
        ),
    ),
    ("latent_class_effects.rs", "LatentClassEffects", "fit_with"): (
        "computed", "Admits and seals the fitted latent class effects",
        _LATENT_RUN,
    ),
    ("latent_class_effects.rs", "PreparedLatentClassEffects", "run"): (
        "computed", "Rechecks the retained program and seals the fitted latent class effects",
        (
            ("latent_class_effects.rs", "LatentClassEffects", "prepare"), *_RETAINED,
            *_LATENT_RUN,
        ),
    ),
    ("nonlinear_mediation.rs", "NonlinearMediation", "estimate_with"): (
        "computed", "Admits and seals the nonlinear mediation fit and its returned interval",
        _MEDIATION_RUN,
    ),
    ("nonlinear_mediation.rs", "PreparedNonlinearMediation", "run"): (
        "computed", "Rechecks the retained program and seals the nonlinear mediation fit and its returned interval",
        (
            ("nonlinear_mediation.rs", "NonlinearMediation", "prepare"), *_RETAINED,
            *_MEDIATION_RUN,
        ),
    ),
    ("temporal_counterfactual.rs", "TemporalCounterfactual", "evaluate"): (
        "computed", "Admits and seals the fixed-population two-world temporal counterfactual",
        _TEMPORAL_RUN,
    ),
    ("temporal_counterfactual.rs", "PreparedTemporalCounterfactual", "run"): (
        "computed", "Rechecks the retained program and seals the fixed-population two-world temporal counterfactual",
        (
            ("temporal_counterfactual.rs", "TemporalCounterfactual", "prepare"), *_RETAINED,
            *_TEMPORAL_RUN,
        ),
    ),
    ("vector_treatment.rs", "VectorTreatment", "evaluate_with"): (
        "computed", "Admits and seals the joint treatment vector fit",
        _VECTOR_RUN,
    ),
    ("vector_treatment.rs", "PreparedVectorTreatment", "run"): (
        "computed", "Rechecks the retained program and seals the joint treatment vector fit",
        (
            ("vector_treatment.rs", "VectorTreatment", "prepare"), *_RETAINED,
            *_VECTOR_RUN,
        ),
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
    ('categorical_treatment.rs', '', 'declared_question'): pin("artifact_families.categorical_treatment.rs.declared_question"),
    ('categorical_treatment.rs', 'CategoricalTreatment', 'evaluate_declared'): pin("artifact_families.categorical_treatment.rs.CategoricalTreatment.evaluate_declared"),
    ('categorical_treatment.rs', 'CategoricalTreatment', 'evaluate_with'): pin("artifact_families.categorical_treatment.rs.CategoricalTreatment.evaluate_with"),
    ('categorical_treatment.rs', 'CategoricalTreatment', 'prepare'): pin("artifact_families.categorical_treatment.rs.CategoricalTreatment.prepare"),
    ('categorical_treatment.rs', 'CategoricalTreatment', 'run_request'): pin("artifact_families.categorical_treatment.rs.CategoricalTreatment.run_request"),
    ('categorical_treatment.rs', 'PreparedCategoricalTreatment', 'run'): pin("artifact_families.categorical_treatment.rs.PreparedCategoricalTreatment.run"),
    ('compiled_dose_grid_bias_aware.rs', '', 'bound_request'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.bound_request"),
    ('compiled_dose_grid_bias_aware.rs', '', 'lower'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.lower"),
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'evaluate'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.CompiledDoseGridBiasAware.evaluate"),
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'execute'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.CompiledDoseGridBiasAware.execute"),
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'from_wire'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.CompiledDoseGridBiasAware.from_wire"),
    ('compiled_dose_grid_bias_aware.rs', 'CompiledDoseGridBiasAware', 'seal_retained'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.CompiledDoseGridBiasAware.seal_retained"),
    ('compiled_dose_grid_bias_aware.rs', 'Study', 'compile_dose_grid_bias_aware'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.Study.compile_dose_grid_bias_aware"),
    ('compiled_dose_grid_bias_aware.rs', 'Study', 'seal_dose_grid_bias_aware'): pin("artifact_families.compiled_dose_grid_bias_aware.rs.Study.seal_dose_grid_bias_aware"),
    ('dose_grid_functional.rs', '', 'evaluate_question'): pin("artifact_families.dose_grid_functional.rs.evaluate_question"),
    ('dose_grid_functional.rs', '', 'grid_cell'): pin("artifact_families.dose_grid_functional.rs.grid_cell"),
    ('dose_grid_functional.rs', 'DoseGridFunctional', 'evaluate_with_context'): pin("artifact_families.dose_grid_functional.rs.DoseGridFunctional.evaluate_with_context"),
    ('dose_grid_functional.rs', 'DoseGridFunctional', 'prepare'): pin("artifact_families.dose_grid_functional.rs.DoseGridFunctional.prepare"),
    ('dose_grid_functional.rs', 'DoseGridFunctional', 'run_grid'): pin("artifact_families.dose_grid_functional.rs.DoseGridFunctional.run_grid"),
    ('dose_grid_functional.rs', 'PreparedDoseGridFunctional', 'run'): pin("artifact_families.dose_grid_functional.rs.PreparedDoseGridFunctional.run"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_at_treatment_level'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity_at_treatment_level"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_conditional_mechanism'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity_conditional_mechanism"),
    ('exact.rs', 'PreparedStudy<ExactPreparedState>', 'mechanism_sensitivity_root_mechanism'): pin("artifact_families.exact.rs.PreparedStudy<ExactPreparedState>.mechanism_sensitivity_root_mechanism"),
    ('latent_class_effects.rs', '', 'fit_question'): pin("artifact_families.latent_class_effects.rs.fit_question"),
    ('latent_class_effects.rs', 'LatentClassEffects', 'fit_with'): pin("artifact_families.latent_class_effects.rs.LatentClassEffects.fit_with"),
    ('latent_class_effects.rs', 'LatentClassEffects', 'prepare'): pin("artifact_families.latent_class_effects.rs.LatentClassEffects.prepare"),
    ('latent_class_effects.rs', 'LatentClassEffects', 'run_request'): pin("artifact_families.latent_class_effects.rs.LatentClassEffects.run_request"),
    ('latent_class_effects.rs', 'PreparedLatentClassEffects', 'run'): pin("artifact_families.latent_class_effects.rs.PreparedLatentClassEffects.run"),
    ('nonlinear_mediation.rs', '', 'estimate_question'): pin("artifact_families.nonlinear_mediation.rs.estimate_question"),
    ('nonlinear_mediation.rs', 'NonlinearMediation', 'estimate_with'): pin("artifact_families.nonlinear_mediation.rs.NonlinearMediation.estimate_with"),
    ('nonlinear_mediation.rs', 'NonlinearMediation', 'prepare'): pin("artifact_families.nonlinear_mediation.rs.NonlinearMediation.prepare"),
    ('nonlinear_mediation.rs', 'NonlinearMediation', 'run_request'): pin("artifact_families.nonlinear_mediation.rs.NonlinearMediation.run_request"),
    ('nonlinear_mediation.rs', 'PreparedNonlinearMediation', 'run'): pin("artifact_families.nonlinear_mediation.rs.PreparedNonlinearMediation.run"),
    ('sequential_policy_reliability.rs', '', 'compile_sequential_policy_reliability_as'): pin("artifact_families.sequential_policy_reliability.rs.compile_sequential_policy_reliability_as"),
    ('sequential_policy_reliability.rs', '', 'consume_sequential_policy_reliability'): pin("artifact_families.sequential_policy_reliability.rs.consume_sequential_policy_reliability"),
    ('sequential_policy_reliability.rs', '', 'report_digest'): pin("artifact_families.sequential_policy_reliability.rs.report_digest"),
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'evaluate_within_program'): pin("artifact_families.sequential_policy_reliability.rs.SequentialPolicyReliabilityPlan.evaluate_within_program"),
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'export'): pin("artifact_families.sequential_policy_reliability.rs.SequentialPolicyReliabilityPlan.export"),
    ('sequential_policy_reliability.rs', 'SequentialPolicyReliabilityPlan', 'recompute'): pin("artifact_families.sequential_policy_reliability.rs.SequentialPolicyReliabilityPlan.recompute"),
    ('supplied_terminal.rs', 'PreparedFamily', 'enter'): pin("artifact_families.supplied_terminal.rs.PreparedFamily.enter"),
    ('supplied_terminal.rs', 'PreparedFamily', 'new'): pin("artifact_families.supplied_terminal.rs.PreparedFamily.new"),
    ('temporal_counterfactual.rs', '', 'request_question'): pin("artifact_families.temporal_counterfactual.rs.request_question"),
    ('temporal_counterfactual.rs', 'PreparedTemporalCounterfactual', 'run'): pin("artifact_families.temporal_counterfactual.rs.PreparedTemporalCounterfactual.run"),
    ('temporal_counterfactual.rs', 'TemporalCounterfactual', 'evaluate'): pin("artifact_families.temporal_counterfactual.rs.TemporalCounterfactual.evaluate"),
    ('temporal_counterfactual.rs', 'TemporalCounterfactual', 'prepare'): pin("artifact_families.temporal_counterfactual.rs.TemporalCounterfactual.prepare"),
    ('temporal_counterfactual.rs', 'TemporalCounterfactual', 'run_request'): pin("artifact_families.temporal_counterfactual.rs.TemporalCounterfactual.run_request"),
    ('vector_treatment.rs', '', 'vector_treatment_question'): pin("artifact_families.vector_treatment.rs.vector_treatment_question"),
    ('vector_treatment.rs', 'PreparedVectorTreatment', 'run'): pin("artifact_families.vector_treatment.rs.PreparedVectorTreatment.run"),
    ('vector_treatment.rs', 'VectorTreatment', 'evaluate_with'): pin("artifact_families.vector_treatment.rs.VectorTreatment.evaluate_with"),
    ('vector_treatment.rs', 'VectorTreatment', 'prepare'): pin("artifact_families.vector_treatment.rs.VectorTreatment.prepare"),
    ('vector_treatment.rs', 'VectorTreatment', 'run_request'): pin("artifact_families.vector_treatment.rs.VectorTreatment.run_request"),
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
    return {"source": source, "disposition": disposition, "witness": witness}
