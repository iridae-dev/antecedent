"""Verify concrete batch, preflight, and prepared-handle boundaries."""

from __future__ import annotations

import re

from _rust_digest import pin, sha_hex
from _rust_source import lex

_ANALYSIS = "crates/antecedent/src/analysis/"
_BAYESIAN_ROW = "bayesian_posterior_row.rs"
_POLICY = "observational_policy.rs"
_POSTERIOR_ROW_IO = "../../../antecedent-io/src/bayesian_posterior_row_artifact.rs"
_POSTERIOR_ROW_ESTIMATOR = "../../../antecedent-estimate/src/dose_grid_posterior.rs"
_LEARNED_TRIAL = "learned_trial.rs"
_TRIAL_ESTIMATOR = "../../../antecedent-estimate/src/learned_trial.rs"
_TRANSPORT_IDENTIFIER = "../../../antecedent-identify/src/transport.rs"
_LEARNED_CONTINUOUS = "learned_continuous.rs"
_ADMG_CONDITIONAL = "admg_conditional_transport.rs"
_CONTINUOUS_ESTIMATOR = "../../../antecedent-estimate/src/learned_continuous.rs"
_CONDITIONAL_ESTIMATOR = "../../../antecedent-estimate/src/admg_conditional_transport.rs"
_EXACT_ESTIMATOR = "../../../antecedent-estimate/src/transport_exact.rs"
_TRANSPORT_ESTIMATOR = "../../../antecedent-estimate/src/transport.rs"
_CONDITIONAL_IO = "../../../antecedent-io/src/admg_conditional_transport_artifact.rs"
_CONDITIONAL_IDENTIFIER = "../../../antecedent-identify/src/sid/conditional.rs"
_CONDITIONAL_WITNESS = "../../../antecedent-identify/src/sid/conditional_witness.rs"
_TRANSPORT_COMMON = "transport_common.rs"
_EXECUTION = "crates/antecedent/src/execution.rs"

# Source, concrete compiler impl owner, and entry point all select the
# disposition. Complete body digests ensure added execution or alternate
# success reopens the review.
_REVIEWED = {
    (_LEARNED_CONTINUOUS, "StudyBuilder", "learned_continuous_transport"): (
        pin("prepared_families.1"), "prepared",
        "Checks the trial query, coordinate names, structural certificate and data contract before deferring estimation",
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "refresh"): (
        pin("prepared_families.2"), "prepared",
        "Checks compatible replacement rows and retains the existing certificate, options and seed",
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "with_seed"): (
        pin("prepared_families.3"), "prepared",
        "Checks execution workspace and retains the same source and certificate under the requested seed",
    ),
    (_ADMG_CONDITIONAL, "StudyBuilder", "admg_conditional_transport"): (
        pin("prepared_families.4"), "prepared",
        "Rechecks the bound conditional derivation and compiles one deferred plan per requested assignment",
    ),
    (_ADMG_CONDITIONAL, "PreparedAdmgConditionalTransport", "refresh"): (
        pin("prepared_families.5"), "prepared",
        "Recompiles the existing conditional requests with replacement laws while retaining the proof and catalog",
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_transport_artifact"): (
        pin("prepared_families.6"), "consumer",
        "Checks and replays the conditional decision, bound laws and every point before returning fresh distributions",
    ),
    (_ADMG_CONDITIONAL, "", "export_admg_conditional_obstruction"): (
        pin("prepared_families.7"), "consumer",
        "Rechecks the supplied witness and proof against the graph before binding them into a versioned artifact",
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_obstruction_artifact"): (
        pin("prepared_families.8"), "consumer",
        "Checks artifact version, bounds and premises, and re-verifies the reduced proof and witness before returning it",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "bind_snapshot"): (
        pin("prepared_families.9"), "prepared",
        "Clones the retained trial handle and binds replacement rows only after schema and sampling validation",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "reconfigure"): (
        pin("prepared_families.10"), "prepared",
        "Reidentifies the declared trial target and checks options against the same retained rows",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"): (
        pin("prepared_families.11"), "prepared",
        "Checks existing feature and sampling contracts before replacing the retained input",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "with_seed"): (
        pin("prepared_families.12"), "prepared",
        "Checks the caller workspace and branches with the requested seed and retained rows",
    ),
    (_LEARNED_TRIAL, "StudyBuilder", "learned_trial_transport"): (
        pin("prepared_families.13"), "prepared",
        "Checks the trial query, structural certificate, inputs and options before retaining the prepared handle",
    ),
    (_BAYESIAN_ROW, "BayesianPosteriorRow", "export_with_context"): (
        pin("prepared_families.14"), "consumer",
        "Encodes the retained unsupported posterior artifact under the caller's cancellation and resource policy",
    ),
    (_BAYESIAN_ROW, "PreparedStudy<PosteriorRowPreparedState>", "retarget"): (
        pin("prepared_families.15"), "prepared",
        "Validates new evaluation coordinates and retains the existing data, prior and posterior basis for deferred evaluation",
    ),
    (_BAYESIAN_ROW, "Study", "prepare_posterior_row"): (
        pin("prepared_families.16"), "prepared",
        "Validates and retains the frozen randomized-dose request and its identities for deferred posterior evaluation",
    ),
    (_POLICY, "", "compile_observational_policy"): (
        pin("prepared_families.17"), "prepared",
        "Checks and lowers the declared policy request, graph when present and fold schedule without fitting",
    ),
    (_POLICY, "", "compile_policy_subsampling"): (
        pin("prepared_families.18"), "prepared",
        "Checks and retains the graph-bound subsampling schedule before drawing rows or fitting",
    ),
    ('batch.rs', 'BatchStudy', 'new'): (
        pin("prepared_families.19"), "prepared",
        "Binds the supplied table and explicit DAG as a batch declaration",
    ),
    ('batch.rs', 'BatchStudy', 'prepare'): (
        pin("prepared_families.20"), "prepared",
        "Prepares each declared average-effect query and retains any shared fold design",
    ),
    ('batch.rs', 'BatchStudy', 'prepare_cells'): (
        pin("prepared_families.21"), "prepared",
        "Prepares each declared discrete response cell and its shared design",
    ),
    ('batch.rs', 'BatchStudy', 'prepare_cells_deferred'): (
        pin("prepared_families.22"), "prepared",
        "Retains the identified response-cell programs for deferred numerical work",
    ),
    ('batch.rs', 'BatchStudy', 'prepare_deferred'): (
        pin("prepared_families.23"), "prepared",
        "Retains the identified effect programs for deferred numerical work",
    ),
    ('batch.rs', 'BatchStudy', 'tiered'): (
        pin("prepared_families.24"), "prepared",
        "Binds the supplied table and tiered graph background as a batch declaration",
    ),
    ('prepared/joint_response.rs', 'JointResponseResult', 'export'): (
        pin("prepared_families.25"), "consumer",
        "Encodes the retained joint response program and its existing evaluation",
    ),
    ('prepared/joint_response.rs', 'JointResponseResult', 'joint_law'): (
        pin("prepared_families.26"), "consumer",
        "Binds the retained posterior draw law to its target and identification",
    ),
    ('prepared/joint_response.rs', 'JointResponseResult', 'numerical_joint_law'): (
        pin("prepared_families.27"), "consumer",
        "Transposes complete retained draws into a jointly aligned posterior artifact without refitting",
    ),
    ('preflight.rs', "PreflightInput<'a>", 'binary_effect'): (
        pin("prepared_families.28"), "prepared",
        "Declares the binary treatment and outcome roles for subsequent design diagnosis",
    ),
    ('preflight.rs', "PreflightInput<'a>", 'joint_cell'): (
        pin("prepared_families.29"), "prepared",
        "Declares the joint treatment cell and its input roles for subsequent design diagnosis",
    ),
    ('preflight.rs', 'PreparedBatch', 'diagnose'): (
        pin("prepared_families.30"), "forwarded",
        "Collects each checked member diagnostic and reports whether the retained covariate design is shared",
    ),
    ('preflight.rs', 'PreparedBatch', 'diagnose_fit'): (
        pin("prepared_families.31"), "forwarded",
        "Returns the checked fit diagnostic of every retained member",
    ),
    ('preflight.rs', 'PreparedBatch', 'plan_rank_drop'): (
        pin("prepared_families.32"), "forwarded",
        "Returns each member's rank-drop plan under the same policy and context",
    ),
    ('batch.rs', 'PreparedBatch', 'execute_retained'): (
        pin("prepared_families.33"), "computed",
        "Executes each retained member and returns its exact result atomically with the completed batch",
    ),
    ('batch.rs', 'PreparedBatch', 'rebind_data'): (
        pin("prepared_families.34"), "prepared",
        "Binds the replacement table after reapplying the retained screen and preparing compatible member plans",
    ),
    ('batch.rs', 'PreparedBatch', 'reconfigure_execution'): (
        pin("prepared_families.35"), "prepared",
        "Rebinds on changed execution ownership or requotes the retained members in the caller's context",
    ),
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'consume_current'): (
        pin("prepared_families.36"), "consumer",
        "Verifies the archived joint response against the live identification and exact retained program identity",
    ),
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'retarget'): (
        pin("prepared_families.37"), "prepared",
        "Lowers replacement worlds and obligations over the same prepared response source",
    ),
    ('prepared/period_refresh_entry.rs', 'PreparedStudy', 'apply_period_refresh'): (
        pin("prepared_families.38"), "forwarded",
        "Projects the checked temporal column and applies the retained refresh operation with the declared window",
    ),
    ('prepared/joint_response.rs', 'PreparedStudy', 'compile_joint_response'): (
        pin("prepared_families.39"), "prepared",
        "Retains the checked response design, identification and world projections for later evaluation",
    ),
    ('preflight.rs', 'PreparedStudy', 'diagnose'): (
        pin("prepared_families.40"), "forwarded",
        "Diagnoses the declared design bound to this prepared study",
    ),
    ('preflight.rs', 'PreparedStudy', 'diagnose_fit'): (
        pin("prepared_families.41"), "forwarded",
        "Computes fit diagnostics for the declared design bound to this study",
    ),
    ('prepared/prepare.rs', 'PreparedStudy', 'materialize'): (
        pin("prepared_families.42"), "prepared",
        "Materializes the same prepared execution and its declared frozen scores",
    ),
    ('preflight.rs', 'PreparedStudy', 'plan_rank_drop'): (
        pin("prepared_families.43"), "forwarded",
        "Plans a restricted design for the study and caller's priority policy",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_data'): (
        pin("prepared_families.44"), "prepared",
        "Checks replacement row schema and rebinds the retained plan and shared design",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_multi_env'): (
        pin("prepared_families.45"), "prepared",
        "Checks replacement environment identities before rebinding the retained plan",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_panel'): (
        pin("prepared_families.46"), "prepared",
        "Checks compatible panel data before rebinding the retained plan",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_series'): (
        pin("prepared_families.47"), "prepared",
        "Checks compatible series data and preserves its modality when rebinding the plan",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'reconfigure_execution'): (
        pin("prepared_families.48"), "prepared",
        "Reprepares deferred state under the caller's context with the retained plan",
    ),
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'reload_retained_refresh'): (
        pin("prepared_families.49"), "consumer",
        "Checks retained refresh family and handle binding before consuming the spill",
    ),
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'spill_retained_refresh'): (
        pin("prepared_families.50"), "consumer",
        "Checks retained refresh family and handle binding before storing the retained state",
    ),
    ('prepared/period_refresh_entry.rs', 'PreparedStudy', 'start_period_refresh'): (
        pin("prepared_families.51"), "forwarded",
        "Projects the checked temporal column into the period refresh constructor",
    ),
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'temporal_treatment_score_owned_with_context'): (
        pin("prepared_families.52"), "forwarded",
        "Fits the declared treatment model on independent panel subjects and their identified adjustment lags",
    ),
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'treatment_score_posterior'): (
        pin("prepared_families.53"), "forwarded",
        "Delegates fitted treatment-score generation on declared data and covariate rows",
    ),
    ('batch.rs', 'SharedBatchDesign', 'compile'): (
        pin("prepared_families.54"), "prepared",
        "Builds a seeded fold assignment and common covariate view without fitting a query",
    ),
    ('prepared/prepare.rs', 'Study', 'prepare'): (
        pin("prepared_families.55"), "prepared",
        "Checks declared capabilities and retains an identified plan and any materialized scores within its preparation budget",
    ),
    ('prepared/prepare.rs', 'Study', 'prepare_deferred'): (
        pin("prepared_families.56"), "prepared",
        "Retains an identified plan within its preparation budget and defers score execution",
    ),
    ('prepared/identification_view/admitted_materialization.rs', "PreparedIdentificationView<'_>", 'materialize_admitted'): (
        pin("prepared_families.57"), "consumer",
        "Serializes the retained identification and query wire under caller resource limits",
    ),
    ('prepared/identification_view.rs', "PreparedIdentificationView<'a>", 'materialize_with_context'): (
        pin("prepared_families.58"), "consumer",
        "Materializes the retained identification view under the caller's resource and cancellation context",
    ),
    ('preflight.rs', '', 'fit_diagnostics_design'): (
        pin("prepared_families.59"), "computed",
        "Runs bounded nuisance diagnostics on the design without returning a causal estimate",
    ),
    ('preflight.rs', '', 'plan_rank_drop'): (
        pin("prepared_families.60"), "prepared",
        "Checks protected design columns and returns the explicitly declared rank-drop proposal",
    ),
    ('preflight.rs', '', 'preflight_design'): (
        pin("prepared_families.61"), "computed",
        "Checks design support, duplicate columns and rank without fitting a causal estimate",
    ),
    ('batch_retarget.rs', '', 'max_t_critical_value'): (
        pin("prepared_families.62"), "forwarded",
        "Delegates the numerical critical value from supplied correlation and randomization inputs",
    ),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume'): (
        pin("prepared_families.63"), "consumer",
        "Returns the result of checked historical consumption without the archived labels",
    ),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'): (
        pin("prepared_families.64"), "consumer",
        "Replays the archived point against the checked proof and validates retained inputs, identities and report geometry",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_execution'): (
        pin("prepared_families.65"), "prepared",
        "Requotes retained raw inputs under the caller's resources and replacement seed without fitting them",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_snapshot'): (
        pin("prepared_families.66"), "prepared",
        "Checks the replacement snapshot's declaration and binds compatible raw evidence without fitting it",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'rebind_assignment'): (
        pin("prepared_families.67"), "prepared",
        "Rebuilds the target binding over the same retained providers and preserves historical-only restrictions",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replace_snapshot'): (
        pin("prepared_families.68"), "prepared",
        "Replaces the handle only after compatible provider preparation succeeds and retains no executed result",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'requote_execution'): (
        pin("prepared_families.69"), "prepared",
        "Rechecks declared resources and returns the retained fitted handle without evaluation",
    ),
    ('statistical.rs', 'StudyBuilder', 'statistical_transport'): (
        pin("prepared_families.70"), "prepared",
        "Verifies the classical transport proof and prepares the declared empirical or supplied providers",
    ),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'bind_snapshot'): (
        pin("prepared_families.71"), "prepared",
        "Checks raw input shape and remaps the verified provider catalog without fitting",
    ),
    ('statistical.rs', 'DeferredStatisticalTransport', 'compile'): (
        pin("prepared_families.72"), "prepared",
        "Verifies and retains canonical declared raw evidence and its program identity",
    ),
    ('statistical.rs', 'DeferredStatisticalTransport', 'materialize'): (
        pin("prepared_families.73"), "prepared",
        "Materializes retained provider laws under the caller's budget and preserves their exact admission ownership",
    ),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'rebind'): (
        pin("prepared_families.74"), "prepared",
        "Checks target and provider options and reuses the immutable cache only with unchanged point options",
    ),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'with_seed'): (
        pin("prepared_families.75"), "prepared",
        "Recompiles retained declarations on the chosen seed and preserves the cache only for that same seed",
    ),
    ('execution.rs', 'FixedBudget', 'apply'): (
        pin("prepared_families.76"), "prepared",
        "Binds the caller's execution context to this shared resource budget",
    ),
    ('execution.rs', '', 'observe'): (
        pin("prepared_families.77"), "forwarded",
        "Observes the caller's execution attempt and preserves its exact success or refusal",
    ),
    ('execution.rs', '', 'retain'): (
        pin("prepared_families.78"), "prepared",
        "Acquires and retains the caller-requested byte admission until the handle is dropped",
    ),
    ('execution.rs', '', 'retain_bounded'): (
        pin("prepared_families.79"), "prepared",
        "Retains bytes under the same admission policy with the caller's bounded wait",
    ),
    ('execution.rs', '', 'retain_product'): (
        pin("prepared_families.80"), "prepared",
        "Retains memory only after the execution context checks the requested byte product",
    ),
    ('execution.rs', '', 'run_admitted'): (
        pin("prepared_families.81"), "forwarded",
        "Returns the caller's exact value from its closure under the supplied numerical admission context",
    ),
    ('execution.rs', '', 'run_admitted_recording_refusal'): (
        pin("prepared_families.82"), "forwarded",
        "Returns the caller's exact value and the first typed kernel admission refusal observed by the supplied context",
    ),
}


def _checked_body(definition, root) -> str:
    measured = lex(definition.text(root))
    syntax = measured.kept_skeleton
    start, end = syntax.find("{"), syntax.rfind("}")
    if not 0 <= start < end or syntax[end + 1:].strip():
        return ""
    return measured.kept[start + 1:end]


def classify_prepared_families(root, fn, definition, body: str) -> dict | None:
    relative = (
        "execution.rs" if definition.source == _EXECUTION
        else definition.source.removeprefix(_ANALYSIS)
    )
    if relative == definition.source or not body:
        return None
    owner = re.sub(r"(?:\w+::)+", "", fn.impl_owner or "")
    reviewed = _REVIEWED.get((relative, owner, fn.name))
    if not reviewed:
        return None
    expected, disposition, witness = reviewed
    try:
        if sha_hex(_checked_body(definition, root)) != expected:
            return None
        if not _helpers_checked(root, relative, owner, fn.name):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)


def _helper_body(root, source: str, owner: str, name: str) -> str:
    from rust_execution_audit import _top_level_semicolons
    from rust_execution_joint_panel import _free_item, _typed_item
    from test_evidence import rust_items

    path = _ANALYSIS + source
    if "<'" not in owner:
        return _typed_item(root, path, name, owner) if owner else _free_item(root, path, name)

    # Inherent impls with a declared lifetime need a concrete owner match too.
    masked, items = rust_items(root / path)
    code = masked.skeleton
    enclosing = re.compile(r"\bimpl<'a>\s+" + re.escape(owner) + r"\s*\{")
    matching = [
        code[item.body[0] + 1:item.body[1] - 1]
        for item in items if item.kind == "fn" and item.name == name
        for impl in enclosing.finditer(code[:item.start])
        if _top_level_semicolons(code[:impl.start()]) is not None
        and _top_level_semicolons(code[impl.end():item.start]) is not None
    ]
    return matching[0] if len(matching) == 1 else ""


_BATCH = "batch.rs"
_PREPARE = "prepared/prepare.rs"
_LIFECYCLE = "prepared/lifecycle.rs"
_RESPONSE = "prepared/joint_response.rs"
_REFRESH = "prepared/retained_refresh_entry.rs"
_PERIOD = "prepared/period_refresh_entry.rs"
_VIEW = "prepared/identification_view.rs"
_TRACE = "../support/trace.rs"

# Recheck the private delegates that decide preparation, resource ownership,
# archived-state binding, and access to retained numerical work.
_HELPERS = {
    (_LEARNED_CONTINUOUS, "StudyBuilder", "learned_continuous_transport"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_CONTINUOUS_ESTIMATOR, "", "validate_learned_continuous"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_query"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"),
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "refresh"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_CONTINUOUS_ESTIMATOR, "", "validate_learned_continuous"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"),
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "with_seed"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"),
        (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"),
        (_TRIAL_ESTIMATOR, "", "cancelled"),
    ),
    (_ADMG_CONDITIONAL, "StudyBuilder", "admg_conditional_transport"): (
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "recheck"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_ADMG_CONDITIONAL, "", "compile"),
        (_TRANSPORT_COMMON, "", "compile_plans"),
        (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"),
        (_CONDITIONAL_ESTIMATOR, "", "split_request"),
        (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"),
        (_EXACT_ESTIMATOR, "", "prepare_exact_transport"),
    ),
    (_ADMG_CONDITIONAL, "PreparedAdmgConditionalTransport", "refresh"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_ADMG_CONDITIONAL, "", "compile"),
        (_TRANSPORT_COMMON, "", "compile_plans"),
        (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"),
        (_CONDITIONAL_ESTIMATOR, "", "split_request"),
        (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"),
        (_EXACT_ESTIMATOR, "", "prepare_exact_transport"),
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_transport_artifact"): (
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "consume_with_limits"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "decode"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "validate_shape"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "check_limits"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_premises_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_evidence_digest"),
        (_CONDITIONAL_IO, "", "data_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalPointWire", "replays"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "bind_catalog"),
        (_CONDITIONAL_IDENTIFIER, "", "decide_admg_conditional_transport"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"),
        (_CONDITIONAL_ESTIMATOR, "", "split_request"),
        (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"),
        (_EXACT_ESTIMATOR, "", "prepare_exact_transport"),
        (_CONDITIONAL_ESTIMATOR, "AdmgConditionalExactPlan", "evaluate"),
        (_CONDITIONAL_ESTIMATOR, "", "condition"),
    ),
    (_ADMG_CONDITIONAL, "", "export_admg_conditional_obstruction"): (
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "checked"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "export"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "expected_premises_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "validate_shape"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "recheck"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalObstructionCandidate", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness_within"),
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_obstruction_artifact"): (
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume_within"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "decode"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "check_bounds"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "expected_premises_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "validate_shape"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalObstructionCandidate", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness_within"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "bind_snapshot"): (
        (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "reconfigure"): (
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_query"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"),
        (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"),
        (_TRIAL_ESTIMATOR, "", "cancelled"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"): (
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "with_seed"): (
        (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"),
        (_TRIAL_ESTIMATOR, "", "cancelled"),
    ),
    (_LEARNED_TRIAL, "StudyBuilder", "learned_trial_transport"): (
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_query"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"),
    ),
    (_BAYESIAN_ROW, "BayesianPosteriorRow", "export_with_context"): (
        (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export_with_context"),
        (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export"),
    ),
    (_BAYESIAN_ROW, "PreparedStudy<PosteriorRowPreparedState>", "retarget"): (
        (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "retarget"),
        (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "retarget"),
        (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "request"),
        (_POSTERIOR_ROW_IO, "", "checked_dose_request"),
        (_POSTERIOR_ROW_IO, "", "dose_functional"),
        (_POSTERIOR_ROW_IO, "", "retain_dose_request"),
        (_POSTERIOR_ROW_ESTIMATOR, "", "validate"),
    ),
    (_BAYESIAN_ROW, "Study", "prepare_posterior_row"): (
        (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "compile"),
        (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "compile"),
        (_POSTERIOR_ROW_IO, "", "checked_dose_request"),
        (_POSTERIOR_ROW_IO, "", "dose_functional"),
        (_POSTERIOR_ROW_IO, "", "retain_dose_request"),
        (_POSTERIOR_ROW_ESTIMATOR, "", "validate"),
    ),
    (_POLICY, "", "compile_observational_policy"): (
        (_POLICY, "", "compile_observational_policy_as"),
        (_POLICY, "ObservationalPolicyValue", "policy_declarations"),
        (_POLICY, "", "check_policy_graph"),
        (_POLICY, "", "policy_request_digest_as"),
    ),
    (_POLICY, "", "compile_policy_subsampling"): (
        (_POLICY, "", "compile_policy_subsampling_as"),
        (_POLICY, "", "policy_feature_indices"),
        (_POLICY, "PolicyRequestWire", "from_request"),
        (_POLICY, "", "compile_observational_policy_as"),
        (_POLICY, "ObservationalPolicyValue", "policy_declarations"),
        (_POLICY, "", "check_policy_graph"),
        (_POLICY, "", "policy_request_digest_as"),
    ),
    (_BATCH, "BatchStudy", "new"): ((_BATCH, "BatchStudy", "with_graph"),),
    (_BATCH, "BatchStudy", "tiered"): ((_BATCH, "BatchStudy", "with_graph"),),
    (_BATCH, "BatchStudy", "prepare"): ((_BATCH, "BatchStudy", "prepare_mode"),),
    (_BATCH, "BatchStudy", "prepare_deferred"): ((_BATCH, "BatchStudy", "prepare_mode"),),
    (_BATCH, "BatchStudy", "prepare_cells"): ((_BATCH, "BatchStudy", "prepare_cells_mode"),),
    (_BATCH, "BatchStudy", "prepare_cells_deferred"): ((_BATCH, "BatchStudy", "prepare_cells_mode"),),
    (_BATCH, "PreparedBatch", "execute_retained"): (
        (_TRACE, "DeferredPublications", "capture"),
        (_TRACE, "DeferredPublications", "publish"),
        (_TRACE, "PublicationScope", "take"),
        (_TRACE, "", "write_publication_line"),
        (_TRACE, "", "write_unique_publication"),
    ),
    (_BATCH, "PreparedBatch", "rebind_data"): ((_BATCH, "PreparedBatch", "branch_bound"),),
    (_BATCH, "PreparedBatch", "reconfigure_execution"): (
        (_BATCH, "PreparedBatch", "branch_bound"),
        (_LIFECYCLE, "PreparedStudy", "requote_batch_execution"),
    ),
    (_PREPARE, "Study", "prepare"): ((_PREPARE, "Study", "prepare_metered"),),
    (_PREPARE, "Study", "prepare_deferred"): ((_PREPARE, "Study", "prepare_metered"),),
    (_PREPARE, "PreparedStudy", "materialize"): ((_PREPARE, "PreparedStudy", "materialize_scored"),),
    (_LIFECYCLE, "PreparedStudy", "rebind_data"): (
        (_LIFECYCLE, "PreparedStudy", "rebind_input"),
        (_LIFECYCLE, "PreparedStudy", "rebind_batch_data"),
    ),
    (_LIFECYCLE, "PreparedStudy", "rebind_multi_env"): ((_LIFECYCLE, "PreparedStudy", "rebind_input"),),
    (_LIFECYCLE, "PreparedStudy", "rebind_panel"): ((_LIFECYCLE, "PreparedStudy", "rebind_input"),),
    (_LIFECYCLE, "PreparedStudy", "rebind_series"): ((_LIFECYCLE, "PreparedStudy", "rebind_input"),),
    (_LIFECYCLE, "PreparedStudy", "reconfigure_execution"): (
        (_PREPARE, "Study", "prepare_deferred_retaining"),
    ),
    (_RESPONSE, "PreparedStudy", "compile_joint_response"): ((_RESPONSE, "PreparedJointResponse", "lower"),),
    (_RESPONSE, "PreparedJointResponse", "retarget"): ((_RESPONSE, "PreparedJointResponse", "lower"),),
    (_RESPONSE, "PreparedJointResponse", "consume_current"): ((_RESPONSE, "PreparedJointResponse", "artifact_source"),),
    (_RESPONSE, "JointResponseResult", "joint_law"): ((_RESPONSE, "JointResponseResult", "scientific_source"),),
    (_RESPONSE, "JointResponseResult", "export"): ((_RESPONSE, "PreparedJointResponse", "artifact_source"),),
    (_REFRESH, "PreparedStudy", "reload_retained_refresh"): ((_REFRESH, "PreparedStudy", "check_handle"),),
    (_REFRESH, "PreparedStudy", "spill_retained_refresh"): ((_REFRESH, "PreparedStudy", "check_handle"),),
    (_PERIOD, "PreparedStudy", "start_period_refresh"): ((_PERIOD, "PreparedStudy", "period_values"),),
    (_PERIOD, "PreparedStudy", "apply_period_refresh"): ((_PERIOD, "PreparedStudy", "period_values"),),
    ("prepared/propensity_nuisance_entry.rs", "PreparedStudy", "treatment_score_posterior"): (
        ("prepared/propensity_nuisance_entry.rs", "PreparedStudy", "treatment_score_on"),
    ),
    (_VIEW, "PreparedIdentificationView<'a>", "materialize_with_context"): (
        (_VIEW, "PreparedIdentificationView<'a>", "materialize_inner"),
    ),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted')),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_execution'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_snapshot'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'rebind_assignment'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replace_snapshot'): (('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replacement'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted')),
    ('statistical.rs', 'StudyBuilder', 'statistical_transport'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted')),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'bind_snapshot'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical.rs', 'DeferredStatisticalTransport', 'compile'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical.rs', 'DeferredStatisticalTransport', 'materialize'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'),),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'rebind'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'with_seed'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
}

_HELPER_DIGESTS = {
    (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"):
        pin("prepared_families.transport_estimator.refuse_cancelled"),
    (_CONTINUOUS_ESTIMATOR, "", "validate_learned_continuous"):
        pin("prepared_families.continuous_estimator.validate_learned_continuous"),
    (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"):
        pin("prepared_families.continuous_estimator.LearnedContinuousOptions.trial_options"),
    (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "recheck"):
        pin("prepared_families.conditional_identifier.ConditionalTransportDerivation.recheck"),
    (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "from_record_checked"):
        pin("prepared_families.conditional_identifier.ConditionalTransportDerivation.from_record_checked"),
    (_CONDITIONAL_IDENTIFIER, "", "check_reduction"):
        pin("prepared_families.conditional_identifier.check_reduction"),
    (_ADMG_CONDITIONAL, "", "compile"):
        pin("prepared_families.admg_conditional.compile"),
    (_TRANSPORT_COMMON, "", "compile_plans"):
        pin("prepared_families.transport_common.compile_plans"),
    (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"):
        pin("prepared_families.conditional_estimator.prepare_exact_admg_conditional_transport"),
    (_CONDITIONAL_ESTIMATOR, "", "split_request"):
        pin("prepared_families.conditional_estimator.split_request"),
    (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"):
        pin("prepared_families.conditional_estimator.assemble_plan"),
    (_EXACT_ESTIMATOR, "", "prepare_exact_transport"):
        pin("prepared_families.exact_estimator.prepare_exact_transport"),
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "consume_with_limits"):
        pin("prepared_families.conditional_io.AdmgConditionalArtifactWire.consume_with_limits"),
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "decode"):
        pin("prepared_families.conditional_io.AdmgConditionalArtifactWire.decode"),
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "validate_shape"):
        pin("prepared_families.conditional_io.AdmgConditionalArtifactWire.validate_shape"),
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "check_limits"):
        pin("prepared_families.conditional_io.AdmgConditionalArtifactWire.check_limits"),
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_premises_digest"):
        pin("prepared_families.conditional_io.AdmgConditionalArtifactWire.expected_premises_digest"),
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_evidence_digest"):
        pin("prepared_families.conditional_io.AdmgConditionalArtifactWire.expected_evidence_digest"),
    (_CONDITIONAL_IO, "", "data_digest"):
        pin("prepared_families.conditional_io.data_digest"),
    (_CONDITIONAL_IO, "AdmgConditionalPointWire", "replays"):
        pin("prepared_families.conditional_io.AdmgConditionalPointWire.replays"),
    (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "bind_catalog"):
        pin("prepared_families.conditional_identifier.ConditionalTransportDerivation.bind_catalog"),
    (_CONDITIONAL_IDENTIFIER, "", "decide_admg_conditional_transport"):
        pin("prepared_families.conditional_identifier.decide_admg_conditional_transport"),
    (_CONDITIONAL_ESTIMATOR, "AdmgConditionalExactPlan", "evaluate"):
        pin("prepared_families.conditional_estimator.AdmgConditionalExactPlan.evaluate"),
    (_CONDITIONAL_ESTIMATOR, "", "condition"):
        pin("prepared_families.conditional_estimator.condition"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "checked"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.checked"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "export"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.export"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "expected_premises_digest"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.expected_premises_digest"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "validate_shape"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.validate_shape"),
    (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "recheck"):
        pin("prepared_families.conditional_identifier.ConditionalNonTransportabilityProof.recheck"),
    (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "from_record_checked"):
        pin("prepared_families.conditional_identifier.ConditionalNonTransportabilityProof.from_record_checked"),
    (_CONDITIONAL_IDENTIFIER, "ConditionalObstructionCandidate", "from_record_checked"):
        pin("prepared_families.conditional_identifier.ConditionalObstructionCandidate.from_record_checked"),
    (_CONDITIONAL_WITNESS, "", "verify_conditional_witness"):
        pin("prepared_families.conditional_witness.verify_conditional_witness"),
    (_CONDITIONAL_WITNESS, "", "verify_conditional_witness_within"):
        pin("prepared_families.conditional_witness.verify_conditional_witness_within"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.consume"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume_within"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.consume_within"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "decode"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.decode"),
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "check_bounds"):
        pin("prepared_families.conditional_io.AdmgConditionalObstructionWire.check_bounds"),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"):
        pin("prepared_families.learned_trial.PreparedStudy<LearnedTrialState>.replace_snapshot"),
    (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"):
        pin("prepared_families.trial_estimator.validate_trial_aipw"),
    (_TRIAL_ESTIMATOR, "", "strata"):
        pin("prepared_families.trial_estimator.strata"),
    (_TRIAL_ESTIMATOR, "", "validate_trial_query"):
        pin("prepared_families.trial_estimator.validate_trial_query"),
    (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"):
        pin("prepared_families.transport_identifier.TransportIdentifier.identify_with_context"),
    (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"):
        pin("prepared_families.transport_identifier.TransportIdentifier.identify_in_context"),
    (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"):
        pin("prepared_families.transport_identifier.TransportIdentifier.identify_structural_within"),
    (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"):
        pin("prepared_families.trial_estimator.check_trial_aipw_resources"),
    (_TRIAL_ESTIMATOR, "", "cancelled"):
        pin("prepared_families.trial_estimator.cancelled"),
    (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "compile"):
        pin("prepared_families.posterior_row_io.CompiledPosteriorRow.compile"),
    (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "retarget"):
        pin("prepared_families.posterior_row_io.CompiledPosteriorRow.retarget"),
    (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export_with_context"):
        pin("prepared_families.posterior_row_io.PosteriorRowArtifactWire.export_with_context"),
    (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export"):
        pin("prepared_families.posterior_row_io.PosteriorRowArtifactWire.export"),
    (_POSTERIOR_ROW_IO, "", "checked_dose_request"):
        pin("prepared_families.posterior_row_io.checked_dose_request"),
    (_POSTERIOR_ROW_IO, "", "dose_functional"):
        pin("prepared_families.posterior_row_io.dose_functional"),
    (_POSTERIOR_ROW_IO, "", "retain_dose_request"):
        pin("prepared_families.posterior_row_io.retain_dose_request"),
    (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "compile"):
        pin("prepared_families.posterior_row_estimator.CompiledDoseGridPosterior.compile"),
    (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "retarget"):
        pin("prepared_families.posterior_row_estimator.CompiledDoseGridPosterior.retarget"),
    (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "request"):
        pin("prepared_families.posterior_row_estimator.CompiledDoseGridPosterior.request"),
    (_POSTERIOR_ROW_ESTIMATOR, "", "validate"):
        pin("prepared_families.posterior_row_estimator.validate"),
    (_POLICY, "", "compile_observational_policy_as"):
        pin("prepared_families.policy.compile_observational_policy_as"),
    (_POLICY, "", "compile_policy_subsampling_as"):
        pin("prepared_families.policy.compile_policy_subsampling_as"),
    (_POLICY, "ObservationalPolicyValue", "policy_declarations"):
        pin("prepared_families.policy.ObservationalPolicyValue.policy_declarations"),
    (_POLICY, "", "check_policy_graph"):
        pin("prepared_families.policy.check_policy_graph"),
    (_POLICY, "", "policy_request_digest_as"):
        pin("prepared_families.policy.policy_request_digest_as"),
    (_POLICY, "", "policy_feature_indices"):
        pin("prepared_families.policy.policy_feature_indices"),
    (_POLICY, "PolicyRequestWire", "from_request"):
        pin("prepared_families.policy.PolicyRequestWire.from_request"),
    ('../support/trace.rs', '', 'write_publication_line'):
        pin("prepared_families.trace.rs.write_publication_line"),
    ('../support/trace.rs', '', 'write_unique_publication'):
        pin("prepared_families.trace.rs.write_unique_publication"),
    ('../support/trace.rs', 'PublicationScope', 'take'):
        pin("prepared_families.trace.rs.PublicationScope.take"),
    ('../support/trace.rs', 'DeferredPublications', 'capture'):
        pin("prepared_families.trace.rs.DeferredPublications.capture"),
    ('../support/trace.rs', 'DeferredPublications', 'publish'):
        pin("prepared_families.trace.rs.DeferredPublications.publish"),
    ('batch.rs', 'BatchStudy', 'prepare_cells_mode'):
        pin("prepared_families.batch.rs.BatchStudy.prepare_cells_mode"),
    ('batch.rs', 'BatchStudy', 'prepare_mode'):
        pin("prepared_families.batch.rs.BatchStudy.prepare_mode"),
    ('batch.rs', 'BatchStudy', 'with_graph'):
        pin("prepared_families.batch.rs.BatchStudy.with_graph"),
    ('batch.rs', 'PreparedBatch', 'branch_bound'):
        pin("prepared_families.batch.rs.PreparedBatch.branch_bound"),
    ('prepared/identification_view.rs', "PreparedIdentificationView<'a>", 'materialize_inner'):
        pin("prepared_families.identification_view.rs.PreparedIdentificationView<'a>.materialize_inner"),
    ('prepared/joint_response.rs', 'JointResponseResult', 'scientific_source'):
        pin("prepared_families.joint_response.rs.JointResponseResult.scientific_source"),
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'artifact_source'):
        pin("prepared_families.joint_response.rs.PreparedJointResponse.artifact_source"),
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'lower'):
        pin("prepared_families.joint_response.rs.PreparedJointResponse.lower"),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_batch_data'):
        pin("prepared_families.lifecycle.rs.PreparedStudy.rebind_batch_data"),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_input'):
        pin("prepared_families.lifecycle.rs.PreparedStudy.rebind_input"),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'requote_batch_execution'):
        pin("prepared_families.lifecycle.rs.PreparedStudy.requote_batch_execution"),
    ('prepared/period_refresh_entry.rs', 'PreparedStudy', 'period_values'):
        pin("prepared_families.period_refresh_entry.rs.PreparedStudy.period_values"),
    ('prepared/prepare.rs', 'PreparedStudy', 'materialize_scored'):
        pin("prepared_families.prepare.rs.PreparedStudy.materialize_scored"),
    ('prepared/prepare.rs', 'Study', 'prepare_deferred_retaining'):
        pin("prepared_families.prepare.rs.Study.prepare_deferred_retaining"),
    ('prepared/prepare.rs', 'Study', 'prepare_metered'):
        pin("prepared_families.prepare.rs.Study.prepare_metered"),
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'treatment_score_on'):
        pin("prepared_families.propensity_nuisance_entry.rs.PreparedStudy.treatment_score_on"),
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'check_handle'):
        pin("prepared_families.retained_refresh_entry.rs.PreparedStudy.check_handle"),
    ('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'):
        pin("prepared_families.statistical.rs.DeferredStatisticalTransport.compile_retained"),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build'):
        pin("prepared_families.statistical.rs.PreparedStudy<StatisticalPreparedState>.build"),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'):
        pin("prepared_families.statistical.rs.PreparedStudy<StatisticalPreparedState>.build_fitted"),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'):
        pin("prepared_families.statistical.rs.PreparedStudy<StatisticalPreparedState>.consume_named"),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replacement'):
        pin("prepared_families.retarget.rs.PreparedStudy<StatisticalPreparedState>.replacement"),
}


def _helpers_checked(root, source: str, owner: str, name: str) -> bool:
    for helper in _HELPERS.get((source, owner, name), ()):
        compact = re.sub(r"\s+", "", _helper_body(root, *helper))
        if sha_hex(compact) != _HELPER_DIGESTS[helper]:
            return False
    return True
