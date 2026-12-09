"""Verify exact Rust preparations and the shared lowering they reach.

A preparation may check identification or provider support, but it stops at a
handle. A method that estimates a new output is never discharged as preparation.
"""

from __future__ import annotations

import re
from functools import lru_cache

from _rust_digest import pin, sha_hex
from _rust_source import lex
from detail_constants import resolve_rust
from test_evidence import rust_items

_ANALYSIS = "crates/antecedent/src/analysis/"
_ESTIMATE = "crates/antecedent-estimate/src/"


def _source(path):
    if path.startswith("@"):
        return _ESTIMATE + path[1:]
    return path if path.startswith("crates/") else _ANALYSIS + path


def _fingerprint(text):
    # Include literal contents. In particular, a dispatch identity or named
    # verifier changing inside a string is not just a formatting change.
    return sha_hex(lex(text).kept)


@lru_cache(maxsize=256)
def _matching_items(path, data, owner, name):
    from rust_execution_audit import _top_level_semicolons

    masked, items = rust_items(path)
    source = masked.skeleton
    # Item spans index the detail-resolved text `rust_items` parsed, not the raw file: a
    # resolved detail constant changes the length of everything after it.
    resolved = resolve_rust(data)
    found = []
    for item in items:
        if item.kind != "fn" or item.name != name:
            continue
        prefix = source[:item.start]
        if owner is None:
            matches = _top_level_semicolons(prefix) is not None
        else:
            matches = any(
                re.sub(r"\s+", "", scope[1]) == owner
                and _top_level_semicolons(prefix[:scope.start()]) is not None
                and _top_level_semicolons(prefix[scope.end():]) is not None
                for scope in re.finditer(r"\bimpl\s+([^{}]+)\{", prefix)
            )
        if matches:
            found.append(resolved[item.start:item.body[1]])
    return found


def _helper(root, source, owner, name):
    path = root / _source(source)
    try:
        data = path.read_text(encoding="utf-8")
        items = _matching_items(path, data, owner, name)
    except (OSError, ValueError):
        return ""
    return items[0] if len(items) == 1 else ""


def _verify_helpers(root, helpers):
    return all(
        (item := _helper(root, path, owner, name)) and _fingerprint(item) == expected
        for path, owner, name, expected in helpers
    )


# Each entry is tied to a concrete compiler-selected definition. Shared private
# lowerers are checked once per family, independently of which wrapper called.


_FAMILIES = (
    (
        'Compiles the routed study, and returns its physical plan before running it', 'prepared',
        (
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route")),
        ),
        {
            'antecedent::Study::compile': ('execute/compile.rs', pin("shared_preparations.compile.rs")),
        },
    ),
    (
        'Lowers the checked route input and returns only the unexecuted logical plan', 'prepared',
        (
            ('execute/compile.rs', 'super::Study', 'compile_logical_from', pin("shared_preparations.compile.rs.super::Study.compile_logical_from")),
        ),
        {
            'antecedent::Study::compile_logical_within': ('execute/compile.rs', pin("shared_preparations.compile.rs#2")),
        },
    ),
    (
        'Checks the feature carrier and study contracts, then constructs a lowered decision without evaluating its outcomes', 'prepared',
        (
            ('execute/compile_preference/outcomes.rs', None, 'compile_prepared', pin("shared_preparations.outcomes.rs.compile_prepared")),
            ('execute/compile_preference.rs', None, 'compile_entries', pin("shared_preparations.compile_preference.rs.compile_entries")),
            ('execute/compile_preference/structures.rs', None, 'compile_structure', pin("shared_preparations.structures.rs.compile_structure")),
            ('execute/compile_preference/atoms.rs', None, 'compile_posterior', pin("shared_preparations.atoms.rs.compile_posterior")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#2")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#2")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#2")),
        ),
        {
            'antecedent::PreparedStudy::compile_for_contract_decision': ('execute/compile_preference.rs', pin("shared_preparations.compile_preference.rs")),
            'antecedent::PreparedStudy::compile_for_preference_decision': ('execute/compile_preference.rs', pin("shared_preparations.compile_preference.rs#2")),
            'antecedent::Study::compile_for_contract_decision': ('execute/compile_preference.rs', pin("shared_preparations.compile_preference.rs#3")),
            'antecedent::Study::compile_for_preference_decision': ('execute/compile_preference.rs', pin("shared_preparations.compile_preference.rs#4")),
            'antecedent::analysis::preference_decision::compile_contract_decision_across_prepared_studies': ('execute/compile_preference/outcomes.rs', pin("shared_preparations.outcomes.rs")),
            'antecedent::analysis::preference_decision::compile_contract_decision_across_studies': ('execute/compile_preference/outcomes.rs', pin("shared_preparations.outcomes.rs#2")),
            'antecedent::analysis::preference_decision::compile_preference_decision_across_prepared_studies': ('execute/compile_preference/outcomes.rs', pin("shared_preparations.outcomes.rs#3")),
            'antecedent::analysis::preference_decision::compile_preference_decision_across_studies': ('execute/compile_preference/outcomes.rs', pin("shared_preparations.outcomes.rs#4")),
            'antecedent::analysis::preference_decision::compile_preference_decision_with_shared_evidence': ('execute/compile_preference/outcomes.rs', pin("shared_preparations.outcomes.rs#5")),
        },
    ),
    (
        'Binds the exact joint scenario and decision contracts to the anchor and lowers their execution', 'prepared',
        (
            ('execute/compile_robust.rs', None, 'compile', pin("shared_preparations.compile_robust.rs.compile")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#3")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#3")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#3")),
        ),
        {
            'antecedent::PreparedStudy::compile_for_robust_decision': ('execute/compile_robust.rs', pin("shared_preparations.compile_robust.rs")),
            'antecedent::Study::compile_for_robust_decision': ('execute/compile_robust.rs', pin("shared_preparations.compile_robust.rs#2")),
        },
    ),
    (
        'Binds the requested decision and its carrier into a parent over the compiled causal plan', 'prepared',
        (
            ('execute/compile_decision_program.rs', None, 'parent_over', pin("shared_preparations.compile_decision_program.rs.parent_over")),
            ('execute/compile_decision.rs', 'Study', 'decision_plan', pin("shared_preparations.compile_decision.rs.Study.decision_plan")),
            ('execute/compile_decision.rs', 'Study', 'evsi_plan', pin("shared_preparations.compile_decision.rs.Study.evsi_plan")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#4")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#4")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#4")),
        ),
        {
            'antecedent::Study::compile_decision_program': ('execute/compile_decision_program.rs', pin("shared_preparations.compile_decision_program.rs")),
            'antecedent::Study::compile_evsi_program': ('execute/compile_decision_program.rs', pin("shared_preparations.compile_decision_program.rs#2")),
            'antecedent::analysis::design_ranking::compile_for_study': ('design_ranking.rs', pin("shared_preparations.design_ranking.rs")),
        },
    ),
    (
        'Checks the planning input and lowers a standalone or study-bound decision about a future trial', 'prepared',
        (
            ('execute/compile_planning.rs', None, 'compile_planning', pin("shared_preparations.compile_planning.rs.compile_planning")),
            ('execute/compile_planning.rs', None, 'planning_program', pin("shared_preparations.compile_planning.rs.planning_program")),
            ('execute/compile_planning.rs', None, 'lower_planning', pin("shared_preparations.compile_planning.rs.lower_planning")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#5")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#5")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#5")),
        ),
        {
            'antecedent::Study::compile_for_planning': ('execute/compile_planning.rs', pin("shared_preparations.compile_planning.rs")),
            'antecedent::analysis::planning::compile_planning': ('planning.rs', pin("shared_preparations.planning.rs")),
        },
    ),
    (
        'Checks the declared preference model and records and retains the exact terminal without fitting the model', 'prepared',
        (
            ('preference_learning_programs.rs', None, 'declare_inputs', pin("shared_preparations.preference_learning_programs.rs.declare_inputs")),
            ('preference_learning_programs.rs', None, 'compile_model', pin("shared_preparations.preference_learning_programs.rs.compile_model")),
            ('preference_learning_programs.rs', None, 'compile_set', pin("shared_preparations.preference_learning_programs.rs.compile_set")),
        ),
        {
            'antecedent::analysis::preference_learning_programs::compile_choice_model': ('preference_learning_programs.rs', pin("shared_preparations.preference_learning_programs.rs")),
            'antecedent::analysis::preference_learning_programs::compile_choice_model_relearn': ('preference_learning_programs.rs', pin("shared_preparations.preference_learning_programs.rs#2")),
            'antecedent::analysis::preference_learning_programs::compile_compatible_set': ('preference_learning_programs.rs', pin("shared_preparations.preference_learning_programs.rs#3")),
            'antecedent::analysis::preference_learning_programs::compile_compatible_set_relearn': ('preference_learning_programs.rs', pin("shared_preparations.preference_learning_programs.rs#4")),
        },
    ),
    (
        'Binds the primary search and transport stage without running either', 'prepared',
        (
            ('compiled_discovered_transport.rs', None, 'lower', pin("shared_preparations.compiled_discovered_transport.rs.lower")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#6")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#6")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#6")),
        ),
        {
            'antecedent::Study::compile_discovered_class_transport': ('compiled_discovered_transport.rs', pin("shared_preparations.compiled_discovered_transport.rs")),
        },
    ),
    (
        'Builds a per-population search declaration without running the search', 'prepared',
        (
            ('compiled_per_population_discovery.rs', None, 'lower', pin("shared_preparations.compiled_per_population_discovery.rs.lower")),
        ),
        {
            'antecedent::Study::compile_per_population_discovery': ('compiled_per_population_discovery.rs', pin("shared_preparations.compiled_per_population_discovery.rs")),
        },
    ),
    (
        'Retains the declared descriptive request under the lowered program identity', 'prepared',
        (
            ('descriptive_programs.rs', None, 'lower', pin("shared_preparations.descriptive_programs.rs.lower")),
        ),
        {
            'antecedent::analysis::descriptive_programs::compile_descriptive': ('descriptive_programs.rs', pin("shared_preparations.descriptive_programs.rs")),
        },
    ),
    (
        'Retains the exact prediction and data request for deferred execution', 'prepared',
        (
            ('temporal_linear_prediction.rs', None, 'lower', pin("shared_preparations.temporal_linear_prediction.rs.lower")),
        ),
        {
            'antecedent::analysis::temporal_linear_prediction::compile_temporal_prediction': ('temporal_linear_prediction.rs', pin("shared_preparations.temporal_linear_prediction.rs")),
        },
    ),
    (
        'Retains the declared source and target identification premises for deferred execution', 'prepared',
        (
            ('transport_identification.rs', None, 'lower', pin("shared_preparations.transport_identification.rs.lower")),
        ),
        {
            'antecedent::analysis::transport_identification::compile_transport_identification': ('transport_identification.rs', pin("shared_preparations.transport_identification.rs")),
        },
    ),
    (
        'Retains the declared PAG graph and identification premise without identifying it', 'prepared',
        (
            ('pag_identification.rs', None, 'lower_pag', pin("shared_preparations.pag_identification.rs.lower_pag")),
        ),
        {
            'antecedent::analysis::pag_identification::compile_pag_identification': ('pag_identification.rs', pin("shared_preparations.pag_identification.rs")),
        },
    ),
    (
        'Lowers the graph or structure-sampling declaration and retains the checked intervention request', 'prepared',
        (
            ('design_planning_programs.rs', None, 'structure_spec', pin("shared_preparations.design_planning_programs.rs.structure_spec")),
        ),
        {
            'antecedent::analysis::design_planning_programs::compile_graph_identification': ('design_planning_programs.rs', pin("shared_preparations.design_planning_programs.rs")),
            'antecedent::analysis::design_planning_programs::compile_structure_identification': ('design_planning_programs.rs', pin("shared_preparations.design_planning_programs.rs#2")),
        },
    ),
    (
        'Validates source dimensions and retains the prespecified joint sensitivity program and replicate request', 'prepared',
        (
            ('longitudinal_joint_sensitivity.rs', None, 'lower', pin("shared_preparations.longitudinal_joint_sensitivity.rs.lower")),
        ),
        {
            'antecedent::analysis::longitudinal_joint_sensitivity::compile_longitudinal_joint_sensitivity': ('longitudinal_joint_sensitivity.rs', pin("shared_preparations.longitudinal_joint_sensitivity.rs")),
        },
    ),
    (
        'Retains the sequential search or finite-action terminal with its declarations and source inputs', 'prepared',
        (
        ),
        {
            'antecedent::analysis::input_decision_programs::compile_adaptive_policy_search': ('input_decision_programs.rs', pin("shared_preparations.input_decision_programs.rs")),
            'antecedent::analysis::input_decision_programs::compile_finite_action_decision': ('input_decision_programs.rs', pin("shared_preparations.input_decision_programs.rs#2")),
        },
    ),
    (
        'Verifies the sealed compact model and exact native training rows, then lowers the refit without fitting', 'prepared',
        (
            ('composition_compact_refit.rs', None, 'compile_refit', pin("shared_preparations.composition_compact_refit.rs.compile_refit")),
            ('compiled_native_cohort_fit.rs', None, 'lower_fit', pin("shared_preparations.compiled_native_cohort_fit.rs.lower_fit")),
        ),
        {
            'antecedent::Study::compile_compact_bundle_refit': ('composition_compact_refit.rs', pin("shared_preparations.composition_compact_refit.rs")),
            'antecedent::Study::compile_compact_model_refit': ('composition_compact_refit.rs', pin("shared_preparations.composition_compact_refit.rs#2")),
        },
    ),
    (
        "Checks the trial query and input against the retained transport derivation without invoking the caller's learner", 'prepared',
        (
            ('compiled_trial_aipw_learners.rs', None, 'lower', pin("shared_preparations.compiled_trial_aipw_learners.rs.lower")),
        ),
        {
            'antecedent::Study::compile_trial_aipw_learners': ('compiled_trial_aipw_learners.rs', pin("shared_preparations.compiled_trial_aipw_learners.rs")),
        },
    ),
    (
        'Recompiles exact mixed-source plans against replacement laws without evaluating them', 'prepared',
        (
            ('mixed_source.rs', None, 'compile', pin("shared_preparations.mixed_source.rs.compile")),
            ('transport_common.rs', None, 'compile_plans', pin("shared_preparations.transport_common.rs.compile_plans")),
            ('@mixed_source.rs', None, 'prepare_exact_mixed_source', pin("shared_preparations.@mixed_source.rs.prepare_exact_mixed_source")),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', pin("shared_preparations.@transport_exact.rs.compile_exact_z_transport")),
        ),
        {
            'antecedent::PreparedMixedSource::refresh': ('mixed_source.rs', pin("shared_preparations.mixed_source.rs")),
        },
    ),
    (
        'Checks the retained program against the newly bound exact z-transport plan', 'prepared',
        (
            ('z_transport.rs', None, 'require_empirical_counts', pin("shared_preparations.z_transport.rs.require_empirical_counts")),
            ('z_transport.rs', None, 'verify_plan_program', pin("shared_preparations.z_transport.rs.verify_plan_program")),
            ('@transport_exact.rs', None, 'prepare_exact_z_transport', pin("shared_preparations.@transport_exact.rs.prepare_exact_z_transport")),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', pin("shared_preparations.@transport_exact.rs.compile_exact_z_transport#2")),
        ),
        {
            'antecedent::PreparedZTransport::refresh': ('z_transport.rs', pin("shared_preparations.z_transport.rs")),
        },
    ),
    (
        'Checks the unchanged measurement window and initial law before retaining a fresh deferred sequence plan', 'prepared',
        (
            ('@temporal_transport.rs', 'PreparedTemporalSequence', 'refresh', pin("shared_preparations.@temporal_transport.rs.PreparedTemporalSequence.refresh")),
            ('@temporal_transport.rs', None, 'prepare_temporal_sequence', pin("shared_preparations.@temporal_transport.rs.prepare_temporal_sequence")),
        ),
        {
            'antecedent::PreparedTemporalTransport::refresh': ('temporal_transport.rs', pin("shared_preparations.temporal_transport.rs")),
        },
    ),
    (
        'Checks the supplied samples and binds their identities to the retained latent-soft-intervention program', 'prepared',
        (
            ('latent_soft_intervention.rs', 'LatentSoftInterventionRequest', 'validate', pin("shared_preparations.latent_soft_intervention.rs.LatentSoftInterventionRequest.validate")),
            ('latent_soft_intervention.rs', 'LatentSoftInterventionRequest', 'source_digest', pin("shared_preparations.latent_soft_intervention.rs.LatentSoftInterventionRequest.source_digest")),
            ('lowering/latent_soft_intervention.rs', None, 'lower', pin("shared_preparations.latent_soft_intervention.rs.lower")),
        ),
        {
            'antecedent::Study::prepare_latent_soft_intervention': ('latent_soft_intervention.rs', pin("shared_preparations.latent_soft_intervention.rs")),
        },
    ),
    (
        'Checks the row contract and lowered identity before returning the admitted fixed-shift handle', 'prepared',
        (
            ('lowering/mnar_fixed_shift.rs', None, 'lower', pin("shared_preparations.mnar_fixed_shift.rs.lower")),
        ),
        {
            'antecedent::Study::prepare_mnar_fixed_shift': ('mnar_fixed_shift.rs', pin("shared_preparations.mnar_fixed_shift.rs")),
        },
    ),
    (
        'Binds the admitted categorical source and verifies its retained posterior program identity', 'prepared',
        (
            ('lowering/categorical_posterior_candidate.rs', None, 'lower', pin("shared_preparations.categorical_posterior_candidate.rs.lower")),
        ),
        {
            'antecedent::analysis::categorical_posterior_candidate::prepare': ('categorical_posterior_candidate.rs', pin("shared_preparations.categorical_posterior_candidate.rs")),
        },
    ),
    (
        'Binds treatment and response grid inputs to the verified transport identification, deferring evaluation', 'prepared',
        (
            ('transport_response_grid.rs', None, 'lower', pin("shared_preparations.transport_response_grid.rs.lower")),
        ),
        {
            'antecedent::Study::compile_transport_response_grid': ('transport_response_grid.rs', pin("shared_preparations.transport_response_grid.rs")),
        },
    ),
    (
        "Retains the caller's prefitted model and binds the original rows and optional wrapped names", 'prepared',
        (
        ),
        {
            'antecedent::MechanismProgram::with_prefit': ('structure_route.rs', pin("shared_preparations.structure_route.rs")),
            'antecedent::MechanismProgram::with_wrapped_prefit': ('structure_route.rs', pin("shared_preparations.structure_route.rs#2")),
        },
    ),
    (
        'Stores the discovered-edge request or supplies defaults from the existing transport evidence constructor', 'prepared',
        (
        ),
        {
            'antecedent::analysis::compiled_discovered_transport::DiscoveredClassEvidence::new': ('compiled_discovered_transport.rs', pin("shared_preparations.compiled_discovered_transport.rs#2")),
            'antecedent::analysis::compiled_discovered_transport::DiscoveredClassTransportRequest::new': ('compiled_discovered_transport.rs', pin("shared_preparations.compiled_discovered_transport.rs#3")),
        },
    ),
    (
        'Transfers the supplied retention lease to the tabular rows without fitting', 'prepared',
        (
        ),
        {
            'antecedent::data::with_retention': ('crates/antecedent/src/data.rs', pin("shared_preparations.data.rs")),
        },
    ),
    (
        'Validates the logical plan and compiles its physical routes across all declared graph candidates', 'prepared',
        (
        ),
        {
            'antecedent::planner::LogicalAnalysisPlan::compile_physical_with_all_graphs': ('crates/antecedent/src/planner/plan.rs', pin("shared_preparations.plan.rs")),
        },
    ),
    (
        'Checks the supplied derivation and observed support, and retains the checked handle; preflight does not return the recovered law', 'prepared',
        (
            ('@recovery/observed.rs', None, 'evaluate_exact_recovery', pin("shared_preparations.observed.rs.evaluate_exact_recovery")),
        ),
        {
            'antecedent::PreparedObservationRecovery::from_derivation': ('recovery.rs', pin("shared_preparations.recovery.rs")),
            'antecedent::PreparedObservationRecovery::refresh': ('recovery.rs', pin("shared_preparations.recovery.rs#2")),
        },
    ),
    (
        'Binds a retained bridge stage and its source draws to a deferred propagation-chain plan', 'prepared',
        (
            ('scientific_bridge.rs', 'ScientificBridgeDistributionResult', 'chain_stage', pin("shared_preparations.scientific_bridge.rs.ScientificBridgeDistributionResult.chain_stage")),
            ('scientific_bridge.rs', None, 'compile_bridge_chain_stage', pin("shared_preparations.scientific_bridge.rs.compile_bridge_chain_stage")),
            ('propagation_chain.rs', None, 'compile_propagation_chain', pin("shared_preparations.propagation_chain.rs.compile_propagation_chain")),
            ('propagation_chain.rs', None, 'compile_chain', pin("shared_preparations.propagation_chain.rs.compile_chain")),
        ),
        {
            'antecedent::ScientificBridgeDistributionResult::compile_chain_stage': ('scientific_bridge.rs', pin("shared_preparations.scientific_bridge.rs")),
        },
    ),
    (
        'Checks explicit graph and support levels and retains the bounded identification for deferred evaluation', 'prepared',
        (
        ),
        {
            'antecedent::counterfactual_id::prepare_counterfactual_id': ('crates/antecedent/src/counterfactual_id/mod.rs', pin("shared_preparations.mod.rs")),
        },
    ),
    (
        'Stores source and target references with the declared transport defaults and no model evaluation', 'prepared',
        (
        ),
        {
            "antecedent::analysis::discovered_transport_estimate::TransportEvidence<'a>::new": ('discovered_transport_estimate.rs', pin("shared_preparations.discovered_transport_estimate.rs")),
        },
    ),
    (
        'Admits the transported path-specific program before computing and publishes its result only after successful lowering', 'computed',
        (
            ('program_handle.rs', None, 'gate_named_program', pin("shared_preparations.program_handle.rs.gate_named_program")),
            ('program_handle.rs', None, 'gate_with_decision', pin("shared_preparations.program_handle.rs.gate_with_decision")),
            ('program_handle.rs', 'ProgramPublication', 'finish', pin("shared_preparations.program_handle.rs.ProgramPublication.finish")),
            ('program_handle.rs', 'ProgramPublication', 'finish_with', pin("shared_preparations.program_handle.rs.ProgramPublication.finish_with")),
            ('transported_counterfactual.rs', 'TransportedCounterfactual', 'evaluate', pin("shared_preparations.transported_counterfactual.rs.TransportedCounterfactual.evaluate")),
            ('lowering/transported_path_specific.rs', None, 'lower', pin("shared_preparations.transported_path_specific.rs.lower")),
        ),
        {
            'antecedent::analysis::transported_counterfactual::TransportedCounterfactual::compile': ('compiled_transported_counterfactual.rs', pin("shared_preparations.compiled_transported_counterfactual.rs")),
        },
    ),
    (
        'Compiles the physical plan and exposes the compiler view without evaluating the study', 'prepared',
        (
            ('execute/compile.rs', 'super::Study', 'compile', pin("shared_preparations.compile.rs.super::Study.compile")),
            ('crates/antecedent/src/planner/plan_view.rs', 'PlanView', 'of_plan', pin("shared_preparations.plan_view.rs.PlanView.of_plan")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#7")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#7")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#7")),
        ),
        {
            'antecedent::Study::plan': ('execute/dispatch.rs', pin("shared_preparations.dispatch.rs")),
            'antecedent::Study::plan_view': ('crates/antecedent/src/planner/plan_view.rs', pin("shared_preparations.plan_view.rs")),
        },
    ),
    (
        'Checks the scenario premises and retains one deferred exact plan per compatible completion', 'prepared',
        (
            ('crates/antecedent-io/src/cpdag_completion_artifact.rs', 'CpdagScenarioPremises', 'prepare', pin("shared_preparations.cpdag_completion_artifact.rs.CpdagScenarioPremises.prepare")),
            ('@cpdag_scenarios.rs', None, 'prepare_cpdag_scenarios', pin("shared_preparations.@cpdag_scenarios.rs.prepare_cpdag_scenarios")),
            ('@transport_scenarios.rs', None, 'prepare_transport_scenarios', pin("shared_preparations.@transport_scenarios.rs.prepare_transport_scenarios")),
        ),
        {
            'antecedent::StudyBuilder::cpdag_completion_scenarios': ('cpdag_scenarios.rs', pin("shared_preparations.cpdag_scenarios.rs")),
        },
    ),
    (
        'Checks graph and catalog proof binding and retains the requested mixed-source exact plans', 'prepared',
        (
            ('mixed_source.rs', None, 'compile', pin("shared_preparations.mixed_source.rs.compile#2")),
            ('transport_common.rs', None, 'compile_plans', pin("shared_preparations.transport_common.rs.compile_plans#2")),
            ('@mixed_source.rs', None, 'prepare_exact_mixed_source', pin("shared_preparations.@mixed_source.rs.prepare_exact_mixed_source#2")),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', pin("shared_preparations.@transport_exact.rs.compile_exact_z_transport#3")),
        ),
        {
            'antecedent::StudyBuilder::mixed_source': ('mixed_source.rs', pin("shared_preparations.mixed_source.rs#2")),
        },
    ),
    (
        'Decides the graph and verifies supplied observation support before retaining the recovery request', 'prepared',
        (
            ('recovery.rs', 'PreparedObservationRecovery', 'from_derivation', pin("shared_preparations.recovery.rs.PreparedObservationRecovery.from_derivation")),
            ('@recovery/observed.rs', None, 'evaluate_exact_recovery', pin("shared_preparations.observed.rs.evaluate_exact_recovery#2")),
        ),
        {
            'antecedent::StudyBuilder::observation_recovery': ('recovery.rs', pin("shared_preparations.recovery.rs#3")),
        },
    ),
    (
        'Checks the temporal decision and target law before retaining the deferred sequence plan', 'prepared',
        (
            ('temporal_transport.rs', 'StudyBuilder', 'temporal_transport_sequence', pin("shared_preparations.temporal_transport.rs.StudyBuilder.temporal_transport_sequence")),
            ('temporal_transport.rs', 'StudyBuilder', 'history_indexed_target_law', pin("shared_preparations.temporal_transport.rs.StudyBuilder.history_indexed_target_law")),
            ('@temporal_transport.rs', None, 'prepare_temporal_sequence', pin("shared_preparations.@temporal_transport.rs.prepare_temporal_sequence#2")),
        ),
        {
            'antecedent::StudyBuilder::temporal_transport_sequence': ('temporal_transport.rs', pin("shared_preparations.temporal_transport.rs#2")),
            'antecedent::StudyBuilder::temporal_transport_sequence_for_target': ('temporal_transport.rs', pin("shared_preparations.temporal_transport.rs#3")),
        },
    ),
    (
        'Checks the z-transport proof and empirical counts where requested, and binds the exact plan without running it', 'prepared',
        (
            ('z_transport.rs', 'StudyBuilder', 'z_transport', pin("shared_preparations.z_transport.rs.StudyBuilder.z_transport")),
            ('z_transport.rs', None, 'checked_program', pin("shared_preparations.z_transport.rs.checked_program")),
            ('z_transport.rs', None, 'require_empirical_counts', pin("shared_preparations.z_transport.rs.require_empirical_counts#2")),
            ('@transport_exact.rs', None, 'prepare_exact_z_transport', pin("shared_preparations.@transport_exact.rs.prepare_exact_z_transport#2")),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', pin("shared_preparations.@transport_exact.rs.compile_exact_z_transport#4")),
        ),
        {
            'antecedent::StudyBuilder::z_transport': ('z_transport.rs', pin("shared_preparations.z_transport.rs#2")),
            'antecedent::StudyBuilder::z_transport_empirical': ('z_transport.rs', pin("shared_preparations.z_transport.rs#3")),
        },
    ),
    (
        'Checks that the supported estimator swap preserves the existing identification and binds a new prepared program', 'prepared',
        (
            ('estimator_swap.rs', None, 'require_compatible_proof', pin("shared_preparations.estimator_swap.rs.require_compatible_proof")),
            ('prepared/prepare.rs', 'Study', 'prepare_with_swapped_estimator', pin("shared_preparations.prepare.rs.Study.prepare_with_swapped_estimator")),
        ),
        {
            'antecedent::PreparedStudy::swap_estimator': ('estimator_swap.rs', pin("shared_preparations.estimator_swap.rs")),
        },
    ),
    (
        'Checks and seals the declared adaptive procedure without analysing outcomes or sampling its law', 'prepared',
        (
            ('adaptive_procedure_declaration.rs', 'AdaptiveProcedure', 'from_contract', pin("shared_preparations.adaptive_procedure_declaration.rs.AdaptiveProcedure.from_contract")),
            ('adaptive_procedure_declaration.rs', 'AdaptiveProcedure', 'contract_agreement', pin("shared_preparations.adaptive_procedure_declaration.rs.AdaptiveProcedure.contract_agreement")),
            ('adaptive_procedure_declaration.rs', 'AdaptiveProcedure', 'sealed', pin("shared_preparations.adaptive_procedure_declaration.rs.AdaptiveProcedure.sealed")),
        ),
        {
            'antecedent::analysis::AdaptiveProcedure::from_contract': ('adaptive_procedure_declaration.rs', pin("shared_preparations.adaptive_procedure_declaration.rs")),
            'antecedent::AdaptiveInferenceSession::procedure': ('adaptive_inference.rs', pin("shared_preparations.adaptive_inference.rs")),
        },
    ),
    (
        'Verifies the table and positional schema and binds the supplied graph posterior unchanged', 'prepared',
        (
        ),
        {
            'antecedent::AcceptedPosterior::pooled': ('structure_route/acceptance.rs', pin("shared_preparations.acceptance.rs")),
        },
    ),
    (
        'Projects evidence needs and next actions from the compiled identification refusal without estimating or ranking', 'prepared',
        (
            ('evidence_plan.rs', 'Study', 'retained_failure', pin("shared_preparations.evidence_plan.rs.Study.retained_failure")),
            ('contract.rs', None, 'failure_evidence_needs', pin("shared_preparations.contract.rs.failure_evidence_needs")),
            ('contract/evidence_needs.rs', None, 'derive', pin("shared_preparations.evidence_needs.rs.derive")),
            ('contract/failure_inputs.rs', None, 'failure_inputs_of', pin("shared_preparations.failure_inputs.rs.failure_inputs_of")),
            ('fallback.rs', None, 'failure_capability', pin("shared_preparations.fallback.rs.failure_capability")),
            ('fallback.rs', None, 'failure_capability_parts', pin("shared_preparations.fallback.rs.failure_capability_parts")),
            ('crates/antecedent-design/src/failure_routes.rs', None, 'failure_routes', pin("shared_preparations.failure_routes.rs.failure_routes")),
            ('crates/antecedent-design/src/candidate_generation.rs', None, 'generate_candidates', pin("shared_preparations.candidate_generation.rs.generate_candidates")),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', pin("shared_preparations.compile.rs.super::Study.compile_for_goal#8")),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', pin("shared_preparations.compile.rs.super::Study.compile_with_retained_identification#8")),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', pin("shared_preparations.compile.rs.super::Study.compile_with_route#8")),
        ),
        {
            'antecedent::Study::candidate_templates': ('evidence_plan.rs', pin("shared_preparations.evidence_plan.rs")),
            'antecedent::Study::evidence_obligations': ('evidence_plan.rs', pin("shared_preparations.evidence_plan.rs#2")),
            'antecedent::Study::failure_capability': ('evidence_plan.rs', pin("shared_preparations.evidence_plan.rs#3")),
        },
    ),
    (
        'Rechecks the analysis rows against the retained split and binds them without refitting discovery', 'consumer',
        (
            ('crates/antecedent-discovery/src/selective/reuse.rs', 'SampleSplitReceipt', 'verify_against_source', pin("shared_preparations.reuse.rs.SampleSplitReceipt.verify_against_source")),
            ('crates/antecedent-discovery/src/selective/reuse.rs', 'SampleSplitReceipt', 'check_analysis_table', pin("shared_preparations.reuse.rs.SampleSplitReceipt.check_analysis_table")),
        ),
        {
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::check_analysis_table': ('sample_split_analysis.rs', pin("shared_preparations.sample_split_analysis.rs")),
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::verify_against_source': ('sample_split_analysis.rs', pin("shared_preparations.sample_split_analysis.rs#2")),
        },
    ),
)


_BY_PATH = {
    signature: (source, expected, helpers, disposition, witness)
    for witness, disposition, helpers, entries in _FAMILIES
    for signature, (source, expected) in entries.items()
}


def classify_shared_preparations(root, fn, definition, body):
    """Use the exact source span and independently check the shared lowerer."""
    from rust_execution_audit import _method_body

    entry = _BY_PATH.get(fn.audit_key)
    if entry is None or definition.name != fn.name or definition.impl_owner != fn.impl_owner:
        return None
    source, expected, helpers, disposition, witness = entry
    if definition.source != _source(source):
        return None
    try:
        text = definition.text(root)
    except (ValueError, OSError):
        return None
    if (_method_body(text, fn.name) != body or _fingerprint(text) != expected
            or not _verify_helpers(root, helpers)):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)
