//! Catalog role names shared by a compiled study and a composition-bundle reference.
//!
//! Continuation roles are the payloads a compiled study stores beside its invariant.
//! Producer roles name the artifact identity a bundle reference must carry. The
//! strings are the role ids in `program.catalog` and in `program.body.<role>`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Source table, rebuilt and checked against its content digest.
pub const SOURCE_ROWS: &str = "source_rows";
/// Frozen score table.
pub const FROZEN_SCORES: &str = "frozen_scores";
/// Summary retained after rows were dropped.
pub const RETAINED_SUMMARY: &str = "retained_summary";
/// Callback declaration words. The live caller object is not stored.
pub const CALLBACK_DECLARATION: &str = "callback_declaration";
/// Callback output words. The live caller object is not stored.
pub const CALLBACK_OUTPUT: &str = "callback_output";
/// Posterior draw payload.
pub const POSTERIOR_DRAWS: &str = "posterior_draws";
/// Discovery statistics payload.
pub const DISCOVERY_STATISTICS: &str = "discovery_statistics";
/// Spill frame payload. An `ANTSPILL` file still loads through its own reader.
pub const SPILL: &str = "spill";
/// Opaque provider artifact bytes.
pub const PROVIDER_PAYLOAD: &str = "provider_payload";
/// Completed work units of an unfinished checkpointed operation. It carries computation state
/// and no claim.
pub const CHECKPOINT: &str = "checkpoint";
/// The canonical declaration a checkpointed operation resumes from.
pub const OPERATION_DECLARATION: &str = "operation_declaration";
/// Joint-law or propagation-chain artifact identity.
pub const PROPAGATION: &str = "propagation";
/// Evidence-ledger artifact identity.
pub const LEDGER: &str = "ledger";
/// Mechanism-composition artifact identity.
pub const COMPOSED_MODEL: &str = "composed_model";
/// Measurement-model artifact identity.
pub const MEASUREMENT: &str = "measurement";
/// Selective-discovery artifact identity.
pub const DISCOVERY: &str = "discovery";
/// Decision-reliability artifact identity.
pub const RELIABILITY: &str = "reliability";

/// Continuation payloads a compiled study stores as catalog roles.
pub const CONTINUATION_ROLES: [&str; 11] = [
    SOURCE_ROWS,
    FROZEN_SCORES,
    RETAINED_SUMMARY,
    CALLBACK_DECLARATION,
    CALLBACK_OUTPUT,
    POSTERIOR_DRAWS,
    DISCOVERY_STATISTICS,
    SPILL,
    PROVIDER_PAYLOAD,
    CHECKPOINT,
    OPERATION_DECLARATION,
];

/// Producer artifact identities a bundle reference may bind.
pub const PRODUCER_ROLES: [&str; 6] =
    [PROPAGATION, LEDGER, COMPOSED_MODEL, MEASUREMENT, DISCOVERY, RELIABILITY];

/// Whether `role` is a continuation or a producer role.
#[must_use]
pub fn is_role(role: &str) -> bool {
    is_continuation(role) || is_producer(role)
}

/// Whether `role` is a continuation payload.
#[must_use]
pub fn is_continuation(role: &str) -> bool {
    CONTINUATION_ROLES.contains(&role)
}

/// Whether `role` is a producer identity.
#[must_use]
pub fn is_producer(role: &str) -> bool {
    PRODUCER_ROLES.contains(&role)
}

/// One row of an IO kind table, and the catalog role that now carries it when
/// one does.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KindRow {
    /// Artifact kind string, or a legacy magic that is not a CAUSAL kind.
    pub kind: &'static str,
    /// Which inventory the row came from.
    pub table: &'static str,
    /// What the kind is to a saved study: one of [`KIND_CATEGORIES`].
    pub category: &'static str,
    /// Continuation role, when this writer’s payload moves into the catalog.
    pub continuation: Option<&'static str>,
    /// Producer role, when a bundle reference binds this artifact’s identity.
    pub producer: Option<&'static str>,
    /// Tag of the composition-bundle node kind that carries this artifact, when one does.
    pub bundle: Option<&'static str>,
}

/// The categories of [`KindRow::category`]. A study is a prepared operation and its result;
/// an input is a record a study consumes; a carriage carries the values of a law; a bundle
/// row is a bundle node kind or the bundle container; infrastructure is the frame or a shared
/// payload.
pub const KIND_CATEGORIES: [&str; 5] = ["study", "input", "carriage", "bundle", "infrastructure"];

/// Both IO kind tables, plus the legacy magics and the producer artifacts that
/// sit beside them. A row with neither role still loads through its existing reader.
pub const KIND_INVENTORY: &[KindRow] = &[
    row("adaptive_monitoring_contract_v1", "io-core", "input", None, None, None),
    row("analysis_result", "io-core", "study", None, None, None),
    row("callback_result_v1", "io-core", "input", Some(CALLBACK_DECLARATION), None, None),
    row("causal_payload", "io-core", "infrastructure", None, None, None),
    row(
        "cohort_decision_source_v1",
        "io-core",
        "input",
        None,
        None,
        Some("cohort_decision_source"),
    ),
    row("compact_runtime_export_v1", "io-core", "infrastructure", None, None, None),
    row("composition_verification_v1", "io-core", "input", None, None, None),
    row("counterfactual_transport_v2", "io-core", "study", None, None, None),
    row("cross_world_execution_v1", "io-core", "study", None, None, None),
    row("evidence_ledger_v1", "io-core", "input", None, Some(LEDGER), Some("evidence_ledger")),
    row("external_callback_v1", "io-core", "input", Some(CALLBACK_DECLARATION), None, None),
    row("external_column_claim_v1", "io-core", "input", None, None, None),
    row("external_response_claim_v1", "io-core", "input", None, None, Some("external_claim")),
    row("frozen_scores_v1", "io-core", "input", Some(FROZEN_SCORES), None, Some("frozen_scores")),
    row("interface_contract_v1", "io-core", "input", None, None, None),
    row("joint_distribution_v1", "io-core", "carriage", None, None, Some("distribution")),
    row(
        "joint_law_propagation_v1",
        "io-core",
        "study",
        None,
        Some(PROPAGATION),
        Some("propagation_chain"),
    ),
    row("joint_mechanism_sensitivity", "io-core", "study", None, None, None),
    row(
        "measurement_model_v1",
        "io-core",
        "input",
        None,
        Some(MEASUREMENT),
        Some("support_trust_calibration"),
    ),
    row(
        "mechanism_composition_v1",
        "io-core",
        "study",
        None,
        Some(COMPOSED_MODEL),
        Some("execution_or_fit"),
    ),
    row("mechanism_revision_v1", "io-core", "study", None, None, None),
    row(
        "provider_result_v1",
        "io-core",
        "input",
        Some(PROVIDER_PAYLOAD),
        None,
        Some("external_claim"),
    ),
    row("provider_verification_receipt_v1", "io-core", "input", None, None, None),
    row("recalc_receipt_v1", "io-core", "input", None, None, Some("recalculation_receipt")),
    row("scientific_bridge_v1", "io-core", "study", None, None, Some("scientific_bridge")),
    row(
        "selective_discovery_v1",
        "io-core",
        "study",
        Some(DISCOVERY_STATISTICS),
        Some(DISCOVERY),
        Some("causal_contract"),
    ),
    row("sensitivity_decision_v1", "io-core", "study", None, None, Some("sensitivity")),
    row("staleness_baseline_v1", "io-core", "input", None, None, None),
    row("temporal_counterfactual_v1", "io-core", "study", None, None, None),
    row("temporal_counterfactual_general_v1", "io-core", "study", None, None, None),
    row("transport_certificate", "io-core", "study", None, None, None),
    row("transported_counterfactual_v1", "io-core", "study", None, None, None),
    row(
        "causal_posterior",
        "container-enum",
        "carriage",
        Some(POSTERIOR_DRAWS),
        None,
        Some("distribution"),
    ),
    row("adaptive_inference_result_v1", "io", "study", None, None, None),
    row("categorical_treatment_v1", "io", "study", None, None, None),
    row("choice_inference_result_v1", "io", "study", None, None, None),
    row("effect_constancy_v1", "io", "study", None, None, None),
    row("latent_class_effects_v1", "io", "study", None, None, None),
    row("learned_trial", "io", "study", None, None, None),
    row("marginal_sensitivity_model", "io", "study", None, None, None),
    row("mechanism_discrepancy_v1", "io", "study", None, None, None),
    row("nonlinear_mediation_v1", "io", "study", None, None, None),
    row("period_refresh_ledger_v1", "io", "input", None, None, None),
    row("period_refresh_summary_v1", "io", "study", Some(RETAINED_SUMMARY), None, None),
    row("predictive_assessment_v1", "io", "study", None, None, None),
    row("predictive_assessment_scope_v1", "io", "input", None, None, None),
    row("sampled_counterfactual_transport_v1", "io", "study", None, None, None),
    row("temporal_dependent_interval_internal", "io", "study", None, None, None),
    row("temporal_initial_state_marginalization", "io", "study", None, None, None),
    row("temporal_new_period_refresh", "io", "study", None, None, None),
    row("vector_treatment_v1", "io", "study", None, None, None),
    row("analysis_result.source_witness", "section", "input", Some(SOURCE_ROWS), None, None),
    row("ANTSPILL", "magic", "infrastructure", Some(SPILL), None, None),
    row("ANTCALLBACK1", "magic", "input", None, None, None),
    row("ANTEPROV2", "magic", "input", None, None, None),
    row("ANTSTALEBASE1", "magic", "input", None, None, None),
    row("ANTPOLICYPROG", "magic", "input", None, None, None),
    row(
        "decision_reliability_v1",
        "design",
        "study",
        None,
        Some(RELIABILITY),
        Some("sequential_reliability_diagnostic"),
    ),
    row("callback_result_v1.output", "section", "input", Some(CALLBACK_OUTPUT), None, None),
    row("study", "io-core", "study", None, None, None),
    row("compiled_study_v1", "retired", "study", None, None, None),
    row(
        "assessed_bridge_posterior_fit",
        "design",
        "bundle",
        None,
        None,
        Some("assessed_bridge_posterior_fit"),
    ),
    row("attestation", "design", "bundle", None, None, Some("attestation")),
    row(
        "compact_fitted_effect_model",
        "design",
        "bundle",
        None,
        None,
        Some("compact_fitted_effect_model"),
    ),
    row("composition_bundle_v1", "design", "bundle", None, None, None),
    row(
        "counterfactual_transport_result",
        "design",
        "bundle",
        None,
        None,
        Some("counterfactual_transport_result"),
    ),
    row("cyclic_posterior_fit", "design", "bundle", None, None, Some("cyclic_posterior_fit")),
    row(
        "cyclic_target_feedback_fit",
        "design",
        "bundle",
        None,
        None,
        Some("cyclic_target_feedback_fit"),
    ),
    row(
        "delayed_entry_incidence_result",
        "design",
        "bundle",
        None,
        None,
        Some("delayed_entry_incidence_result"),
    ),
    row(
        "delayed_entry_survival_band_result",
        "design",
        "bundle",
        None,
        None,
        Some("delayed_entry_survival_band_result"),
    ),
    row("evidence_relationship", "design", "bundle", None, None, Some("evidence_relationship")),
    row(
        "graph_imputation_predictive_fit",
        "design",
        "bundle",
        None,
        None,
        Some("graph_imputation_predictive_fit"),
    ),
    row(
        "graph_imputation_transport_fit",
        "design",
        "bundle",
        None,
        None,
        Some("graph_imputation_transport_fit"),
    ),
    row("inverse_query", "design", "bundle", None, None, Some("inverse_query")),
    row(
        "joint_transport_effect_fit",
        "design",
        "bundle",
        None,
        None,
        Some("joint_transport_effect_fit"),
    ),
    row(
        "joint_transport_predictive_fit",
        "design",
        "bundle",
        None,
        None,
        Some("joint_transport_predictive_fit"),
    ),
    row("learned_rpcmci", "design", "bundle", None, None, Some("learned_rpcmci")),
    row("ledger_pooled_result", "design", "bundle", None, None, Some("ledger_pooled_result")),
    row(
        "longitudinal_joint_sensitivity",
        "design",
        "bundle",
        None,
        None,
        Some("longitudinal_joint_sensitivity"),
    ),
    row(
        "longitudinal_regime_result",
        "design",
        "bundle",
        None,
        None,
        Some("longitudinal_regime_result"),
    ),
    row("pag_identification", "design", "bundle", None, None, Some("pag_identification")),
    row(
        "patient_surrogate_identification",
        "design",
        "bundle",
        None,
        None,
        Some("patient_surrogate_identification"),
    ),
    row(
        "predictive_chain_decision",
        "design",
        "bundle",
        None,
        None,
        Some("predictive_chain_decision"),
    ),
    row("quantity_coordinates", "design", "bundle", None, None, Some("quantity_coordinates")),
    row("repair_report", "design", "bundle", None, None, Some("repair_report")),
    row("rollout", "design", "bundle", None, None, Some("rollout")),
    row("scientific_bridge_image", "design", "bundle", None, None, Some("scientific_bridge_image")),
    row(
        "sequential_decision_draws",
        "design",
        "bundle",
        None,
        None,
        Some("sequential_decision_draws"),
    ),
    row(
        "sequential_policy_reliability_fit",
        "design",
        "bundle",
        None,
        None,
        Some("sequential_policy_reliability_fit"),
    ),
    row("study_ranking", "design", "bundle", None, None, Some("study_ranking")),
    row("transformation", "design", "bundle", None, None, Some("transformation")),
    row(
        "trial_ipw_predictive_fit",
        "design",
        "bundle",
        None,
        None,
        Some("trial_ipw_predictive_fit"),
    ),
    row("trial_ipw_transport_fit", "design", "bundle", None, None, Some("trial_ipw_transport_fit")),
    row("scientific_bridge_exact_image_v1", "io-core", "carriage", None, None, None),
    row("joint_panel_artifact_support", "module", "infrastructure", None, None, None),
    row("preference_artifact_error", "module", "infrastructure", None, None, None),
    row("retained_artifact", "module", "infrastructure", None, None, None),
    row("stream_artifact", "module", "infrastructure", None, None, None),
    row("evidence_ledger_rolling_errors_v1", "io-core", "input", None, None, None),
    row("repair_search_receipt_v1", "design", "input", None, None, None),
    row("source_projection_artifact", "module", "input", None, None, None),
    row("transport_handoff_v1", "io-core", "input", None, None, None),
    row("transport_revalidation_v1", "io-core", "input", None, None, None),
    row("accepted_preferences_v1", "design", "study", None, None, None),
    row("admissible_decision_contract_v1", "design", "study", None, None, None),
    row("array_fit_replay_v1", "io", "study", None, None, None),
    row("bayesian_posterior_row_v1", "io", "study", None, None, None),
    row("bayesian_prior_recalc_artifact", "module", "study", None, None, None),
    row("bayesian_smoothed_dose_v1", "io", "study", None, None, None),
    row("binary_nested_markov_pilot_v1", "io", "study", None, None, None),
    row(
        "binary_verma_continuous_beta_slice_posterior_internal_v1",
        "io",
        "study",
        None,
        None,
        None,
    ),
    row("checked_admg_conditional_obstruction_v1", "io", "study", None, None, None),
    row("checked_admg_conditional_point_v2", "io", "study", None, None, None),
    row("checked_learned_continuous_analytic_interval_v2", "io", "study", None, None, None),
    row("checked_learned_continuous_point_v1", "io", "study", None, None, None),
    row("checked_mixed_source_point_v2", "io", "study", None, None, None),
    row("checked_mz_transport_point_v2", "io", "study", None, None, None),
    row("checked_observation_recovery_point_v1", "io", "study", None, None, None),
    row("checked_smoothed_dose_transport_v1", "io", "study", None, None, None),
    row("checked_z_transport_point_v4", "io", "study", None, None, None),
    row("conformal_interval_v1", "io", "study", None, None, None),
    row("counterfactual_id_admg_v1", "io-core", "study", None, None, None),
    row("counterfactual_transport_artifact", "module", "study", None, None, None),
    row("cpdag_completion_scenarios_v1", "io", "study", None, None, None),
    row("cross_world_edge_contrast_v1", "io-core", "study", None, None, None),
    row("cyclic_family_artifact", "module", "study", None, None, None),
    row("cyclic_system_artifact", "module", "study", None, None, None),
    row("decision_contract_v1", "design", "study", None, None, Some("decision_contract")),
    row("decision_result_v1", "design", "study", None, None, Some("decision_result")),
    row("decision_structural_result_v1", "design", "study", None, None, None),
    row("design_ranking_v1", "design", "study", None, None, None),
    row("dose_grid_bias_aware_band_v1", "io", "study", None, None, None),
    row("dose_grid_declared_rows_v1", "io", "study", None, None, None),
    row("dose_grid_functional_row_v1", "io", "study", None, None, None),
    row("dose_grid_quadratic_mean_v1", "io", "study", None, None, None),
    row("evidence_plan_v1", "design", "study", None, None, None),
    row("external_cyclic_artifact", "module", "study", None, None, None),
    row(
        "integrated_schedule_decision_v1",
        "design",
        "study",
        None,
        None,
        Some("integrated_schedule_decision"),
    ),
    row(
        "integrated_schedule_evidence_v1",
        "design",
        "study",
        None,
        None,
        Some("integrated_schedule_evidence"),
    ),
    row("inverse_functional_query_v1", "design", "study", None, None, None),
    row("joint_bayesian_transport_conjugate_v1", "io", "study", None, None, None),
    row("joint_panel_artifact", "module", "study", None, None, None),
    row("joint_panel_experiment_artifact", "module", "study", None, None, None),
    row("joint_response_artifact", "module", "study", None, None, None),
    row("learned_joint_transport_conjugate_v1", "io", "study", None, None, None),
    row("nowcast_v1", "io-core", "study", None, None, None),
    row("observation_query_aggregate_v1", "io-core", "study", None, None, None),
    row("observation_query_dependent_measured_v1", "io-core", "study", None, None, None),
    row("observation_query_general_v1", "io-core", "study", None, None, None),
    row("observation_query_joint_measured_v1", "io-core", "study", None, None, None),
    row("observation_query_v1", "io-core", "study", None, None, Some("observation_query")),
    row("ordered_response_recovery_v1", "io", "study", None, None, None),
    row("preference_decision_v1", "design", "study", None, None, None),
    row("randomized_ipow_artifact", "module", "study", None, None, None),
    row("robust_decision_result_v1", "design", "study", None, None, None),
    row("rollout_state_v1", "design", "study", None, None, None),
    row("sampled_observation_recovery_bca_v3", "io", "study", None, None, None),
    row("scenario_shared_covariance_v1", "io", "study", None, None, None),
    row("scientific_bridge_extended_v1", "io-core", "study", None, None, None),
    row("sensitivity_artifact", "module", "study", None, None, None),
    row("sequential_evaluation_v1", "io-core", "study", None, None, None),
    row("staleness_graph_implications_v1", "io-core", "study", None, None, None),
    row("study_plan_v1", "design", "study", None, None, None),
    row("temporal_dependent_interval_v1", "io", "study", None, None, None),
    row("temporal_dependent_interval_v2", "io", "study", None, None, None),
    row("temporal_initial_state_target_law_v1", "io", "study", None, None, None),
    row("temporal_new_period_refresh_v1", "io", "study", None, None, None),
    row("temporal_observational_initial_shift_v1", "io-core", "study", None, None, None),
    row("temporal_observational_initial_shift_v2", "io-core", "study", None, None, None),
    row("temporal_transport_sequence_v2", "io", "study", None, None, None),
    row("temporal_transport_sequence_v3", "io", "study", None, None, None),
    row("transport_scenario_admg_conditional_v2", "io", "study", None, None, None),
    row("transport_scenario_envelope_v1", "io", "study", None, None, None),
    row("transported_decision_v1", "design", "study", None, None, None),
];

const fn row(
    kind: &'static str,
    table: &'static str,
    category: &'static str,
    continuation: Option<&'static str>,
    producer: Option<&'static str>,
    bundle: Option<&'static str>,
) -> KindRow {
    KindRow { kind, table, category, continuation, producer, bundle }
}
