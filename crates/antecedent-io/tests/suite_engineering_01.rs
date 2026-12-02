//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_inference_result_artifact.rs"]
mod adaptive_inference_result_artifact;
#[path = "artifact_compat_adaptive_result.rs"]
mod artifact_compat_adaptive_result;
#[path = "artifact_compat_inherited.rs"]
mod artifact_compat_inherited;
#[path = "artifact_compat_predictive_adaptive_golden.rs"]
mod artifact_compat_predictive_adaptive_golden;
#[path = "artifact_compat_recalc_receipt.rs"]
mod artifact_compat_recalc_receipt;
#[path = "bayesian_posterior_row_artifact.rs"]
mod bayesian_posterior_row_artifact;
#[path = "categorical_treatment_artifact.rs"]
mod categorical_treatment_artifact;
#[path = "choice_inference_result_artifact.rs"]
mod choice_inference_result_artifact;
#[path = "choice_inference_result_artifact_engineering.rs"]
mod choice_inference_result_artifact_engineering;
#[path = "cohort_interval_artifact.rs"]
mod cohort_interval_artifact;
#[path = "compact_export_engineering.rs"]
mod compact_export_engineering;
#[path = "composition_cross_surface.rs"]
mod composition_cross_surface;
#[path = "cpdag_completion_artifact.rs"]
mod cpdag_completion_artifact;
#[path = "cross_surface_external_claim.rs"]
mod cross_surface_external_claim;
#[path = "cross_surface_joint_law_engineering.rs"]
mod cross_surface_joint_law_engineering;
#[path = "cyclic_family_typed.rs"]
mod cyclic_family_typed;
#[path = "distribution_artifact_engineering.rs"]
mod distribution_artifact_engineering;
#[path = "distribution_meanings_engineering.rs"]
mod distribution_meanings_engineering;
#[path = "dose_grid_artifact.rs"]
mod dose_grid_artifact;
#[path = "effect_constancy_artifact.rs"]
mod effect_constancy_artifact;
#[path = "external_binding_wire.rs"]
mod external_binding_wire;
#[path = "external_claim_artifact.rs"]
mod external_claim_artifact;
#[path = "external_column_claim_artifact.rs"]
mod external_column_claim_artifact;
#[path = "flagship_decision_artifact.rs"]
mod flagship_decision_artifact;
#[path = "frozen_scores_artifact.rs"]
mod frozen_scores_artifact;
#[path = "joint_bayesian_source_dependence_ledger.rs"]
mod joint_bayesian_source_dependence_ledger;
#[path = "joint_bayesian_transport_artifact.rs"]
mod joint_bayesian_transport_artifact;
#[path = "joint_bayesian_transport_model_artifact.rs"]
mod joint_bayesian_transport_model_artifact;
#[path = "latent_class_artifact.rs"]
mod latent_class_artifact;
#[path = "learned_joint_transport_artifact.rs"]
mod learned_joint_transport_artifact;
#[path = "mechanism_discrepancy_artifact.rs"]
mod mechanism_discrepancy_artifact;
#[path = "msm_sensitivity_adapter.rs"]
mod msm_sensitivity_adapter;
#[path = "native_contract_identity.rs"]
mod native_contract_identity;
#[path = "nested_markov_artifact.rs"]
mod nested_markov_artifact;
#[path = "nested_markov_bayesian_artifact.rs"]
mod nested_markov_bayesian_artifact;
#[path = "nested_markov_bayesian_measurement_engineering.rs"]
mod nested_markov_bayesian_measurement_engineering;
#[path = "nonlinear_mediation_artifact.rs"]
mod nonlinear_mediation_artifact;
#[path = "period_refresh_summary_artifact.rs"]
mod period_refresh_summary_artifact;
#[path = "predictive_assessment_artifact.rs"]
mod predictive_assessment_artifact;
#[path = "recalc_receipt_artifact.rs"]
mod recalc_receipt_artifact;
#[path = "recovery_chain_artifact.rs"]
mod recovery_chain_artifact;
#[path = "release_migration_consumers.rs"]
mod release_migration_consumers;
#[path = "sample_split_effect_reference.rs"]
mod sample_split_effect_reference;
#[path = "sample_split_parent_set_effect_reference.rs"]
mod sample_split_parent_set_effect_reference;
#[path = "sampled_recovery_artifact.rs"]
mod sampled_recovery_artifact;
#[path = "scenario_covariance_artifact.rs"]
mod scenario_covariance_artifact;
#[path = "sensitivity_artifact.rs"]
mod sensitivity_artifact;
#[path = "temporal_counterfactual_artifact.rs"]
mod temporal_counterfactual_artifact;
#[path = "temporal_initial_state_artifact.rs"]
mod temporal_initial_state_artifact;
#[path = "temporal_interval_artifact.rs"]
mod temporal_interval_artifact;
#[path = "temporal_refresh_artifact.rs"]
mod temporal_refresh_artifact;
#[path = "transported_counterfactual_artifact.rs"]
mod transported_counterfactual_artifact;
#[path = "vector_treatment_artifact.rs"]
mod vector_treatment_artifact;
