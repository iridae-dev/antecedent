//! Artifact kind strings for this crate.
//!
//! The words are the ones already written into manifests. The table exists so
//! a second artifact cannot reuse a discriminator, and so encode paths name
//! one static word.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) const ADAPTIVE_MONITORING_CONTRACT: &str = "adaptive_monitoring_contract_v1";
pub(crate) const ANALYSIS_RESULT: &str = "analysis_result";
pub(crate) const CALLBACK_RESULT: &str = "callback_result_v1";
pub(crate) const CAUSAL_PAYLOAD: &str = "causal_payload";
pub(crate) const COHORT_DECISION_SOURCE: &str = "cohort_decision_source_v1";
pub(crate) const STUDY: &str = "study";
/// The earlier saved-study kind; a reader refuses it and names the conversion.
pub(crate) const RETIRED_COMPILED_STUDY: &str = "compiled_study_v1";
pub(crate) const COMPACT_RUNTIME_EXPORT: &str = "compact_runtime_export_v1";
pub(crate) const COMPOSITION_VERIFICATION: &str = "composition_verification_v1";
pub(crate) const COUNTERFACTUAL_TRANSPORT: &str = "counterfactual_transport_v2";
pub(crate) const CROSS_WORLD_EXECUTION: &str = "cross_world_execution_v1";
pub(crate) const EVIDENCE_LEDGER: &str = "evidence_ledger_v1";
pub(crate) const EXTERNAL_CALLBACK: &str = "external_callback_v1";
pub(crate) const EXTERNAL_COLUMN_CLAIM: &str = "external_column_claim_v1";
pub(crate) const EXTERNAL_RESPONSE_CLAIM: &str = "external_response_claim_v1";
pub(crate) const FROZEN_SCORES: &str = "frozen_scores_v1";
pub(crate) const INTERFACE_CONTRACT: &str = "interface_contract_v1";
pub(crate) const JOINT_DISTRIBUTION: &str = "joint_distribution_v1";
pub(crate) const JOINT_MECHANISM_SENSITIVITY: &str = "joint_mechanism_sensitivity";
pub(crate) const MEASUREMENT_MODEL: &str = "measurement_model_v1";
pub(crate) const PROVIDER_RESULT: &str = "provider_result_v1";
pub(crate) const PROVIDER_VERIFICATION_RECEIPT: &str = "provider_verification_receipt_v1";
pub(crate) const RECALC_RECEIPT: &str = "recalc_receipt_v1";
pub(crate) const SCIENTIFIC_BRIDGE: &str = "scientific_bridge_v1";
pub(crate) const SELECTIVE_DISCOVERY: &str = "selective_discovery_v1";
pub(crate) const SENSITIVITY_DECISION: &str = "sensitivity_decision_v1";
pub(crate) const STALENESS_BASELINE: &str = "staleness_baseline_v1";
pub(crate) const TEMPORAL_COUNTERFACTUAL: &str = "temporal_counterfactual_v1";
pub(crate) const GENERAL_TEMPORAL_COUNTERFACTUAL: &str = "temporal_counterfactual_general_v1";
pub(crate) const TRANSPORT_CERTIFICATE: &str = "transport_certificate";
pub(crate) const TRANSPORTED_COUNTERFACTUAL: &str = "transported_counterfactual_v1";

#[cfg(test)]
mod tests {
    use super::{
        ADAPTIVE_MONITORING_CONTRACT, ANALYSIS_RESULT, CALLBACK_RESULT, CAUSAL_PAYLOAD,
        COHORT_DECISION_SOURCE, COMPACT_RUNTIME_EXPORT, COMPOSITION_VERIFICATION,
        COUNTERFACTUAL_TRANSPORT, EVIDENCE_LEDGER, EXTERNAL_CALLBACK, EXTERNAL_COLUMN_CLAIM,
        EXTERNAL_RESPONSE_CLAIM, FROZEN_SCORES, GENERAL_TEMPORAL_COUNTERFACTUAL,
        INTERFACE_CONTRACT, JOINT_DISTRIBUTION, JOINT_MECHANISM_SENSITIVITY, MEASUREMENT_MODEL,
        PROVIDER_RESULT, PROVIDER_VERIFICATION_RECEIPT, RECALC_RECEIPT, RETIRED_COMPILED_STUDY,
        SCIENTIFIC_BRIDGE, SELECTIVE_DISCOVERY, SENSITIVITY_DECISION, STALENESS_BASELINE, STUDY,
        TEMPORAL_COUNTERFACTUAL, TRANSPORT_CERTIFICATE, TRANSPORTED_COUNTERFACTUAL,
    };

    #[test]
    fn artifact_kinds_are_unique() {
        let mut kinds = vec![
            ADAPTIVE_MONITORING_CONTRACT,
            ANALYSIS_RESULT,
            CALLBACK_RESULT,
            CAUSAL_PAYLOAD,
            COHORT_DECISION_SOURCE,
            STUDY,
            RETIRED_COMPILED_STUDY,
            COMPACT_RUNTIME_EXPORT,
            COMPOSITION_VERIFICATION,
            COUNTERFACTUAL_TRANSPORT,
            EVIDENCE_LEDGER,
            EXTERNAL_CALLBACK,
            EXTERNAL_COLUMN_CLAIM,
            EXTERNAL_RESPONSE_CLAIM,
            FROZEN_SCORES,
            INTERFACE_CONTRACT,
            JOINT_DISTRIBUTION,
            JOINT_MECHANISM_SENSITIVITY,
            MEASUREMENT_MODEL,
            PROVIDER_RESULT,
            PROVIDER_VERIFICATION_RECEIPT,
            RECALC_RECEIPT,
            SCIENTIFIC_BRIDGE,
            SELECTIVE_DISCOVERY,
            SENSITIVITY_DECISION,
            STALENESS_BASELINE,
            TEMPORAL_COUNTERFACTUAL,
            GENERAL_TEMPORAL_COUNTERFACTUAL,
            TRANSPORT_CERTIFICATE,
            TRANSPORTED_COUNTERFACTUAL,
            "adaptive_inference_result_v1",
            "cross_world_execution_v1",
            "categorical_treatment_v1",
            "effect_constancy_v1",
            "joint_law_propagation_v1",
            "latent_class_effects_v1",
            "learned_trial",
            "marginal_sensitivity_model",
            "mechanism_composition_v1",
            "mechanism_revision_v1",
            "mechanism_discrepancy_v1",
            "nonlinear_mediation_v1",
            "predictive_assessment_v1",
            "predictive_assessment_scope_v1",
            "observation_query_v1",
            "sampled_counterfactual_transport_v1",
            "sequential_evaluation_v1",
            "temporal_dependent_interval_internal",
            "temporal_initial_state_marginalization",
            "temporal_new_period_refresh",
            "vector_treatment_v1",
        ];
        let total = kinds.len();
        kinds.sort_unstable();
        kinds.dedup();
        assert_eq!(kinds.len(), total, "duplicate artifact kind: {kinds:?}");
    }
}
