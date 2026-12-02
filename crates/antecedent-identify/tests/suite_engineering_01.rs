//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "admg_conditional_transport.rs"]
mod admg_conditional_transport;
#[path = "artifact_compat_recovery_identity.rs"]
mod artifact_compat_recovery_identity;
#[path = "binary_iv_lp_oracle.rs"]
mod binary_iv_lp_oracle;
#[path = "causaleffect_transport_subset.rs"]
mod causaleffect_transport_subset;
#[path = "causaleffect_transport_subset_engineering.rs"]
mod causaleffect_transport_subset_engineering;
#[path = "clamp_experiment_constraints.rs"]
mod clamp_experiment_constraints;
#[path = "counterfactual_id_search.rs"]
mod counterfactual_id_search;
#[path = "counterfactual_id_y0_parity.rs"]
mod counterfactual_id_y0_parity;
#[path = "cpdag_adjustment_envelope_exhaustive.rs"]
mod cpdag_adjustment_envelope_exhaustive;
#[path = "cpdag_class_exhaustive.rs"]
mod cpdag_class_exhaustive;
#[path = "cpdag_completion_engineering.rs"]
mod cpdag_completion_engineering;
#[path = "discovered_transport_engineering.rs"]
mod discovered_transport_engineering;
#[path = "efficient_backdoor_optimality.rs"]
mod efficient_backdoor_optimality;
#[path = "experimental_recovery_reference.rs"]
mod experimental_recovery_reference;
#[path = "gac_candidate_cap.rs"]
mod gac_candidate_cap;
#[path = "hedge_definition_enumeration.rs"]
mod hedge_definition_enumeration;
#[path = "id_completeness.rs"]
mod id_completeness;
#[path = "idc_baked_levels.rs"]
mod idc_baked_levels;
#[path = "idc_rule2_enumeration.rs"]
mod idc_rule2_enumeration;
#[path = "identify_fixture_cases_fixtures_01.rs"]
mod identify_fixture_cases_fixtures_01;
#[path = "meta_transport_scm.rs"]
mod meta_transport_scm;
#[path = "meta_transport_scm_engineering.rs"]
mod meta_transport_scm_engineering;
#[path = "mixed_source_search.rs"]
mod mixed_source_search;
#[path = "mz_transport_paper_reference.rs"]
mod mz_transport_paper_reference;
#[path = "mz_transport_search.rs"]
mod mz_transport_search;
#[path = "numeric_identification_cases.rs"]
mod numeric_identification_cases;
#[path = "observation_recovery.rs"]
mod observation_recovery;
#[path = "ordered_response_recovery_chain.rs"]
mod ordered_response_recovery_chain;
#[path = "pag_path_specific_candidates.rs"]
mod pag_path_specific_candidates;
#[path = "panel_unrolled_exact_scm.rs"]
mod panel_unrolled_exact_scm;
#[path = "path_specific_district_scm.rs"]
mod path_specific_district_scm;
#[path = "path_specific_enumeration.rs"]
mod path_specific_enumeration;
#[path = "scenario_invariance.rs"]
mod scenario_invariance;
#[path = "scenario_invariance_numeric_engineering.rs"]
mod scenario_invariance_numeric_engineering;
#[path = "temporal_iv.rs"]
mod temporal_iv;
#[path = "temporal_mediation_population_regression.rs"]
mod temporal_mediation_population_regression;
#[path = "temporal_pag_path_specific.rs"]
mod temporal_pag_path_specific;
#[path = "temporal_sequence_spec.rs"]
mod temporal_sequence_spec;
#[path = "tiered_closure_enumeration.rs"]
mod tiered_closure_enumeration;
#[path = "transport_exact_scm_engineering.rs"]
mod transport_exact_scm_engineering;
#[path = "transport_identification_status.rs"]
mod transport_identification_status;
#[path = "z_transport_negative_evidence.rs"]
mod z_transport_negative_evidence;
#[path = "z_transport_negative_evidence_engineering.rs"]
mod z_transport_negative_evidence_engineering;
#[path = "z_transport_outcome_inspection.rs"]
mod z_transport_outcome_inspection;
#[path = "z_transport_two_source.rs"]
mod z_transport_two_source;
