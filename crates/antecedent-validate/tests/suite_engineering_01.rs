//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "bootstrap_refute_reference.rs"]
mod bootstrap_refute_reference;
#[path = "conflict_policy_reference.rs"]
mod conflict_policy_reference;
#[path = "diagnostic_propensity_reference.rs"]
mod diagnostic_propensity_reference;
#[path = "distribution_drift_reference.rs"]
mod distribution_drift_reference;
#[path = "functional_reference.rs"]
mod functional_reference;
#[path = "graph_refute_reference.rs"]
mod graph_refute_reference;
#[path = "joint_mechanism_sensitivity_engineering.rs"]
mod joint_mechanism_sensitivity_engineering;
#[path = "joint_uncertainty_reference.rs"]
mod joint_uncertainty_reference;
#[path = "linear_sensitivity_reference.rs"]
mod linear_sensitivity_reference;
#[path = "mnar_sensitivity_engineering.rs"]
mod mnar_sensitivity_engineering;
#[path = "msm_sensitivity_engineering.rs"]
mod msm_sensitivity_engineering;
#[path = "msm_sensitivity_reference.rs"]
mod msm_sensitivity_reference;
#[path = "predictive_assessment_engineering.rs"]
mod predictive_assessment_engineering;
#[path = "predictive_assessment_reference.rs"]
mod predictive_assessment_reference;
#[path = "proper_scores_reference.rs"]
mod proper_scores_reference;
#[path = "refuters.rs"]
mod refuters;
#[path = "robustness_refuters_reference.rs"]
mod robustness_refuters_reference;
#[path = "sensitivity_bounds.rs"]
mod sensitivity_bounds;
#[path = "simulated_unobserved_confounder_reference.rs"]
mod simulated_unobserved_confounder_reference;
#[path = "staleness.rs"]
mod staleness;
#[path = "static_mediation_reference.rs"]
mod static_mediation_reference;
#[path = "target_native.rs"]
mod target_native;
#[path = "target_native_numerics_reference.rs"]
mod target_native_numerics_reference;
#[path = "temporal_mediation_refuter_reference.rs"]
mod temporal_mediation_refuter_reference;
