//! Every compiled route's claim demand states the kind of claim the route publishes.
//!
//! A lowering states the claim kind its program demands (`ClaimDemand::kind`, or the
//! `claim` of the terminal, parent, interval and point program specs that build one).
//! The demand is what the plan view shows before anything runs, so it must never present
//! a stronger or other claim than the route publishes. These tests read the crate's own
//! source and find every construction that states a demand, so a route added without a
//! declared publication, or a demand changed without it, fails:
//!
//! * each construction is declared in [`ROUTES`] with what its route publishes, and the
//!   kind it states is that publication's kind;
//! * a terminal program's demand agrees with the functional it publishes (an identified
//!   set is bounds and only bounds; a search or plan publishes no claim; an association
//!   is never a causal point);
//! * a program cell of the associational route family never demands a causal point,
//!   response, mixture or policy value;
//! * the routes a `Study` seals into a claim are checked against the sealed claim itself
//!   by `family_contract_conformance::a_saved_result_is_re_derived_by_an_independent_consumer`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use quote::ToTokens as _;
use syn::visit::{self, Visit};

/// The construction forms that state a claim demand, with the field that holds it.
const FORMS: [(&str, &str); 5] = [
    ("ClaimDemand", "kind"),
    ("TerminalSpec", "claim"),
    ("ParentSpec", "claim"),
    ("MeasuredIntervalProgram", "claim"),
    ("PointProgram", "claim"),
];

/// What a route publishes, by construction: file under `src/`, enclosing function, form,
/// and publication. Publications:
///
/// * `decision`: the value of a decision (`PolicyValue`);
/// * `point`, `bounds`, `response`, `association`, `mixture`: a claim of that kind;
/// * `none`: no claim (a search, an assessment, a plan, a recomputation bundle, a check);
/// * `forwarded`: the kind a caller states, each caller listed under its own form;
/// * `sealed`: decided per study at lowering from its identification; the sealed claim of
///   an executed result is checked against it by the conformance suite;
/// * `derived:K,...`: chosen among exactly the kinds listed, by the reading or target.
const ROUTES: &[(&str, &str, &str, &str)] = &[
    ("analysis/attached_decision.rs", "lower_parent", "TerminalSpec", "forwarded"),
    ("analysis/input_decision_programs.rs", "compile_inverse_on_source", "TerminalSpec", "point"),
    (
        "analysis/input_decision_programs.rs",
        "compile_observational_scenarios",
        "TerminalSpec",
        "point",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_transported_decision",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_bound_transported_decision",
        "TerminalSpec",
        "decision",
    ),
    ("analysis/joint_law_propagation.rs", "compile_joint_law_propagation", "TerminalSpec", "none"),
    (
        "analysis/typed_transported_mechanism.rs",
        "TypedTransportedComposition::compile_contrast",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/typed_transported_mechanism.rs",
        "TypedTransportedComposition::compile_contrast_uncertainty",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/typed_transported_mechanism.rs",
        "TypedTransportedComposition::compile_interval",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/typed_transported_mechanism.rs",
        "compile_typed_mechanism_fit",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/typed_transported_mechanism.rs",
        "compile_typed_mechanism_refit",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/typed_transported_mechanism.rs",
        "compile_typed_mechanism_transport",
        "TerminalSpec",
        "none",
    ),
    ("analysis/inverse_outcome.rs", "compile_inverse_outcome", "TerminalSpec", "point"),
    ("analysis/supplied_terminal.rs", "lower_family_graph", "TerminalSpec", "none"),
    ("analysis/supplied_terminal.rs", "lower_entry", "TerminalSpec", "derived:Mixture,Point"),
    (
        "analysis/bridge_transport_decision.rs",
        "CompiledAssessedBridgePosteriorDecision::compile",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/bridge_transport_decision.rs",
        "CompiledAssessedBridgeRobustDecision::compile",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/bridge_transport_decision.rs",
        "CompiledAssessedBridgeTransportDecision::compile",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/bridge_transport_decision.rs",
        "CompiledBridgeTransportDecision::compile",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/bridge_transport_premise_assessment.rs",
        "CompiledBridgeTransportPremiseAssessment::compile",
        "ClaimDemand",
        "none",
    ),
    (
        "analysis/claim_decision_programs.rs",
        "compile_contract_decision",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/claim_decision_programs.rs",
        "compile_declared_law_decision",
        "TerminalSpec",
        "decision",
    ),
    ("analysis/claim_decision_programs.rs", "compile_decision_functional", "TerminalSpec", "point"),
    (
        "analysis/claim_decision_programs.rs",
        "compile_identified_set_decision",
        "TerminalSpec",
        "bounds",
    ),
    (
        "analysis/claim_decision_programs.rs",
        "compile_supplied_claim_decision",
        "TerminalSpec",
        "decision",
    ),
    ("analysis/compiled_adaptive_interval.rs", "lower", "MeasuredIntervalProgram", "point"),
    ("analysis/compiled_choice_interval.rs", "lower", "MeasuredIntervalProgram", "point"),
    ("analysis/compiled_cohort_interval.rs", "lower", "MeasuredIntervalProgram", "point"),
    ("analysis/compiled_count_fitted_interval.rs", "lower", "MeasuredIntervalProgram", "point"),
    ("analysis/compiled_discovered_temporal_transport.rs", "lower", "ClaimDemand", "none"),
    ("analysis/compiled_discovered_transport.rs", "lower", "ClaimDemand", "none"),
    ("analysis/compiled_dose_grid_bias_aware.rs", "lower", "ClaimDemand", "response"),
    ("analysis/compiled_external_feedback.rs", "lower", "PointProgram", "point"),
    ("analysis/compiled_joint_cells_learners.rs", "lower", "ClaimDemand", "point"),
    ("analysis/compiled_native_cohort_fit.rs", "lower_fit", "MeasuredIntervalProgram", "point"),
    (
        "analysis/compiled_measured_interval.rs",
        "MeasuredIntervalProgram::lower",
        "ClaimDemand",
        "forwarded",
    ),
    (
        "analysis/compiled_measurement_transport.rs",
        "CompiledMeasurementTransport::compile",
        "PointProgram",
        "point",
    ),
    (
        "analysis/compiled_measurement_transport.rs",
        "CompiledPooledDifferentialTransport::compile",
        "PointProgram",
        "point",
    ),
    ("analysis/compiled_per_population_discovery.rs", "lower", "ClaimDemand", "none"),
    ("analysis/compiled_point_program.rs", "PointProgram::lower", "ClaimDemand", "forwarded"),
    ("analysis/compiled_smoothed_dose_learners.rs", "lower", "PointProgram", "response"),
    ("analysis/compiled_temporal_interval.rs", "lower", "MeasuredIntervalProgram", "response"),
    ("analysis/compiled_transport_scenarios.rs", "lower", "PointProgram", "mixture"),
    (
        "analysis/compiled_transported_cohort.rs",
        "CompiledTransportedCohort::compile",
        "PointProgram",
        "point",
    ),
    ("analysis/compiled_trial_aipw_learners.rs", "lower", "PointProgram", "point"),
    ("analysis/composition.rs", "compile_bridge_bundle_recomputation", "ClaimDemand", "none"),
    ("analysis/composition_decision_terminal.rs", "compile_decision_bundle", "ClaimDemand", "none"),
    ("analysis/composition_cohort_decision.rs", "lower", "ClaimDemand", "none"),
    ("analysis/composition_integrated_schedule.rs", "lowered", "ClaimDemand", "bounds"),
    ("analysis/joint_sensitivity.rs", "enter_joint_sensitivity", "TerminalSpec", "bounds"),
    ("analysis/longitudinal_joint_sensitivity.rs", "lower", "ClaimDemand", "bounds"),
    ("analysis/pag_identification.rs", "lower_pag", "ClaimDemand", "none"),
    (
        "analysis/composition_sequential_bundle.rs",
        "compile_sequential_reliability_node_bundle",
        "ClaimDemand",
        "none",
    ),
    (
        "analysis/cyclic_action_world_decision.rs",
        "compile_cyclic_action_world_decision_encoded",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/cyclic_posterior_action_decision.rs",
        "compile_cyclic_posterior_action_decision_checked",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/cyclic_target_feedback_decision.rs",
        "compile_cyclic_target_feedback_decision",
        "ClaimDemand",
        "decision",
    ),
    ("analysis/descriptive_programs.rs", "lower", "ClaimDemand", "association"),
    (
        "analysis/design_planning_programs.rs",
        "compile_choice_study_ranking",
        "TerminalSpec",
        "point",
    ),
    (
        "analysis/decision_reliability_programs.rs",
        "compile_decision_reliability_assessment",
        "TerminalSpec",
        "point",
    ),
    (
        "analysis/decision_reliability_programs.rs",
        "compile_decision_reliability_derivation",
        "TerminalSpec",
        "point",
    ),
    (
        "analysis/decision_reliability_programs.rs",
        "compile_producer_carrier_assessment",
        "TerminalSpec",
        "point",
    ),
    (
        "analysis/decision_reliability_programs.rs",
        "compile_producer_carrier_derivation",
        "TerminalSpec",
        "point",
    ),
    ("analysis/design_planning_programs.rs", "compile_design_ranking", "TerminalSpec", "none"),
    (
        "analysis/design_planning_programs.rs",
        "compile_identification_repair",
        "TerminalSpec",
        "none",
    ),
    ("analysis/design_planning_programs.rs", "compile_study_addition_plan", "TerminalSpec", "none"),
    (
        "analysis/design_planning_programs.rs",
        "compile_z_transport_evidence_plan",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/design_planning_programs.rs",
        "compile_z_transport_failure_snapshot",
        "TerminalSpec",
        "none",
    ),
    ("analysis/design_planning_programs.rs", "structure_spec", "TerminalSpec", "none"),
    ("analysis/execute/compile_decision_program.rs", "parent_over", "ParentSpec", "none"),
    ("analysis/execute/compile_planning.rs", "lower_planning", "ClaimDemand", "none"),
    ("analysis/execute/compile_preference.rs", "parent_of", "ParentSpec", "decision"),
    ("analysis/execute/compile_robust.rs", "compile", "ParentSpec", "none"),
    (
        "analysis/fitted_dependent_measurement.rs",
        "PreparedMechanismComposition::compile_fitted_dependent_measurement",
        "ClaimDemand",
        "point",
    ),
    ("analysis/graph_imputation_effect_decision.rs", "lower_outer", "ClaimDemand", "decision"),
    (
        "analysis/graph_imputation_effect_decision.rs",
        "lower_paired_outer",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/graph_imputation_kernel_transport_decision.rs",
        "lower_outer",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/graph_imputation_mar_transport_decision.rs",
        "compile_graph_imputation_mar_transport_with_cluster",
        "ClaimDemand",
        "decision",
    ),
    ("analysis/graph_imputation_transport_decision.rs", "lower_outer", "ClaimDemand", "decision"),
    (
        "analysis/input_decision_programs.rs",
        "compile_adaptive_policy_search",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_decision_draws_ranking",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_producer_carrier_ranking",
        "TerminalSpec",
        "decision",
    ),
    ("analysis/input_decision_programs.rs", "compile_evidence_obligations", "TerminalSpec", "none"),
    (
        "analysis/input_decision_programs.rs",
        "compile_finite_action_decision",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_finite_enumeration_baseline",
        "TerminalSpec",
        "decision",
    ),
    ("analysis/input_decision_programs.rs", "compile_input_functional", "TerminalSpec", "point"),
    ("analysis/input_decision_programs.rs", "compile_inverse_query", "TerminalSpec", "decision"),
    (
        "analysis/input_decision_programs.rs",
        "compile_prior_signal_adaptation",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_sensitivity_decision",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/input_decision_programs.rs",
        "compile_supported_input_decision",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/joint_transport_effect_decision.rs",
        "compile_joint_transport_effect_decision_as",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/joint_transport_predictive_decision.rs",
        "compile_joint_transport_predictive_decision_as",
        "ClaimDemand",
        "decision",
    ),
    ("analysis/kernel_programs/mod.rs", "lower", "ClaimDemand", "derived:Bounds,Mixture"),
    ("analysis/lowering/associational.rs", "lower_selected", "ClaimDemand", "association"),
    ("analysis/lowering/categorical_posterior_candidate.rs", "lower", "ClaimDemand", "none"),
    (
        "analysis/lowering/chain.rs",
        "lower_chain_with_decision",
        "ClaimDemand",
        "derived:Associational,Bounds,Point",
    ),
    (
        "analysis/lowering/cyclic.rs",
        "lower_cyclic_family_payloads",
        "ClaimDemand",
        "derived:Bounds,Response",
    ),
    ("analysis/lowering/design_based.rs", "lower", "ClaimDemand", "sealed"),
    ("analysis/lowering/discovery.rs", "lower_search", "ClaimDemand", "point"),
    ("analysis/lowering/discovery_validation.rs", "lower", "ClaimDemand", "none"),
    ("analysis/lowering/events.rs", "lower", "ClaimDemand", "derived:Associational,Response"),
    ("analysis/lowering/graph_falsification.rs", "lower", "ClaimDemand", "none"),
    ("analysis/lowering/graph_imputation.rs", "lower", "ClaimDemand", "point"),
    ("analysis/lowering/graph_posterior.rs", "lower", "ClaimDemand", "derived:Mixture,Response"),
    ("analysis/lowering/joint_panel/design.rs", "lower", "ClaimDemand", "response"),
    (
        "analysis/lowering/joint_panel/experiment.rs",
        "ExperimentOperation::claim",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/lowering/joint_panel/experiment.rs",
        "ExperimentOperation::claim",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/lowering/joint_panel/experiment.rs",
        "ExperimentOperation::claim",
        "ClaimDemand",
        "response",
    ),
    ("analysis/lowering/joint_panel/imputation.rs", "lower", "ClaimDemand", "response"),
    ("analysis/lowering/joint_panel/response.rs", "lower", "ClaimDemand", "response"),
    ("analysis/lowering/joint_panel/search.rs", "lower", "ClaimDemand", "decision"),
    ("analysis/lowering/latent_soft_intervention.rs", "lower", "ClaimDemand", "response"),
    ("analysis/lowering/local_cyclic_callback.rs", "lower", "ClaimDemand", "none"),
    ("analysis/lowering/mnar_fixed_shift.rs", "lower", "ClaimDemand", "none"),
    ("analysis/lowering/model_operation.rs", "lower", "ClaimDemand", "none"),
    ("analysis/lowering/static_effect.rs", "lower", "ClaimDemand", "sealed"),
    ("analysis/lowering/static_response.rs", "lower", "ClaimDemand", "response"),
    ("analysis/lowering/structural.rs", "lower_mediation", "ClaimDemand", "point"),
    ("analysis/lowering/structural.rs", "lower_structural", "ClaimDemand", "point"),
    ("analysis/lowering/temporal.rs", "assemble", "ClaimDemand", "sealed"),
    ("analysis/lowering/transported_path_specific.rs", "lower", "ClaimDemand", "none"),
    (
        "analysis/observation_query.rs",
        "PreparedMechanismComposition::compile_dependent_measured_observation",
        "ClaimDemand",
        "point",
    ),
    (
        "analysis/observation_query.rs",
        "PreparedMechanismComposition::compile_joint_measured_observation",
        "ClaimDemand",
        "point",
    ),
    (
        "analysis/observation_query.rs",
        "lowered_observation",
        "TerminalSpec",
        "derived:Mixture,Point",
    ),
    (
        "analysis/observational_policy.rs",
        "compile_observational_policy_as",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/observational_policy.rs",
        "compile_policy_subsampling_as",
        "ClaimDemand",
        "decision",
    ),
    ("analysis/preference_learning_programs.rs", "compile_model", "TerminalSpec", "association"),
    ("analysis/preference_learning_programs.rs", "compile_set", "TerminalSpec", "bounds"),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_cluster_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_iid_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_moving_block_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_panel_block_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_stratified_cluster_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sampling_assumption_union.rs",
        "compile_stratified_moving_block_sampling_assumption_union",
        "ClaimDemand",
        "bounds",
    ),
    (
        "analysis/sequential_policy_reliability.rs",
        "compile_sequential_policy_reliability_as",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_matched_design_sensitivity",
        "TerminalSpec",
        "bounds",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_supplied_estimate_evalue",
        "TerminalSpec",
        "bounds",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_supplied_omitted_variable_bias",
        "TerminalSpec",
        "bounds",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_supplied_mediation_sensitivity",
        "TerminalSpec",
        "bounds",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_supplied_msm_parameter_sensitivity",
        "TerminalSpec",
        "bounds",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_supplied_prior_sensitivity_target",
        "TerminalSpec",
        "none",
    ),
    (
        "analysis/supplied_sensitivity_programs.rs",
        "compile_supplied_posterior_predictive_target",
        "TerminalSpec",
        "none",
    ),
    ("analysis/supplied_terminal.rs", "lower_over", "ClaimDemand", "forwarded"),
    ("analysis/temporal_linear_prediction.rs", "lower", "ClaimDemand", "association"),
    (
        "analysis/temporal_path_transport.rs",
        "compile_continuous_chain_transport",
        "ClaimDemand",
        "point",
    ),
    ("analysis/temporal_path_transport.rs", "lower", "ClaimDemand", "point"),
    ("analysis/temporal_path_transport.rs", "lower_sampled", "ClaimDemand", "point"),
    ("analysis/tradeoff_decision_programs.rs", "compile_law", "TerminalSpec", "decision"),
    (
        "analysis/tradeoff_decision_programs.rs",
        "compile_tradeoff_structural_decision",
        "TerminalSpec",
        "decision",
    ),
    (
        "analysis/transport_assumption_program.rs",
        "compile_transport_assumption_range",
        "TerminalSpec",
        "bounds",
    ),
    ("analysis/transport_identification.rs", "lower", "ClaimDemand", "none"),
    ("analysis/transport_response_grid.rs", "lower", "PointProgram", "response"),
    (
        "analysis/trial_ipw_predictive_decision.rs",
        "compile_trial_ipw_predictive_decision_as",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/trial_ipw_transport_decision.rs",
        "compile_trial_ipw_transport_decision_as",
        "ClaimDemand",
        "decision",
    ),
    (
        "analysis/z_transport_sensitivity_program.rs",
        "compile_z_transport_mechanism_sensitivity",
        "TerminalSpec",
        "bounds",
    ),
    (
        "counterfactual_id/mod.rs",
        "PreparedCounterfactualId::compile_evaluation",
        "TerminalSpec",
        "point",
    ),
    ("cross_world/mod.rs", "compile_cross_world_effect", "TerminalSpec", "point"),
];

/// One construction that states a claim demand.
#[derive(Clone, Debug)]
struct Construction {
    /// File under `src/`, with `/` separators.
    file: String,
    /// Name of the enclosing function.
    function: String,
    /// The construction form (`ClaimDemand`, `TerminalSpec`, ...).
    form: &'static str,
    /// The demand's expression, whitespace and comments removed.
    kind: String,
    /// A terminal spec's `functional` expression, the same way.
    functional: String,
    /// Program cells named in the enclosing function up to the end of the construction.
    cells: Vec<String>,
}

const fn is_ident(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Whether an attribute list marks an item as compiled only for tests.
fn test_only(attributes: &[syn::Attribute]) -> bool {
    attributes.iter().any(|attribute| {
        let syn::Meta::List(list) = &attribute.meta else { return false };
        if !list.path.is_ident("cfg") {
            return false;
        }
        let condition = squeeze(&list.tokens.to_string());
        condition == "test" || condition.starts_with("all(test,")
    })
}

/// `text` with every whitespace character removed.
fn squeeze(text: &str) -> String {
    text.split_whitespace().collect()
}

/// A demand expression as source text, whitespace removed.
fn render(expression: &syn::Expr) -> String {
    squeeze(&expression.to_token_stream().to_string())
}

/// Walks the production items of a file, naming each construction that states a demand.
struct Collector<'a> {
    file: &'a str,
    /// The enclosing functions, innermost last, each with the program cells named in it so far.
    functions: Vec<(String, BTreeSet<String>)>,
    /// Program cells named outside any function so far.
    loose: BTreeSet<String>,
    out: Vec<Construction>,
}

impl Collector<'_> {
    fn within(
        &mut self,
        name: &syn::Ident,
        attributes: &[syn::Attribute],
        walk: impl FnOnce(&mut Self),
    ) {
        if test_only(attributes) {
            return;
        }
        self.functions.push((name.to_string(), BTreeSet::new()));
        walk(self);
        self.functions.pop();
    }

    fn cells(&mut self) -> &mut BTreeSet<String> {
        self.functions.last_mut().map_or(&mut self.loose, |(_, cells)| cells)
    }
}

impl<'ast> Visit<'ast> for Collector<'_> {
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.within(&node.sig.ident, &node.attrs, |this| visit::visit_item_fn(this, node));
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        self.within(&node.sig.ident, &node.attrs, |this| visit::visit_impl_item_fn(this, node));
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        self.within(&node.sig.ident, &node.attrs, |this| visit::visit_trait_item_fn(this, node));
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if !test_only(&node.attrs) {
            visit::visit_item_mod(self, node);
        }
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if !test_only(&node.attrs) {
            // Several routes in the same file use a method named compile.
            // Retain the owner so their expected publications cannot be exchanged.
            let start = self.out.len();
            visit::visit_item_impl(self, node);
            if let syn::Type::Path(ty) = node.self_ty.as_ref()
                && let Some(owner) = ty.path.segments.last()
            {
                for construction in &mut self.out[start..] {
                    construction.function = format!("{}::{}", owner.ident, construction.function);
                }
            }
        }
    }

    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        if !test_only(&node.attrs) {
            visit::visit_item_const(self, node);
        }
    }

    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if !test_only(&node.attrs) {
            visit::visit_item_static(self, node);
        }
    }

    fn visit_local(&mut self, node: &'ast syn::Local) {
        if !test_only(&node.attrs) {
            visit::visit_local(self, node);
        }
    }

    fn visit_field_value(&mut self, node: &'ast syn::FieldValue) {
        if !test_only(&node.attrs) {
            visit::visit_field_value(self, node);
        }
    }

    fn visit_path(&mut self, node: &'ast syn::Path) {
        let names: Vec<String> = node.segments.iter().map(|s| s.ident.to_string()).collect();
        for pair in names.windows(2) {
            if pair[0] == "ProgramCell" {
                self.cells().insert(pair[1].clone());
            }
        }
        visit::visit_path(self, node);
    }

    fn visit_expr_struct(&mut self, node: &'ast syn::ExprStruct) {
        // Children first, so the cells named inside the literal count as seen at its end.
        visit::visit_expr_struct(self, node);
        let Some(last) = node.path.segments.last() else { return };
        let Some(&(form, field)) = FORMS.iter().find(|(form, _)| last.ident == form) else {
            return;
        };
        let read = |name: &str| {
            node.fields
                .iter()
                .find(|value| matches!(&value.member, syn::Member::Named(id) if id == name))
                .map_or_else(|| "<absent>".to_owned(), |value| render(&value.expr))
        };
        let (function, cells) = self.functions.last().map_or_else(
            || ("<none>".to_owned(), self.loose.clone()),
            |(n, c)| (n.clone(), c.clone()),
        );
        self.out.push(Construction {
            file: self.file.to_owned(),
            function,
            form,
            kind: read(field),
            functional: if form == "TerminalSpec" { read("functional") } else { String::new() },
            cells: cells.into_iter().collect(),
        });
    }
}

/// Every construction stating a claim demand in `text` (the file `file`), outside the items
/// compiled only for tests.
fn constructions(file: &str, text: &str) -> Vec<Construction> {
    let parsed = syn::parse_file(text).unwrap_or_else(|error| panic!("{file}: {error}"));
    if test_only(&parsed.attrs) {
        return Vec::new();
    }
    let mut collector =
        Collector { file, functions: Vec::new(), loose: BTreeSet::new(), out: Vec::new() };
    collector.visit_file(&parsed);
    collector.out
}

fn sources(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            sources(&path, root, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let relative = path.strip_prefix(root).expect("under src");
            let name = relative
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            let text = std::fs::read_to_string(&path).expect("a UTF-8 source file");
            out.push((name, text));
        }
    }
}

fn src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

/// Every construction stating a claim demand in the crate.
fn scan() -> Vec<Construction> {
    let root = src();
    let mut files = Vec::new();
    sources(&root, &root, &mut files);
    // A route's demand is what its production code states: test modules and test files build
    // demands as fixtures and are not routes.
    files
        .iter()
        .filter(|(name, _)| !name.ends_with("tests.rs") && !name.contains("/tests/"))
        .flat_map(|(name, text)| constructions(name, text))
        .collect()
}

/// The publication a demand expression states, in the vocabulary of [`ROUTES`].
fn publication(kind: &str) -> String {
    let kind = kind.replace("antecedent_contract::", "");
    let fixed = kind
        .strip_prefix("Some(")
        .and_then(|rest| rest.strip_suffix(')'))
        .filter(|inner| inner.starts_with("ClaimKind::") && inner[11..].bytes().all(is_ident))
        .unwrap_or(&kind);
    let named = match fixed {
        "ClaimKind::PolicyValue" => Some("decision"),
        "ClaimKind::Point" => Some("point"),
        "ClaimKind::Bounds" => Some("bounds"),
        "ClaimKind::Response" => Some("response"),
        "ClaimKind::Associational" => Some("association"),
        "ClaimKind::Mixture" => Some("mixture"),
        "None" => Some("none"),
        "spec.claim" | "Some(self.claim)" => Some("forwarded"),
        "status.map(claim_kind)" | "Some(cell.claim)" | "Some(kind)" => Some("sealed"),
        _ => None,
    };
    if let Some(named) = named {
        return named.to_owned();
    }
    let mut kinds: Vec<&str> = kind
        .match_indices("ClaimKind::")
        .map(|(at, _)| {
            let rest = &kind[at + 11..];
            &rest[..rest.bytes().position(|b| !is_ident(b)).unwrap_or(rest.len())]
        })
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    format!("derived:{}", kinds.join(","))
}

/// Route families by program cell, read from the generator table (rows `Cell => Family;`).
fn families() -> BTreeMap<String, String> {
    fn rows(stream: proc_macro2::TokenStream, out: &mut BTreeMap<String, String>) {
        use proc_macro2::TokenTree::{Group, Ident, Punct};
        let tokens: Vec<_> = stream.into_iter().collect();
        for window in tokens.windows(5) {
            if let [Ident(cell), Punct(eq), Punct(gt), Ident(family), Punct(end)] = window
                && (eq.as_char(), gt.as_char(), end.as_char()) == ('=', '>', ';')
            {
                out.insert(cell.to_string(), family.to_string());
            }
        }
        for token in tokens {
            if let Group(group) = token {
                rows(group.stream(), out);
            }
        }
    }
    let text = std::fs::read_to_string(src().join("analysis/lowering/program_families.rs"))
        .expect("the program family table");
    let parsed = syn::parse_file(&text).expect("the program family table parses");
    let mut out = BTreeMap::new();
    for item in &parsed.items {
        if let syn::Item::Macro(table) = item {
            rows(table.mac.tokens.clone(), &mut out);
        }
    }
    out
}

type Row = (String, String, String, String);

#[test]
fn every_claim_demand_states_the_kind_its_route_publishes() {
    let mut found: Vec<Row> = scan()
        .into_iter()
        .map(|c| (c.file, c.function, c.form.to_owned(), publication(&c.kind)))
        .collect();
    let mut declared: Vec<Row> = ROUTES
        .iter()
        .map(|&(file, function, form, publishes)| {
            (file.to_owned(), function.to_owned(), form.to_owned(), publishes.to_owned())
        })
        .collect();
    found.sort();
    declared.sort();
    let undeclared: Vec<&Row> = found.iter().filter(|row| !declared.contains(row)).collect();
    let stale: Vec<&Row> = declared.iter().filter(|row| !found.contains(row)).collect();
    assert!(
        undeclared.is_empty() && stale.is_empty() && found.len() == declared.len(),
        "claim demands that state another kind than their route publishes, or routes without a \
         declared publication:\n  in source, not declared: {undeclared:#?}\n  declared, not in \
         source: {stale:#?}"
    );
    assert!(found.len() >= 100, "the scan found only {} demands", found.len());
}

#[test]
fn a_terminal_program_demands_the_kind_its_functional_publishes() {
    let mut wrong = Vec::new();
    for c in scan().into_iter().filter(|c| c.form == "TerminalSpec") {
        let publication = publication(&c.kind);
        let functional = c.functional.rsplit("::").next().unwrap_or("").to_owned();
        let admitted: &[&str] = match functional.as_str() {
            // An identified set is bounds, never a point or a decision value.
            "IdentifiedSet" => &["bounds"],
            // A description of the observed law is never a causal point.
            "Association" => &["association", "bounds"],
            // A search, plan, chain adaptation or obligation list publishes no claim.
            "StructureSearch" | "PropagatedChain" | "InterventionalDistribution" => &["none"],
            "PolicyValue" | "RegimeValue" => &["decision", "point", "forwarded"],
            // A counterfactual or path-specific contrast is a causal point.
            "Counterfactual" | "PathSpecific" => &["point"],
            // The declared-observation route picks its functional per query form (a variable,
            // not a literal), and its claim is a mixture for a posterior reading, else a point.
            "functional" => &["derived:Mixture,Point"],
            _ => &[],
        };
        if !admitted.contains(&publication.as_str())
            || (publication == "bounds"
                && functional != "IdentifiedSet"
                && functional != "Association")
        {
            wrong.push(format!(
                "{}::{}: {} demands {}",
                c.file, c.function, c.functional, publication
            ));
        }
    }
    assert!(wrong.is_empty(), "terminal demands that disagree with their functional: {wrong:#?}");
}

#[test]
fn an_associational_program_never_demands_a_causal_claim() {
    let families = families();
    assert!(families.len() >= 100, "the program family table was not read");
    let mut wrong = Vec::new();
    for c in scan() {
        let associational: Vec<&String> = c
            .cells
            .iter()
            .filter(|cell| families.get(*cell).is_some_and(|f| f == "Associational"))
            .collect();
        if associational.is_empty() {
            continue;
        }
        let publication = publication(&c.kind);
        if !["association", "bounds", "none"].contains(&publication.as_str()) {
            wrong.push(format!(
                "{}::{} ({associational:?}) demands {publication}",
                c.file, c.function
            ));
        }
    }
    assert!(wrong.is_empty(), "associational programs demanding a causal claim: {wrong:#?}");
}

#[test]
fn the_demand_scan_reads_every_construction_form() {
    let text = r#"
pub struct ClaimDemand { kind: Option<ClaimKind> }
impl ClaimDemand { fn kind(&self) {} }
fn signature() -> ClaimDemand { todo!() }
fn accessor(&self) -> &ClaimDemand { todo!() }
fn plain() {
    let a = ClaimDemand { uncertainty: UncertaintyReading::None, kind: Some(ClaimKind::Bounds) };
}
fn shorthand(kind: Option<ClaimKind>) {
    let b = ClaimDemand {
        uncertainty, // a kind: Some(ClaimKind::Point), in a comment
        kind,
    };
}
fn nested() {
    let c = ClaimDemand {
        uncertainty: UncertaintyReading::None,
        kind: Some(match target { Target { kind: Inner::Set, .. } => ClaimKind::Bounds, _ => ClaimKind::Response }),
    };
    let d = lower(TerminalSpec { cell: ProgramCell::Example, plan_id: "a{b,c}", functional: FunctionalKind::Association, claim: None });
}
"#;
    let found = constructions("example.rs", text);
    let summary: Vec<(String, &str, String)> =
        found.iter().map(|c| (c.function.clone(), c.form, publication(&c.kind))).collect();
    assert_eq!(
        summary,
        vec![
            ("plain".to_owned(), "ClaimDemand", "bounds".to_owned()),
            ("shorthand".to_owned(), "ClaimDemand", "derived:".to_owned()),
            ("nested".to_owned(), "ClaimDemand", "derived:Bounds,Response".to_owned()),
            ("nested".to_owned(), "TerminalSpec", "none".to_owned()),
        ]
    );
    assert_eq!(found[3].functional, "FunctionalKind::Association");
    assert_eq!(found[3].cells, vec!["Example".to_owned()]);
    // A demand edited to another kind is another publication.
    assert_eq!(publication("Some(ClaimKind::Point)"), "point");
    assert_eq!(publication("Some(antecedent_contract::ClaimKind::PolicyValue)"), "decision");
    assert_eq!(publication("ClaimKind::Mixture"), "mixture");
}
