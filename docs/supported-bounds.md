# Supported input bounds

This page lists the hard input limits of the bounded routes: the largest draw count, table,
grid or byte size each accepts before it refuses. In the [table](#bounds-by-record), each row
is one bound: the capability record it belongs to, the bound's name, its integer value, and
the source file that enforces it.

These limits belong to the exact implementation and record shown. They bound the
listed input or default consumer scope; they do not authorize inference or
calibration. Python preflight limits can be stricter than the native API. A caller
can supply a separate execution/search budget where the API explicitly allows it;
a default budget is not a universal hard cap. Semantic-only policies do not acquire
a coordinate limit from an unrelated distribution artifact. Each value in the
generated table is the integer `bounds` entry of that record in
`assurance/support/capability_records.toml`. `contract/limits.toml` names the implementation place, the
source guard, the original refusal path and an original executing fixture for that
family. A fixture entry is not a claim that every listed cap was independently
stress-tested.

The shared-scenario covariance artifact has no fixed column-count cap; stored row
bytes bound its table width. The transported-additive artifact has no fixed
covariate-count cap; its byte and support-point limits still apply. These resource
limits do not widen either route's scientific or inference claims.

Some consumer limits are not global limits on the corresponding in-memory operation.
The shared-scenario covariance artifact reader permits at most 64 scenarios and defaults
to 2,000 bootstrap replicates; its consumer limits can lower the replicate bound or set
another bound where the API permits it. The scientific-interface artifact reader defaults
to 256 produced and 256 consumed ports, and 1,024 set items per port; callers can provide
different intake limits. These limits do not cap construction of an in-memory interface.

Measured inference adds exact protocol restrictions to these general native
input limits. A native maximum does not mean its entire range was measured:
for example, nested Fisher uses 1000..4000 observations, the fixed-prior nested
Bayesian adapter uses 2000..8000 and original graph labels at most 256 UTF-8
bytes, direct balanced studentized temporal response uses 75..200 units, and
whole-row BCa uses 1000..4000 observations with B2000. Current method/prior/
functional records are required separately for every reported scalar. See the
[population and uncertainty guide](population-time-uncertainty.md) for all
protocol checks; underlying engine bounds do not confer measured authority.

## Bounds by record

The table between the markers below is generated from the records. Prose outside those markers is not read.

<!-- generated:supported-bounds:begin -->
| Record | Bound | Value | Implementation |
| --- | --- | ---: | --- |
| propagation_chain.joint_distribution_moments | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.joint_distribution_moments | max_coordinates | 1024 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| structural.shared_scenario_covariance | max_table_rows | 10000 | `crates/antecedent-io/src/scenario_covariance_artifact.rs` |
| structural.declared_scenario_covariance | max_table_rows | 10000 | `crates/antecedent-io/src/scenario_covariance_artifact.rs` |
| structural.joint_bayesian_transport | max_draws | 100000 | `crates/antecedent-estimate/src/joint_bayesian_transport.rs` |
| structural.joint_bayesian_transport | max_model_parameters | 256 | `crates/antecedent-estimate/src/joint_bayesian_transport.rs` |
| structural.nested_markov_posterior | max_observed | 6 | `crates/antecedent-estimate/src/nested_markov_binary.rs` |
| discovery.binary_nested_markov_pilot | max_observed | 6 | `crates/antecedent-estimate/src/nested_markov_binary.rs` |
| structural.nested_markov_posterior | max_iterations | 1000000 | `crates/antecedent-estimate/src/nested_markov_binary.rs` |
| discovery.binary_nested_markov_pilot | max_iterations | 1000000 | `crates/antecedent-estimate/src/nested_markov_binary.rs` |
| temporal.temporal_dependent_interval | max_replicates | 2000 | `crates/antecedent-estimate/src/temporal_dependent_interval.rs` |
| temporal.temporal_dependent_interval | max_units | 100000 | `crates/antecedent-estimate/src/temporal_dependent_interval.rs` |
| temporal.temporal_uncertain_initial_state | max_initial_states | 64 | `crates/antecedent-estimate/src/temporal_initial_state.rs` |
| temporal.temporal_uncertain_initial_state | max_horizon | 2 | `crates/antecedent-io/src/temporal_initial_state_artifact.rs` |
| temporal.new_period_refresh | max_horizon | 2 | `crates/antecedent-estimate/src/temporal_refresh.rs` |
| temporal.general_temporal_counterfactual | max_horizon | 2 | `crates/antecedent-counterfactual/src/temporal_cross_world.rs` |
| temporal.temporal_fixed_population | max_horizon | 2 | `crates/antecedent-counterfactual/src/temporal_cross_world.rs` |
| temporal.general_temporal_counterfactual | max_units | 100000 | `crates/antecedent-counterfactual/src/temporal_cross_world.rs` |
| temporal.temporal_fixed_population | max_units | 100000 | `crates/antecedent-counterfactual/src/temporal_cross_world.rs` |
| structural.sampled_observation_recovery | max_rows | 1000000 | `crates/antecedent-estimate/src/recovery_sampled.rs` |
| structural.measured_sampled_observation_recovery | max_rows | 1000000 | `crates/antecedent-estimate/src/recovery_sampled.rs` |
| structural.sampled_observation_recovery | max_binary_variables | 6 | `crates/antecedent-estimate/src/recovery_sampled.rs` |
| structural.measured_sampled_observation_recovery | max_binary_variables | 6 | `crates/antecedent-estimate/src/recovery_sampled.rs` |
| propagation_chain.aligned_draw_moments | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.posterior_interval_aligned_draws | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.aligned_draw_moments | max_coordinates | 1024 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.posterior_interval_aligned_draws | max_coordinates | 1024 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.aligned_draw_moments | max_payload_bytes | 16777216 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.posterior_interval_aligned_draws | max_payload_bytes | 16777216 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.mapped_posterior_transfer | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.mapped_posterior_transfer | max_coordinates | 1024 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.mapped_posterior_transfer | max_payload_bytes | 16777216 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| temporal.effect_constancy_test | max_partitions | 1024 | `crates/antecedent-estimate/src/effect_constancy.rs` |
| propagation_chain.contract_law_decision | max_actions | 1024 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.contract_attached_decision | max_actions | 1024 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.contract_law_decision | max_inputs | 256 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.contract_attached_decision | max_inputs | 256 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.contract_law_decision | max_utility_depth | 64 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.contract_attached_decision | max_utility_depth | 64 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.decision_functional_value | max_actions | 1024 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.decision_functional_value | max_inputs | 256 | `crates/antecedent-design/src/decision_contract.rs` |
| propagation_chain.decision_functional_value | max_utility_depth | 64 | `crates/antecedent-design/src/decision_contract.rs` |
| planning.evidence_obligations | max_coordinates | 1024 | `crates/antecedent-contract/src/evidence_obligation.rs` |
| planning.identification_repair | max_operations | 100000 | `crates/antecedent-design/src/repair.rs` |
| planning.z_transport_evidence_planning | max_operations | 100000 | `crates/antecedent-design/src/repair.rs` |
| planning.identification_repair | max_memory_bytes | 268435456 | `crates/antecedent-design/src/repair.rs` |
| planning.z_transport_evidence_planning | max_memory_bytes | 268435456 | `crates/antecedent-design/src/repair.rs` |
| design_based.vector_treatment_fit | max_treatments | 64 | `crates/antecedent-estimate/src/vector_treatment.rs` |
| design_based.categorical_treatment_declared | hc_replay_row_cap | 4096 | `crates/antecedent-io/src/categorical_treatment_artifact.rs` |
| propagation_chain.recalculation_selective | max_external_branches | 8 | `crates/antecedent-core/src/recalc.rs` |
| recalculation.receipt | max_bytes | 262144 | `crates/antecedent-io-core/src/recalc_receipt_artifact.rs` |
| recalculation.receipt | max_stages | 64 | `crates/antecedent-io-core/src/recalc_receipt_artifact.rs` |
| propagation_chain.bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.bridge_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cyclic_posterior_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cyclic_posterior_node_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.trial_ipw_node_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.graph_imputation_transport_node_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.joint_transport_effect_node_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.joint_transport_predictive_node_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.trial_ipw_predictive_node_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cyclic_target_feedback_node_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.graph_imputation_predictive_node_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.assessed_bridge_posterior_node_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.sequential_policy_reliability_node_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.posterior_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cohort_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.counterfactual_transport_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.ledger_pooled_decision_bundle_recomputation | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| structural.compact_model_refit | max_nodes | 1024 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.bridge_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cyclic_posterior_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cyclic_posterior_node_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.trial_ipw_node_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.graph_imputation_transport_node_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.joint_transport_effect_node_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.joint_transport_predictive_node_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.trial_ipw_predictive_node_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cyclic_target_feedback_node_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.graph_imputation_predictive_node_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.assessed_bridge_posterior_node_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.sequential_policy_reliability_node_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.posterior_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.cohort_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.counterfactual_transport_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| propagation_chain.ledger_pooled_decision_bundle_recomputation | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| structural.compact_model_refit | max_edges | 8192 | `crates/antecedent-design/src/composition_bundle/vocabulary.rs` |
| structural.scenario_invariance_report | max_scenarios | 64 | `crates/antecedent-estimate/src/scenario_covariance.rs` |
| structural.transported_path_specific | max_mechanisms | 256 | `crates/antecedent-io-core/src/transported_counterfactual_artifact.rs` |
| structural.transported_path_specific | max_support_points | 65536 | `crates/antecedent-io-core/src/transported_counterfactual_artifact.rs` |
| structural.transported_path_specific | max_declarations | 256 | `crates/antecedent-io-core/src/transported_counterfactual_artifact.rs` |
| structural.transported_path_specific | max_artifact_bytes | 67108864 | `python/src/transported_counterfactual_api.rs` |
| structural.learned_joint_transport | max_draws | 100000 | `crates/antecedent-estimate/src/joint_bayesian_transport.rs` |
| structural.learned_joint_transport | max_model_parameters | 256 | `crates/antecedent-estimate/src/joint_bayesian_transport.rs` |
| structural.learned_joint_transport | max_basis_degree | 6 | `crates/antecedent-learn/src/bayesian_basis_regression.rs` |
| propagation_chain.mechanism_discrepancy_diagnostic | max_bytes | 16777216 | `crates/antecedent-io/src/mechanism_discrepancy_artifact.rs` |
| design_based.msm_bounds_estimate | max_strata | 1048576 | `crates/antecedent-validate/src/msm_sensitivity.rs` |
| design_based.msm_bounds_estimate | max_empirical_strata | 4096 | `python/antecedent/msm_sensitivity.py` |
| design_based.msm_bounds_estimate | max_grid_points | 8192 | `crates/antecedent-validate/src/msm_sensitivity.rs` |
| propagation_chain.recalculation_frozen_scores_artifact | max_bytes | 134217728 | `crates/antecedent-io-core/src/frozen_scores_artifact.rs` |
| propagation_chain.recalculation_frozen_scores_artifact | max_rows | 2097152 | `crates/antecedent-io-core/src/frozen_scores_artifact.rs` |
| recalculation.operation_inventory | max_external_branches | 8 | `crates/antecedent-core/src/recalc.rs` |
| propagation_chain.recalculation_adjusted | input_bytes_per_value | 8 | `python/src/recalc_bounds.rs` |
| propagation_chain.recalculation_adjusted | max_json_bytes | 1048576 | `python/src/recalc_api.rs` |
| propagation_chain.recalculation_doubly_robust | input_bytes_per_value | 8 | `python/src/recalc_bounds.rs` |
| propagation_chain.recalculation_doubly_robust | max_json_bytes | 1048576 | `python/src/recalc_api.rs` |
| structural.nested_markov_fisher_interval | max_observed | 6 | `crates/antecedent-estimate/src/nested_markov_binary.rs` |
| structural.nested_markov_fisher_interval | max_iterations | 1000000 | `crates/antecedent-estimate/src/nested_markov_binary.rs` |
| propagation_chain.recalculation_static_response | max_factor_cells | 1000000 | `python/src/recalc_static_api.rs` |
| propagation_chain.recalculation_static_response | min_support_points | 2 | `crates/antecedent/src/analysis/recalc_static.rs` |
| propagation_chain.recalculation_design_specific | input_bytes_per_value | 8 | `python/src/recalc_bounds.rs` |
| propagation_chain.recalculation_bayesian | min_draws | 2 | `crates/antecedent/src/analysis/recalc_bayesian.rs` |
| propagation_chain.recalculation_temporal | history_values_per_window | 6 | `python/src/recalc_temporal_api.rs` |
| propagation_chain.recalculation_temporal | max_source_support_rows | 4096 | `crates/antecedent/src/analysis/recalc_temporal.rs` |
| composition.native_authority | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| composition.native_authority | max_coordinates | 1024 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.rollout_state_consumption | max_artifact_bytes | 33554432 | `crates/antecedent-design/src/rollout_artifact.rs` |
| propagation_chain.rollout_state_consumption | max_states | 65536 | `crates/antecedent-design/src/rollout_artifact.rs` |
| propagation_chain.rollout_state_consumption | max_quantities | 1024 | `crates/antecedent-design/src/rollout_artifact.rs` |
| propagation_chain.rollout_state_consumption | max_actions | 65536 | `crates/antecedent-design/src/rollout_artifact.rs` |
| propagation_chain.rollout_state_consumption | max_utility_cells | 4194304 | `crates/antecedent-design/src/rollout_artifact.rs` |
| recalculation.external_callback | input_bytes_per_value | 8 | `python/src/recalc_bounds.rs` |
| recalculation.external_callback | max_branches | 8 | `crates/antecedent-core/src/recalc.rs` |
| recalculation.external_callback | max_attempts | 256 | `crates/antecedent/src/analysis/recalc_external.rs` |
| recalculation.external_callback | max_artifact_bytes | 6291456 | `crates/antecedent-io-core/src/external_callback_artifact.rs` |
| recalculation.external_callback | max_response_bytes | 1048576 | `python/src/recalc_external_api.rs` |
| temporal.effect_constancy_consumers | max_partitions | 1024 | `crates/antecedent-estimate/src/effect_constancy.rs` |
| temporal.effect_constancy_consumers | max_utility_depth | 64 | `crates/antecedent/src/analysis/effect_constancy_consumers.rs` |
| temporal.effect_constancy_consumers | max_artifact_bytes | 67108864 | `python/src/effect_constancy_review_api.rs` |
| temporal.effect_constancy_consumers | max_prior_artifact_bytes | 16777216 | `python/src/effect_constancy_review_api.rs` |
| design_based.proposal_arrival | max_artifact_bytes | 33554432 | `crates/antecedent/src/analysis/proposal_arrival.rs` |
| design_based.proposal_arrival | max_laws | 64 | `python/src/proposal_arrival_api.rs` |
| design_based.proposal_arrival | max_cells_per_law | 65536 | `python/src/proposal_arrival_api.rs` |
| design_based.proposal_arrival | max_variables | 12 | `python/src/proposal_arrival_api.rs` |
| design_based.proposal_arrival | default_evaluation_operations | 100000 | `python/antecedent/proposal_arrival.py` |
| design_based.proposal_arrival | default_evaluation_depth | 128 | `python/antecedent/proposal_arrival.py` |
| design_based.proposal_arrival | max_evaluation_depth | 256 | `crates/antecedent/src/analysis/proposal_arrival.rs` |
| propagation_chain.recalculation_composite | max_native_variables | 12 | `python/src/recalc_composite_api.rs` |
| propagation_chain.recalculation_composite | input_bytes_per_value | 8 | `python/src/recalc_bounds.rs` |
| propagation_chain.recalculation_composite | external_branches | 2 | `crates/antecedent/src/analysis/recalc_composite.rs` |
| propagation_chain.recalculation_composite | utility_depth_exclusive | 64 | `crates/antecedent/src/analysis/recalc_composite.rs` |
| propagation_chain.source_evidence_resolution | max_artifact_bytes | 16777216 | `crates/antecedent-design/src/source_evidence.rs` |
| propagation_chain.source_evidence_resolution | max_logical_bytes | 16777216 | `crates/antecedent-design/src/source_evidence.rs` |
| propagation_chain.source_evidence_resolution | max_projection_bytes | 1048576 | `crates/antecedent-design/src/source_evidence.rs` |
| propagation_chain.source_evidence_resolution | max_actions | 4096 | `crates/antecedent-design/src/source_evidence.rs` |
| composition.source_projection | max_artifact_bytes | 18874368 | `crates/antecedent-design/src/source_projection_artifact.rs` |
| composition.source_lineage | max_functional_artifact_bytes | 16777216 | `crates/antecedent-design/src/functional_source.rs` |
| sensitivity.source_lineage | max_artifact_bytes | 16777216 | `crates/antecedent/src/analysis/sensitivity_source.rs` |
| planning.conditional_study_ranking | max_name_bytes | 256 | `crates/antecedent/src/analysis/conditional_study_ranking.rs` |
| planning.conditional_study_ranking | max_artifact_bytes | 4194304 | `crates/antecedent/src/analysis/conditional_study_ranking.rs` |
| planning.conditional_study_ranking | max_policy_json_bytes | 262144 | `python/src/recalc_composite_api.rs` |
| composition.source_projection | max_action_id_bytes | 256 | `crates/antecedent-design/src/source_projection_artifact.rs` |
| design_based.msm_bounds_estimate | max_sample_rows | 1000000 | `python/antecedent/msm_sensitivity.py` |
| design_based.msm_bounds_estimate | max_outcomes_per_arm | 256 | `python/antecedent/msm_sensitivity.py` |
| propagation_chain.contract_law_decision | max_effect_unit_bytes | 256 | `crates/antecedent/src/analysis/decision_result/static_effect.rs` |
| propagation_chain.contract_attached_decision | max_effect_unit_bytes | 256 | `crates/antecedent/src/analysis/decision_result/static_effect.rs` |
| inference.measured_scalar | max_bytes | 67108864 | `crates/antecedent-io/src/measured_inference.rs` |
| design_based.counterfactual_transport_identification | max_observed | 31 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_observed | 31 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_identification | max_worlds | 6 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_worlds | 6 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_identification | max_atoms | 16 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_atoms | 16 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_identification | max_sources | 4 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_sources | 4 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_identification | max_regimes | 64 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_regimes | 64 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_identification | max_operations | 400000 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_operations | 400000 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_identification | max_depth | 256 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| design_based.counterfactual_transport_evaluation | max_depth | 256 | `crates/antecedent-identify/src/sid/counterfactual_transport.rs` |
| structural.sampled_counterfactual_transport | max_tables | 64 | `crates/antecedent-estimate/src/counterfactual_transport_sampled.rs` |
| structural.sampled_counterfactual_transport | max_table_cells | 65536 | `crates/antecedent-estimate/src/counterfactual_transport_sampled.rs` |
| structural.sampled_counterfactual_transport | max_envelope_evaluations | 65536 | `crates/antecedent-estimate/src/counterfactual_transport_sampled.rs` |
| structural.mechanism_composition_acyclic_joint_model | max_mechanisms | 1024 | `crates/antecedent-model/src/compose/descriptor.rs` |
| structural.mechanism_composition_acyclic_joint_model | max_parents_per_mechanism | 256 | `crates/antecedent-model/src/compose/descriptor.rs` |
| structural.mechanism_composition_acyclic_joint_model | max_latents | 256 | `crates/antecedent-model/src/compose/descriptor.rs` |
| structural.mechanism_composition_acyclic_joint_model | max_finite_states | 1048576 | `crates/antecedent-model/src/compose/descriptor.rs` |
| structural.mechanism_composition_acyclic_joint_model | max_sample_cells | 67108864 | `crates/antecedent-model/src/compose.rs` |
| propagation_chain.classical_measurement_error | max_rows | 67108864 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.classical_measurement_error | max_covariates | 64 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.repeated_measurement_error | max_rows | 67108864 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.repeated_measurement_error | max_covariates | 64 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.external_latent_posterior_measurement | max_rows | 67108864 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.external_latent_posterior_measurement | max_covariates | 64 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.probabilistic_categorical_measurement | max_categories | 16 | `crates/antecedent-stats/src/measurement_error.rs` |
| propagation_chain.external_latent_posterior_measurement | max_imputations | 10000 | `crates/antecedent-io-core/src/measurement_model_wire.rs` |
| structural.pooled_differential_transport | max_artifact_bytes | 8388608 | `crates/antecedent-io-core/src/measurement_model_wire.rs` |
| propagation_chain.bridge_interval_threshold | max_assumptions | 64 | `crates/antecedent-contract/src/bridge/contract.rs` |
| propagation_chain.trial_bridge_percentile_interval | max_assumptions | 64 | `crates/antecedent-contract/src/bridge/contract.rs` |
| propagation_chain.posterior_affine_bridge | max_assumptions | 64 | `crates/antecedent-contract/src/bridge/contract.rs` |
| propagation_chain.joint_outcome_bridge | max_assumptions | 64 | `crates/antecedent-contract/src/bridge/contract.rs` |
| propagation_chain.sampling_distribution_bridge | max_assumptions | 64 | `crates/antecedent-contract/src/bridge/contract.rs` |
| propagation_chain.bridge_interval_threshold | max_validation_trials | 4096 | `crates/antecedent-contract/src/bridge/mapping.rs` |
| propagation_chain.trial_bridge_percentile_interval | max_validation_trials | 4096 | `crates/antecedent-contract/src/bridge/mapping.rs` |
| propagation_chain.posterior_affine_bridge | max_validation_trials | 4096 | `crates/antecedent-contract/src/bridge/mapping.rs` |
| propagation_chain.joint_outcome_bridge | max_validation_trials | 4096 | `crates/antecedent-contract/src/bridge/mapping.rs` |
| propagation_chain.sampling_distribution_bridge | max_validation_trials | 4096 | `crates/antecedent-contract/src/bridge/mapping.rs` |
| propagation_chain.bridge_interval_threshold | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.trial_bridge_percentile_interval | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.posterior_affine_bridge | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.joint_outcome_bridge | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| propagation_chain.sampling_distribution_bridge | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| structural.sequential_policy_evaluation | max_states | 4096 | `crates/antecedent-design/src/sequential_evaluation.rs` |
| structural.sequential_policy_evaluation | max_actions | 1024 | `crates/antecedent-design/src/sequential_evaluation.rs` |
| structural.sequential_policy_evaluation | max_horizon | 1024 | `crates/antecedent-design/src/sequential_evaluation.rs` |
| structural.sequential_policy_evaluation | max_policy_entries | 65536 | `crates/antecedent-design/src/sequential_evaluation.rs` |
| structural.sequential_policy_evaluation | max_logged_trajectories | 150000 | `crates/antecedent-design/src/sequential_evaluation.rs` |
| structural.sequential_policy_evaluation | max_rollouts | 10000000 | `crates/antecedent-design/src/sequential_evaluation.rs` |
| design_based.predictive_proper_scores | max_cases | 16777216 | `crates/antecedent-validate/src/predictive_assessment/law.rs` |
| design_based.predictive_proper_scores | max_predictors | 1024 | `crates/antecedent-validate/src/predictive_assessment/law.rs` |
| design_based.predictive_proper_scores | max_law_atoms | 1048576 | `crates/antecedent-validate/src/predictive_assessment/law.rs` |
| design_based.predictive_proper_scores | max_joint_dimension | 1024 | `crates/antecedent-validate/src/predictive_assessment/law.rs` |
| composition_verification.claim_revalidation | max_nodes | 512 | `crates/antecedent-contract/src/composition_verification/graph.rs` |
| propagation_chain.joint_law_dependence_envelope | max_marginal_atoms | 100000 | `crates/antecedent-stats/src/joint_law.rs` |
| propagation_chain.joint_law_dependence_envelope | max_lattice_checks | 4000000 | `crates/antecedent-stats/src/joint_law.rs` |
| propagation_chain.joint_law_linear_moments | max_terms | 256 | `crates/antecedent-stats/src/joint_law.rs` |
| propagation_chain.joint_law_aligned_functional | max_draws | 100000 | `crates/antecedent-io-core/src/distribution_artifact.rs` |
| structural.cross_world_finite_execution | max_variables | 4096 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| temporal.cross_world_finite_scm_resume | max_variables | 4096 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| structural.cross_world_finite_execution | max_worlds | 256 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| temporal.cross_world_finite_scm_resume | max_worlds | 256 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| structural.cross_world_finite_execution | max_units | 4000000 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| temporal.cross_world_finite_scm_resume | max_units | 4000000 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| structural.cross_world_finite_execution | max_enumerated_joint_exogenous_states | 65536 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| temporal.cross_world_finite_scm_resume | max_enumerated_joint_exogenous_states | 65536 | `crates/antecedent-counterfactual/src/selective/finite_scm.rs` |
| structural.cross_world_finite_execution | max_elimination_table_entries | 4194304 | `crates/antecedent-counterfactual/src/selective/factorized.rs` |
| temporal.cross_world_finite_scm_resume | max_elimination_table_entries | 4194304 | `crates/antecedent-counterfactual/src/selective/factorized.rs` |
| structural.cross_world_finite_execution | max_elimination_variables | 8192 | `crates/antecedent-counterfactual/src/selective/factorized.rs` |
| temporal.cross_world_finite_scm_resume | max_elimination_variables | 8192 | `crates/antecedent-counterfactual/src/selective/factorized.rs` |
| structural.cross_world_finite_execution | max_elimination_work | 4294967296 | `crates/antecedent-counterfactual/src/selective/factorized.rs` |
| temporal.cross_world_finite_scm_resume | max_elimination_work | 4294967296 | `crates/antecedent-counterfactual/src/selective/factorized.rs` |
| propagation_chain.provider_callback_law_posterior_protocol | max_dependencies | 1024 | `crates/antecedent-contract/src/callback_protocol/declaration.rs` |
| propagation_chain.provider_callback_law_posterior_protocol | max_inputs | 256 | `crates/antecedent-contract/src/callback_protocol/declaration.rs` |
| propagation_chain.provider_callback_law_posterior_protocol | max_draws | 1000000 | `crates/antecedent-contract/src/callback_protocol/query.rs` |
| propagation_chain.provider_callback_law_posterior_protocol | max_points | 65536 | `crates/antecedent-contract/src/callback_protocol/query.rs` |
| discovery.selective_reuse | max_portable_receipts | 250000 | `crates/antecedent-discovery/src/selective/store.rs` |
| discovery.selective_reuse | max_structure_items | 65536 | `crates/antecedent-io-core/src/selective_discovery_artifact.rs` |
| propagation_chain.adaptive_procedure_law | max_units | 65535 | `crates/antecedent-stats/src/adaptive_inference/procedure_contract.rs` |
| propagation_chain.adaptive_ordered_p_value | max_inversion_laws | 4096 | `crates/antecedent-stats/src/adaptive_inference/procedure_uncertainty.rs` |
| propagation_chain.adaptive_weighting_simulation | max_replications | 1000000 | `crates/antecedent-stats/src/adaptive_inference/procedure_simulation.rs` |
| propagation_chain.adaptive_procedure_law | max_law_states | 1000000 | `crates/antecedent-stats/src/adaptive_inference/procedure_law.rs` |
| propagation_chain.adaptive_procedure_law | max_law_work | 60000000 | `crates/antecedent-stats/src/adaptive_inference/procedure_law.rs` |
| propagation_chain.adaptive_weighting_simulation | max_simulation_work | 4000000000 | `crates/antecedent-stats/src/adaptive_inference/capacity.rs` |
| propagation_chain.adaptive_weighting_simulation | max_simulation_memory_bytes | 4294967296 | `crates/antecedent-stats/src/adaptive_inference/capacity.rs` |
| propagation_chain.adaptive_repeated_measures | max_units | 65535 | `crates/antecedent-stats/src/adaptive_inference/procedure_contract.rs` |
| propagation_chain.adaptive_repeated_measures | max_batches | 65535 | `crates/antecedent-stats/src/adaptive_inference/procedure_repeated_measures.rs` |
| propagation_chain.adaptive_repeated_measures | max_measurements_per_unit | 32 | `crates/antecedent-stats/src/adaptive_inference/procedure_repeated_measures.rs` |
| propagation_chain.adaptive_repeated_measures | max_unit_lag | 32 | `crates/antecedent-stats/src/adaptive_inference/procedure_repeated_measures.rs` |
| propagation_chain.adaptive_repeated_measures | max_replications | 1000000 | `crates/antecedent-stats/src/adaptive_inference/procedure_simulation.rs` |
| propagation_chain.adaptive_participant_procedure | max_arms | 4 | `crates/antecedent-stats/src/adaptive_inference/procedure_contract.rs` |
| propagation_chain.adaptive_participant_procedure | max_responses_per_participant | 32 | `crates/antecedent-stats/src/adaptive_inference/participant_procedure.rs` |
| propagation_chain.adaptive_participant_procedure | max_looks | 64 | `crates/antecedent-stats/src/adaptive_inference/participant_procedure.rs` |
| propagation_chain.adaptive_participant_procedure | max_units | 65535 | `crates/antecedent-stats/src/adaptive_inference/procedure_contract.rs` |
| propagation_chain.adaptive_participant_procedure | max_outcome_lag | 32 | `crates/antecedent-stats/src/adaptive_inference/procedure_repeated_measures.rs` |
| propagation_chain.adaptive_participant_procedure | max_historical_sources | 16 | `crates/antecedent-stats/src/adaptive_inference/historical_prior.rs` |
| propagation_chain.adaptive_participant_procedure | max_historical_trials | 100000 | `crates/antecedent-stats/src/adaptive_inference/historical_prior.rs` |
| propagation_chain.adaptive_participant_procedure | max_replications | 1000000 | `crates/antecedent-stats/src/adaptive_inference/procedure_simulation.rs` |
| design_based.discovered_class_transport | max_joint_cells | 33554432 | `crates/antecedent/src/analysis/discovered_transport_estimate.rs` |
| structural.discovered_transport_envelope | max_joint_cells | 33554432 | `crates/antecedent/src/analysis/discovered_transport_estimate.rs` |
| temporal.discovered_temporal_class_envelope | max_joint_cells | 33554432 | `crates/antecedent/src/analysis/discovered_transport_estimate.rs` |
| design_based.missing_outcome_departure_sensitivity | max_rows | 67108864 | `crates/antecedent-validate/src/mnar_sensitivity.rs` |
| design_based.missing_outcome_departure_sensitivity | max_covariates | 64 | `crates/antecedent-validate/src/mnar_sensitivity.rs` |
| design_based.missing_outcome_departure_sensitivity | max_grid_points | 4096 | `crates/antecedent-validate/src/mnar_sensitivity.rs` |
| design_based.missing_outcome_departure_sensitivity | max_decisions | 64 | `crates/antecedent-validate/src/mnar_sensitivity.rs` |
| design_based.missing_outcome_departure_sensitivity | max_bootstrap_replicates | 5000 | `crates/antecedent-validate/src/mnar_sensitivity.rs` |
| graph_imputation.graph_imputation | depth_limit | 1 | `crates/antecedent/src/analysis/graph_imputation.rs` |
| graph_imputation.graph_imputation | memory_limit | 26214400 | `crates/antecedent/src/analysis/graph_imputation.rs` |
| propagation_chain.sensitivity_decision | max_utility_nodes | 1024 | `crates/antecedent-io-core/src/sensitivity_artifact.rs` |
| propagation_chain.identified_set_bridge | max_joint_law_dimension | 64 | `crates/antecedent-contract/src/bridge/propagation/joint.rs` |
| propagation_chain.scientific_bridge_claim | max_joint_law_dimension | 64 | `crates/antecedent-contract/src/bridge/propagation/joint.rs` |
| propagation_chain.identified_set_bridge | max_simulation_draws | 100000000 | `crates/antecedent-contract/src/bridge/propagation/joint.rs` |
| propagation_chain.scientific_bridge_claim | max_simulation_draws | 100000000 | `crates/antecedent-contract/src/bridge/propagation/joint.rs` |
| propagation_chain.identified_set_bridge | max_propagation_work | 17179869184 | `crates/antecedent-contract/src/bridge/propagation/joint.rs` |
| propagation_chain.scientific_bridge_claim | max_propagation_work | 17179869184 | `crates/antecedent-contract/src/bridge/propagation/joint.rs` |
| propagation_chain.identified_set_bridge | max_joint_event_variables | 64 | `crates/antecedent-contract/src/joint_event_quantity.rs` |
| propagation_chain.scientific_bridge_claim | max_joint_event_variables | 64 | `crates/antecedent-contract/src/joint_event_quantity.rs` |
| propagation_chain.recalculation_doubly_robust | max_gbt_trees | 10000 | `crates/antecedent-learn/src/spec.rs` |
| propagation_chain.recalculation_doubly_robust | max_gbt_depth | 20 | `crates/antecedent-learn/src/spec.rs` |
| propagation_chain.recalculation_doubly_robust | max_gbt_design_cells | 2147483648 | `crates/antecedent-learn/src/gbt.rs` |
| propagation_chain.sensitivity_decision | max_scenario_node_evaluations | 268435456 | `crates/antecedent-io-core/src/sensitivity_artifact.rs` |
| propagation_chain.composition_verifiers | max_family_covariance_dim | 1024 | `crates/antecedent-io-core/src/analysis_result_artifact/validate.rs` |
| propagation_chain.composition_verifiers | max_response_grid_points | 100000 | `crates/antecedent-io-core/src/contract_section/replay/functional.rs` |
| propagation_chain.joint_scenario_attached_decision | max_scenarios | 256 | `crates/antecedent-design/src/decision_robust_artifact/scenario_carrier.rs` |
| propagation_chain.joint_scenario_attached_decision | max_actions | 256 | `crates/antecedent-design/src/decision_robust_artifact/scenario_carrier.rs` |
| propagation_chain.joint_scenario_attached_decision | max_constraints | 256 | `crates/antecedent-design/src/decision_robust_artifact/scenario_carrier.rs` |
| propagation_chain.joint_scenario_attached_decision | max_source_bytes | 67108864 | `crates/antecedent-design/src/decision_robust_artifact/scenario_carrier.rs` |
| structural.latent_soft_intervention | operation_limit | 41000 | `crates/antecedent/src/analysis/latent_soft_intervention.rs` |
| structural.latent_soft_intervention | depth_limit | 2 | `crates/antecedent/src/analysis/latent_soft_intervention/fit.rs` |
| discovery.learned_rpcmci_discovery | max_bytes | 16777216 | `crates/antecedent/src/analysis/rpcmci_portable.rs` |
| propagation_chain.longitudinal_joint_sensitivity | max_artifact_bytes | 16777216 | `crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs` |
| propagation_chain.integrated_schedule_decision | max_artifact_bytes | 33554432 | `crates/antecedent-design/src/intervention_schedule_decision/artifact.rs` |
| design_based.patient_surrogate_identification | max_patients | 100000 | `crates/antecedent-io-core/src/patient_surrogate.rs` |
| design_based.patient_surrogate_identification | max_artifact_bytes | 16777216 | `crates/antecedent-io-core/src/patient_surrogate.rs` |
| structural.direct_pag_identification | max_artifact_bytes | 16777216 | `crates/antecedent-io-core/src/pag_identification.rs` |
| propagation_chain.sampling_assumption_union | artifact_bytes | 83886080 | `crates/antecedent/src/analysis/sampling_assumption_union.rs` |
| propagation_chain.iid_sampling_assumption_union | artifact_bytes | 83886080 | `crates/antecedent/src/analysis/sampling_assumption_union.rs` |
| propagation_chain.cluster_sampling_assumption_union | artifact_bytes | 83886080 | `crates/antecedent/src/analysis/sampling_assumption_union.rs` |
| propagation_chain.moving_block_sampling_assumption_union | artifact_bytes | 83886080 | `crates/antecedent/src/analysis/sampling_assumption_union.rs` |
<!-- generated:supported-bounds:end -->

The typed native plan/objective ranker preserves its original native scoring scope.
The portable study-artifact `max_candidates` budget applies to signal-provider
study rankings and artifact consumers; it is not a universal limit on original
native plan scoring. No portable-artifact or calibrated EVSI guarantee transfers
to graph-channel entropy, model-gap heuristics, Gram-SE reduction or callable
utilities.

Empirical MSM requires an explicit supplemental sample, bounded by
`sensitivity.marginal_structural_model.max_strata` and
`sensitivity.marginal_structural_model.max_outcomes_per_arm` in the table above.
Both treatment arms must appear in each stratum. These bounds do not validate
sampling uncertainty or certify equality with the original analysis snapshot.
Scalar effect units label the original outcome scale and do not perform a unit
conversion. `inference.measured_scalar.max_bytes` is the original measured
envelope decode/source bound; caller limits may only tighten it.
