//! The graphless routes: every design the compiler lowers without a graph, each a route of one
//! design-based or associational route cell.
//!
//! A row names the route, the route cell of `route_lowerings!` that lowers it, the unit its
//! assignment is over, its key (family, design, method and inference claim) and its run-time
//! thresholds. The route's unit is its key. The selector of each route cell picks the routes a
//! study runs under at lowering, the lowered program carries them, and execution reports only
//! the support it observed; admission checks the route's thresholds. The table
//! `antecedent-io-core/data/graphless_routes.rs` that artifact verification reads, and
//! `assurance/support/generated/graphless_units.toml`, are generated from these rows by
//! `crates/antecedent/tests/matrix_recipes.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    AssignmentDesign, DidSamplingDesign, HistoryMatchQuery, InterferenceQuery,
    LocalPolynomialRatioQuery, LongitudinalRegimeMethod, LongitudinalRegimeQuery,
    LongitudinalScheduleTarget, PanelDidQuery, PolicyValueQuery, RandomizedEffectQuery,
    SequentialContrastQuery, SurvivalFunctional, SurvivalQuery, TemporalAssignment,
    TemporalDesignFunctional, TemporalDesignQuery, TemporalDoseTarget,
};
use antecedent_io::graphless_support::{GraphlessSupportKey, GraphlessThresholds};

use super::{PlanRoute, RouteCell};
use crate::EstimatorId;
use crate::analysis::execute::RouteInput;

/// Generate [`GraphlessRoute`] from its rows: `Name in Cell per "unit" { key: family / design /
/// method / claim, threshold: value, .. }`.
macro_rules! graphless_routes {
    ($(
        $name:ident in $cell:ident per $unit:literal {
            key: $family:literal / $design:literal / $method:literal / $claim:literal
            $(, $field:ident: $value:expr)* $(,)?
        }
    )+) => {
        /// One graphless route the compiler lowers.
        #[doc(hidden)]
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
        #[non_exhaustive]
        pub enum GraphlessRoute {
            $(
                #[doc = concat!("`", $family, ":", $design, ":", $method, ":", $claim, "`.")]
                $name,
            )+
        }

        impl GraphlessRoute {
            /// Every graphless route, in table order.
            pub const ALL: &'static [Self] = &[$(Self::$name,)+];

            /// The route cell that lowers the route.
            pub(crate) const fn cell(self) -> RouteCell {
                match self {
                    $(Self::$name => RouteCell::$cell,)+
                }
            }

            /// The route a plan view names the route's cell by.
            #[must_use]
            pub const fn plan_route(self) -> PlanRoute {
                self.cell().plan_route()
            }

            /// The route's key: its family, design, method and inference claim.
            #[must_use]
            pub const fn key(self) -> GraphlessSupportKey<'static> {
                match self {
                    $(Self::$name => GraphlessSupportKey {
                        family: $family,
                        design: $design,
                        method: $method,
                        inference_claim: $claim,
                    },)+
                }
            }

            /// The run-time thresholds the route's observed support must meet.
            #[must_use]
            pub const fn thresholds(self) -> GraphlessThresholds {
                match self {
                    $(Self::$name => GraphlessThresholds {
                        assignment_unit: $unit,
                        $($field: $value,)*
                        ..GraphlessThresholds::NONE
                    },)+
                }
            }
        }
    };
}

impl GraphlessRoute {
    /// The route's id, as an artifact stores it: its route cell and its key.
    #[must_use]
    pub fn id(self) -> String {
        antecedent_io::graphless_support::route_id(self.plan_route().as_str(), self.key())
    }

    /// The route whose key is `key`, if the compiler lowers one.
    #[must_use]
    pub fn of_key(key: GraphlessSupportKey<'_>) -> Option<Self> {
        Self::ALL.iter().copied().find(|route| route.key() == key)
    }
}

graphless_routes! {
    // InterferenceDag
    InterferenceClusterTotal in InterferenceDag per "cluster" {
        key: "interference" / "cluster_randomization_total"
            / "cluster_total_neyman_welch"
            / "exposure_contrast_pointwise_95_student_interval",
        min_assignment_units_per_arm: 8,
        min_reported_intervals: 1,
    }
    InterferenceSaturation in InterferenceDag per "cluster" {
        key: "interference" / "two_stage_saturation"
            / "saturation_cluster_neyman_welch"
            / "exposure_contrast_pointwise_95_student_interval",
        min_assignment_units_per_arm: 24,
        min_blocks: 2,
        min_block_arm: 8,
        min_reported_intervals: 1,
    }
    InterferenceObservedExposure in InterferenceDag per "cluster" {
        key: "interference" / "observational_known_exposure"
            / "observational_known_exposure_cluster_t"
            / "exposure_contrast_pointwise_95_student_interval",
        min_assignment_units_per_arm: 8,
        min_blocks: 30,
        min_reported_intervals: 1,
        requires_known_density: true,
    }
    InterferenceClusterTotalPosterior in InterferenceDag per "cluster" {
        key: "interference" / "cluster_randomization_total"
            / "cluster_student_reference_posterior"
            / "exposure_contrast_pointwise_95_posterior_quantiles",
        min_assignment_units_per_arm: 9,
        min_reported_intervals: 1,
    }

    // RandomizedEffect
    SwitchbackHtScore in RandomizedEffect per "sequence" {
        key: "randomized_effect" / "switchback"
            / "independent_sequence_ht_score"
            / "pointwise_95_student_interval",
        min_blocks: 30,
        min_action_rows: 30,
        min_reported_intervals: 1,
        min_probability: 0.2,
        requires_balanced_sequences: true,
    }
    BernoulliHtScore in RandomizedEffect per "unit" {
        key: "randomized_effect" / "bernoulli"
            / "independent_action_ht_score"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        min_probability: 0.2,
    }
    BernoulliAncova in RandomizedEffect per "unit" {
        key: "randomized_effect" / "bernoulli" / "ancova_hc0" / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        max_covariates: 2,
        min_probability: 0.2,
    }
    BernoulliFixedCuped in RandomizedEffect per "unit" {
        key: "randomized_effect" / "bernoulli"
            / "fixed_cuped_ht_score"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        min_probability: 0.2,
    }
    BernoulliEstimatedCuped in RandomizedEffect per "unit" {
        key: "randomized_effect" / "bernoulli"
            / "estimated_cuped_ht_score"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_expected_arm_units: 40.0,
        min_probability: 0.2,
    }
    CompleteNeyman in RandomizedEffect per "unit" {
        key: "randomized_effect" / "complete"
            / "neyman_difference_in_means"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ClusterNeymanTotals in RandomizedEffect per "cluster" {
        key: "randomized_effect" / "cluster"
            / "neyman_unit_weighted_cluster_totals"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ClusterFixedCuped in RandomizedEffect per "cluster" {
        key: "randomized_effect" / "cluster"
            / "fixed_cuped_cluster_totals"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    ClusterEstimatedCuped in RandomizedEffect per "cluster" {
        key: "randomized_effect" / "cluster"
            / "estimated_cuped_cluster_totals"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    StratifiedNeyman in RandomizedEffect per "unit" {
        key: "randomized_effect" / "stratified"
            / "blocked_neyman_difference_in_means"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 60,
        min_blocks: 4,
        min_block_arm: 15,
        min_reported_intervals: 1,
    }
    Factorial2x2Neyman in RandomizedEffect per "unit" {
        key: "randomized_effect" / "factorial_2x2"
            / "fixed_cell_neyman_contrasts"
            / "three_pointwise_95_normal_intervals",
        min_factorial_cell: 30,
        min_reported_intervals: 3,
        all_reported_intervals: true,
    }
    MultiArmHtScores in RandomizedEffect per "unit" {
        key: "randomized_effect" / "multi_arm"
            / "independent_action_ht_scores"
            / "all_action_pointwise_95_normal_intervals",
        min_rows: 400,
        min_action_rows: 30,
        min_reported_intervals: 2,
        min_probability: 0.2,
        all_reported_intervals: true,
    }
    Factorial2x2Bernoulli in RandomizedEffect per "unit" {
        key: "randomized_effect" / "factorial_2x2_bernoulli"
            / "independent_factor_ht_young_bound_contrasts"
            / "three_pointwise_95_normal_intervals",
        min_factorial_cell: 30,
        min_action_rows: 30,
        min_reported_intervals: 3,
        min_probability: 0.04,
        all_reported_intervals: true,
    }
    ComplierBernoulliWald in RandomizedEffect per "unit" {
        key: "complier_effect" / "bernoulli"
            / "wald_ratio_influence"
            / "pointwise_95_normal_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    ComplierOneSidedWald in RandomizedEffect per "unit" {
        key: "complier_effect" / "bernoulli_one_sided"
            / "wald_ratio_influence"
            / "pointwise_95_normal_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    BernoulliIpowPosterior in RandomizedEffect per "unit" {
        key: "randomized_effect" / "bernoulli"
            / "gaussian_ipow_modular_posterior"
            / "conditional_pseudo_posterior_pointwise_95_quantiles",
        min_rows: 6,
        min_assignment_units_per_arm: 3,
        min_action_rows: 3,
        min_reported_intervals: 1,
        all_reported_intervals: true,
    }
    CompleteIpowPosterior in RandomizedEffect per "unit" {
        key: "randomized_effect" / "complete"
            / "gaussian_ipow_modular_posterior"
            / "conditional_pseudo_posterior_pointwise_95_quantiles",
        min_rows: 6,
        min_assignment_units_per_arm: 3,
        min_action_rows: 3,
        min_reported_intervals: 1,
        all_reported_intervals: true,
    }
    CompleteGaussianFinitePopulationPosterior in RandomizedEffect per "unit" {
        key: "randomized_effect" / "complete"
            / "gaussian_arm_finite_population_posterior"
            / "pointwise_95_posterior_quantiles",
        min_rows: 150,
        min_assignment_units_per_arm: 75,
        min_reported_intervals: 1,
    }
    CompleteGaussianSuperpopulationPosterior in RandomizedEffect per "unit" {
        key: "randomized_effect" / "complete"
            / "gaussian_arm_superpopulation_posterior"
            / "pointwise_95_posterior_quantiles",
        min_rows: 150,
        min_assignment_units_per_arm: 75,
        min_reported_intervals: 1,
    }
    CompleteBernoulliArmPosterior in RandomizedEffect per "unit" {
        key: "randomized_effect" / "complete"
            / "bernoulli_arm_superpopulation_posterior"
            / "pointwise_95_posterior_quantiles",
        min_rows: 150,
        min_assignment_units_per_arm: 75,
        min_reported_intervals: 1,
    }
    SwitchbackSequencePosterior in RandomizedEffect per "sequence" {
        key: "randomized_effect" / "switchback"
            / "compound_symmetric_gaussian_sequence_posterior"
            / "pointwise_95_posterior_quantiles",
        min_rows: 276,
        min_blocks: 23,
        min_action_rows: 110,
        min_reported_intervals: 1,
        min_probability: 0.5,
        requires_balanced_sequences: true,
    }
    ComplierBayesianBootstrap in RandomizedEffect per "unit" {
        key: "complier_effect" / "bernoulli"
            / "bayesian_bootstrap_wald_ratio"
            / "pointwise_95_posterior_quantiles",
        min_rows: 300,
        min_reported_intervals: 1,
        min_expected_arm_units: 150.0,
        min_probability: 0.5,
    }

    // PolicyValue
    BinaryIpw in PolicyValue per "unit" {
        key: "policy_value" / "binary_ipw"
            / "fixed_randomized_ipw_scores"
            / "paired_policy_incremental_pointwise_95_normal_intervals",
        min_rows: 120,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    BinaryAipwCrossfit in PolicyValue per "unit" {
        key: "policy_value" / "binary_aipw_crossfit"
            / "fixed_crossfit_randomized_aipw_scores"
            / "paired_policy_incremental_pointwise_95_normal_intervals",
        min_rows: 300,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    BinaryIpwRegret in PolicyValue per "unit" {
        key: "policy_value" / "binary_ipw_regret"
            / "fixed_randomized_ipw_finite_class_scores"
            / "finite_class_regret_simultaneous_95_normal_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.2,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    BinaryAipwHeldOut in PolicyValue per "unit" {
        key: "policy_value" / "binary_aipw"
            / "fixed_held_out_randomized_aipw_scores"
            / "paired_policy_incremental_pointwise_95_normal_intervals",
        min_rows: 300,
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
        requires_disjoint_nuisance_training: true,
    }
    BinaryIpwUplift in PolicyValue per "unit" {
        key: "policy_value" / "binary_ipw_uplift"
            / "fixed_randomized_ipw_frozen_rank_scores"
            / "paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals",
        min_assignment_units_per_arm: 50,
        min_reported_intervals: 3,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_bin_rows: 300,
        min_bin_arm_rows: 50,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
        requires_rank_ownership: true,
    }
    BinaryAipwUplift in PolicyValue per "unit" {
        key: "policy_value" / "binary_aipw_uplift"
            / "fixed_held_out_randomized_aipw_frozen_rank_scores"
            / "paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals",
        min_assignment_units_per_arm: 50,
        min_reported_intervals: 3,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_bin_rows: 300,
        min_bin_arm_rows: 50,
        min_probability: 0.5,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
        requires_disjoint_nuisance_training: true,
        requires_rank_ownership: true,
    }
    MultiActionIpw in PolicyValue per "unit" {
        key: "policy_value" / "multi_action_ipw"
            / "fixed_randomized_multi_action_ipw_scores"
            / "paired_policy_incremental_pointwise_95_normal_intervals",
        min_rows: 300,
        min_action_rows: 50,
        min_reported_intervals: 2,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_probability: 0.2,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    MultiActionIpwCate in PolicyValue per "unit" {
        key: "policy_value" / "multi_action_ipw_cate"
            / "fixed_randomized_multi_action_ipw_fixed_group_scores"
            / "paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals",
        min_rows: 300,
        min_action_rows: 50,
        min_reported_intervals: 3,
        min_policy_matches: 10,
        min_reference_matches: 10,
        min_group_rows: 300,
        min_group_arm_rows: 50,
        min_probability: 0.2,
        all_reported_intervals: true,
        requires_uncoupled_constraints: true,
    }
    BinaryIpwBayesianBootstrap in PolicyValue per "unit" {
        key: "policy_value" / "binary_ipw"
            / "fixed_randomized_ipw_scores_bayesian_bootstrap"
            / "incremental_pointwise_95_posterior_quantiles",
        min_rows: 200,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
        min_policy_matches: 80,
        min_reference_matches: 80,
        min_interval_resamples: 2_000,
        min_probability: 0.5,
    }

    // PanelDid
    Panel2x2ChangeScores in PanelDid per "cluster" {
        key: "difference_in_differences" / "panel_2x2"
            / "cluster_change_scores_cr1"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_reported_intervals: 1,
    }
    RepeatedCrossSection2x2 in PanelDid per "cluster" {
        key: "difference_in_differences" / "repeated_cross_section_2x2"
            / "four_cell_cluster_scores_cr1"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 30,
        min_blocks: 4,
        min_block_arm: 30,
        min_reported_intervals: 1,
    }
    StaggeredEventStudy in PanelDid per "cluster" {
        key: "difference_in_differences" / "staggered_event_study"
            / "never_treated_event_study_cluster_cr1"
            / "post_adoption_event_time_pointwise_95_normal_intervals",
        min_assignment_units_per_arm: 24,
        min_reported_intervals: 1,
    }
    CallawaySantannaNotYetTreated in PanelDid per "cluster" {
        key: "difference_in_differences" / "staggered_heterogeneity_robust"
            / "callaway_santanna_not_yet_treated_cluster_multiplier_refit"
            / "simple_aggregate_pointwise_95_student_interval",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    CallawaySantannaNeverTreated in PanelDid per "cluster" {
        key: "difference_in_differences" / "staggered_heterogeneity_robust"
            / "callaway_santanna_never_treated_cluster_bootstrap_refit"
            / "simple_aggregate_pointwise_95_student_interval",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    SunAbrahamNeverTreated in PanelDid per "cluster" {
        key: "difference_in_differences" / "staggered_heterogeneity_robust"
            / "sun_abraham_never_treated_cluster_multiplier_refit"
            / "simple_aggregate_pointwise_95_student_interval",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    ImputationNotYetTreated in PanelDid per "cluster" {
        key: "difference_in_differences" / "staggered_heterogeneity_robust"
            / "imputation_not_yet_treated_cluster_multiplier_refit"
            / "simple_aggregate_pointwise_95_student_interval",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    CallawaySantannaBayesianBootstrap in PanelDid per "cluster" {
        key: "difference_in_differences" / "staggered_heterogeneity_robust"
            / "bayesian_bootstrap_callaway_santanna_not_yet_treated"
            / "simple_aggregate_pointwise_95_posterior_quantiles",
        min_rows: 675,
        min_assignment_units_per_arm: 35,
        min_blocks: 135,
        min_reported_intervals: 1,
        min_interval_resamples: 2_000,
    }
    CovariateAdjustedOutcomeRegression in PanelDid per "cluster" {
        key: "difference_in_differences" / "covariate_adjusted_two_period"
            / "outcome_regression_cluster_multiplier_refit"
            / "pointwise_95_student_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        max_covariates: 1,
        min_probability: 0.1,
    }
    CovariateAdjustedIpw in PanelDid per "cluster" {
        key: "difference_in_differences" / "covariate_adjusted_two_period"
            / "inverse_probability_weighting_cluster_multiplier_refit"
            / "pointwise_95_student_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        max_covariates: 1,
        min_probability: 0.1,
    }
    CovariateAdjustedDoublyRobust in PanelDid per "cluster" {
        key: "difference_in_differences" / "covariate_adjusted_two_period"
            / "doubly_robust_cluster_multiplier_refit"
            / "pointwise_95_student_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        max_covariates: 1,
        min_probability: 0.1,
    }
    AugmentedPanel in PanelDid per "cluster" {
        key: "difference_in_differences" / "augmented_panel"
            / "whole_cluster_bootstrap_supplied_nuisance_held_fixed"
            / "pointwise_95_normal_interval",
        min_rows: 200,
        min_assignment_units_per_arm: 85,
        min_blocks: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_probability: 0.25,
    }
    Panel2x2ChangeScorePosterior in PanelDid per "unit" {
        key: "difference_in_differences" / "panel_2x2"
            / "normal_inverse_gamma_change_score_posterior_prior_scale_100"
            / "pointwise_95_posterior_quantiles",
        min_rows: 44,
        min_assignment_units_per_arm: 22,
        min_reported_intervals: 1,
    }

    // SyntheticControl
    SingleUnitConformal in SyntheticControl per "sequence" {
        key: "synthetic_control" / "single_treated_unit"
            / "simplex_donor_weights_conformal_test_inversion"
            / "per_period_and_constant_effect_95_conformal_sets",
        min_rows: 39,
        min_blocks: 10,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    StaggeredPlaceboVariance in SyntheticControl per "sequence" {
        key: "synthetic_control" / "staggered_multi_unit"
            / "simplex_donor_weights_placebo_variance"
            / "post_weighted_average_pointwise_95_normal_interval",
        min_rows: 20,
        min_assignment_units_per_arm: 3,
        min_blocks: 15,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
    }
    SingleUnitDirichletPosterior in SyntheticControl per "sequence" {
        key: "synthetic_control" / "single_treated_unit"
            / "simplex_dirichlet_donor_weight_posterior"
            / "average_effect_pointwise_95_posterior_quantiles",
        min_rows: 30,
        min_blocks: 10,
        min_reported_intervals: 1,
    }
    SingleUnitPosteriorPredictivePath in SyntheticControl per "sequence" {
        key: "synthetic_control" / "single_treated_unit"
            / "simplex_dirichlet_posterior_predictive_path"
            / "per_period_and_average_95_posterior_predictive_intervals",
        min_rows: 30,
        min_blocks: 10,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }

    // ContinuousDoseResponse
    DosePolicyKernelScores in ContinuousDoseResponse per "unit" {
        key: "continuous_dose_policy" / "fixed_group_kernel"
            / "inverse_density_kernel_paired_scores"
            / "policy_reference_incremental_pointwise_95_normal_intervals",
        min_rows: 600,
        min_reported_intervals: 3,
        min_group_rows: 300,
        min_local_rows: 80,
        min_effective_sample_size: 50.0,
        min_dose_density: 0.2,
        max_normalized_weight: 0.05,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    DosePolicyConjugatePosterior in ContinuousDoseResponse per "unit" {
        key: "continuous_dose_policy" / "fixed_group_kernel"
            / "quadratic_group_dose_conjugate_posterior"
            / "policy_reference_incremental_pointwise_95_posterior_quantiles",
        min_rows: 200,
        min_reported_intervals: 3,
        min_group_rows: 100,
        min_local_rows: 35,
        all_reported_intervals: true,
    }

    // LocalPolynomialRatio
    FuzzyJumpRbc in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "fuzzy_jump"
            / "local_quadratic_cubic_rbc_hc0_delta"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 5,
        min_reported_intervals: 1,
    }
    KinkRbc in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "regression_kink"
            / "local_quartic_slope_rbc_hc0_delta"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 6,
        min_reported_intervals: 1,
    }
    FuzzyJumpRbcMseBandwidth in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "fuzzy_jump"
            / "local_quadratic_cubic_rbc_hc0_delta_mse_optimal_bandwidth"
            / "pointwise_95_normal_interval",
        min_rows: 600,
        min_assignment_units_per_arm: 114,
        min_reported_intervals: 1,
        min_first_stage_t: 4.8,
    }
    KinkRbcMseBandwidth in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "regression_kink"
            / "local_quartic_slope_rbc_hc0_delta_mse_optimal_bandwidth"
            / "pointwise_95_normal_interval",
        min_rows: 600,
        min_assignment_units_per_arm: 99,
        min_reported_intervals: 1,
        min_first_stage_t: 4.46,
    }
    FuzzyJumpRbcDeclaredBandwidth in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "fuzzy_jump"
            / "local_quadratic_cubic_rbc_hc0_delta_declared_bandwidth_with_diagnostics"
            / "pointwise_95_normal_interval",
        min_assignment_units_per_arm: 150,
        min_reported_intervals: 1,
        min_first_stage_t: 5.5,
    }
    TemporalFuzzyJumpBlockBootstrap in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "temporal_fuzzy_jump"
            / "local_quadratic_cubic_rbc_prewhitened_block_bootstrap"
            / "pointwise_95_student_interval",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_first_stage_t: 1_000_000.0,
    }
    TemporalKinkBlockBootstrap in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "temporal_regression_kink"
            / "local_quartic_slope_rbc_prewhitened_block_bootstrap"
            / "pointwise_95_student_interval",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_first_stage_t: 16.6,
    }
    TemporalFuzzyJumpBlockBayesianBootstrap in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "temporal_fuzzy_jump"
            / "local_quadratic_cubic_rbc_prewhitened_block_bayesian_bootstrap"
            / "pointwise_95_posterior_quantiles",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 500,
        min_first_stage_t: 1_000_000.0,
    }
    TemporalKinkBlockBayesianBootstrap in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "temporal_regression_kink"
            / "local_quartic_slope_rbc_prewhitened_block_bayesian_bootstrap"
            / "pointwise_95_posterior_quantiles",
        min_assignment_units_per_arm: 149,
        min_reported_intervals: 1,
        min_interval_resamples: 500,
        min_first_stage_t: 16.6,
    }
    FuzzyJumpLocalLinearPosterior in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "fuzzy_jump"
            / "joint_local_linear_gaussian_posterior_prior_scale_100"
            / "pointwise_95_posterior_quantiles",
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
        min_interval_resamples: 2_000,
        min_first_stage_t: 6.33,
    }
    KinkLocalLinearPosterior in LocalPolynomialRatio per "unit" {
        key: "local_polynomial_ratio" / "regression_kink"
            / "joint_local_linear_gaussian_posterior_prior_scale_100"
            / "pointwise_95_posterior_quantiles",
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
        min_interval_resamples: 2_000,
        min_first_stage_t: 8.77,
    }

    // Survival
    SurvivalScalar in Survival per "unit" {
        key: "survival" / "two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_product_limit"
            / "rmst_and_horizon_survival_pointwise_95_percentile_intervals",
        min_rows: 240,
        min_assignment_units_per_arm: 120,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    DelayedEntrySurvivalScalar in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_product_limit"
            / "rmst_and_horizon_survival_pointwise_95_percentile_intervals",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }
    SurvivalScalarIpcw in Survival per "unit" {
        key: "survival" / "two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_ipcw_product_limit"
            / "rmst_and_horizon_survival_pointwise_95_percentile_intervals",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 2,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    DelayedEntrySurvivalScalarIpcw in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_ipcw_product_limit"
            / "rmst_and_horizon_survival_pointwise_95_percentile_intervals",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 2,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    DelayedEntryIncidenceScalar in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_product_limit"
            / "cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 1,
        min_interval_resamples: 299,
        all_reported_intervals: true,
    }
    DelayedEntryIncidenceScalarIpcw in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_ipcw_product_limit"
            / "cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 299,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    DelayedEntrySurvivalBand in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_supremum_band"
            / "simultaneous_95_survival_difference_band",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
    }
    DelayedEntryIncidenceBand in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_supremum_band"
            / "simultaneous_95_cumulative_incidence_difference_band",
        min_rows: 320,
        min_assignment_units_per_arm: 160,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
    }
    DelayedEntrySurvivalBandIpcw in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_ipcw_supremum_band"
            / "simultaneous_95_survival_difference_band",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    DelayedEntryIncidenceBandIpcw in Survival per "unit" {
        key: "survival" / "delayed_entry_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_ipcw_supremum_band"
            / "simultaneous_95_cumulative_incidence_difference_band",
        min_rows: 400,
        min_assignment_units_per_arm: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
        requires_known_density: true,
    }
    StandardizedConditionalSurvivalBand in Survival per "unit" {
        key: "survival" / "binary_entry_and_censoring_strata_two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_stratified_censoring_refit"
            / "simultaneous_95_standardized_survival_difference_band",
        min_rows: 2_000,
        min_assignment_units_per_arm: 1_000,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
        all_reported_intervals: true,
    }
    SurvivalBand in Survival per "unit" {
        key: "survival" / "two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_supremum_band"
            / "simultaneous_95_survival_difference_band",
        min_rows: 160,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
    }
    IncidenceBand in Survival per "unit" {
        key: "survival" / "two_arm_individual_randomized"
            / "arm_stratified_subject_bootstrap_supremum_band"
            / "simultaneous_95_cumulative_incidence_difference_band",
        min_rows: 160,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 1,
    }
    PiecewiseExponentialPosterior in Survival per "unit" {
        key: "survival" / "two_arm_individual_randomized"
            / "piecewise_exponential_gamma_posterior"
            / "rmst_and_horizon_survival_pointwise_95_posterior_quantiles",
        min_rows: 200,
        min_assignment_units_per_arm: 80,
        min_reported_intervals: 2,
        all_reported_intervals: true,
    }

    // LongitudinalRegime
    SequentialDrTwoPeriod in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "known_sequential_randomized_two_period"
            / "subject_excluded_q_sequential_dr_scores"
            / "conditional_q_pointwise_95_normal_interval",
        min_rows: 300,
        min_reported_intervals: 1,
        min_probability: 0.4,
        requires_disjoint_nuisance_training: true,
    }
    SequentialDrThreePeriod in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "known_sequential_randomized_three_period"
            / "subject_excluded_q_sequential_dr_scores"
            / "conditional_q_pointwise_95_normal_interval",
        min_rows: 800,
        min_reported_intervals: 1,
        min_probability: 0.5,
        requires_disjoint_nuisance_training: true,
    }
    FixedKnownQGFormula in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "known_sequential_randomized_two_period"
            / "fixed_known_q_g_formula_scores"
            / "conditional_q_pointwise_95_normal_interval",
        min_rows: 300,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    AdditiveMsm in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "known_sequential_randomized_additive_msm"
            / "stabilized_ipw_cr1_scores"
            / "intercept_and_period_effects_pointwise_95_normal_intervals",
        min_rows: 300,
        min_reported_intervals: 3,
        min_effective_sample_size: 150.0,
        min_probability: 0.4,
        all_reported_intervals: true,
    }
    SequentialDrTwoPeriodBayesianBootstrap in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "known_sequential_randomized_two_period"
            / "subject_excluded_q_sequential_dr_bayesian_bootstrap"
            / "conditional_q_pointwise_95_posterior_quantiles",
        min_rows: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 2_000,
        min_probability: 0.5,
    }
    SequentialDrFourPeriod in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "known_sequential_randomized_four_period"
            / "subject_excluded_q_sequential_dr_scores"
            / "conditional_q_pointwise_95_normal_interval",
        min_rows: 2_400,
        min_reported_intervals: 1,
        min_probability: 0.45,
        requires_disjoint_nuisance_training: true,
    }
    FittedQInternalCrossfit in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1"
            / "fold_owned_subject_refit_percentile"
            / "fixed_regime_value_pointwise_95_percentile_interval",
        min_rows: 800,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_probability: 0.5,
    }
    FittedQExternalSplit in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "fitted_q_binary_baseline_h2_external_split_gaussian_v1"
            / "fold_owned_subject_refit_percentile"
            / "fixed_regime_value_pointwise_95_percentile_interval",
        min_rows: 800,
        min_reported_intervals: 1,
        min_interval_resamples: 199,
        min_probability: 0.5,
    }
    FixedScheduleFamily in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "fixed_h2_four_schedules_vs_never_treat_gaussian_v1"
            / "paired_schedule_score_max_t"
            / "simultaneous_95_fixed_schedule_contrasts",
        min_rows: 800,
        min_reported_intervals: 3,
        min_interval_resamples: 199,
        min_probability: 0.5,
        all_reported_intervals: true,
    }
    LearnedScheduleUniqueOptimum in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "learned_h2_four_schedules_unique_gaussian_v1"
            / "held_out_schedule_value_and_paired_score_max_t"
            / "pointwise_95_selected_value_and_simultaneous_95_optimum_set",
        min_rows: 400,
        min_reported_intervals: 7,
        min_interval_resamples: 199,
        min_probability: 0.5,
        all_reported_intervals: true,
    }
    LearnedScheduleTiedOptima in LongitudinalRegime per "unit" {
        key: "longitudinal_regime" / "learned_h2_four_schedules_tied_gaussian_v1"
            / "held_out_schedule_value_and_paired_score_max_t"
            / "pointwise_95_selected_value_and_simultaneous_95_optimum_set",
        min_rows: 400,
        min_reported_intervals: 7,
        min_interval_resamples: 199,
        min_probability: 0.5,
        all_reported_intervals: true,
    }

    // SequentialContrast
    CrossfitContrastWald in SequentialContrast per "unit" {
        key: "sequential_contrast" / "two_decision_always_versus_never"
            / "crossfit_augmented_scores_wald"
            / "pointwise_95_normal_interval",
        min_rows: 200,
        min_reported_intervals: 1,
        min_probability: 0.05,
    }
    CrossfitContrastBayesianBootstrap in SequentialContrast per "unit" {
        key: "sequential_contrast" / "two_decision_always_versus_never"
            / "crossfit_augmented_scores_bayesian_bootstrap"
            / "pointwise_95_posterior_quantiles",
        min_rows: 200,
        min_reported_intervals: 1,
        min_interval_resamples: 2_000,
        min_probability: 0.05,
    }

    // HistoryMatch
    HistoryMatchFixedB in HistoryMatch per "cluster" {
        key: "history_match" / "within_period_nearest_history"
            / "period_newey_west_fixed_b"
            / "pointwise_95_fixed_b_interval",
        min_blocks: 8,
        min_block_arm: 25,
        min_reported_intervals: 1,
    }
    HistoryMatchOutcomeModelPosterior in HistoryMatch per "unit" {
        key: "history_match" / "within_period_history_outcome_model"
            / "conjugate_gaussian_period_outcome_model_prior_scale_10"
            / "pointwise_95_posterior_quantiles",
        min_rows: 135,
        min_assignment_units_per_arm: 50,
        min_blocks: 3,
        min_reported_intervals: 1,
        min_interval_resamples: 2_000,
    }

    // TemporalDesign
    TemporalTwoArmRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "two_arm"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 1_350,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.35,
    }
    TemporalTwoArmBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "two_arm"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 1_350,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.35,
    }
    TemporalMultiArmRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "multi_arm"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalMultiArmBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "multi_arm"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalCategoricalRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "categorical"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalCategoricalBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "categorical"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalFactorialRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "factorial"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalFactorialBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "factorial"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalInterferenceRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "interference"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    TemporalInterferenceBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "interference"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    TemporalContinuousDoseRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "continuous_dose"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalContinuousDoseBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "continuous_dose"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalSmoothedDoseRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "smoothed_dose"
            / "cluster_robust_ratio_normal"
            / "pointwise_95_normal_interval",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalSmoothedDoseBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "smoothed_dose"
            / "bayesian_bootstrap_over_clusters"
            / "pointwise_95_posterior_quantiles",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalDoseGridBiasAware in TemporalDesign per "sequence" {
        key: "temporal_design" / "dose_grid"
            / "cluster_robust_local_quadratic_bias_aware"
            / "pointwise_95_normal_interval",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalMultiArmRatioSupT in TemporalDesign per "sequence" {
        key: "temporal_design" / "multi_arm"
            / "cluster_robust_ratio_normal"
            / "simultaneous_95_sup_t_band",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalMultiArmRatioHolm in TemporalDesign per "sequence" {
        key: "temporal_design" / "multi_arm"
            / "cluster_robust_ratio_normal"
            / "holm_family_wise_error_control",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalCategoricalRatioSupT in TemporalDesign per "sequence" {
        key: "temporal_design" / "categorical"
            / "cluster_robust_ratio_normal"
            / "simultaneous_95_sup_t_band",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalCategoricalRatioHolm in TemporalDesign per "sequence" {
        key: "temporal_design" / "categorical"
            / "cluster_robust_ratio_normal"
            / "holm_family_wise_error_control",
        min_rows: 750,
        min_blocks: 125,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalFactorialRatioSupT in TemporalDesign per "sequence" {
        key: "temporal_design" / "factorial"
            / "cluster_robust_ratio_normal"
            / "simultaneous_95_sup_t_band",
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalFactorialRatioHolm in TemporalDesign per "sequence" {
        key: "temporal_design" / "factorial"
            / "cluster_robust_ratio_normal"
            / "holm_family_wise_error_control",
        min_rows: 750,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.2,
    }
    TemporalInterferenceRatioSupT in TemporalDesign per "sequence" {
        key: "temporal_design" / "interference"
            / "cluster_robust_ratio_normal"
            / "simultaneous_95_sup_t_band",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    TemporalInterferenceRatioHolm in TemporalDesign per "sequence" {
        key: "temporal_design" / "interference"
            / "cluster_robust_ratio_normal"
            / "holm_family_wise_error_control",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_probability: 0.25,
    }
    TemporalSmoothedDoseRatioSupT in TemporalDesign per "sequence" {
        key: "temporal_design" / "smoothed_dose"
            / "cluster_robust_ratio_normal"
            / "simultaneous_95_sup_t_band",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalDoseGridBiasAwareSupT in TemporalDesign per "sequence" {
        key: "temporal_design" / "dose_grid"
            / "cluster_robust_local_quadratic_bias_aware"
            / "simultaneous_95_sup_t_band",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalDoseGridBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "dose_grid"
            / "bayesian_bootstrap_local_quadratic_projection"
            / "pointwise_95_posterior_quantiles",
        min_rows: 1_200,
        min_blocks: 150,
        min_reported_intervals: 1,
        min_local_rows: 180,
    }
    TemporalQuantileBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "quantile"
            / "whole_procedure_cluster_bootstrap_percentile"
            / "pointwise_95_percentile_interval",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.4,
    }
    TemporalQuantileBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "quantile"
            / "bayesian_bootstrap_over_units_weighted_quantile"
            / "pointwise_95_posterior_quantiles",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.4,
    }
    TemporalRegimeSurvivalBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "regime_survival"
            / "whole_procedure_subject_bootstrap_refitting_hazard_and_confounder_transition_models"
            / "pointwise_95_percentile_interval",
        min_blocks: 600,
        min_reported_intervals: 1,
    }
    TemporalRegimeSurvivalPosterior in TemporalDesign per "sequence" {
        key: "temporal_design" / "regime_survival"
            / "joint_likelihood_parametric_g_formula_posterior"
            / "pointwise_95_posterior_quantiles",
        min_blocks: 600,
        min_reported_intervals: 1,
    }
    TemporalTwoArmValidationRatio in TemporalDesign per "sequence" {
        key: "temporal_design" / "two_arm"
            / "cluster_robust_ratio_normal_with_validation_delta"
            / "pointwise_95_normal_interval",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.5,
    }
    TemporalTwoArmValidationBayesianBootstrap in TemporalDesign per "sequence" {
        key: "temporal_design" / "two_arm"
            / "bayesian_bootstrap_with_beta_validation_draws"
            / "pointwise_95_posterior_quantiles",
        min_rows: 600,
        min_blocks: 100,
        min_reported_intervals: 1,
        min_probability: 0.5,
    }

    // IvBounds
    IvBoundsImbensManski in IvBounds per "unit" {
        key: "iv_bounds" / "binary_instrument"
            / "imbens_manski_row_bootstrap"
            / "identified_set_endpoints_95_imbens_manski_interval",
        min_rows: 500,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
    }
    IvBoundsPosterior in IvBounds per "unit" {
        key: "iv_bounds" / "binary_instrument"
            / "posterior_endpoint_quantiles"
            / "identified_set_endpoints_95_posterior_quantiles",
        min_rows: 500,
        min_reported_intervals: 1,
        min_interval_resamples: 400,
    }

    // AssociationStatic
    CrossSectionSlopeSandwich in AssociationStatic per "unit" {
        key: "association" / "cross_section_linear_slope"
            / "sandwich_leverage_student"
            / "slope_standard_error_95_normal_reference_interval",
        min_rows: 100,
        min_reported_intervals: 1,
    }
    CrossSectionSlopeRowBootstrap in AssociationStatic per "unit" {
        key: "association" / "cross_section_linear_slope"
            / "bootstrap_row"
            / "slope_95_studentized_spread",
        min_rows: 100,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
    }
    CrossSectionSlopeConjugatePosterior in AssociationStatic per "unit" {
        key: "association" / "cross_section_linear_slope"
            / "conjugate_normal_inverse_gamma"
            / "slope_95_posterior_equal_tailed_interval",
        min_rows: 100,
        min_reported_intervals: 1,
    }

    // AssociationTemporal
    SeriesSlopeNeweyWest in AssociationTemporal per "sequence" {
        key: "association" / "series_linear_slope"
            / "sandwich_newey_west"
            / "slope_standard_error_95_normal_reference_interval",
        min_rows: 100,
        min_reported_intervals: 1,
    }
    SeriesSlopeBlockBootstrap in AssociationTemporal per "sequence" {
        key: "association" / "series_linear_slope"
            / "bootstrap_circular_block"
            / "slope_95_fixed_b_percentile_spread",
        min_rows: 100,
        min_reported_intervals: 1,
        min_interval_resamples: 399,
    }
    SeriesSlopeBayesianBootstrap in AssociationTemporal per "sequence" {
        key: "association" / "series_linear_slope"
            / "bayesian_bootstrap"
            / "slope_95_posterior_equal_tailed_interval",
        min_rows: 100,
        min_reported_intervals: 1,
        min_interval_resamples: 400,
    }
}

// What each graphless route states, in table order. A unit's claim is this statement with
// the route's run-time thresholds, generated from the row above (ADR 0034).

crate::support::statement! {
    operation: GraphlessRoute::InterferenceClusterTotal,
    states: "Complete cluster randomization on a fixed partial-interference network with \
        within-cluster-only edges and one cluster per unit, the (0,0)-to-(1,1) total-effect \
        contrast under NeighborFraction exposure, at least eight independently randomized \
        clusters in each assignment arm, positive between-cluster Neyman variation, and a \
        published pointwise 95% Welch cluster interval. One 2,000-replication known-truth \
        coverage check re-randomizes the cluster allocation at eight clusters per arm. The \
        interval is pointwise for the total effect only; no direct/spillover decomposition, \
        simultaneous band, or Bernoulli/observational design inherits this row, and partial \
        interference and the exposure mapping are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::InterferenceSaturation,
    states: "Exact two-stage saturation: clusters completely randomized to declared low/high \
        within-cluster treatment probabilities, then independent Bernoulli assignment, on a fixed \
        network with within-cluster-only edges. Supports a single declared direct, spillover, or \
        total exposure contrast with at least 24 independent clusters in each of the two \
        saturation arms, at least eight exposed clusters at each of the two requested exposure \
        levels, positive between-cluster Welch variation, and a published pointwise 95% cluster \
        interval. One 2,000-replication known-truth coverage check re-randomizes both stages at \
        24+24 clusters. Each interval is pointwise for its one contrast; no simultaneous curve or \
        joint decomposition, and partial interference and the exposure mapping are declared, not \
        tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::InterferenceObservedExposure,
    states: "Observational network-exposure contrast with caller-supplied KNOWN, fixed marginal \
        exposure probabilities and an explicit, caller-declared network-exchangeability \
        (no-unmeasured-network-confounding) assumption that the library cannot verify. Requires a \
        fixed network with within-cluster-only edges, at least 30 independent \
        partial-interference clusters, at least eight clusters exposed at each requested level, \
        positive between-cluster CR1 variation, and a published pointwise 95% cluster-t interval. \
        One 2,000-replication known-truth coverage check re-randomizes per-unit exposure with the \
        supplied probabilities. Externally fitted probabilities carry unknown fitting uncertainty \
        and stay point-only with a descriptive CR1 variance; the network-confounding assumption \
        is a declared, documented limitation, never a supported claim, and no simultaneous band \
        inherits this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::InterferenceClusterTotalPosterior,
    states: "Complete cluster randomization on a fixed partial-interference network with \
        within-cluster-only edges, the (0,0)-to-(1,1) total-effect contrast under \
        NeighborFraction exposure and Bayesian inference, with at least nine and fewer than fifty \
        independently randomized clusters in the smaller arm. In that range the route publishes \
        the Student-t reference law of the contrast (location the design-based contrast, scale \
        the conservative cluster Neyman standard error, Welch-Satterthwaite degrees of freedom) \
        as a quantile grid of at least 2,000 points. The equal-tailed 95% interval was measured \
        on two-unit clusters split evenly, at 9, 12 and 24 clusters per arm and across 25 to 49 \
        per arm, with Gaussian cluster effects and a constant total effect; unequal cluster \
        sizes, heavy-tailed cluster totals and uneven allocations were not measured. With fifty \
        or more clusters in both arms the route publishes the Dirichlet bootstrap law, which is \
        another method and has no row. The estimator checks the design, the law it ran, the arm \
        cluster counts and the draw count. The interval is pointwise for the total effect; no \
        direct or spillover decomposition, saturation or observational exposure design inherits \
        this row, and partial interference and the exposure mapping are declared, not tested. The \
        statement is the diagnostic estimate.design_posterior.graphless_support on the result, \
        recomputed by the artifact check from the support it carries; the matrix status and the \
        calibration slot are unchanged.",
}

crate::support::statement! {
    operation: GraphlessRoute::SwitchbackHtScore,
    states: "Switchback unit-period HT ITT with at least 30 independent assignment sequences of \
        equal observed period count, at least 30 realized periods in each arm globally, known \
        marginal probabilities at least 0.2 for each arm on every row, positive \
        independent-sequence sandwich variance, and a published pointwise 95% Student interval. \
        No carryover and no between-sequence interference are declared, untestable identification \
        assumptions. Six unconditional 2,000-allocation known-truth fixtures include probability \
        boundaries, varying probabilities, and serial assignment within sequences. Unequal \
        schedules and sparse or weak arm support remain point-only.",
}

crate::support::statement! {
    operation: GraphlessRoute::BernoulliHtScore,
    states: "Independent Bernoulli binary ITT with known probabilities at least 0.2 in both arms \
        on every row, 30 realized assignments per arm, at least 40 expected assignments per arm \
        (the arm's summed known probabilities, which with the probability floor admits a balanced \
        80-row trial and a 200-row trial at probability 0.2), and a published positive-variance \
        pointwise 95% score interval. No row-count threshold applies. Twelve 2,000-allocation \
        known-truth fixtures cover 80 to 600 rows at probabilities 0.2, one third, 0.5 and 0.8; \
        300 balanced rows are supported. Sparse or weakly supported arms and adjustments, \
        CACE/LATE and contrasts among three or more actions do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::BernoulliAncova,
    states: "Independent Bernoulli binary ITT with one or two pre-assignment ANCOVA covariates, a \
        common declared probability from 0.2 through 0.8, 30 observed rows per arm, at least 40 \
        expected rows per arm (the row count times the probability, and times one minus it), \
        positive HC0 variance, and a published pointwise 95% interval. No row-count threshold \
        applies: HC0 omits the leverage correction, and the bias that omission leaves is set by \
        how few rows an arm holds. Twenty 2,000-allocation fixtures cover one and two covariates \
        from 150 to 600 rows, including a 2:1 allocation, 200 rows at probability 0.2 and 0.8, \
        and 300 balanced rows; three or more covariates remain point-only.",
}

crate::support::statement! {
    operation: GraphlessRoute::BernoulliFixedCuped,
    states: "Independent Bernoulli binary ITT adjusted by one pre-assignment covariate with a \
        coefficient fixed outside these outcomes, known probabilities from 0.2 through 0.8 on \
        every row, 30 observed assignments per arm, at least 40 expected assignments per arm, and \
        a published positive-independent-unit score variance pointwise 95% interval. No row-count \
        threshold applies. Twelve 2,000-allocation fixtures cover both probability boundaries, \
        the midpoint, and varying probabilities at 200, 300 and 400 rows.",
}

crate::support::statement! {
    operation: GraphlessRoute::BernoulliEstimatedCuped,
    states: "Independent Bernoulli binary ITT adjusted by the pooled outcome-on-covariate slope \
        of one pre-assignment covariate, estimated from the same rows, known probabilities from \
        0.2 through 0.8 on every row, 30 observed assignments per arm, at least 40 expected \
        assignments per arm, and a published positive independent-row score standard error with a \
        pointwise 95% normal interval. The slope is estimated from these outcomes and the score \
        standard error treats it as fixed, so the estimation is not propagated; the interval's \
        coverage is not yet measured, the row stands on the equality of the route to the direct \
        kernel and the recorded score standard error. No row-count threshold applies.",
}

crate::support::statement! {
    operation: GraphlessRoute::CompleteNeyman,
    states: "Known complete assignment, independent units, binary ITT, at least 30 units per arm, \
        and an actually published interval (positive realized variance). Conservative Neyman \
        variance and a pointwise 95% normal interval; no simultaneous interval, CACE, adjustment, \
        or other assignment design is supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::ClusterNeymanTotals,
    states: "Known complete cluster assignment, independent clusters, binary unit-weighted ITT, \
        at least 30 clusters per arm, and an actually published interval (positive realized \
        variance). Conservative cluster-total variance and a pointwise 95% normal interval; no \
        observational network exposure or other assignment design is supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::ClusterFixedCuped,
    states: "Known complete cluster assignment, independent clusters, binary unit-weighted ITT \
        adjusted by one pre-assignment covariate whose coefficient was fixed outside these \
        outcomes, at least 30 clusters per arm, and an actually published interval (positive \
        realized variance). The estimand is the unadjusted per-row ITT; the unit of analysis \
        stays the cluster and the variance is the Neyman bound over cluster totals of the \
        adjusted outcome. A coefficient learned from these rows (ANCOVA), row-level independence, \
        receipt adjustment and other assignment designs are not supported by this row, and it \
        does not inherit the unadjusted cluster row.",
}

crate::support::statement! {
    operation: GraphlessRoute::ClusterEstimatedCuped,
    states: "Known complete cluster assignment, independent clusters, binary unit-weighted ITT, \
        one caller-supplied pre-assignment prediction, and an ordinary least-squares slope of \
        cluster outcome totals on cluster prediction totals. At least 30 clusters per arm and an \
        actually published interval (positive realized variance). The variance is the Neyman \
        bound over the adjusted cluster totals and treats the slope as fixed; it does not \
        propagate slope estimation or model error, and coverage of this interval is not measured. \
        The prediction is supplied by the caller. A coefficient learned from rows is not \
        supported by this row, and it does not inherit the unadjusted cluster row or the \
        fixed-coefficient cluster row. The estimated slope is not the fixed-coefficient \
        transform, so the mean is not the unadjusted per-row ITT.",
}

crate::support::statement! {
    operation: GraphlessRoute::StratifiedNeyman,
    states: "Known independent complete assignment within at least four blocks, at least 15 units \
        in every block arm and 60 per overall arm, and a published positive-variance pointwise \
        95% interval. This row supports the block-weighted ITT only.",
}

crate::support::statement! {
    operation: GraphlessRoute::Factorial2x2Neyman,
    states: "Known fixed-cell 2×2 randomization with at least 30 units in every cell and \
        published positive-variance intervals for both main effects and the interaction. Each 95% \
        interval is pointwise; joint or simultaneous coverage is not supported.",
}

crate::support::statement! {
    operation: GraphlessRoute::MultiArmHtScores,
    states: "Independent known-probability assignment to at least three actions, 400 rows, at \
        least 30 realized assignments to every action, probabilities at least 0.2 for every \
        action on every row, and a published interval for every action-versus-reference contrast. \
        The intervals are separate pointwise 95% claims; simultaneous coverage is not supported.",
}

crate::support::statement! {
    operation: GraphlessRoute::Factorial2x2Bernoulli,
    states: "Independent row-level assignment to the four 2x2 cells of a multi-arm design with \
        known cell probabilities (two independent Bernoulli factors give the products qa*qb; \
        factor probabilities from 0.2 through 0.8 keep every cell probability at least 0.04), \
        read by the declared randomized.factorial_bernoulli_ht estimator: Horvitz-Thompson cell \
        means, the factor-A and factor-B main effects and their interaction, each with the \
        Young-inequality bound 4 sum w^2 V over the diagonal Horvitz-Thompson cell variances, and \
        at least 30 rows in every cell with three published positive-bound pointwise 95% normal \
        intervals. The bound is conservative in assignment expectation (the enumerated \
        known-truth law checks it); the intervals' coverage is not measured, and each is a \
        separate pointwise claim, never a joint or simultaneous one. Fixed-cell complete \
        factorial randomization is the separate factorial_2x2 row.",
}

crate::support::statement! {
    operation: GraphlessRoute::ComplierBernoulliWald,
    states: "Wald CACE/LATE from independent Bernoulli encouragement and observed treatment \
        receipt, with known assignment probabilities at least 0.2 in both arms on every row, 400 \
        rows, 30 realized assignments per arm, a finite positive receipt first stage, positive \
        independent-unit influence-function variance, and a published pointwise 95% normal \
        interval. Exclusion and monotonicity are declared, untestable identifying assumptions. A \
        2,000-replication known-truth fixture at 1,200 rows and a 0.5 complier share confirms \
        coverage. Weak first stages, sparse or low-probability arms, and adjusted or ITT \
        contrasts do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::ComplierOneSidedWald,
    states: "Treatment-on-treated among recipients under declared one-sided noncompliance: \
        independent Bernoulli encouragement with no control-arm receipt, so every recipient is a \
        complier and the Wald ratio identifies their mean effect. Requires known assignment \
        probabilities at least 0.2 in both arms on every row, 400 rows, 30 realized assignments \
        per arm, a finite positive receipt first stage, positive independent-unit \
        influence-function variance, and a published pointwise 95% normal interval. Observed \
        control-arm receipt is refused at query validation. Exclusion is a declared, untestable \
        assumption. A 2,000-replication known-truth fixture at 1,200 rows confirms coverage. \
        Two-sided noncompliance, weak first stages, and sparse arms do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::BernoulliIpowPosterior,
    states: "Two-arm bernoulli randomization of independent units, known identical per-unit \
        assignment probabilities, ITT superpopulation contrast, Gaussian working likelihood on \
        score-adjusted inverse-probability-of-observation pseudo-outcomes, and an explicitly \
        declared proper Normal-Inverse-Gamma prior. Every arm needs at least three assigned units \
        and one responder. Outcome observation must be ignorable given arm and the declared \
        complete pre-assignment covariates; the arm-wise linear-logit observation model must be \
        correctly specified and positive (a responder probability at or below 0.02, separation or \
        singularity refuses). The observation-model score correction enters the pseudo-outcome \
        spread, but its coefficients have no posterior. This is a modular pseudo-posterior \
        conditional on that fitted observation model, not a joint Bayesian outcome/missingness \
        posterior. The prior shrinks the arm pseudo-means; an unshrunk pseudo-mean equals the \
        post-stratified responder mean in saturated response strata. The equal-tailed 95% \
        quantiles are pointwise and repeated-sampling calibration is not_measured, not a \
        prerequisite for this execution support. No finite-population, Bernoulli-likelihood, \
        multi-arm, factorial, clustered, weighted-sampling, transferred-prior or simultaneous \
        claim inherits this row. Retained source observations, covariates, assignments and prior \
        replay the observation fit and the whole pseudo-posterior; edited source or posterior \
        values are refused.",
}

crate::support::statement! {
    operation: GraphlessRoute::CompleteIpowPosterior,
    states: "Two-arm complete randomization of independent units, known identical per-unit \
        assignment probabilities, ITT superpopulation contrast, Gaussian working likelihood on \
        score-adjusted inverse-probability-of-observation pseudo-outcomes, and an explicitly \
        declared proper Normal-Inverse-Gamma prior. Every arm needs at least three assigned units \
        and one responder. Outcome observation must be ignorable given arm and the declared \
        complete pre-assignment covariates; the arm-wise linear-logit observation model must be \
        correctly specified and positive (a responder probability at or below 0.02, separation or \
        singularity refuses). The observation-model score correction enters the pseudo-outcome \
        spread, but its coefficients have no posterior. This is a modular pseudo-posterior \
        conditional on that fitted observation model, not a joint Bayesian outcome/missingness \
        posterior. The prior shrinks the arm pseudo-means; an unshrunk pseudo-mean equals the \
        post-stratified responder mean in saturated response strata. The equal-tailed 95% \
        quantiles are pointwise and repeated-sampling calibration is not_measured, not a \
        prerequisite for this execution support. No finite-population, Bernoulli-likelihood, \
        multi-arm, factorial, clustered, weighted-sampling, transferred-prior or simultaneous \
        claim inherits this row. Retained source observations, covariates, assignments and prior \
        replay the observation fit and the whole pseudo-posterior; edited source or posterior \
        values are refused.",
}

crate::support::statement! {
    operation: GraphlessRoute::CompleteGaussianFinitePopulationPosterior,
    states: "Complete two-arm randomization of independent units with every outcome observed, the \
        finite-population contrast under Bayesian inference with a Gaussian arm model and a \
        declared Normal-Inverse-Gamma prior, at least 150 units and 75 per arm, and at least \
        2,000 posterior draws (the draws are the exact law's quantile grid). The posterior is the \
        arm-mean law, which is the finite-population contrast under additive unit effects \
        (Neyman's variance bound); the equal-tailed 95% interval was measured on 150 to 600 fixed \
        units whose unit effects vary by under half a percent of the bound, with a weak prior \
        (0.1 pseudo-units), and is conservative, by an amount not measured, when unit effects \
        vary more. Binary arms under the finite-population estimand, an informative prior and \
        fewer draws were not measured; the estimator checks the design, the arm model, the \
        estimand, the counts and the draw count, and does not check the prior. The statement is \
        the diagnostic estimate.design_posterior.graphless_support on the result, recomputed by \
        the artifact check from the support it carries; the result's matrix status stays off the \
        support matrix and its calibration slot stays not_measured. Bernoulli, cluster, \
        stratified, factorial, multi-arm and switchback designs, sampling weights, missing \
        outcomes (the inverse-probability pseudo-posterior has its own row) and a simultaneous \
        claim do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::CompleteGaussianSuperpopulationPosterior,
    states: "Complete two-arm randomization of independent units with every outcome observed, the \
        superpopulation mean contrast under Bayesian inference with a Gaussian arm model and a \
        declared Normal-Inverse-Gamma prior, at least 150 units and 75 per arm, and at least \
        2,000 posterior draws (the draws are the exact law's quantile grid). The equal-tailed 95% \
        interval was measured on 150 to 600 units whose arm outcomes are exactly Gaussian, with a \
        weak prior (0.1 pseudo-units); a non-Gaussian outcome law, an informative prior and fewer \
        draws were not measured. The estimator checks the design, the arm model, the estimand, \
        the counts and the draw count; the Gaussian outcome law and the prior are declared, not \
        checked. The statement is the diagnostic estimate.design_posterior.graphless_support on \
        the result, recomputed by the artifact check from the support it carries; the result's \
        matrix status stays off the support matrix and its calibration slot stays not_measured. \
        Bernoulli, cluster, stratified, factorial, multi-arm and switchback designs, sampling \
        weights, missing outcomes (the inverse-probability pseudo-posterior has its own row) and \
        a simultaneous claim do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::CompleteBernoulliArmPosterior,
    states: "Complete two-arm randomization of independent units with every binary outcome \
        observed, the superpopulation risk difference under Bayesian inference with a Bernoulli \
        arm model and a declared Beta prior, at least 150 units and 75 per arm, and at least \
        2,000 posterior draws (the draws are the exact law's quantile grid). The equal-tailed 95% \
        interval was measured on 150 to 600 units at success probabilities 0.35 and 0.55 with the \
        uniform Beta(1, 1) prior; probabilities near zero or one, an informative prior and fewer \
        draws were not measured. The estimator checks the design, the arm model, the estimand, \
        the counts and the draw count; the prior is declared, not checked. The statement is the \
        diagnostic estimate.design_posterior.graphless_support on the result, recomputed by the \
        artifact check from the support it carries; the result's matrix status stays off the \
        support matrix and its calibration slot stays not_measured. Bernoulli, cluster, \
        stratified, factorial, multi-arm and switchback designs, sampling weights, missing \
        outcomes (the inverse-probability pseudo-posterior has its own row) and a simultaneous \
        claim do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::SwitchbackSequencePosterior,
    states: "Switchback unit-period design under Bayesian inference with the declared Gaussian \
        sequence model: no carryover, compound-symmetric within-sequence errors at a declared \
        correlation, no period effects, and a declared Normal-Inverse-Gamma prior. Requires at \
        least 23 independent sequences of equal length, at least 12 periods in every sequence, at \
        least 276 unit-periods, at least 110 realized periods in each arm, assignment probability \
        0.5 on every row, complete outcomes, and at least 2,000 posterior draws (the draws are \
        the exact Student-t marginals' quantile grid). The equal-tailed 95% interval of the \
        constant direct effect was measured on 23 to 60 sequences of 12 periods whose errors are \
        compound-symmetric at the declared correlation 0.4; the declared correlation is used as \
        given, never estimated, so a correlation declared wrongly, an effect that varies, \
        first-order carryover, autoregressive or independent errors, period effects, unequal \
        probabilities and shorter sequences were not measured. The estimator checks the declared \
        model, the sequence counts and lengths, the arm counts, the probabilities and the draw \
        count; that the declared correlation is the true one is not checkable. The statement is \
        the diagnostic estimate.design_posterior.graphless_support on the result, recomputed by \
        the artifact check from the support it carries; the result's matrix status stays off the \
        support matrix and its calibration slot stays not_measured. The frequentist switchback \
        row is a separate construction.",
}

crate::support::statement! {
    operation: GraphlessRoute::ComplierBayesianBootstrap,
    states: "Complier average effect from independent Bernoulli encouragement with observed \
        receipt under Bayesian inference: the Bayesian bootstrap of the Wald ratio, one Dirichlet \
        weight vector per draw shared by the intention-to-treat and first-stage score means. \
        Requires at least 300 rows, assignment probability 0.5 on every row (at least 150 \
        expected rows per arm), a posterior-mean first stage of at least 0.6, every first-stage \
        draw positive (a draw at or below zero is refused, never published), complete outcomes, \
        no sampling weights, and at least 2,000 posterior draws. The equal-tailed 95% interval \
        was measured on 300 to 1,200 rows with one-sided noncompliance, a 0.7 complier share and \
        a constant complier effect; 0.6 is that first stage less its sampling spread at 300 rows, \
        so a weaker first stage, unequal probabilities, two-sided noncompliance and heterogeneous \
        complier effects were not measured. Exclusion and monotonicity are declared, untestable \
        identifying assumptions. The estimator checks the row count, the probabilities, the first \
        stage and the draw count; the first-stage threshold is checked at execution only, since \
        the artifact check reads the stated support and not the posterior. The \
        treatment-on-treated estimand, cluster, stratified, factorial, multi-arm and switchback \
        designs do not inherit this row. The statement is the diagnostic \
        estimate.design_posterior.graphless_support on the result; the result's matrix status \
        stays off the support matrix and its calibration slot stays not_measured.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryIpw,
    states: "Fixed binary policy and reference on independent held-out subjects with known 0.5 \
        Bernoulli assignment, at least 120 evaluation rows and 10 realized policy and reference \
        matches, uncoupled recommendations, positive paired score variance, and both policy-value \
        and incremental-value pointwise 95% intervals. No learned-policy inference or \
        simultaneous claim.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryAipwCrossfit,
    states: "Fixed binary AIPW policy and reference on 300 independent evaluation subjects under \
        known 0.5 Bernoulli assignment, with outcome nuisance predictions owned by \
        caller-declared cross-fitted excluded folds, at least 10 policy and reference matches, \
        uncoupled recommendations, positive paired score variance, and both pointwise 95% \
        intervals. Cross-fitting removes own-observation bias so the independent-row \
        influence-function variance is valid; disjoint held-out training keeps its own row. \
        Learned policies and simultaneous coverage are not supported.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryIpwRegret,
    states: "Fixed binary IPW policy selected from a prespecified finite class of 2–16 candidates \
        whose construction and selection used caller-declared disjoint subjects, known randomized \
        overlap at least 0.2, at least 400 independent evaluation subjects and 50 observed \
        matching assignments per candidate, uncoupled recommendations, positive paired score \
        variance, and both scalar pointwise 95% intervals published. The regret interval is a \
        simultaneous Bonferroni max-t bound over the paired candidate contrasts against the class \
        oracle, not the unrestricted policy; the ranking model itself is not verified.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryAipwHeldOut,
    states: "Fixed binary policy and reference on 300 independent evaluation subjects under known \
        0.5 Bernoulli assignment, outcome nuisance predictions trained on caller-declared \
        disjoint subjects, at least 10 policy and reference matches, uncoupled recommendations, \
        positive paired score variance, and both pointwise 95% intervals. Cross-fitted nuisance \
        ownership and learned policies remain outside this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryIpwUplift,
    states: "Fixed binary IPW policy plus frozen ranked uplift bins, known 0.5 Bernoulli \
        assignment, declared ranking training IDs disjoint from evaluation IDs, at least 300 \
        independent subjects and 50 observed subjects per arm in every bin, and all scalar and \
        bin pointwise 95% intervals published. No simultaneous top-k band or ranking-model \
        guarantee.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryAipwUplift,
    states: "Fixed binary AIPW policy with disjoint nuisance training and frozen ranked uplift \
        bins with separate declared ranking training IDs, known 0.5 Bernoulli assignment, at \
        least 300 independent subjects and 50 observed subjects per arm in every bin, and all \
        scalar and bin pointwise 95% intervals published. No cross-fitted or simultaneous \
        guarantee.",
}

crate::support::statement! {
    operation: GraphlessRoute::MultiActionIpw,
    states: "Fixed multi-action policy and reference on 300 independent randomized subjects with \
        known action probabilities at least 0.2, 10 realized policy and reference matches, \
        uncoupled capacities and budgets, positive paired score variance, and both pointwise 95% \
        value intervals. No action-specific CATE claim in this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::MultiActionIpwCate,
    states: "Fixed multi-action policy plus pre-treatment baseline groups declared before \
        outcomes, known action probabilities at least 0.2, at least 300 independent subjects and \
        50 observed subjects in each compared arm per group, uncoupled constraints, and all \
        scalar and group/action pointwise 95% intervals published. No fitted CATE model or \
        simultaneous group coverage.",
}

crate::support::statement! {
    operation: GraphlessRoute::BinaryIpwBayesianBootstrap,
    states: "Fixed binary policy against a fixed reference under known randomized assignment and \
        Bayesian inference: the Bayesian bootstrap of the inverse-probability row scores, with \
        the equal-tailed 95% posterior interval of the incremental value (policy minus \
        reference). The row covers that one interval; the policy-value and reference-value \
        columns share the draws and were not scored. Requires the inverse-probability score (no \
        outcome predictions), assignment probability 0.5 on every row, at least 200 independent \
        rows, at least 80 rows in each assignment arm, at least 80 rows whose assignment matches \
        the policy and 80 that match the reference, at least 80 rows on which the policy and the \
        reference recommend different actions, and at least 2,000 posterior draws. The score form \
        and the count of differing rows are read from the query when the support key is derived, \
        in the executor only; the rows, the arms, the probability, the matches and the draw count \
        are the row's thresholds, stated with the row and recomputed by the artifact check from \
        what is stated. The interval was measured on 200 to 800 independently drawn rows under a \
        fair coin with a policy that treats about half the rows against a reference that treats \
        none, and zero costs; 80 is the expected 100 rows of each count at 200 rows less its \
        sampling spread. The augmented score, unequal probabilities, a policy that differs from \
        its reference on few rows, nonzero costs, dependent rows, and the uplift, regret and \
        multi-action designs (which have no posterior) were not measured. The declared \
        probabilities identify the value; the prior supplies no identifying premise. The \
        statement is the diagnostic estimate.design_posterior.graphless_support on the result; \
        the result's matrix status stays off the support matrix and its calibration slot stays \
        not_measured.",
}

crate::support::statement! {
    operation: GraphlessRoute::Panel2x2ChangeScores,
    states: "Balanced two-period panel DiD with stable treatment, one pre and post outcome per \
        subject, clusters nested within treatment arms, at least 30 independent clusters per arm, \
        positive CR1 score variation, and a published pointwise 95% normal interval. Parallel \
        untreated trends and no anticipation are declared, not tested by two periods. No \
        staggered or augmented DiD inherits this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::RepeatedCrossSection2x2,
    states: "Repeated cross-section 2×2 DiD with unique subjects, clusters nested within \
        treatment groups, at least 30 distinct independent clusters in every group-by-period \
        cell, positive CR1 score variation, and a published pointwise 95% normal interval. \
        Parallel untreated trends and no anticipation are declared. No panel, staggered, or \
        augmented DiD inherits this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::StaggeredEventStudy,
    states: "Balanced staggered-adoption event study against never-treated controls (cohort \
        zero): each subject observed in every period, adoption cohort and cluster stable within \
        subject, clusters nested within the adoption cohort and the never-treated controls. \
        Supports the separate pointwise 95% normal cluster interval for each post-adoption \
        event-time contrast (event time at least zero), including the representative group-time \
        ATT, only when the compared adoption cohort and the never-treated controls each have at \
        least 24 independent clusters, at least 48 clusters total, positive CR1 score variation, \
        and a published interval. One 2,000-replication known-truth coverage check re-randomizes \
        cluster shocks at 24 clusters per group. Pre-adoption leads and the omitted event time -1 \
        stay descriptive and point-only, as does the joint pre-trend statistic; cohort-specific \
        parallel untreated trends and no anticipation are declared, not tested; each interval is \
        pointwise and never a simultaneous event-study band, and under-supported cohorts, the \
        single-target group-time design, and augmented or two-period DiD do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::CallawaySantannaNotYetTreated,
    states: "Staggered rollout, pointwise 95% interval of the overall effect of the simple \
        aggregation: Callaway-Sant'Anna group-time contrasts against not-yet-treated units with a \
        mean-one two-point multiplier refit of whole clusters. Requires a balanced panel read \
        whole (no unit-period dropped), one unit per inference cluster, at least 135 clusters and \
        675 unit-periods, at least 35 units in the smallest adopting cohort and 35 never-treated \
        units, no covariates, no anticipation, the varying base period, no declared observation \
        process, and at least 199 completed refits. Measured on 135 to 360 units over five \
        periods whose cohort (never treated, adopting at period 2 or 4) is drawn with the unit, \
        with effects growing in exposure; the interval is the estimate plus or minus a Student-t \
        quantile (Satterthwaite degrees of freedom from the clusters and the refits) times the \
        interquartile standard error of the refits. Only the overall effect of the simple \
        aggregation is covered: the dynamic, group and calendar aggregations, the group-time \
        cells, the pre-trend leads and every sup-t band are published without this statement, as \
        are unbalanced panels and clusters of several units. The estimator checks the design, the \
        options and the counts through the published section, and the artifact check recomputes \
        them; cohort-specific parallel untreated trends and no anticipation stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::CallawaySantannaNeverTreated,
    states: "Staggered rollout, pointwise 95% interval of the overall effect of the simple \
        aggregation: Callaway-Sant'Anna group-time contrasts against never-treated units with a \
        whole-cluster bootstrap refit. Requires a balanced panel read whole (no unit-period \
        dropped), one unit per inference cluster, at least 135 clusters and 675 unit-periods, at \
        least 35 units in the smallest adopting cohort and 35 never-treated units, no covariates, \
        no anticipation, the varying base period, no declared observation process, and at least \
        199 completed refits. Measured on 135 to 360 units over five periods whose cohort (never \
        treated, adopting at period 2 or 4) is drawn with the unit, with effects growing in \
        exposure; the interval is the estimate plus or minus a Student-t quantile (Satterthwaite \
        degrees of freedom from the clusters and the refits) times the interquartile standard \
        error of the refits. Only the overall effect of the simple aggregation is covered: the \
        dynamic, group and calendar aggregations, the group-time cells, the pre-trend leads and \
        every sup-t band are published without this statement, as are unbalanced panels and \
        clusters of several units. The estimator checks the design, the options and the counts \
        through the published section, and the artifact check recomputes them; cohort-specific \
        parallel untreated trends and no anticipation stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::SunAbrahamNeverTreated,
    states: "Staggered rollout, pointwise 95% interval of the overall effect of the simple \
        aggregation: Sun-Abraham interaction-weighted contrasts against never-treated units with \
        a mean-one two-point multiplier refit of whole clusters. Requires a balanced panel read \
        whole (no unit-period dropped), one unit per inference cluster, at least 135 clusters and \
        675 unit-periods, at least 35 units in the smallest adopting cohort and 35 never-treated \
        units, no covariates, no anticipation, the varying base period, no declared observation \
        process, and at least 199 completed refits. Measured on 135 to 360 units over five \
        periods whose cohort (never treated, adopting at period 2 or 4) is drawn with the unit, \
        with effects growing in exposure; the interval is the estimate plus or minus a Student-t \
        quantile (Satterthwaite degrees of freedom from the clusters and the refits) times the \
        interquartile standard error of the refits. Only the overall effect of the simple \
        aggregation is covered: the dynamic, group and calendar aggregations, the group-time \
        cells, the pre-trend leads and every sup-t band are published without this statement, as \
        are unbalanced panels and clusters of several units. The estimator checks the design, the \
        options and the counts through the published section, and the artifact check recomputes \
        them; cohort-specific parallel untreated trends and no anticipation stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::ImputationNotYetTreated,
    states: "Staggered rollout, pointwise 95% interval of the overall effect of the simple \
        aggregation: Untreated two-way fixed-effects imputation with a mean-one two-point \
        multiplier refit of whole clusters. Requires a balanced panel read whole (no unit-period \
        dropped), one unit per inference cluster, at least 135 clusters and 675 unit-periods, at \
        least 35 units in the smallest adopting cohort and 35 never-treated units, no covariates, \
        no anticipation, the varying base period, no declared observation process, and at least \
        199 completed refits. Measured on 135 to 360 units over five periods whose cohort (never \
        treated, adopting at period 2 or 4) is drawn with the unit, with effects growing in \
        exposure; the interval is the estimate plus or minus a Student-t quantile (Satterthwaite \
        degrees of freedom from the clusters and the refits) times the interquartile standard \
        error of the refits. Only the overall effect of the simple aggregation is covered: the \
        dynamic, group and calendar aggregations, the group-time cells, the pre-trend leads and \
        every sup-t band are published without this statement, as are unbalanced panels and \
        clusters of several units. The estimator checks the design, the options and the counts \
        through the published section, and the artifact check recomputes them; cohort-specific \
        parallel untreated trends and no anticipation stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::CallawaySantannaBayesianBootstrap,
    states: "Staggered rollout under Bayesian inference, equal-tailed 95% credible interval of \
        the overall effect of the simple aggregation: the Bayesian bootstrap of the \
        Callaway-Sant'Anna contrasts against not-yet-treated units, flat-Dirichlet weights on \
        whole units with the entire procedure refit per draw. Requires a balanced panel read \
        whole, one unit per inference cluster, at least 135 clusters and 675 unit-periods, at \
        least 35 units in the smallest adopting cohort and 35 never-treated units, no covariates, \
        no anticipation, the varying base period, no declared observation process and at least \
        2,000 complete draws. Measured on 135 to 360 units over five periods whose cohort is \
        drawn with the unit. The flat-Dirichlet posterior variance of a mean of m units is (m - \
        1) / (m + 1) of the unbiased sampling variance, so at the smallest cohorts the interval \
        is about half a point under nominal as a frequentist statement; it is a posterior \
        interval of the unit distribution, not a design-based one. Other estimators, comparisons \
        and aggregations, the cells, the leads, the bands, the covariate-adjusted posterior, \
        unbalanced panels and clusters of several units have no row. The statement is the \
        diagnostic estimate.design_posterior.graphless_support on the result, recomputed by the \
        artifact check from the support it carries; parallel untreated trends and no anticipation \
        stay declared and the prior supplies neither.",
}

crate::support::statement! {
    operation: GraphlessRoute::CovariateAdjustedOutcomeRegression,
    states: "Two-period panel with one baseline covariate, pointwise 95% interval of the effect \
        on the treated by the outcome regression of the untreated change on the covariate, with a \
        mean-one two-point multiplier refit of whole clusters that refits every nuisance model. \
        Requires a balanced panel read whole, one unit per inference cluster, at least 200 \
        clusters (85 treated and 85 comparison), one covariate, a largest fitted comparison \
        propensity of at most 0.9 (the logistic propensity of the comparison, fitted for the \
        check when the outcome regression alone is declared), and at least 199 completed refits. \
        Measured on 200 to 800 units whose untreated change is linear in a covariate and whose \
        treated share is logistic in it with the true propensity inside (0.15, 0.85); bounded \
        overlap is a condition of the claim, and with an unbounded covariate the same interval \
        under-covered. The interval is the estimate plus or minus a Student-t quantile times the \
        interquartile standard error of the refits, scaled by sqrt(K / (K - 2)) for the K \
        effective comparison clusters. The whole-cluster bootstrap scheme, more covariates, a \
        misspecified nuisance model and clusters of several units were not measured and have no \
        row. The estimator checks the design, the counts and the fitted overlap through the \
        published section and the artifact check recomputes them; conditional parallel trends, \
        the logistic propensity and the linear untreated-change model stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::CovariateAdjustedIpw,
    states: "Two-period panel with one baseline covariate, pointwise 95% interval of the effect \
        on the treated by inverse probability weighting by the logistic cohort propensity \
        (normalized odds weights), with a mean-one two-point multiplier refit of whole clusters \
        that refits every nuisance model. Requires a balanced panel read whole, one unit per \
        inference cluster, at least 200 clusters (85 treated and 85 comparison), one covariate, a \
        largest fitted comparison propensity of at most 0.9 (the logistic propensity of the \
        comparison, fitted for the check when the outcome regression alone is declared), and at \
        least 199 completed refits. Measured on 200 to 800 units whose untreated change is linear \
        in a covariate and whose treated share is logistic in it with the true propensity inside \
        (0.15, 0.85); bounded overlap is a condition of the claim, and with an unbounded \
        covariate the same interval under-covered. The interval is the estimate plus or minus a \
        Student-t quantile times the interquartile standard error of the refits, scaled by sqrt(K \
        / (K - 2)) for the K effective comparison clusters. The whole-cluster bootstrap scheme, \
        more covariates, a misspecified nuisance model and clusters of several units were not \
        measured and have no row. The estimator checks the design, the counts and the fitted \
        overlap through the published section and the artifact check recomputes them; conditional \
        parallel trends, the logistic propensity and the linear untreated-change model stay \
        declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::CovariateAdjustedDoublyRobust,
    states: "Two-period panel with one baseline covariate, pointwise 95% interval of the effect \
        on the treated by the doubly robust combination of the outcome regression and the \
        logistic cohort propensity, with a mean-one two-point multiplier refit of whole clusters \
        that refits every nuisance model. Requires a balanced panel read whole, one unit per \
        inference cluster, at least 200 clusters (85 treated and 85 comparison), one covariate, a \
        largest fitted comparison propensity of at most 0.9 (the logistic propensity of the \
        comparison, fitted for the check when the outcome regression alone is declared), and at \
        least 199 completed refits. Measured on 200 to 800 units whose untreated change is linear \
        in a covariate and whose treated share is logistic in it with the true propensity inside \
        (0.15, 0.85); bounded overlap is a condition of the claim, and with an unbounded \
        covariate the same interval under-covered. The interval is the estimate plus or minus a \
        Student-t quantile times the interquartile standard error of the refits, scaled by sqrt(K \
        / (K - 2)) for the K effective comparison clusters. The whole-cluster bootstrap scheme, \
        more covariates, a misspecified nuisance model and clusters of several units were not \
        measured and have no row. The estimator checks the design, the counts and the fitted \
        overlap through the published section and the artifact check recomputes them; conditional \
        parallel trends, the logistic propensity and the linear untreated-change model stay \
        declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::AugmentedPanel,
    states: "Augmented two-period panel with a supplied propensity and a supplied \
        untreated-change prediction, pointwise 95% normal interval of the effect on the treated \
        from a whole-cluster bootstrap that holds the supplied predictions fixed. Stated for \
        supplied predictions held fixed, with or without the declaration that they were not \
        fitted on the analysed rows (predictions_cross_fitted; the estimator records the \
        declaration and does nothing else with it): it was measured with the true propensity and \
        the true untreated-change function supplied under the declaration, and with the \
        propensity and the untreated change fitted on the analysed rows themselves by correctly \
        specified models without it. Predictions that are other estimates (a misspecified or \
        flexible fit) carry an estimation error this interval does not propagate; they were not \
        measured, and the engine cannot tell one kind of prediction from another, so what the \
        predictions are is the caller's premise. Requires every subject read and its own cluster, \
        at least 200 subjects (85 treated and 85 comparison), a supplied propensity inside [0.25, \
        0.75] on every row, the whole-cluster bootstrap scheme with every one of at least 199 \
        refits completed, and a published interval. Measured on 200 to 800 subjects. The \
        multiplier scheme, a declared missing-data policy that drops subjects and clusters of \
        several subjects have no row. The estimator checks the counts, the scheme and the \
        propensity range, and the artifact check recomputes the counts and the scheme from the \
        query and reads the propensity range from the section (the artifact carries neither the \
        supplied columns nor the completed refit count, so those two are the producer's); \
        conditional parallel trends and overlap stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::Panel2x2ChangeScorePosterior,
    states: "Balanced two-period panel under Bayesian inference: the Normal-Inverse-Gamma \
        posterior of the difference in mean subject change scores, equal-tailed 95% interval. \
        Requires independent subjects (a cluster holding several subjects is refused by the \
        route), every declared row read, at least 22 subjects in each group, the coefficient \
        prior scale 100 and at least 2,000 posterior draws. Measured on 22 to 60 subjects per \
        group whose change scores are Gaussian with one variance; a non-Gaussian or \
        heteroskedastic change, an informative prior, fewer draws, the repeated cross-section, \
        the augmented panel and the event study were not measured and have no row. The estimator \
        checks the design, the counts, the prior scale and the draw count; the Gaussian model and \
        the prior are declared, not checked. The statement is the diagnostic \
        estimate.design_posterior.graphless_support on the result, recomputed by the artifact \
        check from the support it carries; parallel untreated trends and no anticipation stay \
        declared and the prior supplies neither.",
}

crate::support::statement! {
    operation: GraphlessRoute::SingleUnitConformal,
    states: "One treated unit against a balanced donor panel with simplex donor weights: the 95% \
        conformal set of the effect at each post period and of a constant effect over the post \
        periods, by inverting a permutation test that refits the weights under each hypothesized \
        effect. Requires at least 39 pre-intervention periods (counted as rows), at least 10 \
        donor series (counted as blocks) and every set bounded. The test is exact in finite \
        samples when the refit residuals are exchangeable over time: its p-value is a multiple of \
        one over the permutation count n (pre-periods plus one for a period, pre plus post \
        periods for the constant effect), so its size is floor(0.05 n) / n, never above 5%. It \
        was measured where that size is exactly 5% (39, 79 and 159 pre-periods for a period; 55, \
        75 and 155 pre-periods with five post periods for the constant effect, and the same \
        designs with one and three post periods) on panels whose periods are independent; at \
        other counts the set is conservative by that discreteness, and under serial dependence it \
        is approximate and was not measured. The constant-effect set assumes one effect over the \
        post periods. The estimator checks the counts and the bounded sets through the published \
        section and the artifact check recomputes them; exchangeability of the residual series \
        and the convex-donor premise stay declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::StaggeredPlaceboVariance,
    states: "Staggered adoptions against never-treated donors with simplex donor weights (method \
        Control): the pointwise 95% normal interval of the post-period-weighted average effect \
        from the placebo variance, which reassigns the adoptions to never-treated units and \
        refits. Requires at least 3 adopting units, at least 15 never-treated donor series \
        (counted as blocks), at least 20 periods before the earliest adoption (counted as rows) \
        and at least 199 completed placebo refits. Measured on 15 to 40 donors and three units \
        adopting at periods 21, 24 and 27 of 30, every unit drawn from one law, so the adopting \
        units' untreated errors are exchangeable with the donors'; that exchangeability is the \
        condition of the placebo variance and is declared, not checked. The per-unit intervals \
        and their sup-t band, one or two adopting units and the synthetic difference in \
        differences have no row. The estimator checks the counts through the published section \
        and the artifact check recomputes them.",
}

crate::support::statement! {
    operation: GraphlessRoute::SingleUnitDirichletPosterior,
    states: "One treated unit against a balanced donor panel under Bayesian inference: the \
        equal-tailed 95% interval of the realized average post-intervention effect from the \
        simplex donor-weight posterior (symmetric Dirichlet weight prior with per-donor \
        concentration min(1, 10 / donor count), vague inverse-gamma variance prior, independent \
        Gaussian pre-fit errors continued into the post period), sampled over four chains gated \
        by split R-hat and effective sample size. Requires at least 30 pre-intervention periods \
        (counted as rows), at least 10 donor series (counted as blocks) and at least 2,000 \
        posterior draws. The 95% level describes posterior mass under the declared model. \
        Repeated-panel coverage depends on donor count, pre-intervention history and \
        post-intervention horizon. The base coverage study used ten donors, 30 to 80 pre-periods, \
        five post periods and independent Gaussian errors; serially correlated or non-Gaussian \
        errors make the posterior overconfident and were not measured, as were fewer donors and \
        the multi-unit posterior, which have no row. The estimator checks the counts and the draw \
        count; the error model and the prior are declared, not checked. The statement is the \
        diagnostic estimate.design_posterior.graphless_support on the result, recomputed by the \
        artifact check from the support it carries; the convex-donor premise stays declared and \
        the prior does not supply it.",
}

crate::support::statement! {
    operation: GraphlessRoute::SingleUnitPosteriorPredictivePath,
    states: "One treated unit against a balanced donor panel under Bayesian inference with the \
        conformal declaration: the 95% posterior predictive interval of the effect at each post \
        period and of their average, from the simplex donor-weight posterior with its Gaussian \
        error process continued into the post period. It is a model-based predictive interval, \
        not the conformal set's permutation guarantee. Requires at least 30 pre-intervention \
        periods (counted as rows), at least 10 donor series (counted as blocks), an interval \
        published for the average and every post period, and at least 2,000 posterior draws. The \
        average-effect interval uses quantiles of the average across each predictive path. Its \
        repeated-panel coverage depends on donor count, pre-intervention history and \
        post-intervention horizon. The base studies measured ten donors with independent Gaussian \
        errors, scoring the average, first and last post period separately across designs with 30 \
        to 80 pre-periods and one, three or five post periods; serially correlated or \
        non-Gaussian errors and fewer donors were not measured. The estimator checks the counts \
        and the draw count; the error model and the prior are declared, not checked. The \
        statement is the diagnostic estimate.design_posterior.graphless_support on the result, \
        recomputed by the artifact check from the support it carries; the convex-donor premise \
        stays declared.",
}

crate::support::statement! {
    operation: GraphlessRoute::DosePolicyKernelScores,
    states: "Fixed pre-outcome group-to-dose policy and reference with known correct \
        observed-dose density, independent subjects, conditional exchangeability, at least 600 \
        evaluation rows and 300 per group, 80 local rows, effective sample size at least 50, \
        maximum normalized local weight 0.05, minimum density 0.2, positive paired score \
        variance, and all three pointwise 95% intervals. Values are for the stated \
        kernel-smoothed interventions, not exact-dose potential outcomes or simultaneous coverage.",
}

crate::support::statement! {
    operation: GraphlessRoute::DosePolicyConjugatePosterior,
    states: "Fixed pre-outcome group-to-dose policy and reference on independent subjects under \
        Bayesian inference with the declared per-group quadratic dose-response model (three \
        coefficients on the declared dose support, normal coefficient priors and an inverse-gamma \
        residual prior). Requires at least 200 rows, at least 100 in every baseline group, at \
        least 35 rows in every policy and reference dose window, all three pointwise equal-tailed \
        95% intervals published, and at least 2,000 posterior draws. The policy-value and \
        incremental-value intervals were measured on 200 to 800 rows in two equal groups whose \
        dose responses are exactly quadratic with unit normal noise, doses uniform on the \
        support, a window of one quarter of the support and coefficient prior scale 10; the \
        reference value is the same functional at the reference rule and was not scored \
        separately. A dose response that is not quadratic in a group, a polynomial of another \
        degree, non-normal noise and tight priors were not measured. Values are for the stated \
        kernel-smoothed interventions, not exact-dose potential outcomes, and the intervals are \
        pointwise. Conditional exchangeability within groups is declared. The estimator checks \
        the coefficient count, the row, group and window counts, the intervals and the draw \
        count; the quadratic mean and the prior are declared, not checked. The statement is the \
        diagnostic estimate.design_posterior.graphless_support on the result, recomputed by the \
        artifact check from the support it carries; the posterior row's own supported flag, the \
        matrix status and the calibration slot are unchanged. The frequentist kernel row is a \
        separate construction.",
}

crate::support::statement! {
    operation: GraphlessRoute::FuzzyJumpRbc,
    states: "Fuzzy regression discontinuity as a local outcome-jump over treatment-jump ratio at \
        a prespecified cutoff and fixed triangular-kernel bandwidth. Supports the pointwise 95% \
        normal ratio interval only when the estimator's own weak-first-stage screen passes (the \
        local treatment jump is separated from zero by its HC0 95% interval), both sides retain \
        at least five local observations for the cubic bias-correction pilot, the delta-method \
        ratio variance is finite and positive, and the interval publishes. Local continuity of \
        untreated potential outcomes, no precise running-variable manipulation, exclusion, and \
        local monotonicity are declared, untestable identifying assumptions. One \
        2,000-replication known-truth coverage check at bandwidth 0.5 over 1,200 running-variable \
        points confirms nominal coverage. The interval is pointwise for the local complier ratio \
        only; weak first stages, undersupported windows, bandwidth or manipulation-robustness \
        selection, and the regression-kink slope contrast do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::KinkRbc,
    states: "Regression kink as a local outcome-slope-change over treatment-slope-change ratio at \
        a prespecified cutoff and fixed triangular-kernel bandwidth. Supports the pointwise 95% \
        normal ratio interval only when the estimator's own weak-first-stage screen passes (the \
        local first-stage slope change is separated from zero by its HC0 95% interval), both \
        sides retain at least six local observations for the quartic slope bias-correction pilot, \
        the delta-method ratio variance is finite and positive, and the interval publishes. \
        Continuity of untreated potential-outcome and treatment derivatives at the cutoff, no \
        precise manipulation, exclusion, and local monotonicity are declared, untestable \
        identifying assumptions. One 2,000-replication known-truth coverage check at bandwidth \
        1.0 over 1,200 running-variable points confirms nominal coverage. The interval is \
        pointwise for the local complier slope ratio only; weak first stages, undersupported \
        windows, bandwidth selection, and the level-discontinuity jump contrast do not inherit \
        this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::FuzzyJumpRbcMseBandwidth,
    states: "Fuzzy regression discontinuity of independent rows at the plug-in MSE-optimal \
        bandwidth, capped at the declared one (estimators \
        quasi.fuzzy_rd.mse_optimal_bandwidth_rbc): the robust bias-corrected local ratio and its \
        pointwise 95% HC0 delta-method normal interval at the selected bandwidth. The executor \
        states support only when at least 600 rows are analysed, the selected window keeps at \
        least 114 rows on each side, the interval publishes, and the absolute bias-corrected \
        first-stage jump is at least 4.8 of its HC0 standard errors at the selected bandwidth; \
        the artifact loader recomputes the same check from the stored section. These are the \
        lowest sample size of the coverage harness (600, 1,200 and 2,400 rows on an even grid, a \
        0.8 jump in treatment probability, declared bandwidth 0.5 of a half-range of 1) and the \
        first-stage strength of that design at the smallest window the selection used there. The \
        route's own 1.96 weak-first-stage screen admits first stages too weak for a valid ratio \
        interval, so a weaker first stage runs and states no support. The interval does not \
        account for selecting the bandwidth on the same data, and the selection step has no \
        independent check (the interval's construction at the reported bandwidth has). The \
        density test and covariate-balance jumps are diagnostics that neither gate nor change the \
        interval. Local continuity of untreated potential outcomes, no precise running-variable \
        manipulation, exclusion and local monotonicity are declared, untestable identifying \
        assumptions. Dependent rows, the kink contrast and the Bayesian posterior at a selected \
        bandwidth do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::KinkRbcMseBandwidth,
    states: "Regression kink of independent rows at the plug-in MSE-optimal bandwidth, capped at \
        the declared one (estimator quasi.regression_kink.mse_optimal_bandwidth_rbc): the local \
        quartic slope-change ratio and its pointwise 95% HC0 delta-method normal interval at the \
        selected bandwidth. The executor states support only when at least 600 rows are analysed, \
        the selected window keeps at least 99 rows on each side, the interval publishes, and the \
        absolute first-stage slope change is at least 4.46 of its HC0 standard errors at the \
        selected bandwidth; the artifact loader recomputes the same check from the stored \
        section. These are the lowest sample size of the coverage harness (600, 1,200 and 2,400 \
        rows on an even grid, a dose slope change of 3 with dose noise 0.02, declared bandwidth \
        equal to the half-range) and the first-stage strength of that design at the smallest \
        window the selection used there (a third of the half-range). The route's own 1.96 \
        weak-first-stage screen admits first stages too weak for a valid ratio interval (at the \
        same design with five times the dose noise it refused a quarter of the replicates), so a \
        weaker first stage runs and states no support. The bandwidth minimises the error of the \
        local quadratic slope change while the estimate is the local quartic slope change, the \
        interval does not account for the selection, and the selection step has no independent \
        check (the interval's construction at the reported bandwidth has). Continuity of \
        untreated potential-outcome and treatment derivatives at the cutoff, no precise \
        manipulation, exclusion and local monotonicity are declared, untestable identifying \
        assumptions. Dependent rows, the kink at a declared bandwidth with diagnostics and the \
        Bayesian posterior at a selected bandwidth do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::FuzzyJumpRbcDeclaredBandwidth,
    states: "Fuzzy regression discontinuity of independent rows at a declared bandwidth with the \
        design diagnostics (estimator quasi.fuzzy_rd.declared_bandwidth_rbc_with_diagnostics): \
        the robust bias-corrected local ratio and its pointwise 95% HC0 delta-method normal \
        interval, with the density test and the covariate-balance jumps reported beside it. The \
        executor states support only when the window keeps at least 150 rows on each side, the \
        interval publishes, and the absolute bias-corrected first-stage jump is at least 5.5 of \
        its HC0 standard errors; the artifact loader recomputes the same check from the stored \
        section. These are the lowest sample size of the coverage harness (600, 1,200 and 2,400 \
        rows on an even grid, bandwidth 0.5 of a half-range of 1, a 0.8 jump in treatment \
        probability, density test on) and that design's first-stage strength there. A weaker \
        first stage that passes the route's 1.96 screen runs and states no support. The \
        diagnostics neither gate nor change the interval; a clean density or balance check does \
        not establish continuity. Local continuity of untreated potential outcomes, no precise \
        running-variable manipulation, exclusion and local monotonicity are declared, untestable \
        identifying assumptions. Dependent rows and the kink at a declared bandwidth with \
        diagnostics (not measured) do not inherit this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalFuzzyJumpBlockBootstrap,
    states: "Sharp discontinuity in calendar time at a declared bandwidth (plan \
        quasi.temporal_fuzzy_rd, estimator \
        quasi.fuzzy_rd.declared_bandwidth_rbc_block_bootstrap): the robust bias-corrected jump \
        with the pointwise 95% Student-t interval of a within-side moving-block bootstrap of \
        autoregressively prewhitened errors at the fixed time design. The executor states support \
        only when the window keeps at least 149 periods on each side, at least 199 replicates \
        produce a ratio, the interval publishes, and the treatment steps without error at the \
        cutoff: the first-stage jump must be at least a million of its HC0 standard errors, which \
        only a treatment with no error about its local trend meets. The artifact loader \
        recomputes the same check from the stored section. These are the lowest point of the \
        coverage harness (series of 1,000, 2,000 and 4,000 periods, bandwidth 0.15 of the series, \
        199 replicates, a unit step). A fuzzy first stage in time and the MSE-optimal bandwidth \
        were not measured and state no support. No concurrent discontinuity at the cutoff date, a \
        smooth time path through it and errors that are stationary within each side with serial \
        dependence that an autoregression of order at most four captures are declared premises: \
        the errors about the per-side cubic trend are modelled as an autoregression of the \
        BIC-chosen order (one to four) whose coefficients are corrected for the trend fit, and \
        the executor checks no dependence diagnostic. The harness measured AR(1) errors at \
        coefficient 0.7 (time_jump_rows) and AR(2) errors at (0.5, 0.3) (time_jump_ar2_rows); \
        offline replays of the same procedure covered 0.93 to 0.96 for independent errors, MA(1) \
        at 0.8 and AR(1) at 0.9. Local continuity of untreated potential outcomes, no precise \
        running-variable manipulation, exclusion and local monotonicity are declared, untestable \
        identifying assumptions. Rows that are not one time-ordered series do not inherit this \
        row.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalKinkBlockBootstrap,
    states: "Regression kink in calendar time at a declared bandwidth (plan \
        quasi.temporal_regression_kink, estimator \
        quasi.regression_kink.declared_bandwidth_rbc_block_bootstrap): the local quartic \
        slope-change ratio with the pointwise 95% Student-t interval of a within-side \
        moving-block bootstrap of autoregressively prewhitened errors at the fixed time design. \
        The executor states support only when the window keeps at least 149 periods on each side, \
        at least 199 replicates produce a ratio, the interval publishes, and the absolute \
        first-stage slope change is at least 16.6 of its HC0 standard errors; the artifact loader \
        recomputes the same check from the stored section. These are the lowest point of the \
        coverage harness (series of 1,000, 2,000 and 4,000 periods, bandwidth 0.15 of the series, \
        199 replicates, a dose slope change of 3 per bandwidth with independent dose noise 0.02) \
        and that design's first-stage strength there. With five times the dose noise (a first \
        stage near 4.7 standard errors, which the route's 1.96 screen admits) the same procedure \
        covered 0.933, so a weaker first stage runs and states no support. The MSE-optimal \
        bandwidth was not measured. No concurrent discontinuity at the cutoff date, a smooth time \
        path through it and errors that are stationary within each side with serial dependence \
        that an autoregression of order at most four captures are declared premises: the errors \
        about the per-side cubic trend are modelled as an autoregression of the BIC-chosen order \
        (one to four) whose coefficients are corrected for the trend fit, and the executor checks \
        no dependence diagnostic. The harness measured AR(1) errors at coefficient 0.7 \
        (time_kink_rows) and AR(2) errors at (0.5, 0.3) (time_kink_ar2_rows); offline replays of \
        the same procedure covered 0.93 to 0.96 for independent errors, MA(1) at 0.8 and AR(1) at \
        0.9. Continuity of untreated potential-outcome and treatment derivatives at the cutoff, \
        no precise manipulation, exclusion and local monotonicity are declared, untestable \
        identifying assumptions. Rows that are not one time-ordered series do not inherit this \
        row.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalFuzzyJumpBlockBayesianBootstrap,
    states: "Posterior of a sharp discontinuity in calendar time at a declared bandwidth (plan \
        bayesian.fuzzy_rd with the calendar-time option): a within-side block Bayesian bootstrap \
        of autoregressively prewhitened errors at the fixed time design, with flat-Dirichlet \
        weights on consecutive blocks of innovations and the prewhitening coefficients drawn from \
        their large-sample posterior; the claim is the equal-tailed 95% credible interval of the \
        jump read as a repeated-sampling interval. The executor states support only when the \
        window keeps at least 149 periods on each side, at least 500 draws produce a ratio, the \
        interval publishes, and the treatment steps without error at the cutoff (a first-stage \
        jump at least a million of its HC0 standard errors); the artifact loader recomputes the \
        same check from the stored section. These are the lowest point of the coverage harness \
        (series of 1,000, 2,000 and 4,000 periods, bandwidth 0.15 of the series, 500 draws, a \
        unit step). The declared prior scale is not read by this posterior. A fuzzy first stage \
        in time and the MSE-optimal bandwidth were not measured and state no support. No \
        concurrent discontinuity at the cutoff date, a smooth time path through it and errors \
        that are stationary within each side with serial dependence that an autoregression of \
        order at most four captures are declared premises: the errors about the per-side cubic \
        trend are modelled as an autoregression of the BIC-chosen order (one to four) whose \
        coefficients are corrected for the trend fit, and the executor checks no dependence \
        diagnostic. The harness measured AR(1) errors at coefficient 0.7 (time_jump_rows) and \
        AR(2) errors at (0.5, 0.3) (time_jump_ar2_rows); offline replays of the same procedure \
        covered 0.93 to 0.96 for independent errors, MA(1) at 0.8 and AR(1) at 0.9. Local \
        continuity of untreated potential outcomes, no precise running-variable manipulation, \
        exclusion and local monotonicity are declared, untestable identifying assumptions. The \
        prior supplies no identifying premise.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalKinkBlockBayesianBootstrap,
    states: "Posterior of a regression kink in calendar time at a declared bandwidth (plan \
        bayesian.regression_kink with the calendar-time option): a within-side block Bayesian \
        bootstrap of autoregressively prewhitened errors at the fixed time design, with \
        flat-Dirichlet weights on consecutive blocks of innovations and the prewhitening \
        coefficients drawn from their large-sample posterior; the claim is the equal-tailed 95% \
        credible interval of the slope-change ratio read as a repeated-sampling interval. The \
        executor states support only when the window keeps at least 149 periods on each side, at \
        least 500 draws produce a ratio, the interval publishes, and the absolute first-stage \
        slope change of the frequentist fit at the same bandwidth is at least 16.6 of its HC0 \
        standard errors; the artifact loader recomputes the same check from the stored section. \
        These are the lowest point of the coverage harness (series of 1,000, 2,000 and 4,000 \
        periods, bandwidth 0.15 of the series, 500 draws, a dose slope change of 3 per bandwidth \
        with independent dose noise 0.02) and that design's first-stage strength there. With five \
        times the dose noise (a first stage near 4.7 standard errors) the same posterior covered \
        0.873, so a weaker first stage runs and states no support. The declared prior scale is \
        not read by this posterior, and the MSE-optimal bandwidth was not measured. No concurrent \
        discontinuity at the cutoff date, a smooth time path through it and errors that are \
        stationary within each side with serial dependence that an autoregression of order at \
        most four captures are declared premises: the errors about the per-side cubic trend are \
        modelled as an autoregression of the BIC-chosen order (one to four) whose coefficients \
        are corrected for the trend fit, and the executor checks no dependence diagnostic. The \
        harness measured AR(1) errors at coefficient 0.7 (time_kink_rows) and AR(2) errors at \
        (0.5, 0.3) (time_kink_ar2_rows); offline replays of the same procedure covered 0.93 to \
        0.96 for independent errors, MA(1) at 0.8 and AR(1) at 0.9. Continuity of untreated \
        potential-outcome and treatment derivatives at the cutoff, no precise manipulation, \
        exclusion and local monotonicity are declared, untestable identifying assumptions. The \
        prior supplies no identifying premise.",
}

crate::support::statement! {
    operation: GraphlessRoute::FuzzyJumpLocalLinearPosterior,
    states: "Posterior of the fuzzy-discontinuity ratio at a declared rectangular bandwidth (plan \
        bayesian.fuzzy_rd, estimator bayesian.local_ratio): the outcome and the received \
        treatment are Gaussian and linear on each side of the cutoff inside the window, with \
        independent zero-centred Normal coefficient priors and a plug-in residual covariance; the \
        claim is the equal-tailed 95% credible interval of the jump ratio read as a \
        repeated-sampling interval. It was measured only on data drawn from that Gaussian \
        local-linear likelihood at the declared bandwidth with coefficient prior scale 100 (in \
        residual standard deviations), so the executor states the row only at prior scale 100 and \
        a declared, not selected, bandwidth, with at least 80 window rows on each side, at least \
        2,000 ratio draws, a published interval, and a denominator whose absolute posterior mean \
        is at least 6.33 of its posterior standard deviations; the row and the observed support \
        ride in the result's support diagnostic, which the artifact loader rechecks. These are \
        the lowest point of the coverage harness (200, 400 and 800 rows on an even grid with a \
        window of 0.8 of the half-range, a 0.6 treatment jump with treatment noise 0.3) and that \
        design's first-stage strength there. Curvature inside the window, a non-Gaussian or \
        heteroskedastic response, another prior scale and a bandwidth selected on the same data \
        are outside the claim: such a posterior runs and states no support. Local continuity of \
        untreated potential outcomes, no precise running-variable manipulation, exclusion and \
        local monotonicity are declared, untestable identifying assumptions. The prior supplies \
        no identifying premise.",
}

crate::support::statement! {
    operation: GraphlessRoute::KinkLocalLinearPosterior,
    states: "Posterior of the regression-kink ratio at a declared rectangular bandwidth (plan \
        bayesian.regression_kink, estimator bayesian.local_ratio): the outcome and the dose are \
        Gaussian and linear on each side of the cutoff inside the window, with independent \
        zero-centred Normal coefficient priors and a plug-in residual covariance; the claim is \
        the equal-tailed 95% credible interval of the slope-change ratio read as a \
        repeated-sampling interval. It was measured only on data drawn from that Gaussian \
        local-linear likelihood at the declared bandwidth with coefficient prior scale 100 (in \
        residual standard deviations), so the executor states the row only at prior scale 100 and \
        a declared, not selected, bandwidth, with at least 80 window rows on each side, at least \
        2,000 ratio draws, a published interval, and a denominator whose absolute posterior mean \
        is at least 8.77 of its posterior standard deviations; the row and the observed support \
        ride in the result's support diagnostic, which the artifact loader rechecks. These are \
        the lowest point of the coverage harness (200, 400 and 800 rows on an even grid with a \
        window of 0.8 of the half-range, a dose slope change of 0.6 with dose noise 0.1) and that \
        design's first-stage strength there. Curvature inside the window, a non-Gaussian or \
        heteroskedastic response, another prior scale and a bandwidth selected on the same data \
        are outside the claim: such a posterior runs and states no support. Continuity of \
        untreated potential-outcome and treatment derivatives at the cutoff, no precise \
        manipulation, exclusion and local monotonicity are declared, untestable identifying \
        assumptions. The prior supplies no identifying premise.",
}

crate::support::statement! {
    operation: GraphlessRoute::SurvivalScalar,
    states: "Individually randomized independent subjects, at least 120 observed subjects per \
        arm, marginal independent right censoring within arm, no delayed entry or caller-supplied \
        censoring weights, at least 299 valid arm-stratified subject-bootstrap draws, and both \
        pointwise 95% scalar intervals for RMST and survival difference at the fixed horizon. Two \
        2,000-study known-truth coverage checks run at 120 subjects per arm and 299 draws. The \
        row does not support a simultaneous curve band, conditional censoring, delayed entry, or \
        competing-risk incidence.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntrySurvivalScalar,
    states: "Individually randomized independent subjects with a left-truncation (delayed) entry \
        time that is marginally independent of the potential event time within arm, no \
        caller-supplied censoring weights, at least 160 observed subjects per arm, at least 299 \
        valid arm-stratified subject-bootstrap draws, and both pointwise 95% scalar intervals for \
        the left-truncated RMST and survival difference at the fixed horizon. One 2,000-study \
        known-truth coverage check runs at 160 observed subjects per arm and 299 draws (RMST \
        1905/2000, S(3) 1902/2000). Entry independence is declared, not tested. The row does not \
        support a simultaneous curve band, conditional censoring, caller-fitted weights, or \
        competing-risk incidence.",
}

crate::support::statement! {
    operation: GraphlessRoute::SurvivalScalarIpcw,
    states: "Individually randomized independent subjects with a caller-supplied, subject-fixed \
        censoring survival grid held fixed with each bootstrap subject (fixed-known-G IPCW), no \
        delayed entry, at least 160 subjects per arm, at least 299 valid arm-stratified \
        subject-bootstrap draws, and both pointwise 95% scalar intervals for the IPCW RMST and \
        survival difference at the fixed horizon. One 2,000-study known-truth coverage check runs \
        at 160 subjects per arm and 299 draws (RMST 1901/2000, S(3) 1901/2000). The censoring \
        survival is declared correct and is not fitted or verified; caller-fitted censoring \
        weights carry unknown fitting uncertainty and are not supported. The row does not support \
        a simultaneous curve band, conditional censoring beyond the declared grid, delayed entry, \
        or competing-risk incidence.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntrySurvivalScalarIpcw,
    states: "Individually randomized independent subjects with both a marginally independent \
        left-truncation entry time and a caller-supplied, subject-fixed censoring survival grid \
        held fixed with each bootstrap subject (combined delayed-entry fixed-known-G IPCW), at \
        least 200 observed subjects per arm, at least 299 valid arm-stratified subject-bootstrap \
        draws, and both pointwise 95% scalar intervals for the RMST and survival difference at \
        the fixed horizon. One 2,000-study known-truth coverage check runs at 200 observed \
        subjects per arm and 299 draws (RMST 1884/2000, S(3) 1882/2000). Entry independence and \
        the fixed censoring survival are declared, not tested; caller-fitted weights are not \
        supported. The row does not support a simultaneous curve band, conditional censoring \
        beyond the declared grid, or competing-risk incidence.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntryIncidenceScalar,
    states: "Individually randomized independent subjects with marginally independent entry and \
        right censoring. Both arms must retain at least 25 at-risk subjects at the horizon and \
        the smallest observed event risk set must contain at least 25. The empirical scope \
        requires exactly 299 requested and completed draws and balanced arms of 160, 320 or 640 \
        subjects. Coverage is scored across attempted studies, with withheld intervals counted as \
        misses. The study does not stratify coverage by the realized risk-set size. A request \
        from 399 draws enters the separately assessed whole-grid band procedure. The single \
        pointwise percentile interval covers the treatment-minus-control target-cause cumulative \
        incidence at the declared horizon. Repeated-sampling calibration measures cause 1 at \
        horizon 3 with independent entry at times 0 and 1 and administrative censoring in the \
        registered synthetic law. It does not establish coverage for a caller's population.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntryIncidenceScalarIpcw,
    states: "Individually randomized independent subjects with marginally independent entry and \
        caller-declared fixed known censoring survival. Both arms must retain at least 25 at-risk \
        subjects at the horizon and the smallest observed event risk set must contain at least \
        25. The empirical scope requires exactly 299 requested and completed draws and balanced \
        arms of 200, 400 or 800 subjects, the reference censoring grid at 0, 1, 1.5, 2, 2.5 and \
        3, and a 0.01 censoring survival floor. Coverage is scored across attempted studies, with \
        withheld intervals counted as misses. The study does not stratify coverage by the \
        realized risk-set size. A request from 399 draws enters the separately assessed \
        whole-grid band procedure. The single pointwise percentile interval covers the \
        treatment-minus-control target-cause cumulative incidence at the declared horizon, \
        conditional on the fixed censoring law. Repeated-sampling calibration measures cause 1 at \
        horizon 3 with independent entry at times 0 and 1 and known independent stratum-specific \
        censoring in the registered synthetic law. It does not establish coverage for a caller's \
        population. Fitted censoring survival and simultaneous curve bands have different \
        uncertainty claims.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntrySurvivalBand,
    states: "Independent randomized subjects, marginally independent entry and censoring given \
        the declared model, unweighted risk sets, at least 160 observed subjects per arm, at \
        least 25 in each observed event risk set and at the horizon in each arm, and at least 399 \
        valid resamples with at most 10% draw loss. The supremum band covers the whole observed \
        analysis grid for the survival difference jointly. The registered repeated-study coverage \
        concerns only the synthetic two-cause law with possible failures at 1 and 2, independent \
        entry at 0 and 1, and administrative censoring at 3. Its benchmark geometry is grid \
        0/1/2/3, balanced arms of 160/320/640, and exactly 399 requested and completed draws. \
        Withheld bands count as misses. The benchmark does not establish coverage for a caller's \
        population.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntryIncidenceBand,
    states: "Independent randomized subjects, marginally independent entry and censoring given \
        the declared model, unweighted risk sets, at least 160 observed subjects per arm, at \
        least 25 in each observed event risk set and at the horizon in each arm, and at least 399 \
        valid resamples with at most 10% draw loss. The supremum band covers the whole observed \
        analysis grid for the cumulative incidence difference jointly. The registered \
        repeated-study coverage concerns only cause 1 in the synthetic two-cause law with \
        possible failures at 1 and 2, independent entry at 0 and 1, and administrative censoring \
        at 3. Its benchmark geometry is grid 0/1/2/3, balanced arms of 160/320/640, and exactly \
        399 requested and completed draws. Withheld bands count as misses. The benchmark does not \
        establish coverage for a caller's population.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntrySurvivalBandIpcw,
    states: "Independent randomized subjects, marginally independent entry and censoring given \
        the declared model, fixed-known censoring weights kept with the subject in each draw, at \
        least 200 observed subjects per arm, at least 25 in each observed event risk set and at \
        the horizon in each arm, and at least 399 valid resamples with at most 10% draw loss. The \
        supremum band covers the whole observed analysis grid for the survival difference \
        jointly. The registered repeated-study coverage concerns only the synthetic two-cause law \
        with possible failures at 1 and 2, independent entry at 0 and 1, and independent \
        stratum-specific censoring. Its benchmark geometry is the fixed grid 0/1/1.5/2/2.5/3, \
        censoring floor 0.01, balanced arms of 200/400/800, and exactly 399 requested and \
        completed draws. Withheld bands count as misses. The caller supplies the censoring law, \
        and a matching grid does not verify that law or imply coverage for the caller's \
        population.",
}

crate::support::statement! {
    operation: GraphlessRoute::DelayedEntryIncidenceBandIpcw,
    states: "Independent randomized subjects, marginally independent entry and censoring given \
        the declared model, fixed-known censoring weights kept with the subject in each draw, at \
        least 200 observed subjects per arm, at least 25 in each observed event risk set and at \
        the horizon in each arm, and at least 399 valid resamples with at most 10% draw loss. The \
        supremum band covers the whole observed analysis grid for the cumulative incidence \
        difference jointly. The registered repeated-study coverage concerns only cause 1 in the \
        synthetic two-cause law with possible failures at 1 and 2, independent entry at 0 and 1, \
        and independent stratum-specific censoring. Its benchmark geometry is the fixed grid \
        0/1/1.5/2/2.5/3, censoring floor 0.01, balanced arms of 200/400/800, and exactly 399 \
        requested and completed draws. Withheld bands count as misses. The caller supplies the \
        censoring law, and a matching grid does not verify that law or imply coverage for the \
        caller's population.",
}

crate::support::statement! {
    operation: GraphlessRoute::StandardizedConditionalSurvivalBand,
    states: "Two binary baseline strata, equal pre-entry population proportions, horizon 3, \
        fitted censoring survival floor 0.05, 1000 observed independent subjects per randomized \
        arm, and 25 at risk in each arm and baseline history at every observed event or censoring \
        knot through the horizon. At least 399 arm-stratified whole-subject refits with at most \
        10% draw loss. The registered repeated-study coverage concerns only the synthetic \
        pre-entry population with two binary baseline histories, dependent entry through the \
        first history and censoring through the second. It uses the joint history learner fit \
        again within each whole-subject resample, the grid 0/1/2/3, balanced observed arms of \
        1000/2000/4000, and exactly 399 requested and completed draws. Withheld bands count as \
        misses. The observed data and repeated-study evidence do not verify the declared source \
        weights or that a caller's population follows this law.",
}

crate::support::statement! {
    operation: GraphlessRoute::SurvivalBand,
    states: "Individually randomized independent subjects without delayed entry or \
        caller-supplied censoring weights, at least 80 subjects per arm, and at least 399 valid \
        arm-stratified subject-bootstrap draws with at most 10% draw loss, support the \
        simultaneous 95% treatment-minus-control survival difference band across the entire \
        observed event-time grid. Its common radius is the 95th percentile of bootstrap suprema \
        of centered curve differences. One 400-study known-truth check confirms simultaneous \
        whole-grid coverage (373/400) with an explicit thin-arm refusal. The band is a distinct \
        claim from the pointwise scalar intervals; delayed entry, fixed or fitted censoring \
        weights, and observational assignment do not inherit it.",
}

crate::support::statement! {
    operation: GraphlessRoute::IncidenceBand,
    states: "Individually randomized independent subjects without delayed entry or \
        caller-supplied censoring weights, at least 80 subjects per arm, and at least 399 valid \
        arm-stratified subject-bootstrap draws with at most 10% draw loss, support the \
        simultaneous 95% treatment-minus-control target-cause cumulative-incidence difference \
        band across the entire observed event-time grid. One 400-study known-truth check confirms \
        simultaneous whole-grid coverage (382/400). The band is a distinct claim from any \
        pointwise scalar; the cause-specific pointwise incidence interval remains an off-axis \
        calibrated result and is not supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::PiecewiseExponentialPosterior,
    states: "Individually randomized independent subjects without delayed entry or \
        caller-supplied censoring weights, under Bayesian inference with the declared \
        piecewise-exponential model: constant hazards on declared intervals ending at the \
        restriction horizon and independent Gamma priors. Requires at least 200 subjects, at \
        least 80 per arm, both pointwise equal-tailed 95% intervals (survival difference and \
        restricted-mean difference at the horizon) published, and at least 2,000 posterior draws. \
        The intervals were measured on 200 to 800 subjects assigned with probability one half, \
        with hazards constant over the whole follow-up (so the three-interval partition is \
        correctly specified), a Gamma(1, 1) prior on each hazard, independent exponential \
        censoring and administrative censoring at the horizon. A hazard that varies inside a \
        declared interval, another partition or prior, informative censoring, delayed entry and \
        competing causes were not measured; the intervals are pointwise, not a curve band. The \
        estimator checks the entry and censoring facets, the subject and arm counts, both \
        intervals and the draw count; the hazard model, the partition and the prior are declared, \
        not checked. The statement is the diagnostic estimate.design_posterior.graphless_support \
        on the result, recomputed by the artifact check from the support it carries; the \
        posterior row's own supported flag, the matrix status and the calibration slot are \
        unchanged. The frequentist bootstrap rows are separate constructions.",
}

crate::support::statement! {
    operation: GraphlessRoute::SequentialDrTwoPeriod,
    states: "Known sequential randomization over two periods with independent subjects and \
        caller-declared subject-excluded fold Q predictions on disjoint folds. Requires at least \
        300 subjects, at least 200 observed outcomes, at least 50 subjects whose realized \
        treatment matches the evaluated regime across both periods, per-period action probability \
        at least 0.4, conditional censoring survival at least 0.85, and an actually published \
        pointwise 95% interval. The single normal interval is conditional on the declared Q law; \
        Q training is not verified. Longer histories, fitted-Q uncertainty, g-formula, and MSM \
        intervals are not supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::SequentialDrThreePeriod,
    states: "Known sequential randomization over three periods with independent subjects and \
        caller-declared subject-excluded fold Q predictions on disjoint folds. Requires at least \
        800 subjects, at least 600 observed outcomes, at least 60 subjects whose realized \
        treatment matches the evaluated regime across all three periods, per-period action \
        probability at least 0.5, conditional censoring survival at least 0.95, and an actually \
        published pointwise 95% interval. The single normal interval is conditional on the \
        declared Q law; Q training is not verified. Four or more periods, fitted-Q uncertainty, \
        g-formula, and MSM intervals are not supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::FixedKnownQGFormula,
    states: "Two-period g-formula value under known sequential randomization from a \
        caller-declared fixed and known conditional period-reward (Q) law, with one outcome row \
        per independent subject. Requires at least 300 subjects, per-period action probability at \
        least 0.2, conditional censoring survival at least 0.8, a finite positive \
        independent-subject score variance, and an actually published pointwise 95% normal \
        interval. A 2,000-replication known-truth coverage test at 400 subjects confirms nominal \
        coverage of the population regime value. The single normal interval is conditional on the \
        declared fixed Q law and excludes all fitted-, selected-, or cross-fitted-Q uncertainty; \
        the caller separately attests the law is fixed and known. Longer horizons, any fitted-Q \
        uncertainty, the sequential doubly robust route, and MSM coefficient intervals are not \
        supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::AdditiveMsm,
    states: "Additive binary marginal structural mean over known sequential randomization with \
        stabilized sequential IPTW and subject-clustered CR1 sandwich standard errors, one \
        terminal outcome row per independent subject and at least two treatment periods. Requires \
        at least 300 subjects, at least 200 observed terminal outcomes, Kish effective weighted \
        sample size at least 150, per-period action probability at least 0.4, positive CR1 \
        standard errors, and actually published pointwise 95% intervals for the intercept and \
        every period coefficient. A 2,000-replication known-truth coverage test at 300 subjects \
        confirms nominal coverage of all reported coefficients. The intervals are separate \
        pointwise subject-clustered CR1 claims conditional on the declared stabilized-weight law; \
        simultaneous coverage, treatment interactions, unstabilized weights, the g-formula route, \
        and the sequential doubly robust route are not supported by this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::SequentialDrTwoPeriodBayesianBootstrap,
    states: "Prespecified two-period regime value under known sequential randomization and \
        Bayesian inference: the Bayesian bootstrap of the backward-recursive sequential doubly \
        robust subject scores, conditional on the supplied Q predictions, with the equal-tailed \
        95% posterior interval of the value. Requires exactly two periods, probabilities declared \
        known by design and equal to 0.5 at every decision (the smaller of the two action \
        probabilities is the row's threshold, so only a fair coin meets it), no censoring (every \
        censoring probability one, every history and outcome observed), Q predictions declared \
        subject-excluded with prediction folds equal to the subjects' own folds, at least 200 \
        independent subjects, and at least 2,000 posterior draws. The periods, the \
        known-by-design declaration, the absence of censoring and the fold ownership are read \
        from the query when the support key is derived, in the executor only; the subjects, the \
        probability and the draw count are the row's thresholds, stated with the row and \
        recomputed by the artifact check from what is stated. The interval was measured on 200 to \
        800 subjects with Q predictions that were fixed functions of each subject's own history \
        (the true Q functions times 0.75), not fitted: the scores were then independent across \
        subjects. Q predictions fitted on the other folds of the same sample (a cross-fit Q) make \
        the scores dependent, were not measured and are not covered by this row; the executor \
        reads the caller's subject-excluded declaration and the fold identities and cannot tell a \
        fixed function from such a fit, so a caller that supplies fitted predictions is outside \
        the row although the result states it. Three periods, unequal or history-dependent \
        probabilities, censoring and the other methods have no posterior row. The declared \
        probabilities identify the value; the prior supplies no identifying premise. The \
        statement is the diagnostic estimate.design_posterior.graphless_support on the result; \
        the section's graphless support status, the result's matrix status and its calibration \
        slot are unchanged (calibration not_measured at run time).",
}

crate::support::statement! {
    operation: GraphlessRoute::SequentialDrFourPeriod,
    states: "Known sequential randomization and conditional censoring survival over four \
        decisions with independent subjects, the same prespecified action schedule for each \
        subject, and caller-declared subject-excluded Q predictions on disjoint folds. \
        Publication requires at least 2400 subjects, 1800 observed terminal outcomes, and 75 \
        terminal-observed subjects whose actions match the entire schedule, with per-decision \
        regime-action probabilities of at least 0.45 and conditional censoring survival of at \
        least 0.95. The single pointwise 95% normal interval uses independent-subject score \
        variance, conditional on the declared Q law. The registered coverage study uses an \
        additive Gaussian terminal outcome, an always-treat regime, fair coins, 0.95 conditional \
        survival, and frozen external Q predictions at each of five fold indices. Publication and \
        conditional-on-publication coverage are also examined at the support thresholds. Q \
        fitting and uncertainty from policy selection are outside this claim.",
}

crate::support::statement! {
    operation: GraphlessRoute::FittedQInternalCrossfit,
    states: "Caller-declared binary-baseline additive Gaussian terminal law under two independent \
        fair-coin decisions with no censoring. The target is the always-treated regime. Both \
        alternating folds train on the other fold and standardize on their held-out subjects. The \
        result must publish a 95% percentile interval from all 199 whole-subject refits. The \
        repeated-sampling assay for this exact split is owed.",
}

crate::support::statement! {
    operation: GraphlessRoute::FittedQExternalSplit,
    states: "Caller-declared binary-baseline additive Gaussian terminal law under two independent \
        fair-coin decisions with no censoring. The target is the always-treated regime. Fold zero \
        alone trains, and fold one alone contributes to standardization. The result must publish \
        a 95% percentile interval from all 199 whole-subject refits. The repeated-sampling assay \
        for this exact split is owed.",
}

crate::support::statement! {
    operation: GraphlessRoute::FixedScheduleFamily,
    states: "Caller-declared four-schedule Gaussian terminal reward design under two fair-coin \
        decisions without censoring. Three paired comparisons against never treat use one common \
        max-t critical value. The publisher retains the full interval family formed with 199 \
        draws. Its repeated-sampling assay is owed.",
}

crate::support::statement! {
    operation: GraphlessRoute::LearnedScheduleUniqueOptimum,
    states: "Caller-declared four-schedule Gaussian terminal reward design under two fair-coin \
        decisions without censoring. The declared repeated-study law has one unique best \
        schedule. Alternating subjects separate training and held-out evaluation. The value \
        interval concerns the trained schedule on held-out subjects. The optimum set uses the \
        common max-t law of all six paired contrasts. The publisher retains the full interval \
        family formed with 199 draws. Its repeated-sampling assay is owed.",
}

crate::support::statement! {
    operation: GraphlessRoute::LearnedScheduleTiedOptima,
    states: "Caller-declared four-schedule Gaussian terminal reward design under two fair-coin \
        decisions without censoring. The declared repeated-study law has tied best schedules. \
        Alternating subjects separate training and held-out evaluation. The value interval \
        concerns the trained schedule on held-out subjects. The optimum set uses the common max-t \
        law of all six paired contrasts. The publisher retains the full interval family formed \
        with 199 draws. Its repeated-sampling assay is owed.",
}

crate::support::statement! {
    operation: GraphlessRoute::CrossfitContrastWald,
    states: "Observational two-decision panel, one row per independent subject: the contrast of \
        the regime that treats at both decisions against the regime that treats at neither, from \
        cross-fit augmented sequential scores, with the normal 95% interval of the mean contrast \
        score. Requires those two regimes (no other pair has a row), at least five cross-fit \
        folds none of which holds more than a fifth of the subjects rounded up (so every \
        propensity and conditional-mean model is trained on at least four fifths of them), at \
        least 200 subjects, and every fitted regime-action probability used in a score at least \
        0.05. The regimes and the folds are read from the query when the support key is derived, \
        in the executor and again by the artifact check; the subjects and the smallest fitted \
        probability are the row's thresholds: the artifact check recounts the subjects from the \
        retained scores and reads the probability the section reports, which it requires to be at \
        or above the declared floor. The interval was measured on 200 to 800 subjects with five \
        or ten balanced folds and an unbalanced eight-fold split, bounded histories, logistic \
        action probabilities between 0.25 and 0.75 and an outcome linear in the measured history, \
        so the logistic propensity and linear conditional-mean models were correctly specified; \
        two folds at 200 subjects cover below nominal and have no row. Misspecified nuisance \
        models, heavier-tailed histories, action probabilities nearer zero or one, more than two \
        decisions and the other regime pairs were not measured; that the nuisance models are \
        correctly specified is not checkable. Sequential exchangeability given the measured \
        history, positivity, consistency and no interference are declared, not derived. The \
        statement is the section's supported field; the result's matrix status stays off the \
        support matrix and its calibration slot stays not_measured.",
}

crate::support::statement! {
    operation: GraphlessRoute::CrossfitContrastBayesianBootstrap,
    states: "The same observational two-decision contrast under Bayesian inference: the modular \
        Bayesian bootstrap of the cross-fit augmented sequential scores, one Dirichlet weight \
        vector per draw shared by both regimes, with the equal-tailed 95% posterior interval of \
        the contrast. The posterior holds the cross-fit propensity and conditional-mean fits \
        fixed, so it carries the subject-law uncertainty of the score and not the sampling \
        uncertainty of the nuisance fits. Requires the always-treat against never-treat regimes, \
        at least five cross-fit folds none of which holds more than a fifth of the subjects \
        rounded up, at least 200 subjects, every fitted regime-action probability at least 0.05, \
        and at least 2,000 posterior draws. The regimes and the folds are read from the query \
        when the support key is derived, in the executor, and the artifact check requires them of \
        any sequential-contrast result that states this row, together with the stated subjects \
        being the retained scores' and the stated probability not exceeding the section's; the \
        draw count is checked at execution and stated with the row. The interval was measured on \
        200 to 800 subjects with five or ten balanced folds and an unbalanced eight-fold split, \
        bounded histories, logistic action probabilities between 0.25 and 0.75 and an outcome \
        linear in the measured history (correctly specified nuisance models) at 2,000 draws. \
        Misspecified nuisance models, fewer folds, action probabilities nearer zero or one and \
        the other regime pairs were not measured. Sequential exchangeability given the measured \
        history, positivity, consistency and no interference are declared, and the prior supplies \
        no identifying premise. The statement is the diagnostic \
        estimate.design_posterior.graphless_support on the result; the section's supported field \
        is the Wald row's and stays false, the result's matrix status stays off the support \
        matrix and its calibration slot stays not_measured.",
}

crate::support::statement! {
    operation: GraphlessRoute::HistoryMatchFixedB,
    states: "Nearest-neighbour contrast on the history-mean score, each treated unit matched with \
        replacement to a control of its own calendar period, with the period interval: the \
        Newey-West (Bartlett) standard error of the matched contrast over the matched periods and \
        the Kiefer-Vogelsang fixed-b 95% critical value at the share b = (lag + 1) / T of the \
        periods the bandwidth spans. The calendar periods are the sampling units (the row's \
        assignment unit), so the interval is for the expected matched contrast over periods drawn \
        the same way; it is not an interval for the effect on the units this sample happened to \
        match, for which it is conservative. Requires a declared period column, no caliper, no \
        sampling weights, every treated unit matched, at least 8 matched periods (the row's \
        blocks), at least 25 matched pairs in every matched period (the row's smallest block \
        count), and the published interval. The period column, the caliper, the weights and the \
        unmatched units are read from the query and the fit when the support key is derived, in \
        the executor and again by the artifact check, which recounts the periods and the pairs \
        from the retained pairs. The interval was measured on 8 periods of 75 to 200 independent \
        units each with about half treated, independent periods, and a unit effect linear in the \
        score, against the population mean effect on the treated; 25 is the expected 37 pairs of \
        a 75-unit period less its sampling spread. Fewer periods, thinner periods, serially \
        dependent periods (which the estimator allows for and no measurement exercised), a \
        caliper, sampling weights and unmatched treated units are outside the row; the \
        nearest-neighbour matching bias is not corrected and was 0.15 to 0.2 standard errors in \
        the measured design. That the mean history carries the confounding is the caller's \
        assumption, declared and not tested. The Abadie-Imbens standard error published beside \
        the interval is conditional on the scores and is not the row's claim. The statement is \
        the section's supported field; the result's matrix status stays off the support matrix \
        and its calibration slot stays not_measured.",
}

crate::support::statement! {
    operation: GraphlessRoute::HistoryMatchOutcomeModelPosterior,
    states: "Model-based effect on the treated under Bayesian inference: the conjugate posterior \
        of a Gaussian outcome model with calendar-period effects, the history-mean score and a \
        treatment-by-score interaction centred at the treated mean, whose treatment coefficient \
        is the effect on the treated units of the periods that hold both arms, with its \
        equal-tailed 95% posterior interval. It is a different estimand from the matched contrast \
        (no donor pairing) and its target is conditional on the realized design. Requires a \
        declared period column, no caliper, no sampling weights, every treated unit in the fit \
        (no period without a control), the default prior scale 10, at least 3 periods in the fit \
        (the row's blocks), at least 135 fitted units, at least 50 units in each arm, and at \
        least 2,000 posterior draws. The period column, the caliper, the weights, the unused \
        treated units and the prior scale are read when the support key is derived, in the \
        executor only; the periods, the units, the arms and the draw count are the row's \
        thresholds, stated with the row and recomputed by the artifact check from what is stated. \
        The interval was measured on 3 periods of 45 to 120 independent units each with data \
        generated inside the model class (an outcome linear in the score within a period, a \
        treatment effect linear in the score, homoskedastic Gaussian residuals), against the \
        design-conditional effect on the treated; 50 is the expected 67 units per arm at 135 \
        units less its sampling spread. An outcome nonlinear in the score, heteroskedastic or \
        non-Gaussian residuals, serially dependent periods, another prior scale and sampling \
        weights were not measured; that the outcome model is correctly specified is not \
        checkable. That the mean history carries the confounding is the caller's assumption, and \
        the prior supplies no identifying premise. The statement is the diagnostic \
        estimate.design_posterior.graphless_support on the result; the result's matrix status \
        stays off the support matrix and its calibration slot stays not_measured.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalTwoArmRatio,
    states: "Sequentially randomized two-arm unit-period panel with the mean functional under \
        frequentist inference: every decision carries its recorded assignment probability, which \
        may depend on the unit's own history, and is paired with the same unit's outcome lag \
        periods later, so carryover is inside the excursion target. Requires at least 150 \
        independent units (each unit's decisions form one independent sequence), at least 1,350 \
        analysed decision-outcome pairs, every realized assignment probability at least 0.35, \
        every decision whose outcome period exists analysed (no pair dropped by a missing-outcome \
        policy), no sampling weights, no outcome-misclassification correction, no declared serial \
        dependence, and a published pointwise 95% normal interval of the unit-clustered \
        Horvitz-Thompson ratio. The interval is pointwise for the excursion effect and each arm \
        mean; the quantile functional, the Bayesian posterior and every other excursion design \
        are separate routes that do not inherit this row. Independence between units and the \
        recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalTwoArmBayesianBootstrap,
    states: "Sequentially randomized two-arm unit-period panel with the mean functional under \
        Bayesian inference: every decision carries its recorded assignment probabilities, which \
        may depend on the unit's own history, and is paired with the same unit's outcome lag \
        periods later. Requires at least 150 independent units (each one independent sequence of \
        decisions), at least 1,350 analysed decision-outcome pairs, every realized assignment \
        probability at least 0.35, every decision whose outcome period exists analysed (no pair \
        dropped by a missing-outcome policy), no sampling weights, no outcome-misclassification \
        correction, no declared serial dependence, at least 1,000 posterior draws (a posterior \
        with fewer draws has no row: the count is checked when the support key is derived, in the \
        executor and again by the artifact check), and a published equal-tailed 95% posterior \
        interval for every coordinate. The posterior is the cluster Bayesian bootstrap of the \
        Horvitz-Thompson ratio: Dirichlet weights over the independent sequences with the \
        recorded assignment law held fixed, so the prior supplies no identifying premise. The \
        interval scored against the known value is the posterior interval of the excursion effect \
        (`excursion_effect`) on a two-arm panel of ten periods at lag one whose treatment \
        probability (0.35 or 0.65) depends on the unit's previous outcome, with carryover inside \
        the target. Repeated-sampling coverage is measured for that one coordinate only: the \
        other coordinates' posterior intervals are formed from the same draws and are not \
        measured, and no simultaneous or multiplicity-adjusted statement is part of this row. The \
        frequentist interval is a separate row; the multi-arm, categorical, factorial, \
        interference, dose and quantile designs are separate rows that do not inherit this one. \
        Independence between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalMultiArmRatio,
    states: "Sequentially randomized multi-arm unit-period panel with the mean functional under \
        frequentist inference: every decision carries its recorded assignment probabilities, \
        which may depend on the unit's own history, and is paired with the same unit's outcome \
        lag periods later. Requires at least 125 independent units (each one independent sequence \
        of decisions), at least 750 analysed decision-outcome pairs, every realized arm \
        probability at least 0.2, every decision whose outcome period exists analysed (no pair \
        dropped by a missing-outcome policy), no sampling weights, no outcome-misclassification \
        correction, no declared serial dependence, and a published pointwise 95% normal interval \
        of the cluster-robust Horvitz-Thompson ratio for every coordinate. The interval scored \
        against the known value is that of the contrast of the second arm against the reference \
        arm (`contrast:mid-low`) on a three-arm panel of six periods at lag zero whose \
        probability row alternates between (0.5, 0.25, 0.25) and (0.2, 0.4, 0.4). \
        Repeated-sampling coverage is measured for that one coordinate only: the other \
        coordinates' intervals are formed by the same construction and are not measured, and the \
        sup-t band and the Holm-adjusted p-values are not part of this row. The Bayesian \
        posterior is a separate row; designs with more than three arms are admitted by the same \
        thresholds but were not measured; the categorical, factorial, interference, dose and \
        quantile designs are separate rows that do not inherit this one. Independence between \
        units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalMultiArmBayesianBootstrap,
    states: "Sequentially randomized multi-arm unit-period panel with the mean functional under \
        Bayesian inference: every decision carries its recorded assignment probabilities, which \
        may depend on the unit's own history, and is paired with the same unit's outcome lag \
        periods later. Requires at least 125 independent units (each one independent sequence of \
        decisions), at least 750 analysed decision-outcome pairs, every realized arm probability \
        at least 0.2, every decision whose outcome period exists analysed (no pair dropped by a \
        missing-outcome policy), no sampling weights, no outcome-misclassification correction, no \
        declared serial dependence, at least 1,000 posterior draws (a posterior with fewer draws \
        has no row: the count is checked when the support key is derived, in the executor and \
        again by the artifact check), and a published equal-tailed 95% posterior interval for \
        every coordinate. The posterior is the cluster Bayesian bootstrap of the Horvitz-Thompson \
        ratio: Dirichlet weights over the independent sequences with the recorded assignment law \
        held fixed, so the prior supplies no identifying premise. The interval scored against the \
        known value is the posterior interval of the contrast of the second arm against the \
        reference arm (`contrast:mid-low`) on a three-arm panel of six periods at lag zero whose \
        probability row alternates between (0.5, 0.25, 0.25) and (0.2, 0.4, 0.4). \
        Repeated-sampling coverage is measured for that one coordinate only: the other \
        coordinates' posterior intervals are formed from the same draws and are not measured, and \
        no simultaneous or multiplicity-adjusted statement is part of this row. The frequentist \
        interval is a separate row; designs with more than three arms are admitted by the same \
        thresholds but were not measured; the categorical, factorial, interference, dose and \
        quantile designs are separate rows that do not inherit this one. Independence between \
        units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalCategoricalRatio,
    states: "Sequentially randomized ordered categorical unit-period panel with the mean \
        functional under frequentist inference: every decision carries its recorded assignment \
        probabilities, which may depend on the unit's own history, and is paired with the same \
        unit's outcome lag periods later. Requires at least 125 independent units (each one \
        independent sequence of decisions), at least 750 analysed decision-outcome pairs, every \
        realized level probability at least 0.2, every decision whose outcome period exists \
        analysed (no pair dropped by a missing-outcome policy), no sampling weights, no \
        outcome-misclassification correction, no declared serial dependence, and a published \
        pointwise 95% normal interval of the cluster-robust Horvitz-Thompson ratio for every \
        coordinate. The interval scored against the known value is that of the ordered step from \
        the second to the third level (`step:high-mid`) on a three-level ordered panel of six \
        periods at lag zero whose probability row alternates between (0.5, 0.25, 0.25) and (0.2, \
        0.4, 0.4). Repeated-sampling coverage is measured for that one coordinate only: the other \
        coordinates' intervals are formed by the same construction and are not measured, and the \
        sup-t band and the Holm-adjusted p-values are not part of this row. The Bayesian \
        posterior is a separate row; unordered levels and more than three levels are admitted by \
        the same thresholds but were not measured; the multi-arm, factorial, interference, dose \
        and quantile designs are separate rows that do not inherit this one. Independence between \
        units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalCategoricalBayesianBootstrap,
    states: "Sequentially randomized ordered categorical unit-period panel with the mean \
        functional under Bayesian inference: every decision carries its recorded assignment \
        probabilities, which may depend on the unit's own history, and is paired with the same \
        unit's outcome lag periods later. Requires at least 125 independent units (each one \
        independent sequence of decisions), at least 750 analysed decision-outcome pairs, every \
        realized level probability at least 0.2, every decision whose outcome period exists \
        analysed (no pair dropped by a missing-outcome policy), no sampling weights, no \
        outcome-misclassification correction, no declared serial dependence, at least 1,000 \
        posterior draws (a posterior with fewer draws has no row: the count is checked when the \
        support key is derived, in the executor and again by the artifact check), and a published \
        equal-tailed 95% posterior interval for every coordinate. The posterior is the cluster \
        Bayesian bootstrap of the Horvitz-Thompson ratio: Dirichlet weights over the independent \
        sequences with the recorded assignment law held fixed, so the prior supplies no \
        identifying premise. The interval scored against the known value is the posterior \
        interval of the ordered step from the second to the third level (`step:high-mid`) on a \
        three-level ordered panel of six periods at lag zero whose probability row alternates \
        between (0.5, 0.25, 0.25) and (0.2, 0.4, 0.4). Repeated-sampling coverage is measured for \
        that one coordinate only: the other coordinates' posterior intervals are formed from the \
        same draws and are not measured, and no simultaneous or multiplicity-adjusted statement \
        is part of this row. The frequentist interval is a separate row; unordered levels and \
        more than three levels are admitted by the same thresholds but were not measured; the \
        multi-arm, factorial, interference, dose and quantile designs are separate rows that do \
        not inherit this one. Independence between units and the recorded probabilities are \
        declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalFactorialRatio,
    states: "Sequentially randomized two-factor factorial unit-period panel with the mean \
        functional under frequentist inference: every decision carries its recorded assignment \
        probabilities, which may depend on the unit's own history, and is paired with the same \
        unit's outcome lag periods later. Requires at least 150 independent units (each one \
        independent sequence of decisions), at least 750 analysed decision-outcome pairs, every \
        realized cell probability (the product of the two realized factor probabilities) at least \
        0.2, every decision whose outcome period exists analysed (no pair dropped by a \
        missing-outcome policy), no sampling weights, no outcome-misclassification correction, no \
        declared serial dependence, and a published pointwise 95% normal interval of the \
        cluster-robust Horvitz-Thompson ratio for every coordinate. The interval scored against \
        the known value is that of the main effect of the first factor, averaged over the second \
        (`main_effect:first`) on a panel of five periods at lag zero whose two binary factors are \
        assigned independently with probabilities 0.5 and 0.4. Repeated-sampling coverage is \
        measured for that one coordinate only: the other coordinates' intervals are formed by the \
        same construction and are not measured, and the sup-t band and the Holm-adjusted p-values \
        are not part of this row. The Bayesian posterior is a separate row; the second main \
        effect and the interaction are not measured; the two-arm, multi-arm, categorical, \
        interference, dose and quantile designs are separate rows that do not inherit this one. \
        Independence between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalFactorialBayesianBootstrap,
    states: "Sequentially randomized two-factor factorial unit-period panel with the mean \
        functional under Bayesian inference: every decision carries its recorded assignment \
        probabilities, which may depend on the unit's own history, and is paired with the same \
        unit's outcome lag periods later. Requires at least 150 independent units (each one \
        independent sequence of decisions), at least 750 analysed decision-outcome pairs, every \
        realized cell probability (the product of the two realized factor probabilities) at least \
        0.2, every decision whose outcome period exists analysed (no pair dropped by a \
        missing-outcome policy), no sampling weights, no outcome-misclassification correction, no \
        declared serial dependence, at least 1,000 posterior draws (a posterior with fewer draws \
        has no row: the count is checked when the support key is derived, in the executor and \
        again by the artifact check), and a published equal-tailed 95% posterior interval for \
        every coordinate. The posterior is the cluster Bayesian bootstrap of the Horvitz-Thompson \
        ratio: Dirichlet weights over the independent sequences with the recorded assignment law \
        held fixed, so the prior supplies no identifying premise. The interval scored against the \
        known value is the posterior interval of the main effect of the first factor, averaged \
        over the second (`main_effect:first`) on a panel of five periods at lag zero whose two \
        binary factors are assigned independently with probabilities 0.5 and 0.4. \
        Repeated-sampling coverage is measured for that one coordinate only: the other \
        coordinates' posterior intervals are formed from the same draws and are not measured, and \
        no simultaneous or multiplicity-adjusted statement is part of this row. The frequentist \
        interval is a separate row; the second main effect and the interaction are not measured; \
        the two-arm, multi-arm, categorical, interference, dose and quantile designs are separate \
        rows that do not inherit this one. Independence between units and the recorded \
        probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalInterferenceRatio,
    states: "Sequentially randomized within-cluster interference unit-period panel with the mean \
        functional under frequentist inference: every decision carries its recorded assignment \
        probabilities, which may depend on the unit's own history, and is paired with the same \
        unit's outcome lag periods later. Requires at least 150 independent interference clusters \
        (each one independent sequence of decisions), at least 1,200 analysed decision-outcome \
        pairs, every realized exposure probability (own assignment times the any-treated-peer \
        event) at least 0.25, every decision whose outcome period exists analysed (no pair \
        dropped by a missing-outcome policy), no sampling weights, no outcome-misclassification \
        correction, no declared serial dependence, and a published pointwise 95% normal interval \
        of the cluster-robust Horvitz-Thompson ratio for every coordinate. The interval scored \
        against the known value is that of the direct effect (`direct_effect`) on a panel of \
        two-member interference clusters over four periods at lag zero with treatment probability \
        0.5. Repeated-sampling coverage is measured for that one coordinate only: the other \
        coordinates' intervals are formed by the same construction and are not measured, and the \
        sup-t band and the Holm-adjusted p-values are not part of this row. The Bayesian \
        posterior is a separate row; the spillover and total effects, and clusters of more than \
        two members, are not measured; the two-arm, multi-arm, categorical, factorial, dose and \
        quantile designs are separate rows that do not inherit this one. Independence between \
        units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalInterferenceBayesianBootstrap,
    states: "Sequentially randomized within-cluster interference unit-period panel with the mean \
        functional under Bayesian inference: every decision carries its recorded assignment \
        probabilities, which may depend on the unit's own history, and is paired with the same \
        unit's outcome lag periods later. Requires at least 150 independent interference clusters \
        (each one independent sequence of decisions), at least 1,200 analysed decision-outcome \
        pairs, every realized exposure probability (own assignment times the any-treated-peer \
        event) at least 0.25, every decision whose outcome period exists analysed (no pair \
        dropped by a missing-outcome policy), no sampling weights, no outcome-misclassification \
        correction, no declared serial dependence, at least 1,000 posterior draws (a posterior \
        with fewer draws has no row: the count is checked when the support key is derived, in the \
        executor and again by the artifact check), and a published equal-tailed 95% posterior \
        interval for every coordinate. The posterior is the cluster Bayesian bootstrap of the \
        Horvitz-Thompson ratio: Dirichlet weights over the independent sequences with the \
        recorded assignment law held fixed, so the prior supplies no identifying premise. The \
        interval scored against the known value is the posterior interval of the direct effect \
        (`direct_effect`) on a panel of two-member interference clusters over four periods at lag \
        zero with treatment probability 0.5. Repeated-sampling coverage is measured for that one \
        coordinate only: the other coordinates' posterior intervals are formed from the same \
        draws and are not measured, and no simultaneous or multiplicity-adjusted statement is \
        part of this row. The frequentist interval is a separate row; the spillover and total \
        effects, and clusters of more than two members, are not measured; the two-arm, multi-arm, \
        categorical, factorial, dose and quantile designs are separate rows that do not inherit \
        this one. Independence between units and the recorded probabilities are declared, not \
        tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalContinuousDoseRatio,
    states: "Sequentially randomized continuous-dose unit-period panel under frequentist \
        inference: every decision carries the recorded density of its realized dose, and the \
        target is the kernel-smoothed contrast of two doses with a Gaussian kernel of the \
        declared bandwidth, which is part of the target (the smoothed response over the dose \
        support, not the dose response itself). Requires at least 150 independent units (each one \
        independent sequence of decisions), at least 1,200 analysed decision-outcome pairs, and \
        at least 180 expected decisions per bandwidth of dose at the thinnest recorded density \
        (analysed pairs times the smallest recorded density times the bandwidth, read from the \
        query), and a published pointwise 95% normal interval of the cluster-robust \
        inverse-density kernel ratio for every coordinate. The interval scored against the known \
        value is that of the smoothed contrast (`smoothed_contrast:1.2-0.8`, of doses 1.2 and \
        0.8) on a panel of eight periods at lag zero with doses uniform on (0, 2) (density 0.5), \
        bandwidth 0.3 and a quadratic dose response. Repeated-sampling coverage is measured for \
        that one coordinate only: the other coordinates' intervals are formed by the same \
        construction and are not measured, and the sup-t band and the Holm-adjusted p-values are \
        not part of this row. The two smoothed responses beside the contrast are not measured. \
        Dose densities that vary with the history, target doses within two bandwidths of the edge \
        of the dose support and other bandwidth-to-support ratios are admitted by the same \
        thresholds and were not measured. The Bayesian posterior and the other dose targets are \
        separate rows that do not inherit this one. Independence between units and the recorded \
        dose density are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalContinuousDoseBayesianBootstrap,
    states: "Sequentially randomized continuous-dose unit-period panel under Bayesian inference: \
        every decision carries the recorded density of its realized dose, and the target is the \
        kernel-smoothed contrast of two doses with a Gaussian kernel of the declared bandwidth, \
        which is part of the target (the smoothed response over the dose support, not the dose \
        response itself). Requires at least 150 independent units (each one independent sequence \
        of decisions), at least 1,200 analysed decision-outcome pairs, and at least 180 expected \
        decisions per bandwidth of dose at the thinnest recorded density (analysed pairs times \
        the smallest recorded density times the bandwidth, read from the query), at least 1,000 \
        posterior draws (a posterior with fewer draws has no row: the count is checked when the \
        support key is derived, in the executor and again by the artifact check), and a published \
        equal-tailed 95% posterior interval for every coordinate. The posterior is the cluster \
        Bayesian bootstrap: Dirichlet weights over the independent sequences re-evaluate the \
        kernel ratio, the recorded dose density held fixed, so the prior supplies no identifying \
        premise. The interval scored against the known value is the posterior interval of the \
        smoothed contrast (`smoothed_contrast:1.2-0.8`, of doses 1.2 and 0.8) on a panel of eight \
        periods at lag zero with doses uniform on (0, 2) (density 0.5), bandwidth 0.3 and a \
        quadratic dose response. Repeated-sampling coverage is measured for that one coordinate \
        only: the other coordinates' posterior intervals are formed from the same draws and are \
        not measured, and no simultaneous or multiplicity-adjusted statement is part of this row. \
        The two smoothed responses beside the contrast are not measured. Dose densities that vary \
        with the history, target doses within two bandwidths of the edge of the dose support and \
        other bandwidth-to-support ratios are admitted by the same thresholds and were not \
        measured. The frequentist interval and the other dose targets are separate rows that do \
        not inherit this one. Independence between units and the recorded dose density are \
        declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalSmoothedDoseRatio,
    states: "Sequentially randomized continuous-dose unit-period panel under frequentist \
        inference: every decision carries the recorded density of its realized dose, and the \
        target is the kernel-smoothed dose response on a grid with a Gaussian kernel of the \
        declared bandwidth, which is part of the target (the smoothed response over the dose \
        support, not the dose response itself). Requires at least 150 independent units (each one \
        independent sequence of decisions), at least 1,200 analysed decision-outcome pairs, and \
        at least 180 expected decisions per bandwidth of dose at the thinnest recorded density \
        (analysed pairs times the smallest recorded density times the bandwidth, read from the \
        query), and a published pointwise 95% normal interval of the cluster-robust \
        inverse-density kernel ratio for every coordinate. The interval scored against the known \
        value is that of the smoothed response at the middle grid dose (`smoothed_response@1`, at \
        dose 1.0 of the grid (0.5, 1.0, 1.5)) on a panel of eight periods at lag zero with doses \
        uniform on (0, 2) (density 0.5), bandwidth 0.3 and a quadratic dose response. \
        Repeated-sampling coverage is measured for that one coordinate only: the other \
        coordinates' intervals are formed by the same construction and are not measured, and the \
        sup-t band and the Holm-adjusted p-values are not part of this row. The other grid doses \
        are not measured. Dose densities that vary with the history, target doses within two \
        bandwidths of the edge of the dose support and other bandwidth-to-support ratios are \
        admitted by the same thresholds and were not measured. The Bayesian posterior and the \
        other dose targets are separate rows that do not inherit this one. Independence between \
        units and the recorded dose density are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalSmoothedDoseBayesianBootstrap,
    states: "Sequentially randomized continuous-dose unit-period panel under Bayesian inference: \
        every decision carries the recorded density of its realized dose, and the target is the \
        kernel-smoothed dose response on a grid with a Gaussian kernel of the declared bandwidth, \
        which is part of the target (the smoothed response over the dose support, not the dose \
        response itself). Requires at least 150 independent units (each one independent sequence \
        of decisions), at least 1,200 analysed decision-outcome pairs, and at least 180 expected \
        decisions per bandwidth of dose at the thinnest recorded density (analysed pairs times \
        the smallest recorded density times the bandwidth, read from the query), at least 1,000 \
        posterior draws (a posterior with fewer draws has no row: the count is checked when the \
        support key is derived, in the executor and again by the artifact check), and a published \
        equal-tailed 95% posterior interval for every coordinate. The posterior is the cluster \
        Bayesian bootstrap: Dirichlet weights over the independent sequences re-evaluate the \
        kernel ratio, the recorded dose density held fixed, so the prior supplies no identifying \
        premise. The interval scored against the known value is the posterior interval of the \
        smoothed response at the middle grid dose (`smoothed_response@1`, at dose 1.0 of the grid \
        (0.5, 1.0, 1.5)) on a panel of eight periods at lag zero with doses uniform on (0, 2) \
        (density 0.5), bandwidth 0.3 and a quadratic dose response. Repeated-sampling coverage is \
        measured for that one coordinate only: the other coordinates' posterior intervals are \
        formed from the same draws and are not measured, and no simultaneous or \
        multiplicity-adjusted statement is part of this row. The other grid doses are not \
        measured. Dose densities that vary with the history, target doses within two bandwidths \
        of the edge of the dose support and other bandwidth-to-support ratios are admitted by the \
        same thresholds and were not measured. The frequentist interval and the other dose \
        targets are separate rows that do not inherit this one. Independence between units and \
        the recorded dose density are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalDoseGridBiasAware,
    states: "Sequentially randomized continuous-dose unit-period panel under frequentist \
        inference: every decision carries the recorded density of its realized dose, and the \
        target is the inverse-density weighted local-quadratic level of the dose response on a \
        grid with a Gaussian kernel of the declared bandwidth. Requires at least 150 independent \
        units (each one independent sequence of decisions), at least 1,200 analysed \
        decision-outcome pairs, and at least 180 expected decisions per bandwidth of dose at the \
        thinnest recorded density (analysed pairs times the smallest recorded density times the \
        bandwidth, read from the query), the level and not the derivative, and a declared \
        third-derivative bound of exactly zero: the smoothing bias is then declared absent, and a \
        positive bound or the derivative has no row, and a published pointwise 95% normal \
        interval of the cluster-robust local-quadratic smoother (the bias-aware interval at a \
        zero bias bound) for every coordinate. The interval scored against the known value is \
        that of the level at the middle grid dose (`level@1`, at dose 1.0 of the grid (0.5, 1.0, \
        1.5)) on a panel of eight periods at lag zero with doses uniform on (0, 2) (density 0.5), \
        bandwidth 0.3 and a quadratic dose response. Repeated-sampling coverage is measured for \
        that one coordinate only: the other coordinates' intervals are formed by the same \
        construction and are not measured, and the sup-t band and the Holm-adjusted p-values are \
        not part of this row. The other grid doses are not measured. Dose densities that vary \
        with the history, target doses within two bandwidths of the edge of the dose support and \
        other bandwidth-to-support ratios are admitted by the same thresholds and were not \
        measured. The Bayesian posterior and the other dose targets are separate rows that do not \
        inherit this one. Independence between units and the recorded dose density are declared, \
        not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalMultiArmRatioSupT,
    states: "Simultaneous 95% Gaussian multiplier sup-t band over the contrasts of every arm \
        against the reference arm (`contrast:<arm>-<reference>`) of a sequentially randomized \
        multi-arm unit-period panel with the mean functional under frequentist inference, every \
        decision carrying its recorded assignment probabilities, which may depend on the unit's \
        own history, and paired with the same unit's outcome lag periods later, published beside \
        the pointwise intervals of the same fit. The band half-width of each band coordinate is \
        the critical value times its cluster-robust standard error; the critical value is the \
        Monte Carlo 95% point, over 2,000 Gaussian multiplier replicates with one standard normal \
        multiplier per independent unit, of the largest absolute multiplier sum standardized by \
        its standard error over the band coordinates, so the band targets simultaneous 95% \
        coverage of every band coordinate jointly. The critical value carries the Monte Carlo \
        error of those 2,000 replicates. Requires the support of the pointwise row: at least 125 \
        independent units (each one independent sequence of decisions), at least 750 analysed \
        decision-outcome pairs, every realized arm probability at least 0.2, every decision whose \
        outcome period exists analysed (no pair dropped by a missing-outcome policy), no sampling \
        weights, no outcome-misclassification correction, no declared serial dependence, and a \
        published pointwise 95% normal interval for every coordinate. Coverage is scored as joint \
        coverage of the two contrasts on a three-arm panel of six periods at lag zero whose \
        probability row alternates between (0.5, 0.25, 0.25) and (0.2, 0.4, 0.4). The arm means \
        are not band coordinates. Designs with more than three arms are admitted by the same \
        thresholds but were not measured. The pointwise intervals, the Holm-adjusted p-values and \
        the Bayesian posterior are separate rows that do not inherit this one. Independence \
        between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalMultiArmRatioHolm,
    states: "Holm-adjusted two-sided p-values of the family of the contrasts of every arm against \
        the reference arm (`contrast:<arm>-<reference>`) of a sequentially randomized multi-arm \
        unit-period panel with the mean functional under frequentist inference, every decision \
        carrying its recorded assignment probabilities, which may depend on the unit's own \
        history, and paired with the same unit's outcome lag periods later, published beside the \
        pointwise intervals of the same fit. Each raw p-value is the two-sided normal p-value of \
        the estimate over its cluster-robust standard error, and the adjusted p-values are Holm's \
        step-down values: the running maximum, in increasing order of the raw p-values, of the \
        raw value times the number of family contrasts not yet passed, capped at one. Rejecting \
        every family contrast whose adjusted p-value is at most alpha controls the family-wise \
        error at alpha asymptotically, whichever family contrasts are zero. Requires the support \
        of the pointwise row: at least 125 independent units (each one independent sequence of \
        decisions), at least 750 analysed decision-outcome pairs, every realized arm probability \
        at least 0.2, every decision whose outcome period exists analysed (no pair dropped by a \
        missing-outcome policy), no sampling weights, no outcome-misclassification correction, no \
        declared serial dependence, and a published pointwise 95% normal interval for every \
        coordinate. The statement is scored as the family-wise error at 0.05 on the same \
        three-arm panel with no arm effect. The arm means are not family coordinates. Designs \
        with more than three arms are admitted by the same thresholds but were not measured. The \
        pointwise intervals, the sup-t band and the Bayesian posterior are separate rows that do \
        not inherit this one. Independence between units and the recorded probabilities are \
        declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalCategoricalRatioSupT,
    states: "Simultaneous 95% Gaussian multiplier sup-t band over the contrasts of every level \
        against the reference level (`contrast:<level>-<reference>`) of a sequentially randomized \
        ordered categorical unit-period panel with the mean functional under frequentist \
        inference, every decision carrying its recorded assignment probabilities, which may \
        depend on the unit's own history, and paired with the same unit's outcome lag periods \
        later, published beside the pointwise intervals of the same fit. The band half-width of \
        each band coordinate is the critical value times its cluster-robust standard error; the \
        critical value is the Monte Carlo 95% point, over 2,000 Gaussian multiplier replicates \
        with one standard normal multiplier per independent unit, of the largest absolute \
        multiplier sum standardized by its standard error over the band coordinates, so the band \
        targets simultaneous 95% coverage of every band coordinate jointly. The critical value \
        carries the Monte Carlo error of those 2,000 replicates. Requires the support of the \
        pointwise row: at least 125 independent units (each one independent sequence of \
        decisions), at least 750 analysed decision-outcome pairs, every realized level \
        probability at least 0.2, every decision whose outcome period exists analysed (no pair \
        dropped by a missing-outcome policy), no sampling weights, no outcome-misclassification \
        correction, no declared serial dependence, and a published pointwise 95% normal interval \
        for every coordinate. Coverage is scored as joint coverage of the two contrasts on a \
        three-level ordered panel of six periods at lag zero whose probability row alternates \
        between (0.5, 0.25, 0.25) and (0.2, 0.4, 0.4). The ordered steps between adjacent levels \
        and the level means are not band coordinates. Unordered levels and more than three levels \
        are admitted by the same thresholds but were not measured. The pointwise intervals, the \
        Holm-adjusted p-values and the Bayesian posterior are separate rows that do not inherit \
        this one. Independence between units and the recorded probabilities are declared, not \
        tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalCategoricalRatioHolm,
    states: "Holm-adjusted two-sided p-values of the family of the contrasts of every level \
        against the reference level (`contrast:<level>-<reference>`) of a sequentially randomized \
        ordered categorical unit-period panel with the mean functional under frequentist \
        inference, every decision carrying its recorded assignment probabilities, which may \
        depend on the unit's own history, and paired with the same unit's outcome lag periods \
        later, published beside the pointwise intervals of the same fit. Each raw p-value is the \
        two-sided normal p-value of the estimate over its cluster-robust standard error, and the \
        adjusted p-values are Holm's step-down values: the running maximum, in increasing order \
        of the raw p-values, of the raw value times the number of family contrasts not yet \
        passed, capped at one. Rejecting every family contrast whose adjusted p-value is at most \
        alpha controls the family-wise error at alpha asymptotically, whichever family contrasts \
        are zero. Requires the support of the pointwise row: at least 125 independent units (each \
        one independent sequence of decisions), at least 750 analysed decision-outcome pairs, \
        every realized level probability at least 0.2, every decision whose outcome period exists \
        analysed (no pair dropped by a missing-outcome policy), no sampling weights, no \
        outcome-misclassification correction, no declared serial dependence, and a published \
        pointwise 95% normal interval for every coordinate. The statement is scored as the \
        family-wise error at 0.05 on the same three-level panel with no level effect. The ordered \
        steps between adjacent levels and the level means are not family coordinates. Unordered \
        levels and more than three levels are admitted by the same thresholds but were not \
        measured. The pointwise intervals, the sup-t band and the Bayesian posterior are separate \
        rows that do not inherit this one. Independence between units and the recorded \
        probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalFactorialRatioSupT,
    states: "Simultaneous 95% Gaussian multiplier sup-t band over the two main effects, each \
        averaged over the other factor, and the interaction (`main_effect:first`, \
        `main_effect:second`, `interaction`) of a sequentially randomized two-factor factorial \
        unit-period panel with the mean functional under frequentist inference, every decision \
        carrying its recorded assignment probabilities, which may depend on the unit's own \
        history, and paired with the same unit's outcome lag periods later, published beside the \
        pointwise intervals of the same fit. The band half-width of each band coordinate is the \
        critical value times its cluster-robust standard error; the critical value is the Monte \
        Carlo 95% point, over 2,000 Gaussian multiplier replicates with one standard normal \
        multiplier per independent unit, of the largest absolute multiplier sum standardized by \
        its standard error over the band coordinates, so the band targets simultaneous 95% \
        coverage of every band coordinate jointly. The critical value carries the Monte Carlo \
        error of those 2,000 replicates. Requires the support of the pointwise row: at least 150 \
        independent units (each one independent sequence of decisions), at least 750 analysed \
        decision-outcome pairs, every realized cell probability (the product of the two realized \
        factor probabilities) at least 0.2, every decision whose outcome period exists analysed \
        (no pair dropped by a missing-outcome policy), no sampling weights, no \
        outcome-misclassification correction, no declared serial dependence, and a published \
        pointwise 95% normal interval for every coordinate. Coverage is scored as joint coverage \
        of the two main effects and the interaction on a panel of five periods at lag zero whose \
        two binary factors are assigned independently with probabilities 0.5 and 0.4. The cell \
        means are not band coordinates. The pointwise intervals, the Holm-adjusted p-values and \
        the Bayesian posterior are separate rows that do not inherit this one. Independence \
        between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalFactorialRatioHolm,
    states: "Holm-adjusted two-sided p-values of the family of the two main effects, each \
        averaged over the other factor, and the interaction (`main_effect:first`, \
        `main_effect:second`, `interaction`) of a sequentially randomized two-factor factorial \
        unit-period panel with the mean functional under frequentist inference, every decision \
        carrying its recorded assignment probabilities, which may depend on the unit's own \
        history, and paired with the same unit's outcome lag periods later, published beside the \
        pointwise intervals of the same fit. Each raw p-value is the two-sided normal p-value of \
        the estimate over its cluster-robust standard error, and the adjusted p-values are Holm's \
        step-down values: the running maximum, in increasing order of the raw p-values, of the \
        raw value times the number of family contrasts not yet passed, capped at one. Rejecting \
        every family contrast whose adjusted p-value is at most alpha controls the family-wise \
        error at alpha asymptotically, whichever family contrasts are zero. Requires the support \
        of the pointwise row: at least 150 independent units (each one independent sequence of \
        decisions), at least 750 analysed decision-outcome pairs, every realized cell probability \
        (the product of the two realized factor probabilities) at least 0.2, every decision whose \
        outcome period exists analysed (no pair dropped by a missing-outcome policy), no sampling \
        weights, no outcome-misclassification correction, no declared serial dependence, and a \
        published pointwise 95% normal interval for every coordinate. The statement is scored as \
        the family-wise error at 0.05 on the same panel with neither factor nor their interaction \
        having an effect. The cell means are not family coordinates. The pointwise intervals, the \
        sup-t band and the Bayesian posterior are separate rows that do not inherit this one. \
        Independence between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalInterferenceRatioSupT,
    states: "Simultaneous 95% Gaussian multiplier sup-t band over the direct, spillover and total \
        effects (`direct_effect`, `spillover_effect`, `total_effect`) of a sequentially \
        randomized within-cluster interference unit-period panel with the mean functional under \
        frequentist inference, every decision carrying its recorded assignment probabilities, \
        which may depend on the unit's own history, and paired with the same unit's outcome lag \
        periods later, published beside the pointwise intervals of the same fit. The band \
        half-width of each band coordinate is the critical value times its cluster-robust \
        standard error; the critical value is the Monte Carlo 95% point, over 2,000 Gaussian \
        multiplier replicates with one standard normal multiplier per independent interference \
        cluster, of the largest absolute multiplier sum standardized by its standard error over \
        the band coordinates, so the band targets simultaneous 95% coverage of every band \
        coordinate jointly. The critical value carries the Monte Carlo error of those 2,000 \
        replicates. Requires the support of the pointwise row: at least 150 independent \
        interference clusters (each one independent sequence of decisions), at least 1,200 \
        analysed decision-outcome pairs, every realized exposure probability (own assignment \
        times the any-treated-peer event) at least 0.25, every decision whose outcome period \
        exists analysed (no pair dropped by a missing-outcome policy), no sampling weights, no \
        outcome-misclassification correction, no declared serial dependence, and a published \
        pointwise 95% normal interval for every coordinate. Coverage is scored as joint coverage \
        of the three effects on a panel of two-member interference clusters over four periods at \
        lag zero with treatment probability 0.5. The exposure means are not band coordinates. \
        Clusters of more than two members are admitted by the same thresholds but were not \
        measured. The pointwise intervals, the Holm-adjusted p-values and the Bayesian posterior \
        are separate rows that do not inherit this one. Independence between units and the \
        recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalInterferenceRatioHolm,
    states: "Holm-adjusted two-sided p-values of the family of the direct, spillover and total \
        effects (`direct_effect`, `spillover_effect`, `total_effect`) of a sequentially \
        randomized within-cluster interference unit-period panel with the mean functional under \
        frequentist inference, every decision carrying its recorded assignment probabilities, \
        which may depend on the unit's own history, and paired with the same unit's outcome lag \
        periods later, published beside the pointwise intervals of the same fit. Each raw p-value \
        is the two-sided normal p-value of the estimate over its cluster-robust standard error, \
        and the adjusted p-values are Holm's step-down values: the running maximum, in increasing \
        order of the raw p-values, of the raw value times the number of family contrasts not yet \
        passed, capped at one. Rejecting every family contrast whose adjusted p-value is at most \
        alpha controls the family-wise error at alpha asymptotically, whichever family contrasts \
        are zero. Requires the support of the pointwise row: at least 150 independent \
        interference clusters (each one independent sequence of decisions), at least 1,200 \
        analysed decision-outcome pairs, every realized exposure probability (own assignment \
        times the any-treated-peer event) at least 0.25, every decision whose outcome period \
        exists analysed (no pair dropped by a missing-outcome policy), no sampling weights, no \
        outcome-misclassification correction, no declared serial dependence, and a published \
        pointwise 95% normal interval for every coordinate. The statement is scored as the \
        family-wise error at 0.05 on the same panel with no direct or spillover effect. The \
        exposure means are not family coordinates. Clusters of more than two members are admitted \
        by the same thresholds but were not measured. The pointwise intervals, the sup-t band and \
        the Bayesian posterior are separate rows that do not inherit this one. Independence \
        between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalSmoothedDoseRatioSupT,
    states: "Simultaneous 95% Gaussian multiplier sup-t band over every grid dose of the smoothed \
        response (`smoothed_response@<dose>`), for a grid of at least two doses of a sequentially \
        randomized continuous-dose unit-period panel under frequentist inference, every decision \
        carrying the recorded density of its realized dose, whose target is the kernel-smoothed \
        dose response on a grid with a Gaussian kernel of the declared bandwidth, which is part \
        of the target, published beside the pointwise intervals of the same fit. The band \
        half-width of each band coordinate is the critical value times its cluster-robust \
        standard error; the critical value is the Monte Carlo 95% point, over 2,000 Gaussian \
        multiplier replicates with one standard normal multiplier per independent unit, of the \
        largest absolute multiplier sum standardized by its standard error over the band \
        coordinates, so the band targets simultaneous 95% coverage of every band coordinate \
        jointly. The critical value carries the Monte Carlo error of those 2,000 replicates. \
        Requires the support of the pointwise row: at least 150 independent units (each one \
        independent sequence of decisions), at least 1,200 analysed decision-outcome pairs, at \
        least 180 expected decisions per bandwidth of dose at the thinnest recorded density \
        (analysed pairs times the smallest recorded density times the bandwidth, read from the \
        query), every decision whose outcome period exists analysed (no pair dropped by a \
        missing-outcome policy), no sampling weights, no outcome-misclassification correction, no \
        declared serial dependence, and a published pointwise 95% normal interval for every \
        coordinate. Coverage is scored as joint coverage of the smoothed response at the grid \
        (0.5, 1.0, 1.5) on a panel of eight periods at lag zero with doses uniform on (0, 2) \
        (density 0.5), bandwidth 0.3 and a quadratic dose response. The design publishes no \
        Holm-adjusted p-values. Dose densities that vary with the history, target doses within \
        two bandwidths of the edge of the dose support and other bandwidth-to-support ratios are \
        admitted by the same thresholds and were not measured. The pointwise intervals and the \
        Bayesian posterior are separate rows that do not inherit this one. Independence between \
        units and the recorded dose density are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalDoseGridBiasAwareSupT,
    states: "Simultaneous 95% Gaussian multiplier sup-t band over every grid dose of the \
        local-quadratic level (`level@<dose>`), for a grid of at least two doses of a \
        sequentially randomized continuous-dose unit-period panel under frequentist inference, \
        every decision carrying the recorded density of its realized dose, whose target is the \
        inverse-density weighted local-quadratic level of the dose response on a grid with a \
        Gaussian kernel of the declared bandwidth, the level and not the derivative, under a \
        declared third-derivative bound of exactly zero (the smoothing bias is then declared \
        absent; a positive bound or the derivative has no row), published beside the pointwise \
        intervals of the same fit. The band half-width of each band coordinate is the critical \
        value times its cluster-robust standard error (the bias-aware widening is zero under the \
        zero bound); the critical value is the Monte Carlo 95% point, over 2,000 Gaussian \
        multiplier replicates with one standard normal multiplier per independent unit, of the \
        largest absolute multiplier sum standardized by its standard error over the band \
        coordinates, so the band targets simultaneous 95% coverage of every band coordinate \
        jointly. The critical value carries the Monte Carlo error of those 2,000 replicates. \
        Requires the support of the pointwise row: at least 150 independent units (each one \
        independent sequence of decisions), at least 1,200 analysed decision-outcome pairs, at \
        least 180 expected decisions per bandwidth of dose at the thinnest recorded density \
        (analysed pairs times the smallest recorded density times the bandwidth, read from the \
        query), every decision whose outcome period exists analysed (no pair dropped by a \
        missing-outcome policy), no sampling weights, no outcome-misclassification correction, no \
        declared serial dependence, and a published pointwise 95% normal interval for every \
        coordinate. Coverage is scored as joint coverage of the level at the grid (0.5, 1.0, 1.5) \
        on a panel of eight periods at lag zero with doses uniform on (0, 2) (density 0.5), \
        bandwidth 0.3 and a quadratic dose response. The design publishes no Holm-adjusted \
        p-values. Dose densities that vary with the history, target doses within two bandwidths \
        of the edge of the dose support and other bandwidth-to-support ratios are admitted by the \
        same thresholds and were not measured. The pointwise intervals and the Bayesian posterior \
        are separate rows that do not inherit this one. Independence between units and the \
        recorded dose density are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalDoseGridBayesianBootstrap,
    states: "Sequentially randomized continuous-dose unit-period panel under Bayesian inference: \
        every decision carries the recorded density of its realized dose, and the target is the \
        inverse-density weighted local-quadratic level of the dose response on a grid with a \
        Gaussian kernel of the declared bandwidth. Requires at least 150 independent units (each \
        one independent sequence of decisions), at least 1,200 analysed decision-outcome pairs, \
        and at least 180 expected decisions per bandwidth of dose at the thinnest recorded \
        density (analysed pairs times the smallest recorded density times the bandwidth, read \
        from the query), the level and not the derivative, and a declared third-derivative bound \
        of exactly zero: the smoothing bias is then declared absent, and a positive bound or the \
        derivative has no row, at least 500 posterior draws (a posterior with fewer draws has no \
        row: the count is checked when the support key is derived, in the executor and again by \
        the artifact check), and a published equal-tailed 95% posterior interval for every \
        coordinate. The posterior is the cluster Bayesian bootstrap: Dirichlet weights over the \
        independent sequences re-fit the weighted local quadratic in every draw, the recorded \
        dose density held fixed, so the prior supplies no identifying premise. The posterior \
        interval carries no smoothing-bias allowance, which is why the zero bound is required. \
        The interval scored against the known value is the posterior interval of the level at the \
        middle grid dose (`level@1`, at dose 1.0 of the grid (0.5, 1.0, 1.5)) on a panel of eight \
        periods at lag zero with doses uniform on (0, 2) (density 0.5), bandwidth 0.3 and a \
        quadratic dose response. Repeated-sampling coverage is measured for that one coordinate \
        only: the other coordinates' posterior intervals are formed from the same draws and are \
        not measured, and no simultaneous or multiplicity-adjusted statement is part of this row. \
        The other grid doses are not measured. Dose densities that vary with the history, target \
        doses within two bandwidths of the edge of the dose support and other \
        bandwidth-to-support ratios are admitted by the same thresholds and were not measured. \
        The frequentist interval and the other dose targets are separate rows that do not inherit \
        this one. Independence between units and the recorded dose density are declared, not \
        tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalQuantileBootstrap,
    states: "Sequentially randomized two-arm unit-period panel with the median functional under \
        frequentist inference: the target is the difference of the medians of the Hajek \
        inverse-probability-weighted outcome laws under the excursion 'follow the design, assign \
        this arm now', not a quantile of unit-level effects. Requires quantile level exactly 0.5 \
        (no other level has a row), at least 100 independent units (each one independent sequence \
        of decisions), at least 600 analysed decision-outcome pairs, every realized assignment \
        probability at least 0.4 (read from the query's recorded probabilities; the section \
        reports none), at least 99 completed whole-procedure cluster-bootstrap replicates (the \
        estimator refuses a request below 99 and refuses the interval when more than one percent \
        of the replicates fail; the completed count is checked again when the support key is \
        derived and by the artifact check), and a published 95% percentile interval for every \
        coordinate. The interval scored against the known value is the percentile interval of the \
        median effect (`quantile_effect`) from 99 replicates on a panel of six periods at lag \
        zero whose treatment probability alternates between 0.4 and 0.6 and whose continuous \
        outcome is shifted by treatment. Repeated-sampling coverage is measured for that one \
        coordinate only: the two arm medians are not measured and no simultaneous statement is \
        part of this row. Outcomes with ties or atoms at the median and history-dependent \
        probabilities are admitted by the same thresholds and were not measured. The Bayesian \
        posterior and the mean-functional two-arm rows are separate rows that do not inherit this \
        one. Independence between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalQuantileBayesianBootstrap,
    states: "Sequentially randomized two-arm unit-period panel with the median functional under \
        Bayesian inference: the target is the difference of the medians of the Hajek \
        inverse-probability-weighted outcome laws under the excursion 'follow the design, assign \
        this arm now', not a quantile of unit-level effects. Requires quantile level exactly 0.5 \
        (no other level has a row), at least 100 independent units (each one independent sequence \
        of decisions), at least 600 analysed decision-outcome pairs, every realized assignment \
        probability at least 0.4 (read from the query's recorded probabilities; the section \
        reports none), at least 1,000 posterior draws (a posterior with fewer draws has no row: \
        the count is checked when the support key is derived, in the executor and again by the \
        artifact check), and a published equal-tailed 95% posterior interval for every \
        coordinate. The posterior reweights whole units with Dirichlet weights and recomputes \
        both weighted medians, the recorded assignment law held fixed, so the prior supplies no \
        identifying premise. The interval scored against the known value is the posterior \
        interval of the median effect (`quantile_effect`) on a panel of six periods at lag zero \
        whose treatment probability alternates between 0.4 and 0.6 and whose continuous outcome \
        is shifted by treatment. Repeated-sampling coverage is measured for that one coordinate \
        only: the other coordinates' posterior intervals are formed from the same draws and are \
        not measured, and no simultaneous or multiplicity-adjusted statement is part of this row. \
        Outcomes with ties or atoms at the median and history-dependent probabilities are \
        admitted by the same thresholds and were not measured. The bootstrap percentile interval \
        and the mean-functional two-arm rows are separate rows that do not inherit this one. \
        Independence between units and the recorded probabilities are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalRegimeSurvivalBootstrap,
    states: "Observational subject trajectories (one row per subject and period at risk, with an \
        event, a treatment and a censoring indicator and time-varying confounders) under \
        frequentist inference: survival at the declared horizon under the static always-treat and \
        never-treat regimes and their difference. Requires at least 600 independent subjects, a \
        horizon of at most three periods (a longer horizon has no row), every person-period \
        within the horizon analysed, at least 99 completed whole-procedure subject-bootstrap \
        replicates, each refitting the pooled logistic hazard and the Gaussian linear \
        confounder-transition models (the estimator refuses a request below 99 and refuses the \
        interval when more than five percent of the replicates fail; the completed count is \
        checked again when the support key is derived and by the artifact check), and a published \
        95% percentile interval for every coordinate. The interval scored against the known value \
        is the percentile interval of the survival difference (`survival_difference`) from 99 \
        replicates on trajectories with one continuous time-varying confounder that raises both \
        the treatment probability and the hazard, about three percent censoring per period, \
        horizons of one, two and three periods, a correctly specified pooled logistic hazard and \
        a linear confounder transition with uniform (not Gaussian) innovations. Repeated-sampling \
        coverage is measured for that one coordinate only: the two regime survival probabilities \
        are not measured and no simultaneous statement is part of this row. The row sets no \
        threshold on person-periods or on the fitted treatment and censoring probabilities: the \
        measured law keeps every true regime-consistent treatment probability above 0.2, and \
        thinner overlap, heavier censoring, several confounders and misspecified pooled models \
        are admitted by the same thresholds and were not measured. The Bayesian posterior is a \
        separate row. Sequential exchangeability of treatment and censoring given the measured \
        history, and the pooled logistic working models, are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalRegimeSurvivalPosterior,
    states: "Observational subject trajectories (one row per subject and period at risk, with an \
        event, a treatment and a censoring indicator and time-varying confounders) under Bayesian \
        inference: survival at the declared horizon under the static always-treat and never-treat \
        regimes and their difference. Requires at least 600 independent subjects, a horizon of at \
        most three periods (a longer horizon has no row), every person-period within the horizon \
        analysed, at least 500 posterior draws (a posterior with fewer draws has no row: the \
        count is checked when the support key is derived, in the executor and again by the \
        artifact check), and a published equal-tailed 95% posterior interval for every \
        coordinate. The posterior is the joint-likelihood parametric g-formula: a conjugate \
        Gaussian confounder transition and Laplace-approximated pooled logistic hazard, treatment \
        and censoring laws with the declared coefficient prior scale; the prior supplies no \
        identifying premise. The interval scored against the known value is the posterior \
        interval of the survival difference (`survival_difference`) on trajectories with one \
        continuous time-varying confounder that raises both the treatment probability and the \
        hazard, about three percent censoring per period, horizons of one, two and three periods \
        and correctly specified pooled logistic models. Repeated-sampling coverage is measured \
        for that one coordinate only: the two regime survival probabilities are not measured and \
        no simultaneous statement is part of this row. The row sets no threshold on \
        person-periods or on the fitted treatment and censoring probabilities: the measured law \
        keeps every true regime-consistent treatment probability above 0.2, and thinner overlap, \
        heavier censoring, several confounders and misspecified pooled models are admitted by the \
        same thresholds and were not measured. The subject-bootstrap percentile interval is a \
        separate row. Sequential exchangeability of treatment and censoring given the measured \
        history, and the pooled logistic working models, are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalTwoArmValidationRatio,
    states: "Sequentially randomized two-arm unit-period panel with the mean functional of a \
        misclassified binary outcome under frequentist inference: the recorded arm means and \
        contrast are divided by the validated Youden index (arm means shifted first) and the \
        cluster-robust normal interval carries the validation counts' delta-method variance. \
        Requires at least 100 independent units (each one independent sequence of decisions), at \
        least 600 analysed decision-outcome pairs, every realized assignment probability at least \
        0.5, every decision paired with its outcome (no pair dropped), no sampling weights, and a \
        validation sample that is independent of the panel with at least 100 units in each \
        true-outcome margin and a validated Youden index (sensitivity + specificity - 1) of at \
        least 0.6; the validation conditions are not fields of this table and are enforced in the \
        key derivation of the executor and of the artifact check. Coverage was measured for the \
        excursion contrast and the control arm mean at lag 0, six periods, a known assignment \
        probability of 0.5, sensitivity 0.9 and specificity 0.85 (100 to 400 units, 100 to 400 \
        validation units per margin); a smaller validation sample, a less accurate measurement, \
        period-serial dependence (the Newey-West variant), multi-arm, categorical, factorial and \
        interference designs, a misclassified treatment and differential error are outside the \
        row and run unsupported. Non-differential error is declared, not checked.",
}

crate::support::statement! {
    operation: GraphlessRoute::TemporalTwoArmValidationBayesianBootstrap,
    states: "Sequentially randomized two-arm unit-period panel with the mean functional of a \
        misclassified binary outcome under Bayesian inference: cluster Bayesian-bootstrap draws \
        corrected draw by draw with one Beta sensitivity and specificity draw (uniform priors), \
        read as equal-tailed posterior quantiles and measured for repeated-sampling coverage. At \
        least 1,000 posterior draws. Requires at least 100 independent units (each one \
        independent sequence of decisions), at least 600 analysed decision-outcome pairs, every \
        realized assignment probability at least 0.5, every decision paired with its outcome (no \
        pair dropped), no sampling weights, and a validation sample that is independent of the \
        panel with at least 100 units in each true-outcome margin and a validated Youden index \
        (sensitivity + specificity - 1) of at least 0.6; the validation conditions are not fields \
        of this table and are enforced in the key derivation of the executor and of the artifact \
        check. Coverage was measured for the excursion contrast and the control arm mean at lag \
        0, six periods, a known assignment probability of 0.5, sensitivity 0.9 and specificity \
        0.85 (100 to 400 units, 100 to 400 validation units per margin); a smaller validation \
        sample, a less accurate measurement, period-serial dependence (the Newey-West variant), \
        multi-arm, categorical, factorial and interference designs, a misclassified treatment and \
        differential error are outside the row and run unsupported. Non-differential error is \
        declared, not checked.",
}

crate::support::statement! {
    operation: GraphlessRoute::IvBoundsImbensManski,
    states: "Binary instrument, binary treatment and binary outcome with one unweighted table row \
        per independent unit, under frequentist inference: the sharp Balke-Pearl identified set \
        of the average effect with the Imbens-Manski interval formed from row-bootstrap \
        replicates of both endpoints. The claim is one-sided at each endpoint: the 95% interval \
        covers the true sharp lower bound and the true sharp upper bound of the identified set \
        with at least nominal probability each, so it covers every effect in the set; it is an \
        interval for the endpoints of the set, not for a point effect, and it over-covers \
        interior values by construction. Requires at least 500 complete rows, at least 399 \
        bootstrap replicates every one of which has a feasible law, the 95% level, a retained set \
        width and a published interval. Measured on a response-type mixture of always-takers, \
        never-takers and compliers (shares 0.2, 0.3 and 0.5, no defiers) with a balanced \
        instrument at 500, 1,000 and 2,000 rows, where the set is 0.5 wide and the population law \
        lies 0.2 or more inside the instrumental inequality. The identified set without a \
        sampling interval, a set whose estimated width does not pass the moment-selection \
        threshold (compliance so close to perfect that the set is within its sampling noise), a \
        fit in which any resample was left out for a law violating the instrumental inequality, \
        weighted rows and rows dropped for a missing cell are outside the row and run \
        unsupported; a declared clustered, trajectory or dependent-series design refuses the \
        row-level draw, and a sample whose own law violates the instrumental inequality is \
        refused, not answered. Independence of the instrument from the potential outcomes and its \
        exclusion from the outcome are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::IvBoundsPosterior,
    states: "Binary instrument, binary treatment and binary outcome with one unweighted table row \
        per independent unit, under Bayesian inference: the Bayesian bootstrap (exponential row \
        weights) of both endpoints of the sharp Balke-Pearl identified set, read as \
        exchangeable-rank posterior quantiles of the endpoint draws at the Imbens-Manski tail \
        probability and measured for repeated-sampling coverage. The claim is one-sided at each \
        endpoint: the 95% interval covers the true sharp lower bound and the true sharp upper \
        bound of the identified set with at least nominal frequency each; it is an interval for \
        the endpoints of the set, not for a point effect, and the prior supplies no identifying \
        premise. Requires at least 500 complete rows, at least 400 posterior draws every one of \
        which has a feasible law, the 95% level, a retained set width and a published interval. \
        Measured on a response-type mixture of always-takers, never-takers and compliers (shares \
        0.2, 0.3 and 0.5, no defiers) with a balanced instrument at 500, 1,000 and 2,000 rows, \
        where the set is 0.5 wide and the population law lies 0.2 or more inside the instrumental \
        inequality. The identified set without a sampling interval, a set whose estimated width \
        does not pass the moment-selection threshold (compliance so close to perfect that the set \
        is within its sampling noise), a fit in which any resample was left out for a law \
        violating the instrumental inequality, weighted rows and rows dropped for a missing cell \
        are outside the row and run unsupported; a declared clustered, trajectory or \
        dependent-series design refuses the row-level draw, and a sample whose own law violates \
        the instrumental inequality is refused, not answered. Independence of the instrument from \
        the potential outcomes and its exclusion from the outcome are declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::CrossSectionSlopeSandwich,
    states: "Table of independent rows under frequentist inference with no bootstrap: the slope \
        of the linear regression of a real outcome on one numeric predictor (intercept fitted, \
        nothing held fixed) with the published standard error sandwich_leverage_student, the root \
        sum of squares of the slope's influence values with each residual divided by one minus \
        its leverage, times the ratio of the Student-t to the normal 97.5% quantile at the \
        Satterthwaite-effective number of rows. The route publishes the standard error, not an \
        interval: the claim is that the estimate plus or minus 1.96 standard errors (the normal \
        quantile, the interval of the error's own reference distribution) covers the population \
        slope at 95%. Requires at least 100 complete rows and a published positive standard \
        error. The claim is for the slope term only: the intercept, stratified means and \
        probabilities, logistic and Poisson coefficients, correlations, predictive models and \
        their scores, several predictors, a categorical predictor, a conditioning column, \
        weighted rows and rows dropped for a missing cell are outside the row and run \
        unsupported. The quantity is a description of the observed law, never an intervention \
        effect, and ranks no action. Measured for the population slope of a correctly specified \
        line with a standard normal predictor at 100, 200 and 400 rows and heteroskedastic errors \
        (standard deviation 0.5 + 0.5|x|). The bootstrap standard error (bootstrap_row) read as a \
        normal interval is not this row. Independence of the rows is declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::CrossSectionSlopeRowBootstrap,
    states: "Table of independent rows under frequentist inference with a row bootstrap: the \
        published 95% resampling spread of the slope of the linear regression of a real outcome \
        on one numeric predictor (intercept fitted, nothing held fixed), which for a regression \
        coefficient is the studentized (bootstrap-t) interval: each resample's slope is divided \
        by the HC1 error of its own resample and the exchangeable-rank quantiles of those pivots \
        are scaled back by the HC1 error of the rows. The claim is the spread, not the bootstrap \
        standard error beside it. Requires at least 100 complete rows and at least 399 replicates \
        every one of which fitted. The claim is for the slope term only: the intercept, \
        stratified means and probabilities, logistic and Poisson coefficients, correlations, \
        predictive models and their scores, several predictors, a categorical predictor, a \
        conditioning column, weighted rows and rows dropped for a missing cell are outside the \
        row and run unsupported. The quantity is a description of the observed law, never an \
        intervention effect, and ranks no action. Measured for the population slope of a \
        correctly specified line with a standard normal predictor at 100, 200 and 400 rows and \
        heteroskedastic errors (standard deviation 0.5 + 0.5|x|). The section does not record \
        whether the spread fell back to the percentile range (fewer than 20 resamples with a \
        pivot), which cannot happen while every replicate fits a non-degenerate line. \
        Independence of the rows is declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::CrossSectionSlopeConjugatePosterior,
    states: "Table of independent, equally weighted rows under Bayesian inference: the \
        equal-tailed 95% interval of the closed-form Normal-Inverse-Gamma marginal (a Student-t) \
        of the slope of the linear regression of a real outcome on one numeric predictor \
        (intercept fitted, nothing held fixed), with the built-in weakly informative prior, \
        measured for repeated-sampling coverage. Requires at least 100 complete rows and a prior \
        the data swamp: the posterior mean of the slope lies within a hundredth of its posterior \
        standard deviation of the least-squares slope, at any prior scale that meets it (the \
        measured designs stay below 0.01 at prior scales 6, 10 and 1000; a tight prior scale, a \
        very strongly determined line or an outcome far from zero moves it further and runs \
        unsupported). Moving the centre of a 95% normal interval by a hundredth of its standard \
        deviation changes its coverage by about 0.00001, and the bound is checked on every fit \
        from the posterior it publishes, so the artifact check recomputes it. The claim is for \
        the slope term only: the intercept, stratified means and probabilities, logistic and \
        Poisson coefficients, correlations, predictive models and their scores, several \
        predictors, a categorical predictor, a conditioning column, weighted rows and rows \
        dropped for a missing cell are outside the row and run unsupported. The quantity is a \
        description of the observed law, never an intervention effect, and ranks no action. \
        Measured for the population slope of a correctly specified line with a standard normal \
        predictor at 100, 200 and 400 rows and homoskedastic Gaussian errors of unit variance, at \
        prior scales 6, 10 and 1000 (the smallest scale that holds the bound at every replicate \
        of 100 rows, the built-in scale, and a prior far wider than the data). Heteroskedastic or \
        non-Gaussian errors were not measured for this posterior and are not checked. The \
        Bayesian-bootstrap posterior of a table (a 0/1 or count outcome, or a weight column) has \
        no row. The prior supplies no identifying premise, and independence of the rows is \
        declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::SeriesSlopeNeweyWest,
    states: "One regular series under frequentist inference with no bootstrap: the slope of the \
        linear regression of a real outcome on one numeric predictor over consecutive steps \
        (intercept fitted, nothing held fixed) with the published standard error \
        sandwich_newey_west, the Bartlett Newey-West error of the slope's influence series with \
        each residual divided by one minus its leverage, times the Bartlett kernel-bias factor at \
        the bandwidth and the ratio of the Student-t to the normal 97.5% quantile at the Bartlett \
        equivalent degrees of freedom on the Satterthwaite-effective step count. The route \
        publishes the standard error, not an interval: the claim is that the estimate plus or \
        minus 1.96 standard errors covers the population slope at 95%. The assignment unit is the \
        sequence: one series is one dependent sequence and its steps are not independent units, \
        so the threshold counts steps of that one series. Requires at least 100 complete steps \
        and a published positive standard error. The claim is for the slope term only: the \
        intercept, stratified means and probabilities, logistic and Poisson coefficients, \
        correlations, predictive models and their scores, several predictors, a categorical \
        predictor, a conditioning column, weighted rows and rows dropped for a missing cell are \
        outside the row and run unsupported. The quantity is a description of the observed law, \
        never an intervention effect, and ranks no action. Measured for the population slope of a \
        correctly specified line whose predictor and error are independent stationary AR(1) \
        processes of persistence 0.5, at 100, 200 and 400 steps. Stronger persistence, trend, \
        regime change, seasonal or long-range dependence were not measured and are not checked by \
        the executor: stationarity with short-range dependence is declared, not tested. The \
        block-bootstrap standard error (bootstrap_circular_block) read as a normal interval is \
        not this row.",
}

crate::support::statement! {
    operation: GraphlessRoute::SeriesSlopeBlockBootstrap,
    states: "One regular series under frequentist inference with a circular-block bootstrap under \
        the declared dependent-time-series design: the published 95% resampling spread of the \
        slope of the linear regression of a real outcome on one numeric predictor (intercept \
        fitted, nothing held fixed), the exchangeable-rank percentile range of the replicates \
        widened about the estimate by the circular fixed-b factor of the block length and the \
        kernel-bias factor of the slope's influence series at that length; the block length \
        follows the outcome's own persistence. The claim is the spread, not the block-bootstrap \
        standard error beside it. The assignment unit is the sequence: one series is one \
        dependent sequence and its steps are not independent units, so the threshold counts steps \
        of that one series. Requires at least 100 complete steps and at least 399 replicates \
        every one of which fitted. The claim is for the slope term only: the intercept, \
        stratified means and probabilities, logistic and Poisson coefficients, correlations, \
        predictive models and their scores, several predictors, a categorical predictor, a \
        conditioning column, weighted rows and rows dropped for a missing cell are outside the \
        row and run unsupported. The quantity is a description of the observed law, never an \
        intervention effect, and ranks no action. Measured for the population slope of a \
        correctly specified line whose predictor and error are independent stationary AR(1) \
        processes of persistence 0.5, at 100, 200 and 400 steps. Stronger persistence, trend, \
        regime change, seasonal or long-range dependence were not measured and are not checked by \
        the executor: stationarity with short-range dependence is declared, not tested.",
}

crate::support::statement! {
    operation: GraphlessRoute::SeriesSlopeBayesianBootstrap,
    states: "One regular series under Bayesian inference: the 95% interval of the block Bayesian \
        bootstrap (Dirichlet weights on contiguous blocks) of the slope of the linear regression \
        of a real outcome on one numeric predictor (intercept fitted, nothing held fixed), the \
        exchangeable-rank equal-tailed quantiles of the draws widened about the posterior mean by \
        sqrt((m + 1) / (m - 1)) for m blocks, the ratio of the Student-t quantile of the batch \
        means to the normal one and the kernel-bias factor at the block length, measured for \
        repeated-sampling coverage. The assignment unit is the sequence: one series is one \
        dependent sequence and its steps are not independent units, so the threshold counts steps \
        of that one series. Requires at least 100 complete steps and at least 400 posterior \
        draws. The claim is for the slope term only: the intercept, stratified means and \
        probabilities, logistic and Poisson coefficients, correlations, predictive models and \
        their scores, several predictors, a categorical predictor, a conditioning column, \
        weighted rows and rows dropped for a missing cell are outside the row and run \
        unsupported. The quantity is a description of the observed law, never an intervention \
        effect, and ranks no action. Measured for the population slope of a correctly specified \
        line whose predictor and error are independent stationary AR(1) processes of persistence \
        0.5, at 100, 200 and 400 steps. Stronger persistence, trend, regime change, seasonal or \
        long-range dependence were not measured and are not checked by the executor: stationarity \
        with short-range dependence is declared, not tested. The prior supplies no identifying \
        premise.",
}

/// Longest regime-survival horizon the measured temporal-design routes are stated for.
const EXCURSION_ROUTE_HORIZON: u32 = 3;

/// The graphless routes a study runs under: the selector of the route cell the study parsed
/// as. Each selector reads the design from the study: the routes of that design, one per
/// method and published output, are the ones the study's results may run under. A cell
/// without graphless routes, or a design no route measures, selects none.
pub(super) fn select(study: &crate::Study, input: RouteInput<'_>) -> Vec<GraphlessRoute> {
    match input {
        RouteInput::InterferenceDag { query, .. } => interference(query),
        RouteInput::RandomizedEffect { query, .. } => randomized_effect(study, query),
        RouteInput::PolicyValue { query, .. } => policy_value(query),
        RouteInput::PanelDid { query, .. } => panel_did(query),
        RouteInput::SyntheticControl { .. } => of_designs(
            RouteCell::SyntheticControl,
            &["single_treated_unit", "staggered_multi_unit"],
        ),
        RouteInput::ContinuousDoseResponse { .. } => {
            of_designs(RouteCell::ContinuousDoseResponse, &["fixed_group_kernel"])
        }
        RouteInput::LocalPolynomialRatio { query, .. } => local_polynomial_ratio(query),
        RouteInput::Survival { query, .. } => survival(query),
        RouteInput::LongitudinalRegime { query, .. } => longitudinal_regime(query),
        RouteInput::SequentialContrast { query, .. } => sequential_contrast(query),
        RouteInput::HistoryMatch { query, .. } => history_match(query),
        RouteInput::TemporalDesign { query, .. } => temporal_design(query),
        RouteInput::IvBounds { .. } => of_designs(RouteCell::IvBounds, &["binary_instrument"]),
        RouteInput::AssociationStatic { .. } => {
            of_designs(RouteCell::AssociationStatic, &["cross_section_linear_slope"])
        }
        RouteInput::AssociationTemporal { .. } => {
            of_designs(RouteCell::AssociationTemporal, &["series_linear_slope"])
        }
        _ => Vec::new(),
    }
}

/// The routes of `cell` whose design is one of `designs`.
fn of_designs(cell: RouteCell, designs: &[&str]) -> Vec<GraphlessRoute> {
    GraphlessRoute::ALL
        .iter()
        .copied()
        .filter(|route| route.cell() == cell && designs.contains(&route.key().design))
        .collect()
}

/// The routes of `cell` of the family and design `key` names.
fn of_design(cell: RouteCell, family: &str, design: &str) -> Vec<GraphlessRoute> {
    GraphlessRoute::ALL
        .iter()
        .copied()
        .filter(|route| {
            let key = route.key();
            route.cell() == cell && key.family == family && key.design == design
        })
        .collect()
}

/// The graphless design an interference assignment runs under: the cluster-randomized total
/// effect, the two-stage saturation design or a known observational exposure. The matrix's
/// interference cells decide the individually randomized designs, so they have none.
const fn interference_assignment_design(assignment: &AssignmentDesign) -> Option<&'static str> {
    match assignment {
        AssignmentDesign::ClusterRandomization { .. } => Some("cluster_randomization_total"),
        AssignmentDesign::TwoStageSaturation { .. } => Some("two_stage_saturation"),
        AssignmentDesign::ObservedExposure { .. } => Some("observational_known_exposure"),
        _ => None,
    }
}

/// The graphless design an interference estimator runs under. An estimator of one reads no
/// matrix cell: its design is decided by the routes of that design.
pub(crate) const fn interference_estimator_design(estimator: EstimatorId) -> Option<&'static str> {
    match estimator {
        EstimatorId::InterferenceClusterNeyman
        | EstimatorId::InterferenceClusterBayesianBootstrap => Some("cluster_randomization_total"),
        EstimatorId::InterferenceSaturationExact => Some("two_stage_saturation"),
        EstimatorId::InterferenceObservationalIpw => Some("observational_known_exposure"),
        _ => None,
    }
}

/// Whether the query runs under a graphless interference route rather than a matrix cell.
pub(crate) fn runs_under_graphless_interference(query: &InterferenceQuery) -> bool {
    interference_assignment_design(&query.assignment).is_some()
}

/// An exposure contrast is measured for the cluster-randomized total effect, the two-stage
/// saturation design and a known observational exposure.
fn interference(query: &InterferenceQuery) -> Vec<GraphlessRoute> {
    let Some(design) = interference_assignment_design(&query.assignment) else {
        return Vec::new();
    };
    of_designs(RouteCell::InterferenceDag, &[design])
}

/// The query's assignment design read under the study's declared adjustment: the
/// frequentist route of that reading, the posterior routes of its design, and the
/// independent-factor 2×2 reading when the study declares its estimator.
fn randomized_effect(study: &crate::Study, query: &RandomizedEffectQuery) -> Vec<GraphlessRoute> {
    let (family, design, method, _, claim) =
        crate::analysis::randomized_adjustment::graphless_coordinate(
            query,
            study.declared.randomized_adjustment.as_ref(),
        );
    let mut routes: Vec<GraphlessRoute> = GraphlessRoute::of_key(GraphlessSupportKey {
        family,
        design,
        method,
        inference_claim: claim,
    })
    .into_iter()
    .collect();
    routes.extend(
        of_design(RouteCell::RandomizedEffect, family, design)
            .into_iter()
            .filter(|route| crate::support::is_posterior_route(route.key())),
    );
    if study.declared.estimator == Some(crate::EstimatorId::RandomizedFactorialBernoulliHt) {
        routes.push(GraphlessRoute::Factorial2x2Bernoulli);
    }
    routes
}

/// The policy shape the query declares: binary or multi-action, IPW or AIPW, ranked uplift
/// bins, fixed groups or a finite-class regret.
fn policy_value(query: &PolicyValueQuery) -> Vec<GraphlessRoute> {
    let ipw = query.mu0.is_empty();
    let (design, ..) = antecedent_core::policy_graphless_coordinate(
        query.multi_action.is_some(),
        ipw,
        query.uplift_bin_count > 0,
        query.multi_action.as_ref().is_some_and(|policy| !policy.cate_groups.is_empty()),
        query.regret.is_some(),
        !ipw && query.crossfit_fold_ownership_valid && !query.disjoint_training_subjects,
    );
    of_design(RouteCell::PolicyValue, "policy_value", design)
}

/// The declared sampling design of the panel.
fn panel_did(query: &PanelDidQuery) -> Vec<GraphlessRoute> {
    let design = match query.design {
        DidSamplingDesign::BalancedPanel => "panel_2x2",
        DidSamplingDesign::RepeatedCrossSection => "repeated_cross_section_2x2",
        DidSamplingDesign::StaggeredEventStudy => "staggered_event_study",
        DidSamplingDesign::StaggeredGroupTime => return Vec::new(),
        DidSamplingDesign::AugmentedPanel => "augmented_panel",
        DidSamplingDesign::StaggeredHeterogeneityRobust => "staggered_heterogeneity_robust",
        DidSamplingDesign::CovariateAdjustedTwoPeriod => "covariate_adjusted_two_period",
    };
    of_designs(RouteCell::PanelDid, &[design])
}

/// A fuzzy jump or a regression kink, at one cutoff or in time.
fn local_polynomial_ratio(query: &LocalPolynomialRatioQuery) -> Vec<GraphlessRoute> {
    let designs: &[&str] = if query.kink {
        &["regression_kink", "temporal_regression_kink"]
    } else {
        &["fuzzy_jump", "temporal_fuzzy_jump"]
    };
    of_designs(RouteCell::LocalPolynomialRatio, designs)
}

/// The two-arm randomized design, with delayed entry when the query declares it, and the
/// standardized band of the binary entry and censoring strata at its measured horizon,
/// population and censoring floor.
fn survival(query: &SurvivalQuery) -> Vec<GraphlessRoute> {
    let delayed = query.delayed_entry.is_some();
    let mut routes = of_designs(
        RouteCell::Survival,
        &[if delayed {
            "delayed_entry_two_arm_individual_randomized"
        } else {
            "two_arm_individual_randomized"
        }],
    );
    if let Some(strata) = &query.stratified_censoring
        && delayed
        && matches!(query.functional, SurvivalFunctional::SurvivalAndRmst)
        && query.tau.to_bits() == 3.0_f64.to_bits()
        && strata.population_weights.map(f64::to_bits) == [0.5_f64.to_bits(); 2]
        && strata.minimum_probability.to_bits() == 0.05_f64.to_bits()
    {
        routes.push(GraphlessRoute::StandardizedConditionalSurvivalBand);
    }
    routes
}

/// The declared regime design: the sequential-DR horizon, the two-period fixed-Q g-formula,
/// the additive MSM, a declared fitted-Q calibration law or the four-schedule study. A
/// two-period study also selects the routes of the two-period design, which its posterior
/// runs under.
fn longitudinal_regime(query: &LongitudinalRegimeQuery) -> Vec<GraphlessRoute> {
    use antecedent_core::LongitudinalCalibrationDesign as Design;
    let two_period = "known_sequential_randomized_two_period";
    let design = match query.method {
        LongitudinalRegimeMethod::SequentialDoublyRobust => match query.periods {
            2 => Some(two_period),
            3 => Some("known_sequential_randomized_three_period"),
            4 => Some("known_sequential_randomized_four_period"),
            _ => None,
        },
        LongitudinalRegimeMethod::GFormula => (query.periods == 2).then_some(two_period),
        LongitudinalRegimeMethod::MarginalStructuralModel => {
            Some("known_sequential_randomized_additive_msm")
        }
        LongitudinalRegimeMethod::FittedGFormula(fit) => (query.periods == 2
            && fit.bootstrap_replicates == 199
            && query.regime_actions.iter().all(|&action| action)
            && query.fold_ids.iter().enumerate().all(|(i, &fold)| i % 2 == fold as usize))
        .then_some(())
        .and_then(|()| match (query.calibration_design, fit.external_training_fold) {
            (Some(Design::FittedQInternalCrossfit), None) => {
                Some("fitted_q_binary_baseline_h2_internal_crossfit_gaussian_v1")
            }
            (Some(Design::FittedQExternalSplit), Some(0)) => {
                Some("fitted_q_binary_baseline_h2_external_split_gaussian_v1")
            }
            _ => None,
        }),
        LongitudinalRegimeMethod::ScheduleFamily(family) => schedule_design(query, family),
        LongitudinalRegimeMethod::Ipw => None,
    };
    let mut designs: Vec<&str> = design.into_iter().collect();
    if query.periods == 2 && !designs.contains(&two_period) {
        designs.push(two_period);
    }
    of_designs(RouteCell::LongitudinalRegime, &designs)
}

/// The design of the declared full four-schedule family and its exact publication.
fn schedule_design(
    query: &LongitudinalRegimeQuery,
    family: antecedent_core::LongitudinalScheduleFamily,
) -> Option<&'static str> {
    use antecedent_core::LongitudinalCalibrationDesign as Design;
    if query.periods != 2 || family.schedules != 0b1111 || family.draws != 199 {
        return None;
    }
    match (query.calibration_design?, family.target) {
        (
            Design::FixedScheduleFamily,
            LongitudinalScheduleTarget::Contrasts { reference: 0, contrasts: 0b1110 },
        ) => Some("fixed_h2_four_schedules_vs_never_treat_gaussian_v1"),
        (
            Design::LearnedScheduleUniqueOptimum,
            LongitudinalScheduleTarget::Learn { training_fold: 0 },
        ) if learned_split(query) => Some("learned_h2_four_schedules_unique_gaussian_v1"),
        (
            Design::LearnedScheduleTiedOptima,
            LongitudinalScheduleTarget::Learn { training_fold: 0 },
        ) if learned_split(query) => Some("learned_h2_four_schedules_tied_gaussian_v1"),
        _ => None,
    }
}

/// Whether a learned schedule study holds its subjects in the measured alternating halves.
fn learned_split(query: &LongitudinalRegimeQuery) -> bool {
    query.subject_ids.len().is_multiple_of(2)
        && query.fold_ids.iter().enumerate().all(|(i, &fold)| i % 2 == fold as usize)
}

/// The always-treat against never-treat contrast, cross-fit over the measured folds.
fn sequential_contrast(query: &SequentialContrastQuery) -> Vec<GraphlessRoute> {
    if !crate::analysis::design_section_rows::crossfit_contrast_row_design(query) {
        return Vec::new();
    }
    of_designs(RouteCell::SequentialContrast, &["two_decision_always_versus_never"])
}

/// The matched contrast over declared calendar periods, with the nearest-history interval
/// and the outcome model's posterior.
fn history_match(query: &HistoryMatchQuery) -> Vec<GraphlessRoute> {
    if !crate::analysis::design_section_rows::period_history_row_design(query) {
        return Vec::new();
    }
    of_designs(
        RouteCell::HistoryMatch,
        &["within_period_nearest_history", "within_period_history_outcome_model"],
    )
}

/// The design of a temporal-design query: the route design splits the quantile functional and
/// the dose targets that `TemporalDesignQuery::design_name` groups. An observational design
/// has no route, and neither has a setting outside the measured ones: a quantile level other
/// than the median, a local-quadratic derivative or a positive curvature bound, or a survival
/// horizon past [`EXCURSION_ROUTE_HORIZON`].
#[allow(
    clippy::float_cmp,
    reason = "the measured settings are the exact declared values 0.5 and 0.0"
)]
fn temporal_design(query: &TemporalDesignQuery) -> Vec<GraphlessRoute> {
    let design = if let TemporalDesignFunctional::Quantile { level } = query.functional {
        let two_arm = matches!(query.assignment, TemporalAssignment::TwoArm { .. });
        (two_arm && level == 0.5).then_some("quantile")
    } else {
        match &query.assignment {
            TemporalAssignment::TwoArm { .. } => Some("two_arm"),
            TemporalAssignment::MultiArm { categorical: true, .. } => Some("categorical"),
            TemporalAssignment::MultiArm { .. } => Some("multi_arm"),
            TemporalAssignment::Factorial { .. } => Some("factorial"),
            TemporalAssignment::Interference { .. } => Some("interference"),
            TemporalAssignment::Dose { target, .. } => match target {
                TemporalDoseTarget::SmoothedContrast { .. } => Some("continuous_dose"),
                TemporalDoseTarget::SmoothedCurve { .. } => Some("smoothed_dose"),
                TemporalDoseTarget::LocalQuadratic { derivative, curvature_bound, .. } => {
                    (!*derivative && *curvature_bound == Some(0.0)).then_some("dose_grid")
                }
            },
            TemporalAssignment::RegimeSurvival { horizon, .. } => {
                (*horizon <= EXCURSION_ROUTE_HORIZON).then_some("regime_survival")
            }
            TemporalAssignment::ObservationalExcursion { .. }
            | TemporalAssignment::ObservationalRegime { .. } => None,
        }
    };
    design.map_or_else(Vec::new, |design| of_designs(RouteCell::TemporalDesign, &[design]))
}
