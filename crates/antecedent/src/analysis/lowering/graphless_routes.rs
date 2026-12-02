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
