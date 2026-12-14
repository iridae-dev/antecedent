//! Statistical algorithms and linear-algebra backends.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(antecedent_numerical_integrity, feature(f128))]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod adaptive_inference;
pub mod binomial_interval;
pub mod ci;
pub mod cluster;
#[doc(hidden)]
pub mod conformal;
pub mod continuous_error;
pub mod covariance;
mod cox_ipcw;
pub mod dcor;
pub mod describe;
pub mod design;
pub mod divergence;
pub mod error;
pub mod execution_quote;
pub mod faer_backend;
pub mod faer_scope;
pub mod fdr;
pub mod fit_counts;
pub mod fitted_regime_q;
pub mod gam;
pub mod glm;
pub mod gram;
pub mod identified_set;
pub mod interference;
pub mod joint_law;
pub mod layout_rules;
pub mod linalg;
pub mod linear_program;
pub mod longitudinal_policy;
pub mod longitudinal_regime;
pub mod m_estimate;
pub mod matching;
pub mod matching_boxtree;
pub mod measurement_error;
pub mod observation;
pub mod power;
pub mod propagation_chain;
pub use cox_ipcw::{CoxBreslowFit, CoxIpcwFit, cox_breslow, cox_ipcw};
pub mod propensity;
pub mod quantile;
pub mod regularized;
pub mod response;
#[doc(hidden)]
pub mod result_law;
#[path = "ci/sparse_discrete.rs"]
mod sparse_discrete;
pub mod special;
pub mod stacking;
pub use sparse_discrete::SparseDiscreteCi;
pub mod survival;
pub mod synthesis;
pub mod synthesis_transport;
#[cfg(test)]
mod test_util;
pub mod twosls;
mod weight_validation;
mod welford;

pub use ci::{
    BayesFactorCi, BlockTest, CalibrationReport, CiBatchRequest, CiBatchResult, CiPreparationPlan,
    CiQuery, CiResult, CiWorkspace, ConditionalIndependence, ConditionalIndependenceTest,
    ConfidenceMethod, GPDC_NYSTROM_MAX_INDUCING_POINTS, GSquared, Gpdc, GpdcNystrom, KnnDependence,
    KnnDependenceWorkspace, MixedKnnDependence, MultivariatePartialCorrelation, OracleCi,
    PairwiseMultivariateCi, PartialCorrelation, PosteriorDependenceCi, PosteriorPredictiveCi,
    PreparedCiTest, RegressionCi, RobustPartialCorrelation, SignificanceMethod, SymbolicCmi,
    WeightedPartialCorrelation, calibrate_parcorr_like, ci_from_name, ensure_alpha_resolvable,
};
#[cfg(test)]
pub(crate) use cluster::panel_effective_lag;
#[allow(deprecated, reason = "re-exported until its 4.0 removal")]
pub use cluster::{MAX_CLUSTER_DIMENSIONS, MAX_MULTIWAY_WORK};
pub use cluster::{
    bartlett_weight, cluster_meat_scalar, combine_inclusion_exclusion, effective_nw_lag,
    few_cluster_t_ratio, intern_cluster_tuples, multiway_subset_masks, multiway_work,
    newey_west_meat_scalar, panel_hac_meat_scalar,
};
pub use covariance::{
    Hc2Coefficient, SandwichKind, coefficient_covariance, coefficient_covariance_in,
    hc2_coefficient_bell_mccaffrey, score_coefficient_covariance, symmetric_eigen,
};
pub use dcor::distance_correlation;
pub use describe::{iid_se, mean_and_sample_variance, mean_and_se};
pub use design::{
    BasisKind, CompiledDesign, ContrastCodingKind, DesignColumn, DesignColumnMap, DesignColumnRole,
    RecordedContrast, RecordedSmooth, StandardizationRecord, StandardizedColumn,
    standardize_columns,
};
pub use divergence::{
    DEFAULT_MECHANISM_PERMUTATIONS, PermutationTestResult, change_point_two_sample,
    classifier_two_sample, gaussian_kl, kernel_two_sample, kernel_two_sample_with_permutations,
    likelihood_ratio_permutations, max_abs_cusum, mean_diff_two_sample, mean_var,
    residual_likelihood_ratio, sample_std,
};
pub use error::{GlmRefusalKind, StatsError};
pub use faer_backend::FaerBackend;
pub use fdr::{
    FdrAdjustment, MultipleTestingMethod, adjust_pvalues, benjamini_hochberg, benjamini_yekutieli,
    bonferroni, holm,
};
pub use gam::{
    AdditiveDesign, GamFit, GamOptions, GamWorkspace, PredictorMatrix, RoughnessPenalty,
    SmoothSpec, expand_bspline, fit_gam, fit_gam_fixed_weighted_design, fit_gam_weighted,
    fit_gam_weighted_design, predict_gam,
};
pub use glm::{
    ChoiceUtility, NonlinearChoiceError, NonlinearConditionalLogitFit,
    NonlinearConditionalLogitOptions, SOBOL_DIMENSIONS, ShapeProfile, ShapeSearchOptions,
    UtilityNotEvaluable, fit_nonlinear_conditional_logit,
};
pub use glm::{
    ConditionalLogitDesign, ConditionalLogitError, ConditionalLogitFit, ConditionalLogitOptions,
    conditional_logit_log_likelihood, fit_conditional_logit, fit_conditional_logit_with_context,
};
pub use glm::{
    DEFAULT_RIDGE_ON_SEPARATION, GlmDesignRef, GlmFamily, GlmFit, GlmLaplaceFit, GlmOptions,
    MultinomialDesignRef, MultinomialFit, NbAlphaPolicy, fit_glm, fit_glm_ridge,
    fit_glm_ridge_weighted, fit_glm_weighted, fit_logistic_weighted, fit_logit_laplace,
    fit_multinomial_logit, fit_multinomial_logit_weighted, logit_working_row,
};
pub use gram::{
    accumulate_xtx_xty_row, chol_log_det, chol_solve, cholesky_spd, column_is_constant, form_xtx,
    form_xty, invert_square, solve_spd,
};
pub use identified_set::{
    IdentifiedSetInterval, IdentifiedSetIntervalMethod, imbens_manski_critical_value,
    imbens_manski_influence, imbens_manski_posterior_draws, imbens_manski_shared_replicates,
};
pub use interference::{
    ExposureProbabilities, ExposureProbabilityMethod, RandomizationContrast, RandomizationMean,
    exposure_probabilities, exposure_probabilities_with_context, exposures, randomization_contrast,
    randomization_mean,
};
pub use joint_law::{
    CALIBRATION_STATUS, CORRELATION_RANGE_LABEL, CorrelationRangeEnvelope,
    DRAW_EXCHANGEABLE_RANK_CONSTRUCTION, DRAW_INTERPOLATED_CONSTRUCTION, DecisionVerdict,
    DrawSpread, ExceedanceDecision, IntervalCandidate, JointLawError, LinearMoments,
    MIXTURE_EQUAL_TAIL_CONSTRUCTION, Marginal, MixtureMoments, MomentSummary,
    NORMAL_APPROXIMATION_CONSTRUCTION, PairStructure, PairedMoments, STRUCTURAL_ENVELOPE_LABEL,
    UNCALIBRATED_SPREAD_LABEL, ValueBounds, ValueFunctional, aligned_functional_draws,
    aligned_functional_mean, aligned_linear_draws, aligned_map_draws, composed_exceedance_decision,
    correlation_range_envelope, covariance_envelope, difference_cdf_envelope,
    draw_interval_candidate, draw_spread, frechet_expectation_envelope, functional_envelope,
    linear_combination_moments, linear_variance_envelope, marginal_interval_candidate,
    mixture_exceedance, mixture_marginal, mixture_moments, normal_interval_candidate,
    paired_moments, product_moment_envelope, sum_cdf_envelope,
};
pub use linalg::{DenseLinearAlgebra, FitDiagnostics, LeastSquaresFit, LeastSquaresWorkspace};
pub use m_estimate::{MEstimateFit, MEstimateOptions, fit_huber_m};
pub use matching::{MatchingDistance, MatchingIndex, nearest_euclidean_scalar};
pub use matching_boxtree::BoxTreeIndex;
pub use observation::{
    GaussianObservation, KaplanMeierIpcw, ObservationProbabilityFit, censoring_tail_restriction,
    fit_observation_logistic, fit_observation_logistic_admitting,
    gaussian_observation_log_likelihood, kaplan_meier_ipcw, selected_outcome_pseudo_values,
};
#[allow(deprecated, reason = "re-exported until its 4.0 removal")]
pub use propagation_chain::MAX_EXPRESSION_TERMS;
pub use propagation_chain::{
    ChainError, Coefficient, ColumnSummary, Combine, Decision, Enclosure, Evaluated, ExprTerm,
    PoolOutcome, Preposterior, PreposteriorOutcome, StageOp, StageSpec, UnaryFn, decide,
    evaluate_columns, evaluate_enclosures, independent_product_table, moment_matched_normal_table,
    moment_matched_normal_table_with_work_limit, preposterior, shared_row_correlation, summarize,
    validate_spec, weights_from_log,
};
pub use propensity::{
    PropensityFit, PropensityWorkspace, fit_propensity, fit_propensity_diagnostic,
    fit_propensity_in_place, fit_propensity_weighted, fit_propensity_weighted_in_place,
    predict_propensity,
};
pub use quantile::{
    QuantileRule, equal_tail_interval_sorted, mad_sigma, median_sorted, quantile_sorted,
};
pub use regularized::{
    LassoFit, LassoOptions, RidgeIntercept, first_col_is_exact_ones, fit_lasso,
    fit_lasso_with_ones_column, fit_ridge_with, predict_lasso, ridge_gram_inverse,
    ridge_gram_inverse_with, soft_threshold,
};
pub use response::{
    GaussianMixtureDensity, LocalPolynomialBiasCorrected, LocalPolynomialInfluence,
    LocalPolynomialPoint, LocalQuadraticWorkspace, diagonal_low_rank_quadratic_traces,
    gaussian_density, gaussian_local_quadratic_adjusted_influence_prechecked,
    gaussian_local_quadratic_bias_corrected, gaussian_local_quadratic_bias_corrected_influence,
    gaussian_local_quadratic_influence, gaussian_local_quadratic_influence_prechecked,
    gaussian_local_quadratic_influence_weighted_with, gaussian_local_quadratic_influence_with,
    gaussian_local_quadratic_weighted, silverman_bandwidth, silverman_normal_reference_factor,
};
pub use special::{
    NORMAL_Q975, chi_square_sf, gamma_q, gauss_hermite_standard_normal, gauss_legendre, ln_beta,
    ln_gamma, normal_ppf, regularized_incomplete_beta, student_t_ppf, student_t_sf,
};
pub use synthesis::{
    BetweenStudyMethod, CovarianceCheck, DEPENDENCE_ENVELOPE_LABEL, DependenceEnvelope,
    HierarchicalPosterior, MeanPrior, PooledEstimate, RandomEffectsEstimate, SynthesisError,
    TauPrior, check_covariance, equicorrelated_gls, fixed_effect_gls,
    fixed_effect_inverse_variance, hierarchical_normal_borrowing, pooled_dependence_envelope,
    random_effects_dersimonian_laird, random_effects_reml,
};
pub use twosls::{
    FirstStageDiagnostics, IvBlocks, IvMoments, JointTwoSlsFit, TwoSlsFit, TwoSlsMomentFit,
    anderson_rubin_confidence_set, anderson_rubin_confidence_set_from_moments,
    anderson_rubin_kf_critical, anderson_rubin_statistic, f_critical, fit_2sls,
    fit_2sls_from_moments, fit_joint_2sls, fit_wls,
};
pub use welford::Welford;
