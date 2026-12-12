//! Per-design point and interval fits for randomized-trial effect queries.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{Arc, CausalError, EstimatorId, TableView, TabularData};
use crate::analysis::randomized_adjustment::RandomizedAdjustment;
use antecedent_core::{
    ExecutionContext, RandomizationDesign, RandomizedEffectQuery, RandomizedEstimand,
};
use std::collections::BTreeMap;

/// Labeled action values of a multi-arm design: label, value, variance bound, support.
#[allow(
    clippy::type_complexity,
    reason = "labeled multi-arm value tuple mirrors the public result field type"
)]
pub(super) type MultiArmValues = Arc<[(Arc<str>, f64, f64, usize)]>;

type Interval = Option<[f64; 2]>;

/// The estimator branch a randomized study takes. Query validation makes receipt adjustment,
/// fixed CUPED and ANCOVA mutually exclusive and Bernoulli-only, and the build admits a declared
/// [`RandomizedAdjustment`] on an unadjusted Bernoulli ITT query only, so the branch is a
/// function of the query and the study's declared adjustment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RandomizedMethod {
    Ancova,
    TreatmentOnTreated,
    ComplierEffect,
    FixedCuped,
    EstimatedCuped,
    Bernoulli,
    Complete,
    Cluster,
    ClusterFixedCuped,
    ClusterEstimatedCuped,
    Stratified,
    Factorial2x2,
    MultiArm,
    Switchback,
}

impl RandomizedMethod {
    pub(super) fn of(
        query: &RandomizedEffectQuery,
        adjustment: Option<&RandomizedAdjustment>,
    ) -> Self {
        if !query.ancova_covariates.is_empty() {
            Self::Ancova
        } else if adjustment.is_some_and(|adjustment| adjustment.bernoulli_slope())
            && matches!(query.design, RandomizationDesign::Bernoulli)
        {
            Self::EstimatedCuped
        } else if matches!(adjustment, Some(RandomizedAdjustment::ClusterTotalCupac { .. }))
            && matches!(query.design, RandomizationDesign::Cluster { .. })
        {
            Self::ClusterEstimatedCuped
        } else if query.received_treatment.is_some() {
            if query.estimand == RandomizedEstimand::TreatmentOnTreated {
                Self::TreatmentOnTreated
            } else {
                Self::ComplierEffect
            }
        } else {
            match &query.design {
                RandomizationDesign::Bernoulli if query.fixed_cuped.is_some() => Self::FixedCuped,
                RandomizationDesign::Bernoulli => Self::Bernoulli,
                RandomizationDesign::Complete { .. } => Self::Complete,
                RandomizationDesign::Cluster { .. } if query.fixed_cuped.is_some() => {
                    Self::ClusterFixedCuped
                }
                RandomizationDesign::Cluster { .. } => Self::Cluster,
                RandomizationDesign::Stratified { .. } => Self::Stratified,
                RandomizationDesign::Factorial2x2 { .. } => Self::Factorial2x2,
                RandomizationDesign::MultiArm { .. } => Self::MultiArm,
                RandomizationDesign::Switchback { .. } => Self::Switchback,
            }
        }
    }

    /// Assignment-design tag recorded on the result.
    pub(super) fn design_tag(self) -> &'static str {
        match self {
            Self::Ancova
            | Self::TreatmentOnTreated
            | Self::ComplierEffect
            | Self::FixedCuped
            | Self::EstimatedCuped
            | Self::Bernoulli => "bernoulli",
            Self::Complete => "complete",
            Self::Cluster | Self::ClusterFixedCuped | Self::ClusterEstimatedCuped => "cluster",
            Self::Stratified => "stratified",
            Self::Factorial2x2 => "factorial_2x2",
            Self::MultiArm => "multi_arm",
            Self::Switchback => "switchback",
        }
    }

    pub(super) fn estimator_id(self) -> EstimatorId {
        match self {
            Self::TreatmentOnTreated | Self::ComplierEffect => EstimatorId::RandomizedWaldCace,
            Self::FixedCuped => EstimatorId::RandomizedFixedCupedHt,
            Self::EstimatedCuped => EstimatorId::RandomizedEstimatedCupedHt,
            Self::ClusterFixedCuped => EstimatorId::RandomizedClusterFixedCuped,
            Self::ClusterEstimatedCuped => EstimatorId::RandomizedClusterEstimatedCuped,
            Self::Ancova => EstimatorId::RandomizedAncova,
            Self::Bernoulli | Self::MultiArm => EstimatorId::RandomizedHt,
            Self::Complete | Self::Stratified | Self::Factorial2x2 | Self::Cluster => {
                EstimatorId::RandomizedNeyman
            }
            Self::Switchback => EstimatorId::RandomizedSwitchbackHt,
        }
    }

    pub(super) fn estimand_label(self) -> &'static str {
        match self {
            Self::TreatmentOnTreated => "treatment_on_treated",
            Self::ComplierEffect => "cace_late",
            Self::Factorial2x2 => "factorial_primary_main_effect",
            Self::MultiArm => "multi_arm_itt",
            _ => "itt",
        }
    }

    pub(super) fn diagnostic_id(self) -> &'static str {
        match self {
            Self::TreatmentOnTreated | Self::ComplierEffect => "estimate.randomized.wald_cace_late",
            Self::FixedCuped => "estimate.randomized.fixed_cuped_ht_itt",
            // The code the result verifier reads the covariate's structured field under.
            Self::EstimatedCuped => antecedent_io::graphless_support::ESTIMATED_CUPED_DIAGNOSTIC,
            Self::ClusterFixedCuped => "estimate.randomized.cluster_fixed_cuped_itt",
            Self::ClusterEstimatedCuped => "estimate.randomized.cluster_estimated_cuped_itt",
            Self::Ancova => "estimate.randomized.ancova_itt",
            Self::Bernoulli => "estimate.randomized.ht_itt",
            Self::Switchback => "estimate.randomized.switchback_ht_itt",
            Self::MultiArm => "estimate.randomized.multi_arm_ht_itt",
            Self::Complete | Self::Cluster | Self::Stratified | Self::Factorial2x2 => {
                "estimate.randomized.neyman_itt"
            }
        }
    }

    /// Cluster-level dependence is what the published standard error accounts for.
    pub(super) fn clustered_standard_error(self) -> bool {
        matches!(
            self,
            Self::Cluster
                | Self::ClusterFixedCuped
                | Self::ClusterEstimatedCuped
                | Self::Switchback
        )
    }

    pub(super) fn uncertainty(self, interval_published: bool) -> &'static str {
        match (self, interval_published) {
            (Self::Ancova, false) => "bernoulli_ancova_hc0_variance_no_interval",
            (Self::TreatmentOnTreated, false) => {
                "bernoulli_one_sided_tot_influence_variance_no_interval"
            }
            (Self::ComplierEffect, false) => "bernoulli_wald_cace_influence_variance_no_interval",
            (Self::FixedCuped, false) => {
                "bernoulli_fixed_cuped_ht_conservative_variance_no_interval"
            }
            (Self::EstimatedCuped, false) => {
                "bernoulli_estimated_cuped_ht_standard_error_no_interval"
            }
            (Self::Bernoulli, false) => "bernoulli_ht_conservative_variance_no_interval",
            (Self::Complete, false) => "complete_neyman_variance_upper_bound_no_interval",
            (Self::Cluster, false) => "cluster_neyman_variance_upper_bound_no_interval",
            (Self::ClusterFixedCuped, false) => {
                "cluster_fixed_cuped_neyman_variance_upper_bound_no_interval"
            }
            (Self::ClusterEstimatedCuped, false) => {
                "cluster_estimated_cuped_neyman_variance_no_interval"
            }
            (Self::Stratified, false) => "stratified_neyman_variance_upper_bound_no_interval",
            (Self::Factorial2x2, false) => "factorial_cell_neyman_variance_upper_bound_no_interval",
            (Self::MultiArm, false) => "multi_arm_covariance_free_variance_bound_no_interval",
            (Self::Switchback, false) => {
                "switchback_independent_sequence_sandwich_variance_no_interval"
            }
            (Self::FixedCuped, true) => "bernoulli_fixed_cuped_ht_score_normal_interval",
            (Self::EstimatedCuped, true) => "bernoulli_estimated_cuped_ht_score_normal_interval",
            (Self::Ancova, true) => "bernoulli_ancova_hc0_normal_interval",
            (Self::TreatmentOnTreated, true) => "bernoulli_one_sided_tot_influence_normal_interval",
            (Self::ComplierEffect, true) => "bernoulli_wald_cace_influence_normal_interval",
            (Self::Bernoulli, true) => "bernoulli_ht_score_normal_interval",
            (Self::Complete, true) => "complete_neyman_normal_interval",
            (Self::Cluster, true) => "cluster_neyman_normal_interval",
            (Self::ClusterFixedCuped, true) => "cluster_fixed_cuped_neyman_normal_interval",
            (Self::ClusterEstimatedCuped, true) => "cluster_estimated_cuped_neyman_normal_interval",
            (Self::Stratified, true) => "stratified_neyman_normal_interval",
            (Self::Factorial2x2, true) => "factorial_cell_neyman_pointwise_normal_intervals",
            (Self::MultiArm, true) => "multi_arm_ht_score_pointwise_normal_intervals",
            (Self::Switchback, true) => "switchback_independent_sequence_student_interval",
        }
    }

    /// Uncertainty label and diagnostic of the small-arm interval, for the methods that have one.
    pub(super) fn small_arm(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Ancova => Some((
                "bernoulli_ancova_hc2_bell_mccaffrey_student_interval",
                "Bernoulli ANCOVA with pre-assignment covariates in arms below the normal-interval support (30 observed and 40 expected rows) or with more than two covariates: independent-unit HC2 variance with a Bell-McCaffrey Student pointwise 95% interval conditional on the realized arm sizes, an uncalibrated construction until a coverage record covers it (its coverage is measured for up to two covariates)",
            )),
            Self::Complete => Some((
                "complete_difference_in_means_hc2_bell_mccaffrey_student_interval",
                "Complete-randomization difference in means in arms below the normal-interval support (30 observed rows): per-arm Neyman variance (the HC2 variance of the two-group regression) with a Bell-McCaffrey Student pointwise 95% interval, an uncalibrated construction until a coverage record covers it",
            )),
            _ => None,
        }
    }

    pub(super) fn diagnostic(self, interval_published: bool) -> &'static str {
        match (self, interval_published) {
            (Self::Ancova, false) => {
                "OLS ANCOVA with pre-assignment covariates and independent-row HC0 sandwich variance; no confidence interval: the HC0 interval needs 30 observed and 40 expected rows in each arm, a common assignment probability from 0.2 through 0.8 and at most two covariates, and the uncalibrated HC2 Student interval needs at least 2 observed rows in each arm, 100 rows in all and positive HC2 variance"
            }
            (Self::TreatmentOnTreated, false) => {
                "Treatment-on-treated among recipients under one-sided noncompliance, exclusion, and independent assignment; Wald point and independent-unit influence variance, no interval"
            }
            (Self::ComplierEffect, false) => {
                "Wald CACE/LATE from randomized encouragement and observed receipt; independent-unit influence variance, no interval"
            }
            (Self::FixedCuped, false) => {
                "Horvitz-Thompson ITT on outcomes adjusted by a declared pre-assignment covariate and externally fixed coefficient; observed-arm upper-bound estimator is conservative in randomization expectation; no interval: the score interval needs 30 observed and 40 expected rows in each arm and assignment probabilities from 0.2 through 0.8"
            }
            (Self::EstimatedCuped, false) => {
                "Horvitz-Thompson ITT on outcomes residualized by the pooled outcome-on-covariate slope of a declared pre-assignment covariate, with the independent-row score standard error; no interval: the score interval needs 30 observed and 40 expected rows in each arm, assignment probabilities from 0.2 through 0.8 and a positive standard error"
            }
            (Self::Bernoulli, false) => {
                "Horvitz-Thompson ITT with an observed-arm variance estimator conservative in randomization expectation; no confidence interval: the score interval needs 30 observed and 40 expected rows in each arm and assignment probabilities from 0.2 through 0.8"
            }
            (Self::Complete, false) => {
                "Complete-randomization difference in means with Neyman conservative variance estimate; no confidence interval: the normal interval needs 30 observed rows in each arm and the small-arm Student interval at least 2 observed rows in each arm, 100 rows in all and positive variance"
            }
            (Self::Cluster, false) => {
                "Complete cluster-randomization HT ITT over cluster outcome totals, with Neyman conservative variance; no confidence interval is reported"
            }
            (Self::ClusterFixedCuped, false) => {
                "Complete cluster-randomization ITT over cluster totals of outcomes adjusted by a declared pre-assignment covariate and externally fixed coefficient, with Neyman conservative variance over the cluster totals; no confidence interval: the normal interval needs 30 independently assigned clusters in each arm and a positive variance"
            }
            (Self::ClusterEstimatedCuped, false) => {
                "Complete cluster-randomization ITT after the ordinary least-squares slope of cluster outcome totals on cluster prediction totals; the Neyman variance treats that slope as fixed and publishes no interval below 30 clusters in each arm"
            }
            (Self::Stratified, false) => {
                "Stratified difference in means weighted by block size, with blockwise Neyman conservative variance estimate; no confidence interval is reported"
            }
            (Self::Factorial2x2, false) => {
                "Fixed-cell 2×2 factorial main effects and interaction from four cell means, with cellwise Neyman conservative variance estimates; no confidence interval is reported"
            }
            (Self::MultiArm, false) => {
                "Independent multi-arm assignment with known action probabilities; all contrasts versus reference retain covariance-free variance bounds, no calibrated interval"
            }
            (Self::Switchback, false) => {
                "Unit-period HT ITT with independent-sequence score sandwich variance; arbitrary within-sequence dependence, no interval"
            }
            (Self::FixedCuped, true) => {
                "Bernoulli ITT with an externally fixed pre-assignment CUPED coefficient and independent-unit score-sandwich pointwise 95% interval"
            }
            (Self::EstimatedCuped, true) => {
                "Bernoulli ITT residualized by the pooled outcome-on-covariate slope of a pre-assignment covariate, with the independent-unit score standard error and a pointwise 95% normal interval; the slope is estimated from these rows and its estimation is not propagated into the standard error"
            }
            (Self::Ancova, true) => {
                "Bernoulli ANCOVA with pre-assignment covariates and independent-unit HC0 pointwise 95% interval"
            }
            (Self::TreatmentOnTreated, true) => {
                "Treatment-on-treated among recipients under one-sided noncompliance and exclusion; Wald ratio with an independent-unit influence-function pointwise 95% interval"
            }
            (Self::ComplierEffect, true) => {
                "Wald CACE/LATE from randomized encouragement and observed receipt under exclusion and monotonicity, with an independent-unit influence-function pointwise 95% interval"
            }
            (Self::Bernoulli, true) => {
                "Bernoulli Horvitz-Thompson ITT with known probabilities and an independent-unit score-sandwich pointwise 95% interval"
            }
            (Self::Complete, true) => {
                "Complete-randomization difference in means with a conservative Neyman variance and pointwise 95% normal interval"
            }
            (Self::Cluster, true) => {
                "Cluster-randomized ITT over cluster outcome totals with a conservative cluster-level Neyman variance and pointwise 95% normal interval"
            }
            (Self::ClusterFixedCuped, true) => {
                "Cluster-randomized ITT over cluster totals of outcomes adjusted by an externally fixed pre-assignment CUPED coefficient, with a conservative cluster-level Neyman variance and pointwise 95% normal interval; the cluster is the unit of analysis and the estimand is the unadjusted per-row ITT"
            }
            (Self::ClusterEstimatedCuped, true) => {
                "Cluster-randomized ITT after the ordinary least-squares slope of cluster outcome totals on a pre-assignment prediction, with a conservative cluster-level Neyman variance and pointwise 95% normal interval; the variance treats the slope as fixed and the predictive model's error is not in it"
            }
            (Self::Stratified, true) => {
                "Blocked difference in means with blockwise conservative Neyman variance and pointwise 95% normal interval"
            }
            (Self::Factorial2x2, true) => {
                "Fixed-cell factorial main effects and interaction with separate conservative cellwise variances and pointwise 95% normal intervals; simultaneous coverage is not claimed"
            }
            (Self::MultiArm, true) => {
                "Independent multi-arm HT effects with known probabilities; the retained variance is a covariance-free bound, while separate score-sandwich pointwise 95% intervals cover each action versus reference; simultaneous coverage is not claimed"
            }
            (Self::Switchback, true) => {
                "Unit-period HT ITT with independent-sequence sandwich variance and a pointwise 95% Student interval; no carryover and no between-sequence interference are declared assumptions"
            }
        }
    }
}

/// Secondary factorial contrasts: effect, interaction, and their variance bounds.
#[derive(Clone, Copy)]
pub(super) struct FactorialContrasts {
    pub(super) second_factor_effect: f64,
    pub(super) interaction: f64,
    pub(super) second_factor_variance: f64,
    pub(super) interaction_variance: f64,
}

/// Point estimate, variance and published intervals of one randomized fit.
pub(super) struct TrialFit {
    pub(super) effect: f64,
    pub(super) variance: f64,
    pub(super) control_units: usize,
    pub(super) treatment_units: usize,
    pub(super) blocks: Arc<[Arc<str>]>,
    pub(super) periods: Arc<[Arc<str>]>,
    pub(super) interval_95: Interval,
    pub(super) interval_standard_error: Option<f64>,
    /// Intention-to-treat effect and first stage of a receipt-adjusted fit.
    pub(super) complier_components: Option<(f64, f64)>,
    pub(super) factorial: Option<FactorialContrasts>,
    pub(super) second_factor_interval_95: Interval,
    pub(super) factorial_interaction_interval_95: Interval,
    pub(super) multi_arm_values: MultiArmValues,
    pub(super) multi_arm_intervals_95: Arc<[Interval]>,
    /// What the table's sampling weights did to the fit; `None` for an unweighted fit.
    pub(super) sampling: Option<antecedent_estimate::SamplingWeightRecord>,
    /// Bell-McCaffrey degrees of freedom when the interval is the small-arm Student interval.
    pub(super) small_arm_df: Option<f64>,
    /// Slope fit on cluster totals. `None` unless the method estimated one.
    pub(super) cuped_slope: Option<f64>,
    /// ANCOVA coefficient on each declared covariate, in declaration order. Empty otherwise.
    pub(super) covariate_coefficients: Arc<[(Arc<str>, f64)]>,
}

impl TrialFit {
    fn point(effect: f64, variance: f64, control_units: usize, treatment_units: usize) -> Self {
        Self {
            effect,
            variance,
            control_units,
            treatment_units,
            blocks: Arc::from([]),
            periods: Arc::from([]),
            interval_95: None,
            interval_standard_error: None,
            complier_components: None,
            factorial: None,
            second_factor_interval_95: None,
            factorial_interaction_interval_95: None,
            multi_arm_values: Arc::from([]),
            multi_arm_intervals_95: Arc::from([]),
            sampling: None,
            small_arm_df: None,
            cuped_slope: None,
            covariate_coefficients: Arc::from([]),
        }
    }

    /// The fit with every interval dropped: a handled missingness has no interval method.
    pub(super) fn closed(mut self) -> Self {
        self.interval_95 = None;
        self.interval_standard_error = None;
        self.second_factor_interval_95 = None;
        self.factorial_interaction_interval_95 = None;
        self.multi_arm_intervals_95 = self.multi_arm_values.iter().map(|_| None).collect();
        self.small_arm_df = None;
        self
    }

    /// Publishes the small-arm Student interval with the standard error it was built from.
    fn with_small_arm_interval(
        mut self,
        fit: antecedent_estimate::ancova::SmallArmInterval,
    ) -> Self {
        self.interval_95 = Some(fit.interval_95);
        self.interval_standard_error = Some(fit.variance.sqrt());
        self.small_arm_df = Some(fit.degrees_of_freedom);
        self
    }

    /// Publishes `interval`; its standard error accompanies it only when it exists.
    fn with_interval(mut self, interval: Interval, standard_error: f64) -> Self {
        self.interval_95 = interval;
        if interval.is_some() {
            self.interval_standard_error = Some(standard_error);
        }
        self
    }
}

/// Fits the declared randomized design on (possibly CUPED-adjusted) outcomes, under the
/// study's declared adjustment.
pub(super) fn fit_randomized(
    query: &RandomizedEffectQuery,
    adjustment: Option<&RandomizedAdjustment>,
    data: &TabularData,
    outcomes: &[f64],
) -> Result<TrialFit, CausalError> {
    let method = RandomizedMethod::of(query, adjustment);
    if let Some(weights) = data.storage().weights() {
        return fit_sampling_weighted(query, method, outcomes, weights);
    }
    match method {
        RandomizedMethod::Ancova => fit_ancova(query, data, outcomes),
        RandomizedMethod::EstimatedCuped => fit_estimated_cuped(query, adjustment, data, outcomes),
        RandomizedMethod::TreatmentOnTreated | RandomizedMethod::ComplierEffect => {
            fit_complier(query, outcomes)
        }
        RandomizedMethod::Bernoulli | RandomizedMethod::FixedCuped => {
            Ok(fit_bernoulli(query, outcomes))
        }
        RandomizedMethod::MultiArm => fit_multi_arm(query, outcomes),
        RandomizedMethod::Complete => fit_complete(query, outcomes),
        RandomizedMethod::Cluster | RandomizedMethod::ClusterFixedCuped => {
            fit_cluster(query, outcomes)
        }
        RandomizedMethod::ClusterEstimatedCuped => {
            fit_cluster_estimated_cupac(query, adjustment, data, outcomes)
        }
        RandomizedMethod::Stratified => fit_stratified(query, outcomes),
        RandomizedMethod::Factorial2x2 => fit_factorial(query, outcomes),
        RandomizedMethod::Switchback => fit_switchback(query, outcomes),
    }
}

/// Fits the contrast of a Bernoulli or completely randomized design whose outcomes are
/// missing for some assigned participants, under the declared policy.
///
/// Complete case averages the responders of each arm (outcomes missing completely at random
/// within arm); inverse-probability weighting reweights the responders of each arm by their
/// estimated probability of being observed given the declared covariates. Neither narrows the
/// assignment to the responders, and neither publishes an interval.
pub(super) fn fit_missing_outcomes(
    query: &RandomizedEffectQuery,
    adjustment: Option<&RandomizedAdjustment>,
    data: &TabularData,
    outcomes: &[f64],
    observed: &[bool],
    declaration: &antecedent_data::MissingDeclaration,
    ctx: &ExecutionContext,
) -> Result<TrialFit, CausalError> {
    use antecedent_data::MissingPolicy;
    let assigned = |group: bool| query.realized_assignment.iter().filter(|a| **a == group).count();
    let (controls, treated) = (assigned(false), assigned(true));
    if outcomes.iter().zip(observed).any(|(y, seen)| *seen && !y.is_finite()) {
        return Err(CausalError::Unsupported {
            message: "randomized ITT requires finite observed outcomes",
        });
    }
    if !matches!(
        RandomizedMethod::of(query, adjustment),
        RandomizedMethod::Bernoulli | RandomizedMethod::Complete
    ) {
        return fit_design_with_missing_outcomes(
            query,
            adjustment,
            data,
            outcomes,
            observed,
            declaration,
        );
    }
    match declaration.policy {
        MissingPolicy::CompleteCase => {
            let responders = |group: bool| -> Vec<f64> {
                (0..outcomes.len())
                    .filter(|&i| observed[i] && query.realized_assignment[i] == group)
                    .map(|i| outcomes[i])
                    .collect()
            };
            let fit = antecedent_estimate::randomized_neyman::complete_unit_itt(
                &responders(true),
                &responders(false),
            )
            .ok_or(CausalError::Unsupported {
                message: "complete-case randomized ITT needs at least two responders in each arm",
            })?;
            Ok(TrialFit::point(fit.effect, fit.variance_upper_bound, controls, treated))
        }
        MissingPolicy::InverseProbabilityOfObservation => {
            if let Some(cell) = antecedent_data::first_missing_cell(data, &declaration.covariates)
                .map_err(CausalError::from)?
            {
                return Err(CausalError::Estimate(
                    antecedent_estimate::missing_policy::covariates_incomplete(
                        &cell,
                        "randomized intention-to-treat estimation",
                    ),
                ));
            }
            if declaration.covariates.contains(&query.outcome) {
                return Err(CausalError::Unsupported {
                    message: "the observation model cannot condition on the outcome itself",
                });
            }
            let mut covariates = Vec::with_capacity(declaration.covariates.len() * outcomes.len());
            for &id in declaration.covariates.iter() {
                covariates.extend_from_slice(&data.float64_cow(id).map_err(CausalError::from)?);
            }
            let fit = crate::analysis::randomized_missing::responder_weighted_itt_in(
                outcomes,
                observed,
                &query.realized_assignment,
                &covariates,
                declaration.covariates.len(),
                ctx,
            )?;
            Ok(TrialFit::point(fit.effect, fit.variance, controls, treated))
        }
        _ => Err(CausalError::Unsupported {
            message: "randomized outcomes are missing and the declared policy does not handle them",
        }),
    }
}

/// Cluster, stratified, factorial, multi-arm and switchback designs with missing outcomes:
/// each outcome is replaced by its inverse-probability-of-observation pseudo-outcome (zero for
/// a non-responder), fitted within the unit's assignment group, and the design's own estimator
/// and variance run on every assigned unit. Assignment, blocks, clusters and periods are
/// untouched, and the design's variance (cluster totals, stratum weights, cell contrasts,
/// sequence scores) is applied to the pseudo-outcomes, which carry the influence of the fitted
/// observation model, so estimating the probabilities is accounted for (blocks and clusters
/// are treated as independent of the shared coefficients).
fn fit_design_with_missing_outcomes(
    query: &RandomizedEffectQuery,
    adjustment: Option<&RandomizedAdjustment>,
    data: &TabularData,
    outcomes: &[f64],
    observed: &[bool],
    declaration: &antecedent_data::MissingDeclaration,
) -> Result<TrialFit, CausalError> {
    use antecedent_data::MissingPolicy;
    let group: Vec<usize> = match &query.design {
        RandomizationDesign::MultiArm { assignment, .. } => assignment.to_vec(),
        RandomizationDesign::Factorial2x2 { second_factor_assignment, .. } => query
            .realized_assignment
            .iter()
            .zip(second_factor_assignment.iter())
            .map(|(primary, second)| usize::from(*primary) + 2 * usize::from(*second))
            .collect(),
        _ => query.realized_assignment.iter().map(|a| usize::from(*a)).collect(),
    };
    let mut covariates = Vec::new();
    let mut ncov = 0;
    match declaration.policy {
        MissingPolicy::CompleteCase => {}
        MissingPolicy::InverseProbabilityOfObservation => {
            if let Some(cell) = antecedent_data::first_missing_cell(data, &declaration.covariates)
                .map_err(CausalError::from)?
            {
                return Err(CausalError::Estimate(
                    antecedent_estimate::missing_policy::covariates_incomplete(
                        &cell,
                        "randomized intention-to-treat estimation",
                    ),
                ));
            }
            for &id in declaration.covariates.iter() {
                covariates.extend_from_slice(&data.float64_cow(id).map_err(CausalError::from)?);
            }
            ncov = declaration.covariates.len();
        }
        _ => {
            return Err(CausalError::Unsupported {
                message: "randomized outcomes are missing and the declared policy does not handle them",
            });
        }
    }
    let pseudo = antecedent_estimate::randomized_missing::responder_pseudo_outcomes(
        outcomes,
        observed,
        &group,
        &covariates,
        ncov,
    )?;
    fit_randomized(query, adjustment, data, &pseudo)
}

/// The small-arm Student interval of a trial whose arms are below the normal interval's support,
/// or whose covariate count is outside the normal interval's measured envelope, for a trial
/// large enough to publish one.
///
/// The HC2 Student construction is valid for any covariate count; its coverage is measured only
/// up to two covariates, which the published label and diagnostic say (its calibration status is
/// `not_measured` beyond that envelope).
fn small_arm_interval(
    query: &RandomizedEffectQuery,
    outcomes: &[f64],
    covariates: &[&[f64]],
) -> Option<antecedent_estimate::ancova::SmallArmInterval> {
    (outcomes.len() >= antecedent_estimate::ancova::MIN_ROWS_FOR_SMALL_ARM_INTERVAL)
        .then(|| {
            antecedent_estimate::ancova::small_arm_interval_any_covariates_95(
                outcomes,
                &query.realized_assignment,
                covariates,
            )
        })
        .flatten()
}

fn fit_ancova(
    query: &RandomizedEffectQuery,
    data: &TabularData,
    outcomes: &[f64],
) -> Result<TrialFit, CausalError> {
    let covariates = query
        .ancova_covariates
        .iter()
        .map(|&id| match data.column(id).map_err(CausalError::from)? {
            antecedent_data::ColumnView::Float64(column) => Ok(column.values.as_slice().to_vec()),
            _ => Err(CausalError::Unsupported {
                message: "ANCOVA pre-assignment covariates must be continuous",
            }),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let refs = covariates.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let fit = antecedent_estimate::ancova::fit_ancova(outcomes, &query.realized_assignment, &refs)
        .map_err(|message| CausalError::Unsupported { message })?;
    let interval = antecedent_estimate::ancova::calibrated_bernoulli_interval_95(
        &fit,
        query.assignment_probabilities[0],
    );
    let mut out = TrialFit::point(fit.effect, fit.hc0_variance, fit.control, fit.treated);
    out.covariate_coefficients = query
        .ancova_covariates
        .iter()
        .zip(&fit.covariate_coefficients)
        .map(|(&id, &coefficient)| {
            let name = data.schema().get(id).map_err(CausalError::rejected)?.name.clone();
            Ok((name, coefficient))
        })
        .collect::<Result<Vec<_>, CausalError>>()?
        .into();
    // Arms below the normal interval's support get the small-arm construction.
    let small = interval.is_none().then(|| small_arm_interval(query, outcomes, &refs)).flatten();
    if let Some(small) = small {
        return Ok(out.with_small_arm_interval(small));
    }
    Ok(out.with_interval(interval, fit.hc0_variance.sqrt()))
}

/// Same-sample CUPED: the pooled slope, the residualized contrast and its score standard error
/// come from the one kernel the direct Python entry runs, on the raw outcomes.
fn fit_estimated_cuped(
    query: &RandomizedEffectQuery,
    adjustment: Option<&RandomizedAdjustment>,
    data: &TabularData,
    outcomes: &[f64],
) -> Result<TrialFit, CausalError> {
    let covariate =
        adjustment.map(RandomizedAdjustment::covariate).ok_or(CausalError::Unsupported {
            message: "estimated-slope CUPED requires a declared pre-assignment covariate",
        })?;
    let values = match data.column(covariate).map_err(CausalError::from)? {
        antecedent_data::ColumnView::Float64(column) => column.values.as_slice(),
        _ => {
            return Err(CausalError::Unsupported {
                message: "estimated-slope CUPED pre-assignment covariate must be continuous",
            });
        }
    };
    if values.len() != outcomes.len() || values.iter().any(|x| !x.is_finite()) {
        return Err(CausalError::Unsupported {
            message: "estimated-slope CUPED requires a complete finite pre-assignment covariate",
        });
    }
    let fit = antecedent_estimate::randomized_scores::estimated_cuped_contrast(
        outcomes,
        values,
        &query.realized_assignment,
        &query.assignment_probabilities,
    )
    .map_err(|message| CausalError::Unsupported { message })?;
    let mut trial = TrialFit::point(
        fit.effect,
        fit.standard_error * fit.standard_error,
        fit.control_support,
        fit.treated_support,
    )
    .with_interval(fit.interval_95, fit.standard_error);
    trial.cuped_slope = Some(fit.beta);
    Ok(trial)
}

fn fit_complier(query: &RandomizedEffectQuery, outcomes: &[f64]) -> Result<TrialFit, CausalError> {
    let Some(received) = query.received_treatment.as_ref() else {
        return Err(CausalError::Unsupported {
            message: "receipt-adjusted randomized effects require the received-treatment column",
        });
    };
    let fit = antecedent_estimate::randomized_scores::complier_wald_effect(
        outcomes,
        &query.realized_assignment,
        received,
        &query.assignment_probabilities,
    )
    .ok_or(CausalError::Unsupported {
        message:
            "receipt-adjusted randomized effects require a finite positive receipt first stage",
    })?;
    let controls = query.realized_assignment.iter().filter(|assigned| !**assigned).count();
    let treated = outcomes.len() - controls;
    let mut out = TrialFit::point(fit.effect, fit.variance, controls, treated)
        .with_interval(fit.interval_95, fit.variance.sqrt());
    out.complier_components = Some((fit.intention_to_treat_effect, fit.first_stage));
    Ok(out)
}

fn fit_multi_arm(query: &RandomizedEffectQuery, outcomes: &[f64]) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::MultiArm { assignment, probabilities, arms } = &query.design else {
        unreachable!("multi-arm method requires a multi-arm design")
    };
    let fit =
        antecedent_estimate::multi_arm::estimate_multi_arm(outcomes, assignment, probabilities)
            .map_err(|message| CausalError::Unsupported { message })?;
    let primary = fit[1].value - fit[0].value;
    let primary_variance = 2.0 * (fit[1].variance_bound + fit[0].variance_bound);
    let mut out = TrialFit::point(
        primary,
        primary_variance,
        fit[0].observed_support,
        fit[1].observed_support,
    );
    out.multi_arm_values = arms
        .iter()
        .zip(fit.iter())
        .map(|(label, arm)| {
            (Arc::clone(label), arm.value, arm.variance_bound, arm.observed_support)
        })
        .collect::<Vec<_>>()
        .into();
    let mut standard_error = None;
    let mut intervals = (0..arms.len())
        .map(|arm| {
            if arm == 0 {
                return None;
            }
            antecedent_estimate::randomized_scores::independent_action_contrast(
                outcomes,
                assignment,
                probabilities,
                0,
                arm,
            )
            .and_then(|contrast| {
                if arm == 1 && contrast.interval_95.is_some() {
                    standard_error = Some(contrast.variance_upper_bound.sqrt());
                }
                contrast.interval_95
            })
        })
        .collect::<Vec<_>>();
    if intervals.iter().skip(1).any(Option::is_none) {
        intervals.fill(None);
        standard_error = None;
    }
    out.interval_95 = intervals[1];
    out.interval_standard_error = standard_error;
    out.multi_arm_intervals_95 = intervals.into();
    Ok(out)
}

fn fit_bernoulli(query: &RandomizedEffectQuery, outcomes: &[f64]) -> TrialFit {
    let n = outcomes.len();
    let mut effect_sum = 0.0;
    let mut variance_sum = 0.0;
    let mut control_units = 0;
    let mut treatment_units = 0;
    // E[observed y² / assignment²] = Y(1)²/p + Y(0)²/(1-p).
    // Its excess over the Bernoulli HT design variance is (Y(1)-Y(0))²
    // per unit, including when y is adjusted by fixed pre-assignment CUPED.
    // This is conservative in assignment expectation, not for every realized
    // assignment. The separately gated score interval does not use this bound.
    for ((&y, &treated), &p) in outcomes
        .iter()
        .zip(query.realized_assignment.iter())
        .zip(query.assignment_probabilities.iter())
    {
        if treated {
            treatment_units += 1;
            effect_sum += y / p;
            variance_sum += y * y / (p * p);
        } else {
            control_units += 1;
            effect_sum -= y / (1.0 - p);
            variance_sum += y * y / ((1.0 - p) * (1.0 - p));
        }
    }
    let assignments =
        query.realized_assignment.iter().map(|assigned| usize::from(*assigned)).collect::<Vec<_>>();
    let probabilities =
        query.assignment_probabilities.iter().map(|p| vec![1.0 - p, *p]).collect::<Vec<_>>();
    let mut out = TrialFit::point(
        effect_sum / n as f64,
        variance_sum / (n * n) as f64,
        control_units,
        treatment_units,
    );
    if let Some(contrast) = antecedent_estimate::randomized_scores::independent_action_contrast(
        outcomes,
        &assignments,
        &probabilities,
        0,
        1,
    ) {
        out = out.with_interval(contrast.interval_95, contrast.variance_upper_bound.sqrt());
    }
    out
}

fn fit_complete(query: &RandomizedEffectQuery, outcomes: &[f64]) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::Complete { treated_units } = &query.design else {
        unreachable!("complete method requires a complete design")
    };
    let treated: Vec<f64> = outcomes
        .iter()
        .zip(query.realized_assignment.iter())
        .filter_map(|(&y, &z)| z.then_some(y))
        .collect();
    let control: Vec<f64> = outcomes
        .iter()
        .zip(query.realized_assignment.iter())
        .filter_map(|(&y, &z)| (!z).then_some(y))
        .collect();
    let fit = antecedent_estimate::randomized_neyman::complete_unit_itt(&treated, &control).ok_or(
        CausalError::Unsupported {
            message: "complete-randomized ITT requires finite outcomes and estimable variance",
        },
    )?;
    let out = TrialFit::point(
        fit.effect,
        fit.variance_upper_bound,
        outcomes.len() - treated_units,
        *treated_units,
    );
    // Arms below the normal interval's support get the small-arm construction.
    let small =
        fit.interval_95.is_none().then(|| small_arm_interval(query, outcomes, &[])).flatten();
    if let Some(small) = small {
        return Ok(out.with_small_arm_interval(small));
    }
    Ok(out.with_interval(fit.interval_95, fit.variance_upper_bound.sqrt()))
}

fn fit_cluster(query: &RandomizedEffectQuery, outcomes: &[f64]) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::Cluster { treated_clusters } = &query.design else {
        unreachable!("cluster method requires a cluster design")
    };
    let mut cluster_totals: BTreeMap<&str, (bool, f64)> = BTreeMap::new();
    for (i, outcome) in outcomes.iter().enumerate() {
        let entry = cluster_totals
            .entry(query.assignment_units[i].as_ref())
            .or_insert((query.realized_assignment[i], 0.0));
        entry.1 += outcome;
    }
    let treated: Vec<f64> = cluster_totals
        .values()
        .filter_map(|(assigned, total)| assigned.then_some(*total))
        .collect();
    let control: Vec<f64> = cluster_totals
        .values()
        .filter_map(|(assigned, total)| (!assigned).then_some(*total))
        .collect();
    let clusters = cluster_totals.len();
    let fit = antecedent_estimate::randomized_neyman::complete_cluster_itt(
        &treated,
        &control,
        outcomes.len(),
    )
    .ok_or(CausalError::Unsupported {
        message: "cluster-randomized ITT requires finite cluster totals and estimable variance",
    })?;
    Ok(TrialFit::point(
        fit.effect,
        fit.variance_upper_bound,
        clusters - treated_clusters,
        *treated_clusters,
    )
    .with_interval(fit.interval_95, fit.variance_upper_bound.sqrt()))
}

/// Cluster-total CUPAC: sum the outcome and the prediction to each cluster, fit the slope
/// on those totals, and take the Neyman contrast of the adjusted totals.
fn fit_cluster_estimated_cupac(
    query: &RandomizedEffectQuery,
    adjustment: Option<&RandomizedAdjustment>,
    data: &TabularData,
    outcomes: &[f64],
) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::Cluster { treated_clusters } = &query.design else {
        unreachable!("cluster-total CUPAC requires a cluster design")
    };
    let covariate =
        adjustment.map(RandomizedAdjustment::covariate).ok_or(CausalError::Unsupported {
            message: "cluster-total CUPAC requires a declared pre-assignment prediction",
        })?;
    let values = match data.column(covariate).map_err(CausalError::from)? {
        antecedent_data::ColumnView::Float64(column) => column.values.as_slice(),
        _ => {
            return Err(CausalError::Unsupported {
                message: "cluster-total CUPAC prediction must be continuous",
            });
        }
    };
    if values.len() != outcomes.len() || values.iter().any(|value| !value.is_finite()) {
        return Err(CausalError::Unsupported {
            message: "cluster-total CUPAC requires a complete finite pre-assignment prediction",
        });
    }
    let mut clusters: BTreeMap<&str, (bool, f64, f64)> = BTreeMap::new();
    for (i, outcome) in outcomes.iter().enumerate() {
        let entry = clusters.entry(query.assignment_units[i].as_ref()).or_insert((
            query.realized_assignment[i],
            0.0,
            0.0,
        ));
        entry.1 += outcome;
        entry.2 += values[i];
    }
    let assigned = clusters.values().map(|entry| entry.0).collect::<Vec<_>>();
    let outcome_totals = clusters.values().map(|entry| entry.1).collect::<Vec<_>>();
    let prediction_totals = clusters.values().map(|entry| entry.2).collect::<Vec<_>>();
    let fit = antecedent_estimate::randomized_neyman::estimated_cluster_cuped_itt(
        &outcome_totals,
        &prediction_totals,
        &assigned,
        outcomes.len(),
    )
    .ok_or(CausalError::Unsupported {
        message: "cluster-total CUPAC requires finite cluster totals, a prediction that varies, and estimable variance",
    })?;
    let mut trial = TrialFit::point(
        fit.effect,
        fit.variance_upper_bound,
        clusters.len() - treated_clusters,
        *treated_clusters,
    )
    .with_interval(fit.interval_95, fit.variance_upper_bound.sqrt());
    trial.cuped_slope = Some(fit.theta);
    Ok(trial)
}

fn fit_stratified(
    query: &RandomizedEffectQuery,
    outcomes: &[f64],
) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::Stratified { blocks, treated_per_row } = &query.design else {
        unreachable!("stratified method requires a stratified design")
    };
    let mut grouped: BTreeMap<&str, (Vec<f64>, Vec<f64>, usize)> = BTreeMap::new();
    for i in 0..outcomes.len() {
        let group = grouped
            .entry(&blocks[i])
            .or_insert_with(|| (Vec::new(), Vec::new(), treated_per_row[i]));
        if query.realized_assignment[i] {
            group.0.push(outcomes[i]);
        } else {
            group.1.push(outcomes[i]);
        }
    }
    let cells = grouped
        .values()
        .map(|(treated, control, _)| (treated.as_slice(), control.as_slice()))
        .collect::<Vec<_>>();
    let fit = antecedent_estimate::randomized_neyman::blocked_unit_itt(&cells)
        .ok_or(CausalError::Unsupported {
        message:
            "blocked-randomized ITT requires finite outcomes and estimable within-block variances",
    })?;
    let treatment_units = cells.iter().map(|(treated, _)| treated.len()).sum();
    let control_units = cells.iter().map(|(_, control)| control.len()).sum();
    let mut out =
        TrialFit::point(fit.effect, fit.variance_upper_bound, control_units, treatment_units)
            .with_interval(fit.interval_95, fit.variance_upper_bound.sqrt());
    out.blocks = Arc::clone(blocks);
    Ok(out)
}

fn fit_factorial(query: &RandomizedEffectQuery, outcomes: &[f64]) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::Factorial2x2 { second_factor_assignment, .. } = &query.design else {
        unreachable!("factorial method requires a factorial design")
    };
    let mut cells: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
    for i in 0..outcomes.len() {
        let cell = usize::from(query.realized_assignment[i])
            + 2 * usize::from(second_factor_assignment[i]);
        cells[cell].push(outcomes[i]);
    }
    let fit =
        antecedent_estimate::randomized_neyman::factorial_2x2(cells.each_ref().map(Vec::as_slice))
            .ok_or(CausalError::Unsupported {
                message: "factorial ITT requires finite outcomes and estimable cell variances",
            })?;
    let mut out = TrialFit::point(
        fit.primary,
        fit.main_effect_variance_upper_bound,
        cells[0].len() + cells[2].len(),
        cells[1].len() + cells[3].len(),
    )
    .with_interval(fit.primary_interval_95, fit.main_effect_variance_upper_bound.sqrt());
    out.second_factor_interval_95 = fit.secondary_interval_95;
    out.factorial_interaction_interval_95 = fit.interaction_interval_95;
    out.factorial = Some(FactorialContrasts {
        second_factor_effect: fit.secondary,
        interaction: fit.interaction,
        second_factor_variance: fit.main_effect_variance_upper_bound,
        interaction_variance: fit.interaction_variance_upper_bound,
    });
    Ok(out)
}

fn fit_switchback(
    query: &RandomizedEffectQuery,
    outcomes: &[f64],
) -> Result<TrialFit, CausalError> {
    let RandomizationDesign::Switchback { periods } = &query.design else {
        unreachable!("switchback method requires a switchback design")
    };
    let sequence_ids = query.assignment_units.iter().map(AsRef::as_ref).collect::<Vec<&str>>();
    let fit = antecedent_estimate::switchback::switchback_itt(
        outcomes,
        &query.realized_assignment,
        &query.assignment_probabilities,
        &sequence_ids,
    )
    .ok_or(CausalError::Unsupported {
        message: "switchback ITT requires valid outcomes, probabilities, and independent sequences with global arm support",
    })?;
    let mut out = TrialFit::point(
        fit.effect,
        fit.variance,
        query.realized_assignment.iter().filter(|&&a| !a).count(),
        query.realized_assignment.iter().filter(|&&a| a).count(),
    )
    .with_interval(fit.interval_95, fit.variance.sqrt());
    out.periods = Arc::clone(periods);
    Ok(out)
}

/// Largest number of fixed-count allocations the Fisher test enumerates exhaustively; a design
/// with more allocations is tested by uniform random sampling of allocations instead.
const EXHAUSTIVE_ALLOCATION_LIMIT: u128 = 1 << 22;

/// Allocations sampled by the Monte Carlo Fisher test (the observed allocation is added).
const MONTE_CARLO_ALLOCATIONS: u64 = 100_000;

/// Fixed stream of the Monte Carlo test, so the same table always gives the same p-value.
const RANDOMIZATION_TEST_SEED: u64 = 0x6a09_e667_f3bc_c908;

/// `C(n, k)`, or `None` when it exceeds `limit`.
fn binomial_within(n: usize, k: usize, limit: u128) -> Option<u128> {
    let k = k.min(n - k.min(n));
    let mut value: u128 = 1;
    for i in 0..k {
        value = value.checked_mul((n - i) as u128)? / (i as u128 + 1);
        if value > limit {
            return None;
        }
    }
    Some(value)
}

/// Whether the Fisher test of `query` enumerates every fixed-count allocation, so its p-value is
/// exact, rather than sampling them (a Monte Carlo permutation p-value).
pub(super) fn randomization_test_is_exhaustive(query: &RandomizedEffectQuery) -> bool {
    match &query.design {
        RandomizationDesign::Complete { treated_units } => binomial_within(
            query.realized_assignment.len(),
            *treated_units,
            EXHAUSTIVE_ALLOCATION_LIMIT,
        )
        .is_some(),
        // A Bernoulli design is only tested when every assignment can be enumerated.
        RandomizationDesign::Bernoulli => true,
        _ => false,
    }
}

/// Two-sided Fisher sharp-null p-value of the complete design and the number of allocations it
/// averages over.
///
/// When the fixed-count allocations are few enough (`C(n, treated)` at most
/// `EXHAUSTIVE_ALLOCATION_LIMIT`) every one is enumerated and the p-value is exact, with the
/// allocation count `C(n, treated)`. Beyond that the p-value is the Monte Carlo
/// permutation p-value `(1 + #{draws at least as extreme}) / (1 + draws)` over
/// `MONTE_CARLO_ALLOCATIONS` uniformly sampled allocations (valid, never zero), and the
/// allocation count is `MONTE_CARLO_ALLOCATIONS + 1`: it differs from `C(n, treated)`, which is
/// how a reader tells the two apart.
pub(super) fn exact_randomization_test(
    query: &RandomizedEffectQuery,
    outcomes: &[f64],
    ctx: &ExecutionContext,
) -> Result<(f64, u64), CausalError> {
    if matches!(query.design, RandomizationDesign::Bernoulli) {
        // Probability-weighted enumeration of every Bernoulli assignment: the kernel the
        // direct Python test runs, on the declared per-row probabilities.
        let test = antecedent_estimate::randomized_scores::bernoulli_exact_randomization_test(
            outcomes,
            &query.realized_assignment,
            &query.assignment_probabilities,
        )
        .map_err(|message| CausalError::Unsupported { message })?;
        return Ok((test.p_value, u64::try_from(test.allocations).unwrap_or(u64::MAX)));
    }
    let RandomizationDesign::Complete { treated_units } = &query.design else {
        unreachable!("validated exact test requires complete or Bernoulli randomization")
    };
    fisher_p_value(outcomes, *treated_units, &query.realized_assignment, ctx)
}

// Both arms are summed in original row order, regardless of allocation generation order.
fn allocation_contrast(
    outcomes: &[f64],
    assigned: &[bool],
    treated: usize,
    ctx: &ExecutionContext,
) -> Result<f64, CausalError> {
    let (mut treated_sum, mut control_sum) = (0.0, 0.0);
    for (i, (&outcome, &is_treated)) in outcomes.iter().zip(assigned).enumerate() {
        if i % 4096 == 0 && ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: "randomization_test" });
        }
        if is_treated {
            treated_sum += outcome;
        } else {
            control_sum += outcome;
        }
    }
    Ok(treated_sum / treated as f64 - control_sum / (outcomes.len() - treated) as f64)
}

/// [`exact_randomization_test`] over `treated` treated units of `outcomes.len()`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the sampled position is below the unit count, which is a usize"
)]
fn fisher_p_value(
    outcomes: &[f64],
    treated: usize,
    realized: &[bool],
    ctx: &ExecutionContext,
) -> Result<(f64, u64), CausalError> {
    let n = outcomes.len();
    let k = treated;
    if ctx.cancellation.is_cancelled() {
        return Err(CausalError::Cancelled { stage: "randomization_test" });
    }
    let exhaustive = binomial_within(n, k, EXHAUSTIVE_ALLOCATION_LIMIT);
    let allocations = exhaustive.unwrap_or(u128::from(MONTE_CARLO_ALLOCATIONS));
    let visits = (n as u128).checked_mul(allocations + 1).ok_or_else(|| CausalError::Resource {
        message: "randomization test row-visit quote overflow".into(),
    })?;
    let limit = ctx.randomization_test_limits().max_row_visits;
    if visits > u128::from(limit) {
        return Err(CausalError::Resource {
            message: format!(
                "randomization test requires {visits} row visits, exceeding limit {limit}; raise the randomization test limit to authorize the full allocation schedule"
            ),
        });
    }
    let observed = allocation_contrast(outcomes, realized, k, ctx)?.abs();
    // Reserve the mask and the selected path's index buffer before allocating either.
    let index_count = if exhaustive.is_some() { k } else { n };
    let bytes = n
        .checked_mul(size_of::<bool>())
        .and_then(|mask| {
            index_count
                .checked_mul(size_of::<usize>())
                .and_then(|indices| mask.checked_add(indices))
        })
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| CausalError::Resource {
            message: "randomization test scratch size overflow".to_owned(),
        })?;
    let _scratch = ctx.acquire_admission(0, bytes).map_err(|error| match error {
        antecedent_core::execution::AdmissionError::Cancelled => {
            CausalError::Cancelled { stage: "randomization_test" }
        }
        other => CausalError::Resource {
            message: format!("randomization test scratch admission refused: {other}"),
        },
    })?;
    let mut assigned = vec![false; n];
    if let Some(allocations) = exhaustive {
        let mut chosen: Vec<usize> = (0..k).collect();
        let mut extreme = 0_u64;
        let mut count = 0_u64;
        loop {
            for &i in &chosen {
                assigned[i] = true;
            }
            let contrast = allocation_contrast(outcomes, &assigned, k, ctx)?;
            for &i in &chosen {
                assigned[i] = false;
            }
            count += 1;
            if contrast.abs() + 1e-12 >= observed {
                extreme += 1;
            }
            let mut position = k;
            while position > 0 && chosen[position - 1] == n - k + position - 1 {
                position -= 1;
            }
            if position == 0 {
                break;
            }
            chosen[position - 1] += 1;
            for j in position..k {
                chosen[j] = chosen[j - 1] + 1;
            }
        }
        debug_assert_eq!(u128::from(count), allocations);
        return Ok((extreme as f64 / count as f64, count));
    }
    let mut rng = antecedent_core::CausalRng::from_seed(
        RANDOMIZATION_TEST_SEED ^ ((n as u64) << 32) ^ k as u64,
    );
    let mut order: Vec<usize> = (0..n).collect();
    let mut extreme = 1_u64;
    for _ in 0..MONTE_CARLO_ALLOCATIONS {
        // Partial Fisher-Yates samples a uniform subset, independent of the previous order.
        for i in 0..k {
            if i % 4096 == 0 && ctx.cancellation.is_cancelled() {
                return Err(CausalError::Cancelled { stage: "randomization_test" });
            }
            let j = i + (rng.next_u64() % (n - i) as u64) as usize;
            order.swap(i, j);
        }
        for &i in &order[..k] {
            assigned[i] = true;
        }
        let contrast = allocation_contrast(outcomes, &assigned, k, ctx)?;
        for &i in &order[..k] {
            assigned[i] = false;
        }
        if contrast.abs() + 1e-12 >= observed {
            extreme += 1;
        }
    }
    let allocations = MONTE_CARLO_ALLOCATIONS + 1;
    Ok((extreme as f64 / allocations as f64, allocations))
}

/// Smallest assignment probability; `two_sided` folds each Bernoulli
/// probability to `min(p, 1 - p)`.
pub(super) fn assignment_probability_floor(query: &RandomizedEffectQuery, two_sided: bool) -> f64 {
    if let RandomizationDesign::MultiArm { probabilities, .. } = &query.design {
        probabilities.iter().flat_map(|row| row.iter().copied()).fold(f64::INFINITY, f64::min)
    } else {
        query
            .assignment_probabilities
            .iter()
            .copied()
            .map(|p| if two_sided { p.min(1.0 - p) } else { p })
            .fold(f64::INFINITY, f64::min)
    }
}

/// Smaller of the expected treated and expected control rows of an independent Bernoulli design:
/// the arm's summed known assignment probabilities. Zero for every other design, whose supports
/// state their own arm counts.
pub(super) fn expected_arm_units(query: &RandomizedEffectQuery) -> f64 {
    if !matches!(query.design, RandomizationDesign::Bernoulli) {
        return 0.0;
    }
    let treated: f64 = query.assignment_probabilities.iter().sum();
    treated.min(query.assignment_probabilities.len() as f64 - treated)
}

/// Uncertainty label of a sampling-weighted two-arm fit; no interval is published.
pub(super) const SAMPLING_WEIGHTED_UNCERTAINTY: &str =
    "sampling_weighted_hajek_linearized_variance_no_interval";

/// Diagnostic text of a sampling-weighted two-arm fit.
pub(super) const SAMPLING_WEIGHTED_DIAGNOSTIC: &str = "Sampling-weighted ITT: the difference of the arms' Hajek means in the weighted population the table's sampling weights represent, each row weighted by its sampling weight over the known probability of its assigned arm and weights normalized to mean one; the variance linearizes the two ratio means treating units as independent draws (Neyman's conservative bound for equal weights); rows of weight zero are excluded and counted; no confidence interval is reported";

/// Fits a Bernoulli or completely randomized two-arm design under the table's sampling weights.
///
/// The estimand is the intention-to-treat effect in the weighted population: the difference of
/// the arms' Hajek means with row weights `s_i / P(arm_i)`. Rows of weight zero are excluded
/// and counted. Designs with receipt adjustment, CUPED, ANCOVA, exact randomization inference,
/// clusters, blocks, factors, extra arms or sequences have no sampling-weighted contrast.
fn fit_sampling_weighted(
    query: &RandomizedEffectQuery,
    method: RandomizedMethod,
    outcomes: &[f64],
    weights: &[f64],
) -> Result<TrialFit, CausalError> {
    if !matches!(method, RandomizedMethod::Bernoulli | RandomizedMethod::Complete)
        || query.exact_randomization_test
    {
        return Err(CausalError::Estimate(
            antecedent_estimate::sampling_weights::unsupported_route(
                "sampling weights are read by unadjusted Bernoulli and complete randomization of units; \
             cluster, stratified, factorial, multi-arm, switchback, receipt-adjusted, CUPED, ANCOVA \
             and exact-randomization designs have no sampling-weighted contrast",
            ),
        ));
    }
    let arm_probability: Vec<f64> = query
        .realized_assignment
        .iter()
        .zip(query.assignment_probabilities.iter())
        .map(|(&treated, &p)| if treated { p } else { 1.0 - p })
        .collect();
    let fit = antecedent_estimate::randomized_neyman::weighted_itt(
        outcomes,
        &query.realized_assignment,
        &arm_probability,
        weights,
    )
    .ok_or(CausalError::Unsupported {
        message: "sampling-weighted randomized ITT needs finite outcomes and at least two positive-weight units in each arm",
    })?;
    let rows_used = fit.treated_units + fit.control_units;
    let mut out = TrialFit::point(fit.effect, fit.variance, fit.control_units, fit.treated_units);
    out.sampling = Some(antecedent_estimate::SamplingWeightRecord {
        rows_used: rows_used as u64,
        zero_weight_rows: fit.zero_weight_rows as u64,
        effective_sample_size: fit.effective_sample_size,
        weight_sum: weights.iter().sum(),
    });
    Ok(out)
}

#[cfg(test)]
mod bernoulli_bound_tests {
    use super::fit_bernoulli;
    use antecedent_core::{RandomizedEffectQuery, VariableId};
    use std::sync::Arc;

    // Enumerate the actual independent Bernoulli law, and compare the mean of
    // published values to a separate potential-outcome formula. Also compute
    // the HT assignment variance directly from the 2^n possible point values.
    fn check_assignment_law(y1: &[f64], y0: &[f64], p: &[f64], cuped: Option<(&[f64], f64)>) {
        let n = y1.len();
        let mut mean = 0.0;
        let mut second = 0.0;
        let mut average_bound = 0.0;
        for mask in 0..(1_usize << n) {
            let assignment: Vec<bool> = (0..n).map(|i| mask & (1 << i) != 0).collect();
            let mass =
                (0..n).map(|i| if assignment[i] { p[i] } else { 1.0 - p[i] }).product::<f64>();
            let adjusted: Vec<f64> = (0..n)
                .map(|i| {
                    let observed = if assignment[i] { y1[i] } else { y0[i] };
                    observed - cuped.map_or(0.0, |(x, coefficient)| coefficient * x[i])
                })
                .collect();
            let ids: Vec<Arc<str>> = (0..n).map(|i| Arc::from(format!("unit{i}"))).collect();
            let mut query = RandomizedEffectQuery::bernoulli_itt(
                VariableId::from_raw(0),
                assignment,
                p.to_vec(),
                ids.clone(),
                ids,
                ("control", "treated"),
            );
            if let Some((_, coefficient)) = cuped {
                query = query.with_fixed_cuped(VariableId::from_raw(1), coefficient);
            }
            let fit = fit_bernoulli(&query, &adjusted);
            mean += mass * fit.effect;
            second += mass * fit.effect * fit.effect;
            average_bound += mass * fit.variance;
        }
        let adjusted_potential = |y: &[f64], i: usize| y[i] - cuped.map_or(0.0, |(x, c)| c * x[i]);
        let denominator = (n * n) as f64;
        let true_variance = (0..n)
            .map(|i| {
                let a = adjusted_potential(y1, i);
                let b = adjusted_potential(y0, i);
                p[i] * (1.0 - p[i]) * (a / p[i] + b / (1.0 - p[i])).powi(2)
            })
            .sum::<f64>()
            / denominator;
        let analytic_bound = (0..n)
            .map(|i| {
                let a = adjusted_potential(y1, i);
                let b = adjusted_potential(y0, i);
                a * a / p[i] + b * b / (1.0 - p[i])
            })
            .sum::<f64>()
            / denominator;
        let gap = (0..n).map(|i| (y1[i] - y0[i]).powi(2)).sum::<f64>() / denominator;
        assert!((second - mean * mean - true_variance).abs() < 1e-10);
        assert!((average_bound - analytic_bound).abs() < 1e-10);
        assert!((average_bound - true_variance - gap).abs() < 1e-10);
    }

    #[test]
    fn bernoulli_interval_stays_on_the_independent_score_variance() {
        let n = 80;
        let assignments: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
        let outcomes: Vec<f64> = (0..n).map(|i| (i % 7) as f64 + 1.0).collect();
        let ids: Vec<Arc<str>> = (0..n).map(|i| Arc::from(format!("unit{i}"))).collect();
        let query = RandomizedEffectQuery::bernoulli_itt(
            VariableId::from_raw(0),
            assignments.clone(),
            vec![0.5; n],
            ids.clone(),
            ids,
            ("control", "treated"),
        );
        let fit = fit_bernoulli(&query, &outcomes);
        let scores: Vec<f64> = outcomes
            .iter()
            .zip(assignments)
            .map(|(y, treated)| if treated { 2.0 * y } else { -2.0 * y })
            .collect();
        let mean = scores.iter().sum::<f64>() / n as f64;
        let score_variance =
            scores.iter().map(|score| (score - mean).powi(2)).sum::<f64>() / (n * (n - 1)) as f64;
        assert!((fit.effect - mean).abs() < 1e-12);
        assert!((fit.interval_standard_error.unwrap() - score_variance.sqrt()).abs() < 1e-12);
        assert!(fit.interval_95.is_some());
    }

    #[test]
    fn bernoulli_ht_bound_is_conservative_in_assignment_expectation() {
        let equal = [10.0; 4];
        let p = [0.5; 4];
        check_assignment_law(&equal, &equal, &p, None);
        // Each unit's HT score is ±20: Var(mean) = 400/n.
        let variance =
            p.iter().map(|p| p * (1.0 - p) * (10.0 / p + 10.0 / (1.0 - p)).powi(2)).sum::<f64>()
                / 16.0;
        assert!((variance - 400.0 / 4.0).abs() < 1e-12);

        let y1 = [4.0, -1.0, 3.0, 9.0];
        let y0 = [1.0, 2.0, -2.0, 5.0];
        let p = [0.2, 0.35, 0.6, 0.8];
        check_assignment_law(&y1, &y0, &p, None);
        let x = [1.0, -2.0, 0.5, 3.0];
        check_assignment_law(&y1, &y0, &p, Some((&x, 1.25)));
    }
}

#[cfg(test)]
mod fisher_tests {
    use super::{MONTE_CARLO_ALLOCATIONS, allocation_contrast, binomial_within, fisher_p_value};
    use antecedent_core::ExecutionContext;

    #[test]
    fn binomial_stops_at_the_limit() {
        assert_eq!(binomial_within(6, 3, 100), Some(20));
        assert_eq!(binomial_within(6, 5, 100), Some(6));
        assert_eq!(binomial_within(40, 20, 1 << 22), None);
    }

    #[test]
    fn small_designs_are_enumerated_exactly() {
        let outcomes = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0];
        let assigned = [false, false, false, true, true, true];
        let (p, allocations) =
            fisher_p_value(&outcomes, 3, &assigned, &ExecutionContext::for_tests(42)).unwrap();
        assert_eq!(allocations, 20);
        assert!((p - 2.0 / 20.0).abs() < 1e-12);
    }

    #[test]
    fn observed_allocation_is_included_despite_rounding() {
        // The former total-minus-treated calculation gives every allocation a smaller
        // absolute statistic than the separately summed observed arms (and p = 0).
        let outcomes = [
            -7.199_619_291_182_174,
            -6.495_018_842_300_632,
            -9.402_742_742_215_064,
            -7_413_320_277_575_814.0,
            -0.430_139_582_939_972_45,
        ];
        let assigned = [false, false, true, true, false];
        let ctx = ExecutionContext::for_tests(42);
        let (p, count) = fisher_p_value(&outcomes, 2, &assigned, &ctx).unwrap();
        assert_eq!(count, 10);
        assert!(p >= 1.0 / count as f64);
        // Different sample orders of the same subset must build the same mask and statistic.
        let mut mask = [false; 5];
        for i in [3, 2] {
            mask[i] = true;
        }
        assert_eq!(
            allocation_contrast(&outcomes, &assigned, 2, &ctx).unwrap().to_bits(),
            allocation_contrast(&outcomes, &mask, 2, &ctx).unwrap().to_bits()
        );
    }

    #[test]
    fn large_designs_use_a_deterministic_monte_carlo_p_value() {
        let outcomes: Vec<f64> = (0..40).map(|i| f64::from(i % 7) + 0.1 * f64::from(i)).collect();
        let assigned: Vec<bool> = (0..40).map(|i| i < 20).collect();
        let ctx = ExecutionContext::for_tests(42);
        let (p, allocations) = fisher_p_value(&outcomes, 20, &assigned, &ctx).unwrap();
        assert_eq!(allocations, MONTE_CARLO_ALLOCATIONS + 1);
        assert!(p > 0.0 && p <= 1.0);
        assert_eq!(fisher_p_value(&outcomes, 20, &assigned, &ctx).unwrap(), (p, allocations));
    }

    #[test]
    fn fisher_scratch_is_admitted_and_released() {
        use antecedent_core::execution::AdmissionPool;
        let bytes = (4 * size_of::<bool>() + 2 * size_of::<usize>()) as u64;
        let tight = AdmissionPool::fixed(1, bytes - 1);
        let ctx = ExecutionContext::for_tests(42).with_admission(tight.clone());
        assert!(matches!(
            fisher_p_value(&[1.0, 2.0, 3.0, 4.0], 2, &[true, true, false, false], &ctx),
            Err(super::CausalError::Resource { .. })
        ));
        assert_eq!(tight.available().bytes(), bytes - 1);

        let pool = AdmissionPool::fixed(1, bytes);
        let ctx = ExecutionContext::for_tests(42).with_admission(pool.clone());
        assert!(
            fisher_p_value(&[1.0, 2.0, 3.0, 4.0], 2, &[true, true, false, false], &ctx).is_ok()
        );
        assert_eq!(pool.available().bytes(), bytes);
        let mut cancelled = ExecutionContext::for_tests(42).with_admission(pool.clone());
        cancelled.cancellation = antecedent_core::CancellationToken::cancel_after_checks(2);
        assert!(matches!(
            fisher_p_value(&[1.0, 2.0, 3.0, 4.0], 2, &[true, true, false, false], &cancelled),
            Err(super::CausalError::Cancelled { .. })
        ));
        assert_eq!(pool.available().bytes(), bytes);

        // Monte Carlo owns a full n-entry shuffle buffer, not a k-entry subset.
        let n = 40;
        let mc_bytes = (n * (size_of::<bool>() + size_of::<usize>())) as u64;
        let tight = AdmissionPool::fixed(1, mc_bytes - 1);
        let ctx = ExecutionContext::for_tests(42).with_admission(tight.clone());
        let realized: Vec<bool> = (0..n).map(|i| i < n / 2).collect();
        assert!(matches!(
            fisher_p_value(&vec![1.0; n], n / 2, &realized, &ctx),
            Err(super::CausalError::Resource { .. })
        ));
        assert_eq!(tight.available().bytes(), mc_bytes - 1);
    }

    #[test]
    fn the_row_visit_work_ceiling_refuses_fisher_and_monte_carlo_quotes_before_scanning() {
        // the Fisher work ceiling refuses before scans without changing the schedule
        {
            use antecedent_core::RandomizationTestLimits;
            let outcomes = [1.0, 2.0, 3.0, 4.0];
            let assigned = [true, true, false, false];
            let tight = ExecutionContext::for_tests(42)
                .with_randomization_test_limits(RandomizationTestLimits { max_row_visits: 27 });
            assert!(matches!(
                fisher_p_value(&outcomes, 2, &assigned, &tight),
                Err(super::CausalError::Resource { .. })
            ));
            let sufficient = tight
                .with_randomization_test_limits(RandomizationTestLimits { max_row_visits: 28 });
            assert_eq!(
                fisher_p_value(&outcomes, 2, &assigned, &sufficient).unwrap(),
                (1.0 / 3.0, 6)
            );
            let mut before_scan = tight.clone();
            before_scan.cancellation = antecedent_core::CancellationToken::cancel_after_checks(1);
            assert!(matches!(
                fisher_p_value(&outcomes, 2, &assigned, &before_scan),
                Err(super::CausalError::Resource { .. })
            ));
            assert!(!before_scan.cancellation.is_requested());
            assert_eq!(tight.randomization_test_limits().max_row_visits, 27);
            assert_eq!(
                sufficient.clone().serial_inner().randomization_test_limits().max_row_visits,
                28
            );
            let cancelled = tight.clone();
            cancelled.cancellation.cancel();
            assert!(matches!(
                fisher_p_value(&outcomes, 2, &assigned, &cancelled),
                Err(super::CausalError::Cancelled { .. })
            ));
        }

        // the Monte Carlo work quote includes all draws and the observed scan
        {
            use antecedent_core::RandomizationTestLimits;
            let n = 40;
            let outcomes = vec![1.0; n];
            let assigned: Vec<bool> = (0..n).map(|i| i < n / 2).collect();
            let visits = n as u64 * (MONTE_CARLO_ALLOCATIONS + 1);
            let ctx = ExecutionContext::for_tests(42).with_randomization_test_limits(
                RandomizationTestLimits { max_row_visits: visits - 1 },
            );
            assert!(matches!(
                fisher_p_value(&outcomes, n / 2, &assigned, &ctx),
                Err(super::CausalError::Resource { .. })
            ));
        }
    }

    #[test]
    fn fisher_respects_cancelled_context() {
        let ctx = ExecutionContext::for_tests(42);
        ctx.cancellation.cancel();
        assert!(matches!(
            fisher_p_value(&[1.0, 2.0], 1, &[true, false], &ctx),
            Err(super::CausalError::Cancelled { stage: "randomization_test" })
        ));

        // The second observation occurs inside the first long row scan.
        let mut ctx = ExecutionContext::for_tests(42);
        ctx.cancellation = antecedent_core::CancellationToken::cancel_after_checks(1);
        let outcomes = vec![1.0; 8192];
        let assigned = vec![false; 8192];
        assert!(matches!(
            allocation_contrast(&outcomes, &assigned, 1, &ctx),
            Err(super::CausalError::Cancelled { stage: "randomization_test" })
        ));
    }
}
