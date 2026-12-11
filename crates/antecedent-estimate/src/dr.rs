//! Doubly robust CATE learner (`DrLearner`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{AssumptionSet, AverageEffectQuery, ExecutionContext, TargetPopulation};
use antecedent_data::{TableView, TabularData};
use antecedent_expr::IdentifiedEstimand;
use antecedent_learn::{LearnerSpec, LinearSpec, LogisticSpec, PredictionTask, RidgeSpec};
use antecedent_stats::{SandwichKind, coefficient_covariance};

use crate::adjustment::EffectEstimate;
use crate::arm::TreatmentArm;
use crate::cluster_dml_aipw::{ClusterDml, DeclaredUnits};
use crate::error::EstimationError;
use crate::interval_construction::IntervalConstruction;
use crate::learn_nuisance::{cached_aipw_nuisances, design_for_spec, learn_err, resolve_nuisance};
use crate::overlap::OverlapPolicy;
use crate::prepare::{require_adjustment_shaped, validate_ate_query_with_targets};
use crate::propensity::{
    PreparedPropensityProblem, clip_of, default_propensity_overlap,
    prepare_propensity_problem_with_levels, trim_of, trim_retained_rows,
};
use crate::sampling_weights::SamplingWeights;

/// Cross-fitted DR-Learner: CATE from a final-stage regression on the DR score.
#[derive(Clone, Debug, PartialEq)]
pub struct DrLearner {
    /// Cross-fit folds.
    pub folds: usize,
    /// Outcome nuisance.
    pub outcome: LearnerSpec,
    /// Treatment nuisance.
    pub treatment: LearnerSpec,
    /// Final-stage regression of the DR pseudo-outcome.
    pub final_learner: LearnerSpec,
    /// Overlap policy.
    pub overlap: OverlapPolicy,
    /// Declared independence unit of a whole-cluster cross-fit: the nuisances scoring a unit
    /// are fit on other units, and the marginal ATE's standard error is the cluster sandwich
    /// of the cross-fitted scores.
    pub units: DeclaredUnits,
    /// Sampling weights of every row of the source table (see [`crate::sampling_weights`]).
    /// The nuisance learners, the marginal ATE and the final-stage regression are all fit
    /// under them (each learner must carry prior weights). The linear final stage's pointwise
    /// standard errors and profile inference are the HC0 sandwich of the weighted least-squares
    /// fit; a weighted fit keeps no retargetable score table.
    pub sampling_weights: Option<SamplingWeights>,
    /// The interval construction the fit publishes under (see [`IntervalConstruction`]).
    pub interval_construction: IntervalConstruction,
    /// Nominal level of the declared interval; defaults to [`crate::DECLARED_INTERVAL_LEVEL`].
    pub interval_level: f64,
    /// Prespecified profiles evaluated with pointwise linear HC0 inference and published with
    /// the fit in [`crate::EstimateHeterogeneity::pointwise`]. Empty publishes none.
    pub pointwise_profiles: Vec<CateProfile>,
    /// The caller's own cross-fit fold of every row of the source table, set by
    /// [`Self::with_fold_assignment`].
    fold_assignment: Option<Arc<[u32]>>,
}

type CateFitResult = (EffectEstimate, Option<Arc<[PointwiseCateEstimate]>>);

/// A prespecified profile in the complete ordered adjustment set.
///
/// Profile inference is deliberately restricted to exact empirical support: the complete
/// design row must occur among retained observations in both treatment arms.
#[derive(Clone, Debug, PartialEq)]
pub struct CateProfile {
    /// Covariate values in the same order as [`PreparedPropensityProblem::adjustment_set`].
    pub values: Arc<[f64]>,
}

/// Pointwise inferential result for one prespecified, exactly supported profile.
/// The estimand is the best linear projection of the CATE onto the adjustment
/// variables at this profile; it equals the true CATE only under a correctly
/// specified linear or saturated final stage.
#[derive(Clone, Debug, PartialEq)]
pub struct PointwiseCateEstimate {
    /// Profile values in adjustment-set order.
    pub profile: CateProfile,
    /// Linear-final-stage prediction of the cross-fitted DR score at this profile.
    pub estimate: f64,
    /// HC0 standard error evaluated at this profile.
    pub standard_error: f64,
    /// Pointwise 95% normal-approximation lower bound; not calibrated in this release.
    pub lower_95: f64,
    /// Pointwise 95% normal-approximation upper bound; not calibrated in this release.
    pub upper_95: f64,
    /// Lower bound of the normal-approximation interval at [`Self::level`]; not calibrated.
    pub lower: f64,
    /// Upper bound of the normal-approximation interval at [`Self::level`]; not calibrated.
    pub upper: f64,
    /// Nominal level of [`Self::lower`] and [`Self::upper`], the fit's declared interval level.
    pub level: f64,
    /// Retained observed control units at the exact profile.
    pub control_count: usize,
    /// Retained observed treated units at the exact profile.
    pub treated_count: usize,
}

impl Default for DrLearner {
    fn default() -> Self {
        Self::new()
    }
}

impl DrLearner {
    /// Ridge / logistic nuisances and a linear final stage.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            folds: 5,
            outcome: LearnerSpec::Ridge(RidgeSpec { lambda: 1.0 }),
            treatment: LearnerSpec::Logistic(LogisticSpec { ridge_lambda: 0.0 }),
            final_learner: LearnerSpec::Linear(LinearSpec {}),
            overlap: default_propensity_overlap(),
            units: DeclaredUnits {
                spec: None,
                first: None,
                first_source: None,
                second: None,
                second_source: None,
            },
            sampling_weights: None,
            interval_construction: IntervalConstruction::Default,
            interval_level: crate::DECLARED_INTERVAL_LEVEL,
            pointwise_profiles: Vec::new(),
            fold_assignment: None,
        }
    }

    /// Declare the interval construction the fit publishes under.
    #[must_use]
    pub fn with_interval_construction(mut self, construction: IntervalConstruction) -> Self {
        self.interval_construction = construction;
        self
    }

    /// Declare the nominal level of the interval the declared construction publishes.
    #[must_use]
    pub fn with_interval_level(mut self, level: f64) -> Self {
        self.interval_level = level;
        self
    }

    /// Declare the exact-support profiles whose pointwise linear inference the fit publishes.
    #[must_use]
    pub fn with_pointwise_profiles(mut self, profiles: Vec<CateProfile>) -> Self {
        self.pointwise_profiles = profiles;
        self
    }

    /// Declare sampling weights for every row of the source table.
    #[must_use]
    pub fn with_sampling_weights(mut self, weights: SamplingWeights) -> Self {
        self.sampling_weights = Some(weights);
        self
    }

    /// Declare whole-cluster cross-fitting over the unit labels set with
    /// [`Self::with_cluster_ids`] or [`Self::with_source_cluster_ids`].
    #[must_use]
    pub fn with_cluster_dml(mut self, spec: ClusterDml) -> Self {
        self.units.spec = Some(spec);
        self
    }

    /// Unit label of every analysed row.
    #[must_use]
    pub fn with_cluster_ids(mut self, labels: Vec<u32>) -> Self {
        self.units.first = Some(labels);
        self
    }

    /// Unit label of every row of the source table (length must equal its row count).
    #[must_use]
    pub fn with_source_cluster_ids(mut self, labels: Vec<u32>) -> Self {
        self.units.first_source = Some(labels);
        self
    }

    /// Second-endpoint label of every analysed row of a dyadic unit.
    #[must_use]
    pub fn with_second_cluster_ids(mut self, labels: Vec<u32>) -> Self {
        self.units.second = Some(labels);
        self
    }

    /// Second-endpoint label of every source row of a dyadic unit.
    #[must_use]
    pub fn with_source_second_cluster_ids(mut self, labels: Vec<u32>) -> Self {
        self.units.second_source = Some(labels);
        self
    }

    /// Adapt one shared spec to each first-stage nuisance task.
    #[must_use]
    pub const fn with_learner(mut self, spec: LearnerSpec) -> Self {
        self.outcome = spec.for_task(PredictionTask::Regression);
        self.treatment = spec.for_task(PredictionTask::BinaryProbability);
        self
    }

    /// Outcome nuisance.
    #[must_use]
    pub const fn with_outcome(mut self, spec: LearnerSpec) -> Self {
        self.outcome = spec;
        self
    }

    /// Treatment nuisance.
    #[must_use]
    pub const fn with_treatment(mut self, spec: LearnerSpec) -> Self {
        self.treatment = spec;
        self
    }

    /// Final-stage CATE regression.
    #[must_use]
    pub const fn with_final_learner(mut self, spec: LearnerSpec) -> Self {
        self.final_learner = spec;
        self
    }

    /// Fold count.
    #[must_use]
    pub const fn with_folds(mut self, folds: usize) -> Self {
        self.folds = folds;
        self
    }

    /// Cross-fit on the caller's own folds: one fold id per row of the source table, in row
    /// order. The fold count becomes the number the ids name (their largest plus one), so each
    /// id below it must be used by at least one analysed row. Preparation refuses an assignment
    /// of another length, a fold count changed afterwards by [`Self::with_folds`], an empty
    /// fold, and a cluster-unit declaration (which owns the plan itself). The fold assignment is
    /// part of the estimator's identity.
    #[must_use]
    pub fn with_fold_assignment(mut self, ids: Vec<u32>) -> Self {
        self.folds = crate::crossfit_plan::declared_fold_count(&ids);
        self.fold_assignment = Some(Arc::from(ids));
        self
    }

    /// The declared fold assignment of every source row, when [`Self::with_fold_assignment`]
    /// set one.
    #[must_use]
    pub fn fold_assignment(&self) -> Option<&[u32]> {
        self.fold_assignment.as_deref()
    }

    /// Overlap policy.
    #[must_use]
    pub const fn with_overlap(mut self, overlap: OverlapPolicy) -> Self {
        self.overlap = overlap;
        self
    }

    /// Prepare the adjustment design.
    ///
    /// # Errors
    ///
    /// Non-adjustment estimand or propensity prepare failure.
    pub fn prepare(
        &self,
        data: &TabularData,
        estimand: &IdentifiedEstimand,
        query: &AverageEffectQuery,
    ) -> Result<PreparedPropensityProblem, EstimationError> {
        require_adjustment_shaped(estimand, "DRLearner requires an adjustment-shaped estimand")?;
        crate::interval_construction::require_interval_level(self.interval_level)?;
        validate_ate_query_with_targets(query)?;
        self.units.check_source_rows(data.row_count())?;
        let mut problem = prepare_propensity_problem_with_levels(
            data,
            estimand,
            query,
            self.overlap,
            None,
            crate::propensity::OtherLevels::default(),
            self.sampling_weights.as_ref(),
        )?;
        self.units.declare(
            &mut problem,
            query.outcome_functional == antecedent_core::OutcomeFunctional::Mean,
            self.overlap,
        )?;
        if let Some(declared) = self.fold_assignment.as_deref() {
            crate::crossfit_plan::declare_fold_assignment(
                &mut problem,
                declared,
                self.folds,
                data.row_count(),
            )?;
        }
        Ok(problem)
    }

    /// Row-identified cross-fitted AIPW score table of the marginal ATE this learner reports
    /// (the mean of its pseudo-outcome), or `None` when trimming redefines the population.
    /// It is the same table [`Self::fit`] attaches: the marginal AIPW score, never a score
    /// derived from the fitted CATE.
    ///
    /// # Errors
    ///
    /// A target other than `AllObserved`, fewer than two folds, or a failed nuisance fit.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn score_table(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
    ) -> Result<Option<crate::scores::ScoreTable>, EstimationError> {
        self.score_table_kernel(problem, ctx)
    }

    #[doc(hidden)]
    pub fn score_table_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
    ) -> Result<Option<crate::scores::ScoreTable>, EstimationError> {
        if !matches!(problem.target_population, TargetPopulation::AllObserved) {
            return Err(EstimationError::TargetPopulation);
        }
        if self.folds < 2 {
            return Err(EstimationError::data_msg("DRLearner requires at least two folds"));
        }
        if !crate::dml::scores_retargetable(problem) {
            return Ok(None);
        }
        let nuisance =
            cached_aipw_nuisances(problem, self.outcome, self.treatment, self.folds, ctx)?;
        crate::dml::aipw_score_table(
            problem,
            &nuisance,
            self.folds,
            [self.outcome, self.treatment],
            "dr_learner",
        )
        .map(Some)
    }

    /// Fit OOF nuisances, the DR pseudo-outcome, and the final-stage CATE.
    ///
    /// # Errors
    ///
    /// Learner failure or a target other than `AllObserved`.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_kernel(problem, ctx, assumptions)
    }

    #[doc(hidden)]
    pub fn fit_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        if self.pointwise_profiles.is_empty()
            && matches!(self.interval_construction, IntervalConstruction::Default)
        {
            return self.fit_point(problem, ctx, assumptions);
        }
        if !self.pointwise_profiles.is_empty()
            && !matches!(self.final_learner, LearnerSpec::Linear(_))
        {
            return Err(EstimationError::data_msg(
                "pointwise DR CATE inference requires an unpenalized linear final stage",
            ));
        }
        let (effect, profiles) =
            self.fit_with_profiles(problem, &self.pointwise_profiles, ctx, assumptions)?;
        let mut effect = self.publish_units(effect, problem, ctx)?;
        effect.heterogeneity.pointwise = profiles;
        self.declare_interval(problem, ctx, effect)
    }

    /// The fit without a declared construction or profiles.
    fn fit_point(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        let (effect, _) = self.fit_with_profiles(problem, &[], ctx, assumptions)?;
        self.publish_units(effect, problem, ctx)
    }

    fn declare_interval(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        effect: EffectEstimate,
    ) -> Result<EffectEstimate, EstimationError> {
        match self.interval_construction {
            IntervalConstruction::Default => Ok(effect),
            IntervalConstruction::PopulationLinear => {
                let interval = self.population_linear_from(problem, ctx, effect)?;
                Ok(crate::interval_construction::published(
                    IntervalConstruction::PopulationLinear,
                    interval.estimate,
                    interval.lower,
                    interval.upper,
                    interval.level,
                ))
            }
            _ => Err(crate::interval_construction::not_formed_by()),
        }
    }

    /// Fit the DR learner with caller-supplied first-stage nuisance factories.
    ///
    /// The final CATE learner remains the configured built-in learner. The external
    /// factories receive isolated fold rows and are not retained in the built-in cache.
    ///
    /// # Errors
    ///
    /// Refuses unsupported targets, incompatible factories, invalid predictions,
    /// failed fits, cancellation, or invalid overlap and fold declarations.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit_with_factories(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        outcome: &dyn antecedent_learn::LearnerFactory,
        treatment: &dyn antecedent_learn::LearnerFactory,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_with_factories_kernel(problem, ctx, assumptions, outcome, treatment)
    }

    #[doc(hidden)]
    pub fn fit_with_factories_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        mut assumptions: AssumptionSet,
        outcome: &dyn antecedent_learn::LearnerFactory,
        treatment: &dyn antecedent_learn::LearnerFactory,
    ) -> Result<EffectEstimate, EstimationError> {
        if !matches!(problem.target_population, TargetPopulation::AllObserved) {
            return Err(EstimationError::TargetPopulation);
        }
        if !matches!(self.interval_construction, IntervalConstruction::Default)
            || !self.pointwise_profiles.is_empty()
        {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "a declared interval construction or pointwise profiles are formed from the \
                 built-in nuisances, not from caller-supplied learner factories",
            ));
        }
        let ids = crate::learn_nuisance::retained_fold_ids(problem, self.folds, ctx)?;
        let design = antecedent_learn::DesignView::from_column_major(
            &problem.design_matrix,
            problem.nrows,
            problem.design_ncols,
        )
        .map_err(learn_err)?;
        let nuisance = antecedent_learn::aipw_crossfit::cross_fit_aipw_with_factories(
            &antecedent_learn::IsolatedFactory::new(outcome),
            &antecedent_learn::IsolatedFactory::new(treatment),
            design,
            design,
            &problem.outcome,
            &problem.treatment,
            (self.folds, ids),
            ctx,
            problem.sampling_weights.as_ref().map(|s| &*s.weights),
        )
        .map_err(crate::learn_nuisance::aipw_cross_fit_error)?;
        crate::learn_nuisance::declare_unverified_factories(&mut assumptions, "dr_learner");
        let (mut effect, _) = self.fit_from_nuisance(problem, &[], ctx, assumptions, &nuisance)?;
        let fold_ids: Vec<u32> = nuisance.3.fold_assignment.iter().map(|&f| u32::from(f)).collect();
        effect.crossfit.fold_assignment = Some(Arc::from(fold_ids.clone()));
        effect.crossfit.retain_oof_nuisances(&nuisance.0, &nuisance.1, &nuisance.2);
        if let Some(table) = effect.scores.table.as_mut() {
            let unit_suffix =
                match (problem.fold_assignment.as_deref(), problem.fold_units.as_deref()) {
                    (None, Some(units)) => {
                        crate::cluster_dml_aipw::provenance_suffix(units, problem.fold_unit_kind)
                    }
                    _ => String::new(),
                };
            table.nuisance_provenance = Arc::from(format!(
                "{};route=dr_learner;outcome=caller_factory;treatment=caller_factory{unit_suffix}",
                crate::dml::DML_CROSSFIT_PROVENANCE
            ));
        }
        if problem.sampling_weights.is_some() && self.units.spec.is_some() {
            self.units.publish_weighted(
                effect,
                problem,
                &fold_ids,
                u32::try_from(self.folds).unwrap_or(u32::MAX),
            )
        } else {
            self.units.publish(effect, problem)
        }
    }

    /// Form a population ATE interval under independent homoskedastic Gaussian
    /// arm-linear outcomes, including training-fold fit uncertainty and a declared
    /// finite-ridge mean correction. The default robust fit remains unchanged.
    ///
    /// # Errors
    /// Nonlinear outcome learners, dependence, unsupported target, failed fit, or invalid level.
    #[deprecated(
        since = "3.1.0",
        note = "declare DrLearner::with_interval_construction(IntervalConstruction::PopulationLinear) and read the study's published interval"
    )]
    pub fn population_linear_interval(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        level: f64,
    ) -> Result<crate::population_aipw::PopulationAipwInterval, EstimationError> {
        let estimate = self.fit_point(problem, ctx, assumptions)?;
        self.population_linear_at(problem, ctx, estimate, level)
    }

    fn population_linear_from(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        estimate: EffectEstimate,
    ) -> Result<crate::population_aipw::PopulationAipwInterval, EstimationError> {
        self.population_linear_at(problem, ctx, estimate, self.interval_level)
    }

    fn population_linear_at(
        &self,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
        estimate: EffectEstimate,
        level: f64,
    ) -> Result<crate::population_aipw::PopulationAipwInterval, EstimationError> {
        if self.units.spec.is_some() {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "population linear DR learner requires IID AIPW",
            ));
        }
        let ridge = match self.outcome {
            LearnerSpec::Linear(_) => 0.0,
            LearnerSpec::Ridge(spec) => spec.lambda,
            _ => {
                return Err(EstimationError::unsupported_coded(
                    antecedent_core::reason_code!("route_not_supported"),
                    "population linear interval requires a linear outcome learner",
                ));
            }
        };
        let nuisance =
            cached_aipw_nuisances(problem, self.outcome, self.treatment, self.folds, ctx)?;
        let propensity = crate::learn_nuisance::guarded_propensity(
            &nuisance.2,
            crate::propensity::clip_of(problem.overlap),
        )?;
        let folds: Vec<u32> = nuisance.3.fold_assignment.iter().map(|&f| u32::from(f)).collect();
        crate::population_aipw::interval(problem, estimate, &propensity, &folds, ridge, level)
    }

    /// Replace the iid standard error by the declared unit's cluster sandwich (the weighted
    /// influence's, for a sampling-weighted fit that keeps no score table).
    fn publish_units(
        &self,
        effect: EffectEstimate,
        problem: &PreparedPropensityProblem,
        ctx: &ExecutionContext,
    ) -> Result<EffectEstimate, EstimationError> {
        if problem.sampling_weights.is_some() && self.units.spec.is_some() {
            let nuisance =
                cached_aipw_nuisances(problem, self.outcome, self.treatment, self.folds, ctx)?;
            let fold_ids: Vec<u32> =
                nuisance.3.fold_assignment.iter().map(|&f| u32::from(f)).collect();
            return self.units.publish_weighted(
                effect,
                problem,
                &fold_ids,
                u32::try_from(self.folds).unwrap_or(u32::MAX),
            );
        }
        self.units.publish(effect, problem)
    }

    /// Fit and evaluate prespecified profiles with pointwise linear HC0 inference.
    ///
    /// Every profile must exactly match a row in the retained empirical design, have at least
    /// one retained unit in each treatment arm, and all such rows must pass the configured
    /// propensity clip. This exact-support API intentionally refuses continuous extrapolation.
    /// Returned bounds are uncalibrated and must not be described as calibrated intervals.
    #[deprecated(
        since = "3.1.0",
        note = "declare DrLearner::with_pointwise_profiles and read EstimateHeterogeneity::pointwise from the study's estimate"
    )]
    pub fn fit_pointwise_profiles(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[CateProfile],
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<(EffectEstimate, Arc<[PointwiseCateEstimate]>), EstimationError> {
        if profiles.is_empty() {
            return Err(EstimationError::data_msg(
                "pointwise CATE inference requires at least one prespecified profile",
            ));
        }
        if !matches!(self.final_learner, LearnerSpec::Linear(_)) {
            return Err(EstimationError::data_msg(
                "pointwise DR CATE inference requires an unpenalized linear final stage",
            ));
        }
        let (effect, results) = self.fit_with_profiles(problem, profiles, ctx, assumptions)?;
        let effect = self.publish_units(effect, problem, ctx)?;
        let results = results.ok_or_else(|| {
            EstimationError::data_msg(
                "pointwise CATE profiles were requested but the fit returned none",
            )
        })?;
        Ok((effect, results))
    }

    #[allow(clippy::too_many_lines, reason = "one cohesive nuisance-fit-and-profile routine")]
    fn fit_with_profiles(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[CateProfile],
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<CateFitResult, EstimationError> {
        if !matches!(problem.target_population, TargetPopulation::AllObserved) {
            return Err(EstimationError::TargetPopulation);
        }
        if self.folds < 2 {
            return Err(EstimationError::data_msg("DRLearner requires at least two folds"));
        }
        let nuisance =
            cached_aipw_nuisances(problem, self.outcome, self.treatment, self.folds, ctx)?;
        let (mut effect, profiles) =
            self.fit_from_nuisance(problem, profiles, ctx, assumptions, &nuisance)?;
        if effect.crossfit.fold_assignment.is_none() {
            let fold_ids: Vec<u32> =
                nuisance.3.fold_assignment.iter().map(|&f| u32::from(f)).collect();
            effect.crossfit.fold_assignment = Some(Arc::from(fold_ids));
        }
        Ok((effect, profiles))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one cohesive final-stage fit, prediction, uncertainty, and profile assembly"
    )]
    fn fit_from_nuisance(
        &self,
        problem: &PreparedPropensityProblem,
        profiles: &[CateProfile],
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        nuisance: &crate::learn_nuisance::AipwPredictions,
    ) -> Result<CateFitResult, EstimationError> {
        let crate::dml::AipwMarginal { phi, ehat, effect } =
            crate::dml::aipw_marginal_from_nuisance(problem, nuisance, assumptions)?;
        let raw_e = &nuisance.2;
        let (factory, _) = resolve_nuisance(
            self.final_learner,
            PredictionTask::Regression,
            problem.design_matrix.as_ref(),
            problem.nrows,
            problem.design_ncols,
            &phi,
            ctx,
        )?;
        let view = design_for_spec(
            self.final_learner,
            problem.design_matrix.as_ref(),
            problem.nrows,
            problem.design_ncols,
        )?;
        // The reported ATE averages the common-support rows only, so the CATE regression is
        // fitted on those rows too; trimmed extreme-weight rows would otherwise dominate the
        // final stage while being excluded from the estimand.
        let retained = trim_retained_rows(raw_e, trim_of(problem.overlap))?;
        let retained_rows: Option<Vec<u64>> = retained
            .as_ref()
            .map(|rows| {
                rows.iter()
                    .map(|&i| {
                        u64::try_from(i).map_err(|_| {
                            EstimationError::data_msg(
                                "address the row by GlobalId and keep ChunkIndex inside one bounded chunk. A u32 backend feature flag is not that attempt",
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let fit_view = match &retained_rows {
            Some(rows) => {
                view.with_rows(antecedent_learn::RowSelection::new(rows)).map_err(learn_err)?
            }
            None => view,
        };
        let final_weights = problem.sampling_weights.as_ref().map(|s| &*s.weights);
        if final_weights.is_some() {
            crate::learn_nuisance::require_weight_capable(factory.as_ref(), self.final_learner)?;
        }
        let fitted = factory
            .fit(fit_view, antecedent_learn::TargetView::new(&phi), final_weights, ctx)
            .map_err(learn_err)?;
        FINAL_EFFECT_FITS.with(|count| count.set(count.get().saturating_add(1)));
        let mut cate = vec![0.0; problem.nrows];
        fitted.predict(view, &mut cate, ctx).map_err(learn_err)?;
        let mut effect = crate::dml::attach_crossfit_aipw_table(
            effect.with_cate(Some(Arc::from(cate.clone()))).with_cate_se(linear_cate_pointwise_se(
                self.final_learner,
                view,
                &phi,
                &cate,
                retained.as_deref(),
                final_weights,
            )),
            problem,
            nuisance,
            crate::dml::CrossfitAipwTableContext {
                folds: self.folds,
                learners: [self.outcome, self.treatment],
                route: "dr_learner",
                seed: ctx.rng.master_seed(),
                clipped: &ehat,
            },
        )?;
        effect.crossfit.learner_provenance.push(fitted.provenance());
        match fitted.portable() {
            Ok(predictor) => {
                let features: Vec<u32> = problem.adjustment_set.iter().map(|v| v.raw()).collect();
                // The support contract is the box of the rows the final model was fitted on
                // (the common-support rows when trimming applies), so a consumer can refuse
                // rows the model never saw. It is retained only when it can be computed.
                let covariate_columns: Vec<&[f64]> =
                    problem.covariates.iter().map(|column| &column[..]).collect();
                let support = if covariate_columns.len() == features.len() {
                    antecedent_learn::EffectSupport::from_rows(
                        &covariate_columns,
                        retained.as_deref(),
                    )
                } else {
                    None
                };
                let model = crate::FittedEffect {
                    version: 1,
                    features,
                    intercept: view.ncols() == problem.design_ncols,
                    predictor,
                    support,
                };
                model.validate()?;
                effect.heterogeneity.fitted_effect = Some(Arc::new(model));
            }
            Err(antecedent_learn::LearnError::Unsupported { .. }) => {}
            Err(error) => return Err(learn_err(error)),
        }
        let pointwise = if profiles.is_empty() {
            None
        } else {
            Some(Arc::from(pointwise_profile_results(
                self.final_learner,
                problem,
                profiles,
                &phi,
                &cate,
                raw_e,
                retained.as_deref(),
                final_weights,
                self.interval_level,
            )?))
        };
        Ok((effect, pointwise))
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the fitted scores, propensities, retained rows and sampling weights are distinct inputs of one profile pass"
)]
fn pointwise_profile_results(
    spec: LearnerSpec,
    problem: &PreparedPropensityProblem,
    profiles: &[CateProfile],
    phi: &[f64],
    cate: &[f64],
    propensity: &[f64],
    retained: Option<&[usize]>,
    weights: Option<&[f64]>,
    level: f64,
) -> Result<Vec<PointwiseCateEstimate>, EstimationError> {
    if !matches!(spec, LearnerSpec::Linear(_)) {
        return Err(EstimationError::data_msg("pointwise CATE requires a linear final stage"));
    }
    if !(level > 0.0 && level < 1.0) {
        return Err(EstimationError::data_msg(
            "the pointwise profile interval level must lie strictly between 0 and 1",
        ));
    }
    let quantile = antecedent_stats::normal_ppf(0.5 + level / 2.0);
    let rows: Vec<usize> = retained.map_or_else(|| (0..problem.nrows).collect(), <[usize]>::to_vec);
    let clip = clip_of(problem.overlap).unwrap_or(crate::overlap::DEFAULT_PROPENSITY_CLIP);
    let mut output = Vec::with_capacity(profiles.len());
    for profile in profiles {
        if profile.values.len() != problem.adjustment_set.len()
            || profile.values.iter().any(|v| !v.is_finite())
        {
            return Err(EstimationError::data_msg(
                "CATE profile must contain one finite value per adjustment variable",
            ));
        }
        let matching: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&r| {
                problem.covariates.iter().zip(profile.values.iter()).all(|(col, value)| {
                    col[r].partial_cmp(value) == Some(std::cmp::Ordering::Equal)
                })
            })
            .collect();
        let control_count = matching
            .iter()
            .filter(|&&r| !TreatmentArm::is_treated_indicator(problem.treatment[r]))
            .count();
        let treated_count = matching
            .iter()
            .filter(|&&r| TreatmentArm::is_treated_indicator(problem.treatment[r]))
            .count();
        if control_count == 0 || treated_count == 0 {
            return Err(EstimationError::data_msg(
                "CATE profile lacks exact retained empirical support in both treatment arms",
            ));
        }
        if matching.iter().any(|&r| {
            !propensity[r].is_finite()
                || if clip > 0.0 {
                    propensity[r] < clip || propensity[r] > 1.0 - clip
                } else {
                    propensity[r] <= 0.0 || propensity[r] >= 1.0
                }
        }) {
            return Err(EstimationError::data_msg(
                "CATE profile rows fail the configured propensity overlap clip",
            ));
        }
        let p = problem.design_ncols;
        let x: Vec<f64> = std::iter::once(1.0).chain(profile.values.iter().copied()).collect();
        let mut design = vec![0.0; rows.len() * p];
        for c in 0..p {
            for (i, &r) in rows.iter().enumerate() {
                design[c * rows.len() + i] =
                    if c == 0 { 1.0 } else { problem.covariates[c - 1][r] };
            }
        }
        let mut residuals: Vec<f64> = rows.iter().map(|&r| phi[r] - cate[r]).collect();
        if let Some(weights) = weights {
            // Weighted least squares is ordinary least squares on rows scaled by √m, and its
            // HC0 sandwich is `(X'WX)⁻¹ Σ m² e² x xᵀ (X'WX)⁻¹`.
            let m = rows.len();
            for (k, &r) in rows.iter().enumerate() {
                let root = weights[r].sqrt();
                residuals[k] *= root;
                for c in 0..p {
                    design[c * m + k] *= root;
                }
            }
        }
        let covariance =
            coefficient_covariance(&design, rows.len(), p, &residuals, SandwichKind::Hc0)
                .map_err(|_| EstimationError::data_msg("CATE HC0 covariance is not estimable"))?;
        let estimate = matching[0].to_owned();
        let fitted = cate[estimate];
        let mut variance = 0.0;
        for j in 0..p {
            for k in 0..p {
                variance += x[j] * covariance[j * p + k] * x[k];
            }
        }
        if !variance.is_finite() || variance < 0.0 {
            return Err(EstimationError::data_msg("CATE HC0 variance is invalid"));
        }
        let standard_error = variance.sqrt();
        output.push(PointwiseCateEstimate {
            profile: profile.clone(),
            estimate: fitted,
            standard_error,
            lower_95: fitted - antecedent_stats::NORMAL_Q975 * standard_error,
            upper_95: fitted + antecedent_stats::NORMAL_Q975 * standard_error,
            lower: fitted - quantile * standard_error,
            upper: fitted + quantile * standard_error,
            level,
            control_count,
            treated_count,
        });
    }
    Ok(output)
}

/// HC0 sandwich SEs for a linear CATE regression of orthogonal scores, from the single
/// definition in the learner layer (shared with the replay).
fn linear_cate_pointwise_se(
    spec: LearnerSpec,
    x: antecedent_learn::DesignView<'_>,
    phi: &[f64],
    cate: &[f64],
    rows: Option<&[usize]>,
    weights: Option<&[f64]>,
) -> Option<Arc<[f64]>> {
    antecedent_learn::dr_replay::linear_cate_pointwise_se(spec, x, phi, cate, rows, weights)
        .map(Arc::from)
}

#[cfg(test)]
#[allow(deprecated, reason = "the tests compare the deprecated direct fit")]
mod tests {
    use antecedent_core::StreamDomain;

    use std::sync::Arc;

    use antecedent_core::{
        AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec, RoleHint,
        SmallRoleSet, ValueType, VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
    };
    use antecedent_expr::{ExprId, IdentifiedEstimand};
    use antecedent_kernels::standard_normal;

    use super::*;

    fn interaction_scm(n: usize, seed: u64) -> (TabularData, IdentifiedEstimand, Vec<f64>) {
        let mut rng =
            ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0x51u64);
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let zi = standard_normal(&mut rng);
            let p = antecedent_kernels::sigmoid(-0.3 + 0.6 * zi);
            let ti = if rng.next_f64() < p { 1.0 } else { 0.0 };
            z[i] = zi;
            t[i] = ti;
            y[i] = (1.0 + zi) * ti + 0.4 * zi + standard_normal(&mut rng) * 0.4;
        }
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "z",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(t),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(2),
                    Arc::from(z.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        (
            TabularData::new(storage),
            IdentifiedEstimand::backdoor(
                "backdoor.adjustment",
                Arc::from([VariableId::from_raw(2)]),
                ExprId::from_raw(0),
            ),
            z,
        )
    }

    fn categorical_interaction_scm(n: usize, seed: u64) -> (TabularData, IdentifiedEstimand) {
        let mut rng =
            ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0xA11u64);
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let zi = if rng.next_f64() >= 0.5 { 1.0 } else { 0.0 };
            let ti = if rng.next_f64() < if zi > 0.5 { 0.7 } else { 0.3 } { 1.0 } else { 0.0 };
            z[i] = zi;
            t[i] = ti;
            y[i] = (1.0 + zi) * ti + 0.4 * zi + standard_normal(&mut rng) * 0.25;
        }
        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "z",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(t),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(y),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(2),
                    Arc::from(z),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        (
            TabularData::new(storage),
            IdentifiedEstimand::backdoor(
                "backdoor.adjustment",
                Arc::from([VariableId::from_raw(2)]),
                ExprId::from_raw(0),
            ),
        )
    }

    #[test]
    fn caller_factories_match_builtin_first_stage_and_cate() {
        let (data, estimand, _) = interaction_scm(300, 3);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let estimator = DrLearner::new();
        let prep = estimator.prepare(&data, &estimand, &query).unwrap();
        let outcome =
            antecedent_learn::resolve_for(estimator.outcome, PredictionTask::Regression).unwrap();
        let treatment =
            antecedent_learn::resolve_for(estimator.treatment, PredictionTask::BinaryProbability)
                .unwrap();
        let ctx = ExecutionContext::for_tests(1);
        let expected = estimator.fit(&prep, &ctx, AssumptionSet::new()).unwrap();
        let actual = estimator
            .fit_with_factories(
                &prep,
                &ctx,
                AssumptionSet::new(),
                outcome.as_ref(),
                treatment.as_ref(),
            )
            .unwrap();
        assert!((actual.ate - expected.ate).abs() < 1e-12);
        for (a, b) in actual
            .heterogeneity
            .cate
            .as_ref()
            .unwrap()
            .iter()
            .zip(expected.heterogeneity.cate.as_ref().unwrap().iter())
        {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn interaction_recovers_monotone_cate() {
        let (data, estimand, z) = interaction_scm(900, 3);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = DrLearner::new();
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let effect = est.fit(&prep, &ExecutionContext::for_tests(1), AssumptionSet::new()).unwrap();
        let cate = effect.heterogeneity.cate.as_ref().expect("cate");
        let mut pairs: Vec<(f64, f64)> =
            z.iter().zip(cate.iter()).map(|(&zi, &c)| (zi, c)).collect();
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let lo =
            pairs[..pairs.len() / 4].iter().map(|p| p.1).sum::<f64>() / (pairs.len() / 4) as f64;
        let hi = pairs[3 * pairs.len() / 4..].iter().map(|p| p.1).sum::<f64>()
            / (pairs.len() - 3 * pairs.len() / 4) as f64;
        assert!(hi > lo + 0.2, "cate should rise with z: lo={lo} hi={hi}");
        let mean_phi =
            effect.scores.influence.as_ref().map(|p| p.iter().sum::<f64>() / p.len() as f64);
        if let Some(m) = mean_phi {
            assert!(m.abs() < 1e-10, "influence must be centered: {m}");
        }
        let se =
            effect.heterogeneity.cate_se.as_ref().expect("linear final stage supports CATE SEs");
        assert_eq!(se.len(), cate.len());
        assert!(se.iter().all(|&s| s.is_finite() && s > 0.0));
    }

    #[test]
    fn pointwise_cate_inference_tracks_known_linear_truth_and_is_separate_from_point() {
        // The target is tau(z)=1+z. Check the pointwise estimate and its inferential
        // standard error at prespecified support profiles; leaf dispersion is not used.
        let (data, estimand, z) = interaction_scm(8_000, 35);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let learner = DrLearner::new();
        let prepared = learner.prepare(&data, &estimand, &query).unwrap();
        let effect =
            learner.fit(&prepared, &ExecutionContext::for_tests(1), AssumptionSet::new()).unwrap();
        let cate = effect.heterogeneity.cate.as_ref().expect("pointwise CATE estimates");
        let se = effect.heterogeneity.cate_se.as_ref().expect("linear final-stage CATE inference");
        for profile in [-1.0, 0.0, 1.0] {
            let row = z
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - profile).abs().total_cmp(&(*b - profile).abs()))
                .map(|(row, _)| row)
                .unwrap();
            let truth = 1.0 + z[row];
            assert!(
                (cate[row] - truth).abs() < 0.18,
                "profile {profile}: estimate {} vs truth {truth}",
                cate[row]
            );
            assert!(se[row].is_finite() && se[row] > 0.0, "profile {profile}: {}", se[row]);
            assert!(
                (cate[row] - truth).abs() <= antecedent_stats::NORMAL_Q975 * se[row],
                "pointwise interval at profile {profile} misses known truth: estimate={}, se={}, truth={truth}",
                cate[row],
                se[row]
            );
            assert_ne!(cate[row].to_bits(), se[row].to_bits());
        }
    }

    #[test]
    fn exact_supported_categorical_profile_returns_distinct_point_and_hc0_interval() {
        let (data, estimand) = categorical_interaction_scm(5_000, 88);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let learner = DrLearner::new();
        let prepared = learner.prepare(&data, &estimand, &query).unwrap();
        let (effect, results) = learner
            .fit_pointwise_profiles(
                &prepared,
                &[CateProfile { values: Arc::from([1.0]) }],
                &ExecutionContext::for_tests(9),
                AssumptionSet::new(),
            )
            .unwrap();
        assert!(
            effect.heterogeneity.cate.is_some(),
            "rowwise fitted CATE remains a separate diagnostic"
        );
        let result = &results[0];
        assert_eq!(result.profile.values.as_ref(), &[1.0]);
        assert!(result.control_count > 0 && result.treated_count > 0);
        assert!((result.estimate - 2.0).abs() < 0.12, "estimate {}", result.estimate);
        assert!(result.standard_error.is_finite() && result.standard_error > 0.0);
        assert!(result.lower_95 < result.estimate && result.upper_95 > result.estimate);
        assert!(result.lower_95 <= 2.0 && 2.0 <= result.upper_95);
    }

    #[test]
    fn exact_profile_route_refuses_unobserved_joint_profiles() {
        let (data, estimand) = categorical_interaction_scm(1_000, 91);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let learner = DrLearner::new();
        let prepared = learner.prepare(&data, &estimand, &query).unwrap();
        let error = learner
            .fit_pointwise_profiles(
                &prepared,
                &[CateProfile { values: Arc::from([0.5]) }],
                &ExecutionContext::for_tests(9),
                AssumptionSet::new(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("exact retained empirical support"));
    }

    #[test]
    fn penalized_final_stage_withholds_cate_se() {
        let (data, estimand, _) = interaction_scm(200, 5);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est =
            DrLearner::new().with_final_learner(LearnerSpec::Ridge(RidgeSpec { lambda: 1.0 }));
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let effect = est.fit(&prep, &ExecutionContext::for_tests(1), AssumptionSet::new()).unwrap();
        assert!(effect.heterogeneity.cate.is_some());
        assert!(effect.heterogeneity.cate_se.is_none());
    }

    /// A confounded table with one or two adjustment covariates (variable ids 2 and 3).
    fn replay_scm(n: usize, seed: u64, two: bool) -> (TabularData, IdentifiedEstimand) {
        let mut rng =
            ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0x77u64);
        let (mut z, mut w, mut t, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let zi = standard_normal(&mut rng);
            let wi = standard_normal(&mut rng);
            let second = if two { wi } else { 0.0 };
            let p = antecedent_kernels::sigmoid(-0.3 + 1.2 * zi + 0.4 * second);
            let ti = if rng.next_f64() < p { 1.0 } else { 0.0 };
            z[i] = zi;
            w[i] = wi;
            t[i] = ti;
            y[i] = (1.0 + zi) * ti + 0.4 * zi + 0.3 * second + standard_normal(&mut rng) * 0.4;
        }
        let mut b = CausalSchemaBuilder::new();
        let mut add = |name: &str, hint: RoleHint| {
            b.add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .unwrap();
        };
        add("t", RoleHint::TreatmentCandidate);
        add("y", RoleHint::OutcomeCandidate);
        add("z", RoleHint::Context);
        if two {
            add("w", RoleHint::Context);
        }
        let schema = b.build().unwrap();
        let column = |id: u32, values: Vec<f64>| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(id),
                    Arc::from(values),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        };
        let mut cols = vec![column(0, t), column(1, y), column(2, z)];
        let mut adjustment = vec![VariableId::from_raw(2)];
        if two {
            cols.push(column(3, w));
            adjustment.push(VariableId::from_raw(3));
        }
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        (
            TabularData::new(storage),
            IdentifiedEstimand::backdoor(
                "backdoor.adjustment",
                Arc::from(adjustment),
                ExprId::from_raw(0),
            ),
        )
    }

    struct ReplayCase {
        folds: usize,
        seed: u64,
        two: bool,
        overlap: OverlapPolicy,
        outcome: Option<LearnerSpec>,
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one parity sweep over the declared cases, each compared field by field"
    )]
    fn the_learner_layer_replay_reproduces_the_fit_bit_for_bit() {
        use antecedent_learn::dr_replay::{DrReplayInput, DrReplaySpec, replay_dr_ate};

        let none_none = OverlapPolicy::RequireDiagnostics { clip: None, trim: None };
        let cases = [
            ReplayCase { folds: 2, seed: 1, two: false, overlap: none_none, outcome: None },
            ReplayCase {
                folds: 3,
                seed: 7,
                two: true,
                overlap: OverlapPolicy::RequireDiagnostics { clip: Some(0.05), trim: None },
                outcome: Some(LearnerSpec::Linear(LinearSpec {})),
            },
            ReplayCase {
                folds: 4,
                seed: 1,
                two: false,
                overlap: OverlapPolicy::RequireDiagnostics { clip: Some(0.02), trim: Some(0.3) },
                outcome: None,
            },
            ReplayCase {
                folds: 3,
                seed: 7,
                two: true,
                overlap: OverlapPolicy::RequireDiagnostics { clip: None, trim: Some(0.2) },
                outcome: None,
            },
            ReplayCase {
                folds: 4,
                seed: 7,
                two: false,
                overlap: OverlapPolicy::Default,
                outcome: None,
            },
            ReplayCase {
                folds: 2,
                seed: 7,
                two: true,
                overlap: OverlapPolicy::RequireDiagnostics { clip: Some(0.05), trim: Some(0.2) },
                outcome: None,
            },
        ];
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        for (index, case) in cases.iter().enumerate() {
            let label = format!("case {index}");
            let (data, estimand) = replay_scm(300, 11 + case.seed, case.two);
            let mut learner = DrLearner::new().with_folds(case.folds).with_overlap(case.overlap);
            if let Some(outcome) = case.outcome {
                learner = learner.with_outcome(outcome);
            }
            let problem = learner.prepare(&data, &estimand, &query).unwrap();
            let ctx = ExecutionContext::for_tests(case.seed);
            let effect = learner.fit(&problem, &ctx, AssumptionSet::new()).unwrap();

            let covariates: Vec<&[f64]> = problem.covariates.iter().map(|c| &c[..]).collect();
            let row_ids: Vec<u64> = problem.row_index.iter().map(|id| id.get()).collect();
            let replay = replay_dr_ate(
                DrReplayInput {
                    treatment: &problem.treatment,
                    outcome: &problem.outcome,
                    covariates: &covariates,
                    row_ids: &row_ids,
                    intercept: true,
                },
                DrReplaySpec {
                    folds: learner.folds,
                    seed: ctx.rng.master_seed(),
                    outcome: learner.outcome,
                    treatment: learner.treatment,
                    final_learner: learner.final_learner,
                    overlap: learner.overlap.replay_overlap().unwrap(),
                    active_level_above_control: problem.treatment_levels.active
                        > problem.treatment_levels.control,
                },
                &ExecutionContext::for_tests(case.seed),
            )
            .unwrap();

            assert_eq!(effect.ate.to_bits(), replay.ate.to_bits(), "{label}: ate");
            let cate = effect.heterogeneity.cate.as_ref().expect("cate");
            assert_eq!(bits(cate), bits(&replay.cate), "{label}: cate");

            let nuisance = cached_aipw_nuisances(
                &problem,
                learner.outcome,
                learner.treatment,
                learner.folds,
                &ctx,
            )
            .unwrap();
            assert_eq!(replay.fold_ids, nuisance.3.fold_assignment, "{label}: folds");
            assert_eq!(bits(&replay.raw_propensity), bits(&nuisance.2), "{label}: raw propensity");
            let marginal =
                crate::dml::aipw_marginal_from_nuisance(&problem, &nuisance, AssumptionSet::new())
                    .unwrap();
            assert_eq!(bits(&replay.phi), bits(&marginal.phi), "{label}: scores");
            assert_eq!(bits(&replay.propensity), bits(&marginal.ehat), "{label}: propensity");
            let retained = trim_retained_rows(&nuisance.2, trim_of(problem.overlap)).unwrap();
            assert_eq!(replay.retained, retained, "{label}: retained rows");
            assert_eq!(replay.retained.is_some(), trim_of(problem.overlap).is_some());
            if index == 2 {
                let kept = replay.retained.as_ref().expect("a trim was declared");
                assert!(kept.len() < problem.nrows, "{label}: the trim must drop rows");
            }

            let model = effect.heterogeneity.fitted_effect.as_ref().expect("fitted effect");
            let features: Vec<u32> = problem.adjustment_set.iter().map(|v| v.raw()).collect();
            assert_eq!(model.features, features, "{label}: feature order");
            assert_eq!(model.intercept, replay.intercept, "{label}: intercept");
            assert_eq!(Some(&model.predictor), replay.predictor.as_ref(), "{label}: predictor");
            assert_eq!(model.support, replay.support, "{label}: support box");
            assert!(model.support.is_some(), "{label}: support");
            let rebuilt = replay.fitted_effect(features).unwrap().expect("portable");
            assert_eq!(&rebuilt, model.as_ref(), "{label}: retained model");

            let mut provenance = replay.nuisance_provenance.clone();
            provenance.push(replay.final_provenance.clone());
            assert_eq!(effect.crossfit.learner_provenance, provenance, "{label}: provenance");
        }
    }

    #[test]
    fn linear_cate_se_is_hc0_on_the_retained_rows() {
        // Design [1 | z] on 6 rows; the regression uses rows 1..=4 only. With the hand-coded
        // 2×2 sandwich `(XᵀX)⁻¹ Σ e² x xᵀ (XᵀX)⁻¹` on those rows, SE(x) = √(xᵀ V x).
        let z = [9.0, 0.0, 1.0, 2.0, 3.0, -7.0];
        let mut design = vec![1.0; 6];
        design.extend_from_slice(&z);
        let view = antecedent_learn::DesignView::from_column_major(&design, 6, 2).unwrap();
        let phi = [50.0, 1.0, 2.5, 2.0, 4.5, -40.0];
        // OLS of φ on [1, z] over rows 1..=4: z̄ = 1.5, φ̄ = 2.5, Sxx = 5, Sxy = 5.
        let slope = 5.0 / 5.0;
        let intercept = 2.5 - slope * 1.5;
        let cate: Vec<f64> = z.iter().map(|zi| intercept + slope * zi).collect();
        let rows = [1usize, 2, 3, 4];
        let se = linear_cate_pointwise_se(
            LearnerSpec::Linear(LinearSpec::default()),
            view,
            &phi,
            &cate,
            Some(&rows),
            None,
        )
        .unwrap();
        // XᵀX = [[4, 6], [6, 14]], inverse = 1/20 · [[14, −6], [−6, 4]].
        let inv = [[0.7, -0.3], [-0.3, 0.2]];
        let mut meat = [[0.0; 2]; 2];
        for &r in &rows {
            let e2 = (phi[r] - cate[r]).powi(2);
            let x = [1.0, z[r]];
            for a in 0..2 {
                for b in 0..2 {
                    meat[a][b] += e2 * x[a] * x[b];
                }
            }
        }
        let mut tmp = [[0.0; 2]; 2];
        let mut v = [[0.0; 2]; 2];
        for a in 0..2 {
            for b in 0..2 {
                tmp[a][b] = (0..2).map(|k| inv[a][k] * meat[k][b]).sum();
            }
        }
        for a in 0..2 {
            for b in 0..2 {
                v[a][b] = (0..2).map(|k| tmp[a][k] * inv[k][b]).sum();
            }
        }
        for (i, &zi) in z.iter().enumerate() {
            let x = [1.0, zi];
            let var: f64 = (0..2).map(|a| (0..2).map(|b| x[a] * v[a][b] * x[b]).sum::<f64>()).sum();
            assert!((se[i] - var.sqrt()).abs() < 1e-10, "row {i}: {} vs {}", se[i], var.sqrt());
        }
    }
}

thread_local! { static FINAL_EFFECT_FITS:std::cell::Cell<u64>=const {std::cell::Cell::new(0)}; }
/// Observe successful final-stage DR learner fits on this thread, including nested observers.
pub fn count_dr_final_fits<R>(work: impl FnOnce() -> R) -> (R, u64) {
    let before = FINAL_EFFECT_FITS.with(std::cell::Cell::get);
    let result = work();
    (result, FINAL_EFFECT_FITS.with(std::cell::Cell::get).saturating_sub(before))
}
