//! Propensity stratification estimator.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    AssumptionSet, AverageEffectQuery, ExecutionContext, PopulationRegistry, TargetPopulation,
};
use antecedent_data::{TableView, TabularData};
use antecedent_expr::IdentifiedEstimand;
use antecedent_stats::{FaerBackend, GlmOptions};

use super::levels::OtherLevels;
use super::prepare::{
    PreparedPropensityProblem, PropensityEstimationWorkspace, PropensityModel, clamp_scores,
    clip_of, default_propensity_overlap, gather, gather_optional_row_labels,
    prepare_propensity_problem_with_levels, restrict_to_rows, trim_of, trim_retained_rows,
};
use crate::adjustment::EffectEstimate;
use crate::arm::TreatmentArm;
use crate::error::EstimationError;
use crate::inference::InferenceSpec;
use crate::overlap::{IpwTarget, OverlapPolicy};
use crate::sampling_weights::SamplingWeights;
use crate::se::AnalyticSeKind;
use crate::util::BootstrapOutcome;

/// Propensity stratification estimator: within-stratum difference of means pooled by size.
///
/// Supports [`TargetPopulation::AllObserved`] only (stratified ATE). Positivity is mandatory:
/// [`OverlapPolicy::ExplicitOverride`] is refused.
///
/// **Sampling weights.** The propensity model is the weighted logistic fit; within a stratum
/// each arm's mean is the sampling-weighted mean, and strata are pooled by their weighted
/// population share. Strata are cut at the sample quantiles of the fitted propensity; a
/// stratum holding both arms but a single row of one is joined to its neighbour, so its rows
/// stay in the target population and every pooled stratum carries a variance.
/// Finite bins do not in general remove within-bin confounding: the raw difference of
/// stratum means keeps a bias that does not shrink with the sample, so its interval loses
/// coverage as the sample grows. The default therefore fits arm-specific linear outcome
/// models with stratum intercepts, standardizes the fitted arm outcomes over the target
/// population and includes outcome-model fitting in its analytic sandwich; its consistency
/// requires those outcome models to be correct, rather than balance merely within each bin.
/// [`Self::with_regression_adjustment`]`(false)` selects the raw stratum means.
///
/// **Clusters.** Declared cluster labels make the analytic SE the cluster sandwich of the
/// stratified estimator's influence values *given the strata* (the stratum boundaries and the
/// propensity fit are held fixed), and make the bootstrap resample whole clusters, refitting
/// the propensity and re-cutting the strata on each replicate. The bootstrap is the
/// construction that carries the nuisance fit and the stratification; the analytic SE does
/// not.
#[derive(Clone, Debug)]
pub struct PropensityStratification {
    /// Dense linear-algebra backend used for the logistic IRLS fit.
    pub backend: FaerBackend,
    /// Resampling and dependence declarations: bootstrap size and interval request, cluster
    /// labels (either per complete-case row or per source-table row, exclusive) and the
    /// sampling design of the rows. The analytic standard error is fixed by the estimator, so
    /// `se_kind`, multiway labels and panel times are refused, not ignored.
    pub inference: InferenceSpec,
    /// Overlap policy; must be [`OverlapPolicy::RequireDiagnostics`].
    pub overlap: OverlapPolicy,
    /// GLM fitting options for the propensity model.
    pub glm_options: GlmOptions,
    /// Number of quantile strata (default 5).
    pub n_strata: u32,
    /// Fit arm-specific linear outcome models with stratum intercepts and common covariate
    /// slopes within each arm (the default). This corrects residual confounding within
    /// finite propensity bins when those outcome models are correct; `false` uses raw means.
    pub regression_adjustment: bool,
    /// Optional bindings for named predicates / custom target distributions.
    pub population_registry: Option<PopulationRegistry>,
    /// Policy for treatment rows at neither declared level. The default refuses; the
    /// exclusion that restricts the target population to the rows at the two declared levels
    /// must be declared.
    pub other_levels: OtherLevels,
    /// Sampling weights of every row of the source table (see [`crate::sampling_weights`]).
    pub sampling_weights: Option<SamplingWeights>,
}

impl Default for PropensityStratification {
    fn default() -> Self {
        Self::new()
    }
}

impl PropensityStratification {
    /// Defaults: 5 strata with regression adjustment, 200 bootstrap replicates, clip = 0.01,
    /// no trim.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: FaerBackend,
            inference: InferenceSpec::new(200),
            overlap: default_propensity_overlap(),
            glm_options: GlmOptions::default(),
            n_strata: 5,
            regression_adjustment: true,
            population_registry: None,
            other_levels: OtherLevels::default(),
            sampling_weights: None,
        }
    }

    crate::inference::with_bootstrap_interval!(inference);

    /// Declare sampling weights for every row of the source table.
    #[must_use]
    pub fn with_sampling_weights(mut self, weights: SamplingWeights) -> Self {
        self.sampling_weights = Some(weights);
        self
    }

    crate::inference::with_cluster_ids!(inference);

    crate::inference::with_source_cluster_ids!(inference);

    crate::inference::with_sampling_design!(inference);

    /// Cluster label of each row of `problem`, when clusters are declared.
    fn clusters(
        &self,
        problem: &PreparedPropensityProblem,
    ) -> Result<Option<std::borrow::Cow<'_, [u32]>>, EstimationError> {
        let source_rows = problem.source_rows(self.inference.source_cluster_ids.is_some())?;
        let labels = crate::se::declared_row_labels(
            self.inference.cluster_ids.as_deref(),
            self.inference.source_cluster_ids.as_deref(),
            source_rows,
        )?;
        if let Some(labels) = &labels {
            crate::se::require_clusters(Some(labels.as_ref()), problem.nrows)?;
        }
        Ok(labels)
    }

    crate::inference::with_bootstrap_replicates!(inference);

    /// Set the overlap policy. Positivity is mandatory here:
    /// [`OverlapPolicy::ExplicitOverride`] is refused by `prepare`.
    #[must_use]
    pub const fn with_overlap(mut self, overlap: OverlapPolicy) -> Self {
        self.overlap = overlap;
        self
    }

    /// Set the GLM fitting options for the propensity model.
    #[must_use]
    pub const fn with_glm_options(mut self, glm_options: GlmOptions) -> Self {
        self.glm_options = glm_options;
        self
    }

    /// Declare what to do with rows whose treatment is at neither declared level (see
    /// [`OtherLevels`]). The default refuses.
    #[must_use]
    pub const fn with_other_levels(mut self, other_levels: OtherLevels) -> Self {
        self.other_levels = other_levels;
        self
    }

    /// Set the number of quantile strata (default 5). Execution requires a
    /// positive count no greater than the complete, overlap-retained row count.
    #[must_use]
    pub const fn with_n_strata(mut self, n_strata: u32) -> Self {
        self.n_strata = n_strata;
        self
    }

    /// Standardize arm-specific, stratum-intercept linear outcome regressions over the
    /// weighted target population (the default), or, with `false`, pool raw stratum means.
    /// Analytic uncertainty of the regression construction includes outcome-model fitting
    /// and population composition. The two are distinct constructions.
    #[must_use]
    pub const fn with_regression_adjustment(mut self, enabled: bool) -> Self {
        self.regression_adjustment = enabled;
        self
    }

    /// Prepare the covariate design.
    ///
    /// # Errors
    ///
    /// See [`PropensityWeighting::prepare`](crate::propensity::PropensityWeighting::prepare).
    #[doc(hidden)]
    pub fn prepare(
        &self,
        data: &TabularData,
        estimand: &IdentifiedEstimand,
        query: &AverageEffectQuery,
    ) -> Result<PreparedPropensityProblem, EstimationError> {
        super::require_supported_inference(&self.inference)?;
        self.inference.require_declared_design_read("PropensityStratification")?;
        if let Some(source) = self.inference.source_cluster_ids.as_deref() {
            crate::se::require_source_labels(
                source,
                self.inference.cluster_ids.as_deref(),
                data.row_count(),
            )?;
        }
        let problem = prepare_propensity_problem_with_levels(
            data,
            estimand,
            query,
            self.overlap,
            self.population_registry.as_ref(),
            self.other_levels,
            self.sampling_weights.as_ref(),
        )?;
        self.checked_strata(problem.nrows)?;
        Ok(problem)
    }

    fn checked_strata(&self, rows: usize) -> Result<usize, EstimationError> {
        let count = usize::try_from(self.n_strata).map_err(|_| {
            EstimationError::data_msg("propensity strata exceed the addressable row count")
        })?;
        if count == 0 || count > rows {
            return Err(EstimationError::data_msg(format!(
                "propensity strata must lie in 1..={rows} complete retained rows, got {count}",
            )));
        }
        Ok(count)
    }

    /// Fit the propensity model, assign quantile strata, and compute the pooled stratified ATE.
    ///
    /// # Errors
    ///
    /// Unsupported target population, no strata with both arms represented, or GLM failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn fit(
        &self,
        problem: &PreparedPropensityProblem,
        workspace: &mut PropensityEstimationWorkspace,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        self.fit_kernel(problem, workspace, ctx, assumptions)
    }

    #[doc(hidden)]
    pub fn fit_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        workspace: &mut PropensityEstimationWorkspace,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        super::require_supported_inference(&self.inference)?;
        let point = self.fit_point(problem, workspace, assumptions)?;
        self.attach_bootstrap_kernel(problem, workspace, ctx, point)
    }

    /// Attach the bootstrap SE onto a point estimate from [`Self::fit`] (progressive
    /// uncertainty stage). Equal to what `fit` publishes when `bootstrap_replicates > 0`,
    /// without refitting the point model.
    ///
    /// # Errors
    ///
    /// Bootstrap failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled StaticAteDag route, which runs this kernel function with the same inputs"
    )]
    pub fn attach_bootstrap(
        &self,
        problem: &PreparedPropensityProblem,
        workspace: &mut PropensityEstimationWorkspace,
        ctx: &ExecutionContext,
        point: EffectEstimate,
    ) -> Result<EffectEstimate, EstimationError> {
        self.attach_bootstrap_kernel(problem, workspace, ctx, point)
    }

    #[doc(hidden)]
    pub fn attach_bootstrap_kernel(
        &self,
        problem: &PreparedPropensityProblem,
        workspace: &mut PropensityEstimationWorkspace,
        ctx: &ExecutionContext,
        point: EffectEstimate,
    ) -> Result<EffectEstimate, EstimationError> {
        if self.inference.bootstrap_replicates == 0 || ctx.point_only() {
            return Ok(point);
        }
        let n_strata = self.checked_strata(problem.nrows)?;
        let trim = trim_of(problem.overlap);
        let boot = self.bootstrap_se(problem, n_strata, trim, workspace, ctx)?;
        Ok(point.with_bootstrap_outcome(boot))
    }

    fn fit_point(
        &self,
        problem: &PreparedPropensityProblem,
        workspace: &mut PropensityEstimationWorkspace,
        assumptions: AssumptionSet,
    ) -> Result<EffectEstimate, EstimationError> {
        self.checked_strata(problem.nrows)?;
        if !matches!(
            problem.target_population,
            TargetPopulation::AllObserved
                | TargetPopulation::Treated
                | TargetPopulation::Untreated
                | TargetPopulation::Predicate(_)
        ) {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "propensity stratification supports AllObserved, Treated, Untreated, or Predicate",
            ));
        }
        let trim = trim_of(problem.overlap);
        let model = PropensityModel::fit(
            problem,
            self.backend,
            &mut workspace.propensity,
            &self.glm_options,
        )?;
        // Trim on RAW scores (mirrors PropensityWeighting): stratify only common-support rows.
        let retained = trim_retained_rows(&model.fit.scores, trim)?;
        let (t_used, y_used, s_used) = restrict_to_rows(
            &problem.treatment,
            &problem.outcome,
            &model.clipped_scores,
            1,
            retained.as_deref(),
        );
        let n_strata = self.checked_strata(t_used.len())?;
        let sampling_used: Option<Vec<f64>> = problem.sampling_weights.as_ref().map(|s| {
            retained.as_deref().map_or_else(|| s.weights.to_vec(), |idx| gather(&s.weights, idx))
        });
        let stratum = merge_sparse_strata(assign_strata(&s_used, n_strata), &t_used, n_strata);
        let raw = stratified_ate(
            &t_used,
            &y_used,
            sampling_used.as_deref(),
            &stratum,
            n_strata,
            &problem.target_population,
        )?;
        let result = if self.regression_adjustment {
            let design = retained.as_deref().map_or_else(
                || problem.design_matrix.to_vec(),
                |rows| {
                    problem
                        .design_matrix
                        .chunks(problem.nrows)
                        .flat_map(|column| rows.iter().map(|&row| column[row]))
                        .collect()
                },
            );
            regression_stratified_ate(
                &t_used,
                &y_used,
                sampling_used.as_deref(),
                &stratum,
                n_strata,
                &problem.target_population,
                &design,
                problem.design_ncols,
                &raw,
            )?
        } else {
            raw
        };
        let clusters = self.clusters(problem)?;
        let clusters_used = gather_optional_row_labels(
            clusters.as_deref(),
            problem.nrows,
            retained.as_deref(),
            "cluster_ids",
        )?;
        let se_analytic = match clusters_used.as_deref() {
            Some(groups) => crate::se::cluster_influence_se(&result.influence, groups)?,
            None => result.se_analytic,
        };

        let ipw_target = IpwTarget::from_population(&problem.target_population).ok();
        let mut report = crate::propensity::propensity_overlap_report(
            problem,
            &model.fit.scores,
            None,
            ipw_target,
        );
        // Strata missing a treatment arm are dropped from the pooled contrast; fold the
        // retained fraction into the support figure so the artifact reflects the population
        // the estimate actually targets.
        report.target_population_support *= result.retained_fraction;
        report.retained_fraction *= result.retained_fraction;
        let overlap_report = Some(report);

        let mut estimate =
            EffectEstimate::new(result.ate, se_analytic, assumptions, problem.overlap)
                .with_preparation(Some(problem.preparation_summary()))
                .with_n_obs(u64::try_from(result.n_obs).unwrap_or(u64::MAX))
                .with_overlap_report(overlap_report)
                .with_treatment_levels(problem.treatment_levels)
                .with_sampling_weights(problem.sampling_weights.as_ref().map(|s| s.record))
                .with_retained_memory_bytes(Some(workspace.retained_memory_bytes()));
        if clusters_used.is_some() {
            estimate = estimate.with_se_kind(AnalyticSeKind::Cluster);
        }
        Ok(estimate)
    }

    fn bootstrap_se(
        &self,
        problem: &PreparedPropensityProblem,
        n_strata: usize,
        trim: Option<f64>,
        _workspace: &mut PropensityEstimationWorkspace,
        ctx: &ExecutionContext,
    ) -> Result<BootstrapOutcome, EstimationError> {
        // Replicates own a cold workspace. A warm logistic start would change the replicate fit.
        let replicate = |scratch: &mut StratificationReplicate, idx: &[usize]| {
            Ok(self.replicate_ate(problem, n_strata, trim, scratch, idx))
        };
        let labels = self.clusters(problem)?;
        // Each worker gathers the design and four row vectors.
        let _gather = crate::util::admit_gather_scratch(
            ctx,
            problem.nrows,
            problem.design_ncols + 4,
            self.inference.bootstrap_replicates,
        )?;
        crate::util::bootstrap_outcome_by_design(
            self.inference.bootstrap_interval.as_ref(),
            crate::util::BootstrapDesign {
                clusters: labels.as_deref(),
                series_block: None,
                declared: self.inference.sampling_design,
            },
            self.inference.bootstrap_replicates,
            ctx,
            0x3D2F_u64,
            problem.nrows,
            StratificationReplicate::default,
            replicate,
        )
    }

    /// The stratified effect of one resample of the prepared rows, refitting the propensity and
    /// re-cutting the strata on it; `None` when the replicate cannot be fit. `idx` selects the
    /// rows, whatever their number.
    fn replicate_ate(
        &self,
        problem: &PreparedPropensityProblem,
        n_strata: usize,
        trim: Option<f64>,
        scratch: &mut StratificationReplicate,
        idx: &[usize],
    ) -> Option<f64> {
        let clip = clip_of(problem.overlap);
        let ncols = problem.design_ncols;
        let m = idx.len();
        let sampling = problem.sampling_weights.as_ref().map(|s| &*s.weights);
        let StratificationReplicate { workspace, x, t, y, s } = scratch;
        x.resize(m * ncols, 0.0);
        for buffer in [&mut *t, &mut *y, &mut *s] {
            buffer.resize(m, 0.0);
        }
        crate::util::gather_bootstrap_vector(t, &problem.treatment, idx);
        crate::util::gather_bootstrap_vector(y, &problem.outcome, idx);
        crate::util::gather_cols(x, &problem.design_matrix, problem.nrows, ncols, idx);
        let fit = match sampling {
            Some(full) => {
                crate::util::gather_bootstrap_vector(s, full, idx);
                antecedent_stats::fit_propensity_weighted(
                    x,
                    m,
                    ncols,
                    t,
                    s,
                    &self.backend,
                    &mut workspace.propensity,
                    &crate::propensity::propensity_glm_options(&self.glm_options, problem.overlap),
                )
            }
            None => antecedent_stats::fit_propensity(
                x,
                m,
                ncols,
                t,
                &self.backend,
                &mut workspace.propensity,
                &crate::propensity::propensity_glm_options(&self.glm_options, problem.overlap),
            ),
        };
        let Ok(fit) = fit else {
            return None;
        };
        let raw = fit.scores;
        let mut scores = raw.clone();
        if let Some(c) = clip {
            clamp_scores(&mut scores, c);
        }
        let Ok(retained) = trim_retained_rows(&raw, trim) else {
            return None;
        };
        let (t_used, y_used, s_used) = restrict_to_rows(t, y, &scores, 1, retained.as_deref());
        let weights_used: Option<Vec<f64>> =
            sampling.map(|_| retained.as_deref().map_or_else(|| s.clone(), |kept| gather(s, kept)));
        let stratum = merge_sparse_strata(assign_strata(&s_used, n_strata), &t_used, n_strata);
        let raw = stratified_ate(
            &t_used,
            &y_used,
            weights_used.as_deref(),
            &stratum,
            n_strata,
            &problem.target_population,
        )
        .ok()?;
        if self.regression_adjustment {
            let design = retained.as_deref().map_or_else(
                || x.clone(),
                |rows| x.chunks(m).flat_map(|column| rows.iter().map(|&row| column[row])).collect(),
            );
            regression_stratified_ate(
                &t_used,
                &y_used,
                weights_used.as_deref(),
                &stratum,
                n_strata,
                &problem.target_population,
                &design,
                ncols,
                &raw,
            )
            .ok()
            .map(|result| result.ate)
        } else {
            Some(raw.ate)
        }
    }
}

/// Per-worker buffers of one stratification bootstrap replicate; resized to each resample.
#[derive(Default)]
struct StratificationReplicate {
    workspace: PropensityEstimationWorkspace,
    x: Vec<f64>,
    t: Vec<f64>,
    y: Vec<f64>,
    s: Vec<f64>,
}

// ---------------------------------------------------------------------------------------------
// Matching (shared by PropensityMatching and DistanceMatching)
// ---------------------------------------------------------------------------------------------

pub(crate) fn assign_strata(scores: &[f64], n_strata: usize) -> Vec<usize> {
    let n = scores.len();
    let k = n_strata.max(1);
    if n == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
    // Cut at the empirical quantiles (type 1) and assign by `score <= cut`, so identical scores
    // stay in one stratum. The cut at level `s/k` is the order statistic `x_(ceil(s n / k))`: with
    // `n` divisible by `k` every class holds exactly `n/k` rows, where the next order statistic
    // would give the first class one row too many and the last one too few.
    let mut cuts = Vec::with_capacity(k.saturating_sub(1));
    for s in 1..k {
        let idx = (s * n).div_ceil(k).max(1) - 1;
        cuts.push(scores[order[idx.min(n - 1)]]);
    }
    scores
        .iter()
        .map(|score| {
            cuts.iter()
                .position(|cut| score.total_cmp(cut).is_le())
                .unwrap_or(cuts.len())
                .min(k - 1)
        })
        .collect()
}

/// Join every stratum that holds both arms but a single row of one to its neighbour: upward
/// through the strata, and the last one downward. The coarsened strata keep those rows in
/// the pooled contrast and give each stratum a within-arm variance; a stratum missing an
/// arm altogether has no overlap to pool and is left to be dropped and reported, and
/// strata holding two rows of each arm are returned unchanged. Only a sample whose strata
/// all join into one that still has a single row of an arm is left sparse, which the
/// estimator refuses.
pub(crate) fn merge_sparse_strata(
    mut stratum: Vec<usize>,
    treatment: &[f64],
    n_strata: usize,
) -> Vec<usize> {
    let k = n_strata.max(1);
    let mut counts = vec![[0_usize; 2]; k];
    for (&s, &t) in stratum.iter().zip(treatment) {
        counts[s][usize::from(TreatmentArm::is_treated_indicator(t))] += 1;
    }
    let occupied = |count: &[usize; 2]| count[0] + count[1] > 0;
    let sparse = |count: &[usize; 2]| count[0] > 0 && count[1] > 0 && count[0].min(count[1]) < 2;
    let mut joined: Vec<usize> = (0..k).collect();
    for s in 0..k - 1 {
        if sparse(&counts[s]) {
            let moved = std::mem::take(&mut counts[s]);
            counts[s + 1][0] += moved[0];
            counts[s + 1][1] += moved[1];
            joined[s] = s + 1;
        }
    }
    while sparse(&counts[k - 1]) {
        let Some(below) = (0..k - 1).rev().find(|&s| occupied(&counts[s])) else {
            break;
        };
        let moved = std::mem::take(&mut counts[below]);
        counts[k - 1][0] += moved[0];
        counts[k - 1][1] += moved[1];
        joined[below] = k - 1;
    }
    if joined.iter().enumerate().all(|(s, &to)| s == to) {
        return stratum;
    }
    for s in &mut stratum {
        while joined[*s] != *s {
            *s = joined[*s];
        }
    }
    stratum
}

pub(crate) struct StratifiedResult {
    ate: f64,
    /// Independent-rows SE of the pooled contrast given the strata.
    se_analytic: f64,
    /// Influence value of every input row (zero outside a retained stratum), the values whose
    /// sums within clusters give the cluster SE of the same contrast.
    influence: Vec<f64>,
    /// Fraction of input rows that landed in a stratum with both arms represented. Strata
    /// missing an arm are dropped from the pooled contrast, which redefines the target
    /// population; callers surface this via the overlap report's support figure.
    retained_fraction: f64,
    n_obs: usize,
}

/// One arm of one stratum: its (weighted) mean, the sum of its weights and the sum of its
/// squared weighted deviations.
#[derive(Clone, Copy, Default)]
struct ArmCell {
    count: usize,
    mass: f64,
    sum: f64,
    mean: f64,
    squared_deviations: f64,
}

impl ArmCell {
    /// Sample variance of the arm mean: `Σ w²(y − m)² · n/(n−1) / (Σ w)²`. With equal weights
    /// this is the usual `s²/n`.
    fn variance_of_mean(&self, weighted: bool) -> f64 {
        let n = self.count as f64;
        if weighted {
            self.squared_deviations * n / (n - 1.0) / (self.mass * self.mass)
        } else {
            self.squared_deviations / (n - 1.0) / n
        }
    }
}

/// Propensity-stratified contrast: within-stratum differences of arm means, pooled by stratum
/// population (observation counts, or sampling-weight mass when `weights` are given; the
/// treated mass for ATT and the control mass for ATC).
///
/// Weighted arm means are `Σ w y / Σ w`, and their variance is the linearization
/// `Σ w²(y − m)² · n/(n−1) / (Σ w)²`, which is the unweighted `s²/n` for equal weights.
#[allow(
    clippy::too_many_lines,
    reason = "the bounded estimation procedure keeps its related calculations together"
)]
pub(crate) fn stratified_ate(
    treatment: &[f64],
    outcome: &[f64],
    weights: Option<&[f64]>,
    stratum: &[usize],
    n_strata: usize,
    target: &TargetPopulation,
) -> Result<StratifiedResult, EstimationError> {
    let weight_of = |i: usize| weights.map_or(1.0, |w| w[i]);
    let mut cells = vec![[ArmCell::default(); 2]; n_strata];
    for i in 0..treatment.len() {
        let cell =
            &mut cells[stratum[i]][usize::from(TreatmentArm::is_treated_indicator(treatment[i]))];
        cell.count += 1;
        cell.mass += weight_of(i);
        cell.sum += weight_of(i) * outcome[i];
    }
    for cell in cells.iter_mut().flatten() {
        if cell.count > 0 {
            cell.mean = cell.sum / cell.mass;
        }
    }
    // Second pass: centred sums of squares. `Σy² − n·ȳ²` cancels catastrophically when the
    // outcome's mean dwarfs its spread (relative error ≈ ε·(ȳ/s)²), then the `max(0)` would
    // hide the negative result as a zero variance.
    for i in 0..treatment.len() {
        let cell =
            &mut cells[stratum[i]][usize::from(TreatmentArm::is_treated_indicator(treatment[i]))];
        let deviation = weight_of(i) * (outcome[i] - cell.mean);
        cell.squared_deviations += if weights.is_some() {
            deviation * deviation
        } else {
            (outcome[i] - cell.mean).powi(2)
        };
    }
    let mut pooled = Vec::new();
    for (s, [control, treated]) in cells.iter().enumerate() {
        if treated.count == 0 || control.count == 0 {
            continue;
        }
        if treated.count < 2 || control.count < 2 {
            return Err(EstimationError::refused_detail(
                antecedent_core::reason_code!("stratum_too_sparse"),
                "stratification.stratum_too_sparse",
                format!(
                    "analytic stratification uncertainty requires at least two treated and two \
                     control observations per retained stratum; stratum {s} has {} treated and \
                     {} control. Use fewer strata, declare an overlap trim, or request a \
                     bootstrap interval",
                    treated.count, control.count
                ),
            ));
        }
        let (n1, n0) = (treated.count as f64, control.count as f64);
        let share = match (target, weights.is_some()) {
            (TargetPopulation::Treated, false) => n1,
            (TargetPopulation::Untreated, false) => n0,
            (_, false) => n1 + n0,
            (TargetPopulation::Treated, true) => treated.mass,
            (TargetPopulation::Untreated, true) => control.mass,
            (_, true) => treated.mass + control.mass,
        };
        let variance = treated.variance_of_mean(weights.is_some())
            + control.variance_of_mean(weights.is_some());
        pooled.push((s, treated.mean - control.mean, share, variance));
    }
    let total_w: f64 = pooled.iter().map(|&(_, _, share, _)| share).sum();
    if total_w <= 0.0 {
        return Err(EstimationError::data_msg("no strata contain both treated and control units"));
    }
    let ate = pooled.iter().map(|&(_, d, share, _)| d * share).sum::<f64>() / total_w;
    let se_var = pooled
        .iter()
        .map(|&(_, _, share, variance)| variance * (share / total_w).powi(2))
        .sum::<f64>();
    let retained_n: usize =
        pooled.iter().map(|&(s, ..)| cells[s][0].count + cells[s][1].count).sum();
    let retained_fraction = retained_n as f64 / (treatment.len().max(1) as f64);
    // Stratum membership is held fixed, but its population share is estimated. The IF has
    // both the arm-mean residual and the change in the pooled contrast when this row changes
    // its stratum's target mass. Omitting the latter conditions on random stratum shares and
    // loses the population variation of heterogeneous effects.
    let n = treatment.len() as f64;
    let mut influence = vec![0.0; treatment.len()];
    let mut in_pool = vec![false; n_strata];
    for &(s, ..) in &pooled {
        in_pool[s] = true;
    }
    let share_of: std::collections::HashMap<usize, f64> =
        pooled.iter().map(|&(s, _, share, _)| (s, share)).collect();
    let difference_of: std::collections::HashMap<usize, f64> =
        pooled.iter().map(|&(s, difference, ..)| (s, difference)).collect();
    let mut share_variance = 0.0;
    for i in 0..treatment.len() {
        let s = stratum[i];
        if !in_pool[s] {
            continue;
        }
        let arm = usize::from(TreatmentArm::is_treated_indicator(treatment[i]));
        let cell = &cells[s][arm];
        let sign = if arm == 1 { 1.0 } else { -1.0 };
        let residual = sign
            * n
            * (share_of[&s] / total_w)
            * (weight_of(i) / cell.mass)
            * (outcome[i] - cell.mean);
        let in_target = match target {
            TargetPopulation::Treated => arm == 1,
            TargetPopulation::Untreated => arm == 0,
            _ => true,
        };
        let share =
            if in_target { n * weight_of(i) / total_w * (difference_of[&s] - ate) } else { 0.0 };
        influence[i] = residual + share;
        share_variance += share * share + 2.0 * residual * share;
    }
    Ok(StratifiedResult {
        ate,
        // Retain the within-arm finite-sample correction; add the missing share variance
        // and its covariance with the residual part under the same iid sandwich convention.
        se_analytic: (se_var + share_variance / (n * (n - 1.0))).max(0.0).sqrt(),
        influence,
        retained_fraction,
        n_obs: retained_n,
    })
}

/// The design columns whose coefficient both arm regressions identify beside the stratum
/// indicators: a covariate with no variation within the strata of an arm (a discrete
/// covariate the strata already separate), or none beyond the covariates before it, is
/// adjusted for exactly by the strata and takes no coefficient.
fn identified_covariates(
    treatment: &[f64],
    weights: Option<&[f64]>,
    stratum: &[usize],
    stratum_column: &[Option<usize>],
    kept_strata: usize,
    design: &[f64],
    design_ncols: usize,
) -> Vec<usize> {
    const RELATIVE_TOLERANCE: f64 = 1e-10;
    let n = treatment.len();
    let weight = |i: usize| weights.map_or(1.0, |mass| mass[i]);
    let cell = |i: usize| {
        stratum_column[stratum[i]].map(|column| {
            column * 2 + usize::from(TreatmentArm::is_treated_indicator(treatment[i]))
        })
    };
    let mut mass = vec![0.0; kept_strata * 2];
    for i in 0..n {
        if let Some(cell) = cell(i) {
            mass[cell] += weight(i);
        }
    }
    let arm_dot = |left: &[f64], right: &[f64]| {
        let mut total = [0.0; 2];
        for i in 0..n {
            if let Some(cell) = cell(i) {
                total[cell % 2] += weight(i) * left[i] * right[i];
            }
        }
        total
    };
    let mut kept = Vec::new();
    let mut residuals: Vec<Vec<f64>> = Vec::new();
    for c in 1..design_ncols {
        let column = &design[c * n..(c + 1) * n];
        // Centre within each arm of each stratum, then against the covariates kept so far.
        let mut centre = vec![0.0; kept_strata * 2];
        for i in 0..n {
            if let Some(cell) = cell(i) {
                centre[cell] += weight(i) * column[i];
            }
        }
        let mut residual: Vec<f64> = (0..n)
            .map(|i| cell(i).map_or(0.0, |cell| column[i] - centre[cell] / mass[cell]))
            .collect();
        let scale = arm_dot(column, column);
        for earlier in &residuals {
            let projection = arm_dot(&residual, earlier);
            let norm = arm_dot(earlier, earlier);
            for i in 0..n {
                if let Some(cell) = cell(i) {
                    residual[i] -= projection[cell % 2] / norm[cell % 2] * earlier[i];
                }
            }
        }
        let remaining = arm_dot(&residual, &residual);
        if (0..2).all(|arm| remaining[arm] > RELATIVE_TOLERANCE * scale[arm].max(f64::MIN_POSITIVE))
        {
            kept.push(c);
            residuals.push(residual);
        }
    }
    kept
}

/// Regression-standardized stratification, with the sandwich of its weighted normal
/// equations and target-population mean. Stratum membership is locally fixed, as in the
/// raw construction; bootstrap replicates refit the propensity and recut its strata.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "aligned prepared rows, arm regression solves and their full joint target/HC3 sandwich"
)]
fn regression_stratified_ate(
    treatment: &[f64],
    outcome: &[f64],
    weights: Option<&[f64]>,
    stratum: &[usize],
    n_strata: usize,
    target: &TargetPopulation,
    design: &[f64],
    design_ncols: usize,
    raw: &StratifiedResult,
) -> Result<StratifiedResult, EstimationError> {
    let n = treatment.len();
    let weight = |i: usize| weights.map_or(1.0, |mass| mass[i]);
    let mut counts = vec![[0_usize; 2]; n_strata];
    for i in 0..n {
        counts[stratum[i]][usize::from(TreatmentArm::is_treated_indicator(treatment[i]))] += 1;
    }
    let mut stratum_column = vec![None; n_strata];
    let mut kept_strata = 0;
    for (s, count) in counts.iter().enumerate() {
        if count.iter().all(|&count| count >= 2) {
            stratum_column[s] = Some(kept_strata);
            kept_strata += 1;
        }
    }
    let covariates = identified_covariates(
        treatment,
        weights,
        stratum,
        &stratum_column,
        kept_strata,
        design,
        design_ncols,
    );
    let p = kept_strata + covariates.len();
    let mut x = vec![0.0; n * p];
    for i in 0..n {
        if let Some(column) = stratum_column[stratum[i]] {
            x[i * p + column] = 1.0;
            for (k, &c) in covariates.iter().enumerate() {
                x[i * p + kept_strata + k] = design[c * n + i];
            }
        }
    }
    let in_target = |i: usize| match target {
        TargetPopulation::Treated => TreatmentArm::is_treated_indicator(treatment[i]),
        TargetPopulation::Untreated => !TreatmentArm::is_treated_indicator(treatment[i]),
        _ => true,
    };
    let mut target_mass = 0.0;
    let mut target_design = vec![0.0; p];
    for i in 0..n {
        if stratum_column[stratum[i]].is_some() && in_target(i) {
            target_mass += weight(i);
            for c in 0..p {
                target_design[c] += weight(i) * x[i * p + c];
            }
        }
    }
    for value in &mut target_design {
        *value /= target_mass;
    }
    let mut coefficients = Vec::new();
    let mut mean_derivatives = Vec::new();
    let mut inverse_information = Vec::new();
    for active in [false, true] {
        let mut information = vec![0.0; p * p];
        let mut rhs = vec![0.0; p];
        let mut arm_count = 0;
        for i in 0..n {
            if (TreatmentArm::is_treated_indicator(treatment[i])) != active
                || stratum_column[stratum[i]].is_none()
            {
                continue;
            }
            arm_count += 1;
            for c in 0..p {
                rhs[c] += weight(i) * x[i * p + c] * outcome[i];
                for d in 0..p {
                    information[c * p + d] += weight(i) * x[i * p + c] * x[i * p + d];
                }
            }
        }
        if arm_count <= p {
            return Err(EstimationError::data_msg(
                "regression stratification requires residual degrees of freedom in each arm",
            ));
        }
        let solve = |rhs: &[f64]| {
            crate::util::solve_spd(&information, rhs, p).ok_or_else(|| {
                EstimationError::stats_msg("singular outcome model in regression stratification")
            })
        };
        coefficients.push(solve(&rhs)?);
        mean_derivatives.push(solve(&target_design)?);
        let mut inverse = vec![0.0; p * p];
        for c in 0..p {
            let mut unit = vec![0.0; p];
            unit[c] = 1.0;
            let column = solve(&unit)?;
            for d in 0..p {
                inverse[d * p + c] = column[d];
            }
        }
        inverse_information.push(inverse);
    }
    let dot = |left: &[f64], right: &[f64]| {
        left.iter().zip(right).map(|(left, right)| left * right).sum::<f64>()
    };
    let ate = dot(&target_design, &coefficients[1]) - dot(&target_design, &coefficients[0]);
    let mut influence = vec![0.0; n];
    for i in 0..n {
        if stratum_column[stratum[i]].is_none() {
            continue;
        }
        let row = &x[i * p..(i + 1) * p];
        let arm = usize::from(TreatmentArm::is_treated_indicator(treatment[i]));
        let sign = if arm == 1 { 1.0 } else { -1.0 };
        let residual = outcome[i] - dot(row, &coefficients[arm]);
        let leverage = weight(i)
            * (0..p)
                .map(|c| {
                    (0..p)
                        .map(|d| row[c] * inverse_information[arm][c * p + d] * row[d])
                        .sum::<f64>()
                })
                .sum::<f64>();
        if leverage >= 1.0 - 1e-10 {
            return Err(EstimationError::data_msg(
                "unit-leverage outcome model in regression stratification",
            ));
        }
        // HC3 is the exact case-deletion correction of a weighted least-squares residual:
        // e_i/(1-h_ii). Unequal survey weights can give individual rows substantial leverage,
        // for which a scalar residual-degrees-of-freedom correction is insufficient.
        influence[i] = sign * n as f64 * weight(i) * residual * dot(row, &mean_derivatives[arm])
            / (1.0 - leverage);
        if in_target(i) {
            let contrast = dot(row, &coefficients[1]) - dot(row, &coefficients[0]);
            influence[i] += n as f64 * weight(i) / target_mass * (contrast - ate);
        }
    }
    Ok(StratifiedResult {
        ate,
        se_analytic: crate::se::hetero_influence_se(&influence),
        influence,
        retained_fraction: raw.retained_fraction,
        n_obs: raw.n_obs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strata_count_is_bounded_by_complete_rows_and_one_is_valid() {
        let treatment: Vec<f64> = (0..32).map(|i| f64::from(i % 2)).collect();
        let covariate: Vec<f64> = (0..32).map(|i| f64::from((i / 2) % 4)).collect();
        let outcome: Vec<f64> =
            treatment.iter().enumerate().map(|(i, t)| t + (i % 5) as f64 * 0.03).collect();
        let data = TabularData::from_f64_columns([
            ("t", treatment.as_slice()),
            ("y", outcome.as_slice()),
            ("z", covariate.as_slice()),
        ])
        .unwrap();
        let query = AverageEffectQuery::binary_ate(
            data.schema().id_of("t").unwrap(),
            data.schema().id_of("y").unwrap(),
        );
        let estimand = IdentifiedEstimand::backdoor(
            "backdoor.adjustment",
            std::sync::Arc::from([data.schema().id_of("z").unwrap()]),
            antecedent_expr::ExprId::from_raw(0),
        );
        for count in [0, 33, u32::MAX] {
            let estimator = PropensityStratification::new().with_n_strata(count);
            assert!(estimator.prepare(&data, &estimand, &query).is_err(), "count={count}");
        }
        let estimator =
            PropensityStratification::new().with_n_strata(1).with_bootstrap_replicates(0);
        let problem = estimator.prepare(&data, &estimand, &query).unwrap();
        let effect = estimator
            .fit_kernel(
                &problem,
                &mut PropensityEstimationWorkspace::default(),
                &ExecutionContext::for_tests(1),
                AssumptionSet::new(),
            )
            .unwrap();
        assert!(effect.ate.is_finite() && effect.se_analytic().is_finite());
        // A count valid before overlap filtering must still fit the retained
        // analysis population; this guard runs before any stratum allocation.
        assert!(PropensityStratification::new().with_n_strata(8).checked_strata(7).is_err());
    }

    #[test]
    fn tied_propensity_scores_share_a_stratum() {
        let scores = [0.1, 0.9, 0.1, 0.1];
        let stratum = assign_strata(&scores, 2);
        assert_eq!(stratum[0], stratum[2]);
        assert_eq!(stratum[0], stratum[3]);
        assert_ne!(stratum[0], stratum[1]);
    }

    #[test]
    fn sparse_strata_join_their_neighbour() {
        // Stratum 0 holds one treated row and stratum 2 one control row: 0 joins 1 upward
        // and the last stratum takes the joined one below it.
        let treatment = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let stratum = vec![0, 0, 0, 1, 1, 1, 1, 2, 2, 2];
        assert_eq!(merge_sparse_strata(stratum, &treatment, 3), vec![2; 10]);
        // Strata with two rows of each arm are left as they are.
        let treatment = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let stratum = vec![0, 0, 0, 0, 1, 1, 1, 1];
        assert_eq!(merge_sparse_strata(stratum.clone(), &treatment, 2), stratum);
        // An empty stratum between occupied ones is passed through.
        let treatment = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let stratum = vec![0, 0, 0, 2, 2, 2, 2];
        assert_eq!(merge_sparse_strata(stratum, &treatment, 3), vec![2; 7]);
    }

    #[test]
    fn stratification_rejects_singleton_arm_uncertainty() {
        let Err(err) = stratified_ate(
            &[0.0, 1.0],
            &[0.0, 1.0],
            None,
            &[0, 0],
            1,
            &TargetPopulation::AllObserved,
        ) else {
            panic!("singleton arms must be rejected")
        };
        assert_eq!(err.reason_code(), Some("stratum_too_sparse"), "{err}");
        assert!(err.to_string().contains("stratum 0 has 1 treated and 1 control"), "{err}");
    }

    #[test]
    fn stratification_variance_survives_a_large_outcome_offset() {
        // Each arm's outcomes are 1e8 ± 0.1: sample variance 0.02, so
        // SE² = 0.02/2 + 0.02/2. Raw second moments (Σy² ≈ 2e16, ulp 4) cannot resolve it.
        let result = stratified_ate(
            &[1.0, 1.0, 0.0, 0.0],
            &[1e8 + 0.1, 1e8 - 0.1, 1e8 + 0.1, 1e8 - 0.1],
            None,
            &[0, 0, 0, 0],
            1,
            &TargetPopulation::AllObserved,
        )
        .unwrap();
        assert!(result.ate.abs() < 1e-7);
        assert!((result.se_analytic - 0.02_f64.sqrt()).abs() < 1e-6, "se {}", result.se_analytic);
    }

    #[test]
    fn stratification_two_per_arm_matches_closed_form_se() {
        let result = stratified_ate(
            &[1.0, 1.0, 0.0, 0.0],
            &[1.0, 3.0, 0.0, 2.0],
            None,
            &[0, 0, 0, 0],
            1,
            &TargetPopulation::AllObserved,
        )
        .unwrap();
        assert!((result.ate - 1.0).abs() <= 1e-12);
        assert!((result.se_analytic - 2.0_f64.sqrt()).abs() <= 1e-12);
        assert!(result.se_analytic.is_finite());
    }

    #[test]
    fn heterogeneous_stratum_shares_match_case_weight_perturbations() {
        let treatment = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        let outcome = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 3.0];
        let stratum = [0, 0, 0, 0, 1, 1, 1, 1];
        let weights = [1.0, 2.0, 3.0, 2.0, 2.0, 1.0, 2.0, 4.0];
        let target = TargetPopulation::AllObserved;
        let result =
            stratified_ate(&treatment, &outcome, Some(&weights), &stratum, 2, &target).unwrap();
        // An independent closed form: both arm means are constant in each stratum, so the
        // contrast is (mass_0 + 3 mass_1)/(mass_0 + mass_1). Perturb one row's case mass.
        let point = |mass: &[f64]| {
            let first = mass[..4].iter().sum::<f64>();
            let second = mass[4..].iter().sum::<f64>();
            (first + 3.0 * second) / (first + second)
        };
        let epsilon = 1e-5;
        let mut variance = 0.0;
        for i in 0..weights.len() {
            let (mut plus, mut minus) = (weights, weights);
            plus[i] *= 1.0 + epsilon;
            minus[i] *= 1.0 - epsilon;
            let derivative = (point(&plus) - point(&minus)) / (2.0 * epsilon);
            assert!((result.influence[i] - 8.0 * derivative).abs() < 1e-8);
            variance += derivative * derivative;
        }
        variance *= 8.0 / 7.0;
        assert!((result.se_analytic.powi(2) - variance).abs() < 1e-10);
        assert!(result.se_analytic > 0.0, "random population shares carry uncertainty");
    }

    #[test]
    fn regression_adjustment_removes_within_stratum_confounding() {
        let treatment = [0., 0., 0., 0., 1., 1., 1., 1., 0., 0., 0., 0., 1., 1., 1., 1.];
        let z =
            [-2., -1.8, -1.6, -1.4, -1.6, -1.4, -1.2, -1., 0., 0.2, 0.4, 0.6, 0.4, 0.6, 0.8, 1.];
        let stratum: Vec<usize> = (0..16).map(|row| usize::from(row >= 8)).collect();
        let weights: Vec<f64> = (0..16).map(|row| 1.0 + f64::from(row % 3)).collect();
        let outcome: Vec<f64> = (0..16)
            .map(|i| z[i] + 0.4 * stratum[i] as f64 + treatment[i] * (1.0 + 0.5 * z[i]))
            .collect();
        let design: Vec<f64> = [vec![1.0; 16], z.to_vec()].concat();
        let target = TargetPopulation::AllObserved;
        let raw =
            stratified_ate(&treatment, &outcome, Some(&weights), &stratum, 2, &target).unwrap();
        let mass = weights.iter().sum::<f64>();
        let truth = (0..16).map(|i| weights[i] * (1.0 + 0.5 * z[i])).sum::<f64>() / mass;
        assert!((raw.ate - truth).abs() > 0.3, "raw bins retain confounding");
        let corrected = regression_stratified_ate(
            &treatment,
            &outcome,
            Some(&weights),
            &stratum,
            2,
            &target,
            &design,
            2,
            &raw,
        )
        .unwrap();
        assert!((corrected.ate - truth).abs() < 1e-10);
        // With exact linear outcomes there is no outcome-model residual uncertainty. The
        // remaining IF is precisely the independent weighted mean of unit treatment effects.
        for i in 0..16 {
            let expected = 16.0 * weights[i] / mass * (1.0 + 0.5 * z[i] - truth);
            assert!((corrected.influence[i] - expected).abs() < 1e-9);
        }
    }
}
