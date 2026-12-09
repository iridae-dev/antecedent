//! Covariate-distance matching estimator.
//!
//! Analytic standard errors follow Abadie–Imbens (2006) via
//! [`super::matching::matching_contrast`]. The nonparametric bootstrap is invalid for
//! nearest-neighbor matching with a fixed number of matches (Abadie–Imbens 2008); the
//! supported uncertainty product is [`EffectEstimate::se_analytic`]. Setting
//! `DistanceMatching`'s declared bootstrap replicates do **not** populate
//! [`EffectEstimate::se_bootstrap`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{AssumptionSet, AverageEffectQuery, ExecutionContext, PopulationRegistry};
use antecedent_data::TabularData;
use antecedent_expr::IdentifiedEstimand;
use antecedent_stats::{FaerBackend, GlmOptions, MatchingDistance};

use super::matching::{MatchingSample, matching_contrast};
use super::prepare::{
    PreparedPropensityProblem, PropensityEstimationWorkspace, PropensityModel,
    default_propensity_overlap, gather_optional_multiway, gather_optional_row_labels,
    prepare_propensity_problem_with_levels, restrict_to_rows, to_row_major, trim_of,
    trim_retained_rows,
};
use crate::adjustment::EffectEstimate;
use crate::error::EstimationError;
use crate::inference::InferenceSpec;
use crate::overlap::{IpwTarget, OverlapPolicy};
use crate::sampling_weights::SamplingWeights;
use crate::se::SeSpec;

/// Distance matching on z-scored adjustment covariates (Euclidean), not the propensity score.
///
/// Features are standardized (mean 0, sd 1) on the estimation sample so the metric is not
/// unit-dependent. A caliper, when set, is in that standardized Euclidean metric.
///
/// A propensity model is still fit to populate mandatory positivity diagnostics
/// ([`crate::EstimateDiagnostics::overlap_report`]) and — when the overlap policy sets a trim threshold —
/// to restrict matching to common-support rows; it does not otherwise influence the
/// covariate-space matched contrast. Positivity is mandatory:
/// [`OverlapPolicy::ExplicitOverride`] is refused.
///
/// Analytic SEs use Abadie–Imbens (2006) donor-reuse variance; see module docs for the
/// bootstrap caveat (Abadie–Imbens 2008).
#[derive(Clone, Debug)]
pub struct DistanceMatching {
    /// Dense linear-algebra backend used for the diagnostic logistic fit.
    pub backend: FaerBackend,
    /// Inference declarations. The bootstrap size is accepted for API compatibility and does not
    /// populate [`EffectEstimate::se_bootstrap`] (Abadie–Imbens 2008 — see module docs; prefer
    /// [`EffectEstimate::se_analytic`]). The analytic standard-error kind must be
    /// `Homoskedastic` (Abadie–Imbens): cluster, multiway and HAC kinds are refused
    /// (`estimator_inference_mismatch`) because no clustered influence function exists for
    /// fixed-M nearest-neighbour matching; see [`super::matching::matching_contrast`]. Cluster,
    /// multiway and panel labels are read (and checked against the kind); a bootstrap interval,
    /// source-table cluster labels and a sampling design are refused rather than ignored.
    pub inference: InferenceSpec,
    /// Overlap policy; must be [`OverlapPolicy::RequireDiagnostics`].
    pub overlap: OverlapPolicy,
    /// GLM fitting options for the diagnostic propensity model.
    pub glm_options: GlmOptions,
    /// Optional maximum Euclidean distance for an accepted match.
    pub caliper: Option<f64>,
    /// Separate outcome residual noise and population treatment-effect heterogeneity in the
    /// matching variance, declaring linear arm outcome models on the matching features.
    pub population_variance: bool,
    /// Optional bindings for named predicates / custom target distributions.
    pub population_registry: Option<PopulationRegistry>,
    /// Sampling weights of every row of the source table (see [`crate::sampling_weights`]).
    /// The diagnostic propensity fit is weighted and the matched effect is the weighted
    /// matched mean of `matching.rs`, with the Abadie–Imbens form for a weighted mean.
    pub sampling_weights: Option<SamplingWeights>,
}

impl Default for DistanceMatching {
    fn default() -> Self {
        Self::new()
    }
}

impl DistanceMatching {
    /// Defaults: no caliper, `bootstrap_replicates = 200` (ignored for SE), clip = 0.01, no trim.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: FaerBackend,
            inference: InferenceSpec::new(200),
            overlap: default_propensity_overlap(),
            glm_options: GlmOptions::default(),
            caliper: None,
            population_variance: false,
            population_registry: None,
            sampling_weights: None,
        }
    }

    /// Declare sampling weights for every row of the source table.
    #[must_use]
    pub fn with_sampling_weights(mut self, weights: SamplingWeights) -> Self {
        self.sampling_weights = Some(weights);
        self
    }

    crate::inference::with_bootstrap_replicates!(inference);

    /// Set the overlap policy. Positivity is mandatory here:
    /// [`OverlapPolicy::ExplicitOverride`] is refused by `prepare`.
    #[must_use]
    pub const fn with_overlap(mut self, overlap: OverlapPolicy) -> Self {
        self.overlap = overlap;
        self
    }

    /// Set the GLM fitting options for the diagnostic propensity model.
    #[must_use]
    pub const fn with_glm_options(mut self, glm_options: GlmOptions) -> Self {
        self.glm_options = glm_options;
        self
    }

    /// Set the maximum Euclidean distance for an accepted match.
    ///
    /// Defaults to `None` (no caliper): every query row is matched to its nearest donor
    /// regardless of distance.
    #[must_use]
    pub const fn with_caliper(mut self, caliper: f64) -> Self {
        self.caliper = Some(caliper);
        self
    }

    crate::inference::with_se_kind!(inference);

    /// Declare linear arm outcome models and include both residual donor-reuse noise and
    /// population treatment-effect heterogeneity in the analytic variance. The raw
    /// constant-effect homoskedastic construction remains the default.
    #[must_use]
    pub const fn with_population_variance(mut self, enabled: bool) -> Self {
        self.population_variance = enabled;
        self
    }

    crate::inference::with_cluster_ids!(inference);

    crate::inference::with_multiway_ids!(inference);

    crate::inference::with_panel_times!(inference);

    /// Refuse the inference declarations distance matching does not read.
    fn require_read_inference(&self) -> Result<(), EstimationError> {
        self.inference.require_read_declarations(
            "DistanceMatching",
            crate::inference::ReadDeclarations {
                cluster_ids: true,
                multiway_ids: true,
                panel_times: true,
                ..crate::inference::ReadDeclarations::default()
            },
        )
    }

    /// Prepare the covariate design.
    ///
    /// # Errors
    ///
    /// See [`PropensityWeighting::prepare`](crate::propensity::PropensityWeighting::prepare).
    pub fn prepare(
        &self,
        data: &TabularData,
        estimand: &IdentifiedEstimand,
        query: &AverageEffectQuery,
    ) -> Result<PreparedPropensityProblem, EstimationError> {
        self.require_read_inference()?;
        prepare_propensity_problem_with_levels(
            data,
            estimand,
            query,
            self.overlap,
            self.population_registry.as_ref(),
            crate::propensity::OtherLevels::default(),
            self.sampling_weights.as_ref(),
        )
    }

    /// Match on raw covariates (Euclidean) and compute the matched effect; fits a diagnostic
    /// propensity model for the mandatory overlap report.
    ///
    /// # Errors
    ///
    /// Empty adjustment set, unsupported target population, empty treated/control arm, no
    /// matches within the caliper, or GLM failure (diagnostic fit).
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
        self.fit_with_matches(problem, workspace, ctx, assumptions, 1)
    }

    /// [`Self::fit`] averaging the `matches` nearest donors of each unit (`1` is the single
    /// nearest neighbour).
    ///
    /// # Errors
    ///
    /// As [`Self::fit`]; also `matches == 0` and a donor arm with fewer than `matches` rows.
    pub(crate) fn fit_with_matches(
        &self,
        problem: &PreparedPropensityProblem,
        workspace: &mut PropensityEstimationWorkspace,
        ctx: &ExecutionContext,
        assumptions: AssumptionSet,
        matches: usize,
    ) -> Result<EffectEstimate, EstimationError> {
        // `bootstrap_replicates` is intentionally unread: the nonparametric bootstrap is
        // invalid for fixed-M NN matching (Abadie–Imbens 2008) and must not land in
        // `se_bootstrap` even when a caller still requests replicates.
        let _ = self.inference.bootstrap_replicates;
        self.require_read_inference()?;
        if problem.adjustment_set.is_empty() {
            return Err(EstimationError::unsupported(
                "distance matching requires a non-empty adjustment set",
            ));
        }
        let trim = trim_of(problem.overlap);
        let dim = problem.covariates.len();
        let features = to_row_major(&problem.covariates, problem.nrows);

        // Diagnostic propensity fit: populates the mandatory overlap report and, when a trim
        // threshold is configured, restricts both query and donor sets to the common-support
        // rows (raw scores) — it does not otherwise influence the covariate-space contrast.
        let diag = PropensityModel::fit(
            problem,
            self.backend,
            &mut workspace.propensity,
            &self.glm_options,
        )?;
        let retained = trim_retained_rows(&diag.fit.scores, trim)?;
        let (t_used, y_used, mut f_used) = restrict_to_rows(
            &problem.treatment,
            &problem.outcome,
            &features,
            dim,
            retained.as_deref(),
        );
        standardize_rowmajor_inplace(&mut f_used, t_used.len(), dim);
        let weights_used = |weights: &[f64]| -> Vec<f64> {
            match &retained {
                Some(idx) => idx.iter().map(|&i| weights[i]).collect(),
                None => weights.to_vec(),
            }
        };
        // Target and sampling weights compose by product (see `PropensityMatching::fit`).
        let tw_used: Option<Vec<f64>> =
            match (problem.target_weights.as_deref(), problem.sampling_weights.as_ref()) {
                (None, None) => None,
                (Some(target), None) => Some(weights_used(target)),
                (None, Some(sampling)) => Some(weights_used(&sampling.weights)),
                (Some(target), Some(sampling)) => Some(
                    weights_used(target)
                        .into_iter()
                        .zip(weights_used(&sampling.weights))
                        .map(|(t, s)| t * s)
                        .collect(),
                ),
            };
        let clusters_used = gather_optional_row_labels(
            self.inference.cluster_ids.as_deref(),
            problem.nrows,
            retained.as_deref(),
            "cluster_ids",
        )?;
        let times_used = gather_optional_row_labels(
            self.inference.panel_times.as_deref(),
            problem.nrows,
            retained.as_deref(),
            "panel_times",
        )?;
        let multiway_used = gather_optional_multiway(
            self.inference.multiway_ids.as_deref(),
            problem.nrows,
            retained.as_deref(),
        )?;
        let result = matching_contrast(
            MatchingSample {
                treatment: &t_used,
                outcome: &y_used,
                features: &f_used,
                dim,
                distance: MatchingDistance::Euclidean,
                matches,
                population_variance: self.population_variance,
                ctx,
            },
            &problem.target_population,
            self.caliper,
            workspace,
            SeSpec {
                kind: self.inference.se_kind,
                cluster_ids: clusters_used.as_deref(),
                multiway_ids: multiway_used.as_deref(),
                panel_times: times_used.as_deref(),
            },
            tw_used.as_deref(),
        )?;

        let ipw_target = IpwTarget::from_population(&problem.target_population).ok();
        let mut overlap_report = crate::propensity::propensity_overlap_report(
            problem,
            &diag.fit.scores,
            None,
            ipw_target,
        );
        overlap_report.retained_fraction *= result.retained_fraction;
        let overlap_report = Some(overlap_report);

        Ok(EffectEstimate::new(result.ate, result.se_analytic, assumptions, problem.overlap)
            .with_preparation(Some(problem.preparation_summary()))
            .with_se_kind(self.inference.se_kind)
            .with_n_obs(u64::try_from(result.n_obs).unwrap_or(u64::MAX))
            .with_overlap_report(overlap_report)
            .with_sampling_weights(problem.sampling_weights.as_ref().map(|s| s.record))
            .with_retained_memory_bytes(Some(workspace.retained_memory_bytes())))
    }
}

/// Z-score each feature column on the current sample (row-major `n × dim`).
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "the comparison deliberately refuses unordered values"
)]
fn standardize_rowmajor_inplace(features: &mut [f64], n: usize, dim: usize) {
    if n == 0 || dim == 0 {
        return;
    }
    let nf = n as f64;
    for c in 0..dim {
        let mut mean = 0.0;
        for r in 0..n {
            mean += features[r * dim + c];
        }
        mean /= nf;
        let mut var = 0.0;
        for r in 0..n {
            let d = features[r * dim + c] - mean;
            var += d * d;
        }
        let sd = (var / nf).sqrt();
        // A column is constant when its spread is rounding noise of its own magnitude; an
        // absolute floor would instead rescale a covariate measured in units of 1e-13.
        let magnitude = (0..n).fold(0.0_f64, |m, r| m.max(features[r * dim + c].abs()));
        let constant = !(sd > 1e-12 * magnitude);
        for r in 0..n {
            features[r * dim + c] =
                if constant { 0.0 } else { (features[r * dim + c] - mean) / sd };
        }
    }
}

#[cfg(test)]
mod scale_tests;

#[cfg(test)]
mod tests {
    use antecedent_core::StreamDomain;

    use std::sync::Arc;

    use antecedent_core::{
        AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, MeasurementSpec, RoleHint,
        SmallRoleSet, TargetPopulation, ValueType, VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
    };
    use antecedent_expr::{ExprId, IdentifiedEstimand};
    use antecedent_kernels::standard_normal;

    use super::*;

    fn confounded_scm(n: usize, seed: u64) -> (TabularData, IdentifiedEstimand) {
        let mut rng =
            ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Estimate, 0x1234_u64);
        let mut z = vec![0.0; n];
        let mut t = vec![0.0; n];
        let mut y = vec![0.0; n];
        for i in 0..n {
            let zi = standard_normal(&mut rng);
            let logit = -0.5 + zi;
            let p = antecedent_kernels::sigmoid(logit);
            let ti = if rng.next_f64() < p { 1.0 } else { 0.0 };
            let noise = standard_normal(&mut rng) * 0.5;
            z[i] = zi;
            t[i] = ti;
            y[i] = 2.0 * ti + zi + noise;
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
        let estimand = IdentifiedEstimand::backdoor(
            "backdoor.adjustment",
            Arc::from([VariableId::from_raw(2)]),
            ExprId::from_raw(0),
        );
        (TabularData::new(storage), estimand)
    }

    /// Regression: requesting bootstrap replicates must not support an SE in
    /// `se_bootstrap` (Abadie–Imbens 2008). Analytic SE remains the uncertainty product.
    #[test]
    fn bootstrap_replicates_do_not_populate_se_bootstrap() {
        let (data, estimand) = confounded_scm(120, 43);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = DistanceMatching::new().with_bootstrap_replicates(30);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let effect = est
            .fit_kernel(&prep, &mut ws, &ExecutionContext::for_tests(7), AssumptionSet::new())
            .unwrap();
        assert!(
            effect.se_bootstrap().is_none(),
            "NN matching must not store the invalid bootstrap SE"
        );
        assert!(
            effect.se_analytic().is_finite() && effect.se_analytic() > 0.0,
            "se_analytic={}",
            effect.se_analytic()
        );
    }
}
