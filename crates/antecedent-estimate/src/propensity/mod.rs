//! Propensity-based estimators: weighting, stratification, and matching.
//!
//! All estimators here require propensity-based positivity diagnostics
//! ([`OverlapPolicy::RequireDiagnostics`](crate::OverlapPolicy::RequireDiagnostics)) —
//! [`OverlapPolicy::ExplicitOverride`](crate::OverlapPolicy::ExplicitOverride) is refused
//! because positivity is mandatory for propensity/matching methods.
//!
//! Bootstrap standard errors **refit the propensity model on every resample** rather than
//! reusing the point-estimate propensity scores. This is more expensive than score-reuse,
//! but it propagates first-stage estimation uncertainty into the second-stage effect.
//! [`antecedent_stats::PropensityWorkspace`] scratch (IRLS design/Cholesky buffers) is reused
//! across replicates to keep per-replicate cost to a single GLM refit.
//!
//! **Matching caveat:** for nearest-neighbor matching with a fixed number of matches, the
//! nonparametric bootstrap is asymptotically invalid (Abadie–Imbens 2008). Matching
//! estimators expose Abadie–Imbens (2006) analytic SEs with donor-reuse counts and do
//! **not** write [`crate::EffectEstimate::se_bootstrap`], even when `bootstrap_replicates > 0`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        reason = "test fixtures compare exact constants and index with small literals"
    )
)]

mod balanced;
mod distance;
mod generalized;
#[cfg(test)]
mod ipw_oracle;
mod knn;
pub(crate) mod levels;
mod matching;
mod penalized;
mod penalized_report;
mod prepare;
#[cfg(test)]
pub(crate) mod scale_fixture;
mod stratification;
pub(crate) mod weighting;

pub use distance::DistanceMatching;
pub(crate) use generalized::{CategoryTrainingRows, fit_category_probabilities};
pub use generalized::{
    GENERALIZED_PROPENSITY_PROVENANCE, LevelMean, LevelRows, MultiLevelAipw, MultiLevelEstimate,
    MultiLevelPopulation, MultiLevelTarget,
};
pub use knn::{KNN_DISTANCE_MATCHING_CONSTRUCTION, KnnDistanceMatching};
pub use levels::{
    DeclaredTreatmentLevels, OtherLevels, TreatmentClassification, TreatmentDeclaration,
};
pub use matching::{CaliperScale, PropensityMatching};
pub use penalized::{
    DEFAULT_RIDGE_GRID, NuisanceFallback, PropensityNuisance, PropensityPenalty, RidgeTuning,
    provenance_marks_penalized, provenance_withholds_interval,
};
pub(crate) use penalized::{
    RidgeFoldInput, RidgeFoldSelection, fallback_provenance, fit_penalized_fold, fit_ridge_fold,
    fold_supports,
};
pub(crate) use penalized_report::weighted_crossfit_influence_se;
pub use penalized_report::{
    FailedFit, FallbackRecord, FoldSupport, PROPENSITY_FIT_STAGE, PenalizedReport,
    PenalizedVarianceReport, REFIT_BOOTSTRAP_UNCERTAINTY_KIND, ReplicatePenalties,
    crossfit_influence_se,
};
/// Refuse inference declarations that weighting and stratification do not read.
///
/// Both publish an analytic standard error fixed by the estimator (the Hájek influence form, or
/// its cluster sandwich when labels are declared), so a different `se_kind`, multiway labels or
/// panel times would be silently ignored; they are refused instead.
pub(crate) fn require_supported_inference(
    spec: &crate::inference::InferenceSpec,
) -> Result<(), crate::error::EstimationError> {
    if spec.se_kind != crate::se::AnalyticSeKind::Homoskedastic
        || spec.multiway_ids.is_some()
        || spec.panel_times.is_some()
    {
        return Err(crate::error::EstimationError::unsupported_coded(
            antecedent_core::reason_code!("option_not_applicable"),
            "propensity weighting and stratification publish a fixed analytic standard error; \
             se_kind, multiway_ids and panel_times are not read, so they must stay undeclared",
        ));
    }
    Ok(())
}

pub(crate) use balanced::population_linear_noise;
pub(crate) use prepare::PropensityModel;
pub use prepare::{
    PreparedPropensityProblem, PropensityEstimationWorkspace, default_propensity_overlap,
};
pub(crate) use prepare::{
    admits_boundary_saturation, clamp_scores, clip_of, gather, gather_into,
    prepare_propensity_problem_with_levels, prepare_propensity_problem_with_registry,
    propensity_fit_error, propensity_glm_options, require_interior_propensities,
    split_by_treatment, trim_of, trim_retained_rows,
};
pub use stratification::PropensityStratification;
pub use weighting::{BalancedWeightingInterval, PopulationLinearVariance, PropensityWeighting};

use crate::overlap::{IpwTarget, OverlapReport};

/// Build the mandatory positivity [`OverlapReport`] shared by every propensity-based
/// estimator's `fit`, from a prepared problem's `overlap`/`treatment`/`target_weights` fields.
///
/// `weights` carries computed IPW weights when the caller has them on hand — only
/// [`weighting::PropensityWeighting`] does; every other propensity estimator (and AIPW) passes
/// `None`.
pub(crate) fn propensity_overlap_report(
    problem: &PreparedPropensityProblem,
    scores: &[f64],
    weights: Option<&[f64]>,
    ipw_target: Option<IpwTarget>,
) -> OverlapReport {
    OverlapReport::from_propensities(
        scores,
        weights,
        problem.overlap,
        Some(&problem.treatment),
        ipw_target,
        problem.target_weights.as_deref(),
    )
}

#[cfg(test)]
#[allow(
    clippy::many_single_char_names,
    clippy::float_cmp,
    reason = "this unit-test module compares floats that are copied, clamped or hand-set without rounding, so exact equality is intended"
)]
mod tests {
    use std::sync::Arc;

    use antecedent_core::{
        AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, DistributionRef, ExecutionContext,
        MeasurementSpec, RoleHint, SmallRoleSet, StreamDomain, TargetPopulation, ValueType,
        VariableId,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, ValidityBitmap,
    };
    use antecedent_expr::ExprId;
    use antecedent_expr::IdentifiedEstimand;
    use antecedent_kernels::standard_normal;

    use super::*;
    use crate::arm::TreatmentArm;
    use crate::error::EstimationError;
    use crate::overlap::OverlapPolicy;
    use crate::propensity::weighting::{hajek_difference, hajek_influence_se};

    fn confounded_scm(n: usize, seed: u64) -> (TabularData, IdentifiedEstimand) {
        let (t, y, z) = confounded_columns(n, seed);
        build_dataset(t, y, z)
    }

    fn confounded_columns(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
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
        (t, y, z)
    }

    /// `confounded_scm` plus one extreme-propensity treated outlier: `z = -8` puts its raw
    /// propensity near 2e-4 (outside any reasonable trim band) while `y = 1000` wrecks any
    /// estimator that fails to exclude it.
    fn confounded_scm_with_outlier(n: usize, seed: u64) -> (TabularData, IdentifiedEstimand) {
        let (mut t, mut y, mut z) = confounded_columns(n, seed);
        t.push(1.0);
        y.push(1000.0);
        z.push(-8.0);
        build_dataset(t, y, z)
    }

    fn build_dataset(t: Vec<f64>, y: Vec<f64>, z: Vec<f64>) -> (TabularData, IdentifiedEstimand) {
        let n = t.len();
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

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(7)
    }

    /// Diagnostics-mandatory policy with an explicit trim band for the outlier tests.
    fn trim_overlap() -> OverlapPolicy {
        OverlapPolicy::RequireDiagnostics { clip: Some(0.01), trim: Some(0.02) }
    }

    #[test]
    fn weighting_attached_bootstrap_equals_the_one_shot_fit() {
        let (data, estimand) = confounded_scm(400, 3);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let boot = PropensityWeighting::new().with_bootstrap_replicates(30);
        let prep = boot.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let full = boot.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let point_only = boot.clone().with_bootstrap_replicates(0);
        let point = point_only.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!(point.se_bootstrap().is_none());
        let attached = boot.attach_bootstrap_kernel(&prep, &mut ws, &ctx(), point).unwrap();
        assert_eq!(attached.ate.to_bits(), full.ate.to_bits());
        assert_eq!(attached.se_analytic().to_bits(), full.se_analytic().to_bits());
        assert!(full.se_bootstrap().is_some());
        assert_eq!(attached.se_bootstrap(), full.se_bootstrap());
        assert_eq!(
            attached.uncertainty.bootstrap.replicates_ok,
            full.uncertainty.bootstrap.replicates_ok
        );
    }

    #[test]
    fn stratification_attached_bootstrap_equals_the_one_shot_fit() {
        let (data, estimand) = confounded_scm(400, 4);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let boot = PropensityStratification::new().with_bootstrap_replicates(30);
        let prep = boot.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let full = boot.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let point_only = boot.clone().with_bootstrap_replicates(0);
        let point = point_only.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!(point.se_bootstrap().is_none());
        let attached = boot.attach_bootstrap_kernel(&prep, &mut ws, &ctx(), point).unwrap();
        assert_eq!(attached.ate.to_bits(), full.ate.to_bits());
        assert!(full.se_bootstrap().is_some());
        assert_eq!(attached.se_bootstrap(), full.se_bootstrap());
        assert_eq!(
            attached.uncertainty.bootstrap.replicates_ok,
            full.uncertainty.bootstrap.replicates_ok
        );
    }

    #[test]
    fn weighting_recovers_ate_two() {
        let (data, estimand) = confounded_scm(800, 1);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = PropensityWeighting::new().with_bootstrap_replicates(30);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let effect = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!((effect.ate - 2.0).abs() < 0.3, "ate={}", effect.ate);
        assert!(effect.se_bootstrap().is_some());
        assert!(effect.diagnostics.overlap_report.is_some());
    }

    #[test]
    fn weighting_att_target_population() {
        let (data, estimand) = confounded_scm(800, 2);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = PropensityWeighting::new().with_bootstrap_replicates(0);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let effect = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!((effect.ate - 2.0).abs() < 0.4, "att={}", effect.ate);
    }

    #[test]
    fn weighting_trim_reports_finite_analytic_se_and_exclusion() {
        let (data, estimand) = confounded_scm_with_outlier(800, 21);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let untrimmed = PropensityWeighting::new().with_bootstrap_replicates(0);
        let trimmed = PropensityWeighting { overlap: trim_overlap(), ..untrimmed.clone() };
        let mut ws = PropensityEstimationWorkspace::default();
        let raw = untrimmed
            .fit_kernel(
                &untrimmed.prepare(&data, &estimand, &query).unwrap(),
                &mut ws,
                &ctx(),
                AssumptionSet::new(),
            )
            .unwrap();
        let clean = trimmed
            .fit_kernel(
                &trimmed.prepare(&data, &estimand, &query).unwrap(),
                &mut ws,
                &ctx(),
                AssumptionSet::new(),
            )
            .unwrap();
        assert!(raw.se_analytic().is_finite() && clean.se_analytic().is_finite());
        assert!(clean.diagnostics.overlap_report.as_ref().unwrap().excluded_fraction > 0.0);
    }

    #[test]
    fn weighting_and_stratification_refuse_inference_declarations_they_do_not_read() {
        let (data, estimand) = confounded_scm(200, 3);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let mut weighting = PropensityWeighting::new();
        weighting.inference.se_kind = crate::se::AnalyticSeKind::Hc1;
        assert!(matches!(
            weighting.prepare(&data, &estimand, &query).unwrap_err(),
            EstimationError::UnsupportedCoded { code: "option_not_applicable", .. }
        ));
        let mut stratification = PropensityStratification::new();
        stratification.inference.panel_times = Some(vec![0; 200]);
        assert!(matches!(
            stratification.prepare(&data, &estimand, &query).unwrap_err(),
            EstimationError::UnsupportedCoded { code: "option_not_applicable", .. }
        ));
        assert!(!{
            let mut streamed = PropensityWeighting::new().with_bootstrap_replicates(0);
            streamed.inference.multiway_ids = Some(vec![vec![0; 200]]);
            streamed.supports_streamed_reduction()
        });
    }

    #[test]
    fn weighting_rejects_explicit_override() {
        let (data, estimand) = confounded_scm(200, 3);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = PropensityWeighting {
            overlap: OverlapPolicy::ExplicitOverride,
            ..PropensityWeighting::new()
        };
        let err = est.prepare(&data, &estimand, &query).unwrap_err();
        assert!(matches!(err, EstimationError::Overlap { .. }));
    }

    #[test]
    fn stratification_recovers_ate_two() {
        let (data, estimand) = confounded_scm(800, 4);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = PropensityStratification::new().with_bootstrap_replicates(30);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let effect = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!((effect.ate - 2.0).abs() < 0.3, "ate={}", effect.ate);
        assert!(effect.se_bootstrap().is_some());
    }

    #[test]
    fn stratification_rejects_explicit_override() {
        let (data, estimand) = confounded_scm(200, 5);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = PropensityStratification {
            overlap: OverlapPolicy::ExplicitOverride,
            ..PropensityStratification::new()
        };
        let err = est.prepare(&data, &estimand, &query).unwrap_err();
        assert!(matches!(err, EstimationError::Overlap { .. }));
    }

    #[test]
    fn propensity_matching_recovers_att() {
        let (data, estimand) = confounded_scm(800, 6);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = PropensityMatching::new().with_bootstrap_replicates(30);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let effect = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!((effect.ate - 2.0).abs() < 0.3, "att={}", effect.ate);
        assert!(effect.se_bootstrap().is_none());
        assert!(effect.se_analytic().is_finite() && effect.se_analytic() > 0.0);
    }

    #[test]
    fn matching_index_reused_across_compatible_point_fits() {
        let (data, estimand) = confounded_scm(400, 7);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = PropensityMatching::new().with_bootstrap_replicates(0);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let _ = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let builds_after_first = ws.matching_index_builds;
        assert!(builds_after_first >= 1);
        let _ = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert_eq!(
            ws.matching_index_builds, builds_after_first,
            "identical donor geometry must not rebuild MatchingIndex"
        );
    }

    #[test]
    fn bootstrap_reuses_propensity_workspace_buffers() {
        let (data, estimand) = confounded_scm(400, 10);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = PropensityWeighting::new().with_bootstrap_replicates(40);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let _ = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let ols_grows = ws.propensity.ols.grow_count;
        let score_grows = ws.propensity.scores_grow_count;
        let scratch_ptr = ws.propensity.ols.scratch.as_ptr();
        let _ = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert_eq!(ws.propensity.ols.grow_count, ols_grows);
        assert_eq!(ws.propensity.scores_grow_count, score_grows);
        assert_eq!(ws.propensity.ols.scratch.as_ptr(), scratch_ptr);
    }

    #[test]
    fn propensity_matching_rejects_explicit_override() {
        let (data, estimand) = confounded_scm(200, 7);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = PropensityMatching {
            overlap: OverlapPolicy::ExplicitOverride,
            ..PropensityMatching::new()
        };
        let err = est.prepare(&data, &estimand, &query).unwrap_err();
        assert!(matches!(err, EstimationError::Overlap { .. }));
    }

    #[test]
    fn distance_matching_recovers_att() {
        let (data, estimand) = confounded_scm(800, 8);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = DistanceMatching::new().with_bootstrap_replicates(30);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        let mut ws = PropensityEstimationWorkspace::default();
        let effect = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!((effect.ate - 2.0).abs() < 0.3, "att={}", effect.ate);
        assert!(effect.se_bootstrap().is_none());
        assert!(effect.se_analytic().is_finite() && effect.se_analytic() > 0.0);
        assert!(effect.diagnostics.overlap_report.is_some());
    }

    #[test]
    fn distance_matching_rejects_explicit_override() {
        let (data, estimand) = confounded_scm(200, 9);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = DistanceMatching {
            overlap: OverlapPolicy::ExplicitOverride,
            ..DistanceMatching::new()
        };
        let err = est.prepare(&data, &estimand, &query).unwrap_err();
        assert!(matches!(err, EstimationError::Overlap { .. }));
    }

    #[test]
    fn prepare_rejects_a_treatment_column_not_at_the_declared_levels() {
        // {1,2}-coded treatment against 0/1 declared levels must be refused, not silently
        // dichotomized at t > 0.5.
        let (t, y, z) = confounded_columns(100, 11);
        let t: Vec<f64> = t.iter().map(|&ti| ti + 1.0).collect();
        let (data, estimand) = build_dataset(t, y, z);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let est = PropensityWeighting::new();
        let err = est.prepare(&data, &estimand, &query).unwrap_err();
        assert!(err.to_string().starts_with("reason=treatment_level_undeclared:"), "err={err}");
    }

    #[test]
    fn hajek_difference_errors_on_zero_weight_arm() {
        // All treated weight trimmed away: must surface an error, not a silent NaN.
        let treatment = [1.0, 1.0, 0.0, 0.0];
        let outcome = [3.0, 4.0, 1.0, 2.0];
        let weights = [0.0, 0.0, 1.0, 1.0];
        let err =
            hajek_difference(&TreatmentArm::classify(&treatment), &outcome, &weights).unwrap_err();
        assert!(matches!(err, EstimationError::Data(_)), "err={err:?}");
    }

    #[test]
    fn fixed_weight_hajek_finite_sample_correction_depends_on_n() {
        // With fixed weights, a zero-weight row changes the finite-sample
        // correction. Estimated weights additionally require all nuisance rows.
        let t_full = [1.0, 1.0, 0.0, 0.0];
        let y_full = [3.0, 5.0, 1.0, 2.0];
        let w_full = [2.0, 0.0, 1.0, 1.0];
        let se_full =
            hajek_influence_se(&TreatmentArm::classify(&t_full), &y_full, &w_full, None).unwrap();
        let t_kept = [1.0, 0.0, 0.0];
        let y_kept = [3.0, 1.0, 2.0];
        let w_kept = [2.0, 1.0, 1.0];
        let se_kept =
            hajek_influence_se(&TreatmentArm::classify(&t_kept), &y_kept, &w_kept, None).unwrap();
        assert!(
            se_kept > se_full,
            "finite-sample corrections differ for zero-weight rows; full={se_full} kept={se_kept}"
        );
    }

    #[test]
    fn stratification_trim_excludes_extreme_propensity_unit() {
        let (data, estimand) = confounded_scm_with_outlier(800, 12);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let untrimmed = PropensityStratification::new().with_bootstrap_replicates(0);
        let trimmed = PropensityStratification { overlap: trim_overlap(), ..untrimmed.clone() };

        let mut ws = PropensityEstimationWorkspace::default();
        let prep = untrimmed.prepare(&data, &estimand, &query).unwrap();
        let raw = untrimmed.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let prep = trimmed.prepare(&data, &estimand, &query).unwrap();
        let clean = trimmed.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();

        assert!((raw.ate - 2.0).abs() > 1.0, "outlier should distort untrimmed ate={}", raw.ate);
        assert!((clean.ate - 2.0).abs() < 0.35, "trimmed ate={}", clean.ate);
        let report = clean.diagnostics.overlap_report.as_ref().unwrap();
        assert!(report.excluded_fraction > 0.0, "trim must report exclusions");
    }

    #[test]
    fn propensity_matching_trim_excludes_extreme_propensity_unit() {
        let (data, estimand) = confounded_scm_with_outlier(800, 13);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let untrimmed = PropensityMatching::new().with_bootstrap_replicates(0);
        let trimmed = PropensityMatching { overlap: trim_overlap(), ..untrimmed.clone() };

        let mut ws = PropensityEstimationWorkspace::default();
        let prep = untrimmed.prepare(&data, &estimand, &query).unwrap();
        let raw = untrimmed.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let prep = trimmed.prepare(&data, &estimand, &query).unwrap();
        let clean = trimmed.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();

        assert!((raw.ate - 2.0).abs() > 1.0, "outlier should distort untrimmed att={}", raw.ate);
        assert!((clean.ate - 2.0).abs() < 0.35, "trimmed att={}", clean.ate);
        let report = clean.diagnostics.overlap_report.as_ref().unwrap();
        assert!(report.excluded_fraction > 0.0, "trim must report exclusions");
    }

    #[test]
    fn propensity_matching_trim_gathers_multiway_labels() {
        let (data, estimand) = confounded_scm_with_outlier(800, 15);
        let n = data.row_count();
        let dim_a: Vec<u32> = (0..n).map(|i| u32::try_from(i % 20).unwrap_or(0)).collect();
        let dim_b: Vec<u32> = (0..n).map(|i| u32::try_from(i % 15).unwrap_or(0)).collect();
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = PropensityMatching { overlap: trim_overlap(), ..PropensityMatching::new() }
            .with_bootstrap_replicates(0)
            .with_se_kind(crate::se::AnalyticSeKind::Multiway)
            .with_multiway_ids(vec![dim_a, dim_b]);
        let mut ws = PropensityEstimationWorkspace::default();
        // The trimmed labels align with the retained rows (a misaligned gather fails as a
        // length mismatch first); the multiway variance itself is then refused because
        // matching has no valid clustered standard error.
        let err = est
            .fit_kernel(
                &est.prepare(&data, &estimand, &query).unwrap(),
                &mut ws,
                &ctx(),
                AssumptionSet::new(),
            )
            .unwrap_err();
        assert!(
            matches!(err, EstimationError::Refused { code: "estimator_inference_mismatch", .. }),
            "{err}"
        );
    }

    #[test]
    fn distance_matching_trim_excludes_extreme_propensity_unit() {
        let (data, estimand) = confounded_scm_with_outlier(800, 14);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let untrimmed = DistanceMatching::new().with_bootstrap_replicates(0);
        let trimmed = DistanceMatching { overlap: trim_overlap(), ..untrimmed.clone() };

        let mut ws = PropensityEstimationWorkspace::default();
        let prep = untrimmed.prepare(&data, &estimand, &query).unwrap();
        let raw = untrimmed.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        let prep = trimmed.prepare(&data, &estimand, &query).unwrap();
        let clean = trimmed.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();

        assert!((raw.ate - 2.0).abs() > 1.0, "outlier should distort untrimmed att={}", raw.ate);
        assert!((clean.ate - 2.0).abs() < 0.35, "trimmed att={}", clean.ate);
        let report = clean.diagnostics.overlap_report.as_ref().unwrap();
        assert!(report.excluded_fraction > 0.0, "trim must report exclusions");
    }

    #[test]
    fn distance_matching_trim_gathers_multiway_labels() {
        let (data, estimand) = confounded_scm_with_outlier(800, 16);
        let n = data.row_count();
        let dim_a: Vec<u32> = (0..n).map(|i| u32::try_from(i % 20).unwrap_or(0)).collect();
        let dim_b: Vec<u32> = (0..n).map(|i| u32::try_from(i % 15).unwrap_or(0)).collect();
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::Treated);
        let est = DistanceMatching { overlap: trim_overlap(), ..DistanceMatching::new() }
            .with_bootstrap_replicates(0)
            .with_se_kind(crate::se::AnalyticSeKind::Multiway)
            .with_multiway_ids(vec![dim_a, dim_b]);
        let mut ws = PropensityEstimationWorkspace::default();
        // The trimmed labels align with the retained rows (a misaligned gather fails as a
        // length mismatch first); the multiway variance itself is then refused because
        // matching has no valid clustered standard error.
        let err = est
            .fit_kernel(
                &est.prepare(&data, &estimand, &query).unwrap(),
                &mut ws,
                &ctx(),
                AssumptionSet::new(),
            )
            .unwrap_err();
        assert!(
            matches!(err, EstimationError::Refused { code: "estimator_inference_mismatch", .. }),
            "{err}"
        );
    }

    /// Clustered, multiway and HAC matching standard errors stay refused through the public
    /// estimators: no clustered influence function exists for this matching estimator (see
    /// `matching::matching_contrast` and docs/capabilities.md). Labels are supplied and
    /// aligned, so the refusal is the variance kind itself, not a missing or misaligned label.
    #[test]
    fn matching_refuses_clustered_multiway_and_hac_se_through_both_estimators() {
        let (data, estimand) = confounded_scm(400, 17);
        let n = data.row_count();
        let clusters: Vec<u32> = (0..n).map(|i| u32::try_from(i % 20).unwrap_or(0)).collect();
        let other: Vec<u32> = (0..n).map(|i| u32::try_from(i % 15).unwrap_or(0)).collect();
        let times: Vec<i64> = (0..n).map(|i| i64::try_from(i / 20).unwrap_or(0)).collect();
        let kinds = [
            crate::se::AnalyticSeKind::Cluster,
            crate::se::AnalyticSeKind::Multiway,
            crate::se::AnalyticSeKind::NeweyWest { lag: 2 },
            crate::se::AnalyticSeKind::PanelClusterHac { lag: 2 },
        ];
        for target in [TargetPopulation::AllObserved, TargetPopulation::Treated] {
            let query =
                AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                    .with_target_population(target.clone());
            for kind in kinds {
                let propensity = PropensityMatching::new()
                    .with_bootstrap_replicates(0)
                    .with_se_kind(kind)
                    .with_cluster_ids(clusters.clone())
                    .with_multiway_ids(vec![clusters.clone(), other.clone()])
                    .with_panel_times(times.clone());
                let mut ws = PropensityEstimationWorkspace::default();
                let prep = propensity.prepare(&data, &estimand, &query).unwrap();
                let err = propensity
                    .fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new())
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        EstimationError::Refused { code: "estimator_inference_mismatch", .. }
                    ),
                    "propensity matching {target:?} {kind:?}: {err}"
                );

                let distance = DistanceMatching::new()
                    .with_bootstrap_replicates(0)
                    .with_se_kind(kind)
                    .with_cluster_ids(clusters.clone())
                    .with_multiway_ids(vec![clusters.clone(), other.clone()])
                    .with_panel_times(times.clone());
                let mut ws = PropensityEstimationWorkspace::default();
                let prep = distance.prepare(&data, &estimand, &query).unwrap();
                let err =
                    distance.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap_err();
                assert!(
                    matches!(
                        err,
                        EstimationError::Refused { code: "estimator_inference_mismatch", .. }
                    ),
                    "distance matching {target:?} {kind:?}: {err}"
                );
            }
            // The supported Abadie–Imbens homoskedastic SE is still published on the same data.
            let supported = PropensityMatching::new().with_bootstrap_replicates(0);
            let mut ws = PropensityEstimationWorkspace::default();
            let prep = supported.prepare(&data, &estimand, &query).unwrap();
            let fit = supported.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
            assert!(fit.se_analytic().is_finite() && fit.se_analytic() > 0.0, "{target:?}");
        }
    }

    #[test]
    fn custom_distribution_ipw_recovers_weighted_ate() {
        use antecedent_core::PopulationRegistry;

        // Uniform weights → same as ATE; half-weight on control → still recovers ~2.
        let (data, estimand) = confounded_scm(1_200, 21);
        let n = data.row_count();
        let mut weights = vec![1.0; n];
        for w in weights.iter_mut().take(n / 2) {
            *w = 0.5;
        }
        let dist = DistributionRef::from_raw(7);
        let mut registry = PopulationRegistry::new();
        registry.insert_distribution(dist, weights);

        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::CustomDistribution(dist));
        let mut est = PropensityWeighting::new();
        est.inference.bootstrap_replicates = 0;
        est.population_registry = Some(registry);
        let prep = est.prepare(&data, &estimand, &query).unwrap();
        assert!(prep.target_weights.is_some());
        let mut ws = PropensityEstimationWorkspace::default();
        let fit = est.fit_kernel(&prep, &mut ws, &ctx(), AssumptionSet::new()).unwrap();
        assert!((fit.ate - 2.0).abs() < 0.35, "weighted ate={}", fit.ate);
    }

    #[test]
    fn custom_distribution_without_registry_is_unsupported() {
        let (data, estimand) = confounded_scm(200, 22);
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
                .with_target_population(TargetPopulation::CustomDistribution(
                    DistributionRef::from_raw(1),
                ));
        let est = PropensityWeighting::new();
        let err = est.prepare(&data, &estimand, &query).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("PopulationRegistry")
                || msg.contains("registry")
                || msg.contains("Unsupported"),
            "err={msg}"
        );
    }
}
