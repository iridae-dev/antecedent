//! Exact point and decision products returned by the deprecated Rust native bindings.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{ExecutionContext, NotSupported, VariableId};
use antecedent_data::NetworkData;
use antecedent_estimate::EstimationError;
use antecedent_estimate::ancova::{AncovaFit, fit_ancova};
use antecedent_estimate::four_cell_did::FourCellDid;
use antecedent_estimate::policy_value::{
    BinaryPolicyDesign, PolicyValueScores, evaluate_policy_value_scores,
};
use antecedent_estimate::randomized_scores::{
    BernoulliExactTest, CupedHtEffect, bernoulli_exact_randomization_test, cuped_ht_effect,
};
use antecedent_estimate::staggered_event_study::GroupTimeAtt;
use antecedent_estimate::switchback::switchback_itt;
use antecedent_estimate::{
    InterferenceEstimate, ObservationalExposureSpec, estimate_interference_with_context,
    estimate_observational_exposure,
};
use antecedent_stats::longitudinal_regime::{
    RegimeKernelError, RegimeValueSummary, SequentialDrInputs, SubjectHistories,
    evaluate_g_formula_value, evaluate_regime_value, evaluate_sequential_dr_value,
};
use antecedent_stats::survival::{
    KnownCensoring, RandomizedSurvivalSummary, SurvivalEndpoint, SurvivalRows,
    randomized_survival_ipcw_summary,
};

use crate::query::{
    AssignmentDesign, ExposureLevel, ExposureMapping, InterferenceFunctional, InterferenceQuery,
};

use super::unit::{SupportKey, UnitId, UnitPublication, UnitRef, begin_publication};
use super::{CellStatus, PerformanceEvidence, unit_performance_evidence};

macro_rules! raw_products {
    ($($variant:ident => $id:literal,  $operation:literal, $assertion:literal;)+) => {
        /// A raw Rust result, with its own capability and evidence obligations.
        #[derive(Clone, Copy)]
        pub(crate) enum RawNativeProduct {
            $(#[doc = $operation] $variant,)+
        }

        /// The capability unit of every raw native product.
        pub const RAW_PRODUCT_UNITS: &[&str] = &[$($id,)+];

        impl RawNativeProduct {
            /// Exact Rust-owned inventory coordinate.
            #[must_use]
            pub(crate) const fn record_id(self) -> &'static str {
                match self { $(Self::$variant => $id,)+ }
            }
        }
    };
}

raw_products! {
    DifferenceInDifferences => "raw_native.difference_in_differences", "antecedent-estimate::four_cell_did::FourCellDid::finish", "difference_in_differences_matches_the_independent_reference";
    GroupTimeAtt => "raw_native.group_time_att", "antecedent-estimate::staggered_event_study::group_time_att", "group_time_att_matches_the_independent_reference";
    NetworkInterference => "raw_native.estimate_network_interference", "antecedent-estimate::interference::estimate_interference_with_context", "estimate_network_interference_matches_the_independent_reference";
    SaturationInterference => "raw_native.estimate_saturation_interference", "antecedent-estimate::interference_saturation::estimate_saturation_interference", "estimate_saturation_interference_matches_the_independent_reference";
    ObservationalExposure => "raw_native.estimate_observational_network_exposure", "antecedent-estimate::interference_observational::estimate_observational_exposure", "estimate_observational_network_exposure_matches_the_independent_reference";
    SurvivalIpcw => "raw_native.randomized_survival_ipcw", "antecedent-stats::survival::randomized_survival_ipcw_summary::survival", "randomized_survival_ipcw_matches_the_independent_reference";
    CumulativeIncidenceIpcw => "raw_native.randomized_cumulative_incidence_ipcw", "antecedent-stats::survival::randomized_survival_ipcw_summary::cumulative_incidence", "randomized_cumulative_incidence_ipcw_matches_the_independent_reference";
    BinaryPolicyDr => "raw_native.evaluate_binary_policy_doubly_robust", "antecedent-estimate::policy_value::evaluate_policy_value_scores", "evaluate_binary_policy_doubly_robust_matches_the_independent_reference";
    RegimeValue => "raw_native.evaluate_longitudinal_regime_value", "antecedent-stats::longitudinal_regime::evaluate_regime_value", "evaluate_longitudinal_regime_value_matches_the_independent_reference";
    SequentialGFormula => "raw_native.evaluate_sequential_gformula", "antecedent-stats::longitudinal_regime::evaluate_g_formula_value", "evaluate_sequential_gformula_matches_the_independent_reference";
    SequentialDr => "raw_native.evaluate_sequential_doubly_robust", "antecedent-stats::longitudinal_regime::evaluate_sequential_dr_value", "evaluate_sequential_doubly_robust_matches_the_independent_reference";
    Switchback => "raw_native.estimate_switchback_effect", "antecedent-estimate::switchback::switchback_itt", "estimate_switchback_effect_matches_the_independent_reference";
    Cuped => "raw_native.estimate_cuped_effect", "antecedent-estimate::randomized_scores::cuped_ht_effect", "estimate_cuped_effect_matches_the_independent_reference";
    Ancova => "raw_native.estimate_ancova_effect", "antecedent-estimate::ancova::fit_ancova", "estimate_ancova_effect_matches_the_independent_reference";
    ExactBernoulliTest => "raw_native.exact_randomization_test", "antecedent-estimate::randomized_scores::bernoulli_exact_randomization_test", "exact_randomization_test_matches_the_independent_reference";
}

impl RawNativeProduct {
    fn begin(self, ctx: Option<&ExecutionContext>) -> Result<RawNativePublication, NotSupported> {
        let id = self.record_id();
        let publication = begin_publication(ctx, &SupportKey::Unit(UnitId::new(id)), id)?;
        Ok(RawNativePublication { id, publication })
    }
}

struct RawNativePublication {
    id: &'static str,
    publication: UnitPublication,
}

impl RawNativePublication {
    fn finish<T>(self, value: T) -> RawNativeResult<T> {
        let decision = self.publication.decision();
        let interval = antecedent_io_core::calibration::NO_INTERVAL_REPORTED;
        let supported = decision.status == CellStatus::Supported;
        let evidence = RawNativeEvidence {
            id: self.id,
            supported,
            // A development build supports a unit on its admitted compile recipe; what a
            // release build would still lack is its would-refuse entry.
            missing: if supported { Vec::new() } else { decision.missing_evidence.clone() },
            interval,
        };
        self.publication.returned_interval("none");
        (value, evidence)
    }
}

/// Evidence available at the same native return boundary as the numerical product.
#[doc(hidden)]
pub struct RawNativeEvidence {
    /// Exact Rust-owned inventory coordinate.
    pub id: &'static str,
    /// Whether this exact unit has independently earned scientific support.
    pub supported: bool,
    /// The listed missing evidence for this exact unit.
    pub missing: Vec<&'static str>,
    /// Interval calibration, separately from the point or decision assay.
    pub interval: &'static str,
}

impl RawNativeEvidence {
    /// Standing of a direct result whose native producer stamped no evidence: no interval
    /// reported, the performance assay owed, and the independent known truth missing.
    #[must_use]
    pub fn unpublished_standing() -> (&'static str, &'static str, Vec<&'static str>) {
        (
            antecedent_io_core::calibration::NO_INTERVAL_REPORTED,
            PerformanceEvidence::Owed.as_str(),
            vec!["independent_known_truth"],
        )
    }

    /// Standing of the point or decision assay.
    #[must_use]
    pub fn performance(&self) -> PerformanceEvidence {
        match unit_performance_evidence(&UnitRef::Capability(UnitId::new(self.id))) {
            PerformanceEvidence::NotApplicable => PerformanceEvidence::Owed,
            state => state,
        }
    }

    /// Currency of each identified assay of this concrete native product.
    #[must_use]
    pub fn assays(
        &self,
    ) -> Option<&'static std::collections::BTreeMap<String, PerformanceEvidence>> {
        antecedent_io_core::unit_calibration::performance_assays("capability", self.id)
    }
}

/// Numerical product together with the evidence stamped at its native return.
pub type RawNativeResult<T> = (T, RawNativeEvidence);

/// A failure while admitting or evaluating a raw native product.
#[derive(Debug)]
pub enum RawNativeError<E> {
    /// The Rust scientific support gate refused execution.
    Support(NotSupported),
    /// The admitted operation failed to compute an answer.
    Evaluation(E),
}

impl<E> From<E> for RawNativeError<E> {
    fn from(error: E) -> Self {
        Self::Evaluation(error)
    }
}

/// Repeated cross-section difference in differences.
pub fn difference_in_differences(
    outcomes: impl ExactSizeIterator<Item = f64>,
    treated: &[bool],
    post: &[bool],
) -> Result<RawNativeResult<f64>, RawNativeError<&'static str>> {
    let publication =
        RawNativeProduct::DifferenceInDifferences.begin(None).map_err(RawNativeError::Support)?;
    if outcomes.len() == 0 || outcomes.len() != treated.len() || outcomes.len() != post.len() {
        return Err("outcome, treated, and post must have equal non-zero length".into());
    }
    let mut cells = FourCellDid::default();
    for ((value, &treated), &post) in outcomes.zip(treated).zip(post) {
        cells.observe(value, treated, post)?;
    }
    Ok(publication.finish(cells.finish()?.effect))
}

/// Group-time ATT points with the never-treated comparison group.
pub fn group_time_att(
    outcomes: &[f64],
    subjects: &[impl AsRef<str>],
    periods: &[i64],
    cohorts: &[i64],
    clusters: &[impl AsRef<str>],
) -> Result<RawNativeResult<Vec<GroupTimeAtt>>, RawNativeError<&'static str>> {
    let publication =
        RawNativeProduct::GroupTimeAtt.begin(None).map_err(RawNativeError::Support)?;
    let effects = antecedent_estimate::staggered_event_study::group_time_att(
        outcomes, subjects, periods, cohorts, clusters,
    )?;
    Ok(publication.finish(effects))
}

/// Randomized exposure contrast under an explicit assignment design.
pub fn estimate_network_interference(
    query: &InterferenceQuery,
    data: &NetworkData,
    assignment: &[bool],
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<RawNativeResult<InterferenceEstimate>, RawNativeError<EstimationError>> {
    let publication =
        RawNativeProduct::NetworkInterference.begin(Some(ctx)).map_err(RawNativeError::Support)?;
    let result = estimate_interference_with_context(query, data, assignment, seed, ctx)?;
    Ok(publication.finish(result))
}

/// One exposure contrast returned by the raw saturation route.
pub struct SaturationPoint {
    /// Exposure-weighted point estimates and conservative variance proxy.
    pub estimate: InterferenceEstimate,
    /// Number of observed units at the baseline exposure.
    pub from_exposed_units: usize,
    /// Number of observed units at the active exposure.
    pub to_exposed_units: usize,
    /// Number of clusters containing baseline-exposed units.
    pub from_exposed_clusters: usize,
    /// Number of clusters containing active-exposed units.
    pub to_exposed_clusters: usize,
}

/// The direct, spillover, and total contrasts under an explicit saturation design.
pub fn estimate_saturation_interference(
    design: &AssignmentDesign,
    exposure: &ExposureMapping,
    outcome: VariableId,
    neighbors: [f64; 3],
    data: &NetworkData,
    assignment: &[bool],
) -> Result<RawNativeResult<[SaturationPoint; 3]>, RawNativeError<EstimationError>> {
    let publication =
        RawNativeProduct::SaturationInterference.begin(None).map_err(RawNativeError::Support)?;
    let [reference, low, high] = neighbors;
    let estimate = |from, to| {
        let query = InterferenceQuery::new(
            design.clone(),
            exposure.clone(),
            InterferenceFunctional::ExposureContrast { outcome, from, to },
        );
        let result =
            antecedent_estimate::estimate_saturation_interference(&query, data, assignment)?;
        Ok::<_, EstimationError>(SaturationPoint {
            estimate: result.estimate,
            from_exposed_units: result.from_exposed_units,
            to_exposed_units: result.to_exposed_units,
            from_exposed_clusters: result.from_exposed_clusters,
            to_exposed_clusters: result.to_exposed_clusters,
        })
    };
    let level = |own, neighbors| ExposureLevel { own, neighbors };
    let direct = estimate(level(0.0, reference), level(1.0, reference))?;
    let spillover = estimate(level(0.0, low), level(0.0, high))?;
    let total = estimate(level(0.0, low), level(1.0, high))?;
    Ok(publication.finish([direct, spillover, total]))
}

/// Observational exposure contrast and support for the raw point route.
pub struct ObservationalExposurePoint {
    /// Horvitz–Thompson contrast.
    pub horvitz_thompson: f64,
    /// Hájek contrast.
    pub hajek: f64,
    /// Cluster sandwich variance for the Horvitz–Thompson contrast.
    pub cluster_robust_variance: f64,
    /// Number of observed units at the baseline exposure.
    pub from_exposed_units: usize,
    /// Number of observed units at the active exposure.
    pub to_exposed_units: usize,
    /// Number of clusters containing baseline-exposed units.
    pub from_exposed_clusters: usize,
    /// Number of clusters containing active-exposed units.
    pub to_exposed_clusters: usize,
    /// Minimum supplied exposure probability.
    pub minimum_exposure_probability: f64,
    /// Maximum supplied exposure probability.
    pub maximum_exposure_probability: f64,
    /// Number of independent clusters in the declared design.
    pub clusters: usize,
}

/// Weighted observational exposure contrast with supplied propensity scores.
pub fn estimate_observational_network_exposure(
    data: &NetworkData,
    outcome: VariableId,
    spec: &ObservationalExposureSpec<'_>,
) -> Result<RawNativeResult<ObservationalExposurePoint>, RawNativeError<EstimationError>> {
    let publication =
        RawNativeProduct::ObservationalExposure.begin(None).map_err(RawNativeError::Support)?;
    let result = estimate_observational_exposure(data, outcome, spec)?;
    Ok(publication.finish(ObservationalExposurePoint {
        horvitz_thompson: result.horvitz_thompson,
        hajek: result.hajek,
        cluster_robust_variance: result.cluster_robust_variance,
        from_exposed_units: result.from_exposed_units,
        to_exposed_units: result.to_exposed_units,
        from_exposed_clusters: result.from_exposed_clusters,
        to_exposed_clusters: result.to_exposed_clusters,
        minimum_exposure_probability: result.minimum_exposure_probability,
        maximum_exposure_probability: result.maximum_exposure_probability,
        clusters: result.clusters,
    }))
}

/// Arm survival curves and restricted mean survival times under known censoring.
pub fn randomized_survival_ipcw(
    rows: &SurvivalRows<'_>,
    censoring: &KnownCensoring<'_>,
    tau: f64,
) -> Result<RawNativeResult<(RandomizedSurvivalSummary, f64)>, RawNativeError<&'static str>> {
    let publication =
        RawNativeProduct::SurvivalIpcw.begin(None).map_err(RawNativeError::Support)?;
    let result =
        randomized_survival_ipcw_summary(rows, censoring, tau, SurvivalEndpoint::Survival)?;
    Ok(publication.finish(result))
}

/// Arm cumulative-incidence curves for one cause under known censoring.
pub fn randomized_cumulative_incidence_ipcw(
    rows: &SurvivalRows<'_>,
    censoring: &KnownCensoring<'_>,
    tau: f64,
    target_cause: i64,
) -> Result<RawNativeResult<(RandomizedSurvivalSummary, f64)>, RawNativeError<&'static str>> {
    let publication =
        RawNativeProduct::CumulativeIncidenceIpcw.begin(None).map_err(RawNativeError::Support)?;
    let result = randomized_survival_ipcw_summary(
        rows,
        censoring,
        tau,
        SurvivalEndpoint::CumulativeIncidence { target_cause },
    )?;
    Ok(publication.finish(result))
}

/// Binary policy scores and paired contrast under known randomization.
pub fn evaluate_binary_policy_doubly_robust(
    outcome: &[f64],
    design: &BinaryPolicyDesign<'_>,
    mu0: &[f64],
    mu1: &[f64],
) -> Result<RawNativeResult<PolicyValueScores>, RawNativeError<&'static str>> {
    let publication =
        RawNativeProduct::BinaryPolicyDr.begin(None).map_err(RawNativeError::Support)?;
    let result = evaluate_policy_value_scores(outcome, design, mu0, mu1)?;
    Ok(publication.finish(result))
}

/// Horvitz–Thompson point for the prescribed longitudinal regime.
pub fn evaluate_longitudinal_regime_value(
    outcomes: &[f64],
    histories: &SubjectHistories<'_>,
    actions: &[bool],
) -> Result<RawNativeResult<RegimeValueSummary>, RawNativeError<RegimeKernelError>> {
    let publication = RawNativeProduct::RegimeValue.begin(None).map_err(RawNativeError::Support)?;
    let result = evaluate_regime_value(outcomes, histories, actions)?;
    Ok(publication.finish(result))
}

/// Plug-in longitudinal value for supplied conditional period rewards.
pub fn evaluate_sequential_gformula(
    predictions: &[f64],
    actions: &[bool],
    treatment_probability: &[f64],
    censoring_probability: &[f64],
    subjects: usize,
    periods: usize,
    minimum_probability: f64,
) -> Result<RawNativeResult<RegimeValueSummary>, RawNativeError<RegimeKernelError>> {
    let publication =
        RawNativeProduct::SequentialGFormula.begin(None).map_err(RawNativeError::Support)?;
    let result = evaluate_g_formula_value(
        predictions,
        actions,
        treatment_probability,
        censoring_probability,
        subjects,
        periods,
        minimum_probability,
    )?;
    Ok(publication.finish(result))
}

/// Backward-recursive regime value for supplied Q predictions.
pub fn evaluate_sequential_doubly_robust(
    outcomes: &[f64],
    histories: &SubjectHistories<'_>,
    sequential: &SequentialDrInputs<'_>,
) -> Result<RawNativeResult<RegimeValueSummary>, RawNativeError<RegimeKernelError>> {
    let publication =
        RawNativeProduct::SequentialDr.begin(None).map_err(RawNativeError::Support)?;
    let result = evaluate_sequential_dr_value(outcomes, histories, sequential)?;
    Ok(publication.finish(result))
}

/// Switchback point and diagnostics returned by the raw route.
pub struct SwitchbackPoint {
    /// Period-weighted Horvitz–Thompson contrast.
    pub effect: f64,
    /// Standard error from the independent-sequence sandwich variance.
    pub standard_error: f64,
    /// Minimum declared probability of either arm.
    pub minimum_probability: f64,
    /// Number of independent sequences.
    pub sequences: usize,
}

/// Horvitz–Thompson switchback point and sequence sandwich standard error.
pub fn estimate_switchback_effect(
    outcomes: &[f64],
    assignment: &[bool],
    probabilities: &[f64],
    sequence_ids: &[&str],
) -> Result<RawNativeResult<SwitchbackPoint>, RawNativeError<&'static str>> {
    let publication = RawNativeProduct::Switchback.begin(None).map_err(RawNativeError::Support)?;
    let result = switchback_itt(outcomes, assignment, probabilities, sequence_ids)
        .ok_or("switchback requires finite outcomes, valid probabilities, at least two independent sequences, and global support for both arms")?;
    let minimum_probability =
        probabilities.iter().map(|p| p.min(1.0 - p)).fold(f64::INFINITY, f64::min);
    Ok(publication.finish(SwitchbackPoint {
        effect: result.effect,
        standard_error: result.variance.sqrt(),
        minimum_probability,
        sequences: result.sequences,
    }))
}

/// Residualized Horvitz–Thompson contrast with pooled CUPED adjustment.
pub fn estimate_cuped_effect(
    outcome: &[f64],
    covariate: &[f64],
    assignment: &[bool],
    propensity: &[f64],
) -> Result<RawNativeResult<CupedHtEffect>, RawNativeError<&'static str>> {
    let publication = RawNativeProduct::Cuped.begin(None).map_err(RawNativeError::Support)?;
    let result = cuped_ht_effect(outcome, covariate, assignment, propensity)?;
    Ok(publication.finish(result))
}

/// OLS baseline covariate adjustment with an HC0 sandwich variance.
pub fn estimate_ancova_effect(
    outcome: &[f64],
    assignment: &[bool],
    covariates: &[&[f64]],
) -> Result<RawNativeResult<AncovaFit>, RawNativeError<&'static str>> {
    let publication = RawNativeProduct::Ancova.begin(None).map_err(RawNativeError::Support)?;
    let result = fit_ancova(outcome, assignment, covariates)?;
    Ok(publication.finish(result))
}

/// Probability-weighted exhaustive Bernoulli sharp-null test.
pub fn exact_randomization_test(
    outcome: &[f64],
    assignment: &[bool],
    propensity: &[f64],
) -> Result<RawNativeResult<BernoulliExactTest>, RawNativeError<&'static str>> {
    let publication =
        RawNativeProduct::ExactBernoulliTest.begin(None).map_err(RawNativeError::Support)?;
    let result = bernoulli_exact_randomization_test(outcome, assignment, propensity)?;
    Ok(publication.finish(result))
}

#[cfg(test)]
mod tests;

#[cfg(all(test, not(feature = "development")))]
#[test]
fn release_requires_earned_raw_support_before_evaluating_inputs() {
    let id = RawNativeProduct::DifferenceInDifferences.record_id();
    let decision = super::unit::decide(&SupportKey::Unit(UnitId::new(id)));
    let result = difference_in_differences([].into_iter(), &[], &[]);
    if decision.status == CellStatus::Supported {
        assert!(matches!(result, Err(RawNativeError::Evaluation(_))));
    } else {
        let Err(RawNativeError::Support(refusal)) = result else {
            panic!("release must refuse an unearned raw Rust producer");
        };
        assert_eq!(refusal.detail, id);
        assert_eq!(refusal.code(), "not_supported");
        assert!(!refusal.missing.is_empty());
    }
}

// What each raw native product states; its capability unit's claim is composed from it.

crate::support::statement! {
    operation: RawNativeProduct::DifferenceInDifferences,
    states: "Estimand: The value antecedent-estimate::four_cell_did::FourCellDid::finish returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        difference_in_differences calls one Rust operation with no compiled route. A point \
        publication with no interval; the rows and design are taken as supplied, and no study \
        premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::Ancova,
    states: "Estimand: The value antecedent-estimate::ancova::fit_ancova returns for the supplied \
        rows. Scope: A raw native publication: the Python function estimate_ancova_effect calls \
        one Rust operation with no compiled route. A point publication with no interval; the rows \
        and design are taken as supplied, and no study premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::Cuped,
    states: "Estimand: The value antecedent-estimate::randomized_scores::cuped_ht_effect returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        estimate_cuped_effect calls one Rust operation with no compiled route. A point \
        publication with no interval; the rows and design are taken as supplied, and no study \
        premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::NetworkInterference,
    states: "Estimand: The value \
        antecedent-estimate::interference::estimate_interference_with_context returns for the \
        supplied rows. Scope: A raw native publication: the Python function \
        estimate_network_interference calls one Rust operation with no compiled route. A point \
        publication with no interval; the rows and design are taken as supplied, and no study \
        premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::ObservationalExposure,
    states: "Estimand: The value \
        antecedent-estimate::interference_observational::estimate_observational_exposure returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        estimate_observational_network_exposure calls one Rust operation with no compiled route. \
        A point publication with no interval; the rows and design are taken as supplied, and no \
        study premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::SaturationInterference,
    states: "Estimand: The value \
        antecedent-estimate::interference_saturation::estimate_saturation_interference returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        estimate_saturation_interference calls one Rust operation with no compiled route. A point \
        publication with no interval; the rows and design are taken as supplied, and no study \
        premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::Switchback,
    states: "Estimand: The value antecedent-estimate::switchback::switchback_itt returns for the \
        supplied rows. Scope: A raw native publication: the Python function \
        estimate_switchback_effect calls one Rust operation with no compiled route. A point \
        publication with no interval; the rows and design are taken as supplied, and no study \
        premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::BinaryPolicyDr,
    states: "Estimand: The value antecedent-estimate::policy_value::evaluate_policy_value_scores \
        returns for the supplied rows. Scope: A raw native publication: the Python function \
        evaluate_binary_policy_doubly_robust calls one Rust operation with no compiled route. A \
        point publication with no interval; the rows and design are taken as supplied, and no \
        study premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::RegimeValue,
    states: "Estimand: The value \
        antecedent-stats::longitudinal_regime::evaluate_regime_value returns for \
        the supplied rows. Scope: A raw native publication: the Python function \
        evaluate_longitudinal_regime_value calls one Rust operation, and a compiled route that \
        runs the same kernel publishes its point-only result under this unit. A point publication \
        with no interval; the rows and design are taken as supplied, and no study premise is \
        checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::SequentialDr,
    states: "Estimand: The value \
        antecedent-stats::longitudinal_regime::evaluate_sequential_dr_value returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        evaluate_sequential_doubly_robust calls one Rust operation, and a compiled route that runs \
        the same kernel publishes its point-only result under this unit. A point publication with \
        no interval; the rows and design are taken as supplied, and no study premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::SequentialGFormula,
    states: "Estimand: The value \
        antecedent-stats::longitudinal_regime::evaluate_g_formula_value returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        evaluate_sequential_gformula calls one Rust operation, and a compiled route that runs the \
        same kernel publishes its point-only result under this unit. A point publication with no \
        interval; the rows and design are taken as supplied, and no study premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::ExactBernoulliTest,
    states: "Estimand: The value \
        antecedent-estimate::randomized_scores::bernoulli_exact_randomization_test returns for \
        the supplied rows. Scope: A raw native publication: the Python function \
        exact_randomization_test calls one Rust operation with no compiled route. A point \
        publication with no interval; the rows and design are taken as supplied, and no study \
        premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::GroupTimeAtt,
    states: "Estimand: The value antecedent-estimate::staggered_event_study::group_time_att \
        returns for the supplied rows. Scope: A raw native publication: the Python function \
        group_time_att calls one Rust operation with no compiled route. A point publication with \
        no interval; the rows and design are taken as supplied, and no study premise is checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::CumulativeIncidenceIpcw,
    states: "Estimand: The value \
        antecedent-stats::survival::randomized_survival_ipcw_summary::cumulative_incidence returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        randomized_cumulative_incidence_ipcw calls one Rust operation, and a compiled route that \
        runs the same kernel publishes its point-only result under this unit. A point publication \
        with no interval; the rows and design are taken as supplied, and no study premise is \
        checked.",
}

crate::support::statement! {
    operation: RawNativeProduct::SurvivalIpcw,
    states: "Estimand: The value \
        antecedent-stats::survival::randomized_survival_ipcw_summary::survival returns \
        for the supplied rows. Scope: A raw native publication: the Python function \
        randomized_survival_ipcw calls one Rust operation, and a compiled route that runs the same \
        kernel publishes its point-only result under this unit. A point publication with no \
        interval; the rows and design are taken as supplied, and no study premise is checked.",
}
