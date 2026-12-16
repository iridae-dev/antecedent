//! Observational contrasts between levels of a multi-level treatment, with the population the
//! contrast speaks for declared and reported.
//!
//! A treatment with three or more levels has no single average effect, so the caller chooses
//! the semantics and it is never inferred:
//!
//! * `pairwise_subpopulation` contrasts two declared levels on the rows at one of the two; rows
//!   at other levels are excluded and counted, and the result states that population.
//! * `full_population` standardizes every declared level over all complete-case rows with a
//!   cross-fitted multinomial-logit generalized propensity and per-level outcome regressions, so
//!   any two levels contrast over the same population. Every row must be at a declared level.
//!
//! No graph is identified or checked: the caller owns that the declared adjustment columns are
//! a valid adjustment set. The point estimate and the influence-function standard error are
//! always reported. The 95% normal interval `effect ± z · se_analytic` is always reported
//! when the standard error is positive and finite, with the calibration status of the slot: it
//! is `calibrated` when a current attesting coverage record measured this construction (the
//! target, the number of declared levels, the folds and the row count are part of the key),
//! and otherwise `outside_measured_scope`, `measured_below_nominal` or `not_measured`, in
//! which case the standard error is labelled **`not_measured`**. Only the full-population target
//! has a measurement design; the pairwise subpopulation target is reported `not_measured`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::{LevelMean, LevelRows, MultiLevelPopulation, MultiLevelTarget};

use std::sync::Arc;

use antecedent_core::{AssumptionSet, AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{EstimationError, MultiLevelAipw, MultiLevelEstimate};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_io::calibration::{
    CalibrationBasisWire, CalibrationKeyWire, CalibrationScopeWire, capability_interval_slot,
};
use antecedent_io_core::contract_section::CalibrationSlotWire;
use serde::{Deserialize, Serialize};

use crate::error::CausalError;

/// Calibration standing of the reported standard error while no coverage record governs it:
/// the state of the generalized-propensity unit.
#[deprecated(since = "3.1.0", note = "use measurement()")]
#[must_use]
pub fn multi_level_treatment_calibration() -> &'static str {
    calibration_label()
}

fn calibration_label() -> &'static str {
    crate::support::capability_calibration("design_based.generalized_propensity_aipw")
}
/// Calibration standing once a current attesting coverage record governs the interval.
pub const MULTI_LEVEL_TREATMENT_CALIBRATED: &str = "calibrated";
/// Interval status when a governing coverage record measured the construction at this scope.
pub const MULTI_LEVEL_INTERVAL_CALIBRATED: &str = "calibrated";
/// Interval status when no record measured this construction (also the default of an absent status).
pub const MULTI_LEVEL_INTERVAL_NOT_MEASURED: &str = "not_measured";
/// Reason when the contrast has no positive finite standard error to build an interval from.
pub const MULTI_LEVEL_NO_STANDARD_ERROR: &str = "no_positive_standard_error";

/// How the adjustment set behind every report was established: the caller declared it and no
/// graph was checked, so the contrast is not a graph-identified effect.
pub const MULTI_LEVEL_ADJUSTMENT_BASIS: &str = "declared";
/// Estimand tag of the declared adjustment; the adjustment-shaped estimators accept it, and it
/// never claims a back-door check.
const DECLARED_ADJUSTMENT_METHOD: &str = "generalized.adjustment.declared";

/// Query axis of the multi-level contrast coverage records.
pub const MULTI_LEVEL_QUERY: &str = "MultiLevelContrast";
/// Estimator label of the cross-fitted multinomial generalized-propensity AIPW.
pub const MULTI_LEVEL_ESTIMATOR: &str = "propensity.generalized_aipw";
/// Standard-error kind: the plug-in iid influence-function variance of the cross-fitted scores.
pub const MULTI_LEVEL_SE_KIND: &str = "influence";

/// Which population semantics a request asks for.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiLevelTargetWire {
    /// The two declared levels on the rows at one of them.
    PairwiseSubpopulation,
    /// All declared levels standardized over all complete-case rows.
    FullPopulation,
}

/// The declared contrast and semantics.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MultiLevelSpecWire {
    /// Population semantics.
    pub target: MultiLevelTargetWire,
    /// Level of the minuend arm.
    pub active: f64,
    /// Level of the subtrahend arm.
    pub control: f64,
    /// The declared level set (required for `full_population`, ignored otherwise).
    #[serde(default)]
    pub levels: Option<Vec<f64>>,
    /// Cross-fit folds of the full-population fit; `None` uses the library default.
    #[serde(default)]
    pub folds: Option<usize>,
    /// Seed of the cross-fit fold plan. `evaluate` runs under the caller's context and its
    /// seed; bindings that build the context from this declaration use this value.
    #[serde(default)]
    pub seed: u64,
}

/// One named adjustment column.
#[derive(Clone, Debug, PartialEq)]
pub struct AdjustmentColumn {
    /// Column name.
    pub name: String,
    /// Values, one per row; `NaN` is a missing cell.
    pub values: Vec<f64>,
}

/// A multi-level contrast request.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiLevelTreatmentRequest {
    /// Outcome, one value per row.
    pub outcome: Vec<f64>,
    /// Observed treatment level, one value per row.
    pub treatment: Vec<f64>,
    /// Declared adjustment columns.
    pub adjustment: Vec<AdjustmentColumn>,
    /// Contrast and semantics.
    pub spec: MultiLevelSpecWire,
}

/// Rows at one level, on the wire.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct LevelRowsWire {
    /// Treatment level.
    pub level: f64,
    /// Complete-case rows at it.
    pub rows: u64,
}

/// A standardized level mean, on the wire.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct LevelMeanWire {
    /// Treatment level.
    pub level: f64,
    /// Cross-fitted AIPW mean outcome of the level over the full population.
    pub mean: f64,
    /// Influence-function standard error of the mean.
    pub se: f64,
    /// Smallest out-of-fold generalized propensity of the level.
    pub propensity_min: f64,
    /// Largest out-of-fold generalized propensity of the level.
    pub propensity_max: f64,
}

/// The published 95% interval of the contrast, bound to its governing coverage record.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct MultiLevelIntervalWire {
    /// Lower end, `effect - z · se_analytic`.
    pub lower: f64,
    /// Upper end, `effect + z · se_analytic`.
    pub upper: f64,
    /// Nominal level.
    pub level: f64,
    /// Identity of the governing coverage record, when one matched.
    #[serde(default)]
    pub coverage_record: Option<String>,
}

fn interval_status_default() -> String {
    MULTI_LEVEL_INTERVAL_NOT_MEASURED.into()
}

/// The self-describing result.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct MultiLevelReportWire {
    /// Semantics the estimate was computed under.
    pub target: String,
    /// Population the contrast is an average over.
    pub target_population: String,
    /// Active level.
    pub active: f64,
    /// Control level.
    pub control: f64,
    /// Active-minus-control contrast.
    pub effect: f64,
    /// Influence-function (analytic) standard error of the contrast.
    pub se_analytic: f64,
    /// Rows the estimate was computed on.
    pub n_obs: u64,
    /// Complete-case rows at each declared level.
    pub rows_by_level: Vec<LevelRowsWire>,
    /// Complete-case rows at no declared level that the target excluded.
    pub excluded_rows: u64,
    /// Standardized mean per declared level (full-population target only).
    pub level_means: Vec<LevelMeanWire>,
    /// Calibration standing of the standard error: `calibrated` when a coverage record governs
    /// the interval, `not_measured` otherwise.
    pub calibration: String,
    /// The 95% interval `effect ± z · se_analytic`; present whenever the standard error is
    /// positive and finite, annotated by `interval_status`.
    #[serde(default)]
    pub interval: Option<MultiLevelIntervalWire>,
    /// The calibration status of the interval: `calibrated`, `outside_measured_scope`,
    /// `measured_below_nominal` or `not_measured`.
    #[serde(default = "interval_status_default")]
    pub interval_status: String,
    /// Why the interval is not calibrated (the matcher's reason code), or that it has no
    /// positive standard error.
    #[serde(default)]
    pub interval_reason: Option<String>,
    /// How the adjustment set was established: `declared` (the caller's columns, no
    /// graph check), so the contrast is not reported as identified.
    #[serde(default = "adjustment_basis_default")]
    pub adjustment_basis: String,
}

fn adjustment_basis_default() -> String {
    MULTI_LEVEL_ADJUSTMENT_BASIS.into()
}

/// Calibration match key and scope of the interval a request would publish.
///
/// `levels` is the size of the declared level set (full-population target) and `folds` the
/// cross-fit fold count; both change the construction, so a record binds only the values it
/// measured. The measurement design builds the same key.
#[must_use]
pub fn multi_level_interval_basis(
    target: MultiLevelTargetWire,
    levels: usize,
    folds: usize,
    row_count: u64,
) -> CalibrationBasisWire {
    let functional = match target {
        MultiLevelTargetWire::FullPopulation => {
            format!("multi_level.full_population.contrast;levels={levels};folds={folds}")
        }
        MultiLevelTargetWire::PairwiseSubpopulation => {
            "multi_level.pairwise_subpopulation.contrast".to_owned()
        }
    };
    CalibrationBasisWire {
        key: CalibrationKeyWire {
            validation: "not_applicable".into(),
            query: MULTI_LEVEL_QUERY.to_owned(),
            graph_class: "NotApplicable".to_owned(),
            structure: "fixed".to_owned(),
            modality: "tabular".to_owned(),
            inference: "Frequentist".to_owned(),
            estimator: MULTI_LEVEL_ESTIMATOR.to_owned(),
            interval_method: antecedent_core::IntervalMethod::AnalyticSe.as_str().to_owned(),
            se_kind: MULTI_LEVEL_SE_KIND.to_owned(),
            dependence: "iid".to_owned(),
            posterior: String::new(),
            functional,
            level: crate::result::REPORTED_SE_INTERVAL_LEVEL,
            identification: "point".to_owned(),
        },
        scope: CalibrationScopeWire {
            row_count,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
    }
}

/// Multi-level observational contrasts.
pub struct MultiLevelTreatment;

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedMultiLevelTreatment {
    request: MultiLevelTreatmentRequest,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedMultiLevelTreatment {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`MultiLevelTreatment::evaluate`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<MultiLevelReportWire, CausalError> {
        MultiLevelTreatment::run_request(&self.request, ctx, Some(&self.family))
    }
}

impl MultiLevelTreatment {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: MultiLevelTreatmentRequest,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedMultiLevelTreatment, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            crate::planner::lowered::ProgramCell::GeneralizedPropensityAipw,
            "MultiLevelTreatment::evaluate",
            evaluate_question(&request),
        )?;
        Ok(PreparedMultiLevelTreatment { request, family })
    }

    /// What the measurement records say about the products of the generalized-propensity AIPW
    /// unit the contrast is published under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement() -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DESIGN_BASED_GENERALIZED_PROPENSITY_AIPW,
        )
    }

    /// Estimate the declared contrast under the caller's `ctx`.
    ///
    /// This is a specialized checked path outside the central compiler. It checks the columns,
    /// the declared levels, the population semantics and overlap, and refuses on sparse
    /// levels. It does not check the adjustment columns against a graph: they are the caller's
    /// declared adjustment, and the report says so in `adjustment_basis`. The cross-fit
    /// seed, cancellation and admission pool are `ctx`'s.
    ///
    /// # Errors
    /// `invalid_argument` for malformed columns or levels; `treatment_level_undeclared` for a full-population
    /// row at an undeclared level; `arm_not_populated` for an empty or too sparse level; and the
    /// estimator's overlap, GLM and regression refusals.
    pub fn evaluate(
        request: &MultiLevelTreatmentRequest,
        ctx: &ExecutionContext,
    ) -> Result<MultiLevelReportWire, CausalError> {
        Self::run_request(request, ctx, None)
    }

    fn run_request(
        request: &MultiLevelTreatmentRequest,
        ctx: &ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<MultiLevelReportWire, CausalError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => crate::analysis::supplied_terminal::enter_family(
                ctx,
                crate::planner::lowered::ProgramCell::GeneralizedPropensityAipw,
                "MultiLevelTreatment::evaluate",
                evaluate_question(request),
            ),
        }?;
        let report = Self::evaluate_retained(request, &scoped)?;
        if report.interval.is_some() {
            publication.returned_interval("analytic_se");
        } else {
            publication.returned();
        }
        Ok(report)
    }

    fn evaluate_retained(
        request: &MultiLevelTreatmentRequest,
        ctx: &ExecutionContext,
    ) -> Result<MultiLevelReportWire, CausalError> {
        let invalid = |detail: &str, message: &str| {
            CausalError::Estimate(EstimationError::refused_detail(
                antecedent_core::reason_code!("invalid_argument"),
                detail,
                message,
            ))
        };
        let rows = request.outcome.len();
        if rows == 0 || request.treatment.len() != rows {
            return Err(invalid(
                antecedent_core::reason_details::treatment_levels::INVALID_DATA,
                "outcome and treatment must be non-empty and of equal length",
            ));
        }
        let columns = request.adjustment.iter();
        if columns.clone().any(|c| c.values.len() != rows)
            || request.treatment.iter().chain(&request.outcome).any(|v| v.is_infinite())
            || columns.flat_map(|c| &c.values).any(|v| v.is_infinite())
        {
            return Err(invalid(
                antecedent_core::reason_details::treatment_levels::INVALID_DATA,
                "adjustment columns must match the rows and no value may be infinite",
            ));
        }
        let mut names: Vec<&str> = request.adjustment.iter().map(|c| c.name.as_str()).collect();
        names.sort_unstable();
        if names.iter().any(|n| n.is_empty() || matches!(*n, "treatment" | "outcome"))
            || names.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(invalid(
                antecedent_core::reason_details::treatment_levels::INVALID_DATA,
                "adjustment names must be distinct, non-empty and not 'treatment' or 'outcome'",
            ));
        }
        let table = TabularData::from_f64_columns(
            [("treatment", request.treatment.as_slice()), ("outcome", request.outcome.as_slice())]
                .into_iter()
                .chain(request.adjustment.iter().map(|c| (c.name.as_str(), c.values.as_slice()))),
        )
        .map_err(EstimationError::from)?;
        let adjustment: Vec<VariableId> = (0..request.adjustment.len())
            .map(|j| VariableId::from_raw(2 + u32::try_from(j).unwrap_or(u32::MAX)))
            .collect();
        let estimand = IdentifiedEstimand::backdoor(
            DECLARED_ADJUSTMENT_METHOD,
            Arc::from(adjustment),
            ExprId::from_raw(0),
        );
        let spec = &request.spec;
        let query = AverageEffectQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            spec.control,
            spec.active,
        );
        let estimator = match spec.target {
            MultiLevelTargetWire::PairwiseSubpopulation => MultiLevelAipw::pairwise_subpopulation(),
            MultiLevelTargetWire::FullPopulation => {
                let levels = spec.levels.clone().ok_or_else(|| {
                    invalid(
                        antecedent_core::reason_details::treatment_levels::LEVELS_MISSING,
                        "the full-population target declares its levels",
                    )
                })?;
                MultiLevelAipw::full_population(levels)
            }
        };
        let estimator = match spec.folds {
            Some(folds) => estimator.with_folds(folds),
            None => estimator,
        };
        let estimate = estimator
            .fit(&table, &estimand, &query, ctx, AssumptionSet::new())
            .map_err(CausalError::from)?;
        Ok(report(&estimate, spec, estimator.folds))
    }
}

/// The 95% normal interval `effect ± z · se` at the reported level, when the standard error is
/// positive and finite.
///
/// The one construction a coverage record measures: the publishing path and the measurement
/// design both form the interval here, so a record describes exactly what is published.
#[must_use]
pub fn multi_level_normal_interval(effect: f64, se: f64) -> Option<(f64, f64)> {
    (effect.is_finite() && se.is_finite() && se > 0.0).then(|| {
        let half = crate::result::reported_se_interval_z() * se;
        (effect - half, effect + half)
    })
}

/// The interval, its status and the withholding reason of one estimate.
fn publish_interval(
    estimate: &MultiLevelEstimate,
    spec: &MultiLevelSpecWire,
    folds: usize,
    n_obs: u64,
) -> (Option<MultiLevelIntervalWire>, &'static str, Option<String>) {
    let levels = spec.levels.as_ref().map_or(0, Vec::len);
    let slot = capability_interval_slot(
        "design_based.generalized_propensity_aipw",
        &multi_level_interval_basis(spec.target, levels, folds, n_obs),
    );
    let interval = multi_level_normal_interval(estimate.effect.ate, estimate.effect.se_analytic());
    published_interval(slot, interval)
}

/// The published interval, its status and the withholding reason, given the slot of the
/// route's construction and the interval the estimate determines.
fn published_interval(
    slot: CalibrationSlotWire,
    interval: Option<(f64, f64)>,
) -> (Option<MultiLevelIntervalWire>, &'static str, Option<String>) {
    let status = slot.status.as_str();
    match interval {
        Some((lower, upper)) if lower.is_finite() && upper.is_finite() && lower <= upper => {
            let level = crate::result::REPORTED_SE_INTERVAL_LEVEL;
            let wire = MultiLevelIntervalWire {
                lower,
                upper,
                level,
                coverage_record: slot.record_id.clone(),
            };
            let reason = if slot.status == "calibrated" { None } else { slot.reason };
            (Some(wire), status, reason)
        }
        // No finite interval is published, so no record can calibrate it: the status is
        // not_measured whatever record matches the construction. A non-finite or
        // inverted pair is not an interval.
        _ => (None, MULTI_LEVEL_INTERVAL_NOT_MEASURED, Some(MULTI_LEVEL_NO_STANDARD_ERROR.into())),
    }
}

fn report(
    estimate: &MultiLevelEstimate,
    spec: &MultiLevelSpecWire,
    folds: usize,
) -> MultiLevelReportWire {
    let n_obs = estimate.effect.provenance.n_obs.unwrap_or(0);
    let (interval, interval_status, interval_reason) =
        publish_interval(estimate, spec, folds, n_obs);
    MultiLevelReportWire {
        target: estimate.target.as_str().into(),
        target_population: estimate.target_population.as_str().into(),
        active: spec.active,
        control: spec.control,
        effect: estimate.effect.ate,
        se_analytic: estimate.effect.se_analytic(),
        n_obs,
        rows_by_level: estimate
            .rows_by_level
            .iter()
            .map(|r| LevelRowsWire { level: r.level, rows: r.rows })
            .collect(),
        excluded_rows: estimate.excluded_rows,
        level_means: estimate
            .level_means
            .iter()
            .map(|m| LevelMeanWire {
                level: m.level,
                mean: m.mean,
                se: m.se,
                propensity_min: m.propensity_range.0,
                propensity_max: m.propensity_range.1,
            })
            .collect(),
        calibration: if interval_status == MULTI_LEVEL_INTERVAL_CALIBRATED {
            MULTI_LEVEL_TREATMENT_CALIBRATED
        } else {
            calibration_label()
        }
        .into(),
        interval,
        interval_status: interval_status.into(),
        interval_reason,
        adjustment_basis: MULTI_LEVEL_ADJUSTMENT_BASIS.into(),
    }
}

/// A request, as the identity of a question: its outcome and treatment columns, every
/// adjustment column by name and values, and the design by its wire encoding.
struct RequestIdentity<'a>(&'a MultiLevelTreatmentRequest);

impl crate::analysis::supplied_identity::Canonical for RequestIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        use crate::analysis::supplied_identity::Wire;
        let request = self.0;
        out.reals(&request.outcome).reals(&request.treatment);
        out.word(request.adjustment.len() as u64);
        for column in &request.adjustment {
            out.text(&column.name).reals(&column.values);
        }
        Wire(&request.spec).encode(out);
    }
}

fn evaluate_question(request: &MultiLevelTreatmentRequest) -> [u8; 32] {
    let mut declaration = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.estimate.generalized_propensity_aipw.v2",
    );
    declaration.field("request", &RequestIdentity(request));
    declaration.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(outcome: f64) -> MultiLevelTreatmentRequest {
        MultiLevelTreatmentRequest {
            outcome: vec![outcome, 2.0],
            treatment: vec![0.0, 1.0],
            adjustment: vec![AdjustmentColumn { name: "z".into(), values: vec![0.5, 0.7] }],
            spec: MultiLevelSpecWire {
                target: MultiLevelTargetWire::PairwiseSubpopulation,
                active: 1.0,
                control: 0.0,
                levels: None,
                folds: None,
                seed: 0,
            },
        }
    }

    #[test]
    fn fa7_multilevel_row_coordinates() {
        let cases: Vec<_> = (0_u8..16).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut r = request(1.0);
                r.adjustment.push(AdjustmentColumn { name: "b".into(), values: vec![0.2, 0.4] });
                if mask & 1 != 0 {
                    r.outcome.reverse();
                }
                if mask & 2 != 0 {
                    r.treatment.reverse();
                }
                if mask & 4 != 0 {
                    r.adjustment[0].values.reverse();
                }
                if mask & 8 != 0 {
                    r.adjustment.reverse();
                }
                Some(evaluate_question(&r))
            },
        );
    }

    #[test]
    fn the_evaluation_question_binds_every_column() {
        assert_eq!(evaluate_question(&request(1.0)), evaluate_question(&request(1.0)));
        assert_ne!(evaluate_question(&request(1.0)), evaluate_question(&request(1.5)));
        let mut other = request(1.0);
        other.adjustment[0].values[1] = 0.8;
        assert_ne!(evaluate_question(&request(1.0)), evaluate_question(&other));
    }
}

#[cfg(test)]
mod standing_tests {
    use super::*;
    use antecedent_io_core::calibration::rederive_calibration;
    use antecedent_io_core::contract_section::CalibrationStatus;

    #[test]
    fn published_intervals_follow_real_slot_and_finite_estimate() {
        use antecedent_estimate::{EffectEstimate, OverlapPolicy};
        for target in
            [MultiLevelTargetWire::PairwiseSubpopulation, MultiLevelTargetWire::FullPopulation]
        {
            for levels in [3usize, 4] {
                for folds in [2usize, 5] {
                    for n_obs in [100u64, 3000] {
                        let spec = MultiLevelSpecWire {
                            target,
                            active: 1.0,
                            control: 0.0,
                            levels: Some((0..levels).map(|i| i as f64).collect()),
                            folds: Some(folds),
                            seed: 0,
                        };
                        let basis = multi_level_interval_basis(target, levels, folds, n_obs);
                        let slot = capability_interval_slot(
                            "design_based.generalized_propensity_aipw",
                            &basis,
                        );
                        let (semantics, population) = match target {
                            MultiLevelTargetWire::PairwiseSubpopulation => (
                                MultiLevelTarget::PairwiseSubpopulation,
                                MultiLevelPopulation::RowsAtTheTwoDeclaredLevels,
                            ),
                            MultiLevelTargetWire::FullPopulation => (
                                MultiLevelTarget::FullPopulation {
                                    levels: spec.levels.clone().unwrap().into(),
                                },
                                MultiLevelPopulation::AllCompleteCaseRows,
                            ),
                        };
                        for (effect, se, publish) in [
                            (1.0, 0.5, true),
                            (-2.0, 0.25, true),
                            (f64::MAX, 1.0, true),
                            (1.0, 0.0, false),
                            (1.0, -0.5, false),
                            (f64::NAN, 1.0, false),
                            (1.0, f64::INFINITY, false),
                            (1.0, f64::NAN, false),
                            (f64::MAX * 0.75, f64::MAX * 0.25, false),
                            (f64::MAX, f64::MAX, false),
                            (-f64::MAX, f64::MAX, false),
                        ] {
                            let estimate = MultiLevelEstimate {
                                effect: EffectEstimate::new(
                                    effect,
                                    se,
                                    AssumptionSet::new(),
                                    OverlapPolicy::ExplicitOverride,
                                ),
                                target: semantics.clone(),
                                target_population: population,
                                rows_by_level: vec![],
                                excluded_rows: 0,
                                level_means: vec![],
                            };
                            let (interval, status, reason) =
                                publish_interval(&estimate, &spec, folds, n_obs);
                            assert_eq!(
                                interval.is_some(),
                                publish,
                                "multi_level_interval_publication: target={target:?} levels={levels} folds={folds} rows={n_obs} effect={effect} se={se}"
                            );
                            if publish {
                                let interval = interval.expect("finite interval");
                                let half = crate::result::reported_se_interval_z() * se;
                                assert_eq!(
                                    (interval.lower, interval.upper),
                                    (effect - half, effect + half)
                                );
                                assert_eq!(status, slot.status.as_str());
                                assert_eq!(interval.coverage_record, slot.record_id);
                                assert_eq!(
                                    reason,
                                    if slot.status == CalibrationStatus::Calibrated {
                                        None
                                    } else {
                                        slot.reason.clone()
                                    }
                                );
                                if status == MULTI_LEVEL_INTERVAL_CALIBRATED {
                                    assert!(interval.coverage_record.is_some());
                                }
                            } else {
                                assert!(interval.is_none());
                                assert_eq!(status, MULTI_LEVEL_INTERVAL_NOT_MEASURED);
                                assert_eq!(reason.as_deref(), Some(MULTI_LEVEL_NO_STANDARD_ERROR));
                            }
                        }
                    }
                }
            }
        }
    }

    /// A slot as an attesting record would set it.
    fn calibrated_slot() -> CalibrationSlotWire {
        let mut slot = CalibrationSlotWire::not_measured("fixture");
        slot.status = CalibrationStatus::Calibrated;
        slot.record_id = Some("cov.fixture".into());
        slot.reason = None;
        slot
    }

    #[test]
    fn site_an_estimate_without_an_interval_is_never_calibrated() {
        // Even a slot a record calibrates cannot calibrate an interval that is not published.
        let (interval, status, reason) = published_interval(calibrated_slot(), None);
        assert!(interval.is_none());
        assert_eq!(status, MULTI_LEVEL_INTERVAL_NOT_MEASURED);
        assert_eq!(reason.as_deref(), Some(MULTI_LEVEL_NO_STANDARD_ERROR));
    }

    #[test]
    fn site_a_published_interval_carries_its_slot_and_nothing_more() {
        let (interval, status, reason) = published_interval(calibrated_slot(), Some((0.1, 0.9)));
        assert_eq!(status, MULTI_LEVEL_INTERVAL_CALIBRATED);
        assert_eq!(interval.expect("published").coverage_record.as_deref(), Some("cov.fixture"));
        assert!(reason.is_none());
        let unmeasured = CalibrationSlotWire::not_measured("no_matching_record");
        let (interval, status, reason) = published_interval(unmeasured, Some((0.1, 0.9)));
        assert_eq!(status, MULTI_LEVEL_INTERVAL_NOT_MEASURED);
        assert_eq!(interval.expect("published").coverage_record, None);
        assert_eq!(reason.as_deref(), Some("no_matching_record"));
        // A calibrated record cannot publish a non-finite or inverted pair as an interval.
        for bounds in [Some((f64::NAN, 0.9)), Some((0.9, 0.1))] {
            let (interval, status, reason) = published_interval(calibrated_slot(), bounds);
            assert!(interval.is_none());
            assert_eq!(status, MULTI_LEVEL_INTERVAL_NOT_MEASURED);
            assert_eq!(reason.as_deref(), Some(MULTI_LEVEL_NO_STANDARD_ERROR));
        }
    }

    #[test]
    fn site_the_interval_basis_names_the_route_and_rederives() {
        for (target, levels, folds) in [
            (MultiLevelTargetWire::FullPopulation, 3, 5),
            (MultiLevelTargetWire::PairwiseSubpopulation, 0, 0),
        ] {
            let basis = multi_level_interval_basis(target, levels, folds, 3000);
            assert_eq!(basis.key.query, MULTI_LEVEL_QUERY);
            assert_eq!(basis.key.estimator, MULTI_LEVEL_ESTIMATOR);
            assert_eq!(basis.key.se_kind, MULTI_LEVEL_SE_KIND);
            assert_eq!(basis.key.identification, "point");
            assert_eq!(basis.scope.row_count, 3000);
            // The route sets no status itself: its slot is what a consumer re-derives from
            // the basis it carries, and is calibrated only with a record.
            let slot = antecedent_io::calibration::calibration_slot(&basis);
            assert_eq!(slot.basis.as_ref(), Some(&basis));
            let again = rederive_calibration(&slot);
            assert_eq!(again.status, slot.status);
            assert_eq!(again.record_id, slot.record_id);
            if slot.status == CalibrationStatus::Calibrated {
                assert!(slot.record_id.is_some());
            }
        }
        // The full-population key binds the level and fold counts it was measured at.
        assert_ne!(
            multi_level_interval_basis(MultiLevelTargetWire::FullPopulation, 3, 5, 3000).key,
            multi_level_interval_basis(MultiLevelTargetWire::FullPopulation, 4, 5, 3000).key
        );
    }
}
