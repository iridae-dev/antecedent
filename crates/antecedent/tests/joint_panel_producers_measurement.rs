//! Measurement producers of the joint-panel routes, each scored against a truth written here.
//!
//! The lag-zero reference panel is simulated from a retained generating truth
//! (`joint_panel_fixture::lag_zero_truth`): groups of 48 periods, no carryover and no serial
//! error, `y = c + b_a s(a) + b_b s(b) + b_ab s(a) s(b) + g z + season + u_group + e` with
//! `s(x) = x / (x + 3)`. At dose 4 held on a channel `s(4) = 4/7`, so the terminal interaction
//! contrast of the four worlds is planted: `b_ab s(4)^2 = 24/49`; the group intercept,
//! confounder and season cancel. Each producer repeats the whole procedure on 400 independent
//! panels per grid point (nine, twelve and twenty-four groups).
//!
//! * `JointPanelResponse`, `JointPanelTimeVarying`: the route publishes the fitted point and
//!   requested draws of the worlds' responses, whose stated meaning is a local Gaussian
//!   parameter approximation (`PanelInference::Frequentist`), so the producer scores the
//!   equal-tailed 95% interval of the interaction contrast over the published draws against
//!   the planted value. A replicate without draws is a miss.
//! * `JointPanelImputation`: Rubin's rules over three completed tables of a panel with one
//!   confounder cell in twenty removed; the pooled total covariance of the published response
//!   gives the interaction contrast's `t` interval (Rubin 1987 degrees of freedom).
//! * `JointPanelProgramSearch`: the search publishes values and the programs tied for best
//!   under the fitted law and no interval; the producer scores the decision, whether the
//!   selected program attains the planted maximum of the terminal response curve.
//! * `JointPanelProgramSelection`: a balanced randomized design with constant outcomes per
//!   arm, whose Horvitz-Thompson means are the constants, so the selected program and its
//!   held-out value are read off the arm outcomes.
//! * `JointPanelExperiment`: the weights and response means of the declared Gaussian
//!   likelihood update, written out from their definition over the retained draws.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::float_cmp,
    reason = "small deterministic fixtures keep their exact calculations in one place"
)]

mod common;

#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod fixture;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::joint_panel::selection::{
    PreparedRandomizedSelection, RandomizedCandidateGeneration, RandomizedSelectionPolicy,
};
use antecedent::analysis::joint_panel::*;
use antecedent_contract::bridge::*;
use antecedent_contract::evidence_ledger::*;
use antecedent_core::{ExecutionContext, InferenceSelection, TargetForm, VariableId};
use antecedent_data::{ImputationDomain, ImputationSpec, PanelData, PanelUnit, TimeSeriesData};
use antecedent_design::decision_contract::{
    ProgramObjective, ProgramSearchContract, ProgramSearchSpace, UtilityExpr,
};
use antecedent_design::program_search::{FiniteProgramDomain, ProgramControl};
use antecedent_estimate::joint_design::randomized::{JointRandomizedDesign, JointRandomizedUnit};
use antecedent_estimate::joint_panel::time_varying::{PanelMeanParameter, TemporalPanelSpec};
use antecedent_estimate::joint_panel::{PanelInference, PanelPrior};
use antecedent_estimate::multiple_imputation::PooledVectorEstimate;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_n, grid_seed, map_replicates, n_sim,
    quantile_interval,
};

const LEVEL: f64 = 0.95;
const PRODUCT: &str = "joint_response.interval_readings.values.1";

fn construction(query: &str, inference: &str, unit: &str) -> Construction {
    Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: inference.into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

#[allow(clippy::too_many_arguments, reason = "one exact fixture names its whole record")]
fn exact(
    unit: &'static str,
    test: &'static str,
    label: &'static str,
    query: &str,
    inference: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    assert!(passed, "{test}: {values:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: label, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(PRODUCT);
    tally.bind_validation(
        &construction(query, inference, unit),
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("within_the_reference_tolerance");
}

// ============================================================ the planted lag-zero truth

const DRAW_COUNT: usize = 200;
const DRAW_INTERVAL: &str = "gaussian_draws_percentile";
const RUBIN_INTERVAL: &str = "rubin_t";

fn saturate(dose: f64) -> f64 {
    dose / (dose + fixture::lag_zero_truth().half_saturation)
}

/// Planted terminal response curve of the doses held in the last program period.
fn planted_curve(a: f64, b: f64) -> f64 {
    let truth = fixture::lag_zero_truth();
    let (sa, sb) = (saturate(a), saturate(b));
    truth.coefficients[0] * sa + truth.coefficients[1] * sb + truth.interaction * sa * sb
}

/// Terminal interaction of the four worlds (reference, a, b, joint) at dose 4: planted.
fn planted_interaction() -> f64 {
    planted_curve(4.0, 4.0) - planted_curve(4.0, 0.0) - planted_curve(0.0, 4.0)
        + planted_curve(0.0, 0.0)
}

fn interaction_of(terminal: &[f64]) -> f64 {
    terminal[3] - terminal[1] - terminal[2] + terminal[0]
}

fn terminal_means(point: &[antecedent_estimate::joint_panel::PanelResponse]) -> Vec<f64> {
    point.iter().map(|response| *response.means.last().unwrap()).collect()
}

fn context(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.cache_policy = antecedent_core::execution::CachePolicy::enabled(None);
    ctx
}

/// `SplitMix64` stream and its Box-Muller normals, as the fixture's own generator.
struct Stream(u64);

impl Stream {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// A lag-zero panel of `groups` groups of 48 periods from the retained truth and `seed`.
fn lag_zero_panel(groups: usize, seed: u64) -> PanelData {
    let truth = fixture::lag_zero_truth();
    let mut stream = Stream(seed);
    let units: Vec<_> = (0..groups)
        .map(|group| {
            let intercept = truth.group_sd * stream.normal();
            let dose = |stream: &mut Stream| {
                if stream.uniform() < 0.25 { 0.0 } else { 10.0 * stream.uniform() }
            };
            let a: Vec<f64> = (0..48).map(|_| dose(&mut stream)).collect();
            let b: Vec<f64> = (0..48).map(|_| dose(&mut stream)).collect();
            let z: Vec<f64> = (0..48).map(|_| stream.normal()).collect();
            let season: Vec<f64> = (0..48).map(|t| f64::from(t % 4)).collect();
            let y: Vec<f64> = (0..48)
                .map(|t| {
                    let (sa, sb) = (saturate(a[t]), saturate(b[t]));
                    truth.intercept
                        + truth.coefficients[0] * sa
                        + truth.coefficients[1] * sb
                        + truth.interaction * sa * sb
                        + truth.confounder * z[t]
                        + truth.season_effects[t % 4]
                        + intercept
                        + truth.innovation_sd * stream.normal()
                })
                .collect();
            let series = TimeSeriesData::from_f64_columns(
                ["channel_a", "channel_b", "outcome", "z", "season"]
                    .into_iter()
                    .zip([&a, &b, &y, &z, &season].map(std::vec::Vec::as_slice)),
                604_800_000_000_000,
            )
            .unwrap();
            PanelUnit { unit_id: u32::try_from(group).unwrap(), series }
        })
        .collect();
    PanelData::try_new(Arc::from(units)).unwrap()
}

fn replicate_seed(rep: u64) -> u64 {
    grid_seed(rep.wrapping_mul(0xD1B5_4A32_D192_ED02) ^ 0x2026_1204)
}

fn groups() -> usize {
    grid_n(12)
}

fn interval_construction(query: &str, interval: &str, se_kind: &str, unit: &str) -> Construction {
    Construction {
        interval_method: interval.into(),
        se_kind: se_kind.into(),
        ..construction(query, "Frequentist", unit)
    }
}

fn scope(rows: usize) -> ScopeFacts {
    ScopeFacts {
        row_count: rows as u64,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    }
}

/// The 95% interval of a contrast of the four worlds' terminal responses over a published draw
/// set, or none.
fn draw_interval(result: &JointPanelResult, contrast: fn(&[f64]) -> f64) -> Option<(f64, f64)> {
    let values: Vec<f64> =
        result.draws.iter().flatten().map(|draw| contrast(&terminal_means(draw))).collect();
    quantile_interval(&values, LEVEL)
}

/// Terminal response change of the joint world over the reference world.
fn joint_change_of(terminal: &[f64]) -> f64 {
    terminal[3] - terminal[0]
}

/// Planted joint change at dose 4 on both channels: the response curve there minus its value at
/// no dose; the group intercept, confounder and season cancel.
fn planted_joint_change() -> f64 {
    planted_curve(4.0, 4.0) - planted_curve(0.0, 0.0)
}

/// Score the draw interval of a panel route over independent panels.
fn score_draw_coverage(
    unit: &'static str,
    test: &'static str,
    query: &str,
    temporal: Option<TemporalPanelSpec>,
) {
    score_contrast_draw_coverage(
        unit,
        test,
        query,
        temporal,
        "interaction_contrast",
        interaction_of,
        planted_interaction(),
    );
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
/// Score the draw interval of a contrast of the worlds' terminal responses against its planted
/// value over independent panels.
fn score_contrast_draw_coverage(
    unit: &'static str,
    test: &'static str,
    query: &str,
    temporal: Option<TemporalPanelSpec>,
    label: &'static str,
    contrast: fn(&[f64]) -> f64,
    truth: f64,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "lag_zero_saturating_panel", interval: DRAW_INTERVAL },
        LEVEL,
    )
    .labelled(label)
    .measures("capability", unit)
    .for_product(PRODUCT);
    let construction = interval_construction(query, DRAW_INTERVAL, "local_gaussian_draws", unit);
    let g = groups();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(rep);
        let ctx = context(seed);
        let data = lag_zero_panel(g, seed);
        let mut request =
            fixture::request_lag_zero(&data, PanelInference::Frequentist { draws: DRAW_COUNT });
        if temporal.is_some() {
            // The time-varying compiler requires two observed lags. The
            // synthetic law has no lag effects, so its planted interaction is
            // unchanged when those lag terms are fitted.
            request.lag_order = 2;
            request.target = joint_panel_target(
                data.schema(),
                &request.columns,
                request.lag_order,
                &request.worlds,
                JointPanelFunctional::Interaction {
                    reference: request.worlds[0].world,
                    a_at_reference: request.worlds[1].world,
                    b_at_reference: request.worlds[2].world,
                    joint: request.worlds[3].world,
                },
                InferenceSelection::Frequentist,
            )
            .unwrap_or_else(|error| {
                panic!("{test}: replicate {rep} has an invalid target: {error:?}")
            });
        }
        request.temporal.clone_from(&temporal);
        if temporal.is_some() {
            let prepared =
                Study::prepare_joint_panel(data, request, &ctx).unwrap_or_else(|error| {
                    panic!("{test}: replicate {rep} did not prepare: {error:?}")
                });
            let result = prepared.estimate(&ctx).unwrap_or_else(|error| {
                panic!("{test}: replicate {rep} did not execute: {error:?}")
            });
            Some(draw_interval(&result, contrast).unwrap_or_else(|| {
                panic!("{test}: replicate {rep} returned no interaction interval")
            }))
        } else {
            let result =
                Study::prepare_joint_panel(data, request, &ctx).ok()?.estimate(&ctx).ok()?;
            draw_interval(&result, contrast)
        }
    });
    for interval in runs {
        tally.bind_validation(&construction, scope(g * 48), "not_applicable");
        tally.record(interval, truth);
    }
    tally.assert();
}

// ============================================================ JointPanelResponse

#[doc = "antecedent-measurement-group 2527 grid"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_response joint_response.interval_readings.values.1 cov.joint_panel_response.not_applicable.frequentist.gaussian_draws_percentile.l95.joint_panel_response_draw_interval_covers_the_planted_interaction.v2_validation_not_applicable.interaction_contrast"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_response_draw_interval_covers_the_planted_interaction() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_response");
    score_draw_coverage(
        "joint_panel.joint_panel_response",
        "joint_panel_response_draw_interval_covers_the_planted_interaction",
        "JointPanelResponse",
        None,
    );
}

/// The fitted joint response change (joint world over the reference world, at dose 4 on both
/// channels) is covered by the draw interval at the planted closed-form value, `b_a s(4) +
/// b_b s(4) + b_ab s(4)^2`.
#[doc = "antecedent-measurement-group 2586 grid"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_response joint_response.interval_readings.values.1 cov.joint_panel_response.not_applicable.frequentist.gaussian_draws_percentile.l95.joint_panel_response_draw_interval_covers_the_planted_joint_change.v2_validation_not_applicable.joint_response_change"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_response_draw_interval_covers_the_planted_joint_change() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_response");
    score_contrast_draw_coverage(
        "joint_panel.joint_panel_response",
        "joint_panel_response_draw_interval_covers_the_planted_joint_change",
        "JointPanelResponse",
        None,
        "joint_response_change",
        joint_change_of,
        planted_joint_change(),
    );
}

// ============================================================ JointPanelTimeVarying

#[doc = "antecedent-measurement-group 2528 grid"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_time_varying joint_response.interval_readings.values.1 cov.joint_panel_time_varying.not_applicable.frequentist.gaussian_draws_percentile.l95.joint_panel_time_varying_draw_interval_covers_the_planted_interaction.v2_validation_not_applicable.interaction_contrast"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_time_varying_draw_interval_covers_the_planted_interaction() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_time_varying");
    // The true interaction does not vary, so whichever of no change, a piecewise change or
    // the smooth path the procedure selects, the planted terminal interaction is the target.
    score_draw_coverage(
        "joint_panel.joint_panel_time_varying",
        "joint_panel_time_varying_draw_interval_covers_the_planted_interaction",
        "JointPanelTimeVarying",
        Some(TemporalPanelSpec {
            varying: vec![PanelMeanParameter::Interaction { id: "ab".into() }],
            change_points: vec![12, 24, 36],
            minimum_segment: 4,
            weak_change_gap: 4.0,
            // Two prehistory rows leave 46 fitted follow-up periods.
            smooth_knots: vec![0, 15, 30, 45],
            smoothing: vec![1.0],
            path_prior_sd: 1.0,
        }),
    );
}

// ============================================================ JointPanelImputation

/// The lag-zero panel with every twentieth confounder cell removed.
fn with_missing_confounder(data: &PanelData) -> PanelData {
    use antecedent_data::TableView as _;
    let units: Vec<_> = data
        .units()
        .iter()
        .map(|unit| {
            let mut columns: Vec<Vec<f64>> = [0, 1, 2, 3, 4]
                .into_iter()
                .map(|id| unit.series.float64_cow(VariableId::from_raw(id)).unwrap().to_vec())
                .collect();
            for (t, value) in columns[3].iter_mut().enumerate() {
                if (t + 7 * unit.unit_id as usize) % 20 == 3 {
                    *value = f64::NAN;
                }
            }
            let series = TimeSeriesData::from_f64_columns(
                ["channel_a", "channel_b", "outcome", "z", "season"]
                    .into_iter()
                    .zip(columns.iter().map(Vec::as_slice)),
                604_800_000_000_000,
            )
            .unwrap();
            PanelUnit { unit_id: unit.unit_id, series }
        })
        .collect();
    PanelData::try_new(Arc::from(units)).unwrap()
}

#[doc = "antecedent-measurement-group 2524 grid"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_imputation joint_response.interval_readings.values.1 cov.joint_panel_imputation.not_applicable.frequentist.rubin_t.l95.joint_panel_imputation_rubin_interval_covers_the_planted_interaction.v2_validation_not_applicable.interaction_contrast"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_imputation_rubin_interval_covers_the_planted_interaction() {
    let unit = "joint_panel.joint_panel_imputation";
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_imputation");
    let test = "joint_panel_imputation_rubin_interval_covers_the_planted_interaction";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "lag_zero_saturating_panel", interval: RUBIN_INTERVAL },
        LEVEL,
    )
    .labelled("interaction_contrast")
    .measures("capability", unit)
    .for_product(PRODUCT);
    let construction =
        interval_construction("JointPanelImputation", RUBIN_INTERVAL, "rubin_total", unit);
    let g = groups();
    let domains = [(Arc::<str>::from("confounder"), ImputationDomain::Continuous)];
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(rep);
        let ctx = context(seed);
        let complete = lag_zero_panel(g, seed);
        let request =
            fixture::request_lag_zero(&complete, PanelInference::Frequentist { draws: DRAW_COUNT });
        let incomplete = with_missing_confounder(&complete);
        let spec = ImputationSpec::new().with_imputations(3).with_iterations(2).with_seed(seed);
        let prepared = Study::prepare_joint_panel_imputed_with_domains(
            incomplete, request, spec, &domains, &ctx,
        )
        .unwrap_or_else(|error| panic!("{test}: replicate {rep} did not prepare: {error:?}"));
        let result = prepared
            .estimate(&ctx)
            .unwrap_or_else(|error| panic!("{test}: replicate {rep} did not execute: {error:?}"));
        let PooledVectorEstimate::Rubin(pooled) = &result.pooled else { return None };
        // Coefficients of the interaction contrast on the pooled coordinates: the terminal
        // period of each world, +1 joint, -1 a, -1 b, +1 reference.
        let mut weights = vec![0.0; pooled.dim];
        let mut start = 0;
        for (world, horizon) in result.horizons.iter().enumerate() {
            weights[start + horizon - 1] = [1.0, -1.0, -1.0, 1.0][world];
            start += horizon;
        }
        let quad = |matrix: &[f64]| -> f64 {
            (0..pooled.dim)
                .map(|i| {
                    (0..pooled.dim)
                        .map(|j| weights[i] * matrix[i * pooled.dim + j] * weights[j])
                        .sum::<f64>()
                })
                .sum()
        };
        let estimate: f64 = weights.iter().zip(&pooled.point).map(|(w, q)| w * q).sum();
        let (within, between, total) =
            (quad(&pooled.within), quad(&pooled.between), quad(&pooled.total));
        let m = pooled.imputations as f64;
        let relative = (1.0 + 1.0 / m) * between / within;
        let df =
            if relative > 0.0 { Some((m - 1.0) * (1.0 + 1.0 / relative).powi(2)) } else { None };
        let radius = antecedent_stats::power::student_t_upper_quantile(0.025, df) * total.sqrt();
        Some((estimate - radius, estimate + radius))
    });
    let truth = planted_interaction();
    for interval in runs {
        tally.bind_validation(&construction, scope(g * 48), "not_applicable");
        tally.record(interval, truth);
    }
    tally.assert();
}

// ============================================================ JointPanelProgramSearch

#[doc = "antecedent-measurement-group 2525 grid"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_program_search joint_response.interval_readings.values.1 cov.joint_panel_program_search.not_applicable.frequentist.none.l95.joint_panel_program_search_selects_a_planted_optimum.v2_validation_not_applicable.planted_optimum"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_program_search_selects_a_planted_optimum() {
    let unit = "joint_panel.joint_panel_program_search";
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_program_search");
    let test = "joint_panel_program_search_selects_a_planted_optimum";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "lag_zero_saturating_panel", interval: "none" },
        LEVEL,
    )
    .labelled("planted_optimum")
    .measures("capability", unit)
    .for_product(PRODUCT);
    let construction = construction("JointPanelProgramSearch", "Frequentist", unit);
    let g = groups();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = replicate_seed(rep);
        let ctx = context(seed);
        let data = lag_zero_panel(g, seed);
        let request = fixture::request_lag_zero(&data, PanelInference::Frequentist { draws: 0 });
        let fitted = Study::prepare_joint_panel(data, request, &ctx).ok()?.estimate(&ctx).ok()?;
        let horizon = fitted.request().worlds[0].horizon();
        let channels = fitted.request().columns.channels.len();
        let controls = (0..horizon)
            .flat_map(|offset| {
                fitted.request().columns.channels.iter().map(move |&channel| ProgramControl {
                    variable: channel,
                    offset: i32::try_from(offset).unwrap(),
                    lower: 0.0,
                    upper: 4.0,
                    unit_cost: 0.0,
                })
            })
            .collect();
        let search_request = JointPanelSearchRequest {
            scope: JointPanelScientificScope::ModelConditional,
            functional: JointPanelResponseFunctional::TerminalMean,
            uncertainty: JointPanelSearchUncertainty::PointMeans,
            contract: ProgramSearchContract {
                space: ProgramSearchSpace {
                    id: "panel_response".into(),
                    variables: vec!["response".into()],
                },
                objective: ProgramObjective::ExpectedUtility(UtilityExpr::Input(0)),
                constraints: vec![],
            },
            domain: FiniteProgramDomain { controls, budget: None, restrictions: vec![] },
            utility_units: "response".into(),
            max_candidates: 8,
        };
        let routed = fitted.compile_search(&search_request, &ctx).ok()?.execute(&ctx).ok()?;
        // Each candidate's planted value is the curve at its own terminal doses; the search
        // succeeds when every program it names best attains the planted maximum.
        let planted_value = |controls: &[f64]| {
            let periods = controls.len() / channels;
            planted_curve(
                controls[(periods - 1) * channels],
                controls[(periods - 1) * channels + 1],
            )
        };
        let best_planted = routed
            .result
            .rows
            .iter()
            .map(|row| planted_value(&row.controls))
            .fold(f64::NEG_INFINITY, f64::max);
        let chosen = &routed.result.best;
        Some(
            !chosen.is_empty()
                && chosen.iter().all(|id| {
                    routed
                        .result
                        .rows
                        .iter()
                        .find(|row| &row.id == id)
                        .is_some_and(|row| planted_value(&row.controls) >= best_planted - 1e-9)
                }),
        )
    });
    for success in runs {
        tally.bind_validation(&construction, scope(g * 48), "not_applicable");
        tally.record_performance(&success, success == Some(true));
    }
    tally.assert_performance("selects_a_program_attaining_the_planted_maximum");
}

// ============================================================ JointPanelProgramSelection

#[doc = "antecedent-measurement-group 2526 once"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_program_selection joint_response.interval_readings.values.1 cov.joint_panel_program_selection.not_applicable.frequentist.none.l95.joint_panel_program_selection_matches_the_balanced_hand_values.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_program_selection_matches_the_balanced_hand_values() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_program_selection");
    let ctx = context(20_261_208);
    // Three programs, ten units each in a balanced design with every probability 1/3, so the
    // Horvitz-Thompson mean of an arm is `10 * y * 3 / 30 = y`. Training outcomes 0, 2 and 1
    // select program 1 (the screen keeps programs 1 and 2); the held-out outcomes 0, 3/2 and 1
    // make its held-out value 3/2 under unit benefit and no cost.
    let units = |stage: &str, outcomes: [f64; 3]| {
        (0..30)
            .map(|i| JointRandomizedUnit {
                id: format!("{stage}:{i}"),
                arm: i % 3,
                probabilities: vec![1.0 / 3.0; 3],
                outcome: outcomes[i % 3],
                population_weight: 1.0,
            })
            .collect::<Vec<_>>()
    };
    let prepared = PreparedRandomizedSelection::compile(
        JointRandomizedDesign {
            worlds: vec!["a".into(), "b".into(), "c".into()],
            sampling_unit: "independently sampled randomized cluster".into(),
            population: "common sampling frame".into(),
            consistency: "exact complete program and common outcome measure".into(),
            between_unit_isolation: "no interference across sampled clusters".into(),
        },
        units("train", [0.0, 2.0, 1.0]),
        units("validation", [0.0, 1.5, 1.0]),
        RandomizedSelectionPolicy {
            independent_sampling_frame: "IID clusters from the same predeclared frame".into(),
            utility_units: "outcome units".into(),
            benefit_multiplier: 1.0,
            utility_costs: vec![0.0; 3],
            resource_costs: vec![1.0; 3],
            budget: 2.0,
            generation: RandomizedCandidateGeneration::TrainingScreen { top_k: 2 },
        },
    )
    .unwrap();
    assert_eq!(
        prepared.plan_view().route(),
        antecedent::planner::PlanRoute::JointPanelProgramSelection
    );
    let result = prepared.execute(4, 0.01, &ctx).unwrap();
    let observed = &result.procedure().observed;
    let got = vec![observed.action as f64, observed.heldout.value];
    let passed = observed.action == 1 && (observed.heldout.value - 1.5).abs() <= 1e-12;
    exact(
        "joint_panel.joint_panel_program_selection",
        "joint_panel_program_selection_matches_the_balanced_hand_values",
        "hand_value",
        "JointPanelProgramSelection",
        "Frequentist",
        60,
        &got,
        passed,
    );
}

// ============================================================ JointPanelExperiment

fn cached_context(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(seed)
        .with_admission(antecedent_core::execution::AdmissionPool::fixed(4, u64::MAX));
    ctx.parallelism =
        antecedent_core::Parallelism::bounded(antecedent_core::NonZeroThreadCount::new(4).unwrap());
    ctx.cache_policy = antecedent_core::execution::CachePolicy::enabled(None);
    ctx
}

struct ExperimentFixture {
    update: PanelExperimentUpdate,
    ledger: EvidenceLedger,
    coefficients: Vec<f64>,
}

/// A small panel posterior keeps uncertainty for the update: the standard error of the sample
/// mean is a sixth of the spread of the predicted observations.
fn likelihood_variance(predicted: &[f64], sample_size: u64, sharp: f64) -> f64 {
    if predicted.len() >= 1_000 {
        return sharp;
    }
    let high = predicted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let low = predicted.iter().copied().fold(f64::INFINITY, f64::min);
    sample_size as f64 * ((high - low) / 6.0).powi(2)
}

fn declared_bridge(
    target: &antecedent_contract::ScientificQuantity,
    slope_mean: f64,
    slope_variance: f64,
    covariance: f64,
) -> BridgeContract {
    let mut experiment_quantity = target.clone();
    experiment_quantity.functional_id = "experimental_sample_mean".into();
    let setting = ExposureSetting {
        population_id: target.population_id.clone(),
        time_start: "program_period:23".into(),
        time_end: "program_period:23".into(),
        dose: 1.0,
        dose_units: "declared_joint_program".into(),
        duration: 1.0,
        duration_units: "panel_period".into(),
        exposure_regime: target.regime_id.clone(),
    };
    let bridge = BridgeContract {
        kind: BridgeKind::ParameterInterventionResponse,
        source: BridgeEndpoint {
            quantity: experiment_quantity,
            class: QuantityClass::ModelParameter,
        },
        target: BridgeEndpoint {
            quantity: target.clone(),
            class: QuantityClass::InterventionResponse,
        },
        source_value: ValueKind::Mean,
        target_value: ValueKind::Mean,
        evidence_scope: BridgeScope {
            population_id: target.population_id.clone(),
            regime_id: target.regime_id.clone(),
        },
        mapping: BridgeMapping::Affine { intercept: 0.0, slope: slope_mean },
        assumptions: vec![BridgeAssumption {
            id: "declared_experiment_likelihood".into(),
            kind: AssumptionKind::ParameterInterpretation,
            statement: "The experimental Gaussian mean maps to this exact future joint-response \
                        contrast under frozen modular conditioning"
                .into(),
            evidence: Some("geo_experiment".into()),
        }],
        transport: None,
        mapping_uncertainty: Some(MappingUncertainty {
            id: "paired_mapping".into(),
            intercept_variance: 0.0,
            slope_variance,
            intercept_slope_covariance: 0.0,
        }),
        source_dependence: Some(SourceMappingDependence::SlopeCovariance {
            covariance,
            evidence: "retained_joint_slots".into(),
        }),
        estimand_bridge: Some(EstimandBridge {
            id: "exact_program_translation".into(),
            experiment_id: "geo_experiment".into(),
            experiment: setting.clone(),
            target: setting,
            recency_delta: 0.0,
            recency_units: "panel_period".into(),
            spend_delta: 0.0,
            spend_units: "declared_joint_program".into(),
        }),
    };
    bridge.check_support().unwrap();
    bridge
}

fn fixture_ledger(original: &JointPanelResult) -> (EvidenceLedger, SourceId, SourceId, SourceId) {
    let mut ledger = EvidenceLedger::new();
    let model = ledger
        .add_source(
            SourceDeclaration::new(
                original.dependency_identity().to_hex(),
                SourceKind::FittedModel,
            )
            .with_observations([ObservationId::from_key("panel", b"source")]),
        )
        .unwrap();
    let mapping = ledger
        .add_source(
            SourceDeclaration::new("mapping", SourceKind::FittedModel)
                .with_observations([ObservationId::from_key("mapping", b"source")]),
        )
        .unwrap();
    let experiment = ledger
        .add_source(
            SourceDeclaration::new("geo_experiment", SourceKind::Experiment)
                .with_observations([ObservationId::from_key("geo", b"observed")]),
        )
        .unwrap();
    (ledger, model, mapping, experiment)
}

fn experiment_fixture(original: &JointPanelResult) -> ExperimentFixture {
    let functional = JointPanelResponseFunctional::TerminalMean;
    let prior = original.numerical_project_law_source(&functional).unwrap();
    let width = prior.shape()[1];
    let TargetForm::Contrast(contrast) = original.request().target.form() else {
        panic!("assembled target")
    };
    let mut coefficients = vec![0.0; width];
    for term in contrast.terms() {
        let index =
            original.request().worlds.iter().position(|world| world.world == term.world).unwrap();
        coefficients[index] = term.coefficient;
    }
    let states = prior
        .draws()
        .chunks_exact(width)
        .map(|row| row.iter().zip(&coefficients).map(|(value, weight)| value * weight).sum::<f64>())
        .collect::<Vec<_>>();
    let n = states.len();
    let center = states.iter().sum::<f64>() / n as f64;
    let slopes = (0..n).map(|slot| if slot % 2 == 0 { 0.95 } else { 1.05 }).collect::<Vec<_>>();
    let slope_mean = slopes.iter().sum::<f64>() / n as f64;
    let slope_variance =
        slopes.iter().map(|value| (value - slope_mean).powi(2)).sum::<f64>() / n as f64;
    let covariance = slopes
        .iter()
        .zip(&states)
        .map(|(slope, value)| (slope - slope_mean) * (value - center))
        .sum::<f64>()
        / n as f64;
    let target = original.experiment_quantity(&functional).unwrap();
    let bridge = declared_bridge(&target, slope_mean, slope_variance, covariance);
    let (ledger, model, mapping, experiment) = fixture_ledger(original);
    let predicted =
        states.iter().zip(&slopes).map(|(value, slope)| value / slope).collect::<Vec<_>>();
    let observed = predicted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let observation_variance = likelihood_variance(&predicted, 100, 1e-5);
    let update = PanelExperimentUpdate {
        bridge,
        functional,
        observed_mean: observed,
        observation_variance,
        sample_size: 100,
        modular_policy: PanelExperimentModularPolicy::FrozenJointImportance,
        mapping: PanelExperimentMapping {
            dependency: original.dependency_identity(),
            intercepts: vec![0.0; n],
            slopes,
        },
        evidence: PanelExperimentEvidence { model, prior_origins: vec![], experiment, mapping },
    };
    ExperimentFixture { update, ledger, coefficients }
}

/// The declared modular finite-law update written from its definition, independently of the
/// production conditioning: each retained draw's prior mass times its Gaussian likelihood ratio,
/// normalized, and the response means under those weights. Returns the published weights and
/// means and whether they match.
fn single_component_reference(
    original: &JointPanelResult,
    updated: &PanelExperimentResult,
    fixture: &ExperimentFixture,
) -> (Vec<f64>, bool) {
    let prior = original.numerical_project_law_source(&fixture.update.functional).unwrap();
    let posterior = updated.numerical_law_source(&fixture.ledger).unwrap();
    let width = fixture.coefficients.len();
    let experiment = &fixture.update;
    let variance = experiment.observation_variance / experiment.sample_size as f64;
    let means = prior
        .draws()
        .chunks_exact(width)
        .enumerate()
        .map(|(slot, row)| {
            let target = row.iter().zip(&fixture.coefficients).map(|(v, c)| v * c).sum::<f64>();
            (target - experiment.mapping.intercepts[slot]) / experiment.mapping.slopes[slot]
        })
        .collect::<Vec<_>>();
    let anchor = *means
        .iter()
        .min_by(|a, b| {
            (experiment.observed_mean - **a)
                .abs()
                .total_cmp(&(experiment.observed_mean - **b).abs())
        })
        .unwrap();
    let default_mass = 1.0 / means.len() as f64;
    let unnormalized = means
        .iter()
        .enumerate()
        .map(|(slot, m)| {
            let prior_mass = prior.metadata().weights.as_ref().map_or(default_mass, |w| w[slot]);
            let exponent =
                (m - anchor) * (2.0 * experiment.observed_mean - m - anchor) / (2.0 * variance);
            prior_mass * exponent.exp()
        })
        .collect::<Vec<_>>();
    let normalizer = unnormalized.iter().sum::<f64>();
    let weights = posterior.metadata().weights.clone().unwrap_or_default();
    let mut passed = weights.len() == unnormalized.len();
    for (reference, actual) in unnormalized.iter().zip(&weights) {
        passed &= (reference / normalizer - actual).abs() < 1e-10;
    }
    let (_, updated_means) = updated.response_means(&fixture.ledger).unwrap();
    for (coordinate, actual) in updated_means.iter().enumerate() {
        let reference = prior
            .draws()
            .chunks_exact(width)
            .zip(&unnormalized)
            .map(|(row, weight)| row[coordinate] * weight / normalizer)
            .sum::<f64>();
        passed &= (reference - actual).abs() < 1e-9;
    }
    let mut values = weights;
    values.extend(updated_means.iter().copied());
    (values, passed)
}

#[doc = "antecedent-measurement-group 2523 once"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_experiment joint_response.interval_readings.values.1 cov.joint_panel_experiment.not_applicable.bayesian.none.l95.joint_panel_experiment_update_matches_the_gaussian_likelihood.v2_validation_not_applicable.independent_likelihood"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_experiment_update_matches_the_gaussian_likelihood() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_experiment");
    let ctx = cached_context(20_261_029);
    let data = fixture::source_lag_zero();
    let sampler = antecedent_estimate::joint_panel::PanelSamplingOptions {
        chains: 2,
        warmup: 20,
        draws: 128,
        max_rhat: 1.0e6,
        min_ess: 1.0,
        ..antecedent_estimate::joint_panel::PanelSamplingOptions::default()
    };
    let request = fixture::request_lag_zero(
        &data,
        PanelInference::Bayesian { prior: PanelPrior::default(), sampler },
    );
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let original = prepared.estimate(&ctx).unwrap();
    let fx = experiment_fixture(&original);
    let program = prepared.with_experiment(fx.update.clone(), &fx.ledger).unwrap();
    assert_eq!(program.plan_view().route(), antecedent::planner::PlanRoute::JointPanelExperiment);
    let updated = program.estimate(&fx.ledger, &ctx).unwrap();
    let (values, passed) = single_component_reference(updated.original(), &updated, &fx);
    exact(
        "joint_panel.joint_panel_experiment",
        "joint_panel_experiment_update_matches_the_gaussian_likelihood",
        "independent_likelihood",
        "JointPanelExperiment",
        "Bayesian",
        values.len() as u64,
        &values,
        passed,
    );
}
