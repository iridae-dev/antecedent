//! Measurement producers of the joint-panel routes, each scored against a truth written here.
//!
//! The lag-zero reference panel is simulated from a retained generating truth
//! (`joint_panel_fixture::lag_zero_truth`): twelve groups of 48 periods, no carryover and no
//! serial error, `y = c + b_a s(a) + b_b s(b) + b_ab s(a) s(b) + g z + season + u_group + e`
//! with `s(x) = x / (x + 3)`. At dose 4 held on a channel `s(4) = 4/7`, so the terminal
//! contrasts against the reference world are planted: `b_a s(4)`, `b_b s(4)`, their joint
//! `b_a s(4) + b_b s(4) + b_ab s(4)^2` and the interaction `b_ab s(4)^2`; the group
//! intercept, confounder and season cancel. The score is the distance of each published
//! contrast from that truth in units of its ordinary-least-squares standard error with the
//! true half-saturation and group dummies, computed here from the panel's own regressors,
//! never the fitted model's covariance.
//!
//! * `JointPanelResponse`, `JointPanelTimeVarying`: the fitted point response.
//! * `JointPanelImputation`: the pooled response of imputed completed tables of the same
//!   panel with one confounder cell in twenty removed.
//! * `JointPanelProgramSearch`: the objective values the finite search publishes for its
//!   candidate programs against the same curve.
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
use antecedent_core::{ExecutionContext, TargetForm, VariableId};
use antecedent_data::{ImputationDomain, ImputationSpec, PanelData, PanelUnit, TimeSeriesData};
use antecedent_design::decision_contract::{
    ProgramObjective, ProgramSearchContract, ProgramSearchSpace, UtilityExpr,
};
use antecedent_design::program_search::{FiniteProgramDomain, ProgramControl};
use antecedent_estimate::joint_design::randomized::{JointRandomizedDesign, JointRandomizedUnit};
use antecedent_estimate::joint_panel::time_varying::{PanelMeanParameter, TemporalPanelSpec};
use antecedent_estimate::joint_panel::{PanelInference, PanelPrior};
use antecedent_estimate::multiple_imputation::PooledVectorEstimate;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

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

/// Number of standard errors a published contrast may lie from its planted truth.
const BAND: f64 = 6.0;

/// The `3 x 3` block of `(X'X)^-1` of the regressors `s(a)`, `s(b)`, `s(a) s(b)` in the
/// regression with the confounder, the season dummies and one dummy per group.
struct Planted {
    inverse: [[f64; 3]; 3],
    sigma: f64,
    rows: u64,
}

fn saturate(dose: f64) -> f64 {
    dose / (dose + fixture::lag_zero_truth().half_saturation)
}

fn planted(data: &PanelData) -> Planted {
    use antecedent_data::TableView as _;
    let truth = fixture::lag_zero_truth();
    let groups = data.units().len();
    let p = 7 + groups;
    let mut gram = vec![vec![0.0; p]; p];
    let mut rows = 0_u64;
    for (g, unit) in data.units().iter().enumerate() {
        let a = unit.series.float64_cow(VariableId::from_raw(0)).unwrap();
        let b = unit.series.float64_cow(VariableId::from_raw(1)).unwrap();
        let z = unit.series.float64_cow(VariableId::from_raw(3)).unwrap();
        let season = unit.series.float64_cow(VariableId::from_raw(4)).unwrap();
        for t in 0..a.len() {
            let mut row = vec![0.0; p];
            row[0] = saturate(a[t]);
            row[1] = saturate(b[t]);
            row[2] = row[0] * row[1];
            row[3] = z[t];
            let level = season[t] as usize;
            if level > 0 {
                row[3 + level] = 1.0;
            }
            row[7 + g] = 1.0;
            for i in 0..p {
                for j in 0..p {
                    gram[i][j] += row[i] * row[j];
                }
            }
            rows += 1;
        }
    }
    // Gauss-Jordan inverse with partial pivoting.
    let mut aug: Vec<Vec<f64>> = (0..p)
        .map(|i| {
            let mut row = gram[i].clone();
            row.extend((0..p).map(|j| f64::from(u8::from(i == j))));
            row
        })
        .collect();
    for col in 0..p {
        let pivot =
            (col..p).max_by(|&x, &y| aug[x][col].abs().total_cmp(&aug[y][col].abs())).unwrap();
        aug.swap(col, pivot);
        let scale = aug[col][col];
        for value in &mut aug[col] {
            *value /= scale;
        }
        for r in 0..p {
            if r != col {
                let factor = aug[r][col];
                if factor != 0.0 {
                    let pivot_row = aug[col].clone();
                    for (value, pivot_value) in aug[r].iter_mut().zip(&pivot_row) {
                        *value -= factor * pivot_value;
                    }
                }
            }
        }
    }
    let mut inverse = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            inverse[i][j] = aug[i][p + j];
        }
    }
    Planted { inverse, sigma: truth.innovation_sd, rows }
}

/// Regressor coefficients of a contrast between two programs holding constant doses.
fn regressors(a: f64, b: f64) -> [f64; 3] {
    [saturate(a), saturate(b), saturate(a) * saturate(b)]
}

fn difference(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

impl Planted {
    /// The planted value and the allowed distance of the contrast with regressors `c`.
    fn truth_and_band(&self, c: [f64; 3]) -> (f64, f64) {
        let truth = fixture::lag_zero_truth();
        let value =
            truth.coefficients[0] * c[0] + truth.coefficients[1] * c[1] + truth.interaction * c[2];
        let mut variance = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                variance += c[i] * self.inverse[i][j] * c[j];
            }
        }
        (value, BAND * self.sigma * variance.sqrt())
    }

    /// Whether every estimate is within its band of the planted contrast `cs`.
    fn recovers(&self, estimates: &[f64], cs: &[[f64; 3]], widen: f64) -> bool {
        estimates.len() == cs.len()
            && estimates.iter().zip(cs).all(|(estimate, c)| {
                let (truth, band) = self.truth_and_band(*c);
                (estimate - truth).abs() <= widen * band
            })
    }
}

/// The four terminal contrasts of the reference world set: a, b, joint against the
/// reference, and the interaction, as regressor coefficients.
fn world_contrasts() -> [[f64; 3]; 4] {
    let a = regressors(4.0, 0.0);
    let b = regressors(0.0, 4.0);
    let joint = regressors(4.0, 4.0);
    [a, b, joint, difference(difference(joint, a), b)]
}

/// The four contrasts of terminal world means ordered reference, a, b, joint.
fn terminal_contrasts(terminal: &[f64]) -> Vec<f64> {
    vec![
        terminal[1] - terminal[0],
        terminal[2] - terminal[0],
        terminal[3] - terminal[0],
        terminal[3] - terminal[1] - terminal[2] + terminal[0],
    ]
}

fn terminal_means(point: &[antecedent_estimate::joint_panel::PanelResponse]) -> Vec<f64> {
    point.iter().map(|response| *response.means.last().unwrap()).collect()
}

fn context(seed: u64) -> ExecutionContext {
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.cache_policy = antecedent_core::execution::CachePolicy::enabled(None);
    ctx
}

// ============================================================ JointPanelResponse

#[doc = "antecedent-measurement-group 2527 once"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_response joint_response.interval_readings.values.1 cov.joint_panel_response.not_applicable.frequentist.none.l95.joint_panel_response_recovers_the_planted_contrasts.v2_validation_not_applicable.planted_contrasts"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_response_recovers_the_planted_contrasts() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_response");
    let ctx = context(20_261_204);
    let data = fixture::source_lag_zero();
    let truth = planted(&data);
    let request = fixture::request_lag_zero(&data, PanelInference::Frequentist { draws: 0 });
    let result = Study::prepare_joint_panel(data, request, &ctx).unwrap().estimate(&ctx).unwrap();
    let got = terminal_contrasts(&terminal_means(&result.point));
    let passed = truth.recovers(&got, &world_contrasts(), 1.0);
    exact(
        "joint_panel.joint_panel_response",
        "joint_panel_response_recovers_the_planted_contrasts",
        "planted_contrasts",
        "JointPanelResponse",
        "Frequentist",
        truth.rows,
        &got,
        passed,
    );
}

// ============================================================ JointPanelTimeVarying

#[doc = "antecedent-measurement-group 2528 once"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_time_varying joint_response.interval_readings.values.1 cov.joint_panel_time_varying.not_applicable.frequentist.none.l95.joint_panel_time_varying_recovers_the_planted_contrasts.v2_validation_not_applicable.planted_contrasts"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_time_varying_recovers_the_planted_contrasts() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_time_varying");
    let ctx = context(20_261_205);
    let data = fixture::source_lag_zero();
    let truth = planted(&data);
    let mut request = fixture::request_lag_zero(&data, PanelInference::Frequentist { draws: 0 });
    // The true interaction does not vary: whichever of no change, a piecewise change or the
    // smooth path the procedure selects, the terminal contrasts keep their planted values,
    // estimated from the segment around the terminal period, so the band widens by the root
    // of the ratio of all rows to the shortest candidate segment (24 of 48 periods) at most.
    request.temporal = Some(TemporalPanelSpec {
        varying: vec![PanelMeanParameter::Interaction { id: "ab".into() }],
        change_points: vec![12, 24, 36],
        minimum_segment: 4,
        weak_change_gap: 4.0,
        smooth_knots: vec![0, 16, 32, 47],
        smoothing: vec![1.0],
        path_prior_sd: 1.0,
    });
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    assert_eq!(prepared.plan_view().route(), antecedent::planner::PlanRoute::JointPanelTimeVarying);
    let result = prepared.estimate(&ctx).unwrap();
    let got = terminal_contrasts(&terminal_means(&result.point));
    let passed = truth.recovers(&got, &world_contrasts(), 2.0_f64.sqrt());
    exact(
        "joint_panel.joint_panel_time_varying",
        "joint_panel_time_varying_recovers_the_planted_contrasts",
        "planted_contrasts",
        "JointPanelTimeVarying",
        "Frequentist",
        truth.rows,
        &got,
        passed,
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

#[doc = "antecedent-measurement-group 2524 once"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_imputation joint_response.interval_readings.values.1 cov.joint_panel_imputation.not_applicable.frequentist.none.l95.joint_panel_imputation_pools_to_the_planted_contrasts.v2_validation_not_applicable.planted_contrasts"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_imputation_pools_to_the_planted_contrasts() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_imputation");
    let ctx = context(20_261_206);
    let complete = fixture::source_lag_zero();
    let truth = planted(&complete);
    let request = fixture::request_lag_zero(&complete, PanelInference::Frequentist { draws: 8 });
    let incomplete = with_missing_confounder(&complete);
    let spec = ImputationSpec::new().with_imputations(3).with_iterations(2).with_seed(11);
    let domains = [(Arc::<str>::from("confounder"), ImputationDomain::Continuous)];
    let prepared =
        Study::prepare_joint_panel_imputed_with_domains(incomplete, request, spec, &domains, &ctx)
            .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(prepared.plan_view().route(), antecedent::planner::PlanRoute::JointPanelImputation);
    let result = prepared.estimate(&ctx).unwrap();
    let PooledVectorEstimate::Rubin(pooled) = &result.pooled else {
        panic!("frequentist fits are pooled by Rubin's rules")
    };
    let mut start = 0;
    let mut terminal = Vec::new();
    for horizon in &result.horizons {
        terminal.push(pooled.point[start + horizon - 1]);
        start += horizon;
    }
    let got = terminal_contrasts(&terminal);
    // One confounder cell in twenty is imputed, and the confounder is nearly orthogonal to
    // the saturated doses, so the loss of information in the contrasts is small; the band is
    // widened by a quarter for the imputation variance.
    let passed = truth.recovers(&got, &world_contrasts(), 1.25);
    exact(
        "joint_panel.joint_panel_imputation",
        "joint_panel_imputation_pools_to_the_planted_contrasts",
        "planted_contrasts",
        "JointPanelImputation",
        "Frequentist",
        truth.rows,
        &got,
        passed,
    );
}

// ============================================================ JointPanelProgramSearch

#[doc = "antecedent-measurement-group 2525 once"]
#[doc = "antecedent-measurement-assay capability:joint_panel.joint_panel_program_search joint_response.interval_readings.values.1 cov.joint_panel_program_search.not_applicable.frequentist.none.l95.joint_panel_program_search_values_follow_the_planted_curve.v2_validation_not_applicable.planted_contrasts"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn joint_panel_program_search_values_follow_the_planted_curve() {
    antecedent::evidence_unit!("capability", "joint_panel.joint_panel_program_search");
    let ctx = context(20_261_207);
    let data = fixture::source_lag_zero();
    let truth = planted(&data);
    let request = fixture::request_lag_zero(&data, PanelInference::Frequentist { draws: 0 });
    let fitted = Study::prepare_joint_panel(data, request, &ctx).unwrap().estimate(&ctx).unwrap();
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
    let search = fitted.compile_search(&search_request, &ctx).unwrap();
    assert_eq!(search.plan_view().route(), antecedent::planner::PlanRoute::JointPanelProgramSearch);
    let routed = search.execute(&ctx).unwrap();
    // Each candidate's terminal doses are read from its own controls; the contrast against
    // the candidate with no dose on either channel is the planted curve at those doses.
    let doses = |controls: &[f64]| {
        let periods = controls.len() / channels;
        (controls[(periods - 1) * channels], controls[(periods - 1) * channels + 1])
    };
    let rows: Vec<_> = routed
        .result
        .rows
        .iter()
        .map(|row| (doses(&row.controls), row.value.expect("a feasible candidate has a value")))
        .collect();
    let origin = rows
        .iter()
        .find(|((a, b), _)| *a == 0.0 && *b == 0.0)
        .expect("the zero program is a candidate")
        .1;
    let got: Vec<f64> = rows.iter().map(|(_, value)| value - origin).collect();
    let cs: Vec<[f64; 3]> = rows.iter().map(|((a, b), _)| regressors(*a, *b)).collect();
    let passed = rows.len() >= 2 && truth.recovers(&got, &cs, 1.0);
    exact(
        "joint_panel.joint_panel_program_search",
        "joint_panel_program_search_values_follow_the_planted_curve",
        "planted_contrasts",
        "JointPanelProgramSearch",
        "Frequentist",
        truth.rows,
        &got,
        passed,
    );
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
