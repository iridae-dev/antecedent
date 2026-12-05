//! Measurement producers for the design-based routes that publish draws, cells or diagnostics
//! and were measured only through a sibling unit.
//!
//! * The four measured-exposure draw routes (`StudyBuilder::measured_exposure` under a
//!   misclassified, soft, detected or repeat-coded declaration) impute the latent exposure
//!   draws. Each is scored by what its draws yield downstream: the Rubin pooled `t` interval of
//!   the planted effect 2 after the ordinary study runs on every completed table.
//! * The compiled caller-learner joint-cell fit is scored against the counted table: four cells
//!   occur 200, 100, 150 and 50 times, the outcome equals the cell index, so each cell mean is
//!   its index and each chain-rule propensity is the cell frequency.
//! * The sequential policy reliability route is scored on a known-law rollout: the leading
//!   policy pays 2 in state `a` (probability 1/2) and 0 otherwise, so its expected utility is 1
//!   and the Monte Carlo standard error of `n` rollouts is `1 / sqrt(n)`.
//! * The split effect estimate is scored by repeated sampling on a linear-Gaussian DAG whose
//!   class is fully orientable: the 95% interval of the effect after discovery on one half and
//!   estimation on the other is scored against the structural coefficient.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "bounded replicate indices and design sizes in a measurement fixture"
)]
#![allow(clippy::cast_precision_loss, reason = "bounded simulation sizes and small indices")]
#![allow(clippy::needless_range_loop, reason = "simulation fixtures index parallel columns by row")]

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use antecedent::Study;
use antecedent::StudyBuilder;
use antecedent::analysis::compiled_joint_cells_learners::JointCellsLearnersRequest;
use antecedent::analysis::declared_learners::LearnerFactories;
use antecedent::analysis::sample_split_effect::estimate_effect_on_split;
use antecedent::analysis::sequential_policy_reliability::{
    SequentialReliabilityMode, compile_sequential_policy_reliability,
};
use antecedent_core::{CalibrationBasis, ExecutionContext, VariableId};
use antecedent_data::{TableView, TabularData};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, FiniteSequentialModel,
    HistoryKey, PolicySpec, RolloutConfig,
};
use antecedent_estimate::{
    CellStatus, FactorizedJointConfig, LearnerSpec, LinearSpec, LogisticSpec, RidgeTuning,
    orderings_for,
};
use antecedent_io::measured_inference::split_effect::FUNCTIONAL;
use antecedent_learn::{LearnerFactory, PredictionTask, resolve_for};
use common::measured_exposure_dgp::{Scenario, analyse, plant, request};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    grid_seed, map_replicates, n_sim, stream_seed, uniform,
};

const LEVEL: f64 = 0.95;

// ---------------------------------------------------------------------------------------------
// Exact hand-value scoring
// ---------------------------------------------------------------------------------------------

/// One exact comparison: the values the route published against the hand values and their
/// tolerances, under the key of `query`.
fn score_exact(
    test: &'static str,
    unit: &'static str,
    product: &'static str,
    query: &str,
    rows: u64,
    returned: &[f64],
    truth: &[(f64, f64)],
) {
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{test}: {returned:?} vs {truth:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&returned.to_vec(), matched);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

// ---------------------------------------------------------------------------------------------
// Measured-exposure draw routes
// ---------------------------------------------------------------------------------------------

const DRAWS: usize = 12;
const EXPOSURE_ROWS: usize = 1500;

/// One replicate's pooled interval, the planted effect, its key and its row count.
struct Pooled {
    interval: (f64, f64),
    truth: f64,
    construction: Construction,
    rows: u64,
}

fn pooled_replicate(
    scenario: Scenario,
    unit: &'static str,
    estimator: &'static str,
    dependence: &'static str,
    seed: u64,
) -> Option<Pooled> {
    let n = grid_n(EXPOSURE_ROWS);
    // The study of a completed table needs the stack a prepared study result needs in a debug
    // build.
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let planted = plant(scenario, n, seed);
            let ctx = ExecutionContext::for_tests(seed);
            let prepared = StudyBuilder::measured_exposure(
                &planted.declaration,
                planted.columns.clone(),
                request(DRAWS, seed ^ 0x5EED),
                &ctx,
            )
            .ok()?;
            let estimate = prepared.estimate(|table| analyse(&planted, table, &ctx)).ok()?;
            Some(Pooled {
                interval: estimate.effect.interval(REPORTED_LEVEL),
                truth: planted.truth,
                construction: Construction {
                    query: "MeasurementCorrectedFunctional".into(),
                    graph_class: "Dag".into(),
                    structure: "fixed".into(),
                    modality: "tabular".into(),
                    inference: "Frequentist".into(),
                    estimator: estimator.into(),
                    interval_method: "rubin_t_interval".into(),
                    se_kind: "rubin_total_variance".into(),
                    dependence: dependence.into(),
                    posterior: String::new(),
                    functional: "measured_exposure_effect".into(),
                    identification: "point".into(),
                    reported_level: REPORTED_LEVEL,
                    unit: Some(format!("capability\t{unit}")),
                },
                rows: n as u64,
            })
        })
        .ok()?
        .join()
        .ok()?
}

#[allow(clippy::too_many_arguments, reason = "one value per axis of the record key")]
fn measure_draws(
    test: &'static str,
    dgp: &'static str,
    unit: &'static str,
    product: &'static str,
    scenario: Scenario,
    estimator: &'static str,
    dependence: &'static str,
    seed_base: u64,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "rubin_t_interval" },
        REPORTED_LEVEL,
    )
    .labelled("pooled_effect")
    .measures("capability", unit)
    .for_product(product);
    let readings = map_replicates(n_sim(), |rep| {
        pooled_replicate(scenario, unit, estimator, dependence, grid_seed(seed_base + rep))
    });
    for reading in readings {
        let Some(reading) = reading else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &reading.construction,
            ScopeFacts {
                row_count: reading.rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(reading.interval), reading.truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2510 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.exposure_misclassification_draws measurement.exposure_misclassification_draws.pooled_effect_interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.exposure_misclassification_draws_pooled_effect_rubin_l95.v2_validation_not_applicable.pooled_effect"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn exposure_misclassification_draws_pooled_effect_rubin_l95() {
    antecedent::evidence_unit!("capability", "design_based.exposure_misclassification_draws");
    measure_draws(
        "exposure_misclassification_draws_pooled_effect_rubin_l95",
        "shared_misclassified_exposure_effect_2",
        "design_based.exposure_misclassification_draws",
        "measurement.exposure_misclassification_draws.pooled_effect_interval",
        Scenario::Shared,
        "measurement.measured_exposure_effect.misclassified",
        "declared_non_differential",
        0x4E21_0000,
    );
}

#[doc = "antecedent-measurement-group 2514 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.soft_exposure_draws measurement.soft_exposure_draws.pooled_effect_interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.soft_exposure_draws_pooled_effect_rubin_l95.v2_validation_not_applicable.pooled_effect"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn soft_exposure_draws_pooled_effect_rubin_l95() {
    antecedent::evidence_unit!("capability", "design_based.soft_exposure_draws");
    measure_draws(
        "soft_exposure_draws_pooled_effect_rubin_l95",
        "calibrated_exposure_probability_effect_2",
        "design_based.soft_exposure_draws",
        "measurement.soft_exposure_draws.pooled_effect_interval",
        Scenario::Soft,
        "measurement.measured_exposure_effect.soft",
        "declared_non_differential",
        0x4E22_0000,
    );
}

#[doc = "antecedent-measurement-group 2508 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.detection_dependent_prevalence_draws measurement.detection_dependent_prevalence_draws.pooled_effect_interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.detection_dependent_prevalence_draws_pooled_effect_rubin_l95.v2_validation_not_applicable.pooled_effect"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn detection_dependent_prevalence_draws_pooled_effect_rubin_l95() {
    antecedent::evidence_unit!("capability", "design_based.detection_dependent_prevalence_draws");
    measure_draws(
        "detection_dependent_prevalence_draws_pooled_effect_rubin_l95",
        "covariate_dependent_detection_effect_2",
        "design_based.detection_dependent_prevalence_draws",
        "measurement.detection_dependent_prevalence_draws.pooled_effect_interval",
        Scenario::Detected,
        "measurement.measured_exposure_effect.detected",
        "declared_non_differential",
        0x4E23_0000,
    );
}

#[doc = "antecedent-measurement-group 2512 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.repeat_coded_exposure_draws measurement.repeat_coded_exposure_draws.pooled_effect_interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.repeat_coded_exposure_draws_pooled_effect_rubin_l95.v2_validation_not_applicable.pooled_effect"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn repeat_coded_exposure_draws_pooled_effect_rubin_l95() {
    antecedent::evidence_unit!("capability", "design_based.repeat_coded_exposure_draws");
    measure_draws(
        "repeat_coded_exposure_draws_pooled_effect_rubin_l95",
        "three_binary_codings_of_a_latent_facet_effect_2",
        "design_based.repeat_coded_exposure_draws",
        "measurement.repeat_coded_exposure_draws.pooled_effect_interval",
        Scenario::Repeat,
        "measurement.measured_exposure_effect.repeat_coded",
        "declared_non_differential",
        0x4E24_0000,
    );
}

// ---------------------------------------------------------------------------------------------
// Compiled caller-learner joint cells
// ---------------------------------------------------------------------------------------------

const COUNTS: [usize; 4] = [200, 100, 150, 50];

fn counted_table() -> TabularData {
    let n: usize = COUNTS.iter().sum();
    let mut t0 = Vec::with_capacity(n);
    let mut t1 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for (cell, &count) in COUNTS.iter().enumerate() {
        for _ in 0..count {
            t0.push(f64::from(u8::try_from(cell & 1).unwrap()));
            t1.push(f64::from(u8::try_from(cell >> 1).unwrap()));
            y.push(cell as f64);
        }
    }
    let columns: Vec<(&str, &[f64])> = vec![("t0", &t0), ("t1", &t1), ("y", &y)];
    TabularData::from_f64_columns(columns).unwrap()
}

#[doc = "antecedent-measurement-group 2511 once"]
#[doc = "antecedent-measurement-assay capability:design_based.joint_cells_learner_fit estimate.joint_cells_learner_fit.point.1 cov.joint_cells_learner_fit.not_applicable.frequentist.none.l95.compiled_joint_cells_match_the_counted_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compiled_joint_cells_match_the_counted_means() {
    let unit = "design_based.joint_cells_learner_fit";
    antecedent::evidence_unit!("capability", "design_based.joint_cells_learner_fit");
    let outcome: Arc<dyn LearnerFactory> = Arc::from(
        resolve_for(LearnerSpec::Linear(LinearSpec::default()), PredictionTask::Regression)
            .unwrap(),
    );
    let membership: Arc<dyn LearnerFactory> = Arc::from(
        resolve_for(
            LearnerSpec::Logistic(LogisticSpec::default()),
            PredictionTask::BinaryProbability,
        )
        .unwrap(),
    );
    let learners =
        LearnerFactories::new(outcome, membership, "outcome=linear;propensity=logistic").unwrap();
    let data = counted_table();
    let id = |name: &str| data.schema().id_of(name).unwrap();
    let (treatments, y) = (vec![id("t0"), id("t1")], id("y"));
    let mut config = FactorizedJointConfig::new(RidgeTuning::default());
    config.seed = 7;
    let request = JointCellsLearnersRequest::new(
        data.clone(),
        treatments,
        y,
        vec![],
        orderings_for(2, &[0, 1], false).expect("ordering"),
        config,
        learners,
    );
    let ctx = ExecutionContext::for_tests(3);
    let run = Study::compile_joint_cells_learners(request)
        .expect("compiled joint cells")
        .execute(&ctx)
        .expect("fit");
    let fit = &run.fit;
    assert_eq!(fit.cells.len(), 4);
    let mut values = Vec::new();
    let mut truth = Vec::new();
    for (cell, report) in fit.cells.iter().enumerate() {
        let CellStatus::Supported(estimate) = &report.status else {
            panic!("cell {cell} unsupported");
        };
        values.push(estimate.estimate);
        truth.push((cell as f64, 1e-6));
    }
    let n = COUNTS.iter().sum::<usize>();
    for (column_index, column) in fit.scores.columns.iter().enumerate() {
        let oracle = COUNTS[column.arm as usize] as f64 / n as f64;
        let block = &fit.scores.propensities[column_index * n..(column_index + 1) * n];
        let worst =
            block.iter().fold(0.0_f64, |worst, propensity| worst.max((propensity - oracle).abs()));
        // The worst deviation of the block from the cell frequency is zero by hand.
        values.push(worst);
        truth.push((0.0, 1e-5));
    }
    score_exact(
        "compiled_joint_cells_match_the_counted_means",
        unit,
        "estimate.joint_cells_learner_fit.point.1",
        "JointCellsLearnerFit",
        n as u64,
        &values,
        &truth,
    );
}

// ---------------------------------------------------------------------------------------------
// Sequential policy reliability
// ---------------------------------------------------------------------------------------------

fn sequential_design() -> (FiniteSequentialModel, Vec<PolicySpec>, String) {
    let action = |label: &str, utility: Vec<f64>| ActionSpec {
        label: label.into(),
        role: ActionRole::Commit,
        utility_cost: 0.0,
        resource_use: 0.0,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        channel: None,
        immediate_utility: utility,
        delayed: None,
    };
    let model = FiniteSequentialModel {
        label: "known-choice".into(),
        population: "p".into(),
        regime: "r".into(),
        period: "t".into(),
        state_variable: "state".into(),
        states: vec!["a".into(), "b".into()],
        initial: vec![0.5, 0.5],
        horizon: 1,
        actions: vec![action("a", vec![2.0, 0.0]), action("b", vec![0.0, 1.0])],
        terminal_utility: vec![0.0, 0.0],
        censoring: CensoringRule::Refuse,
        resource_budget: None,
        stopping: vec![],
        support: ActionSupport::everywhere(2),
    };
    let best = ContingentPolicy::new("a").decide(HistoryKey::root(), 0);
    let best_id = best.identity_hex();
    let policies = vec![
        PolicySpec::Contingent(best),
        PolicySpec::Contingent(ContingentPolicy::new("b").decide(HistoryKey::root(), 1)),
    ];
    (model, policies, best_id)
}

/// Known-law rollouts of the two fixed policies. The leading policy's utility is 2 or 0 with
/// probability 1/2 each, so its expected utility is exactly 1. The route publishes the mean
/// of `n` rollouts with the standard error of that mean (the sample-variance standard error of
/// record `decision_reliability.monte_carlo_error.1`), which claims to be the standard
/// deviation of the published value. The producer scores what that claim implies: over
/// independent rollout seeds, the Wald interval `value +- z standard_error` at the normal 95%
/// level contains the known mean 1. A refused run is a miss.
#[doc = "antecedent-measurement-group 2513 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.sequential_policy_reliability decision_reliability.monte_carlo_error.1 cov.sequential_policy_reliability.not_applicable.frequentist.analytic_se.l95.sequential_rollout_standard_error_covers_the_known_mean.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sequential_rollout_standard_error_covers_the_known_mean() {
    const Z_975: f64 = 1.959_963_984_540_054;
    let unit = "design_based.sequential_policy_reliability";
    antecedent::evidence_unit!("capability", "design_based.sequential_policy_reliability");
    let test = "sequential_rollout_standard_error_covers_the_known_mean";
    let n = grid_n(400);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "fair_two_point_utility", interval: "analytic_se" },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("decision_reliability.monte_carlo_error.1");
    let construction = Construction {
        query: "SequentialPolicyReliability".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "analytic_se".into(),
        se_kind: "sample_variance".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(rep.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5E91_8001);
        let (model, policies, best_id) = sequential_design();
        let plan = compile_sequential_policy_reliability(
            model,
            policies,
            "utility".into(),
            SequentialReliabilityMode::Rollout(RolloutConfig { seed, rollouts: n as u64 }),
        )
        .ok()?;
        let result = plan.execute(&ExecutionContext::for_tests(seed)).ok()?;
        (result.report.decided_id == best_id).then(|| {
            let decision = &result.report.monte_carlo_error.decision;
            (decision.value, decision.standard_error)
        })
    });
    for run in runs {
        tally.bind_validation(
            &construction,
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        let interval = run.map(|(value, se)| (value - Z_975 * se, value + Z_975 * se));
        tally.record(interval, 1.0);
    }
    tally.assert();
}

// ---------------------------------------------------------------------------------------------
// Split effect estimate
// ---------------------------------------------------------------------------------------------

const SPLIT_BASE_ROWS: usize = 1200;
const SPLIT_INTERVAL: &str = "analytic_se";
const MIN_REPORTED_SHARE: f64 = 0.9;
/// Smallest population partial correlation of any true edge the family admits.
const MIN_MARGIN: f64 = 0.22;

/// Edge weights of one replicate's DAG.
#[derive(Clone, Copy, Debug)]
struct Edges {
    z1x: f64,
    z2x: f64,
    wx: f64,
    xy: f64,
    wy: f64,
    z3y: f64,
    z4y: f64,
}

/// Column positions of one replicate's table.
#[derive(Clone, Copy, Debug)]
struct Layout {
    variables: usize,
    w: usize,
    x: usize,
    y: usize,
}

fn layout(variables: usize) -> Layout {
    let w = 1 + usize::from(variables >= 6);
    Layout { variables, w, x: w + 1, y: w + 2 }
}

fn variable_count(rep: u64) -> usize {
    5 + (rep % 3) as usize
}

/// True directed edges as `(source, sink)` column positions.
fn true_edges(shape: Layout) -> BTreeSet<(u32, u32)> {
    let has_z2 = shape.variables >= 6;
    let has_z4 = shape.variables == 7;
    let at = |i: usize| u32::try_from(i).expect("small index");
    let (w, x, y) = (at(shape.w), at(shape.x), at(shape.y));
    let z3 = y + 1;
    let mut edges = BTreeSet::from([(0, x), (w, x), (w, y), (x, y), (z3, y)]);
    if has_z2 {
        edges.insert((1, x));
    }
    if has_z4 {
        edges.insert((z3 + 1, y));
    }
    edges
}

/// Inverse by Gauss-Jordan elimination with partial pivoting.
fn invert(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix.to_vec();
    let mut inverse: Vec<Vec<f64>> =
        (0..n).map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect()).collect();
    for col in 0..n {
        let pivot = (col..n).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs())).unwrap();
        a.swap(col, pivot);
        inverse.swap(col, pivot);
        let d = a[col][col];
        for j in 0..n {
            a[col][j] /= d;
            inverse[col][j] /= d;
        }
        for row in 0..n {
            if row != col {
                let f = a[row][col];
                for j in 0..n {
                    let (sa, si) = (f * a[col][j], f * inverse[col][j]);
                    a[row][j] -= sa;
                    inverse[row][j] -= si;
                }
            }
        }
    }
    inverse
}

/// Smallest absolute population partial correlation of an adjacent pair over every
/// conditioning set of the other variables: a value near zero is a near-unfaithful law the
/// family excludes.
fn faithfulness_margin(shape: Layout, edges: &Edges) -> f64 {
    let p = shape.variables;
    let at = |i: usize| u32::try_from(i).expect("small index");
    let weight = |parent: u32, child: u32| -> f64 {
        let (w, x, y) = (at(shape.w), at(shape.x), at(shape.y));
        let z3 = y + 1;
        match (parent, child) {
            (0, c) if c == x => edges.z1x,
            (1, c) if c == x && shape.variables >= 6 => edges.z2x,
            (a, c) if a == w && c == x => edges.wx,
            (a, c) if a == w && c == y => edges.wy,
            (a, c) if a == x && c == y => edges.xy,
            (a, c) if a == z3 && c == y => edges.z3y,
            _ => edges.z4y,
        }
    };
    let pairs: Vec<(usize, usize)> =
        true_edges(shape).into_iter().map(|(a, b)| (a as usize, b as usize)).collect();
    // Covariance of a linear-Gaussian DAG with unit noise: (I - B)^-1 (I - B)^-T.
    let mut i_minus_b = vec![vec![0.0; p]; p];
    for (i, row) in i_minus_b.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for &(parent, child) in &pairs {
        i_minus_b[child][parent] -= weight(parent as u32, child as u32);
    }
    let a = invert(&i_minus_b);
    let mut cov = vec![vec![0.0; p]; p];
    for i in 0..p {
        for j in 0..p {
            cov[i][j] = (0..p).map(|k| a[i][k] * a[j][k]).sum();
        }
    }
    let mut margin = f64::INFINITY;
    for &(u, v) in &pairs {
        let others: Vec<usize> = (0..p).filter(|&i| i != u && i != v).collect();
        for mask in 0..(1u32 << others.len()) {
            let mut index = vec![u, v];
            index.extend(
                others.iter().enumerate().filter(|(k, _)| (mask >> k) & 1 == 1).map(|(_, &i)| i),
            );
            let sub: Vec<Vec<f64>> =
                index.iter().map(|&i| index.iter().map(|&j| cov[i][j]).collect()).collect();
            let precision = invert(&sub);
            let r = -precision[0][1] / (precision[0][0] * precision[1][1]).sqrt();
            margin = margin.min(r.abs());
        }
    }
    margin
}

fn draw_edges(seed: u64, shape: Layout) -> Edges {
    let mut next = uniform(seed, 0x57_17);
    let mut signed = move |low: f64, high: f64| {
        let magnitude = low + (high - low) * next();
        if next() < 0.5 { -magnitude } else { magnitude }
    };
    loop {
        // The confounder's direct effect on the outcome opposes its path through the treatment
        // and is larger, which keeps `W` and `X` dependent given `Y`.
        let wx = signed(0.5, 0.8);
        let xy = signed(1.0, 1.4);
        let wy = -(wx * xy).signum() * (1.2 + 0.3 * signed(0.0, 1.0).abs());
        let edges = Edges {
            z1x: signed(0.6, 1.0),
            z2x: signed(0.6, 1.0),
            wx,
            xy,
            wy,
            z3y: signed(0.6, 1.0),
            z4y: signed(0.6, 1.0),
        };
        if faithfulness_margin(shape, &edges) >= MIN_MARGIN {
            return edges;
        }
    }
}

/// The table of one replicate, columns `z1 [z2] w x y z3 [z4]`: `Z1 -> X <- W`,
/// `X -> Y <- Z3`, `W -> Y` (and `Z2 -> X`, `Z4 -> Y` at six and seven variables).
fn split_data(rep: u64, n: usize) -> (TabularData, Edges, Layout) {
    let seed = stream_seed(0x5911_7EFF, rep);
    let shape = layout(variable_count(rep));
    let edges = draw_edges(seed, shape);
    let mut noise = gaussian(stream_seed(seed, 1));
    let has_z2 = shape.variables >= 6;
    let has_z4 = shape.variables == 7;
    let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(n); shape.variables];
    for _ in 0..n {
        let z1 = noise();
        let z2 = if has_z2 { noise() } else { 0.0 };
        let w = noise();
        let z3 = noise();
        let z4 = if has_z4 { noise() } else { 0.0 };
        let x = edges.z1x * z1 + edges.z2x * z2 + edges.wx * w + noise();
        let y = edges.xy * x
            + edges.wy * w
            + edges.z3y * z3
            + if has_z4 { edges.z4y * z4 } else { 0.0 }
            + noise();
        let mut at = 0;
        let mut push = |value: f64| {
            columns[at].push(value);
            at += 1;
        };
        push(z1);
        if has_z2 {
            push(z2);
        }
        push(w);
        push(x);
        push(y);
        push(z3);
        if has_z4 {
            push(z4);
        }
    }
    let mut names = vec!["z1"];
    if has_z2 {
        names.push("z2");
    }
    names.extend(["w", "x", "y", "z3"]);
    if has_z4 {
        names.push("z4");
    }
    let data =
        TabularData::from_f64_columns(names.iter().copied().zip(columns.iter().map(Vec::as_slice)))
            .expect("table");
    (data, edges, shape)
}

fn split_construction(basis: &CalibrationBasis) -> (Construction, ScopeFacts) {
    (
        Construction {
            query: basis.query.to_string(),
            graph_class: basis.graph_class.to_string(),
            structure: basis.structure.to_string(),
            modality: basis.modality.to_string(),
            inference: basis.inference.to_string(),
            estimator: basis.estimator.to_string(),
            interval_method: basis.interval_method.to_string(),
            se_kind: basis.se_kind.to_string(),
            dependence: basis.dependence.to_string(),
            posterior: basis.posterior.to_string(),
            functional: FUNCTIONAL.to_owned(),
            identification: basis.identification.to_string(),
            reported_level: basis.level,
            unit: Some("capability\tdesign_based.split_effect_estimate".into()),
        },
        ScopeFacts {
            row_count: basis.row_count,
            replicates_ok: basis.replicates_ok,
            posterior_draws: basis.posterior_draws,
            unidentified_mass: basis.unidentified_mass,
        },
    )
}

#[allow(
    clippy::type_complexity,
    reason = "The fixture records the independent reference inputs and answers together."
)]
/// One replicate's interval of the treatment's effect, the structural coefficient and its key;
/// `None` when the procedure reported no interval.
fn split_replicate(rep: u64) -> Option<((f64, f64), f64, (Construction, ScopeFacts))> {
    let (data, edges, shape) = split_data(rep, grid_n(SPLIT_BASE_ROWS));
    let seed = stream_seed(0x000A_11CE, rep);
    let ctx = ExecutionContext::for_tests(seed);
    let estimate = estimate_effect_on_split(
        &data,
        VariableId::from_raw(shape.x as u32),
        VariableId::from_raw(shape.y as u32),
        stream_seed(seed, 2),
        &ctx,
    )
    .ok()?;
    Some((estimate.interval(), edges.xy, split_construction(&estimate.keyed_basis())))
}

/// Whole-method coverage of the split effect's interval: discovery on a seeded half, the
/// least-squares effect adjusted for the treatment's parents on the other half. A replicate
/// that reports no interval is a skip, and at least 90% of replicates must report one.
#[doc = "antecedent-measurement-group 2515 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.split_effect_estimate sample_split_effect.1 cov.average_effect.cpdag.frequentist.analytic_se.l95.split_effect_estimate_nominal_95_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn split_effect_estimate_nominal_95_coverage() {
    antecedent::evidence_unit!("capability", "design_based.split_effect_estimate");
    let test = "split_effect_estimate_nominal_95_coverage";
    let runs = map_replicates(n_sim(), split_replicate);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "orientable_collider_family", interval: SPLIT_INTERVAL },
        LEVEL,
    )
    .measures("capability", "design_based.split_effect_estimate")
    .for_product("sample_split_effect.1");
    let mut reported = 0_usize;
    for run in &runs {
        match run {
            Some((interval, truth, (construction, scope))) => {
                reported += 1;
                tally.bind_validation(construction, *scope, "not_applicable");
                tally.record(Some(*interval), *truth);
            }
            None => tally.skip(),
        }
    }
    let share = reported as f64 / runs.len().max(1) as f64;
    eprintln!("info {test}: reported share {share:.3}");
    assert!(share >= MIN_REPORTED_SHARE, "{test}: only {share:.3} of replicates reported");
    tally.assert();
}
