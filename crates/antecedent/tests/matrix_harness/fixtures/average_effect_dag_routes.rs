//! Average effect on a supplied or accepted `Dag` by the estimators that fix their own design,
//! each on the design and truth of the test that earns it:
//!
//! * `linear.adjustment.ate`: the pin `estimate/linear_gaussian_ate` (`y = 1 + 2 t + 3 z`, ATE
//!   exactly 2) with the refuter bands of `validate/refuters`
//!   (`supported_static_cells.rs`);
//! * `functional.effect`: the enumerated discrete table of
//!   `functional_effect_average_dag_known_truth.rs`, adjustment contrast 0.4 against the
//!   confounded 0.6, exact for the Frequentist plug-in and within 0.01 of the mean of 1 024
//!   Dirichlet draws for the Bayesian one;
//! * `frontdoor.functional`: the 4 000-row front-door table of `frontdoor_known_truth.rs` whose
//!   functional contrast is 0.315; `frontdoor.linear_two_stage`, `iv.2sls` and `iv.wald`: the
//!   numpy references of `frontdoor_iv_route_evidence.rs`;
//! * `rd.sharp`: the noise-free sharp discontinuity of
//!   `checked_static_estimators_route_evidence.rs` (jump 2); `rd.bayesian_local_linear`: the
//!   exact ridge posterior of `bayesian_rd_known_truth.rs`, a property of the rows and the
//!   prior alone, so it holds for a supplied graph as for the accepted graph the source runs;
//! * `randomized.quantile`: the forty-row shifted-ladder design of
//!   `randomized_quantile_known_truth.rs` (median effect 2, Siddiqui standard error
//!   `19 / sqrt(39)`);
//! * `bayesian.gcomp`: the `bayesian/shared_functional_ate` pin of `supported_static_cells.rs`
//!   (`y = 2 t + 0.5 z`) with its predictive-check contract; `bayesian.basis.gcomp`,
//!   `bayesian.robust_ate` and `bayesian.randomized_quantile`: the designs of
//!   `bayesian_static_known_truth.rs`; `iv.bayesian_joint_linear`: the pin `estimate/bayesian_iv`
//!   of `bayesian_iv_rd_staged_engineering.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "the pins compare exact literal constants")]

use std::sync::Arc;

use antecedent::analysis::StudyBuilder;
use antecedent::support::SupportGraphClass as G;
use antecedent::validate::PredictiveCheckKind;
use antecedent::{
    AcceptedGraph, BayesianConfig, DesignPosteriorModel, EstimatorId, EstimatorSpec, IdentifierId,
    InferenceMode, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalSchemaBuilder, MeasurementSpec, OutcomeFunctional,
    RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TableView, TabularData, ValidityBitmap,
};
use antecedent_estimate::{AnalyticSeKind, FrontDoorTwoStage, TwoStageLeastSquares, WaldIv};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_validate::RefutationReport;

use super::{cells, coordinate};
use crate::matrix_harness::{Case, Run};

/// The `Dag` cases of the estimators that fix their own design.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.graph_class() != G::Dag || case.graph_posterior() {
        return Err(case.no_design());
    }
    match (case.bayesian(), case.estimator) {
        (false, EstimatorId::LinearAdjustmentAte) => linear_adjustment(case),
        (_, EstimatorId::FunctionalEffect) => functional_effect(case),
        (false, EstimatorId::FrontDoorFunctional) => frontdoor_functional(case),
        (false, EstimatorId::FrontDoorTwoStage) => frontdoor_two_stage(case),
        (false, EstimatorId::Iv2Sls) => instrument(case, false),
        (false, EstimatorId::IvWald) => instrument(case, true),
        (false, EstimatorId::RdSharp) => rd_sharp(case),
        (false, EstimatorId::RandomizedQuantile) => randomized_quantile(case),
        (true, EstimatorId::BayesianGcomp) => bayesian_gcomp(case),
        (true, EstimatorId::BayesianBasisGcomp) => bayesian_basis_gcomp(case),
        (true, EstimatorId::BayesianRobustAte) => bayesian_robust_ate(case),
        (true, EstimatorId::BayesianRandomizedQuantile) => bayesian_randomized_quantile(case),
        (true, EstimatorId::BayesianIvJointLinear) => bayesian_iv(case),
        (true, EstimatorId::BayesianRdLocalLinear) => bayesian_rd(case),
        _ => Err(case.no_design()),
    }
}

fn vid(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn dag(n: u32, edges: &[(u32, u32)]) -> Dag {
    let mut dag = Dag::with_variables(n);
    for &(from, to) in edges {
        dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    dag
}

fn with_dag(builder: StudyBuilder, graph: Dag, accepted: bool) -> StudyBuilder {
    if accepted { builder.graph(AcceptedGraph::from(graph)) } else { builder.graph(graph) }
}

/// Exact equality of two indicator values (the designs only hold literal 0/1 levels).
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap()
}

/// A continuous table with the roles `vars` names, in column order.
fn table(vars: &[(&str, RoleHint, Vec<f64>)]) -> TabularData {
    let n = vars[0].2.len();
    let mut b = CausalSchemaBuilder::new();
    for (name, role, _) in vars {
        b.add_variable(
            *name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(*role),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let cols = vars
        .iter()
        .enumerate()
        .map(|(i, (_, _, values))| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(
                        u32::try_from(i).expect("fixture variable index fits u32"),
                    ),
                    Arc::from(values.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap())
}

fn refuter_names(result: &StudyResult) -> Vec<&str> {
    result.refutations.iter().map(|r| r.refuter.as_ref()).collect()
}

fn report<'a>(result: &'a StudyResult, name: &str) -> &'a RefutationReport {
    result
        .refutations
        .iter()
        .find(|r| r.refuter.as_ref() == name)
        .unwrap_or_else(|| panic!("{name} must run; got {:?}", refuter_names(result)))
}

// ------------------------------------------------------------------ linear adjustment

/// The pin `estimate/linear_gaussian_ate`: `y = 1 + 2t + 3z`, `t = 1{z > 0.5}`, `z = i/n`, so
/// the adjusted ATE is exactly 2.
fn linear_gaussian_ate() -> (TabularData, serde_json::Value) {
    let expected = json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/linear_gaussian_ate/expected.json"
    ));
    let csv = include_str!(
        "../../../../../assurance/verification/conformance/estimate/linear_gaussian_ate/data.csv"
    );
    let mut columns: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for line in csv.lines().skip(1) {
        for (column, cell) in columns.iter_mut().zip(line.split(',')) {
            column.push(cell.parse().unwrap());
        }
    }
    assert_eq!(columns[0].len() as u64, expected["n"].as_u64().unwrap());
    let data = TabularData::from_f64_columns([
        ("t", columns[0].as_slice()),
        ("y", columns[1].as_slice()),
        ("z", columns[2].as_slice()),
    ])
    .unwrap();
    (data, expected)
}

/// The typed E-value pair must reproduce the `sensitivity.evalue` verdict without reading
/// report prose; both stay `None` when the refuter did not run.
fn assert_evalue_fields(result: &StudyResult, ran: bool) {
    let diagnostics = &result.estimate().as_effect().unwrap().diagnostics;
    if !ran {
        assert_eq!(diagnostics.evalue, None);
        assert_eq!(diagnostics.evalue_threshold, None);
        return;
    }
    let report = report(result, "sensitivity.evalue");
    assert_eq!(diagnostics.evalue, Some(report.comparison));
    let threshold = diagnostics.evalue_threshold.expect("threshold must accompany the evalue");
    assert_eq!(threshold, antecedent_validate::DEFAULT_EVALUE_THRESHOLD);
    assert_eq!(report.passed, report.comparison >= threshold, "the typed pair is the verdict");
}

/// Linear adjustment ATE: the fixture's analytic truth; cheap runs overlap and the E-value;
/// full adds the placebo treatment and the random common cause inside the pinned bands.
fn linear_adjustment(case: &Case) -> Result<Run, String> {
    let (data, expected) = linear_gaussian_ate();
    let truth = expected["true_ate"].as_f64().unwrap();
    let refuters = json(include_str!(
        "../../../../../assurance/verification/conformance/validate/refuters/expected.json"
    ));
    let bands = refuters["expected"].clone();
    assert_eq!(bands["original_ate"].as_f64().unwrap(), truth);
    let builder =
        with_dag(Study::tabular(data), dag(3, &[(2, 0), (2, 1), (0, 1)]), case.accepted())
            .query(AverageEffectQuery::binary_ate(vid(0), vid(1)))
            .inference(InferenceMode::Frequentist)
            .bootstrap_replicates(0);
    Ok(Run::new(builder, 7, move |case, result| {
        let suite = case.suite();
        assert!(result.posterior.is_none(), "Frequentist publishes no posterior");
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - truth).abs() < 1e-8, "ate {ate} vs {truth}");
        assert_evalue_fields(result, suite != RefuteSuite::None);
        match suite {
            RefuteSuite::None => assert!(result.refutations.is_empty()),
            RefuteSuite::Cheap => {
                let mut names = refuter_names(result);
                names.sort_unstable();
                assert_eq!(names, ["overlap.assessment", "sensitivity.evalue"]);
            }
            _ => {
                report(result, "overlap.assessment");
                report(result, "sensitivity.evalue");
                let placebo = report(result, "placebo.treatment");
                assert!(
                    placebo.refuted_ate.abs() < bands["placebo_abs_max"].as_f64().unwrap(),
                    "placebo effect {}",
                    placebo.refuted_ate
                );
                let rcc = report(result, "random.common_cause");
                assert!(
                    (rcc.refuted_ate - rcc.original_ate).abs()
                        < bands["random_common_cause_abs_delta_max"].as_f64().unwrap(),
                    "random common cause moved the ATE to {}",
                    rcc.refuted_ate
                );
            }
        }
    }))
}

// ------------------------------------------------------------------ functional effect

/// `(z, t, y, count)` cells, doubled so the table has 800 rows. Outcome risks by `(z, t)` are
/// .1 and .5 for `z = 0` and .5 and .9 for `z = 1`, and `P(z = 1) = 1/2`.
const CELLS: [(f64, f64, f64, usize); 8] = [
    (0.0, 0.0, 0.0, 270),
    (0.0, 0.0, 1.0, 30),
    (0.0, 1.0, 0.0, 50),
    (0.0, 1.0, 1.0, 50),
    (1.0, 0.0, 0.0, 50),
    (1.0, 0.0, 1.0, 50),
    (1.0, 1.0, 0.0, 30),
    (1.0, 1.0, 1.0, 270),
];

/// The back-door adjustment `sum_z P(z) (E[Y | t=1, z] - E[Y | t=0, z])`, enumerated from the
/// cell counts.
fn adjustment_truth() -> f64 {
    let total: f64 = CELLS.iter().map(|c| c.3 as f64).sum();
    let mut effect = 0.0;
    for z_level in [0.0, 1.0] {
        let p_z =
            CELLS.iter().filter(|c| same(c.0, z_level)).map(|c| c.3 as f64).sum::<f64>() / total;
        let mean_y = |t_level: f64| {
            let n: f64 = CELLS
                .iter()
                .filter(|c| same(c.0, z_level) && same(c.1, t_level))
                .map(|c| c.3 as f64)
                .sum();
            let ones: f64 = CELLS
                .iter()
                .filter(|c| same(c.0, z_level) && same(c.1, t_level) && same(c.2, 1.0))
                .map(|c| c.3 as f64)
                .sum();
            ones / n
        };
        effect += p_z * (mean_y(1.0) - mean_y(0.0));
    }
    effect
}

/// The unadjusted contrast `E[Y | t=1] - E[Y | t=0]`.
fn naive_contrast() -> f64 {
    let mean_y = |t_level: f64| {
        let n: f64 = CELLS.iter().filter(|c| same(c.1, t_level)).map(|c| c.3 as f64).sum();
        let ones: f64 =
            CELLS.iter().filter(|c| same(c.1, t_level) && same(c.2, 1.0)).map(|c| c.3 as f64).sum();
        ones / n
    };
    mean_y(1.0) - mean_y(0.0)
}

fn functional_effect(case: &Case) -> Result<Run, String> {
    let truth = adjustment_truth();
    assert!((truth - 0.4).abs() < 1e-12, "enumerated truth {truth}");
    assert!((naive_contrast() - 0.6).abs() < 1e-12, "the design must be confounded");
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for (zv, tv, yv, count) in CELLS {
        for _ in 0..count {
            z.push(zv);
            t.push(tv);
            y.push(yv);
        }
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let bayesian = case.bayesian();
    let builder =
        with_dag(Study::tabular(data), dag(3, &[(2, 0), (2, 1), (0, 1)]), case.accepted())
            .query(AverageEffectQuery::binary_ate(vid(0), vid(1)))
            .identifier(IdentifierId::GeneralId)
            .estimator(EstimatorId::FunctionalEffect)
            .inference(if bayesian {
                InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(1_024))
            } else {
                InferenceMode::Frequentist
            })
            .bootstrap_replicates(0);
    // The Monte-Carlo standard error of the mean of 1 024 draws on 800 rows is about 1e-3, so
    // the band 0.01 is several standard errors wide while still failing a 0.05 bias or the
    // confounded 0.6.
    let tolerance = if bayesian { 0.01 } else { 1e-9 };
    Ok(Run::new(builder, 2_203, move |case, result| {
        assert!(
            (result.effect() - truth).abs() < tolerance,
            "estimate {} vs enumerated {truth}",
            result.effect()
        );
        assert_eq!(result.posterior.is_some(), bayesian, "posterior presence");
        assert_eq!(result.refutations.is_empty(), case.suite() == RefuteSuite::None);
    }))
}

// ------------------------------------------------------------------ front door

/// Columns `t, y, m`: the exact 4000-row population of `U ~ Bern(.5)`,
/// `P(T=1|U) = .1 + .5U`, `P(M=1|T) = .1 + .7T`, `P(Y=1|M,U) = .05 + .9MU` with `U` dropped.
fn frontdoor_table() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut t, mut m, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for u in [0.0_f64, 1.0] {
        for ti in [0.0_f64, 1.0] {
            let pt = if same(ti, 1.0) { 0.1 + 0.5 * u } else { 0.9 - 0.5 * u };
            for mi in [0.0_f64, 1.0] {
                let pm = if same(mi, 1.0) { 0.1 + 0.7 * ti } else { 0.9 - 0.7 * ti };
                for yi in [0.0_f64, 1.0] {
                    let py1 = 0.05 + 0.9 * mi * u;
                    let py = if same(yi, 1.0) { py1 } else { 1.0 - py1 };
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "the rounded expected count is a small non-negative integer"
                    )]
                    let count = (0.5 * pt * pm * py * 4000.0).round() as usize;
                    t.extend(std::iter::repeat_n(ti, count));
                    m.extend(std::iter::repeat_n(mi, count));
                    y.extend(std::iter::repeat_n(yi, count));
                }
            }
        }
    }
    assert_eq!(t.len(), 4000);
    (t, y, m)
}

/// `E[Y | do(t = level)]` from the counts: `sum_m P(m | level) sum_t' P(t') P(Y = 1 | t', m)`.
fn frontdoor_mean(level: f64) -> f64 {
    let (t, y, m) = frontdoor_table();
    let n = t.len() as f64;
    let count = |pred: &dyn Fn(usize) -> bool| (0..t.len()).filter(|&i| pred(i)).count() as f64;
    let mut total = 0.0;
    for mi in [0.0, 1.0] {
        let p_m = count(&|i| same(t[i], level) && same(m[i], mi)) / count(&|i| same(t[i], level));
        let mut inner = 0.0;
        for ti in [0.0, 1.0] {
            let p_t = count(&|i| same(t[i], ti)) / n;
            let p_y = count(&|i| same(t[i], ti) && same(m[i], mi) && same(y[i], 1.0))
                / count(&|i| same(t[i], ti) && same(m[i], mi));
            inner += p_t * p_y;
        }
        total += p_m * inner;
    }
    total
}

fn frontdoor_functional(case: &Case) -> Result<Run, String> {
    let truth = frontdoor_mean(1.0) - frontdoor_mean(0.0);
    assert!((truth - 0.315).abs() < 1e-12, "functional from counts {truth}");
    let (t, y, m) = frontdoor_table();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("m", m.as_slice()),
    ])
    .unwrap();
    let builder = with_dag(Study::tabular(data), dag(3, &[(0, 2), (2, 1)]), case.accepted())
        .query(AverageEffectQuery::with_levels(vid(0), vid(1), 0.0, 1.0))
        .identifier(IdentifierId::Frontdoor)
        .estimator(EstimatorId::FrontDoorFunctional)
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 43, move |_case, result| {
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - truth).abs() < 1e-9, "ate {ate} vs functional {truth}");
    }))
}

/// Independent references on the exact fixture columns, computed with numpy (`a * b` with `a`
/// the slope of the mediator on the treatment and `b` the mediator coefficient of the outcome on
/// the mediator and treatment; the instrument covariance ratio `cov(z, y) / cov(z, t)`). The
/// naive estimates on the same columns give 1.3989 (outcome on treatment, front door) and
/// 2.9135 (outcome on treatment, IV), so a route that ignores its identification strategy fails.
const FRONTDOOR_REFERENCE: f64 = 1.397_384_939_760_580_2;
const IV_REFERENCE: f64 = 1.993_429_330_350_900_8;

fn frontdoor_linear_data() -> TabularData {
    let n = 2_000;
    let (mut treatment, mut mediator, mut outcome) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let t = (i % 2) as f64;
        let u = ((i * 37 % 101) as f64 - 50.0) / 100.0;
        let m = 0.7 * t + u;
        treatment.push(t);
        mediator.push(m);
        outcome.push(2.0 * m + ((i * 13 % 47) as f64 - 23.0) / 100.0);
    }
    table(&[
        ("t", RoleHint::TreatmentCandidate, treatment),
        ("m", RoleHint::Context, mediator),
        ("y", RoleHint::OutcomeCandidate, outcome),
    ])
}

fn frontdoor_two_stage(case: &Case) -> Result<Run, String> {
    let data = frontdoor_linear_data();
    let graph = Dag::from_named_edges(data.schema(), &[("t", "m"), ("m", "y")]).unwrap();
    let builder = Study::tabular(data)
        .query(AverageEffectQuery::with_levels(vid(0), vid(2), 0.0, 1.0))
        .identifier(IdentifierId::Frontdoor)
        .estimator(FrontDoorTwoStage::new().with_bootstrap_replicates(0));
    let builder = if case.accepted() {
        builder.graph(AcceptedGraph::from(graph))
    } else {
        builder.graph(graph)
    };
    Ok(Run::new(builder, 810, move |_case, result| {
        assert!(
            (result.effect() - FRONTDOOR_REFERENCE).abs() < 1e-9,
            "effect {} vs reference {FRONTDOOR_REFERENCE}",
            result.effect()
        );
    }))
}

// ------------------------------------------------------------------ instrument

fn iv_linear_data() -> TabularData {
    let n = 1_600;
    let (mut treatment, mut outcome, mut instrument) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let z = (i % 2) as f64;
        let u = ((i * 37 % 101) as f64 - 50.0) / 30.0;
        let t = 0.6 * z + u;
        instrument.push(z);
        treatment.push(t);
        outcome.push(2.0 * t + u);
    }
    table(&[
        ("t", RoleHint::TreatmentCandidate, treatment),
        ("y", RoleHint::OutcomeCandidate, outcome),
        ("z", RoleHint::Context, instrument),
    ])
}

/// Two-stage least squares and the Wald ratio against the instrument covariance ratio
/// `cov(z, y) / cov(z, t)`.
fn instrument(case: &Case, wald: bool) -> Result<Run, String> {
    let data = iv_linear_data();
    let graph = Dag::from_named_edges(data.schema(), &[("z", "t"), ("t", "y")]).unwrap();
    let estimator: EstimatorSpec = if wald {
        WaldIv::new().with_se_kind(AnalyticSeKind::Hc1).into()
    } else {
        TwoStageLeastSquares::new().with_se_kind(AnalyticSeKind::Hc1).into()
    };
    let builder = Study::tabular(data)
        .query(AverageEffectQuery::with_levels(vid(0), vid(1), 0.0, 1.0))
        .identifier(IdentifierId::Iv)
        .estimator(estimator);
    let builder = if case.accepted() {
        builder.graph(AcceptedGraph::from(graph))
    } else {
        builder.graph(graph)
    };
    Ok(Run::new(builder, 811, move |_case, result| {
        assert!(
            (result.effect() - IV_REFERENCE).abs() < 1e-9,
            "effect {} vs reference {IV_REFERENCE}",
            result.effect()
        );
        assert_eq!(
            result.estimate().as_effect().unwrap().uncertainty.analytic.kind,
            Some(AnalyticSeKind::Hc1)
        );
    }))
}

// ------------------------------------------------------------------ regression discontinuity

/// `y = 1 + 0.4 r + 2 t` with `t = 1{r >= 0}` on 200 rows; the running variable is the
/// column `z`, so the jump at the cutoff 0 is exactly 2.
fn rd_sharp(case: &Case) -> Result<Run, String> {
    let running: Vec<f64> = (0..200).map(|i| (f64::from(i) - 99.5) / 100.0).collect();
    let treatment: Vec<f64> = running.iter().map(|r| f64::from(*r >= 0.0)).collect();
    let outcome: Vec<f64> =
        running.iter().zip(&treatment).map(|(r, t)| 1.0 + 0.4 * r + 2.0 * t).collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", running.as_slice()),
    ])
    .unwrap();
    let builder =
        with_dag(Study::tabular(data), dag(3, &[(2, 0), (2, 1), (0, 1)]), case.accepted())
            .query(AverageEffectQuery::binary_ate(vid(0), vid(1)))
            .identifier(IdentifierId::RdSharp)
            .estimator(EstimatorId::RdSharp)
            .rd_config(vid(2), 0.0, 0.8)
            .bootstrap_replicates(0);
    Ok(Run::new(builder, 72, move |_case, result| {
        assert!((result.effect() - 2.0).abs() < 1e-8, "effect={}", result.effect());
    }))
}

// ------------------------------------------------------------------ randomized quantile

const NORMAL_975: f64 = 1.959_963_984_540_054;

/// The control arm carries the outcomes 1, ..., 20 and the treated arm 3, ..., 22 under the
/// graph `t -> y` (no adjustment): the treated law is the control law shifted by two, so the
/// median effect is 2, and every row influence of the difference is `+-19`, so the standard
/// error is `19 / sqrt(39)`.
fn randomized_quantile(case: &Case) -> Result<Run, String> {
    if case.suite() != RefuteSuite::None {
        return Err(case.no_design());
    }
    let mut outcome: Vec<f64> = (1..=20).map(f64::from).collect();
    outcome.extend((3..=22).map(f64::from));
    let mut treatment = vec![0.0; 20];
    treatment.extend(vec![1.0; 20]);
    let data =
        TabularData::from_f64_columns([("t", treatment.as_slice()), ("y", outcome.as_slice())])
            .unwrap();
    let query = AverageEffectQuery::binary_ate(vid(0), vid(1))
        .with_outcome_functional(OutcomeFunctional::quantile(0.5));
    let builder = with_dag(Study::tabular(data), dag(2, &[(0, 1)]), case.accepted())
        .query(query)
        .estimator(EstimatorId::RandomizedQuantile)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 2_204, move |_case, result| {
        let effect = result.estimate().as_effect().unwrap();
        assert!((effect.ate - 2.0).abs() < 1e-9, "estimate {} vs 2", effect.ate);
        // Sparsity density 1/19 in each arm, every row influence +-19.
        let se = 19.0 / 39.0_f64.sqrt();
        assert!(
            (effect.uncertainty.analytic.se - se).abs() < 1e-9,
            "se {} vs {se}",
            effect.uncertainty.analytic.se
        );
        // The reported 95% interval is the normal interval around the estimate.
        let (lower, upper) = (effect.ate - NORMAL_975 * se, effect.ate + NORMAL_975 * se);
        let radius = NORMAL_975 * effect.uncertainty.analytic.se;
        assert!(((effect.ate - radius) - lower).abs() < 1e-9, "lower end");
        assert!(((effect.ate + radius) - upper).abs() < 1e-9, "upper end");
        assert!(result.posterior.is_none(), "unexpected posterior");
        assert!(result.refutations.is_empty(), "refutations");
    }))
}

// ------------------------------------------------------------------ Bayesian estimators

fn bayes(n_draws: usize, prior_scale: f64) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws).prior_scale(prior_scale))
}

/// Bayesian cheap/full attach prior and posterior predictive checks; full also runs prior
/// sensitivity. `none` runs no report of any kind.
fn assert_bayesian_validation(result: &StudyResult, suite: RefuteSuite) {
    let has = |kind| result.predictive_checks.iter().any(|c| c.kind == kind);
    let sensitivity = result.posterior.as_ref().and_then(|p| p.prior_sensitivity.as_ref());
    if suite == RefuteSuite::None {
        assert!(result.refutations.is_empty(), "none runs no refuter");
        assert!(result.predictive_checks.is_empty(), "none runs no PPC");
        assert!(sensitivity.is_none(), "none runs no prior sensitivity");
    } else {
        assert!(!result.refutations.is_empty(), "refuters must run");
        assert!(has(PredictiveCheckKind::Prior), "prior PPC must run");
        assert!(has(PredictiveCheckKind::Posterior), "posterior PPC must run");
        assert_eq!(
            sensitivity.is_some(),
            suite == RefuteSuite::Full,
            "prior sensitivity runs under full only"
        );
    }
}

/// The pin `bayesian/shared_functional_ate` (`Y = 2T + 0.5Z`): the posterior mean is the
/// structural ATE.
fn bayesian_gcomp(case: &Case) -> Result<Run, String> {
    let expected = json(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/shared_functional_ate/expected.json"
    ));
    let truth = expected["true_ate"].as_f64().unwrap();
    let tolerance = expected["tolerance"].as_f64().unwrap();
    let n = 80;
    let z: Vec<f64> = (0..n).map(|i| f64::from(i) * 0.1).collect();
    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let y: Vec<f64> = t.iter().zip(&z).map(|(t, z)| truth * t + 0.5 * z).collect();
    let data = TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let builder =
        with_dag(Study::tabular(data), dag(3, &[(0, 1), (0, 2), (1, 2)]), case.accepted())
            .query(AverageEffectQuery::binary_ate(vid(1), vid(2)))
            .estimator(EstimatorId::BayesianGcomp)
            .inference(bayes(400, 100.0))
            .bootstrap_replicates(0);
    Ok(Run::new(builder, 5, move |case, result| {
        let posterior = result.posterior.as_ref().expect("Bayesian posterior");
        let mean = posterior.summaries.mean[posterior.effect_column().unwrap()];
        assert!((mean - truth).abs() < tolerance.min(1e-3), "posterior mean {mean}");
        assert!((result.estimate().as_effect().unwrap().ate - mean).abs() < 1e-12);
        assert_bayesian_validation(result, case.suite());
    }))
}

/// Mean of at least 2 000 posterior draws of a posterior with sd at most 1e-2, six standard
/// errors, plus the prior-shrinkage bound.
const DRAW_MEAN_TOLERANCE: f64 = 6.0 * 1e-2 / 44.721_359_549_995_79 + 1e-6;
/// Draws requested from the conjugate Bayesian cells.
const DRAWS: usize = 4_000;

/// The conjugate normal posterior of the quadratic-basis outcome model on the noise-free law
/// `y = 2 t + z`; the prior scale 1000 shrinks the coefficients by less than 1e-6 relative to
/// the Gram diagonal.
fn bayesian_basis_gcomp(case: &Case) -> Result<Run, String> {
    let truth = cells::confounded_truth();
    let coordinate = coordinate(case)?;
    let design = cells::Design::confounded();
    let builder = cells::study_for(&coordinate, &design)
        .query(CausalQuery::AverageEffect(cells::binary_query(&coordinate, &design)))
        .estimator(EstimatorSpec::Default(EstimatorId::BayesianBasisGcomp))
        .inference(bayes(DRAWS, 1_000.0));
    Ok(Run::new(builder, 43, move |_case, result| {
        cells::assert_coordinate(
            &coordinate,
            "bayesian.basis.gcomp",
            result,
            truth,
            &cells::UNKNOWN_TRUTH,
            DRAW_MEAN_TOLERANCE,
        );
        // The Monte-Carlo bound assumes a posterior sd below 1e-2 (4 000 draws >= 2 000).
        let posterior = result.posterior.as_ref().expect("posterior");
        let column = posterior.effect_column().unwrap();
        assert!(posterior.summaries.sd[column] < 1e-2, "posterior sd");
    }))
}

fn constant_arm(t: f64, _z: f64) -> f64 {
    2.0 * t
}

fn constant_arm_unknown(_era: f64, t: f64) -> f64 {
    t
}

/// The cross-fitted orthogonal ATE on a design whose outcome is constant within each
/// treatment arm (`y = 2 t`, `z` only causes `t`): every weighted ridge fit of a constant is
/// that constant, every residual vanishes, and every draw equals the contrast 2.
fn bayesian_robust_ate(case: &Case) -> Result<Run, String> {
    let truth = cells::stratified_truth_with(constant_arm);
    assert!((truth - 2.0).abs() < 1e-12, "design truth {truth}");
    let coordinate = coordinate(case)?;
    let design = cells::Design {
        main: cells::table_with(constant_arm),
        unknown: cells::unknown_table_with(constant_arm_unknown),
        ..cells::Design::confounded()
    };
    let builder = cells::study_for(&coordinate, &design)
        .query(CausalQuery::AverageEffect(cells::binary_query(&coordinate, &design)))
        .estimator(EstimatorSpec::Default(EstimatorId::BayesianRobustAte))
        .inference(bayes(100, 1_000.0));
    Ok(Run::new(builder, 41, move |_case, result| {
        cells::assert_coordinate(
            &coordinate,
            "bayesian.robust_ate",
            result,
            truth,
            &cells::UNKNOWN_TRUTH,
            1e-6,
        );
    }))
}

const CONTROL: [f64; 12] = [0.4, 0.8, 1.1, 1.3, 1.7, 2.2, 2.4, 2.9, 3.3, 3.6, 4.1, 4.6];
const ACTIVE: [f64; 12] = [0.9, 1.4, 1.8, 2.1, 2.6, 2.8, 3.1, 3.4, 3.9, 4.3, 4.4, 4.8];
const GRID: [f64; 6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
const CONCENTRATION: f64 = 0.5;

/// Posterior mean of the CDF at each grid point under a symmetric Dirichlet prior on the
/// `grid.len() + 1` bins: `(concentration * bins so far + count below) / (concentration *
/// bins + n)`.
fn dirichlet_cdf_mean(values: &[f64]) -> Vec<f64> {
    let bins = GRID.len() + 1;
    let total = CONCENTRATION * bins as f64 + values.len() as f64;
    GRID.iter()
        .enumerate()
        .map(|(k, &threshold)| {
            let below = values.iter().filter(|&&v| v < threshold).count() as f64;
            (CONCENTRATION * (k + 1) as f64 + below) / total
        })
        .collect()
}

/// The Dirichlet-multinomial posterior of the binned outcome law has closed-form CDF means at
/// the grid, computed here from the raw outcomes (no draws involved).
fn bayesian_randomized_quantile(case: &Case) -> Result<Run, String> {
    // Hand check of the closed form against the counted bins of the committed reference
    // (control 0,2,3,3,2,2,0; treated 0,1,2,3,3,3,0; total mass 15.5).
    for (got, want) in
        dirichlet_cdf_mean(&CONTROL).iter().zip([0.5, 3.0, 6.5, 10.0, 12.5, 15.0].map(|a| a / 15.5))
    {
        assert!((got - want).abs() < 1e-12, "control {got} vs {want}");
    }
    for (got, want) in
        dirichlet_cdf_mean(&ACTIVE).iter().zip([0.5, 2.0, 4.5, 8.0, 11.5, 15.0].map(|a| a / 15.5))
    {
        assert!((got - want).abs() < 1e-12, "treated {got} vs {want}");
    }
    let control_cdf = dirichlet_cdf_mean(&CONTROL);
    let treated_cdf = dirichlet_cdf_mean(&ACTIVE);
    // Columns `t, y, w`; `w` alternates and is independent of both `t` and `y`.
    let mut outcome = CONTROL.to_vec();
    outcome.extend(ACTIVE);
    let mut treatment = vec![0.0; CONTROL.len()];
    treatment.extend(vec![1.0; ACTIVE.len()]);
    let w: Vec<f64> = (0..outcome.len()).map(|i| f64::from(u8::try_from(i % 2).unwrap())).collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("w", w.as_slice()),
    ])
    .unwrap();
    let mut query = AverageEffectQuery::binary_ate(vid(0), vid(1));
    query.outcome_functional = OutcomeFunctional::quantile(0.5);
    let config = BayesianConfig::conjugate().n_draws(4_000).design_model(
        DesignPosteriorModel::QuantileGrid {
            thresholds: Arc::from(GRID),
            bin_concentration: CONCENTRATION,
        },
    );
    let builder = with_dag(Study::tabular(data), cells::dag_of(3, &[(0, 1)]), case.accepted())
        .query(CausalQuery::AverageEffect(query))
        .estimator(EstimatorSpec::Default(EstimatorId::BayesianRandomizedQuantile))
        .inference(InferenceMode::Bayesian(config));
    Ok(Run::new(builder, 9, move |_case, result| {
        let row = result.posterior_row().expect("no posterior row");
        for (got, want) in row.vectors["control_cdf_mean"].iter().zip(&control_cdf) {
            assert!((got - want).abs() < 1e-12, "control cdf {got} vs {want}");
        }
        for (got, want) in row.vectors["treated_cdf_mean"].iter().zip(&treated_cdf) {
            assert!((got - want).abs() < 1e-12, "treated cdf {got} vs {want}");
        }
    }))
}

/// Joint Bayesian IV with a fixed loading on the 1200-row design `t = 0.6 z + u`,
/// `y = 2 t + u`; the exact sample instrument ratio is 2.00277 and the confounded OLS slope
/// 2.914, so a posterior mean within 0.02 of the structural effect separates the two.
fn bayesian_iv(case: &Case) -> Result<Run, String> {
    let expected = json(include_str!(
        "../../../../../assurance/verification/conformance/estimate/bayesian_iv/expected.json"
    ));
    let truth = expected["true_structural_effect"].as_f64().unwrap();
    let n = 1200;
    let z: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let u: Vec<f64> = (0..n).map(|i| ((i % 17) as f64 - 8.0) / 5.0).collect();
    let t: Vec<f64> = (0..n).map(|i| 0.6 * z[i] + u[i]).collect();
    let y: Vec<f64> = (0..n).map(|i| 2.0 * t[i] + u[i]).collect();
    let data = table(&[
        ("t", RoleHint::TreatmentCandidate, t),
        ("y", RoleHint::OutcomeCandidate, y),
        ("z", RoleHint::Context, z),
    ]);
    let builder = with_dag(Study::tabular(data), dag(3, &[(2, 0), (0, 1)]), case.accepted())
        .query(AverageEffectQuery::with_levels(vid(0), vid(1), 0.0, 1.0))
        .identifier(IdentifierId::Iv)
        .estimator(EstimatorId::BayesianIvJointLinear)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)));
    Ok(Run::new(builder, 81, move |_case, result| {
        assert!(
            (result.estimate().as_effect().unwrap().ate - truth).abs() < 0.02,
            "{}",
            result.estimate().as_effect().unwrap().ate
        );
        let posterior = result.posterior.as_ref().unwrap();
        assert_eq!(posterior.draws.n_draws, 512);
        assert!(posterior.summaries.q025[0] < truth && posterior.summaries.q975[0] > truth);
    }))
}

const RD_N: usize = 400;
const RD_BANDWIDTH: f64 = 0.8;
const RD_PRIOR_SD: f64 = 20.0;
const RD_DRAWS: usize = 20_000;

fn rd_columns() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let r: Vec<f64> = (0..RD_N).map(|i| (i as f64 - 200.0) / 100.0).collect();
    let t: Vec<f64> = r.iter().map(|x| f64::from(*x >= 0.0)).collect();
    let y: Vec<f64> = (0..RD_N)
        .map(|i| 1.0 + 2.5 * t[i] + 0.8 * r[i] + 1.2 * t[i] * r[i] + ((i % 5) as f64 - 2.0) * 0.01)
        .collect();
    (t, y, r)
}

/// Solve `a x = b` (4x4) by Gaussian elimination with partial pivoting.
fn solve(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> [f64; 4] {
    for p in 0..4 {
        let piv = (p..4).max_by(|&u, &v| a[u][p].abs().total_cmp(&a[v][p].abs())).unwrap();
        a.swap(p, piv);
        b.swap(p, piv);
        for r in p + 1..4 {
            let f = a[r][p] / a[p][p];
            for c in p..4 {
                let v = a[p][c];
                a[r][c] -= f * v;
            }
            b[r] -= f * b[p];
        }
    }
    let mut x = [0.0; 4];
    for r in (0..4).rev() {
        x[r] = (b[r] - (r + 1..4).map(|c| a[r][c] * x[c]).sum::<f64>()) / a[r][r];
    }
    x
}

/// Exact posterior mean and sd of the jump of `y ~ 1 + T + x + T x` on the rows with
/// `|x| <= h` under an independent `N(0, v sd^2)` prior on each coefficient: the ridge system
/// `(X'X + I / sd^2) beta = X'y` solved by Gaussian elimination from the rows.
fn exact_rd_posterior() -> (f64, f64) {
    let (t, y, r) = rd_columns();
    let mut gram = [[0.0; 4]; 4];
    let mut moment = [0.0; 4];
    let mut rows = Vec::new();
    for i in 0..RD_N {
        if r[i].abs() <= RD_BANDWIDTH {
            let row = [1.0, t[i], r[i], t[i] * r[i]];
            for a in 0..4 {
                moment[a] += row[a] * y[i];
                for b in 0..4 {
                    gram[a][b] += row[a] * row[b];
                }
            }
            rows.push((row, y[i]));
        }
    }
    for (a, gram_row) in gram.iter_mut().enumerate().take(4) {
        gram_row[a] += 1.0 / (RD_PRIOR_SD * RD_PRIOR_SD);
    }
    let beta = solve(gram, moment);
    let rss: f64 = rows
        .iter()
        .map(|(row, yi)| (yi - (0..4).map(|j| row[j] * beta[j]).sum::<f64>()).powi(2))
        .sum();
    let v = (rss / (rows.len() - 4) as f64).max(1e-12);
    let column = solve(gram, [0.0, 1.0, 0.0, 0.0]);
    (beta[1], (v * column[1]).sqrt())
}

/// The mean of 20 000 posterior draws against the exact ridge posterior mean to six
/// Monte-Carlo standard errors. The posterior depends on the rows and the prior only, so the
/// structure source (supplied or accepted) does not move it.
fn bayesian_rd(case: &Case) -> Result<Run, String> {
    let (mean, sd) = exact_rd_posterior();
    assert!((mean - 2.5).abs() < 0.05, "exact posterior mean {mean} is near the structural jump");
    let tolerance = 6.0 * sd / (RD_DRAWS as f64).sqrt() + 1e-9;
    let (t, y, r) = rd_columns();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap();
    let builder =
        with_dag(Study::tabular(data), dag(3, &[(2, 0), (0, 1), (2, 1)]), case.accepted())
            .query(AverageEffectQuery::binary_ate(vid(0), vid(1)))
            .identifier(IdentifierId::RdSharp)
            .estimator(EstimatorId::BayesianRdLocalLinear)
            .rd_config(vid(2), 0.0, RD_BANDWIDTH)
            .inference(bayes(RD_DRAWS, RD_PRIOR_SD));
    Ok(Run::new(builder, 9, move |_case, result| {
        let got = result.estimate().as_effect().unwrap().ate;
        assert!(
            (got - mean).abs() <= tolerance,
            "posterior mean {got} vs exact {mean} (tolerance {tolerance})"
        );
    }))
}
