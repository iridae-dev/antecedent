//! Scenario evidence for the trial-to-target transport route and the ADMG average effect: the
//! declarations a user can make about weights, missing values, dependence and degenerate
//! designs are each honoured with a known answer or refused with a typed reason.
//!
//! The reference is the contrast counted by hand from the supplied probabilities:
//! `sum over trial rows of (+-1) (1 - s) / (s * arm probability) * y`, divided by the number
//! of target rows.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{
    CausalError, RefuteSuite, ScoreDependence, Study, StudyBuilder, StudyResult, TransportTrialSpec,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ContinuousDomain, DeclaredSamplingDesign, ExecutionContext,
    GridSpec, ResponseFunctional, ResponseQuery, TransportQuery, VariableId,
};
use antecedent_data::{MissingDeclaration, MissingPolicy, TabularData};
use antecedent_estimate::{LinearAdjustmentAte, SamplingWeights};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_test_support::within;

fn run_on_large_stack(run: impl FnOnce() + Send + 'static) {
    antecedent::support::caller_thread()
        .stack_size(64 * 1024 * 1024)
        .spawn(run)
        .unwrap()
        .join()
        .expect("body panicked");
}

fn query() -> TransportQuery {
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from([0.0, 1.0])),
        ),
    });
    TransportQuery::new(response, "trial", "target", [VariableId::from_raw(0)])
}

fn spec() -> TransportTrialSpec {
    TransportTrialSpec {
        trial: VariableId::from_raw(2),
        selection_probability: VariableId::from_raw(3),
        treatment_probability: VariableId::from_raw(4),
    }
}

const ROWS: usize = 40;
const SELECTION: f64 = 0.5;
const PROPENSITY: f64 = 0.5;

/// Columns `a, y, trial, s, e`: arms alternate, the trial is rows 0 and 1 of every four, and
/// `y = 2 a + a small deterministic wobble`.
fn columns() -> [Vec<f64>; 5] {
    let a: Vec<f64> = (0..ROWS).map(|i| f64::from(u8::from(i % 2 == 0))).collect();
    let y: Vec<f64> = (0..ROWS).map(|i| 2.0 * a[i] + 0.1 * ((i * 7 % 5) as f64 - 2.0)).collect();
    let trial: Vec<f64> = (0..ROWS).map(|i| f64::from(u8::from(i % 4 < 2))).collect();
    [a, y, trial, vec![SELECTION; ROWS], vec![PROPENSITY; ROWS]]
}

fn table(columns: &[Vec<f64>; 5]) -> TabularData {
    TabularData::from_f64_columns([
        ("a", columns[0].as_slice()),
        ("y", columns[1].as_slice()),
        ("trial", columns[2].as_slice()),
        ("s", columns[3].as_slice()),
        ("e", columns[4].as_slice()),
    ])
    .unwrap()
}

/// The contrast counted by hand from the columns, independent of the product.
fn counted(columns: &[Vec<f64>; 5]) -> f64 {
    let targets = columns[2].iter().filter(|&&member| member == 0.0).count() as f64;
    let total: f64 = (0..ROWS)
        .filter(|&row| within(columns[2][row], 1.0, 0.0))
        .map(|row| {
            let (sign, arm) = if within(columns[0][row], 1.0, 0.0) {
                (1.0, PROPENSITY)
            } else {
                (-1.0, 1.0 - PROPENSITY)
            };
            sign * (1.0 - SELECTION) / (SELECTION * arm) * columns[1][row]
        })
        .sum();
    total / targets
}

fn study(
    data: TabularData,
    configure: impl FnOnce(StudyBuilder) -> StudyBuilder,
) -> Result<Study, CausalError> {
    let mut admg = Admg::with_variables(5);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    configure(
        Study::tabular(data)
            .graph(admg)
            .query(CausalQuery::Transport(query()))
            .selection_targets(Arc::from([]))
            .transport_trial(spec())
            .refute(RefuteSuite::None),
    )
    .build()
}

fn go(
    data: TabularData,
    configure: impl FnOnce(StudyBuilder) -> StudyBuilder,
) -> Result<StudyResult, CausalError> {
    study(data, configure)?.run(&ExecutionContext::for_tests(5))
}

fn ate(result: &StudyResult) -> f64 {
    result.estimate().as_effect().unwrap().ate
}

fn refusal(result: Result<StudyResult, CausalError>, what: &str) -> CausalError {
    result.err().unwrap_or_else(|| panic!("{what}: an estimate was published"))
}

/// Assert the refusal is an invalid-argument refusal carrying the registered `detail`.
fn assert_invalid_argument(error: &CausalError, detail: &str) {
    assert_eq!(error.reason_code(), Some("invalid_argument"), "{error}");
    assert_eq!(error.detail(), Some(detail), "{error}");
}

fn weights() -> Vec<f64> {
    (0..ROWS).map(|i| 1.0 + (i % 3) as f64).collect()
}

#[test]
fn cells_05_the_transport_baseline_equals_the_hand_counted_contrast() {
    run_on_large_stack(|| {
        let base = columns();
        let want = counted(&base);
        assert!((want - 2.0).abs() < 0.2, "{want}");
        let got = ate(&go(table(&base), |b| b).unwrap());
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    });
}

#[test]
fn cells_05_transport_weights_are_read_and_the_probabilities_are_its_design_weights() {
    run_on_large_stack(|| {
        // Observation weights on the table are read: the contrast is the weighted ratio
        // `sum over trial rows of w (+-1) (1 - s) / (s arm) y / sum over target rows of w`.
        let base = columns();
        let w = weights();
        let targets: f64 = (0..ROWS).filter(|&row| base[2][row] == 0.0).map(|row| w[row]).sum();
        let by_hand: f64 = (0..ROWS)
            .filter(|&row| within(base[2][row], 1.0, 0.0))
            .map(|row| {
                let (sign, arm) = if within(base[0][row], 1.0, 0.0) {
                    (1.0, PROPENSITY)
                } else {
                    (-1.0, 1.0 - PROPENSITY)
                };
                w[row] * sign * (1.0 - SELECTION) / (SELECTION * arm) * base[1][row]
            })
            .sum::<f64>()
            / targets;
        let data = table(&base).with_weights(Arc::from(w)).unwrap();
        let got = ate(&go(data, |b| b).unwrap());
        assert!((got - by_hand).abs() < 1e-12, "{got} vs {by_hand}");
        assert!((got - counted(&base)).abs() > 1e-6, "the weights moved nothing");
        // Constant weights leave the contrast and its error where the unweighted rows have them.
        let unweighted = go(table(&base), |b| b).unwrap();
        let constant =
            go(table(&base).with_weights(Arc::from(vec![3.0; ROWS])).unwrap(), |b| b).unwrap();
        let se =
            |result: &StudyResult| result.estimate().as_effect().unwrap().uncertainty.analytic.se;
        assert!((ate(&constant) - ate(&unweighted)).abs() < 1e-12);
        assert!((se(&constant) - se(&unweighted)).abs() < 1e-12);
        // An estimator the transport route does not run is refused for the quantity, with or
        // without weights declared on it.
        let declared = SamplingWeights::new(weights()).unwrap();
        let error = refusal(
            go(table(&columns()), |b| {
                b.estimator(LinearAdjustmentAte::new().with_sampling_weights(declared))
            }),
            "estimator weights",
        );
        assert_eq!(error.reason_code(), Some("strategy_incompatible"), "{error}");
        // The route's own weights are the supplied probabilities: halving the selection
        // probability moves the contrast to the hand count.
        let mut skewed = columns();
        skewed[3] = vec![0.25; ROWS];
        let (a, y, trial) = (&skewed[0], &skewed[1], &skewed[2]);
        let targets = trial.iter().filter(|&&member| member == 0.0).count() as f64;
        let by_hand: f64 = (0..ROWS)
            .filter(|&row| within(trial[row], 1.0, 0.0))
            .map(|row| {
                let sign = if within(a[row], 1.0, 0.0) { 1.0 } else { -1.0 };
                sign * (1.0 - 0.25) / (0.25 * 0.5) * y[row]
            })
            .sum::<f64>()
            / targets;
        let got = ate(&go(table(&skewed), |b| b).unwrap());
        assert!((got - by_hand).abs() < 1e-12, "{got} vs {by_hand}");
    });
}

#[test]
fn cells_05_transport_missing_values_are_refused_never_read_as_a_value() {
    run_on_large_stack(|| {
        let base = columns();
        let want = counted(&base);
        // A declared policy is refused: the route reads its rows in its own way.
        for policy in [MissingPolicy::CompleteCase, MissingPolicy::ErrorOnMissing] {
            let error = refusal(
                go(table(&base), |b| b.missing(MissingDeclaration::new(policy))),
                "missing declaration",
            );
            assert_eq!(error.reason_code(), Some("missing_policy_not_applicable"), "{error}");
        }
        // Row 5 is a control row of the trial (y = -0.2), row 4 a treated one, row 2 a target row.
        let mut hole = columns();
        hole[1][5] = f64::NAN;
        let error = refusal(go(table(&hole), |b| b), "a missing trial outcome");
        assert_invalid_argument(
            &error,
            antecedent_core::reason_details::transport_design::OUTCOME_NOT_FINITE,
        );
        // The outcome of a target row is never read.
        let mut target_outcome = columns();
        target_outcome[1][2] = f64::NAN;
        let got = ate(&go(table(&target_outcome), |b| b).unwrap());
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        // The treatment of a trial row and the trial indicator are read as yes/no, so a
        // missing value would silently become "treated" or "in the trial".
        let mut treatment = columns();
        treatment[0][5] = f64::NAN;
        let mut indicator = columns();
        indicator[2][2] = f64::NAN;
        for (what, data) in
            [("treatment of a trial row", treatment), ("trial indicator", indicator)]
        {
            let error = refusal(go(table(&data), |b| b), what);
            assert_eq!(error.reason_code(), Some("missing_policy_required"), "{what}: {error}");
        }
        // The treatment of a target row is never read.
        let mut target_treatment = columns();
        target_treatment[0][2] = f64::NAN;
        let got = ate(&go(table(&target_treatment), |b| b).unwrap());
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        // A missing probability is outside (0, 1).
        for column in [3, 4] {
            let mut data = columns();
            data[column][4] = f64::NAN;
            let error = refusal(go(table(&data), |b| b), "a missing probability");
            assert_invalid_argument(
                &error,
                antecedent_core::reason_details::transport_design::PROBABILITY_OUTSIDE_UNIT,
            );
        }
    });
}

#[test]
fn cells_05_transport_declared_dependence_is_honoured_or_refused() {
    run_on_large_stack(|| {
        let base = columns();
        let want = counted(&base);
        let se =
            |result: &StudyResult| result.estimate().as_effect().unwrap().uncertainty.analytic.se;
        // Independent subjects are what the delta-method interval and the row bootstrap cover.
        let independent = go(table(&base), |b| {
            b.sampling_design(DeclaredSamplingDesign::IndependentSubjectTrajectories)
        })
        .unwrap();
        assert!((ate(&independent) - want).abs() < 1e-12);
        // Rows declared one dependent series are read on any graph: lag zero is the
        // independent-row error, a longer lag is the Newey-West long-run variance.
        let series = |lag: usize| {
            go(table(&base), |b| {
                b.sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
                    .score_dependence(ScoreDependence::newey_west(lag))
            })
            .unwrap()
        };
        assert!((se(&series(0)) - se(&independent)).abs() < 1e-12);
        assert!((ate(&series(3)) - want).abs() < 1e-12);
        assert!((se(&series(3)) - se(&independent)).abs() > 1e-6);
        // A clustered panel is read through its labels: one row per cluster is the independent
        // error times the G / (G - 1) factor, and a cluster of every four rows is wider.
        let labels = |size: usize| {
            ScoreDependence::clusters(
                (0..ROWS).map(|row| u32::try_from(row / size).unwrap()).collect::<Vec<_>>(),
            )
        };
        let each = go(table(&base), |b| {
            b.sampling_design(DeclaredSamplingDesign::ClusteredPanel).score_dependence(labels(1))
        })
        .unwrap();
        let factor = (ROWS as f64 / (ROWS as f64 - 1.0)).sqrt();
        assert!((se(&each) - se(&independent) * factor).abs() < 1e-12);
        assert!((ate(&each) - want).abs() < 1e-12);
        let fours = go(table(&base), |b| {
            b.sampling_design(DeclaredSamplingDesign::ClusteredPanel).score_dependence(labels(4))
        })
        .unwrap();
        assert!((ate(&fours) - want).abs() < 1e-12);
        assert!((se(&fours) - se(&each)).abs() > 1e-6);
        // A clustered panel with no labels names no whole cluster to sum or draw: refused.
        let error = refusal(
            go(table(&base), |b| b.sampling_design(DeclaredSamplingDesign::ClusteredPanel)),
            "clustered panel without labels",
        );
        assert_eq!(error.reason_code(), Some("option_not_applicable"), "{error}");
    });
}

#[test]
fn cells_05_transport_degenerate_designs_are_refused_or_flagged() {
    run_on_large_stack(|| {
        // The undegenerate design equals the hand count the refusals below depart from.
        let base = columns();
        let got = ate(&go(table(&base), |b| b).unwrap());
        assert!((got - counted(&base)).abs() < 1e-12, "{got}");
        // Probabilities of exactly 0 or 1 give an infinite weight.
        for (column, value) in [(3, 1.0), (3, 0.0), (4, 0.0), (4, 1.0)] {
            let mut data = columns();
            data[column] = vec![value; ROWS];
            let error = refusal(go(table(&data), |b| b), "a degenerate probability");
            assert_invalid_argument(
                &error,
                antecedent_core::reason_details::transport_design::PROBABILITY_OUTSIDE_UNIT,
            );
        }
        // No target rows, or no trial rows, leave nothing to transport from or to.
        for member in [0.0, 1.0] {
            let mut data = columns();
            data[2] = vec![member; ROWS];
            let error = refusal(go(table(&data), |b| b), "a one-sided trial indicator");
            assert_invalid_argument(
                &error,
                antecedent_core::reason_details::transport_design::NO_SOURCE_OR_TARGET_ROWS,
            );
        }
        // Every trial row on one arm contradicts the supplied arm probability: the contrast is
        // the design-weighted count, and the arm calibration check reports the contradiction.
        let mut one_arm = columns();
        one_arm[0] = vec![1.0; ROWS];
        let result = go(table(&one_arm), |b| b.refute(RefuteSuite::Cheap)).unwrap();
        let arm = result
            .refutations
            .iter()
            .find(|r| r.refuter.as_ref() == "transport.arm_calibration")
            .expect("the arm calibration check");
        assert!(!arm.passed, "{arm:?}");
        assert!((arm.original_ate - 20.0).abs() < 1e-12, "{arm:?}");
        assert!((arm.refuted_ate - 10.0).abs() < 1e-12, "{arm:?}");
    });
}

/// Treatment `t`, outcome `y`, confounder `z`; the counts give risks `.2/.8` when `z = 0` and
/// `.4/.6` when `z = 1` for `t = 0/1`, with `P(z = 1) = 1/2`.
fn projection_table() -> (TabularData, f64) {
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    // (z, t, y, count)
    let cells: [(f64, f64, f64, usize); 8] = [
        (0.0, 0.0, 0.0, 80),
        (0.0, 0.0, 1.0, 20),
        (0.0, 1.0, 0.0, 20),
        (0.0, 1.0, 1.0, 80),
        (1.0, 0.0, 0.0, 60),
        (1.0, 0.0, 1.0, 40),
        (1.0, 1.0, 0.0, 40),
        (1.0, 1.0, 1.0, 60),
    ];
    for (zz, tt, yy, count) in cells {
        for _ in 0..count {
            t.push(tt);
            y.push(yy);
            z.push(zz);
        }
    }
    // Back-door adjustment on `z`, from the counts: sum_z P(z) (E[y | t=1, z] - E[y | t=0, z]).
    let total: usize = cells.iter().map(|c| c.3).sum();
    let mean = |zz: f64, tt: f64| {
        let rows: usize = cells
            .iter()
            .filter(|c| within(c.0, zz, 0.0) && within(c.1, tt, 0.0))
            .map(|c| c.3)
            .sum();
        let ones: usize = cells
            .iter()
            .filter(|c| within(c.0, zz, 0.0) && within(c.1, tt, 0.0) && within(c.2, 1.0, 0.0))
            .map(|c| c.3)
            .sum();
        ones as f64 / rows as f64
    };
    let truth: f64 = [0.0, 1.0]
        .iter()
        .map(|&zz| {
            let weight: usize = cells.iter().filter(|c| within(c.0, zz, 0.0)).map(|c| c.3).sum();
            weight as f64 / total as f64 * (mean(zz, 1.0) - mean(zz, 0.0))
        })
        .sum();
    (
        TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap(),
        truth,
    )
}

#[test]
fn cells_05_the_average_effect_on_a_dag_equals_the_admg_projection_and_the_adjustment_formula() {
    let (data, truth) = projection_table();
    assert!((truth - 0.4).abs() < 1e-12, "{truth}");
    let node = DenseNodeId::from_raw;
    let edges = [(2_u32, 0_u32), (2, 1), (0, 1)];
    let effect = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let mut dag = Dag::with_variables(3);
    let mut admg = Admg::with_variables(3);
    for (from, to) in edges {
        dag.insert_directed(node(from), node(to)).unwrap();
        admg.insert_directed(node(from), node(to)).unwrap();
    }
    let ctx = ExecutionContext::for_tests(5);
    let on_dag = Study::tabular(data.clone())
        .graph(dag)
        .query(effect.clone())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let on_admg = Study::tabular(data)
        .graph(admg)
        .query(effect)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    assert!((ate(&on_dag) - truth).abs() < 1e-9, "{}", ate(&on_dag));
    assert!((ate(&on_admg) - truth).abs() < 1e-9, "{}", ate(&on_admg));
    assert!((ate(&on_dag) - ate(&on_admg)).abs() < 1e-12);
}

/// A contrasted level that no row of the treatment column carries is refused, never read off
/// the fitted slope: a 0/1 column queried at (5, 0) used to publish 2.0 and at (0.5, 0) 0.2.
#[test]
fn cells_05_a_contrast_level_the_treatment_never_took_is_refused_on_every_graph_class() {
    let (data, truth) = projection_table();
    let node = DenseNodeId::from_raw;
    let edges = [(2_u32, 0_u32), (2, 1), (0, 1)];
    let mut dag = Dag::with_variables(3);
    let mut admg = Admg::with_variables(3);
    for (from, to) in edges {
        dag.insert_directed(node(from), node(to)).unwrap();
        admg.insert_directed(node(from), node(to)).unwrap();
    }
    let cpdag = antecedent_graph::Cpdag::from_dag(&dag);
    let ctx = ExecutionContext::for_tests(5);
    let run = |class: &str, active: f64, control: f64, suite: RefuteSuite| {
        let query = AverageEffectQuery::with_levels(
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            control,
            active,
        );
        let builder = Study::tabular(data.clone());
        let builder = match class {
            "dag" => builder.graph(dag.clone()),
            "admg" => builder.graph(admg.clone()),
            _ => builder.graph(cpdag.clone()),
        };
        builder
            .query(query)
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .and_then(|study| study.run(&ctx))
    };
    for class in ["dag", "admg", "cpdag"] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap] {
            let populated = run(class, 1.0, 0.0, suite).unwrap();
            assert!((ate(&populated) - truth).abs() < 1e-9, "{class}");
            for (active, control) in [(5.0, 0.0), (0.5, 0.0), (1.0, -3.0), (7.5, 2.0)] {
                let error = run(class, active, control, suite)
                    .err()
                    .unwrap_or_else(|| panic!("{class} ({active}, {control}): extrapolated"));
                assert_eq!(error.reason_code(), Some("arm_not_populated"), "{class}: {error}");
            }
        }
    }
}
