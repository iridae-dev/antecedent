//! Independent construction check of the mechanism-refit bootstrap interval of a static
//! counterfactual.
//!
//! The route draws, for each replicate, multinomial row counts from one seeded stream, refits every
//! mechanism under those frequency weights on the original table, recomputes the mean unit
//! contrast, and publishes `estimate +/- z * SE` with `SE` the sample standard deviation of the
//! replicate values.
//!
//! The reference is a hand-written loop that shares nothing with the production fit: it replays the
//! same seeded count streams, then refits the one mechanism that carries the contrast (the outcome
//! `y ~ 1 + z + t`, linear Gaussian on this table) by weighted least squares from the normal
//! equations solved with Gaussian elimination. For a linear outcome mechanism the abduction-action-
//! prediction unit contrast is the coefficient on `t` for every unit, so the replicate value is that
//! coefficient and the point value is its unweighted least-squares value. Tolerances: the library
//! solves the same 3 x 3 weighted normal equations with an orthogonal factorisation; the design is
//! standardised-scale with condition number below 10^2, so the two solvers differ by about
//! `cond * eps = 10^-14` on the coefficient; 10^-9 absolute (relative for the standard error)
//! leaves five orders of margin without admitting any construction difference, which would move the
//! standard error at the 10^-3 relative level or more.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::{
    Construction, SupportQuery, SupportStructure, SupportValidation, construction_cells,
};
use antecedent::{
    AcceptedGraph, InferenceMode, PublishedScalarUncertainty, RefuteSuite, Study, StudyBuilder,
    StudyResult,
};
use antecedent_core::{
    AnomalyAttributionQuery, CausalQuery, ChangeAttributionQuery, CounterfactualQuery,
    ExecutionContext, Intervention, PopulationSelector, StreamDomain, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{GraphPosterior, SamplingSummary, set_edge};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;

const ROWS: usize = 300;
const REPLICATES: u32 = 40;
/// Route key of the counterfactual bootstrap's count streams.
const ROUTE_KEY: u64 = 0x0CF0_B007;
/// Two-sided 95% normal critical value, `Phi^-1(0.975)`.
const Z_975: f64 = 1.959_963_984_540_054;

/// Deterministic uniform stream (xorshift64*).
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Columns `z, t, y`: `t = 0.6 z + N(0, 1)`, `y = 1 + 2 t + z + N(0, 0.5^2)`.
fn columns() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut stream = Stream(3);
    let z: Vec<f64> = (0..ROWS).map(|_| stream.normal()).collect();
    let t: Vec<f64> = z.iter().map(|z| 0.6 * z + stream.normal()).collect();
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + z + 0.5 * stream.normal()).collect();
    (z, t, y)
}

fn table(z: &[f64], t: &[f64], y: &[f64]) -> TabularData {
    TabularData::from_f64_columns([("z", z), ("t", t), ("y", y)]).unwrap()
}

/// `z -> t`, `z -> y`, `t -> y` over `(z, t, y)`.
fn dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

/// How a cell is given its structure.
#[derive(Clone, Copy)]
enum Via {
    Explicit,
    Accepted,
    Posterior,
}

impl Via {
    const fn name(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Accepted => "accepted",
            Self::Posterior => "graph_posterior",
        }
    }
}

/// The structure, validation suite and validation name of every coordinate of `query` in the
/// construction's scope.
fn scope(query: SupportQuery) -> Vec<(Via, RefuteSuite, &'static str)> {
    let cells: Vec<_> = construction_cells(Construction::MechanismRefitBootstrapInterval)
        .into_iter()
        .filter(|cell| cell.query == query)
        .map(|cell| {
            let via = match cell.structure {
                SupportStructure::Explicit => Via::Explicit,
                SupportStructure::Accepted => Via::Accepted,
                SupportStructure::GraphPosterior => Via::Posterior,
                other => panic!("{cell:?}: no fixture supplies the {other:?} structure"),
            };
            let suite = match cell.validation {
                SupportValidation::None => RefuteSuite::None,
                SupportValidation::Cheap => RefuteSuite::Cheap,
                SupportValidation::Full => RefuteSuite::Full,
                other => panic!("no refutation suite for {other:?}"),
            };
            (via, suite, cell.validation.as_str())
        })
        .collect();
    assert!(!cells.is_empty(), "the construction applies to no {query:?} coordinate");
    cells
}

/// One atom carrying every directed edge of `graph`: a posterior whose whole mass is that DAG.
fn single_atom(graph: &Dag) -> GraphPosterior {
    let n = graph.node_count();
    let mask = graph.directed_edge_pairs_sorted().iter().fold(0_u64, |mask, &(from, to)| {
        set_edge(mask, n, usize::try_from(from).unwrap(), usize::try_from(to).unwrap(), true)
    });
    GraphPosterior::new(
        n,
        vec![1.0],
        vec![mask],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("mechanism_refit_single_atom"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn attach(builder: StudyBuilder, graph: Dag, via: Via) -> StudyBuilder {
    match via {
        Via::Explicit => builder.graph(graph),
        Via::Accepted => builder.graph(AcceptedGraph::from(graph)),
        Via::Posterior => builder.graph_posterior(single_atom(&graph)),
    }
}

fn counterfactual_query() -> CausalQuery {
    CausalQuery::Counterfactual(
        CounterfactualQuery::new(
            VariableId::from_raw(2),
            Arc::from([Intervention::set(VariableId::from_raw(1), Value::f64(1.0))]),
        )
        .with_control_level(0.0),
    )
}

fn counterfactual_builder(data: TabularData, via: Via, suite: RefuteSuite) -> StudyBuilder {
    attach(Study::tabular(data), dag(), via)
        .query(counterfactual_query())
        .inference(InferenceMode::Frequentist)
        .refute(suite)
}

fn study(data: TabularData, replicates: u32) -> Study {
    counterfactual_builder(data, Via::Explicit, RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

/// Assert the result carries `construction:<id>` and declare it as the evidence.
fn declare(result: &StudyResult, id: &str) {
    assert_eq!(
        result.unit().map(antecedent::support::UnitRef::record_id).as_deref(),
        Some(id),
        "the result carries the construction"
    );
    antecedent::evidence_unit!("construction", id);
}

/// Coefficient on `t` of the weighted least squares of `y` on `(1, z, t)`: the 3 x 3 weighted normal
/// equations solved by Gaussian elimination with partial pivoting.
fn weighted_slope(z: &[f64], t: &[f64], y: &[f64], w: &[f64]) -> f64 {
    let mut a = [[0.0_f64; 4]; 3];
    for i in 0..z.len() {
        let x = [1.0, z[i], t[i]];
        for r in 0..3 {
            for c in 0..3 {
                a[r][c] += w[i] * x[r] * x[c];
            }
            a[r][3] += w[i] * x[r] * y[i];
        }
    }
    for col in 0..3 {
        let pivot = (col..3).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs())).unwrap();
        a.swap(col, pivot);
        for r in col + 1..3 {
            let factor = a[r][col] / a[col][col];
            for c in col..4 {
                a[r][c] -= factor * a[col][c];
            }
        }
    }
    let mut beta = [0.0_f64; 3];
    for r in (0..3).rev() {
        let tail: f64 = (r + 1..3).map(|c| a[r][c] * beta[c]).sum();
        beta[r] = (a[r][3] - tail) / a[r][r];
    }
    beta[2]
}

/// The reference replicate values: the same seeded multinomial counts, refit by hand.
fn reference_replicates(
    ctx: &ExecutionContext,
    z: &[f64],
    t: &[f64],
    y: &[f64],
    replicates: u32,
) -> Vec<f64> {
    let n = z.len();
    (0..replicates)
        .map(|replicate| {
            let mut rng = ctx.rng.stream_for(
                StreamDomain::Attribution,
                ROUTE_KEY.wrapping_add(u64::from(replicate).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut counts = vec![0.0_f64; n];
            for _ in 0..n {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "the floor of a uniform draw scaled by the row count is a valid row index"
                )]
                let row = ((rng.next_f64() * n as f64) as usize).min(n - 1);
                counts[row] += 1.0;
            }
            weighted_slope(z, t, y, &counts)
        })
        .collect()
}

/// The published point, bootstrap standard error and 95% interval of a counterfactual result
/// against the hand refit of the same seeded resamples.
fn assert_hand_refit(
    result: &StudyResult,
    ctx: &ExecutionContext,
    columns: (&[f64], &[f64], &[f64]),
    replicates: u32,
    what: &str,
) {
    let (z, t, y) = columns;
    let effect = result.estimate().as_effect().expect("an effect estimate");

    // Point value: the unweighted least-squares slope of the outcome mechanism.
    let point = weighted_slope(z, t, y, &vec![1.0; z.len()]);
    assert!((effect.ate - point).abs() < 1e-9, "{what}: point {} vs reference {point}", effect.ate);

    // Standard error: sample standard deviation of the hand-refit replicate values.
    let values = reference_replicates(ctx, z, t, y, replicates);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let se = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() as f64 - 1.0))
        .sqrt();
    assert!(se > 0.0 && se.is_finite());
    let published = effect.uncertainty.bootstrap.se.expect("bootstrap standard error");
    assert!(
        ((published - se) / se).abs() < 1e-9,
        "{what}: published SE {published} vs hand-refit SE {se}"
    );
    assert_eq!(effect.uncertainty.bootstrap.replicates_ok, Some(replicates), "{what}");
    assert_eq!(effect.uncertainty.bootstrap.replicates_failed, Some(0), "{what}");

    // Interval: estimate +/- z SE with the 0.975 normal quantile.
    let (lower, upper) =
        PublishedScalarUncertainty::select(effect).interval(effect).expect("a published interval");
    assert!((lower - (point - Z_975 * se)).abs() < 1e-9, "{what}: lower {lower}");
    assert!((upper - (point + Z_975 * se)).abs() < 1e-9, "{what}: upper {upper}");
}

#[test]
fn the_refit_bootstrap_interval_equals_the_hand_refit_of_the_same_seeded_resamples() {
    let (z, t, y) = columns();
    let ctx = ExecutionContext::for_tests(3);
    let result = study(table(&z, &t, &y), REPLICATES).run(&ctx).unwrap();
    declare(
        &result,
        "Counterfactual/Dag/explicit/Frequentist/none#mechanism_refit_bootstrap_interval",
    );
    assert_hand_refit(&result, &ctx, (&z, &t, &y), REPLICATES, "explicit/none");

    // The same construction on the accepted and the one-atom posterior structure, under every
    // validation suite: the validation reruns the procedure on perturbed data and leaves the
    // published interval the hand refit of the original table.
    for (via, suite, validation) in scope(SupportQuery::Counterfactual) {
        let what = format!("{}/{validation}", via.name());
        let result = counterfactual_builder(table(&z, &t, &y), via, suite)
            .bootstrap_replicates(REPLICATES)
            .build()
            .unwrap_or_else(|e| panic!("{what}: {e}"))
            .run(&ctx)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        declare(
            &result,
            &format!(
                "Counterfactual/Dag/{}/Frequentist/{validation}#mechanism_refit_bootstrap_interval",
                via.name()
            ),
        );
        assert_hand_refit(&result, &ctx, (&z, &t, &y), REPLICATES, &what);
    }
}

fn bootstrap_se(result: &StudyResult) -> Option<f64> {
    result.estimate().as_effect().and_then(|effect| effect.uncertainty.bootstrap.se)
}

/// The accounting and the interval every mechanism-refit bootstrap publishes: all requested
/// replicates are accounted for, the interval is `estimate +/- z SE` of the published standard error.
fn assert_published_interval(result: &StudyResult, replicates: u32, what: &str) {
    let effect = result.estimate().as_effect().expect("an effect estimate");
    let bootstrap = &effect.uncertainty.bootstrap;
    assert_eq!(
        bootstrap.replicates_ok.unwrap() + bootstrap.replicates_failed.unwrap(),
        replicates,
        "{what}"
    );
    let se = bootstrap_se(result).expect("bootstrap standard error");
    assert!(se.is_finite() && se > 0.0, "{what}: SE {se}");
    let (lower, upper) =
        PublishedScalarUncertainty::select(effect).interval(effect).expect("a published interval");
    assert!((lower - (effect.ate - Z_975 * se)).abs() < 1e-9, "{what}: lower {lower}");
    assert!((upper - (effect.ate + Z_975 * se)).abs() < 1e-9, "{what}: upper {upper}");
}

/// `z, t, y` of the linear law on a table small enough for the anomaly scorer's unit cap.
fn small_table() -> TabularData {
    let (z, t, y) = {
        let mut stream = Stream(7);
        let z: Vec<f64> = (0..100).map(|_| stream.normal()).collect();
        let t: Vec<f64> = z.iter().map(|z| 0.6 * z + stream.normal()).collect();
        let y: Vec<f64> =
            t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + z + 0.5 * stream.normal()).collect();
        (z, t, y)
    };
    table(&z, &t, &y)
}

/// The anomaly attribution's bootstrap interval on every structure and validation of its scope.
/// The target `y` is Gaussian, so against its median / 1.4826 MAD reference the two-sided tail
/// probability is uniform and the score `-ln p` is a unit exponential variable with mean 1.
#[test]
fn the_anomaly_refit_bootstrap_interval_is_published_on_every_structure_and_validation() {
    const ANOMALY_REPLICATES: u32 = 25;
    for (via, suite, validation) in scope(SupportQuery::AnomalyAttribution) {
        let what = format!("anomaly {}/{validation}", via.name());
        let result = attach(Study::tabular(small_table()), dag(), via)
            .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
                [VariableId::from_raw(2)],
                100,
            )))
            .inference(InferenceMode::Frequentist)
            .refute(suite)
            .bootstrap_replicates(ANOMALY_REPLICATES)
            .build()
            .unwrap_or_else(|e| panic!("{what}: {e}"))
            .run(&ExecutionContext::for_tests(7))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        declare(
            &result,
            &format!(
                "AnomalyAttribution/Dag/{}/Frequentist/{validation}#mechanism_refit_bootstrap_interval",
                via.name()
            ),
        );
        let mean_score = result.estimate().as_effect().unwrap().ate;
        assert!((mean_score - 1.0).abs() < 0.35, "{what}: mean anomaly score {mean_score}");
        assert_published_interval(&result, ANOMALY_REPLICATES, &what);
    }
}

/// The change attribution's bootstrap interval on every coordinate of its scope.
/// Two periods share `y = 1 + 2 x + 0.5 e` but the second shifts the intercept by 3, so the total
/// change of the outcome is 3.
#[test]
fn the_change_refit_bootstrap_interval_is_published_on_every_structure() {
    const CHANGE_REPLICATES: u32 = 20;
    let n = 200;
    let mut stream = Stream(11);
    let x: Vec<f64> = (0..n).map(|_| stream.normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let shift = if i < n / 2 { 0.0 } else { 3.0 };
            1.0 + shift + 2.0 * x[i] + 0.5 * stream.normal()
        })
        .collect();
    let two_node_dag = || {
        let mut graph = Dag::with_variables(2);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph
    };
    for (via, suite, validation) in scope(SupportQuery::ChangeAttribution) {
        let what = format!("change {}/{validation}", via.name());
        let data =
            TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
        let result = attach(Study::tabular(data), two_node_dag(), via)
            .query(CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
                VariableId::from_raw(1),
                PopulationSelector::TimeRange { start: 0, end: n / 2 },
                PopulationSelector::TimeRange { start: n / 2, end: n },
            )))
            .inference(InferenceMode::Frequentist)
            .refute(suite)
            .bootstrap_replicates(CHANGE_REPLICATES)
            .build()
            .unwrap_or_else(|e| panic!("{what}: {e}"))
            .run(&ExecutionContext::for_tests(11))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        declare(
            &result,
            &format!(
                "ChangeAttribution/Dag/{}/Frequentist/{validation}#mechanism_refit_bootstrap_interval",
                via.name()
            ),
        );
        let total = result.estimate().as_effect().unwrap().ate;
        assert!((total - 3.0).abs() < 0.3, "{what}: total change {total}");
        assert_published_interval(&result, CHANGE_REPLICATES, &what);
    }
}

/// The two newly compiled validation suites keep the mechanism-refit interval of the original
/// population contrast, including when a posterior places all its weight on that DAG.
#[test]
fn validation_preserves_the_change_attribution_refit_bootstrap_construction() {
    const REPLICATES: u32 = 20;
    let n = 200;
    let mut random = Stream(17);
    let parent: Vec<_> = (0..n).map(|_| random.normal()).collect();
    let outcome: Vec<_> = parent
        .iter()
        .enumerate()
        .map(|(row, x)| x + 0.1 * random.normal() + if row < n / 2 { 0.0 } else { 4.0 })
        .collect();
    let data = TabularData::from_f64_columns([("x", parent.as_slice()), ("y", outcome.as_slice())])
        .unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = CausalQuery::ChangeAttribution(ChangeAttributionQuery::new(
        VariableId::from_raw(1),
        PopulationSelector::TimeRange { start: 0, end: n / 2 },
        PopulationSelector::TimeRange { start: n / 2, end: n },
    ));
    for via in [Via::Explicit, Via::Accepted, Via::Posterior] {
        for (suite, validation) in [(RefuteSuite::Cheap, "cheap"), (RefuteSuite::Full, "full")] {
            let unit = format!(
                "ChangeAttribution/Dag/{}/Frequentist/{validation}#mechanism_refit_bootstrap_interval",
                via.name()
            );
            let result = attach(Study::tabular(data.clone()), graph.clone(), via)
                .query(query.clone())
                .inference(InferenceMode::Frequentist)
                .refute(suite)
                .bootstrap_replicates(REPLICATES)
                .build()
                .unwrap()
                .run(&ExecutionContext::for_tests(11))
                .unwrap_or_else(|error| panic!("{unit}: {error}"));
            declare(&result, &unit);
            let change = result.change_attribution().unwrap();
            let expected = 4.0 + parent[n / 2..].iter().sum::<f64>() / (n / 2) as f64
                - parent[..n / 2].iter().sum::<f64>() / (n / 2) as f64;
            assert!(
                (change.total_change - expected).abs() < 0.3,
                "{unit}: {} vs {expected}",
                change.total_change
            );
            assert_published_interval(&result, REPLICATES, &unit);
        }
    }
}
