//! Measurement assays for the `gcm.*` capabilities that publish a product and
//! have no source assay.
//!
//! Each truth is the one the capability record names:
//!
//! * Graph falsification on four linear-Gaussian pairs: the matching graph is
//!   not rejected and the crossed matching is.
//! * Intrinsic influence on `z -> t -> y`, `z -> y` with unit noise: the noise
//!   shares are the squared total effects 3.24, 2.25 and 1. The allocation is
//!   that closed form. The whole-procedure interval and the mechanism posterior
//!   are scored for coverage of the same three numbers.
//! * A fitted `x -> m -> y` chain with slopes 2 and 3 has path product 6.
//! * Two populations of `x -> y` that differ only by an intercept of 2 have
//!   total change 2. The row-bootstrap interval covers that change for both
//!   attribution targets. The row-weight posterior covers the total, both
//!   mechanism components, the path product (the slope, 2), the feature
//!   relevance of setting `x` to its observed mean plus one, and the mean
//!   anomaly score 1.
//! * The same intercept shift on `y_t = c + 2 x_{t-1} + 0.7 e` is the temporal
//!   block interval and the block-weight posterior.
//! * A hard `do(y = 4)` makes every draw and the policy mean 4, with no Monte
//!   Carlo error. On the chain, `do(t = 1)` moves `y` by 1.5 and a shift of
//!   `t` by 0.5 moves it by 0.75; the baseline mean is 0. A rollout that holds
//!   `x` at 1 puts `y` at 3 from the second step on.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "the graph-falsification and intrinsic-influence products are the published gcm entries"
)]
#![allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "each product keeps its declared targets in one test; indexes come from small designs"
)]

mod common;

use std::sync::Arc;

use antecedent::gcm::{
    CompiledCausalModel, CompiledMechanismStore, GraphFalsificationConfig,
    GraphFalsificationOutcome, IntrinsicAllocation, IntrinsicInfluenceQuery, MechanismSlot,
    NoiseIndependence, evaluate_graph, intrinsic_influence,
};
use antecedent::{
    AttributionOutcome, BayesianConfig, InferenceMode, RefuteSuite, SimulationOutcome, Study,
    StudyBuilder, StudyResult,
};
use antecedent_attribution::ComponentStatus;
use antecedent_core::{
    AnomalyAttributionQuery, AnomalyReference, AttributeQuery, AttributeTarget, CausalQuery,
    CausalRng, ChangeAttributionQuery, ChangeEstimator, ChangeMeasure, ExecutionContext,
    InfluenceAllocation, Intervention, InterventionSequence, IntrinsicInfluenceTarget, Lag,
    MechanismChangeQuery, MechanismChangeTest, NoiseDeclaration, PopulationSelector,
    SequencedIntervention, SimulateQuery, SimulationTarget, TemporalMaterializationLimits,
    TemporalPolicy, Value, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_graph::{Dag, DenseNodeId, TemporalDag, ensure_lagged};

use common::calibration::{
    Construction, CoverageSide, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_salt,
    map_replicates, n_sim, stream_seed, unit_uniform,
};
use common::reported::{GATE_LEVEL, REPORTED_LEVEL, gate, posterior_pair, scalar_normal_pair};

const LEVEL: f64 = 0.95;
/// Posterior draws of a Bayesian refit. The published limits are the interpolated
/// order statistics of this many draws.
const DRAWS: usize = 1_000;
/// Row or block bootstrap refits of a frequentist interval.
const REPLICATES: u32 = 200;
const NOISE: f64 = 0.7;
const SLOPE: f64 = 2.0;
const BASELINE: f64 = 1.0;
const COMPARISON: f64 = 3.0;
const CENTER: f64 = 1.0;
const POPULATION: usize = 600;
const ROWS: usize = 600;
const CHAIN_ROWS: usize = 300;
const SIM_ROWS: usize = 500;
const SERIES_POPULATION: usize = 600;
const ROLLOUT_STEPS: usize = 4;
const ROLLOUT_ROWS: usize = 100_000;
const ROLLOUT_WORK: u64 = 4_000_000_000;
const ROLLOUT_SERIES: usize = 300;
const POLICY_DRAWS: usize = 50_000;
const WHOLE_PROCEDURE_REFITS: u32 = 40;
/// Squared total effects of the noise of `z`, `t` and `y` on `y`.
const INFLUENCE_TRUTH: [f64; 3] = [3.24, 2.25, 1.0];

type Pair = [Option<(f64, f64)>; 2];

fn d(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn dag(nodes: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(nodes);
    for &(from, to) in edges {
        graph.insert_directed(d(from), d(to)).expect("edge");
    }
    graph
}

fn table(columns: &[&str], values: &[Vec<f64>]) -> TabularData {
    TabularData::from_f64_columns(
        columns.iter().zip(values).map(|(name, column)| (*name, column.as_slice())),
    )
    .expect("table")
}

fn series(columns: &[&str], values: &[Vec<f64>]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns(
        columns.iter().zip(values).map(|(name, column)| (*name, column.as_slice())),
        1,
    )
    .expect("series")
}

fn bayesian(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

fn replicate_seed(family: u64, replicate: u64) -> u64 {
    stream_seed(family, replicate) ^ grid_salt()
}

fn executed(test: &str, builder: StudyBuilder, seed: u64, estimator: &str) -> StudyResult {
    let study =
        builder.refute(RefuteSuite::None).build().unwrap_or_else(|error| panic!("{test}: {error}"));
    let result = study
        .run(&ExecutionContext::for_tests(seed))
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    assert_eq!(result.logical_plan.estimator.as_deref(), Some(estimator), "{test}: estimator");
    result
}

fn executed_in(
    test: &str,
    builder: StudyBuilder,
    ctx: &ExecutionContext,
    estimator: &str,
) -> StudyResult {
    let study =
        builder.refute(RefuteSuite::None).build().unwrap_or_else(|error| panic!("{test}: {error}"));
    let result = study.run(ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
    assert_eq!(result.logical_plan.estimator.as_deref(), Some(estimator), "{test}: estimator");
    result
}

fn posterior_columns(result: &StudyResult, width: usize, columns: &[usize]) -> Vec<Pair> {
    let posterior = result.posterior.as_ref().expect("a posterior over the mechanisms");
    assert_eq!(posterior.draws.schema.n_quantities(), width, "posterior columns");
    columns.iter().map(|&column| posterior_pair(result, column)).collect()
}

fn construction(
    query: &str,
    graph_class: &str,
    modality: &str,
    inference: &str,
    estimator: &str,
    interval: &str,
    unit: &str,
) -> Construction {
    Construction {
        query: query.into(),
        graph_class: graph_class.into(),
        structure: "fixed".into(),
        modality: modality.into(),
        inference: inference.into(),
        estimator: estimator.into(),
        interval_method: interval.into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

fn scope(rows: usize, replicates: Option<u32>, draws: Option<u32>) -> ScopeFacts {
    ScopeFacts {
        row_count: u64::try_from(rows).expect("row count"),
        replicates_ok: replicates,
        posterior_draws: draws,
        unidentified_mass: 0.0,
    }
}

fn level_tallies(
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    labels: &[&'static str],
    unit: &'static str,
    product: &'static str,
) -> Vec<CoverageTally> {
    let mut tallies = Vec::with_capacity(labels.len() * 2);
    for label in labels {
        for level in [REPORTED_LEVEL, GATE_LEVEL] {
            tallies.push(
                CoverageTally::for_record(RecordKey { test, dgp, interval }, level)
                    .labelled(*label)
                    .measures("capability", unit)
                    .for_product(product),
            );
        }
    }
    tallies
}

fn gate_at_least(tallies: &[CoverageTally], target: &str) {
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|tally| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tally.assert_one_sided(CoverageSide::Lower, target);
            }))
            .err()
            .map(|panic| {
                panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
                    .unwrap_or_else(|| "coverage failure".to_owned())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

fn score_runs(
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    product: &'static str,
    unit: &'static str,
    built: &Construction,
    labels: &[&'static str],
    runs: &[Vec<(Pair, f64)>],
    facts: ScopeFacts,
    one_sided: bool,
) {
    assert!(runs.iter().all(|run| run.len() == labels.len()), "{test}: one interval per target");
    let mut tallies = level_tallies(test, dgp, interval, labels, unit, product);
    for run in runs {
        for (index, (pair, truth)) in run.iter().enumerate() {
            let [reported, gated] = &mut tallies[index * 2..index * 2 + 2] else {
                unreachable!("two tallies per index")
            };
            reported.bind_validation(built, facts, "not_applicable");
            gated.bind_validation(built, facts, "not_applicable");
            reported.record(pair[0], *truth);
            gated.record(pair[1], *truth);
        }
    }
    if one_sided {
        gate_at_least(
            &tallies,
            "the population value; refit draws carry independent simulation noise",
        );
    } else {
        gate(&tallies, &vec![None; tallies.len()]);
    }
}

fn exact(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &str,
    graph_class: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "known_truth", interval: "none" }, LEVEL)
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &construction(query, graph_class, "tabular", "Frequentist", "", "none", unit),
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("the_known_truth");
}

fn mean_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, variance.sqrt())
}

fn pair_columns(rows: usize, seed: u64, intercept: impl Fn(usize) -> f64) -> [Vec<f64>; 2] {
    let mut draw = gaussian(seed);
    let mut x = Vec::with_capacity(rows);
    let mut y = Vec::with_capacity(rows);
    for index in 0..rows {
        let xi = draw();
        x.push(xi);
        y.push(intercept(index) + SLOPE * xi + NOISE * draw());
    }
    [x, y]
}

fn pair_rows(rows: usize, seed: u64, intercept: impl Fn(usize) -> f64) -> TabularData {
    let columns = pair_columns(rows, seed, intercept);
    table(&["x", "y"], &columns)
}

/// `z ~ N(0, 1)`, `t = 0.8 z + e`, `y = 1.5 t + 0.6 z + e'`, unit noise.
fn chain_rows(rows: usize, seed: u64) -> TabularData {
    let mut draw = gaussian(seed);
    let mut z = Vec::with_capacity(rows);
    let mut t = Vec::with_capacity(rows);
    let mut y = Vec::with_capacity(rows);
    for _ in 0..rows {
        let zi = draw();
        let ti = 0.8 * zi + draw();
        z.push(zi);
        t.push(ti);
        y.push(1.5 * ti + 0.6 * zi + draw());
    }
    table(&["z", "t", "y"], &[z, t, y])
}

fn chain_dag() -> Dag {
    dag(3, &[(0, 1), (1, 2), (0, 2)])
}

fn pair_dag() -> Dag {
    dag(2, &[(0, 1)])
}

/// `x_t ~ N(0, 1)`, `y_t = c + 2 x_{t-1} + noise`.
fn lag_chain_rows(rows: usize, seed: u64, intercept: impl Fn(usize) -> f64) -> TimeSeriesData {
    let mut draw = gaussian(seed);
    let mut x = Vec::with_capacity(rows);
    let mut y = Vec::with_capacity(rows);
    let mut previous = draw();
    for index in 0..rows {
        let xi = draw();
        x.push(xi);
        y.push(intercept(index) + SLOPE * previous + NOISE * draw());
        previous = xi;
    }
    series(&["x", "y"], &[x, y])
}

fn lag_dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let parent = ensure_lagged(&mut graph, v(0), Lag::from_raw(1)).expect("lag");
    let child = ensure_lagged(&mut graph, v(1), Lag::CONTEMPORANEOUS).expect("child");
    graph.insert_directed(parent, child).expect("edge");
    graph
}

fn change_query(rooted: bool, pop: usize) -> CausalQuery {
    let change = ChangeAttributionQuery::new(
        v(1),
        PopulationSelector::TimeRange { start: 0, end: pop },
        PopulationSelector::TimeRange { start: pop, end: 2 * pop },
    );
    let estimator = ChangeEstimator::Sampled {
        measure: ChangeMeasure::MeanDifference,
        n_samples: 2_000,
        seed: 3,
    };
    CausalQuery::Attribute(AttributeQuery::new(if rooted {
        AttributeTarget::RootCauses { change, estimator }
    } else {
        AttributeTarget::DistributionChange { change, estimator }
    }))
}

fn change_rows(seed: u64) -> (TabularData, usize) {
    let pop = grid_n(POPULATION);
    let data = pair_rows(2 * pop, seed, |index| if index < pop { BASELINE } else { COMPARISON });
    (data, pop)
}

fn intrinsic_query(fit_bootstrap_replicates: u32) -> CausalQuery {
    CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::IntrinsicInfluence(
        IntrinsicInfluenceTarget {
            target: v(2),
            allocation: InfluenceAllocation::Exact,
            outer_draws: 100,
            inner_draws: 20,
            replicates: 3,
            fit_bootstrap_replicates,
            level: REPORTED_LEVEL,
            max_sources: 8,
            seed: 11,
            noise: NoiseDeclaration::Independent,
        },
    )))
}

fn paths_target() -> AttributeTarget {
    AttributeTarget::Paths {
        sources: Arc::from([v(0)]),
        outcome: v(1),
        max_paths: 8,
        max_len: 4,
        through: Arc::from([]),
    }
}

fn feature_target() -> AttributeTarget {
    AttributeTarget::FeatureRelevance {
        outcome: v(1),
        features: Arc::from([v(0)]),
        delta: 1.0,
        n_samples: 50_000,
        max_features: 4,
    }
}

fn anomaly_target() -> AttributeTarget {
    let scale = (SLOPE * SLOPE + NOISE * NOISE).sqrt();
    AttributeTarget::Anomaly(
        AnomalyAttributionQuery::new([v(1)], 1_000_000)
            .with_reference(AnomalyReference::fixed(CENTER, scale)),
    )
}

fn do_t() -> Arc<[Intervention]> {
    Arc::from([Intervention::set(v(1), Value::f64(1.0))])
}

fn shift_t() -> Arc<[Intervention]> {
    Arc::from([Intervention::shift(v(1), Value::f64(0.5))])
}

fn policy_query(program: fn() -> Arc<[Intervention]>) -> CausalQuery {
    CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::PolicyValue {
        interventions: program(),
        outcome: v(2),
        draws: POLICY_DRAWS,
    }))
}

fn normal(rng: &mut CausalRng) -> f64 {
    let u1 = 1.0 - rng.next_f64();
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Four strongly dependent disjoint pairs, the same generator as the kernel fixture.
fn linear_pairs(rows: usize, seed: u64) -> TabularData {
    let mut rng = CausalRng::from_seed(seed);
    let mut columns: Vec<Vec<f64>> = (0..8).map(|_| Vec::with_capacity(rows)).collect();
    for _ in 0..rows {
        for pair in 0..4 {
            let root = normal(&mut rng);
            columns[2 * pair].push(root);
            columns[2 * pair + 1].push(0.9 * root + 0.45 * normal(&mut rng));
        }
    }
    TabularData::from_f64_columns([
        ("x0", columns[0].as_slice()),
        ("x1", columns[1].as_slice()),
        ("x2", columns[2].as_slice()),
        ("x3", columns[3].as_slice()),
        ("x4", columns[4].as_slice()),
        ("x5", columns[5].as_slice()),
        ("x6", columns[6].as_slice()),
        ("x7", columns[7].as_slice()),
    ])
    .expect("pairs")
}

fn falsification_config() -> GraphFalsificationConfig {
    GraphFalsificationConfig {
        alpha: 0.01,
        n_permutations: 300,
        min_permutations: 20,
        seed: Some(11),
        ..GraphFalsificationConfig::default()
    }
}

/// Planted unit-noise chain whose Shapley shares are [`INFLUENCE_TRUTH`].
fn planted_chain() -> CompiledCausalModel {
    let base = CompiledCausalModel::compile(chain_dag()).expect("compile");
    let coefficient = |node: u32, parent: u32| match (node, parent) {
        (1, 0) => 0.8,
        (2, 0) => 0.6,
        (2, 1) => 1.5,
        _ => panic!("unexpected edge {parent} -> {node}"),
    };
    let slots: Vec<MechanismSlot> = (0..3_u32)
        .map(|node| {
            let parents = base.gather_for(d(node)).expect("gather").parents.clone();
            let coeffs: Vec<f64> =
                parents.iter().map(|parent| coefficient(node, parent.raw())).collect();
            MechanismSlot::LinearGaussian { intercept: 0.0, coeffs: Arc::from(coeffs), sigma: 1.0 }
        })
        .collect();
    base.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) })
}

fn attribute_frequentist(test: &str, data: TabularData, query: CausalQuery, seed: u64) -> Pair {
    let result = executed(
        test,
        Study::tabular(data)
            .graph(pair_dag())
            .query(query)
            .inference(InferenceMode::Frequentist)
            .bootstrap_replicates(REPLICATES),
        seed,
        "gcm.fit",
    );
    scalar_normal_pair(&result)
}

fn attribute_posterior(
    test: &str,
    data: TabularData,
    query: CausalQuery,
    seed: u64,
    width: usize,
    columns: &[usize],
) -> Vec<Pair> {
    let result = executed(
        test,
        Study::tabular(data)
            .graph(pair_dag())
            .query(query)
            .inference(bayesian(DRAWS))
            .bootstrap_replicates(0),
        seed,
        "gcm.fit.bayesian",
    );
    posterior_columns(&result, width, columns)
}

#[doc = "antecedent-calibration-group 2216 once"]
#[doc = "antecedent-calibration-assay capability:gcm.model.graph_falsification gcm.model.graph_falsification.diagnostic.1 cov.graph_falsification.not_applicable.frequentist.none.l95.correct_matching_is_not_rejected.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn correct_matching_is_not_rejected() {
    let test = "correct_matching_is_not_rejected";
    let data = linear_pairs(2_000, 5);
    let config = falsification_config();
    let ctx = ExecutionContext::for_tests(1);
    let matching = evaluate_graph(&dag(8, &[(0, 1), (2, 3), (4, 5), (6, 7)]), &data, &config, &ctx)
        .expect("matching graph");
    let crossed = evaluate_graph(&dag(8, &[(0, 2), (1, 3), (4, 6), (5, 7)]), &data, &config, &ctx)
        .expect("crossed graph");
    let numbers = |report: &antecedent::gcm::GraphFalsificationReport| {
        let violations: Vec<f64> =
            report.permutation_violations.iter().map(|count| f64::from(*count)).collect();
        let mean = violations.iter().sum::<f64>()
            / f64::from(u32::try_from(violations.len().max(1)).expect("count"));
        let code = match report.outcome {
            GraphFalsificationOutcome::NotRejected => 0.0,
            GraphFalsificationOutcome::Rejected => 1.0,
            GraphFalsificationOutcome::Uninformative => 2.0,
            GraphFalsificationOutcome::Incomplete => 3.0,
        };
        [
            code,
            report.p_value.expect("verdict"),
            f64::from(u32::try_from(report.n_violations.expect("violations")).expect("count")),
            mean,
        ]
    };
    let matched = numbers(&matching);
    let crossed_numbers = numbers(&crossed);
    let passed = matching.outcome == GraphFalsificationOutcome::NotRejected
        && matched[1] < 0.05
        && matched[2] <= 2.0
        && matching.n_implications == 48
        && matching.permutations_completed == 300
        && crossed.outcome == GraphFalsificationOutcome::Rejected
        && crossed_numbers[1] > 0.5
        && crossed_numbers[2] >= 6.0;
    assert!(passed, "matching {matching:?}; crossed {crossed:?}");
    let mut values = matched.to_vec();
    values.extend(crossed_numbers);
    exact(
        "gcm.model.graph_falsification",
        "gcm.model.graph_falsification.diagnostic.1",
        test,
        "GraphFalsification",
        "NotApplicable",
        2_000,
        &values,
        passed,
    );
}

#[doc = "antecedent-calibration-group 2217 once"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.allocation.1 cov.intrinsic_influence.not_applicable.frequentist.none.l95.chain_shares_match_the_squared_effects.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn chain_shares_match_the_squared_effects() {
    let test = "chain_shares_match_the_squared_effects";
    let model = planted_chain();
    let ctx = ExecutionContext::for_tests(11);
    let seeds = 24_u64;
    let mut shares = [Vec::new(), Vec::new(), Vec::new()];
    let mut totals = Vec::new();
    let mut residuals = Vec::new();
    for seed in 0..seeds {
        let query = IntrinsicInfluenceQuery::new(v(2))
            .with_simulation(500, 20, 4)
            .with_allocation(IntrinsicAllocation::Exact)
            .with_seed(seed);
        let result = intrinsic_influence(&model, NoiseIndependence::Declared, None, &query, &ctx)
            .expect("allocation");
        assert_eq!(result.sources.len(), 3, "one share per noise term");
        for source in result.sources.iter() {
            let index = usize::try_from(source.source.raw()).expect("source");
            shares[index].push(source.contribution);
        }
        totals.push(result.total_variance);
        residuals.push(result.allocation_residual);
    }
    let total_variance = INFLUENCE_TRUTH.iter().sum::<f64>();
    let within = |values: &[f64], want: f64| {
        let (mean, sd) = mean_sd(values);
        let tolerance = 6.0 * sd / (values.len() as f64).sqrt() + 1e-4 * total_variance;
        ((mean - want).abs() <= tolerance, mean)
    };
    let mut values = Vec::with_capacity(5);
    let mut passed = true;
    for (share, truth) in shares.iter().zip(INFLUENCE_TRUTH) {
        let (ok, mean) = within(share, truth);
        passed &= ok;
        values.push(mean);
    }
    let (total_ok, total_mean) = within(&totals, total_variance);
    let (residual_ok, residual_mean) = within(&residuals, 0.0);
    passed &= total_ok && residual_ok;
    values.push(total_mean);
    values.push(residual_mean);
    assert!(passed, "shares {values:?} against {INFLUENCE_TRUTH:?} and {total_variance}");
    exact(
        "gcm.attribution.intrinsic_influence",
        "gcm.attribution.intrinsic_influence.allocation.1",
        test,
        "IntrinsicInfluence",
        "NotApplicable",
        seeds,
        &values,
        passed,
    );
}

#[doc = "antecedent-calibration-group 2218 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.whole_procedure_interval cov.attribute.dag.frequentist.whole_procedure_student_t.l95.whole_procedure_interval_covers_the_noise_shares.v2_validation_not_applicable.noise_z"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.whole_procedure_interval cov.attribute.dag.frequentist.whole_procedure_student_t.l90.whole_procedure_interval_covers_the_noise_shares.v2_validation_not_applicable.noise_z"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.whole_procedure_interval cov.attribute.dag.frequentist.whole_procedure_student_t.l95.whole_procedure_interval_covers_the_noise_shares.v2_validation_not_applicable.noise_t"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.whole_procedure_interval cov.attribute.dag.frequentist.whole_procedure_student_t.l90.whole_procedure_interval_covers_the_noise_shares.v2_validation_not_applicable.noise_t"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.whole_procedure_interval cov.attribute.dag.frequentist.whole_procedure_student_t.l95.whole_procedure_interval_covers_the_noise_shares.v2_validation_not_applicable.noise_y"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.whole_procedure_interval cov.attribute.dag.frequentist.whole_procedure_student_t.l90.whole_procedure_interval_covers_the_noise_shares.v2_validation_not_applicable.noise_y"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn whole_procedure_interval_covers_the_noise_shares() {
    let test = "whole_procedure_interval_covers_the_noise_shares";
    let labels = ["noise_z", "noise_t", "noise_y"];
    let built = construction(
        "Attribute",
        "Dag",
        "tabular",
        "Frequentist",
        "gcm.fit",
        "whole_procedure_student_t",
        "gcm.attribution.intrinsic_influence",
    );
    let facts = scope(grid_n(CHAIN_ROWS), Some(WHOLE_PROCEDURE_REFITS), None);
    let mut tallies = level_tallies(
        test,
        "chain_rows",
        "whole_procedure_student_t",
        &labels,
        "gcm.attribution.intrinsic_influence",
        "gcm.attribution.intrinsic_influence.whole_procedure_interval",
    );
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0001, replicate);
        let study = Study::tabular(chain_rows(grid_n(CHAIN_ROWS), seed))
            .graph(chain_dag())
            .query(intrinsic_query(WHOLE_PROCEDURE_REFITS))
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .ok()?;
        let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
        let AttributionOutcome::IntrinsicInfluence(influence) =
            result.attribution().map(|payload| payload.outcome.clone())?
        else {
            return None;
        };
        assert_eq!(influence.sources.len(), labels.len(), "one source per noise term");
        let intervals: Vec<Option<(f64, f64, f64, f64, f64)>> = influence
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                assert_eq!(
                    source.source.raw(),
                    u32::try_from(index).expect("index"),
                    "source order"
                );
                match &source.whole_procedure {
                    ComponentStatus::Quantified { stderr, ci_low, ci_high, df, .. } => {
                        Some((source.contribution, *ci_low, *ci_high, *stderr, *df))
                    }
                    _ => None,
                }
            })
            .collect();
        Some(intervals)
    });
    for scored in &runs {
        for (index, truth) in INFLUENCE_TRUTH.iter().enumerate() {
            let [reported, gated] = &mut tallies[index * 2..index * 2 + 2] else {
                unreachable!("two tallies per index")
            };
            let Some(Some((estimate, low, high, stderr, df))) =
                scored.as_ref().map(|row| row[index])
            else {
                reported.skip();
                gated.skip();
                continue;
            };
            reported.bind_validation(&built, facts, "not_applicable");
            gated.bind_validation(&built, facts, "not_applicable");
            reported.record(Some((low, high)), *truth);
            let critical = antecedent_stats::student_t_ppf(0.5 + 0.5 * GATE_LEVEL, df);
            gated
                .record(Some((estimate - critical * stderr, estimate + critical * stderr)), *truth);
        }
    }
    gate(&tallies, &vec![None; tallies.len()]);
}

#[doc = "antecedent-calibration-group 2219 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.mechanism_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.mechanism_posterior_covers_the_noise_shares.v2_validation_not_applicable.noise_z"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.mechanism_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.mechanism_posterior_covers_the_noise_shares.v2_validation_not_applicable.noise_z"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.mechanism_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.mechanism_posterior_covers_the_noise_shares.v2_validation_not_applicable.noise_t"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.mechanism_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.mechanism_posterior_covers_the_noise_shares.v2_validation_not_applicable.noise_t"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.mechanism_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.mechanism_posterior_covers_the_noise_shares.v2_validation_not_applicable.noise_y"]
#[doc = "antecedent-calibration-assay capability:gcm.attribution.intrinsic_influence gcm.attribution.intrinsic_influence.mechanism_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.mechanism_posterior_covers_the_noise_shares.v2_validation_not_applicable.noise_y"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mechanism_posterior_covers_the_noise_shares() {
    let test = "mechanism_posterior_covers_the_noise_shares";
    let built = construction(
        "Attribute",
        "Dag",
        "tabular",
        "Bayesian",
        "gcm.fit.bayesian",
        "posterior_quantile",
        "gcm.attribution.intrinsic_influence",
    );
    let rows = grid_n(CHAIN_ROWS);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0002, replicate);
        let result = executed(
            test,
            Study::tabular(chain_rows(rows, seed))
                .graph(chain_dag())
                .query(intrinsic_query(0))
                .inference(bayesian(DRAWS))
                .bootstrap_replicates(0),
            seed,
            "gcm.fit.bayesian",
        );
        posterior_columns(&result, 3, &[0, 1, 2])
            .into_iter()
            .zip(INFLUENCE_TRUTH)
            .map(|(pair, truth)| (pair, truth))
            .collect()
    });
    score_runs(
        test,
        "chain_rows",
        "posterior_quantile",
        "gcm.attribution.intrinsic_influence.mechanism_posterior",
        "gcm.attribution.intrinsic_influence",
        &built,
        &["noise_z", "noise_t", "noise_y"],
        &runs,
        scope(rows, None, u32::try_from(DRAWS).ok()),
        true,
    );
}

#[doc = "antecedent-calibration-group 2220 once"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.point cov.attribute.dag.frequentist.none.l95.path_product_matches_the_fitted_chain.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn path_product_matches_the_fitted_chain() {
    let test = "path_product_matches_the_fitted_chain";
    let rows = 64_usize;
    let x: Vec<f64> = (0..rows).map(|index| index as f64).collect();
    let mediator: Vec<f64> = x.iter().map(|value| 2.0 * value).collect();
    let y: Vec<f64> = mediator.iter().map(|value| 3.0 * value).collect();
    let data = table(&["x", "m", "y"], &[x, mediator, y]);
    let result = executed(
        test,
        Study::tabular(data)
            .graph(dag(3, &[(0, 1), (1, 2)]))
            .query(CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::Paths {
                sources: Arc::from([v(0)]),
                outcome: v(2),
                max_paths: 8,
                max_len: 4,
                through: Arc::from([]),
            })))
            .inference(InferenceMode::Frequentist)
            .bootstrap_replicates(0),
        1,
        "gcm.fit",
    );
    let AttributionOutcome::Change(change) =
        result.attribution().map(|payload| payload.outcome.clone()).expect("attribution")
    else {
        panic!("{test}: paths publish a change attribution");
    };
    let path = change.path_breakdown.first().map(|item| item.contribution).unwrap_or(f64::NAN);
    let mechanisms = result.attribution().expect("payload").mechanisms.len();
    let values = [change.total_change, path, mechanisms as f64];
    let passed =
        (values[0] - 6.0).abs() < 1e-6 && (values[1] - 6.0).abs() < 1e-6 && mechanisms == 3;
    assert!(passed, "{test}: {values:?}");
    exact(
        "gcm.attribute.mechanism_refit",
        "gcm.attribute.mechanism_refit.point",
        test,
        "Attribute",
        "Dag",
        u64::try_from(rows).expect("rows"),
        &values,
        passed,
    );
}

#[doc = "antecedent-calibration-group 2221 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_bootstrap_interval cov.attribute.dag.frequentist.bootstrap_se.l95.row_bootstrap_covers_the_intercept_shift.v2_validation_not_applicable.distribution_change"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_bootstrap_interval cov.attribute.dag.frequentist.bootstrap_se.l90.row_bootstrap_covers_the_intercept_shift.v2_validation_not_applicable.distribution_change"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_bootstrap_interval cov.attribute.dag.frequentist.bootstrap_se.l95.row_bootstrap_covers_the_intercept_shift.v2_validation_not_applicable.root_cause"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_bootstrap_interval cov.attribute.dag.frequentist.bootstrap_se.l90.row_bootstrap_covers_the_intercept_shift.v2_validation_not_applicable.root_cause"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn row_bootstrap_covers_the_intercept_shift() {
    let test = "row_bootstrap_covers_the_intercept_shift";
    let truth = COMPARISON - BASELINE;
    let pop = grid_n(POPULATION);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0003, replicate);
        let (data, rows) = change_rows(seed);
        assert_eq!(rows, pop, "one grid size per run");
        vec![
            (attribute_frequentist(test, data.clone(), change_query(false, rows), seed), truth),
            (attribute_frequentist(test, data, change_query(true, rows), seed), truth),
        ]
    });
    score_runs(
        test,
        "pair_rows",
        "bootstrap_se",
        "gcm.attribute.mechanism_refit.row_bootstrap_interval",
        "gcm.attribute.mechanism_refit",
        &construction(
            "Attribute",
            "Dag",
            "tabular",
            "Frequentist",
            "gcm.fit",
            "bootstrap_se",
            "gcm.attribute.mechanism_refit",
        ),
        &["distribution_change", "root_cause"],
        &runs,
        scope(2 * pop, Some(REPLICATES), None),
        false,
    );
}

#[doc = "antecedent-calibration-group 2222 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.change_total"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.change_total"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.change_mechanism_x"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.change_mechanism_x"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.change_mechanism_y"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.change_mechanism_y"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.path_total"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.path_total"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.path_source"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.path_source"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.path_product"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.path_product"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.feature_x"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.feature_x"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l95.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.mean_anomaly"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.row_weight_posterior cov.attribute.dag.bayesian.posterior_quantile.l90.row_weight_posterior_covers_the_declared_targets.v2_validation_not_applicable.mean_anomaly"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn row_weight_posterior_covers_the_declared_targets() {
    let test = "row_weight_posterior_covers_the_declared_targets";
    let total = COMPARISON - BASELINE;
    let rows = grid_n(ROWS);
    let pop = grid_n(POPULATION);
    let product = "gcm.attribute.mechanism_refit.row_weight_posterior";
    let unit = "gcm.attribute.mechanism_refit";
    let built = construction(
        "Attribute",
        "Dag",
        "tabular",
        "Bayesian",
        "gcm.fit.bayesian",
        "posterior_quantile",
        unit,
    );
    let change = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0004, replicate);
        let (data, width) = change_rows(seed);
        assert_eq!(width, pop, "one grid size per run");
        let query = change_query(false, width);
        attribute_posterior(test, data, query, seed, 3, &[0, 1, 2])
            .into_iter()
            .zip([total, 0.0, total])
            .map(|(pair, truth)| (pair, truth))
            .collect()
    });
    score_runs(
        test,
        "pair_rows",
        "posterior_quantile",
        product,
        unit,
        &built,
        &["change_total", "change_mechanism_x", "change_mechanism_y"],
        &change,
        scope(2 * pop, None, u32::try_from(DRAWS).ok()),
        false,
    );
    let table_runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0005, replicate);
        let [x, y] = pair_columns(rows, seed, |_| CENTER);
        let feature_truth = SLOPE * (1.0 + x.iter().sum::<f64>() / x.len() as f64);
        let data = table(&["x", "y"], &[x, y]);
        let paths = attribute_posterior(
            test,
            data.clone(),
            CausalQuery::Attribute(AttributeQuery::new(paths_target())),
            seed,
            3,
            &[0, 1, 2],
        );
        let feature = attribute_posterior(
            test,
            data.clone(),
            CausalQuery::Attribute(AttributeQuery::new(feature_target())),
            seed,
            1,
            &[0],
        );
        let anomaly = attribute_posterior(
            test,
            data,
            CausalQuery::Attribute(AttributeQuery::new(anomaly_target())),
            seed,
            1,
            &[0],
        );
        let mut scored = Vec::with_capacity(5);
        for pair in paths {
            scored.push((pair, SLOPE));
        }
        scored.push((feature[0], feature_truth));
        scored.push((anomaly[0], 1.0));
        scored
    });
    score_runs(
        test,
        "pair_rows",
        "posterior_quantile",
        product,
        unit,
        &built,
        &["path_total", "path_source", "path_product", "feature_x", "mean_anomaly"],
        &table_runs,
        scope(rows, None, u32::try_from(DRAWS).ok()),
        false,
    );
}

#[doc = "antecedent-calibration-group 2223 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.temporal_block_bootstrap_interval cov.attribute.temporal_dag.frequentist.circular_block_se.l95.temporal_block_bootstrap_covers_the_intercept_shift.v2_validation_not_applicable.total_change"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.temporal_block_bootstrap_interval cov.attribute.temporal_dag.frequentist.circular_block_se.l90.temporal_block_bootstrap_covers_the_intercept_shift.v2_validation_not_applicable.total_change"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn temporal_block_bootstrap_covers_the_intercept_shift() {
    let test = "temporal_block_bootstrap_covers_the_intercept_shift";
    let truth = COMPARISON - BASELINE;
    let pop = grid_n(SERIES_POPULATION);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0006, replicate);
        let data =
            lag_chain_rows(2 * pop, seed, |index| if index < pop { BASELINE } else { COMPARISON });
        let result = executed(
            test,
            Study::series(data)
                .graph(lag_dag())
                .query(change_query(false, pop))
                .inference(InferenceMode::Frequentist)
                .bootstrap_replicates(REPLICATES),
            seed,
            "gcm.fit",
        );
        vec![(scalar_normal_pair(&result), truth)]
    });
    score_runs(
        test,
        "lag_chain_rows",
        "circular_block_se",
        "gcm.attribute.mechanism_refit.temporal_block_bootstrap_interval",
        "gcm.attribute.mechanism_refit",
        &construction(
            "Attribute",
            "TemporalDag",
            "series",
            "Frequentist",
            "gcm.fit",
            "circular_block_se",
            "gcm.attribute.mechanism_refit",
        ),
        &["total_change"],
        &runs,
        scope(2 * pop, Some(REPLICATES), None),
        false,
    );
}

#[doc = "antecedent-calibration-group 2224 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.temporal_block_weight_posterior cov.attribute.temporal_dag.bayesian.posterior_quantile.l95.temporal_block_posterior_covers_the_intercept_shift.v2_validation_not_applicable.total_change"]
#[doc = "antecedent-calibration-assay capability:gcm.attribute.mechanism_refit gcm.attribute.mechanism_refit.temporal_block_weight_posterior cov.attribute.temporal_dag.bayesian.posterior_quantile.l90.temporal_block_posterior_covers_the_intercept_shift.v2_validation_not_applicable.total_change"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn temporal_block_posterior_covers_the_intercept_shift() {
    let test = "temporal_block_posterior_covers_the_intercept_shift";
    let truth = COMPARISON - BASELINE;
    let pop = grid_n(SERIES_POPULATION);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0007, replicate);
        let data =
            lag_chain_rows(2 * pop, seed, |index| if index < pop { BASELINE } else { COMPARISON });
        let result = executed(
            test,
            Study::series(data)
                .graph(lag_dag())
                .query(change_query(false, pop))
                .inference(bayesian(DRAWS))
                .bootstrap_replicates(0),
            seed,
            "gcm.fit.bayesian",
        );
        vec![(posterior_pair(&result, 0), truth)]
    });
    score_runs(
        test,
        "lag_chain_rows",
        "posterior_quantile",
        "gcm.attribute.mechanism_refit.temporal_block_weight_posterior",
        "gcm.attribute.mechanism_refit",
        &construction(
            "Attribute",
            "TemporalDag",
            "series",
            "Bayesian",
            "gcm.fit.bayesian",
            "posterior_quantile",
            "gcm.attribute.mechanism_refit",
        ),
        &["total_change"],
        &runs,
        scope(2 * pop, None, u32::try_from(DRAWS).ok()),
        false,
    );
}

#[doc = "antecedent-calibration-group 2225 once"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.draws cov.simulate.dag.frequentist.none.l95.hard_set_draws_match_the_closed_form.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn hard_set_draws_match_the_closed_form() {
    let test = "hard_set_draws_match_the_closed_form";
    let rows = 80_usize;
    let data = pair_rows(rows, 1, |_| CENTER);
    let set = Arc::<[Intervention]>::from([Intervention::set(v(1), Value::f64(4.0))]);
    let sample = executed(
        test,
        Study::tabular(data.clone())
            .graph(pair_dag())
            .query(CausalQuery::Simulate(SimulateQuery::new(
                SimulationTarget::InterventionalSample {
                    interventions: Arc::clone(&set),
                    draws: 64,
                    seed: 4,
                },
            )))
            .inference(InferenceMode::Frequentist)
            .bootstrap_replicates(0),
        4,
        "gcm.fit",
    );
    let SimulationOutcome::Sample(batch) = sample.simulation().expect("draws").outcome.clone()
    else {
        panic!("{test}: interventional draws");
    };
    let column = batch.column(1).expect("outcome column");
    let mean = column.iter().sum::<f64>() / column.len() as f64;
    let deviation = column.iter().map(|value| (value - 4.0).abs()).fold(0.0, f64::max);
    let policy = executed(
        test,
        Study::tabular(data)
            .graph(pair_dag())
            .query(CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::PolicyValue {
                interventions: set,
                outcome: v(1),
                draws: 64,
            })))
            .inference(InferenceMode::Frequentist)
            .bootstrap_replicates(0),
        5,
        "gcm.fit",
    );
    let SimulationOutcome::PolicyValue(value) =
        policy.simulation().expect("policy").outcome.clone()
    else {
        panic!("{test}: policy value");
    };
    let mechanisms = policy.simulation().expect("payload").mechanisms.len();
    let values =
        [mean, deviation, value.policy_mean, value.policy_simulation_stderr, mechanisms as f64];
    let passed = deviation < 1e-12
        && (value.policy_mean - 4.0).abs() < 1e-12
        && value.policy_simulation_stderr < 1e-12
        && mechanisms == 2;
    assert!(passed, "{test}: {values:?}");
    exact(
        "gcm.simulate.mechanism_refit",
        "gcm.simulate.mechanism_refit.draws",
        test,
        "Simulate",
        "Dag",
        u64::try_from(rows).expect("rows"),
        &values,
        passed,
    );
}

#[doc = "antecedent-calibration-group 2226 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_bootstrap_interval cov.simulate.dag.frequentist.bootstrap_se.l95.policy_bootstrap_covers_the_closed_form_shift.v2_validation_not_applicable.do_difference"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_bootstrap_interval cov.simulate.dag.frequentist.bootstrap_se.l90.policy_bootstrap_covers_the_closed_form_shift.v2_validation_not_applicable.do_difference"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_bootstrap_interval cov.simulate.dag.frequentist.bootstrap_se.l95.policy_bootstrap_covers_the_closed_form_shift.v2_validation_not_applicable.shift_difference"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_bootstrap_interval cov.simulate.dag.frequentist.bootstrap_se.l90.policy_bootstrap_covers_the_closed_form_shift.v2_validation_not_applicable.shift_difference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn policy_bootstrap_covers_the_closed_form_shift() {
    let test = "policy_bootstrap_covers_the_closed_form_shift";
    let rows = grid_n(SIM_ROWS);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0008, replicate);
        let run = |program: fn() -> Arc<[Intervention]>| {
            let result = executed(
                test,
                Study::tabular(chain_rows(rows, seed))
                    .graph(chain_dag())
                    .query(policy_query(program))
                    .inference(InferenceMode::Frequentist)
                    .bootstrap_replicates(REPLICATES),
                seed,
                "gcm.fit",
            );
            scalar_normal_pair(&result)
        };
        vec![(run(do_t), 1.5), (run(shift_t), 0.75)]
    });
    score_runs(
        test,
        "chain_rows",
        "bootstrap_se",
        "gcm.simulate.mechanism_refit.policy_value_row_bootstrap_interval",
        "gcm.simulate.mechanism_refit",
        &construction(
            "Simulate",
            "Dag",
            "tabular",
            "Frequentist",
            "gcm.fit",
            "bootstrap_se",
            "gcm.simulate.mechanism_refit",
        ),
        &["do_difference", "shift_difference"],
        &runs,
        scope(rows, Some(REPLICATES), None),
        false,
    );
}

#[doc = "antecedent-calibration-group 2227 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l95.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.do_policy_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l90.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.do_policy_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l95.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.do_baseline_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l90.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.do_baseline_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l95.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.do_difference"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l90.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.do_difference"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l95.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.shift_policy_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l90.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.shift_policy_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l95.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.shift_baseline_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l90.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.shift_baseline_mean"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l95.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.shift_difference"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.policy_value_row_weight_posterior cov.simulate.dag.bayesian.posterior_quantile.l90.policy_posterior_covers_the_closed_form_means.v2_validation_not_applicable.shift_difference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn policy_posterior_covers_the_closed_form_means() {
    let test = "policy_posterior_covers_the_closed_form_means";
    let rows = grid_n(SIM_ROWS);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0009, replicate);
        let run = |program: fn() -> Arc<[Intervention]>, effect: f64| {
            let result = executed(
                test,
                Study::tabular(chain_rows(rows, seed))
                    .graph(chain_dag())
                    .query(policy_query(program))
                    .inference(bayesian(DRAWS))
                    .bootstrap_replicates(0),
                seed,
                "gcm.fit.bayesian",
            );
            posterior_columns(&result, 3, &[0, 1, 2])
                .into_iter()
                .zip([effect, 0.0, effect])
                .map(|(pair, truth)| (pair, truth))
                .collect::<Vec<_>>()
        };
        let mut scored = run(do_t, 1.5);
        scored.extend(run(shift_t, 0.75));
        scored
    });
    score_runs(
        test,
        "chain_rows",
        "posterior_quantile",
        "gcm.simulate.mechanism_refit.policy_value_row_weight_posterior",
        "gcm.simulate.mechanism_refit",
        &construction(
            "Simulate",
            "Dag",
            "tabular",
            "Bayesian",
            "gcm.fit.bayesian",
            "posterior_quantile",
            "gcm.simulate.mechanism_refit",
        ),
        &[
            "do_policy_mean",
            "do_baseline_mean",
            "do_difference",
            "shift_policy_mean",
            "shift_baseline_mean",
            "shift_difference",
        ],
        &runs,
        scope(rows, None, u32::try_from(DRAWS).ok()),
        false,
    );
}

#[doc = "antecedent-calibration-group 2228 grid"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior cov.simulate.temporal_dag.bayesian.posterior_quantile.l95.rollout_posterior_covers_the_held_mean.v2_validation_not_applicable.step1_y"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior cov.simulate.temporal_dag.bayesian.posterior_quantile.l90.rollout_posterior_covers_the_held_mean.v2_validation_not_applicable.step1_y"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior cov.simulate.temporal_dag.bayesian.posterior_quantile.l95.rollout_posterior_covers_the_held_mean.v2_validation_not_applicable.step2_y"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior cov.simulate.temporal_dag.bayesian.posterior_quantile.l90.rollout_posterior_covers_the_held_mean.v2_validation_not_applicable.step2_y"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior cov.simulate.temporal_dag.bayesian.posterior_quantile.l95.rollout_posterior_covers_the_held_mean.v2_validation_not_applicable.step3_y"]
#[doc = "antecedent-calibration-assay capability:gcm.simulate.mechanism_refit gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior cov.simulate.temporal_dag.bayesian.posterior_quantile.l90.rollout_posterior_covers_the_held_mean.v2_validation_not_applicable.step3_y"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn rollout_posterior_covers_the_held_mean() {
    let test = "rollout_posterior_covers_the_held_mean";
    let held = CENTER + SLOPE;
    let rows = grid_n(ROLLOUT_SERIES);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_000A, replicate);
        let data = lag_chain_rows(rows, seed, |_| CENTER);
        let schedule = InterventionSequence::new(vec![SequencedIntervention::new(
            Intervention::set(v(0), Value::f64(1.0)),
            TemporalPolicy::Sustained {
                from: 0,
                until: i32::try_from(ROLLOUT_STEPS).expect("steps") - 1,
            },
        )]);
        let target = SimulationTarget::TemporalRollout {
            schedule,
            n_rows: ROLLOUT_ROWS,
            n_steps: ROLLOUT_STEPS,
            window: 0,
            history: Arc::from([]),
            seed: 9,
        };
        let limits = TemporalMaterializationLimits { max_work: ROLLOUT_WORK, ..Default::default() };
        let ctx = ExecutionContext::for_tests(seed).with_temporal_materialization_limits(limits);
        let result = executed_in(
            test,
            Study::series(data)
                .graph(lag_dag())
                .query(CausalQuery::Simulate(SimulateQuery::new(target)))
                .inference(bayesian(DRAWS))
                .bootstrap_replicates(0),
            &ctx,
            "gcm.fit.bayesian",
        );
        // Two variables per step, then one path per variable and step. The mean of
        // `y` at step `s` is column `2s + 1`; steps 1, 2 and 3 are columns 3, 5 and 7.
        posterior_columns(&result, 16, &[3, 5, 7]).into_iter().map(|pair| (pair, held)).collect()
    });
    score_runs(
        test,
        "lag_chain_rows",
        "posterior_quantile",
        "gcm.simulate.mechanism_refit.temporal_rollout_block_weight_posterior",
        "gcm.simulate.mechanism_refit",
        &construction(
            "Simulate",
            "TemporalDag",
            "series",
            "Bayesian",
            "gcm.fit.bayesian",
            "posterior_quantile",
            "gcm.simulate.mechanism_refit",
        ),
        &["step1_y", "step2_y", "step3_y"],
        &runs,
        scope(rows, None, u32::try_from(DRAWS).ok()),
        false,
    );
}

/// Benjamini-Hochberg step-up adjusted p-values, written from the definition.
fn benjamini_hochberg(p: &[f64]) -> Vec<f64> {
    let m = p.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut adjusted = vec![0.0; m];
    let mut running = 1.0_f64;
    for rank in (1..=m).rev() {
        let index = order[rank - 1];
        running = running.min(p[index] * m as f64 / rank as f64);
        adjusted[index] = running;
    }
    adjusted
}

fn mechanism_change_detections(
    test: &str,
    data: TabularData,
    graph: Dag,
    query: MechanismChangeQuery,
    method: MechanismChangeTest,
    inference: InferenceMode,
    seed: u64,
) -> Option<Vec<antecedent_attribution::MechanismChangeDetection>> {
    let study = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::MechanismChange {
            query,
            test: method,
        })))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .map_err(|error| eprintln!("{test}: {error}"))
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    match result.attribution().map(|payload| payload.outcome.clone()) {
        Some(AttributionOutcome::MechanismChange(found)) => Some(found),
        _ => None,
    }
}

#[doc = "antecedent-calibration-group 2298 once"]
#[doc = "antecedent-calibration-assay capability:attribution.mechanism_change_detection attribution.mechanism_change_detection.flag cov.attribute.dag.frequentist.none.l95.detection_flag_matches_the_exact_reference.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn detection_flag_matches_the_exact_reference() {
    // The frozen reference of `x -> y`, `x -> z` (an intercept shift in `y` only, and a case with
    // no shift) evaluates the Welch and likelihood-ratio p-values of the cross-fitted residuals
    // by exact rational least squares and 50-digit arithmetic, independently of the product.
    let test = "detection_flag_matches_the_exact_reference";
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../antecedent-attribution/tests/oracle_data/mechanism_change_detection_reference.json"
    ))
    .expect("reference");
    let floats = |value: &serde_json::Value| -> Vec<f64> {
        value.as_array().expect("array").iter().map(|x| x.as_f64().expect("number")).collect()
    };
    let mut values = Vec::new();
    let mut passed = true;
    let mut rows = 0_u64;
    for name in ["shifted_intercept", "both_unchanged"] {
        let case = reference["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|case| case["name"] == name)
            .expect("reference case");
        let n_base = usize::try_from(case["n_base"].as_u64().expect("n_base")).expect("rows");
        let n_comp = usize::try_from(case["n_comp"].as_u64().expect("n_comp")).expect("rows");
        let n = n_base + n_comp;
        rows += u64::try_from(n).expect("rows");
        let data =
            table(&["x", "y", "z"], &[floats(&case["x"]), floats(&case["y"]), floats(&case["z"])]);
        for (method, key) in [
            (MechanismChangeTest::MeanDifference, "mean_diff"),
            (MechanismChangeTest::LikelihoodRatio, "likelihood_ratio"),
        ] {
            let query = MechanismChangeQuery::new(
                [v(1), v(2)],
                PopulationSelector::TimeRange { start: 0, end: n_base },
                PopulationSelector::TimeRange { start: n_base, end: n },
                0.05,
                10,
            );
            let found = mechanism_change_detections(
                test,
                data.clone(),
                dag(3, &[(0, 1), (0, 2)]),
                query,
                method,
                InferenceMode::Frequentist,
                3,
            )
            .unwrap_or_else(|| panic!("{test}: {name} {key} publishes detections"));
            assert_eq!(found.len(), 2, "{test}: {name} {key}: one detection per target");
            let want_raw: Vec<f64> = ["y", "z"]
                .iter()
                .map(|target| {
                    case["targets"][*target][key]["p_value"].as_f64().expect("reference p-value")
                })
                .collect();
            let want_adjusted = benjamini_hochberg(&want_raw);
            for ((detection, raw), adjusted) in found.iter().zip(&want_raw).zip(&want_adjusted) {
                let got_adjusted = detection.adjusted_p_value.unwrap_or(f64::NAN);
                passed &= (detection.p_value - raw).abs() <= 1e-5 * raw.abs().max(1e-300);
                passed &= (got_adjusted - adjusted).abs() <= 1e-5 * adjusted.abs().max(1e-300);
                passed &= detection.changed == (*adjusted < 0.05);
                values.push(detection.p_value);
                values.push(got_adjusted);
                values.push(if detection.changed { 1.0 } else { 0.0 });
            }
            // The shifted intercept is in `y` only; the unchanged case flags nothing.
            let want_flags =
                if name == "shifted_intercept" { [true, false] } else { [false, false] };
            passed &= found.iter().map(|detection| detection.changed).eq(want_flags);
        }
    }
    assert!(passed, "{test}: {values:?}");
    exact(
        "attribution.mechanism_change_detection",
        "attribution.mechanism_change_detection.flag",
        test,
        "Attribute",
        "Dag",
        rows,
        &values,
        passed,
    );
}

/// Prior probability of a change the mechanism-change query declares.
const CHANGE_PRIOR: f64 = 0.5;
/// Intercept shift of the target's mechanism when it changes.
const CHANGE_SHIFT: f64 = 1.0;
/// Rows of each population of a mechanism-change design.
const CHANGE_ROWS: usize = 150;

#[doc = "antecedent-calibration-group 2299 grid"]
#[doc = "antecedent-calibration-assay capability:attribution.mechanism_change_detection attribution.mechanism_change_detection.posterior_probability cov.attribute.dag.bayesian.change_indicator_credible_set.l95.change_posterior_set_covers_the_drawn_indicator.v2_validation_not_applicable.change_indicator"]
#[doc = "antecedent-calibration-assay capability:attribution.mechanism_change_detection attribution.mechanism_change_detection.posterior_probability cov.attribute.dag.bayesian.change_indicator_credible_set.l90.change_posterior_set_covers_the_drawn_indicator.v2_validation_not_applicable.change_indicator"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn change_posterior_set_covers_the_drawn_indicator() {
    // The change indicator is drawn from the declared prior, so a posterior that is right about
    // the law of the data holds the drawn indicator in its smallest credible set (the more
    // probable value alone once its mass reaches the level, else both) at least as often as the
    // level. The set is scored as `[0, 1]` when it holds the truth and `[2, 3]` when it misses.
    let test = "change_posterior_set_covers_the_drawn_indicator";
    let unit = "attribution.mechanism_change_detection";
    let interval = "change_indicator_credible_set";
    let built = construction("Attribute", "Dag", "tabular", "Bayesian", "gcm.fit", interval, unit);
    let pop = grid_n(CHANGE_ROWS);
    let facts = scope(2 * pop, None, None);
    let mut tallies = level_tallies(
        test,
        "pair_rows",
        interval,
        &["change_indicator"],
        unit,
        "attribution.mechanism_change_detection.posterior_probability",
    );
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0x6C3D_0010, replicate);
        let change = unit_uniform(seed) < CHANGE_PRIOR;
        let shift = if change { CHANGE_SHIFT } else { 0.0 };
        let data =
            pair_rows(2 * pop, seed, |index| if index < pop { CENTER } else { CENTER + shift });
        let query = MechanismChangeQuery::new(
            [v(1)],
            PopulationSelector::TimeRange { start: 0, end: pop },
            PopulationSelector::TimeRange { start: pop, end: 2 * pop },
            0.05,
            4,
        )
        .with_change_prior(CHANGE_PRIOR);
        let found = mechanism_change_detections(
            test,
            data,
            pair_dag(),
            query,
            MechanismChangeTest::LikelihoodRatio,
            bayesian(8),
            seed,
        )?;
        let probability = found.first()?.posterior_probability?;
        Some((change, probability))
    });
    for scored in &runs {
        for (index, level) in [REPORTED_LEVEL, GATE_LEVEL].into_iter().enumerate() {
            let tally = &mut tallies[index];
            match scored {
                None => tally.skip(),
                Some((change, probability)) => {
                    let truth_mass = if *change { *probability } else { 1.0 - probability };
                    let miss = 1.0 - truth_mass >= level;
                    tally.bind_validation(&built, facts, "not_applicable");
                    tally.record(Some(if miss { (2.0, 3.0) } else { (0.0, 1.0) }), 1.0);
                }
            }
        }
    }
    gate_at_least(
        &tallies,
        "change indicator drawn from the declared prior; the credible set is the more probable \
         value alone or both values, so it holds at least its stated mass",
    );
}
