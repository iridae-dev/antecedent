//! Planted-graph measurements of four discovery routes that published a product no assay scored.
//!
//! Each test repeats one whole compiled route on independent data generated from a known graph
//! and scores the structure the route publishes against that graph with the metric its claim
//! states. A refusal, an error or an incomplete result is a miss, never a skip.
//!
//! * `PerPopulationStructureSearch`: PC (partial-correlation test, `alpha = 0.001`) run on the
//!   rows of a chain population `x -> y -> z` and a collider population `x -> y <- z`; the score
//!   is the structural Hamming distance between each population's marked edges, as the
//!   per-population report lines them up, and the Markov-equivalence class of its own planted
//!   graph (the chain class keeps both edges undirected, the collider compels both).
//! * `ScopedStaticSearch`: PC on a table generated from `v0 -> v1 -> v2 <- v3` under a scope that
//!   affects `v3` and fixes the three pairs among `v0, v1, v2` as the planted structure has
//!   them; the score is the structural Hamming distance of the scoped result to the planted
//!   class `v0 - v1`, `v1 -> v2 <- v3`, and, at conditioning size zero, the difference between
//!   the number of tests run and the hand count `C(4,2) - C(3,2) = 3`.
//! * `SampleSplitDiscovery`: the same PC contract on the discovery part of a seeded row split of
//!   a collider `x -> z <- y`; the score is the structural Hamming distance between the
//!   structure on the discovery part and the planted collider class.
//! * `DiscoveryValidation`: the block-bootstrap link-frequency check of PCMCI on a series whose
//!   only link is `x(t-1) -> y(t)`; the links selected on at least half the resamples are
//!   scored against that link set by symmetric difference.
//! * `LearnedRpcmciDiscovery`: learned two-regime RPCMCI on a series whose first regime has the
//!   link `x(t-1) -> y(t)` and whose second has `y(t-1) -> x(t)`; a replicate succeeds when the
//!   learned labels agree with the planted regimes on at least 94% of rows (up to label
//!   permutation) and each regime's graph holds its planted directed link and not the reverse.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    deprecated,
    reason = "bounded replicate indices and design sizes in a measurement fixture"
)]

mod common;

use antecedent::DiscoverySpec;
use antecedent::GraphRef;
use antecedent::Study;
use antecedent::analysis::compiled_per_population_discovery::PerPopulationSearchRequest;
use antecedent::analysis::discovery_validation::{DiscoveryCheck, DiscoveryCheckReport};
use antecedent::analysis::rpcmci_portable::LearnedRpcmciRequest;
use antecedent::analysis::sample_split_analysis::{SplitRule, discover_on_split};
use antecedent::analysis::selective_discovery::{
    FixedKind, FixedStatement, ScopeJustification, ScopeReceipt, ScopedDiscoveryContract,
    scoped_static_search,
};
use antecedent::discovery::{BackgroundKnowledge, DiscoverParams, MultiDatasetConstraints};
use antecedent::discovery_defaults::{DEFAULT_MAX_COND_SIZE, resolve_ci};
use antecedent_core::{CausalRng, ExecutionContext, VariableId};
use antecedent_data::{SamplingRegularity, TabularData, TimeIndex, TimeSeriesData};
use antecedent_discovery::selective::{CiTestSpec, Mark, StaticAlgorithm, StaticDiscoveryContract};
use antecedent_graph::{Endpoint, NodeRef, TemporalCpdag};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_n, grid_salt, map_replicates, n_sim,
    stream_seed,
};

const LEVEL: f64 = 0.95;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn replicate_seed(family: u64, replicate: u64) -> u64 {
    stream_seed(family, replicate) ^ grid_salt()
}

/// The runs below read PCMCI and RPCMCI, which recurse deeply enough to want a large stack.
fn on_large_stack<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    antecedent::support::caller_thread()
        .stack_size(32 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap()
}

fn construction(query: &str, graph_class: &str, modality: &str, unit: &str) -> Construction {
    Construction {
        query: query.into(),
        graph_class: graph_class.into(),
        structure: "fixed".into(),
        modality: modality.into(),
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

/// One replicate's score: whether the published structure is the planted one, and the distance.
struct Scored {
    success: bool,
    distance: f64,
}

impl Scored {
    const MISS: Self = Self { success: false, distance: -1.0 };

    fn by_distance(distance: usize) -> Self {
        Self { success: distance == 0, distance: distance as f64 }
    }
}

/// Score every replicate of one assay: bind its construction, count a success or a miss.
fn score(
    test: &'static str,
    unit: &str,
    product: &'static str,
    construction: &Construction,
    rows: usize,
    criterion: &str,
    outcomes: Vec<Scored>,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "planted_graph", interval: "none" },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product(product);
    for outcome in outcomes {
        tally.bind_validation(construction, scope(rows), "not_applicable");
        tally.record_performance(&outcome.distance, outcome.success);
    }
    tally.assert_performance(criterion);
}

struct Lcg(u64);

impl Lcg {
    fn normal(&mut self) -> f64 {
        let mut unit = || {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (f64::from(u32::try_from(self.0 >> 40).unwrap()) + 0.5) / f64::from(1u32 << 24)
        };
        let (u, w) = (unit(), unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

fn frame(x: &[f64], y: &[f64], z: &[f64]) -> TabularData {
    TabularData::from_f64_columns([("x", x), ("y", y), ("z", z)]).unwrap()
}

/// `x -> y -> z`.
fn chain(rows: usize, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut x, mut y, mut z) = (vec![], vec![], vec![]);
    for _ in 0..rows {
        let a = rng.normal();
        let b = 0.8 * a + 0.6 * rng.normal();
        let c = 0.8 * b + 0.6 * rng.normal();
        x.push(a);
        y.push(b);
        z.push(c);
    }
    frame(&x, &y, &z)
}

/// `x -> y <- z`.
fn collider_on_y(rows: usize, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut x, mut y, mut z) = (vec![], vec![], vec![]);
    for _ in 0..rows {
        let a = rng.normal();
        let c = rng.normal();
        let b = 0.8 * a + 0.8 * c + 0.5 * rng.normal();
        x.push(a);
        y.push(b);
        z.push(c);
    }
    frame(&x, &y, &z)
}

/// `x -> z <- y`, with `z` the third column.
fn collider_on_z(rows: usize, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut x, mut y, mut z) = (vec![], vec![], vec![]);
    for _ in 0..rows {
        let a = rng.normal();
        let b = rng.normal();
        let c = 0.8 * a + 0.8 * b + 0.5 * rng.normal();
        x.push(a);
        y.push(b);
        z.push(c);
    }
    frame(&x, &y, &z)
}

fn pc_contract(seed: u64) -> StaticDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..3).map(VariableId::from_raw).collect(),
        CiTestSpec::named("parcorr"),
        seed,
    );
    contract.fdr = None;
    contract.constraints.alpha = 0.001;
    contract
}

/// Size of the symmetric difference of two edge sets.
fn symmetric_difference<T: Ord + Clone>(found: &[T], planted: &[T]) -> usize {
    let found: std::collections::BTreeSet<T> = found.iter().cloned().collect();
    let planted: std::collections::BTreeSet<T> = planted.iter().cloned().collect();
    found.symmetric_difference(&planted).count()
}

type MarkedEdge = (u32, u32, u8, u8);

fn mark_code(mark: Mark) -> u8 {
    match mark {
        Mark::Tail => 0,
        Mark::Arrow => 1,
        _ => 2,
    }
}

// ---------------------------------------------------------------------------------------------
// PerPopulationStructureSearch
// ---------------------------------------------------------------------------------------------

const PER_POPULATION_UNIT: &str = "discovery.per_population_structure_search";

/// Marked edges `(a, b, mark at a, mark at b)` of a population in the report's edge lineup.
fn population_edges(
    report: &antecedent_discovery::selective::populations::PerPopulationReport,
    label: &str,
) -> Vec<MarkedEdge> {
    report
        .edges
        .iter()
        .filter_map(|edge| {
            let marks = edge.marks.iter().find(|(population, _)| population == label)?.1?;
            Some((edge.a.variable, edge.b.variable, mark_code(marks.0), mark_code(marks.1)))
        })
        .collect()
}

fn per_population_replicate(rows: usize, seed: u64) -> Scored {
    let ctx = ExecutionContext::for_tests(seed);
    let request = PerPopulationSearchRequest::new(
        pc_contract(seed),
        vec![
            ("south".to_owned(), collider_on_y(rows, stream_seed(seed, 2))),
            ("north".to_owned(), chain(rows, stream_seed(seed, 1))),
        ],
    );
    let Ok(compiled) = Study::compile_per_population_discovery(request, &ctx) else {
        return Scored::MISS;
    };
    let Ok(run) = compiled.execute(&ctx) else { return Scored::MISS };
    let Some(report) = run.driver().report() else { return Scored::MISS };
    if report.populations.iter().any(|population| population.search_incomplete) {
        return Scored::MISS;
    }
    // The chain class keeps both edges undirected; the collider class compels both.
    let north_planted: [MarkedEdge; 2] = [(0, 1, 0, 0), (1, 2, 0, 0)];
    let south_planted: [MarkedEdge; 2] = [(0, 1, 0, 1), (1, 2, 1, 0)];
    Scored::by_distance(
        symmetric_difference(&population_edges(report, "north"), &north_planted)
            + symmetric_difference(&population_edges(report, "south"), &south_planted),
    )
}

/// The per-population search recovers the Markov-equivalence class of each population's own
/// planted graph: the summed structural Hamming distance of the two marked edge sets is zero.
#[doc = "antecedent-measurement-group 2518 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.per_population_structure_search discovery.per_population_search.class_recovery.1 cov.per_population_discovery.cpdag.frequentist.none.l95.per_population_search_recovers_each_planted_class.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn per_population_search_recovers_each_planted_class() {
    antecedent::evidence_unit!("capability", "discovery.per_population_structure_search");
    let rows = grid_n(1000);
    let outcomes =
        map_replicates(n_sim(), |rep| per_population_replicate(rows, replicate_seed(0x2518, rep)));
    score(
        "per_population_search_recovers_each_planted_class",
        PER_POPULATION_UNIT,
        "discovery.per_population_search.class_recovery.1",
        &construction("PerPopulationDiscovery", "Cpdag", "tabular", PER_POPULATION_UNIT),
        rows,
        "summed_structural_hamming_distance_to_the_planted_classes_is_zero",
        outcomes,
    );
}

// ---------------------------------------------------------------------------------------------
// SampleSplitDiscovery
// ---------------------------------------------------------------------------------------------

const SPLIT_UNIT: &str = "discovery.sample_split_discovery";

fn sample_split_replicate(rows: usize, seed: u64) -> Scored {
    let ctx = ExecutionContext::for_tests(seed);
    let data = collider_on_z(rows, stream_seed(seed, 1));
    let rule = SplitRule::SeededPermutation { seed: stream_seed(seed, 2), discovery_fraction: 0.4 };
    let Ok(split) = discover_on_split(&pc_contract(seed), &data, rule, &ctx) else {
        return Scored::MISS;
    };
    let outcome = split.outcome();
    if outcome.search_incomplete || outcome.orientation_conflict {
        return Scored::MISS;
    }
    let found: Vec<MarkedEdge> = outcome
        .structure
        .edges()
        .iter()
        .map(|edge| (edge.a.variable, edge.b.variable, mark_code(edge.at_a), mark_code(edge.at_b)))
        .collect();
    // The collider x -> z <- y: both edges compelled toward z.
    let planted: [MarkedEdge; 2] = [(0, 2, 0, 1), (1, 2, 0, 1)];
    Scored::by_distance(symmetric_difference(&found, &planted))
}

/// The structure discovered on the discovery part of a seeded row split is the planted collider
/// class: its structural Hamming distance to the planted marked edges is zero.
#[doc = "antecedent-measurement-group 2519 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.sample_split_discovery discovery.sample_split.discovered_class.1 cov.sample_split_discovery.cpdag.frequentist.none.l95.sample_split_discovery_recovers_the_planted_collider.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sample_split_discovery_recovers_the_planted_collider() {
    antecedent::evidence_unit!("capability", "discovery.sample_split_discovery");
    let rows = grid_n(1250);
    let outcomes =
        map_replicates(n_sim(), |rep| sample_split_replicate(rows, replicate_seed(0x2519, rep)));
    score(
        "sample_split_discovery_recovers_the_planted_collider",
        SPLIT_UNIT,
        "discovery.sample_split.discovered_class.1",
        &construction("SampleSplitDiscovery", "Cpdag", "tabular", SPLIT_UNIT),
        rows,
        "structural_hamming_distance_to_the_planted_class_is_zero",
        outcomes,
    );
}

// ---------------------------------------------------------------------------------------------
// DiscoveryValidation
// ---------------------------------------------------------------------------------------------

const VALIDATION_UNIT: &str = "discovery.discovery_validation";

/// `x(t-1) -> y(t)` with coefficient 0.8 and noise scale 0.2; `x` is white noise.
fn lag1_series(n: usize, seed: u64) -> TimeSeriesData {
    let mut rng = CausalRng::from_seed(seed);
    let mut normal = || {
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = normal();
        y[t] = 0.8 * x[t - 1] + 0.2 * normal();
    }
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    TimeSeriesData::try_new(
        data.storage().clone(),
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn pcmci_params() -> DiscoverParams {
    DiscoverParams {
        max_lag: 1,
        alpha: 0.01,
        fdr: None,
        ci: resolve_ci("parcorr", None).unwrap(),
        multi_dataset: MultiDatasetConstraints::default(),
        max_cond_size: DEFAULT_MAX_COND_SIZE,
        knowledge: BackgroundKnowledge::default(),
    }
}

fn validation_replicate(n: usize, seed: u64) -> Scored {
    on_large_stack(move || {
        let series = lag1_series(n, seed);
        let spec = DiscoverySpec::pcmci(pcmci_params(), "parcorr");
        let Ok(study) = Study::series(series).discovery(spec, vec![v(0), v(1)]).build() else {
            return Scored::MISS;
        };
        let ctx = ExecutionContext::for_tests(seed);
        let check = DiscoveryCheck::BlockBootstrap { replicates: 20, block_size: n / 10 };
        let Ok(validation) = study.validate_discovery(check, &ctx) else {
            return Scored::MISS;
        };
        let DiscoveryCheckReport::Stability(report) = validation.report() else {
            return Scored::MISS;
        };
        let stable: Vec<(u32, u32, u32)> = report
            .frequencies
            .iter()
            .filter(|link| link.frequency >= 0.5)
            .map(|link| {
                (link.link.source.raw(), link.link.target.raw(), link.link.source_lag.raw())
            })
            .collect();
        Scored::by_distance(symmetric_difference(&stable, &[(0, 1, 1)]))
    })
}

/// The block-bootstrap link-frequency check publishes exactly the planted link as its stable
/// set (links selected on at least half the resamples): the symmetric difference is empty.
#[doc = "antecedent-measurement-group 2516 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.discovery_validation discovery.validation.block_bootstrap_stable_links.1 cov.discovery_validation.temporal_dag.frequentist.none.l95.block_bootstrap_stability_selects_exactly_the_planted_link.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn block_bootstrap_stability_selects_exactly_the_planted_link() {
    antecedent::evidence_unit!("capability", "discovery.discovery_validation");
    let n = grid_n(400);
    let outcomes =
        map_replicates(n_sim(), |rep| validation_replicate(n, replicate_seed(0x2516, rep)));
    score(
        "block_bootstrap_stability_selects_exactly_the_planted_link",
        VALIDATION_UNIT,
        "discovery.validation.block_bootstrap_stable_links.1",
        &construction("DiscoveryValidation", "TemporalDag", "series", VALIDATION_UNIT),
        n,
        "stable_link_set_equals_the_planted_link_set",
        outcomes,
    );
}

// ---------------------------------------------------------------------------------------------
// LearnedRpcmciDiscovery
// ---------------------------------------------------------------------------------------------

const RPCMCI_UNIT: &str = "discovery.learned_rpcmci_discovery";

/// Two regimes: before `split`, `y(t) = 0.95 x(t-1) + noise` with `x` white; from `split`,
/// `x(t) = -2 + 0.9 (y(t-1) - 2.5) + noise` with `y` a shifted white sequence.
fn regime_series(rows: usize, split: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut random = CausalRng::from_seed(seed);
    let mut noise = || (0..12).map(|_| random.next_f64()).sum::<f64>() - 6.0;
    let mut x = vec![0.0; rows];
    let mut y = vec![0.0; rows];
    for t in 1..rows {
        if t >= split {
            y[t] = 2.5 + noise();
            x[t] = -2.0 + 0.9 * (y[t - 1] - 2.5) + 0.18 * noise();
        } else {
            x[t] = noise();
            y[t] = 0.95 * x[t - 1] + 0.18 * noise();
        }
    }
    (x, y)
}

/// Whether the regime graph holds the directed lag-one link `cause(t-1) -> effect(t)`.
fn has_link(graph: &TemporalCpdag, cause: VariableId, effect: VariableId) -> bool {
    let is = |node: NodeRef, var: VariableId, lag: u32| matches!(node, NodeRef::Lagged { variable, lag: which } if variable == var && which.raw() == lag);
    graph.edges().into_iter().any(|edge| {
        let a = graph.nodes()[edge.a.as_usize()];
        let b = graph.nodes()[edge.b.as_usize()];
        (is(a, cause, 1)
            && is(b, effect, 0)
            && edge.at_a == Endpoint::Tail
            && edge.at_b == Endpoint::Arrow)
            || (is(b, cause, 1)
                && is(a, effect, 0)
                && edge.at_b == Endpoint::Tail
                && edge.at_a == Endpoint::Arrow)
    })
}

fn rpcmci_replicate(rows: usize, seed: u64) -> Scored {
    on_large_stack(move || {
        let split = rows * 13 / 30;
        let (x, y) = regime_series(rows, split, seed);
        let request = LearnedRpcmciRequest {
            names: vec!["x".into(), "y".into()],
            columns: vec![x, y],
            interval_ns: 1,
            count: 2,
            select_count: false,
            starts: 4,
            max_iterations: 12,
            switch_penalty: 18.0,
            min_regime_len: Some(rows * 2 / 19),
            max_lag: 1,
            alpha: 0.01,
            fdr: false,
            max_cond_size: 2,
        };
        let ctx = ExecutionContext::production(seed, 1);
        let Ok(fitted) = request.run(&ctx) else { return Scored::MISS };
        let report = fitted.report();
        if report.assignments.len() != rows {
            return Scored::MISS;
        }
        let agree = report
            .assignments
            .iter()
            .enumerate()
            .filter(|&(i, &label)| (i >= split) == (label != 0))
            .count();
        let accuracy = agree.max(rows - agree) as f64 / rows as f64;
        let early = report.assignments[split / 2];
        let late = report.assignments[split + (rows - split) / 2];
        if early == late || accuracy < 0.94 {
            return Scored { success: false, distance: accuracy };
        }
        let (Ok(first), Ok(second)) = (fitted.accept_regime(early), fitted.accept_regime(late))
        else {
            return Scored { success: false, distance: accuracy };
        };
        let (GraphRef::TemporalCpdag(first), GraphRef::TemporalCpdag(second)) =
            (first.graph_ref(), second.graph_ref())
        else {
            return Scored { success: false, distance: accuracy };
        };
        let recovered = has_link(first, v(0), v(1))
            && !has_link(first, v(1), v(0))
            && has_link(second, v(1), v(0))
            && !has_link(second, v(0), v(1));
        Scored { success: recovered, distance: accuracy }
    })
}

/// Learned two-regime RPCMCI recovers the planted regimes and each regime's directed link.
#[doc = "antecedent-measurement-group 2517 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.learned_rpcmci_discovery discovery.learned_rpcmci.regime_graph_recovery.1 cov.learned_rpcmci.temporal_cpdag.frequentist.none.l95.learned_rpcmci_recovers_the_planted_regime_graphs.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_rpcmci_recovers_the_planted_regime_graphs() {
    antecedent::evidence_unit!("capability", "discovery.learned_rpcmci_discovery");
    let rows = grid_n(450);
    let outcomes =
        map_replicates(n_sim(), |rep| rpcmci_replicate(rows, replicate_seed(0x2517, rep)));
    score(
        "learned_rpcmci_recovers_the_planted_regime_graphs",
        RPCMCI_UNIT,
        "discovery.learned_rpcmci.regime_graph_recovery.1",
        &construction("LearnedRpcmci", "TemporalCpdag", "series", RPCMCI_UNIT),
        rows,
        "regime_labels_and_directed_links_match_the_planted_regimes",
        outcomes,
    );
}

// ---------------------------------------------------------------------------------------------
// ScopedStaticSearch
// ---------------------------------------------------------------------------------------------

const SCOPED_UNIT: &str = "discovery.scoped_static_search";

/// `v0 -> v1 -> v2 <- v3`.
fn scoped_table(rows: usize, seed: u64) -> TabularData {
    let mut rng = Lcg(seed);
    let (mut a, mut b, mut c, mut d) = (vec![], vec![], vec![], vec![]);
    for _ in 0..rows {
        let v0 = rng.normal();
        let v1 = 0.8 * v0 + 0.6 * rng.normal();
        let v3 = rng.normal();
        let v2 = 0.7 * v1 + 0.7 * v3 + 0.5 * rng.normal();
        a.push(v0);
        b.push(v1);
        c.push(v2);
        d.push(v3);
    }
    TabularData::from_f64_columns([("v0", &a[..]), ("v1", &b[..]), ("v2", &c[..]), ("v3", &d[..])])
        .unwrap()
}

fn scoped_request(seed: u64, max_cond: usize) -> ScopedDiscoveryContract {
    let mut contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Pc,
        (0..4).map(v).collect(),
        CiTestSpec::named("parcorr"),
        seed,
    );
    contract.fdr = None;
    contract.constraints.alpha = 0.001;
    contract.constraints.max_cond_size = max_cond;
    let fixed = |a: u32, b: u32, kind: FixedKind| FixedStatement {
        a: v(a),
        b: v(b),
        kind,
        justification: ScopeJustification::Assumption("the planted structure".into()),
    };
    let scope = ScopeReceipt::new(
        &contract.variables,
        vec![v(3)],
        vec![
            fixed(0, 1, FixedKind::Present),
            fixed(1, 2, FixedKind::Present),
            fixed(0, 2, FixedKind::Absent { separating_set: Some(vec![v(1)]) }),
        ],
    )
    .unwrap();
    ScopedDiscoveryContract { contract, scope }
}

fn scoped_class_replicate(rows: usize, seed: u64) -> Scored {
    let ctx = ExecutionContext::for_tests(seed);
    let data = scoped_table(rows, stream_seed(seed, 1));
    let Ok(result) = scoped_static_search(&scoped_request(seed, 3), &data, &ctx) else {
        return Scored::MISS;
    };
    if result.outcome.search_incomplete || result.outcome.orientation_conflict {
        return Scored::MISS;
    }
    let found: Vec<MarkedEdge> = result
        .outcome
        .structure
        .edges()
        .iter()
        .map(|edge| (edge.a.variable, edge.b.variable, mark_code(edge.at_a), mark_code(edge.at_b)))
        .collect();
    // v0 - v1 undirected, v1 -> v2 <- v3 compelled.
    let planted: [MarkedEdge; 3] = [(0, 1, 0, 0), (1, 2, 0, 1), (2, 3, 1, 0)];
    Scored::by_distance(symmetric_difference(&found, &planted))
}

fn scoped_work_replicate(rows: usize, seed: u64) -> Scored {
    let ctx = ExecutionContext::for_tests(seed);
    let data = scoped_table(rows, stream_seed(seed, 1));
    let Ok(result) = scoped_static_search(&scoped_request(seed, 0), &data, &ctx) else {
        return Scored::MISS;
    };
    Scored::by_distance(result.report.work.ci_tests_attempted.abs_diff(3) as usize)
}

/// The scoped search recovers the planted class restricted to the scope: its structural Hamming
/// distance to the planted marked edges is zero.
#[doc = "antecedent-measurement-group 2722 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.scoped_static_search discovery.scoped_static_search.class_recovery.1 cov.scoped_static_search.cpdag.frequentist.none.l95.scoped_search_recovers_the_planted_class_restricted_to_the_scope.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn scoped_search_recovers_the_planted_class_restricted_to_the_scope() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let rows = grid_n(1000);
    let outcomes =
        map_replicates(n_sim(), |rep| scoped_class_replicate(rows, replicate_seed(0x2722, rep)));
    score(
        "scoped_search_recovers_the_planted_class_restricted_to_the_scope",
        SCOPED_UNIT,
        "discovery.scoped_static_search.class_recovery.1",
        &construction("ScopedStaticSearch", "Cpdag", "tabular", SCOPED_UNIT),
        rows,
        "structural_hamming_distance_to_the_planted_class_is_zero",
        outcomes,
    );
}

/// The scoped search runs the hand-counted number of depth-zero tests, three of the six pairs.
#[doc = "antecedent-measurement-group 2723 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.scoped_static_search discovery.scoped_static_search.work_count.1 cov.scoped_static_search.cpdag.frequentist.none.l95.scoped_search_runs_the_hand_counted_work.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn scoped_search_runs_the_hand_counted_work() {
    antecedent::evidence_unit!("capability", "discovery.scoped_static_search");
    let rows = grid_n(1000);
    let outcomes =
        map_replicates(n_sim(), |rep| scoped_work_replicate(rows, replicate_seed(0x2723, rep)));
    score(
        "scoped_search_runs_the_hand_counted_work",
        SCOPED_UNIT,
        "discovery.scoped_static_search.work_count.1",
        &construction("ScopedStaticSearch", "Cpdag", "tabular", SCOPED_UNIT),
        rows,
        "tests_run_equal_the_hand_count_of_three",
        outcomes,
    );
}
