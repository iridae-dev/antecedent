//! Measurement assays for the structure-posterior products of the `DiscoverStatic` and
//! `DiscoverTemporal` routes that had no source assay,
//! and for the pooled structure posterior over completed tables.
//!
//! * The decision rule of a frequentist search, on a full-factorial table where `x` and `y` are
//!   exactly uncorrelated and `z = x + y + e / 2`: every marginal and partial correlation is a
//!   closed form, so PC removes `x - y` with an empty separating set and orients the collider
//!   `x -> z <- y`, the class of the generating DAG.
//! * The class posterior of the exact DAG posterior on a Gaussian chain `z -> t -> y`, scored by
//!   whether its smallest set of at least the stated mass holds the class of the chain.
//! * The bounded-lag template posterior of `x_t` iid, `y_t = 2 x_{t-1} + e / 2`, scored by
//!   whether its smallest set of at least the stated mass holds the single-lagged-edge template.
//! * The `graph_imputation.pooled_imputation_posterior` weights over four completed chain tables,
//!   compared with the equal-weight mixture of each table's separately enumerated exact
//!   posterior.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[cfg(feature = "development")]
use std::collections::BTreeMap;

use antecedent::discovery::{BayesianDiscoverParams, GraphMcmcSchedule, StaticDiscoverParams};
use antecedent::discovery_defaults::resolve_ci;
use antecedent::{CompiledExecution, DiscoveredStructure, DiscoverySpec, Study};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{TabularData, TimeSeriesData};
#[cfg(feature = "development")]
use antecedent_discovery::AdjacencyMask;
use antecedent_discovery::{BackgroundKnowledge, adjacency_mask_from_cpdag};
use antecedent_graph::{Cpdag, DenseNodeId};

use common::measurement::{
    Construction, CoverageSide, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_salt,
    map_replicates, n_sim, stream_seed,
};
use common::reported::{GATE_LEVEL, REPORTED_LEVEL};

const LEVEL: f64 = 0.95;
/// Unit of the static structure search and posterior routes (`DiscoverStatic`).
const STATIC_UNIT: &str = "discovery.discover_static";
/// Unit of the temporal structure posterior route (`DiscoverTemporal`).
const TEMPORAL_UNIT: &str = "discovery.discover_temporal";

/// The unit of the discovery route a design of this modality runs.
fn unit_of(modality: &str) -> &'static str {
    if modality == "series" { TEMPORAL_UNIT } else { STATIC_UNIT }
}
/// Interval method of a structure posterior scored as a credible set.
const STRUCTURE_SET: &str = "structure_credible_set";
/// Rows of a static structure-posterior design.
const SEARCH_ROWS: usize = 150;
/// Length of the series a temporal structure search reads.
const SEARCH_SERIES: usize = 200;

fn d(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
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

fn replicate_seed(family: u64, replicate: u64) -> u64 {
    stream_seed(family, replicate) ^ grid_salt()
}

fn construction(
    graph_class: &str,
    modality: &str,
    inference: &str,
    estimator: &str,
    interval: &str,
) -> Construction {
    Construction {
        query: "Discover".into(),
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
        unit: Some(format!("capability\t{}", unit_of(modality))),
    }
}

fn scope(rows: usize, draws: Option<u32>) -> ScopeFacts {
    ScopeFacts {
        row_count: u64::try_from(rows).expect("row count"),
        replicates_ok: None,
        posterior_draws: draws,
        unidentified_mass: 0.0,
    }
}

/// Whether the smallest set of atoms holding at least `level` of the posterior mass contains an
/// atom `hit` accepts: atoms are taken in decreasing weight until the mass reaches `level`.
fn credible_set_holds(weights: &[f64], hit: impl Fn(usize) -> bool, level: f64) -> bool {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    let mut mass = 0.0;
    for index in order {
        if hit(index) {
            return true;
        }
        mass += weights[index];
        if mass >= level {
            return false;
        }
    }
    false
}

/// Tallies of a structure credible set at the reported and the gate level.
fn set_tallies(
    test: &'static str,
    dgp: &'static str,
    product: &'static str,
    unit: &'static str,
) -> [CoverageTally; 2] {
    [REPORTED_LEVEL, GATE_LEVEL].map(|level| {
        CoverageTally::for_record(RecordKey { test, dgp, interval: STRUCTURE_SET }, level)
            .labelled("true_structure")
            .measures("capability", unit)
            .for_product(product)
    })
}

/// Score each run's set membership at both levels, then hold both at least nominal.
fn score_sets(
    tallies: &mut [CoverageTally; 2],
    runs: &[Option<[bool; 2]>],
    built: &Construction,
    facts: ScopeFacts,
) {
    for scored in runs {
        for (index, tally) in tallies.iter_mut().enumerate() {
            match scored {
                None => tally.skip(),
                Some(holds) => {
                    tally.bind_validation(built, facts, "not_applicable");
                    tally.record(Some(if holds[index] { (0.0, 1.0) } else { (2.0, 3.0) }), 1.0);
                }
            }
        }
    }
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|tally| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tally.assert_one_sided(
                    CoverageSide::Lower,
                    "true structure; a credible set of whole atoms holds at least its stated mass",
                );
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

#[doc = "antecedent-measurement-group 2300 once"]
#[doc = "antecedent-measurement-assay capability:discovery.discover_static discovery.structure_posterior.decision_rule cov.discover.cpdag.frequentist.none.l95.pc_decision_rule_orients_the_exact_collider.v2_validation_not_applicable.closed_form_collider"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn pc_decision_rule_orients_the_exact_collider() {
    // A full factorial of x, y and e over {-2, -1, 0, 1, 2}: every pair of factors has sample
    // correlation exactly 0, so with z = x + y + e / 2 the correlations are corr(x, y) = 0,
    // corr(x, z) = corr(y, z) = 1 / sqrt(2.25), and the partial correlation of x and y given z
    // is -1 / 1.25 = -0.8. Fisher's z test keeps x - z and y - z, removes x - y with the empty
    // separating set, and z outside it orients the collider x -> z <- y.
    let test = "pc_decision_rule_orients_the_exact_collider";
    let levels = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for &xi in &levels {
        for &yi in &levels {
            for &ei in &levels {
                x.push(xi);
                y.push(yi);
                z.push(xi + yi + 0.5 * ei);
            }
        }
    }
    let rows = x.len();
    let params = StaticDiscoverParams {
        alpha: 0.05,
        max_cond_size: 2,
        fdr: None,
        ci: resolve_ci("parcorr", None).expect("parcorr"),
        screen_pc: false,
        max_subset: None,
        knowledge: BackgroundKnowledge::default(),
    };
    let study = Study::tabular(table(&["x", "y", "z"], &[x, y, z]))
        .discovery(DiscoverySpec::pc(params, "parcorr"), vec![v(0), v(1), v(2)])
        .build()
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let execution = CompiledExecution::run(&study, &ExecutionContext::for_tests(7))
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let Some(DiscoveredStructure::StaticCpdag(found)) =
        execution.result().discovery().map(|payload| payload.structure.clone())
    else {
        panic!("{test}: PC publishes a static CPDAG");
    };
    let mut collider = Cpdag::with_variables(3);
    collider.insert_directed(d(0), d(2)).expect("edge");
    collider.insert_directed(d(1), d(2)).expect("edge");
    let want = adjacency_mask_from_cpdag(&collider).expect("truth mask");
    let got = adjacency_mask_from_cpdag(&found.evidence.graph).expect("published mask");
    let passed = got == want;
    assert!(passed, "{test}: published {got:#b}, generating class {want:#b}");
    #[allow(clippy::cast_precision_loss, reason = "a mask of three variables has nine bits")]
    let values = vec![got as f64, want as f64];
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "closed_form_collider", interval: "none" },
        LEVEL,
    )
    .labelled("closed_form_collider")
    .measures("capability", STATIC_UNIT)
    .for_product("discovery.structure_posterior.decision_rule");
    tally.bind_validation(
        &Construction {
            reported_level: LEVEL,
            ..construction("Cpdag", "tabular", "Frequentist", "discovery.pc", "none")
        },
        scope(rows, None),
        "not_applicable",
    );
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("the_generating_class");
}

/// `z -> t -> y` with Gaussian noise and no direct edge.
fn pure_chain_rows(rows: usize, seed: u64) -> TabularData {
    let mut draw = gaussian(seed);
    let (mut z, mut t, mut y) =
        (Vec::with_capacity(rows), Vec::with_capacity(rows), Vec::with_capacity(rows));
    for _ in 0..rows {
        let zi = draw();
        let ti = 0.8 * zi + draw();
        let yi = 1.5 * ti + draw();
        z.push(zi);
        t.push(ti);
        y.push(yi);
    }
    table(&["z", "t", "y"], &[z, t, y])
}

#[doc = "antecedent-measurement-group 2301 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.discover_static discovery.structure_posterior.static_class_credible_set cov.discover.cpdag.bayesian.structure_credible_set.l95.class_posterior_set_holds_the_chain_class.v2_validation_not_applicable.true_structure"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn class_posterior_set_holds_the_chain_class() {
    // A chain has no collider, so its class leaves both edges undirected. The exact posterior
    // lists every class, so the true class is always an atom.
    let test = "class_posterior_set_holds_the_chain_class";
    let mut chain_class = Cpdag::with_variables(3);
    chain_class.insert_undirected(d(0), d(1)).expect("edge");
    chain_class.insert_undirected(d(1), d(2)).expect("edge");
    let truth = adjacency_mask_from_cpdag(&chain_class).expect("truth mask");
    let rows = grid_n(SEARCH_ROWS);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0xD15C_0001, replicate);
        let spec = DiscoverySpec::exact_dag_posterior(BayesianDiscoverParams::default())
            .equivalence_classes();
        let study = Study::tabular(pure_chain_rows(rows, seed))
            .discovery(spec, vec![v(0), v(1), v(2)])
            .build()
            .ok()?;
        let execution = CompiledExecution::run(&study, &ExecutionContext::for_tests(seed)).ok()?;
        let Some(DiscoveredStructure::Posterior(classes)) =
            execution.result().discovery().map(|payload| payload.structure.clone())
        else {
            return None;
        };
        let weights = classes.weights();
        let atoms = classes.atoms();
        assert!(
            atoms.iter().any(|atom| atom.to_word() == Some(truth)),
            "{test}: the exact class posterior lists the true class"
        );
        let hit = |index: usize| atoms[index].to_word() == Some(truth);
        Some([
            credible_set_holds(&weights[..], hit, REPORTED_LEVEL),
            credible_set_holds(&weights[..], hit, GATE_LEVEL),
        ])
    });
    let mut tallies = set_tallies(
        test,
        "pure_chain_rows",
        "discovery.structure_posterior.static_class_credible_set",
        STATIC_UNIT,
    );
    score_sets(
        &mut tallies,
        &runs,
        &construction(
            "Cpdag",
            "tabular",
            "Bayesian",
            "discovery.exact_dag_posterior",
            STRUCTURE_SET,
        ),
        scope(rows, None),
    );
}

/// `x_t ~ N(0, 1)`, `y_t = 2 x_{t-1} + noise / 2`.
fn lag_chain_rows(rows: usize, seed: u64) -> TimeSeriesData {
    let mut draw = gaussian(seed);
    let (mut x, mut y) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    let mut previous = draw();
    for _ in 0..rows {
        let xi = draw();
        x.push(xi);
        y.push(2.0 * previous + 0.5 * draw());
        previous = xi;
    }
    series(&["x", "y"], &[x, y])
}

#[doc = "antecedent-measurement-group 2302 grid"]
#[doc = "antecedent-measurement-assay capability:discovery.discover_temporal discovery.structure_posterior.temporal_dbn_credible_set cov.discover.temporal_dag.bayesian.structure_credible_set.l95.dbn_posterior_set_holds_the_lagged_template.v2_validation_not_applicable.true_structure"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dbn_posterior_set_holds_the_lagged_template() {
    // No contemporaneous edge, and the lagged edge `x_{t-1} -> y_t`: bit
    // `(lag - 1) * n^2 + from * n + to` of the lag mask with two variables.
    let test = "dbn_posterior_set_holds_the_lagged_template";
    let truth_lag: u64 = 1 << 1;
    let steps = grid_n(SEARCH_SERIES);
    let schedule = GraphMcmcSchedule { n_chains: 4, n_warmup: 200, n_draws: 400, thin: 1 };
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = replicate_seed(0xD15C_0002, replicate);
        let spec =
            DiscoverySpec::dbn_posterior(BayesianDiscoverParams::default(), 1, false, schedule);
        let study = Study::series(lag_chain_rows(steps, seed))
            .discovery(spec, vec![v(0), v(1)])
            .build()
            .ok()?;
        let execution = CompiledExecution::run(&study, &ExecutionContext::for_tests(seed)).ok()?;
        let Some(DiscoveredStructure::Posterior(templates)) =
            execution.result().discovery().map(|payload| payload.structure.clone())
        else {
            return None;
        };
        let weights = templates.weights();
        let atoms = templates.atoms();
        let lags = templates.lag_masks().expect("a template posterior carries its lag masks");
        let hit = |index: usize| {
            atoms[index].to_word() == Some(0) && lags[index].to_word() == Some(truth_lag)
        };
        Some([
            credible_set_holds(&weights[..], hit, REPORTED_LEVEL),
            credible_set_holds(&weights[..], hit, GATE_LEVEL),
        ])
    });
    let mut tallies = set_tallies(
        test,
        "lag_chain_rows",
        "discovery.structure_posterior.temporal_dbn_credible_set",
        TEMPORAL_UNIT,
    );
    score_sets(
        &mut tallies,
        &runs,
        &construction(
            "TemporalDag",
            "series",
            "Bayesian",
            "discovery.dbn_posterior",
            STRUCTURE_SET,
        ),
        scope(steps, Some(1_600)),
    );
}

/// The unit of the pooled structure posterior over completed tables.
#[cfg(feature = "development")]
const POOLED_UNIT: &str = "graph_imputation.pooled_imputation_posterior";
/// Completed tables the pooled posterior reads.
#[cfg(feature = "development")]
const POOLED_TABLES: u64 = 4;

/// Atom weights of a posterior keyed by the atom's packed edge word, repeated atoms summed.
#[cfg(feature = "development")]
fn mass_by_atom(atoms: &[AdjacencyMask], weights: &[f64]) -> Option<BTreeMap<u64, f64>> {
    let mut mass = BTreeMap::new();
    for (atom, weight) in atoms.iter().zip(weights) {
        *mass.entry(atom.to_word()?).or_insert(0.0) += weight;
    }
    Some(mass)
}

/// The pooling route is closed outside a development build, as the measured-exposure chain is.
#[cfg(feature = "development")]
#[doc = "antecedent-measurement-group 2328 once"]
#[doc = "antecedent-measurement-assay capability:graph_imputation.pooled_imputation_posterior discovery.pooled_imputation_posterior.pooled_weights cov.discover.dag.bayesian.none.l95.pooled_posterior_matches_the_equal_weight_mixture.v2_validation_not_applicable.enumerated_mixture"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn pooled_posterior_matches_the_equal_weight_mixture() {
    // Four completed tables of the chain `z -> t -> y`, each drawn from its own stream so the
    // per-table posteriors differ. Each table's exact DAG posterior is enumerated on its own by
    // a separate compiled search over all 25 DAGs of three variables, and the equal-weight
    // mixture of those four posteriors is formed here: every atom's pooled weight is the mean
    // of its per-table weights (zero where a table does not list it). The pooled posterior must
    // list exactly those atoms with those weights. The tolerance 1e-10 sits far above the
    // rounding of a normalization over 25 atoms (about 1e-15) and far below any weight that
    // changes a decision.
    let test = "pooled_posterior_matches_the_equal_weight_mixture";
    let variables = vec![v(0), v(1), v(2)];
    let tables: Vec<TabularData> = (0..POOLED_TABLES)
        .map(|table| pure_chain_rows(SEARCH_ROWS, replicate_seed(0xD15C_0003, table)))
        .collect();
    let spec = DiscoverySpec::exact_dag_posterior(BayesianDiscoverParams::default());
    let ctx = ExecutionContext::for_tests(0xD15C_0003);
    let mut mixture: BTreeMap<u64, f64> = BTreeMap::new();
    for table in &tables {
        let study = Study::tabular(table.clone())
            .discovery(spec.clone(), variables.clone())
            .build()
            .unwrap_or_else(|error| panic!("{test}: {error}"));
        let execution =
            CompiledExecution::run(&study, &ctx).unwrap_or_else(|error| panic!("{test}: {error}"));
        let Some(DiscoveredStructure::Posterior(posterior)) =
            execution.result().discovery().map(|payload| payload.structure.clone())
        else {
            panic!("{test}: the exact DAG search publishes a posterior");
        };
        let per_table = mass_by_atom(posterior.atoms(), posterior.weights())
            .unwrap_or_else(|| panic!("{test}: a three-variable atom packs into one word"));
        for (atom, weight) in per_table {
            #[allow(clippy::cast_precision_loss, reason = "four tables")]
            let share = weight / POOLED_TABLES as f64;
            *mixture.entry(atom).or_insert(0.0) += share;
        }
    }
    let pooled = spec
        .pooled_posterior(&tables, &variables, None, &ctx)
        .unwrap_or_else(|error| panic!("{test}: {error}"));
    let published = mass_by_atom(pooled.posterior().atoms(), pooled.posterior().weights())
        .unwrap_or_else(|| panic!("{test}: a three-variable atom packs into one word"));
    let listed = |mass: &BTreeMap<u64, f64>| -> Vec<u64> {
        mass.iter().filter(|(_, weight)| **weight > 0.0).map(|(atom, _)| *atom).collect()
    };
    let error = mixture
        .iter()
        .map(|(atom, weight)| (published.get(atom).copied().unwrap_or(0.0) - weight).abs())
        .chain(
            published
                .iter()
                .map(|(atom, weight)| (mixture.get(atom).copied().unwrap_or(0.0) - weight).abs()),
        )
        .fold(0.0_f64, f64::max);
    let total: f64 = published.values().sum();
    let passed = listed(&mixture) == listed(&published)
        && error <= 1e-10
        && (total - 1.0).abs() <= 1e-10
        && published.values().all(|weight| weight.is_finite());
    assert!(passed, "{test}: largest weight error {error}, pooled mass {total}");
    #[allow(clippy::cast_precision_loss, reason = "a three-variable atom word has nine bits")]
    let values: Vec<f64> =
        published.iter().flat_map(|(atom, weight)| [*atom as f64, *weight]).collect();
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "pure_chain_rows", interval: "none" },
        LEVEL,
    )
    .labelled("enumerated_mixture")
    .measures("capability", POOLED_UNIT)
    .for_product("discovery.pooled_imputation_posterior.pooled_weights");
    tally.bind_validation(
        &Construction {
            reported_level: LEVEL,
            unit: Some(format!("capability\t{POOLED_UNIT}")),
            ..construction("Dag", "tabular", "Bayesian", "discovery.exact_dag_posterior", "none")
        },
        scope(SEARCH_ROWS, None),
        "not_applicable",
    );
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("pooled_atom_weights_equal_the_equal_weight_mixture_within_1e-10");
}
